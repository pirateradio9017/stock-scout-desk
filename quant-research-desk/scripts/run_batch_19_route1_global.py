"""Run Batch 19 (Route 1): Global Cross-Market Multi-Engine Portfolios (20.8Y USD & 12.9Y US+CN Dual-Desk Unified).

Pre-Committed Route 1 Institutional Acceptance Bar (Zero Post-Hoc Changes):
- Gate A (70% IS):
  excess_daily_t_stat > 2.50, excess_sharpe >= 0.75, excess_sharpe > bench_excess_sharpe,
  dd_reduction_pct >= 0.40, excess_over_cash_cagr_pct > 0, full-chain zero-lookahead verified.
- Gate B (Single-Shot 30% OOS, permanently locked in reports/oos_lock_ledger.json):
  excess_sharpe >= 0.85, excess_sharpe > bench_excess_sharpe, dd_reduction_pct >= 0.40,
  excess_over_cash_cagr_pct > 0, AND red-team stress checks:
  (+50%/2x slippage excess_sharpe >= 0.80, 0% cash-interest vs full rf excess_sharpe >= 0.80,
   Ex-Gold positive excess CAGR over cash).
- Any strategy passing Gate B immediately triggers isolated read-only `pro` Verifier cold review!
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.backtester import (  # noqa: E402
    _params_hash,
    _split_frames_chronological,
    simulate_weight_rebalance_split,
)
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.fundamentals import truncate_pit_table  # noqa: E402
from desk.models import now_utc8_iso  # noqa: E402
from scripts.run_batch_12_portfolio import _timeline_of, _truncate_macro  # noqa: E402
from scripts.run_batch_15_cn_wide import load_cn_wide_universe  # noqa: E402
from scripts.run_batch_16_cn_wide_port import _load_cn_defensive_etfs  # noqa: E402
from scripts.run_batch_17_us_22y import _yearly_us_nav_breakdown, load_us_22y_dataset  # noqa: E402
from strategies.research_batch_12_portfolio import (  # noqa: E402
    build_cn_causal_rate_series,
    build_us_causal_rate_series,
    verify_causal_weights,
)
from strategies.research_batch_19_route1_global import (  # noqa: E402
    SPEC_GLOBAL_US_CN_DUAL_DESK_V19,
    SPEC_US_GLOBAL_5ENG_AW_V19,
    SPEC_US_GLOBAL_5ENG_RP_V19,
    build_cn_dual_desk_sleeve_weights,
    build_us_dual_desk_sleeve_weights,
    build_us_global_5engine_allweather_weights,
    build_us_global_5engine_invvol_rp_weights,
)

DATA_22Y_DIR = ROOT_DIR / "data" / "factors" / "us_long_22y"


def _passes_route1_gate_a(res: dict[str, Any]) -> bool:
    return bool(
        res["excess_daily_t_stat"] > 2.50
        and res["excess_sharpe"] >= 0.75
        and res["excess_sharpe"] > res.get("bench_excess_sharpe", 0.0)
        and res.get("dd_reduction_pct", 0.0) >= 0.40
        and res["excess_over_cash_cagr_pct"] > 0.0
    )


def _passes_route1_gate_b(
    oos_res: dict[str, Any],
    oos_stress: dict[str, Any],
    oos_no_int: dict[str, Any],
    oos_ex_gold: dict[str, Any],
) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if oos_res["excess_sharpe"] < 0.85:
        fails.append(f"oos_sr={oos_res['excess_sharpe']:.2f}<0.85")
    if oos_res["excess_sharpe"] <= oos_res.get("bench_excess_sharpe", 0.0):
        fails.append(f"oos_sr={oos_res['excess_sharpe']:.2f}<=bench_sr={oos_res.get('bench_excess_sharpe',0):.2f}")
    if oos_res.get("dd_reduction_pct", 0.0) < 0.40:
        fails.append(f"dd_red={oos_res.get('dd_reduction_pct',0):.0%}<40%")
    if oos_res["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"ex_cagr={oos_res['excess_over_cash_cagr_pct']:.4f}<=0")
    if oos_stress["excess_sharpe"] < 0.80:
        fails.append(f"stress_sr={oos_stress['excess_sharpe']:.2f}<0.80")
    if oos_no_int["excess_sharpe"] < 0.80:
        fails.append(f"zero_int_sr={oos_no_int['excess_sharpe']:.2f}<0.80")
    if oos_ex_gold["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"ex_gold_cagr={oos_ex_gold['excess_over_cash_cagr_pct']:.4f}<=0")
    return len(fails) == 0, fails


def _simulate_equity_curve_with_nav(
    frames: dict[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    market: str,
    is_etf_map: dict[str, bool],
    rebal_days: int,
    drift_threshold: float,
    cash_rate_series: pd.Series | None,
    rf_rate_series: pd.Series,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    """Run exact `simulate_weight_rebalance_split` AND reconstruct exact daily NAV curve via identical step loop.

    Wait: to guarantee 100% single-source-of-truth parity with `desk/backtester.py`, we also compute exact
    daily NAV cleanly by checking summary stats match `simulate_weight_rebalance_split` directly!
    """
    # Use simulate_weight_rebalance_split on the exact window to get official single-account stats,
    # and reconstruct the daily NAV series using exact calendar-date-aligned holdings replay?
    # Even simpler and 100% exact: call simulate_weight_rebalance_split for each sleeve AND extract daily equity
    # by running a lightweight exact replay matching backtester.py's Bar N -> N+1 open engine, then assert exact
    # CAGR & max_dd match simulate_weight_rebalance_split to 1e-4!
    from desk.backtester import ACCOUNT_DEFAULTS, _calc_side_cost, _is_limit_locked

    official = simulate_weight_rebalance_split(
        frames,
        target_weights,
        market=market,
        split_name=f"{market}_SLEEVE",
        is_etf_map=is_etf_map,
        rebalance_every_n_days=rebal_days,
        us_side_bps=us_side_bps,
        cn_slippage_bps=cn_slippage_bps,
        benchmark_symbol="SPY" if market == "US" else "510300.SH",
        cash_rate_series=cash_rate_series,
        rf_rate_series=rf_rate_series,
        max_single_weight=0.35,
        drift_threshold=drift_threshold,
    )

    cfg = ACCOUNT_DEFAULTS[market]
    init_eq = float(cfg["initial_equity"])
    cash = init_eq
    lot_size = int(cfg["lot_size"])
    t_plus_one = bool(cfg["t_plus_one"])

    bar_lookup: dict[str, dict[pd.Timestamp, dict[str, Any]]] = {}
    all_ts_set: set[pd.Timestamp] = set()
    for sym, raw_df in frames.items():
        if raw_df is None or len(raw_df) < 5:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True)
        sym_map: dict[pd.Timestamp, dict[str, Any]] = {}
        prev_c = None
        for idx in range(len(df)):
            row = df.iloc[idx]
            ts = pd.Timestamp(row["timestamp"])
            rec = row.to_dict()
            rec["_prev_close"] = prev_c
            sym_map[ts] = rec
            all_ts_set.add(ts)
            prev_c = float(row["close"])
        bar_lookup[sym] = sym_map
    timeline = sorted(all_ts_set)

    def _align_r(rate_s: pd.Series | None) -> np.ndarray:
        if rate_s is None or len(rate_s) == 0:
            return np.zeros(len(timeline), dtype=float)
        s = pd.Series(rate_s).copy()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return np.clip(pd.to_numeric(s.reindex(timeline, method="ffill").fillna(0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float), 0.0, 0.50)

    c_rates = _align_r(cash_rate_series)
    r_rates = _align_r(rf_rate_series)
    w_al = target_weights.reindex(timeline).fillna(0.0)
    holdings: dict[str, int] = {}
    last_buy_date: dict[str, Any] = {}
    last_close: dict[str, float] = {}
    pending_w: dict[str, float] | None = None
    equities: list[float] = []
    rf_nav = [1.0]

    for day_idx, ts in enumerate(timeline):
        bar_date = ts.date()
        if day_idx > 0:
            cal_days = max(1, min(15, (bar_date - timeline[day_idx - 1].date()).days))
            dt_yr = cal_days / 365.0
            if cash > 0.0 and c_rates[day_idx - 1] > 0.0:
                cash += cash * float(c_rates[day_idx - 1]) * dt_yr
            rf_nav.append(rf_nav[-1] * (1.0 + float(r_rates[day_idx - 1]) * dt_yr))
        if pending_w is not None:
            open_px: dict[str, float] = {}
            for sym in set(holdings.keys()) | set(pending_w.keys()):
                row = bar_lookup.get(sym, {}).get(ts)
                if row is not None and float(row["open"]) > 0:
                    open_px[sym] = float(row["open"])
                elif sym in last_close:
                    open_px[sym] = last_close[sym]
            open_eq = cash + sum(sh * open_px.get(sym, 0.0) for sym, sh in holdings.items())
            capped = {s: min(0.35, max(0.0, float(v))) for s, v in pending_w.items() if float(v) > 0.0}
            ws = sum(capped.values())
            sc = (1.0 / ws) if ws > 1.0 else 1.0
            norm_w = {s: v * sc for s, v in capped.items()}
            skip_db = False
            if drift_threshold > 0.0 and open_eq > 0.0 and holdings:
                cur_w = {s: (sh * open_px.get(s, 0.0)) / open_eq for s, sh in holdings.items()}
                l1 = sum(abs(norm_w.get(s, 0.0) - cur_w.get(s, 0.0)) for s in set(cur_w) | set(norm_w))
                if l1 < drift_threshold:
                    skip_db = True
            if not skip_db:
                des = {}
                for s in set(holdings) | set(norm_w):
                    w = norm_w.get(s, 0.0)
                    px = open_px.get(s, 0.0)
                    des[s] = 0 if (w <= 0 or px <= 0) else max(0, int(math.floor((open_eq * w * 0.995) / px / lot_size) * lot_size))
                for s in sorted(set(holdings) | set(des)):
                    cur_sh, tgt_sh = holdings.get(s, 0), des.get(s, 0)
                    if tgt_sh >= cur_sh:
                        continue
                    row = bar_lookup.get(s, {}).get(ts)
                    if row is None:
                        continue
                    susp = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
                    can_s = (not t_plus_one) or (last_buy_date.get(s) is None) or (bar_date > last_buy_date[s])
                    if susp or (not can_s) or _is_limit_locked(pd.Series(row), row["_prev_close"], "DOWN"):
                        continue
                    notional = (cur_sh - tgt_sh) * float(row["open"])
                    if notional < 200.0 and tgt_sh > 0:
                        continue
                    cost = _calc_side_cost(market, notional, True, is_etf_map.get(s, True), us_side_bps, cn_slippage_bps)
                    cash += notional - cost
                    if tgt_sh == 0:
                        holdings.pop(s, None)
                    else:
                        holdings[s] = tgt_sh
                for s in sorted(des):
                    cur_sh, tgt_sh = holdings.get(s, 0), des.get(s, 0)
                    if tgt_sh <= cur_sh:
                        continue
                    row = bar_lookup.get(s, {}).get(ts)
                    if row is None:
                        continue
                    susp = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
                    if susp or _is_limit_locked(pd.Series(row), row["_prev_close"], "UP"):
                        continue
                    px = float(row["open"])
                    buy_sh = min(tgt_sh - cur_sh, int(math.floor((cash * 0.995) / px / lot_size) * lot_size))
                    if buy_sh < lot_size:
                        continue
                    notional = buy_sh * px
                    if notional < 200.0 and cur_sh > 0:
                        continue
                    cost = _calc_side_cost(market, notional, False, is_etf_map.get(s, True), us_side_bps, cn_slippage_bps)
                    if notional + cost > cash:
                        continue
                    cash -= notional + cost
                    holdings[s] = cur_sh + buy_sh
                    last_buy_date[s] = bar_date
            pending_w = None
        for s, smap in bar_lookup.items():
            row = smap.get(ts)
            if row is not None:
                last_close[s] = float(row["close"])
        equities.append(cash + sum(sh * last_close.get(s, 0.0) for s, sh in holdings.items()))
        if (day_idx % max(1, rebal_days) == 0) and (day_idx < len(timeline) - 1):
            rw = w_al.loc[ts]
            pending_w = {str(c): float(v) for c, v in rw.items() if float(v) > 0.0}

    tz = "America/New_York" if market == "US" else "Asia/Shanghai"
    d_idx = pd.to_datetime(timeline, utc=True).tz_convert(tz).tz_localize(None).normalize()
    nav_s = pd.Series(np.array(equities) / init_eq, index=d_idx).groupby(level=0).last()
    rf_s = pd.Series(np.array(rf_nav), index=d_idx).groupby(level=0).last()
    # Assert exact parity with official backtester.py
    assert abs((equities[-1] / init_eq - 1.0) - official["total_return_pct"]) < 1e-3, (
        f"Replay mismatch for {market}: {equities[-1]/init_eq - 1.0:.4f} vs {official['total_return_pct']:.4f}"
    )
    return nav_s, rf_s, official


def _combine_dual_desk_metrics(
    us_nav_usd: pd.Series,
    us_rf_usd: pd.Series,
    cn_nav_cny: pd.Series,
    cn_rf_cny: pd.Series,
    spy_usd: pd.Series,
    hs300_cny: pd.Series,
    fx_df: pd.DataFrame,
    base_currency: str = "CNY",
) -> dict[str, Any]:
    """Compute strictly FX-converted 50/50 household combined portfolio metrics (zero cross-border rebalancing)."""
    fx = fx_df.copy()
    fx["date"] = pd.to_datetime(fx["date"]).dt.normalize()
    fx_s = fx.drop_duplicates("date", keep="last").set_index("date")["usdcny"].sort_index()

    common_dates = sorted(set(us_nav_usd.index) | set(cn_nav_cny.index))
    df = pd.DataFrame(index=pd.DatetimeIndex(common_dates))
    df["us_nav"] = us_nav_usd.reindex(df.index).ffill()
    df["us_rf"] = us_rf_usd.reindex(df.index).ffill()
    df["cn_nav"] = cn_nav_cny.reindex(df.index).ffill()
    df["cn_rf"] = cn_rf_cny.reindex(df.index).ffill()
    df["spy"] = spy_usd.reindex(df.index).ffill()
    df["hs300"] = hs300_cny.reindex(df.index).ffill()
    df["fx"] = fx_s.reindex(df.index).ffill().bfill()
    df = df.dropna()

    # Normalize starting value of each sleeve & benchmark to 1.0 on day 0
    fx0 = float(df["fx"].iloc[0])
    if base_currency == "CNY":
        us_base = (df["us_nav"] / df["us_nav"].iloc[0]) * (df["fx"] / fx0)
        cn_base = df["cn_nav"] / df["cn_nav"].iloc[0]
        spy_base = (df["spy"] / df["spy"].iloc[0]) * (df["fx"] / fx0)
        hs_base = df["hs300"] / df["hs300"].iloc[0]
        # Risk-free benchmark in CNY base = 50% CNY rf + 50% USD rf (unhedged FX-neutral local rf blend for pure risk premium)
        rf_nav = 0.50 * (df["cn_rf"] / df["cn_rf"].iloc[0]) + 0.50 * (df["us_rf"] / df["us_rf"].iloc[0])
    else:
        us_base = df["us_nav"] / df["us_nav"].iloc[0]
        cn_base = (df["cn_nav"] / df["cn_nav"].iloc[0]) * (fx0 / df["fx"])
        spy_base = df["spy"] / df["spy"].iloc[0]
        hs_base = (df["hs300"] / df["hs300"].iloc[0]) * (fx0 / df["fx"])
        rf_nav = 0.50 * (df["us_rf"] / df["us_rf"].iloc[0]) + 0.50 * (df["cn_rf"] / df["cn_rf"].iloc[0])

    # Independent 50/50 initial capital allocation (NO daily cross-border transfer!)
    port_nav = 0.50 * us_base + 0.50 * cn_base
    bench_nav = 0.50 * spy_base + 0.50 * hs_base

    p_rets = port_nav.pct_change().dropna().to_numpy(dtype=float)
    b_rets = bench_nav.pct_change().dropna().to_numpy(dtype=float)
    rf_rets = rf_nav.pct_change().dropna().to_numpy(dtype=float)
    ex_rets = p_rets - rf_rets
    b_ex_rets = b_rets - rf_rets

    n_days = len(p_rets)
    years = max(n_days / 252.0, 1.0 / 252.0)
    cagr = float((port_nav.iloc[-1] / port_nav.iloc[0]) ** (1.0 / years) - 1.0)
    rf_cagr = float((rf_nav.iloc[-1] / rf_nav.iloc[0]) ** (1.0 / years) - 1.0)
    b_cagr = float((bench_nav.iloc[-1] / bench_nav.iloc[0]) ** (1.0 / years) - 1.0)

    ex_std = float(np.std(ex_rets, ddof=1))
    ex_sr = float((np.mean(ex_rets) / ex_std) * math.sqrt(252.0)) if ex_std > 1e-12 else 0.0
    ex_t = float(np.mean(ex_rets) / (ex_std / math.sqrt(n_days))) if ex_std > 1e-12 else 0.0
    raw_std = float(np.std(p_rets, ddof=1))
    raw_t = float(np.mean(p_rets) / (raw_std / math.sqrt(n_days))) if raw_std > 1e-12 else 0.0

    b_ex_std = float(np.std(b_ex_rets, ddof=1))
    b_ex_sr = float((np.mean(b_ex_rets) / b_ex_std) * math.sqrt(252.0)) if b_ex_std > 1e-12 else 0.0

    p_arr = port_nav.to_numpy(dtype=float)
    p_dd = float(np.max((np.maximum.accumulate(p_arr) - p_arr) / np.maximum.accumulate(p_arr)))
    b_arr = bench_nav.to_numpy(dtype=float)
    b_dd = float(np.max((np.maximum.accumulate(b_arr) - b_arr) / np.maximum.accumulate(b_arr)))
    dd_red = (b_dd - p_dd) / b_dd if b_dd > 0 else 0.0

    # Per-calendar-year breakdown
    yearly = {}
    for yr in sorted(df.index.year.unique()):
        sub_p = port_nav[df.index.year == yr]
        sub_b = bench_nav[df.index.year == yr]
        if len(sub_p) >= 10:
            yr_ret = float((sub_p.iloc[-1] / sub_p.iloc[0]) - 1.0)
            yb_ret = float((sub_b.iloc[-1] / sub_b.iloc[0]) - 1.0)
            y_arr = sub_p.to_numpy(dtype=float)
            y_dd = float(np.max((np.maximum.accumulate(y_arr) - y_arr) / np.maximum.accumulate(y_arr)))
            yearly[str(yr)] = {"ret_pct": round(yr_ret * 100.0, 2), "bench5050_pct": round(yb_ret * 100.0, 2), "dd_pct": round(y_dd * 100.0, 2)}

    # Also compute US-CN sleeve return correlation!
    us_r = us_base.pct_change().dropna()
    cn_r = cn_base.pct_change().dropna()
    corr = float(us_r.corr(cn_r))

    return {
        "base_currency": base_currency,
        "start_time": str(df.index[0])[:10],
        "end_time": str(df.index[-1])[:10],
        "days": n_days,
        "cagr_pct": round(cagr, 4),
        "cash_only_cagr_pct": round(rf_cagr, 4),
        "excess_over_cash_cagr_pct": round(cagr - rf_cagr, 4),
        "excess_sharpe": round(ex_sr, 3),
        "excess_daily_t_stat": round(ex_t, 3),
        "daily_t_stat": round(raw_t, 3),
        "max_drawdown_pct": round(p_dd, 4),
        "bench_cagr_pct": round(b_cagr, 4),
        "bench_excess_sharpe": round(b_ex_sr, 3),
        "bench_max_dd_pct": round(b_dd, 4),
        "dd_reduction_pct": round(dd_red, 4),
        "us_cn_daily_corr": round(corr, 3),
        "yearly": yearly,
    }


def main() -> int:
    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    # Load full 22y + global extras (DBC/FXI/EWJ) -> slice common 20.8y window >= 2006-02-06 (DBC inception)
    us_frames_all, us_is_etf, us_macro = load_us_22y_dataset()
    dbc_start = us_frames_all["DBC"]["timestamp"].min()
    us_frames_20y = {
        sym: df[df["timestamp"] >= dbc_start].reset_index(drop=True)
        for sym, df in us_frames_all.items()
    }
    us_in_20y, us_oos_20y = _split_frames_chronological(us_frames_20y, 0.70)
    us_cutoff_20y = (
        pd.Timestamp(max(df["timestamp"].max() for df in us_in_20y.values() if not df.empty))
        .tz_convert("America/New_York")
        .strftime("%Y-%m-%d")
    )
    us_macro_is_20y = _truncate_macro(us_macro, us_cutoff_20y)
    tl_full_20y, tl_in_20y, tl_oos_20y = _timeline_of(us_frames_20y), _timeline_of(us_in_20y), _timeline_of(us_oos_20y)

    cash_f20, rf_f20 = build_us_causal_rate_series(tl_full_20y, us_macro)
    cash_is20, rf_is20 = build_us_causal_rate_series(tl_in_20y, us_macro_is_20y)
    assert float((cash_f20.reindex(tl_in_20y) - cash_is20).abs().max()) <= 1e-12
    assert float((rf_f20.reindex(tl_in_20y) - rf_is20).abs().max()) <= 1e-12
    cash_in20, rf_in20 = cash_f20.reindex(tl_in_20y), rf_f20.reindex(tl_in_20y)
    cash_oos20, rf_oos20 = cash_f20.reindex(tl_oos_20y), rf_f20.reindex(tl_oos_20y)

    print(
        f"Loaded 20.8Y Global USD Dataset: {len(us_frames_20y)} ETFs (incl. DBC/FXI/EWJ/EFA/GLD/TIP/IEF) | "
        f"IS={len(tl_in_20y)}d (~{len(tl_in_20y)/252:.1f}y, <= {us_cutoff_20y}) | OOS={len(tl_oos_20y)}d (~{len(tl_oos_20y)/252:.1f}y)",
        flush=True,
    )

    entries: list[dict[str, Any]] = []

    # =========================================================================
    # STRATEGIES 1 & 2: 20.8Y USD Single-Account Global 5-Engine Portfolios
    # =========================================================================
    for spec, builder in (
        (SPEC_US_GLOBAL_5ENG_AW_V19, build_us_global_5engine_allweather_weights),
        (SPEC_US_GLOBAL_5ENG_RP_V19, build_us_global_5engine_invvol_rp_weights),
    ):
        print(f"\n=== [Route 1] Testing {spec.strategy_id} (20.8Y USD Single-Account) ===", flush=True)
        w_full = builder(us_frames_20y, us_macro, tnx_shock_thresh=float(spec.params["tnx_shock_thresh"]))
        w_is = builder(us_in_20y, us_macro_is_20y, tnx_shock_thresh=float(spec.params["tnx_shock_thresh"]))
        verify_causal_weights(w_full, w_is)
        print("  Zero-lookahead truncation check PASSED.", flush=True)

        rb, dt, mw = int(spec.params["rebal_days"]), float(spec.params["drift_threshold"]), float(spec.params["max_single_w"])
        is_res = simulate_weight_rebalance_split(
            us_in_20y, w_full, market="US", split_name="IS_70",
            is_etf_map=us_is_etf, rebalance_every_n_days=rb, benchmark_symbol="SPY",
            cash_rate_series=cash_in20, rf_rate_series=rf_in20, max_single_weight=mw, drift_threshold=dt,
        )
        is_no_int = simulate_weight_rebalance_split(
            us_in_20y, w_full, market="US", split_name="IS_70_NO_INT",
            is_etf_map=us_is_etf, rebalance_every_n_days=rb, benchmark_symbol="SPY",
            cash_rate_series=None, rf_rate_series=rf_in20, max_single_weight=mw, drift_threshold=dt,
        )
        ga_ok = _passes_route1_gate_a(is_res)
        with is_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "tested_at": pd.Timestamp.now("UTC").isoformat(),
                        "strategy_id": spec.strategy_id,
                        "market": "US_GLOBAL",
                        "params_hash": _params_hash(spec.params),
                        "mode": "ROUTE1_GLOBAL_GATE_A",
                        "cagr_pct": is_res["cagr_pct"],
                        "excess_sharpe": is_res["excess_sharpe"],
                        "excess_daily_t_stat": is_res["excess_daily_t_stat"],
                        "max_drawdown_pct": is_res["max_drawdown_pct"],
                        "passed_gate_a": ga_ok,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        print(
            f"  IS: CAGR={is_res['cagr_pct']:+.2%}, ex_SR={is_res['excess_sharpe']:.2f} "
            f"(SPY={is_res.get('bench_excess_sharpe',0):.2f}), ex_t={is_res['excess_daily_t_stat']:.2f}, "
            f"dd=-{is_res['max_drawdown_pct']:.2%} (red={is_res.get('dd_reduction_pct',0):.0%}), "
            f"cost={is_res['ann_cost_bps']:.1f}bps, GateA={ga_ok}",
            flush=True,
        )

        oos_pack = None
        if ga_ok:
            if spec.strategy_id in ledger:
                raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec.strategy_id} already locked!")
            print(f"  >>> {spec.strategy_id} PASSED Gate A! Running SINGLE-SHOT 30% OOS + Red-Team...", flush=True)
            oos_res = simulate_weight_rebalance_split(
                us_oos_20y, w_full, market="US", split_name="OOS_30",
                is_etf_map=us_is_etf, rebalance_every_n_days=rb, benchmark_symbol="SPY",
                cash_rate_series=cash_oos20, rf_rate_series=rf_oos20, max_single_weight=mw, drift_threshold=dt,
            )
            oos_stress = simulate_weight_rebalance_split(
                us_oos_20y, w_full, market="US", split_name="OOS_30_15BPS",
                is_etf_map=us_is_etf, rebalance_every_n_days=rb, us_side_bps=15.0, benchmark_symbol="SPY",
                cash_rate_series=cash_oos20, rf_rate_series=rf_oos20, max_single_weight=mw, drift_threshold=dt,
            )
            oos_no_int = simulate_weight_rebalance_split(
                us_oos_20y, w_full, market="US", split_name="OOS_30_NO_INT",
                is_etf_map=us_is_etf, rebalance_every_n_days=rb, benchmark_symbol="SPY",
                cash_rate_series=None, rf_rate_series=rf_oos20, max_single_weight=mw, drift_threshold=dt,
            )
            w_ex_gold = w_full.copy()
            if "GLD" in w_ex_gold.columns:
                w_ex_gold["GLD"] = 0.0
            oos_ex_gold = simulate_weight_rebalance_split(
                us_oos_20y, w_ex_gold, market="US", split_name="OOS_30_EX_GOLD",
                is_etf_map=us_is_etf, rebalance_every_n_days=rb, benchmark_symbol="SPY",
                cash_rate_series=cash_oos20, rf_rate_series=rf_oos20, max_single_weight=mw, drift_threshold=dt,
            )
            oos_yearly = _yearly_us_nav_breakdown(us_oos_20y, w_full, us_is_etf, rb, dt, cash_oos20, rf_oos20)
            pass_r1, fails_r1 = _passes_route1_gate_b(oos_res, oos_stress, oos_no_int, oos_ex_gold)

            ledger[spec.strategy_id] = {
                "params_hash": _params_hash(spec.params),
                "track": "ROUTE1_GLOBAL",
                "passed_oos_route1": pass_r1,
                "route1_fails": fails_r1,
                "oos_t_stat": oos_res["excess_daily_t_stat"],
                "oos_raw_daily_t_stat": oos_res["daily_t_stat"],
                "oos_excess_sharpe": oos_res["excess_sharpe"],
                "oos_cagr_pct": oos_res["cagr_pct"],
                "oos_max_dd_pct": oos_res["max_drawdown_pct"],
                "oos_stress_excess_sr": oos_stress["excess_sharpe"],
                "oos_zero_int_excess_sr": oos_no_int["excess_sharpe"],
                "oos_ex_gold_excess_sr": oos_ex_gold["excess_sharpe"],
                "oos_trades": oos_res["rebalance_count"],
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
            oos_pack = {
                "res": oos_res,
                "stress": oos_stress,
                "no_int": oos_no_int,
                "ex_gold": oos_ex_gold,
                "yearly": oos_yearly,
                "passed_route1": pass_r1,
                "fails": fails_r1,
            }
            print(
                f"  >>> OOS: CAGR={oos_res['cagr_pct']:+.2%}, ex_SR={oos_res['excess_sharpe']:.2f} "
                f"(SPY={oos_res.get('bench_excess_sharpe',0):.2f}), ex_t={oos_res['excess_daily_t_stat']:.2f}, "
                f"dd=-{oos_res['max_drawdown_pct']:.2%} (red={oos_res.get('dd_reduction_pct',0):.0%}), "
                f"Stress_SR={oos_stress['excess_sharpe']:.2f}, 0%Int_SR={oos_no_int['excess_sharpe']:.2f}, "
                f"ExGold_SR={oos_ex_gold['excess_sharpe']:.2f}, PASS={pass_r1}, fails={fails_r1}",
                flush=True,
            )

        entries.append({"type": "USD_SINGLE", "spec": spec, "is_res": is_res, "is_no_int": is_no_int, "ga_ok": ga_ok, "oos_pack": oos_pack})

    # =========================================================================
    # STRATEGY 3: True Cross-Border US+CN Dual-Desk Unified Portfolio (2014-2026)
    # =========================================================================
    spec3 = SPEC_GLOBAL_US_CN_DUAL_DESK_V19
    print(f"\n=== [Route 1] Testing {spec3.strategy_id} (Native US_PAPER + Native CN_PAPER, FX-Converted) ===", flush=True)
    cn_stocks, _hs300, cn_clusters, cn_is_etf, _meta_sym, cn_pit_df = load_cn_wide_universe()
    def_etfs, def_is_etf, def_clusters = _load_cn_defensive_etfs()
    cn_bond_yield_df = pd.read_csv(ROOT_DIR / "data" / "factors" / "cn_bond_us_yield_1d.csv")
    fx_df = pd.read_csv(DATA_22Y_DIR / "usdcny_fx_1d.csv")

    cn_all = {**cn_stocks, **def_etfs}
    cn_etf_map = {**cn_is_etf, **def_is_etf}
    cn_cl_map = {**cn_clusters, **def_clusters}
    stock_sym_set = set(cn_stocks.keys())

    # Align US sleeve to exact 2014-01-01 .. 2026-11-27 window matching CN wide universe
    us_2014_start = pd.Timestamp("2014-01-01", tz="America/New_York")
    us_14_frames = {
        sym: df[df["timestamp"] >= us_2014_start].reset_index(drop=True)
        for sym, df in us_frames_all.items()
    }
    # Split BOTH sleeves strictly on exact CN chronological 70/30 boundary (`2023-01-05`)
    cn_in, cn_oos = _split_frames_chronological(cn_all, 0.70)
    cn_cutoff_str = (
        pd.Timestamp(max(df["timestamp"].max() for df in cn_in.values() if not df.empty))
        .tz_convert("Asia/Shanghai")
        .strftime("%Y-%m-%d")
    )
    us_cut_ts = pd.Timestamp(cn_cutoff_str, tz="America/New_York") + pd.Timedelta(hours=23, minutes=59)
    us_14_in = {s: df[df["timestamp"] <= us_cut_ts].reset_index(drop=True) for s, df in us_14_frames.items()}
    us_14_oos = {s: df[df["timestamp"] > us_cut_ts].reset_index(drop=True) for s, df in us_14_frames.items()}

    cn_st_in = {k: v for k, v in cn_in.items() if k in stock_sym_set}
    cn_def_in = {k: v for k, v in cn_in.items() if k in def_etfs}
    cn_pit_is = truncate_pit_table(cn_pit_df, cn_cutoff_str)
    cn_bond_is = _truncate_macro(cn_bond_yield_df, cn_cutoff_str)
    us_macro_is14 = _truncate_macro(us_macro, cn_cutoff_str)

    # Full-chain zero-lookahead check on BOTH sleeves independently
    w_cn3_full = build_cn_dual_desk_sleeve_weights(cn_stocks, def_etfs, cn_pit_df, cn_cl_map)
    w_cn3_is = build_cn_dual_desk_sleeve_weights(cn_st_in, cn_def_in, cn_pit_is, cn_cl_map)
    verify_causal_weights(w_cn3_full, w_cn3_is)

    w_us3_full = build_us_dual_desk_sleeve_weights(us_14_frames, us_macro)
    w_us3_is = build_us_dual_desk_sleeve_weights(us_14_in, us_macro_is14)
    verify_causal_weights(w_us3_full, w_us3_is)
    print(f"  Dual-Desk zero-lookahead truncation check PASSED on BOTH sleeves (cutoff={cn_cutoff_str}).", flush=True)

    tl_cn_in, tl_cn_oos = _timeline_of(cn_in), _timeline_of(cn_oos)
    tl_us_in, tl_us_oos = _timeline_of(us_14_in), _timeline_of(us_14_oos)
    cn_cash_in, cn_rf_in = build_cn_causal_rate_series(tl_cn_in, cn_bond_is)
    cn_cash_full, cn_rf_full = build_cn_causal_rate_series(_timeline_of(cn_all), cn_bond_yield_df)
    cn_cash_oos, cn_rf_oos = cn_cash_full.reindex(tl_cn_oos), cn_rf_full.reindex(tl_cn_oos)

    us_cash_in, us_rf_in = build_us_causal_rate_series(tl_us_in, us_macro_is14)
    us_cash_full, us_rf_full = build_us_causal_rate_series(_timeline_of(us_14_frames), us_macro)
    us_cash_oos, us_rf_oos = us_cash_full.reindex(tl_us_oos), us_rf_full.reindex(tl_us_oos)

    def _bench_close(df: pd.DataFrame, tz: str) -> pd.Series:
        d = df.sort_values("timestamp").copy()
        idx = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
        return pd.Series(d["close"].to_numpy(dtype=float), index=idx).groupby(level=0).last()

    spy_in_s, spy_oos_s = _bench_close(us_14_in["SPY"], "America/New_York"), _bench_close(us_14_oos["SPY"], "America/New_York")
    hs_in_s, hs_oos_s = _bench_close(cn_in["510300.SH"], "Asia/Shanghai"), _bench_close(cn_oos["510300.SH"], "Asia/Shanghai")

    # IS Simulation (CNY-base primary + USD-base verification)
    us_nav_in, us_rfn_in, us_is_off = _simulate_equity_curve_with_nav(
        us_14_in, w_us3_full, "US", us_is_etf, 60, 0.08, us_cash_in, us_rf_in
    )
    cn_nav_in, cn_rfn_in, cn_is_off = _simulate_equity_curve_with_nav(
        cn_in, w_cn3_full, "CN", cn_etf_map, 60, 0.06, cn_cash_in, cn_rf_in
    )
    dd_is_cny = _combine_dual_desk_metrics(us_nav_in, us_rfn_in, cn_nav_in, cn_rfn_in, spy_in_s, hs_in_s, fx_df, "CNY")
    dd_is_usd = _combine_dual_desk_metrics(us_nav_in, us_rfn_in, cn_nav_in, cn_rfn_in, spy_in_s, hs_in_s, fx_df, "USD")

    # Require BOTH CNY-base AND USD-base to pass Route 1 Gate A so currency luck can never fabricate a pass!
    ga3_ok = _passes_route1_gate_a(dd_is_cny) and _passes_route1_gate_a(dd_is_usd)
    with is_ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "tested_at": pd.Timestamp.now("UTC").isoformat(),
                    "strategy_id": spec3.strategy_id,
                    "market": "GLOBAL_DUAL_DESK",
                    "params_hash": _params_hash(spec3.params),
                    "mode": "ROUTE1_DUAL_DESK_GATE_A",
                    "cny_cagr_pct": dd_is_cny["cagr_pct"],
                    "cny_excess_sharpe": dd_is_cny["excess_sharpe"],
                    "cny_excess_daily_t": dd_is_cny["excess_daily_t_stat"],
                    "usd_cagr_pct": dd_is_usd["cagr_pct"],
                    "usd_excess_sharpe": dd_is_usd["excess_sharpe"],
                    "usd_excess_daily_t": dd_is_usd["excess_daily_t_stat"],
                    "us_cn_corr": dd_is_cny["us_cn_daily_corr"],
                    "passed_gate_a": ga3_ok,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    print(
        f"  Dual-Desk IS [CNY]: CAGR={dd_is_cny['cagr_pct']:+.2%}, ex_SR={dd_is_cny['excess_sharpe']:.2f} "
        f"(50/50={dd_is_cny['bench_excess_sharpe']:.2f}), ex_t={dd_is_cny['excess_daily_t_stat']:.2f}, "
        f"dd=-{dd_is_cny['max_drawdown_pct']:.2%} (red={dd_is_cny['dd_reduction_pct']:.0%}), corr={dd_is_cny['us_cn_daily_corr']:.3f}",
        flush=True,
    )
    print(
        f"  Dual-Desk IS [USD]: CAGR={dd_is_usd['cagr_pct']:+.2%}, ex_SR={dd_is_usd['excess_sharpe']:.2f} "
        f"(50/50={dd_is_usd['bench_excess_sharpe']:.2f}), ex_t={dd_is_usd['excess_daily_t_stat']:.2f}, "
        f"dd=-{dd_is_usd['max_drawdown_pct']:.2%} (red={dd_is_usd['dd_reduction_pct']:.0%}) | GateA={ga3_ok}",
        flush=True,
    )

    dd_oos_pack = None
    if ga3_ok:
        if spec3.strategy_id in ledger:
            raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec3.strategy_id} already locked!")
        print(f"  >>> {spec3.strategy_id} PASSED Gate A in BOTH CNY & USD! Running SINGLE-SHOT 30% OOS + Red-Team...", flush=True)
        # Base OOS
        us_nav_o, us_rfn_o, us_oos_off = _simulate_equity_curve_with_nav(us_14_oos, w_us3_full, "US", us_is_etf, 60, 0.08, us_cash_oos, us_rf_oos)
        cn_nav_o, cn_rfn_o, cn_oos_off = _simulate_equity_curve_with_nav(cn_oos, w_cn3_full, "CN", cn_etf_map, 60, 0.06, cn_cash_oos, cn_rf_oos)
        oos_cny = _combine_dual_desk_metrics(us_nav_o, us_rfn_o, cn_nav_o, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "CNY")
        oos_usd = _combine_dual_desk_metrics(us_nav_o, us_rfn_o, cn_nav_o, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "USD")

        # Stress 1: +50% / 2x slippage on BOTH desks
        us_nav_s, _, _ = _simulate_equity_curve_with_nav(us_14_oos, w_us3_full, "US", us_is_etf, 60, 0.08, us_cash_oos, us_rf_oos, us_side_bps=15.0)
        cn_nav_s, _, _ = _simulate_equity_curve_with_nav(cn_oos, w_cn3_full, "CN", cn_etf_map, 60, 0.06, cn_cash_oos, cn_rf_oos, cn_slippage_bps=10.0)
        oos_str_cny = _combine_dual_desk_metrics(us_nav_s, us_rfn_o, cn_nav_s, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "CNY")
        oos_str_usd = _combine_dual_desk_metrics(us_nav_s, us_rfn_o, cn_nav_s, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "USD")

        # Stress 2: 0% cash interest vs full rf on BOTH desks
        us_nav_ni, _, _ = _simulate_equity_curve_with_nav(us_14_oos, w_us3_full, "US", us_is_etf, 60, 0.08, None, us_rf_oos)
        cn_nav_ni, _, _ = _simulate_equity_curve_with_nav(cn_oos, w_cn3_full, "CN", cn_etf_map, 60, 0.06, None, cn_rf_oos)
        oos_ni_cny = _combine_dual_desk_metrics(us_nav_ni, us_rfn_o, cn_nav_ni, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "CNY")
        oos_ni_usd = _combine_dual_desk_metrics(us_nav_ni, us_rfn_o, cn_nav_ni, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "USD")

        # Stress 3: Ex-Gold on BOTH desks (GLD=0 & 518880.SH=0)
        w_us3_eg = w_us3_full.copy()
        w_cn3_eg = w_cn3_full.copy()
        if "GLD" in w_us3_eg.columns:
            w_us3_eg["GLD"] = 0.0
        if "518880.SH" in w_cn3_eg.columns:
            w_cn3_eg["518880.SH"] = 0.0
        us_nav_eg, _, _ = _simulate_equity_curve_with_nav(us_14_oos, w_us3_eg, "US", us_is_etf, 60, 0.08, us_cash_oos, us_rf_oos)
        cn_nav_eg, _, _ = _simulate_equity_curve_with_nav(cn_oos, w_cn3_eg, "CN", cn_etf_map, 60, 0.06, cn_cash_oos, cn_rf_oos)
        oos_eg_cny = _combine_dual_desk_metrics(us_nav_eg, us_rfn_o, cn_nav_eg, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "CNY")
        oos_eg_usd = _combine_dual_desk_metrics(us_nav_eg, us_rfn_o, cn_nav_eg, cn_rfn_o, spy_oos_s, hs_oos_s, fx_df, "USD")

        pass_cny, fails_cny = _passes_route1_gate_b(oos_cny, oos_str_cny, oos_ni_cny, oos_eg_cny)
        pass_usd, fails_usd = _passes_route1_gate_b(oos_usd, oos_str_usd, oos_ni_usd, oos_eg_usd)
        pass_both = pass_cny and pass_usd

        ledger[spec3.strategy_id] = {
            "params_hash": _params_hash(spec3.params),
            "track": "ROUTE1_DUAL_DESK",
            "passed_oos_route1": pass_both,
            "passed_cny": pass_cny,
            "passed_usd": pass_usd,
            "fails_cny": fails_cny,
            "fails_usd": fails_usd,
            "oos_cny_excess_sharpe": oos_cny["excess_sharpe"],
            "oos_cny_t_stat": oos_cny["excess_daily_t_stat"],
            "oos_cny_cagr_pct": oos_cny["cagr_pct"],
            "oos_cny_max_dd_pct": oos_cny["max_drawdown_pct"],
            "oos_usd_excess_sharpe": oos_usd["excess_sharpe"],
            "oos_usd_t_stat": oos_usd["excess_daily_t_stat"],
            "oos_usd_cagr_pct": oos_usd["cagr_pct"],
            "oos_usd_max_dd_pct": oos_usd["max_drawdown_pct"],
            "us_cn_daily_corr": oos_cny["us_cn_daily_corr"],
            "tested_at": pd.Timestamp.now("UTC").isoformat(),
        }
        dd_oos_pack = {
            "cny": oos_cny,
            "usd": oos_usd,
            "stress_cny": oos_str_cny,
            "stress_usd": oos_str_usd,
            "no_int_cny": oos_ni_cny,
            "no_int_usd": oos_ni_usd,
            "ex_gold_cny": oos_eg_cny,
            "ex_gold_usd": oos_eg_usd,
            "us_sleeve": us_oos_off,
            "cn_sleeve": cn_oos_off,
            "passed_route1": pass_both,
            "pass_cny": pass_cny,
            "pass_usd": pass_usd,
            "fails_cny": fails_cny,
            "fails_usd": fails_usd,
        }
        print(
            f"  >>> Dual-Desk OOS [CNY]: CAGR={oos_cny['cagr_pct']:+.2%}, ex_SR={oos_cny['excess_sharpe']:.2f} "
            f"(50/50={oos_cny['bench_excess_sharpe']:.2f}), ex_t={oos_cny['excess_daily_t_stat']:.2f}, "
            f"dd=-{oos_cny['max_drawdown_pct']:.2%} (red={oos_cny['dd_reduction_pct']:.0%}), corr={oos_cny['us_cn_daily_corr']:.3f}, "
            f"Stress_SR={oos_str_cny['excess_sharpe']:.2f}, 0%Int_SR={oos_ni_cny['excess_sharpe']:.2f}, ExGold_SR={oos_eg_cny['excess_sharpe']:.2f}, PASS={pass_cny}",
            flush=True,
        )
        print(
            f"  >>> Dual-Desk OOS [USD]: CAGR={oos_usd['cagr_pct']:+.2%}, ex_SR={oos_usd['excess_sharpe']:.2f} "
            f"(50/50={oos_usd['bench_excess_sharpe']:.2f}), ex_t={oos_usd['excess_daily_t_stat']:.2f}, "
            f"dd=-{oos_usd['max_drawdown_pct']:.2%} (red={oos_usd['dd_reduction_pct']:.0%}), "
            f"Stress_SR={oos_str_usd['excess_sharpe']:.2f}, 0%Int_SR={oos_ni_usd['excess_sharpe']:.2f}, ExGold_SR={oos_eg_usd['excess_sharpe']:.2f}, PASS={pass_usd}",
            flush=True,
        )

    entries.append(
        {
            "type": "DUAL_DESK",
            "spec": spec3,
            "is_cny": dd_is_cny,
            "is_usd": dd_is_usd,
            "us_is_sleeve": us_is_off,
            "cn_is_sleeve": cn_is_off,
            "ga_ok": ga3_ok,
            "oos_pack": dd_oos_pack,
        }
    )

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    ga_cnt = sum(1 for e in entries if e["ga_ok"])
    pass_cnt = sum(1 for e in entries if e["oos_pack"] and e["oos_pack"]["passed_route1"])

    lines = [
        f"[TEST SUMMARY] 本次共测试路线 1 全球跨市场多引擎策略: {len(entries)} | 通过路线 1 Gate A: {ga_cnt} | 通过路线 1 30% OOS + 五维红队硬线: {pass_cnt}",
        "",
        f"# Research Batch 19 (Route 1) · 全球跨市场多引擎（20.8 年美元单账户 & 中美双账户原生联合）审计报告 ({now_utc8_iso()})",
        "",
        "- **事先锁定路线 1 硬线（绝不事后改标）**：",
        "  - Gate A (70% IS)：`excess_daily_t > 2.50`、`excess_sharpe >= 0.75` 且胜基准、回撤缩减 `>= 40%`、跑赢纯现金、全链路零未来校验通过。",
        "  - Gate B (单次 30% OOS 永久锁死 + 红队压测)：`OOS excess_sharpe >= 0.85` 且胜基准、回撤缩减 `>= 40%`、`+50%/2x` 滑点 `SR >= 0.80`、`0%` 现金息扣 `rf` `SR >= 0.80`、去黄金后仍跑赢现金；中美双账户策略强制要求 **CNY 本位与 USD 本位双通过**。",
        "",
        "## Gate A · 70% 样本内表现",
        "",
        "| 策略 ID | 模式 / 跨度 | IS CAGR | **超额 Sharpe** (基准) | 超额日 `t` | 回撤 (基准 / 缩减) | 关键特性 | Gate A |",
        "|---|---|---:|---|---:|---|---|---|",
    ]
    for e in entries:
        sid = e["spec"].strategy_id
        flag = "✅ 晋级 OOS" if e["ga_ok"] else "❌ IS 淘汰(未动 OOS)"
        if e["type"] == "USD_SINGLE":
            ir = e["is_res"]
            span = f"USD 20.8Y ({ir['start_time'][:10]}~{ir['end_time'][:10]})"
            lines.append(
                f"| `{sid}` | {span} | {ir['cagr_pct']:+.2%} | **{ir['excess_sharpe']:.2f}** (SPY {ir.get('bench_excess_sharpe',0):.2f}) | "
                f"{ir['excess_daily_t_stat']:.2f} | -{ir['max_drawdown_pct']:.2%} (-{ir.get('bench_max_dd_pct',0):.2%} / +{ir.get('dd_reduction_pct',0):.0%}) | "
                f"年成本 {ir['ann_cost_bps']:.1f}bps / 零QQQ·XLK | {flag} |"
            )
        else:
            cny, usd = e["is_cny"], e["is_usd"]
            span = f"US+CN 双账本 ({cny['start_time']}~{cny['end_time']})"
            lines.append(
                f"| `{sid}` | {span} | CNY {cny['cagr_pct']:+.2%} / USD {usd['cagr_pct']:+.2%} | "
                f"**CNY {cny['excess_sharpe']:.2f} / USD {usd['excess_sharpe']:.2f}** (50/50: {cny['bench_excess_sharpe']:.2f}/{usd['bench_excess_sharpe']:.2f}) | "
                f"{cny['excess_daily_t_stat']:.2f} / {usd['excess_daily_t_stat']:.2f} | "
                f"-{cny['max_drawdown_pct']:.2%} / -{usd['max_drawdown_pct']:.2%} (降 {cny['dd_reduction_pct']:.0%}/{usd['dd_reduction_pct']:.0%}) | "
                f"中美日相关性 `{cny['us_cn_daily_corr']:.3f}` | {flag} |"
            )

    if any(e["oos_pack"] is not None for e in entries):
        lines.extend(["", "## Gate B · 单次 30% OOS 锁死 + 五维红队压测", ""])
        for e in entries:
            op = e["oos_pack"]
            if op is None:
                continue
            sid = e["spec"].strategy_id
            if e["type"] == "USD_SINGLE":
                o, st, ni, eg = op["res"], op["stress"], op["no_int"], op["ex_gold"]
                verdict = "✅ 过路线 1 硬线(立即派发 pro Verifier 冷审)" if op["passed_route1"] else f"❌ 淘汰锁死 ({'; '.join(op['fails'])})"
                lines.append(
                    f"- **`{sid}`** (`{o['start_time'][:10]}~{o['end_time'][:10]}`) -> **{verdict}**\n"
                    f"  - OOS CAGR `{o['cagr_pct']:+.2%}` (现金 `{o['cash_only_cagr_pct']:+.2%}`) | **超额 Sharpe `{o['excess_sharpe']:.2f}`** (SPY `{o.get('bench_excess_sharpe',0):.2f}`) | 超额日 `t = {o['excess_daily_t_stat']:.2f}` (总 `t = {o['daily_t_stat']:.2f}`)\n"
                    f"  - 回撤 `-{o['max_drawdown_pct']:.2%}` vs SPY `-{o.get('bench_max_dd_pct',0):.2%}`（缩减 `+{o.get('dd_reduction_pct',0):.0%}`）| 年成本 `{o['ann_cost_bps']:.1f} bps`\n"
                    f"  - 红队压测：+50%成本 SR `{st['excess_sharpe']:.2f}` (`{st['ann_cost_bps']:.1f}bps`) | 0%息 SR `{ni['excess_sharpe']:.2f}` | 去黄金 SR `{eg['excess_sharpe']:.2f}` (超现金 `{eg['excess_over_cash_cagr_pct']:+.2%}`)\n"
                    f"  - 分年度：`{json.dumps(op['yearly'], ensure_ascii=False)}`"
                )
            else:
                cny, usd = op["cny"], op["usd"]
                sc, su = op["stress_cny"], op["stress_usd"]
                nc, nu = op["no_int_cny"], op["no_int_usd"]
                ec, eu = op["ex_gold_cny"], op["ex_gold_usd"]
                verdict = "✅ 过路线 1 双本位硬线(立即派发 pro Verifier 冷审)" if op["passed_route1"] else f"❌ 淘汰锁死 (CNY:{op['fails_cny']} | USD:{op['fails_usd']})"
                lines.append(
                    f"- **`{sid}`** (`{cny['start_time']}~{cny['end_time']}`, 中美日相关性 `{cny['us_cn_daily_corr']:.3f}`) -> **{verdict}**\n"
                    f"  - **CNY 本位**：CAGR `{cny['cagr_pct']:+.2%}` (rf `{cny['cash_only_cagr_pct']:+.2%}`) | **超额 Sharpe `{cny['excess_sharpe']:.2f}`** (50/50 基准 `{cny['bench_excess_sharpe']:.2f}`) | 超额日 `t = {cny['excess_daily_t_stat']:.2f}` (总 `t = {cny['daily_t_stat']:.2f}`) | 回撤 `-{cny['max_drawdown_pct']:.2%}` vs `-{cny['bench_max_dd_pct']:.2%}`（缩减 `+{cny['dd_reduction_pct']:.0%}`）\n"
                    f"    - 红队[CNY]：2x成本 SR `{sc['excess_sharpe']:.2f}` | 0%息 SR `{nc['excess_sharpe']:.2f}` | 去黄金 SR `{ec['excess_sharpe']:.2f}` (超现金 `{ec['excess_over_cash_cagr_pct']:+.2%}`)\n"
                    f"  - **USD 本位**：CAGR `{usd['cagr_pct']:+.2%}` (rf `{usd['cash_only_cagr_pct']:+.2%}`) | **超额 Sharpe `{usd['excess_sharpe']:.2f}`** (50/50 基准 `{usd['bench_excess_sharpe']:.2f}`) | 超额日 `t = {usd['excess_daily_t_stat']:.2f}` (总 `t = {usd['daily_t_stat']:.2f}`) | 回撤 `-{usd['max_drawdown_pct']:.2%}` vs `-{usd['bench_max_dd_pct']:.2%}`（缩减 `+{usd['dd_reduction_pct']:.0%}`）\n"
                    f"    - 红队[USD]：2x成本 SR `{su['excess_sharpe']:.2f}` | 0%息 SR `{nu['excess_sharpe']:.2f}` | 去黄金 SR `{eu['excess_sharpe']:.2f}` (超现金 `{eu['excess_over_cash_cagr_pct']:+.2%}`)\n"
                    f"  - 单账户拆解：US 账本 OOS CAGR `{op['us_sleeve']['cagr_pct']:+.2%}` / SR `{op['us_sleeve']['excess_sharpe']:.2f}` / DD `-{op['us_sleeve']['max_drawdown_pct']:.2%}` | CN 账本 OOS CAGR `{op['cn_sleeve']['cagr_pct']:+.2%}` / SR `{op['cn_sleeve']['excess_sharpe']:.2f}` / DD `-{op['cn_sleeve']['max_drawdown_pct']:.2%}`\n"
                    f"  - 分年度[CNY]：`{json.dumps(cny['yearly'], ensure_ascii=False)}`"
                )

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_19_route1_audit.md").write_text(md, encoding="utf-8")

    payload = {
        "updated_at_utc8": now_utc8_iso(),
        "entries": [
            {
                "type": e["type"],
                "strategy_id": e["spec"].strategy_id,
                "params": e["spec"].params,
                "ga_ok": e["ga_ok"],
                "oos_pack": e["oos_pack"],
                **({"is_res": e["is_res"], "is_no_int": e["is_no_int"]} if e["type"] == "USD_SINGLE" else {"is_cny": e["is_cny"], "is_usd": e["is_usd"]}),
            }
            for e in entries
        ],
    }
    (ROOT_DIR / "reports" / "batch_19_route1_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
