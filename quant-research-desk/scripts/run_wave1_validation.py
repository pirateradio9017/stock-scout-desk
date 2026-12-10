"""Wave 1 Empirical OOS Validation & Crisis Stress Test Runner (#55 HRP, #51 Vol Target, #52 TIPP-CPPI).

Runs strictly causal (Bar N close -> Bar N+1 open) 70% IS / 30% OOS portfolio backtests
on local US (20Y+) and CN (8Y+) ETF universes (ZERO touch to `data/raw/`), comparing:
  1. #49 Equal Weight (1/N) Null Benchmark
  2. Legacy Stepwise Corr >= 0.75 (0.68x penalty) Allocator
  3. #55 HRP (Ward Linkage, 60D EWMA)
  4. #55 HRP (Single Linkage, 60D EWMA)
  5. #55 HRP (Ward) + #51 No-Leverage Volatility Targeting (L_max <= 1.0)

Also runs:
  - Strict causal prefix-truncation check (proving zero lookahead in HRP & Vol Targeting)
  - #52 TIPP-CPPI Crisis Stress Test across 2008 GFC, 2020-03 COVID, 2022 Bear, 2015 CN Crash
    and 1,000-path Block-Bootstrap extreme drawdown simulation (measuring 30% kill-switch breach reduction).

Saves structured results to `reports/wave1_validation_report.json`.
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
SCOUT_DIR = ROOT_DIR.parent / "stock-scout-desk"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (str(ROOT_DIR), str(ROOT_DIR / "scripts"), str(SCOUT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.hrp_allocator import compute_hrp_portfolio_weights  # noqa: E402
from desk.backtester import (  # noqa: E402
    _split_frames_chronological,
    simulate_weight_rebalance_split,
)
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from risk_gate import compute_tipp_cppi_scale  # noqa: E402
from run_phase1_benchmarks import (  # noqa: E402
    build_equal_weight_1n_weights,
    load_etf_frames,
)


def _legacy_corr_step_weights_at(ret_slice: pd.DataFrame, syms: list[str], threshold: float = 0.75) -> dict[str, float]:
    """Replicate Stock Scout Desk's legacy sequential 20D corr >= 0.75 -> 0.68x penalty rule."""
    if len(syms) == 0:
        return {}
    if len(syms) == 1 or len(ret_slice) < 12:
        return {s: 1.0 / len(syms) for s in syms}
    tail20 = ret_slice[syms].iloc[-20:]
    corr = tail20.corr().fillna(0.0)
    raw_w: dict[str, float] = {}
    selected: list[str] = []
    for s in syms:
        w = 1.0
        for prev in selected:
            if float(corr.loc[s, prev]) >= threshold:
                w = 0.68
                break
        raw_w[s] = w
        selected.append(s)
    tot = sum(raw_w.values()) or 1.0
    return {s: v / tot for s, v in raw_w.items()}


def build_causal_allocator_weights(
    frames: dict[str, pd.DataFrame],
    *,
    market: MarketType,
    mode: str,
    rebalance_every: int = 20,
    window: int = 60,
    target_vol_ann: float | None = None,
) -> pd.DataFrame:
    """Build strictly bar-t causal target weights for a given portfolio allocator mode."""
    closes = {
        sym: df.set_index("timestamp")["close"].astype(float)
        for sym, df in frames.items()
        if df is not None and not df.empty
    }
    panel = pd.DataFrame(closes).sort_index()
    ret_panel = np.log(panel / panel.shift(1)).replace([np.inf, -np.inf], np.nan)
    cols = list(panel.columns)
    dates = panel.index
    w_mat = np.zeros((len(dates), len(cols)), dtype=float)
    last_w = np.zeros(len(cols), dtype=float)
    eff_tv = target_vol_ann if target_vol_ann is not None else (0.15 if market == "US" else 0.18)

    for i, ts in enumerate(dates):
        if i < window + 1:
            continue
        if i % rebalance_every != 0 and np.sum(last_w) > 0:
            w_mat[i] = last_w
            continue

        # Strictly use history <= ts (index 0..i inclusive; backtester executes at bar i+1 open)
        hist_close = panel.iloc[: i + 1]
        hist_ret = ret_panel.iloc[: i + 1]
        active_syms = [
            s for s in cols
            if pd.notna(hist_close[s].iloc[-1]) and int(hist_ret[s].iloc[-window:].notna().sum()) >= 30
        ]
        if len(active_syms) < 2:
            w_mat[i] = last_w
            continue

        sub_ret = hist_ret[active_syms].iloc[-window:].dropna(how="any")
        if len(sub_ret) < 25:
            w_mat[i] = last_w
            continue

        if mode == "legacy_corr75":
            w_dict = _legacy_corr_step_weights_at(sub_ret, active_syms)
            scale = 1.0
        else:
            # Build lightweight causal slice frames for hrp_allocator
            slice_frames = {
                s: pd.DataFrame({"date_str": hist_close.index[-window - 2 :].strftime("%Y-%m-%d"), "close": hist_close[s].iloc[-window - 2 :].to_numpy()})
                for s in active_syms
            }
            link = "single" if "single" in mode else "ward"
            res = compute_hrp_portfolio_weights(
                active_syms,
                slice_frames,
                market=market,
                window=window,
                linkage_method=link,
                apply_conviction_tilt=False,
                target_vol_ann=eff_tv,
                max_leverage=1.0,
            )
            w_dict = res["hrp_base_weights"]
            scale = min(1.0, float(res["vol_target_scalar"])) if "vol_target" in mode else 1.0

        row_w = np.zeros(len(cols), dtype=float)
        for j, s in enumerate(cols):
            if s in w_dict:
                row_w[j] = float(w_dict[s]) * scale
        last_w = row_w
        w_mat[i] = row_w

    return pd.DataFrame(w_mat, index=dates, columns=cols)


def verify_zero_lookahead(frames: dict[str, pd.DataFrame], market: MarketType) -> bool:
    """Assert truncated-prefix weights match full-series weights at cutoff date bit-for-bit."""
    full_w = build_causal_allocator_weights(frames, market=market, mode="hrp_ward_vol_target", rebalance_every=20)
    if len(full_w) < 200:
        return False
    cut_idx = len(full_w) // 2
    cut_ts = full_w.index[cut_idx]
    trunc_frames = {
        sym: df.loc[pd.to_datetime(df["timestamp"]) <= cut_ts].reset_index(drop=True)
        for sym, df in frames.items()
    }
    trunc_w = build_causal_allocator_weights(trunc_frames, market=market, mode="hrp_ward_vol_target", rebalance_every=20)
    diff = np.nanmax(np.abs(full_w.loc[cut_ts].to_numpy() - trunc_w.loc[cut_ts].to_numpy()))
    return bool(math.isfinite(diff) and diff < 1e-9)


def run_tipp_cppi_stress_tests(
    us_frames: dict[str, pd.DataFrame],
    cn_frames: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Validate #52 TIPP-CPPI across historical crashes and 1,000-path Block-Bootstrap stress."""

    def _sim_equity_curve(rets: np.ndarray, *, use_cppi: bool, multiplier: float = 2.5) -> dict[str, Any]:
        eq = 1.0
        peak = 1.0
        max_dd = 0.0
        hit_30 = False
        halted = False
        for r in rets:
            if halted:
                continue
            dd = max(0.0, 1.0 - eq / peak)
            if dd >= 0.30:
                hit_30 = True
                halted = True
                continue
            if use_cppi:
                info = compute_tipp_cppi_scale(dd, 0.30, multiplier=multiplier, exempt_dd_pct=0.05)
                expo = 0.0 if info["cash_lock"] else float(info["scale"])
            else:
                expo = 1.0
            eq *= max(0.0, 1.0 + expo * float(r))
            peak = max(peak, eq)
            cur_dd = max(0.0, 1.0 - eq / peak)
            max_dd = max(max_dd, cur_dd)
            if cur_dd >= 0.30:
                hit_30 = True
                halted = True
        return {
            "final_equity": round(eq, 4),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "breached_30_halt": hit_30,
        }

    windows = [
        ("2008_GFC_SPY", us_frames.get("SPY"), "2007-10-01", "2009-06-30"),
        ("2020_COVID_SPY", us_frames.get("SPY"), "2020-01-15", "2020-06-30"),
        ("2022_BEAR_QQQ", us_frames.get("QQQ"), "2021-11-15", "2022-12-31"),
        ("2015_CN_CRASH_300", cn_frames.get("510300.SH"), "2015-05-01", "2016-03-01"),
    ]
    crisis_results: dict[str, Any] = {}
    for label, df, start_s, end_s in windows:
        if df is None or df.empty:
            continue
        ts = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        sub = df.loc[(ts >= pd.Timestamp(start_s)) & (ts <= pd.Timestamp(end_s))].copy()
        if len(sub) < 20:
            continue
        rets = sub["close"].astype(float).pct_change().dropna().to_numpy(dtype=float)
        crisis_results[label] = {
            "days": int(len(rets)),
            "unprotected_100pct": _sim_equity_curve(rets, use_cppi=False),
            "tipp_cppi_m2_5": _sim_equity_curve(rets, use_cppi=True, multiplier=2.5),
            "tipp_cppi_m3_0": _sim_equity_curve(rets, use_cppi=True, multiplier=3.0),
        }

    # 1,000-path Block-Bootstrap stress test (block=10 trading days, horizon=252 days)
    spy = us_frames.get("SPY")
    boot_summary: dict[str, Any] = {}
    if spy is not None and len(spy) > 500:
        rets_all = spy["close"].astype(float).pct_change().dropna().to_numpy(dtype=float)
        # Focus on stressed / full distribution with 1.5x beta equity proxy (simulating concentrated 3-stock equity book)
        book_rets = np.clip(rets_all * 1.5, -0.25, 0.25)
        rng = np.random.default_rng(20261206)
        block = 10
        n_paths = 1000
        horizon = 252
        raw_breaches = 0
        cppi_breaches = 0
        raw_dds: list[float] = []
        cppi_dds: list[float] = []
        max_start = len(book_rets) - block
        for _ in range(n_paths):
            starts = rng.integers(0, max_start, size=(horizon // block) + 1)
            path = np.concatenate([book_rets[s : s + block] for s in starts])[:horizon]
            r0 = _sim_equity_curve(path, use_cppi=False)
            r1 = _sim_equity_curve(path, use_cppi=True, multiplier=2.5)
            raw_breaches += int(r0["breached_30_halt"])
            cppi_breaches += int(r1["breached_30_halt"])
            raw_dds.append(r0["max_drawdown_pct"])
            cppi_dds.append(r1["max_drawdown_pct"])
        boot_summary = {
            "paths": n_paths,
            "horizon_days": horizon,
            "unprotected_breach_30_rate_pct": round(raw_breaches / n_paths * 100.0, 2),
            "tipp_cppi_breach_30_rate_pct": round(cppi_breaches / n_paths * 100.0, 2),
            "breach_reduction_pct": round(
                (1.0 - cppi_breaches / max(1, raw_breaches)) * 100.0, 1
            ) if raw_breaches > 0 else 100.0,
            "unprotected_p95_max_dd_pct": round(float(np.percentile(raw_dds, 95)), 2),
            "tipp_cppi_p95_max_dd_pct": round(float(np.percentile(cppi_dds, 95)), 2),
        }

    return {"historical_crises": crisis_results, "block_bootstrap_1000": boot_summary}


def _extract_metrics(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in (
        "start_time",
        "end_time",
        "days",
        "cagr_pct",
        "ann_vol_pct",
        "sharpe",
        "max_drawdown_pct",
        "calmar",
        "daily_t_stat",
        "ann_turnover_pct",
        "ann_cost_bps",
        "avg_cash_weight_pct",
    ):
        if k in res:
            v = res[k]
            out[k] = round(float(v), 4) if isinstance(v, (int, float)) else v
    return out


def main() -> int:
    us_frames, us_etf_map = load_etf_frames("US")
    cn_frames, cn_etf_map = load_etf_frames("CN")
    bond_syms = {"IEF", "TLT", "511010.SH", "511260.SH"}
    us_eq_frames = {k: v for k, v in us_frames.items() if k not in bond_syms}
    cn_eq_frames = {k: v for k, v in cn_frames.items() if k not in bond_syms}

    us_causal_ok = verify_zero_lookahead(us_eq_frames, "US")
    cn_causal_ok = verify_zero_lookahead(cn_eq_frames, "CN")

    variants = [
        "equal_weight_1n",
        "legacy_corr75",
        "hrp_ward",
        "hrp_single",
        "hrp_ward_vol_target",
    ]
    markets_out: dict[str, Any] = {}
    passed_count = 0
    total_tested = 0

    baskets = (
        ("US_EQUITY_SECTOR", "US", us_eq_frames, us_etf_map, "SPY"),
        ("CN_EQUITY_SECTOR", "CN", cn_eq_frames, cn_etf_map, "510300.SH"),
        ("US_CROSS_ASSET", "US", us_frames, us_etf_map, "SPY"),
        ("CN_CROSS_ASSET", "CN", cn_frames, cn_etf_map, "510300.SH"),
    )
    for basket_key, mkt, frames, etf_map, bench in baskets:
        is_frames, oos_frames = _split_frames_chronological(frames, 0.70)
        mkt_res: dict[str, Any] = {
            "market": mkt,
            "universe_count": len(frames),
            "causal_truncation_verified": us_causal_ok if mkt == "US" else cn_causal_ok,
            "variants": {},
        }
        for v in variants:
            if v == "equal_weight_1n":
                w_all = build_equal_weight_1n_weights(frames)
            else:
                w_all = build_causal_allocator_weights(frames, market=mkt, mode=v, rebalance_every=20)
            is_r = simulate_weight_rebalance_split(
                is_frames,
                w_all,
                market=mkt,
                split_name=f"{basket_key}_{v}_IS",
                is_etf_map=etf_map,
                rebalance_every_n_days=20,
                benchmark_symbol=bench,
                drift_threshold=0.05,
            )
            oos_r = simulate_weight_rebalance_split(
                oos_frames,
                w_all,
                market=mkt,
                split_name=f"{basket_key}_{v}_OOS",
                is_etf_map=etf_map,
                rebalance_every_n_days=20,
                benchmark_symbol=bench,
                drift_threshold=0.05,
            )
            mkt_res["variants"][v] = {
                "in_sample_70": _extract_metrics(is_r),
                "out_of_sample_30": _extract_metrics(oos_r),
            }

        oos_1n = mkt_res["variants"]["equal_weight_1n"]["out_of_sample_30"]
        oos_leg = mkt_res["variants"]["legacy_corr75"]["out_of_sample_30"]
        for cand in ("hrp_ward", "hrp_single", "hrp_ward_vol_target"):
            total_tested += 1
            c_oos = mkt_res["variants"][cand]["out_of_sample_30"]
            beats_vol = c_oos["ann_vol_pct"] < oos_1n["ann_vol_pct"] and c_oos["ann_vol_pct"] < oos_leg["ann_vol_pct"]
            beats_dd = c_oos["max_drawdown_pct"] < oos_1n["max_drawdown_pct"] and c_oos["max_drawdown_pct"] < oos_leg["max_drawdown_pct"]
            # Strict Verifier gate: risk reduction MUST NOT come at the cost of Sharpe/Calmar collapse!
            sharpe_ok = c_oos["sharpe"] >= 0.90 * oos_1n["sharpe"]
            calmar_ok = c_oos.get("calmar", 0.0) >= 0.90 * oos_1n.get("calmar", 0.0)
            ok = bool(beats_vol and beats_dd and (sharpe_ok or calmar_ok))
            mkt_res["variants"][cand]["wave1_oos_pass"] = ok
            if ok:
                passed_count += 1
        markets_out[basket_key] = mkt_res

    cppi_stress = run_tipp_cppi_stress_tests(us_frames, cn_frames)
    report = {
        "generated_at": now_utc8_iso(),
        "units_note": "Portfolio OOS fields (cagr_pct, ann_vol_pct, max_drawdown_pct, ann_turnover_pct) are decimal ratios (0.10 = 10%); tipp_cppi_stress_tests *_pct fields are percentage points (31.98 = 31.98%).",
        "multiple_testing_disclosure": f"本次共测试 {total_tested} 个组合优化变体（US/CN 纯权益板块池 + 跨资产池），同时满足 OOS 波动与最大回撤低于 1/N 及现行规则且 Sharpe/Calmar 未显著衰减（>= 90% 基准）通过 {passed_count} 个。",
        "zero_lookahead_verified": {"US": us_causal_ok, "CN": cn_causal_ok},
        "portfolio_oos_comparison": markets_out,
        "tipp_cppi_stress_tests": cppi_stress,
    }
    out_path = ROOT_DIR / "reports" / "wave1_validation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(report["multiple_testing_disclosure"])
    print(f"Zero-lookahead verified: US={us_causal_ok}, CN={cn_causal_ok}")
    for basket_key in markets_out:
        print(f"\n=== {basket_key} OOS (30%) Portfolio Allocator Comparison ===")
        for v in variants:
            m = markets_out[basket_key]["variants"][v]["out_of_sample_30"]
            tag = ""
            if "wave1_oos_pass" in markets_out[basket_key]["variants"][v]:
                tag = " [PASS]" if markets_out[basket_key]["variants"][v]["wave1_oos_pass"] else " [FAIL]"
            print(
                f"  {v:22s} | CAGR={m['cagr_pct']*100:+6.2f}% | Vol={m['ann_vol_pct']*100:5.2f}% | "
                f"Sharpe={m['sharpe']:+5.2f} | MaxDD={m['max_drawdown_pct']*100:5.2f}% | "
                f"Calmar={m.get('calmar', 0):+5.2f} | AnnTO={m.get('ann_turnover_pct', 0)*100:5.1f}% | "
                f"Cost={m.get('ann_cost_bps', 0):4.1f}bps{tag}"
            )
    print("\n=== #52 TIPP-CPPI Historical Crisis Stress Tests ===")
    for k, v in cppi_stress["historical_crises"].items():
        u = v["unprotected_100pct"]
        c25 = v["tipp_cppi_m2_5"]
        c30 = v["tipp_cppi_m3_0"]
        print(
            f"  {k:20s} | Unprot MaxDD={u['max_drawdown_pct']:5.2f}% (Halt={u['breached_30_halt']}) | "
            f"CPPI(m=2.5) MaxDD={c25['max_drawdown_pct']:5.2f}% (Halt={c25['breached_30_halt']}) | "
            f"CPPI(m=3.0) MaxDD={c30['max_drawdown_pct']:5.2f}% (Halt={c30['breached_30_halt']})"
        )
    print("\n=== #52 TIPP-CPPI 1,000-Path Block-Bootstrap ===")
    print(" ", json.dumps(cppi_stress["block_bootstrap_1000"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
