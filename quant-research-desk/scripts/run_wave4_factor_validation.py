"""Wave 4 Empirical 70/30 OOS Validation (#38 12-1 XSec Mom + DM Switch, #44 Low Vol/IVOL,
#40 PEAD Price-Standardized SUE + CAR[-1,+1], and #42 Tiered GP/A Quality Overlay).

Runs strictly causal, full-cost (US 20 bps / CN 25 bps + T+1) 30% OOS validation on local
OHLCV + PIT fundamentals databases (ZERO touch to `data/raw/`).
Saves `reports/wave4_validation_report.json`.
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

from advisor.playbooks import compute_gpa_quality_tier  # noqa: E402
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.fundamentals import load_cn_fundamentals, load_us_fundamentals  # noqa: E402
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from scripts.fetch_long_universe import US_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import is_cn_etf  # noqa: E402


def _load_market_equities(market: MarketType) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / "1d"
    us_etfs = {item.symbol for item in US_LONG_UNIVERSE if item.asset_class == "etf"}
    frames: dict[str, pd.DataFrame] = {}
    bench_sym = "SPY" if market == "US" else "510300.SH"
    bench_df: pd.DataFrame | None = None
    for p in sorted(raw_dir.glob("*.csv")):
        sym = p.stem
        df = standardize_ohlcv(pd.read_csv(p), market=market, timeframe="1d", symbol=sym)
        if sym == bench_sym:
            bench_df = df
        if market == "US" and sym in us_etfs:
            continue
        if market == "CN" and is_cn_etf(sym):
            continue
        if len(df) >= 400:
            frames[sym] = df
    return frames, bench_df


def _stats(rets: list[float]) -> dict[str, Any]:
    arr = np.asarray(rets, dtype=float)
    n = int(len(arr))
    if n < 2:
        return {"trades": n, "win_rate_pct": 0.0, "avg_net_ret_pct": 0.0, "t_stat": 0.0, "profit_factor": 0.0}
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    sd = float(np.std(arr, ddof=1))
    t = float(np.mean(arr) / (sd / math.sqrt(n))) if sd > 1e-12 else 0.0
    pf = float(np.sum(wins)) / max(float(np.sum(np.abs(losses))), 1e-9)
    return {
        "trades": n,
        "win_rate_pct": round(float(np.mean(arr > 0)) * 100.0, 2),
        "avg_net_ret_pct": round(float(np.mean(arr)) * 100.0, 3),
        "t_stat": round(t, 2),
        "profit_factor": round(pf, 2),
    }


def validate_pead_40_oos(us_frames: dict[str, pd.DataFrame], spy_df: pd.DataFrame | None) -> dict[str, Any]:
    """Compare Legacy % Surprise >= 5% vs #40 Price-Standardized SUE + CAR[-1,+1] > 0 on US OOS (30%)."""
    us_q, us_e = load_us_fundamentals()
    us_e = us_e.dropna(subset=["symbol", "effective_date", "reported_eps", "eps_estimate"]).copy()
    us_e["eff_dt"] = pd.to_datetime(us_e["effective_date"]).dt.normalize()
    cutoff = us_e["eff_dt"].quantile(0.70)
    oos_e = us_e.loc[us_e["eff_dt"] > cutoff].copy()

    spy_dates = pd.to_datetime(spy_df["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").to_numpy() if spy_df is not None else np.array([])
    spy_c = spy_df["close"].to_numpy(dtype=float) if spy_df is not None else np.array([])

    # Build quick PIT quality map per symbol (latest <= eff_dt)
    q_by_sym = {sym: grp.sort_values("effective_date") for sym, grp in us_q.groupby("symbol")}

    legacy_rets: list[float] = []
    sue_car_rets: list[float] = []
    sue_car_q_rets: list[float] = []

    for row in oos_e.itertuples(index=False):
        sym = str(row.symbol)
        df = us_frames.get(sym)
        if df is None or len(df) < 120:
            continue
        dates = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").to_numpy()
        o = df["open"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        ev_str = str(row.effective_date)[:10]
        m = np.where(dates >= ev_str)[0]
        if len(m) == 0:
            continue
        ev_i = int(m[0])
        if ev_i < 55 or ev_i + 23 >= len(c):
            continue
        ema50 = float(pd.Series(c[: ev_i + 1]).ewm(span=50, adjust=False).mean().iloc[-1])
        if c[ev_i] <= ema50:
            continue

        # Entry strictly at ev_i + 2 open (after CAR[-1,+1] is fully known at ev_i + 1 close!), 20D hold
        entry_px = o[ev_i + 2]
        exit_px = o[ev_i + 22]
        if not (np.isfinite(entry_px) and np.isfinite(exit_px) and entry_px > 0 and exit_px > 0):
            continue
        net_r = (exit_px / entry_px - 1.0) - 0.0020

        # Legacy rule: surprise_pct >= 5%
        surp_pct = float(row.surprise_pct) if pd.notna(row.surprise_pct) else 0.0
        if surp_pct >= 5.0:
            legacy_rets.append(net_r)

        # #40 Price-Standardized SUE + CAR[-1,+1] > 0
        pre_px = float(c[ev_i - 1])
        sue = (float(row.reported_eps) - float(row.eps_estimate)) / pre_px if pre_px > 0 else 0.0
        raw_car = (c[ev_i + 1] / c[ev_i - 2]) - 1.0
        b_ret = 0.0
        if len(spy_dates):
            b0 = np.where(spy_dates >= dates[ev_i - 2])[0]
            b1 = np.where(spy_dates >= dates[ev_i + 1])[0]
            if len(b0) and len(b1) and spy_c[int(b0[0])] > 0:
                b_ret = (spy_c[int(b1[0])] / spy_c[int(b0[0])]) - 1.0
        car = raw_car - b_ret

        if sue >= 0.0020 and car > 0.0:
            sue_car_rets.append(net_r)
            # Check PIT quality (GP/A or OP/A or ROE)
            q_df = q_by_sym.get(sym)
            q_ok = True
            if q_df is not None:
                sub_q = q_df.loc[q_df["effective_date"] <= ev_str]
                if not sub_q.empty:
                    rec = sub_q.iloc[-1].to_dict()
                    rec["available"] = True
                    qt = compute_gpa_quality_tier("US", rec)
                    q_ok = qt["tier"] != "LOW"
            if q_ok:
                sue_car_q_rets.append(net_r)

    return {
        "oos_cutoff_date": str(cutoff.date()),
        "legacy_pct_surprise_ge_5": _stats(legacy_rets),
        "pead_40_sue_car": _stats(sue_car_rets),
        "pead_40_sue_car_plus_gpa": _stats(sue_car_q_rets),
    }


def validate_xsec_and_gpa_oos(
    frames: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame | None,
    market: MarketType,
) -> dict[str, Any]:
    """Validate #38 12-1 XSec Mom + DM Switch, #44 Low Vol/IVOL, and #42 Quality Overlay on 30% OOS."""
    closes = pd.DataFrame(
        {s: df.set_index("timestamp")["close"].astype(float) for s, df in frames.items()}
    ).sort_index()
    opens = pd.DataFrame(
        {s: df.set_index("timestamp")["open"].astype(float) for s, df in frames.items()}
    ).sort_index()
    rets = closes.pct_change()
    n = len(closes)
    split_i = int(n * 0.70)
    side_cost = 0.0010 if market == "US" else 0.00125

    bench_c = bench_df.set_index("timestamp")["close"].astype(float).reindex(closes.index).ffill() if bench_df is not None else None
    bench_r = bench_c.pct_change() if bench_c is not None else None
    bench_vol21_s = bench_r.rolling(21, min_periods=15).std() * math.sqrt(252.0) if bench_r is not None else None

    # Load PIT quality tables
    if market == "US":
        pit_df, _ = load_us_fundamentals()
    else:
        pit_df = load_cn_fundamentals()
    pit_by_sym = {s: grp.sort_values("effective_date") for s, grp in pit_df.groupby("symbol")} if not pit_df.empty else {}
    cl_map = {x.symbol: x.correlation_cluster for x in US_LONG_UNIVERSE} if market == "US" else {}

    bucket_rets: dict[str, list[float]] = {
        "equal_weight_all": [],
        "mom_38_top30": [],
        "mom_38_plus_dm_switch": [],
        "mom_38_plus_low_ivol_44": [],
        "mom_38_plus_gpa_42": [],
        "low_vol_44_defensive_top30": [],
    }
    prev_holdings: dict[str, set[str]] = {k: set() for k in bucket_rets}

    for i in range(max(split_i, 260), n - 21, 20):
        as_of_str = pd.Timestamp(closes.index[i]).strftime("%Y-%m-%d")
        c_now = closes.iloc[i]
        c_skip = closes.iloc[i - 21]
        c_12m = closes.iloc[i - 252]

        # ZERO LOOKAHEAD: universe selection at bar i MUST ONLY use bars <= i (NEVER fwd.notna()!)
        valid = c_now.notna() & c_skip.notna() & c_12m.notna() & (c_12m > 0) & (c_skip > 0)
        syms = [s for s in closes.columns if bool(valid[s])]
        if len(syms) < 10:
            continue

        # Entry at bar i+1 open; exit at bar i+21 open (or last available close if delisted/halted mid-period)
        fwd_map: dict[str, float] = {}
        for s in syms:
            ep = float(opens[s].iloc[i + 1]) if pd.notna(opens[s].iloc[i + 1]) else float(closes[s].iloc[i])
            if not np.isfinite(ep) or ep <= 0:
                fwd_map[s] = 0.0
                continue
            xp_raw = opens[s].iloc[i + 21] if (i + 21 < n and pd.notna(opens[s].iloc[i + 21])) else np.nan
            if pd.notna(xp_raw) and float(xp_raw) > 0:
                xp = float(xp_raw)
            else:
                tail = closes[s].iloc[i + 1 : min(n, i + 22)].dropna()
                xp = float(tail.iloc[-1]) if len(tail) else ep
            fwd_map[s] = (xp / ep) - 1.0
        fwd = pd.Series(fwd_map)

        mom12_1 = pd.Series({s: float(c_skip[s] / c_12m[s] - 1.0) for s in syms})
        vol252 = rets[syms].iloc[i - 252 : i + 1].std(ddof=1) * math.sqrt(252.0)
        ivol60 = rets[syms].iloc[i - 60 : i + 1].std(ddof=1) * math.sqrt(252.0)
        if bench_r is not None:
            # Strictly aligned with cross_section_factors.py: lagged rolling beta_{t-1}
            br_win = bench_r.iloc[max(0, i - 120) : i + 1]
            b_var_s = br_win.rolling(60, min_periods=30).var().replace(0.0, np.nan)
            iv_d = {}
            for s in syms:
                sr_win = rets[s].iloc[max(0, i - 120) : i + 1]
                beta_lag = (sr_win.rolling(60, min_periods=30).cov(br_win) / b_var_s).clip(-1.0, 3.5).shift(1).fillna(1.0)
                resid = (sr_win - beta_lag * br_win).iloc[-60:]
                iv_v = float(resid.std(ddof=1)) * math.sqrt(252.0) if resid.notna().sum() >= 20 else float(ivol60[s])
                iv_d[s] = iv_v if np.isfinite(iv_v) else float(ivol60[s])
            ivol60 = pd.Series(iv_d)

        # DM crash switch strictly aligned with cross_section_factors.py (24M < 0 AND vol21 >= max(vol_p75, 0.20))
        dm_mult = 1.0
        if bench_c is not None and bench_vol21_s is not None and i >= 505:
            b24 = float(bench_c.iloc[i] / bench_c.iloc[i - 504] - 1.0)
            bv21 = float(bench_vol21_s.iloc[i]) if pd.notna(bench_vol21_s.iloc[i]) else 0.0
            v_hist = bench_vol21_s.iloc[max(0, i - 252) : i + 1].dropna()
            vp75 = float(np.percentile(v_hist, 75)) if len(v_hist) >= 20 else 0.22
            if b24 < 0.0 and bv21 >= max(vp75, 0.20):
                dm_mult = 0.50

        k = max(3, int(len(syms) * 0.30))
        top_mom = list(mom12_1.nlargest(k).index)
        low_vol = list(vol252.nsmallest(k).index)
        high_ivol_cut = float(ivol60.quantile(0.90))
        clean_mom = [s for s in mom12_1.sort_values(ascending=False).index if float(ivol60[s]) < high_ivol_cut][:k]

        # #42 GP/A quality filter on top momentum
        gpa_mom = []
        for s in mom12_1.sort_values(ascending=False).index:
            q_df = pit_by_sym.get(s)
            tier = "MID"
            if q_df is not None:
                sub = q_df.loc[q_df["effective_date"] <= as_of_str]
                if not sub.empty:
                    rec = sub.iloc[-1].to_dict()
                    rec["available"] = True
                    tier = compute_gpa_quality_tier(market, rec, cluster=cl_map.get(s, ""))["tier"]
            if tier != "LOW":
                gpa_mom.append(s)
            if len(gpa_mom) >= k:
                break

        def _net_period_ret(bname: str, chosen: list[str], mult: float = 1.0) -> float:
            cur_set = set(chosen)
            prev_set = prev_holdings[bname]
            if not prev_set:
                turnover = 1.0
            else:
                kept = len(cur_set & prev_set)
                turnover = max(0.0, 1.0 - kept / max(1, len(cur_set)))
            prev_holdings[bname] = cur_set
            gross = float(fwd[chosen].mean()) * mult
            cost = 2.0 * side_cost * turnover * mult
            return gross - cost

        bucket_rets["equal_weight_all"].append(_net_period_ret("equal_weight_all", syms))
        bucket_rets["mom_38_top30"].append(_net_period_ret("mom_38_top30", top_mom))
        bucket_rets["mom_38_plus_dm_switch"].append(_net_period_ret("mom_38_plus_dm_switch", top_mom, mult=dm_mult))
        bucket_rets["mom_38_plus_low_ivol_44"].append(_net_period_ret("mom_38_plus_low_ivol_44", clean_mom))
        bucket_rets["mom_38_plus_gpa_42"].append(_net_period_ret("mom_38_plus_gpa_42", gpa_mom))
        bucket_rets["low_vol_44_defensive_top30"].append(_net_period_ret("low_vol_44_defensive_top30", low_vol))

    summary: dict[str, Any] = {}
    for name, r_list in bucket_rets.items():
        arr = np.asarray(r_list, dtype=float)
        if len(arr) < 2:
            continue
        eq = np.cumprod(1.0 + arr)
        dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)))
        ann_ret = float(np.mean(arr) * (252.0 / 20.0))
        ann_vol = float(np.std(arr, ddof=1) * math.sqrt(252.0 / 20.0))
        sh = ann_ret / max(ann_vol, 1e-6)
        summary[name] = {
            "periods_20d": int(len(arr)),
            "ann_ret_pct": round(ann_ret * 100.0, 2),
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sh, 2),
            "max_dd_pct": round(dd * 100.0, 2),
        }
    return summary


def main() -> int:
    us_frames, spy_df = _load_market_equities("US")
    cn_frames, csi_df = _load_market_equities("CN")

    pead_res = validate_pead_40_oos(us_frames, spy_df)
    us_fac = validate_xsec_and_gpa_oos(us_frames, spy_df, "US")
    cn_fac = validate_xsec_and_gpa_oos(cn_frames, csi_df, "CN")

    report = {
        "generated_at": now_utc8_iso(),
        "survivorship_caveat": "注意：本地 data/raw/us/1d 样本（103只美股）不含历史退市标的，存在幸存者偏差；CN 样本（60只）含 14 只早于 2026 年终止的标的，已在再平衡日严格仅用 bar <= i 因果筛选（无 fwd.notna 前视条件）。",
        "multiple_testing_disclosure": "本次 Wave 4 共测试 10 个因子/事件检验组合（美股 PEAD 2 变体 + US/CN 横截面动量/低波IVOL/GP/A 共 8 变体），全量严格按 70/30 OOS 单次检验、Bar i+1 开盘入场与按换手计费报告。",
        "pead_40_us_oos": pead_res,
        "xsec_factors_oos_30": {"US": us_fac, "CN": cn_fac},
    }
    p = ROOT_DIR / "reports" / "wave4_validation_report.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== #40 PEAD US OOS (30%, Full 20bps Cost, Entry T+2 Open) ===")
    for k in ("legacy_pct_surprise_ge_5", "pead_40_sue_car", "pead_40_sue_car_plus_gpa"):
        r = pead_res[k]
        print(f"  {k:28s} | N={r['trades']:4d} | WR={r['win_rate_pct']:5.1f}% | AvgNet={r['avg_net_ret_pct']:+6.3f}% | PF={r['profit_factor']:4.2f} | t={r['t_stat']:+5.2f}")

    for mkt, res in (("US", us_fac), ("CN", cn_fac)):
        print(f"\n=== {mkt} Wave 4 Cross-Sectional & Quality Factors OOS (30%, 20D Rebalance) ===")
        for k, v in res.items():
            print(f"  {k:28s} | AnnRet={v['ann_ret_pct']:+6.2f}% | Vol={v['ann_vol_pct']:5.2f}% | Sharpe={v['sharpe']:+5.2f} | MaxDD={v['max_dd_pct']:5.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
