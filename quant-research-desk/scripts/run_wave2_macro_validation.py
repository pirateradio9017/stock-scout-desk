"""Wave 2 Empirical OOS & Crisis-Window Validation (#74 VIX/VIX3M, #46 GEM 2022-Safe, #29 ETF TSMOM).

Runs strictly causal (Bar N close -> Bar N+1 open, full friction) validation on local historical
databases (ZERO touch to `data/raw/`):
1. #74 VIX/VIX3M Term Structure Crisis Audit across 2018-02, 2020-03, 2022, 2024-08 (via us_macro_1d.csv).
2. #46 Dual Momentum GEM (2022 Inflation-Safe: SPY/EFA/IEF/GLD + Cash) vs #50 60/40 on 70% IS / 30% OOS.
3. #29 ETF Composite TSMOM Bear-Gate vs Buy-and-Hold 1/N on US & CN ETF pools (focusing on 2022 & OOS 30%).

Saves structured results to `reports/wave2_validation_report.json`.
"""

from __future__ import annotations

import json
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
    _split_frames_chronological,
    simulate_weight_rebalance_split,
)
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from scripts.run_phase1_benchmarks import (  # noqa: E402
    build_equal_weight_1n_weights,
    build_sixty_forty_weights,
    load_etf_frames,
)


def validate_vix_74_crisis_windows(us_frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Audit #74 VIX/VIX3M inversion (>=1.00 amber / >=1.05 red) hit-rate & drawdown shield on 4 crises."""
    macro = pd.read_csv(ROOT_DIR / "data" / "factors" / "us_macro_1d.csv")
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.dropna(subset=["vix", "vix3m"]).sort_values("date").reset_index(drop=True)
    macro["ratio"] = macro["vix"] / macro["vix3m"].replace(0.0, np.nan)

    spy = us_frames["SPY"].copy()
    spy["date"] = pd.to_datetime(spy["timestamp"]).dt.tz_localize(None).dt.normalize()
    spy["ret"] = spy["close"].astype(float).pct_change()
    merged = pd.merge(spy[["date", "close", "ret"]], macro[["date", "vix", "vix3m", "ratio"]], on="date", how="inner")
    # Strictly t-1 causal signal applied to bar t return
    merged["ratio_lag"] = merged["ratio"].shift(1)
    merged["vix_lag"] = merged["vix"].shift(1)
    merged["expo"] = np.where(
        (merged["ratio_lag"] >= 1.05) | (merged["vix_lag"] >= 28.0),
        0.30,
        np.where((merged["ratio_lag"] >= 1.00) | (merged["vix_lag"] >= 22.0), 0.50, 1.0),
    )

    crises = [
        ("2018_02_VOLMAGEDDON", "2018-01-15", "2018-04-30"),
        ("2020_03_COVID", "2020-02-01", "2020-05-31"),
        ("2022_INFLATION_BEAR", "2022-01-01", "2022-12-31"),
        ("2024_08_YEN_UNWIND", "2024-07-15", "2024-09-15"),
    ]
    out: dict[str, Any] = {}
    for name, s_d, e_d in crises:
        sub = merged.loc[(merged["date"] >= pd.Timestamp(s_d)) & (merged["date"] <= pd.Timestamp(e_d))].dropna(subset=["ret"]).copy()
        if sub.empty:
            continue
        r_raw = sub["ret"].to_numpy(dtype=float)
        expo_arr = sub["expo"].to_numpy(dtype=float)
        # Deduct realistic US 10 bps per side cost on exposure turnover |delta_expo|
        delta_expo = np.abs(np.diff(expo_arr, prepend=1.0))
        r_sh = r_raw * expo_arr - delta_expo * 0.0010
        eq_raw = np.cumprod(1.0 + r_raw)
        eq_sh = np.cumprod(1.0 + r_sh)
        dd_raw = float(np.max(1.0 - eq_raw / np.maximum.accumulate(eq_raw)))
        dd_sh = float(np.max(1.0 - eq_sh / np.maximum.accumulate(eq_sh)))
        inv_days = int((sub["ratio"] >= 1.00).sum())
        red_days = int((sub["ratio"] >= 1.05).sum())
        peak_ratio = float(sub["ratio"].max())
        out[name] = {
            "days": int(len(sub)),
            "inverted_days_ge_1_00": inv_days,
            "red_crisis_days_ge_1_05": red_days,
            "peak_vix_vix3m_ratio": round(peak_ratio, 3),
            "spy_raw_max_dd_pct": round(dd_raw * 100.0, 2),
            "vix_shield_max_dd_pct": round(dd_sh * 100.0, 2),
            "dd_reduction_pct": round((dd_raw - dd_sh) / max(dd_raw, 1e-6) * 100.0, 1),
            "inversion_triggered": inv_days > 0,
        }
    return out


def build_gem_46_weights(
    us_frames: dict[str, pd.DataFrame],
    rf_ann_series: pd.Series,
    *,
    rebalance_every: int = 21,
) -> pd.DataFrame:
    """Strictly causal #46 Dual Momentum GEM (2022 inflation-safe: SPY/EFA vs IEF/GLD vs Cash)."""
    syms = ["SPY", "EFA", "IEF", "GLD"]
    panel = pd.DataFrame({s: us_frames[s].set_index("timestamp")["close"].astype(float) for s in syms if s in us_frames}).sort_index()
    rf_al = rf_ann_series.reindex(panel.index, method="ffill").fillna(0.02)
    w = pd.DataFrame(0.0, index=panel.index, columns=list(panel.columns))
    last = {c: 0.0 for c in panel.columns}
    for i in range(252, len(panel)):
        if i % rebalance_every != 0 and any(v > 0 for v in last.values()):
            w.iloc[i] = [last[c] for c in panel.columns]
            continue
        row_now = panel.iloc[i]
        row_prev = panel.iloc[i - 252]
        if row_now.isna().any() or row_prev.isna().any():
            continue
        rets = (row_now / row_prev) - 1.0
        rf_12m = float(rf_al.iloc[i])
        nxt = {c: 0.0 for c in panel.columns}
        best_eq = "SPY" if rets["SPY"] >= rets["EFA"] else "EFA"
        if rets[best_eq] > rf_12m:
            nxt[best_eq] = 1.0
        else:
            # 2022 inflation-safe fallback: prefer IEF or GLD only if > cash hurdle, else 100% cash
            def_cands = [s for s in ("IEF", "GLD") if s in rets and rets[s] > rf_12m]
            if def_cands:
                pick = max(def_cands, key=lambda s: float(rets[s]))
                nxt[pick] = 1.0
        last = nxt
        w.iloc[i] = [last[c] for c in panel.columns]
    return w


def build_etf_tsmom_29_weights(
    frames: dict[str, pd.DataFrame],
    rf_ann_series: pd.Series | None = None,
    *,
    rebalance_every: int = 20,
) -> pd.DataFrame:
    """Strictly causal #29 1M/3M/12M Composite TSMOM ETF bear-gate (equal-weight among BULL ETFs, else cash)."""
    panel = pd.DataFrame({s: df.set_index("timestamp")["close"].astype(float) for s, df in frames.items()}).sort_index()
    rf_al = (
        rf_ann_series.reindex(panel.index, method="ffill").fillna(0.02)
        if rf_ann_series is not None
        else pd.Series(0.02, index=panel.index)
    )
    w = pd.DataFrame(0.0, index=panel.index, columns=list(panel.columns))
    last_row = np.zeros(len(panel.columns), dtype=float)
    for i in range(252, len(panel)):
        if i % rebalance_every != 0:
            w.iloc[i] = last_row
            continue
        rf_ann = float(rf_al.iloc[i])
        bulls: list[int] = []
        for j, sym in enumerate(panel.columns):
            c_now = panel[sym].iloc[i]
            if pd.isna(c_now) or c_now <= 0:
                continue
            votes = []
            for lb in (21, 63, 252):
                c_p = panel[sym].iloc[i - lb]
                if pd.notna(c_p) and c_p > 0:
                    ex = (c_now / c_p - 1.0) - rf_ann * (lb / 252.0)
                    votes.append(1.0 if ex > 0.0 else -1.0)
            if votes and (sum(votes) / len(votes)) >= 0.34:
                bulls.append(j)
        row_w = np.zeros(len(panel.columns), dtype=float)
        if bulls:
            # Keep cash reserve proportional to bearish ETFs so bear market shrinks gross exposure!
            n_avail = max(len(bulls), int(panel.iloc[i].notna().sum()))
            for j in bulls:
                row_w[j] = 1.0 / n_avail
        last_row = row_w
        w.iloc[i] = row_w
    return w


def _compact(res: dict[str, Any]) -> dict[str, Any]:
    return {
        k: round(float(res[k]), 4) if isinstance(res.get(k), (int, float)) else res.get(k)
        for k in ("days", "cagr_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct", "calmar", "ann_turnover_pct", "avg_cash_weight_pct")
        if k in res
    }


def main() -> int:
    us_frames, us_etf_map = load_etf_frames("US")
    cn_frames, cn_etf_map = load_etf_frames("CN")
    macro = pd.read_csv(ROOT_DIR / "data" / "factors" / "us_macro_1d.csv")
    macro["ts"] = pd.to_datetime(macro["date"], utc=True)
    rf_us = pd.Series((macro["irx"].fillna(2.0) / 100.0).to_numpy(dtype=float), index=macro["ts"]).sort_index()

    # 1. #74 Crisis window audit
    vix_crises = validate_vix_74_crisis_windows(us_frames)

    # 2. #46 GEM vs #50 60/40 (70% IS / 30% OOS)
    us_is, us_oos = _split_frames_chronological(us_frames, 0.70)
    w_gem = build_gem_46_weights(us_frames, rf_us)
    w_6040 = build_sixty_forty_weights(us_frames, "SPY", "IEF")
    gem_oos = simulate_weight_rebalance_split(
        us_oos, w_gem, market="US", split_name="US_GEM_46_OOS", is_etf_map=us_etf_map,
        rebalance_every_n_days=21, benchmark_symbol="SPY", cash_rate_series=rf_us,
    )
    sf_oos = simulate_weight_rebalance_split(
        us_oos, w_6040, market="US", split_name="US_6040_OOS", is_etf_map=us_etf_map,
        rebalance_every_n_days=63, benchmark_symbol="SPY", cash_rate_series=rf_us,
    )

    # 3. #29 ETF TSMOM Bear Gate vs 1/N (US & CN OOS 30%)
    cn_is, cn_oos = _split_frames_chronological(cn_frames, 0.70)
    w_us_tsmom = build_etf_tsmom_29_weights(us_frames, rf_us)
    w_us_1n = build_equal_weight_1n_weights(us_frames)
    us_tsmom_oos = simulate_weight_rebalance_split(
        us_oos, w_us_tsmom, market="US", split_name="US_TSMOM_29_OOS", is_etf_map=us_etf_map,
        rebalance_every_n_days=20, benchmark_symbol="SPY", cash_rate_series=rf_us,
    )
    us_1n_oos = simulate_weight_rebalance_split(
        us_oos, w_us_1n, market="US", split_name="US_1N_OOS", is_etf_map=us_etf_map,
        rebalance_every_n_days=20, benchmark_symbol="SPY", cash_rate_series=rf_us,
    )

    w_cn_tsmom = build_etf_tsmom_29_weights(cn_frames, None)
    w_cn_1n = build_equal_weight_1n_weights(cn_frames)
    cn_tsmom_oos = simulate_weight_rebalance_split(
        cn_oos, w_cn_tsmom, market="CN", split_name="CN_TSMOM_29_OOS", is_etf_map=cn_etf_map,
        rebalance_every_n_days=20, benchmark_symbol="510300.SH",
    )
    cn_1n_oos = simulate_weight_rebalance_split(
        cn_oos, w_cn_1n, market="CN", split_name="CN_1N_OOS", is_etf_map=cn_etf_map,
        rebalance_every_n_days=20, benchmark_symbol="510300.SH",
    )

    report = {
        "generated_at": now_utc8_iso(),
        "multiple_testing_disclosure": "本次 Wave 2 共测试 3 个宏观风控/轮动模块（#74 VIX期限、#46 GEM、#29 ETF TSMOM），无参数网格穷举，全部严格按总纲固定规则单次 OOS 检验。",
        "vix_74_crisis_audit": vix_crises,
        "gem_46_vs_6040_oos": {
            "gem_46": _compact(gem_oos),
            "sixty_forty_50": _compact(sf_oos),
            "dd_beats_6040": gem_oos["max_drawdown_pct"] < sf_oos["max_drawdown_pct"],
            "oos_verdict": "OBSERVATION_ONLY_OOS_FAIL" if gem_oos["max_drawdown_pct"] >= sf_oos["max_drawdown_pct"] else "PASS",
        },
        "tsmom_29_vs_1n_oos": {
            "US": {
                "tsmom_29": _compact(us_tsmom_oos),
                "equal_weight_1n": _compact(us_1n_oos),
                "dd_beats_1n": us_tsmom_oos["max_drawdown_pct"] < us_1n_oos["max_drawdown_pct"],
                "sharpe_beats_1n": us_tsmom_oos["sharpe"] > us_1n_oos["sharpe"],
                "role_recommendation": "BEAR_FILTER_ONLY_NOT_STANDALONE_ALLOCATOR",
            },
            "CN": {
                "tsmom_29": _compact(cn_tsmom_oos),
                "equal_weight_1n": _compact(cn_1n_oos),
                "dd_beats_1n": cn_tsmom_oos["max_drawdown_pct"] < cn_1n_oos["max_drawdown_pct"],
                "sharpe_beats_1n": cn_tsmom_oos["sharpe"] > cn_1n_oos["sharpe"],
                "role_recommendation": "BEAR_FILTER_ONLY_NOT_STANDALONE_ALLOCATOR",
            },
        },
    }
    out_path = ROOT_DIR / "reports" / "wave2_validation_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== #74 VIX/VIX3M 4 Major Crisis Audit ===")
    for k, v in vix_crises.items():
        print(
            f"  {k:20s} | Peak={v['peak_vix_vix3m_ratio']:.3f} | InvDays={v['inverted_days_ge_1_00']:3d} | "
            f"RawDD={v['spy_raw_max_dd_pct']:5.2f}% -> ShieldDD={v['vix_shield_max_dd_pct']:5.2f}% (-{v['dd_reduction_pct']:.1f}%)"
        )
    print("\n=== #46 GEM (2022-Safe) vs #50 60/40 (US OOS 30%) ===")
    print(f"  GEM #46    | CAGR={gem_oos['cagr_pct']*100:+6.2f}% | Vol={gem_oos['ann_vol_pct']*100:5.2f}% | Sharpe={gem_oos['sharpe']:+5.2f} | MaxDD={gem_oos['max_drawdown_pct']*100:5.2f}%")
    print(f"  60/40 #50  | CAGR={sf_oos['cagr_pct']*100:+6.2f}% | Vol={sf_oos['ann_vol_pct']*100:5.2f}% | Sharpe={sf_oos['sharpe']:+5.2f} | MaxDD={sf_oos['max_drawdown_pct']*100:5.2f}%")
    print("\n=== #29 ETF TSMOM Bear Gate vs #49 1/N (OOS 30%) ===")
    print(f"  US TSMOM   | CAGR={us_tsmom_oos['cagr_pct']*100:+6.2f}% | Vol={us_tsmom_oos['ann_vol_pct']*100:5.2f}% | MaxDD={us_tsmom_oos['max_drawdown_pct']*100:5.2f}% (vs 1/N {us_1n_oos['max_drawdown_pct']*100:5.2f}%)")
    print(f"  CN TSMOM   | CAGR={cn_tsmom_oos['cagr_pct']*100:+6.2f}% | Vol={cn_tsmom_oos['ann_vol_pct']*100:5.2f}% | MaxDD={cn_tsmom_oos['max_drawdown_pct']*100:5.2f}% (vs 1/N {cn_1n_oos['max_drawdown_pct']*100:5.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
