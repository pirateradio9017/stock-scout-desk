"""Wave 0 P3 Mandatory Null Benchmarks Runner (#49 Equal Weight 1/N, #50 60/40, #21 SMA200).

Strictly causal (Bar N close -> Bar N+1 open), 70% IS / 30% OOS chronological split,
realistic friction (US 20 bps roundtrip, CN 25 bps + ¥5 min commission + T+1 + 100-share lots),
zero mutation of `data/raw/`. Outputs `reports/phase1_p3_benchmarks.json`.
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
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.models import MarketType, now_utc8_iso  # noqa: E402

US_ETF_POOL = (
    "SPY", "QQQ", "IWM", "EFA", "EEM", "IEF", "TLT", "GLD",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "SMH",
)
CN_ETF_POOL = (
    "510300.SH", "510500.SH", "510880.SH", "159915.SZ",
    "512480.SH", "512660.SH", "512800.SH", "512880.SH",
    "512010.SH", "518880.SH", "511260.SH", "511010.SH",
)


def load_etf_frames(market: MarketType) -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    """Read-only load of local ETF CSVs (never modifies `data/raw/`)."""
    pool = US_ETF_POOL if market == "US" else CN_ETF_POOL
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / "1d"
    cn_bond_dir = ROOT_DIR / "data" / "factors" / "batch10" / "cn_bond_etfs"
    frames: dict[str, pd.DataFrame] = {}
    is_etf_map: dict[str, bool] = {}
    for sym in pool:
        p = raw_dir / f"{sym}.csv"
        if not p.exists() and market == "CN":
            p = cn_bond_dir / f"{sym}.csv"
        if not p.exists():
            continue
        df = standardize_ohlcv(pd.read_csv(p), market=market, timeframe="1d", symbol=sym)
        if len(df) >= 260:
            frames[sym] = df
            is_etf_map[sym] = True
    return frames, is_etf_map


def build_equal_weight_1n_weights(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """#49 Equal Weight (1/N) across all symbols available at bar t (strictly causal)."""
    closes = {
        sym: df.set_index("timestamp")["close"].astype(float)
        for sym, df in frames.items()
        if df is not None and not df.empty
    }
    panel = pd.DataFrame(closes).sort_index()
    avail = panel.notna().astype(float)
    row_cnt = avail.sum(axis=1).replace(0.0, np.nan)
    return avail.div(row_cnt, axis=0).fillna(0.0)


def build_sixty_forty_weights(
    frames: dict[str, pd.DataFrame],
    equity_sym: str,
    bond_sym: str,
) -> pd.DataFrame:
    """#50 Classic 60/40 equity-bond benchmark (60% SPY + 40% IEF / 60% 510300.SH + 40% 511260.SH)."""
    if equity_sym not in frames or bond_sym not in frames:
        raise ValueError(f"Missing required 60/40 symbols: {equity_sym}, {bond_sym}")
    eq_s = frames[equity_sym].set_index("timestamp")["close"].astype(float)
    bd_s = frames[bond_sym].set_index("timestamp")["close"].astype(float)
    panel = pd.DataFrame({equity_sym: eq_s, bond_sym: bd_s}).sort_index()
    w = pd.DataFrame(0.0, index=panel.index, columns=[equity_sym, bond_sym])
    both_ok = panel[equity_sym].notna() & panel[bond_sym].notna()
    w.loc[both_ok, equity_sym] = 0.60
    w.loc[both_ok, bond_sym] = 0.40
    return w


def build_sma200_weights(frames: dict[str, pd.DataFrame], bench_sym: str) -> pd.DataFrame:
    """#21 SMA200 Trend Timing null benchmark (100% bench if close > SMA200, else 100% cash)."""
    if bench_sym not in frames:
        raise ValueError(f"Missing required SMA200 symbol: {bench_sym}")
    close = frames[bench_sym].set_index("timestamp")["close"].astype(float).sort_index()
    sma200 = close.rolling(200, min_periods=200).mean()
    sig = (close > sma200).astype(float).fillna(0.0)
    return pd.DataFrame({bench_sym: sig}, index=close.index)


def _compact_metrics(res: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "split_name",
        "start_time",
        "end_time",
        "days",
        "cagr_pct",
        "ann_vol_pct",
        "sharpe",
        "max_drawdown_pct",
        "calmar",
        "daily_t_stat",
        "excess_daily_t_stat",
        "rebalance_count",
        "total_cost",
        "ann_cost_bps",
        "ann_turnover_pct",
        "avg_cash_weight_pct",
    )
    out: dict[str, Any] = {}
    for k in keys:
        if k in res:
            val = res[k]
            out[k] = round(float(val), 4) if isinstance(val, (int, float)) and not isinstance(val, bool) else val
    return out


def run_market_benchmarks(market: MarketType) -> dict[str, Any]:
    """Run all three P3 null benchmarks on 70% IS and 30% OOS splits."""
    frames, is_etf_map = load_etf_frames(market)
    is_frames, oos_frames = _split_frames_chronological(frames, 0.70)

    eq_sym = "SPY" if market == "US" else "510300.SH"
    bd_sym = "IEF" if market == "US" else "511260.SH"
    if market == "CN" and bd_sym not in frames and "511010.SH" in frames:
        bd_sym = "511010.SH"

    w_1n_all = build_equal_weight_1n_weights(frames)
    w_6040_all = build_sixty_forty_weights(frames, eq_sym, bd_sym)
    w_sma200_all = build_sma200_weights(frames, eq_sym)

    benchmarks = {
        "ql_49_equal_weight_1n": (w_1n_all, 20, 0.05),
        "ql_50_sixty_forty": (w_6040_all, 63, 0.05),
        "ql_21_sma200_benchmark": (w_sma200_all, 1, 0.0),
    }

    results: dict[str, Any] = {
        "market": market,
        "universe_count": len(frames),
        "symbols": sorted(frames.keys()),
        "sixty_forty_pair": [eq_sym, bd_sym],
        "benchmarks": {},
    }
    for bid, (w_df, rebal_n, drift_th) in benchmarks.items():
        is_res = simulate_weight_rebalance_split(
            is_frames,
            w_df,
            market=market,
            split_name=f"{market}_{bid}_IS_70",
            is_etf_map=is_etf_map,
            rebalance_every_n_days=rebal_n,
            benchmark_symbol=eq_sym,
            drift_threshold=drift_th,
        )
        oos_res = simulate_weight_rebalance_split(
            oos_frames,
            w_df,
            market=market,
            split_name=f"{market}_{bid}_OOS_30",
            is_etf_map=is_etf_map,
            rebalance_every_n_days=rebal_n,
            benchmark_symbol=eq_sym,
            drift_threshold=drift_th,
        )
        results["benchmarks"][bid] = {
            "in_sample_70": _compact_metrics(is_res),
            "out_of_sample_30": _compact_metrics(oos_res),
        }
    return results


def main() -> int:
    report = {
        "generated_at": now_utc8_iso(),
        "protocol": "Wave 0 P3 Mandatory Null Benchmarks (70% IS / 30% OOS, Bar N->N+1 open, full friction)",
        "markets": {
            "US": run_market_benchmarks("US"),
            "CN": run_market_benchmarks("CN"),
        },
    }
    out_path = ROOT_DIR / "reports" / "phase1_p3_benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved P3 benchmarks report to {out_path}")
    for mkt in ("US", "CN"):
        print(f"\n=== {mkt} OOS (30%) Null Benchmarks ===")
        for bid, stats in report["markets"][mkt]["benchmarks"].items():
            oos = stats["out_of_sample_30"]
            print(
                f"  {bid:24s} | CAGR={oos.get('cagr_pct', 0)*100:+6.2f}% | "
                f"Vol={oos.get('ann_vol_pct', 0)*100:5.2f}% | Sharpe={oos.get('sharpe', 0):+5.2f} | "
                f"MaxDD={oos.get('max_drawdown_pct', 0)*100:5.2f}% | "
                f"AnnTO={oos.get('ann_turnover_pct', 0)*100:5.1f}% | Cost={oos.get('ann_cost_bps', 0):4.1f}bps"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
