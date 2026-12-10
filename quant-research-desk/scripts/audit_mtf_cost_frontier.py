"""Multi-Timeframe (1d -> 1h / 15m) Cost-Sensitivity Frontier Audit for US & CN retail accounts.

Evaluates strictly causal align_higher_timeframe (t-1 closed 1d trend -> intraday 1h/15m entry)
across 5 explicit one-way cost tiers (0, 2, 5, 10, 15 bps/side; CN includes real ¥5 minimum commission + stamp duty)
to determine the exact mathematical break-even friction ceiling per timeframe.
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

from desk.backtester import _simulate_single_split  # noqa: E402
from desk.data_engineer import align_higher_timeframe, standardize_ohlcv  # noqa: E402
from desk.indicators import compute_atr, compute_bbi, compute_macd, compute_rsi  # noqa: E402
from desk.models import MarketType, StrategySpec, now_utc8_iso  # noqa: E402
from scripts.fetch_long_universe import US_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import is_cn_etf  # noqa: E402


def _load_tf(market: MarketType, timeframe: str) -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / timeframe
    us_etfs = {item.symbol for item in US_LONG_UNIVERSE if item.asset_class == "etf"}
    frames: dict[str, pd.DataFrame] = {}
    etf_map: dict[str, bool] = {}
    for p in sorted(raw_dir.glob("*.csv")):
        sym = p.stem
        frames[sym] = standardize_ohlcv(pd.read_csv(p), market=market, timeframe=timeframe, symbol=sym)
        etf_map[sym] = is_cn_etf(sym) if market == "CN" else (sym in us_etfs)
    return frames, etf_map


def _prepare_mtf(low_frames: dict[str, pd.DataFrame], d1_frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for sym, ldf in low_frames.items():
        if sym not in d1_frames or ldf.empty or d1_frames[sym].empty:
            continue
        hdf = d1_frames[sym].sort_values("close_time").copy()
        hdf["d_close"] = hdf["close"]
        hdf["d_ma20"] = hdf["close"].rolling(20, min_periods=15).mean()
        hdf["d_ma50"] = hdf["close"].rolling(50, min_periods=30).mean()
        aligned = align_higher_timeframe(ldf, hdf, high_cols=["d_close", "d_ma20", "d_ma50"], prefix="htf_")
        out[sym] = aligned
    return out


def signal_mtf_pullback(df: pd.DataFrame, _params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    rsi2 = compute_rsi(close, window=2)
    atr = compute_atr(out, 14)

    htf_up = (out["htf_d_close"] > out["htf_d_ma20"]) & (out["htf_d_ma20"] > out["htf_d_ma50"])
    buy = htf_up & (rsi2 <= 15.0) & (close < ema10) & atr.notna()
    exit_c = (close >= ema10) | (~htf_up)
    out["signal"] = np.where(buy, 1, np.where(exit_c, -1, 0))
    out["stop_price"] = np.where(buy, np.maximum(0.01, close - 2.0 * atr), 0.0)
    return out


def signal_mtf_breakout(df: pd.DataFrame, _params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    high = out["high"]
    vol = out["volume"]

    bbi = compute_bbi(close)
    dif, dea, _ = compute_macd(close, 5, 15, 5)
    prev_h = high.shift(1).rolling(20, min_periods=15).max()
    vol_ma = vol.rolling(20, min_periods=15).mean()
    atr = compute_atr(out, 14)

    htf_up = out["htf_d_close"] > out["htf_d_ma20"]
    buy = htf_up & (close > prev_h) & (close > open_) & (vol >= 1.5 * vol_ma) & (dif > dea) & atr.notna()
    exit_c = (close < bbi) | (~htf_up)
    out["signal"] = np.where(buy, 1, np.where(exit_c, -1, 0))
    out["stop_price"] = np.where(buy, np.maximum(0.01, close - 2.0 * atr), 0.0)
    return out


def _custom_cost_sweep(
    frames: dict[str, pd.DataFrame],
    sig_fn,
    market: MarketType,
    timeframe: str,
    archetype: str,
    etf_map: dict[str, bool],
) -> list[dict]:
    """Run one exact causal simulation per archetype, then evaluate exact net PnL & t-stat across 0/2/5/10/15 bps/side."""
    import math

    spec = StrategySpec(
        strategy_id=f"diag_{market.lower()}_{timeframe}_{archetype}",
        name=f"Diagnostic {market} {timeframe} {archetype}",
        market=market,
        timeframe=timeframe,  # type: ignore[arg-type]
        higher_timeframe="1d",
        counterparty_thesis="Cost-sensitivity frontier diagnostic ONLY (not a candidate strategy).",
        invalidation_regime="Diagnostic benchmark.",
        trial_count=1,
    )
    _base_stats, trades = _simulate_single_split(
        frames, sig_fn, spec, "DIAG_BASE", is_etf_map=etf_map
    )
    rows = []
    n = len(trades)
    if n == 0:
        for bps_side in [0.0, 2.0, 5.0, 10.0, 15.0]:
            rows.append(
                {
                    "market": market, "timeframe": timeframe, "archetype": archetype,
                    "bps_side_input": bps_side, "trades": 0, "win_rate": 0.0,
                    "gross_mean_bps": 0.0, "net_mean_bps": 0.0, "real_cost_rt_bps": 0.0,
                    "t_stat": 0.0, "breakeven_bps_side": 0.0,
                }
            )
        return rows

    gross_rets = np.array(
        [(t.exit_price - t.entry_price) / t.entry_price for t in trades], dtype=float
    )
    gross_mean_bps = float(np.mean(gross_rets) * 10_000.0)
    breakeven_bps_side = round(max(0.0, gross_mean_bps / 2.0), 2)

    for bps_side in [0.0, 2.0, 5.0, 10.0, 15.0]:
        net_rets = []
        cost_bps_list = []
        for t in trades:
            entry_not = t.shares * t.entry_price
            exit_not = t.shares * t.exit_price
            if market == "US":
                c_buy = entry_not * (bps_side / 10_000.0)
                c_sell = exit_not * (bps_side / 10_000.0)
            else:
                if bps_side == 0.0:
                    c_buy = c_sell = 0.0
                else:
                    c_buy = max(5.0, entry_not * 0.00025) + entry_not * (bps_side / 10_000.0)
                    stamp = 0.0 if t.is_etf else exit_not * 0.0005
                    c_sell = max(5.0, exit_not * 0.00025) + stamp + exit_not * (bps_side / 10_000.0)
            tot_c = c_buy + c_sell
            net_pnl = (t.exit_price - t.entry_price) * t.shares - tot_c
            net_rets.append(net_pnl / entry_not if entry_not > 0 else 0.0)
            cost_bps_list.append((tot_c / entry_not) * 10_000.0 if entry_not > 0 else 0.0)

        arr = np.array(net_rets, dtype=float)
        mean_r = float(np.mean(arr))
        std_r = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        t_val = float(mean_r / (std_r / math.sqrt(n))) if std_r > 0 else 0.0
        rows.append(
            {
                "market": market,
                "timeframe": timeframe,
                "archetype": archetype,
                "bps_side_input": bps_side,
                "trades": n,
                "win_rate": round(float(np.mean(arr > 0)), 4),
                "gross_mean_bps": round(gross_mean_bps, 2),
                "net_mean_bps": round(mean_r * 10_000.0, 2),
                "real_cost_rt_bps": round(float(np.mean(cost_bps_list)), 2),
                "t_stat": round(t_val, 2),
                "breakeven_bps_side": breakeven_bps_side,
            }
        )
    return rows


def main() -> int:
    us_1d, us_etf = _load_tf("US", "1d")
    us_1h, _ = _load_tf("US", "1h")
    us_15m, _ = _load_tf("US", "15m")
    cn_1d, cn_etf = _load_tf("CN", "1d")
    cn_15m, _ = _load_tf("CN", "15m")

    mtf_us_1h = _prepare_mtf(us_1h, us_1d)
    mtf_us_15m = _prepare_mtf(us_15m, us_1d)
    mtf_cn_15m = _prepare_mtf(cn_15m, cn_1d)

    all_rows: list[dict] = []
    for market, tf, frames, etf_m in [
        ("US", "1h", mtf_us_1h, us_etf),
        ("US", "15m", mtf_us_15m, us_etf),
        ("CN", "15m", mtf_cn_15m, cn_etf),
    ]:
        for arch, fn in [("pullback_rsi2", signal_mtf_pullback), ("breakout_20h", signal_mtf_breakout)]:
            all_rows.extend(_custom_cost_sweep(frames, fn, market, tf, arch, etf_m))

    lines = [
        f"# 多周期高频确认（1d -> 1h / 15m）成本敏感度边界审计 ({now_utc8_iso()})",
        "",
        "- **审计性质**：纯基础设施成本边界诊断（不计入策略池、不修改 `oos_lock_ledger.json`），评估严格 `t-1` 日线对齐下的 `1h` / `15m` 典型回调与突破结构在不同摩擦成本下的盈亏平衡上限。",
        "- **数据范围**：US `1h`（40 标的，2 年）、US `15m`（12 标的，1 个月）、CN `15m`（10 标的，1.5 个月，严格执行 T+1 + 100 股整数手 + ¥5 最低佣金 + 印花税）。",
        "",
        "| 市场 | 周期 | 结构原型 | 设定滑点/费(bps/边) | 交易笔数 | 胜率 | 毛均值(bps) | 净均值(bps) | 实扣往返成本(bps) | `t-stat` | 盈亏平衡上限(bps/边) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        lines.append(
            f"| {r['market']} | `{r['timeframe']}` | `{r['archetype']}` | {r['bps_side_input']:.0f} | "
            f"{r['trades']} | {r['win_rate']:.1%} | {r['gross_mean_bps']:+.1f} | {r['net_mean_bps']:+.1f} | "
            f"{r['real_cost_rt_bps']:.1f} | {r['t_stat']:+.2f} | {r['breakeven_bps_side']:.1f} |"
        )

    md = "\n".join(lines)
    (ROOT_DIR / "reports" / "mtf_cost_frontier_audit.md").write_text(md, encoding="utf-8")
    (ROOT_DIR / "reports" / "mtf_cost_frontier_audit.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
