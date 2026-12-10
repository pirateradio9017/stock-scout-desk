"""Wave 3 Strictly Causal 70/30 OOS Ablation Validation (#27 ADX, #25 Ratchet/Supertrend,
#37 Z-AVWAP, #28/#31 Exact TTM Squeeze + BB Overheat, #24 Lagged Donchian + Ice-God Veto).

Runs full-cost (US 20 bps, CN 25 bps + T+1 next-open execution) single-shot 30% OOS ablation
on local US & CN equity universes without touching `data/raw/`. Saves `reports/wave3_validation_report.json`.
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

from advisor.advanced_signals import build_symbol_feature_frame  # noqa: E402
from desk.backtester import _calc_side_cost, _is_limit_locked  # noqa: E402
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from scripts.fetch_long_universe import US_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import is_cn_etf  # noqa: E402


def _load_equity_sample(market: MarketType, max_syms: int = 40) -> dict[str, pd.DataFrame]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / "1d"
    us_etfs = {item.symbol for item in US_LONG_UNIVERSE if item.asset_class == "etf"}
    frames: dict[str, pd.DataFrame] = {}
    for p in sorted(raw_dir.glob("*.csv")):
        sym = p.stem
        if market == "US" and sym in us_etfs:
            continue
        if market == "CN" and is_cn_etf(sym):
            continue
        df = standardize_ohlcv(pd.read_csv(p), market=market, timeframe="1d", symbol=sym)
        if len(df) >= 600:
            frames[sym] = df
        if len(frames) >= max_syms:
            break
    return frames


def _simulate_signal_trades_oos(
    frames: dict[str, pd.DataFrame],
    *,
    market: MarketType,
    variant: str,
    hold_max: int = 20,
) -> dict[str, Any]:
    """Strictly causal Bar N close -> Bar N+1 open entry -> Bar M+1 open exit.

    Enforces exact market realism: CN 100-share lots on ¥17,500 notional cap, ¥5 min commission,
    5 bps stamp duty + 10 bps slippage, suspended bar (volume==0) skips, and limit-up/down locks!
    """
    trade_rets: list[float] = []
    max_notional = 1_750.0 if market == "US" else 17_500.0
    lot_size = 1 if market == "US" else 100

    for sym, df in frames.items():
        feat = build_symbol_feature_frame(df)
        n = len(feat)
        split_idx = int(n * 0.70)
        if n - split_idx < 80:
            continue

        o = feat["open"].to_numpy(dtype=float)
        h = feat["high"].to_numpy(dtype=float)
        lo = feat["low"].to_numpy(dtype=float)
        c = feat["close"].to_numpy(dtype=float)
        v = feat["volume"].to_numpy(dtype=float)
        ema50 = feat["ema50"].to_numpy(dtype=float)
        ice = feat["ice_veto_any"].fillna(False).to_numpy(dtype=bool)
        d_brk20 = feat["donchian_break20"].fillna(False).to_numpy(dtype=bool)
        d_exit10 = feat["donchian_exit10"].fillna(False).to_numpy(dtype=bool)
        sq_ex = feat["ttm_squeeze_exact"].fillna(False).to_numpy(dtype=bool)
        sq_rec = pd.Series(sq_ex).rolling(10, min_periods=1).sum().to_numpy(dtype=float)
        bb_ov = feat["bb_overheat"].fillna(False).to_numpy(dtype=bool)
        adx = feat["adx14"].fillna(0.0).to_numpy(dtype=float)
        pdi = feat["plus_di14"].fillna(0.0).to_numpy(dtype=float)
        mdi = feat["minus_di14"].fillna(0.0).to_numpy(dtype=float)
        ratchet = feat["chandelier_ratchet_22"].to_numpy(dtype=float)
        st_bull = feat["supertrend_bull"].fillna(False).to_numpy(dtype=bool)
        vol_r = feat["vol_ratio20"].fillna(1.0).to_numpy(dtype=float)
        ema20 = feat["ema20"].to_numpy(dtype=float)

        i = split_idx
        while i < n - 3:
            trend_up = np.isfinite(ema50[i]) and c[i] > ema50[i]
            if variant == "baseline_ma_break":
                trig = trend_up and np.isfinite(ema20[i]) and c[i] > ema20[i] and c[i - 1] <= ema20[i - 1]
                use_ratchet_exit = False
            elif variant == "donchian_24_ice_veto":
                trig = trend_up and d_brk20[i] and (not ice[i]) and vol_r[i] >= 1.15
                use_ratchet_exit = False
            elif variant == "squeeze_28_31_break":
                trig = trend_up and (sq_rec[i] >= 3) and d_brk20[i] and (not ice[i]) and (not bb_ov[i])
                use_ratchet_exit = False
            elif variant == "adx_27_filtered_break":
                trig = trend_up and d_brk20[i] and (not ice[i]) and (adx[i] >= 20.0) and (pdi[i] > mdi[i]) and (not bb_ov[i])
                use_ratchet_exit = False
            elif variant == "donchian_24_plus_ratchet_25":
                trig = trend_up and d_brk20[i] and (not ice[i]) and (adx[i] >= 18.0) and (pdi[i] > mdi[i])
                use_ratchet_exit = True
            else:
                trig = False
                use_ratchet_exit = False

            if not trig:
                i += 1
                continue

            entry_idx = i + 1
            entry_px = o[entry_idx]
            if not np.isfinite(entry_px) or entry_px <= 0 or v[entry_idx] <= 0:
                i += 1
                continue
            if market == "CN":
                erow = pd.Series({"open": o[entry_idx], "high": h[entry_idx], "low": lo[entry_idx], "close": c[entry_idx]})
                if _is_limit_locked(erow, float(c[i]), "buy"):
                    i += 1
                    continue

            shares = int(math.floor((max_notional / entry_px) / lot_size) * lot_size)
            if shares < lot_size:
                i += 1
                continue

            # Exit scan starting strictly at entry_idx + 1 (respects CN T+1!)
            exit_idx = min(n - 1, entry_idx + hold_max)
            for j in range(entry_idx + 1, min(n - 1, entry_idx + hold_max)):
                if use_ratchet_exit:
                    hit_stop = (np.isfinite(ratchet[j]) and c[j] < ratchet[j]) or (not st_bull[j])
                    if hit_stop:
                        exit_idx = j + 1
                        break
                else:
                    if d_exit10[j]:
                        exit_idx = j + 1
                        break

            # Advance exit_idx if suspended or limit-down locked on CN
            while exit_idx < n - 1:
                if v[exit_idx] <= 0:
                    exit_idx += 1
                    continue
                if market == "CN":
                    xrow = pd.Series({"open": o[exit_idx], "high": h[exit_idx], "low": lo[exit_idx], "close": c[exit_idx]})
                    if _is_limit_locked(xrow, float(c[exit_idx - 1]), "sell"):
                        exit_idx += 1
                        continue
                break

            exit_px = o[exit_idx]
            if np.isfinite(exit_px) and exit_px > 0 and v[exit_idx] > 0:
                buy_notional = shares * entry_px
                sell_notional = shares * exit_px
                buy_cost = _calc_side_cost(market, buy_notional, is_sell=False, is_etf=False)
                sell_cost = _calc_side_cost(market, sell_notional, is_sell=True, is_etf=False)
                net_pnl = (sell_notional - buy_notional) - buy_cost - sell_cost
                trade_rets.append(float(net_pnl / buy_notional))
            i = exit_idx + 1

    arr = np.asarray(trade_rets, dtype=float)
    cnt = int(len(arr))
    if cnt < 2:
        return {"trades": cnt, "win_rate_pct": 0.0, "avg_net_ret_pct": 0.0, "payoff_ratio": 0.0, "t_stat": 0.0}
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    avg_w = float(np.mean(wins)) if len(wins) else 0.0
    avg_l = float(np.mean(np.abs(losses))) if len(losses) else 1e-6
    payoff = avg_w / max(avg_l, 1e-6)
    std = float(np.std(arr, ddof=1))
    t_stat = float(np.mean(arr) / (std / math.sqrt(cnt))) if std > 1e-12 else 0.0
    return {
        "trades": cnt,
        "win_rate_pct": round(float(np.mean(arr > 0)) * 100.0, 2),
        "avg_net_ret_pct": round(float(np.mean(arr)) * 100.0, 3),
        "payoff_ratio": round(payoff, 2),
        "profit_factor": round(float(np.sum(wins)) / max(float(np.sum(np.abs(losses))), 1e-9), 2),
        "t_stat": round(t_stat, 2),
    }


def main() -> int:
    variants = [
        "baseline_ma_break",
        "donchian_24_ice_veto",
        "squeeze_28_31_break",
        "adx_27_filtered_break",
        "donchian_24_plus_ratchet_25",
    ]
    out: dict[str, Any] = {}
    total_tested = 0
    passed = 0
    for mkt in ("US", "CN"):
        frames = _load_equity_sample(mkt, max_syms=40)
        mkt_out: dict[str, Any] = {"symbols": len(frames), "variants": {}}
        for v in variants:
            res = _simulate_signal_trades_oos(frames, market=mkt, variant=v)
            mkt_out["variants"][v] = res
        base = mkt_out["variants"]["baseline_ma_break"]
        for v in variants[1:]:
            total_tested += 1
            r = mkt_out["variants"][v]
            # Strict AGENTS.md The Bar: t_stat > 3.0 AND trades >= 100 AND beats baseline PF
            passed_bar = r["trades"] >= 100 and r["t_stat"] > 3.0 and r["profit_factor"] > base["profit_factor"]
            mkt_out["variants"][v]["passed_strict_bar"] = passed_bar
            if passed_bar:
                passed += 1
        out[mkt] = mkt_out

    report = {
        "generated_at": now_utc8_iso(),
        "multiple_testing_disclosure": f"本次 Wave 3 共测试 {total_tested} 个技术执行消融变体（US+CN），严格满足 AGENTS.md 硬门槛（t-stat > 3.0、>=100 笔、全成本/整手/T+1/涨跌停 且 PF 优于基线）通过 {passed} 个。",
        "ablation_oos_30": out,
    }
    p = ROOT_DIR / "reports" / "wave3_validation_report.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["multiple_testing_disclosure"])
    for mkt in ("US", "CN"):
        print(f"\n=== {mkt} Wave 3 OOS (30%) Ablation (40 Equities, Full Friction) ===")
        for v in variants:
            r = out[mkt]["variants"][v]
            print(
                f"  {v:28s} | N={r['trades']:4d} | WR={r['win_rate_pct']:5.1f}% | "
                f"AvgNet={r['avg_net_ret_pct']:+6.3f}% | Payoff={r['payoff_ratio']:4.2f} | "
                f"PF={r['profit_factor']:4.2f} | t={r['t_stat']:+5.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
