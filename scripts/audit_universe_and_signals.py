"""Before/After Signal, Universe Visibility & Regime Adaptive Routing Audit Script.

Compares LEGACY (unfiltered small-caps + left-side low-position/low-heat bias + distant-T2 R:R)
against UPGRADED (Two-Tier High-Visibility Pool + MarketRegimeDetector + Dual-Track Orthogonal
Router + DecisionPlan SSOT with Hard Caps) on both:
  - RISK_ON strong uptrend cross-section
  - RISK_OFF defensive bear cross-section

Also prints the 688234.SH (天岳先进) Before vs After diagnostic audit table.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
QROOT = APP_ROOT / "quant-research-desk"
if str(QROOT) not in sys.path:
    sys.path.insert(0, str(QROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from advisor.advanced_signals import build_symbol_feature_frame  # noqa: E402
from advisor.playbooks import compute_trade_plan, score_fundamentals  # noqa: E402
from backend import conviction_engine as ce  # noqa: E402
from backend.decision_plan import (  # noqa: E402
    build_decision_plan,
    classify_cn_board_regime,
    compute_resistance_aware_rr,
)
from backend.regime_router import (  # noqa: E402
    MarketRegimeDetector,
    evaluate_dual_track_profile,
    route_dual_track_portfolio,
)
from backend.universe_pool import compute_liquidity_visibility_metrics  # noqa: E402

TZ_CN = timezone(timedelta(hours=8))


def _make_series(
    start_px: float,
    end_px: float,
    *,
    peak_px: float | None = None,
    n: int = 160,
    pullback_tail: float = 0.0,
    avg_amt_yi: float = 20.0,
    spread_pct: float = 0.015,
) -> pd.DataFrame:
    if peak_px is not None and peak_px > end_px * 1.15:
        c1 = np.linspace(peak_px, end_px * 1.12, n - 50)
        c2 = np.linspace(end_px * 1.12, end_px * 0.90, 38)
        c3 = np.linspace(end_px * 0.91, end_px, 12)
        closes = np.concatenate([c1, c2, c3])
    elif pullback_tail > 0:
        c1 = np.linspace(start_px, end_px * (1.0 + pullback_tail), n - 12)
        c2 = np.linspace(end_px * (1.0 + pullback_tail), end_px, 12)
        closes = np.concatenate([c1, c2])
    else:
        closes = np.linspace(start_px, end_px, n)
    dates = pd.bdate_range("2025-09-01", periods=len(closes))
    o = np.concatenate([[closes[0]], closes[:-1]]) * 0.998
    h = np.maximum(o, closes) * (1.0 + spread_pct)
    l = np.minimum(o, closes) * (1.0 - spread_pct)
    vol = np.maximum(1000.0, (avg_amt_yi * 1e8) / np.maximum(closes, 0.1))
    return pd.DataFrame(
        {
            "date_str": [d.strftime("%Y-%m-%d") for d in dates],
            "open": o,
            "high": h,
            "low": l,
            "close": closes,
            "raw_close": closes,
            "volume": vol,
            "amount": closes * vol,
        }
    )


def _legacy_score_before(cand: dict[str, Any]) -> tuple[int, dict[str, int]]:
    """Reproduce legacy pre-upgrade CN scoring (penalizes pos60>=88 & vol_heat, un-capped PE/ROE/overhang)."""
    ind = cand["indicators"]
    val = cand["valuation"]
    ov = float(cand["overhead_supply_pct"])
    p1 = 13
    p2 = 10 + 5 + (5 if ind["pos60_pct"] <= 60 else (3 if ind["pos60_pct"] <= 78 else -1)) + 3 + (2 if cand.get("bottom_vol_ignition") else 0)
    p2 = max(0, min(25, p2))
    vh = float(ind.get("vol_heat_20_120") or 1.0)
    p3 = 6 + (6 if vh <= 0.95 else (4 if vh <= 1.25 else (-5 if vh >= 2.0 else -2 if vh >= 1.65 else 2))) + 5 + 3
    p3 = max(0, min(20, p3))
    # Legacy Pillar 4: high-PE turnaround keeps val_pts=4 + cfo=5 + accel=4 + grade_A=4 = 17!
    p4 = 4 + (5 if (val.get("cfo_to_ni_pct") or 0) >= 1.0 else 2) + (4 if (val.get("ni_yoy_pct") or 0) >= 20 else 1) + 4
    p4 = max(0, min(20, p4))
    # Legacy Pillar 5: distant T2 RR + free 4/5 sup_pts even at 61% overhang!
    rr_t2 = float(cand["trade_plan"]["rr_now"])
    p5 = (12 if rr_t2 >= 2.2 else (10 if rr_t2 >= 1.6 else 8)) + (4 if ov <= 80 else 0) + 4
    p5 = max(0, min(20, p5))
    return p1 + p2 + p3 + p4 + p5, {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5}


def _build_audit_universe() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        # ---- High-visibility Track A Right-Side Leaders across ALL 3 Boards (Main 10cm + ChiNext 20cm + STAR 20cm) ----
        {"sym": "300308.SZ", "name": "中际旭创", "cl": "CN_AI", "amt": 72.5, "cap": 1820.0, "px": 168.0, "d52": -2.4, "r60": 42.5, "ov": 8.0, "pos60": 94.0, "vh": 1.78, "pe": 31.0, "disc": 12.0, "roe": 28.4, "ni": 115.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.030},
        {"sym": "300502.SZ", "name": "新易盛", "cl": "CN_AI", "amt": 58.2, "cap": 1180.0, "px": 142.0, "d52": -3.1, "r60": 38.2, "ov": 10.0, "pos60": 92.0, "vh": 1.85, "pe": 29.5, "disc": 15.0, "roe": 26.2, "ni": 140.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.030},
        {"sym": "688041.SH", "name": "海光信息", "cl": "CN_SEMI", "amt": 49.6, "cap": 3120.0, "px": 135.0, "d52": -4.2, "r60": 34.4, "ov": 12.0, "pos60": 90.0, "vh": 1.72, "pe": 58.0, "disc": -12.0, "roe": 14.8, "ni": 52.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.032},
        {"sym": "688981.SH", "name": "中芯国际", "cl": "CN_SEMI", "amt": 78.0, "cap": 7400.0, "px": 92.4, "d52": -4.8, "r60": 32.0, "ov": 13.0, "pos60": 89.0, "vh": 1.80, "pe": 64.0, "disc": -18.0, "roe": 8.2, "ni": 48.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.030},
        {"sym": "688256.SH", "name": "寒武纪", "cl": "CN_AI_CHIP", "amt": 64.0, "cap": 2450.0, "px": 588.0, "d52": -4.5, "r60": 46.0, "ov": 11.0, "pos60": 91.0, "vh": 1.92, "pe": 88.0, "disc": -45.0, "roe": 6.5, "ni": 95.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.036},
        {"sym": "601138.SH", "name": "工业富联", "cl": "CN_TECH", "amt": 56.0, "cap": 4860.0, "px": 26.8, "d52": -4.0, "r60": 29.2, "ov": 12.0, "pos60": 88.0, "vh": 1.65, "pe": 19.2, "disc": 22.0, "roe": 16.4, "ni": 34.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.015},
        {"sym": "002371.SZ", "name": "北方华创", "cl": "CN_CHIP_EQ", "amt": 38.8, "cap": 2180.0, "px": 412.0, "d52": -5.2, "r60": 26.8, "ov": 14.0, "pos60": 86.0, "vh": 1.55, "pe": 34.0, "disc": 8.0, "roe": 19.8, "ni": 44.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.016},
        {"sym": "300750.SZ", "name": "宁德时代", "cl": "CN_NEW_ENERGY", "amt": 88.4, "cap": 11800.0, "px": 268.0, "d52": -5.8, "r60": 25.0, "ov": 14.0, "pos60": 88.0, "vh": 1.65, "pe": 21.5, "disc": 18.0, "roe": 24.5, "ni": 28.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.025},
        {"sym": "688012.SH", "name": "中微公司", "cl": "CN_CHIP_EQ", "amt": 26.5, "cap": 1260.0, "px": 198.0, "d52": -7.0, "r60": 23.5, "ov": 16.0, "pos60": 84.0, "vh": 1.52, "pe": 48.0, "disc": -5.0, "roe": 11.4, "ni": 36.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.028},
        {"sym": "300274.SZ", "name": "阳光电源", "cl": "CN_NEW_ENERGY", "amt": 41.2, "cap": 1890.0, "px": 92.5, "d52": -8.4, "r60": 19.5, "ov": 19.0, "pos60": 82.0, "vh": 1.48, "pe": 17.8, "disc": 24.0, "roe": 31.2, "ni": 32.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.026},
        # ---- Clean Track B Quality Pullbacks (Main 10cm + STAR 20cm) ----
        {"sym": "600036.SH", "name": "招商银行", "cl": "CN_BANK", "amt": 24.5, "cap": 9800.0, "px": 39.2, "d52": -13.0, "r60": -1.5, "ov": 22.0, "pos60": 52.0, "vh": 0.88, "pe": 6.5, "disc": 16.0, "roe": 15.2, "ni": 4.5, "cat": "dip", "stage": "STAGE_2_UPTREND", "sp": 0.012},
        {"sym": "000333.SZ", "name": "美的集团", "cl": "CN_CONS", "amt": 21.8, "cap": 5400.0, "px": 73.5, "d52": -14.2, "r60": -2.0, "ov": 24.0, "pos60": 48.0, "vh": 0.90, "pe": 13.8, "disc": 19.0, "roe": 22.8, "ni": 14.0, "cat": "dip", "stage": "STAGE_2_UPTREND", "sp": 0.013},
        {"sym": "601899.SH", "name": "紫金矿业", "cl": "CN_METAL", "amt": 31.4, "cap": 4650.0, "px": 17.6, "d52": -12.5, "r60": -0.8, "ov": 21.0, "pos60": 54.0, "vh": 0.92, "pe": 14.5, "disc": 21.0, "roe": 23.4, "ni": 48.0, "cat": "dip", "stage": "STAGE_2_UPTREND", "sp": 0.015},
        {"sym": "688111.SH", "name": "金山办公", "cl": "CN_SW", "amt": 22.0, "cap": 1420.0, "px": 308.0, "d52": -15.5, "r60": -2.5, "ov": 26.0, "pos60": 50.0, "vh": 0.91, "pe": 52.0, "disc": 6.0, "roe": 15.8, "ni": 24.0, "cat": "dip", "stage": "STAGE_2_UPTREND", "sp": 0.028},
        # ---- Defensive Hedge ETFs ----
        {"sym": "510880.SH", "name": "红利ETF", "cl": "CN_DIV", "amt": 15.6, "cap": 300.0, "px": 3.18, "d52": -4.0, "r60": 2.5, "ov": 14.0, "pos60": 62.0, "vh": 0.86, "pe": None, "disc": None, "roe": None, "ni": None, "cat": "hedge", "stage": "STAGE_2_UPTREND", "ac": "etf", "sp": 0.008},
        {"sym": "518880.SH", "name": "黄金ETF", "cl": "CN_GOLD", "amt": 22.4, "cap": 450.0, "px": 6.12, "d52": -2.5, "r60": 8.5, "ov": 9.0, "pos60": 78.0, "vh": 0.94, "pe": None, "disc": None, "roe": None, "ni": None, "cat": "hedge", "stage": "STAGE_2_UPTREND", "ac": "etf", "sp": 0.008},
        # ---- Filtered-Out Traps (Low-Cap STAR / BSE Micro-Cap / Heavy Overhang / Cold Small-Cap) ----
        {"sym": "688234.SH", "name": "天岳先进", "cl": "CN_SEMI", "amt": 5.2, "cap": 355.0, "px": 83.34, "d52": -55.9, "r60": -14.3, "ov": 61.0, "pos60": 42.0, "vh": 0.84, "pe": 1113.0, "disc": -2224.0, "roe": -3.2, "ni": 1930.5, "cat": "ignition", "stage": "STAGE_1_BASE", "ign": True, "sp": 0.025},
        {"sym": "688899.SH", "name": "科创中小票(未达200亿/10亿)", "cl": "CN_SEMI", "amt": 8.5, "cap": 172.0, "px": 46.2, "d52": -6.0, "r60": 28.0, "ov": 15.0, "pos60": 84.0, "vh": 1.40, "pe": 42.0, "disc": 5.0, "roe": 12.0, "ni": 30.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.028},
        {"sym": "830888.BJ", "name": "北交所微盘(流动性不足)", "cl": "CN_IND", "amt": 0.7, "cap": 32.0, "px": 18.5, "d52": -5.0, "r60": 35.0, "ov": 12.0, "pos60": 88.0, "vh": 1.60, "pe": 28.0, "disc": 10.0, "roe": 14.0, "ni": 25.0, "cat": "leader", "stage": "STAGE_2_UPTREND", "sp": 0.035},
        {"sym": "301299.SZ", "name": "冷门精密(边缘小票)", "cl": "CN_IND", "amt": 1.3, "cap": 48.0, "px": 24.5, "d52": -44.0, "r60": -9.5, "ov": 58.0, "pos60": 38.0, "vh": 0.80, "pe": 68.0, "disc": -85.0, "roe": 3.2, "ni": 25.0, "cat": "ignition", "stage": "STAGE_1_BASE", "ign": True, "sp": 0.024},
        {"sym": "002912.SZ", "name": "边缘材料(冷门反弹)", "cl": "CN_CHEM", "amt": 1.8, "cap": 62.0, "px": 18.2, "d52": -49.0, "r60": -11.0, "ov": 64.0, "pos60": 35.0, "vh": 0.78, "pe": 92.0, "disc": -120.0, "roe": 2.1, "ni": 30.0, "cat": "dip", "stage": "STAGE_1_BASE", "ign": True, "sp": 0.018},
        {"sym": "603911.SH", "name": "冷门机械(缩量低位)", "cl": "CN_IND", "amt": 1.1, "cap": 42.0, "px": 14.8, "d52": -51.0, "r60": -16.0, "ov": 67.0, "pos60": 32.0, "vh": 0.75, "pe": 55.0, "disc": -60.0, "roe": 4.0, "ni": 22.0, "cat": "dip", "stage": "STAGE_1_BASE", "ign": True, "sp": 0.018},
    ]

    vis_map = compute_liquidity_visibility_metrics(
        "CN",
        [
            {
                "symbol": s["sym"],
                "name": s["name"],
                "asset_class": s.get("ac", "equity"),
                "avg_amount_20d_yi": s["amt"],
                "market_cap_yi": s["cap"],
                "price": s["px"],
            }
            for s in specs
        ],
    )

    items: list[dict[str, Any]] = []
    for s in specs:
        px = s["px"]
        peak = px / max(0.25, 1.0 + s["d52"] / 100.0) if s["d52"] < -25 else None
        df = _make_series(
            px * (0.72 if s["r60"] > 0 else 1.08),
            px,
            peak_px=peak,
            pullback_tail=0.06 if s["cat"] == "dip" else 0.0,
            avg_amt_yi=s["amt"],
            spread_pct=float(s.get("sp", 0.015)),
        )
        feat = build_symbol_feature_frame(df)
        vp = {
            "poc": px * (0.94 if s["ov"] < 30 else 0.93),
            "val": px * 0.90,
            "vah": px * (1.02 if s["ov"] >= 50 else 0.99),
            "overhead_supply_pct": s["ov"] / 100.0,
        }
        avwaps = {"avwap_low60": px * 0.93}
        smc = {"structure": "BULL_HH_HL" if s["stage"] == "STAGE_2_UPTREND" else "RANGE_CONSOLIDATION", "last_swing_low": px * 0.91}
        sig_track_hint = "RIGHT_SIDE_LEADER" if (s["d52"] >= -20 and s["r60"] > 0 and s["ov"] < 30 and s.get("ac", "equity") == "equity") else "PULLBACK_DIP"
        tp = compute_trade_plan("CN", feat, avwaps, vp, smc, symbol=s["sym"], asset_class=s.get("ac", "equity"), is_intraday_bar=True, signal_track=sig_track_hint)
        # Simulate distant 52w T2 inflation for beaten-down low-position traps in legacy mode
        if s["ov"] >= 50:
            tp["target_1"] = round(px * 1.018, 2)
            tp["target_2"] = round(px * 1.32, 2)
            tp["rr_now"] = round((tp["target_2"] - px) / max(px - tp["stop_loss"], 0.1), 2)

        ac = s.get("ac", "equity")
        fund_raw = {
            "available": ac != "etf",
            "ttm_roe_pct": s["roe"],
            "roe_pct": s["roe"],
            "cfo_to_ni_pct": 1.25 if (s["roe"] or 0) >= 0 else 1.10,
            "rev_yoy_pct": 28.0 if ac != "etf" else None,
            "ni_yoy_pct": s["ni"],
            "rev_accel": 8.0 if ac != "etf" else None,
            "ni_accel": 25.0 if (s["ni"] or 0) >= 20 else 2.0,
            "net_margin_pct": -2.0 if (s["roe"] is not None and s["roe"] < 0) else 15.0,
        }
        fund_eval = score_fundamentals("CN", ac, fund_raw, "2026-12-11")
        vm = vis_map[s["sym"]]
        item: dict[str, Any] = {
            "symbol": s["sym"],
            "name": s["name"],
            "market": "CN",
            "asset_class": ac,
            "cluster": s["cl"],
            "category": s["cat"],
            "mainline_score": 76 if s["cat"] == "leader" else 62,
            "stage": {"code": s["stage"]},
            "smc": smc,
            "rrg": {"quadrant": "LEADING"},
            "volume_profile": vp,
            "overhead_supply_pct": s["ov"],
            "avwaps": avwaps,
            "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": False},
            "fundamentals": fund_eval,
            "bottom_vol_ignition": bool(s.get("ign", False)),
            "trade_plan": tp,
            "indicators": {
                "close": px,
                "above_bbi": True,
                "bbi_slope_up": True,
                "macd_dif": 1.1,
                "macd_dea": 0.4,
                "macd_hist": 1.4,
                "pos60_pct": s["pos60"],
                "vol_heat_20_120": s["vh"],
                "vol_ratio20": 1.4,
                "pocket_pivot": True,
                "vcp_squeeze": True,
                "ret_1d_pct": 1.8,
                "ret_5d_pct": 4.2,
                "ret_20d_pct": 11.0 if s["r60"] > 0 else 3.0,
                "ret_60d_pct": s["r60"],
                "dist_high252_pct": s["d52"],
                "rs_excess60_pct": s["r60"] - 4.0,
                "resid_ir60": 1.5 if s["r60"] > 0 else -0.4,
                "rs_new_high_60": s["d52"] >= -5.0 and s["r60"] > 15.0,
                "ema10": float(feat["ema10"].iloc[-2]),
                "ema20": float(feat["ema20"].iloc[-2]),
                "ema50": float(feat["ema50"].iloc[-2]),
            },
            "valuation": {
                "forward_pe": s["pe"],
                "trailing_pe": s["pe"],
                "pe_discount_pct": s["disc"],
                "peer_premium_pct": abs(s["disc"]) if (s["disc"] is not None and s["disc"] < 0) else 0.0,
                "drawdown_52w_pct": abs(s["d52"]),
                "quality_grade": fund_eval["grade"] if ac != "etf" else None,
                "roe_pct": s["roe"],
                "cfo_to_ni_pct": fund_raw["cfo_to_ni_pct"],
                "rev_yoy_pct": fund_raw["rev_yoy_pct"],
                "ni_yoy_pct": s["ni"],
                "rev_accel_pct": fund_raw["rev_accel"],
                "ni_accel_pct": fund_raw["ni_accel"],
                "net_margin_pct": fund_raw["net_margin_pct"],
            },
            "visibility": vm,
            "visibility_tier": vm["visibility_tier"],
            "visibility_boost": vm["visibility_boost"],
            "liquidity_pct_rank": vm["liquidity_pct_rank"],
            "track_a_liquidity_ok": vm["track_a_liquidity_ok"],
            "avg_amount_20d_yi": s["amt"],
            "market_cap_yi": s["cap"],
        }
        items.append(item)
    return items


def _score_for_regime(items: list[dict[str, Any]], regime_res: dict[str, Any]) -> list[dict[str, Any]]:
    state = regime_res["regime_state"]
    budget = 85 if state == "RISK_ON" else (60 if state == "NEUTRAL" else 35)
    now_cn = datetime(2026, 12, 11, 14, 0, 0, tzinfo=TZ_CN)
    scored: list[dict[str, Any]] = []
    for raw in items:
        it = dict(raw)
        tp = it["trade_plan"]
        dt = evaluate_dual_track_profile(it, market="CN", regime_state=state)
        it["dual_track"] = dt
        it["signal_track"] = dt["assigned_track"]
        it["signal_track_label"] = dt["assigned_track_label"]
        rr_pack = compute_resistance_aware_rr(
            "CN",
            current_price=tp["price"],
            buy_zone_mid=0.5 * (tp["ideal_buy_low"] + tp["ideal_buy_high"]),
            stop_loss=tp["stop_loss"],
            target_1=tp["target_1"],
            target_2=tp["target_2"],
            overhang_90d_pct=float(it["overhead_supply_pct"]),
            is_etf=(it["asset_class"] == "etf"),
        )
        sc, tier, lbl, pil = ce.compute_five_pillar_conviction(
            "CN",
            it,
            category=it["category"],
            valuation=it["valuation"],
            net_rr=rr_pack["effective_rr"],
            macro_budget_pct=budget,
            mainline_score=it["mainline_score"],
            signal_track=dt["assigned_track"],
            regime_state=state,
            now_dt=now_cn,
        )
        dp = build_decision_plan(
            symbol=it["symbol"],
            market="CN",
            current_price=tp["price"],
            buy_zone_low=tp["ideal_buy_low"],
            buy_zone_high=tp["ideal_buy_high"],
            buy_zone_anchor_label=tp["buy_zone_anchor_label"],
            breakout_pivot=tp["breakout_trigger"],
            chase_redline=tp["chase_redline"],
            stop_loss_price=tp["stop_loss"],
            stop_loss_anchor_label=tp["stop_loss_anchor_label"],
            target_1=tp["target_1"],
            target_1_label=tp["target_1_label"],
            target_2=tp["target_2"],
            target_2_label=tp["target_2_label"],
            conviction_score=sc,
            conviction_tier=tier,
            signal_track=dt["assigned_track"],
            signal_track_label=dt["assigned_track_label"],
            overhang_90d_pct=float(it["overhead_supply_pct"]),
            campaign_max_pct=12.0 if tier in {"A", "B"} else 0.0,
            equity=1_000_000.0,
            base_risk_pct=0.5,
            breakout_vol_ok=(dt["assigned_track"] == "RIGHT_SIDE_LEADER" and state == "RISK_ON"),
            is_intraday=True,
            pillars=pil,
            now_dt=now_cn,
        )
        it["conviction_score"] = sc
        it["raw_total_score"] = int(pil.get("raw_total_score", sc))
        it["conviction_tier"] = tier
        it["conviction_label"] = dp.conviction_label
        it["min_lot_risk_pct"] = dp.min_lot_risk_pct
        it["pillars"] = pil
        it["decision_plan"] = dp.to_dict()
        it["net_reward_risk"] = rr_pack["effective_rr"]
        scored.append(it)
    return scored


def _board_tag_cn(sym: str, ac: str = "equity") -> str:
    bi = classify_cn_board_regime(sym, "CN", ac)
    return str(bi["label_cn"])


def _print_table(title: str, rows: list[dict[str, Any]], *, legacy: bool = False) -> None:
    print(f"\n### {title}")
    if legacy:
        print("| # | 标的 | 板块弹性 | 日均成交额 | 所属轨道 | 动作状态 | 买区 vs 现价 | 止损(锚点) | 五维得分 (宏/趋/量/估/赔 → 总分) |")
        print("|---:|---|---|---:|---|---|---|---|---|")
    else:
        print("| # | 标的 | 板块弹性 | 日均成交额 | 所属轨道 | 动作状态 | 买区 vs 现价 | 止损(锚点/宽%) | 等风险仓位 (¥100万/0.5%预算) | 五维得分 (宏/趋/量/估/赔 → 总分) |")
        print("|---:|---|---|---:|---|---|---|---|---|---|")
    for idx, x in enumerate(rows[:10], 1):
        tp = x["trade_plan"]
        b_tag = _board_tag_cn(x["symbol"], x.get("asset_class", "equity"))
        if legacy:
            sc, p = _legacy_score_before(x)
            p_str = f"{p['p1']}/{p['p2']}/{p['p3']}/{p['p4']}/{p['p5']} → **{sc}**"
            track = "单一低位尺(无分轨)"
            act = "A级·真金白银击球(等回踩矛盾)" if x["overhead_supply_pct"] >= 50 else "旧版评分"
            bz = f"{tp['ideal_buy_low']:.2f}~{tp['price']:.2f} vs {tp['price']:.2f}"
            sl = f"{tp['stop_loss']:.2f} (硬写EMA50)"
            print(f"| {idx} | {x['symbol']} {x['name']} | {b_tag} | {x['avg_amount_20d_yi']:.1f}亿 | {track} | {act} | {bz} | {sl} | {p_str} |")
        else:
            p = x["pillars"]
            dp = x["decision_plan"]
            raw_tot = int(p.get("raw_total_score", x["conviction_score"]))
            sc_tag = f"{x['conviction_score']}(原{raw_tot})" if raw_tot > int(x["conviction_score"]) else f"{x['conviction_score']}"
            p_str = f"{p['macro_regime']}/{p['trend_alpha']}/{p['volume_pattern']}/{p['valuation_quality']}/{p['rr_structure']} → **{sc_tag} ({x['conviction_tier']}级)**"
            track = x.get("signal_track_label") or "-"
            act = f"{dp['action_state_label']} / {dp['conviction_label']}"
            bz = f"{dp['buy_zone_low']:.2f}~{dp['buy_zone_high']:.2f} vs {dp['current_price']:.2f}"
            sl = f"{dp['stop_loss_price']:.2f} ({dp['stop_loss_anchor_label']}, -{dp['stop_width_pct']:.1f}%)"
            if dp["exec_shares"] > 0:
                rp = f"{dp['tranche_exec_pct']:.1f}% / {dp['exec_shares']}股 (亏¥{dp['exec_risk_amount']:.0f})"
            else:
                mlr = float(dp.get("min_lot_risk_pct") or 0.0)
                rp = f"0股 (最小手风险{mlr:.2f}%>0.50%)" if mlr > 0 else "0股"
            print(f"| {idx} | {x['symbol']} {x['name']} | {b_tag} | {x['avg_amount_20d_yi']:.1f}亿 | {track} | {act} | {bz} | {sl} | {rp} | {p_str} |")


def main() -> int:
    universe = _build_audit_universe()

    # 1. LEGACY BEFORE ranking (regardless of market regime — always rewards cold low-position traps!)
    legacy_ranked = sorted(universe, key=lambda x: _legacy_score_before(x)[0], reverse=True)
    _print_table("升级前 (BEFORE) — 旧版单一低位尺 Top 10（行情好也推冷门/重套牢反弹票）", legacy_ranked, legacy=True)

    # 2. UPGRADED AFTER — RISK_ON Cross-Section
    risk_on = MarketRegimeDetector.detect(
        "CN",
        index_metrics=[
            {"symbol": "510300.SH", "label": "沪深300", "price": 4.28, "ema20": 4.10, "ema60": 3.90, "ret_5d_pct": 3.4},
            {"symbol": "159915.SZ", "label": "创业板指", "price": 2.52, "ema20": 2.34, "ema60": 2.15, "ret_5d_pct": 5.1},
            {"symbol": "588000.SH", "label": "科创50", "price": 1.21, "ema20": 1.11, "ema60": 1.00, "ret_5d_pct": 5.8},
        ],
        pct_above_ema20=0.74,
        zt_count=92,
        dt_count=4,
        new_high_ratio=0.81,
        cn_amt_ratio=1.25,
    )
    scored_on = _score_for_regime(universe, risk_on)
    top_on, meta_on = route_dual_track_portfolio(scored_on, market="CN", regime_result=risk_on, max_picks=10)
    print(f"\n[RISK_ON 判定] state={risk_on['regime_state']} score={risk_on['score']} | {risk_on['summary']}")
    print(
        f"[配额路由] Track A={meta_on['actual_track_a_count']}/{meta_on['target_track_a_slots']}, "
        f"Track B={meta_on['actual_track_b_count']}, Hedge={meta_on['actual_hedge_count']}, "
        f"板块分布={meta_on.get('board_counts')}, 拦截困境/重套牢={meta_on['turnaround_excluded_count']}"
    )
    _print_table("升级后 (AFTER) — RISK_ON 强行情截面 Top 10（主板+创业板+科创板公平竞争 + 风险平价控仓）", top_on, legacy=False)

    # 3. UPGRADED AFTER — RISK_OFF Cross-Section
    risk_off = MarketRegimeDetector.detect(
        "CN",
        index_metrics=[
            {"symbol": "510300.SH", "label": "沪深300", "price": 3.60, "ema20": 3.82, "ema60": 3.98, "ret_5d_pct": -3.9},
            {"symbol": "159915.SZ", "label": "创业板指", "price": 1.85, "ema20": 2.08, "ema60": 2.24, "ret_5d_pct": -5.6},
            {"symbol": "588000.SH", "label": "科创50", "price": 0.86, "ema20": 0.99, "ema60": 1.08, "ret_5d_pct": -6.3},
        ],
        pct_above_ema20=0.24,
        zt_count=14,
        dt_count=39,
        new_high_ratio=0.14,
        cn_amt_ratio=0.76,
    )
    scored_off = _score_for_regime(universe, risk_off)
    top_off, meta_off = route_dual_track_portfolio(scored_off, market="CN", regime_result=risk_off, max_picks=10)
    print(f"\n[RISK_OFF 判定] state={risk_off['regime_state']} score={risk_off['score']} | {risk_off['summary']}")
    print(f"[配额路由] Track A={meta_off['actual_track_a_count']}/{meta_off['target_track_a_slots']}, Track B={meta_off['actual_track_b_count']}, Hedge={meta_off['actual_hedge_count']}, 防守提示={meta_off['cash_defense_message']}")
    _print_table("升级后 (AFTER) — RISK_OFF 弱行情截面 Top 10（防守避险+高安全边际，严控追高）", top_off, legacy=False)

    # 4. TianYue (688234.SH) Before vs After Diagnostic Card
    ty = next(x for x in scored_on if x["symbol"] == "688234.SH")
    old_sc, old_p = _legacy_score_before(ty)
    new_p = ty["pillars"]
    dp = ty["decision_plan"]
    print("\n### 688234.SH 天岳先进 专项排雷对比 (BEFORE vs AFTER)")
    print(f"- 升级前: 总分={old_sc} (宏{old_p['p1']}/趋{old_p['p2']}/量{old_p['p3']}/估{old_p['p4']}/赔{old_p['p5']}) | 可挤进前排 | 买区上限=现价83.34 | 止损随跌下移 | 258/273碎股")
    print(
        f"- 升级后: 总分={ty['conviction_score']} ({ty['conviction_tier']}级 · {dp['conviction_label']}) "
        f"(宏{new_p['macro_regime']}/趋{new_p['trend_alpha']}≤15/量{new_p['volume_pattern']}/估{new_p['valuation_quality']}≤8/赔{new_p['rr_structure']}≤10) | "
        f"轨道={ty['signal_track_label']} (Track A禁入) | 买区={dp['buy_zone_low']}~{dp['buy_zone_high']} vs 现价{dp['current_price']} ({dp['action_state_label']}) | "
        f"静态止损={dp['stop_loss_price']}({dp['stop_loss_anchor_label']}) | 失效底线={dp['invalidation_rule']} | 核心阻力={dp['core_resistance_notes']}"
    )
    # 5. Board-Tiered Liquidity & 10cm vs 20cm Risk-Parity Audit Summary
    star_small = next(x for x in scored_on if x["symbol"] == "688899.SH")
    bse_micro = next(x for x in scored_on if x["symbol"] == "830888.BJ")
    print("\n### 板块流动性分层与 10cm vs 20cm 等风险控仓校验")
    print(f"- 科创板未达 200亿/10亿 门槛 (`688899.SH`, 172亿/8.5亿): visibility_tier={star_small['visibility_tier']}, dynamic_eligible={star_small['visibility']['dynamic_eligible']}, track_a_eligible={star_small['dual_track']['track_a_eligible']}")
    print(f"- 北交所微盘股 (`830888.BJ`, 32亿/0.7亿): visibility_tier={bse_micro['visibility_tier']}, dynamic_eligible={bse_micro['visibility']['dynamic_eligible']}, track_a_eligible={bse_micro['dual_track']['track_a_eligible']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
