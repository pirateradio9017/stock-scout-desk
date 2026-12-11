"""Permanent Invariant & Regression Gate for Universe Pool, Regime Router & DecisionPlan SSOT.

Covers all Phase 5 verification requirements:
  1. TianYue Advanced (688234.SH) 5-point regression fixture (PE=1113, peer_premium=2224%,
     ROE=-3.2%, net_profit_yoy=+1930.5%, ret_60d=-14.3%, dist_52w_high=-55.9%, overhang=61%,
     intraday 83.34 -> 82.78 static buy_zone_high & stop_loss, WAIT_PULLBACK label separation).
  2. Market Regime Adaptive Routing (`RISK_ON` 70/30 leader-led vs `RISK_OFF` defensive/cash).
  3. Two-Tier High-Visibility Live Universe Pool (CN 300~400 & US 200~300 hard gates + cache).
  4. List API (`/api/picks`) vs Detail API (`/api/stock/<sym>`) 100% SSOT parity + exact
     A-share 100-share board-lot & STAR >=200 100-multiple rounding (zero 258/273 odd lots).
  5. Intraday Time-Aware Copy Gate (`10:30` & `14:00` CN outputs contain strictly 0 occurrences
     of "尾盘", using "盘中偏离日内均价(VWAP)" instead).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
QROOT = APP_ROOT / "quant-research-desk"
if str(QROOT) not in sys.path:
    sys.path.insert(0, str(QROOT))

from advisor.advanced_signals import build_symbol_feature_frame  # noqa: E402
from advisor.playbooks import compute_trade_plan, evaluate_stock_fusion, score_fundamentals  # noqa: E402
from backend import conviction_engine as ce  # noqa: E402
from backend import engine as eng  # noqa: E402
from backend import picks_engine as pe  # noqa: E402
from backend.decision_plan import (  # noqa: E402
    build_decision_plan,
    classify_cn_board_regime,
    compute_resistance_aware_rr,
    compute_static_buy_zone_and_stop,
    extract_confirmed_eod_anchors,
    is_tail_session_window,
    round_ashare_shares,
    round_market_shares,
    sanitize_intraday_tail_copy,
)
from backend.regime_router import (  # noqa: E402
    MarketRegimeDetector,
    evaluate_dual_track_profile,
    route_dual_track_portfolio,
)
from backend.universe_pool import (  # noqa: E402
    build_active_universe,
    compute_liquidity_visibility_metrics,
    load_or_refresh_active_universe_cache,
)

TZ_CN = timezone(timedelta(hours=8))
TZ_ET = ZoneInfo("America/New_York")


def _make_ohlcv(
    closes: np.ndarray,
    *,
    start: str = "2025-09-01",
    avg_turnover_cny: float = 1.5e9,
    spread_pct: float = 0.015,
) -> pd.DataFrame:
    n = len(closes)
    dates = pd.bdate_range(start, periods=n)
    c = np.asarray(closes, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]]) * 0.998
    h = np.maximum(o, c) * (1.0 + spread_pct)
    l = np.minimum(o, c) * (1.0 - spread_pct)
    vol = np.maximum(1000.0, avg_turnover_cny / np.maximum(c, 0.1))
    amt = c * vol
    return pd.DataFrame(
        {
            "date_str": [d.strftime("%Y-%m-%d") for d in dates],
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "raw_close": c,
            "volume": vol,
            "amount": amt,
        }
    )


# ---------------------------------------------------------------------------
# 1. TianYue Advanced (688234.SH) 5-Point Regression Fixture
# ---------------------------------------------------------------------------


def test_tianyue_688234_regression_all_five_invariants() -> None:
    """Reproduce exact 688234.SH failure mode and assert all 5 architectural invariants hold."""
    # Construct 160-bar downtrend/base series: 52w high ~189, 60d ago ~97.2, prev EOD close 80.5,
    # live intraday bounces to 83.34 then drops to 82.78 (still above EOD structural buy zone ~76-80).
    p1 = np.linspace(189.0, 97.2, 100)
    p2 = np.linspace(97.2, 74.0, 48)
    p3 = np.linspace(74.5, 80.5, 11)
    closes_t1 = np.concatenate([p1, p2, p3, [83.34]])
    closes_t2 = np.concatenate([p1, p2, p3, [82.78]])

    df_t1 = _make_ohlcv(closes_t1, avg_turnover_cny=5.2e8, spread_pct=0.018)
    df_t2 = _make_ohlcv(closes_t2, avg_turnover_cny=5.2e8, spread_pct=0.018)
    feat_t1 = build_symbol_feature_frame(df_t1)
    feat_t2 = build_symbol_feature_frame(df_t2)

    vp = {"poc": 78.0, "val": 75.5, "vah": 84.5, "resist_hvn": 85.0, "overhead_supply_pct": 0.61}
    avwaps = {"avwap_low60": 77.2, "avwap_high60": 118.0}
    smc = {"structure": "RANGE_CONSOLIDATION", "last_swing_low": 73.2, "last_swing_high": 85.0}

    # Verify static confirmed-EOD trade plan invariance across intraday 83.34 -> 82.78 drop!
    plan_t1 = compute_trade_plan("CN", feat_t1, avwaps, vp, smc, symbol="688234.SH", is_intraday_bar=True, signal_track="PULLBACK_DIP")
    plan_t2 = compute_trade_plan("CN", feat_t2, avwaps, vp, smc, symbol="688234.SH", is_intraday_bar=True, signal_track="PULLBACK_DIP")

    # (4) Intraday price 83.34 -> 82.78: buy_zone_high & stop_loss_price MUST stay 100% STATIC!
    assert plan_t1["price"] == pytest.approx(83.34, abs=0.01)
    assert plan_t2["price"] == pytest.approx(82.78, abs=0.01)
    assert plan_t1["ideal_buy_high"] == plan_t2["ideal_buy_high"], (
        f"buy_zone_high drifted intraday: {plan_t1['ideal_buy_high']} -> {plan_t2['ideal_buy_high']}"
    )
    assert plan_t1["ideal_buy_low"] == plan_t2["ideal_buy_low"]
    assert plan_t1["stop_loss"] == plan_t2["stop_loss"], (
        f"stop_loss drifted downward intraday: {plan_t1['stop_loss']} -> {plan_t2['stop_loss']}"
    )
    assert plan_t1["stop_loss_anchor_label"] == plan_t2["stop_loss_anchor_label"]
    assert plan_t1["stop_loss_anchor_label"], "stop_loss_anchor_label must identify the exact formula anchor"
    # Buy zone upper bound must NOT equal current_price (decoupled from live close!)
    assert plan_t1["ideal_buy_high"] < 83.34
    assert plan_t2["ideal_buy_high"] < 82.78

    # Exact TianYue fundamentals: ROE=-3.2%, net_profit_yoy=+1930.5% (low-base turnaround trap)
    fund_raw = {
        "available": True,
        "source": "PIT_SINA",
        "ttm_roe_pct": -3.2,
        "roe_pct": -3.2,
        "cfo_to_ni_pct": 1.35,
        "rev_yoy_pct": 38.0,
        "ni_yoy_pct": 1930.5,
        "rev_accel": 15.0,
        "ni_accel": 400.0,
        "deducted_net_profit": -1.2e8,
        "net_margin_pct": -2.1,
    }
    fund_eval = score_fundamentals("CN", "equity", fund_raw, "2026-12-11")
    # Negative ROE / negative recurring profit MUST NEVER earn Grade A (capped at <= B)
    assert fund_eval["grade"] in {"B", "C", "D"}

    tianyue_item: dict[str, Any] = {
        "symbol": "688234.SH",
        "name": "天岳先进",
        "market": "CN",
        "asset_class": "equity",
        "cluster": "CN_SEMI",
        "as_of_date": "2026-12-11",
        "action": "WAIT_PULLBACK",
        "action_label": "好票等回踩",
        "fusion_score": 76.0,
        "stage": {"code": "STAGE_1_BASE", "short_cn": "一阶段筑底", "tone": "neutral"},
        "smc": smc,
        "rrg": {"quadrant": "LEADING", "rs_ratio": 103.0, "rs_momentum": 102.0},
        "volume_profile": vp,
        "avwaps": avwaps,
        "veto": {"blacklist_veto": False, "ice_veto": False, "overheat_brake": False, "supply_fade_warn": False},
        "fundamentals": fund_eval,
        "triggered_playbooks": ["P4_LIQUIDITY_SWEEP"],
        "triggered_labels": ["P4·趋势扫损回收"],
        "bottom_vol_ignition": True,
        "cn_spot_valuation": {"pe_ttm": 1113.0, "pe_dyn": 1113.0, "pb": 7.8, "total_cap_yi": 355.0},
        "avg_amount_20d_yi": 5.2,
        "indicators": {
            "close": 83.34,
            "above_bbi": True,
            "bbi_slope_up": True,
            "macd_dif": 1.2,
            "macd_dea": 0.4,
            "macd_hist": 1.6,
            "pos60_pct": 42.0,
            "vol_heat_20_120": 0.90,
            "vol_ratio20": 1.45,
            "pocket_pivot": True,
            "vcp_squeeze": True,
            "ret_1d_pct": 3.5,
            "ret_5d_pct": 11.2,
            "ret_20d_pct": 4.0,
            "ret_60d_pct": -14.3,
            "dist_high252_pct": -55.9,
            "atr_ratio": 1.1,
            "ema10": 78.8,
            "ema20": 77.6,
            "ema50": 86.2,
        },
        "trade_plan": plan_t1,
    }

    # Build valuation with peer median PE = 47.87 -> peer_premium = ~2225% (pe_discount_pct = -2225%)
    val = ce.build_setup_valuation(
        "CN",
        tianyue_item,
        cn_spot_val=tianyue_item["cn_spot_valuation"],
        cn_cluster_pe=47.87,
    )
    assert val["peer_premium_pct"] > 2000.0
    assert val["roe_pct"] == pytest.approx(-3.2, abs=0.1)

    # (1) Dual-track check: MUST NEVER enter Track A (RIGHT_SIDE_LEADER); must be turnaround_watch_only!
    dt = evaluate_dual_track_profile(
        {**tianyue_item, "valuation": val, "category": "ignition"},
        market="CN",
        regime_state="RISK_ON",
    )
    assert dt["track_a_eligible"] is False
    assert dt["assigned_track"] != "RIGHT_SIDE_LEADER"
    assert dt["turnaround_watch_only"] is True
    assert any("52周高点" in r for r in dt["track_a_block_reasons"])
    assert any("60日涨幅" in r for r in dt["track_a_block_reasons"])
    assert any("套牢" in r for r in dt["track_a_block_reasons"])

    # (2) & (3) Five-pillar conviction hard caps: valuation_quality <= 8/20, trend_alpha <= 15/25,
    # and resistance-aware R:R capped <= 10/20 when T1 (84.5/85.0) net_rr_t1 < 0.8!
    rr_pack = compute_resistance_aware_rr(
        "CN",
        current_price=83.34,
        buy_zone_mid=0.5 * (plan_t1["ideal_buy_low"] + plan_t1["ideal_buy_high"]),
        stop_loss=plan_t1["stop_loss"],
        target_1=plan_t1["target_1"],
        target_2=plan_t1["target_2"],
        overhang_90d_pct=61.0,
    )
    score, tier, conv_lbl, pillars = ce.compute_five_pillar_conviction(
        "CN",
        tianyue_item,
        category="ignition",
        valuation=val,
        net_rr=rr_pack["effective_rr"],
        macro_budget_pct=85,
        mainline_score=74,
        signal_track=dt["assigned_track"],
        regime_state="RISK_ON",
    )
    assert pillars["valuation_quality"] <= 8, f"Expected valuation_quality <= 8, got {pillars['valuation_quality']}"
    assert pillars["trend_alpha"] <= 15, f"Expected trend_alpha <= 15, got {pillars['trend_alpha']}"
    if rr_pack["net_rr_market_t1"] is not None and rr_pack["net_rr_market_t1"] < 0.8:
        assert pillars["rr_structure"] <= 10, f"Expected rr_structure <= 10 when net_rr_t1<0.8, got {pillars['rr_structure']}"

    # (5) DecisionPlan WAIT_PULLBACK geometry & strict label non-contradiction + risk field separation
    dp = build_decision_plan(
        symbol="688234.SH",
        market="CN",
        current_price=83.34,
        buy_zone_low=plan_t1["ideal_buy_low"],
        buy_zone_high=plan_t1["ideal_buy_high"],
        buy_zone_anchor_label=plan_t1["buy_zone_anchor_label"],
        breakout_pivot=plan_t1["breakout_trigger"],
        chase_redline=plan_t1["chase_redline"],
        stop_loss_price=plan_t1["stop_loss"],
        stop_loss_anchor_label=plan_t1["stop_loss_anchor_label"],
        target_1=plan_t1["target_1"],
        target_1_label=plan_t1["target_1_label"],
        target_2=plan_t1["target_2"],
        target_2_label=plan_t1["target_2_label"],
        conviction_score=score,
        conviction_tier="A",  # Even if tier were hypothetically A, WAIT_PULLBACK MUST forbid 真金白银击球!
        signal_track=dt["assigned_track"],
        signal_track_label=dt["assigned_track_label"],
        overhang_90d_pct=61.0,
        campaign_max_pct=6.0,
        equity=1_000_000.0,
        is_intraday=True,
        pillars=pillars,
    )
    assert dp.action_state == "WAIT_PULLBACK"
    assert dp.current_price > dp.buy_zone_high
    assert "真金白银击球" not in dp.conviction_label
    assert "真金白银击球" not in dp.action_state_label
    assert "真金白银击球" not in conv_lbl
    # Overhead supply belongs strictly in core_resistance_notes, NEVER in invalidation_rule!
    assert any("套牢筹码" in n for n in dp.core_resistance_notes)
    assert "套牢筹码" not in dp.invalidation_rule
    assert "跌破止损位" in dp.invalidation_rule
    # STAR 688234.SH share count follows real SSE STAR rule (0 or >=200 with 1-share increment)
    assert dp.exec_shares == 0 or dp.exec_shares >= 200


# ---------------------------------------------------------------------------
# 2. Market Regime Adaptive Routing (`RISK_ON` vs `RISK_OFF`)
# ---------------------------------------------------------------------------


def _make_candidate(
    symbol: str,
    name: str,
    *,
    market: str = "CN",
    price: float = 100.0,
    dist_52w: float = -4.0,
    ret_60d: float = 32.0,
    ret_20d: float = 14.0,
    overhang: float = 12.0,
    avg_amt_yi: float = 35.0,
    liq_rank: float = 0.94,
    roe: float = 22.0,
    pe: float = 28.0,
    conv_score: int = 80,
    conv_tier: str = "A",
    category: str = "leader",
    cluster: str = "CN_SEMI",
    asset_class: str = "equity",
    stage_code: str = "STAGE_2_UPTREND",
    vis_tier: str = "CORE_LEADER",
    vis_boost: float = 5.0,
    track_a_liq_ok: bool = True,
) -> dict[str, Any]:
    atr = price * 0.028
    ema10 = price * 0.96
    return {
        "symbol": symbol,
        "name": name,
        "market": market,
        "asset_class": asset_class,
        "cluster": cluster,
        "category": category,
        "conviction_score": conv_score,
        "conviction_tier": conv_tier,
        "mainline_score": 78,
        "stage": {"code": stage_code},
        "veto": {"ice_veto": False, "blacklist_veto": False},
        "overhead_supply_pct": overhang,
        "volume_profile": {"overhead_supply_pct": overhang / 100.0},
        "valuation": {"forward_pe": pe, "roe_pct": roe, "pe_discount_pct": 8.0},
        "avg_amount_20d_yi": avg_amt_yi,
        "liquidity_pct_rank": liq_rank,
        "visibility_tier": vis_tier,
        "visibility_boost": vis_boost,
        "track_a_liquidity_ok": track_a_liq_ok,
        "trade_plan": {
            "price": price,
            "atr14": atr,
            "atr14_eod": atr,
            "stop_loss": round(price * 0.92, 2),
            "target_1": round(price + 2.5 * atr, 2),
            "target_2": round(price + 4.0 * atr, 2),
        },
        "indicators": {
            "close": price,
            "above_bbi": True,
            "ema10": ema10,
            "ema10_eod": ema10,
            "ema20": price * 0.93,
            "dist_high252_pct": dist_52w,
            "ret_60d_pct": ret_60d,
            "ret_20d_pct": ret_20d,
            "rs_excess60_pct": ret_60d - 5.0,
            "resid_ir60": 1.6 if ret_60d > 0 else -0.6,
            "rs_new_high_60": dist_52w >= -5.0 and ret_60d > 15.0,
        },
    }


def test_regime_adaptive_dual_track_routing_risk_on_vs_risk_off() -> None:
    """In RISK_ON, high-visibility Track A leaders take >=70% Top seats; cold/heavy-overhang traps never surpass them."""
    # Strong RISK_ON cross-section (CSI300/ChiNext/STAR50 all bullish stack, 72% above EMA20, zt=85/dt=3)
    risk_on = MarketRegimeDetector.detect(
        "CN",
        index_metrics=[
            {"symbol": "510300.SH", "label": "沪深300", "price": 4.25, "ema20": 4.10, "ema60": 3.92, "ret_5d_pct": 3.1},
            {"symbol": "159915.SZ", "label": "创业板指", "price": 2.48, "ema20": 2.34, "ema60": 2.18, "ret_5d_pct": 4.6},
            {"symbol": "588000.SH", "label": "科创50", "price": 1.18, "ema20": 1.10, "ema60": 1.01, "ret_5d_pct": 5.2},
        ],
        pct_above_ema20=0.72,
        zt_count=85,
        dt_count=3,
        new_high_ratio=0.79,
        cn_amt_ratio=1.22,
    )
    assert risk_on["regime_state"] == "RISK_ON"
    assert risk_on["track_a_ratio"] == pytest.approx(0.70)
    assert risk_on["allow_chase_exemption"] is True

    # Build mixed cross-section: 8 liquid near-high Track A leaders + 3 clean Track B dips
    # + 2 low-position heavy-overhang turnaround traps + 2 cold illiquid small-caps + 2 defensive ETFs
    pool = [
        _make_candidate("300308.SZ", "中际旭创", dist_52w=-2.1, ret_60d=42.0, overhang=8.0, avg_amt_yi=68.0, liq_rank=0.99, cluster="CN_AI"),
        _make_candidate("300502.SZ", "新易盛", dist_52w=-3.5, ret_60d=38.0, overhang=10.0, avg_amt_yi=54.0, liq_rank=0.97, cluster="CN_AI"),
        _make_candidate("688256.SH", "寒武纪", dist_52w=-4.0, ret_60d=48.0, overhang=9.0, avg_amt_yi=62.0, liq_rank=0.98, cluster="CN_SEMI"),
        _make_candidate("688041.SH", "海光信息", dist_52w=-5.2, ret_60d=31.0, overhang=14.0, avg_amt_yi=46.0, liq_rank=0.95, cluster="CN_SEMI"),
        _make_candidate("300750.SZ", "宁德时代", dist_52w=-6.0, ret_60d=26.0, overhang=12.0, avg_amt_yi=85.0, liq_rank=1.00, cluster="CN_NEW_ENERGY"),
        _make_candidate("601138.SH", "工业富联", dist_52w=-7.8, ret_60d=24.0, overhang=15.0, avg_amt_yi=48.0, liq_rank=0.96, cluster="CN_TECH"),
        _make_candidate("002371.SZ", "北方华创", dist_52w=-8.5, ret_60d=22.0, overhang=17.0, avg_amt_yi=32.0, liq_rank=0.92, cluster="CN_CHIP_EQ"),
        _make_candidate("300274.SZ", "阳光电源", dist_52w=-9.0, ret_60d=19.0, overhang=18.0, avg_amt_yi=38.0, liq_rank=0.93, cluster="CN_NEW_ENERGY"),
        # Clean Track B quality pullbacks
        _make_candidate("600036.SH", "招商银行", dist_52w=-14.0, ret_60d=-2.0, overhang=24.0, avg_amt_yi=22.0, liq_rank=0.86, category="dip", cluster="CN_BANK", conv_score=84),
        _make_candidate("000333.SZ", "美的集团", dist_52w=-15.0, ret_60d=-1.5, overhang=26.0, avg_amt_yi=19.0, liq_rank=0.84, category="dip", cluster="CN_CONS", conv_score=83),
        _make_candidate("601899.SH", "紫金矿业", dist_52w=-12.0, ret_60d=-0.5, overhang=22.0, avg_amt_yi=28.0, liq_rank=0.89, category="dip", cluster="CN_METAL", conv_score=82),
        # Low-position heavy-overhang turnaround traps (even with high nominal score!)
        _make_candidate("688234.SH", "天岳先进", dist_52w=-55.9, ret_60d=-14.3, overhang=61.0, avg_amt_yi=5.2, liq_rank=0.45, roe=-3.2, pe=1113.0, conv_score=89, category="ignition", stage_code="STAGE_1_BASE"),
        _make_candidate("002999.SZ", "重套牢反弹票", dist_52w=-48.0, ret_60d=-12.0, overhang=58.0, avg_amt_yi=8.0, liq_rank=0.55, roe=4.0, pe=45.0, conv_score=90, category="dip", stage_code="STAGE_1_BASE"),
        # Cold obscure illiquid small-caps
        _make_candidate("301999.SZ", "冷门边缘小票A", dist_52w=-3.0, ret_60d=35.0, overhang=10.0, avg_amt_yi=1.4, liq_rank=0.12, conv_score=91, vis_tier="COLD_ILLIQUID", vis_boost=-10.0, track_a_liq_ok=False),
        # Defensive ETFs
        _make_candidate("510880.SH", "红利ETF", dist_52w=-4.0, ret_60d=3.0, overhang=12.0, avg_amt_yi=14.0, liq_rank=0.85, category="hedge", asset_class="etf", cluster="CN_DIV", conv_score=81),
        _make_candidate("518880.SH", "黄金ETF", dist_52w=-2.0, ret_60d=9.0, overhang=8.0, avg_amt_yi=20.0, liq_rank=0.88, category="hedge", asset_class="etf", cluster="CN_GOLD", conv_score=82),
    ]

    top10_on, meta_on = route_dual_track_portfolio(pool, market="CN", regime_result=risk_on, max_picks=10)
    assert len(top10_on) == 10
    # Top seats MUST be dominated by Track A high-visibility leaders (7/10 = 70%)
    assert meta_on["actual_track_a_count"] >= 7
    assert all(x["signal_track"] == "RIGHT_SIDE_LEADER" for x in top10_on[:7])
    picked_syms_on = {x["symbol"] for x in top10_on}
    assert "688234.SH" not in picked_syms_on
    assert "002999.SZ" not in picked_syms_on
    assert "301999.SZ" not in picked_syms_on

    # Weak RISK_OFF cross-section (all indices bear stack, 24% above EMA20, zt=12/dt=36)
    risk_off = MarketRegimeDetector.detect(
        "CN",
        index_metrics=[
            {"symbol": "510300.SH", "label": "沪深300", "price": 3.62, "ema20": 3.82, "ema60": 3.98, "ret_5d_pct": -3.8},
            {"symbol": "159915.SZ", "label": "创业板指", "price": 1.88, "ema20": 2.08, "ema60": 2.22, "ret_5d_pct": -5.4},
            {"symbol": "588000.SH", "label": "科创50", "price": 0.88, "ema20": 0.99, "ema60": 1.07, "ret_5d_pct": -6.1},
        ],
        pct_above_ema20=0.24,
        zt_count=12,
        dt_count=36,
        new_high_ratio=0.14,
        cn_amt_ratio=0.78,
    )
    assert risk_off["regime_state"] == "RISK_OFF"
    assert risk_off["cash_defense_recommended"] is True
    top10_off, meta_off = route_dual_track_portfolio(pool, market="CN", regime_result=risk_off, max_picks=10)
    # Track A strictly contracted to <= 10% (<= 1 seat out of 10), defensive hedges lead top seats
    assert meta_off["actual_track_a_count"] <= 1
    assert top10_off[0]["signal_track"] == "DEFENSIVE_HEDGE"
    assert top10_off[1]["signal_track"] == "DEFENSIVE_HEDGE"


# ---------------------------------------------------------------------------
# 3. Two-Tier High-Visibility Live Universe Pool (CN & US)
# ---------------------------------------------------------------------------


def test_two_tier_active_universe_pool_cn_and_us(tmp_path: Path) -> None:
    """Verify Core + Dynamic board-tiered hard thresholds (Main/ChiNext 150亿/8亿, STAR 200亿/10亿), ST/BSE-micro rejection & cache."""
    cn_meta: dict[str, dict[str, Any]] = {
        "510300.SH": {"symbol": "510300.SH", "name": "沪深300ETF", "asset_class": "etf"},
        "300750.SZ": {"symbol": "300750.SZ", "name": "宁德时代", "asset_class": "equity", "market_cap_yi": 11000.0, "avg_amount_20d_yi": 85.0},
        "688041.SH": {"symbol": "688041.SH", "name": "海光信息", "asset_class": "equity", "market_cap_yi": 3120.0, "avg_amount_20d_yi": 49.6},
        "600999.SH": {"symbol": "600999.SH", "name": "*ST退市风险", "asset_class": "equity", "market_cap_yi": 200.0, "avg_amount_20d_yi": 15.0},
        "002888.SZ": {"symbol": "002888.SZ", "name": "边缘小微股", "asset_class": "equity", "market_cap_yi": 55.0, "avg_amount_20d_yi": 1.2},
        "002887.SZ": {"symbol": "002887.SZ", "name": "主板成交额不达标", "asset_class": "equity", "market_cap_yi": 180.0, "avg_amount_20d_yi": 6.8},
        "603888.SH": {"symbol": "603888.SH", "name": "达标活水主板大票", "asset_class": "equity", "market_cap_yi": 260.0, "avg_amount_20d_yi": 14.5},
        "300888.SZ": {"symbol": "300888.SZ", "name": "达标活水创业板", "asset_class": "equity", "market_cap_yi": 165.0, "avg_amount_20d_yi": 9.2},
        "688801.SH": {"symbol": "688801.SH", "name": "达标活水科创龙头", "asset_class": "equity", "market_cap_yi": 240.0, "avg_amount_20d_yi": 12.5},
        "688802.SH": {"symbol": "688802.SH", "name": "科创中小冷门票", "asset_class": "equity", "market_cap_yi": 175.0, "avg_amount_20d_yi": 8.8},
        "830888.BJ": {"symbol": "830888.BJ", "name": "北交所微盘股", "asset_class": "equity", "market_cap_yi": 35.0, "avg_amount_20d_yi": 0.9},
    }
    # First assert exact per-board dynamic eligibility before Top-360 capacity cap
    vis_check = compute_liquidity_visibility_metrics("CN", list(cn_meta.values()))
    assert vis_check["603888.SH"]["dynamic_eligible"] is True   # Main >=150亿 & >=8亿
    assert vis_check["002887.SZ"]["dynamic_eligible"] is False  # Main 6.8亿 < 8亿
    assert vis_check["300888.SZ"]["dynamic_eligible"] is True   # ChiNext >=150亿 & >=8亿
    assert vis_check["688801.SH"]["dynamic_eligible"] is True   # STAR >=200亿 & >=10亿
    assert vis_check["688802.SH"]["dynamic_eligible"] is False  # STAR 175亿/8.8亿 < 200亿/10亿
    assert vis_check["830888.BJ"]["dynamic_eligible"] is False  # Illiquid BSE micro-cap

    # Add 420 synthetic dynamic liquid A-shares to verify 300~400 cap enforcement
    for i in range(420):
        sym = f"60{1000 + i:04d}.SH"
        if sym not in cn_meta:
            cn_meta[sym] = {
                "symbol": sym,
                "name": f"中军标的{i}",
                "asset_class": "equity",
                "market_cap_yi": 180.0 + i * 2.0,
                "avg_amount_20d_yi": 8.0 + (i % 30) * 0.12,
            }
    # Explicit target_size=360 verifies legacy budget-cap + ST/micro/STAR/BSE exclusion compatibility
    active_cn, sum_cn = load_or_refresh_active_universe_cache(
        "CN", cn_meta, allow_network=False, force=True, target_size=360, cache_dir=tmp_path
    )
    assert 300 <= sum_cn["active_total"] <= 400
    assert "300750.SZ" in active_cn and active_cn["300750.SZ"]["track_a_liquidity_ok"] is True
    assert "688041.SH" in active_cn and active_cn["688041.SH"]["track_a_liquidity_ok"] is True
    assert "603888.SH" in active_cn
    assert "300888.SZ" in active_cn
    assert "688801.SH" in active_cn
    assert "600999.SH" not in active_cn  # ST excluded
    assert "002888.SZ" not in active_cn  # <150亿 & <8亿 excluded
    assert "002887.SZ" not in active_cn  # Main <8亿 excluded
    assert "688802.SH" not in active_cn  # STAR <200亿 & <10亿 excluded
    assert "830888.BJ" not in active_cn  # Illiquid BSE micro-cap excluded
    assert sum_cn["thresholds"]["min_avg_amount_20d_yi"] == pytest.approx(8.0)
    assert sum_cn["thresholds"]["star_min_market_cap_yi"] == pytest.approx(200.0)
    assert sum_cn["thresholds"]["star_min_avg_amount_20d_yi"] == pytest.approx(10.0)
    # Verify disk cache hit
    active_cn_2, sum_cn_2 = load_or_refresh_active_universe_cache(
        "CN", cn_meta, allow_network=False, force=False, target_size=360, cache_dir=tmp_path
    )
    assert sum_cn_2.get("from_cache") is True
    assert len(active_cn_2) == len(active_cn)

    # Default production mode (`target_size=None`) preserves 100% of static base pool (never shrinks to 360!)
    active_cn_full, sum_cn_full = build_active_universe("CN", cn_meta)
    assert sum_cn_full["static_base_preserved"] is True
    assert len(active_cn_full) == len(cn_meta) and len(active_cn_full) > 400

    # US pool: Price >= $15, Cap >= $5B, 20D Avg Dollar Vol >= $150M, explicit target_size=260 compatibility
    us_meta: dict[str, dict[str, Any]] = {
        "SPY": {"symbol": "SPY", "name": "SPDR S&P 500", "asset_class": "etf"},
        "NVDA": {"symbol": "NVDA", "name": "NVIDIA", "asset_class": "equity", "price": 140.0, "market_cap_b": 3400.0, "avg_dollar_vol_20d_m": 28000.0},
        "PENNY": {"symbol": "PENNY", "name": "Penny Bio", "asset_class": "equity", "price": 8.5, "market_cap_b": 6.0, "avg_dollar_vol_20d_m": 200.0},
        "TINY": {"symbol": "TINY", "name": "Tiny Cap", "asset_class": "equity", "price": 42.0, "market_cap_b": 2.1, "avg_dollar_vol_20d_m": 45.0},
    }
    for i in range(320):
        sym = f"US{i:03d}"
        us_meta[sym] = {
            "symbol": sym,
            "name": f"US Liquid {i}",
            "asset_class": "equity",
            "price": 45.0 + i * 0.5,
            "market_cap_b": 8.0 + i * 0.4,
            "avg_dollar_vol_20d_m": 160.0 + (i % 40) * 15.0,
        }
    active_us, sum_us = build_active_universe("US", us_meta, target_size=260)
    assert 200 <= sum_us["active_total"] <= 300
    assert "NVDA" in active_us
    assert "PENNY" not in active_us  # Price < $15
    assert "TINY" not in active_us   # Cap < $5B & DV < $150M

    # Default US mode (`target_size=None`) preserves 100% of static base pool (never shrinks to 260!)
    active_us_full, sum_us_full = build_active_universe("US", us_meta)
    assert sum_us_full["static_base_preserved"] is True
    assert len(active_us_full) == len(us_meta) and len(active_us_full) > 300


# ---------------------------------------------------------------------------
# 4. SSOT List vs Detail API Parity & Exact A-Share Board-Lot Rounding
# ---------------------------------------------------------------------------


def test_ashare_and_us_lot_rounder_eliminates_odd_lots() -> None:
    """Verify round_ashare_shares enforces real exchange order-quantity rules across all boards."""
    # Main / ChiNext / CN ETF: strict 100-share multiples (<100 -> 0)
    for sym in ("600519.SH", "300750.SZ", "510300.SH"):
        assert round_ashare_shares(sym, 99.9) == 0
        assert round_ashare_shares(sym, 100.0) == 100
        assert round_ashare_shares(sym, 158.0) == 100
        assert round_ashare_shares(sym, 273.0) == 200
        assert round_ashare_shares(sym, 258.0) % 100 == 0

    # SSE STAR (688*/689*): <200 -> 0; >=200 -> 1-share increment above 200!
    for sym in ("688234.SH", "688041.SH", "689009.SH"):
        assert round_ashare_shares(sym, 199.9) == 0
        assert round_ashare_shares(sym, 200.0) == 200
        assert round_ashare_shares(sym, 258.7) == 258
        assert round_ashare_shares(sym, 273.2) == 273
        assert round_ashare_shares(sym, 399.9) == 399

    # BSE (8*/4*/920*/.BJ): <100 -> 0; >=100 -> 1-share increment above 100!
    for sym in ("430047.BJ", "920001.BJ", "830888.BJ"):
        assert round_ashare_shares(sym, 99.9) == 0
        assert round_ashare_shares(sym, 100.0) == 100
        assert round_ashare_shares(sym, 158.9) == 158
        assert round_ashare_shares(sym, 273.4) == 273

    # US: >=1 integer share
    assert round_market_shares("US", "NVDA", 0.9) == 0
    assert round_market_shares("US", "NVDA", 12.8) == 12


def test_ssot_list_and_detail_api_parity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """List API (`/api/picks`) & Detail API (`/api/stock/<sym>`) MUST match 100% on prices, R:R, sizing & shares."""
    # Synthetic healthy STAR leader (688041.SH 海光信息) with clean Stage-2 trend
    n = 180
    bench_c = np.linspace(3.5, 4.1, n)
    stock_c = np.concatenate([np.linspace(72.0, 106.0, 155), np.linspace(106.0, 103.5, 15), np.linspace(103.8, 105.0, 10)])
    bench_df = _make_ohlcv(bench_c, avg_turnover_cny=4.0e9, spread_pct=0.008)
    stock_df = _make_ohlcv(stock_c, avg_turnover_cny=4.2e9, spread_pct=0.014)
    as_of = str(stock_df["date_str"].iloc[-1])

    fund_good = {
        "available": True,
        "source": "PIT_SINA",
        "ttm_roe_pct": 18.5,
        "roe_pct": 18.5,
        "cfo_to_ni_pct": 1.25,
        "rev_yoy_pct": 42.0,
        "ni_yoy_pct": 48.0,
        "rev_accel": 9.0,
        "ni_accel": 20.0,
        "net_margin_pct": 21.0,
    }
    regime = {"market": "CN", "regime": "RISK_ON", "score": 78.0, "summary": "顺风进攻", "details": {}}
    rrg = {"rs_ratio": 104.0, "rs_momentum": 103.0, "quadrant": "LEADING"}
    cfg = {"us_equity": 500_000.0, "cn_equity": 1_000_000.0, "risk_pct": 0.5}

    raw_eval = evaluate_stock_fusion(
        market="CN",
        symbol="688041.SH",
        name="海光信息",
        asset_class="equity",
        cluster="CN_SEMI",
        df_1d=stock_df,
        bench_df=bench_df,
        rrg=rrg,
        fund=fund_good,
        regime_info=regime,
        df_1h=None,
        calibration={},
    )
    raw_eval["cn_spot_valuation"] = {"pe_ttm": 42.0, "pe_dyn": 36.0, "pb": 6.5, "total_cap_yi": 2400.0}
    raw_eval["avg_amount_20d_yi"] = 42.0
    raw_eval["liquidity_pct_rank"] = 0.96
    raw_eval["visibility_tier"] = "CORE_LEADER"
    raw_eval["track_a_liquidity_ok"] = True

    # 1) Build list-card item through official picks enrichment + portfolio allocator
    enriched = pe._enrich_pick_item(
        raw_eval,
        "CN",
        regime,
        cfg,
        macro_budget_pct=85,
        mainlines={"M1": {"id": "M1", "title": "半导体算力", "full_title": "M1 半导体算力", "score": 76}},
        cn_cluster_pe={"CN_SEMI": 48.0},
    )
    allocated_list, _ = ce.allocate_portfolio_positions(
        [enriched],
        market="CN",
        macro_budget_pct=85,
        target_portfolio_pct=60,
        cfg=cfg,
        frames={"688041.SH": stock_df},
        use_hrp=False,
        use_vol_target=False,
    )
    list_card = allocated_list[0]

    # 2) Mock disk snapshot & single-stock fetch so analyze_stock() evaluates the exact same stock/date
    snap_dir = tmp_path / "data" / "daily_picks"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_payload = {
        "market": "CN",
        "date": as_of,
        "generated_at": f"{as_of} 15:05:00 UTC+8",
        "regime": regime,
        "mainlines": [{"id": "M1", "title": "半导体算力", "score": 76}],
        "top_picks": [list_card],
    }
    (snap_dir / "latest_CN.json").write_text(json.dumps(snap_payload, ensure_ascii=False), encoding="utf-8")

    class _DummyFundStore:
        def get_snapshot(self, market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any]:
            return dict(fund_good)

    monkeypatch.setattr(eng, "APP_ROOT", tmp_path)
    monkeypatch.setattr(eng, "_STOCK_CACHE", {})
    monkeypatch.setattr(eng, "is_market_live_intraday", lambda m, **kw: {"is_intraday": False, "trade_date": as_of, "session": "CN_CLOSED", "label_cn": "已收盘"})
    monkeypatch.setattr(
        eng,
        "fetch_single_stock_live",
        lambda sym: (
            "CN",
            "688041.SH",
            stock_df,
            None,
            {
                "symbol": "688041.SH",
                "name": "海光信息",
                "asset_class": "equity",
                "cluster": "CN_SEMI",
                "cn_spot_valuation": raw_eval["cn_spot_valuation"],
            },
        ),
    )
    monkeypatch.setattr(eng, "_get_cached_series", lambda sym, force=False: bench_df)
    monkeypatch.setattr(eng, "_get_cached_profile", lambda m, s, ac, force=False: {"status": "OK"})
    monkeypatch.setattr(eng, "_get_cached_macro_snapshot", lambda m, force=False: {})
    monkeypatch.setattr(eng, "_get_cached_news", lambda m, s, n, force=False: {"items": []})
    monkeypatch.setattr(eng, "_get_fund_store", lambda: _DummyFundStore())
    monkeypatch.setattr(eng, "_get_calibration", lambda: {})
    monkeypatch.setattr(eng, "assess_market_regime", lambda *a, **kw: dict(regime))
    monkeypatch.setattr(eng, "compute_rrg_quadrant", lambda *a, **kw: dict(rrg))
    monkeypatch.setattr(eng, "_read_latest_mainline_score", lambda m, ml: {"id": ml, "title": "半导体算力", "score": 76})
    monkeypatch.setattr(eng, "_read_latest_session_rotation", lambda m: None)
    monkeypatch.setattr(eng, "load_cn_cluster_pe_cache", lambda: {"CN_SEMI": 48.0})
    monkeypatch.setattr(eng, "load_cached_cn_weather", lambda: {})

    detail = eng.analyze_stock("688041.SH", force_refresh=True)
    assert detail["ok"] is True
    diag = detail["diagnosis"]
    sz_list = list_card["sizing"]
    sz_det = detail["sizing"]
    tp_list = list_card["trade_plan"]
    tp_det = diag["trade_plan"]

    # 100% SSOT equality across List Card vs Detail Modal!
    assert tp_list["price"] == tp_det["price"]
    assert tp_list["ideal_buy_low"] == tp_det["ideal_buy_low"]
    assert tp_list["ideal_buy_high"] == tp_det["ideal_buy_high"]
    assert tp_list["stop_loss"] == tp_det["stop_loss"]
    assert tp_list["stop_loss_anchor_label"] == tp_det["stop_loss_anchor_label"]
    assert tp_list["target_1"] == tp_det["target_1"]
    assert tp_list["target_2"] == tp_det["target_2"]
    assert list_card["net_rr_market"] == diag["net_rr_market"]
    assert list_card["net_rr_pullback"] == diag["net_rr_pullback"]
    assert list_card["effective_rr"] == diag["effective_rr"]
    assert list_card["campaign_max_pct"] == diag["campaign_max_pct"]
    assert list_card["tranche_exec_pct"] == diag["tranche_exec_pct"]
    assert list_card["exec_shares"] == diag["exec_shares"]
    assert sz_list["shares"] == sz_det["shares"]
    assert sz_list["account_notional_pct"] == sz_det["account_notional_pct"]
    assert list_card["invalidation_rule"] == diag["invalidation_rule"]

    # Real SSE STAR board compliance (>=200 when positive, 1-share increment above 200)
    sh = int(sz_det["shares"])
    assert sh == 0 or sh >= 200


# ---------------------------------------------------------------------------
# 5. Intraday Time-Aware Copy Gate (Zero "尾盘" at 10:30 / 14:00)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hour,minute", [(10, 30), (14, 0)])
def test_intraday_time_aware_copy_zero_tail_wording_at_1030_and_1400(hour: int, minute: int) -> None:
    """At 10:30 and 14:00 CN intraday, outputs MUST contain strictly 0 occurrences of '尾盘'."""
    mid_dt = datetime(2026, 12, 11, hour, minute, 0, tzinfo=TZ_CN)
    assert is_tail_session_window("CN", mid_dt) is False

    # Construct item with VWAP deviation / tail_spike flag set and test all copy producers
    item = _make_candidate("600519.SH", "贵州茅台", price=1500.0)
    item["cn_event_risk"] = {"severe_risk": False, "severe_reasons": [], "tail_spike_trap": True}
    item["trade_plan"].update({"ideal_buy_low": 1460.0, "ideal_buy_high": 1490.0, "breakout_trigger": 1520.0, "chase_limit": 1560.0, "stop_loss_anchor_label": "日线EMA50", "stop_pct_from_now": 8.0, "support_1": 1470.0, "support_1_label": "日线EMA20", "target_1_label": "T1", "target_2_label": "T2"})

    _, _, conv_lbl, gate_reasons = ce.enforce_hard_risk_gates(
        item, score=84, category="leader", net_rr=2.2, market="CN", now_dt=mid_dt
    )
    cat_note, entry_zone, action_plan = ce.build_buyer_catalyst_and_plan(
        "CN",
        item,
        category="leader",
        tier="C",
        mainline_info={"title": "消费中军"},
        valuation=item["valuation"],
        valuation_tag="合理估值",
        net_rr=2.2,
        now_dt=mid_dt,
    )
    dp = build_decision_plan(
        symbol="600519.SH",
        market="CN",
        current_price=1500.0,
        buy_zone_low=1460.0,
        buy_zone_high=1490.0,
        buy_zone_anchor_label="日线EMA20结构买区",
        breakout_pivot=1520.0,
        chase_redline=1560.0,
        stop_loss_price=1380.0,
        stop_loss_anchor_label="日线EMA50",
        target_1=1600.0,
        target_1_label="T1",
        target_2=1680.0,
        target_2_label="T2",
        conviction_score=58,
        conviction_tier="C",
        extra_resistance_notes=["尾盘偷袭警惕(测试清洗)"],
        now_dt=mid_dt,
    )
    blob = json.dumps(
        {
            "conv_lbl": conv_lbl,
            "gate_reasons": gate_reasons,
            "cat_note": cat_note,
            "entry_zone": entry_zone,
            "action_plan": action_plan,
            "decision_plan": dp.to_dict(),
        },
        ensure_ascii=False,
    )
    assert "尾盘" not in blob, f"Found forbidden '尾盘' at {hour:02d}:{minute:02d} CN: {blob}"
    assert "盘中偏离日内均价(VWAP)" in blob

    # Confirm 14:45 CN and 15:45 ET US ARE valid tail windows
    assert is_tail_session_window("CN", datetime(2026, 12, 11, 14, 45, 0, tzinfo=TZ_CN)) is True
    assert is_tail_session_window("US", datetime(2026, 12, 11, 15, 45, 0, tzinfo=TZ_ET)) is True
    assert is_tail_session_window("US", datetime(2026, 12, 11, 11, 30, 0, tzinfo=TZ_ET)) is False
    assert "尾盘" not in sanitize_intraday_tail_copy("尾盘急拉警惕 · 偏离VWAP", "CN", now_dt=mid_dt)


# ---------------------------------------------------------------------------
# 6. 10cm (MAIN_10) vs 20cm (GEM_STAR_20) Elasticity & Equal-Risk Parity Gate
# ---------------------------------------------------------------------------


def test_10cm_vs_20cm_regime_and_risk_parity() -> None:
    """Verify Main (10cm), ChiNext (20cm), and STAR (20cm) fair cross-board competition,
    adaptive chase redlines (2.2*ATR vs 2.6*ATR), structural stop width bands ([3.5%,9.0%] vs [4.5%,12.5%]),
    and equal-risk (Risk-Parity) share sizing with strict 100-share / STAR>=200 lot compliance.
    """
    # 1) Board elasticity classifier
    b_main_sh = classify_cn_board_regime("601138.SH", "CN")
    b_main_sz = classify_cn_board_regime("002371.SZ", "CN")
    b_gem = classify_cn_board_regime("300308.SZ", "CN")
    b_gem301 = classify_cn_board_regime("301269.SZ", "CN")
    b_star = classify_cn_board_regime("688041.SH", "CN")
    b_bse = classify_cn_board_regime("830888.BJ", "CN")

    assert b_main_sh["board_regime"] == "MAIN_10" and b_main_sh["chase_atr_mult"] == pytest.approx(2.2)
    assert b_main_sz["board_regime"] == "MAIN_10" and b_main_sz["stop_min_pct"] == pytest.approx(0.035) and b_main_sz["stop_max_pct"] == pytest.approx(0.090)
    assert b_gem["board_regime"] == "GEM_STAR_20" and b_gem["sub_board"] == "CHINEXT_20" and b_gem["chase_atr_mult"] == pytest.approx(2.6)
    assert b_gem301["board_regime"] == "GEM_STAR_20" and b_gem301["dyn_min_cap_yi"] == pytest.approx(150.0) and b_gem301["dyn_min_amt_yi"] == pytest.approx(8.0)
    assert b_star["board_regime"] == "GEM_STAR_20" and b_star["sub_board"] == "STAR_20"
    assert b_star["stop_min_pct"] == pytest.approx(0.045) and b_star["stop_max_pct"] == pytest.approx(0.125)
    assert b_star["dyn_min_cap_yi"] == pytest.approx(200.0) and b_star["dyn_min_amt_yi"] == pytest.approx(10.0)
    assert b_bse["board_regime"] == "BSE_30" and b_bse["is_bse"] is True

    # 2) Adaptive Track A chase redline: at price = EMA10 + 2.4*ATR_eod,
    #    MAIN_10 (2.2*ATR) MUST flag exceeds_chase_redline=True, while GEM_STAR_20 (2.6*ATR) MUST pass!
    ema10_val, atr_val = 100.0, 4.0
    test_px = ema10_val + 2.4 * atr_val  # 109.6 -> above 108.8 (MAIN_10), below 110.4 (GEM_STAR_20)
    for sym, expect_exceed, expect_redline in (
        ("601138.SH", True, 108.8),
        ("300308.SZ", False, 110.4),
        ("688041.SH", False, 110.4),
    ):
        cand = _make_candidate(sym, sym, price=test_px, dist_52w=-2.0, ret_60d=35.0, overhang=10.0, avg_amt_yi=45.0)
        cand["trade_plan"]["atr14"] = atr_val
        cand["trade_plan"]["atr14_eod"] = atr_val
        cand["indicators"]["ema10"] = ema10_val
        cand["indicators"]["ema10_eod"] = ema10_val
        prof = evaluate_dual_track_profile(cand, market="CN", regime_state="RISK_ON", rs_pct_rank=0.92)
        assert prof["chase_redline"] == pytest.approx(expect_redline, abs=0.01)
        assert prof["exceeds_chase_redline"] is expect_exceed
        assert prof["chase_exemption_active"] is (not expect_exceed)

    # 3) Structural stop-loss width envelope: MAIN_10 in [3.5%, 9.0%], GEM_STAR_20 in [4.5%, 12.5%]
    #    Test BOTH low-vol (tight clamp) and high-vol (wide clamp) series via playbooks & decision_plan!
    for spread in (0.006, 0.045):
        closes = np.linspace(82.0, 100.0, 140)
        feat = build_symbol_feature_frame(_make_ohlcv(closes, avg_turnover_cny=3.5e9, spread_pct=spread))
        anchors = extract_confirmed_eod_anchors(feat, avwaps={"avwap_low60": 92.0}, vol_profile={"poc": 95.0})
        vp = {"poc": 95.0, "val": 91.0, "vah": 101.0, "overhead_supply_pct": 0.12}
        av = {"avwap_low60": 92.0}
        smc = {"structure": "BULL_HH_HL", "last_swing_low": 93.0}

        st_main = compute_static_buy_zone_and_stop("CN", anchors, symbol="601138.SH", track="RIGHT_SIDE_LEADER")
        st_gem = compute_static_buy_zone_and_stop("CN", anchors, symbol="300308.SZ", track="RIGHT_SIDE_LEADER")
        st_star = compute_static_buy_zone_and_stop("CN", anchors, symbol="688041.SH", track="RIGHT_SIDE_LEADER")
        tp_main = compute_trade_plan("CN", feat, av, vp, smc, symbol="601138.SH", signal_track="RIGHT_SIDE_LEADER")
        tp_gem = compute_trade_plan("CN", feat, av, vp, smc, symbol="300308.SZ", signal_track="RIGHT_SIDE_LEADER")
        tp_star = compute_trade_plan("CN", feat, av, vp, smc, symbol="688041.SH", signal_track="RIGHT_SIDE_LEADER")

        for obj in (st_main, tp_main):
            assert obj["board_regime"] == "MAIN_10"
            assert 3.5 <= obj["stop_width_pct"] <= 9.0, f"MAIN_10 stop_width_pct out of [3.5,9.0]: {obj}"
        for obj in (st_gem, tp_gem, st_star, tp_star):
            assert obj["board_regime"] == "GEM_STAR_20"
            assert 4.5 <= obj["stop_width_pct"] <= 12.5, f"GEM_STAR_20 stop_width_pct out of [4.5,12.5]: {obj}"

    # 4) Fair cross-board competition (Main 60*/00*, ChiNext 300*, STAR 688* all qualify without board quota)
    risk_on = MarketRegimeDetector.detect(
        "CN",
        index_metrics=[
            {"symbol": "510300.SH", "label": "沪深300", "price": 4.30, "ema20": 4.10, "ema60": 3.90, "ret_5d_pct": 3.2},
            {"symbol": "159915.SZ", "label": "创业板指", "price": 2.50, "ema20": 2.34, "ema60": 2.16, "ret_5d_pct": 4.8},
            {"symbol": "588000.SH", "label": "科创50", "price": 1.20, "ema20": 1.10, "ema60": 1.00, "ret_5d_pct": 5.3},
        ],
        pct_above_ema20=0.73,
        zt_count=88,
        dt_count=4,
        new_high_ratio=0.80,
        cn_amt_ratio=1.22,
    )
    mixed_leaders = [
        _make_candidate("601138.SH", "工业富联", dist_52w=-4.0, ret_60d=28.0, overhang=12.0, avg_amt_yi=52.0, liq_rank=0.96, cluster="CN_TECH"),
        _make_candidate("002371.SZ", "北方华创", dist_52w=-5.0, ret_60d=26.0, overhang=14.0, avg_amt_yi=38.0, liq_rank=0.92, cluster="CN_CHIP_EQ"),
        _make_candidate("300308.SZ", "中际旭创", dist_52w=-2.5, ret_60d=41.0, overhang=9.0, avg_amt_yi=72.0, liq_rank=0.99, cluster="CN_AI"),
        _make_candidate("300750.SZ", "宁德时代", dist_52w=-5.5, ret_60d=25.0, overhang=13.0, avg_amt_yi=85.0, liq_rank=1.00, cluster="CN_NEW_ENERGY"),
        _make_candidate("688041.SH", "海光信息", dist_52w=-4.5, ret_60d=34.0, overhang=11.0, avg_amt_yi=49.0, liq_rank=0.95, cluster="CN_SEMI"),
        _make_candidate("688981.SH", "中芯国际", dist_52w=-6.0, ret_60d=30.0, overhang=15.0, avg_amt_yi=68.0, liq_rank=0.98, cluster="CN_SEMI"),
    ]
    routed, route_meta = route_dual_track_portfolio(mixed_leaders, market="CN", regime_result=risk_on, max_picks=6)
    routed_syms = {x["symbol"] for x in routed}
    assert {"601138.SH", "002371.SZ", "300308.SZ", "300750.SZ", "688041.SH", "688981.SH"} == routed_syms
    assert route_meta["board_counts"].get("MAIN_10", 0) >= 2
    assert route_meta["board_counts"].get("CHINEXT_20", 0) >= 2
    assert route_meta["board_counts"].get("STAR_20", 0) >= 2

    # 5) Equal-Risk (Risk-Parity) Share Sizing under identical account equity (¥1,000,000, risk_budget=0.5%=¥5,000, cap=15%)
    #    Same entry price (¥100.00):
    #      - MAIN_10 (601138.SH): narrow -4.5% stop (¥95.50, risk/sh=¥4.50) -> raw=1111 -> 1000/1100 sh (~10% weight)
    #      - CHINEXT_20 (300308.SZ): wide -8.5% stop (¥91.50, risk/sh=¥8.50) -> raw=588 -> 500 sh (~5% weight)
    #      - STAR_20 (688041.SH): wide -10.5% stop (¥89.50, risk/sh=¥10.50) -> raw=476 -> 400 sh (~4% weight, >=200 & %100==0)
    equity = 1_000_000.0
    risk_budget_pct = 0.5
    max_risk_cny = equity * (risk_budget_pct / 100.0)  # ¥5,000

    dp_main = build_decision_plan(
        symbol="601138.SH", market="CN", current_price=100.0,
        buy_zone_low=97.0, buy_zone_high=100.5, buy_zone_anchor_label="EMA10强势带",
        breakout_pivot=100.0, chase_redline=108.0, stop_loss_price=95.5,
        stop_loss_anchor_label="日线EMA20-1.0ATR", target_1=112.0, target_1_label="T1",
        target_2=120.0, target_2_label="T2", conviction_score=84, conviction_tier="A",
        signal_track="RIGHT_SIDE_LEADER", signal_track_label="主线进攻突破轨",
        campaign_max_pct=15.0, equity=equity, base_risk_pct=risk_budget_pct,
    )
    dp_gem = build_decision_plan(
        symbol="300308.SZ", market="CN", current_price=100.0,
        buy_zone_low=96.0, buy_zone_high=100.5, buy_zone_anchor_label="EMA10强势带",
        breakout_pivot=100.0, chase_redline=112.0, stop_loss_price=91.5,
        stop_loss_anchor_label="10日波谷", target_1=118.0, target_1_label="T1",
        target_2=128.0, target_2_label="T2", conviction_score=85, conviction_tier="A",
        signal_track="RIGHT_SIDE_LEADER", signal_track_label="主线进攻突破轨",
        campaign_max_pct=15.0, equity=equity, base_risk_pct=risk_budget_pct,
    )
    dp_star = build_decision_plan(
        symbol="688041.SH", market="CN", current_price=100.0,
        buy_zone_low=95.5, buy_zone_high=100.5, buy_zone_anchor_label="EMA10强势带",
        breakout_pivot=100.0, chase_redline=112.0, stop_loss_price=89.5,
        stop_loss_anchor_label="10日波谷", target_1=120.0, target_1_label="T1",
        target_2=132.0, target_2_label="T2", conviction_score=85, conviction_tier="A",
        signal_track="RIGHT_SIDE_LEADER", signal_track_label="主线进攻突破轨",
        campaign_max_pct=15.0, equity=equity, base_risk_pct=risk_budget_pct,
    )

    # All three boards qualify with valid board tags and equalized stop-loss risk <= ¥5,000
    assert dp_main.board_regime == "MAIN_10" and dp_gem.board_regime == "GEM_STAR_20" and dp_star.board_regime == "GEM_STAR_20"
    assert dp_main.sizing_binding_constraint == "RISK_PARITY"
    assert dp_gem.sizing_binding_constraint == "RISK_PARITY"
    assert dp_star.sizing_binding_constraint == "RISK_PARITY"

    # Wider-stop 20cm tickers automatically receive fewer shares & lower notional than narrow-stop 10cm Main Board!
    assert dp_main.exec_shares > dp_gem.exec_shares > dp_star.exec_shares >= 200
    assert dp_main.tranche_exec_pct > dp_gem.tranche_exec_pct > dp_star.tranche_exec_pct > 0.0
    assert dp_main.exec_shares % 100 == 0
    assert dp_gem.exec_shares % 100 == 0
    # Real SSE STAR 1-share increment above 200 maximizes budget utilization (raw ~476 -> ~471 shares instead of 400!)
    assert dp_star.exec_shares >= 460 and dp_star.exec_shares % 100 != 0
    assert dp_main.action_state_label == "已入买区·分批击球"
    assert dp_gem.action_state_label == "已入买区·分批击球"
    assert dp_star.action_state_label == "已入买区·分批击球"
    for dp_x in (dp_main, dp_gem, dp_star):
        assert 0.0 < dp_x.exec_risk_amount <= max_risk_cny + 1e-6

    # 6) Over-budget 0-share & Indivisible single-lot action-copy harmonization
    #    (a) High-priced STAR stock (688256.SH ¥588) on ¥1M/0.5% budget -> min 200-share risk > 0.5% -> 0 shares + `已入买区·一手超预算`
    dp_star_small_acct = build_decision_plan(
        symbol="688256.SH", market="CN", current_price=588.0,
        buy_zone_low=560.0, buy_zone_high=590.0, buy_zone_anchor_label="EMA10强势带",
        breakout_pivot=610.0, chase_redline=640.0, stop_loss_price=529.0,
        stop_loss_anchor_label="10日波谷", target_1=680.0, target_1_label="T1",
        target_2=740.0, target_2_label="T2", conviction_score=96, conviction_tier="A",
        signal_track="RIGHT_SIDE_LEADER", signal_track_label="主线进攻突破轨",
        campaign_max_pct=15.0, equity=equity, base_risk_pct=risk_budget_pct,
        pillars={"raw_total_score": 97},
    )
    assert dp_star_small_acct.exec_shares == 0
    assert dp_star_small_acct.sizing_binding_constraint == "MIN_LOT_OVER_BUDGET"
    assert dp_star_small_acct.action_state == "IN_BUY_ZONE"
    assert dp_star_small_acct.action_state_label == "已入买区·一手超预算"
    assert "分批击球" not in dp_star_small_acct.action_state_label
    assert "真金白银击球" not in dp_star_small_acct.conviction_label
    assert dp_star_small_acct.min_lot_risk_pct > risk_budget_pct

    #    (b) Indivisible single-lot bands: Main/ChiNext == 100 shares, STAR 200..299 shares -> `已入买区·单手试仓`
    dp_main_single = build_decision_plan(
        symbol="002371.SZ", market="CN", current_price=412.0,
        buy_zone_low=400.0, buy_zone_high=416.0, buy_zone_anchor_label="EMA10强势带",
        breakout_pivot=425.0, chase_redline=445.0, stop_loss_price=381.0,
        stop_loss_anchor_label="1.35ATR防洗盘", target_1=460.0, target_1_label="T1",
        target_2=490.0, target_2_label="T2", conviction_score=92, conviction_tier="A",
        signal_track="RIGHT_SIDE_LEADER", signal_track_label="主线进攻突破轨",
        campaign_max_pct=12.0, equity=equity, base_risk_pct=risk_budget_pct,
    )
    assert dp_main_single.exec_shares == 100
    assert dp_main_single.action_state_label == "已入买区·单手试仓"

    dp_star_single = build_decision_plan(
        symbol="688012.SH", market="CN", current_price=198.0,
        buy_zone_low=190.0, buy_zone_high=200.0, buy_zone_anchor_label="EMA10强势带",
        breakout_pivot=208.0, chase_redline=225.0, stop_loss_price=179.0,
        stop_loss_anchor_label="日线EMA20-1.0ATR", target_1=230.0, target_1_label="T1",
        target_2=250.0, target_2_label="T2", conviction_score=91, conviction_tier="A",
        signal_track="RIGHT_SIDE_LEADER", signal_track_label="主线进攻突破轨",
        campaign_max_pct=12.0, equity=equity, base_risk_pct=risk_budget_pct,
    )
    assert 200 <= dp_star_single.exec_shares < 300
    assert dp_star_single.action_state_label == "已入买区·单手试仓"

    # 7) 96-score cap tie-breaking: executable (`exec_shares > 0`) + uncapped `raw_total_score` & RS break ties!
    c_zero = _make_candidate("688256.SH", "寒武纪", price=588.0, dist_52w=-2.0, ret_60d=42.0, overhang=8.0, avg_amt_yi=75.0, liq_rank=0.99, conv_score=96, cluster="CN_AI_CHIP")
    c_zero["pillars"] = {"raw_total_score": 97}
    c_zero["decision_plan"] = {"exec_shares": 0, "raw_total_score": 97}

    c_exec_99 = _make_candidate("300502.SZ", "新易盛", price=142.0, dist_52w=-2.0, ret_60d=42.0, overhang=8.0, avg_amt_yi=75.0, liq_rank=0.99, conv_score=96, cluster="CN_AI")
    c_exec_99["pillars"] = {"raw_total_score": 99}
    c_exec_99["decision_plan"] = {"exec_shares": 400, "raw_total_score": 99}

    c_exec_100 = _make_candidate("300308.SZ", "中际旭创", price=168.0, dist_52w=-2.0, ret_60d=42.0, overhang=8.0, avg_amt_yi=75.0, liq_rank=0.99, conv_score=96, cluster="CN_AI")
    c_exec_100["pillars"] = {"raw_total_score": 100}
    c_exec_100["decision_plan"] = {"exec_shares": 300, "raw_total_score": 100}

    tie_routed, _ = route_dual_track_portfolio([c_zero, c_exec_99, c_exec_100], market="CN", regime_result=risk_on, max_picks=3)
    assert [x["symbol"] for x in tie_routed] == ["300308.SZ", "300502.SZ", "688256.SH"]

    # 8) Main-Board 1.35 * ATR_eod anti-whipsaw stop floor (controlled apples-to-apples volatility test):
    #    Same price/trend/track (`MAIN_10`), differing strictly in daily volatility:
    #    - Low-vol blue chip (`spread=0.008`, ATR~1.6%, 1.35*ATR~2.2% < 3.5%): enjoys narrow ~3.5%-4.2% stop
    #    - High-beta Main tech (`spread=0.018`, ATR~3.6%, 1.35*ATR~4.9% > 3.5%): lifts off 3.5% floor to >= 1.35*ATR_eod!
    base_closes = np.linspace(34.0, 39.2, 140)
    hi_beta_df = _make_ohlcv(base_closes, avg_turnover_cny=5.6e9, spread_pct=0.018)
    lo_vol_df = _make_ohlcv(base_closes, avg_turnover_cny=2.5e9, spread_pct=0.008)
    hi_feat = build_symbol_feature_frame(hi_beta_df)
    lo_feat = build_symbol_feature_frame(lo_vol_df)
    vp_cmp = {"poc": 37.8, "val": 37.0, "vah": 39.8, "overhead_supply_pct": 0.14}
    av_cmp = {"avwap_low60": 37.5}
    smc_cmp = {"structure": "BULL_HH_HL", "last_swing_low": 38.0}
    tp_hi_main = compute_trade_plan("CN", hi_feat, av_cmp, vp_cmp, smc_cmp, symbol="601138.SH", is_intraday_bar=True, signal_track="RIGHT_SIDE_LEADER")
    tp_lo_main = compute_trade_plan("CN", lo_feat, av_cmp, vp_cmp, smc_cmp, symbol="600036.SH", is_intraday_bar=True, signal_track="RIGHT_SIDE_LEADER")

    hi_atr_eod = float(tp_hi_main["atr14_eod"])
    hi_ref = min(0.5 * (tp_hi_main["ideal_buy_low"] + tp_hi_main["ideal_buy_high"]), float(hi_feat["close"].iloc[-2]))
    assert (hi_ref - tp_hi_main["stop_loss"]) >= 1.35 * hi_atr_eod - 0.02
    assert 4.5 <= tp_hi_main["stop_width_pct"] <= 9.0
    assert 3.5 <= tp_lo_main["stop_width_pct"] < tp_hi_main["stop_width_pct"]
