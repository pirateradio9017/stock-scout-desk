"""Regression tests for single-source parity, live circuit-breaker invalidation, anti-cliff gates, and clean copy."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend import conviction_engine as ce
from backend import picks_engine as pe


def _make_cn_series(n: int = 120, base_px: float = 80.0, end_date: str = "2026-12-03") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=n, tz="Asia/Shanghai")
    px = np.linspace(base_px * 0.72, base_px, n)
    vol = np.full(n, 20_000_000.0)
    return pd.DataFrame(
        {
            "timestamp": dates.tz_convert("UTC"),
            "date_str": dates.strftime("%Y-%m-%d"),
            "open": px * 0.996,
            "high": px * 1.010,
            "low": px * 0.990,
            "close": px,
            "raw_close": px,
            "volume": vol,
            "amount": px * vol,
        }
    )


def _sample_item(
    symbol: str = "603236.SH",
    *,
    price: float = 89.68,
    stop: float = 80.69,
    target: float = 116.66,
    tier: str = "A",
    score: int = 84,
    action: str = "BUY_NOW",
    supply_fade: bool = False,
) -> dict:
    return {
        "symbol": symbol,
        "name": "移远通信" if symbol == "603236.SH" else symbol,
        "market": "CN",
        "asset_class": "equity",
        "cluster": "CN_COMM",
        "mainline": "M2",
        "mainline_title": "M2 光模块通信与AI软件链",
        "mainline_score": 82,
        "category": "leader",
        "category_label": "右侧主升",
        "action": action,
        "regular_action": action,
        "action_short": "可分批买" if action == "BUY_NOW" else "好票等回踩",
        "conviction_tier": tier,
        "conviction_score": score,
        "fusion_score": 78.0,
        "valuation_score": 85,
        "net_reward_risk": 2.9,
        "position_pct": 9.0,
        "target_position_pct": 9.0,
        "executable_position_pct": 0.0,
        "position_label": "核心重仓 (9%)",
        "position_tone": "sage",
        "rrg_quadrant": "IMPROVING",
        "stage": {"code": "STAGE_2_UPTREND", "short_cn": "二阶段主升", "tone": "good"},
        "smc": {"structure": "BULL_HH_HL"},
        "rrg": {"quadrant": "IMPROVING"},
        "volume_profile": {"overhead_supply_pct": 0.08},
        "avwaps": {"avwap_low60": 75.0, "avwap_event": 81.8},
        "triggered_playbooks": ["P2_RESIDUAL_PULLBACK"],
        "triggered_labels": ["P2·残差龙头回踩成本线"],
        "fundamentals": {
            "grade": "A",
            "score": 79.0,
            "notes": ["高ROE(16.4%)"],
            "metrics": {"roe_pct": 16.4, "rev_yoy_pct": 33.1, "ni_yoy_pct": 64.3},
        },
        "veto": {
            "ice_veto": False,
            "blacklist_veto": False,
            "overheat_brake": False,
            "supply_fade_warn": supply_fade,
            "supply_fade_reasons": ["放量冲高回落警戒"] if supply_fade else [],
            "ice_reasons": [],
        },
        "veto_ice": False,
        "veto_reasons": [],
        "event_risk": {"days_to_earnings": None, "next_earnings_date": None},
        "indicators": {
            "ret_1d_pct": 1.6,
            "ret_5d_pct": 6.0,
            "ret_20d_pct": 12.0,
            "above_bbi": True,
            "bbi_slope_up": True,
            "bbi": 86.06,
            "macd_dif": 1.2,
            "macd_dea": 0.8,
            "macd_hist": 0.8,
            "resid_ir60": 2.4,
            "clenow_slope": 0.5,
            "clenow_r2": 0.82,
            "vol_ratio20": 1.15,
            "ud_vol_ratio50": 1.15,
            "atr_ratio": 1.2,
            "dist_high252_pct": -7.6,
            "supply_fade_warn": supply_fade,
        },
        "trade_plan": {
            "price": price,
            "stop_loss": stop,
            "stop_pct_from_now": 10.0,
            "ideal_buy_low": 85.30,
            "ideal_buy_high": 88.37,
            "breakout_trigger": 98.5,
            "chase_limit": 94.0,
            "support_1": 86.06,
            "support_1_label": "BBI多空线",
            "resist_1": 91.13,
            "resist_1_label": "60日高点AVWAP",
            "target_1": 102.0,
            "target_2": target,
            "rr_now": 2.9,
            "rr_ideal": 3.5,
        },
        "sizing": {"shares": 100, "notional": 8968.0, "account_notional_pct": 17.9},
        "valuation": {},
        "reasoning": {"short_why": "test", "one_liner": "test", "risk_guard": "test"},
    }


def test_single_source_parity_no_hidden_llm_or_flow_score_inflation() -> None:
    """_enrich_pick_item MUST NOT secretly inflate conviction_score via LLM alloc or Eastmoney flow."""
    raw_item = _sample_item("603236.SH", price=88.0, stop=82.0, target=106.0)
    raw_item["cn_spot_valuation"] = {"pe_dyn": 22.0, "pe_ttm": 26.8, "pb": 4.4}
    regime = {"regime": "SELECTIVE", "score": 56.0, "details": {}}
    cfg = {"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5}
    mainlines = {"M2": {"id": "M2", "title": "光模块通信与AI软件链", "full_title": "M2 光模块通信与AI软件链", "score": 82}}
    cn_cluster_pe = {"CN_COMM": 40.0}

    plain = pe._enrich_pick_item(
        copy.deepcopy(raw_item),
        "CN",
        regime,
        cfg,
        macro_budget_pct=65,
        mainlines=mainlines,
        cn_cluster_pe=cn_cluster_pe,
    )
    with_hints_and_flow = pe._enrich_pick_item(
        copy.deepcopy(raw_item),
        "CN",
        regime,
        cfg,
        macro_budget_pct=65,
        mainlines=mainlines,
        cn_cluster_pe=cn_cluster_pe,
        llm_hints={"603236.SH": {"alloc_pct": 16, "role_label": "核心重仓", "catalyst_thesis": "主线龙头"}},
        cn_flow_map={"603236.SH": {"net_inflow_yi": 2.5, "main_ratio_pct": 14.0}},
    )
    assert with_hints_and_flow["conviction_score"] == plain["conviction_score"]
    assert with_hints_and_flow["conviction_tier"] == plain["conviction_tier"]
    assert with_hints_and_flow["pillars"] == plain["pillars"]
    assert with_hints_and_flow["valuation"]["pe_discount_pct"] == plain["valuation"]["pe_discount_pct"]


def test_supply_fade_warn_caps_to_c_grade_and_zero_weight() -> None:
    """Smooth anti-cliff caution gate blocks positive allocation before full ice_veto triggers."""
    it = _sample_item("603236.SH", supply_fade=True)
    g_score, g_tier, _, reasons = ce.enforce_hard_risk_gates(it, score=86, category="leader", net_rr=2.8)
    assert g_tier == "C"
    assert g_score <= 58
    assert any("冲高回落" in r for r in reasons)

    alloc, _ = ce.allocate_portfolio_positions(
        [it],
        market="CN",
        macro_budget_pct=70,
        target_portfolio_pct=50,
        cfg={"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5},
        llm_hints={"603236.SH": {"alloc_pct": 14, "role_label": "核心重仓"}},
    )
    assert alloc[0]["position_pct"] == 0.0
    assert alloc[0]["sizing"]["shares"] == 0
    assert "警戒" in alloc[0]["position_label"]


def test_wait_pullback_role_label_never_shows_bare_core_heavy() -> None:
    """A WAIT_PULLBACK stock MUST NOT display bare '核心重仓' without '回踩/分批'."""
    it = _sample_item("603236.SH", action="WAIT_PULLBACK")
    alloc, _ = ce.allocate_portfolio_positions(
        [it],
        market="CN",
        macro_budget_pct=70,
        target_portfolio_pct=50,
        cfg={"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5},
        llm_hints={"603236.SH": {"alloc_pct": 12, "role_label": "核心重仓"}},
    )
    assert alloc[0]["position_pct"] > 0
    assert "回踩分批" in alloc[0]["position_label"]


def test_avoid_copy_never_contradicts_current_price_above_bbi() -> None:
    """When price (87.03) is ABOVE BBI (86.06), avoid copy MUST NOT say '未收复 ¥86.06'."""
    it = _sample_item("603236.SH", price=87.03, stop=79.62, target=108.67, tier="D", score=39, action="AVOID_EXIT")
    it["category"] = "avoid"
    it["veto"]["ice_veto"] = True
    it["veto"]["ice_reasons"] = ["量价否决·放量滞涨长上影"]
    it["weakest_link"] = "量价否决·放量滞涨长上影"

    cat_note, entry_zone, action_plan = ce.build_buyer_catalyst_and_plan(
        "CN",
        it,
        category="avoid",
        tier="D",
        mainline_info={"title": "光模块通信与AI软件链"},
        valuation={"forward_pe": 21.9},
        valuation_tag="风险回避警示 (量价否决·放量滞涨长上影)",
        net_rr=2.88,
    )
    assert "未收复 ¥86.06" not in cat_note
    assert "BBI（¥86.06）" not in action_plan
    assert "¥91.13" in cat_note and "¥91.13" in action_plan

    # Conversely, when price (83.00) IS strictly below BBI (86.06), referencing BBI reclaim is accurate
    it_below = copy.deepcopy(it)
    it_below["trade_plan"]["price"] = 83.00
    cat_b, _, plan_b = ce.build_buyer_catalyst_and_plan(
        "CN",
        it_below,
        category="avoid",
        tier="D",
        mainline_info={"title": "光模块通信与AI软件链"},
        valuation={"forward_pe": 21.9},
        valuation_tag="风险回避警示",
        net_rr=2.0,
    )
    assert "¥86.06" in cat_b and "¥86.06" in plan_b


def test_headline_relevance_filters_unrelated_cn_market_flash() -> None:
    """Unrelated market flash news like '数字货币概念' MUST NOT attach to 移远通信."""
    assert ce.is_headline_relevant("603236.SH", "移远通信", "[市场快讯]数字货币概念涨4.30%，主力资金净流入这些股") is False
    assert ce.is_headline_relevant("603236.SH", "移远通信", "移远通信：AI端侧通信模组订单同比高增") is True
    assert ce.is_headline_relevant("NVDA", "NVIDIA Corp", "NVDA announces next-gen Blackwell inference rack") is True


def test_live_integrity_evicts_vetoed_and_stop_breached_cn_picks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live integrity re-verification MUST immediately evict newly-vetoed & stop-breached picks out of top_picks."""
    df_bad = _make_cn_series(120, base_px=86.78, end_date="2026-12-03")
    df_stop = _make_cn_series(120, base_px=50.0, end_date="2026-12-03")
    df_bench = _make_cn_series(120, base_px=4.0, end_date="2026-12-03")

    fake_spots = {
        "510300.SH": {
            "date_str": "2026-12-04",
            "open": 4.0,
            "high": 4.03,
            "low": 3.98,
            "close": 4.01,
            "prev_close": 4.0,
            "volume": 20_000_000.0,
            "amount": 8e7,
        },
        # Heavy-volume stagnation shooting-star (vol_ratio20=2.4x, upper_wick=80%, ret=+0.29%)
        "603236.SH": {
            "date_str": "2026-12-04",
            "open": 87.18,
            "high": 93.25,
            "low": 85.62,
            "close": 87.03,
            "prev_close": 86.78,
            "volume": 48_000_000.0,
            "amount": 4.2e9,
            "pe_dyn": 21.85,
            "pe_ttm": 26.84,
            "pb": 4.46,
        },
        # Breaks original snapshot stop_loss (47.0 -> live 46.20!)
        "000999.SZ": {
            "date_str": "2026-12-04",
            "open": 49.5,
            "high": 49.6,
            "low": 46.0,
            "close": 46.2,
            "prev_close": 50.0,
            "volume": 22_000_000.0,
            "amount": 1.0e9,
            "pe_dyn": 18.0,
            "pe_ttm": 20.0,
            "pb": 2.5,
        },
    }

    frames_map = {"603236.SH": df_bad, "000999.SZ": df_stop, "510300.SH": df_bench}
    monkeypatch.setattr(pe, "fetch_cn_spot_batch", lambda *a, **kw: fake_spots)
    monkeypatch.setattr(pe, "_get_live_meta_map", lambda mkt: {k: {"symbol": k, "cluster": "CN_COMM", "asset_class": "equity"} for k in frames_map})
    monkeypatch.setattr(pe, "_load_cached_ohlcv_for_symbol", lambda mkt, sym, info: frames_map[sym].copy())

    pick_veto = _sample_item("603236.SH", price=89.68, stop=80.69, target=116.66)
    pick_stop = _sample_item("000999.SZ", price=50.0, stop=47.0, target=62.0)
    pick_stop["name"] = "破止损测试"

    snap = {
        "ok": True,
        "market": "CN",
        "generated_at": "2026-12-04 10:30:00 UTC+8",
        "regime": {"regime": "SELECTIVE", "score": 55.0, "details": {}},
        "mainlines": [{"id": "M2", "title": "光模块通信与AI软件链", "score": 82}],
        "cn_cluster_pe": {"CN_COMM": 40.0},
        "portfolio_allocation": {
            "equity_basis": 50_000.0,
            "currency": "¥",
            "target_allocated_pct": 18,
            "executable_pct": 17.9,
            "allocated_pct": 17.9,
            "active_positions": 2,
        },
        "actionable_total": 12,
        "desk_summary": "组合建议配置总仓位 40%，首选 603236.SH(核心重仓 (9%))、000999.SZ(顺势主配 (9%))。",
        "top_picks": [copy.deepcopy(pick_veto), copy.deepcopy(pick_stop)],
        "tech_top_picks": [copy.deepcopy(pick_veto)],
        "risk_warnings": [],
        "pullback_watch": [copy.deepcopy(pick_veto)],
    }

    verified = pe.refresh_snapshot_live_integrity(
        snap,
        force=True,
        now_utc=datetime(2026, 12, 4, 3, 33, 0, tzinfo=timezone.utc),  # 11:33 UTC+8
    )

    # Both picks MUST be evicted from top_picks, tech_top_picks, AND pullback_watch!
    assert verified["top_picks"] == []
    assert verified["tech_top_picks"] == []
    assert all(x["symbol"] != "603236.SH" for x in verified["pullback_watch"])

    inv_syms = {x["symbol"]: x for x in verified["live_invalidated_picks"]}
    assert "603236.SH" in inv_syms
    assert "000999.SZ" in inv_syms
    assert inv_syms["603236.SH"]["conviction_tier"] == "D"
    assert inv_syms["603236.SH"]["position_pct"] == 0.0
    assert inv_syms["603236.SH"]["sizing"]["shares"] == 0
    assert "量价否决" in inv_syms["603236.SH"]["live_status_reason"]
    assert "止损" in inv_syms["000999.SZ"]["live_status_reason"]

    # Portfolio allocation & desk_summary accurately reflect 0% / 100% cash and NEVER quote evicted picks!
    assert verified["portfolio_allocation"]["allocated_pct"] == 0.0
    assert "603236.SH" not in verified["desk_summary"]
    assert "000999.SZ" not in verified["desk_summary"]
    assert "40%" not in verified["desk_summary"]
    assert "100% 机动现金" in verified["desk_summary"]
    assert verified["actionable_total"] == 10
    assert verified["portfolio_allocation"]["active_positions"] == 0
    assert verified["portfolio_allocation"]["cash_reserve_pct"] == 100.0
    assert verified["live_integrity"]["is_intraday"] is True
    assert verified["live_integrity"]["invalidated_count"] == 2
    assert inv_syms["603236.SH"]["from_top_picks"] is True
    assert inv_syms["000999.SZ"]["from_top_picks"] is True


def test_chase_gated_pick_stays_in_top_picks_in_place_without_false_buy_zone(monkeypatch):
    """Regression for 2026-12-08 000603.SZ incident:
    1) Surging +5.3% WAIT_PULLBACK pick touching ideal_buy_high MUST NOT flash green IN_BUY_ZONE.
    2) Rallying past +5.5% single-day chase gate on refresh MUST keep card IN-PLACE in top_picks
       with 0% allocation & OUT_OF_BUY_ZONE status (never silently vanish!).
    """
    import backend.picks_engine as pe

    # 1) Live event guard: +5.3% WAIT_PULLBACK touching upper buy-zone edge -> ochre WAIT_PULLBACK_WARN, NEVER green IN_BUY_ZONE
    snap_1416 = {
        "market": "CN",
        "date": "2026-12-08",
        "generated_at": "2026-12-08 10:16:10 UTC+8",
        "top_picks": [
            {
                "symbol": "000603.SZ",
                "name": "盛达资源",
                "asset_class": "equity",
                "action": "WAIT_PULLBACK",
                "conviction_tier": "A",
                "indicators": {"ret_1d_pct": 5.3},
                "trade_plan": {
                    "price": 27.61,
                    "ideal_buy_low": 26.69,
                    "ideal_buy_high": 27.61,
                    "stop_loss": 25.02,
                    "breakout_trigger": 29.16,
                    "chase_limit": 29.85,
                },
            },
            {
                "symbol": "511010.SH",
                "name": "国债ETF",
                "asset_class": "etf",
                "action": "BUY_NOW",
                "conviction_tier": "B",
                "indicators": {"ret_1d_pct": 0.15},
                "trade_plan": {
                    "price": 141.70,
                    "ideal_buy_low": 141.50,
                    "ideal_buy_high": 141.90,
                    "stop_loss": 140.80,
                    "breakout_trigger": 142.30,
                    "chase_limit": 143.00,
                },
            },
        ],
    }
    pe._annotate_live_events_and_build_now_pulse(
        "CN",
        snap_1416,
        now_utc=datetime(2026, 12, 8, 6, 16, 0, tzinfo=timezone.utc),  # 14:16 UTC+8
    )
    ev_sd = snap_1416["top_picks"][0].get("live_event")
    assert ev_sd is not None
    assert ev_sd["code"] == "WAIT_PULLBACK_WARN"
    assert ev_sd["tone"] == "ochre"
    # Genuine calm BUY_NOW inside buy zone still gets green IN_BUY_ZONE
    ev_etf = snap_1416["top_picks"][1].get("live_event")
    assert ev_etf is not None
    assert ev_etf["code"] == "IN_BUY_ZONE"
    assert ev_etf["tone"] == "sage"

    # 2) Refresh when 000603.SZ rallies +6.0% past +5.5% single-day chase gate -> stays in top_picks as OUT_OF_BUY_ZONE (0%)
    df_bench = _make_cn_series(160, base_px=4.2, end_date="2026-12-07")
    df_sd = _make_cn_series(160, base_px=26.2, end_date="2026-12-07")
    prev_c = float(df_sd["close"].iloc[-1])
    surge_c = round(prev_c * 1.061, 2)  # +6.1% single-day surge -> triggers CN 10cm 5.5% single-day chase gate

    fake_spots = {
        "000603.SZ": {
            "price": surge_c,
            "close": surge_c,
            "open": round(prev_c * 1.005, 2),
            "high": round(surge_c * 1.01, 2),
            "low": round(prev_c * 1.00, 2),
            "prev_close": prev_c,
            "volume": 22_000_000.0,
            "amount": surge_c * 22_000_000.0,
            "date_str": "2026-12-08",
        },
        "510300.SH": {
            "price": float(df_bench["close"].iloc[-1]),
            "close": float(df_bench["close"].iloc[-1]),
            "open": float(df_bench["open"].iloc[-1]),
            "high": float(df_bench["high"].iloc[-1]),
            "low": float(df_bench["low"].iloc[-1]),
            "prev_close": float(df_bench["close"].iloc[-1]),
            "volume": 20_000_000.0,
            "amount": float(df_bench["close"].iloc[-1]) * 20_000_000.0,
            "date_str": "2026-12-08",
        },
    }
    frames_map = {"000603.SZ": df_sd, "510300.SH": df_bench}
    monkeypatch.setattr(pe, "fetch_cn_spot_batch", lambda *a, **kw: fake_spots)
    monkeypatch.setattr(pe, "_get_live_meta_map", lambda mkt: {k: {"symbol": k, "cluster": "CN_RES", "asset_class": "equity"} for k in frames_map})
    monkeypatch.setattr(pe, "_load_cached_ohlcv_for_symbol", lambda mkt, sym, info: frames_map[sym].copy())

    pick_sd = _sample_item("000603.SZ", price=round(prev_c * 1.05, 2), stop=round(prev_c * 0.94, 2), target=round(prev_c * 1.25, 2))
    pick_sd["name"] = "盛达资源"
    snap = {
        "ok": True,
        "market": "CN",
        "date": "2026-12-08",
        "official_session_phase": "MORNING_PREVIEW",
        "generated_at": "2026-12-08 10:16:10 UTC+8",
        "regime": {"regime": "SELECTIVE", "score": 55.0, "details": {}},
        "mainlines": [{"id": "M5", "title": "资源有色与能源化工链", "score": 68}],
        "cn_cluster_pe": {"CN_RES": 20.0},
        "portfolio_allocation": {
            "equity_basis": 50_000.0,
            "currency": "¥",
            "target_allocated_pct": 12,
            "executable_pct": 12.0,
            "allocated_pct": 12.0,
            "active_positions": 1,
        },
        "actionable_total": 3,
        "top_picks": [copy.deepcopy(pick_sd)],
        "risk_warnings": [],
        "pullback_watch": [],
    }
    verified = pe.refresh_snapshot_live_integrity(
        snap,
        force=True,
        now_utc=datetime(2026, 12, 8, 6, 21, 52, tzinfo=timezone.utc),  # 14:21:52 UTC+8
    )
    # Card MUST remain in top_picks (never silently deleted!), locked to 0% new entry with OUT_OF_BUY_ZONE
    assert len(verified["top_picks"]) == 1
    kept_sd = verified["top_picks"][0]
    assert kept_sd["symbol"] == "000603.SZ"
    assert kept_sd["live_status"] == "OUT_OF_BUY_ZONE"
    assert kept_sd["chase_locked_in_place"] is True
    assert kept_sd["position_pct"] == 0.0
    assert kept_sd["sizing"]["shares"] == 0
    assert kept_sd["snapshot_prev_stop"] == round(prev_c * 0.94, 2)
    assert verified["portfolio_allocation"]["allocated_pct"] == 0.0
    assert verified["live_integrity"]["chase_locked_count"] == 1
    assert verified["live_integrity"]["downgraded_count"] == 0

    pe._annotate_live_events_and_build_now_pulse(
        "CN",
        verified,
        now_utc=datetime(2026, 12, 8, 6, 21, 52, tzinfo=timezone.utc),
    )
    ev_after = verified["top_picks"][0].get("live_event")
    assert ev_after is not None
    assert ev_after["code"] == "OUT_OF_BUY_ZONE"
    assert ev_after["tone"] == "ochre"


def test_intraday_prior_picks_tracks_morning_picks_in_tail_final():
    """14:45 TAIL_FINAL snapshot MUST retain visibility of unretained 10:15 MORNING_PREVIEW picks."""
    import backend.picks_engine as pe

    morning_snap = {
        "market": "CN",
        "date": "2026-12-08",
        "generated_at": "2026-12-08 10:16:10 UTC+8",
        "official_session_phase": "MORNING_PREVIEW",
        "top_picks": [
            {
                "symbol": "000603.SZ",
                "name": "盛达资源",
                "conviction_tier": "A",
                "conviction_score": 84,
                "trade_plan": {"price": 27.55, "stop_loss": 25.03, "ideal_buy_low": 26.70, "ideal_buy_high": 27.35},
            },
            {
                "symbol": "511010.SH",
                "name": "国债ETF",
                "conviction_tier": "B",
                "conviction_score": 67,
                "trade_plan": {"price": 141.68, "stop_loss": 140.50, "ideal_buy_low": 141.40, "ideal_buy_high": 141.70},
            },
        ],
    }
    tail_top_picks = [{"symbol": "601919.SH", "name": "中远海控"}]
    enriched_map = {
        "000603.SZ": {
            "symbol": "000603.SZ",
            "market": "CN",
            "asset_class": "equity",
            "conviction_tier": "C",
            "conviction_score": 61,
            "category": "leader",
            "veto": {"ice_veto": False, "blacklist_veto": False},
            "hard_gate_reasons": ["单日急涨防追高门控(当日已涨+6.0%，封顶C级观察等回踩)"],
            "indicators": {"ret_1d_pct": 5.99},
            "trade_plan": {"price": 27.80, "stop_loss": 25.10, "chase_limit": 29.96},
        },
        "511010.SH": {
            "symbol": "511010.SH",
            "market": "CN",
            "asset_class": "etf",
            "conviction_tier": "B",
            "conviction_score": 68,
            "category": "hedge",
            "veto": {"ice_veto": False, "blacklist_veto": False},
            "hard_gate_reasons": [],
            "indicators": {"ret_1d_pct": 0.05},
            "trade_plan": {"price": 141.71, "stop_loss": 140.50, "chase_limit": 143.0},
        },
    }
    rows = pe._build_intraday_prior_picks(morning_snap, tail_top_picks, enriched_map, "CN")
    by_sym = {r["symbol"]: r for r in rows}
    assert by_sym["000603.SZ"]["status"] == "HOLD_OUT_OF_ZONE"
    assert by_sym["000603.SZ"]["prior_stop"] == 25.03
    assert by_sym["000603.SZ"]["current_price"] == 27.80
    assert by_sym["000603.SZ"]["retained_in_current"] is False
    assert "25.03" in by_sym["000603.SZ"]["note"]
    assert by_sym["511010.SH"]["status"] == "HOLD_HEALTHY"


def test_same_screen_tracking_reconciles_tyl_rr_cap_and_spot_price():
    """Regression for 2026-12-08 US TYL split-brain incident:
    1) New-entry RR / breakout-plan cap must NOT label a healthy prior pick as '动能转弱·守止损'.
    2) Card 1 (`incumbent_tracking`) and Card 2 (`intraday_prior_picks`) must share identical
       `current_price`, coherent structural grade (B级 74分), and escalate if hydrated spot breaks stop.
    """
    import backend.picks_engine as pe

    premarket_snap = {
        "market": "US",
        "date": "2026-12-07",
        "generated_at": "2026-12-07 22:01:25 UTC+8",
        "official_session_phase": "PREMARKET_PREVIEW",
        "top_picks": [
            {
                "symbol": "TYL",
                "name": "Tyler Technologies",
                "conviction_tier": "A",
                "conviction_score": 75,
                "trade_plan": {"price": 426.19, "stop_loss": 410.25, "ideal_buy_low": 421.0, "ideal_buy_high": 426.19},
            },
        ],
    }
    # Simulate legacy snapshot where tech_top_picks had TYL capped to C 58 solely due to breakout-entry RR / T1 invariant
    cur_any_map = {
        "TYL": {
            "symbol": "TYL",
            "name": "Tyler Technologies",
            "market": "US",
            "asset_class": "equity",
            "category": "leader",
            "conviction_tier": "C",
            "conviction_score": 58,
            "veto": {"ice_veto": False, "blacklist_veto": False},
            "hard_gate_reasons": [
                "扣费净盈亏比不足(0.48:1 < 1.00，封顶C级)",
                "计划不变量冲突:TARGET1_NOT_ABOVE_ENTRY(437.36<=438.23)",
            ],
            "indicators": {"ret_1d_pct": -0.22},
            "trade_plan": {"price": 425.96, "stop_loss": 409.71, "chase_limit": 442.6},
        }
    }
    ip_rows = pe._build_intraday_prior_picks(premarket_snap, [], cur_any_map, "US")
    assert len(ip_rows) == 1
    assert ip_rows[0]["status"] == "HOLD_WATCH"
    assert ip_rows[0]["status_cn"] == "新买赔率偏紧·守原止损"
    assert "动能转弱" not in ip_rows[0]["status_cn"]
    assert ip_rows[0]["rr_or_plan_only_cap"] is True

    snap = {
        "market": "US",
        "incumbent_tracking": [
            {
                "symbol": "TYL",
                "name": "Tyler Technologies",
                "prev_date": "2026-12-04",
                "prev_price": 434.29,
                "prev_stop": 416.37,
                "current_price": 425.96,
                "chg_since_prev_pct": -1.92,
                "conviction_tier": "B",
                "conviction_score": 74,
                "status": "HOLD_HEALTHY",
                "status_cn": "继续持有/跟踪",
                "note": "结构健康(B级 74分)，防守参考 $409.71",
            }
        ],
        "intraday_prior_picks": ip_rows,
    }
    pe._reconcile_same_screen_tracking(snap, "US", spot_cache={"TYL": {"price": 425.26}})

    inc_tyl = snap["incumbent_tracking"][0]
    ip_tyl = snap["intraday_prior_picks"][0]
    # Identical current price across both cards!
    assert inc_tyl["current_price"] == 425.26
    assert ip_tyl["current_price"] == 425.26
    assert inc_tyl["chg_since_prev_pct"] == round((425.26 / 434.29 - 1.0) * 100.0, 2)
    assert ip_tyl["chg_since_prior_pct"] == round((425.26 / 426.19 - 1.0) * 100.0, 2)
    # Harmonized structural grade & clear non-contradictory copy
    assert ip_tyl["conviction_tier"] == "B"
    assert ip_tyl["conviction_score"] == 74
    assert ip_tyl["status_cn"] == "新买赔率偏紧·守原止损"
    assert "原有结构仍健康（B级 74分）" in ip_tyl["note"]
    assert "0.48:1 < 1.00" in ip_tyl["note"]
    assert "$410.25" in ip_tyl["note"]

    # If spot price breaches 12-04 stop ($416.37) but stays above 22:00 stop ($410.25), only Card 1 escalates to stop exit
    snap_breach = copy.deepcopy(snap)
    pe._reconcile_same_screen_tracking(snap_breach, "US", spot_cache={"TYL": {"price": 415.0}})
    assert snap_breach["incumbent_tracking"][0]["status"] == "EXIT_STOP_OR_VETO"
    assert snap_breach["intraday_prior_picks"][0]["status"] == "HOLD_WATCH"
