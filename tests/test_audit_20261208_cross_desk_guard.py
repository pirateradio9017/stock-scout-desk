"""Regression tests for 2026-12-08 Scout Desk 1D/BBI factual guard and M&A arbitrage caution."""

from __future__ import annotations

from backend.conviction_engine import (
    build_buyer_catalyst_and_plan,
    validate_llm_text_against_valuation,
)


def test_validate_llm_text_rejects_1d_and_bbi_contradictions() -> None:
    ok_1d, issues_1d = validate_llm_text_against_valuation(
        "FTNT 当日逆市扛，低估值资金承接强劲。",
        {"pe_discount_pct": 10.0},
        ret_1d_pct=-4.84,
        above_bbi=True,
    )
    assert ok_1d is False
    assert any("当日涨跌方向矛盾" in x for x in issues_1d)

    ok_bbi_above, issues_bbi_above = validate_llm_text_against_valuation(
        "PANW 现价位于 BBI 下方，等待筑底修复。",
        {"pe_discount_pct": 5.0},
        ret_1d_pct=-1.2,
        above_bbi=True,
    )
    assert ok_bbi_above is False
    assert any("BBI 位置矛盾" in x for x in issues_bbi_above)

    ok_bbi_below, issues_bbi_below = validate_llm_text_against_valuation(
        "CRWD 站稳 BBI 上方继续主升。",
        {"pe_discount_pct": 5.0},
        ret_1d_pct=0.5,
        above_bbi=False,
    )
    assert ok_bbi_below is False
    assert any("BBI 位置矛盾" in x for x in issues_bbi_below)

    ok_clean, issues_clean = validate_llm_text_against_valuation(
        "PANW 位于 BBI 上方，当日随板块回撤消化获利盘。",
        {"pe_discount_pct": 5.0},
        ret_1d_pct=-3.55,
        above_bbi=True,
    )
    assert ok_clean is True
    assert issues_clean == []


def test_build_buyer_catalyst_rejects_bad_llm_copy_and_flags_ma_arbitrage() -> None:
    item = {
        "symbol": "LITE",
        "name": "Lumentum",
        "action": "BUY_NOW",
        "indicators": {
            "ret_1d_pct": -5.29,
            "above_bbi": True,
            "bbi": 520.0,
            "resid_ir60": 0.9,
            "vol_ratio20": 1.1,
        },
        "veto": {},
        "trade_plan": {
            "price": 547.31,
            "ideal_buy_low": 530.0,
            "ideal_buy_high": 542.0,
            "breakout_trigger": 560.0,
            "chase_limit": 565.0,
            "stop_loss": 510.0,
            "support_1": 525.0,
            "support_1_label": "BBI",
            "target_2": 620.0,
        },
    }
    note, _, _ = build_buyer_catalyst_and_plan(
        "US",
        item,
        category="leader",
        tier="B",
        mainline_info={"title": "光通信与算力互联", "r5_median_pct": 1.2},
        valuation={"forward_pe": 32.0, "pe_discount_pct": 8.0},
        valuation_tag="PE 32.0x",
        net_rr=2.0,
        top_news_title="Marvell and Lumentum announce all-stock merger agreement",
        llm_thesis="LITE 今日逆市抗跌，位于 BBI 下方蓄势。",
    )
    # Bad LLM thesis (1D contradiction + BBI inversion) MUST be discarded, falling back to deterministic note + M&A warning
    assert "逆市抗跌" not in note
    assert "BBI 下方" not in note
    assert "并购" in note


def test_forensic_scout_fixes_hr_m5_mapping_hedge_classification_defensive_etf_rr_and_old_news() -> None:
    from backend.conviction_engine import classify_setup_category, enforce_hard_risk_gates
    from backend.eastmoney_cn import classify_cn_board_mainline
    from backend.session_rotation import _robust_theme_change

    # 1) '人力资源服务' must NOT map into M5 资源有色与能源化工链
    assert classify_cn_board_mainline("人力资源服务") != "M5"
    assert classify_cn_board_mainline("贵金属") == "M5"
    assert classify_cn_board_mainline("煤炭行业") == "M5"

    # 2) Cyclical ad-media (分众传媒 CN_MEDIA) must NOT be misclassified as 'hedge'
    media_item = {
        "symbol": "002027.SZ",
        "name": "分众传媒",
        "asset_class": "equity",
        "cluster": "CN_MEDIA",
        "indicators": {"beta60": 0.02, "above_bbi": True, "ret_20d_pct": 0.5},
        "stage": {"code": "STAGE_1_BASE"},
        "smc": {"structure": "RANGE_CONSOLIDATION"},
        "veto": {},
        "triggered_playbooks": [],
    }
    cat_media, _ = classify_setup_category(media_item, {"rev_yoy_pct": -4.4, "drawdown_52w_pct": 5.0})
    assert cat_media != "hedge"

    # 3) True defensive hedge ETFs (XLP, 510880.SH) with net_rr=0.64 must NOT be starved to C/0%
    xlp_item = {
        "symbol": "XLP",
        "market": "US",
        "asset_class": "etf",
        "indicators": {"ret_1d_pct": 0.09, "ret_5d_pct": 1.5},
        "veto": {},
        "event_risk": {},
        "trade_plan": {"price": 92.71, "chase_limit": 96.0},
    }
    sc_xlp, tier_xlp, _, reasons_xlp = enforce_hard_risk_gates(
        xlp_item, score=76, category="hedge", net_rr=0.64, market="US"
    )
    assert tier_xlp in ("A", "B")
    assert not reasons_xlp

    # 3b) End-to-end allocator & single-stock position guide must actually allocate >0% to defensive hedge ETF (net_rr=0.63)
    from backend.conviction_engine import allocate_portfolio_positions, compute_single_stock_position_guide

    xlp_full = {
        **xlp_item,
        "name": "Consumer Staples SPDR",
        "category": "hedge",
        "action": "BUY_BREAKOUT",
        "conviction_tier": "B",
        "conviction_score": 78,
        "valuation_score": 70,
        "trade_plan": {
            "price": 92.53,
            "ideal_buy_low": 91.47,
            "ideal_buy_high": 92.26,
            "breakout_trigger": 92.53,
            "chase_limit": 96.0,
            "stop_loss": 90.22,
            "target_2": 96.58,
        },
        "sizing": {"regime_mult": 1.0},
    }
    alloc_items, _ = allocate_portfolio_positions(
        [xlp_full],
        market="US",
        macro_budget_pct=35,
        macro_hard_cap_pct=35,
        target_portfolio_pct=25,
        cfg={"us_equity": 500000.0, "risk_pct": 0.5},
        max_active_positions=4,
    )
    assert alloc_items[0]["position_pct"] > 0
    assert alloc_items[0]["sizing"]["shares"] > 0
    assert "赔率不足" not in alloc_items[0]["position_label"]
    sp_pct, sp_lbl, _ = compute_single_stock_position_guide(
        "US", xlp_full, category="hedge", conviction_tier="B",
        conviction_score=78, valuation_score=70, net_rr=0.63, macro_budget_pct=35,
    )
    assert sp_pct > 0 and "底仓对冲" in sp_lbl

    # 4) Old >16h news prefix must not pollute deterministic note or chop English headline
    ew_item = {
        "symbol": "EW",
        "name": "Edwards Lifesciences",
        "action": "BUY_BREAKOUT",
        "indicators": {"ret_1d_pct": -0.27, "above_bbi": True, "bbi": 105.4, "resid_ir60": 4.6},
        "veto": {},
        "trade_plan": {
            "price": 107.38, "ideal_buy_low": 105.8, "ideal_buy_high": 107.1,
            "breakout_trigger": 109.1, "chase_limit": 110.4, "stop_loss": 103.6,
            "support_1": 105.4, "support_1_label": "BBI", "target_2": 117.8,
        },
    }
    note_old, _, _ = build_buyer_catalyst_and_plan(
        "US", ew_item, category="leader", tier="B",
        mainline_info={"title": "创新医药", "r5_median_pct": 0.5},
        valuation={"forward_pe": 31.4, "pe_discount_pct": -16.4},
        valuation_tag="PE 31.4x", net_rr=1.44,
        top_news_title="[超过16小时 · 旧闻仅作背景] [产品催化] Edwards Lifesciences launches valve",
    )
    assert "超过16小时" not in note_old
    assert "Edwards L" not in note_old

    # 5) Single buyout outlier trimmed in Scout Desk session rotation too
    assert _robust_theme_change([38.0, -5.0, -6.0, -4.0]) == -5.0

