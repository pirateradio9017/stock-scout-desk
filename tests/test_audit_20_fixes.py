"""Comprehensive regression suite for stock-scout-desk 20-item audit fixes (H01, H03, H04, M01-M05, M09-M11, L01-L03, overnight isolation)."""
from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backend import conviction_engine as ce
from backend import extended_session as es
from backend import picks_engine as pe
from backend import session_rotation as sr


_FIXTURE_BASELINE_DIR = Path(__file__).resolve().parent / "fixtures" / "audit_baseline_20261203"
_DATA_BASELINE_DIR = Path(__file__).resolve().parents[1] / "data" / "audit_baseline_20261203"
BASELINE_DIR = _FIXTURE_BASELINE_DIR if _FIXTURE_BASELINE_DIR.is_dir() else _DATA_BASELINE_DIR


def _make_base_item(
    symbol: str = "AAA",
    *,
    price: float = 100.0,
    stop: float | None = 94.0,
    target: float | None = 118.0,
    category: str = "leader",
    tier: str = "A",
    score: int = 86,
    grade: str = "A",
    days_to_earnings: int | None = 25,
    overheat_brake: bool = False,
    dist_bbi_pct: float = 4.0,
    asset_class: str = "equity",
    action: str = "BUY_NOW",
) -> dict:
    return {
        "symbol": symbol,
        "name": symbol,
        "asset_class": asset_class,
        "cluster": "US_SEMI",
        "action": action,
        "category": category,
        "conviction_tier": tier,
        "conviction_score": score,
        "valuation_score": 82,
        "net_reward_risk": 2.5 if (stop and target and target > price > stop) else None,
        "stage": {"code": "STAGE_2_UPTREND"},
        "smc": {"structure": "BULL_HH_HL"},
        "rrg": {"quadrant": "LEADING"},
        "triggered_playbooks": ["P1_VCP_BREAKOUT"],
        "fundamentals": {
            "grade": grade,
            "score": 90.0 if grade == "A" else 65.0,
            "recent_pead": False,
            "metrics": {"roe_pct": 28.0, "rev_yoy_pct": 25.0, "ni_yoy_pct": 30.0},
        },
        "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": overheat_brake},
        "event_risk": {"days_to_earnings": days_to_earnings, "next_earnings_date": "2026-12-10" if days_to_earnings is not None else None},
        "indicators": {
            "above_bbi": True,
            "bbi_slope_up": True,
            "dist_bbi_pct": dist_bbi_pct,
            "macd_dif": 1.2,
            "macd_dea": 0.6,
            "macd_hist": 1.2,
            "resid_ir60": 1.3,
            "vol_ratio20": 1.2,
            "ud_vol_ratio50": 1.25,
            "atr_ratio": 1.0,
        },
        "trade_plan": {"price": price, "stop_loss": stop, "target_2": target},
        "valuation": {},
    }


def test_h01_valuation_direction_and_be_growth_preservation() -> None:
    """H01: Replay CSX premium (reject fake discount copy) & BE 139.8% rev growth (never overwritten to 6%)."""
    # 1) CSX premium replay (forward_pe=18.2 vs ref=16.4 -> pe_discount_pct = -11.1% => PREMIUM)
    csx_item = _make_base_item("CSX", price=36.0, stop=33.5, target=42.0)
    csx_val = ce.build_setup_valuation(
        "US",
        csx_item,
        us_val={"forward_pe": 18.2, "reference_forward_pe": 16.4, "forward_pe_discount_pct": -11.1},
    )
    assert csx_val["pe_relation"] == "premium"
    assert csx_val["pe_relation_cn"] == "溢价"
    assert csx_val["pe_abs_diff_pct"] == pytest.approx(11.1)

    # Even if LLM emits inverted "折价11.1%", deterministic tag MUST say 溢价 and validation MUST reject bad copy
    tag, _ = ce.build_valuation_tag_and_score(
        "US", csx_item, csx_val, "leader", llm_val_tag="远期PE折价11.1%，估值低估具备安全垫"
    )
    assert "溢价" in tag and "折价" not in tag
    ok_bad, errs_bad = ce.validate_llm_text_against_valuation("CSX当前估值折价11.1%，性价比高", csx_val)
    assert ok_bad is False and errs_bad

    # 2) BE 139.8% revenue growth replay — _sync_thesis_position_pct must NEVER overwrite 139.8% to 6%
    be_item = _make_base_item("BE", price=120.0, stop=108.0, target=150.0)
    be_item["fundamentals"]["metrics"]["rev_yoy_pct"] = 139.8
    be_val = ce.build_setup_valuation("US", be_item, us_val={"forward_pe": 45.0, "reference_forward_pe": 32.0, "forward_pe_discount_pct": -40.6})
    orig_thesis = "AI电源主线景气加速，配139.8%营收增速催化，当前建议配10%顺势主攻。"
    synced = ce._sync_thesis_position_pct(orig_thesis, 6)
    assert "139.8%" in synced
    assert "配6%" in synced or "配 6%" in synced
    assert "配 6%营收增速" not in synced and "配6%营收增速" not in synced

    # Contradictory LLM copy distorting 139.8% -> 6% is rejected
    ok_be_bad, errs_be = ce.validate_llm_text_against_valuation("BE营收增速6%维持平稳增长", be_val)
    assert ok_be_bad is False and errs_be


def test_h03_target_vs_executable_cn_and_us_snapshots_and_watchlist_exclusion() -> None:
    """H03: Replay CN & US baseline snapshots; exact sum-then-round; sharp-drop CN picks (-4.97%/-4.99%) gated to 0%; unexecutable lot excluded; watchlist excluded."""
    cn_snap = json.loads((BASELINE_DIR / "CN_2026-12-03_1959.json").read_text(encoding="utf-8"))
    cn_picks = copy.deepcopy(cn_snap["top_picks"])
    cn_cfg = {"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5}
    cn_hints = {
        p["symbol"].upper(): {"alloc_pct": int(round(float(p.get("position_pct") or 0))), "role_label": ""}
        for p in cn_picks
        if float(p.get("position_pct") or 0) > 0
    }
    cn_alloc, cn_meta = ce.allocate_portfolio_positions(
        cn_picks,
        market="CN",
        macro_budget_pct=30,
        target_portfolio_pct=30,
        cfg=cn_cfg,
        llm_hints=cn_hints,
    )
    by_sym = {x["symbol"]: x for x in cn_alloc}
    # Sharp-drop picks (-4.97% / -4.99%) MUST be hard-gated to 0% / 0 shares
    assert by_sym["603236.SH"]["target_position_pct"] == 0.0 and by_sym["603236.SH"]["sizing"]["shares"] == 0
    assert by_sym["300613.SZ"]["target_position_pct"] == 0.0 and by_sym["300613.SZ"]["sizing"]["shares"] == 0
    # 300260.SZ (+34.51% in 5d) MUST now be hard-gated to 0% by CN multi-day chase gate!
    assert by_sym["300260.SZ"]["target_position_pct"] == 0.0 and by_sym["300260.SZ"]["sizing"]["shares"] == 0
    assert by_sym["300260.SZ"]["conviction_tier"] == "C"
    assert any("多日急涨" in r for r in (by_sym["300260.SZ"].get("hard_gate_reasons") or []))

    # Also verify non-chased high-price CN stock (price=¥47.95, ret_5d=+3.5%) keeps target>0 & shares==0 (1-lot unexecutable)
    cn_picks_lot = copy.deepcopy(cn_picks)
    for p in cn_picks_lot:
        if p["symbol"] == "300260.SZ":
            p["indicators"]["ret_5d_pct"] = 3.5
            p["indicators"]["ret_20d_pct"] = 8.0
    cn_alloc_lot, cn_meta_lot = ce.allocate_portfolio_positions(
        cn_picks_lot,
        market="CN",
        macro_budget_pct=30,
        target_portfolio_pct=30,
        cfg=cn_cfg,
        llm_hints=cn_hints,
    )
    by_sym_lot = {x["symbol"]: x for x in cn_alloc_lot}
    assert by_sym_lot["300260.SZ"]["target_position_pct"] > 0.0 and by_sym_lot["300260.SZ"]["sizing"]["shares"] == 0
    # Under v3 breakout-trigger & fee-inclusive sizing on ¥50k account (¥100 risk budget):
    # 603233.SH (¥152.14 > ¥100) and 600754.SH (¥109.21 > ¥100) are blocked; only 000997.SZ (¥89.54 <= ¥100) executes.
    assert by_sym_lot["603233.SH"]["sizing"]["zero_share_reason_code"] == "RISK_BUDGET_INSUFFICIENT"
    assert by_sym_lot["600754.SH"]["sizing"]["zero_share_reason_code"] == "RISK_BUDGET_INSUFFICIENT"
    exec_items = [x for x in cn_alloc_lot if x["sizing"]["shares"] > 0]
    assert {x["symbol"] for x in exec_items} == {"000997.SZ"}
    raw_cn_notional = sum(x["sizing"]["shares"] * x["sizing"]["planned_entry_price"] for x in cn_alloc_lot)
    assert raw_cn_notional == pytest.approx(1724.0)
    assert cn_meta_lot["executable_positions"] == 1
    assert cn_meta_lot["unexecutable_positions"] == 3
    assert cn_meta_lot["executable_notional"] == pytest.approx(1724.0)
    assert cn_meta_lot["executable_pct"] == pytest.approx(round(1724.0 / 50000.0 * 100.0, 1))
    assert cn_meta_lot["allocated_pct"] == cn_meta_lot["executable_pct"]
    assert cn_meta_lot["target_allocated_pct"] > cn_meta_lot["executable_pct"]
    assert cn_meta_lot["executable_cash_reserve_pct"] == pytest.approx(round(100.0 - cn_meta_lot["executable_pct"], 1))

    # US baseline replay: sum exact notional at planned_entry_price first, then round once
    us_snap = json.loads((BASELINE_DIR / "US_2026-12-03_2201.json").read_text(encoding="utf-8"))
    us_picks = copy.deepcopy(us_snap["top_picks"])
    us_alloc, us_meta = ce.allocate_portfolio_positions(
        us_picks,
        market="US",
        macro_budget_pct=90,
        target_portfolio_pct=65,
        cfg=cn_cfg,
    )
    raw_notional = sum(x["sizing"]["shares"] * x["sizing"]["planned_entry_price"] for x in us_alloc)
    assert us_meta["executable_notional"] == pytest.approx(round(raw_notional, 2))
    assert us_meta["executable_pct"] == pytest.approx(round(raw_notional / 500_000.0 * 100.0, 1))
    assert us_meta["allocated_pct"] == us_meta["executable_pct"]

    # Watchlist items MUST have 0% and 0 shares and never be counted in main portfolio
    pw_norm = pe._normalize_watch_only_items(copy.deepcopy(us_snap.get("pullback_watch") or []), "US", cn_cfg)
    assert len(pw_norm) > 0
    for w in pw_norm:
        assert w["position_pct"] == 0.0
        assert w["target_position_pct"] == 0.0
        assert w["executable_position_pct"] == 0.0
        assert w["sizing"]["shares"] == 0
        assert w["sizing"]["notional"] == 0.0


@pytest.mark.parametrize(
    "days_val,expected_blocked",
    [(0, True), (1, True), (2, True), (3, False), (None, False)],
)
def test_h04_earnings_window_zero_vs_missing_and_non_overridable_gate(days_val: int | None, expected_blocked: bool) -> None:
    """H04: Distinguish 0 from None; 0..2d hard C-cap & 0% allocation cannot be overridden by high LLM alloc."""
    it = _make_base_item("ERN", days_to_earnings=days_val, score=90, tier="A")
    g_score, g_tier, _, reasons = ce.enforce_hard_risk_gates(it, score=90, category="leader", net_rr=2.5)
    allocated, _ = ce.allocate_portfolio_positions(
        [it],
        market="US",
        macro_budget_pct=90,
        target_portfolio_pct=60,
        cfg={"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5},
        llm_hints={"ERN": {"alloc_pct": 16, "role_label": "核心重仓"}},
    )
    if expected_blocked:
        assert g_tier == "C" and g_score <= 58
        assert any("财报" in r for r in reasons)
        assert allocated[0]["conviction_tier"] == "C"
        assert allocated[0]["position_pct"] == 0.0
        assert allocated[0]["sizing"]["shares"] == 0
    else:
        assert g_tier == "A"
        assert allocated[0]["position_pct"] > 0.0


def test_m01_unified_overheat_high_vol_and_watchlist_rules() -> None:
    """M01: Overheat -> C/0%; high-vol speculative ALWAYS <=84 & <=6% (no quality-A exemption); watchlist -> 0 shares."""
    cfg = {"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5}

    hot = _make_base_item("HOT", overheat_brake=True, dist_bbi_pct=21.0, score=92, tier="A")
    hv_a = _make_base_item("IONQ", grade="A", score=95, tier="A")
    hv_b = _make_base_item("QBTS", grade="B", score=90, tier="A")
    norm = _make_base_item("MSFT", grade="A", score=90, tier="A")

    alloc, _ = ce.allocate_portfolio_positions(
        [hot, hv_a, hv_b, norm],
        market="US",
        macro_budget_pct=90,
        target_portfolio_pct=40,
        cfg=cfg,
        llm_hints={
            "HOT": {"alloc_pct": 14, "role_label": "核心重仓"},
            "IONQ": {"alloc_pct": 14, "role_label": "核心重仓"},
            "QBTS": {"alloc_pct": 14, "role_label": "核心重仓"},
            "MSFT": {"alloc_pct": 16, "role_label": "核心重仓"},
        },
    )
    by_sym = {x["symbol"]: x for x in alloc}
    assert by_sym["HOT"]["conviction_tier"] == "C"
    assert by_sym["HOT"]["position_pct"] == 0.0 and by_sym["HOT"]["sizing"]["shares"] == 0

    # Both Quality-A IONQ and non-A QBTS obey unified <=84 score and <=6% weight cap
    assert by_sym["IONQ"]["conviction_score"] <= 84
    assert by_sym["IONQ"]["position_pct"] <= 6.0
    assert by_sym["QBTS"]["conviction_score"] <= 84
    assert by_sym["QBTS"]["position_pct"] <= 6.0

    # Watchlist normalization forces 0 shares
    wl = pe._normalize_watch_only_items([_make_base_item("PWR", overheat_brake=True)], "US", cfg)
    assert wl[0]["position_pct"] == 0.0 and wl[0]["sizing"]["shares"] == 0


def test_m02_missing_net_rr_stays_watch_with_reason() -> None:
    """M02: Missing stop, target<=price, valid structure, and LLM boost request."""
    cfg = {"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5}

    d_no_stop = ce.compute_net_reward_risk_detail("US", 100.0, None, 120.0)
    assert d_no_stop["net_rr"] is None and "止损" in d_no_stop["missing_reason"]

    d_bad_tgt = ce.compute_net_reward_risk_detail("US", 100.0, 95.0, 98.0)
    assert d_bad_tgt["net_rr"] is None and "目标" in d_bad_tgt["missing_reason"]

    d_valid = ce.compute_net_reward_risk_detail("US", 100.0, 95.0, 115.0)
    assert d_valid["net_rr"] is not None and d_valid["net_rr"] > 2.0

    it_no_stop = _make_base_item("NOSTOP", price=100.0, stop=None, target=120.0, score=90, tier="A")
    it_no_stop["trade_plan"]["stop_loss"] = 0.0
    it_bad_tgt = _make_base_item("BADTGT", price=100.0, stop=95.0, target=96.0, score=90, tier="A")
    it_ok = _make_base_item("GOODRR", price=100.0, stop=95.0, target=118.0, score=90, tier="A")

    alloc, _ = ce.allocate_portfolio_positions(
        [it_no_stop, it_bad_tgt, it_ok],
        market="US",
        macro_budget_pct=90,
        target_portfolio_pct=30,
        cfg=cfg,
        llm_hints={"NOSTOP": {"alloc_pct": 15}, "BADTGT": {"alloc_pct": 15}, "GOODRR": {"alloc_pct": 15}},
    )
    by_sym = {x["symbol"]: x for x in alloc}
    assert by_sym["NOSTOP"]["conviction_tier"] == "C" and by_sym["NOSTOP"]["position_pct"] == 0.0 and by_sym["NOSTOP"].get("rr_missing_reason")
    assert by_sym["BADTGT"]["conviction_tier"] == "C" and by_sym["BADTGT"]["position_pct"] == 0.0 and by_sym["BADTGT"].get("rr_missing_reason")
    assert by_sym["GOODRR"]["conviction_tier"] == "A" and by_sym["GOODRR"]["position_pct"] > 0.0


def test_m03_unrounded_corr_real_obs_days_and_post_norm_cluster_cap() -> None:
    """M03: Unrounded 0.746 vs 0.750, real overlap days (<20), and post-normalization reduction + cluster cap."""
    dates = [f"2026-11-{d:02d}" for d in range(1, 22)]  # 21 closes -> 20 returns
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.015, size=20)
    z = rng.normal(0.0, 0.015, size=20)
    # Orthogonalize z to x so exact sample correlation can be dialed precisely!
    x = x - x.mean()
    z = z - z.mean()
    z = z - (np.dot(z, x) / np.dot(x, x)) * x
    x = x / np.std(x) * 0.015
    z = z / np.std(z) * 0.015

    def _series_with_corr(r_target: float) -> list[float]:
        y = r_target * x + math.sqrt(1.0 - r_target * r_target) * z
        px = [100.0]
        for r in y:
            px.append(px[-1] * (1.0 + float(r)))
        return px

    px_base = [100.0]
    for r in x:
        px_base.append(px_base[-1] * (1.0 + float(r)))

    df_base = pd.DataFrame({"date_str": dates, "close": px_base})
    df_746 = pd.DataFrame({"date_str": dates, "close": _series_with_corr(0.746)})
    df_750 = pd.DataFrame({"date_str": dates, "close": _series_with_corr(0.7505)})
    df_short = pd.DataFrame({"date_str": dates[:14], "close": _series_with_corr(0.95)[:14]})  # 13 returns (<20!)

    c746, n746 = ce.pairwise_20d_corr_detail(df_base, df_746)
    c750, n750 = ce.pairwise_20d_corr_detail(df_base, df_750)
    c_short, n_short = ce.pairwise_20d_corr_detail(df_base, df_short)
    assert c746 is not None and round(c746, 3) == pytest.approx(0.746, abs=1e-3) and c746 < 0.75
    assert c750 is not None and c750 >= 0.75 and n750 == 20
    assert c_short is not None and n_short == 13  # real overlap count, not fake 20!

    cfg = {"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5}
    frames = {"BASE": df_base, "C746": df_746, "C750": df_750, "SHRT": df_short}
    items = [
        _make_base_item("BASE", score=88),
        _make_base_item("C746", score=86),
        _make_base_item("C750", score=85),
        _make_base_item("SHRT", score=84),
    ]
    alloc, _ = ce.allocate_portfolio_positions(
        items, market="US", macro_budget_pct=65, target_portfolio_pct=48, cfg=cfg, frames=frames
    )
    by_sym = {x["symbol"]: x for x in alloc}
    # 0.746 MUST NOT trigger collision!
    assert "corr_warning" not in by_sym["C746"]
    # 0.7505 MUST trigger collision with real obs_days and genuine post-normalization reduction!
    assert "corr_warning" in by_sym["C750"]
    assert by_sym["C750"]["corr_audit"]["post_corr_pct"] < by_sym["C750"]["corr_audit"]["pre_corr_pct"]
    # Short overlap MUST display real 13 days, NOT "20D"
    assert "13个重叠交易日" in by_sym["SHRT"]["corr_warning"]
    # Same-cluster pair cap enforced (pair_cap = round(48*0.45)=22)
    assert by_sym["BASE"]["target_position_pct"] + by_sym["C750"]["target_position_pct"] <= 22


def test_m04_unified_ref_price_guard_across_cnbc_nasdaq_robinhood(monkeypatch: pytest.MonkeyPatch) -> None:
    """M04: Unified 0.10x/-90% rejection across CNBC/Nasdaq/ref guard, missing ref, >±250%, and >10m spread."""
    now_utc = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)

    # 1) Direct unified guard: 0.10x prev close & -90% -> rejected; missing ref with -90% -> rejected; +260% -> rejected
    assert sr._validate_print_against_ref(10.0, -90.0, ref_close=100.0) is False
    assert sr._validate_print_against_ref(10.0, -90.0, ref_close=None) is False
    assert sr._validate_print_against_ref(360.0, 260.0, ref_close=100.0) is False
    assert sr._validate_print_against_ref(104.0, 4.0, ref_close=100.0) is True

    # 2) CNBC rejects 0.10x / -90%
    cnbc_bad = sr.parse_cnbc_print(
        {
            "symbol": "TEST",
            "last": "100.00",
            "ExtendedMktQuote": {
                "last": "10.00",
                "change_pct": "-90.0%",
                "last_timedate": "7:00 AM EST",
            },
        },
        now_utc,
        "PRE_MARKET",
    )
    assert cnbc_bad is None

    # 3) Nasdaq fallback rejects same 0.10x / -90% with or without ref_close
    class _FakeResp:
        status_code = 200
        def json(self) -> dict:
            return {
                "data": {
                    "primaryData": {
                        "lastSalePrice": "$10.00",
                        "percentageChange": "-90.0%",
                        "lastTradeTimestamp": "Dec 3, 2026 7:00 AM ET",
                    }
                }
            }

    monkeypatch.setattr(sr.requests, "get", lambda *a, **kw: _FakeResp())
    assert sr._fetch_nasdaq_one("TEST", now_utc, "PRE_MARKET", ref_close=100.0) is None
    assert sr._fetch_nasdaq_one("TEST", now_utc, "PRE_MARKET", ref_close=None) is None

    # 4) >10 min timestamp spread rejected by select_aligned_members
    base = {"sym": "SPY", "trade_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")}
    cands = [
        {"sym": "A", "trade_utc": (now_utc - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ")},
        {"sym": "B", "trade_utc": (now_utc - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")},  # > 10m!
    ]
    aligned = sr.select_aligned_members(base, cands, min_required=1)
    assert [x["sym"] for x in aligned] == ["A"]


def test_m05_per_item_llm_json_resilience_summary_and_zero_share_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    """M05: One bad LLM item preserves valid items; non-empty pm_brief still reconciles target vs exec; UI shows 0股."""
    bad_mix_json = json.dumps(
        {
            "portfolio_pct": "55.0",
            "pm_brief": "大盘结构分化，主攻算力与光模块主线。",
            "picks": [
                {"symbol": "AAA", "role_label": "顺势主配", "alloc_pct": "8.0", "valuation_tag": "合理", "catalyst_thesis": "主线催化"},
                {"symbol": "BBB", "role_label": "核心重仓", "alloc_pct": "invalid_num", "valuation_tag": "坏字段", "catalyst_thesis": "坏字段"},
                {"symbol": "CCC", "role_label": "底仓对冲", "alloc_pct": "5%", "valuation_tag": "防守", "catalyst_thesis": "对冲"},
            ],
        },
        ensure_ascii=False,
    )

    class _FakeResp:
        status_code = 200
        def json(self) -> dict:
            return {"choices": [{"message": {"content": bad_mix_json}}]}

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret-123")
    monkeypatch.setenv("DEEPSEEK_REASON_MODEL", "deepseek-v4-pro")
    monkeypatch.setattr(ce.requests, "post", lambda *a, **kw: _FakeResp())

    res = ce.synthesize_portfolio_with_llm(
        "US",
        {"regime": "SELECTIVE", "score": 60, "summary": "分化", "details": {}},
        {},
        [_make_base_item("AAA"), _make_base_item("BBB"), _make_base_item("CCC")],
        default_portfolio_pct=50,
        allow_in_pytest=True,
    )
    assert res["portfolio_pct"] == 55
    assert "AAA" in res["hints"] and res["hints"]["AAA"]["alloc_pct"] == 8
    assert "CCC" in res["hints"] and res["hints"]["CCC"]["alloc_pct"] == 5
    assert "BBB" not in res["hints"]  # skipped cleanly to deterministic fallback
    assert any("BBB" in e for e in res["llm_meta"]["partial_item_errors"])

    # Non-empty pm_brief still appends target vs executable reconciliation when gap exists
    summary = pe._build_desk_summary(
        "CN",
        {"regime": {"regime": "DEFENSIVE"}},
        [],
        {
            "target_allocated_pct": 30,
            "target_active_positions": 5,
            "executable_pct": 3.4,
            "executable_positions": 1,
            "executable_notional": 1724.0,
            "equity_basis": 50_000.0,
            "currency": "¥",
            "unexecutable_positions": 4,
        },
        {},
        pm_brief="大盘逆风防守，严控高Beta敞口。",
    )
    assert "目标仓位 30%" in summary and "实际可执行 1 只" in summary and "3.4%" in summary

    # Frontend & Worker SPA both show 0股 and stay byte-identical
    root = Path(__file__).resolve().parents[1]
    html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    spa_js = (root / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")
    assert "可执行 0股" in html
    assert json.dumps(html, ensure_ascii=False) in spa_js


def test_m09_cn_exact_share_cost_small_lot_etf_and_large_order() -> None:
    """M09: Exact CN ¥1,724 stock cost = ¥12.62 (73.20 bps), ETF lower than stock, large order crosses ¥5 min."""
    # 1) Exact CN ¥1,724 small-lot stock (100 shares @ ¥17.24)
    small_stock = ce.compute_net_reward_risk_detail("CN", 17.24, 15.70, 20.41, shares=100, is_etf=False)
    assert small_stock["roundtrip_cost"] == pytest.approx(12.62, abs=0.01)
    assert small_stock["est_cost_bps"] == pytest.approx(73.2, abs=0.1)
    assert small_stock["cost_basis"] == "actual_shares"

    # 2) Same notional as ETF (no stamp duty / transfer fee) -> strictly lower cost
    small_etf = ce.compute_net_reward_risk_detail("CN", 17.24, 15.70, 20.41, shares=100, is_etf=True)
    assert small_etf["roundtrip_cost"] < small_stock["roundtrip_cost"]
    assert small_etf["est_cost_bps"] < small_stock["est_cost_bps"]
    assert small_etf["net_rr"] > small_stock["net_rr"]

    # 3) Large CN order crossing ¥5 min commission (2,000 shares @ ¥20.0 = ¥40,000 -> comm = ¥10 > ¥5)
    large_stock = ce.compute_net_reward_risk_detail("CN", 20.0, 18.5, 24.0, shares=2000, is_etf=False)
    assert large_stock["est_cost_bps"] < 30.0
    assert large_stock["est_cost_bps"] < small_stock["est_cost_bps"]


@pytest.mark.parametrize(
    "spread_bps,expected_code,expected_sev,expected_override",
    [
        (79.0, "EXT_NORMAL", "info", None),
        (80.0, "EXT_ILLIQUID_SPREAD", "warn", None),
        (500.0, "EXT_ILLIQUID_SPREAD", "warn", None),
        (501.0, "EXT_BOOK_ABNORMAL", "bad", "WAIT_PULLBACK"),
    ],
)
def test_m10_extended_spread_tiers_and_stale_quote(
    spread_bps: float, expected_code: str, expected_sev: str, expected_override: str | None
) -> None:
    """M10: Verify 79, 80, 500, 501 bps & stale quote never hide liquidity risk under '平稳'."""
    tp = {"price": 100.0, "stop_loss": 92.0, "ideal_buy_high": 103.0}
    book_status = (
        "ABNORMAL_WIDE" if spread_bps > 500 else ("EXTREME_WIDE" if spread_bps >= 250 else ("WIDE" if spread_bps >= 80 else "NORMAL"))
    )
    eq = {
        "available": True,
        "price": 100.5,
        "chg_pct": 0.5,
        "session": "OVERNIGHT",
        "session_label": "美股夜盘(24/5)",
        "spread_bps": spread_bps,
        "book_status": book_status,
        "age_sec": 60,
    }
    g = es.evaluate_extended_guard(eq, tp, "BUY_NOW")
    assert g["code"] == expected_code
    assert g["severity"] == expected_sev
    assert g["action_override"] == expected_override
    if spread_bps >= 80.0:
        assert "平稳" not in g["label"]
        assert g["warnings"]

    # Stale quote (>1800s) must also surface explicit warning and not show "平稳"
    eq_stale = dict(eq, spread_bps=20.0, book_status="NORMAL", age_sec=2400)
    g_stale = es.evaluate_extended_guard(eq_stale, tp, "BUY_NOW")
    assert g_stale["code"] == "EXT_STALE_QUOTE"
    assert g_stale["severity"] == "warn"
    assert "平稳" not in g_stale["label"]


def test_m11_cn_fallback_trade_date_and_stale_member_exclusion() -> None:
    """M11: Separate sampled_utc vs trade_date, trade_utc=None on fallback, exclude prior-day stale member."""
    evaluated = [
        {"symbol": "688981.SH", "name": "中芯国际", "as_of_date": "2026-12-03", "indicators": {"ret_1d_pct": 3.5}, "trade_plan": {"price": 92.0}},
        {"symbol": "688041.SH", "name": "海光信息", "as_of_date": "2026-12-03", "indicators": {"ret_1d_pct": 2.8}, "trade_plan": {"price": 130.0}},
        {"symbol": "688256.SH", "name": "寒武纪", "as_of_date": "2026-12-02", "indicators": {"ret_1d_pct": 9.9}, "trade_plan": {"price": 520.0}},  # STALE!
        {"symbol": "600584.SH", "name": "长电科技", "as_of_date": "2026-12-03", "indicators": {"ret_1d_pct": 2.2}, "trade_plan": {"price": 41.0}},
    ]
    rot = sr.compute_cn_theme_rotation(evaluated, bench_ret_1d=0.4, bench_price=3900.0, bench_trade_date="2026-12-03")
    assert rot["sampled_utc"] and rot["sampled_cn"]
    assert rot["market_trade_date"] == "2026-12-03"
    assert rot["benchmark"]["trade_date"] == "2026-12-03"
    assert rot["benchmark"]["trade_utc"] is None
    assert rot["stale_member_excluded"] >= 1

    m1 = next(t for t in rot["themes"] if t["name"] == "AI芯片与先进封装")
    # 寒武纪 (stale 12-02, +9.9%) MUST be excluded from theme count and median!
    assert m1["member_count"] == 3
    assert any(s["sym"] == "688256.SH" for s in m1["stale_members"])
    assert all(m["sym"] != "688256.SH" for m in m1["members"])
    assert all(m["trade_utc"] is None for m in m1["members"])


def test_l01_zero_share_bottleneck_reasons() -> None:
    """L01: Accurately distinguish target-notional-only, risk-budget-only, and both-insufficient causes."""
    # 1) Target notional insufficient only (equity=50,000, pos=5% -> target=2,500 < 1 lot ¥5,000; risk=5%=2,500 with stop=1 -> 2,500 shares OK)
    s_target = ce.compute_aligned_account_sizing(
        "CN", price=50.0, stop_loss=49.0, equity=50_000.0, base_risk_pct=5.0, position_pct=5.0, position_label="测试 (5%)"
    )
    assert s_target["shares"] == 0
    assert s_target["zero_share_reason_code"] == "TARGET_NOTIONAL_INSUFFICIENT"
    assert "目标" in s_target["summary"] and "2,500" in s_target["summary"]

    # 2) Risk budget insufficient only (equity=50,000, pos=20% -> target=10,000 >= 1 lot ¥5,000; risk=0.5%=250 with stop=5 -> 50 shares < 100)
    s_risk = ce.compute_aligned_account_sizing(
        "CN", price=50.0, stop_loss=45.0, equity=50_000.0, base_risk_pct=0.5, position_pct=20.0, position_label="测试 (20%)"
    )
    assert s_risk["shares"] == 0
    assert s_risk["zero_share_reason_code"] == "RISK_BUDGET_INSUFFICIENT"
    assert "止损" in s_risk["summary"] or "风险" in s_risk["summary"]

    # 3) Both insufficient (equity=50,000, pos=5% -> target=2,500 < 1 lot ¥10,000; risk=0.5%=250 with stop=10 -> 25 shares < 100)
    s_both = ce.compute_aligned_account_sizing(
        "CN", price=100.0, stop_loss=90.0, equity=50_000.0, base_risk_pct=0.5, position_pct=5.0, position_label="测试 (5%)"
    )
    assert s_both["shares"] == 0
    assert s_both["zero_share_reason_code"] == "BOTH_TARGET_AND_RISK_INSUFFICIENT"
    assert "目标" in s_both["summary"] and "止损" in s_both["summary"]


def test_l02_portfolio_llm_model_selection_and_sanitized_audit_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    """L02: Uses configured REASON_MODEL (not NEWS_MODEL), records provider/model/fallback with zero key leakage."""
    good_json = json.dumps({"portfolio_pct": 50, "pm_brief": "顺风进攻", "picks": []})
    cands = [_make_base_item("NVDA")]

    # 1) Primary configured REASON_MODEL succeeds (ignores NEWS_MODEL as primary)
    called_models: list[str] = []

    class _OkResp:
        status_code = 200
        def json(self) -> dict:
            return {"choices": [{"message": {"content": good_json}}]}

    def _post_ok(url, headers=None, json=None, timeout=None):
        called_models.append(json["model"])
        return _OkResp()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-topsecret-do-not-leak")
    monkeypatch.setenv("DEEPSEEK_REASON_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("DEEPSEEK_NEWS_MODEL", "deepseek-flash")
    monkeypatch.delenv("DEEPSEEK_PORTFOLIO_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ce.requests, "post", _post_ok)

    r1 = ce.synthesize_portfolio_with_llm("US", {"regime": "RISK_ON"}, {}, cands, default_portfolio_pct=60, allow_in_pytest=True)
    assert called_models[0] == "deepseek-v4-pro"
    assert r1["llm_meta"]["provider"] == "deepseek"
    assert r1["llm_meta"]["model"] == "deepseek-v4-pro"
    assert r1["llm_meta"]["fallback_used"] is False
    assert "sk-topsecret" not in json.dumps(r1["llm_meta"])

    # 2) Missing API keys -> clean deterministic fallback
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r2 = ce.synthesize_portfolio_with_llm("US", {"regime": "RISK_ON"}, {}, cands, default_portfolio_pct=60, allow_in_pytest=True)
    assert r2["llm_meta"]["provider"] == "deterministic"
    assert r2["llm_meta"]["fallback_used"] is True
    assert r2["llm_meta"]["fallback_reason"] == "missing_api_key"

    # 3) Primary timeout -> backup DeepSeek model succeeds
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-topsecret-do-not-leak")
    calls3: list[str] = []

    def _post_timeout_then_ok(url, headers=None, json=None, timeout=None):
        calls3.append(json["model"])
        if json["model"] == "deepseek-v4-pro":
            raise ce.requests.Timeout("primary timed out")
        return _OkResp()

    monkeypatch.setattr(ce.requests, "post", _post_timeout_then_ok)
    r3 = ce.synthesize_portfolio_with_llm("US", {"regime": "RISK_ON"}, {}, cands, default_portfolio_pct=60, allow_in_pytest=True)
    assert calls3[0] == "deepseek-v4-pro"
    assert r3["llm_meta"]["provider"] == "deepseek"
    assert r3["llm_meta"]["model"] == "deepseek-flash"
    assert r3["llm_meta"]["fallback_used"] is True
    assert "timeout" in r3["llm_meta"]["fallback_reason"]
    assert "sk-topsecret" not in json.dumps(r3["llm_meta"])

    # 4) All DeepSeek timeout -> Gemini backup succeeds
    monkeypatch.setenv("GEMINI_API_KEY", "gm-secret-999")

    class _GmResp:
        status_code = 200
        def json(self) -> dict:
            return {"candidates": [{"content": {"parts": [{"text": good_json}]}}]}

    def _post_ds_fail_gm_ok(url, headers=None, json=None, timeout=None):
        if "generativelanguage" in url:
            return _GmResp()
        raise ce.requests.Timeout("ds down")

    monkeypatch.setattr(ce.requests, "post", _post_ds_fail_gm_ok)
    r4 = ce.synthesize_portfolio_with_llm("US", {"regime": "RISK_ON"}, {}, cands, default_portfolio_pct=60, allow_in_pytest=True)
    assert r4["llm_meta"]["provider"] == "gemini"
    assert r4["llm_meta"]["fallback_used"] is True
    assert "gm-secret" not in json.dumps(r4["llm_meta"])


def test_l03_scheduler_retry_on_timeout_and_no_duplicate_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """L03: Timeout on attempt 1 does NOT mark fired_slots; retry succeeds, links artifact, prevents duplicate."""
    state_file = tmp_path / "scheduler_state.json"
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", state_file)
    monkeypatch.setattr(
        pe,
        "load_schedule_config",
        lambda: {"enabled": True, "weekdays_only": True, "cn_times": ["09:00"], "us_times": []},
    )

    calls: list[int] = []

    def _flaky_scan(mkt: str, live: bool = True, trigger: str = ""):
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            raise TimeoutError("upstream quote timeout")
        return {"artifact_file": "CN_2026-12-03_0905.json", "generated_at": "2026-12-03 09:05:10"}

    monkeypatch.setattr(pe, "run_daily_picks", _flaky_scan)
    sched = pe.DailyPicksScheduler(poll_sec=1, max_retries=3, window_minutes=25)

    t1 = datetime(2026, 12, 3, 9, 1, 0, tzinfo=pe.TZ_CN)  # Thursday
    sched.check_once(now_cn=t1)
    st1 = json.loads(state_file.read_text(encoding="utf-8"))
    slot_k = "CN:2026-12-03:09:00"
    assert slot_k not in st1["fired_slots"]
    assert st1["slots"][slot_k]["status"] == "failed"
    assert st1["slots"][slot_k]["attempts"] == 1
    assert "timeout" in st1["slots"][slot_k]["last_error"].lower()

    # Attempt 2 within retry window -> succeeds, links artifact, enters fired_slots
    t2 = datetime(2026, 12, 3, 9, 6, 0, tzinfo=pe.TZ_CN)
    sched.check_once(now_cn=t2)
    st2 = json.loads(state_file.read_text(encoding="utf-8"))
    assert slot_k in st2["fired_slots"]
    assert st2["slots"][slot_k]["status"] == "succeeded"
    assert st2["slots"][slot_k]["attempts"] == 2
    assert st2["slots"][slot_k]["artifact"] == "CN_2026-12-03_0905.json"

    # Attempt 3 -> skipped, no duplicate publish
    t3 = datetime(2026, 12, 3, 9, 10, 0, tzinfo=pe.TZ_CN)
    sched.check_once(now_cn=t3)
    assert len(calls) == 2


def test_overnight_refresh_daily_bar_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify overnight quote refresh only updates extended_* / action / risk_guard and NEVER mutates daily bar fields."""
    us_snap = json.loads((BASELINE_DIR / "US_2026-12-03_2201.json").read_text(encoding="utf-8"))
    before = copy.deepcopy(us_snap)

    sample_sym = us_snap["top_picks"][0]["symbol"].upper()
    sample_px = float(us_snap["top_picks"][0]["trade_plan"]["price"])
    mock_ext = {
        sample_sym: {
            "available": True,
            "symbol": sample_sym,
            "price": round(sample_px * 1.015, 2),
            "session": "OVERNIGHT",
            "session_label": "美股夜盘(24/5)",
            "venue": "Robinhood 24/5",
            "spread_bps": 25.0,
            "book_status": "NORMAL",
            "age_sec": 30,
        }
    }
    monkeypatch.setattr(pe, "fetch_us_extended_quotes_batch", lambda *a, **kw: mock_ext)
    # 02:00 ET -> OVERNIGHT extended session
    overnight_utc = datetime(2026, 12, 4, 7, 0, 0, tzinfo=timezone.utc)
    after = pe.refresh_snapshot_extended_quotes(us_snap, force=True, now_utc=overnight_utc)

    b0 = before["top_picks"][0]
    a0 = after["top_picks"][0]
    assert a0["extended_quote"]["price"] == pytest.approx(round(sample_px * 1.015, 2))
    assert a0["extended_guard"] is not None
    # Daily bar & quantitative fields remain 100% isolated / unchanged!
    assert a0["trade_plan"] == b0["trade_plan"]
    assert a0["indicators"] == b0["indicators"]
    assert a0["sizing"] == b0["sizing"]
    assert a0["conviction_score"] == b0["conviction_score"]
    assert a0["as_of_date"] == b0["as_of_date"]
