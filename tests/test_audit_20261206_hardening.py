"""Comprehensive regression tests for all 2026-12-06 independent source & quant audit findings."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend import cn_market_intel as cmi
from backend import cn_national_team as nt
from backend import conviction_engine as ce
from backend import engine as eng
from backend import extended_session as es
from backend import pick_ledger as pl
from backend import picks_engine as pe
from backend import server as srv_mod


def _make_item(
    sym: str,
    *,
    price: float = 100.0,
    stop: float = 95.0,
    target_2: float | None = 115.0,
    omit_target_2: bool = False,
    score: int = 82,
    tier: str = "A",
    cat: str = "leader",
    net_rr: float | None = 2.0,
    asset_class: str = "equity",
    pe_discount_pct: float = 10.0,
) -> dict:
    tp: dict = {"price": price, "stop_loss": stop}
    if not omit_target_2:
        tp["target_2"] = target_2
    return {
        "symbol": sym,
        "name": sym,
        "asset_class": asset_class,
        "category": cat,
        "conviction_tier": tier,
        "conviction_score": score,
        "valuation_score": 78,
        "net_reward_risk": net_rr,
        "trade_plan": tp,
        "indicators": {"above_bbi": True, "bbi_slope_up": True, "macd_dif": 1.0, "macd_dea": 0.5, "macd_hist": 0.5},
        "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": False},
        "valuation": {"pe_discount_pct": pe_discount_pct, "pe_relation_cn": "折价" if pe_discount_pct >= 0 else "溢价"},
    }


def test_l1_l6_l7_l8_ledger_sunday_stale_data_limit_down_and_immutable_runs(tmp_path: Path) -> None:
    """L1/L6/L7/L8: Sunday CN push with Thursday data MUST settle Monday (never Friday); limit-down splits MTM vs realizable; same-day runs preserved."""
    lp = tmp_path / "ledger.jsonl"

    # L1: Sunday 2026-12-06 14:00 CN push with stale Thursday 2026-12-03 bar
    sun_snap = {
        "market": "CN",
        "date": "2026-12-06",
        "generated_at": "2026-12-06 14:00:00 UTC+8",
        "artifact_file": "CN_2026-12-06_1400.json",
        "regime": {"regime": "SELECTIVE", "score": 55},
        "top_picks": [
            {
                "symbol": "600519.SH",
                "name": "贵州茅台",
                "as_of_date": "2026-12-03",
                "target_position_pct": 10.0,
                "trade_plan": {"price": 10.0, "stop_loss": 9.5, "target_1": 11.0, "target_2": 12.0},
                "sizing": {"shares": 100},
                "indicators": {},
            }
        ],
    }
    pl.record_daily_picks_to_ledger(sun_snap, ledger_path=lp)

    df_cal = pd.DataFrame(
        {
            "date_str": ["2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"],
            "open": [10.0, 10.2, 10.0, 9.0],
            "high": [10.1, 10.3, 10.1, 9.0],
            "low": [9.9, 10.1, 9.9, 9.0],
            "close": [10.0, 10.2, 10.0, 9.0],  # 12-08 is flat -10% limit-down locked to end!
            "volume": [1e6, 1e6, 1e6, 1e6],
        }
    )
    res = pl.settle_pick_ledger("CN", frames={"600519.SH": df_cal}, ledger_path=lp)
    rec = res["recent_records"][0]
    # L1: MUST settle on Monday 2026-12-07 (NEVER Friday 2026-12-04!)
    assert rec["entry_date"] == "2026-12-07"
    assert rec["entry_open"] == pytest.approx(10.0)
    # L6: T+1 (2026-12-08) is locked limit-down to end -> exact CN backtester side cost (¥5 min comm/side + stamp + transfer + slippage = 1.142%) -> MTM=-11.14%
    assert rec["mtm_ret_1d_pct"] == pytest.approx(-11.14, abs=0.02)
    assert rec["realizable_ret_1d_pct"] is None
    assert rec["ret_1d_pct"] is None
    assert rec["exit_status_1d"] == "LOCKED_LIMIT_DOWN"

    # L7: Second push same day with different run_id / published_at MUST NOT overwrite early push
    sun_snap_2 = {
        **sun_snap,
        "generated_at": "2026-12-06 18:30:00 UTC+8",
        "artifact_file": "CN_2026-12-06_1830.json",
        "top_picks": [{**sun_snap["top_picks"][0], "target_position_pct": 6.0}],
    }
    pl.record_daily_picks_to_ledger(sun_snap_2, ledger_path=lp)
    res_all = pl.settle_pick_ledger("CN", frames={"600519.SH": df_cal}, ledger_path=lp, selection_mode="all")
    assert res_all["total_records"] == 2
    res_first = pl.settle_pick_ledger("CN", frames={"600519.SH": df_cal}, ledger_path=lp, selection_mode="first")
    assert res_first["total_records"] == 1
    assert res_first["recent_records"][0]["target_position_pct"] == 10.0
    res_latest = pl.settle_pick_ledger("CN", frames={"600519.SH": df_cal}, ledger_path=lp, selection_mode="latest")
    assert res_latest["recent_records"][0]["target_position_pct"] == 6.0

    # L8: All-zero returns MUST NOT produce PF=2.0
    grp_zero = pl._summarize_group([{"ret_1d_pct": 0.0}, {"ret_1d_pct": 0.0}])
    assert grp_zero["t1"]["profit_factor"] is None
    assert grp_zero["t1"]["pf_status"] == "ALL_ZERO"
    grp_noloss = pl._summarize_group([{"ret_1d_pct": 5.0}])
    assert grp_noloss["t1"]["profit_factor"] is None
    assert grp_noloss["t1"]["pf_status"] == "NO_LOSSES"


def test_l3_us_p4_negative_alpha_and_unverified_gets_zero_evolution_adj() -> None:
    """L3: US P4 with 5,617 trades, PF 1.49, mean_alpha_20d_pct=-0.03%, UNVERIFIED MUST contribute 0."""
    us_p4_item = {
        "calibrated_edge": {
            "trades": 5617,
            "win_rate_20d_pct": 55.8,
            "mean_net_20d_pct": 1.28,
            "mean_alpha_20d_pct": -0.03,
            "profit_factor_20d": 1.49,
            "verification_status": "UNVERIFIED",
        }
    }
    assert ce.compute_evolution_adj(us_p4_item) == 0

    # Even if marked VERIFIED, negative alpha MUST NOT give positive bonus
    us_p4_ver = {"calibrated_edge": {**us_p4_item["calibrated_edge"], "verification_status": "VERIFIED"}}
    assert ce.compute_evolution_adj(us_p4_ver) == 0

    # Only VERIFIED + positive alpha + sufficient trades earns positive bonus
    good_ver = {
        "calibrated_edge": {
            "trades": 200,
            "win_rate_20d_pct": 58.0,
            "mean_net_20d_pct": 2.5,
            "mean_alpha_20d_pct": 1.2,
            "profit_factor_20d": 1.55,
            "verification_status": "VERIFIED",
        }
    }
    assert ce.compute_evolution_adj(good_ver) > 0


def test_p1_1_2_3_4_5_portfolio_hard_caps_missing_target_small_budget_hrp_corr_and_drawdown() -> None:
    """P1-1..P1-5: Macro hard cap non-overridable, missing target_2==null, 7% budget never becomes 15%, active HRP keeps corr cap, missing drawdown is DATA_UNAVAILABLE."""
    cfg = {"us_equity": 500_000.0, "cn_equity": 1_000_000.0, "risk_pct": 0.5}

    # P1-1: Red macro cap=30 (macro_budget=35), model requests 85 -> MUST NOT exceed 30% (previously 53%!)
    five = [_make_item(f"S{i}", score=84) for i in range(5)]
    alloc_red, meta_red = ce.allocate_portfolio_positions(
        five, market="US", macro_budget_pct=35, macro_hard_cap_pct=30, target_portfolio_pct=85, cfg=cfg
    )
    assert meta_red["target_allocated_pct"] <= 30
    assert sum(int(x["target_position_pct"]) for x in alloc_red) <= 30

    # Explicit target 0 MUST stay 0
    alloc_zero, meta_zero = ce.allocate_portfolio_positions(
        five, market="US", macro_budget_pct=65, target_portfolio_pct=0, cfg=cfg
    )
    assert meta_zero["target_allocated_pct"] == 0
    assert all(x["target_position_pct"] == 0.0 for x in alloc_zero)

    # P1-2: Omitting target_2 key MUST match explicit target_2=None (both Tier C / 0%)
    it_omitted = _make_item("OMIT", omit_target_2=True, net_rr=2.0)
    it_null = _make_item("NULL", target_2=None, net_rr=2.0)
    alloc_t2, _ = ce.allocate_portfolio_positions(
        [it_omitted, it_null], market="US", macro_budget_pct=80, target_portfolio_pct=30, cfg=cfg
    )
    assert alloc_t2[0]["conviction_tier"] == "C" and alloc_t2[0]["target_position_pct"] == 0.0
    assert alloc_t2[1]["conviction_tier"] == "C" and alloc_t2[1]["target_position_pct"] == 0.0

    # P1-3: 5 stocks with 7% budget MUST sum <= 7% (previously returned 3/3/3/3/3 = 15%!)
    floored_7, total_7 = ce._distribute_integer_budget(
        [0, 1, 2, 3, 4], {i: 1.0 for i in range(5)}, {i: 18 for i in range(5)}, 7
    )
    assert total_7 <= 7
    assert sum(floored_7.values()) <= 7

    # P1-4: Active HRP MUST still enforce correlation cluster cap (even with 3+ correlated symbols!)
    dates = [f"2026-11-{d:02d}" for d in range(1, 30)]
    rng = np.random.default_rng(7)
    base_ret = rng.normal(0.002, 0.015, size=28)
    ortho_ret = rng.normal(0.001, 0.012, size=28)

    def _px(rets: np.ndarray) -> list[float]:
        p = [100.0]
        for r in rets:
            p.append(p[-1] * (1.0 + float(r)))
        return p

    frames = {
        "C1": pd.DataFrame({"date_str": dates, "close": _px(base_ret)}),
        "C2": pd.DataFrame({"date_str": dates, "close": _px(base_ret * 1.01)}),
        "C3": pd.DataFrame({"date_str": dates, "close": _px(base_ret * 0.99)}),
        "IND": pd.DataFrame({"date_str": dates, "close": _px(ortho_ret)}),
    }
    corr_items = [_make_item("C1", score=88), _make_item("C2", score=86), _make_item("C3", score=84), _make_item("IND", score=82)]
    alloc_hrp, meta_hrp = ce.allocate_portfolio_positions(
        corr_items, market="US", macro_budget_pct=60, target_portfolio_pct=48, cfg=cfg, frames=frames, use_hrp=True
    )
    by_s = {x["symbol"]: int(x["target_position_pct"]) for x in alloc_hrp}
    cluster_cap = max(6, min(24, int(round(48 * 0.45))))  # 22
    assert by_s["C1"] + by_s["C2"] + by_s["C3"] <= cluster_cap
    assert meta_hrp["target_allocated_pct"] <= 48

    # P1-5: Missing account_drawdown_pct MUST report DATA_UNAVAILABLE (not fake 0.0 active)
    assert meta_hrp["account_risk_status"] == "DATA_UNAVAILABLE"
    assert meta_hrp["cppi_throttle"]["account_drawdown_available"] is False
    assert meta_hrp["cppi_throttle"]["account_drawdown_pct"] is None


def test_p2_7_missing_macd_zero_points_and_no_rrg_double_count() -> None:
    """P2-7: Missing MACD MUST earn 0 points (not 4-5 free points); CN RRG must not double-count in Pillar 2."""
    base_ind = {"above_bbi": True, "bbi_slope_up": True, "pos60_pct": 50.0, "vol_heat_20_120": 0.9}
    it_miss = _make_item("600519.SH")
    it_miss["indicators"] = dict(base_ind)  # macd_dif/dea/hist completely absent
    it_miss["rrg"] = {"quadrant": "LEADING"}

    it_bear = _make_item("600519.SH")
    it_bear["indicators"] = {**base_ind, "macd_dif": -1.0, "macd_dea": 0.5, "macd_hist": -1.5}
    it_bear["rrg"] = {"quadrant": "LEADING"}

    val = {"quality_grade": "A", "forward_pe": 18.0, "pe_discount_pct": 10.0}
    _, _, _, p_miss = ce.compute_five_pillar_conviction(
        "CN", it_miss, category="leader", valuation=val, net_rr=2.0, macro_budget_pct=70, mainline_score=70
    )
    _, _, _, p_bear = ce.compute_five_pillar_conviction(
        "CN", it_bear, category="leader", valuation=val, net_rr=2.0, macro_budget_pct=70, mainline_score=70
    )
    # Missing MACD MUST NOT score higher than explicit bearish MACD!
    assert p_miss["trend_alpha"] == p_bear["trend_alpha"]
    assert p_miss["data_coverage_pct"] < 100.0

    # Changing RRG from LAGGING to LEADING in CN MUST NOT change Pillar 2 (trend_alpha)
    it_lag = {**it_bear, "rrg": {"quadrant": "LAGGING"}}
    _, _, _, p_lag = ce.compute_five_pillar_conviction(
        "CN", it_lag, category="leader", valuation=val, net_rr=2.0, macro_budget_pct=70, mainline_score=70
    )
    assert p_bear["trend_alpha"] == p_lag["trend_alpha"]


def test_m3_star_market_200_share_minimum_in_account_sizing() -> None:
    """M3: Audit repro — STAR stock price=100, stop=90, equity=1M, risk=0.5%, target=1.5% -> 150 raw shares -> MUST output 0 shares (min 200)."""
    sz_blocked = ce.compute_aligned_account_sizing(
        "CN",
        price=100.0,
        stop_loss=90.0,
        equity=1_000_000.0,
        base_risk_pct=0.5,
        position_pct=1.5,
        position_label="试错 1.5%",
        symbol="688001.SH",
        asset_class="equity",
    )
    assert sz_blocked["shares"] == 0
    assert sz_blocked["min_order_qty"] == 200
    assert sz_blocked["qty_step"] == 1
    assert sz_blocked["sizing_binding_constraint"] == "MIN_LOT_OVER_BUDGET"

    # When budget allows 237.6 shares on STAR -> real SSE STAR rule (>=200, +1 share increment) yields 237 shares!
    sz_ok = ce.compute_aligned_account_sizing(
        "CN",
        price=100.0,
        stop_loss=90.0,
        equity=1_000_000.0,
        base_risk_pct=0.5,
        position_pct=2.376,
        position_label="配置 2.4%",
        symbol="688001.SH",
        asset_class="equity",
    )
    assert sz_ok["shares"] == 237
    assert sz_ok["actual_risk"] <= sz_ok["risk_budget"] + 1e-6


def test_m4_m5_extended_session_halt_priority_transition_pause_and_future_print() -> None:
    """M4 & M5: Halted MUST block buy zone; 03:55-04:00 ET is TRANSITION_PAUSE; future print 2 days after close is rejected."""
    # M5: Halted stock in buy zone MUST return EXT_TRADING_HALTED / bad / NO_BUY (never EXT_IN_BUY_ZONE / good!)
    g_halt = es.evaluate_extended_guard(
        {"available": True, "price": 100.0, "chg_pct": 0.0, "spread_bps": 5.0, "age_sec": 4.0, "session_label": "美股夜盘", "trading_halted": True},
        {"price": 100.0, "stop_loss": 95.0, "ideal_buy_low": 99.0, "ideal_buy_high": 101.0},
        "BUY_NOW",
    )
    assert g_halt["code"] == "EXT_TRADING_HALTED"
    assert g_halt["severity"] == "bad"
    assert g_halt["action_override"] == "NO_BUY"

    # M5: 2026-12-09 03:57 ET MUST be TRANSITION_PAUSE (not NIGHT_SESSION)
    dt_trans = datetime(2026, 12, 9, 3, 57, 0, tzinfo=es.TZ_ET)
    s_trans = es.classify_us_session(dt_trans)
    assert s_trans["session"] == "TRANSITION_PAUSE"
    assert s_trans["is_transition_pause"] is True
    assert s_trans["is_overnight"] is False

    # M4: Print 2 days after close_utc MUST be rejected by _is_valid_post_close_print
    close_utc = datetime(2026, 12, 8, 21, 0, 0, tzinfo=timezone.utc)  # Tue 16:00 ET
    future_2d = datetime(2026, 12, 10, 21, 0, 0, tzinfo=timezone.utc)
    assert es._is_valid_post_close_print(future_2d, close_utc, 99.0, 100.0) is False
    # Print ahead of current decision clock by 5 minutes MUST be rejected
    now_utc = datetime(2026, 12, 8, 22, 0, 0, tzinfo=timezone.utc)
    t_ahead = datetime(2026, 12, 8, 22, 5, 0, tzinfo=timezone.utc)
    assert es._is_valid_post_close_print(t_ahead, close_utc, 100.5, 100.0, now_utc=now_utc) is False


def test_m6_cn_tail_spike_missing_minute_tape_is_unknown_not_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """M6: Missing/stale/dateless minute tape MUST return tail_spike_status='UNKNOWN' and tail_spike_trap=None (not False)."""
    # Simulate 14:50 on a CN trading day with empty / missing date response
    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._b = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        cmi.urllib.request,
        "urlopen",
        lambda req, timeout=4.0: _FakeResp({"data": {"sh600519": {"data": {"date": "", "data": ["1450 100 10 100000"] * 20}}}}),
    )
    res_nodate = cmi.fetch_cn_intraday_vwap_one("600519.SH", now_cn=datetime(2026, 12, 4, 14, 50, tzinfo=cmi.TZ_CN))
    assert res_nodate["tail_spike_status"] == "UNKNOWN"
    assert res_nodate["tail_spike_trap"] is None
    assert res_nodate["coverage_reason"] == "MISSING_UPSTREAM_DATE"


def test_m7_national_team_multiday_gap_and_stale_nav_rejected() -> None:
    """M7: Audit repro — Dec 1 -> Dec 4 gap with January NAV MUST reject stale NAV; fresh NAV marks multi-day span honestly."""
    base_sh = {e["code"]: 1e8 for e in nt.NATIONAL_TEAM_ETFS}
    new_sh = {e["code"]: 2e8 for e in nt.NATIONAL_TEAM_ETFS}

    # Stale January NAV for December shares -> MUST reject (available=False)
    stale_ledger = {
        "etf_shares": {"2026-12-01": base_sh, "2026-12-04": new_sh},
        "etf_nav": {"2026-01-15": {e["code"]: 1.0 for e in nt.NATIONAL_TEAM_ETFS}},
        "bench_ret_pct": {},
        "cffex_citic": {},
    }
    res_stale = nt.compute_national_team_deduction(stale_ledger)
    assert res_stale["available"] is False

    # Fresh NAV across 3-trading-day gap (Dec 1 Tue -> Dec 4 Fri) -> MUST NOT claim 16亿 is single-day flow!
    gap_ledger = {
        "etf_shares": {"2026-12-01": base_sh, "2026-12-04": new_sh},
        "etf_nav": {"2026-12-04": {e["code"]: 1.0 for e in nt.NATIONAL_TEAM_ETFS}},
        "bench_ret_pct": {},
        "cffex_citic": {},
    }
    res_gap = nt.compute_national_team_deduction(gap_ledger)
    assert res_gap["available"] is True
    assert res_gap["latest_is_single_day_verified"] is False
    assert res_gap["latest_span_trading_days"] == 3
    assert res_gap["kpis"]["latest_interval_flow_yi"] == pytest.approx(16.0)
    assert res_gap["kpis"]["daily_net_flow_yi"] == pytest.approx(round(16.0 / 3.0, 1))
    assert "非单日口径" in res_gap["deduction_bullets"][0]


def test_r1_r2_r3_r6_r7_ai_cache_price_invalidation_contradiction_guard_and_atomic_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1/R2/R3/R6/R7: Price 100->130 MUST miss AI cache (1.99% hits, 2.00% misses); valuation/summary contradictions caught; atomic concurrent disk writes preserve both keys; single-market holiday prompt."""
    # R2 valuation detector: 20% premium calling "估值显著低估" MUST fail validation
    ok_val, issues_val = ce.validate_llm_text_against_valuation("当前估值显著低估，安全垫充足", {"pe_discount_pct": -20.0})
    assert ok_val is False and len(issues_val) >= 1

    # R2 portfolio summary: structured executable_pct=18% vs LLM "实际可执行 70%" MUST NOT pass through verbatim
    pm_meta = {"target_allocated_pct": 30, "executable_pct": 18.0, "allocated_pct": 18.0, "target_active_positions": 3, "executable_positions": 3, "executable_notional": 180000, "equity_basis": 1000000, "currency": "¥"}
    raw_stub = {"regime": {"regime": "DEFENSIVE", "score": 38}, "coverage": {"loaded_symbols": 100}}
    mainlines_stub = {"M1": {"id": "M1", "title": "测试", "score": 70}}
    summary_out = pe._build_desk_summary(
        "CN",
        raw_stub,
        [_make_item("510300.SH", asset_class="etf") | {"position_label": "10%"}],
        pm_meta,
        mainlines_stub,
        pm_brief="当前策略目标30%，实际可执行 70% 积极配置。",
    )
    assert "70%" not in summary_out
    assert "18.0%" in summary_out

    # R3: Portfolio LLM fingerprint MUST change when pe_discount_pct flips +20 -> -20
    c_plus = [_make_item("NVDA", pe_discount_pct=20.0)]
    c_minus = [_make_item("NVDA", pe_discount_pct=-20.0)]
    fp1 = ce._portfolio_llm_fingerprint("US", "deepseek", "deepseek-flash", {"regime": "RISK_ON", "score": 70}, c_plus, None, None, None)
    fp2 = ce._portfolio_llm_fingerprint("US", "deepseek", "deepseek-flash", {"regime": "RISK_ON", "score": 70}, c_minus, None, None, None)
    assert fp1 != fp2

    # R1: Price 100 -> 101.99 hits cache, 100 -> 102.00 and 100 -> 130.00 MUST miss cache!
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("SCOUT_LLM_PROVIDER", "deepseek")
    eng._AI_REASON_CACHE.clear()
    eng._AI_REASON_DISK_LOADED = True
    calls: list[float] = []

    def _fake_ds(_k: str, _m: str, prompt: str, timeout_sec: float = 35.0) -> str:
        calls.append(timeout_sec)
        assert timeout_sec <= eng.AI_REASON_TOTAL_BUDGET_SEC
        return f"call-{len(calls)}"

    monkeypatch.setattr(eng, "_call_deepseek_reason", _fake_ds)

    def _mk_payload(px: float) -> dict:
        return {
            "diagnosis": {
                "symbol": "TESTPX",
                "name": "TestCo",
                "market": "US",
                "as_of_date": "2026-12-04",
                "regime": {"regime": "RISK_ON"},
                "action": "BUY_NOW",
                "fusion_score": 80,
                "triggered_labels": [],
                "trade_plan": {"price": px, "stop_loss": 90.0, "target_2": 140.0},
                "indicators": {},
                "veto": {"ice_veto": False, "blacklist_veto": False},
                "smc": {},
                "avwaps": {},
                "volume_profile": {},
                "fundamentals": {},
            },
            "capital_flow": {},
            "news": {"items": []},
        }

    r1 = eng.run_ai_deep_reasoning(_mk_payload(100.0))
    assert r1["ok"] is True and r1["cached"] is False
    r_hit = eng.run_ai_deep_reasoning(_mk_payload(101.99))
    assert r_hit["cached"] is True and r_hit["text"] == r1["text"]
    r_miss_2pct = eng.run_ai_deep_reasoning(_mk_payload(102.0))
    assert r_miss_2pct["cached"] is False and len(calls) == 2
    r_miss_130 = eng.run_ai_deep_reasoning(_mk_payload(130.0))
    assert r_miss_130["cached"] is False and len(calls) == 3

    # R6: Concurrent disk cache writes for 2 keys MUST preserve both keys cleanly
    disk_p = tmp_path / "ai_cache.json"
    monkeypatch.setattr(eng, "DISK_AI_REASON_CACHE_PATH", disk_p)
    t1 = threading.Thread(target=eng._save_ai_reason_disk_cache, args=("K_A", {"ok": True, "text": "A"}), kwargs={"allow_in_pytest": True})
    t2 = threading.Thread(target=eng._save_ai_reason_disk_cache, args=("K_B", {"ok": True, "text": "B"}), kwargs={"allow_in_pytest": True})
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    saved = json.loads(disk_p.read_text(encoding="utf-8"))
    assert "K_A" in saved and "K_B" in saved

    # R7: US-only holiday prompt MUST NOT say "美股与A股均不开盘"
    captured_prompts: list[str] = []
    monkeypatch.setattr(eng, "_call_deepseek_reason", lambda _k, _m, p, timeout_sec=35.0: captured_prompts.append(p) or "ok")
    monkeypatch.setattr(eng, "classify_us_session", lambda _dt=None: {"session": "HOLIDAY", "is_closed": True, "holiday_name": "感恩节", "next_trading_day": "2026-11-27"})
    eng.run_ai_deep_reasoning(_mk_payload(100.0), force=True)
    assert captured_prompts and "美股与A股均不开盘" not in captured_prompts[0]
    assert "美股不开盘" in captured_prompts[0]


def test_r5_r8_server_cloud_fail_closed_and_413_body_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """R5 & R8: Cloud mode refuses startup without secrets; oversized POST returns 413; worker enforces 2MB + origin secret."""
    monkeypatch.setenv("SCOUT_DEPLOY_MODE", "cloud")
    monkeypatch.delenv("SCOUT_ORIGIN_SECRET", raising=False)
    monkeypatch.delenv("SCOUT_PASSCODE", raising=False)
    with pytest.raises(RuntimeError, match="CLOUD_DEPLOY_MISCONFIGURED"):
        srv_mod.validate_deploy_config("0.0.0.0")

    monkeypatch.setenv("SCOUT_ORIGIN_SECRET", "s3cr3t")
    monkeypatch.setenv("SCOUT_PASSCODE", "p4ss")
    srv_mod.validate_deploy_config("0.0.0.0")  # passes when both secrets configured

    # Local mode oversized body returns 413 immediately
    monkeypatch.setenv("SCOUT_DEPLOY_MODE", "local")
    monkeypatch.delenv("SCOUT_ORIGIN_SECRET", raising=False)
    monkeypatch.delenv("SCOUT_PASSCODE", raising=False)
    srv = srv_mod.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        import http.client

        big = b'{"x":"' + (b"a" * 2_000_100) + b'"}'
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/api/ai_reason")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(len(big)))
            conn.endheaders()
            try:
                conn.send(big)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass  # Server rejected oversized Content-Length and replied 413 early
            resp = conn.getresponse()
            assert resp.status == 413
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # Static check on Worker index.js: enforces MAX_REQUEST_BODY_BYTES (413) & fail-closed VPS_ORIGIN_SECRET (503)
    worker_js = (Path(__file__).resolve().parents[1] / "worker" / "src" / "index.js").read_text(encoding="utf-8")
    assert "MAX_REQUEST_BODY_BYTES" in worker_js
    assert "jsonError(413" in worker_js
    assert "VPS_ORIGIN_SECRET 未配置" in worker_js
