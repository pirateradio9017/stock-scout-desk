"""Regression tests for Stock Scout Desk v4 upgrades:
- US 23/5 trading calendar, NIGHT_SESSION / DAILY_PAUSE / HOLIDAY classification & M6 strict session isolation
- Yahoo v7 23H night quote manual chg computation & night-vs-post reversal detection
- Sharp-drop & single-day-chase hard risk gates
- Strong anchor hysteresis lock (healthy incumbent retention, <=2 voluntary swap cap, mandatory risk eviction)
- Non-destructive intraday radar scan (mode='radar', 0 DS calls, official latest_{mkt}.json untouched)
- Catch-up scheduler (180m window, US holiday skip, latest-due-slot dedupe) & honest stale audit
- Co-located read-only Trading Desk bridge & 3h portfolio LLM fingerprint cache
- Frontend 3-tier decoupled buttons & Worker SPA parity
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

import backend.conviction_engine as ce
import backend.extended_session as es
import backend.picks_engine as pe
import backend.trading_desk_bridge as tdb

TZ_ET = ZoneInfo("America/New_York")
TZ_CN = ZoneInfo("Asia/Shanghai")
APP_ROOT = Path(__file__).resolve().parents[1]


def _make_item(
    sym: str,
    *,
    score: int = 86,
    tier: str = "A",
    action: str = "BUY_NOW",
    price: float = 100.0,
    ret_1d: float = 1.5,
    clv: float = 0.65,
    stop: float = 92.0,
    chase: float = 108.0,
    veto: bool = False,
    category: str = "leader",
    rr: float = 2.2,
    market: str = "US",
) -> dict[str, Any]:
    return {
        "symbol": sym,
        "name": f"{sym} Corp",
        "market": market,
        "asset_class": "equity",
        "cluster": "US_SEMI" if market == "US" else "CN_SEMI",
        "leveraged": False,
        "conviction_score": score,
        "conviction_tier": tier,
        "fusion_score": score,
        "action": action,
        "regular_action": action,
        "category": category,
        "veto_ice": veto,
        "net_reward_risk": rr,
        "trade_plan": {
            "price": price,
            "stop_loss": stop,
            "ideal_buy_low": round(price * 0.96, 2),
            "ideal_buy_high": round(price * 1.01, 2),
            "breakout_trigger": round(price * 1.04, 2),
            "chase_limit": chase,
            "target_1": round(price * 1.12, 2),
            "target_2": round(price * 1.24, 2),
            "rr_now": rr,
            "rr_ideal": rr + 0.4,
            "stop_pct_from_now": round((price - stop) / price * 100.0, 2),
        },
        "indicators": {
            "ret_1d_pct": ret_1d,
            "ret_5d_pct": 3.0,
            "ret_20d_pct": 8.0,
            "clv": clv,
            "vol_ratio20": 1.3,
        },
        "event_risk": {"days_to_earnings": 25},
        "valuation": {"quality_grade": "A", "valuation_score": 78, "valuation_tag": "估值合理"},
        "pillars": {
            "macro_regime": 12,
            "trend_alpha": 22,
            "volume_pattern": 17,
            "valuation_quality": 17,
            "rr_structure": 18,
        },
        "reasoning": {"short_why": "趋势共振", "risk_guard": f"破 {stop} 止损"},
    }


def test_us_23_5_calendar_and_session_classification() -> None:
    assert es.is_us_market_holiday(date(2026, 12, 25)) is True
    assert es.is_us_trading_day(date(2026, 12, 25)) is False
    assert es.is_us_trading_day(date(2026, 12, 7)) is True
    assert es.get_us_market_close(date(2026, 12, 24)) == dt_time(13, 0)

    # Pre-23/5 cutover (2026-12-03 22:00 ET) preserves legacy OVERNIGHT label
    pre_cut = es.classify_us_session(datetime(2026, 12, 3, 22, 0, tzinfo=TZ_ET))
    assert pre_cut["session"] == "OVERNIGHT"
    assert pre_cut["is_23h_active"] is False
    assert pre_cut["is_extended"] is True

    # Sunday 2026-12-06 20:30 ET -> 30 min BEFORE 21:00 ET 23/5 launch -> legacy OVERNIGHT with is_23h_active=False
    sun_before = es.classify_us_session(datetime(2026, 12, 6, 20, 30, tzinfo=TZ_ET))
    assert sun_before["session"] == "OVERNIGHT"
    assert sun_before["is_23h_active"] is False

    # Sunday 2026-12-06 21:15 ET -> 23H NIGHT_SESSION active, trade_date rolls to Monday 2026-12-07
    sun_night = es.classify_us_session(datetime(2026, 12, 6, 21, 15, tzinfo=TZ_ET))
    assert sun_night["session"] == "NIGHT_SESSION"
    assert sun_night["label_cn"] == "美股23H夜盘"
    assert sun_night["is_23h_active"] is True
    assert sun_night["is_extended"] is True
    assert sun_night["trade_date"] == "2026-12-07"

    # Monday 2026-12-07 20:15 ET -> DAILY_PAUSE (20:00-21:00 ET)
    mon_pause = es.classify_us_session(datetime(2026, 12, 7, 20, 15, tzinfo=TZ_ET))
    assert mon_pause["session"] == "DAILY_PAUSE"
    assert mon_pause["is_daily_pause"] is True
    assert mon_pause["is_extended"] is False

    # Christmas holiday 2026-12-25 11:00 ET -> HOLIDAY
    xmas = es.classify_us_session(datetime(2026, 12, 25, 11, 0, tzinfo=TZ_ET))
    assert xmas["session"] == "HOLIDAY"
    assert xmas["is_extended"] is False


def test_m6_strict_session_isolation_and_yahoo_23h_night_quote() -> None:
    # M6: NIGHT_SESSION / OVERNIGHT / PRE_MARKET MUST NOT fall back to stale AFTER_HOURS
    assert "AFTER_HOURS" not in es._SESSION_PRIORITY["NIGHT_SESSION"]
    assert "AFTER_HOURS" not in es._SESSION_PRIORITY["OVERNIGHT"]
    assert "AFTER_HOURS" not in es._SESSION_PRIORITY["PRE_MARKET"]
    assert "NIGHT_SESSION" not in es._SESSION_PRIORITY["DAILY_PAUSE"]
    assert "AFTER_HOURS" in es._SESSION_PRIORITY["DAILY_PAUSE"]

    # Yahoo 23H overnight extractor computes chg manually vs regularMarketPrice & ignores bogus fulldayChangePercent
    now_et = datetime(2026, 12, 7, 22, 10, tzinfo=TZ_ET)
    now_utc = now_et.astimezone(timezone.utc)
    meta = {
        "hasPrePostMarketData": True,
        "regularMarketPrice": 100.0,
        "postMarketPrice": 105.0,
        "overnightMarketPrice": 101.0,
        "overnightMarketTime": int(now_utc.timestamp()) - 30,
        "fulldayChangePercent": 99.9,  # bogus Yahoo field MUST be ignored
    }
    extracted = es.extract_yahoo_overnight_quote(meta, 100.0, now_utc=now_utc)
    assert extracted is not None
    ext_px, ext_chg_pct, ts_dt = extracted
    assert ext_px == pytest.approx(101.0)
    assert ext_chg_pct == pytest.approx(1.0)  # (101/100 - 1)*100, NOT 99.9

    vs_post = round(((ext_px / 105.0) - 1.0) * 100.0, 2)  # -3.81%
    q = {
        "available": True,
        "symbol": "NVDA",
        "session": "NIGHT_SESSION",
        "session_label": "美股23H夜盘",
        "price": ext_px,
        "ref_close": 100.0,
        "chg_pct": ext_chg_pct,
        "post_close_price": 105.0,
        "vs_post_chg_pct": vs_post,
        "age_sec": 30.0,
    }

    # Reversal warning triggers in evaluate_extended_guard without breaking stop/chase priority
    guard = es.evaluate_extended_guard(
        q,
        {"price": 100.0, "stop_loss": 92.0, "chase_limit": 108.0, "ideal_buy_low": 96.0, "ideal_buy_high": 100.0},
        action="BUY_NOW",
    )
    assert guard["warnings"] and any("倒跌" in w for w in guard["warnings"])

    # Stop-loss breach retains highest priority over reversal warning
    q_breach = dict(q, price=90.0, chg_pct=-10.0)
    guard_breach = es.evaluate_extended_guard(
        q_breach,
        {"price": 100.0, "stop_loss": 92.0, "chase_limit": 108.0, "ideal_buy_low": 96.0, "ideal_buy_high": 100.0},
        action="BUY_NOW",
    )
    assert guard_breach["code"] == "EXT_GAP_BELOW_STOP"
    assert guard_breach["action_override"] == "NO_BUY"


def test_sharp_drop_and_single_day_chase_hard_gates() -> None:
    # Sharp drop (-4.97%, weak close) blocked from A/B & 0% allocation
    drop_it = _make_item("603236.SH", market="CN", ret_1d=-4.97, clv=0.15, score=87, tier="A")
    assert ce.is_sharp_drop_gated(drop_it) is True
    g_sc, g_tier, _, reasons = ce.enforce_hard_risk_gates(drop_it, score=87, category="leader", net_rr=2.1)
    assert g_tier == "C" and g_sc <= 58
    assert any("急跌" in r for r in reasons)
    act_drop = ce.reconcile_action_with_conviction(
        "BUY_NOW",
        conv_tier=g_tier,
        category="leader",
        price=100.0,
        ideal_buy_high=101.0,
        sharp_drop=True,
    )
    assert act_drop in {"NO_BUY", "WAIT_PULLBACK"}

    # Single-day chase (+11.39% CRWD scenario) blocked from BUY_NOW & 0% allocation
    chase_it = _make_item("CRWD", market="US", ret_1d=11.39, price=520.0, chase=500.0, score=96, tier="A")
    assert ce.is_single_day_chase_gated(chase_it, "US") is True
    c_sc, c_tier, _, c_reasons = ce.enforce_hard_risk_gates(chase_it, score=96, category="leader", net_rr=2.3)
    assert c_tier == "C" and c_sc <= 62
    assert any("追高" in r or "单日已暴涨" in r for r in c_reasons)
    act_chase = ce.reconcile_action_with_conviction(
        "BUY_NOW",
        conv_tier=c_tier,
        category="leader",
        price=520.0,
        ideal_buy_high=480.0,
        single_day_chase=True,
    )
    assert act_chase == "WAIT_PULLBACK"

    # Healthy normal stock passes cleanly
    ok_it = _make_item("NVDA", market="US", ret_1d=2.1, price=100.0, chase=108.0, score=88, tier="A")
    assert ce.is_sharp_drop_gated(ok_it) is False
    assert ce.is_single_day_chase_gated(ok_it, "US") is False
    ok_sc, ok_tier, _, _ = ce.enforce_hard_risk_gates(ok_it, score=88, category="leader", net_rr=2.2)
    assert ok_tier == "A" and ok_sc == 88


def test_strong_anchor_hysteresis_lock_stability_and_risk_eviction() -> None:
    prev_top = [
        _make_item("AAA", score=86, tier="A"),
        _make_item("BBB", score=84, tier="A"),
        _make_item("CCC", score=82, tier="A"),
        _make_item("DDD", score=80, tier="B"),
        _make_item("EEE", score=79, tier="B"),
        _make_item("FFF", score=78, tier="B"),
    ]
    prev_snap = {"generated_at": "2026-12-03 22:00:00 UTC+8", "top_picks": prev_top}

    # Case 1: Minor score jitter (+3 on challengers) -> ZERO healthy incumbents replaced!
    cur_map = {x["symbol"]: dict(x) for x in prev_top}
    fresh_minor = [
        _make_item("NEW1", score=85, tier="A"),  # +7 vs FFF(78) -> wait A over B with +5 triggers! Make B 81 (+3)
        _make_item("NEW2", score=81, tier="B"),
        _make_item("NEW3", score=80, tier="B"),
    ]
    fresh_minor[0] = _make_item("NEW1", score=82, tier="B")  # only +4 over FFF(78), same tier -> rejected!
    for ch in fresh_minor:
        cur_map[ch["symbol"]] = ch

    locked, meta = pe._apply_anchor_hysteresis_lock(
        fresh_selected=fresh_minor + prev_top,
        enriched_map=cur_map,
        prev_snapshot=prev_snap,
        market="US",
        max_picks=6,
    )
    assert {x["symbol"] for x in locked} == {"AAA", "BBB", "CCC", "DDD", "EEE", "FFF"}
    assert meta["retained_count"] == 6
    assert meta["voluntary_swaps"] == 0
    assert all(x["anchor_retained"] is True and x["anchor_badge"] == "续留核心" for x in locked)

    # Case 2: 4 super-strong challengers (+15 score) -> voluntary swaps strictly capped at <= 2!
    cur_map2 = {x["symbol"]: dict(x) for x in prev_top}
    super_ch = [_make_item(f"SUP{i}", score=96 - i, tier="A") for i in range(1, 5)]
    for ch in super_ch:
        cur_map2[ch["symbol"]] = ch
    locked2, meta2 = pe._apply_anchor_hysteresis_lock(
        fresh_selected=super_ch + prev_top,
        enriched_map=cur_map2,
        prev_snapshot=prev_snap,
        market="US",
        max_picks=6,
        max_voluntary_swaps=2,
    )
    assert meta2["voluntary_swaps"] == 2
    assert meta2["retained_count"] == 4
    new_badges = [x for x in locked2 if x["anchor_badge"] == "本批新晋"]
    assert len(new_badges) == 2

    # Case 3: 1 incumbent breaks down (sharp drop) -> evicted by risk & replaced WITHOUT consuming swap quota
    cur_map3 = {x["symbol"]: dict(x) for x in prev_top}
    cur_map3["FFF"] = _make_item("FFF", score=55, tier="C", ret_1d=-5.2, clv=0.1)
    repl = [_make_item("REP1", score=83, tier="B")]
    cur_map3["REP1"] = repl[0]
    locked3, meta3 = pe._apply_anchor_hysteresis_lock(
        fresh_selected=repl + prev_top[:5],
        enriched_map=cur_map3,
        prev_snapshot=prev_snap,
        market="US",
        max_picks=6,
    )
    assert meta3["risk_evicted_count"] == 1
    assert meta3["voluntary_swaps"] == 0
    assert "FFF" not in {x["symbol"] for x in locked3}
    assert "REP1" in {x["symbol"] for x in locked3}


def test_intraday_radar_mode_is_non_destructive_and_zero_ds(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pe, "PICKS_DIR", tmp_path)
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "_LIVE_INTEGRITY_CACHE", {})

    official_snap = {
        "ok": True,
        "market": "US",
        "generated_at": "2026-12-04 22:00:00 UTC+8",
        "date": "2026-12-04",
        "trigger": "schedule:22:00",
        "top_picks": [_make_item("ANCHOR1", score=88, tier="A")],
    }
    official_path = tmp_path / "latest_US.json"
    official_raw = json.dumps(official_snap, ensure_ascii=False, indent=2)
    official_path.write_text(official_raw, encoding="utf-8")

    # Ensure portfolio LLM synthesis is NEVER invoked during radar mode
    def _forbid_llm(*args, **kwargs):
        raise AssertionError("Radar mode MUST NOT call LLM / DeepSeek!")

    monkeypatch.setattr(pe, "synthesize_portfolio_with_llm", _forbid_llm)

    cand_anchor = _make_item("ANCHOR1", score=89, tier="A")
    cand_new = _make_item("RADARX", score=87, tier="A")

    def _fake_scan(market, top_n=12, live=False, progress_cb=None, return_context=True):
        return {
            "market": market,
            "regime": {"regime": "RISK_ON", "score": 78, "details": {}},
            "coverage": {"loaded_symbols": 2, "total_universe": 2},
            "top_picks": [cand_anchor, cand_new],
            "pullback_watch": [],
            "_context": {"evaluated": [cand_anchor, cand_new], "frames": {}, "meta_map": {}, "rrg_by_etf": {}},
        }

    monkeypatch.setattr(pe, "scan_single_market", _fake_scan)
    monkeypatch.setattr(pe, "compute_market_mainlines", lambda *a, **k: {})
    monkeypatch.setattr(pe, "_enrich_pick_item", lambda it, *a, **k: dict(it))

    radar_res = pe.run_intraday_radar_scan("US", live=False, trigger="manual_radar")
    assert radar_res["mode"] == "radar"
    assert radar_res["llm_calls"] == 0
    assert [x["symbol"] for x in radar_res["new_movers"]] == ["RADARX"]
    # Official benchmark file MUST remain completely untouched
    assert official_path.read_text(encoding="utf-8") == official_raw
    assert (tmp_path / "radar_US.json").exists()


def test_scheduler_catchup_holiday_skip_and_honest_stale_audit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    cfg = {
        "enabled": True,
        "weekdays_only": True,
        "cn_times": ["14:50"],
        "us_times": ["22:00", "23:15"],
        "top_n": 12,
        "cn_equity": 1000000.0,
        "us_equity": 500000.0,
    }
    monkeypatch.setattr(pe, "load_schedule_config", lambda: dict(cfg))

    calls: list[tuple[str, str]] = []

    def _fake_run(mkt: str, live: bool = True, trigger: str = "manual"):
        calls.append((mkt, trigger))
        return {"artifact_file": f"{mkt}_fake.json", "generated_at": "2026-12-07 15:25:00 UTC+8"}

    monkeypatch.setattr(pe, "run_daily_picks", _fake_run)
    sched = pe.DailyPicksScheduler(window_minutes=180)

    # 1) Missed CN 14:50 caught up at 15:25 (elapsed 35m <= 180m) as catchup:14:50
    t_cn_catchup = datetime(2026, 12, 7, 15, 25, tzinfo=TZ_CN)  # Monday
    trig1 = sched.check_once(now_cn=t_cn_catchup)
    assert trig1 == ["CN:2026-12-07:14:50"]
    assert calls[-1] == ("CN", "catchup:14:50")

    # 2) At US 23:20, both 22:00 and 23:15 are within 180m -> ONLY latest due slot (23:15) fires (no double run!)
    t_us_late = datetime(2026, 12, 7, 23, 20, tzinfo=TZ_CN)
    trig2 = sched.check_once(now_cn=t_us_late)
    assert trig2 == ["US:2026-12-07:23:15"]
    assert calls[-1] == ("US", "schedule:23:15")

    # 3) US Holiday (Christmas 2026-12-25 22:05) -> US skipped!
    t_xmas = datetime(2026, 12, 25, 22, 5, tzinfo=TZ_CN)  # Friday Christmas
    trig3 = sched.check_once(now_cn=t_xmas)
    assert not any(k.startswith("US:") for k in trig3)

    # 4) Honest stale audit: yesterday's snapshot displayed after today's 14:50 slot -> stale_warning populated
    stale_snap = {"date": "2026-12-04", "generated_at": "2026-12-04 14:51:00 UTC+8", "trigger": "schedule:14:50"}
    audit_stale = pe.get_schedule_audit_status("CN", cfg, stale_snap, now_cn=datetime(2026, 12, 7, 15, 10, tzinfo=TZ_CN))
    assert audit_stale["benchmark_is_today_fresh"] is False
    assert "尚未入库" in audit_stale["stale_warning"] or "14:50" in audit_stale["stale_warning"]

    fresh_snap = {"date": "2026-12-07", "generated_at": "2026-12-07 14:51:00 UTC+8", "trigger": "schedule:14:50"}
    audit_fresh = pe.get_schedule_audit_status("CN", cfg, fresh_snap, now_cn=datetime(2026, 12, 7, 15, 10, tzinfo=TZ_CN))
    assert audit_fresh["benchmark_is_today_fresh"] is True
    assert audit_fresh["stale_warning"] == ""

    # 5) Internal English trigger tags (e.g. v5_final_verify) must always map to clean Chinese labels
    verify_snap = {"date": "2026-12-04", "generated_at": "2026-12-04 21:05:19 UTC+8", "trigger": "v5_final_verify"}
    audit_verify = pe.get_schedule_audit_status("CN", cfg, verify_snap, now_cn=datetime(2026, 12, 5, 0, 21, tzinfo=TZ_CN))
    assert audit_verify["benchmark_trigger_cn"] == "手动校准"
    assert pe._format_benchmark_trigger_cn("schedule:23:15") == "定时 23:15"
    assert pe._format_benchmark_trigger_cn("catchup:14:50") == "补跑 14:50"
    assert pe._format_benchmark_trigger_cn("manual_rebalance") == "手动重算"
    assert pe._format_benchmark_trigger_cn("custom_cli_tag") == "手动校准"


def test_trading_desk_bridge_readonly_and_portfolio_llm_fingerprint_cache(tmp_path: Path, monkeypatch) -> None:
    # 1) Co-located Trading Desk bridge reads fresh JSON & rejects stale JSON without writing
    td_dir = tmp_path / "td_data"
    td_dir.mkdir()
    now_utc = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
    recent_iso = (now_utc - timedelta(minutes=12)).isoformat()
    (td_dir / "state.json").write_text(
        json.dumps(
            {
                "serverSyncedAt": recent_iso,
                "meta": {
                    "badge": "23H夜盘 · 偏强观察",
                    "headline": "纳指期指小幅走高",
                    "plain_guide": "夜盘承接良好，核心半导体未破防守位。",
                    "next_gate": "04:00 ET 盘前量能确认",
                    "regime": "RISK_ON",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (td_dir / "live.json").write_text(
        json.dumps({"updatedAt": recent_iso, "quotes": [{"sym": "NQ=F", "price": 21500.0, "chg": 0.45}]}),
        encoding="utf-8",
    )
    (td_dir / "news.json").write_text(
        json.dumps({"updatedAt": recent_iso, "items": [{"title": "NVDA launches new chip", "pubDate": recent_iso, "tag": "AI"}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("TRADING_DESK_DATA_DIR", str(td_dir))
    tdb._FILE_CACHE.clear()

    brief = tdb.load_trading_desk_brief(now_utc=now_utc)
    assert brief["fresh"] is True
    assert brief["badge"] == "23H夜盘 · 偏强观察"
    assert "0额外DS" in brief["source_label"]

    live_q = tdb.load_trading_desk_live_quotes(now_utc=now_utc)
    assert live_q["fresh"] is True and live_q["quotes"]["NQ=F"]["chg"] == pytest.approx(0.45)

    # Stale timestamp (10h ago) -> fresh=False
    stale_brief = tdb.load_trading_desk_brief(now_utc=now_utc + timedelta(hours=10))
    assert stale_brief["fresh"] is False

    # 2) Portfolio LLM 3h fingerprint cache saves duplicate DeepSeek calls
    monkeypatch.setattr(ce, "PORTFOLIO_LLM_CACHE_PATH", tmp_path / "portfolio_llm_cache.json")
    monkeypatch.setattr(ce, "_PORTFOLIO_LLM_MEM_CACHE", {})
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")

    ds_calls: list[str] = []

    class _FakeResp:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "portfolio_pct": 60,
                                    "pm_brief": "主升趋势稳健，保留核心芯片配置并严格控仓。",
                                    "picks": [
                                        {
                                            "symbol": "NVDA",
                                            "alloc_pct": 12,
                                            "role_label": "核心主攻",
                                            "valuation_tag": "估值合理",
                                            "catalyst_thesis": "量价共振，配12%核心仓",
                                        }
                                    ],
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            }

    def _fake_post(url, headers=None, json=None, timeout=None):
        ds_calls.append(str((json or {}).get("model") or ""))
        return _FakeResp()

    monkeypatch.setattr(ce.requests, "post", _fake_post)
    items = [_make_item("NVDA", score=89, tier="A")]
    regime = {"regime": "RISK_ON", "score": 76}

    r1 = ce.synthesize_portfolio_with_llm(
        "US",
        regime,
        {},
        items,
        default_portfolio_pct=60,
        use_cache=True,
        allow_in_pytest=True,
    )
    r2 = ce.synthesize_portfolio_with_llm(
        "US",
        regime,
        {},
        items,
        default_portfolio_pct=60,
        use_cache=True,
        allow_in_pytest=True,
    )
    assert len(ds_calls) == 1, "Second call with same portfolio fingerprint must reuse 3h cache!"
    assert r1["llm_meta"]["enhanced"] is True and r1["llm_meta"].get("cached") is False
    assert r2["llm_meta"]["enhanced"] is True and r2["llm_meta"].get("cached") is True
    assert r2["pm_brief"] == r1["pm_brief"]


def test_frontend_3tier_controls_and_worker_spa_parity() -> None:
    html = (APP_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    spa_js = (APP_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")

    # 3-tier decoupled UI elements present
    assert 'id="runPicksNowBtn"' in html and "扫描盘中异动" in html
    assert 'id="rebalancePicksBtn"' in html and "重算今日基准" in html
    assert 'id="picksNowPulse"' in html
    assert 'id="picksSchedAudit"' in html
    assert "45m缓存" in html

    # Deduplicated Now-First pulse layout: collapsible Trading Desk brief & alert chip dedup
    assert 'class="td-shared-fold"' in html
    assert 'class="td-shared-summary"' in html
    assert '!hasTopBrief ? " open" : ""' in html
    assert "领涨「[^」]+」" in html

    # Top-bar refreshBtn MUST NOT trigger destructive picks scan
    m = re.search(r'\$\("refreshBtn"\)\.addEventListener\("click",\s*\(\)\s*=>\s*\{([\s\S]*?)\}\);', html)
    assert m is not None
    refresh_body = m.group(1)
    assert "loadPicks(" in refresh_body
    assert "triggerPicksScan(" not in refresh_body

    # Worker SPA JS stays strictly synced with frontend/index.html
    expected_js = f"const INDEX_HTML = {json.dumps(html, ensure_ascii=False)};\nexport default INDEX_HTML;\n"
    assert spa_js == expected_js
