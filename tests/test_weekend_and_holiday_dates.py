"""Regression tests for CN statutory holidays, US/CN weekend closure, cross-midnight trade dates, and UI parity."""

from __future__ import annotations

import copy
import json
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from advisor import data_loader as dl
from backend import extended_session as es
from backend import pick_ledger as pl
from backend import picks_engine as pe
from backend import session_rotation as sr
from scripts import run_scheduled_picks as rsp

TZ_CN = ZoneInfo("Asia/Shanghai")
TZ_ET = ZoneInfo("America/New_York")


def test_cn_statutory_holiday_calendar_and_missing_weekdays() -> None:
    # 2026 Spring Festival (Feb 16-23) & National Day (Oct 1-7) & makeup weekends (Feb 14, Feb 28, Oct 10)
    assert dl.is_cn_trading_day(date(2026, 2, 14)) is False  # makeup Saturday -> closed
    assert dl.is_cn_trading_day(date(2026, 2, 16)) is False
    assert dl.is_cn_trading_day(date(2026, 2, 23)) is False
    assert dl.is_cn_trading_day(date(2026, 2, 24)) is True
    assert dl.is_cn_trading_day(date(2026, 10, 1)) is False
    assert dl.is_cn_trading_day(date(2026, 10, 7)) is False
    assert dl.is_cn_trading_day(date(2026, 10, 8)) is True
    assert dl.is_cn_trading_day(date(2026, 10, 10)) is False  # makeup Saturday -> closed
    assert dl.get_cn_holiday_name(date(2026, 10, 1)) == "国庆节"

    # First day back after National Day MUST NOT treat Oct 1-7 as missing trading days
    assert dl._has_missing_weekdays("2026-09-30", "2026-10-08", market="CN") is False
    assert dl._has_missing_weekdays("2026-02-13", "2026-02-24", market="CN") is False
    assert dl._has_missing_weekdays("2026-12-03", "2026-12-07", market="CN") is True  # missing Fri Dec 4

    # is_market_live_intraday("CN") on Saturday & National Day
    sat_utc = datetime(2026, 12, 5, 7, 8, tzinfo=timezone.utc)  # 15:08 UTC+8 Sat
    cn_sat = dl.is_market_live_intraday("CN", now_utc=sat_utc)
    assert cn_sat["is_intraday"] is False
    assert cn_sat["session"] == "CN_WEEKEND"
    assert cn_sat["trade_date"] == "2026-12-04"
    assert "周末" in cn_sat["label_cn"]

    nd_utc = datetime(2026, 10, 1, 2, 30, tzinfo=timezone.utc)  # 10:30 UTC+8 Oct 1
    cn_nd = dl.is_market_live_intraday("CN", now_utc=nd_utc)
    assert cn_nd["is_intraday"] is False
    assert cn_nd["session"] == "CN_HOLIDAY"
    assert cn_nd["trade_date"] == "2026-09-30"
    assert "国庆节" in cn_nd["label_cn"]

    # _is_cn_trading_hours excludes lunch break (12:00) & National Day (10:30)
    assert sr._is_cn_trading_hours(datetime(2026, 12, 4, 10, 30, tzinfo=TZ_CN)) is True
    assert sr._is_cn_trading_hours(datetime(2026, 12, 4, 12, 0, tzinfo=TZ_CN)) is False
    assert sr._is_cn_trading_hours(datetime(2026, 12, 4, 14, 0, tzinfo=TZ_CN)) is True
    assert sr._is_cn_trading_hours(datetime(2026, 10, 1, 10, 30, tzinfo=TZ_CN)) is False


def test_us_weekend_holiday_early_close_and_nyse_rule_7_2() -> None:
    # NYSE Rule 7.2: 2027-12-31 (Friday before Sat 2028-01-01) is a normal OPEN trading day!
    assert es.is_us_market_holiday(date(2027, 12, 31)) is False
    assert es.is_us_trading_day(date(2027, 12, 31)) is True
    assert dl._dl_is_us_trading_day(date(2027, 12, 31)) is True

    # Saturday 2026-12-05 02:08 ET -> CLOSED_WEEKEND, trade_date falls back to Fri 2026-12-04
    sat_et = datetime(2026, 12, 5, 2, 8, tzinfo=TZ_ET)
    sat_sess = es.classify_us_session(sat_et)
    assert sat_sess["session"] == "CLOSED_WEEKEND"
    assert sat_sess["is_closed"] is True
    assert sat_sess["is_extended"] is False
    assert sat_sess["trade_date"] == "2026-12-04"
    assert sat_sess["next_trading_day"] == "2026-12-07"

    # Early close 2026-12-24 (13:00 ET regular close, 17:00 ET AH close): 17:30 ET is NOT AFTER_HOURS
    eve_1730 = es.classify_us_session(datetime(2026, 12, 24, 17, 30, tzinfo=TZ_ET))
    assert eve_1730["session"] == "HOLIDAY"
    assert eve_1730["is_extended"] is False

    # Sunday 20:30 ET is NOT daily clearing pause
    assert es.is_daily_clearing_pause(datetime(2026, 12, 13, 20, 30, tzinfo=TZ_ET)) is False
    assert es.is_daily_clearing_pause(datetime(2026, 12, 7, 20, 30, tzinfo=TZ_ET)) is True

    # fetch_us_extended_quotes_batch MUST short-circuit on CLOSED_WEEKEND and HOLIDAY
    assert es.fetch_us_extended_quotes_batch(["NVDA", "AAPL"], now_utc=sat_et.astimezone(timezone.utc)) == {}
    xmas_utc = datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc)
    assert es.fetch_us_extended_quotes_batch(["NVDA", "AAPL"], now_utc=xmas_utc) == {}

    # Half-day volume projection MUST NOT inflate post-13:00 ET volume on 2026-12-24
    df_half = pd.DataFrame({"date_str": ["2026-12-24"], "volume": [1000.0], "amount": [50000.0]})
    proj = dl._project_us_intraday_volume(df_half.copy(), now_et_override=datetime(2026, 12, 24, 14, 30, tzinfo=TZ_ET))
    assert float(proj["volume"].iloc[-1]) == 1000.0


def test_weekend_snapshot_isolation_cn_live_integrity_and_us_ext_clearing() -> None:
    sat_utc = datetime(2026, 12, 5, 7, 8, tzinfo=timezone.utc)  # Sat 15:08 UTC+8 / 02:08 ET

    # 1) US snapshot stale extended_quote MUST be cleared on Saturday
    us_snap = {
        "market": "US",
        "date": "2026-12-04",
        "top_picks": [
            {
                "symbol": "NVDA",
                "action": "NO_BUY",
                "regular_action": "BUY_NOW",
                "trade_plan": {"price": 135.0, "stop_loss": 125.0},
                "extended_quote": {"available": True, "price": 130.0, "session": "AFTER_HOURS"},
                "extended_guard": {"active": True, "code": "EXT_STALE_QUOTE"},
                "reasoning": {"risk_guard": "美股盘后报价已过期；跌破125止损"},
            }
        ],
    }
    pe.refresh_snapshot_extended_quotes(us_snap, now_utc=sat_utc)
    p0 = us_snap["top_picks"][0]
    assert p0["extended_quote"] is None
    assert p0["extended_guard"] is None
    assert p0["action"] == "BUY_NOW"

    # 2) CN live_integrity MUST skip on Saturday without modifying desk_summary
    cn_snap = {
        "market": "CN",
        "date": "2026-12-04",
        "generated_at": "2026-12-04 14:51:00 UTC+8",
        "desk_summary": "原始周五基准摘要",
        "top_picks": [{"symbol": "603236.SH", "name": "移远通信"}],
    }
    out_cn = pe.refresh_snapshot_live_integrity(copy.deepcopy(cn_snap), force=True, now_utc=sat_utc)
    assert out_cn["live_integrity"]["status"] == "MARKET_CLOSED_SKIPPED"
    assert out_cn["live_integrity"]["session"] == "CN_WEEKEND"
    assert out_cn["desk_summary"] == "原始周五基准摘要"

    # 3) now_pulse marks weekend as is_closed=True and emits zero live alerts
    pulse_us = pe._annotate_live_events_and_build_now_pulse("US", us_snap, now_utc=sat_utc)
    assert pulse_us["is_closed"] is True
    assert pulse_us["alerts"] == []
    assert "2026-12-07" in pulse_us["summary"]

    pulse_cn = pe._annotate_live_events_and_build_now_pulse("CN", cn_snap, now_utc=sat_utc)
    assert pulse_cn["is_closed"] is True
    assert pulse_cn["session"] == "CN_WEEKEND"
    assert "2026-12-07" in pulse_cn["summary"]


def test_cross_midnight_trade_date_scheduler_holidays_and_cli_guard(tmp_path: Path, monkeypatch) -> None:
    # 1) Cross-midnight Beijing 00:35 on Tue Dec 2 -> US ET is Mon Dec 1 11:35 -> trade date 2026-12-01!
    t_cross = datetime(2026, 12, 2, 0, 35, tzinfo=TZ_CN).astimezone(timezone.utc)
    assert pe._resolve_market_trade_date("US", t_cross) == "2026-12-01"
    # Saturday Dec 5 15:08 UTC+8 -> both US and CN resolve to Friday 2026-12-04
    sat_utc = datetime(2026, 12, 5, 15, 8, tzinfo=TZ_CN).astimezone(timezone.utc)
    assert pe._resolve_market_trade_date("US", sat_utc) == "2026-12-04"
    assert pe._resolve_market_trade_date("CN", sat_utc) == "2026-12-04"

    # 2) compute_next_run_times skips National Day (Oct 1-7) & US Christmas (Dec 25)
    cfg = dict(pe.DEFAULT_SCHEDULE_CONFIG)
    nxt_nd = pe.compute_next_run_times(cfg, now_cn=datetime(2026, 9, 30, 15, 0, tzinfo=TZ_CN))
    assert nxt_nd["CN"] == "2026-10-08 10:15 UTC+8"
    nxt_xmas = pe.compute_next_run_times(cfg, now_cn=datetime(2026, 12, 25, 10, 0, tzinfo=TZ_CN))
    assert nxt_xmas["US"] == "2026-12-28 22:00 UTC+8"

    # 3) DailyPicksScheduler skips CN National Day & catches up US 23:15 across midnight at 01:00 UTC+8!
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    monkeypatch.setattr(pe, "load_schedule_config", lambda: dict(cfg))
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        pe,
        "run_daily_picks",
        lambda mkt, live=True, trigger="manual": (
            calls.append((mkt, trigger)) or {"artifact_file": f"{mkt}.json", "generated_at": "2026-12-08 01:00:00 UTC+8"}
        ),
    )
    sched = pe.DailyPicksScheduler(window_minutes=180)
    assert sched.check_once(now_cn=datetime(2026, 10, 1, 14, 55, tzinfo=TZ_CN)) == []
    assert sched.check_once(now_cn=datetime(2026, 12, 5, 15, 0, tzinfo=TZ_CN)) == []
    trig_cross = sched.check_once(now_cn=datetime(2026, 12, 8, 1, 0, tzinfo=TZ_CN))  # Tue 01:00 UTC+8 = 105m after Mon 23:15
    assert trig_cross == ["US:2026-12-07:23:15"]

    # 4) pick_ledger MUST NOT clamp signal_bar_date onto Saturday
    ledger_file = tmp_path / "pick_ledger.jsonl"
    sat_snap = {
        "market": "CN",
        "date": "2026-12-04",
        "generated_at": "2026-12-05 15:08:00 UTC+8",
        "regime": {"regime": "SELECTIVE", "score": 55},
        "top_picks": [
            {
                "symbol": "603236.SH",
                "name": "移远通信",
                "as_of_date": "2026-12-04",
                "trade_plan": {"price": 60.0, "stop_loss": 55.0},
            }
        ],
    }
    pl.record_daily_picks_to_ledger(sat_snap, ledger_path=ledger_file)
    rows = [json.loads(line) for line in ledger_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows[0]["signal_bar_date"] == "2026-12-04"

    # 5) Headless CLI guard blocks Saturday & CN National Day
    ok_cn_sat, _ = rsp._is_market_open_for_scheduled_run("CN", sat_utc)
    ok_us_sat, _ = rsp._is_market_open_for_scheduled_run("US", sat_utc)
    ok_cn_nd, _ = rsp._is_market_open_for_scheduled_run("CN", datetime(2026, 10, 1, 14, 50, tzinfo=TZ_CN).astimezone(timezone.utc))
    assert ok_cn_sat is False
    assert ok_us_sat is False
    assert ok_cn_nd is False
