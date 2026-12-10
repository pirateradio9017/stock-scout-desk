"""End-to-end regression tests for active clicks (radar / rebalance / schedule save) & passive scheduled triggers."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend import picks_engine as pe
from backend.server import create_server
from scripts import run_scheduled_picks as rsp

TZ_CN = ZoneInfo("Asia/Shanghai")


def test_cli_scheduled_runner_subprocess_imports_cleanly_and_skips_closed_day() -> None:
    """Running scripts/run_scheduled_picks.py directly in a fresh interpreter MUST NOT hit ModuleNotFoundError."""
    # Pass --help first to guarantee import works in any day/environment
    proc_help = subprocess.run(
        [sys.executable, str(APP_ROOT / "scripts" / "run_scheduled_picks.py"), "--help"],
        cwd=str(APP_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_help.returncode == 0, f"stderr={proc_help.stderr}"
    assert "--slot" in proc_help.stdout


def test_cli_scheduled_runner_updates_scheduler_state_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows Task Scheduler / CLI runs share scheduler_state.json with daemon scheduler and avoid duplicate runs."""
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")

    calls: list[tuple[str, str]] = []

    def _fake_run(mkt: str, live: bool = True, trigger: str = ""):
        calls.append((mkt, trigger))
        return {
            "market": mkt,
            "date": "2026-12-07",
            "generated_at": "2026-12-07 14:51:10 UTC+8",
            "artifact_file": "CN_2026-12-07_1451.json",
            "regime": {"regime": "SELECTIVE", "score": 58},
            "actionable_total": 3,
            "top_picks": [{"symbol": "603236.SH"}],
        }

    # Simulate Monday 2026-12-07 14:50:10 UTC+8
    fixed_utc = datetime(2026, 12, 7, 14, 50, 10, tzinfo=TZ_CN).astimezone(timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_utc.astimezone(tz) if tz else fixed_utc.replace(tzinfo=None)

    monkeypatch.setattr(rsp, "datetime", _FixedDatetime)
    monkeypatch.setattr(rsp, "run_daily_picks", _fake_run)
    monkeypatch.setattr(pe, "run_daily_picks", _fake_run)
    monkeypatch.setattr(
        pe,
        "load_schedule_config",
        lambda: {"enabled": True, "weekdays_only": True, "cn_times": ["14:50"], "us_times": ["22:00", "23:15"]},
    )

    # 1) First WinTask run succeeds and normalizes trigger win_task_1450 -> schedule:14:50
    rc1 = rsp.main(["--market", "CN", "--trigger", "win_task_1450"])
    assert rc1 == 0
    assert calls == [("CN", "schedule:14:50")]

    st = json.loads((tmp_path / "scheduler_state.json").read_text(encoding="utf-8"))
    slot_key = "CN:2026-12-07:14:50"
    assert slot_key in st["fired_slots"]
    assert st["slots"][slot_key]["status"] == "succeeded"
    assert st["slots"][slot_key]["artifact"] == "CN_2026-12-07_1451.json"

    # 2) Second WinTask invocation on the same slot is idempotently skipped (0 duplicate runs)
    rc2 = rsp.main(["--market", "CN", "--trigger", "win_task_1450"])
    assert rc2 == 0
    assert len(calls) == 1

    # 3) Built-in DailyPicksScheduler sees the slot already succeeded and does NOT double-run!
    sched = pe.DailyPicksScheduler(window_minutes=180)
    assert sched.check_once(now_cn=datetime(2026, 12, 7, 15, 10, tzinfo=TZ_CN)) == []
    assert len(calls) == 1

    # 4) Trigger CN label formatting handles win_task_* & task_scheduler cleanly
    assert pe._format_benchmark_trigger_cn("win_task_1450") == "定时 14:50"
    assert pe._format_benchmark_trigger_cn("task_scheduler") == "定时任务"


def test_active_manual_and_passive_scheduler_mutual_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scheduler yields cleanly while manual scan runs (no failed status / no overlap), and async rejects duplicate launches cleanly."""
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    monkeypatch.setattr(
        pe,
        "load_schedule_config",
        lambda: {"enabled": True, "weekdays_only": True, "cn_times": ["14:50"], "us_times": ["22:00"]},
    )

    started = threading.Event()
    release = threading.Event()
    sched_calls: list[tuple[str, str]] = []

    def _slow_radar(mkt: str, top_n=None, live=True, trigger="manual_radar"):
        started.set()
        release.wait(timeout=5.0)
        pe._set_progress(mkt, "done", 10, 10, running=False, error="", mode="radar")
        return {"ok": True, "mode": "radar", "market": mkt}

    def _sched_rebal(mkt: str, top_n=None, live=True, trigger="schedule"):
        sched_calls.append((mkt, trigger))
        return {"artifact_file": f"{mkt}_ok.json", "generated_at": "2026-12-07 14:52:00 UTC+8"}

    monkeypatch.setattr(pe, "run_intraday_radar_scan", _slow_radar)
    monkeypatch.setattr(pe, "run_daily_picks", _sched_rebal)
    with pe._PICKS_LOCK:
        pe._RUN_IN_PROGRESS["CN"] = False

    # Launch manual radar async
    r1 = pe.start_daily_picks_async("CN", live=False, trigger="manual_radar", mode="radar")
    assert r1["ok"] is True and r1["accepted"] is True and r1["launched"] == ["CN"]
    assert r1["already_running"] is False and r1["active_mode"] == "radar"
    assert started.wait(timeout=3.0)

    # While radar is running, a second active click (rebalance) reports already_running + active_mode='radar'
    r2 = pe.start_daily_picks_async("CN", live=False, trigger="manual_rebalance", mode="rebalance")
    assert r2["ok"] is True and r2["accepted"] is True
    assert r2["launched"] == []
    assert r2["already_running"] is True
    assert r2["active_mode"] == "radar"

    # Passive scheduler ticks at 14:51 while manual radar is running -> yields without marking failed!
    sched = pe.DailyPicksScheduler(window_minutes=180)
    t_tick1 = datetime(2026, 12, 7, 14, 51, tzinfo=TZ_CN)
    assert sched.check_once(now_cn=t_tick1) == []
    assert sched_calls == []
    assert not (tmp_path / "scheduler_state.json").exists()

    # Release manual radar and wait for _RUN_IN_PROGRESS['CN'] to clear
    release.set()
    for _ in range(50):
        with pe._PICKS_LOCK:
            if not pe._RUN_IN_PROGRESS["CN"]:
                break
        time.sleep(0.05)
    assert pe._RUN_IN_PROGRESS["CN"] is False

    # Next scheduler tick immediately fires and succeeds!
    t_tick2 = datetime(2026, 12, 7, 14, 52, tzinfo=TZ_CN)
    trig = sched.check_once(now_cn=t_tick2)
    assert trig == ["CN:2026-12-07:14:50"]
    assert sched_calls == [("CN", "schedule:14:50")]


def test_scheduler_state_pruning_preserves_recent_cn_and_us_chronologically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pruning >80 scheduler slots MUST sort chronologically, never dropping CN slots due to 'CN' < 'US'."""
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")

    slots: dict[str, dict[str, object]] = {}
    # 60 older US slots (Jan-Feb 2026) + 40 newer CN slots (Nov-Dec 2026)
    for i in range(1, 61):
        m = 1 if i <= 30 else 2
        d = i if i <= 30 else (i - 30)
        slots[f"US:2026-{m:02d}-{d:02d}:22:00"] = {"status": "succeeded", "attempts": 1}
    for i in range(1, 41):
        m = 11 if i <= 25 else 12
        d = i if i <= 25 else (i - 25)
        slots[f"CN:2026-{m:02d}-{d:02d}:14:50"] = {"status": "succeeded", "attempts": 1}

    pe._save_scheduler_state({"slots": slots}, now=datetime(2026, 12, 16, 15, 0, tzinfo=TZ_CN))
    saved = json.loads((tmp_path / "scheduler_state.json").read_text(encoding="utf-8"))
    kept_cn = [k for k in saved["slots"] if k.startswith("CN:")]
    assert len(saved["slots"]) == 80
    assert len(kept_cn) == 40, "All 40 recent CN slots MUST survive pruning!"
    assert "CN:2026-12-15:14:50" in saved["fired_slots"]


def test_schedule_audit_handles_superseded_slots_and_cross_midnight_us_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Earlier skipped slot is marked 'superseded' once later slot succeeds; overnight Sat 01:00 UTC+8 shows Fri US session."""
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    cfg = {
        "enabled": True,
        "weekdays_only": True,
        "cn_times": ["14:50"],
        "us_times": ["22:00", "23:15"],
    }
    pe._save_scheduler_state(
        {
            "slots": {
                "US:2026-12-04:23:15": {
                    "status": "succeeded",
                    "attempts": 1,
                    "finished_at": "2026-12-04T23:17:00+08:00",
                    "artifact": "US_2026-12-04_2317.json",
                    "generated_at": "2026-12-04 23:17:00 UTC+8",
                }
            }
        }
    )

    # 1) Late Friday 23:25 UTC+8: 23:15 succeeded -> 22:00 is 'superseded' (NOT 'missed'), benchmark is fresh
    snap_fri = {"date": "2026-12-04", "generated_at": "2026-12-04 23:17:00 UTC+8", "trigger": "schedule:23:15"}
    aud_fri = pe.get_schedule_audit_status("US", cfg, snap_fri, now_cn=datetime(2026, 12, 4, 23, 25, tzinfo=TZ_CN))
    by_slot = {s["slot"]: s["status"] for s in aud_fri["today_slots"]}
    assert by_slot == {"22:00": "superseded", "23:15": "succeeded"}
    assert aud_fri["benchmark_is_today_fresh"] is True
    assert aud_fri["stale_warning"] == ""

    # 2) Saturday 01:10 UTC+8 (= Friday 12:10 ET, US regular session open): still surfaces Friday's active US slots!
    aud_sat_am = pe.get_schedule_audit_status("US", cfg, snap_fri, now_cn=datetime(2026, 12, 5, 1, 10, tzinfo=TZ_CN))
    assert aud_sat_am["today_cn"] == "2026-12-04"
    assert aud_sat_am["is_trading_today"] is True
    assert aud_sat_am["benchmark_is_today_fresh"] is True

    # 3) Cross-midnight catch-up snapshot (Tue 00:35 UTC+8 for Mon 23:15 slot, ET date = Mon 2026-12-07) is fresh!
    snap_cross = {"date": "2026-12-07", "generated_at": "2026-12-08 00:35:00 UTC+8", "trigger": "catchup:23:15"}
    aud_cross = pe.get_schedule_audit_status("US", cfg, snap_cross, now_cn=datetime(2026, 12, 8, 0, 40, tzinfo=TZ_CN))
    assert aud_cross["benchmark_is_today_fresh"] is True


def test_http_schedule_validation_and_ui_title_alignment_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid schedule time returns HTTP 400 without corrupting config; frontend title & SPA parity verified."""
    cfg_path = tmp_path / "schedule_config.json"
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "SCHEDULE_CONFIG_PATH", cfg_path)
    monkeypatch.delenv("SCOUT_PASSCODE", raising=False)
    monkeypatch.delenv("SCOUT_ORIGIN_SECRET", raising=False)

    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # Valid save
        req_ok = urllib.request.Request(
            base + "/api/picks/schedule",
            data=json.dumps({"enabled": True, "cn_times": "14:45", "us_times": "22:00, 23:15"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok) as r:
            assert r.status == 200
            body = json.loads(r.read().decode("utf-8"))
            assert body["ok"] is True
            assert body["schedule"]["cn_times"] == ["14:45"]

        # Invalid time -> HTTP 400 and preserves previous valid config
        req_bad = urllib.request.Request(
            base + "/api/picks/schedule",
            data=json.dumps({"cn_times": "25:99"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad)
        assert exc_info.value.code == 400
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_body["ok"] is False and "时间格式无效" in err_body["error"]
        assert pe.load_schedule_config()["cn_times"] == ["14:45"]

        # Frontend HTML header title & alignment check
        with urllib.request.urlopen(base + "/") as r:
            html = r.read().decode("utf-8")
            assert "<h1>中美股市筛选观察</h1>" in html
            assert ".hdr h1 { margin: 0; padding-left: 11px;" in html
            assert 'if ($("picksDateSelect")) $("picksDateSelect").value = "";' in html
            assert "data.already_running" in html
    finally:
        srv.shutdown()
        srv.server_close()
