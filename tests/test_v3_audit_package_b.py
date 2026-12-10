"""V3 Audit Package B regression tests (Scout Desk cross-desk bridge & US futures matching)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
QUANT_ROOT = (
    APP_ROOT / "quant-research-desk"
    if (APP_ROOT / "quant-research-desk" / "advisor").is_dir()
    else APP_ROOT.parent / "quant-research-desk"
)
for p in (APP_ROOT, QUANT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.trading_desk_bridge import load_trading_desk_brief, load_trading_desk_live_quotes
from backend.us_realtime_engine import build_us_tape_reasoning


def test_premarket_brief_downgrades_after_regular_open_and_watch_gate_breach(tmp_path: Path):
    # 09:09 ET = 14:09 UTC (EST, Dec 7)
    state_obj = {
        "serverSyncedAt": "2026-12-07T14:09:12Z",
        "meta": {
            "headline": "盘前芯片承压，等09:30验证MU 682.80与GEV 734",
            "plain_guide": "盘前观望",
            "next_gate": "09:30开盘后验证MU守住682.80、GEV守住734",
            "watch_gates": [
                {"symbol": "MU", "op": "hold_above", "level": 682.80},
                {"symbol": "GEV", "op": "hold_above", "level": 734.00},
            ],
        },
    }
    # 09:38 ET = 14:38 UTC (regular intraday session)
    live_obj = {
        "updatedAt": "2026-12-07T14:37:58Z",
        "marketSession": "INTRADAY",
        "quotes": [
            {"sym": "MU", "price": 658.17, "stale": False},
            {"sym": "GEV", "price": 732.09, "stale": False},
        ],
    }
    (tmp_path / "state.json").write_text(json.dumps(state_obj), encoding="utf-8")
    (tmp_path / "live.json").write_text(json.dumps(live_obj), encoding="utf-8")

    now_utc = datetime(2026, 12, 7, 14, 38, 45, tzinfo=timezone.utc)
    brief = load_trading_desk_brief(now_utc=now_utc, data_dir=tmp_path)
    assert brief["available"] is True
    assert brief["fresh"] is False
    assert brief["freshness_tier"] in {"SESSION_STALE", "GATE_BREACHED"}
    assert brief["next_gate"] == ""
    assert len(brief["breached_gates"]) == 2
    assert brief["evidence_group"] == "TRADING_DESK_SHARED_BRIEF"


def test_future_timestamp_rejected_not_clamped_to_live(tmp_path: Path):
    live_obj = {
        "updatedAt": "2026-12-08T00:00:00Z",
        "marketSession": "PRE_MARKET",
        "quotes": [{"sym": "SPY", "price": 600.0}],
    }
    (tmp_path / "live.json").write_text(json.dumps(live_obj), encoding="utf-8")
    now_utc = datetime(2026, 12, 7, 0, 0, 0, tzinfo=timezone.utc)
    res = load_trading_desk_live_quotes(now_utc=now_utc, data_dir=tmp_path)
    assert res["fresh"] is False
    assert res["freshness_tier"] == "FUTURE_TIMESTAMP_INVALID"
    assert res["clock_skew_sec"] > 3600


def test_missing_event_timestamp_does_not_fallback_to_file_mtime(tmp_path: Path):
    (tmp_path / "live.json").write_text(json.dumps({"quotes": [{"sym": "SPY", "price": 600.0}]}), encoding="utf-8")
    res = load_trading_desk_live_quotes(now_utc=datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc), data_dir=tmp_path)
    assert res["fresh"] is False
    assert res["freshness_tier"] == "MISSING_EVENT_TS"


def test_us_tape_reasoning_does_not_mislabel_es_as_nq_when_nq_missing():
    out = build_us_tape_reasoning(
        regime={"regime": "SELECTIVE", "score": 55, "details": {"breadth_above_bbi_pct": 52.0}},
        macro_tape={"futures": [{"symbol": "ES=F", "chg_pct": -0.45}]},
    )
    assert "标普期指 -0.45%" in out["headline"]
    assert "纳指期指" not in out["headline"]
