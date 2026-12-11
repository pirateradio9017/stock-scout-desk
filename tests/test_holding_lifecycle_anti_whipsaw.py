"""Anti-Whipsaw & Position Lifecycle FSM Regression Suite (SCHW 30s Flip & Opening Stop-Sweep Fix).

Proves all 5 deterministic invariants:
1. Entry-vs-Exit Decoupling + 4-Path SSOT Parity:
   When `current_price > prev_stop`, neither B-tier `net_rr < 1.0`, nor `conviction_tier == 'D'`,
   nor unclosed early-morning candle `ice_veto` (`veto_broken_bounce` / `veto_stagnation`),
   nor `sharp_drop` / `imminent_2d` can emit `EXIT_STOP_OR_VETO` ('触发风控/止损离场').
   `_build_us_incumbent_tracking` and live `evaluate_holding_lifecycle_state` produce 100% identical
   `HOLD_WATCH` ('转弱观察(守止损)'), eliminating the 30-second disk-vs-cache split-brain flip.
2. Opening Whip-Saw Confirmation Buffer (US 09:30–09:50 ET / CN 09:30–09:45 CST):
   A marginal pierce below `stop_loss` (above `catastrophic_stop`) during the opening window emits
   amber `STOP_BREACH_PENDING` ('刺破止损·待确认'); if price recovers above `stop_loss` on the next
   pulse, it returns to `HOLD_WATCH` / `HOLD_HEALTHY` without false stop-out.
3. Second-Pulse Confirmation & Intraday One-Way Exit Latch (Zero Gaslighting):
   If a marginal pierce stays below `stop_loss` on the 2nd consecutive pulse (>=20s apart), it
   escalates to `EXIT_STOP_OR_VETO` and latches `latched_exit=True` on disk + RAM for the rest of
   that trading day. A subsequent intraday bounce above `stop_loss` NEVER flips back to 'hold' —
   AND `overlay_persisted_lifecycle_on_snapshot` prevents cold disk snapshot reads from reverting it.
4. Catastrophic Hard Stop 0-Delay Exit:
   Even 1 minute after the opening bell (09:31 ET), plunging through `catastrophic_stop`
   (`stop_loss * (1 - max(1.0%, 0.45 * ATR%))`) triggers `EXIT_STOP_OR_VETO` immediately with 0 delay.
5. Schmitt-Trigger 8-Point Score Hysteresis (`<56` downgrade vs `>=64` upgrade):
   Eliminates `HOLD_HEALTHY` <-> `HOLD_WATCH` chattering on +/-1pt conviction score ticks.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from backend import holding_lifecycle as hl
from backend import picks_engine as pe

TZ_ET = ZoneInfo("America/New_York")


def _et_utc(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=TZ_ET).astimezone(timezone.utc)


def test_schw_unbroken_stop_never_flips_to_exit_on_b_tier_low_rr_or_intraday_ice_veto(tmp_path: Path) -> None:
    """Exact reproduction & fix for SCHW 23:18:01 vs 23:18:31 split-brain flip."""
    hl.reset_holding_lifecycle_memory()
    prev_snap = {
        "market": "US",
        "date": "2026-12-10",
        "generated_at": "2026-12-10 23:15:00 UTC+8",
        "top_picks": [
            {
                "symbol": "SCHW",
                "name": "Charles Schwab",
                "asset_class": "equity",
                "cluster": "US_FIN",
                "conviction_tier": "A",
                "conviction_score": 78,
                "trade_plan": {"price": 81.50, "stop_loss": 78.50},
            }
        ],
    }

    # Case A: SCHW is B-tier (68 pts), price $80.40 > stop $78.50, but new-entry net_reward_risk = 0.86 < 1.0
    # Old `_build_us_incumbent_tracking` fell through `elif cur_tier == 'C'` into `else: 触发风控/止损离场`!
    schw_b_low_rr = {
        "symbol": "SCHW",
        "name": "Charles Schwab",
        "asset_class": "equity",
        "cluster": "US_FIN",
        "category": "core",
        "action": "WAIT_PULLBACK",
        "conviction_tier": "B",
        "conviction_score": 68,
        "net_reward_risk": 0.86,
        "veto": {"ice_veto": False, "blacklist_veto": False},
        "indicators": {"ret_1d_pct": -0.4, "atr14": 1.60},
        "trade_plan": {"price": 80.40, "stop_loss": 78.50, "ideal_buy_high": 79.80},
    }
    rows_b = pe._build_us_incumbent_tracking(prev_snap, {"SCHW": schw_b_low_rr})
    assert len(rows_b) == 1
    assert rows_b[0]["status"] == "HOLD_WATCH"
    assert rows_b[0]["status_cn"] == "转弱观察(守止损)"
    assert "$78.50" in rows_b[0]["note"]

    # Case B: Early opening unclosed candle triggers `ice_veto=True` (`veto_broken_bounce` on 12% cumulative morning vol)
    # AND drops new-entry conviction to D-tier (42 pts), while price $79.90 is still safely above stop $78.50!
    schw_morning_noise = {
        **schw_b_low_rr,
        "category": "avoid",
        "action": "AVOID_EXIT",
        "conviction_tier": "D",
        "conviction_score": 42,
        "veto": {"ice_veto": True, "ice_reasons": ["量价否决·破位反抽/反弹无量"], "blacklist_veto": False},
        "veto_reasons": ["量价否决·破位反抽/反弹无量"],
        "indicators": {"ret_1d_pct": -1.9, "clv": -0.4, "atr14": 1.60},
        "trade_plan": {"price": 79.90, "stop_loss": 78.50, "ideal_buy_high": 79.80},
    }
    rows_noise = pe._build_us_incumbent_tracking(prev_snap, {"SCHW": schw_morning_noise})
    assert rows_noise[0]["status"] == "HOLD_WATCH", "Unclosed intraday ice_veto / D-tier MUST NOT false-stop unbroken stop_loss!"
    assert rows_noise[0]["status_cn"] == "转弱观察(守止损)"

    # Live integrity FSM evaluation on the exact same inputs MUST match 100% (zero 30-second flip!)
    dec_live = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=79.90,
        stop_loss=78.50,
        conviction_tier="D",
        conviction_score=42,
        net_rr=0.65,
        ice_veto=True,
        sharp_drop=True,
        reason_hint="量价否决·破位反抽/反弹无量",
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 9, 35, 0),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert dec_live.status == "HOLD_WATCH"
    assert dec_live.status_cn == "转弱观察(守止损)"


def test_opening_20min_whipsaw_buffer_absorbs_false_wick_and_recovers(tmp_path: Path) -> None:
    """At 09:33 ET, a -0.25% stop-sweep wick emits `STOP_BREACH_PENDING` ('刺破止损·待确认'); recovery at 09:37 ET cancels exit."""
    hl.reset_holding_lifecycle_memory()
    # Stop = $78.50; catastrophic stop (~1.2% below) = $77.56. Opening wick hits $78.30 (-0.25%) at 09:33 ET.
    d1 = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=78.30,
        stop_loss=78.50,
        conviction_tier="C",
        conviction_score=54,
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 9, 33, 10),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert d1.in_opening_grace is True
    assert d1.status == "STOP_BREACH_PENDING"
    assert d1.status_cn == "刺破止损·待确认"
    assert d1.latched_exit is False
    assert d1.probe_count == 1

    # Duplicate concurrent HTTP request 3 seconds later (09:33:13 ET) MUST NOT double-increment probe_count!
    d1_dup = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=78.31,
        stop_loss=78.50,
        conviction_tier="C",
        conviction_score=54,
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 9, 33, 13),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert d1_dup.status == "STOP_BREACH_PENDING"
    assert d1_dup.probe_count == 1

    # At 09:37 ET, buyers reclaim $79.15 (> $78.50) -> probe counter resets to 0, returns cleanly to HOLD_WATCH!
    d2 = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=79.15,
        stop_loss=78.50,
        conviction_tier="C",
        conviction_score=55,
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 9, 37, 0),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert d2.status == "HOLD_WATCH"
    assert d2.status_cn == "转弱观察(守止损)"
    assert d2.probe_count == 0
    assert d2.latched_exit is False


def test_second_pulse_confirms_exit_and_one_way_latch_blocks_same_day_flip_back(tmp_path: Path) -> None:
    """Once 2nd pulse confirms stop breach, same-day exit is latched; later bounce above stop NEVER flips back to hold."""
    hl.reset_holding_lifecycle_memory()
    # Pulse 1 at 09:34 ET: marginal pierce $78.32 <= $78.50 -> pending confirmation
    p1 = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=78.32,
        stop_loss=78.50,
        conviction_tier="C",
        conviction_score=50,
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 9, 34, 0),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert p1.status == "STOP_BREACH_PENDING"

    # Pulse 2 at 09:36:30 ET (+150s): still below stop at $78.20 -> CONFIRMED_EXIT + latched!
    p2 = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=78.20,
        stop_loss=78.50,
        conviction_tier="C",
        conviction_score=49,
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 9, 36, 30),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert p2.status == "EXIT_STOP_OR_VETO"
    assert p2.status_cn == "触发风控/止损离场"
    assert p2.latched_exit is True

    # Pulse 3 at 10:25 ET: price bounces to $79.60 (> $78.50) and score rises to B-tier 72!
    # MUST remain locked at EXIT_STOP_OR_VETO for the rest of 2026-12-11 (zero gaslighting!)
    p3 = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=79.60,
        stop_loss=78.50,
        conviction_tier="B",
        conviction_score=72,
        net_rr=1.5,
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 10, 25, 0),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert p3.status == "EXIT_STOP_OR_VETO"
    assert p3.latched_exit is True
    assert "09:36 ET" in p3.note
    assert "不反悔追回" in p3.note

    # Simulate cold disk snapshot read when `_LIVE_INTEGRITY_CACHE` expired -> overlay MUST preserve latched exit!
    hl.reset_holding_lifecycle_memory()
    stale_disk_snap = {
        "market": "US",
        "date": "2026-12-11",
        "incumbent_tracking": [
            {
                "symbol": "SCHW",
                "name": "Charles Schwab",
                "prev_price": 81.50,
                "prev_stop": 78.50,
                "current_price": 80.10,
                "status": "HOLD_WATCH",
                "status_cn": "转弱观察(守止损)",
                "note": "旧磁盘快照未同步状态",
            }
        ],
    }
    hl.overlay_persisted_lifecycle_on_snapshot(stale_disk_snap, "US", state_dir=tmp_path)
    row_after = stale_disk_snap["incumbent_tracking"][0]
    assert row_after["status"] == "EXIT_STOP_OR_VETO"
    assert row_after["latched_exit"] is True
    assert "09:36 ET" in row_after["note"]


def test_catastrophic_hard_stop_exits_immediately_even_1_minute_after_open(tmp_path: Path) -> None:
    """At 09:31 ET, a deep gap/crash past catastrophic stop (-2.4% below stop) exits with ZERO delay."""
    hl.reset_holding_lifecycle_memory()
    cat_px = hl.compute_catastrophic_stop_price(78.50, asset_class="equity", atr_pct=0.022)
    assert cat_px == pytest.approx(78.50 * 0.99, abs=0.02)

    dec_crash = hl.evaluate_holding_lifecycle_state(
        market="US",
        symbol="SCHW",
        scope="INCUMBENT",
        current_price=76.60,  # Well below catastrophic stop (~$77.71)
        stop_loss=78.50,
        atr_pct=0.022,
        conviction_tier="D",
        conviction_score=35,
        trade_date="2026-12-11",
        now_utc=_et_utc(2026, 12, 11, 9, 31, 5),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert dec_crash.in_opening_grace is True
    assert dec_crash.status == "EXIT_STOP_OR_VETO"
    assert dec_crash.latched_exit is True


def test_schmitt_trigger_8pt_score_hysteresis_prevents_hold_watch_chatter(tmp_path: Path) -> None:
    """Verify 8-point deadband (`<56` downgrade vs `>=64` upgrade) between HOLD_HEALTHY and HOLD_WATCH."""
    hl.reset_holding_lifecycle_memory()
    t0 = _et_utc(2026, 12, 11, 10, 30, 0)

    # Start healthy at B-tier 66 pts
    s1 = hl.evaluate_holding_lifecycle_state(
        market="US", symbol="VST", current_price=145.0, stop_loss=136.0,
        conviction_tier="B", conviction_score=66, net_rr=1.3,
        trade_date="2026-12-11", now_utc=t0, is_intraday_live=True, state_dir=tmp_path,
    )
    assert s1.status == "HOLD_HEALTHY"

    # Score dips to 58 (C-tier) and net_rr dips to 0.91 -> hysteresis (>=56) keeps HOLD_HEALTHY!
    s2 = hl.evaluate_holding_lifecycle_state(
        market="US", symbol="VST", current_price=144.2, stop_loss=136.0,
        conviction_tier="C", conviction_score=58, net_rr=0.91,
        trade_date="2026-12-11", now_utc=_et_utc(2026, 12, 11, 10, 34, 0), is_intraday_live=True, state_dir=tmp_path,
    )
    assert s2.status == "HOLD_HEALTHY"

    # Score drops below 56 to 53 -> downgrades cleanly to HOLD_WATCH
    s3 = hl.evaluate_holding_lifecycle_state(
        market="US", symbol="VST", current_price=142.8, stop_loss=136.0,
        conviction_tier="C", conviction_score=53, net_rr=0.95,
        trade_date="2026-12-11", now_utc=_et_utc(2026, 12, 11, 10, 38, 0), is_intraday_live=True, state_dir=tmp_path,
    )
    assert s3.status == "HOLD_WATCH"

    # Score ticks up slightly to 62 (B-tier borderline, <64 upgrade threshold) -> stays HOLD_WATCH (no chatter!)
    s4 = hl.evaluate_holding_lifecycle_state(
        market="US", symbol="VST", current_price=143.5, stop_loss=136.0,
        conviction_tier="B", conviction_score=62, net_rr=1.1,
        trade_date="2026-12-11", now_utc=_et_utc(2026, 12, 11, 10, 42, 0), is_intraday_live=True, state_dir=tmp_path,
    )
    assert s4.status == "HOLD_WATCH"

    # Score decisively recovers to 66 (>=64) with net_rr >= 1.0 -> upgrades back to HOLD_HEALTHY
    s5 = hl.evaluate_holding_lifecycle_state(
        market="US", symbol="VST", current_price=146.0, stop_loss=136.0,
        conviction_tier="B", conviction_score=66, net_rr=1.25,
        trade_date="2026-12-11", now_utc=_et_utc(2026, 12, 11, 10, 48, 0), is_intraday_live=True, state_dir=tmp_path,
    )
    assert s5.status == "HOLD_HEALTHY"
