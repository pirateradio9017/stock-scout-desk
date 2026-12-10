"""Regression tests for CN Realtime 2.0 overhaul (all 7 user-reported pain points)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import backend.cn_market_intel as cmi  # noqa: E402
import backend.cn_realtime_engine as cre  # noqa: E402
import backend.picks_engine as pe  # noqa: E402

TZ_CN = timezone(timedelta(hours=8))


def test_strict_previous_trading_day_incumbent_never_uses_today(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #5: CN prior holdings MUST strictly load date < today, never today's earlier snapshot in latest_CN.json."""
    monkeypatch.setattr(pe, "PICKS_DIR", tmp_path)

    prev_day = {"market": "CN", "date": "2026-12-04", "generated_at": "2026-12-04 14:45:00 UTC+8", "top_picks": [{"symbol": "600025.SH"}]}
    today_am = {"market": "CN", "date": "2026-12-07", "generated_at": "2026-12-07 10:15:00 UTC+8", "top_picks": [{"symbol": "603939.SH"}]}

    (tmp_path / "CN_2026-12-04.json").write_text(json.dumps(prev_day), encoding="utf-8")
    (tmp_path / "CN_2026-12-07.json").write_text(json.dumps(today_am), encoding="utf-8")
    (tmp_path / "latest_CN.json").write_text(json.dumps(today_am), encoding="utf-8")

    # Even though latest_CN.json is today (2026-12-07), before_date='2026-12-07' MUST return 2026-12-04!
    got = pe._load_previous_official_snapshot("CN", before_date="2026-12-07")
    assert got is not None
    assert got["date"] == "2026-12-04"
    assert got["top_picks"][0]["symbol"] == "600025.SH"

    # If no earlier trading day exists, return None instead of returning today's picks
    (tmp_path / "CN_2026-12-04.json").unlink()
    assert pe._load_previous_official_snapshot("CN", before_date="2026-12-07") is None


def test_intraday_turnover_projection_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #3: Intraday turnover uses U-shaped volume curve to project full-day volume & delta."""
    monkeypatch.setattr(
        cmi,
        "_fetch_eastmoney_prev_turnover_yi",
        lambda td=None: {"available": True, "prev_trade_date": "2026-12-04", "prev_turnover_yi": 18000.0},
    )
    # 10:30 AM (60 min elapsed -> 39% expected share); 7,800亿 cumulative -> projected 20,000亿 (+2,000亿放量!)
    now_1030 = datetime(2026, 12, 7, 10, 30, 0, tzinfo=TZ_CN)
    res = cmi.compute_cn_turnover_delta(7800.0, "2026-12-07", now_cn=now_1030)
    assert res["cn_turnover_is_intraday"] is True
    assert res["cn_turnover_elapsed_min"] == 60.0
    assert res["cn_projected_turnover_yi"] == pytest.approx(20000.0, rel=1e-2)
    assert res["cn_projected_delta_yi"] > 1900.0

    # After close 15:05 -> not intraday, actual delta used
    now_1505 = datetime(2026, 12, 7, 15, 5, 0, tzinfo=TZ_CN)
    res_close = cmi.compute_cn_turnover_delta(16000.0, "2026-12-07", now_cn=now_1505)
    assert res_close["cn_turnover_is_intraday"] is False
    assert "cn_projected_turnover_yi" not in res_close
    assert res_close["cn_turnover_delta_yi"] == pytest.approx(-2000.0, abs=0.2)


def test_in_memory_live_breadth_computation() -> None:
    """Bug #1 & #3: Live BBI & MA50 breadth recomputes accurately from in-memory stats + live spot map."""
    cache = cre.CNUniverseWarmCache()
    dates = pd.bdate_range("2026-08-01", periods=70)
    # Stock A flat at 10.0, Stock B flat at 20.0
    df_a = pd.DataFrame({
        "date_str": [d.strftime("%Y-%m-%d") for d in dates],
        "close": np.full(70, 10.0),
        "raw_close": np.full(70, 10.0),
        "high": np.full(70, 10.1),
        "volume": np.full(70, 1_000_000.0),
    })
    df_b = pd.DataFrame({
        "date_str": [d.strftime("%Y-%m-%d") for d in dates],
        "close": np.full(70, 20.0),
        "raw_close": np.full(70, 20.0),
        "high": np.full(70, 20.1),
        "volume": np.full(70, 1_000_000.0),
    })
    cache.base_stats = {
        "600001.SH": cache._compute_symbol_base_stats(df_a),
        "600002.SH": cache._compute_symbol_base_stats(df_b),
    }
    # Spot: A rallies to 11.0 (above BBI & MA50), B drops to 18.0 (below BBI & MA50) -> 50% / 50%
    b_bbi, b_ma50, n = cache.compute_live_breadth({
        "600001.SH": {"price": 11.0},
        "600002.SH": {"price": 18.0},
    })
    assert n == 2
    assert b_bbi == pytest.approx(0.5)
    assert b_ma50 == pytest.approx(0.5)

    # Both rally -> 100% / 100%
    b_bbi2, b_ma502, _ = cache.compute_live_breadth({
        "600001.SH": {"price": 11.0},
        "600002.SH": {"price": 22.0},
    })
    assert b_bbi2 == pytest.approx(1.0)
    assert b_ma502 == pytest.approx(1.0)


def test_schedule_audit_accepts_preheated_1445_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #2: Pre-heated 14:44:30 completion satisfies the 14:45 official slot cleanly."""
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    cfg = {
        "enabled": True,
        "weekdays_only": True,
        "cn_times": ["10:15", "14:45"],
        "us_times": ["22:00", "23:15"],
    }
    now_1450 = datetime(2026, 12, 7, 14, 50, 0, tzinfo=TZ_CN)
    pe.record_scheduled_slot_result(
        "CN",
        "14:45",
        status="succeeded",
        date_str="2026-12-07",
        generated_at="2026-12-07 14:44:30 UTC+8",
        now_cn=now_1450,
    )
    snap = {
        "date": "2026-12-07",
        "generated_at": "2026-12-07 14:44:30 UTC+8",
        "trigger": "schedule:14:45",
    }
    audit = pe.get_schedule_audit_status("CN", cfg, snap, now_cn=now_1450)
    assert audit["benchmark_is_today_fresh"] is True
    assert audit["stale_warning"] == ""


def test_single_source_of_truth_incumbent_sync_and_tail_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bugs #2 & #4: Live integrity syncs incumbent_tracking (zero contradiction) AND tail-locks 14:45 picks against tiny ticks."""
    pe._LIVE_INTEGRITY_CACHE.clear()
    dates = pd.bdate_range("2026-06-01", periods=100)
    base_df = pd.DataFrame({
        "date_str": [d.strftime("%Y-%m-%d") for d in dates],
        "open": np.full(100, 10.0),
        "high": np.full(100, 10.2),
        "low": np.full(100, 9.8),
        "close": np.full(100, 10.0),
        "raw_close": np.full(100, 10.0),
        "volume": np.full(100, 1_000_000.0),
        "amount": np.full(100, 10_000_000.0),
    })

    # Mock CN spot & cached frames & fusion evaluator
    monkeypatch.setattr(pe, "fetch_cn_spot_batch", lambda syms, **kw: {
        "510300.SH": {"date_str": "2026-12-07", "price": 4.0, "prev_close": 4.0, "open": 4.0, "high": 4.02, "low": 3.98, "volume": 1e6, "amount": 4e6, "chg_pct": 0.0},
        "603939.SH": {"date_str": "2026-12-07", "price": 27.65, "prev_close": 27.0, "open": 27.1, "high": 27.7, "low": 27.0, "volume": 1e6, "amount": 2.7e7, "chg_pct": 2.4},
        "511090.SH": {"date_str": "2026-12-07", "price": 122.90, "prev_close": 121.81, "open": 122.0, "high": 123.0, "low": 121.9, "volume": 1e6, "amount": 1.2e8, "chg_pct": 0.89},
    })
    monkeypatch.setattr(pe, "_load_cached_ohlcv_for_symbol", lambda mkt, sym, meta: base_df.copy())
    monkeypatch.setattr(pe, "_overlay_cn_spot_bar", lambda df, sp, sym: df.copy())
    monkeypatch.setattr(pe, "_has_missing_weekdays", lambda d1, d2: False)
    monkeypatch.setattr(pe, "_get_live_meta_map", lambda mkt: {
        "510300.SH": {"symbol": "510300.SH", "asset_class": "etf", "cluster": "CN_BROAD"},
        "603939.SH": {"symbol": "603939.SH", "asset_class": "equity", "cluster": "CN_PHARMA"},
        "511090.SH": {"symbol": "511090.SH", "asset_class": "etf", "cluster": "CN_BOND"},
    })
    monkeypatch.setattr(pe, "_get_live_fund_and_cal", lambda: (type("F", (), {"get_snapshot": lambda *a, **k: {"grade": "A", "metrics": {}}})(), {}))

    def _fake_eval(market: str, symbol: str, **kwargs: Any) -> dict[str, Any]:
        is_bond = symbol == "511090.SH"
        px = 122.90 if is_bond else 27.65
        return {
            "market": "CN",
            "symbol": symbol,
            "name": "30年国债ETF" if is_bond else "益丰药房",
            "asset_class": "etf" if is_bond else "equity",
            "cluster": "CN_BOND" if is_bond else "CN_PHARMA",
            "action": "BUY_NOW",
            "action_label": "右侧介入",
            "fusion_score": 76.0,
            "conviction": "HIGH",
            "stage": {"code": "STAGE_2_UPTREND"},
            "rrg": {"quadrant": "LEADING"},
            "fundamentals": {"grade": "A", "metrics": {}},
            "trade_plan": {
                "price": px,
                "ideal_buy_low": px * 0.98,
                "ideal_buy_high": px * 1.01,
                "stop_loss": 118.76 if is_bond else 26.34,
                "target_1": px * 1.06,
                "target_2": px * 1.12,
                "chase_limit": 27.60 if not is_bond else 122.50,  # Slightly exceeded by +0.11%!
                "rr_now": 2.2,
            },
            "indicators": {
                "ret_1d_pct": 0.89 if is_bond else 2.4,
                "fly_overheat": True,  # Triggers soft overheat gate!
                "atr_ratio": 0.02,
            },
            "volume_profile": {"overhead_supply_pct": 0.1},
            "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": True},
            "triggered_labels": ["主升"],
            "triggered_playbooks": ["P1_STAGE2_LEADER"],
            "score_breakdown": {},
            "regime_sizing_mult": 1.0,
        }

    monkeypatch.setattr(pe, "evaluate_stock_fusion", _fake_eval)

    snap: dict[str, Any] = {
        "market": "CN",
        "date": "2026-12-07",
        "generated_at": "2026-12-07 14:45:00 UTC+8",
        "official_session_phase": "TAIL_FINAL",
        "regime": {"regime": "SELECTIVE", "score": 55.0, "details": {}},
        "mainlines": [],
        "portfolio_allocation": {"target_portfolio_pct": 30, "allocated_pct": 10},
        "top_picks": [
            {
                "symbol": "603939.SH",
                "name": "益丰药房",
                "asset_class": "equity",
                "cluster": "CN_PHARMA",
                "conviction_tier": "A",
                "conviction_score": 80,
                "position_pct": 10.0,
                "target_position_pct": 10.0,
                "position_label": "主攻 (10%)",
                "trade_plan": {"price": 27.62, "stop_loss": 26.34, "target_2": 31.0, "ideal_buy_high": 27.8},
            }
        ],
        "incumbent_tracking": [
            {
                "symbol": "511090.SH",
                "name": "30年国债ETF",
                "asset_class": "etf",
                "prev_date": "2026-12-04",
                "prev_price": 121.81,
                "prev_stop": 118.76,
                "current_price": 121.81,
                "chg_since_prev_pct": 0.0,
                "status": "HOLD_HEALTHY",
                "status_cn": "继续持有/跟踪",
                "note": "结构健康(A级 75分)",
            }
        ],
    }

    # Simulate 14:58 UTC+8 (2 min before close, price ticked from 27.62 -> 27.65 = +0.11%)
    now_1458_utc = datetime(2026, 12, 7, 14, 58, 0, tzinfo=TZ_CN).astimezone(timezone.utc)
    out = pe.refresh_snapshot_live_integrity(snap, force=True, now_utc=now_1458_utc)

    # 1) Bug #2 fixed: 603939.SH from 14:45 TAIL_FINAL MUST stay in top_picks (tail_locked_protected), NOT downgraded!
    assert len(out["top_picks"]) == 1
    assert out["top_picks"][0]["symbol"] == "603939.SH"
    assert out["top_picks"][0].get("tail_locked_protected") is True
    assert len(out.get("live_downgraded_picks") or []) == 0

    # 2) Bug #4 fixed: 511090.SH in incumbent_tracking MUST be live-synced to HOLD_TRIM + live price 122.90 + live C tier (zero stale A-grade 75分!)
    inc0 = out["incumbent_tracking"][0]
    assert inc0["symbol"] == "511090.SH"
    assert inc0["current_price"] == pytest.approx(122.90, abs=0.01)
    assert inc0["chg_since_prev_pct"] == pytest.approx(0.89, abs=0.05)
    assert inc0["status"] == "HOLD_TRIM"
    assert "勿新追" in inc0["status_cn"]
    assert "A级 75分" not in inc0["note"]
    assert inc0["conviction_tier"] == "C"


def test_cn_tape_reasoning_causal_synthesis_and_llm_blend() -> None:
    """CN causal tape reasoning synthesizes 3-part headline/reasoning/next_gate from 4 live dimensions."""
    tr = cre.build_cn_tape_reasoning(
        regime={"regime": "DEFENSIVE", "score": 0, "details": {"breadth_above_bbi_pct": 34.4, "breadth_above_ma50_pct": 31.0}},
        cn_weather={
            "cn_total_turnover_yi": 15700.0,
            "cn_turnover_delta_yi": -4489.0,
            "cn_turnover_is_intraday": False,
            "cn_sentiment": {"sentiment_level": "COLD", "zt_count": 51, "dt_count": 42, "zb_rate_pct": 31.0, "prev_zt_avg_chg_pct": 1.7},
        },
        session_rotation={
            "active": True,
            "themes": [{"name": "白酒", "change": 4.2, "net_inflow_yi": 18.5}],
        },
        national_team={
            "available": True,
            "flow_20d_yi": 2701.0,
            "flow_5d_yi": 104.0,
            "citic_net_short_chg_1d": 2441,
            "stance_code": "DEFENSIVE_WAIT",
        },
        portfolio_allocation={
            "allocated_pct": 22.5,
            "target_portfolio_pct": 30.0,
            "pm_brief": "缩量防守。排雷重点：地产链业绩塌陷与预减股严禁接刀。",
        },
        cn_dual_track={"mode": "DEFENSIVE_SHELTER"},
        is_intraday=False,
        updated_label="12-07基准",
    )
    assert tr["available"] is True
    assert tr["stance_badge"] == "托底背离 · 防守控仓"
    assert "2,701亿" in tr["headline"] and "+2441" in tr["headline"]
    assert "白酒" in tr["reasoning"] and "存量超跌切换" in tr["reasoning"] and "地产链" in tr["reasoning"]
    assert "1.8 万亿" in tr["next_gate"] and "中信期指" in tr["next_gate"]

    # When DeepSeek provides structured llm_tape_reasoning, it takes precedence cleanly
    tr_llm = cre.build_cn_tape_reasoning(
        regime={"regime": "DEFENSIVE", "score": 0, "details": {}},
        portfolio_allocation={
            "llm_tape_reasoning": {
                "headline": "宽基托底与期指加空对峙，红利债金成唯一避风港",
                "reasoning": "缩量环境下白酒单日脉冲难成主线，严控总仓守现金与底仓。",
                "next_gate": "放量回1.8万亿且期指减空再切进攻。",
            }
        },
        is_intraday=False,
    )
    assert tr_llm["mode"] == "LLM_PLUS_LIVE"
    assert tr_llm["headline"] == "宽基托底与期指加空对峙，红利债金成唯一避风港"
    assert tr_llm["next_gate"] == "放量回1.8万亿且期指减空再切进攻。"
