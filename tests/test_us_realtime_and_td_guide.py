"""Regression tests for US Realtime 2.0 parity & Trading Desk '一句话读盘' bridge."""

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

import backend.picks_engine as pe  # noqa: E402
import backend.trading_desk_bridge as tdb  # noqa: E402
import backend.us_realtime_engine as ure  # noqa: E402

TZ_CN = timezone(timedelta(hours=8))


def test_trading_desk_bridge_slash_timestamp_and_freshness_tiers(tmp_path: Path) -> None:
    """Slash timestamp '2026/12/07 14:54:02 UTC+8' parses cleanly and freshness tiers work (LIVE/RECENT/STALE)."""
    tdb._FILE_CACHE.clear()
    state_obj = {
        "serverSyncedAt": "2026/12/07 14:54:02 UTC+8",
        "meta": {
            "badge": "亚盘午盘巡检 · 期指拉翻",
            "headline": "台积电与海力士领涨带动纳指期指翻红",
            "plain_guide": "资金绕开套壳AI，抢算力硬件与电力主线，握紧核心龙头严防高估软件。",
            "stance": "70% 仓位 · 聚焦硬算力主线",
            "next_gate": "今晚 21:30 初请失业金与 23:00 ISM 服务业 PMI",
            "market_brief": "1) 算力链走强\n2) SaaS 分化回落",
            "updated_at": "12-07 01:54 ET",
        },
    }
    (tmp_path / "state.json").write_text(json.dumps(state_obj, ensure_ascii=False), encoding="utf-8")

    # 1) LIVE within 4 hours (e.g. 16:00 UTC+8 -> ~66 min old)
    now_live = datetime(2026, 12, 7, 16, 0, 0, tzinfo=TZ_CN).astimezone(timezone.utc)
    b_live = tdb.load_trading_desk_brief(now_utc=now_live, data_dir=tmp_path)
    assert b_live["available"] is True
    assert b_live["fresh"] is True
    assert b_live["usable"] is True
    assert b_live["freshness_tier"] == "LIVE"
    assert b_live["synced_at_cn"] == "12-07 14:54 UTC+8"
    assert "抢算力硬件" in b_live["plain_guide"]
    assert b_live["stance"] == "70% 仓位 · 聚焦硬算力主线"
    assert "1) 算力链走强" in b_live["market_brief"]

    # 2) RECENT off-hours / weekend carry-over (e.g. 24h later -> fresh=False, usable=True!)
    now_recent = datetime(2026, 12, 8, 14, 54, 0, tzinfo=TZ_CN).astimezone(timezone.utc)
    b_recent = tdb.load_trading_desk_brief(now_utc=now_recent, data_dir=tmp_path)
    assert b_recent["available"] is True
    assert b_recent["fresh"] is False
    assert b_recent["usable"] is True
    assert b_recent["freshness_tier"] == "RECENT"

    # 3) STALE beyond 72h -> usable=False
    now_stale = datetime(2026, 12, 12, 14, 54, 0, tzinfo=TZ_CN).astimezone(timezone.utc)
    b_stale = tdb.load_trading_desk_brief(now_utc=now_stale, data_dir=tmp_path)
    assert b_stale["usable"] is False
    assert b_stale["freshness_tier"] == "STALE"


def test_trading_desk_bridge_sanitizes_leaked_session_enums(tmp_path: Path) -> None:
    """Leaked Trading Desk session enums like NIGHT_SESSION in meta.badge/headline are translated to Chinese."""
    tdb._FILE_CACHE.clear()
    state_obj = {
        "serverSyncedAt": "2026/12/08 15:58:00 UTC+8",
        "meta": {
            "badge": "NIGHT_SESSION 深V反转 · AI算力链集体修复",
            "headline": "NIGHT_SESSION 期指深V反弹，PRE_MARKET 待量能确认",
            "plain_guide": "23H夜盘 NIGHT_SESSION 反弹，盘后(AFTER_HOURS)波动收敛。",
        },
    }
    (tmp_path / "state.json").write_text(json.dumps(state_obj, ensure_ascii=False), encoding="utf-8")
    now_utc = datetime(2026, 12, 8, 16, 5, 0, tzinfo=TZ_CN).astimezone(timezone.utc)
    brief = tdb.load_trading_desk_brief(now_utc=now_utc, data_dir=tmp_path)
    assert brief["available"] is True
    assert brief["badge"] == "夜盘 深V反转 · AI算力链集体修复"
    assert brief["headline"] == "夜盘 期指深V反弹，盘前 待量能确认"
    assert brief["plain_guide"] == "23H夜盘 反弹，盘后波动收敛。"
    # Structured enum metadata stays untouched
    assert brief["brief_session"] == "NIGHT_SESSION"


def test_trading_desk_guide_surfaces_only_on_us_never_cn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Trading Desk '一句话读盘' MUST surface on US picks (including RECENT tier) and NEVER on CN picks."""
    tdb._FILE_CACHE.clear()
    state_obj = {
        "serverSyncedAt": "2026/12/06 22:00:00 UTC+8",
        "meta": {
            "badge": "美股盘前观察",
            "headline": "纳指期指走高",
            "plain_guide": "主线继续聚焦 AI 基础设施与电网，回避弱势高估值软件。",
            "stance": "65% 仓位 · 顺势偏进攻",
            "next_gate": "22:30 常规盘开盘承接",
            "market_brief": "1) 芯片链走强\n2) 美债收益率回落",
        },
    }
    (tmp_path / "state.json").write_text(json.dumps(state_obj, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("TRADING_DESK_DATA_DIR", str(tmp_path))

    now_utc = datetime(2026, 12, 7, 17, 0, 0, tzinfo=TZ_CN).astimezone(timezone.utc)  # 19h old -> RECENT & usable
    us_pulse = pe._annotate_live_events_and_build_now_pulse("US", {"top_picks": []}, now_utc=now_utc, us_futures_override=[])
    cn_pulse = pe._annotate_live_events_and_build_now_pulse("CN", {"top_picks": []}, now_utc=now_utc)

    assert us_pulse["trading_desk_shared"] is not None
    assert us_pulse["trading_desk_shared"]["usable"] is True
    assert us_pulse["trading_desk_shared"]["freshness_tier"] == "RECENT"
    assert "AI 基础设施" in us_pulse["trading_desk_shared"]["plain_guide"]
    assert us_pulse["trading_desk_shared"]["stance"] == "65% 仓位 · 顺势偏进攻"
    assert "1) 芯片链走强" in us_pulse["trading_desk_shared"]["market_brief"]
    # Strictly US-only!
    assert cn_pulse["trading_desk_shared"] is None


def test_us_in_memory_live_breadth_and_fast_radar_candidates() -> None:
    """US warm cache computes exact live BBI/MA50 breadth and fast radar pre-screen selects healthy leaders."""
    cache = ure.USUniverseWarmCache()
    dates = pd.bdate_range("2026-08-01", periods=70)

    def _mk_df(px: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date_str": [d.strftime("%Y-%m-%d") for d in dates],
                "open": np.full(70, px),
                "high": np.full(70, px * 1.01),
                "low": np.full(70, px * 0.99),
                "close": np.full(70, px),
                "raw_close": np.full(70, px),
                "volume": np.full(70, 2_000_000.0),
            }
        )

    cache.base_stats = {
        "NVDA": cache._compute_symbol_base_stats(_mk_df(100.0)),
        "MSFT": cache._compute_symbol_base_stats(_mk_df(200.0)),
    }
    b_bbi, b_ma50, n = cache.compute_live_breadth(
        {
            "NVDA": {"price": 106.0},
            "MSFT": {"price": 190.0},
        }
    )
    assert n == 2
    assert b_bbi == pytest.approx(0.5)
    assert b_ma50 == pytest.approx(0.5)

    # Verify fast radar pre-screen filters out plunging / already-chased / excluded symbols
    orig_cache = ure._US_CACHE
    try:
        cache.meta_map = {
            "NVDA": {"asset_class": "equity", "leveraged": False},
            "AVGO": {"asset_class": "equity", "leveraged": False},
            "TQQQ": {"asset_class": "etf", "leveraged": True},
            "PLTR": {"asset_class": "equity", "leveraged": False},
            "CRWD": {"asset_class": "equity", "leveraged": False},
        }
        cache.base_stats = {s: cache._compute_symbol_base_stats(_mk_df(100.0)) for s in cache.meta_map}
        ure._US_CACHE = cache
        spots = {
            "SPY": {"price": 500.0, "prev_close": 500.0, "chg_pct": 0.2, "volume": 5e7, "amount": 2.5e10},
            "NVDA": {"price": 103.0, "prev_close": 100.0, "chg_pct": 3.0, "volume": 4_000_000.0, "amount": 4.1e8},  # Healthy leader
            "AVGO": {"price": 102.5, "prev_close": 100.0, "chg_pct": 2.5, "volume": 3_000_000.0, "amount": 3.0e8},  # Excluded official
            "TQQQ": {"price": 104.0, "prev_close": 100.0, "chg_pct": 4.0, "volume": 5_000_000.0, "amount": 5.2e8},  # Leveraged -> excluded
            "PLTR": {"price": 112.0, "prev_close": 100.0, "chg_pct": 12.0, "volume": 6_000_000.0, "amount": 6.7e8},  # Chased >= 8.5% -> excluded
            "CRWD": {"price": 94.0, "prev_close": 100.0, "chg_pct": -6.0, "volume": 3_000_000.0, "amount": 2.8e8},  # Plunging -> excluded
        }
        cands = ure.select_fast_us_radar_candidates(spots, exclude_symbols={"AVGO"})
        assert cands == ["NVDA"]
    finally:
        ure._US_CACHE = orig_cache


def test_us_regular_final_lock_and_incumbent_tracking_single_source_of_truth(monkeypatch: pytest.MonkeyPatch) -> None:
    """US 23:15 REGULAR_FINAL enjoys tail-lock anti-flip protection AND US incumbent_tracking syncs live with $ currency."""
    pe._LIVE_INTEGRITY_CACHE.clear()
    dates = pd.bdate_range("2026-06-01", periods=100)
    base_df = pd.DataFrame(
        {
            "date_str": [d.strftime("%Y-%m-%d") for d in dates],
            "open": np.full(100, 100.0),
            "high": np.full(100, 102.0),
            "low": np.full(100, 98.0),
            "close": np.full(100, 100.0),
            "raw_close": np.full(100, 100.0),
            "volume": np.full(100, 2_000_000.0),
            "amount": np.full(100, 2e8),
        }
    )

    monkeypatch.setattr(pe, "fetch_us_live_batch", lambda syms, **kw: {s: base_df.copy() for s in syms})
    monkeypatch.setattr(pe, "_load_cached_ohlcv_for_symbol", lambda mkt, sym, meta: base_df.copy())
    monkeypatch.setattr(
        pe,
        "_get_live_meta_map",
        lambda mkt: {
            "SPY": {"symbol": "SPY", "asset_class": "etf", "cluster": "US_BROAD"},
            "NVDA": {"symbol": "NVDA", "asset_class": "equity", "cluster": "US_SEMI"},
            "AVGO": {"symbol": "AVGO", "asset_class": "equity", "cluster": "US_SEMI"},
        },
    )
    monkeypatch.setattr(
        pe,
        "_get_live_fund_and_cal",
        lambda: (type("F", (), {"get_snapshot": lambda *a, **k: {"grade": "A", "metrics": {}}})(), {}),
    )

    def _fake_eval(market: str, symbol: str, **kwargs: Any) -> dict[str, Any]:
        px = 140.50 if symbol == "NVDA" else 185.00
        return {
            "market": "US",
            "symbol": symbol,
            "name": "英伟达" if symbol == "NVDA" else "博通",
            "asset_class": "equity",
            "cluster": "US_SEMI",
            "action": "BUY_NOW",
            "action_label": "右侧介入",
            "fusion_score": 78.0,
            "conviction": "HIGH",
            "stage": {"code": "STAGE_2_UPTREND"},
            "rrg": {"quadrant": "LEADING"},
            "fundamentals": {"grade": "A", "metrics": {}},
            "trade_plan": {
                "price": px,
                "ideal_buy_low": px * 0.98,
                "ideal_buy_high": px * 1.01,
                "stop_loss": 132.00 if symbol == "NVDA" else 172.00,
                "target_1": px * 1.08,
                "target_2": px * 1.15,
                "chase_limit": 140.00 if symbol == "NVDA" else 182.00,
                "rr_now": 2.1,
            },
            "indicators": {
                "ret_1d_pct": 1.4 if symbol == "NVDA" else 3.2,
                "fly_overheat": True,
                "atr_ratio": 0.025,
            },
            "volume_profile": {"overhead_supply_pct": 0.1},
            "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": True},
            "triggered_labels": ["主升"],
            "triggered_playbooks": ["P1_STAGE2_LEADER"],
            "score_breakdown": {},
            "regime_sizing_mult": 1.0,
        }

    monkeypatch.setattr(pe, "evaluate_stock_fusion", _fake_eval)

    # Simulate US regular session 11:00 ET on 2026-12-07 (24:00 UTC+8)
    now_us_utc = datetime(2026, 12, 7, 16, 0, 0, tzinfo=timezone.utc)
    snap: dict[str, Any] = {
        "market": "US",
        "date": "2026-12-07",
        "generated_at": "2026-12-07 23:15:00 UTC+8",
        "official_session_phase": "REGULAR_FINAL",
        "regime": {"regime": "RISK_ON", "score": 70.0, "details": {}},
        "mainlines": [],
        "portfolio_allocation": {"target_portfolio_pct": 50, "allocated_pct": 15},
        "top_picks": [
            {
                "symbol": "NVDA",
                "name": "英伟达",
                "asset_class": "equity",
                "cluster": "US_SEMI",
                "conviction_tier": "A",
                "conviction_score": 82,
                "position_pct": 15.0,
                "target_position_pct": 15.0,
                "position_label": "主攻 (15%)",
                "trade_plan": {"price": 140.00, "stop_loss": 132.00, "target_2": 160.0, "ideal_buy_high": 141.0},
            }
        ],
        "incumbent_tracking": [
            {
                "symbol": "AVGO",
                "name": "博通",
                "asset_class": "equity",
                "prev_date": "2026-12-04",
                "prev_price": 180.00,
                "prev_stop": 172.00,
                "current_price": 180.00,
                "chg_since_prev_pct": 0.0,
                "status": "HOLD_HEALTHY",
                "status_cn": "继续持有/跟踪",
                "note": "待实时风控核验",
            }
        ],
    }

    out = pe.refresh_snapshot_live_integrity(snap, force=True, now_utc=now_us_utc)
    # 1) NVDA from 23:15 REGULAR_FINAL stays protected against +0.35% tick overheat downgrade
    assert len(out["top_picks"]) == 1
    assert out["top_picks"][0]["symbol"] == "NVDA"
    assert out["top_picks"][0].get("tail_locked_protected") is True
    assert len(out.get("live_downgraded_picks") or []) == 0

    # 2) AVGO incumbent row synced live to HOLD_TRIM + live price $185.00 (+2.78%)
    inc0 = out["incumbent_tracking"][0]
    assert inc0["symbol"] == "AVGO"
    assert inc0["current_price"] == pytest.approx(185.00, abs=0.01)
    assert inc0["chg_since_prev_pct"] == pytest.approx(2.78, abs=0.05)
    assert inc0["status"] == "HOLD_TRIM"
    assert "勿新追" in inc0["status_cn"]
    assert "¥" not in inc0["note"]


def test_us_tape_reasoning_fallback_uses_pure_us_signals() -> None:
    """US native causal tape reasoning fallback uses US futures/VIX/10Y/breadth/overseas signals, zero A-share metrics."""
    tr = ure.build_us_tape_reasoning(
        regime={"regime": "DEFENSIVE", "score": 25.0, "details": {"breadth_above_bbi_pct": 42.0, "breadth_above_ma50_pct": 48.0}},
        macro_tape={
            "futures": [
                {"symbol": "NQ=F", "label": "纳指期指", "chg_pct": -1.85},
                {"symbol": "ES=F", "label": "标普期指", "chg_pct": -1.12},
            ],
            "overseas": [
                {"symbol": "2330.TW", "label": "台积电台股", "chg_pct": -2.4},
                {"symbol": "000660.KS", "label": "SK海力士", "chg_pct": -5.1},
            ],
            "vix": 23.4,
            "tnx": 4.82,
        },
        session_rotation={"active": True, "session_label": "盘前", "themes": [{"name": "网络安全与零信任", "change": 2.6}]},
        quant_strategy_summary={"vix_vix3m": 1.07, "vol_target_scalar": 0.85},
        portfolio_allocation={"executable_pct": 24.0, "target_allocated_pct": 30.0, "pm_brief": "防守控仓三成，主攻网安与工业。"},
        is_intraday=False,
        updated_label="12-07基准",
    )
    assert tr["available"] is True
    assert tr["stance_badge"] == "宏观承压 · 防守控仓"
    assert "纳指期指 -1.85%" in tr["headline"]
    assert "VIX 斜率 1.07" in tr["headline"]
    assert "网络安全与零信任" in tr["reasoning"] and "台积电 -2.4%" in tr["reasoning"]
    assert "VIX/VIX3M 回落" in tr["next_gate"] and "10Y 美债" in tr["next_gate"]
    # Strictly zero A-share-only jargon
    joined = tr["headline"] + tr["reasoning"] + tr["next_gate"]
    for forbidden in ("涨跌停", "炸板", "国家队", "中信期指", "两市"):
        assert forbidden not in joined


def test_us_warm_cache_calls_meta_without_include_delisted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: USUniverseWarmCache.ensure_warm must not pass CN-only include_delisted to get_us_universe_meta."""
    called: list[dict[str, Any]] = []

    def _fake_us_meta(*, include_watchlist: bool = False) -> dict[str, dict[str, Any]]:
        called.append({"include_watchlist": include_watchlist})
        return {}

    monkeypatch.setattr(ure, "get_us_universe_meta", _fake_us_meta)
    cache = ure.USUniverseWarmCache()
    res = cache.ensure_warm(force=True)
    assert called == [{"include_watchlist": True}]
    assert res["loaded"] == 0
    assert res["total"] == 0


def test_scan_single_market_eval_cache_lossless_hit_and_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lossless per-symbol eval cache hits on identical bars and invalidates immediately when close changes."""
    from scripts import scan_picks as sp

    idx = pd.date_range("2025-01-02", periods=90, freq="B")
    d_strs = [d.strftime("%Y-%m-%d") for d in idx]
    base_df = pd.DataFrame(
        {
            "date_str": d_strs,
            "open": np.linspace(100.0, 120.0, 90),
            "high": np.linspace(101.0, 122.0, 90),
            "low": np.linspace(99.0, 118.0, 90),
            "close": np.linspace(100.5, 121.0, 90),
            "raw_close": np.linspace(100.5, 121.0, 90),
            "volume": np.full(90, 1_500_000.0),
        }
    )
    spy_df = base_df.copy()
    frames = {"SPY": spy_df, "NVDA": base_df.copy()}
    meta = {
        "SPY": {"symbol": "SPY", "name": "标普500ETF", "asset_class": "etf", "cluster": "US_BROAD"},
        "NVDA": {"symbol": "NVDA", "name": "英伟达", "asset_class": "equity", "cluster": "US_SEMI"},
    }

    eval_calls: list[float] = []
    real_eval = sp.evaluate_stock_fusion

    def _counting_eval(*args: Any, **kwargs: Any) -> dict[str, Any]:
        df_arg = kwargs.get("df_1d")
        eval_calls.append(float(df_arg["close"].iloc[-1]))
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(sp, "evaluate_stock_fusion", _counting_eval)
    with sp._EVAL_CACHE_LOCK:
        sp._EVAL_CACHE_BY_MKT["US"] = {}

    class _DummyFundStore:
        def get_snapshot(self, market: str, sym: str, as_of_date: str | None = None) -> dict[str, Any]:
            return {"grade": "A", "as_of_period": "2025Q3", "roe_pct": 35.0}

    cov = {"market": "US", "total_universe": 2, "loaded_symbols": 2, "live_mode": False, "latest_date": d_strs[-1]}
    r1 = sp.scan_single_market(
        "US", top_n=5, live=False, fund_store=_DummyFundStore(), calibration={},
        preloaded_universe=(frames, meta, dict(cov)),
    )
    assert len(eval_calls) == 1
    assert r1["coverage"]["eval_cache_hits"] == 0

    r2 = sp.scan_single_market(
        "US", top_n=5, live=False, fund_store=_DummyFundStore(), calibration={},
        preloaded_universe=(frames, meta, dict(cov)),
    )
    assert len(eval_calls) == 1  # 100% cache hit!
    assert r2["coverage"]["eval_cache_hits"] == 1

    # Mutate latest close -> cache MUST invalidate and re-evaluate
    frames_mut = {"SPY": spy_df, "NVDA": base_df.copy()}
    frames_mut["NVDA"].at[frames_mut["NVDA"].index[-1], "close"] = 123.45
    r3 = sp.scan_single_market(
        "US", top_n=5, live=False, fund_store=_DummyFundStore(), calibration={},
        preloaded_universe=(frames_mut, meta, dict(cov)),
    )
    assert len(eval_calls) == 2
    assert r3["coverage"]["eval_cache_hits"] == 0


def test_parse_tencent_us_batch_payload_and_dash_symbols() -> None:
    """Tencent US batch parser extracts OHLCV, date_str, prev_close, PE & BRK-B -> usBRK.B mapping cleanly."""
    sample = (
        'v_usAAPL="200~苹果~AAPL.OQ~345.87~346.85~349.76~34402411~0~0~344.75~40~0~0~0~0~0~0~0~0~345.00~200~0~0~0~0~0~0~0~0~~2026-12-04 16:00:01~-0.98~-0.28~350.92~344.27~USD~34402411~11935005858~0.24~38.52~~38.52~~1.92~50231.08~50262.45~Apple~8.98~360.83~242.57";\n'
        'v_usBRK.B="200~伯克希尔B~BRK.B.N~581.95~574.46~581.25~3977537~0~0~582.52~280~0~0~0~0~0~0~0~0~583.66~80~0~0~0~0~0~0~0~0~~2026-12-04 16:04:03~7.49~1.30~585.00~578.37~USD~3977537~2312299974~0.19~16.25~~18.75~~1.15~7235.87~12363.64~Berkshire~35.82~596.92~464.01";\n'
    )
    now_utc = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
    parsed = ure._parse_tencent_us_payload(
        sample,
        {"usAAPL": "AAPL", "usBRK.B": "BRK-B"},
        now_utc=now_utc,
        is_regular_now=False,
    )
    assert set(parsed.keys()) == {"AAPL", "BRK-B"}
    assert parsed["AAPL"]["price"] == pytest.approx(345.87)
    assert parsed["AAPL"]["prev_close"] == pytest.approx(346.85)
    assert parsed["AAPL"]["date_str"] == "2026-12-04"
    assert parsed["AAPL"]["chg_pct"] == pytest.approx(-0.28)
    assert parsed["AAPL"]["source"] == "TENCENT_US_BATCH"
    assert parsed["BRK-B"]["price"] == pytest.approx(581.95)
    assert parsed["BRK-B"]["week52_high"] == pytest.approx(596.92)



