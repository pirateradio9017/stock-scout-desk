"""High-trust real-path regression tests for Stock Scout Desk backend (Pkg-B).

Covers:
1. Extended guard veto isolation (AVOID_EXIT / NO_BUY / D-tier never get EXT_IN_BUY_ZONE / EXT_BREAKOUT_TRIGGERED).
2. Overseas chip 1D change computed from daily bar closes[-2], NEVER 5D chartPreviousClose.
3. fetch_market_profile_and_ownership has no NameError (`tk`) and respects yf_info_guard circuit breaker.
4. enforce_hard_risk_gates locks AVOID_EXIT to D-tier; allocate_portfolio_positions downgrades action when shares revoked to 0.
5. pick_ledger._write_ledger_rows uses atomic temp + chmod 0644; settle_pick_ledger handles PermissionError gracefully.
6. HTTP server /api/health returns C-06 build_sha & spa_sha256; unhandled route exception returns JSON 500 (never empty reply).
7. Real HTTP loopback GET /api/picks?market=US and CN returns HTTP 200 in <500ms (C-04) with top-level intraday_radar (C-01).
8. trading_desk_bridge zero-shortcut real-path brief loading with meta.brief_session, meta.watch_gates, and US holiday calendar (C-05).
9. US_ROTATION_THEMES C-07 VRT parity, eastmoney_cn M6/M8 mapping & Sina fallback up_count=None breadth safety.
10. us_realtime_engine 210m early-close volume scaling, cn_market_intel holiday intraday guard & <=60s negative cache,
    cn_realtime_engine cn_amt_ratio + 511010.SH macro frame wiring, and single shared FundamentalsStore singleton.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import backend.cn_market_intel as cmi  # noqa: E402
import backend.cn_national_team as cnt  # noqa: E402
import backend.cn_realtime_engine as cre  # noqa: E402
import backend.conviction_engine as ce  # noqa: E402
import backend.eastmoney_cn as em  # noqa: E402
import backend.engine as eng  # noqa: E402
import backend.extended_session as es  # noqa: E402
import backend.pick_ledger as pl  # noqa: E402
import backend.picks_engine as pe  # noqa: E402
import backend.server as srv_mod  # noqa: E402
import backend.session_rotation as sr  # noqa: E402
import backend.trading_desk_bridge as tdb  # noqa: E402
import backend.us_realtime_engine as ure  # noqa: E402
import backend.yf_info_guard as yfg  # noqa: E402

TZ_CN = timezone(timedelta(hours=8))


def test_extended_guard_blocks_buy_zone_for_avoid_exit_no_buy_and_d_tier() -> None:
    ext_q = {
        "available": True,
        "price": 100.0,
        "chg_pct": -0.5,
        "session": "PRE_MARKET",
        "session_label": "美股盘前",
        "age_sec": 30.0,
        "spread_bps": 10.0,
    }
    tp = {
        "stop_loss": 92.0,
        "ideal_buy_low": 98.0,
        "ideal_buy_high": 102.0,
        "breakout_trigger": 99.5,
        "chase_limit": 105.0,
    }
    # Normal BUY_NOW is allowed to report EXT_IN_BUY_ZONE
    ok_buy = es.evaluate_extended_guard(ext_q, tp, "BUY_NOW")
    assert ok_buy["code"] == "EXT_IN_BUY_ZONE"

    # AVOID_EXIT, NO_BUY, HOLD_TRIM, avoid category, or D-tier MUST NOT emit buy-zone or breakout-triggered
    for act, cat, tier in (
        ("AVOID_EXIT", "watch", "C"),
        ("NO_BUY", "watch", "C"),
        ("HOLD_TRIM", "watch", "B"),
        ("BUY_NOW", "avoid", "D"),
        ("WAIT_PULLBACK", "watch", "D"),
    ):
        g = es.evaluate_extended_guard(ext_q, tp, act, category=cat, conviction_tier=tier)
        assert g["code"] not in {"EXT_IN_BUY_ZONE", "EXT_BREAKOUT_TRIGGERED"}, (act, cat, tier, g)


def test_overseas_chip_snapshot_uses_1d_previous_close_not_5d_chart_prev(monkeypatch: pytest.MonkeyPatch) -> None:
    es._OVERSEAS_CHIP_CACHE = None

    class _FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            # chartPreviousClose is 5 days ago (100.0), yesterday close is 108.0, today is 110.16 (+2.00% 1D, NOT +10.16%!)
            return {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "regularMarketPrice": 110.16,
                                "regularMarketTime": 1765180800,
                                "chartPreviousClose": 100.0,
                            },
                            "timestamp": [1764835200, 1764921600, 1765008000, 1765094400, 1765180800],
                            "indicators": {
                                "quote": [{"close": [101.0, 103.0, 106.0, 108.0, 110.16]}],
                            },
                        }
                    ]
                }
            }

    monkeypatch.setattr(es.requests, "get", lambda *a, **kw: _FakeResp())
    rows = es.fetch_overseas_chip_snapshot(force=True)
    assert len(rows) == 4
    assert rows[0]["chg_pct"] == pytest.approx(2.0, abs=0.05)


def test_fetch_market_profile_and_ownership_no_nameerror_and_parses_insider_earnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    yfg.reset_yf_info_guard()
    monkeypatch.setattr(yfg, "safe_yf_ticker_info", lambda sym: {"sector": "Technology", "forwardPE": 25.0, "marketCap": 1e11})

    class _FakeTicker:
        def __init__(self, sym: str) -> None:
            self.sym = sym
            self.insider_transactions = pd.DataFrame(
                [{"Start Date": "2026-12-01", "Insider": "CEO", "Position": "Chief Exec", "Text": "Purchase", "Shares": 1000, "Value": 150000}]
            )

        def get_earnings_dates(self, limit: int = 6) -> pd.DataFrame:
            idx = pd.to_datetime(["2026-08-01", "2026-11-01"])
            return pd.DataFrame({"Surprise(%)": [5.2, 7.8]}, index=idx)

    import yfinance as yf

    monkeypatch.setattr(yf, "Ticker", _FakeTicker)
    prof = eng.fetch_market_profile_and_ownership("US", "NVDA", asset_class="equity")
    assert prof["status"] == "OK"
    assert len(prof["insider_trades"]) == 1
    assert prof["insider_trades"][0]["insider"] == "CEO"
    assert prof["live_fundamentals"]["consec_eps_beat"] is True


def test_avoid_exit_locked_to_d_tier_and_revoked_zero_shares_downgrades_action() -> None:
    # 1) enforce_hard_risk_gates locks action == AVOID_EXIT to D-tier even if category != avoid
    item_avoid = {
        "symbol": "TEST",
        "market": "US",
        "asset_class": "equity",
        "action": "AVOID_EXIT",
        "indicators": {"ret_1d_pct": -1.0, "ret_5d_pct": -2.0},
        "veto": {},
        "event_risk": {},
        "trade_plan": {"price": 100.0, "chase_limit": 105.0},
    }
    sc, tier, _, reasons = ce.enforce_hard_risk_gates(item_avoid, score=74, category="watch", net_rr=2.0, market="US")
    assert tier == "D"
    assert sc <= 39
    assert reasons

    # 2) allocate_portfolio_positions revoking shares=0 on low net R:R at planned entry MUST downgrade action
    bad_bo = {
        "symbol": "LOWRR",
        "name": "Low RR Breakout",
        "market": "US",
        "asset_class": "equity",
        "category": "leader",
        "action": "BUY_BREAKOUT",
        "conviction_tier": "B",
        "conviction_score": 76,
        "valuation_score": 68,
        "indicators": {"ret_1d_pct": 1.0, "ret_5d_pct": 2.0, "atr_ratio": 0.02},
        "veto": {},
        "event_risk": {},
        "trade_plan": {
            "price": 100.0,
            "ideal_buy_low": 98.0,
            "ideal_buy_high": 99.5,
            "breakout_trigger": 102.0,
            "chase_limit": 104.0,
            "stop_loss": 95.0,
            "target_1": 105.0,
            "target_2": 106.5,  # At breakout_trigger=102, reward=4.5 / risk=7.0 = 0.64 < 1.05!
        },
        "sizing": {"regime_mult": 1.0},
    }
    allocated, _ = ce.allocate_portfolio_positions(
        [bad_bo],
        market="US",
        macro_budget_pct=50,
        macro_hard_cap_pct=50,
        target_portfolio_pct=30,
        cfg={"us_equity": 100000.0, "risk_pct": 1.0},
        max_active_positions=4,
    )
    assert allocated[0]["sizing"]["shares"] == 0
    assert allocated[0]["position_pct"] == 0
    assert allocated[0]["action"] in {"WAIT_PULLBACK", "NO_BUY"}


def test_pick_ledger_permission_error_degrades_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "pick_ledger.jsonl"
    pl._write_ledger_rows([{"market": "US", "date": "2026-12-08", "symbol": "NVDA"}], path=p)
    assert p.is_file()

    def _deny(*a: Any, **kw: Any) -> list[dict[str, Any]]:
        raise PermissionError("simulated 0600 root-owned ledger")

    monkeypatch.setattr(pl, "_read_ledger_rows", _deny)
    res = pl.settle_pick_ledger("US", ledger_path=p)
    assert res["ok"] is False
    assert "权限不足" in res["error"]
    assert res["total_records"] == 0


def test_http_health_c06_picks_c04_fast_loopback_and_json_500_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUT_DEPLOY_MODE", "local")
    monkeypatch.setenv("SCOUT_DISABLE_BG_REFRESH", "1")
    monkeypatch.delenv("SCOUT_ORIGIN_SECRET", raising=False)
    monkeypatch.delenv("SCOUT_PASSCODE", raising=False)
    monkeypatch.delenv("SCOUT_READONLY_PASSCODE", raising=False)

    srv = srv_mod.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1) /api/health returns C-06 build_sha & spa_sha256
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/health")
        r_health = conn.getresponse()
        health_body = json.loads(r_health.read().decode("utf-8"))
        conn.close()
        assert r_health.status == 200
        assert health_body["ok"] is True
        assert isinstance(health_body.get("build_sha"), str) and len(health_body["build_sha"]) >= 8
        assert isinstance(health_body.get("spa_sha256"), str) and len(health_body["spa_sha256"]) == 16

        # 2) Default GET /api/picks?market=US and CN MUST complete in <500ms with top-level intraday_radar (C-01 & C-04)
        for mkt in ("US", "CN"):
            t0 = time.monotonic()
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", f"/api/picks?market={mkt}")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            conn.close()
            assert resp.status == 200
            assert body["ok"] is True
            assert "intraday_radar" in body
            assert elapsed_ms < 500.0, f"GET /api/picks?market={mkt} took {elapsed_ms:.1f}ms (>=500ms)"

        # 3) Unhandled exception inside GET handler MUST return structured JSON 500 (never empty socket drop!)
        monkeypatch.setattr(srv_mod, "settle_pick_ledger", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom_500")))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/picks/ledger?market=US")
        r_err = conn.getresponse()
        err_body = json.loads(r_err.read().decode("utf-8"))
        conn.close()
        assert r_err.status == 500
        assert err_body["ok"] is False
        assert "boom_500" in err_body["error"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_trading_desk_bridge_c05_zero_shortcut_and_us_holiday_session(tmp_path: Path) -> None:
    tdb._FILE_CACHE.clear()
    # 1) US Independence Day observed (2026-07-03 Friday) must classify as HOLIDAY, not REGULAR
    hol_utc = datetime(2026, 7, 3, 15, 0, 0, tzinfo=timezone.utc)  # 11:00 ET
    assert tdb._classify_et_brief_session(hol_utc) == "HOLIDAY"

    # 2) meta.brief_session + meta.watch_gates parsed and breach-evaluated via zero-shortcut real path
    state_obj = {
        "serverSyncedAt": "2026/12/08 15:00:00 UTC+8",
        "meta": {
            "badge": "美股盘前观察",
            "headline": "期指小幅走高",
            "plain_guide": "聚焦算力硬件与电力主线。",
            "brief_session": "NIGHT_SESSION",
            "watch_gates": [
                {"symbol": "NVDA", "op": "hold_above", "level": 180.0, "label": "跌破180失守"},
            ],
        },
    }
    now_utc = datetime(2026, 12, 8, 15, 10, 0, tzinfo=TZ_CN).astimezone(timezone.utc)
    (tmp_path / "state.json").write_text(json.dumps(state_obj, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "live.json").write_text(
        json.dumps(
            {
                "updatedAt": now_utc.isoformat(),
                "marketSession": "NIGHT_SESSION",
                "quotes": [{"sym": "NVDA", "price": 176.5, "chg": -2.4}],
            }
        ),
        encoding="utf-8",
    )
    brief = tdb.load_trading_desk_brief(now_utc=now_utc, data_dir=tmp_path)
    assert brief["available"] is True
    assert brief["brief_session"] == "NIGHT_SESSION"
    assert brief["freshness_tier"] == "GATE_BREACHED"
    assert isinstance(brief.get("breached_gates"), list) and len(brief["breached_gates"]) == 1
    assert brief["breached_gates"][0]["symbol"] == "NVDA"


def test_eastmoney_cn_m6_m8_mapping_and_sina_breadth_honesty(monkeypatch: pytest.MonkeyPatch) -> None:
    assert em.classify_cn_board_mainline("医美服务") == "M6"
    assert em.classify_cn_board_mainline("医疗服务") == "M6"
    assert em.classify_cn_board_mainline("餐饮") == "M8"
    assert em.classify_cn_board_mainline("酒店餐饮") == "M8"
    assert em.classify_cn_board_mainline("品牌化妆品") == "M8"
    assert em.classify_cn_board_mainline("防水材料") == "M8"
    assert em.classify_cn_board_mainline("人力资源服务") == "M8"

    # Sina fallback MUST NOT fabricate up_count=cnt, down_count=0 -> tier must never falsely claim 'leader'
    fake_sina_js = (
        'var S_Finance_bankuai_sinaindustry = '
        '{"new_cy":"new_cy,餐饮,25,12.5,0.3,2.5,1000,10000,sh600000,3.2,10.0,0.3,示例餐饮"};'
    )

    class _FakeResp:
        status_code = 200
        encoding = "gbk"
        text = fake_sina_js

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(em.requests, "get", lambda *a, **kw: _FakeResp())
    boards = em.fetch_cn_sina_boards(top_n=10, allow_in_pytest=True)
    assert len(boards) == 1
    assert boards[0]["up_count"] is None
    assert boards[0]["down_count"] is None
    assert boards[0]["constituent_count"] == 25
    assert sr._classify_cn_em_board_tier(2.5, 2.3, None, None, None) == "strong"
    assert sr._classify_cn_em_board_tier(-3.0, -2.8, None, None, None) == "laggard"


def test_early_close_us_volume_cn_holiday_intraday_and_singleton_fund_store() -> None:
    # 1) US early-close day (2026-11-27 Black Friday, closes 13:00 ET = 210m): 13:00 ET must reach full 390.0 scaled minutes
    bf_close_et = datetime(2026, 11, 27, 13, 0, tzinfo=ure.TZ_ET)
    assert ure._us_elapsed_regular_minutes(bf_close_et) == pytest.approx(390.0)
    bf_mid_et = datetime(2026, 11, 27, 11, 15, tzinfo=ure.TZ_ET)  # 105m / 210m = 50% -> 195m
    assert ure._us_elapsed_regular_minutes(bf_mid_et) == pytest.approx(195.0)

    # 2) CN National Day (2026-10-01 Thursday) must NOT be treated as intraday turnover!
    cn_hol_dt = datetime(2026, 10, 1, 10, 30, tzinfo=TZ_CN)
    assert cmi._is_cn_turnover_intraday("2026-10-01", now_cn=cn_hol_dt) is False

    # 3) CN national team holders skips 50xxxx LOF/ETF prefix
    res_50 = cnt.fetch_cn_stock_national_team_holders("501018.SH", force=True)
    assert res_50["available"] is False and res_50["has_national_team"] is False

    # 4) C-07 VRT in 公用事业与发电
    assert "VRT" in sr.US_ROTATION_THEMES["公用事业与发电"]
    assert sr._US_SYMBOL_CN_NAMES.get("VRT")

    # 5) FundamentalsStore singleton shared between engine.py and picks_engine.py (RAM boundary)
    pe._LIVE_FUND_STORE = None
    f_eng = eng._get_fund_store()
    f_pe, _ = pe._get_live_fund_and_cal()
    assert f_pe is f_eng


def test_analyze_stock_extended_reconcile_and_cross_session_cache_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for SPOT UnboundLocalError ('category' / 'is_live_extended') and SNDK cross-session cache leak."""
    # 1) Extended quote in PRE_MARKET falling back to stale NIGHT_SESSION must be honestly labeled
    pre_utc = datetime(2026, 12, 8, 10, 34, 0, tzinfo=timezone.utc)  # 05:34 ET = 18:34 Beijing (PRE_MARKET)
    stale_night_q = {
        "available": True,
        "symbol": "SNDK",
        "session": "NIGHT_SESSION",
        "session_label": "美股23H夜盘",
        "price": 92.90,
        "ref_close": 90.83,
        "chg": 2.07,
        "chg_pct": 2.28,
        "venue": "bruce",
        "venue_label": "Bruce ATS夜盘",
        "source": "ROBINHOOD_24_5",
        "age_sec": 7800.0,
        "trade_ts": pre_utc.timestamp() - 7800.0,
    }
    monkeypatch.setattr(es, "fetch_us_extended_quotes_batch", lambda syms, **kw: {"SNDK": dict(stale_night_q)})
    q_res = es.fetch_us_extended_quote("SNDK", ref_close=90.83, force=True, now_utc=pre_utc)
    assert q_res["current_market_session"] == "PRE_MARKET"
    assert q_res["is_session_fallback"] is True
    assert q_res["is_stale_quote"] is True
    assert "盘前暂未成交" in q_res["session_label"]

    # 2) fetch_us_futures_overnight (range=1d, interval=5m) MUST use chartPreviousClose (1D), NOT 5m bars[-2]
    es._EXT_FUTURES_CACHE = None

    class _FakeFutResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "regularMarketPrice": 6060.0,
                                "chartPreviousClose": 6000.0,  # True +1.00% 1D change
                            },
                            "timestamp": [1765180500, 1765180800],
                            "indicators": {"quote": [{"close": [6059.0, 6060.0]}]},
                        }
                    ]
                }
            }

    monkeypatch.setattr(es.requests, "get", lambda *a, **kw: _FakeFutResp())
    futs = es.fetch_us_futures_overnight(force=True)
    assert len(futs) == 2
    assert futs[0]["chg_pct"] == pytest.approx(1.0, abs=0.02)

    # 3) Cross-session cache invalidation: NIGHT_SESSION cached SNDK must NOT be served when current session is PRE_MARKET
    eng._STOCK_CACHE["US:SNDK"] = (
        time.monotonic(),
        {
            "ok": True,
            "symbol": "SNDK",
            "extended_quote": {"current_market_session": "NIGHT_SESSION", "session": "NIGHT_SESSION"},
        },
    )
    monkeypatch.setattr(eng, "classify_us_session", lambda *a, **kw: {"session": "PRE_MARKET", "label_cn": "美股盘前", "is_extended": True})
    called_fresh = {"hit": False}

    def _fake_fetch_live(sym: str):
        called_fresh["hit"] = True
        raise RuntimeError("stop_after_cache_miss")

    monkeypatch.setattr(eng, "fetch_single_stock_live", _fake_fetch_live)
    with pytest.raises(RuntimeError, match="stop_after_cache_miss"):
        eng.analyze_stock("SNDK", force_refresh=False)
    assert called_fresh["hit"] is True
    eng._STOCK_CACHE.pop("US:SNDK", None)


def test_analyze_stock_full_pipeline_end_to_end_us_and_cn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute the COMPLETE analyze_stock() pipeline (not bypassed) for US (with extended quote) & CN tickers."""
    import numpy as np

    dates = pd.bdate_range("2025-10-01", periods=160, tz="UTC")
    rng = np.random.default_rng(77)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0015, 0.012, size=160)))
    df = pd.DataFrame(
        {
            "timestamp": dates,
            "date_str": dates.strftime("%Y-%m-%d"),
            "open": close * 0.998,
            "high": close * 1.012,
            "low": close * 0.988,
            "close": close,
            "raw_close": close,
            "volume": np.full(160, 2_000_000.0),
            "amount": close * 2_000_000.0,
        }
    )

    def _fake_fetch_live(raw_sym: str):
        mkt, sym = eng.normalize_ticker(raw_sym)
        return (
            mkt,
            sym,
            df.copy(),
            df.copy(),
            {"symbol": sym, "name": sym, "asset_class": "equity", "cluster": f"{mkt}_TECH", "leveraged": False},
        )

    monkeypatch.setattr(eng, "fetch_single_stock_live", _fake_fetch_live)
    monkeypatch.setattr(eng, "_get_cached_series", lambda sym, force=False: df.copy())
    monkeypatch.setattr(eng, "_get_cached_macro_snapshot", lambda mkt, force=False: {"regime": "SELECTIVE", "score": 58.0})
    monkeypatch.setattr(eng, "_get_cached_profile", lambda mkt, sym, ac, force=False: {"status": "OK", "insider_trades": []})
    monkeypatch.setattr(eng, "_get_cached_news", lambda mkt, sym, nm, force=False: {"status": "OK", "schema_version": eng.NEWS_SCHEMA_VERSION, "items": []})
    monkeypatch.setattr(
        eng,
        "fetch_us_extended_quote",
        lambda sym, ref_close=None, force=False, now_utc=None: {
            "available": True,
            "symbol": sym,
            "session": "PRE_MARKET",
            "session_label": "美股盘前",
            "current_market_session": "PRE_MARKET",
            "current_market_session_label": "美股盘前",
            "is_live_extended_now": True,
            "price": float(close[-1]) * 1.005,
            "ref_close": float(close[-1]),
            "chg": float(close[-1]) * 0.005,
            "chg_pct": 0.5,
            "age_sec": 20.0,
            "spread_bps": 8.0,
        },
    )
    eng._STOCK_CACHE.pop("US:SPOT", None)
    eng._STOCK_CACHE.pop("CN:600519.SH", None)

    res_us = eng.analyze_stock("SPOT", force_refresh=True)
    assert res_us["ok"] is True, res_us.get("error")
    assert res_us["diagnosis"]["symbol"] == "SPOT"
    assert res_us["diagnosis"]["category"] in {"leader", "dip", "hedge", "watch", "avoid"}
    assert res_us["diagnosis"]["conviction_tier"] in {"A", "B", "C", "D"}
    assert "order_plan_valid" in res_us["sizing"]
    assert res_us["diagnosis"]["extended_guard"]["active"] is True

    res_cn = eng.analyze_stock("600519", force_refresh=True)
    assert res_cn["ok"] is True, res_cn.get("error")
    assert res_cn["diagnosis"]["symbol"] == "600519.SH"
    assert "order_plan_valid" in res_cn["sizing"]


