"""Unit and local HTTP API contract tests for Stock Scout Desk."""

from __future__ import annotations

import json
import math
import sys
import threading
import urllib.request
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from datetime import datetime
from backend.engine import (  # noqa: E402
    _analyze_news_catalysts,
    _classify_news_tag,
    _compute_sizing_reference,
    _is_predominantly_chinese,
    _is_relevant_us_em_news,
    _localize_news_items_zh,
    _strip_html_text,
    sanitize_json,
    search_symbols,
)
from backend.extended_session import (  # noqa: E402
    TZ_ET,
    classify_us_session,
    evaluate_extended_guard,
)
from backend.picks_engine import (  # noqa: E402
    TZ_CN,
    compute_next_run_times,
    load_schedule_config,
)
from backend.server import create_server  # noqa: E402


def test_sanitize_json_removes_nan_and_inf() -> None:
    raw = {"a": float("nan"), "b": float("inf"), "c": [1.5, -float("inf"), {"ok": True}]}
    clean = sanitize_json(raw)
    dumped = json.dumps(clean, allow_nan=False)
    parsed = json.loads(dumped)
    assert parsed["a"] is None
    assert parsed["b"] is None
    assert parsed["c"][0] == 1.5
    assert parsed["c"][1] is None


def test_search_symbols_finds_watchlist_core_and_adhoc() -> None:
    res_wl = search_symbols("CRWD")
    assert any(x["symbol"] == "CRWD" and x["is_watchlist"] for x in res_wl)

    res_cn = search_symbols("600519")
    assert any(x["symbol"] == "600519.SH" and x["market"] == "CN" and not x.get("adhoc") for x in res_cn)

    res_us_wide = search_symbols("RKLB")
    assert any(x["symbol"] == "RKLB" and not x.get("adhoc") for x in res_us_wide)

    res_adhoc = search_symbols("IONQ")
    assert any(x["symbol"] == "IONQ" and x.get("adhoc") for x in res_adhoc)


def test_sizing_reference_respects_us_and_cn_lots() -> None:
    us = _compute_sizing_reference("US", price=200.0, stop_loss=190.0)
    assert us["default_equity"] == 500_000.0
    assert us["lot_size"] == 1
    assert us["suggested_shares"] == 250  # $2500 budget / $10 risk = 250 shares

    cn_ok = _compute_sizing_reference("CN", price=10.0, stop_loss=9.5)
    assert cn_ok["default_equity"] == 1_000_000.0
    assert cn_ok["lot_size"] == 100
    assert cn_ok["suggested_shares"] == 10_000  # ¥5000 / ¥0.5 = 10000 shares (within 35% cap)

    cn_too_expensive = _compute_sizing_reference("CN", price=1500.0, stop_loss=1400.0)
    assert cn_too_expensive["suggested_shares"] == 0  # 1 lot risk ¥10000 > ¥5000


def test_schedule_next_runs_and_clean_naming() -> None:
    cfg = load_schedule_config()
    assert cfg["us_equity"] == 500_000.0
    assert cfg["cn_equity"] == 1_000_000.0
    assert "10:15" in cfg["cn_times"] and "14:45" in cfg["cn_times"]
    assert "22:00" in cfg["us_times"]

    # Tuesday 13:00 UTC+8 -> same-day 14:45 CN & 22:00 US
    tue = datetime(2026, 12, 1, 13, 0, tzinfo=TZ_CN)
    nxt = compute_next_run_times(cfg, now_cn=tue)
    assert nxt["CN"] == "2026-12-01 14:45 UTC+8"
    assert nxt["US"] == "2026-12-01 22:00 UTC+8"

    # Saturday 10:00 UTC+8 -> skips weekend to Monday 2026-12-07 10:15 CN & 22:00 US
    sat = datetime(2026, 12, 5, 10, 0, tzinfo=TZ_CN)
    nxt_wknd = compute_next_run_times(cfg, now_cn=sat)
    assert nxt_wknd["CN"].startswith("2026-12-07 10:15")
    assert nxt_wknd["US"].startswith("2026-12-07 22:00")

    # Verify zero legacy term in UI & backend python files
    legacy = "\u51b0\u795e"
    for p in [
        APP_ROOT / "frontend" / "index.html",
        APP_ROOT / "backend" / "engine.py",
        APP_ROOT / "backend" / "conviction_engine.py",
        APP_ROOT / "backend" / "picks_engine.py",
        APP_ROOT / "backend" / "session_rotation.py",
        APP_ROOT / "README.md",
    ]:
        txt = p.read_text(encoding="utf-8")
        assert legacy not in txt or ".replace(" in txt, f"Unexpected legacy term in {p}"


def test_news_tag_word_boundaries_and_us_em_relevance() -> None:
    # 'cybersecurity' must NOT trigger 'sec' -> 监管风险; ARR & Free Cash Flow -> 财报业绩
    assert (
        _classify_news_tag(
            "CrowdStrike (CRWD) Is Growing ARR and Free Cash Flow as AI Fuels Cybersecurity Demand"
        )
        == "财报业绩"
    )
    # 'against' must NOT trigger 'ai' -> 产品催化; short positions / bet against -> 监管风险
    assert (
        _classify_news_tag(
            "Michael Burry Plans To Bet Against PANW and CRWD, While Revealing 10 Short Positions"
        )
        == "监管风险"
    )
    assert (
        _classify_news_tag(
            "CrowdStrike Expands Nvidia Partnership To Bring High-Performance AI Inference To Falcon Guardian"
        )
        == "产品催化"
    )
    assert _classify_news_tag("Stocks to Watch: Anthropic, Nvidia, Rubrik") == "市场快讯"

    # Eastmoney prefix cleanup
    cleaned = _strip_html_text("，纳斯达克：CRWD）总裁兼首席执行官George Kurtz提交Form4持股变动声明。")
    assert cleaned.startswith("总裁兼首席执行官")

    # Short-ticker relevance guard (BE vs BE半导体/BESI)
    assert not _is_relevant_us_em_news(
        "BE",
        "Bloom Energy",
        "欧洲半导体板块下跌，意法半导体、BE半导体等股价跌幅达4%至8%",
        "11月20日，BE半导体（BESI）和阿斯麦下跌",
    )
    assert _is_relevant_us_em_news(
        "BE",
        "Bloom Energy",
        "美股ETF追踪 | Bloom Energy暴涨18%",
        "升幅榜前三席均为做多Bloom Energy（BE）的杠杆ETF。",
    )


def test_localize_news_items_zh_preserves_native_and_translates_en(monkeypatch) -> None:
    import backend.engine as eng

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(eng, "_load_news_zh_cache", lambda: None)
    monkeypatch.setattr(eng, "_save_news_zh_cache", lambda: None)
    monkeypatch.setattr(eng, "_NEWS_ZH_CACHE", {})

    def fake_gemini(pending, sym, name):
        out = {}
        for row in pending:
            if "Partnership" in row["raw_title"]:
                out[row["idx"]] = (
                    "CrowdStrike 深化英伟达合作，为 Falcon Guardian 引入高性能 AI 推理",
                    "CrowdStrike 正评估英伟达 Groq 3 LPX 以加速 SafeMind 安全模型，识别针对 AI 系统的提示词注入攻击。",
                )
        return out

    def fake_gtx(text, timeout=4.5):
        if "Rocketed" in text:
            return "CrowdStrike 股价今日大涨的原因"
        if "annual recurring revenue" in text:
            return "该公司披露年度经常性收入突破 10 亿美元，并推出新的云安全创新功能。"
        return "中文测试译文内容"

    monkeypatch.setattr(eng, "_gemini_translate_news_batch", fake_gemini)
    monkeypatch.setattr(eng, "_gtx_translate_zh", fake_gtx)

    raw_items = [
        {
            "title": "CrowdStrike Expands Nvidia Partnership To Bring High-Performance AI Inference To Falcon Guardian",
            "summary": "CrowdStrike is evaluating Nvidia's Groq 3 LPX to accelerate its SafeMind models.",
            "publisher": "Stocktwits",
            "published_at": "12-01 19:19",
            "link": "https://example.com/1",
            "tag": "市场快讯",
        },
        {
            "title": "Why CrowdStrike Stock Rocketed Higher Today",
            "summary": "The company revealed it had surpassed $1 billion in annual recurring revenue.",
            "publisher": "Motley Fool",
            "published_at": "12-01 08:48",
            "link": "https://example.com/2",
            "tag": "市场快讯",
        },
        {
            "title": "摩根大通上调CrowdStrike目标价至240美元",
            "summary": "摩根大通将网络安全公司CrowdStrike（CRWD.O）目标价由235美元上调至240美元。",
            "publisher": "财联社",
            "published_at": "11-23 18:03",
            "link": "https://example.com/3",
            "tag": "市场快讯",
        },
    ]

    # Default mode (SCOUT_NEWS_USE_LLM unset / 0): zero LLM calls, free gtx + native Chinese
    monkeypatch.delenv("SCOUT_NEWS_USE_LLM", raising=False)
    llm_calls = []

    def tracking_gemini(pending, sym, name):
        llm_calls.append(len(pending))
        return fake_gemini(pending, sym, name)

    monkeypatch.setattr(eng, "_gemini_translate_news_batch", tracking_gemini)

    localized_default = _localize_news_items_zh([dict(x) for x in raw_items], sym="CRWD", name="CrowdStrike")
    assert len(localized_default) == 3
    assert llm_calls == [], "Default news localization must not spend LLM/DS quota"
    for it in localized_default:
        assert _is_predominantly_chinese(it["title"]), f"Title not Chinese: {it['title']}"
        assert _is_predominantly_chinese(it["summary"]), f"Summary not Chinese: {it['summary']}"
    assert localized_default[0]["lang_mode"] == "zh_gtx"
    assert localized_default[0]["translated"] is True
    assert localized_default[1]["lang_mode"] == "zh_gtx"
    assert localized_default[1]["translated"] is True
    assert "10 亿美元" in localized_default[1]["summary"]
    assert localized_default[2]["lang_mode"] == "zh_native"
    assert localized_default[2]["translated"] is False
    assert localized_default[2]["tag"] == "大行评级"

    # Opt-in LLM mode (allow_llm=True on fresh cache): routes to Gemini batch then gtx fallback
    monkeypatch.setattr(eng, "_NEWS_ZH_CACHE", {})
    localized = _localize_news_items_zh([dict(x) for x in raw_items], sym="CRWD", name="CrowdStrike", allow_llm=True)
    assert len(localized) == 3
    for it in localized:
        assert _is_predominantly_chinese(it["title"]), f"Title not Chinese: {it['title']}"
        assert _is_predominantly_chinese(it["summary"]), f"Summary not Chinese: {it['summary']}"
        assert len(it["summary"]) >= 10

    assert localized[0]["lang_mode"] == "zh_gemini"
    assert localized[0]["translated"] is True
    assert localized[0]["tag"] == "产品催化"
    assert "Partnership" in localized[0]["original_title"]

    assert localized[1]["lang_mode"] == "zh_gtx"
    assert localized[1]["translated"] is True
    assert "10 亿美元" in localized[1]["summary"]

    assert localized[2]["lang_mode"] == "zh_native"
    assert localized[2]["translated"] is False
    assert localized[2]["tag"] == "大行评级"


def test_lazy_news_translation_cache_only_and_on_click_deepseek(monkeypatch) -> None:
    import backend.engine as eng

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-lazy")
    monkeypatch.setenv("SCOUT_LLM_PROVIDER", "deepseek")
    monkeypatch.setattr(eng, "_load_news_zh_cache", lambda: None)
    monkeypatch.setattr(eng, "_save_news_zh_cache", lambda: None)
    monkeypatch.setattr(eng, "_save_disk_watchlist_cache_entry", lambda k, p: None)
    monkeypatch.setattr(eng, "_NEWS_ZH_CACHE", {})
    monkeypatch.setattr(eng, "_NEWS_CACHE", {})
    monkeypatch.setattr(eng, "_STOCK_CACHE", {})

    ds_calls: list[int] = []
    gtx_calls: list[str] = []

    def fake_ds(pending, sym, name):
        ds_calls.append(len(pending))
        out = {}
        for row in pending:
            out[row["idx"]] = (
                "OpenAI 营收不及预期传闻冲击光模块板块，Coherent 跌 7%",
                "据报道 OpenAI 年化营收增长放缓，Coherent 与 Astera Labs 等 AI 光通信个股同步回调约 7%。",
            )
        return out

    def fake_gtx(text, timeout=6.0):
        gtx_calls.append(text)
        return "不该触发机翻"

    monkeypatch.setattr(eng, "_deepseek_translate_news_batch", fake_ds)
    monkeypatch.setattr(eng, "_gtx_translate_zh", fake_gtx)

    raw_items = [
        {
            "title": "Coherent Sinks 7%, Astera Labs Down 7% as OpenAI Revenue Shortfall Report Hits AI Optics",
            "summary": "Coherent fell 7% and Astera Labs fell too after a report that OpenAI annualized revenue stalled.",
            "publisher": "TIKR",
            "published_at": "12-05 00:38",
            "link": "https://example.com/cohr-1",
            "tag": "市场快讯",
        },
        {
            "title": "东方财富：光模块龙头季度出货量维持高景气",
            "summary": "受益于 800G/1.6T 算力光模块需求旺盛，产业链龙头订单能见度延伸至明年。",
            "publisher": "东方财富快讯",
            "published_at": "12-05 01:10",
            "link": "https://example.com/cohr-2",
            "tag": "市场快讯",
        },
    ]

    # Step 1: cache_only=True (before clicking '快讯与财报') burns ZERO DeepSeek & ZERO GTX calls
    deferred = _localize_news_items_zh([dict(x) for x in raw_items], sym="COHR", name="Coherent", cache_only=True)
    assert ds_calls == []
    assert gtx_calls == []
    assert deferred[0]["lang_mode"] == "raw_deferred"
    assert deferred[0]["needs_translation"] is True
    assert deferred[0]["translated"] is False
    assert "Coherent Sinks 7%" in deferred[0]["title"]
    assert deferred[1]["lang_mode"] == "zh_native"
    assert deferred[1]["needs_translation"] is False

    # Step 2: User clicks '快讯与财报' -> POST /api/news/translate -> 1 batched DeepSeek-Flash call
    res1 = eng.translate_stock_news("COHR", market="US", name="Coherent", items=deferred)
    assert res1["ok"] is True
    assert ds_calls == [1]
    assert gtx_calls == []
    assert res1["pending_translate_count"] == 0
    assert res1["translated_count"] == 1
    assert res1["items"][0]["lang_mode"] == "zh_deepseek"
    assert res1["items"][0]["translated"] is True
    assert res1["items"][0]["needs_translation"] is False
    assert "Coherent 跌 7%" in res1["items"][0]["title"]
    assert "Coherent Sinks 7%" in res1["items"][0]["original_title"]
    assert "OpenAI annualized revenue" in res1["items"][0]["original_summary"]

    # Step 3: Re-opening same stock or another stock sharing the same article -> disk cache hit, 0 LLM calls
    reopened = _localize_news_items_zh([dict(x) for x in raw_items], sym="ALAB", name="Astera Labs", cache_only=True)
    assert ds_calls == [1]
    assert reopened[0]["translated"] is True
    assert reopened[0]["needs_translation"] is False
    assert "Coherent 跌 7%" in reopened[0]["title"]

    # Step 4: HTTP endpoint POST /api/news/translate works end-to-end
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/news/translate",
            data=json.dumps({"symbol": "COHR", "market": "US", "name": "Coherent", "items": deferred}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            body = json.loads(r.read().decode("utf-8"))
            assert r.status == 200
            assert body["ok"] is True
            assert body["pending_translate_count"] == 0
            assert "Coherent 跌 7%" in body["items"][0]["title"]
            assert ds_calls == [1], "Second translate call must hit persistent cache with 0 extra LLM quota"
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_server_endpoints_respond_cleanly() -> None:
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/") as r:
            html = r.read().decode("utf-8")
            assert r.status == 200
            assert "筛选台" in html
            assert "硬科技专榜" in html
            assert "ETF 专榜" in html

        with urllib.request.urlopen(base + "/api/picks/status?market=US") as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["ok"] is True
            assert "running" in st and "progress" in st

        with urllib.request.urlopen(base + "/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["mode"] == "PAPER_RESEARCH_ONLY"

        with urllib.request.urlopen(base + "/api/watchlist") as r:
            wl = json.loads(r.read().decode("utf-8"))
            syms = {x["symbol"] for x in wl["items"]}
            assert {"CRWD", "COHR", "BE", "SOXL", "GDXU"}.issubset(syms)

        with urllib.request.urlopen(base + "/api/search?q=COHR") as r:
            sr = json.loads(r.read().decode("utf-8"))
            assert any(x["symbol"] == "COHR" for x in sr["results"])

        with urllib.request.urlopen(base + "/api/picks?market=US") as r:
            pk = json.loads(r.read().decode("utf-8"))
            assert pk["ok"] is True
            assert "next_runs" in pk and "schedule" in pk and "progress" in pk
    finally:
        srv.shutdown()
        srv.server_close()


def test_async_picks_run_returns_202_without_blocking(monkeypatch) -> None:
    import time
    import backend.picks_engine as pe

    called: list[str] = []

    def fake_run(market: str, top_n=None, live=True, trigger="manual"):
        called.append(market)
        pe._set_progress(market, "done", 10, 10, running=False)
        with pe._PICKS_LOCK:
            pe._RUN_IN_PROGRESS[market] = False
        return {"ok": True, "market": market}

    monkeypatch.setattr(pe, "run_daily_picks", fake_run)
    with pe._PICKS_LOCK:
        pe._RUN_IN_PROGRESS["US"] = False

    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        req = urllib.request.Request(
            base + "/api/picks/run",
            data=json.dumps({"market": "US", "async": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 202
            body = json.loads(r.read().decode("utf-8"))
            assert body["ok"] is True and body["accepted"] is True
        for _ in range(30):
            if called:
                break
            time.sleep(0.05)
        assert called == ["US"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_deepseek_primary_cache_and_fallback(monkeypatch) -> None:
    import backend.engine as eng

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-ds-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("SCOUT_LLM_PROVIDER", "auto")
    monkeypatch.setenv("DEEPSEEK_REASON_MODEL", "deepseek-v4-pro")
    monkeypatch.setattr(eng, "_AI_REASON_CACHE", {})

    calls: list[str] = []

    def fake_ds(api_key: str, model: str, prompt: str, timeout_sec: float) -> str:
        calls.append(model)
        if model == "deepseek-v4-pro":
            raise RuntimeError("simulated pro timeout")
        return "【一句话定调】模拟 DeepSeek 降级响应正常。"

    monkeypatch.setattr(eng, "_call_deepseek_reason", fake_ds)

    sample_payload = {
        "diagnosis": {
            "symbol": "CRWD",
            "name": "CrowdStrike",
            "market": "US",
            "as_of_date": "2026-12-01",
            "regime": {"regime": "RISK_ON"},
            "action": "BUY_NOW",
            "fusion_score": 82,
            "triggered_labels": ["VCP缩量突破"],
            "trade_plan": {"price": 380.0, "stop_loss": 355.0},
            "indicators": {"ret_1d_pct": 1.2},
            "veto": {"ice_veto": False},
            "smc": {"structure": "BULL_HH_HL"},
            "avwaps": {},
            "volume_profile": {},
            "fundamentals": {"grade": "A", "score": 85},
        },
        "capital_flow": {"cmf20": 0.12},
        "news": {"items": []},
    }

    r1 = eng.run_ai_deep_reasoning(sample_payload)
    assert r1["ok"] is True
    assert r1["provider"] == "deepseek"
    assert r1["model"] == "deepseek-flash"
    assert r1["cached"] is False
    assert calls == ["deepseek-v4-pro", "deepseek-flash"]

    # Second call hits 15m TTL cache without firing another network request
    r2 = eng.run_ai_deep_reasoning(sample_payload)
    assert r2["ok"] is True
    assert r2["cached"] is True
    assert calls == ["deepseek-v4-pro", "deepseek-flash"]


def test_origin_secret_and_passcode_cookie_auth(monkeypatch) -> None:
    import urllib.error
    import backend.server as srv_mod

    monkeypatch.setenv("SCOUT_ORIGIN_SECRET", "top-origin-secret")
    monkeypatch.setenv("SCOUT_PASSCODE", "desk-pass-123")
    srv_mod._LOGIN_FAILS.clear()

    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 1) Direct loopback health works without origin secret
        with urllib.request.urlopen(base + "/api/health") as r:
            h = json.loads(r.read().decode("utf-8"))
            assert h["ok"] is True and h["auth_required"] is True and h["origin_protected"] is True

        # 2) Proxied request without matching origin secret -> 403
        req_bad_origin = urllib.request.Request(
            base + "/api/auth/status",
            headers={"X-Forwarded-For": "203.0.113.5"},
        )
        try:
            urllib.request.urlopen(req_bad_origin)
            raise AssertionError("Expected 403 for missing origin secret")
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # 3) Protected endpoint without passcode -> 401
        req_unauth = urllib.request.Request(
            base + "/api/watchlist",
            headers={"X-Forwarded-For": "203.0.113.5", "X-Scout-Origin-Secret": "top-origin-secret"},
        )
        try:
            urllib.request.urlopen(req_unauth)
            raise AssertionError("Expected 401 before login")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        # 4) Login with correct passcode issues HttpOnly session cookie
        req_login = urllib.request.Request(
            base + "/api/auth/login",
            data=json.dumps({"passcode": "desk-pass-123"}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Forwarded-For": "203.0.113.5",
                "X-Forwarded-Proto": "https",
                "X-Scout-Origin-Secret": "top-origin-secret",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_login) as r:
            set_cookie = r.headers.get("Set-Cookie", "")
            assert "scout_session=" in set_cookie
            assert "HttpOnly" in set_cookie
            assert "Secure" in set_cookie
            cookie_pair = set_cookie.split(";", 1)[0]

        # 5) Authenticated request with session cookie succeeds
        req_ok = urllib.request.Request(
            base + "/api/watchlist",
            headers={
                "X-Forwarded-For": "203.0.113.5",
                "X-Scout-Origin-Secret": "top-origin-secret",
                "Cookie": cookie_pair,
            },
        )
        with urllib.request.urlopen(req_ok) as r:
            wl = json.loads(r.read().decode("utf-8"))
            assert isinstance(wl.get("items"), list)
    finally:
        srv.shutdown()
        srv.server_close()


def test_extended_session_classification_and_guard_rules() -> None:
    # Wednesday 01:25 ET -> OVERNIGHT (24/5 Blue Ocean / Bruce)
    assert classify_us_session(datetime(2026, 12, 2, 1, 25, tzinfo=TZ_ET))["session"] == "OVERNIGHT"
    # Wednesday 07:30 ET -> PRE_MARKET
    assert classify_us_session(datetime(2026, 12, 2, 7, 30, tzinfo=TZ_ET))["session"] == "PRE_MARKET"
    # Wednesday 11:00 ET -> REGULAR
    assert classify_us_session(datetime(2026, 12, 2, 11, 0, tzinfo=TZ_ET))["session"] == "REGULAR"
    # Wednesday 17:45 ET -> AFTER_HOURS
    assert classify_us_session(datetime(2026, 12, 2, 17, 45, tzinfo=TZ_ET))["session"] == "AFTER_HOURS"
    # Saturday 12:00 ET -> CLOSED_WEEKEND
    assert classify_us_session(datetime(2026, 12, 5, 12, 0, tzinfo=TZ_ET))["session"] == "CLOSED_WEEKEND"

    plan = {
        "price": 100.0,
        "stop_loss": 94.0,
        "ideal_buy_low": 96.0,
        "ideal_buy_high": 99.0,
        "breakout_trigger": 102.0,
        "chase_limit": 105.0,
    }
    # Overnight plunge below hard stop must override BUY_NOW -> NO_BUY
    g_stop = evaluate_extended_guard(
        {"available": True, "price": 92.5, "chg_pct": -7.5, "spread_bps": 45.0, "session_label": "美股夜盘(24h)"},
        plan,
        "BUY_NOW",
    )
    assert g_stop["code"] == "EXT_GAP_BELOW_STOP"
    assert g_stop["action_override"] == "NO_BUY"
    assert len(g_stop["warnings"]) >= 2  # stop breach + wide spread warning

    # Pre-market gap past chase limit must override BUY_NOW -> WAIT_PULLBACK
    g_chase = evaluate_extended_guard(
        {"available": True, "price": 107.0, "chg_pct": 7.0, "spread_bps": 12.0, "session_label": "美股盘前"},
        plan,
        "BUY_NOW",
    )
    assert g_chase["code"] == "EXT_GAP_CHASE_GUARD"
    assert g_chase["action_override"] == "WAIT_PULLBACK"
    assert "已高于追高红线" in g_chase["summary"]

    # Large +8% gap still below chase_limit ($258.40 <= $258.50) must guard without falsely claiming > chase_limit
    crwd_plan = {
        "price": 239.25,
        "stop_loss": 220.22,
        "ideal_buy_low": 235.07,
        "ideal_buy_high": 239.25,
        "breakout_trigger": 257.24,
        "chase_limit": 258.50,
    }
    g_near_chase = evaluate_extended_guard(
        {"available": True, "price": 258.40, "chg_pct": 8.0, "spread_bps": 31.4, "session_label": "美股盘前"},
        crwd_plan,
        "BUY_NOW",
    )
    assert g_near_chase["code"] == "EXT_GAP_CHASE_GUARD"
    assert g_near_chase["action_override"] == "WAIT_PULLBACK"
    assert "已高于追高红线" not in g_near_chase["summary"]
    assert "超追高线" not in g_near_chase["warnings"][0]
    assert "逼近追高红线 $258.50" in g_near_chase["summary"]

    # Mild pullback cleanly into ideal buy zone -> EXT_IN_BUY_ZONE without downgrade
    g_zone = evaluate_extended_guard(
        {"available": True, "price": 97.5, "chg_pct": -2.5, "spread_bps": 10.0, "session_label": "美股夜盘(24h)"},
        plan,
        "BUY_NOW",
    )
    assert g_zone["code"] == "EXT_IN_BUY_ZONE"
    assert g_zone["action_override"] is None


def test_dynamic_sizing_regime_atr_leverage_and_sell_the_news() -> None:
    # Base US sizing: $500k * 0.5% = $2500 / $10 = 250 shares
    # DEFENSIVE regime (0.4x) + ATR ratio 2.0 -> 0.5% * 0.4 / 2.0 = 0.1% ($500 budget -> 50 shares)
    s_adj = _compute_sizing_reference("US", price=200.0, stop_loss=190.0, atr_ratio=2.0, regime_mult=0.4, leveraged=True)
    assert s_adj["suggested_shares"] == 50
    assert s_adj["effective_risk_pct"] == 0.1

    # Sell-the-News detection: positive earnings headline + heavy-volume drop
    ns = _analyze_news_catalysts(
        {
            "items": [
                {"tag": "财报业绩", "title": "公司三季度营收大增35%超市场预期"},
                {"tag": "财报业绩", "title": "公司三季度营收大增35%超预期获多家机构点赞"},
            ]
        },
        ret_1d_pct=-3.8,
        vol_ratio20=1.85,
        clv=-0.6,
    )
    assert ns["sell_the_news_alert"] is True
    assert ns["positive_catalysts"] >= 1


def test_expanded_etf_and_growth_pools_loaded_cleanly() -> None:
    import sys
    bundled_q = APP_ROOT / "quant-research-desk"
    quant_root = bundled_q if (bundled_q / "advisor").is_dir() else (APP_ROOT.parent / "quant-research-desk")
    if str(quant_root) not in sys.path:
        sys.path.insert(0, str(quant_root))
    from advisor.data_loader import get_cn_universe_meta, get_us_universe_meta

    has_raw_csv = (quant_root / "data" / "raw" / "us" / "1d").is_dir()
    us_all = get_us_universe_meta(include_watchlist=True, require_csv=has_raw_csv)
    cn_all = get_cn_universe_meta(include_delisted=False, include_watchlist=True, require_csv=has_raw_csv)
    us_etfs = {k for k, v in us_all.items() if v.get("asset_class") == "etf"}
    cn_etfs = {k for k, v in cn_all.items() if v.get("asset_class") == "etf"}

    assert len(us_all) >= 650
    assert len(us_etfs) >= 90
    assert {"XLC", "VOO", "BOTZ", "NLR", "SGOV", "TQQQ", "CLS", "NET", "RDDT"}.issubset(us_all.keys())
    assert us_all["TQQQ"].get("leveraged") is True
    assert "IONQ" not in us_all

    assert len(cn_all) >= 1000
    assert len(cn_etfs) >= 75
    assert {"159338.SZ", "513100.SH", "513180.SH", "511090.SH", "561980.SH", "159992.SZ"}.issubset(cn_all.keys())


def test_cio_v3_alignment_conflict_insiders_and_clean_cn_labels() -> None:
    from backend.engine import build_cio_reasoning, format_fund_grade_cn, summarize_insider_trades

    # Insider summary ignores grants & flags open-market cluster sells / buys
    ins_sell = summarize_insider_trades(
        [
            {"text": "Stock Award (Grant)", "value": 5_000_000},
            {"text": "Sale at price 50.0", "value": 400_000},
            {"text": "Sale at price 51.0", "value": 300_000},
            {"text": "Sale at price 52.0", "value": 200_000},
        ]
    )
    assert ins_sell["signal"] == "HEAVY_SELL"
    assert ins_sell["sells"] == 3

    ins_buy = summarize_insider_trades([{"text": "Purchase at price 48.0", "value": 250_000}])
    assert ins_buy["signal"] == "NET_BUY"

    assert format_fund_grade_cn({"grade": "DATA_PENDING"}) == "财报待补"
    assert format_fund_grade_cn({"grade": "LEV_ETF"}) == "杠杆ETF"

    mock_diag = {
        "symbol": "AEHR",
        "name": "Aehr Test Systems",
        "market": "US",
        "asset_class": "equity",
        "action": "NO_BUY",
        "fusion_score": 48.0,
        "conviction": "LOW",
        "conviction_cn": "观察/偏弱",
        "regime_sizing_mult": 0.7,
        "stage": {"code": "STAGE_1_BASE", "label_cn": "一阶段·筑底修复", "short_cn": "一阶段筑底", "tone": "neutral", "note": "筑底修复"},
        "event_risk": {"imminent_earnings": False, "next_earnings_date": "2026-12-20", "days_to_earnings": 18},
        "score_breakdown": {"trend": 50.1, "volume_flow": 46.9, "quality": 50.0, "sector_rs": 46.5, "risk_reward": 61.1},
        "calibrated_edge": None,
        "bottom_vol_ignition": False,
        "triggered_playbooks": [],
        "triggered_labels": [],
        "trade_plan": {
            "price": 54.02, "atr14": 3.5, "atr_pct": 6.48, "support_1": 49.0, "support_1_label": "BBI",
            "support_2": 45.0, "resist_1": 58.0, "resist_1_label": "POC", "resist_2": 65.0,
            "ideal_buy_low": 48.5, "ideal_buy_high": 50.4, "breakout_trigger": 56.0, "chase_limit": 55.0,
            "stop_loss": 46.0, "stop_pct_from_now": 14.8, "target_1": 62.0, "target_2": 72.0,
            "rr_now": 1.6, "rr_ideal": 2.4, "dist_above_ideal_pct": 6.7,
        },
        "indicators": {
            "ret_1d_pct": 16.55, "ret_5d_pct": 11.4, "ret_20d_pct": 5.0, "vol_ratio20": 1.8,
            "ud_vol_ratio50": 1.05, "atr_ratio": 1.1, "clv": 0.65, "resid_ir60": -0.4,
            "rs_excess60_pct": -15.0, "rs_new_high_60": False, "down_mkt_resilience_pct": -0.5,
            "dist_high252_pct": -38.0, "zscore35": 0.4, "cmf20": -0.02,
        },
        "veto": {"ice_veto": False, "overheat_brake": False, "ice_reasons": [], "overheat_reasons": []},
        "fundamentals": {"grade": "DATA_PENDING", "grade_cn": "财报待补", "source": "PENDING", "score": 50.0, "notes": ["财报数据暂缺(DATA_PENDING)，按中性计分"]},
        "smc": {"structure": "RANGE_CONSOLIDATION"},
        "volume_profile": {"poc": 58.0, "overhead_supply_pct": 0.82},
        "avwaps": {"avwap_low60": 46.0, "avwap_event": None},
        "rrg": {"quadrant": "NEUTRAL"},
        "regime": {"regime": "SELECTIVE", "score": 55.0},
        "all_warnings": ["上方近90日套牢筹码偏重(约82%成交在现价上方)"],
        "path_a": "A",
        "path_b": "B",
    }
    r = build_cio_reasoning(
        mock_diag,
        profile={"trailing_pe": 30.0, "forward_pe": 20.0, "insider_trades": []},
        news={"items": []},
        extra={"pos60_pct": 42.0, "dist_days_10": 1},
        sizing={"note": "测算正常"},
    )
    assert r["mode"] == "DETERMINISTIC_CIO_V3"
    assert r["cio_schema"] == 2
    assert len(r["alignment"]) == 6
    assert "82%" in r["key_conflict"]
    core_txt = next(b["text"] for b in r["glance_bullets"] if b["tag"] == "核心驱动")
    assert "DATA_PENDING" not in core_txt
    assert "财报待补" in core_txt
    assert "DATA_PENDING" not in r["edge"]
    assert "盈利显著提速" in r["edge"]

    # Zero raw SMC/Regime/RRG enum leakage across all 8 SMC states & 3 Regimes
    all_smc_codes = [
        "BULL_HH_HL",
        "BEAR_LH_LL",
        "BULL_BOS",
        "BEAR_BOS",
        "BULL_CHOCH",
        "BEAR_CHOCH",
        "RANGE_CONSOLIDATION",
        "INSUFFICIENT_DATA",
    ]
    all_regimes = ["RISK_ON", "SELECTIVE", "DEFENSIVE"]
    html_src = (APP_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    for idx, smc_code in enumerate(all_smc_codes):
        assert f"{smc_code}:" in html_src, f"SMC_CN missing {smc_code} in frontend/index.html"
        reg_code = all_regimes[idx % len(all_regimes)]
        d_copy = json.loads(json.dumps(mock_diag))
        d_copy["conviction_score"] = 68
        d_copy["smc"] = {"structure": smc_code, "liquidity_sweep_bull": False}
        d_copy["regime"] = {"regime": reg_code, "score": 68.0}
        ext_q = {"available": True, "price": 54.9, "chg_pct": 8.0, "session_label": "美股盘前"}
        ext_g = {"active": True, "code": "EXT_GAP_CHASE_GUARD", "summary": "大幅跳空防追高"}
        r_chk = build_cio_reasoning(
            d_copy,
            profile={"trailing_pe": 30.0, "forward_pe": 20.0, "insider_trades": []},
            news={"items": []},
            extra={"pos60_pct": 42.0, "dist_days_10": 1},
            sizing={"note": "测算正常"},
            ext_quote=ext_q,
            ext_guard=ext_g,
        )
        combined = " ".join(
            [r_chk["headline"], r_chk["short_call"], r_chk["edge"], r_chk["priced_in"], r_chk["execution"]]
        )
        assert smc_code not in combined, f"Raw SMC code leaked: {smc_code}"
        assert reg_code not in combined, f"Raw Regime code leaked: {reg_code}"
        assert "RRG [" not in combined, "Raw RRG bracket leaked"
        assert "68 分" in r_chk["headline"]
        assert "超追高线" not in r_chk["short_call"]


def test_trading_desk_conviction_valuation_sleepy_filter_and_portfolio_allocation() -> None:
    from datetime import date
    import pandas as pd
    from backend.conviction_engine import (
        allocate_portfolio_positions,
        build_setup_valuation,
        classify_setup_category,
        compute_five_pillar_conviction,
        compute_net_reward_risk,
        parse_yahoo_forward_pe_html,
    )

    sample_html = """
    <table>
      <thead><tr><th>Metric</th><th>Current</th><th>09/30/2026</th><th>06/30/2026</th><th>03/31/2026</th></tr></thead>
      <tbody><tr><td>Forward P/E</td><td>17.20</td><td>32.00</td><td>34.50</td><td>35.00</td></tr></tbody>
    </table>
    """
    parsed = parse_yahoo_forward_pe_html(sample_html, today_utc=date(2026, 12, 3))
    assert parsed is not None
    assert parsed["forward_pe"] == 17.20
    assert parsed["reference_forward_pe"] == 34.50
    assert parsed["forward_pe_discount_pct"] == 50.1

    # 1) Sleepy low-beta non-growth utility/water stock must NOT be classified as offensive 'leader'
    sleepy_item = {
        "symbol": "VLTO",
        "name": "Veralto",
        "asset_class": "equity",
        "cluster": "US_IND",
        "action": "BUY_NOW",
        "stage": {"code": "STAGE_2_UPTREND"},
        "smc": {"structure": "BULL_HH_HL"},
        "rrg": {"quadrant": "NEUTRAL"},
        "triggered_playbooks": ["P1_VCP_BREAKOUT"],
        "fundamentals": {"grade": "A", "score": 88.0, "recent_pead": False, "metrics": {"roe_pct": 28.0, "rev_yoy_pct": 4.2}},
        "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": False},
        "indicators": {"above_bbi": True, "bbi_slope_up": True, "beta60": 0.62, "ret_20d_pct": 2.1, "resid_ir60": 0.9},
        "trade_plan": {"price": 100.0, "stop_loss": 96.0, "target_2": 110.0},
    }
    sleepy_val = build_setup_valuation("US", sleepy_item, us_val={"forward_pe": 27.5})
    sleepy_cat, _ = classify_setup_category(sleepy_item, sleepy_val)
    assert sleepy_cat == "hedge"

    # 2) Quality AI chip leader with 24% 52W pullback + 50% Forward PE discount -> 'dip' + Tier A
    dip_item = {
        "symbol": "AVGO",
        "name": "Broadcom",
        "asset_class": "equity",
        "cluster": "US_SEMI",
        "action": "BUY_NOW",
        "stage": {"code": "STAGE_2_UPTREND"},
        "smc": {"structure": "BULL_HH_HL"},
        "rrg": {"quadrant": "LEADING"},
        "triggered_playbooks": ["P2_RESIDUAL_PULLBACK"],
        "fundamentals": {"grade": "A", "score": 92.0, "recent_pead": True, "metrics": {"roe_pct": 36.0, "rev_yoy_pct": 34.0}},
        "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": False},
        "volume_profile": {"overhead_supply_pct": 0.18},
        "avwaps": {"avwap_low60": 310.0},
        "indicators": {
            "above_bbi": True, "bbi_slope_up": True, "macd_dif": 2.1, "macd_dea": 1.2, "macd_hist": 1.8,
            "resid_ir60": 1.45, "clenow_r2": 0.68, "clenow_slope": 0.35, "vol_ratio20": 1.22,
            "ud_vol_ratio50": 1.30, "vcp_squeeze": True, "pocket_pivot": True, "dist_high252_pct": -24.0,
        },
        "trade_plan": {"price": 336.0, "stop_loss": 316.0, "target_2": 382.0},
    }
    dip_val = build_setup_valuation("US", dip_item, us_val=parsed)
    dip_cat, _ = classify_setup_category(dip_item, dip_val)
    assert dip_cat == "dip"
    net_rr, _ = compute_net_reward_risk("US", 336.0, 316.0, 382.0)
    assert net_rr is not None and net_rr >= 2.0
    c_score, c_tier, _, pillars = compute_five_pillar_conviction(
        "US", dip_item, category=dip_cat, valuation=dip_val, net_rr=net_rr, macro_budget_pct=90, mainline_score=78
    )
    assert c_tier == "A" and c_score >= 78
    assert pillars["valuation_quality"] >= 18

    # 3) Hard veto / post-market crash (-9%) forces Tier D and 0% avoidance
    crash_cat, _ = classify_setup_category(
        dip_item, dip_val, ext_quote={"available": True, "price": 305.0, "chg_pct": -9.2, "session_label": "美股盘后"}
    )
    assert crash_cat == "avoid"
    d_score, d_tier, _, _ = compute_five_pillar_conviction(
        "US", dip_item, category=crash_cat, valuation=dip_val, net_rr=net_rr, macro_budget_pct=90, mainline_score=78
    )
    assert d_tier == "D" and d_score <= 39

    # 4) Top-down portfolio allocation sums strictly to effective budget & downweights correlated duplicate
    dates = [f"2026-11-{d:02d}" for d in range(1, 26)]
    base_closes = [100.0 + i * 1.2 + ((-1) ** i) * 0.8 for i in range(25)]
    frames = {
        "AAA": pd.DataFrame({"date_str": dates, "close": base_closes}),
        "BBB": pd.DataFrame({"date_str": dates, "close": [c * 1.5 for c in base_closes]}),  # corr = 1.0 with AAA!
        "CCC": pd.DataFrame({"date_str": dates, "close": [100.0 + ((-1) ** (i // 2)) * 1.5 + i * 0.4 for i in range(25)]}),
        "DDD": pd.DataFrame({"date_str": dates, "close": [80.0 + i * 0.5 for i in range(25)]}),
    }
    mock_setups = [
        {"symbol": "AAA", "category": "leader", "conviction_tier": "A", "conviction_score": 85, "valuation_score": 84, "net_reward_risk": 2.2, "trade_plan": {"price": 120.0, "stop_loss": 112.0, "target_2": 138.0}, "indicators": {}},
        {"symbol": "BBB", "category": "leader", "conviction_tier": "A", "conviction_score": 82, "valuation_score": 82, "net_reward_risk": 2.0, "trade_plan": {"price": 180.0, "stop_loss": 170.0, "target_2": 201.0}, "indicators": {}},
        {"symbol": "CCC", "category": "dip", "conviction_tier": "A", "conviction_score": 80, "valuation_score": 88, "net_reward_risk": 2.4, "trade_plan": {"price": 90.0, "stop_loss": 84.0, "target_2": 105.0}, "indicators": {}},
        {"symbol": "DDD", "category": "hedge", "conviction_tier": "B", "conviction_score": 70, "valuation_score": 78, "net_reward_risk": 1.6, "trade_plan": {"price": 85.0, "stop_loss": 81.0, "target_2": 92.0}, "indicators": {}},
        {"symbol": "BAD", "category": "avoid", "conviction_tier": "D", "conviction_score": 32, "valuation_score": 30, "net_reward_risk": 0.4, "trade_plan": {"price": 50.0, "stop_loss": 45.0, "target_2": 52.0}, "indicators": {}, "veto_ice": True},
    ]
    allocated, p_meta = allocate_portfolio_positions(
        mock_setups,
        market="CN",
        macro_budget_pct=65,
        target_portfolio_pct=52,
        cfg={"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5},
        frames=frames,
    )
    pos_sum = sum(int(x["target_position_pct"]) for x in allocated)
    assert pos_sum == p_meta["target_allocated_pct"] == 52
    assert p_meta["target_active_positions"] == 4
    # H03: CN ¥50k account with 0.5% risk budget has 0 executable shares on ¥85-¥180 stocks -> executable_pct = allocated_pct = 0.0
    assert p_meta["executable_pct"] == p_meta["allocated_pct"] == 0.0
    assert p_meta["executable_positions"] == 0
    assert p_meta["unexecutable_positions"] == 4
    assert allocated[1].get("corr_warning") and allocated[1]["target_position_pct"] < allocated[0]["target_position_pct"]
    assert allocated[-1]["position_pct"] == 0.0 and "0%" in allocated[-1]["position_label"]
    # Target position weight remains recorded separately while executable share count & pct stay honest (0)
    assert allocated[1]["sizing"]["shares"] == 0
    assert allocated[1]["target_position_pct"] >= 3.0
    assert allocated[1]["executable_position_pct"] == 0.0


def test_session_rotation_19themes_sliding_alignment_stub_guards_and_cn_rotation() -> None:
    from datetime import timezone
    from backend.session_rotation import (
        US_ROTATION_THEMES,
        compare_session_prints,
        compute_cn_theme_rotation,
        parse_cnbc_print,
        select_aligned_members,
        select_fallback_symbols,
    )

    assert len(US_ROTATION_THEMES) == 19
    assert "量子计算与加密安全" in US_ROTATION_THEMES
    assert "网络安全与零信任" in US_ROTATION_THEMES
    assert "存储与数据中心硬件" in US_ROTATION_THEMES

    now_utc = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)  # 07:00 ET (PRE_MARKET)

    # 1) CNBC UNCH parses cleanly to 0.0%; stub tick (>3.5x reg close) & >250% move are rejected
    unch_p = parse_cnbc_print(
        {
            "symbol": "SPY",
            "last": "600.00",
            "ExtendedMktQuote": {"type": "PRE_MKT", "last": "600.00", "change_pct": "UNCH", "last_time": "2026-12-03T06:59:00-05:00"},
        },
        now_utc,
        "PRE_MARKET",
    )
    assert unch_p is not None and unch_p["change"] == 0.0

    stub_p = parse_cnbc_print(
        {
            "symbol": "IONQ",
            "last": "30.00",
            "ExtendedMktQuote": {"type": "PRE_MKT", "last": "150.00", "change_pct": "400.0%", "last_time": "2026-12-03T06:58:00-05:00"},
        },
        now_utc,
        "PRE_MARKET",
    )
    assert stub_p is None

    # 2) Sliding 10-minute SPY alignment rescues theme when 1 slow stock lags, rejects single-stock noise
    spy_p = {"sym": "SPY", "change": 0.2, "price": 600.0, "trade_utc": "2026-12-03T11:58:00Z"}
    prints = {
        "SPY": spy_p,
        # Cyber: CRWD & PANW aligned within 4 min of SPY; S stale 18 min earlier -> rescues 2/6 subset!
        "CRWD": {"sym": "CRWD", "name": "CrowdStrike", "change": 3.4, "price": 395.0, "trade_utc": "2026-12-03T11:56:00Z"},
        "PANW": {"sym": "PANW", "name": "派拓网络", "change": 2.6, "price": 210.0, "trade_utc": "2026-12-03T11:59:00Z"},
        "S": {"sym": "S", "name": "SentinelOne", "change": -1.0, "price": 22.0, "trade_utc": "2026-12-03T11:40:00Z"},
        # Quantum: 2 aligned strong prints -> high_vol_theme=True & leader tier
        "IONQ": {"sym": "IONQ", "name": "IonQ量子", "change": 5.2, "price": 34.0, "trade_utc": "2026-12-03T11:57:00Z"},
        "RGTI": {"sym": "RGTI", "name": "Rigetti量子", "change": 4.4, "price": 12.0, "trade_utc": "2026-12-03T11:58:00Z"},
        # Storage: only 1 print -> MUST NOT form a theme, and MUST be prioritized by select_fallback_symbols
        "MU": {"sym": "MU", "name": "美光科技", "change": 4.0, "price": 110.0, "trade_utc": "2026-12-03T11:58:00Z"},
    }
    aligned_cyber = select_aligned_members(spy_p, [prints["CRWD"], prints["PANW"], prints["S"]], min_required=2)
    assert {p["sym"] for p in aligned_cyber} == {"CRWD", "PANW"}

    rot = compare_session_prints(prints, now_utc, "PRE_MARKET")
    assert rot["active"] is True
    assert rot["pulse_visible"] is True
    t_names = [t["name"] for t in rot["themes"]]
    assert "网络安全与零信任" in t_names
    assert "量子计算与加密安全" in t_names
    assert "存储与数据中心硬件" not in t_names  # single stock rejected!

    fb_syms = select_fallback_symbols(prints, rot)
    assert "WDC" in fb_syms and "STX" in fb_syms

    # 3) CN 14-theme daily rotation with noise gating
    cn_eval = [
        {"symbol": "300308.SZ", "name": "中际旭创", "indicators": {"ret_1d_pct": 4.6}, "trade_plan": {"price": 135.0}},
        {"symbol": "300502.SZ", "name": "新易盛", "indicators": {"ret_1d_pct": 3.8}, "trade_plan": {"price": 120.0}},
        {"symbol": "600036.SH", "name": "招商银行", "indicators": {"ret_1d_pct": -0.3}, "trade_plan": {"price": 38.0}},
        {"symbol": "601398.SH", "name": "工商银行", "indicators": {"ret_1d_pct": -0.1}, "trade_plan": {"price": 6.5}},
    ]
    cn_rot = compute_cn_theme_rotation(cn_eval, bench_ret_1d=0.4, bench_price=4.1)
    assert cn_rot["active"] is True
    assert cn_rot["pulse_visible"] is True
    assert cn_rot["pulse_leaders"][0]["name"] == "光模块与算力通信"


def test_speculative_quantum_84pt_and_6pct_caps_thematic_search_and_rotation_api() -> None:
    from backend.conviction_engine import (
        allocate_portfolio_positions,
        build_buyer_catalyst_and_plan,
        build_setup_valuation,
        compute_five_pillar_conviction,
        compute_single_stock_position_guide,
        resolve_symbol_mainline,
    )
    from backend.engine import _lookup_known_meta

    # 1) Pure quantum speculative stock capped at <=84 score and <=6% satellite weight
    q_item = {
        "symbol": "IONQ",
        "name": "IonQ量子",
        "asset_class": "equity",
        "cluster": "US_CYBER",
        "action": "BUY_NOW",
        "stage": {"code": "STAGE_2_UPTREND"},
        "smc": {"structure": "BULL_HH_HL"},
        "rrg": {"quadrant": "LEADING"},
        "triggered_playbooks": ["P1_VCP_BREAKOUT"],
        "fundamentals": {"grade": "B", "score": 76.0, "metrics": {"roe_pct": 12.0, "rev_yoy_pct": 40.0}},
        "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": False},
        "volume_profile": {"overhead_supply_pct": 0.12},
        "avwaps": {"avwap_low60": 28.0},
        "indicators": {
            "above_bbi": True, "bbi_slope_up": True, "macd_dif": 1.5, "macd_dea": 0.8, "macd_hist": 1.4,
            "resid_ir60": 1.8, "clenow_r2": 0.72, "clenow_slope": 0.5, "vol_ratio20": 1.6,
            "ud_vol_ratio50": 1.4, "vcp_squeeze": True, "pocket_pivot": True, "dist_high252_pct": -8.0,
        },
        "trade_plan": {
            "price": 34.0, "stop_loss": 31.0, "target_2": 44.0,
            "ideal_buy_low": 32.5, "ideal_buy_high": 34.2, "breakout_trigger": 35.0,
            "chase_limit": 36.5, "support_1": 32.0, "support_1_label": "BBI", "resist_1": 38.0, "rr_now": 3.3,
        },
    }
    q_val = build_setup_valuation("US", q_item, us_val={"forward_pe": 20.0, "forward_pe_discount_pct": 25.0})
    q_score, q_tier, _, _ = compute_five_pillar_conviction(
        "US",
        q_item,
        category="leader",
        valuation=q_val,
        net_rr=3.1,
        macro_budget_pct=95,
        mainline_score=85,
        theme_ctx={"active": True, "signal_tier": "leader", "theme_name": "量子计算与加密安全", "theme_change": 5.2, "theme_excess": 4.8},
    )
    assert q_score <= 84

    pos_pct, pos_lbl, pos_tone = compute_single_stock_position_guide(
        "US",
        q_item,
        category="leader",
        conviction_tier=q_tier,
        conviction_score=q_score,
        valuation_score=80,
        net_rr=3.1,
        macro_budget_pct=95,
    )
    assert pos_pct <= 6.0 and "卫星博弈" in pos_lbl and pos_tone == "ochre"

    cat_note, _, _ = build_buyer_catalyst_and_plan(
        "US", q_item, category="leader", tier=q_tier, mainline_info={"title": "云计算网安与企业软件链"},
        valuation=q_val, valuation_tag="高波事件题材", net_rr=3.1,
    )
    assert "冲高回落" in cat_note

    # Negative Forward PE (-20.3x) on pre-profit ticker must NEVER be classified as deeply undervalued!
    from backend.conviction_engine import build_valuation_tag_and_score
    neg_val = build_setup_valuation("US", q_item, us_val={"forward_pe": -20.3, "trailing_pe": -16.5})
    assert neg_val["forward_pe"] is None and neg_val["pe_discount_pct"] is None
    neg_tag, neg_score = build_valuation_tag_and_score("US", q_item, neg_val, "watch")
    assert "低估" not in neg_tag and neg_score < 80

    alloc_rows, p_meta = allocate_portfolio_positions(
        [
            {"symbol": "CRWD", "category": "leader", "conviction_tier": "A", "conviction_score": 88, "valuation_score": 82, "net_reward_risk": 2.4, "trade_plan": {"price": 390.0, "stop_loss": 365.0}, "indicators": {}},
            {"symbol": "IONQ", "category": "leader", "conviction_tier": "A", "conviction_score": 84, "valuation_score": 72, "net_reward_risk": 3.0, "trade_plan": {"price": 34.0, "stop_loss": 31.0}, "indicators": {}},
        ],
        market="US",
        macro_budget_pct=90,
        target_portfolio_pct=30,
        cfg={"us_equity": 500_000.0, "cn_equity": 50_000.0, "risk_pct": 0.5},
    )
    assert alloc_rows[1]["position_pct"] <= 6.0
    assert sum(int(x["target_position_pct"]) for x in alloc_rows) == p_meta["target_allocated_pct"]
    assert p_meta["allocated_pct"] == p_meta["executable_pct"]
    assert p_meta["executable_pct"] <= p_meta["target_allocated_pct"]

    # 2) Thematic lookup & Chinese theme search keep adhoc=True for non-us_all symbols
    oklo_meta = _lookup_known_meta("US", "OKLO")
    assert oklo_meta.get("cluster") == "US_NUCLEAR"
    assert resolve_symbol_mainline("US", "OKLO", oklo_meta["cluster"])[0] == "M3"

    q_search = search_symbols("量子")
    assert any(x["symbol"] == "IONQ" and x.get("adhoc") for x in q_search)

    # 3) /api/rotation endpoint responds cleanly
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/rotation?market=US") as r:
            body = json.loads(r.read().decode("utf-8"))
            assert body["ok"] is True and body["market"] == "US"
            assert isinstance(body["rotation"], dict) and body["rotation"]["universe"] == 19
    finally:
        srv.shutdown()
        srv.server_close()


def test_us_picks_extended_overnight_multi_source_and_ui_visibility(monkeypatch) -> None:
    from datetime import timezone
    import backend.extended_session as es
    import backend.picks_engine as pe

    # 1) Sina symbol class mapping & ET timestamp parsing
    assert es._to_sina_symbol("BRK-B") == "gb_brk$b"
    assert es._to_sina_symbol("BF.B") == "gb_bf$b"
    assert es._to_sina_symbol("CSX") == "gb_csx"
    assert es._to_sina_symbol("600519.SH") == ""

    now_pre_et = datetime(2026, 12, 3, 8, 10, tzinfo=TZ_ET)
    now_pre_utc = now_pre_et.astimezone(timezone.utc)
    t_sina = es._parse_sina_ext_ts("Dec 03 08:05AM EST", "2026", now_pre_et)
    assert t_sina is not None
    assert t_sina.astimezone(TZ_ET).strftime("%Y-%m-%d %H:%M") == "2026-12-03 08:05"

    # 2) CNBC parser handles PRE_MKT (-0500) + POST_MKT_PREV (date + last_timedate), rejects stale & stub ticks
    class _FakeResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    cnbc_payload = {
        "FormattedQuoteResult": {
            "FormattedQuote": [
                {
                    "symbol": "CDW",
                    "last": "173.30",
                    "ExtendedMktQuote": {
                        "type": "PRE_MKT",
                        "last": "173.27",
                        "last_time": "2026-12-03T08:05:10.123-0500",
                    },
                },
                {
                    "symbol": "EOG",
                    "last": "153.42",
                    "ExtendedMktQuote": {
                        "type": "POST_MKT_PREV",
                        "last": "154.59",
                        "last_time": "2026-12-02",
                        "last_timedate": "4:54 PM EST",
                    },
                },
                {
                    "symbol": "STUB",
                    "last": "20.00",
                    "ExtendedMktQuote": {
                        "type": "PRE_MKT",
                        "last": "120.00",
                        "last_time": "2026-12-03T08:00:00.000-0500",
                    },
                },
                {
                    "symbol": "OLD",
                    "last": "50.00",
                    "ExtendedMktQuote": {
                        "type": "POST_MKT_PREV",
                        "last": "51.00",
                        "last_time": "2026-12-01",
                        "last_timedate": "5:00 PM EST",
                    },
                },
            ]
        }
    }
    monkeypatch.setattr(es.requests, "get", lambda *a, **kw: _FakeResp(cnbc_payload))
    cnbc_res = es._fetch_cnbc_ext_chunk(["CDW", "EOG", "STUB", "OLD"], now_utc=now_pre_utc)
    assert "CDW" in cnbc_res and cnbc_res["CDW"]["session"] == "PRE_MARKET" and cnbc_res["CDW"]["price"] == 173.27
    assert "EOG" in cnbc_res and cnbc_res["EOG"]["session"] == "AFTER_HOURS" and cnbc_res["EOG"]["price"] == 154.59
    assert "STUB" not in cnbc_res
    assert "OLD" not in cnbc_res

    # 3) Multi-source fusion: PRE_MARKET picks fresh consolidated PRE_MARKET over 8h-old Robinhood OVERNIGHT
    #    and enriches fresh bid/ask spread when available
    rh_old_ovn = {
        "available": True,
        "symbol": "CDW",
        "session": "OVERNIGHT",
        "session_label": "美股夜盘(24h)",
        "price": 173.31,
        "chg_pct": 0.01,
        "bid_price": 173.1,
        "ask_price": 173.4,
        "bid_size": 10,
        "ask_size": 10,
        "spread_bps": 17.3,
        "age_sec": 600.0,
        "trade_ts": datetime(2026, 12, 2, 23, 43, tzinfo=TZ_ET).timestamp(),
        "source": "ROBINHOOD_24_5",
    }
    sina_pre = {
        "available": True,
        "symbol": "CDW",
        "session": "PRE_MARKET",
        "session_label": "美股盘前",
        "price": 173.27,
        "chg_pct": -0.02,
        "bid_price": None,
        "ask_price": None,
        "bid_size": None,
        "ask_size": None,
        "spread_bps": None,
        "age_sec": 300.0,
        "trade_ts": datetime(2026, 12, 3, 8, 5, tzinfo=TZ_ET).timestamp(),
        "source": "SINA_US_EXT",
    }
    best_pre = es._pick_best_ext_quote("PRE_MARKET", [rh_old_ovn, sina_pre])
    assert best_pre is not None
    assert best_pre["session"] == "PRE_MARKET"
    assert best_pre["price"] == 173.27
    assert best_pre["spread_bps"] == 17.3  # enriched from fresh Robinhood book

    # During OVERNIGHT, live OVERNIGHT print beats AFTER_HOURS and rejects stale PRE_MARKET
    ah_q = {
        "available": True,
        "symbol": "CDW",
        "session": "AFTER_HOURS",
        "session_label": "美股盘后",
        "price": 174.0,
        "trade_ts": datetime(2026, 12, 2, 18, 0, tzinfo=TZ_ET).timestamp(),
        "source": "CNBC_EXT",
    }
    best_ovn = es._pick_best_ext_quote("OVERNIGHT", [ah_q, rh_old_ovn, sina_pre])
    assert best_ovn is not None and best_ovn["session"] == "OVERNIGHT"

    # 4) REGULAR session returns {} and clears stale morning extended quotes & restores regular_action
    now_reg_utc = datetime(2026, 12, 3, 11, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    assert es.fetch_us_extended_quotes_batch(["CSX", "CDW"], force=True, now_utc=now_reg_utc) == {}

    snap = {
        "market": "US",
        "top_picks": [
            {
                "symbol": "CDW",
                "market": "US",
                "action": "BUY_NOW",
                "action_short": "可分批买",
                "trade_plan": {
                    "price": 173.30,
                    "stop_loss": 162.46,
                    "ideal_buy_low": 168.59,
                    "ideal_buy_high": 172.68,
                    "breakout_trigger": 175.0,
                    "chase_limit": 179.0,
                },
                "reasoning": {"risk_guard": "跌破162.46止损"},
            },
            {
                "symbol": "CSX",
                "market": "US",
                "action": "BUY_NOW",
                "action_short": "可分批买",
                "trade_plan": {
                    "price": 52.58,
                    "stop_loss": 51.19,
                    "ideal_buy_low": 52.14,
                    "ideal_buy_high": 52.58,
                    "breakout_trigger": 53.20,
                    "chase_limit": 54.00,
                },
                "reasoning": {"risk_guard": "跌破51.19止损"},
            },
        ],
        "pullback_watch": [
            {
                "symbol": "EOG",
                "market": "US",
                "action": "WAIT_PULLBACK",
                "action_short": "好票等回踩",
                "trade_plan": {
                    "price": 153.42,
                    "stop_loss": 146.0,
                    "ideal_buy_low": 149.0,
                    "ideal_buy_high": 152.0,
                    "breakout_trigger": 155.0,
                    "chase_limit": 158.0,
                },
                "reasoning": {"risk_guard": "跌破146止损"},
            }
        ],
    }

    fake_batch = {
        "CDW": {"available": True, "symbol": "CDW", "session": "PRE_MARKET", "session_label": "美股盘前", "price": 173.27, "chg_pct": -0.02, "venue_label": "新浪盘前/盘后", "updated_at_et": "12-03 08:05 ET"},
        "CSX": {"available": True, "symbol": "CSX", "session": "PRE_MARKET", "session_label": "美股盘前", "price": 50.50, "chg_pct": -3.96, "venue_label": "全美综合扩展盘", "updated_at_et": "12-03 08:06 ET"},
        "EOG": {"available": True, "symbol": "EOG", "session": "PRE_MARKET", "session_label": "美股盘前", "price": 152.00, "chg_pct": -0.93, "venue_label": "新浪盘前/盘后", "updated_at_et": "12-03 08:08 ET"},
    }
    monkeypatch.setattr(pe, "fetch_us_extended_quotes_batch", lambda syms, **kw: {s: fake_batch[s] for s in syms if s in fake_batch})

    refreshed = pe.refresh_snapshot_extended_quotes(snap, force=True, now_utc=now_pre_utc)
    assert refreshed["us_session"]["session"] == "PRE_MARKET"
    cdw_pick, csx_pick = refreshed["top_picks"]
    eog_pb = refreshed["pullback_watch"][0]
    assert cdw_pick["extended_quote"]["price"] == 173.27 and cdw_pick["extended_quote"]["chg_pct"] == -0.02
    assert cdw_pick["action"] == "BUY_NOW"
    assert csx_pick["extended_guard"]["code"] == "EXT_GAP_BELOW_STOP"
    assert csx_pick["action"] == "NO_BUY" and csx_pick["regular_action"] == "BUY_NOW"
    assert "跌破硬止损" in csx_pick["reasoning"]["risk_guard"]
    assert eog_pb["extended_quote"]["price"] == 152.00 and eog_pb["extended_quote"]["chg_pct"] == -0.93

    # Transition to REGULAR session clears extended quotes & cleanly restores CSX action + risk_guard
    refreshed_reg = pe.refresh_snapshot_extended_quotes(refreshed, force=True, now_utc=now_reg_utc)
    assert refreshed_reg["top_picks"][1]["extended_quote"] is None
    assert refreshed_reg["top_picks"][1]["action"] == "BUY_NOW"
    assert refreshed_reg["top_picks"][1]["reasoning"]["risk_guard"] == "跌破51.19止损"

    # 5) Frontend & Worker SPA stay synced and no longer suppress small extended moves (<0.25%)
    html_src = (APP_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    spa_src = (APP_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")
    assert "Math.abs(Number(eqPick.chg_pct || 0)) >= 0.25" not in html_src
    assert "setup-ext-row" in html_src
    assert "refreshPicksExtendedLive" in html_src
    assert json.dumps(html_src, ensure_ascii=False) in spa_src


def test_eastmoney_cn_adapter_rotation_guardrails_and_circuit_breaker(monkeypatch) -> None:
    import backend.eastmoney_cn as em
    import backend.session_rotation as sr

    em.reset_em_circuit_breaker()

    # 1) Symbol normalization, pseudo-board filtering & mainline mapping
    assert em.normalize_em_symbol("600519", 1) == "600519.SH"
    assert em.normalize_em_symbol("300308", 0) == "300308.SZ"
    assert em.normalize_em_symbol("830799", 0) is None  # BSE excluded
    assert em.to_em_secid("600519.SH") == "1.600519"
    assert em.to_em_secid("300308.SZ") == "0.300308"
    assert em.is_pseudo_board("昨日连板_含一字") is True
    assert em.is_pseudo_board("半导体") is False
    assert em.classify_cn_board_mainline("氟化工") == ""  # narrow event concept stays unmapped
    assert em.classify_cn_board_mainline("民爆概念") == ""
    assert em.classify_cn_board_mainline("跨境支付") == ""
    assert em.classify_cn_board_mainline("有色金属") == "M5"
    assert em.classify_cn_board_mainline("半导体设备") == "M1"

    # 2) Mocked Eastmoney JSON endpoints for boards, leaders (anti-junk guardrails) & capital flow
    def fake_em_get(url: str, params: dict, **kwargs) -> dict | None:
        fs = str(params.get("fs") or "")
        secids = str(params.get("secids") or "")
        if secids == "1.000300":
            return {"data": {"diff": [{"f12": "000300", "f14": "沪深300", "f2": 3950.0, "f3": 0.45}]}}
        if "m:90+t:2" in fs:
            return {
                "data": {
                    "diff": [
                        {"f12": "BK1424", "f14": "氟化工", "f2": 10636.0, "f3": 5.8, "f62": 7.9e8, "f104": 10, "f105": 1, "f128": "昊华科技", "f140": "600378", "f141": 1, "f136": 8.2},
                        {"f12": "BK0475", "f14": "银行", "f2": 4100.0, "f3": -0.4, "f62": -2.1e8, "f104": 5, "f105": 35, "f128": "招商银行", "f140": "600036", "f141": 1, "f136": -0.2},
                    ]
                }
            }
        if "m:90+t:3" in fs:
            return {
                "data": {
                    "diff": [
                        {"f12": "BK9999", "f14": "昨日涨停", "f2": 1000.0, "f3": 9.9, "f62": 5e8, "f104": 30, "f105": 0, "f128": "妖股", "f140": "000001", "f141": 0, "f136": 10.0},
                        {"f12": "BK1036", "f14": "半导体概念", "f2": 2200.0, "f3": 3.4, "f62": 12.5e8, "f104": 48, "f105": 6, "f128": "北方华创", "f140": "002371", "f141": 0, "f136": 6.1},
                    ]
                }
            }
        if fs.startswith("b:BK1424"):
            return {
                "data": {
                    "diff": [
                        # Unbuyable limit-up -> filtered out
                        {"f12": "600378", "f13": 1, "f14": "昊华科技", "f2": 32.0, "f3": 10.01, "f6": 9.5e8, "f8": 4.2, "f10": 2.1, "f62": 3.2e8, "f184": 15.0},
                        # ST junk -> filtered out
                        {"f12": "002001", "f13": 0, "f14": "*ST化工", "f2": 5.0, "f3": 4.8, "f6": 6.0e8, "f8": 3.0, "f10": 1.5, "f62": 1.1e8, "f184": 9.0},
                        # Thin micro-cap (<3e8 turnover) -> filtered out
                        {"f12": "002100", "f13": 0, "f14": "微盘氟材", "f2": 12.0, "f3": 5.2, "f6": 1.2e8, "f8": 2.0, "f10": 1.1, "f62": 0.4e8, "f184": 8.0},
                        # Liquid, buyable leader -> passes all guardrails
                        {"f12": "600160", "f13": 1, "f14": "巨化股份", "f2": 26.5, "f3": 6.2, "f6": 18.5e8, "f8": 3.8, "f10": 1.9, "f62": 4.1e8, "f184": 12.6},
                    ]
                }
            }
        if "1.600160" in secids:
            return {
                "data": {
                    "diff": [
                        {"f12": "600160", "f13": 1, "f14": "巨化股份", "f2": 26.5, "f3": 6.2, "f6": 18.5e8, "f8": 3.8, "f10": 1.9, "f62": 4.1e8, "f66": 2.3e8, "f184": 12.6}
                    ]
                }
            }
        return None

    monkeypatch.setattr(em, "_em_get_json", fake_em_get)
    sr._CN_ROT_CACHE = None

    rot = sr.fetch_cn_session_rotation(force=True, allow_in_pytest=True)
    assert rot["active"] is True
    assert rot["source"] == "EASTMONEY"
    names = [t["name"] for t in rot["themes"]]
    assert "昨日涨停" not in names  # pseudo-board filtered
    assert "氟化工" in names and "半导体概念" in names
    assert rot["pulse_leaders"][0]["name"] == "氟化工"
    assert rot["pulse_leaders"][0]["net_inflow_yi"] == 7.9

    # Dynamic theme context match works for Eastmoney board leaders
    ctx = sr.lookup_symbol_theme_context("CN", "600378.SH", rot)
    assert ctx is not None and ctx["theme_name"] == "氟化工" and ctx["active"] is True

    # Anti-junk guardrails on board leaders
    leaders = em.fetch_cn_em_board_leaders("BK1424", top_n=5, min_turnover_cny=3e8, exclude_limit_up=True, force=True, allow_in_pytest=True)
    assert [x["sym"] for x in leaders] == ["600160.SH"]

    # Capital flow batch fetch
    flow_map = em.fetch_cn_em_capital_flow(["600160.SH"], force=True, allow_in_pytest=True)
    assert flow_map["600160.SH"]["net_inflow_yi"] == 4.1
    assert flow_map["600160.SH"]["main_ratio_pct"] == 12.6

    # 3) Circuit breaker trips after 2 consecutive failures
    em.reset_em_circuit_breaker()
    em._record_failure("timeout_1")
    assert em.get_em_health()["circuit_open"] is False
    em._record_failure("timeout_2")
    assert em.get_em_health()["circuit_open"] is True
    em.reset_em_circuit_breaker()


def test_mainline_concept_isolation_laggards_and_defensive_rebound_budget() -> None:
    from backend.conviction_engine import apply_session_rotation_to_mainlines, compute_macro_risk_budget

    # 1) Narrow concept board must NOT inflate mainline score; industry board takes precedence
    mls = {
        "M5": {"id": "M5", "title": "资源有色与黄金抗通胀链", "score": 56, "tone": "ochre", "r5_median_pct": 4.0},
        "M1": {"id": "M1", "title": "国产算力与半导体芯片链", "score": 85, "tone": "sage", "r5_median_pct": 18.0},
    }
    rot = {
        "active": True,
        "session_label": "东财收盘",
        "themes": [
            {"name": "某细分概念", "kind": "concept", "mainline_id": "M5", "change": 8.9, "excess": 9.4, "member_count": 12, "outperformers": 11, "signal_tier": "leader", "high_vol_theme": False},
            {"name": "半导体", "kind": "industry", "mainline_id": "M1", "change": -2.4, "excess": -1.85, "member_count": 30, "outperformers": 4, "signal_tier": "laggard", "high_vol_theme": False},
        ],
    }
    apply_session_rotation_to_mainlines(mls, rot, adjust_score=True)
    assert mls["M5"]["score"] == 56  # concept-only board does not distort score
    assert mls["M1"]["session_tone"] == "terra"
    assert "逆风" in mls["M1"]["session_pill"] and mls["M1"]["score"] < 85

    # 2) Defensive regime splits pure headwind (30%) vs short-term rebound above MA20 + BBI breadth >= 58% (40%)
    b1, t1, lbl1 = compute_macro_risk_budget(
        {"regime": "DEFENSIVE", "score": 37.0, "details": {"bench_close": 4.13, "bench_ma20": 4.09, "breadth_above_bbi_pct": 63.1}}
    )
    assert (b1, t1) == (45, 40) and "短线修复" in lbl1

    b2, t2, lbl2 = compute_macro_risk_budget(
        {"regime": "DEFENSIVE", "score": 35.0, "details": {"bench_close": 4.01, "bench_ma20": 4.09, "breadth_above_bbi_pct": 42.0}}
    )
    assert (b2, t2) == (32, 30) and "宏观逆风防守" in lbl2


def test_default_view_and_tab_order_picks_first() -> None:
    html_src = (APP_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    spa_src = (APP_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")

    # Tab order: 每日推票 (active) before 个股诊断
    picks_btn = '<button type="button" class="tab-btn active" data-view="picks" aria-pressed="true">每日推票</button>'
    scout_btn = '<button type="button" class="tab-btn" data-view="scout" aria-pressed="false">个股诊断</button>'
    assert picks_btn in html_src and scout_btn in html_src
    assert html_src.index(picks_btn) < html_src.index(scout_btn)

    # Initial DOM visibility & JS state default to picks
    assert '<section id="workspace" class="view-stack" hidden>' in html_src
    assert '<section id="picksView" class="view-stack">' in html_src
    assert 'view: "picks",' in html_src
    assert 'const openScout = initView === "scout" || (Boolean(initSym) && initView !== "picks");' in html_src

    # Worker SPA stays byte-identical
    assert json.dumps(html_src, ensure_ascii=False) in spa_src


def test_cn_1m_snapshot_realignment_and_adaptive_strip() -> None:
    from backend.picks_engine import _realign_snapshot_sizing_to_cfg

    # Old CN snapshot generated under ¥50,000 (0 executable shares) -> realigns cleanly to ¥1,000,000
    snap = {
        "market": "CN",
        "portfolio_allocation": {
            "equity_basis": 50_000.0,
            "currency": "¥",
            "target_allocated_pct": 8,
            "executable_pct": 0.0,
            "allocated_pct": 0.0,
            "active_positions": 0,
        },
        "sizing_basis": {"equity": 50_000.0, "currency": "CNY", "risk_pct": 0.5},
        "desk_summary": "A 股实测覆盖 1000 只。策略目标仓位 8%（1只）；按参考本金 ¥50,000 与整手/单笔止损预算核算，实际可执行 0 只、约 ¥0（占 0.0%，现金 100.0%）。",
        "top_picks": [
            {
                "symbol": "600519.SH",
                "asset_class": "equity",
                "category": "leader",
                "position_pct": 8.0,
                "target_position_pct": 8.0,
                "position_label": "顺势主配 (8%)",
                "trade_plan": {"price": 31.09, "stop_loss": 29.38, "target_2": 36.5},
                "indicators": {"atr_ratio": 1.0},
                "sizing": {"equity": 50_000.0, "regime_mult": 0.4, "shares": 0, "notional": 0.0, "account_notional_pct": 0.0},
            }
        ],
    }
    changed = _realign_snapshot_sizing_to_cfg(snap, {"us_equity": 500_000.0, "cn_equity": 1_000_000.0, "risk_pct": 0.5})
    assert changed is True
    assert snap["portfolio_allocation"]["equity_basis"] == 1_000_000.0
    assert snap["sizing_basis"]["equity"] == 1_000_000.0
    sz = snap["top_picks"][0]["sizing"]
    assert sz["equity"] == 1_000_000.0
    assert sz["shares"] >= 1000  # risk budget ¥2,000 / ¥1.71 = 1,100 shares (~¥34k, 3.4%)
    assert snap["portfolio_allocation"]["executable_pct"] > 0.0
    assert "¥50,000" not in snap["desk_summary"]

    # Frontend & Worker SPA include adaptive strip mode toggle, scroll arrows, and equity inputs
    html_src = (APP_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    spa_src = (APP_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")
    for token in ('id="contextCard"', 'id="stripModeBtn"', 'class="strip-arrow next"', 'id="schedCnEquity"', 'id="schedUsEquity"'):
        assert token in html_src
    assert json.dumps(html_src, ensure_ascii=False) in spa_src
