"""Regression tests for Gemini-first routing, read-only guest passcode, and anti-abuse rate limits."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

from backend import conviction_engine as ce
from backend import engine as eng
from backend import server as srv


def _http_req(url: str, *, method: str = "GET", payload: dict | None = None, headers: dict[str, str] | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        return exc.code, json.loads(body), dict(exc.headers.items())


def test_gemini_first_status_and_portfolio_chain(monkeypatch) -> None:
    monkeypatch.setenv("SCOUT_LLM_PROVIDER", "gemini_first")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_PORTFOLIO_MODEL", raising=False)

    st = eng.get_llm_status()
    assert st["active_provider"] == "gemini"
    assert st["active_model"] == "gemini-3.5-flash-lite"

    provider, ds_chain, gm_chain = ce._resolve_portfolio_llm_models()
    assert provider == "gemini_first"
    assert gm_chain[0] == "gemini-3.5-flash-lite"
    assert "deepseek-flash" in ds_chain


def test_readonly_passcode_and_ai_rate_limit(monkeypatch) -> None:
    monkeypatch.setenv("SCOUT_DEPLOY_MODE", "local")
    monkeypatch.setenv("SCOUT_PASSCODE", "admin-secret-123")
    monkeypatch.setenv("SCOUT_READONLY_PASSCODE", "guest-view-456")
    monkeypatch.setenv("SCOUT_AI_RATE_LIMIT", "2")
    monkeypatch.setenv("SCOUT_AI_GLOBAL_HOURLY_LIMIT", "10")
    monkeypatch.delenv("SCOUT_ORIGIN_SECRET", raising=False)

    srv._AI_CALLS.clear()
    srv._AI_GLOBAL_CALLS.clear()
    srv._NEWS_TRANS_CALLS.clear()
    srv._NEWS_GLOBAL_CALLS.clear()
    srv._REBALANCE_CALLS.clear()
    srv._REBALANCE_GLOBAL_CALLS.clear()
    srv._LOGIN_FAILS.clear()

    # Stub analyze_stock and run_ai_deep_reasoning so no external network calls occur
    monkeypatch.setattr(srv, "analyze_stock", lambda sym, force_refresh=False: {"ok": True, "diagnosis": {"symbol": sym}})
    monkeypatch.setattr(
        srv,
        "run_ai_deep_reasoning",
        lambda stock_data, force=False, mode="auto": {"ok": True, "provider": "gemini", "model": "gemini-3.5-flash-lite", "text": "ok"},
    )

    httpd = srv.create_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1) Guest logs in with read-only passcode
        code, body, hdrs = _http_req(f"{base}/api/auth/login", method="POST", payload={"passcode": "guest-view-456"})
        assert code == 200 and body["ok"] is True and body["role"] == "readonly"
        guest_cookie = hdrs.get("Set-Cookie", "").split(";", 1)[0]

        # Guest can check auth status
        code, st_body, _ = _http_req(f"{base}/api/auth/status", headers={"Cookie": guest_cookie})
        assert code == 200 and st_body["authenticated"] is True and st_body["role"] == "readonly"

        # Guest is blocked (403) from spending LLM quota or mutating watchlist
        code, err_ai, _ = _http_req(
            f"{base}/api/ai_reason",
            method="POST",
            payload={"symbol": "NVDA"},
            headers={"Cookie": guest_cookie},
        )
        assert code == 403 and err_ai.get("readonly") is True

        code, err_tr, _ = _http_req(
            f"{base}/api/news/translate",
            method="POST",
            payload={"symbol": "NVDA"},
            headers={"Cookie": guest_cookie},
        )
        assert code == 403 and err_tr.get("readonly") is True

        code, err_rebal, _ = _http_req(
            f"{base}/api/picks/run",
            method="POST",
            payload={"market": "US", "mode": "rebalance"},
            headers={"Cookie": guest_cookie},
        )
        assert code == 403 and err_rebal.get("readonly") is True

        code, err_wl, _ = _http_req(
            f"{base}/api/watchlist",
            method="POST",
            payload={"symbol": "NVDA"},
            headers={"Cookie": guest_cookie},
        )
        assert code == 403 and err_wl.get("readonly") is True

        # 2) Admin logs in with full passcode -> allowed up to SCOUT_AI_RATE_LIMIT=2, 3rd returns 429
        code, body_adm, hdrs_adm = _http_req(f"{base}/api/auth/login", method="POST", payload={"passcode": "admin-secret-123"})
        assert code == 200 and body_adm["role"] == "full"
        admin_cookie = hdrs_adm.get("Set-Cookie", "").split(";", 1)[0]

        for _ in range(2):
            c_ok, r_ok, _ = _http_req(
                f"{base}/api/ai_reason",
                method="POST",
                payload={"symbol": "NVDA"},
                headers={"Cookie": admin_cookie},
            )
            assert c_ok == 200 and r_ok["ok"] is True

        c_429, r_429, _ = _http_req(
            f"{base}/api/ai_reason",
            method="POST",
            payload={"symbol": "NVDA"},
            headers={"Cookie": admin_cookie},
        )
        assert c_429 == 429 and r_429["ok"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()
