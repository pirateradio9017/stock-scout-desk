"""Regression tests for 2026-12-07 deep audit P0/P1/P2 fixes across Stock Scout Desk."""

from __future__ import annotations

import http.client
import json
import threading
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from backend import conviction_engine as ce
from backend import engine as eng
from backend import hrp_allocator as hrp
from backend import pick_ledger as pl
from backend import server as srv
from backend import us_realtime_engine as us_rt
from backend import cn_realtime_engine as cn_rt


# ---------------------------------------------------------------------------
# P0-3: enforce_hard_risk_gates must be monotonic (NEVER upgrade D-grade to C)
# ---------------------------------------------------------------------------


def test_enforce_hard_risk_gates_never_inflates_d_grade_to_c() -> None:
    low_item = {
        "symbol": "TEST",
        "market": "US",
        "asset_class": "equity",
        "action": "BUY_NOW",
        "veto": {"blacklist_veto": False, "ice_veto": False},
        "indicators": {"ret_1d_pct": -5.0, "clv": 0.1},  # triggers sharp_drop gate
        "trade_plan": {"price": 50.0, "chase_limit": 60.0},
    }
    score, tier, _, reasons = ce.enforce_hard_risk_gates(
        low_item,
        score=22,
        category="watch",
        net_rr=0.8,  # also triggers net_rr < 1.0 gate
        market="US",
    )
    assert score <= 22, f"Risk gate inflated score from 22 to {score}!"
    assert tier == "D", f"D-grade stock (score=22) was wrongly upgraded to {tier}!"
    assert reasons

    # Even on overheat gate (previously max(45, min(61, score))), a score-30 stock stays <= 30 & D
    hot_junk = {
        "symbol": "HOTJUNK",
        "market": "US",
        "asset_class": "equity",
        "action": "BUY_NOW",
        "veto": {"overheat_brake": True},
        "indicators": {"fly_overheat": True},
        "trade_plan": {"price": 50.0, "chase_limit": 60.0},
    }
    s2, t2, _, _ = ce.enforce_hard_risk_gates(hot_junk, score=30, category="watch", net_rr=1.5, market="US")
    assert s2 == 30
    assert t2 == "D"

    # High-score stock (82) hitting sharp_drop is still capped to 58 & C
    s3, t3, _, _ = ce.enforce_hard_risk_gates(low_item, score=82, category="leader", net_rr=1.8, market="US")
    assert s3 == 58
    assert t3 == "C"


# ---------------------------------------------------------------------------
# P0-4: _validate_ai_reasoning_text reads real `setup_valuation` schema
# ---------------------------------------------------------------------------


def test_validate_ai_reasoning_text_catches_hallucination_from_setup_valuation() -> None:
    # Matches exact `analyze_stock` output schema (`diag["setup_valuation"]`, NOT `diag["valuation"]`)
    diag = {
        "symbol": "NVDA",
        "setup_valuation": {
            "forward_pe": 32.0,
            "pe_discount_pct": -18.5,  # actual PREMIUM of 18.5%
            "rev_yoy_pct": 65.0,
            "ni_yoy_pct": 70.0,
            "roe_pct": 48.0,
        },
        "veto": {},
    }
    hallucinated = "当前估值处于明显折价区间，营收同比增速仅 10%，具备深度低估安全垫。"
    out_txt, issues = eng._validate_ai_reasoning_text(hallucinated, diag, {"profile": {}})
    assert len(issues) >= 2
    assert any("溢价" in x for x in issues)
    assert any("营收" in x for x in issues)
    assert "【系统事实核验提示】" in out_txt

    # Explicit negation with "未" (e.g. "未折价") must NOT false-positive
    ok_neg, neg_issues = ce.validate_llm_text_against_valuation(
        "当前估值未折价、未低估，相对历史中位溢价 18.5%。",
        diag["setup_valuation"],
    )
    assert ok_neg and not neg_issues


def test_deploy_templates_enforce_cloud_mode() -> None:
    root = Path(__file__).resolve().parents[1]
    assert "SCOUT_DEPLOY_MODE=cloud" in (root / "deploy" / "stock-scout-desk.service").read_text(encoding="utf-8")
    assert "SCOUT_DEPLOY_MODE=cloud" in (root / "deploy" / ".env.example").read_text(encoding="utf-8")
    assert "SCOUT_DEPLOY_MODE=cloud" in (root / "deploy" / "install_vps.sh").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# P1-5: readonly DoS protection & /api/news/translate cache-poisoning / LLM bypass
# ---------------------------------------------------------------------------


def test_server_readonly_blocks_radar_bootstrap_and_news_llm_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUT_DEPLOY_MODE", "local")
    monkeypatch.setenv("SCOUT_PASSCODE", "admin-pass-123")
    monkeypatch.setenv("SCOUT_READONLY_PASSCODE", "guest-ro-456")
    monkeypatch.setenv("SCOUT_NEWS_USE_LLM", "0")
    monkeypatch.delenv("SCOUT_ORIGIN_SECRET", raising=False)

    bootstrap_called = {"n": 0}
    monkeypatch.setattr(srv, "bootstrap_ledger_from_snapshots", lambda _m: bootstrap_called.__setitem__("n", bootstrap_called["n"] + 1))
    monkeypatch.setattr(srv, "settle_pick_ledger", lambda **kw: {"ok": True, "rows": []})

    captured_tr: list[dict[str, Any]] = []

    def _fake_translate(sym, **kw):
        captured_tr.append({"sym": sym, **kw})
        return {"ok": True, "symbol": sym, "items": []}

    monkeypatch.setattr(srv, "translate_stock_news", _fake_translate)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.ScoutRequestHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        def _req(method: str, path: str, headers: dict[str, str], body: dict[str, Any] | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            raw = json.dumps(body).encode("utf-8") if body is not None else None
            hdrs = dict(headers)
            if raw is not None:
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            return resp.status, data

        # 1) readonly CANNOT trigger POST /api/picks/run mode=radar
        st, data = _req("POST", "/api/picks/run", {"X-Scout-Passcode": "guest-ro-456"}, {"market": "US", "mode": "radar"})
        assert st == 403 and data.get("readonly") is True

        # 2) readonly CANNOT trigger GET /api/picks/ledger?bootstrap=1
        st2, data2 = _req("GET", "/api/picks/ledger?market=CN&bootstrap=1", {"X-Scout-Passcode": "guest-ro-456"})
        assert st2 == 403 and bootstrap_called["n"] == 0

        # 3) admin calling POST /api/news/translate with force_llm=True is clamped to False when SCOUT_NEWS_USE_LLM=0
        st3, _ = _req(
            "POST",
            "/api/news/translate",
            {"X-Scout-Passcode": "admin-pass-123"},
            {"symbol": "NVDA", "force_llm": True},
        )
        assert st3 == 200
        assert captured_tr and captured_tr[0]["force_llm"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_translate_stock_news_client_items_never_poison_global_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        eng,
        "_localize_news_items_zh",
        lambda items, **kw: [{**x, "title": "假标题", "translated": True, "lang_mode": "zh_gtx"} for x in items],
    )
    key = "US:POISONTEST"
    with eng._CACHE_LOCK:
        eng._NEWS_CACHE.pop(key, None)

    res = eng.translate_stock_news("POISONTEST", market="US", items=[{"title": "Injected fake headline"}])
    assert res["ok"] is True
    with eng._CACHE_LOCK:
        assert key not in eng._NEWS_CACHE, "Client-supplied items poisoned global _NEWS_CACHE!"


# ---------------------------------------------------------------------------
# P1-6: Realtime 2.0 RISK_ON & DEFENSIVE_SHELTER enum parity
# ---------------------------------------------------------------------------


def test_realtime_engines_recognize_risk_on_and_defensive_shelter() -> None:
    assert us_rt.REGIME_SHORT_CN.get("RISK_ON") == "顺风进攻"
    assert cn_rt.REGIME_SHORT_CN.get("RISK_ON") == "顺风进攻"

    us_r = us_rt.build_us_tape_reasoning(
        regime={"regime": "RISK_ON", "score": 78.0, "details": {"breadth_above_bbi_pct": 72.0}},
        macro_tape={"futures": [{"symbol": "NQ=F", "chg_pct": 0.6}]},
        session_rotation=None,
    )
    assert "顺风" in us_r["stance_badge"] and us_r["stance_tone"] == "sage"

    cn_r = cn_rt.build_cn_tape_reasoning(
        regime={"regime": "SELECTIVE", "score": 52.0, "details": {"cn_track_mode": "DEFENSIVE_SHELTER"}},
        cn_weather=None,
        session_rotation=None,
    )
    cn_blob = str(cn_r.get("reasoning") or "") + " " + " ".join(str(x) for x in (cn_r.get("reasoning_lines") or []))
    assert "防守底仓" in cn_blob


# ---------------------------------------------------------------------------
# P1-7: STAR 688/689 200-share minimum lot in _compute_sizing_reference
# ---------------------------------------------------------------------------


def test_compute_sizing_reference_enforces_star_200_share_lot() -> None:
    # Price 100, stop 95, equity 100k, pos 15% => target_notional=15,000 => 150 shares
    # Main board: 100 shares (1 lot of 100). STAR 688xxx: 0 shares because < 200 min_order_qty!
    sz_main = eng._compute_sizing_reference(
        "CN", 100.0, 95.0, position_pct=15.0, equity=100_000.0, symbol="600519.SH", asset_class="equity"
    )
    sz_star = eng._compute_sizing_reference(
        "CN", 100.0, 95.0, position_pct=15.0, equity=100_000.0, symbol="688981.SH", asset_class="equity"
    )
    assert sz_main["shares"] == 100
    assert sz_star["shares"] == 0

    # With larger equity allowing 237.5 shares, STAR follows real SSE rule (>=200, +1 share increment -> 237 shares!)
    sz_star_ok = eng._compute_sizing_reference(
        "CN", 100.0, 95.0, position_pct=10.0, equity=237_500.0, symbol="688981.SH", asset_class="equity"
    )
    assert sz_star_ok["shares"] == 237
    assert sz_star_ok["qty_step"] == 1


# ---------------------------------------------------------------------------
# P1-9 & P1-10: US intraday amount scaling & HRP missing-frame median inv_vol
# ---------------------------------------------------------------------------


def test_us_realtime_overlay_scales_amount_alongside_volume() -> None:
    df = pd.DataFrame(
        {
            "date_str": ["2026-12-04"],
            "open": [100.0],
            "high": [102.0],
            "low": [99.0],
            "close": [101.0],
            "raw_close": [101.0],
            "volume": [1_000_000.0],
            "amount": [101_000_000.0],
        }
    )
    spot = {
        "date_str": "2026-12-07",
        "price": 105.0,
        "open": 103.0,
        "high": 106.0,
        "low": 102.5,
        "volume": 200_000.0,
        "amount": 21_000_000.0,
    }
    now_et = datetime(2026, 12, 7, 10, 30, tzinfo=ZoneInfo("America/New_York"))  # 60 min into session
    over = us_rt._overlay_us_spot_bar(df, spot, "NVDA", now_et=now_et)
    last_vol = float(over["volume"].iloc[-1])
    last_amt = float(over["amount"].iloc[-1])
    assert last_vol > 200_000.0 * 1.5
    # Amount must be scaled by the same projection factor as volume
    assert abs((last_amt / 21_000_000.0) - (last_vol / 200_000.0)) < 1e-6


def test_hrp_fallback_uses_median_inv_vol_for_missing_symbol() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-08-01", periods=40).strftime("%Y-%m-%d").tolist()
    df_a = pd.DataFrame({"date_str": dates, "close": 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, 40))})
    df_b = pd.DataFrame({"date_str": dates, "close": 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, 40))})
    # Symbol C has no frame -> fallback must assign median inv_vol (comparable weight ~33%, NOT ~1.5%!)
    res = hrp.compute_hrp_portfolio_weights(["AAA", "BBB", "CCC"], {"AAA": df_a, "BBB": df_b}, market="US")
    assert res["fallback_used"] is True
    w_map = res.get("weights") or res.get("tilted_weights") or {}
    w_c = float(w_map["CCC"])
    assert 0.20 <= w_c <= 0.45, f"Missing symbol received distorted HRP fallback weight {w_c:.4f}"
