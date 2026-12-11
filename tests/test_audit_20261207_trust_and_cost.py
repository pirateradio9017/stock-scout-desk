"""Regression tests for 2026-12-07 trust, anti-fail-open, R/R honesty & DeepSeek cost controls."""

from __future__ import annotations

import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import backend.conviction_engine as ce  # noqa: E402
import backend.engine as eng  # noqa: E402
import backend.picks_engine as pe  # noqa: E402
from advisor.advanced_signals import build_symbol_feature_frame  # noqa: E402
from advisor.playbooks import compute_trade_plan, evaluate_stock_fusion  # noqa: E402


def _make_bars(closes: np.ndarray, *, vol: float = 2_000_000.0) -> pd.DataFrame:
    n = len(closes)
    dates = pd.bdate_range("2025-05-01", periods=n)
    return pd.DataFrame(
        {
            "date_str": [d.strftime("%Y-%m-%d") for d in dates],
            "open": closes * 0.996,
            "high": closes * 1.008,
            "low": closes * 0.992,
            "close": closes,
            "raw_close": closes,
            "volume": np.full(n, vol),
            "amount": closes * vol,
        }
    )


def test_etf_blue_sky_capped_below_2r_no_synthetic_3r() -> None:
    """Defensive/low-vol ETFs in blue-sky breakout MUST NOT receive synthetic ~3.0R targets."""
    c = np.linspace(40.0, 50.0, 150)
    feat = build_symbol_feature_frame(_make_bars(c))
    vp = {"poc": 45.0, "val": 42.0, "vah": 48.0, "overhead_supply_pct": 0.04}
    plan_etf = compute_trade_plan("US", feat, {"avwap_low60": 44.0}, vp, {"last_swing_low": 48.0}, asset_class="etf")
    assert plan_etf["rr_now"] <= 1.90
    assert "3.0R" not in plan_etf["target_2_label"]
    assert "ETF" in plan_etf["target_2_label"]

    # Equity with real overhead resistance near 52w high also respects resistance (no 3.0R override)
    c_res = np.concatenate([np.linspace(80.0, 102.0, 110), np.linspace(101.0, 96.5, 40)])
    feat_res = build_symbol_feature_frame(_make_bars(c_res))
    vp_res = {"poc": 94.0, "val": 90.0, "vah": 100.5, "overhead_supply_pct": 0.12}
    plan_eq_res = compute_trade_plan("US", feat_res, {"avwap_low60": 92.0}, vp_res, {"last_swing_low": 93.0, "last_swing_high": 101.0}, asset_class="equity")
    assert "3.0R" not in plan_eq_res["target_2_label"]
    assert plan_eq_res["rr_now"] < 2.6


def test_us_earnings_calendar_wired_into_picks_enrichment_hard_gate() -> None:
    """US shortlist enrichment MUST inject dynamic days_to_earnings from us_val_map and enforce <=2d C-tier hard gate."""
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    ed_tomorrow = (today_et + timedelta(days=1)).isoformat()
    us_val_map = {
        "TESTUS": {
            "symbol": "TESTUS",
            "forward_pe": 18.0,
            "reference_forward_pe": 24.0,
            "forward_pe_discount_pct": 25.0,
            "next_earnings_date": ed_tomorrow,
            "earnings_checked": True,
        }
    }
    ev = ce.resolve_us_event_risk_from_val(us_val_map["TESTUS"], today_et=today_et)
    assert ev is not None
    assert ev["days_to_earnings"] == 1
    assert ev["imminent_earnings"] is True

    # Simulate _enrich_pick_item receiving an item with missing event_risk (as in scan_picks / US radar)
    fake_item: dict[str, Any] = {
        "symbol": "TESTUS",
        "name": "Test US Corp",
        "market": "US",
        "asset_class": "equity",
        "cluster": "US_SEMI",
        "action": "BUY_NOW",
        "fusion_score": 82.0,
        "rank_score": 82.0,
        "triggered_labels": ["P4·趋势扫损回收(Spring)"],
        "trade_plan": {
            "price": 100.0,
            "ideal_buy_low": 98.0,
            "ideal_buy_high": 100.5,
            "breakout_trigger": 102.0,
            "stop_loss": 94.0,
            "stop_pct_from_now": 6.0,
            "target_1": 110.0,
            "target_2": 115.0,
            "chase_limit": 105.0,
            "atr_pct": 2.2,
            "rr_now": 2.5,
            "rr_ideal": 2.6,
            "support_1": 97.5,
            "support_1_label": "BBI多空线",
            "resist_1": 110.0,
            "resist_1_label": "60日前高",
        },
        "indicators": {
            "above_bbi": True,
            "bbi_slope_up": True,
            "macd_dif": 1.2,
            "macd_dea": 0.8,
            "macd_hist": 0.4,
            "resid_ir60": 1.5,
            "clenow_r2": 0.72,
            "clenow_slope": 0.35,
            "vol_ratio20": 1.3,
            "ret_1d_pct": 1.2,
            "ret_5d_pct": 3.0,
            "ret_20d_pct": 8.0,
            "dist_high252_pct": -5.0,
            "clv": 0.6,
        },
        "fundamentals": {"grade": "A", "score": 85.0, "notes": ["高ROE"]},
        "smc": {"structure": "BULL_HH_HL"},
        "rrg": {"quadrant": "LEADING"},
        "volume_profile": {"overhead_supply_pct": 15.0},
        "avwaps": {"avwap_low60": 95.0},
        "veto": {"blacklist_veto": False, "ice_veto": False, "overheat_brake": False, "supply_fade_warn": False},
        "event_risk": {"imminent_earnings": False, "next_earnings_date": None, "days_to_earnings": None},
    }
    en = pe._enrich_pick_item(
        fake_item,
        "US",
        {"regime": "RISK_ON", "score": 80.0},
        {"us_equity": 500000.0, "cn_equity": 1000000.0, "risk_pct": 0.5},
        macro_budget_pct=85,
        us_val_map=us_val_map,
    )
    assert en["event_risk"]["days_to_earnings"] == 1
    assert en["conviction_tier"] == "C"
    assert en["conviction_score"] <= 58
    assert en["action"] == "WAIT_PULLBACK"


def test_cn_radar_missing_event_risk_anti_fail_open() -> None:
    """Live CN equity missing cn_event_risk (timeout/gap) MUST NOT get blind A-tier conviction."""
    item = {
        "symbol": "600519.SH",
        "market": "CN",
        "asset_class": "equity",
        "action": "BUY_NOW",
        "cn_event_audit_pending": True,
        "veto": {},
        "indicators": {"ret_1d_pct": 1.0},
        "trade_plan": {"price": 1500.0, "chase_limit": 1580.0},
    }
    score, tier, _, reasons = ce.enforce_hard_risk_gates(
        item,
        score=86,
        category="leader",
        net_rr=2.1,
        market="CN",
    )
    assert tier == "B"
    assert score <= 72
    assert any("事件排雷待核" in r for r in reasons)


def test_news_translate_respects_scout_news_use_llm_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """When SCOUT_NEWS_USE_LLM=0, translate_stock_news MUST skip LLM and use free GTX unless force_llm=True."""
    ds_called: list[int] = []
    gtx_called: list[str] = []

    monkeypatch.setenv("SCOUT_NEWS_USE_LLM", "0")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-fake")
    monkeypatch.setattr(eng, "_NEWS_ZH_CACHE", {})
    monkeypatch.setattr(eng, "_NEWS_ZH_CACHE_LOADED", True)
    monkeypatch.setattr(eng, "_save_news_zh_cache", lambda: None)
    monkeypatch.setattr(eng, "_deepseek_translate_news_batch", lambda *a, **k: (ds_called.append(1) or {}))
    monkeypatch.setattr(eng, "_gtx_translate_zh", lambda txt, timeout=6.0: (gtx_called.append(txt) or "测试中文译文"))

    raw = [{"title": "NVIDIA launches next-gen AI rack", "summary": "Strong datacenter demand.", "publisher": "Reuters"}]
    res = eng.translate_stock_news("NVDA", market="US", name="NVIDIA", items=raw)
    assert res["ok"] is True
    assert ds_called == []
    assert len(gtx_called) >= 1
    assert res["engine"] == "gtx"


def test_single_stock_deepseek_flash_disables_thinking_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """_call_deepseek_reason MUST pass thinking={'type':'disabled'} for deepseek-flash by default."""
    captured: dict[str, Any] = {}

    class _FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "结论先行：测试通过"}}]}

    def _fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: float) -> _FakeResp:
        captured["json"] = json
        return _FakeResp()

    monkeypatch.delenv("DEEPSEEK_FLASH_THINKING", raising=False)
    monkeypatch.setattr(eng.requests, "post", _fake_post)

    txt = eng._call_deepseek_reason("sk-fake", "deepseek-flash", "test prompt", 15.0)
    assert "测试通过" in txt
    assert captured["json"].get("thinking") == {"type": "disabled"}

    # Opt-in deep_thinking=True omits thinking disabled flag
    captured.clear()
    eng._call_deepseek_reason("sk-fake", "deepseek-flash", "test prompt", 15.0, deep_thinking=True)
    assert "thinking" not in captured["json"]


def test_portfolio_deepseek_flash_skips_thinking_retry_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """When DEEPSEEK_FLASH_THINKING=disabled (default), transient failure must NOT fire a 2nd 8192-token thinking request."""
    from backend import conviction_engine as ce

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake-economy-test")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("SCOUT_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_PORTFOLIO_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_NEWS_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_FLASH_THINKING", "disabled")

    seen_payloads: list[dict] = []

    def _fake_timeout(url, headers=None, json=None, timeout=None):
        seen_payloads.append(dict(json or {}))
        raise ce.requests.Timeout("simulated transient timeout")

    monkeypatch.setattr(ce.requests, "post", _fake_timeout)
    cands = [
        {
            "symbol": "NVDA",
            "name": "NVIDIA",
            "conviction_tier": "A",
            "conviction_score": 82,
            "category": "leader",
            "action": "BUY",
            "trade_plan": {
                "price": 140.0,
                "stop_loss": 132.0,
                "ideal_buy_low": 138.0,
                "ideal_buy_high": 141.0,
                "target_2": 165.0,
            },
        }
    ]
    res = ce.synthesize_portfolio_with_llm(
        "US",
        {"regime": "RISK_ON", "score": 68},
        {},
        cands,
        default_portfolio_pct=50,
        use_cache=False,
        allow_in_pytest=True,
    )
    assert res["llm_meta"]["provider"] == "deterministic"
    assert len(seen_payloads) == 1
    assert seen_payloads[0].get("thinking") == {"type": "disabled"}
