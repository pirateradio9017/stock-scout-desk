"""V3 Audit Package A regression tests:
- 8 audited BUY_BREAKOUT plans replayed for fee-inclusive risk budget & price invariants
- Breakout gap above chase_limit revocation
- Extended-session action_label sync & missing quote handling
- CN tail 14:30 anchor & post-close bar hygiene
- Account DATA_UNAVAILABLE template labeling & HRP single-asset calibration flag
- Valuation premium zero-tolerance & epistemic guardrails
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
QUANT_ROOT = (
    APP_ROOT / "quant-research-desk"
    if (APP_ROOT / "quant-research-desk" / "advisor").is_dir()
    else APP_ROOT.parent / "quant-research-desk"
)
for p in (APP_ROOT, QUANT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from advisor.playbooks import ACTION_LABELS, validate_trade_plan_invariants
from backend.cn_market_intel import fetch_cn_intraday_vwap_one
from backend.conviction_engine import (
    allocate_portfolio_positions,
    compute_aligned_account_sizing,
    resolve_order_plan_entry,
    validate_llm_text_against_valuation,
)
from backend.hrp_allocator import compute_hrp_portfolio_weights
from backend.picks_engine import refresh_snapshot_extended_quotes

TZ_CN = ZoneInfo("Asia/Shanghai")


# Exact 8 audited BUY_BREAKOUT plans from 2026-12-07 CSV
AUDITED_8_BREAKOUTS = [
    # (market, symbol, asset_class, price, trigger, stop, chase, t1, t2, equity, risk_pct, budget)
    ("CN", "603338.SH", "equity", 62.25, 62.81, 59.48, 64.41, 67.24, 70.57, 1_000_000.0, 0.2, 2000.0),
    ("CN", "510880.SH", "etf", 3.409, 3.453, 3.324, 3.459, 3.562, 3.665, 1_000_000.0, 0.2, 2000.0),
    ("CN", "300832.SZ", "equity", 62.35, 64.13, 58.93, 65.71, 68.51, 72.62, 1_000_000.0, 0.2, 2000.0),
    ("CN", "512800.SH", "etf", 0.907, 0.934, 0.884, 0.928, 0.948, 0.975, 1_000_000.0, 0.2, 2000.0),
    ("US", "CDW", "equity", 183.99, 186.10, 172.49, 191.07, 204.69, 218.48, 500_000.0, 0.2, 1000.0),
    ("US", "EW", "equity", 107.67, 108.22, 103.57, 110.46, 115.04, 119.96, 500_000.0, 0.2, 1000.0),
    ("US", "XLP", "etf", 92.62, 93.67, 90.30, 94.43, 95.51, 96.67, 500_000.0, 0.2, 1000.0),
    ("US", "TYL", "equity", 426.19, 438.21, 410.25, 442.51, 437.34, 453.01, 500_000.0, 0.2, 1000.0),
]


def _make_pick_item(row):
    mkt, sym, ac, px, trig, stop, chase, t1, t2, *_ = row
    return {
        "symbol": sym,
        "name": sym,
        "market": mkt,
        "asset_class": ac,
        "action": "BUY_BREAKOUT",
        "category": "leader",
        "conviction_score": 82,
        "conviction_tier": "A",
        "valuation_score": 76,
        "trade_plan": {
            "price": px,
            "breakout_trigger": trig,
            "stop_loss": stop,
            "chase_limit": chase,
            "target_1": t1,
            "target_2": t2,
        },
        "indicators": {"atr_ratio": 1.0},
        "sizing": {"regime_mult": 1.0},
    }


def test_eight_audited_breakouts_never_exceed_budget_and_reject_invalid_plans():
    for row in AUDITED_8_BREAKOUTS:
        mkt, sym, ac, px, trig, stop, chase, t1, t2, eq, rpct, budget = row
        item = _make_pick_item(row)
        pchk = resolve_order_plan_entry(item)
        cfg = {"us_equity": 500_000.0, "cn_equity": 1_000_000.0, "risk_pct": rpct}
        out_items, port_meta = allocate_portfolio_positions(
            [item],
            market=mkt,
            macro_budget_pct=60,
            target_portfolio_pct=40,
            cfg=cfg,
        )
        res = out_items[0]
        sz = res["sizing"]

        if sym == "512800.SH":
            assert not pchk["valid"]
            assert any("ENTRY_EXCEEDS_CHASE_LIMIT" in v for v in pchk["violations"])
            assert sz["shares"] == 0
            assert res["executable_position_pct"] == 0.0
        elif sym == "TYL":
            assert not pchk["valid"]
            assert any("TARGET1_NOT_ABOVE_ENTRY" in v for v in pchk["violations"])
            assert sz["shares"] == 0
            assert res["executable_position_pct"] == 0.0
        else:
            assert pchk["valid"], f"{sym} should be structurally valid: {pchk}"
            assert sz["planned_entry_price"] == pytest.approx(trig, rel=1e-4)
            assert sz["entry_basis"] == "breakout_trigger"
            # Gross and fee-inclusive stop risk at trigger MUST NEVER exceed risk_budget
            gross_loss = sz["shares"] * (trig - stop)
            assert gross_loss <= budget + 1e-6, f"{sym} gross loss {gross_loss} > {budget}"
            assert sz["actual_risk"] <= budget + 1e-6, f"{sym} fee-incl risk {sz['actual_risk']} > {budget}"
            if mkt == "CN" and sz["shares"] > 0:
                assert sz["shares"] % 100 == 0
        # Account unknown -> template labeling
        assert port_meta["sizing_mode"] == "RESEARCH_TEMPLATE"
        assert port_meta["account_verified"] is False
        assert port_meta["cppi_throttle"]["manual_review_required"] is True


def test_breakout_gap_above_chase_limit_revokes_shares():
    row = AUDITED_8_BREAKOUTS[4]  # CDW: chase=191.07
    item = _make_pick_item(row)
    item["extended_quote"] = {"available": True, "price": 193.50, "session": "PRE_MARKET"}
    chk = resolve_order_plan_entry(item)
    assert not chk["valid"]
    assert any("LIVE_GAP_EXCEEDS_CHASE_LIMIT" in v for v in chk["violations"])

    cfg = {"us_equity": 500_000.0, "cn_equity": 1_000_000.0, "risk_pct": 0.2}
    out_items, _ = allocate_portfolio_positions([item], market="US", macro_budget_pct=60, target_portfolio_pct=40, cfg=cfg)
    assert out_items[0]["sizing"]["shares"] == 0


def test_extended_quote_action_label_sync_and_missing_quote():
    snap = {
        "market": "US",
        "top_picks": [
            {
                "symbol": "EXPD",
                "action": "BUY_NOW",
                "action_label": ACTION_LABELS["BUY_NOW"],
                "trade_plan": {"price": 206.97, "stop_loss": 199.39, "chase_limit": 212.10, "ideal_buy_high": 206.80},
                "reasoning": {"risk_guard": "跌破199.39止损"},
            },
            {
                "symbol": "NOQUOTE",
                "action": "BUY_BREAKOUT",
                "action_label": ACTION_LABELS["BUY_BREAKOUT"],
                "trade_plan": {"price": 100.0, "breakout_trigger": 102.0, "stop_loss": 95.0, "chase_limit": 105.0},
                "reasoning": {"risk_guard": "跌破95止损"},
            },
        ],
    }
    ext_map = {
        "EXPD": {"available": True, "price": 215.50, "session": "PRE_MARKET", "as_of": "2026-12-07T14:00:00Z"},
    }
    with patch("backend.picks_engine.classify_us_session", return_value={"session": "PRE_MARKET", "is_extended": True}):
        with patch("backend.picks_engine.fetch_us_extended_quotes_batch", return_value=ext_map):
            out = refresh_snapshot_extended_quotes(snap)
    expd = out["top_picks"][0]
    assert expd["regular_action"] == "BUY_NOW"
    assert expd["regular_action_label"] == ACTION_LABELS["BUY_NOW"]
    assert expd["action"] == "WAIT_PULLBACK"
    assert expd["action_label"] == ACTION_LABELS["WAIT_PULLBACK"]
    assert expd["extended_quote_status"] == "AVAILABLE"

    nq = out["top_picks"][1]
    assert nq["extended_quote_status"] == "MISSING"
    assert "缺扩展盘报价" in nq["action_label"]

    # Switch back to regular session -> action_label must cleanly restore to regular action
    with patch("backend.picks_engine.classify_us_session", return_value={"session": "REGULAR", "is_extended": False}):
        out_reg = refresh_snapshot_extended_quotes(out)
    assert out_reg["top_picks"][0]["action"] == "BUY_NOW"
    assert out_reg["top_picks"][0]["action_label"] == ACTION_LABELS["BUY_NOW"]


def test_cn_tail_rejects_missing_1430_duplicate_bars_and_post_close_1530():
    import io
    import json

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    cur_cn = datetime(2026, 12, 7, 15, 5, tzinfo=TZ_CN)
    fake_dup = {
        "data": {
            "sh603338": {
                "data": {
                    "date": "20261207",
                    "data": ["1450 62.20 1000 6220000"] * 15 + ["1500 62.82 1100 6910200"],
                }
            }
        }
    }
    with patch("backend.cn_market_intel.urllib.request.urlopen", return_value=_FakeResp(json.dumps(fake_dup).encode())):
        res = fetch_cn_intraday_vwap_one("603338.SH", now_cn=cur_cn)
    assert res["tail_spike_status"] == "UNKNOWN"
    assert "MISSING_1430" in res["coverage_reason"]

    fake_1530 = {
        "data": {
            "sh603338": {
                "data": {
                    "date": "20261207",
                    "data": ["1530 62.82 1100 6910200"] * 15,
                }
            }
        }
    }
    with patch("backend.cn_market_intel.urllib.request.urlopen", return_value=_FakeResp(json.dumps(fake_1530).encode())):
        res2 = fetch_cn_intraday_vwap_one("603338.SH", now_cn=cur_cn)
    assert res2["tail_spike_status"] == "UNKNOWN"
    assert res2["coverage_reason"] == "ONLY_POST_CLOSE_BARS"


def test_hrp_single_asset_empty_history_marks_uncalibrated():
    res = compute_hrp_portfolio_weights(["AAPL"], frames={}, market="US")
    assert res["effective_obs_days"] == 0
    assert res["portfolio_vol_eff_ann"] is None
    assert res["vol_calibrated"] is False
    assert res["vol_target_scalar"] is None
    assert res["fallback_used"] is True
    assert "insufficient" in res["fallback_reason"]


def test_valuation_premium_zero_tolerance_and_epistemic_guards():
    # LLY +4.3% premium (pe_discount_pct = -4.3)
    ok_lly, issues_lly = validate_llm_text_against_valuation("低估安全垫，具备中期价值", {"pe_discount_pct": -4.3})
    assert not ok_lly
    # FTNT +47% premium + capital extraction
    ok_ftnt, issues_ftnt = validate_llm_text_against_valuation(
        "低估价值腿，资金从 NET 194倍抽血后往飞塔挪", {"pe_discount_pct": -46.9}
    )
    assert not ok_ftnt
    assert len(issues_ftnt) >= 2
    # MOD unconfirmed M&A pricing
    ok_mod, _ = validate_llm_text_against_valuation("这是产业资本给的报价，已接近并购封顶价", {})
    assert not ok_mod
