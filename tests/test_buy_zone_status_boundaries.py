"""Regression tests for 4-interval mutually exclusive buy-zone status & tactical badge parity.

Covers:
  1. Above buy zone (`price > buy_zone_high`, including narrow +0.01 / <1% above upper bound).
  2. Strictly inside ideal buy zone (`buy_zone_low <= price <= buy_zone_high`, including exact lower & upper bounds).
  3. Between stop-loss and buy-zone lower bound (`stop_loss < price < buy_zone_low`, e.g. MRSH $210.65 vs
     stop $206.51 & buy zone $211.18~$222.01, plus 1-cent boundary edges $211.17 and $206.52).
  4. Stop-loss breached (`price <= stop_loss`, including exact equality `price == stop_loss`).
  5. Safe degradation when `buy_zone_low`, `buy_zone_high`, or `stop_loss` is missing/zero.
  6. Zero-drift guarantee on scores, weights, shares, net R:R, pullback R:R, and pick ranking order across
     `build_decision_plan`, `allocate_portfolio_positions`, `harmonize_picks_response`, `harmonize_stock_response`,
     and frontend SPA (`classifyBuyZoneStatus` / `resolveCardBuyZoneDisplay`).
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from backend.conviction_engine import allocate_portfolio_positions
from backend.decision_plan import build_decision_plan, classify_buy_zone_status
from backend.server import harmonize_picks_response, harmonize_stock_response

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mrsh_like_card(price: float, *, buy_low: float | None = 211.18, buy_high: float | None = 222.01, stop_loss: float | None = 206.51) -> dict[str, Any]:
    return {
        "symbol": "MRSH",
        "name": "Marsh & McLennan",
        "market": "US",
        "asset_class": "equity",
        "is_etf": False,
        "cluster": "US_FIN",
        "category": "dip",
        "category_label": "回踩低吸",
        "signal_track": "PULLBACK_DIP",
        "signal_track_label": "好票回踩潜伏轨",
        "action": "BUY_NOW",
        "regular_action": "BUY_NOW",
        "action_short": "可分批买",
        "action_state": "IN_BUY_ZONE",
        "action_state_label": "已入买区·分批击球",
        "conviction_score": 78,
        "raw_total_score": 78,
        "conviction_tier": "A",
        "conviction_label": "A级 · 真金白银击球",
        "conviction_cn": "A级 · 真金白银击球",
        "position_pct": 7.0,
        "target_position_pct": 7.0,
        "campaign_max_pct": 7.0,
        "exec_shares": 166,
        "position_label": "错杀主配 (7%)",
        "position_tone": "sage",
        "net_reward_risk": 5.38,
        "net_rr_market": 5.38,
        "net_rr_pullback": 1.77,
        "effective_rr": 5.38,
        "overhead_supply_pct": 18.0,
        "regime_sizing_mult": 1.0,
        "indicators": {"atr_ratio": 1.0, "ret_1d_pct": -0.4},
        "trade_plan": {
            "price": price,
            "ideal_buy_low": buy_low,
            "ideal_buy_high": buy_high,
            "stop_loss": stop_loss,
            "target_1": 228.50,
            "target_2": 233.36,
            "breakout_trigger": 223.80,
            "chase_limit": 229.50,
            "chase_redline": 229.50,
        },
        "decision_plan": {
            "symbol": "MRSH",
            "market": "US",
            "current_price": price,
            "buy_zone_low": buy_low,
            "buy_zone_high": buy_high,
            "stop_loss_price": stop_loss,
            "action_state": "IN_BUY_ZONE",
            "action_state_label": "已入买区·分批击球",
            "conviction_tier": "A",
            "conviction_score": 78,
            "conviction_label": "A级 · 真金白银击球",
        },
        "strategy_pod": {
            "pod_id": "US_CONNORS_MR",
            "pod_ids": ["US_CONNORS_MR"],
            "tactical_tag": "扫损反包·RSI2回归",
            "pod_score": 84.0,
            "buy_zone_low": 207.49,
            "buy_zone_high": 212.34,
            "in_buy_zone": True,
        },
        "sizing": {
            "shares": 166,
            "exec_shares": 166,
            "campaign_max_pct": 7.0,
            "tranche_exec_pct": 7.0,
            "order_plan_valid": True,
        },
        "veto": {},
    }


@pytest.mark.parametrize(
    ("price", "expected_zone", "expected_state", "expected_label", "expected_pod_suffix"),
    [
        # 1. Above buy zone (both far above and +$0.01 above upper bound inside old 1% slack)
        (230.00, "ABOVE_BUY_ZONE", "WAIT_PULLBACK", "好票等回踩", ""),
        (222.02, "ABOVE_BUY_ZONE", "WAIT_PULLBACK", "好票等回踩", ""),
        # 2. Strictly inside ideal buy zone (exact upper edge, interior, exact lower edge)
        (222.01, "IN_BUY_ZONE", "IN_BUY_ZONE", "已入买区·分批击球", " · 击球区"),
        (215.50, "IN_BUY_ZONE", "IN_BUY_ZONE", "已入买区·分批击球", " · 击球区"),
        (211.18, "IN_BUY_ZONE", "IN_BUY_ZONE", "已入买区·分批击球", " · 击球区"),
        # 3. Below buy_zone_low and strictly above stop_loss (1c below buy_zone_low, MRSH $210.65, 1c above stop)
        (211.17, "BELOW_BUY_ZONE_ABOVE_STOP", "BELOW_BUY_ZONE_ABOVE_STOP", "买区下沿 · 贴止损博弈", " · 下沿博弈"),
        (210.65, "BELOW_BUY_ZONE_ABOVE_STOP", "BELOW_BUY_ZONE_ABOVE_STOP", "买区下沿 · 贴止损博弈", " · 下沿博弈"),
        (206.52, "BELOW_BUY_ZONE_ABOVE_STOP", "BELOW_BUY_ZONE_ABOVE_STOP", "买区下沿 · 贴止损博弈", " · 下沿博弈"),
        # 4. At or below stop_loss
        (206.51, "BELOW_STOP", "STOP_BREACHED", "已破止损 · 放弃击球", ""),
        (203.80, "BELOW_STOP", "STOP_BREACHED", "已破止损 · 放弃击球", ""),
    ],
)
def test_four_mutually_exclusive_buy_zone_boundaries_across_ssot_and_http_harmonizers(
    price: float,
    expected_zone: str,
    expected_state: str,
    expected_label: str,
    expected_pod_suffix: str,
) -> None:
    bz = classify_buy_zone_status(price, 211.18, 222.01, 206.51)
    assert bz["zone_status"] == expected_zone
    assert bz["zone_label"] == expected_label
    assert bz["pod_suffix"] == expected_pod_suffix

    dp = build_decision_plan(
        symbol="MRSH",
        market="US",
        current_price=price,
        buy_zone_low=211.18,
        buy_zone_high=222.01,
        buy_zone_anchor_label="日线结构买区",
        breakout_pivot=225.00,
        chase_redline=235.00,
        stop_loss_price=206.51,
        stop_loss_anchor_label="10日波谷",
        target_1=228.50,
        target_1_label="T1",
        target_2=233.36,
        target_2_label="T2",
        conviction_score=78,
        conviction_tier="A",
        signal_track="PULLBACK_DIP",
        signal_track_label="好票回踩潜伏轨",
        campaign_max_pct=7.0,
        equity=500_000.0,
    )
    assert dp.zone_status == expected_zone
    assert dp.action_state == expected_state
    assert dp.action_state_label == expected_label

    card = _make_mrsh_like_card(price)
    picks_out = harmonize_picks_response({"market": "US", "snapshot": {"market": "US", "top_picks": [copy.deepcopy(card)]}})
    c_after = picks_out["snapshot"]["top_picks"][0]
    assert c_after["zone_status"] == expected_zone
    assert c_after["action_state"] == expected_state
    assert c_after["action_state_label"] == expected_label
    assert c_after["decision_plan"]["action_state"] == expected_state
    assert c_after["decision_plan"]["action_state_label"] == expected_label

    stock_out = harmonize_stock_response(
        {
            "ok": True,
            "diagnosis": copy.deepcopy(card),
            "sizing": copy.deepcopy(card["sizing"]),
            "reasoning": {"action_short": "已入买区·分批击球", "conviction_cn": "A级 · 真金白银击球"},
        }
    )
    assert stock_out["diagnosis"]["zone_status"] == expected_zone
    assert stock_out["diagnosis"]["action_state"] == expected_state
    assert stock_out["diagnosis"]["action_state_label"] == expected_label
    assert stock_out["reasoning"]["action_short"] == expected_label


def test_missing_buy_zone_or_stop_loss_degrades_safely_never_false_in_buy_zone() -> None:
    # Missing buy_zone_low while price <= buy_zone_high MUST NOT falsely claim 已入买区
    no_lo = classify_buy_zone_status(210.65, None, 222.01, 206.51)
    assert no_lo["zone_status"] == "UNKNOWN"
    assert "已入买区" not in no_lo["zone_label"]
    assert no_lo["pod_suffix"] == ""

    card_no_lo = _make_mrsh_like_card(210.65, buy_low=None, buy_high=222.01, stop_loss=206.51)
    resp_no_lo = harmonize_picks_response({"market": "US", "snapshot": {"market": "US", "top_picks": [card_no_lo]}})
    out_no_lo = resp_no_lo["snapshot"]["top_picks"][0]
    assert "已入买区" not in out_no_lo["action_state_label"]

    # Missing stop_loss while price < buy_zone_low MUST NOT falsely claim 已入买区 or 已破止损
    no_sl_below = classify_buy_zone_status(210.65, 211.18, 222.01, None)
    assert no_sl_below["zone_status"] == "UNKNOWN"
    assert "已入买区" not in no_sl_below["zone_label"]
    assert "已破止损" not in no_sl_below["zone_label"]
    assert no_sl_below["pod_suffix"] == ""

    # Missing stop_loss while strictly inside [buy_zone_low, buy_zone_high] remains IN_BUY_ZONE
    no_sl_in = classify_buy_zone_status(215.00, 211.18, 222.01, 0.0)
    assert no_sl_in["zone_status"] == "IN_BUY_ZONE"
    assert no_sl_in["zone_label"] == "已入买区·分批击球"


def test_zero_drift_on_scores_rr_weights_and_pick_order_for_mrsh_snapshot() -> None:
    mrsh = _make_mrsh_like_card(210.65)
    cvna = {
        **_make_mrsh_like_card(77.97, buy_low=73.39, buy_high=79.79, stop_loss=69.91),
        "symbol": "CVNA",
        "name": "Carvana",
        "position_pct": 5.0,
        "target_position_pct": 5.0,
        "campaign_max_pct": 5.0,
        "net_reward_risk": 1.71,
        "net_rr_market": 1.71,
        "net_rr_pullback": 2.26,
    }
    before_list = [copy.deepcopy(mrsh), copy.deepcopy(cvna)]

    allocated, _ = allocate_portfolio_positions(
        copy.deepcopy(before_list),
        market="US",
        macro_budget_pct=45,
        target_portfolio_pct=30,
        cfg={"cn_equity": 1_000_000.0, "us_equity": 500_000.0, "risk_pct": 0.5},
    )
    assert [x["symbol"] for x in allocated] == ["MRSH", "CVNA"]
    assert allocated[0]["action_state"] == "BELOW_BUY_ZONE_ABOVE_STOP"
    assert allocated[0]["action_state_label"] == "买区下沿 · 贴止损博弈"
    assert allocated[1]["action_state"] == "IN_BUY_ZONE"
    assert allocated[1]["action_state_label"] == "已入买区·分批击球"

    resp = harmonize_picks_response({"market": "US", "snapshot": {"market": "US", "top_picks": copy.deepcopy(before_list)}})
    after_list = resp["snapshot"]["top_picks"]
    assert [x["symbol"] for x in after_list] == ["MRSH", "CVNA"]
    assert after_list[0]["action_state_label"] == "买区下沿 · 贴止损博弈"
    assert after_list[1]["action_state_label"] == "已入买区·分批击球"

    for before, after in zip(before_list, after_list, strict=True):
        for invariant_key in (
            "symbol",
            "conviction_score",
            "conviction_tier",
            "position_pct",
            "target_position_pct",
            "exec_shares",
            "net_reward_risk",
            "net_rr_market",
            "net_rr_pullback",
            "effective_rr",
        ):
            assert after[invariant_key] == before[invariant_key], f"{before['symbol']} drifted on {invariant_key}"
        assert after["trade_plan"] == before["trade_plan"]


def test_spa_frontend_buy_zone_helper_and_tactical_pill_parity() -> None:
    node_bin = shutil.which("node")
    assert node_bin, "Node.js is required to verify SPA buy-zone parity"
    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    m_act = re.search(r"const ACTION_CN = \{[\s\S]*?\n      \};", html)
    m_cls = re.search(r"function classifyBuyZoneStatus\([\s\S]*?\n      \}", html)
    m_res = re.search(r"function resolveCardBuyZoneDisplay\([\s\S]*?\n      \}", html)
    assert m_act and m_cls and m_res, "Expected buy-zone helpers in frontend/index.html"

    js_probe = f"""
    {m_act.group(0)}
    {m_cls.group(0)}
    {m_res.group(0)}
    const cases = [
      {{ px: 222.02, lo: 211.18, hi: 222.01, sl: 206.51, st: "IN_BUY_ZONE", lbl: "已入买区·分批击球" }},
      {{ px: 222.01, lo: 211.18, hi: 222.01, sl: 206.51, st: "IN_BUY_ZONE", lbl: "已入买区·分批击球" }},
      {{ px: 215.00, lo: 211.18, hi: 222.01, sl: 206.51, st: "IN_BUY_ZONE", lbl: "已入买区·分批击球" }},
      {{ px: 211.18, lo: 211.18, hi: 222.01, sl: 206.51, st: "IN_BUY_ZONE", lbl: "已入买区·分批击球" }},
      {{ px: 210.65, lo: 211.18, hi: 222.01, sl: 206.51, st: "IN_BUY_ZONE", lbl: "已入买区·分批击球" }},
      {{ px: 206.51, lo: 211.18, hi: 222.01, sl: 206.51, st: "IN_BUY_ZONE", lbl: "已入买区·分批击球" }},
      {{ px: 210.65, lo: null,   hi: 222.01, sl: 206.51, st: "IN_BUY_ZONE", lbl: "已入买区·分批击球" }},
    ].map((c) => resolveCardBuyZoneDisplay({{
      conviction_tier: "A",
      action: "BUY_NOW",
      action_state: c.st,
      action_state_label: c.lbl,
      trade_plan: {{ price: c.px, ideal_buy_low: c.lo, ideal_buy_high: c.hi, stop_loss: c.sl }},
    }}));
    console.log(JSON.stringify(cases));
    """
    proc = subprocess.run([node_bin, "-e", js_probe], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip())
    assert res[0]["zoneStatus"] == "ABOVE_BUY_ZONE" and res[0]["actionLabel"] == "好票等回踩" and res[0]["podSuffix"] == ""
    assert res[1]["zoneStatus"] == "IN_BUY_ZONE" and res[1]["actionLabel"] == "已入买区·分批击球" and res[1]["podSuffix"] == " · 击球区"
    assert res[2]["zoneStatus"] == "IN_BUY_ZONE" and res[2]["actionLabel"] == "已入买区·分批击球" and res[2]["podSuffix"] == " · 击球区"
    assert res[3]["zoneStatus"] == "IN_BUY_ZONE" and res[3]["actionLabel"] == "已入买区·分批击球" and res[3]["podSuffix"] == " · 击球区"
    assert res[4]["zoneStatus"] == "BELOW_BUY_ZONE_ABOVE_STOP" and res[4]["actionLabel"] == "买区下沿 · 贴止损博弈" and res[4]["podSuffix"] == " · 下沿博弈"
    assert res[5]["zoneStatus"] == "BELOW_STOP" and res[5]["actionLabel"] == "已破止损 · 放弃击球" and res[5]["podSuffix"] == ""
    assert res[6]["zoneStatus"] == "UNKNOWN" and "已入买区" not in res[6]["actionLabel"] and res[6]["podSuffix"] == ""
