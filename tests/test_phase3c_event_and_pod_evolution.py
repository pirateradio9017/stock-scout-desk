"""Phase 3C Non-Vacuous Regression Suite:
1. US trading-day aware earnings blindbox (`T-2 ~ T+1`), PEAD post-T+1 confirmation,
   offline SEC PIT 91-day cycle fallback, and ETF physical exemption.
2. CN 4-in-1 deterministic event minefield (periodic report `T-2~T+1`, unlock tiers,
   `*ST`/delisting/face-value <= 1.50 CNY, loss/plunge earnings forecast) + `>40` cross-period forecast fix.
3. `self_critique_gate` strict multi-pass idempotency (`ohlcv_df` -> `None`, cross-track tag cleanup, zero double deduction).
4. `pick_ledger` causal `ExitContract` settlement (CN T+1 lock, gap-down open slippage, T+0 ETF parity) & Bayesian quotas.
5. CN `NEUTRAL` / `RISK_OFF` anti-white-horse monopoly tactical Pod dynamic seat routing + `COOLDOWN_0` circuit breaker.
"""

from __future__ import annotations

from pathlib import Path
import types
from typing import Any

import numpy as np
import pandas as pd
import pytest

import backend.cn_market_intel as cmi
import backend.conviction_engine as ce
from backend.event_calendar_gate import (
    compute_signed_trading_days_to_event,
    evaluate_event_risk_gate,
    fetch_cn_periodic_report_schedule_map,
    fetch_us_earnings_window_map,
)
from backend.pick_ledger import (
    compute_pod_rolling_attribution,
    get_pod_dynamic_quotas,
    record_daily_picks_to_ledger,
    settle_pick_ledger,
)
from backend.regime_router import evaluate_dual_track_profile, route_dual_track_portfolio
from backend.self_critique_gate import apply_self_critique_gate, compute_overhead_supply_ratio


def _base_equity_card(
    symbol: str,
    *,
    market: str = "US",
    name: str | None = None,
    price: float = 100.0,
    action: str = "BUY_BREAKOUT",
    signal_track: str = "RIGHT_SIDE_LEADER",
    category: str = "leader",
    score: int = 84,
    tier: str = "A",
    pod_id: str = "",
    in_buy_zone: bool = True,
) -> dict[str, Any]:
    card: dict[str, Any] = {
        "symbol": symbol,
        "name": name or symbol,
        "market": market,
        "asset_class": "equity",
        "cluster": "US_SEMI" if market == "US" else "CN_SEMI",
        "action": action,
        "signal_track": signal_track,
        "signal_track_label": "主线进攻突破轨" if signal_track == "RIGHT_SIDE_LEADER" else "好票回踩潜伏轨",
        "category": category,
        "category_label": "右侧主升" if category == "leader" else "强势回踩",
        "tactic": "右侧主升" if category == "leader" else "强势回踩",
        "tactical_tag": "右侧主升" if category == "leader" else "强势回踩",
        "conviction_score": score,
        "raw_total_score": score,
        "conviction_tier": tier,
        "rank_score": float(score),
        "net_reward_risk": 2.2,
        "overhead_supply_pct": 14.0,
        "full_universe_rs_pct_rank": 0.88,
        "liquidity_pct_rank": 0.91,
        "track_a_liquidity_ok": True,
        "avg_dollar_vol_20d_m": 450.0,
        "avg_amount_20d_yi": 18.0,
        "stage": {"code": "STAGE_2_UPTREND", "short_cn": "二阶段主升"},
        "fundamentals": {"grade": "A", "score": 85.0, "metrics": {"roe_pct": 18.0}},
        "valuation": {"quality_grade": "A", "pe_discount_pct": 15.0, "forward_pe": 22.0},
        "veto": {"blacklist_veto": False, "ice_veto": False, "overheat_brake": False},
        "indicators": {
            "close": price,
            "ret_1d_pct": 1.6,
            "ret_5d_pct": 4.2,
            "ret_20d_pct": 9.5,
            "ret_60d_pct": 21.0,
            "dist_high252_pct": -6.0,
            "resid_ir60": 1.25,
            "vol_ratio20": 1.35,
            "clv": 0.65,
            "pos60_pct": 58.0,
            "above_bbi": True,
            "ema10": round(price * 0.985, 3),
            "ema20": round(price * 0.97, 3),
        },
        "trade_plan": {
            "price": price,
            "ideal_buy_low": round(price * 0.98, 3),
            "ideal_buy_high": round(price * 1.01, 3),
            "breakout_trigger": round(price * 1.015, 3),
            "chase_limit": round(price * 1.06, 3),
            "stop_loss": round(price * 0.94, 3),
            "stop_pct_from_now": 6.0,
            "target_1": round(price * 1.09, 3),
            "target_2": round(price * 1.16, 3),
            "atr14": round(price * 0.025, 3),
        },
    }
    if pod_id:
        is_mr = pod_id in {"CN_FREEZE_SURVIVOR", "US_CONNORS_MR"}
        card["strategy_pod"] = {
            "pod_id": pod_id,
            "pod_ids": [pod_id],
            "pod_label": pod_id,
            "tactical_tag": pod_id,
            "track": "MEAN_REVERSION" if is_mr else "OFFENSIVE",
            "pod_score": 88.0,
            "in_buy_zone": in_buy_zone,
            "chase_allowed": not is_mr,
            "exit_contract": {
                "stop_price": round(price * 0.95, 3),
                "stop_rule": "契约止损",
                "target_rule": "EMA10止盈",
                "max_hold_days": 4 if is_mr else 7,
            },
        }
    return card


def test_us_trading_day_earnings_gate_and_pit_91d_fallback(tmp_path: Path) -> None:
    """Test 1: US T-2..T+1 trading-day blindbox, PEAD T+1 confirmation vs knife-catch, 91d PIT fallback & ETF exemption."""
    # 1. Cross-weekend loophole closed: Friday 2026-12-11 -> Tuesday 2026-12-15 is 4 calendar days, but T-2 trading days!
    td_fri_to_tue = compute_signed_trading_days_to_event("2026-12-15", "US", ref_date="2026-12-11")
    assert td_fri_to_tue == 2

    us_map_t2 = {"AVGO": {"earnings_date": "2026-12-15", "time_slot": "BMO", "source": "NASDAQ_PUBLIC_CAL"}}
    c_t2 = _base_equity_card("AVGO", market="US", pod_id="US_VCP_PIVOT")
    ev_t2 = evaluate_event_risk_gate(c_t2, market="US", ref_date="2026-12-11", us_earnings_map=us_map_t2)
    assert ev_t2["gate_action"] == "HARD_VETO"
    assert ev_t2["reason_code"] == "US_EARNINGS_BLINDBOX_T2_T0"
    assert ev_t2["badge_label"] == "财报盲盒 T-2"

    c_t2["event_gate"] = ev_t2
    g_sc, g_tier, _, g_rsns = ce.enforce_hard_risk_gates(c_t2, score=86, category="leader", net_rr=2.3, market="US")
    assert g_tier == "C" and g_sc <= 58
    assert any("财报盲盒 T-2" in r for r in g_rsns)
    crit_t2 = apply_self_critique_gate(c_t2, market="US")
    assert crit_t2["critique_passed"] is False
    assert crit_t2["veto_reason"] == "us_earnings_blindbox_t2_t0"
    assert crit_t2["strategy_pod"] is None

    # 2. T+1 post-earnings (Thursday 2026-12-10 earnings evaluated on Friday 2026-12-11 -> td_delta == -1)
    assert compute_signed_trading_days_to_event("2026-12-10", "US", ref_date="2026-12-11") == -1
    us_map_t1 = {"ADBE": {"earnings_date": "2026-12-10", "time_slot": "AMC", "source": "NASDAQ_PUBLIC_CAL"}}

    # 2a. Weak low-volume red candle on T+1 -> HARD_VETO
    c_t1_weak = _base_equity_card("ADBE", market="US", action="BUY_NOW")
    c_t1_weak["indicators"].update({"open": 102.0, "close": 98.5, "ret_1d_pct": -2.1, "clv": 0.22, "vol_ratio20": 1.1})
    ev_t1_weak = evaluate_event_risk_gate(c_t1_weak, market="US", ref_date="2026-12-11", us_earnings_map=us_map_t1)
    assert ev_t1_weak["gate_action"] == "HARD_VETO"
    assert ev_t1_weak["reason_code"] == "US_EARNINGS_POST_T1_UNCONFIRMED"

    # 2b. Confirmed high-volume strong close PEAD on T+1 -> DOWNGRADE_CHASE (blocks BUY_BREAKOUT, preserves in-zone BUY_NOW)
    c_t1_brk = _base_equity_card("ADBE", market="US", action="BUY_BREAKOUT", pod_id="US_VCP_PIVOT")
    c_t1_brk["indicators"].update({"open": 103.0, "close": 106.5, "ret_1d_pct": 5.8, "clv": 0.84, "vol_ratio20": 2.4})
    c_t1_brk["trade_plan"]["price"] = 106.5
    ev_t1_ok = evaluate_event_risk_gate(c_t1_brk, market="US", ref_date="2026-12-11", us_earnings_map=us_map_t1)
    assert ev_t1_ok["gate_action"] == "DOWNGRADE_CHASE"
    assert ev_t1_ok["reason_code"] == "US_EARNINGS_POST_T1_NO_CHASE"
    c_t1_brk["event_gate"] = ev_t1_ok
    crit_brk = apply_self_critique_gate(c_t1_brk, market="US")
    assert crit_brk["critique_passed"] is True
    assert crit_brk["action"] == "WAIT_PULLBACK"
    assert crit_brk["signal_track"] == "PULLBACK_DIP"
    assert crit_brk["conviction_tier"] == "B"

    c_t1_pead = _base_equity_card("ADBE", market="US", action="BUY_NOW", pod_id="US_PEAD_AVWAP", in_buy_zone=True)
    c_t1_pead["indicators"].update({"open": 98.5, "close": 100.0, "ret_1d_pct": 4.2, "clv": 0.78, "vol_ratio20": 2.1})
    c_t1_pead["event_gate"] = ev_t1_ok
    crit_pead = apply_self_critique_gate(c_t1_pead, market="US")
    assert crit_pead["action"] == "BUY_NOW"
    assert crit_pead["signal_track"] == "PULLBACK_DIP"
    assert crit_pead["conviction_tier"] == "B"
    assert isinstance(crit_pead["strategy_pod"], dict)
    assert crit_pead["strategy_pod"]["pod_id"] == "US_PEAD_AVWAP"
    assert crit_pead["strategy_pod"]["chase_allowed"] is False

    # 3. Offline Layer 3 SEC PIT 91-day cycle fallback (no network, no external calendar)
    empty_map = fetch_us_earnings_window_map(["CRM"], ref_date="2026-12-11", allow_network=False, cache_path=tmp_path / "cal.json")
    assert empty_map == {}
    c_pit = _base_equity_card("CRM", market="US", action="BUY_BREAKOUT")
    c_pit["fundamentals"]["last_earnings_date"] = "2026-09-11"  # exactly 91 days before 2026-12-11
    ev_pit = evaluate_event_risk_gate(c_pit, market="US", ref_date="2026-12-11", us_earnings_map=empty_map)
    assert ev_pit["gate_action"] == "DOWNGRADE_CHASE"
    assert ev_pit["source"] == "SEC_PIT_91D_CYCLE_EST"
    assert ev_pit["estimated_quarterly_window"] is True
    c_pit["event_gate"] = ev_pit
    dt_pit = evaluate_dual_track_profile(c_pit, market="US", regime_state="RISK_ON", rs_pct_rank=0.90)
    assert dt_pit["track_a_eligible"] is False

    # 4. US broad & sector ETFs physically exempt
    for etf_sym in ("QQQ", "SMH"):
        etf_card = {
            "symbol": etf_sym,
            "market": "US",
            "asset_class": "etf",
            "event_risk": {"next_earnings_date": "2026-12-11", "days_to_earnings": 0},
        }
        ev_etf = evaluate_event_risk_gate(
            etf_card,
            market="US",
            ref_date="2026-12-11",
            us_earnings_map={etf_sym: {"earnings_date": "2026-12-11"}},
        )
        assert ev_etf["gate_action"] == "PASS"
        assert ev_etf["exempt"] is True


def test_cn_four_in_one_event_minefield_and_forecast_no_early_break(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test 2: CN periodic report T-1 blindbox vs forecast cushion, unlock tiers, *ST/face-value D-lock, loss forecast & >40 rows fix."""
    assert fetch_cn_periodic_report_schedule_map(ref_date="2026-04-23", allow_network=False, cache_path=tmp_path / "cn_cal.json") == {}

    # 1. Periodic report appointment T-1 (Thursday 2026-04-23 -> Friday 2026-04-24)
    cn_rep_map = {"600123": "2026-04-24"}
    c_rep_blind = _base_equity_card("600123.SH", market="CN", name="测试股份", pod_id="CN_LOCK_LEFT_PEAK")
    ev_blind = evaluate_event_risk_gate(c_rep_blind, market="CN", ref_date="2026-04-23", cn_report_map=cn_rep_map)
    assert ev_blind["td_delta"] == 1
    assert ev_blind["gate_action"] == "HARD_VETO"
    assert ev_blind["reason_code"] == "CN_REPORT_BLINDBOX_T2_T1"

    c_rep_cushioned = _base_equity_card("600123.SH", market="CN", name="测试股份", action="BUY_BREAKOUT", pod_id="CN_LOCK_LEFT_PEAK")
    c_rep_cushioned["cn_event_risk"] = {
        "earnings_forecast": {"forecast_type": "预增", "chg_pct": 55.0, "positive": True, "negative": False}
    }
    ev_cush = evaluate_event_risk_gate(c_rep_cushioned, market="CN", ref_date="2026-04-23", cn_report_map=cn_rep_map)
    assert ev_cush["gate_action"] == "DOWNGRADE_CHASE"
    assert ev_cush["reason_code"] == "CN_REPORT_WINDOW_DOWNGRADE"
    c_rep_cushioned["event_gate"] = ev_cush
    crit_cush = apply_self_critique_gate(c_rep_cushioned, market="CN")
    assert crit_cush["critique_passed"] is True
    assert crit_cush["action"] == "WAIT_PULLBACK"
    assert crit_cush["signal_track"] == "PULLBACK_DIP"
    assert crit_cush["conviction_tier"] == "B"
    assert crit_cush["strategy_pod"] is None

    # 2. Restricted share unlock: 15d 6.0% -> HARD_VETO; 30d 4.5% -> DOWNGRADE_CHASE
    c_un_hard = _base_equity_card("600200.SH", market="CN")
    c_un_hard["cn_event_risk"] = {"unlock": {"unlock_date": "2026-05-03", "float_ratio_pct": 6.0, "unlock_value_yi": 8.0}}
    ev_un_hard = evaluate_event_risk_gate(c_un_hard, market="CN", ref_date="2026-04-23")
    assert ev_un_hard["gate_action"] == "HARD_VETO"
    assert ev_un_hard["reason_code"] == "CN_MAJOR_UNLOCK_VETO"

    c_un_soft = _base_equity_card("600201.SH", market="CN", action="BUY_BREAKOUT")
    c_un_soft["cn_event_risk"] = {"unlock": {"unlock_date": "2026-05-21", "float_ratio_pct": 4.5, "unlock_value_yi": 5.0}}
    ev_un_soft = evaluate_event_risk_gate(c_un_soft, market="CN", ref_date="2026-04-23")
    assert ev_un_soft["gate_action"] == "DOWNGRADE_CHASE"
    assert ev_un_soft["reason_code"] == "CN_UNLOCK_CHASE_DOWNGRADE"
    c_un_soft["event_gate"] = ev_un_soft
    assert evaluate_dual_track_profile(c_un_soft, market="CN", regime_state="RISK_ON")["track_a_eligible"] is False

    # 3. *ST / Delisting notice / close=1.35 CNY face-value danger -> HARD_VETO + direct D-tier lock
    for bad_nm, bad_px, bad_notice in (
        ("*ST高危", 12.0, []),
        ("问题实业", 8.5, [{"date": "2026-04-20", "title": "关于收到证监会立案调查通知书的公告"}]),
        ("低价边缘", 1.35, []),
    ):
        c_st = _base_equity_card("600399.SH", market="CN", name=bad_nm, price=bad_px)
        c_st["cn_event_risk"] = {"notices": bad_notice}
        ev_st = evaluate_event_risk_gate(c_st, market="CN", ref_date="2026-04-23")
        assert ev_st["gate_action"] == "HARD_VETO"
        assert ev_st["reason_code"] == "CN_ST_DELIST_VETO"
        assert ev_st["lock_d_tier"] is True
        c_st["event_gate"] = ev_st
        sc_d, tier_d, _, _ = ce.enforce_hard_risk_gates(c_st, score=82, category="leader", net_rr=2.0, market="CN")
        assert tier_d == "D" and sc_d <= 39
        crit_st = apply_self_critique_gate(c_st, market="CN")
        assert crit_st["conviction_tier"] == "D"
        assert crit_st["action"] == "AVOID_EXIT"
        assert crit_st["category"] == "avoid"

    # CN ETF at 1.35 CNY is physically exempt from face-value equity delisting rule
    etf_cn = {"symbol": "159915.SZ", "name": "创业板ETF", "market": "CN", "asset_class": "etf", "trade_plan": {"price": 1.35}}
    assert evaluate_event_risk_gate(etf_cn, market="CN", ref_date="2026-04-23")["exempt"] is True

    # 4. Earnings forecast loss (`首亏`) & plunge (`预减 -60%`) -> HARD_VETO
    for ftype, chg in (("首亏", -120.0), ("预减", -60.0)):
        c_fc = _base_equity_card("600400.SH", market="CN")
        c_fc["cn_event_risk"] = {"earnings_forecast": {"forecast_type": ftype, "chg_pct": chg, "negative": True}}
        ev_fc = evaluate_event_risk_gate(c_fc, market="CN", ref_date="2026-04-23")
        assert ev_fc["gate_action"] == "HARD_VETO"
        assert ev_fc["reason_code"] == "CN_LOSS_FORECAST_VETO"

    # 5. `_fetch_cn_earnings_forecast_map` regression: >40 rows in first period MUST NOT skip older-period loss warnings
    call_idx = {"n": 0}

    def _fake_yjyg(date: str) -> pd.DataFrame:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return pd.DataFrame(
                [
                    {
                        "股票代码": f"60{i:04d}",
                        "预告类型": "预增",
                        "预测指标": "归属于上市公司股东的净利润",
                        "业绩变动幅度": 35.0,
                        "公告日期": "2026-10-15",
                    }
                    for i in range(1, 56)
                ]
            )
        return pd.DataFrame(
            [
                {
                    "股票代码": "600001",  # already in newer period -> must NOT overwrite
                    "预告类型": "首亏",
                    "预测指标": "归属于上市公司股东的净利润",
                    "业绩变动幅度": -150.0,
                    "公告日期": "2026-07-15",
                },
                {
                    "股票代码": "600888",  # only in second period -> MUST be retained (>40 total!)
                    "预告类型": "首亏",
                    "预测指标": "归属于上市公司股东的净利润",
                    "业绩变动幅度": -180.0,
                    "公告日期": "2026-08-20",
                },
            ]
        )

    fake_ak = types.SimpleNamespace(stock_yjyg_em=_fake_yjyg)
    monkeypatch.setitem(__import__("sys").modules, "akshare", fake_ak)
    monkeypatch.setattr(cmi, "_FORECAST_MEM", None)
    fc_map = cmi._fetch_cn_earnings_forecast_map()
    assert len(fc_map) == 56
    assert fc_map["600001"]["forecast_type"] == "预增"
    assert fc_map["600888"]["forecast_type"] == "首亏"
    monkeypatch.setattr(cmi, "_FORECAST_MEM", None)


def test_self_critique_gate_strict_multi_pass_idempotency() -> None:
    """Test 3: Multi-pass (`ohlcv_df` -> router track flip -> `ohlcv_df=None` x2) produces zero duplicate families or double deductions."""
    n_bars = 80
    closes = np.full(n_bars, 100.0, dtype=float)
    highs = np.full(n_bars, 101.0, dtype=float)
    lows = np.full(n_bars, 99.0, dtype=float)
    vols = np.full(n_bars, 1_000_000.0, dtype=float)
    # Place heavy trapped volume inside `[1.03*close, 1.18*close]` (`tp ~ 110`) on 14 recent-ish bars -> `0.60 <= osr < 0.85`
    closes[45:61] = 110.0
    highs[45:61] = 111.0
    lows[45:61] = 109.0
    vols[45:61] = 1_150_000.0
    # Last bar volume `1.42x` prior 20-bar mean (differs from `ind.vol_ratio20` missing -> fallback `1.0` without persisted `bar_vol_ratio20`)
    vols[-21:-1] = 1_000_000.0
    vols[-1] = 1_420_000.0
    df = pd.DataFrame({"high": highs, "low": lows, "close": closes, "volume": vols})
    osr_v = compute_overhead_supply_ratio(df, is_etf=False)
    assert 0.60 <= osr_v < 0.85

    raw_card = _base_equity_card(
        "000333.SZ",
        market="CN",
        name="美的集团",
        price=100.0,
        action="BUY_NOW",
        signal_track="PULLBACK_DIP",
        category="ignition",
        score=84,
        tier="A",
    )
    raw_card["indicators"].pop("vol_ratio20", None)
    raw_card["indicators"]["pos60_pct"] = 91.0
    raw_card["indicators"]["dist_high252_pct"] = -6.5
    raw_card["category_label"] = "底部启动"
    raw_card["tactic"] = "底部启动"
    raw_card["tactical_tag"] = "底部启动"
    raw_card["why_now"] = "主线共振，底部放量点火确立"
    raw_card["bottom_vol_ignition"] = True

    pass1 = apply_self_critique_gate(raw_card, ohlcv_df=df, market="CN")
    assert pass1["conviction_tier"] == "B"
    assert pass1["conviction_score"] < 84
    score_after_pass1 = pass1["conviction_score"]
    assert pass1["bar_vol_ratio20"] == pytest.approx(1.42, abs=0.01)

    # Simulate router flipping track to RIGHT_SIDE_LEADER before Pass 2 (`ohlcv_df=None`)
    routed_card = dict(pass1)
    routed_card["signal_track"] = "RIGHT_SIDE_LEADER"
    routed_card["signal_track_label"] = "主线进攻突破轨"

    pass2 = apply_self_critique_gate(routed_card, ohlcv_df=None, market="CN")
    pass3 = apply_self_critique_gate(pass2, ohlcv_df=None, market="CN")

    assert pass2 == pass3
    assert pass2["conviction_score"] == score_after_pass1
    assert pass2["conviction_tier"] == "B"
    adjs = pass2["critique_adjustments"]
    prefixes = [a.split("(", 1)[0] for a in adjs]
    assert len(prefixes) == len(set(prefixes))
    # Gate 0B downgrades high-OSR (<1.8x vol) RIGHT_SIDE_LEADER back to PULLBACK_DIP -> zero leader-only stale tags
    assert pass2["signal_track"] == "PULLBACK_DIP"
    assert not any("高位博弈" in a or "右侧主升" in a for a in adjs)
    assert sum(1 for a in adjs if a.startswith("high_osr_")) == 1
    assert sum(1 for a in adjs if a.startswith("pullback_high_osr_penalty")) == 1


def test_pick_ledger_causal_exit_contract_t1_slippage_and_bayesian_quotas(tmp_path: Path) -> None:
    """Test 4: CN T+1 day-0 lock vs US/CN-T+0 day-0 stop, gap-down open slippage, cold-start prior & streak quotas."""
    dates = [f"2026-11-{d:02d}" for d in (2, 3, 4, 5, 6, 9, 10, 11)]
    # Signal bar is 2026-11-02 (`close=100`). Entry bar `k=0` is 2026-11-03 (`open=100, low=94.0` < `stop=96.0`, `close=95.5`).
    # Next bar `k=1` is 2026-11-04 (`open=91.0` gap down below `stop=96.0`, `high=92.5, low=90.5, close=92.0`).
    bars = pd.DataFrame(
        {
            "date_str": dates,
            "open": [99.0, 100.0, 91.0, 92.0, 93.0, 93.5, 94.0, 94.5],
            "high": [101.0, 101.0, 92.5, 93.0, 94.0, 94.5, 95.0, 95.5],
            "low": [98.5, 94.0, 90.5, 91.5, 92.0, 92.5, 93.0, 93.5],
            "close": [100.0, 95.5, 92.0, 92.5, 93.5, 94.0, 94.5, 95.0],
            "volume": [1_000_000.0] * len(dates),
        }
    )
    bench_bars = pd.DataFrame(
        {
            "date_str": dates,
            "open": [100.0] * len(dates),
            "high": [101.0] * len(dates),
            "low": [99.0] * len(dates),
            "close": [100.0] * len(dates),
            "volume": [5_000_000.0] * len(dates),
        }
    )

    cn_ledger = tmp_path / "cn_ledger.jsonl"
    cn_snap = {
        "market": "CN",
        "date": "2026-11-02",
        "generated_at": "2026-11-02 15:10:00 UTC+8",
        "regime": {"regime": "SELECTIVE", "regime_state": "NEUTRAL", "score": 52.0},
        "top_picks": [
            {
                "symbol": "600519.SH",
                "name": "贵州茅台",
                "asset_class": "equity",
                "as_of_date": "2026-11-02",
                "signal_track": "PULLBACK_DIP",
                "osr": 0.25,
                "conviction_tier": "B",
                "conviction_score": 72,
                "target_position_pct": 8.0,
                "sizing": {"shares": 100},
                "trade_plan": {"price": 100.0, "stop_loss": 96.0, "target_1": 108.0, "target_2": 114.0},
                "strategy_pod": {
                    "pod_id": "CN_FREEZE_SURVIVOR",
                    "pod_ids": ["CN_FREEZE_SURVIVOR"],
                    "exit_contract": {"stop_price": 96.0, "target_rule": "EMA10", "max_hold_days": 4},
                },
            },
            {
                "symbol": "518880.SH",
                "name": "黄金ETF",
                "asset_class": "etf",
                "as_of_date": "2026-11-02",
                "signal_track": "DEFENSIVE_HEDGE",
                "category": "hedge",
                "conviction_tier": "B",
                "conviction_score": 70,
                "target_position_pct": 8.0,
                "sizing": {"shares": 1000},
                "trade_plan": {"price": 100.0, "stop_loss": 96.0, "target_1": 108.0, "target_2": 112.0},
            },
        ],
    }
    assert record_daily_picks_to_ledger(cn_snap, ledger_path=cn_ledger) == 2
    cn_settled = settle_pick_ledger(
        "CN",
        frames={"600519.SH": bars, "518880.SH": bars, "510300.SH": bench_bars},
        ledger_path=cn_ledger,
    )
    recs_cn = {r["symbol"]: r for r in cn_settled["recent_records"]}
    # 600519.SH is T+1 locked on k=0 -> MUST exit on k=1 at gap-down open 91.0 (~ -9.18% after fees), NOT at 96.0!
    r_stock = recs_cn["600519.SH"]
    assert r_stock["pod_id"] == "CN_FREEZE_SURVIVOR"
    assert r_stock["regime_state"] == "NEUTRAL"
    assert r_stock["contract_exit_reason"] == "STOP_HIT"
    assert r_stock["contract_hold_days"] == 1
    assert -9.5 <= float(r_stock["contract_ret_pct"]) <= -9.0

    # 518880.SH is CN Gold ETF (T+0) -> exits same day k=0 at stop 96.0 (~ -4.1% after ETF fees)
    r_t0_etf = recs_cn["518880.SH"]
    assert r_t0_etf["contract_exit_reason"] == "STOP_HIT"
    assert r_t0_etf["contract_hold_days"] == 0
    assert -4.4 <= float(r_t0_etf["contract_ret_pct"]) <= -3.9

    # US equity is also T+0 -> exits same day k=0 at stop 96.0
    us_ledger = tmp_path / "us_ledger.jsonl"
    us_snap = {
        "market": "US",
        "date": "2026-11-02",
        "generated_at": "2026-11-03 05:10:00 UTC+8",
        "regime": {"regime": "RISK_ON", "regime_state": "RISK_ON", "score": 74.0},
        "top_picks": [
            {
                "symbol": "NVDA",
                "name": "NVIDIA",
                "asset_class": "equity",
                "as_of_date": "2026-11-02",
                "conviction_tier": "A",
                "conviction_score": 82,
                "target_position_pct": 10.0,
                "sizing": {"shares": 50},
                "trade_plan": {"price": 100.0, "stop_loss": 96.0, "target_1": 110.0, "target_2": 116.0},
                "strategy_pod": {"pod_id": "US_VCP_PIVOT", "pod_ids": ["US_VCP_PIVOT"]},
            }
        ],
    }
    record_daily_picks_to_ledger(us_snap, ledger_path=us_ledger)
    us_settled = settle_pick_ledger("US", frames={"NVDA": bars, "SPY": bench_bars}, ledger_path=us_ledger)
    r_us = us_settled["recent_records"][0]
    assert r_us["contract_exit_reason"] == "STOP_HIT"
    assert r_us["contract_hold_days"] == 0
    assert -4.3 <= float(r_us["contract_ret_pct"]) <= -4.0

    # Cold start (0~1 records) -> PRIOR_NEUTRAL (never deadlocked)
    q_cold = get_pod_dynamic_quotas(
        "CN",
        "NEUTRAL",
        ledger_path=cn_ledger,
        frames={"600519.SH": bars, "518880.SH": bars, "510300.SH": bench_bars},
    )
    assert q_cold["CN_FREEZE_SURVIVOR"]["quota_action"] == "PRIOR_NEUTRAL"
    assert q_cold["CN_FREEZE_SURVIVOR"]["min_seats"] == 1
    assert q_cold["CN_FREEZE_SURVIVOR"]["max_seats"] == 2

    # 4 consecutive stop-loss trades -> COOLDOWN_0 (`min_seats=0, max_seats=0`)
    loss_rows = [
        {
            "market": "CN",
            "symbol": f"60000{i}.SH",
            "entry_date": f"2026-11-0{i}",
            "pod_id": "CN_FREEZE_SURVIVOR",
            "regime_state": "NEUTRAL",
            "contract_ret_pct": -4.5,
            "contract_exit_reason": "STOP_HIT",
        }
        for i in range(1, 5)
    ]
    attr_loss = compute_pod_rolling_attribution(loss_rows, market="CN")
    q_loss = attr_loss["by_pod_regime"]["CN_FREEZE_SURVIVOR"]["NEUTRAL"]
    assert q_loss["quota_action"] == "COOLDOWN_0"
    assert q_loss["loss_streak"] == 4
    assert q_loss["min_seats"] == 0
    assert q_loss["max_seats"] == 0
    assert q_loss["score_tilt"] < 0.0

    # 4 consecutive target-hit wins -> EXPANDED (`min_seats=2, max_seats=3, score_tilt > 0`)
    win_rows = [
        {
            "market": "CN",
            "symbol": f"60010{i}.SH",
            "entry_date": f"2026-11-0{i}",
            "pod_id": "CN_FREEZE_SURVIVOR",
            "regime_state": "NEUTRAL",
            "contract_ret_pct": 6.8,
            "contract_exit_reason": "TARGET_HIT",
        }
        for i in range(1, 5)
    ]
    attr_win = compute_pod_rolling_attribution(win_rows, market="CN")
    q_win = attr_win["by_pod_regime"]["CN_FREEZE_SURVIVOR"]["NEUTRAL"]
    assert q_win["quota_action"] == "EXPANDED"
    assert q_win["win_streak"] == 4
    assert q_win["min_seats"] == 2
    assert q_win["max_seats"] == 3
    assert q_win["score_tilt"] > 0.0


def test_cn_neutral_and_risk_off_anti_white_horse_monopoly_routing() -> None:
    """Test 5: CN NEUTRAL & RISK_OFF reserve >=2 seats for clean CN_FREEZE_SURVIVOR against 6 mega-cap white horses, and shrink to 0 on COOLDOWN_0."""
    white_horses: list[dict[str, Any]] = []
    for idx in range(1, 7):
        wh = _base_equity_card(
            f"60090{idx}.SH",
            market="CN",
            name=f"千亿白马{idx}",
            action="BUY_NOW",
            signal_track="PULLBACK_DIP",
            category="dip",
            score=82,
            tier="A",
        )
        wh["cluster"] = f"CN_WH_{idx}"
        wh["osr"] = 0.22
        # Block Track A (dist_high252 = -24%) while boosting Track B score (~84) via EMA20 touch + low PE discount
        wh["indicators"].update({"dist_high252_pct": -24.0, "ret_60d_pct": -2.0, "ema20": 100.5})
        wh["valuation"] = {"quality_grade": "A", "pe_discount_pct": 22.0, "forward_pe": 12.0}
        wh["visibility_boost"] = 6.0
        wh["quant_signals"] = {"avwap_sweet_spot": True}
        # Mirror production `_enrich_pick_item` pre-allocation state (`exec_shares=0`, `sizing.shares>0`)
        wh["exec_shares"] = 0
        wh["executable_position_pct"] = 0.0
        wh["decision_plan"] = {"exec_shares": 0}
        wh["sizing"] = {"shares": 300}
        white_horses.append(wh)

    freeze_pods: list[dict[str, Any]] = []
    for idx in range(1, 4):
        fp = _base_equity_card(
            f"00250{idx}.SZ",
            market="CN",
            name=f"冰点活口{idx}",
            action="BUY_NOW",
            signal_track="PULLBACK_DIP",
            category="dip",
            score=69,
            tier="B",
            pod_id="CN_FREEZE_SURVIVOR",
        )
        fp["cluster"] = f"CN_FRZ_{idx}"
        fp["osr"] = 0.38
        fp["indicators"].update({"dist_high252_pct": -25.0, "ret_60d_pct": -4.0, "ema20": 106.0})
        fp["valuation"] = {"quality_grade": "B", "pe_discount_pct": 2.0, "forward_pe": 28.0}
        fp["exec_shares"] = 0
        fp["executable_position_pct"] = 0.0
        fp["decision_plan"] = {"exec_shares": 0}
        # WAIT_PULLBACK cards in `_enrich_pick_item` legitimately have `sizing.shares == 0` pre-allocation
        fp["action"] = "WAIT_PULLBACK"
        fp["sizing"] = {"shares": 0}
        freeze_pods.append(fp)

    pool = white_horses + freeze_pods

    # 1. Under PRIOR_NEUTRAL / BASELINE_ACTIVE, both CN NEUTRAL and CN RISK_OFF guarantee >= 2 CN_FREEZE_SURVIVOR seats
    for reg_st in ("NEUTRAL", "RISK_OFF"):
        routed, meta = route_dual_track_portfolio(
            pool,
            market="CN",
            regime_result={"regime_state": reg_st},
            max_picks=6,
            pod_quotas={
                "CN_FREEZE_SURVIVOR": {
                    "quota_action": "BASELINE_ACTIVE",
                    "min_seats": 1,
                    "max_seats": 2,
                    "score_tilt": 0.0,
                }
            },
        )
        pod_hits = [x for x in routed if (x.get("strategy_pod") or {}).get("pod_id") == "CN_FREEZE_SURVIVOR"]
        assert len(pod_hits) >= 2, f"Expected >=2 CN_FREEZE_SURVIVOR seats in CN {reg_st}, got {len(pod_hits)}"
        assert meta["pod_quota_routing"]["pod_floor_target"] >= 2
        assert meta["pod_quota_routing"]["picked_by_pod"].get("CN_FREEZE_SURVIVOR", 0) >= 2

    # 2. When ledger puts CN_FREEZE_SURVIVOR into COOLDOWN_0, router shrinks its seats to 0 and returns seats to white horses
    cooldown_quotas = {
        "CN_FREEZE_SURVIVOR": {
            "quota_action": "COOLDOWN_0",
            "min_seats": 0,
            "max_seats": 0,
            "loss_streak": 5,
            "a_tier_82_exception_seats": 0,
            "score_tilt": -6.0,
        }
    }
    for reg_st in ("NEUTRAL", "RISK_OFF"):
        routed_cd, meta_cd = route_dual_track_portfolio(
            pool,
            market="CN",
            regime_result={"regime_state": reg_st},
            max_picks=6,
            pod_quotas=cooldown_quotas,
        )
        pod_hits_cd = [x for x in routed_cd if (x.get("strategy_pod") or {}).get("pod_id") == "CN_FREEZE_SURVIVOR"]
        assert len(pod_hits_cd) == 0
        assert len(routed_cd) == 6
        assert all(x["symbol"].startswith("60090") for x in routed_cd)
        assert meta_cd["pod_quota_routing"]["picked_by_pod"].get("CN_FREEZE_SURVIVOR", 0) == 0


def test_e2e_run_daily_picks_cn_neutral_freeze_survivor_full_funnel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Test 6 (Full Entrypoint E2E): Real `run_daily_picks("CN", top_n=6, live=False, apply_hysteresis=False)`
    in weak CN NEUTRAL tape (6 low-PE above-BBI mega-cap white horses + 3 below-BBI above-MA60 CN_FREEZE_SURVIVORs)
    proves all 4 upstream choke points are open end-to-end (`pod_floor_target >= 2`, `top_picks_pod_hits >= 2`)."""
    import backend.picks_engine as pe
    import scripts.scan_picks as scan_picks_mod
    from backend.holding_lifecycle import classify_asset_track

    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "PICKS_DIR", tmp_path / "daily_picks")
    monkeypatch.setattr(pe, "SCHEDULE_CONFIG_PATH", tmp_path / "schedule_config.json")
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    monkeypatch.setenv("SCOUT_NO_LEDGER_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_BRIDGE_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_CACHE_WRITE", "1")

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-10-15", periods=170)]
    n_bars = len(dates)

    def _df_from_ohlcv(
        o_arr: np.ndarray,
        h_arr: np.ndarray,
        l_arr: np.ndarray,
        c_arr: np.ndarray,
        amt_arr: np.ndarray,
    ) -> pd.DataFrame:
        v_arr = np.maximum(1000.0, amt_arr / np.maximum(c_arr, 0.01))
        return pd.DataFrame(
            {
                "date_str": dates,
                "open": np.round(o_arr, 4),
                "high": np.round(h_arr, 4),
                "low": np.round(l_arr, 4),
                "close": np.round(c_arr, 4),
                "raw_close": np.round(c_arr, 4),
                "volume": np.round(v_arr, 1),
                "amount": np.round(amt_arr, 2),
            }
        )

    def _make_weak_index_df(px0: float, *, pull_5d: float = -0.022, seed: int = 11) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        # Steady rise over 158 bars so EMA20 > EMA60, then 11-bar soft pullback so close < EMA20 & 5d/10d ret <= -2.0%
        c = np.empty(n_bars, dtype=float)
        c[0] = px0
        for i in range(1, n_bars - 11):
            c[i] = c[i - 1] * (1.0 + 0.0011 + rng.normal(0.0, 0.003))
        for i in range(n_bars - 11, n_bars - 5):
            c[i] = c[i - 1] * (1.0 - 0.0022)
        step5 = (1.0 + pull_5d) ** (1.0 / 5.0)
        for i in range(n_bars - 5, n_bars):
            c[i] = c[i - 1] * step5
        o = c * (1.0 + rng.normal(0.0, 0.0015, size=n_bars))
        h = np.maximum(o, c) * 1.004
        low = np.minimum(o, c) * 0.996
        amt = np.full(n_bars, 4.2e9, dtype=float)
        return _df_from_ohlcv(o, h, low, c, amt)

    def _make_white_horse_df(px0: float, *, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        # Prior high 145 bars ago -> dist_high252 ~ -22% (Track B dip, not Track A breakout);
        # low amplitude (~1.3% < 2.8%) & standing cleanly above BBI / EMA20!
        c = np.empty(n_bars, dtype=float)
        c[:25] = px0 * 1.30
        c[25:80] = np.linspace(px0 * 1.28, px0 * 0.94, 55)
        for i in range(80, n_bars):
            c[i] = c[i - 1] * (1.0 + 0.0010 + rng.normal(0.0, 0.0022))
        o = c * 0.998
        h = np.maximum(o, c) * 1.005
        low = np.minimum(o, c) * 0.994
        amt = np.full(n_bars, 3.6e9, dtype=float)
        return _df_from_ohlcv(o, h, low, c, amt)

    def _make_freeze_survivor_df(
        px0: float,
        *,
        last_ret_pct: float,
        high_osr_band: bool = False,
        seed: int,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        # Healthy medium-term uptrend (0.72*px0 -> 1.025*px0 so MA60 & MA120 slope UP, stage != STAGE_4_DOWNTREND),
        # followed by a 10-bar pullback to 0.920*px0 and [-1] rebound (`above_bbi == False`, holding above MA60!).
        c = np.empty(n_bars, dtype=float)
        c[:154] = np.linspace(px0 * 0.72, px0 * 0.935, 154)
        c[154:159] = np.array([0.975, 1.000, 1.020, 1.022, 1.010]) * px0
        c[159 : n_bars - 1] = np.array([1.005, 1.000, 0.995, 0.988, 0.980, 0.970, 0.956, 0.934, 0.908, 0.885]) * px0
        c[-1] = c[-2] * (1.0 + last_ret_pct / 100.0)

        o = c * (1.0 + rng.normal(0.0, 0.003, size=n_bars))
        o[n_bars - 6 : n_bars - 1] = c[n_bars - 6 : n_bars - 1] * 1.012
        o[-1] = c[-2] * 0.996

        # Ensure >= 3.4% daily amplitude across trailing 20 bars while keeping pos60_pct <= 58%
        h = np.maximum(o, c) * 1.020
        low = np.minimum(o, c) * 0.979
        low[-2] = c[-2] * 0.968
        low[-1] = min(o[-1], c[-2] * 0.972)
        h[-1] = c[-1] * 1.003

        amt = np.full(n_bars, 8.5e9, dtype=float)
        if high_osr_band:
            # Heavy volume on the prior overhead peak [154:163] -> OSR lands cleanly in [0.60, 0.85)
            amt[154:163] = 10.2e9
        else:
            # Light volume on the prior peak [154:165] -> clean OSR (< 0.45) while 20d avg amt (>5e9) > white horses (3.6e9)
            amt[154:165] = 4.4e9
        # Shrunk volume on [-4:-1], then ~1.30x rebound volume on [-1] (thrust ma5/ma20 < 1.35)
        amt[-4:-1] = 4.2e9
        amt[-1] = 8.2e9
        return _df_from_ohlcv(o, h, low, c, amt)

    def _make_weak_laggard_df(px0: float, *, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        c = px0 * np.exp(np.cumsum(rng.normal(-0.0012, 0.009, size=n_bars)))
        o = c * 1.003
        h = np.maximum(o, c) * 1.010
        low = np.minimum(o, c) * 0.988
        amt = np.full(n_bars, 3.8e8, dtype=float)
        return _df_from_ohlcv(o, h, low, c, amt)

    frames: dict[str, pd.DataFrame] = {}
    meta: dict[str, dict[str, Any]] = {}

    for sym, nm, cl, px0, p5, sd in (
        ("510300.SH", "沪深300ETF", "CN_INDEX", 4.0, -0.022, 11),
        ("159915.SZ", "创业板ETF", "CN_CHINEXT", 2.3, -0.018, 12),
        ("588000.SH", "科创50ETF", "CN_STAR", 1.05, -0.020, 13),
        ("518880.SH", "黄金ETF", "CN_GOLD", 6.1, 0.008, 14),
    ):
        frames[sym] = _make_weak_index_df(px0, pull_5d=p5, seed=sd) if p5 < 0 else _make_white_horse_df(px0, seed=sd)
        meta[sym] = {"symbol": sym, "name": nm, "market": "CN", "asset_class": "etf", "cluster": cl, "leveraged": False}

    # 6 low-PE mega-cap white horses standing ABOVE BBI across 6 distinct clusters
    wh_specs = [
        ("600901.SH", "白马银行", "CN_BANK", 32.0, 101),
        ("600902.SH", "白马水电", "CN_UTIL", 26.0, 102),
        ("600903.SH", "白马煤神", "CN_ENERGY", 38.0, 103),
        ("600904.SH", "白马运营商", "CN_TELECOM", 24.0, 104),
        ("600905.SH", "白马高速", "CN_TRANS", 18.0, 105),
        ("600906.SH", "白马红利", "CN_DIV", 29.0, 106),
    ]
    for sym, nm, cl, px0, sd in wh_specs:
        frames[sym] = _make_white_horse_df(px0, seed=sd)
        meta[sym] = {
            "symbol": sym,
            "name": nm,
            "market": "CN",
            "asset_class": "equity",
            "cluster": cl,
            "leveraged": False,
            "market_cap_yi": 3200.0,
            "avg_amount_20d_yi": 36.0,
            "cn_spot_valuation": {"pe_ttm": 11.2, "pe_dyn": 10.5, "pb": 1.35, "total_cap_yi": 3200.0},
        }

    # 5 weak low-turnover background laggards so market breadth stays weak (~38%) & liquid pods rank >= 60th pct
    for idx_w in range(1, 6):
        w_sym = f"60370{idx_w}.SH"
        frames[w_sym] = _make_weak_laggard_df(15.0 + idx_w, seed=300 + idx_w)
        meta[w_sym] = {
            "symbol": w_sym,
            "name": f"弱势跟跌{idx_w}",
            "market": "CN",
            "asset_class": "equity",
            "cluster": "CN_CONS",
            "leveraged": False,
            "market_cap_yi": 95.0,
            "avg_amount_20d_yi": 3.8,
            "cn_spot_valuation": {"pe_ttm": 38.0, "pe_dyn": 36.0, "pb": 2.4, "total_cap_yi": 95.0},
        }

    # 3 typical CN_FREEZE_SURVIVOR equities (20d amp >= 3.2%, below BBI, holding MA60, shrunk-vol reclaim):
    # - 002601.SZ: clean OSR (<0.60), +2.9% rebound below BBI
    # - 002602.SZ: clean OSR (<0.60), +6.2% low-position reclaim (exercises single_day_chase -> WAIT_PULLBACK B-cap!)
    # - 300603.SZ: elevated OSR (0.60 <= osr < 0.85), +2.8% rebound (exercises B-floor=62 & OSR<0.60 priority sort!)
    frz_specs = [
        ("002601.SZ", "冰点活口芯一", "CN_SEMI", 28.0, 2.9, False, 201),
        ("002602.SZ", "冰点反包设二", "CN_CHIP_EQ", 34.0, 6.0, False, 202),
        ("300603.SZ", "冰点博弈科三", "CN_TECH", 25.0, 2.8, True, 203),
    ]
    for sym, nm, cl, px0, r1_p, hi_osr, sd in frz_specs:
        frames[sym] = _make_freeze_survivor_df(px0, last_ret_pct=r1_p, high_osr_band=hi_osr, seed=sd)
        meta[sym] = {
            "symbol": sym,
            "name": nm,
            "market": "CN",
            "asset_class": "equity",
            "cluster": cl,
            "leveraged": False,
            "market_cap_yi": 460.0,
            "avg_amount_20d_yi": 48.0,
            "cn_spot_valuation": {"pe_ttm": 24.0, "pe_dyn": 21.5, "pb": 2.8, "total_cap_yi": 460.0},
        }

    class _StubFund:
        def get_snapshot(self, market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any]:
            if classify_asset_track(symbol, market)["is_etf"]:
                return {"available": False}
            is_wh = symbol.startswith("60090")
            return {
                "available": True,
                "source": "PHASE3C_E2E",
                "ttm_roe_pct": 15.5 if is_wh else 17.5,
                "roe_pct": 15.5 if is_wh else 17.5,
                "gross_prof": 0.32 if is_wh else 0.38,
                "cfo_to_ni_pct": 1.15,
                "rev_yoy_pct": 8.0 if is_wh else 24.0,
                "ni_yoy_pct": 10.0 if is_wh else 26.0,
                "net_margin_pct": 18.0 if is_wh else 15.0,
            }

    cov = {
        "market": "CN",
        "total_universe": len(meta),
        "loaded_symbols": len(frames),
        "live_mode": False,
        "live_updated": 0,
        "live_failed": 0,
        "latest_date": dates[-1],
    }
    monkeypatch.setattr(scan_picks_mod, "load_market_universe", lambda market, **kw: (frames, meta, cov))
    monkeypatch.setattr(pe, "_get_live_fund_and_cal", lambda: (_StubFund(), {}))
    monkeypatch.setattr(pe, "load_cached_national_team_overview", lambda **kw: {})
    with scan_picks_mod._EVAL_CACHE_LOCK:
        scan_picks_mod._EVAL_CACHE_BY_MKT["CN"].clear()

    snap = pe.run_daily_picks("CN", top_n=6, live=False, apply_hysteresis=False)
    assert snap["ok"] is True
    assert snap["schema_version"] == "phase3c"
    reg_state = str((snap.get("regime") or {}).get("regime_state") or "")
    assert reg_state in {"NEUTRAL", "RISK_OFF"}

    pqr = (snap.get("cn_dual_track") or {}).get("pod_quota_routing") or {}
    funnel = pqr.get("pod_funnel_audit") or {}
    assert funnel.get("enriched_pod_equities", 0) >= 3
    assert funnel.get("clean_pool_pod_equities", 0) >= 3
    assert funnel.get("qualified_pod_pool", 0) >= 3
    assert pqr.get("pod_floor_target", 0) >= 2

    top_picks = snap.get("top_picks") or []
    assert len(top_picks) == 6
    freeze_winners = [
        c for c in top_picks if (c.get("strategy_pod") or {}).get("pod_id") == "CN_FREEZE_SURVIVOR"
    ]
    assert len(freeze_winners) >= 2
    by_pod_hits = ((snap.get("pod_hit_counts") or {}).get("by_pod") or {}).get("CN_FREEZE_SURVIVOR") or {}
    assert int(by_pod_hits.get("top_picks_hits") or 0) >= 2

    # Clean OSR (<0.60) survivors MUST win the 2 CN_FREEZE_SURVIVOR seats ahead of the 0.60<=osr<0.85 candidate,
    # and the +6.2% low-position reclaim (`002602.SZ`) MUST survive as B-tier WAIT_PULLBACK with calibrated R:R!
    winner_syms = {c["symbol"] for c in freeze_winners}
    assert {"002601.SZ", "002602.SZ"} <= winner_syms
    for c in freeze_winners:
        assert c["indicators"]["above_bbi"] is False
        assert 13 <= int(c["pillars"]["trend_alpha"]) <= 18
        assert c["conviction_tier"] in {"A", "B"}
        assert float(c["net_rr_pullback"] or c["net_reward_risk"] or 0.0) >= 1.15
    c_reclaim = next(c for c in freeze_winners if c["symbol"] == "002602.SZ")
    assert c_reclaim["action"] == "WAIT_PULLBACK"
    assert c_reclaim["conviction_tier"] == "B"

    # Also verify `300603.SZ` (0.60 <= osr < 0.85) kept B-tier floor >= 62 on pullback watch and backfills when needed
    all_surfaced = (snap.get("top_picks") or []) + (snap.get("pullback_watch") or [])
    c_hi_osr = next((c for c in all_surfaced if c["symbol"] == "300603.SZ"), None)
    assert c_hi_osr is not None
    assert 0.60 <= float(c_hi_osr["osr"]) < 0.85
    assert c_hi_osr["conviction_tier"] == "B"
    assert int(c_hi_osr["conviction_score"]) >= 62
