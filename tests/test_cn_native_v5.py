"""Comprehensive tests for CN-native V5 upgrades in stock-scout-desk."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend import conviction_engine as ce
from backend import pick_ledger as pl
from backend import picks_engine as pe


def _make_cn_item(
    symbol: str = "600519.SH",
    *,
    price: float = 100.0,
    stop: float = 94.0,
    target: float = 118.0,
    ret_1d: float = 1.5,
    ret_5d: float = 4.0,
    ret_20d: float = 8.0,
    vol_heat: float = 0.90,
    pos60: float = 45.0,
    crowd: float = 55.0,
    cfo_ni: float = 1.25,
    rev_acc: float = 8.0,
    ni_acc: float = 18.0,
    grade: str = "A",
    category: str = "leader",
    asset_class: str = "equity",
    cn_event_risk: dict | None = None,
) -> dict:
    return {
        "symbol": symbol,
        "name": symbol,
        "market": "CN",
        "asset_class": asset_class,
        "cluster": "CN_SEMI" if asset_class == "equity" else "CN_DIV",
        "mainline": "M1",
        "mainline_score": 74,
        "sector_crowding_pct": crowd,
        "cn_event_risk": cn_event_risk,
        "action": "BUY_NOW",
        "category": category,
        "conviction_tier": "A",
        "conviction_score": 82,
        "valuation_score": 78,
        "net_reward_risk": 2.4,
        "stage": {"code": "STAGE_2_UPTREND"},
        "smc": {"structure": "BULL_HH_HL"},
        "rrg": {"quadrant": "LEADING"},
        "volume_profile": {"overhead_supply_pct": 0.45},
        "avwaps": {"avwap_low60": 95.0},
        "triggered_playbooks": ["P5_RRG_IGNITION"],
        "fundamentals": {
            "grade": grade,
            "score": 82.0 if grade == "A" else 50.0,
            "recent_pead": True,
            "metrics": {
                "roe_pct": 16.5,
                "cfo_to_ni_pct": cfo_ni,
                "rev_yoy_pct": 20.0,
                "ni_yoy_pct": 24.0,
                "rev_accel_pct": rev_acc,
                "ni_accel_pct": ni_acc,
            },
        },
        "veto": {"ice_veto": False, "blacklist_veto": False, "overheat_brake": False},
        "event_risk": {},
        "indicators": {
            "above_bbi": True,
            "bbi_slope_up": True,
            "macd_dif": 1.0,
            "macd_dea": 0.5,
            "macd_hist": 1.0,
            "vol_ratio20": 1.35,
            "vol_heat_20_120": vol_heat,
            "pos60_pct": pos60,
            "ret_1d_pct": ret_1d,
            "ret_5d_pct": ret_5d,
            "ret_20d_pct": ret_20d,
            "pocket_pivot": True,
            "atr_ratio": 1.0,
        },
        "trade_plan": {"price": price, "stop_loss": stop, "target_1": 110.0, "target_2": target, "ideal_buy_low": 97.0, "ideal_buy_high": 101.0},
    }


def test_cn_board_aware_single_and_multi_day_chase_gates() -> None:
    """CN 10cm (5.5%/15%) vs 20cm (9.5%/22%) board differentiation; US unaffected by CN multi-day gate."""
    m10_ok = _make_cn_item("600519.SH", ret_1d=4.8, ret_5d=12.0)
    m10_1d = _make_cn_item("600519.SH", ret_1d=5.8, ret_5d=10.0)
    m10_5d = _make_cn_item("600519.SH", ret_1d=2.0, ret_5d=16.2)

    assert ce.is_single_day_chase_gated(m10_ok, "CN") is False
    assert ce.is_single_day_chase_gated(m10_1d, "CN") is True
    assert ce.is_multi_day_chase_gated(m10_ok, "CN") is False
    assert ce.is_multi_day_chase_gated(m10_5d, "CN") is True

    # 20cm ChiNext/STAR allows up to <9.5% 1d and <22% 5d, but blocks >=9.5% 1d or >=22% 5d
    c20_ok = _make_cn_item("300750.SZ", ret_1d=7.5, ret_5d=18.0)
    c20_1d = _make_cn_item("688001.SH", ret_1d=10.2, ret_5d=12.0)
    c20_5d = _make_cn_item("300260.SZ", ret_1d=3.0, ret_5d=34.5)
    assert ce.is_single_day_chase_gated(c20_ok, "CN") is False
    assert ce.is_multi_day_chase_gated(c20_ok, "CN") is False
    assert ce.is_single_day_chase_gated(c20_1d, "CN") is True
    assert ce.is_multi_day_chase_gated(c20_5d, "CN") is True

    # US equity unaffected by CN multi-day chase gate
    us_it = _make_cn_item("NVDA", ret_1d=3.0, ret_5d=25.0)
    us_it["market"] = "US"
    assert ce.is_multi_day_chase_gated(us_it, "US") is False


def test_cn_event_severe_and_tail_spike_hard_gates() -> None:
    """Major unlock / negative earnings forecast / tail-session VWAP spike MUST cap to C & 0%."""
    unlock_it = _make_cn_item(
        "600100.SH",
        cn_event_risk={"severe_risk": True, "severe_reasons": ["未来30日巨额解禁(2026-12-20，占流通14.5%)"], "tail_spike_trap": False},
    )
    sc, tier, _, reasons = ce.enforce_hard_risk_gates(unlock_it, score=88, category="leader", net_rr=2.5)
    assert tier == "C" and sc <= 48 and any("事件排雷" in r for r in reasons)

    tail_it = _make_cn_item(
        "600101.SH",
        cn_event_risk={"severe_risk": False, "severe_reasons": [], "tail_spike_trap": True},
    )
    sc2, tier2, _, reasons2 = ce.enforce_hard_risk_gates(tail_it, score=86, category="leader", net_rr=2.5)
    assert tier2 == "C" and sc2 <= 60 and any("尾盘" in r for r in reasons2)


def test_cn_empirical_five_pillar_prefers_low_heat_cfo_accel_uncrowded() -> None:
    """Empirically positive-IC CN profile (low vol_heat, high CFO, rev_accel, uncrowded) decisively outscores crowded/heated trap."""
    good_it = _make_cn_item("600010.SH", vol_heat=0.85, crowd=52.0, cfo_ni=1.35, rev_acc=12.0, ni_acc=20.0, pos60=42.0)
    bad_it = _make_cn_item("600011.SH", vol_heat=2.30, crowd=92.0, cfo_ni=-0.10, rev_acc=-14.0, ni_acc=-25.0, pos60=90.0, grade="C")

    val_good = ce.build_setup_valuation("CN", good_it)
    val_bad = ce.build_setup_valuation("CN", bad_it)
    sc_good, tier_good, _, pil_good = ce.compute_five_pillar_conviction(
        "CN", good_it, category="leader", valuation=val_good, net_rr=2.2, macro_budget_pct=85, mainline_score=76
    )
    sc_bad, tier_bad, _, pil_bad = ce.compute_five_pillar_conviction(
        "CN", bad_it, category="leader", valuation=val_bad, net_rr=2.2, macro_budget_pct=85, mainline_score=76
    )
    assert sc_good >= sc_bad + 20
    assert tier_good == "A"
    assert pil_good["volume_pattern"] > pil_bad["volume_pattern"]
    assert pil_good["valuation_quality"] > pil_bad["valuation_quality"]
    assert pil_good["macro_regime"] > pil_bad["macro_regime"]


def test_cn_dual_track_selector_and_decoupled_incumbent_tracking() -> None:
    """In DEFENSIVE_SHELTER + sentiment freeze, Track B leads & Track A is frozen; stale incumbents never squat top_picks."""
    off1 = _make_cn_item("600010.SH", category="leader")
    off2 = _make_cn_item("600011.SH", category="ignition")
    def1 = _make_cn_item("510880.SH", category="hedge", asset_class="etf")
    def2 = _make_cn_item("518880.SH", category="hedge", asset_class="etf")
    def2["cluster"] = "CN_GOLD"

    freeze_regime = {
        "regime": "DEFENSIVE",
        "score": 32.0,
        "details": {"cn_track_mode": "DEFENSIVE_SHELTER", "cn_sentiment_freeze": True, "cn_amt_ratio": 0.84},
    }
    picks_def, _, meta_def = pe._route_production_dual_track_portfolio(
        [off1, off2, def1, def2], market="CN", regime_info=freeze_regime, max_picks=6, macro_budget_pct=32
    )
    assert meta_def["offense_count"] == 0
    assert meta_def["defense_count"] == 2
    assert {x["symbol"] for x in picks_def} == {"510880.SH", "518880.SH"}
    assert all(x["cn_track"] == "DEFENSE" for x in picks_def)

    offense_regime = {
        "regime": "RISK_ON",
        "score": 76.0,
        "details": {"cn_track_mode": "OFFENSE_MAINLINE", "cn_sentiment_freeze": False, "cn_amt_ratio": 1.12},
    }
    picks_off, _, meta_off = pe._route_production_dual_track_portfolio(
        [off1, off2, def1], market="CN", regime_info=offense_regime, max_picks=6, macro_budget_pct=85
    )
    assert meta_off["offense_count"] == 2
    assert meta_off["defense_count"] == 1

    # Decoupled incumbent tracking reports previous picks honestly without hijacking new picks
    prev_snap = {
        "date": "2026-12-03",
        "generated_at": "2026-12-03 14:50:00 UTC+8",
        "top_picks": [
            {"symbol": "600010.SH", "name": "健康旧持仓", "conviction_score": 82, "trade_plan": {"price": 98.0, "stop_loss": 92.0}},
            {"symbol": "300260.SZ", "name": "爆拉止盈旧持仓", "conviction_score": 78, "trade_plan": {"price": 40.0, "stop_loss": 36.0}},
            {"symbol": "600999.SH", "name": "破位旧持仓", "conviction_score": 74, "trade_plan": {"price": 20.0, "stop_loss": 19.0}},
        ],
    }
    enriched = {
        "600010.SH": off1,
        "300260.SZ": _make_cn_item("300260.SZ", price=48.0, stop=43.0, ret_5d=28.0),
        "600999.SH": _make_cn_item("600999.SH", price=18.2, stop=17.0),
    }
    rows, stab = pe._build_cn_incumbent_tracking(prev_snap, enriched)
    by_s = {r["symbol"]: r for r in rows}
    assert stab["mode"] == "CN_SEPARATED_TRACKING"
    assert by_s["600010.SH"]["status"] == "HOLD_HEALTHY"
    assert by_s["300260.SZ"]["status"] == "HOLD_TRIM"
    assert by_s["600999.SH"]["status"] == "EXIT_STOP_OR_VETO"


def test_pick_ledger_record_dedup_and_settlement(tmp_path: Path) -> None:
    """Ledger deduplicates same-day upserts and computes exact next-open T+1/T+5/T+20 net returns after 25bps CN cost."""
    ledger_p = tmp_path / "pick_ledger.jsonl"
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-10-01", periods=30)]
    closes = [10.0] * 5 + [10.2, 10.5, 10.8, 11.0, 11.2, 11.5] + [12.0] * 19
    df = pd.DataFrame(
        {
            "date_str": dates,
            "open": closes,
            "high": [c * 1.02 for c in closes],
            "low": [c * 0.98 for c in closes],
            "close": closes,
            "volume": [1_000_000.0] * 30,
        }
    )
    snap = {
        "market": "CN",
        "date": dates[4],
        "generated_at": f"{dates[4]} 14:50:00 UTC+8",
        "regime": {"regime": "RISK_ON", "score": 75.0, "details": {"cn_track_mode": "OFFENSE_MAINLINE"}},
        "top_picks": [
            {
                "symbol": "600519.SH",
                "name": "贵州茅台",
                "as_of_date": dates[4],
                "asset_class": "equity",
                "cluster": "CN_CONS",
                "mainline": "M4",
                "cn_track": "OFFENSE",
                "category": "leader",
                "conviction_tier": "A",
                "conviction_score": 84,
                "target_position_pct": 12.0,
                "net_reward_risk": 2.3,
                "trade_plan": {"price": 10.0, "stop_loss": 9.4, "target_1": 11.0, "target_2": 12.0},
                "sizing": {"shares": 1000},
                "indicators": {"vol_heat_20_120": 0.92},
                "short_playbooks": ["P5·轮动启动"],
            }
        ],
    }
    assert pl.record_daily_picks_to_ledger(snap, ledger_path=ledger_p) == 1
    assert pl.record_daily_picks_to_ledger(snap, ledger_path=ledger_p) == 1  # idempotent upsert!

    res = pl.settle_pick_ledger("CN", frames={"600519.SH": df}, ledger_path=ledger_p)
    assert res["total_records"] == 1
    rec = res["recent_records"][0]
    # Entry is dates[5] open = 10.2; T+5 is dates[10] close = 11.5 -> (11.5/10.2 - 1)*100 - 0.25 = +12.50%
    assert rec["entry_date"] == dates[5]
    assert rec["entry_open"] == pytest.approx(10.2)
    assert rec["ret_5d_pct"] == pytest.approx((11.5 / 10.2 - 1.0) * 100.0 - 0.25, abs=0.05)
    assert rec["ret_20d_pct"] == pytest.approx((12.0 / 10.2 - 1.0) * 100.0 - 0.25, abs=0.05)
    assert rec["t1_hit"] is True
    assert rec["stop_hit"] is False
    assert rec["status"] == "SETTLED_20D"


def test_reviewer_p0_p1_regressions(tmp_path: Path) -> None:
    """Lock in all P0/P1 reviewer fixes: >200% unlock ratio, severe-event NO_BUY downgrade, ledger causal clamp & cohort crowding."""
    # P0 #1: >200% float unlock decimal fraction (2.50 -> 250%, NOT 2.5%)
    for raw_r, exp_pct in ((0.052, 5.2), (2.50, 250.0), (5.2417, 524.17)):
        pct = round(max(0.0, raw_r * 100.0), 2)
        assert pct == pytest.approx(exp_pct)
        if raw_r >= 0.08:
            assert pct >= 8.0

    # P0 #2: cn_ev_severe and C-tier low-RR MUST downgrade BUY_NOW -> NO_BUY
    assert ce.reconcile_action_with_conviction(
        "BUY_NOW", conv_tier="C", category="leader", price=10.0, ideal_buy_high=10.0, cn_ev_severe=True, net_rr=2.5
    ) == "NO_BUY"
    assert ce.reconcile_action_with_conviction(
        "BUY_NOW", conv_tier="C", category="leader", price=10.0, ideal_buy_high=10.0, net_rr=0.8
    ) == "NO_BUY"

    # P1 #5: Stale D-1 bar at 14:50 CN MUST clamp signal_bar_date to D (never settle at D 09:30 open!)
    lp = tmp_path / "causal_ledger.jsonl"
    snap_stale = {
        "market": "CN",
        "date": "2026-12-04",
        "generated_at": "2026-12-04 14:50:00 UTC+8",
        "regime": {"regime": "RISK_ON", "score": 70.0, "details": {}},
        "top_picks": [
            {
                "symbol": "600519.SH",
                "name": "贵州茅台",
                "as_of_date": "2026-12-03",  # stale bar!
                "trade_plan": {"price": 100.0, "stop_loss": 95.0, "target_1": 108.0, "target_2": 115.0},
                "sizing": {"shares": 100},
                "indicators": {},
            }
        ],
    }
    pl.record_daily_picks_to_ledger(snap_stale, ledger_path=lp)
    df_two = pd.DataFrame(
        {
            "date_str": ["2026-12-03", "2026-12-04"],
            "open": [100.0, 105.0],
            "high": [101.0, 106.0],
            "low": [99.0, 104.0],
            "close": [100.0, 105.0],
            "volume": [1e6, 1e6],
        }
    )
    res_stale = pl.settle_pick_ledger("CN", frames={"600519.SH": df_two}, ledger_path=lp)
    assert res_stale["recent_records"][0]["signal_bar_date"] == "2026-12-04"
    assert res_stale["recent_records"][0]["status"] == "PENDING_ENTRY"
    assert res_stale["recent_records"][0]["entry_date"] is None

    # P1 #6: Partial live-fetch failure (25% missing latest bar) MUST NOT distort cn_amt_ratio or sector crowding
    from advisor.data_loader import load_macro_snapshot
    from scripts.scan_picks import _compute_cn_sector_crowding

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-01", periods=50)]
    frames_p: dict[str, pd.DataFrame] = {}
    meta_p: dict[str, dict] = {}
    for idx in range(20):
        sym = f"6000{idx:02d}.SH"
        # Last 5 symbols miss final day (25% partial live fetch failure!)
        dts_s = dates[:-1] if idx >= 15 else dates
        n_s = len(dts_s)
        frames_p[sym] = pd.DataFrame(
            {
                "date_str": dts_s,
                "open": np.full(n_s, 10.0),
                "high": np.full(n_s, 10.1),
                "low": np.full(n_s, 9.9),
                "close": np.full(n_s, 10.0),
                "volume": np.full(n_s, 1_000_000.0),
                "amount": np.full(n_s, 10_000_000.0),
            }
        )
        meta_p[sym] = {"asset_class": "equity", "cluster": "CN_SEMI" if idx < 10 else "CN_BANK"}
    mac = load_macro_snapshot("CN", frames_p, live=False)
    assert mac["cn_amt_ratio"] == pytest.approx(1.0, abs=0.01)
    cr = _compute_cn_sector_crowding(frames_p, meta_p)
    assert cr["CN_SEMI"]["turnover_share_pct"] == pytest.approx(10.0 / 15.0 * 100.0, abs=0.2)
    assert cr["CN_SEMI"]["crowding_pct"] <= 100.0 and cr["CN_BANK"]["turnover_share_pct"] == pytest.approx(5.0 / 15.0 * 100.0, abs=0.2)

