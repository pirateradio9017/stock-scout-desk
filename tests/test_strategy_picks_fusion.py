"""Integration tests verifying QuantLeak Wave 1-4 strategies are fused into Scout Desk picks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCOUT_ROOT = Path(__file__).resolve().parents[1]
QUANT_ROOT = (
    SCOUT_ROOT / "quant-research-desk"
    if (SCOUT_ROOT / "quant-research-desk" / "advisor").is_dir()
    else SCOUT_ROOT.parent / "quant-research-desk"
)
if str(SCOUT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCOUT_ROOT))
if str(QUANT_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANT_ROOT))

from advisor.playbooks import evaluate_stock_fusion  # noqa: E402
from backend.conviction_engine import allocate_portfolio_positions, compute_five_pillar_conviction  # noqa: E402
from backend.picks_engine import _build_quant_signals_and_badges, _build_quant_strategy_summary  # noqa: E402
from scripts.scan_picks import _compute_etf_tsmom_signal, compute_pick_rank_score  # noqa: E402


def _make_ohlcv(n: int = 120, *, drift: float = 0.002, breakout_last: bool = False) -> pd.DataFrame:
    dates = pd.bdate_range("2026-04-01", periods=n)
    rng = np.random.default_rng(17)
    rets = rng.normal(drift, 0.01, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * 0.998
    high = close * 1.01
    low = close * 0.99
    if breakout_last:
        prior_hi = float(np.max(high[-25:-1]))
        close[-2] = prior_hi * 0.992
        high[-2] = max(high[-2], close[-2] * 1.004)
        close[-1] = prior_hi * 1.012
        open_[-1] = prior_hi * 0.995
        high = np.maximum(high, close * 1.005)
        low = np.minimum(low, close * 0.995)
    vol = np.full(n, 1_500_000.0)
    if breakout_last:
        vol[-1] = 2_800_000.0
    return pd.DataFrame(
        {
            "date_str": [d.strftime("%Y-%m-%d") for d in dates],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "amount": close * vol,
        }
    )


def test_compute_pick_rank_score_fuses_wave2_3_4_signals():
    base = {
        "market": "US",
        "asset_class": "equity",
        "cluster": "US_SEMI",
        "fusion_score": 72.0,
        "conviction": "HIGH",
        "triggered_playbooks": ["P1_VCP_BREAKOUT", "P3_PEAD_QUALITY"],
        "stage": {"code": "STAGE_2_UPTREND"},
        "indicators": {"rs_new_high_60": True, "beta60": 1.1},
        "trade_plan": {"rr_now": 2.1},
        "volume_profile": {"overhead_supply_pct": 0.15},
        "fundamentals": {"grade": "A", "metrics": {"rev_yoy_pct": 24.0}},
        "rrg": {"quadrant": "LEADING"},
        "veto": {"ice_veto": False},
        "quant_signals": {},
    }
    s_base = compute_pick_rank_score(base)

    boosted = {
        **base,
        "quant_signals": {
            "donchian_break55": True,
            "avwap_sweet_spot": True,
            "gpa_tier": "HIGH",
            "pead_sue_car_pass": True,
            "high_ivol_top_decile": False,
        },
    }
    s_boosted = compute_pick_rank_score(boosted)
    assert s_boosted >= s_base + 10.0

    penalized = {
        **base,
        "quant_signals": {
            "avwap_overheat": True,
            "gpa_tier": "LOW",
            "high_ivol_top_decile": True,
        },
    }
    s_penalized = compute_pick_rank_score(penalized)
    assert s_penalized <= s_base - 9.0

    # CN market must NOT receive Donchian bonus (OOS failed in CN)
    cn_item = {
        **base,
        "market": "CN",
        "quant_signals": {"donchian_break55": True},
    }
    cn_plain = {**base, "market": "CN", "quant_signals": {}}
    assert compute_pick_rank_score(cn_item) == compute_pick_rank_score(cn_plain)


def test_etf_tsmom_bear_gate_and_ranking():
    up_df = _make_ohlcv(260, drift=0.0015)
    dn_df = _make_ohlcv(260, drift=-0.0020)
    up_sig = _compute_etf_tsmom_signal(up_df)
    dn_sig = _compute_etf_tsmom_signal(dn_df)
    assert up_sig["tsmom_bull"] is True and up_sig["tsmom_bear_gate"] is False
    assert dn_sig["tsmom_bear_gate"] is True and dn_sig["tsmom_bull"] is False

    etf_base = {
        "market": "US",
        "asset_class": "etf",
        "cluster": "US_SEMI",
        "fusion_score": 70.0,
        "triggered_playbooks": ["P5_RRG_IGNITION"],
        "stage": {"code": "STAGE_2_UPTREND"},
        "indicators": {},
        "trade_plan": {"rr_now": 2.0},
        "volume_profile": {},
        "fundamentals": {"grade": "ETF", "metrics": {}},
        "rrg": {"quadrant": "LEADING"},
        "veto": {"ice_veto": False},
    }
    s_bull = compute_pick_rank_score({**etf_base, "quant_signals": up_sig})
    s_bear = compute_pick_rank_score({**etf_base, "quant_signals": dn_sig})
    assert s_bull > s_bear


def test_evaluate_stock_fusion_exposes_quant_signals_and_badges():
    df_1d = _make_ohlcv(130, drift=0.0018, breakout_last=True)
    bench_df = _make_ohlcv(130, drift=0.0006, breakout_last=False)
    ev_date = str(df_1d["date_str"].iloc[-12])
    fund = {
        "available": True,
        "roe": 0.25,
        "gross_prof": 0.42,
        "fcf_to_assets": 0.10,
        "rev_yoy": 0.22,
        "last_surprise_pct": 12.0,
        "reported_eps": 2.15,
        "eps_estimate": 1.85,
        "last_earnings_date": ev_date,
    }
    diag = evaluate_stock_fusion(
        market="US",
        symbol="TEST_NV",
        name="Test Semi",
        asset_class="equity",
        cluster="US_SEMI",
        df_1d=df_1d,
        bench_df=bench_df,
        rrg={"rs_ratio": 102.0, "rs_momentum": 101.0, "quadrant": "LEADING"},
        fund=fund,
        regime_info={"regime": "RISK_ON", "score": 78},
    )
    qs = diag.get("quant_signals") or {}
    assert qs.get("donchian_break20") is True
    assert qs.get("gpa_tier") == "HIGH"
    assert qs.get("chandelier_ratchet") is not None
    assert qs.get("supertrend_stop") is not None

    merged_qs, badges = _build_quant_signals_and_badges(diag, market="US", category="leader")
    assert merged_qs.get("gpa_tier") == "HIGH"
    assert any(b["key"] == "donchian" for b in badges)
    assert any(b["key"] == "pead_gpa" for b in badges)

    score, tier, _, pillars = compute_five_pillar_conviction(
        "US",
        diag,
        category="leader",
        valuation={"quality_grade": "A", "pe_discount_pct": 15.0, "forward_pe": 24.0},
        net_rr=2.2,
        macro_budget_pct=85,
        mainline_score=74,
    )
    assert score >= 65 and tier in ("A", "B") and "valuation_quality" in pillars


def test_hrp_reference_and_frontend_sync():
    df_a = _make_ohlcv(90, drift=0.001)
    df_b = _make_ohlcv(90, drift=0.0005)
    items = [
        {
            "symbol": "A1",
            "name": "A1",
            "asset_class": "equity",
            "cluster": "US_SEMI",
            "category": "leader",
            "conviction_score": 82,
            "conviction_tier": "A",
            "valuation_score": 76,
            "action": "BUY_NOW",
            "veto": {},
            "indicators": {"atr_ratio": 1.0},
            "trade_plan": {"price": 100.0, "stop_loss": 93.0, "target_1": 112.0, "target_2": 122.0},
            "net_reward_risk": 2.6,
            "quant_signals": {"donchian_break20": True, "avwap_sweet_spot": True, "gpa_tier": "HIGH"},
        },
        {
            "symbol": "B1",
            "name": "B1",
            "asset_class": "equity",
            "cluster": "US_GOLD",
            "category": "hedge",
            "conviction_score": 78,
            "conviction_tier": "A",
            "valuation_score": 72,
            "action": "BUY_NOW",
            "veto": {},
            "indicators": {"atr_ratio": 0.9},
            "trade_plan": {"price": 80.0, "stop_loss": 75.0, "target_1": 88.0, "target_2": 94.0},
            "net_reward_risk": 2.2,
            "quant_signals": {"low_vol_defensive_rank": 0.85, "defensive_low_vol": True},
        },
    ]
    out, meta = allocate_portfolio_positions(
        items,
        market="US",
        macro_budget_pct=80,
        target_portfolio_pct=65,
        cfg={"us_equity": 500_000.0, "risk_pct": 0.5},
        frames={"A1": df_a, "B1": df_b},
    )
    assert all("hrp_reference_pct" in x for x in out)
    summary = _build_quant_strategy_summary("US", {"details": {"vix_vix3m": 0.88}}, meta, out)
    assert summary["donchian_hits"] == 1
    assert summary["avwap_sweet_hits"] == 1
    assert summary["low_vol_def_hits"] == 1

    html = (SCOUT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    spa = (SCOUT_ROOT / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")
    assert "quant-strat-bar" in html
    assert "data-qs-filter" in html
    assert "quant-strat-bar" in spa
