"""Wave 1 unit tests for #55 HRP Allocator, #51 No-Leverage Vol Targeting, and Shadow/Active
integration in stock-scout-desk/backend/conviction_engine.py.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backend.conviction_engine import allocate_portfolio_positions
from backend.hrp_allocator import compute_hrp_portfolio_weights


def _make_price_df(returns: np.ndarray, start_price: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range("2026-06-01", periods=len(returns) + 1)
    prices = start_price * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    return pd.DataFrame(
        {
            "date_str": [d.strftime("%Y-%m-%d") for d in dates],
            "close": prices,
            "open": prices,
            "high": prices * 1.01,
            "low": prices * 0.99,
            "volume": np.full(len(prices), 1_000_000.0),
        }
    )


def _synthetic_cluster_frames(seed: int = 42, n_days: int = 90) -> dict[str, pd.DataFrame]:
    """3 correlated tech peers (pairwise corr ~0.70, below legacy 0.75!) + 1 uncorrelated hedge."""
    rng = np.random.default_rng(seed)
    f_tech = rng.normal(0.0005, 0.015, size=n_days)
    r_a = f_tech + rng.normal(0.0, 0.009, size=n_days)
    r_b = f_tech + rng.normal(0.0, 0.009, size=n_days)
    r_c = f_tech + rng.normal(0.0, 0.009, size=n_days)
    r_hedge = rng.normal(0.0002, 0.012, size=n_days)
    return {
        "SEMI_A": _make_price_df(r_a, 100.0),
        "SEMI_B": _make_price_df(r_b, 95.0),
        "SEMI_C": _make_price_df(r_c, 110.0),
        "HEDGE_G": _make_price_df(r_hedge, 80.0),
    }


def _make_pick_item(sym: str, score: int = 82, cat: str = "leader", price: float = 100.0) -> dict:
    return {
        "symbol": sym,
        "name": sym,
        "asset_class": "equity",
        "cluster": "US_SEMI" if sym.startswith("SEMI") else "US_GOLD",
        "category": cat,
        "conviction_score": score,
        "conviction_tier": "A" if score >= 78 else "B",
        "valuation_score": 74.0,
        "action": "BUY_READY",
        "veto": {"ice_veto": False, "blacklist_veto": False},
        "indicators": {"atr_ratio": 1.0, "ret_1d_pct": 0.8, "ret_5d_pct": 2.5, "zscore35": 0.6},
        "trade_plan": {
            "price": price,
            "stop_loss": price * 0.94,
            "target_1": price * 1.12,
            "target_2": price * 1.22,
        },
        "net_reward_risk": 2.4,
        "reasoning": {"risk_guard": "正常"},
    }


def test_hrp_solves_three_way_crowding_and_is_order_invariant():
    frames = _synthetic_cluster_frames(seed=101, n_days=90)
    syms_1 = ["SEMI_A", "SEMI_B", "SEMI_C", "HEDGE_G"]
    syms_2 = ["HEDGE_G", "SEMI_C", "SEMI_A", "SEMI_B"]

    res_1 = compute_hrp_portfolio_weights(syms_1, frames, apply_conviction_tilt=False)
    res_2 = compute_hrp_portfolio_weights(syms_2, frames, apply_conviction_tilt=False)

    assert res_1["fallback_used"] is False
    w1 = res_1["hrp_base_weights"]
    w2 = res_2["hrp_base_weights"]
    assert abs(sum(w1.values()) - 1.0) < 1e-4
    assert all(v > 0.0 and math.isfinite(v) for v in w1.values())

    # Uncorrelated hedge receives larger weight than any single crowded semi peer
    assert w1["HEDGE_G"] > max(w1["SEMI_A"], w1["SEMI_B"], w1["SEMI_C"])
    # Order-invariant: permuting input list produces identical HRP weights
    for s in syms_1:
        assert abs(w1[s] - w2[s]) < 1e-4


def test_hrp_handles_near_collinear_assets_without_singular_inversion():
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 0.014, size=80)
    frames = {
        "DUP1": _make_price_df(base),
        "DUP2": _make_price_df(base + rng.normal(0.0, 1e-4, size=80)),
        "ORTHO": _make_price_df(rng.normal(0.0, 0.014, size=80)),
    }
    res = compute_hrp_portfolio_weights(["DUP1", "DUP2", "ORTHO"], frames, apply_conviction_tilt=False)
    w = res["hrp_base_weights"]
    assert abs(sum(w.values()) - 1.0) < 1e-4
    assert abs(w["DUP1"] - w["DUP2"]) < 0.03
    assert w["ORTHO"] > 0.42  # Half the risk budget goes to orthogonal asset, half split by DUP1+DUP2


def test_hrp_conviction_tilt_is_bounded_and_vol_target_never_levers():
    frames = _synthetic_cluster_frames(seed=202, n_days=90)
    res = compute_hrp_portfolio_weights(
        ["SEMI_A", "SEMI_B", "SEMI_C", "HEDGE_G"],
        frames,
        conviction_scores={"SEMI_A": 95.0, "SEMI_B": 62.0, "SEMI_C": 75.0, "HEDGE_G": 80.0},
        apply_conviction_tilt=True,
        target_vol_ann=0.50,  # Very high target vol -> scalar MUST still cap at 1.0
    )
    assert res["tilted_weights"]["SEMI_A"] > res["tilted_weights"]["SEMI_B"]
    assert res["vol_target_scalar"] <= 1.0

    res_tight = compute_hrp_portfolio_weights(
        ["SEMI_A", "SEMI_B", "SEMI_C", "HEDGE_G"],
        frames,
        target_vol_ann=0.06,  # Tight target vol -> smoothly scales down
    )
    assert 0.0 < res_tight["vol_target_scalar"] < 0.80


def test_hrp_graceful_fallback_on_insufficient_overlap():
    frames = {
        "SHORT1": _make_price_df(np.random.default_rng(1).normal(0, 0.01, size=10)),
        "SHORT2": _make_price_df(np.random.default_rng(2).normal(0, 0.02, size=10)),
    }
    res = compute_hrp_portfolio_weights(["SHORT1", "SHORT2"], frames, min_overlap=20)
    assert res["fallback_used"] is True
    assert abs(sum(res["hrp_base_weights"].values()) - 1.0) < 1e-4


def test_conviction_engine_shadow_zero_regression_and_active_hrp_mode():
    frames = _synthetic_cluster_frames(seed=303, n_days=90)
    items = [
        _make_pick_item("SEMI_A", score=86, cat="leader", price=100.0),
        _make_pick_item("SEMI_B", score=84, cat="leader", price=95.0),
        _make_pick_item("SEMI_C", score=82, cat="leader", price=110.0),
        _make_pick_item("HEDGE_G", score=80, cat="hedge", price=80.0),
    ]
    cfg = {"us_equity": 500_000.0, "risk_pct": 0.5}

    # Default shadow mode: produces shadow_hrp telemetry without altering legacy weights
    out_shadow, meta_shadow = allocate_portfolio_positions(
        items,
        market="US",
        macro_budget_pct=85,
        target_portfolio_pct=68,
        cfg=cfg,
        frames=frames,
    )
    assert meta_shadow["shadow_hrp"] is not None
    assert meta_shadow["shadow_hrp"]["mode"] == "shadow"
    assert meta_shadow["shadow_hrp"]["vol_target_mode"] == "shadow"
    assert meta_shadow["cppi_throttle"]["scale"] == 1.0

    # Active mode: applies HRP + Vol Targeting while preserving H03 executable parity
    out_active, meta_active = allocate_portfolio_positions(
        items,
        market="US",
        macro_budget_pct=85,
        target_portfolio_pct=68,
        cfg=cfg,
        frames=frames,
        use_hrp=True,
        use_vol_target=True,
    )
    assert meta_active["shadow_hrp"]["mode"] == "active"
    assert meta_active["shadow_hrp"]["vol_target_mode"] == "active"
    active_by_sym = {x["symbol"]: x["position_pct"] for x in out_active}
    assert active_by_sym["HEDGE_G"] >= active_by_sym["SEMI_C"]
    # H03 parity: allocated_pct == executable_pct
    assert meta_active["allocated_pct"] == meta_active["executable_pct"]
    assert meta_active["active_positions"] == meta_active["executable_positions"]


def test_hrp_adversarial_nan_conviction_and_negative_target_vol():
    """Regression suite for Verifier Blocking Defect #2: NaN conviction score & negative/NaN target_vol_ann."""
    frames = _synthetic_cluster_frames(seed=404, n_days=90)
    syms = ["SEMI_A", "SEMI_B", "SEMI_C", "HEDGE_G"]

    res_nan_score = compute_hrp_portfolio_weights(
        syms,
        frames,
        conviction_scores={"SEMI_A": float("nan"), "SEMI_B": 70.0, "SEMI_C": 95.0, "HEDGE_G": 70.0},
        apply_conviction_tilt=True,
    )
    res_neutral = compute_hrp_portfolio_weights(
        syms,
        frames,
        conviction_scores={"SEMI_A": 70.0, "SEMI_B": 70.0, "SEMI_C": 95.0, "HEDGE_G": 70.0},
        apply_conviction_tilt=True,
    )
    # NaN conviction score MUST behave identically to neutral 70.0, NEVER max 1.25x tilt
    for s in syms:
        assert abs(res_nan_score["tilted_weights"][s] - res_neutral["tilted_weights"][s]) < 1e-6

    # Negative or NaN target_vol_ann MUST fall back safely and NEVER yield negative/NaN scalar
    for bad_tv in (-0.15, 0.0, float("nan"), float("inf")):
        res_bad_tv = compute_hrp_portfolio_weights(syms, frames, target_vol_ann=bad_tv)
        sc = res_bad_tv["vol_target_scalar"]
        assert math.isfinite(sc) and 0.0 < sc <= 1.0
