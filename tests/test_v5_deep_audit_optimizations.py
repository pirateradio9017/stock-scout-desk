"""Regression tests for v5.0 Deep Cross-Desk Audit optimizations on Stock Scout Desk."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "quant-research-desk"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from advisor.data_loader import _merge_incremental
from backend.conviction_engine import allocate_portfolio_positions


def test_v5_worker_package_json_enables_node_esm() -> None:
    pkg = Path(__file__).resolve().parent.parent / "worker" / "package.json"
    assert pkg.is_file()
    data = json.loads(pkg.read_text(encoding="utf-8"))
    assert data.get("type") == "module"


def test_v5_systemd_unit_enforces_private_tmp_and_protect_home() -> None:
    svc = (Path(__file__).resolve().parent.parent / "deploy" / "stock-scout-desk.service").read_text(encoding="utf-8")
    assert "PrivateTmp=true" in svc
    assert "ProtectHome=true" in svc
    assert "XDG_CACHE_HOME=/tmp/stockscout-cache" in svc


def test_v5_data_loader_incremental_merge_emits_zero_pandas_future_warning() -> None:
    base = pd.DataFrame(
        {
            "date_str": ["2026-12-07", "2026-12-08"],
            "open": [10.0, 10.2],
            "high": [10.5, 10.6],
            "low": [9.8, 10.0],
            "close": [10.2, 10.4],
            "volume": [1000.0, 1200.0],
        }
    )
    inc = pd.DataFrame(
        {
            "timestamp": ["2026-12-08", "2026-12-09"],
            "date_str": ["2026-12-08", "2026-12-09"],
            "open": [10.2, 10.5],
            "high": [10.6, 10.9],
            "low": [10.0, 10.3],
            "close": [10.4, 10.8],
            "volume": [1200.0, 1500.0],
            "amount": [12480.0, 16200.0],
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = _merge_incremental(base, inc, "CN")
    future_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert not future_warns, f"Unexpected FutureWarning: {[str(w.message) for w in future_warns]}"
    assert list(merged["date_str"]) == ["2026-12-07", "2026-12-08", "2026-12-09"]


def test_v5_small_tactical_position_never_wears_core_heavy_role_label() -> None:
    items = [
        {
            "symbol": "CSX",
            "name": "CSX Corp",
            "asset_class": "equity",
            "category": "leader",
            "action": "BUY_NOW",
            "conviction_score": 84,
            "conviction_tier": "A",
            "valuation_score": 78,
            "indicators": {"atr_ratio": 1.0, "ret_1d_pct": 1.1, "ret_5d_pct": 3.2},
            "veto": {},
            "trade_plan": {
                "price": 100.0,
                "ideal_buy_low": 98.5,
                "ideal_buy_high": 100.5,
                "breakout_trigger": 101.0,
                "chase_limit": 103.0,
                "stop_loss": 95.0,
                "target_1": 108.0,
                "target_2": 115.0,
            },
        },
        {
            "symbol": "CDW",
            "name": "CDW Corp",
            "asset_class": "equity",
            "category": "dip",
            "action": "BUY_NOW",
            "conviction_score": 80,
            "conviction_tier": "A",
            "valuation_score": 82,
            "indicators": {"atr_ratio": 1.0, "ret_1d_pct": 0.8, "ret_5d_pct": 2.0},
            "veto": {},
            "trade_plan": {
                "price": 200.0,
                "ideal_buy_low": 197.0,
                "ideal_buy_high": 201.0,
                "breakout_trigger": 202.0,
                "chase_limit": 206.0,
                "stop_loss": 190.0,
                "target_1": 216.0,
                "target_2": 230.0,
            },
        },
    ]
    # Total budget = 11% -> split ~6% and ~5%; LLM tries to label them "核心重仓" and "重仓首选"
    sized, _ = allocate_portfolio_positions(
        items,
        market="US",
        macro_budget_pct=35,
        target_portfolio_pct=11,
        cfg={"account_equity_usd": 50000, "risk_per_trade_pct": 0.5},
        llm_hints={
            "CSX": {"role_label": "核心重仓", "alloc_pct": 14},
            "CDW": {"role_label": "重仓首选", "alloc_pct": 12},
        },
        use_hrp=False,
        use_vol_target=False,
    )
    for row in sized:
        assert row["position_pct"] < 7
        assert "核心重仓" not in row["position_label"]
        assert "重仓首选" not in row["position_label"]
