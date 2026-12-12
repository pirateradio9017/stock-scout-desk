"""Phase 3B Sharpness, Residency TTL & Institutional Forced-Behavior Offline Unit Tests.

Strict guarantees:
  - 100% offline deterministic synthetic OHLCV (zero network requests).
  - Zero PYTEST_CURRENT_TEST branches.
  - Pure LF line endings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend import strategy_pods as sp_mod
from backend import universe_pool as up_mod
from backend.cn_realtime_engine import CNUniverseWarmCache
from backend.self_critique_gate import enforce_card_consistency


def _stochastic_ohlcv(
    seed: int,
    *,
    n_bars: int = 120,
    start_px: float = 50.0,
    drift: float = 0.0012,
    sigma: float = 0.011,
    base_vol: float = 2_000_000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, sigma, size=n_bars)
    c = start_px * np.exp(np.cumsum(rets))
    o = c * np.exp(rng.normal(0.0, sigma * 0.22, size=n_bars))
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(sigma * 0.45, sigma * 0.14, size=n_bars)))
    low_arr = np.minimum(o, c) * (1.0 - np.abs(rng.normal(sigma * 0.45, sigma * 0.14, size=n_bars)))
    v = base_vol * np.exp(rng.normal(0.0, 0.12, size=n_bars))
    return o, h, low_arr, c, v


def _make_df(
    o: np.ndarray,
    h: np.ndarray,
    low_arr: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    *,
    last_date: str = "2026-12-11",
) -> pd.DataFrame:
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=last_date, periods=len(c))]
    return pd.DataFrame(
        {
            "date_str": dates,
            "open": np.round(o, 4),
            "high": np.round(h, 4),
            "low": np.round(low_arr, 4),
            "close": np.round(c, 4),
            "raw_close": np.round(c, 4),
            "volume": np.round(v, 1),
            "amount": np.round(np.maximum(c * v, 1.0), 2),
        }
    )


# ---------------------------------------------------------------------------
# 1. L1 TTL Retention + Idempotent Same-Day Refresh + Corrupt JSON Fallback
# ---------------------------------------------------------------------------


def test_l1_ttl_retention_and_idempotent_same_day_refresh(tmp_path: Path) -> None:
    """Verify TTL retention across low-vol washout, strict same-day idempotency, peak_price updates, and corrupt JSON resilience."""
    # Corrupt JSON must degrade gracefully to empty dict without raising
    corrupt_p = tmp_path / up_mod.L1_RESIDENCY_TTL_FILENAME
    corrupt_p.write_text("{corrupt_json:::", encoding="utf-8")
    assert up_mod.load_l1_residency_ttl(cache_dir=tmp_path) == {}

    # Day 1 (2026-12-01): Two promoted leaders (strong catalyst -> TTL=8, normal turnover -> TTL=6)
    day1 = "2026-12-01"
    l0_day1 = [
        {
            "symbol": "300476.SZ",
            "name": "胜宏科技",
            "sector": "CN_SEMI",
            "cluster": "CN_SEMI",
            "price": 50.0,
            "prev_close": 46.0,
            "high": 51.0,
            "low": 46.2,
            "chg_pct": 8.7,
            "turnover_yi": 6.2,
            "float_cap_yi": 180.0,
            "vol_ratio": 3.2,
            "high_20d_ref": 49.5,
        },
        {
            "symbol": "603019.SH",
            "name": "中科曙光",
            "sector": "CN_AI",
            "cluster": "CN_AI",
            "price": 60.0,
            "prev_close": 58.2,
            "high": 60.5,
            "low": 58.0,
            "chg_pct": 3.1,
            "turnover_yi": 3.0,
            "float_cap_yi": 850.0,
            "vol_ratio": 1.4,
            "high_20d_ref": 65.0,
        },
    ]
    added_d1, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=l0_day1,
        trade_date=day1,
    )
    assert added_d1["300476.SZ"]["ttl"] == 8
    assert added_d1["603019.SH"]["ttl"] == 6
    reg_d1 = up_mod.load_l1_residency_ttl(cache_dir=tmp_path)
    assert reg_d1["300476.SZ"]["entry_price"] == 50.0
    assert reg_d1["300476.SZ"]["peak_price"] == 51.0
    assert reg_d1["300476.SZ"]["last_decay_date"] == day1

    # Day 2 (2026-12-02): Low-volume washout pullback inside benign 2%~8% zone -> TTL decays ONCE (8->7, 6->5)
    day2 = "2026-12-02"
    l0_day2_refresh1 = [
        {
            "symbol": "300476.SZ",
            "name": "胜宏科技",
            "sector": "CN_SEMI",
            "cluster": "CN_SEMI",
            "price": 52.0,
            "prev_close": 50.0,
            "high": 53.0,
            "low": 49.5,
            "turnover_yi": 0.65,
            "float_cap_yi": 180.0,
            "vol_ratio": 0.60,
        },
        {
            "symbol": "603019.SH",
            "name": "中科曙光",
            "sector": "CN_AI",
            "cluster": "CN_AI",
            "price": 58.0,
            "prev_close": 60.0,
            "high": 59.5,
            "low": 57.8,
            "turnover_yi": 0.55,
            "float_cap_yi": 850.0,
            "vol_ratio": 0.55,
        },
    ]
    added_d2_first, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=l0_day2_refresh1,
        trade_date=day2,
    )
    assert added_d2_first["300476.SZ"]["ttl"] == 7
    assert added_d2_first["603019.SH"]["ttl"] == 5
    assert added_d2_first["300476.SZ"]["peak_price"] == 53.0
    assert added_d2_first["603019.SH"]["benign_pullback"] is True  # (60.5 - 58.0)/60.5 = 4.13% in [2%, 8%]

    # Same-day 2nd & 3rd refreshes on 2026-12-02 MUST be idempotent (TTL stays 7 & 5, peak updates to 54.0)
    l0_day2_refresh2 = [
        {**l0_day2_refresh1[0], "price": 53.5, "high": 54.0},
        {**l0_day2_refresh1[1], "price": 58.2},
    ]
    added_d2_second, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=l0_day2_refresh2,
        trade_date=day2,
    )
    added_d2_third, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=l0_day2_refresh2,
        trade_date=day2,
    )
    assert added_d2_second["300476.SZ"]["ttl"] == 7
    assert added_d2_third["300476.SZ"]["ttl"] == 7
    assert added_d2_third["603019.SH"]["ttl"] == 5
    assert added_d2_third["300476.SZ"]["peak_price"] == 54.0

    # Re-triggering strong anomaly on Day 3 refreshes TTL back to ceiling 8
    day3 = "2026-12-03"
    l0_day3_retrigger = [
        {
            "symbol": "603019.SH",
            "name": "中科曙光",
            "sector": "CN_AI",
            "cluster": "CN_AI",
            "price": 64.5,
            "prev_close": 58.2,
            "high": 65.0,
            "low": 58.5,
            "chg_pct": 10.0,
            "turnover_yi": 9.2,
            "float_cap_yi": 850.0,
            "vol_ratio": 3.5,
            "high_20d_ref": 64.0,
        },
    ]
    added_d3, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=l0_day3_retrigger,
        trade_date=day3,
    )
    assert added_d3["603019.SH"]["ttl"] == 8
    assert added_d3["300476.SZ"]["ttl"] == 6


# ---------------------------------------------------------------------------
# 2. Early Eviction on Structural Breakdown (< 0.92 * entry OR > 14% off peak)
# ---------------------------------------------------------------------------


def test_l1_ttl_early_eviction_on_structural_breakdown(tmp_path: Path) -> None:
    """Retained TTL symbols breaking < entry_price * 0.92 OR > 14% below peak_price MUST be evicted immediately."""
    prior_reg = {
        "302101.SZ": {
            "symbol": "302101.SZ",
            "name": "跌破成本股",
            "sector": "CN_SEMI",
            "cluster": "CN_SEMI",
            "ttl": 6,
            "ttl_trading_days": 6,
            "ttl_remaining_days": 6,
            "entry_price": 100.0,
            "peak_price": 102.0,
            "last_decay_date": "2026-12-01",
            "promoted_date": "2026-12-01",
            "last_trigger_date": "2026-12-01",
            "promo_reason": "TURNOVER_2.5YI",
        },
        "302102.SZ": {
            "symbol": "302102.SZ",
            "name": "高位深跌股",
            "sector": "CN_AI",
            "cluster": "CN_AI",
            "ttl": 7,
            "ttl_trading_days": 8,
            "ttl_remaining_days": 7,
            "entry_price": 100.0,
            "peak_price": 130.0,
            "last_decay_date": "2026-12-01",
            "promoted_date": "2026-12-01",
            "last_trigger_date": "2026-12-01",
            "promo_reason": "TURNOVER_AND_VOL3X_20D_HIGH",
        },
        "302103.SZ": {
            "symbol": "302103.SZ",
            "name": "良性回踩股",
            "sector": "CN_DEFENSE",
            "cluster": "CN_DEFENSE",
            "ttl": 6,
            "ttl_trading_days": 6,
            "ttl_remaining_days": 6,
            "entry_price": 100.0,
            "peak_price": 106.0,
            "last_decay_date": "2026-12-01",
            "promoted_date": "2026-12-01",
            "last_trigger_date": "2026-12-01",
            "promo_reason": "TURNOVER_2.5YI",
        },
    }
    l0_next = {
        # < 100 * 0.92 = 92.0 -> early evict!
        "302101.SZ": {"symbol": "302101.SZ", "price": 90.5, "turnover_yi": 1.1, "vol_ratio": 0.9},
        # Still above entry (109 > 92), but (130 - 109) / 130 = 16.15% > 14% -> early evict!
        "302102.SZ": {"symbol": "302102.SZ", "price": 109.0, "turnover_yi": 1.2, "vol_ratio": 0.9},
        # Benign pullback: (106 - 101) / 106 = 4.72% in [2%, 8%] -> retained!
        "302103.SZ": {"symbol": "302103.SZ", "price": 101.0, "turnover_yi": 0.7, "vol_ratio": 0.65},
    }
    next_reg, items, audit = up_mod.update_dynamic_pullback_ttl_registry(
        prior_reg,
        [],
        trade_date="2026-12-02",
        l0_lookup=l0_next,
    )
    assert "302101.SZ" not in next_reg
    assert "302102.SZ" not in next_reg
    assert "302103.SZ" in next_reg
    assert next_reg["302103.SZ"]["ttl"] == 5
    assert next_reg["302103.SZ"]["benign_pullback"] is True
    assert audit["early_evicted_count"] == 2
    assert set(audit["early_evicted_symbols"]) == {"302101.SZ", "302102.SZ"}
    assert audit["ttl_retained_count"] == 1
    assert len(items) == 1

    # Also verify enforce_cn_l1_pool_cap_and_eviction evicts broken dynamic entries from warm cache directly
    cache = CNUniverseWarmCache()
    o, h, low_a, c, v = _stochastic_ohlcv(77, n_bars=70)
    df_fresh = _make_df(o, h, low_a, c, v, last_date="2026-12-02")
    for sym_k, rec_v in prior_reg.items():
        cache.meta_map[sym_k] = {**rec_v, "asset_class": "equity", "discovered_dynamic": True}
        cache.frames[sym_k] = df_fresh

    ev_audit = up_mod.enforce_cn_l1_pool_cap_and_eviction(
        cache,
        l0_map=l0_next,
        today_date="2026-12-02",
        max_l1_size=1400,
    )
    assert ev_audit["early_evicted_count"] == 2
    assert "302101.SZ" not in cache.meta_map and "302102.SZ" not in cache.meta_map
    assert "302103.SZ" in cache.meta_map
    assert ev_audit["ttl_retained_count"] == 1
    assert "sector_capped_count" in ev_audit

    # Atomic save + reload verification
    assert up_mod.save_l1_residency_ttl(next_reg, cache_dir=tmp_path) is True
    reloaded = json.loads((tmp_path / up_mod.L1_RESIDENCY_TTL_FILENAME).read_text(encoding="utf-8"))
    assert list(reloaded.keys()) == ["302103.SZ"]


# ---------------------------------------------------------------------------
# 3. Sector Cap (18% Known / 12% Unknown) + Benign Priority + <= 1400 Hard Cap
# ---------------------------------------------------------------------------


def test_l1_sector_cap_prevents_theme_monopoly_and_respects_1400_limit() -> None:
    """Verify 18% known sector cap, 12% unknown sector cap, benign pullback preference, and strict <= 1400 ceiling."""
    cands: list[dict[str, Any]] = []
    # 40 candidates in one known sector (CN_AI) -> capped at int(100 * 0.18) = 18
    for i in range(40):
        cands.append({"symbol": f"302{100 + i:03d}.SZ", "name": f"题材股{i}", "sector": "CN_AI", "cluster": "CN_AI"})
    # 30 candidates with unknown/empty sector -> capped at int(100 * 0.12) = 12
    for j in range(30):
        raw_s = "" if j % 2 == 0 else "UNKNOWN"
        cands.append({"symbol": f"605{100 + j:03d}.SH", "name": f"无行业股{j}", "sector": raw_s, "cluster": raw_s})
    # 60 candidates spread across 6 diverse sectors (10 each) -> all admitted
    diverse = ("CN_SEMI", "CN_DEFENSE", "CN_PHARMA", "CN_AUTO", "CN_BATT", "CN_ROBOT")
    for k in range(60):
        sec = diverse[k % len(diverse)]
        cands.append({"symbol": f"603{200 + k:03d}.SH", "name": f"主线股{k}", "sector": sec, "cluster": sec})

    accepted, cap_audit = up_mod.apply_l0_sector_promotion_cap(cands, max_total=100)
    assert len(accepted) == 90  # 18 CN_AI + 12 UNKNOWN + 60 diverse
    ai_cnt = sum(1 for x in accepted if x["sector"] == "CN_AI")
    unk_cnt = sum(1 for x in accepted if x["cluster"] == "CN_OTHER" or x["sector"] == "UNKNOWN")
    assert ai_cnt == 18, f"Known sector must be capped at 18% (18), got {ai_cnt}"
    assert unk_cnt == 12, f"Unknown sector must be capped at 12% (12), got {unk_cnt}"
    assert cap_audit["sector_capped_count"] == (40 - 18) + (30 - 12)

    # Verify small-sample floor max(3, int(quota * 0.18)) works when quota=10
    small_acc, small_audit = up_mod.apply_l0_sector_promotion_cap(cands[:10], max_total=10)
    assert len(small_acc) == 3
    assert small_audit["max_per_sector"] == 3

    # Verify L1 hard cap <= 1400 preserves protected holdings, core pool, fresh & benign pullback TTL over non-benign
    cache = CNUniverseWarmCache()
    o, h, low_a, c, v = _stochastic_ohlcv(88, n_bars=70)
    df_ok = _make_df(o, h, low_a, c, v, last_date="2026-12-11")

    # 1,250 static base symbols + 1 locked holding + 120 benign pullback TTL + 120 non-benign TTL = 1,491 > 1,400
    for idx in range(1250):
        sym_s = f"60{1000 + idx:04d}.SH"
        cache.meta_map[sym_s] = {"symbol": sym_s, "name": f"底仓{idx}", "asset_class": "equity", "discovered_dynamic": False}
        cache.frames[sym_s] = df_ok

    cache.meta_map["300999.SZ"] = {
        "symbol": "300999.SZ",
        "name": "在途持仓保护",
        "asset_class": "equity",
        "discovered_dynamic": True,
        "l0_turnover_yi": 0.30,
    }
    cache.frames["300999.SZ"] = df_ok

    for idx in range(120):
        sb = f"30{2000 + idx:04d}.SZ"
        cache.meta_map[sb] = {
            "symbol": sb,
            "name": f"良性回踩{idx}",
            "asset_class": "equity",
            "discovered_dynamic": True,
            "promoted_date": "2026-12-09",
            "last_trigger_date": "2026-12-09",
            "last_decay_date": "2026-12-11",
            "ttl": 4,
            "ttl_remaining_days": 4,
            "entry_price": 50.0,
            "peak_price": 55.0,
            "pullback_retained": True,
            "benign_pullback": True,
            "l0_turnover_yi": 1.2,
        }
        cache.frames[sb] = df_ok

    for idx in range(120):
        sn = f"00{4000 + idx:04d}.SZ"
        cache.meta_map[sn] = {
            "symbol": sn,
            "name": f"普通存续{idx}",
            "asset_class": "equity",
            "discovered_dynamic": True,
            "promoted_date": "2026-12-09",
            "last_trigger_date": "2026-12-09",
            "last_decay_date": "2026-12-11",
            "ttl": 4,
            "ttl_remaining_days": 4,
            "entry_price": 50.0,
            "peak_price": 55.0,
            "pullback_retained": True,
            "benign_pullback": False,
            "l0_turnover_yi": 1.2,
        }
        cache.frames[sn] = df_ok

    l0_cap_map = {
        f"30{2000 + idx:04d}.SZ": {"symbol": f"30{2000 + idx:04d}.SZ", "price": 52.5, "turnover_yi": 1.2, "vol_ratio": 0.8}
        for idx in range(120)
    }
    l0_cap_map.update(
        {
            f"00{4000 + idx:04d}.SZ": {"symbol": f"00{4000 + idx:04d}.SZ", "price": 54.8, "turnover_yi": 1.2, "vol_ratio": 0.8}
            for idx in range(120)
        }
    )

    res_cap = up_mod.enforce_cn_l1_pool_cap_and_eviction(
        cache,
        l0_map=l0_cap_map,
        today_date="2026-12-11",
        max_l1_size=1400,
        protected_symbols={"300999.SZ"},
        sector_capped_count=cap_audit["sector_capped_count"],
    )
    assert res_cap["l1_total"] <= 1400
    assert len(cache.meta_map) == 1400
    assert len(cache.frames) == 1400
    assert "300999.SZ" in cache.meta_map, "Protected active holding MUST never be evicted"
    benign_kept = sum(1 for k in cache.meta_map if k.startswith("302"))
    non_benign_kept = sum(1 for k in cache.meta_map if k.startswith("004"))
    assert benign_kept == 120, f"All 120 benign pullback TTL names should outrank non-benign, got {benign_kept}"
    assert non_benign_kept < 120
    assert res_cap["sector_capped_count"] == cap_audit["sector_capped_count"]


# ---------------------------------------------------------------------------
# 4. US 3 Pods: Anchored-VWAP Pullback, RS-Lead VCP (ATR5/ATR20), Liquidity Sweep
# ---------------------------------------------------------------------------


def test_us_pods_avwap_vcp_and_liquidity_sweep() -> None:
    """Verify US Pod 1/2/3 positive trigger, stop-loss anchor contracts, and negative rejection."""
    # --- US Pod 1: Catalyst [2..12]d (>=4.5% ret & >=1.8x MA20 vol) + AVWAP [0.985, 1.035] + 2d vol <= 0.65x ---
    o1, h1, l1, c1, v1 = _stochastic_ohlcv(1011, n_bars=80, start_px=80.0, drift=0.0005, sigma=0.006, base_vol=1_000_000.0)
    t0 = 75  # k=4 trading days ago
    prev_c = float(c1[t0 - 1])
    o1[t0] = prev_c * 1.022
    c1[t0] = prev_c * 1.055
    l1[t0] = prev_c * 1.015
    h1[t0] = prev_c * 1.062
    v1[t0] = 2_400_000.0  # 2.4x MA20 vol >= 1.8x
    av0 = (h1[t0] + l1[t0] + c1[t0]) / 3.0
    for j, mult in enumerate([1.015, 1.006, 0.998, 1.008], start=t0 + 1):
        c1[j] = av0 * mult
        o1[j] = c1[j] * (0.994 if j == 79 else 1.002)
        h1[j] = c1[j] * 1.006
        l1[j] = c1[j] * 0.992
        v1[j] = 1_100_000.0  # 0.46x of catalyst vol <= 0.65x

    meta_u1 = sp_mod.SymbolMeta(symbol="PLTR", market="US", sector="US_TECH", rs_pct_rank=90.0)
    sig_u1 = sp_mod.eval_us_pead_avwap(o1, h1, l1, c1, v1, meta_u1)
    assert sig_u1 is not None
    assert sig_u1.pod_id == "US_PEAD_AVWAP"
    av_now = float(sig_u1.diagnostics["avwap"])
    expected_stop_u1 = round(min(float(l1[t0]), av_now * 0.97), 4)
    assert sig_u1.exit_contract.stop_price == expected_stop_u1

    # Negative: volume fails to shrink (recent 2d vol > 0.65x catalyst vol) -> rejected
    v1_bad = v1.copy()
    v1_bad[-2:] = 2_000_000.0
    assert sp_mod.eval_us_pead_avwap(o1, h1, l1, c1, v1_bad, meta_u1) is None

    # --- US Pod 2: RS_60 >= 97% + price within [-8%, +2%] of 60d high + ATR(5)/ATR(20) <= 0.78 + vol >= 1.2x ---
    o2, h2, l2, c2, v2 = _stochastic_ohlcv(2022, n_bars=140, start_px=60.0, drift=0.0025, sigma=0.009, base_vol=1_200_000.0)
    # Build wider volatility bars [-25:-8] then tight contraction bars [-8:-1] so ATR(5)/ATR(20) <= 0.78
    base_hi = float(np.max(c2[-35:-20]))
    for idx in range(115, 132):
        c2[idx] = base_hi * (0.985 + 0.012 * ((-1) ** idx))
        o2[idx] = c2[idx] * 0.995
        h2[idx] = c2[idx] * 1.028
        l2[idx] = c2[idx] * 0.972
        v2[idx] = 1_100_000.0
    for idx in range(132, 139):
        c2[idx] = base_hi * (0.992 + 0.0015 * (idx - 132))
        o2[idx] = c2[idx] * 0.999
        h2[idx] = c2[idx] * 1.004
        l2[idx] = c2[idx] * 0.996
        v2[idx] = 850_000.0
    # Final breakout strengthening bar
    o2[-1] = base_hi * 0.998
    l2[-1] = base_hi * 0.995
    c2[-1] = base_hi * 1.012
    h2[-1] = base_hi * 1.015
    v2[-1] = 1_900_000.0
    # Benchmark dips over last 60 bars so stock's RS_60 hits 100% percentile (>= 97%)
    bench_u2 = np.concatenate([np.full(80, 500.0), np.linspace(500.0, 455.0, 60)])
    meta_u2 = sp_mod.SymbolMeta(symbol="ANET", market="US", sector="US_TECH", rs_pct_rank=92.0)
    sig_u2 = sp_mod.eval_us_vcp_pivot(o2, h2, l2, c2, v2, meta_u2, benchmark_close=bench_u2)
    assert sig_u2 is not None
    assert sig_u2.pod_id == "US_VCP_PIVOT"
    assert float(sig_u2.diagnostics["atr5_to_atr20"]) <= 0.78
    assert float(sig_u2.diagnostics["rs_60_pct_rank"]) >= 97.0

    # Negative: heavy-volume bearish dump 4 days ago invalidates VCP
    o2_bad, c2_bad, v2_bad = o2.copy(), c2.copy(), v2.copy()
    o2_bad[-5] = c2_bad[-6] * 1.005
    c2_bad[-5] = c2_bad[-6] * 0.945
    v2_bad[-5] = 2_600_000.0
    assert sp_mod.eval_us_vcp_pivot(o2_bad, h2, l2, c2_bad, v2_bad, meta_u2, benchmark_close=bench_u2) is None

    # --- US Pod 3: MA20>MA60 (<150 bars fallback) + Liquidity Sweep + close_pos >= 0.65 + RSI2 <= 20 + 0.8% tight stop ---
    o3, h3, l3, c3, v3 = _stochastic_ohlcv(3033, n_bars=95, start_px=100.0, drift=0.0028, sigma=0.006, base_vol=3_000_000.0)
    ref_px = float(c3[-12])
    for idx in range(-11, -3):
        c3[idx] = ref_px * (1.0 + 0.002 * (idx + 11))
        o3[idx] = c3[idx] * 0.999
        h3[idx] = c3[idx] * 1.005
        l3[idx] = ref_px * 0.993
    c3[-3], o3[-3], h3[-3], l3[-3] = ref_px * 0.978, ref_px * 0.994, ref_px * 0.996, ref_px * 0.975
    c3[-2], o3[-2], h3[-2], l3[-2] = ref_px * 0.960, ref_px * 0.976, ref_px * 0.978, ref_px * 0.958
    prev_10d_lo = float(np.min(l3[-11:-1]))
    # Sweep below prev_10d_lo, reclaim strongly in upper 35% of bar (close_pos >= 0.65)
    l3[-1] = prev_10d_lo * 0.985
    o3[-1] = prev_10d_lo * 0.995
    c3[-1] = prev_10d_lo * 1.018
    h3[-1] = prev_10d_lo * 1.022
    v3[-1] = 4_200_000.0

    meta_u3 = sp_mod.SymbolMeta(symbol="MSFT", market="US", sector="US_CLOUD", liquidity_pct_rank=88.0)
    sig_u3 = sp_mod.eval_us_connors_mr(o3, h3, l3, c3, v3, meta_u3)
    assert sig_u3 is not None
    assert sig_u3.pod_id == "US_CONNORS_MR"
    assert sig_u3.diagnostics["liquidity_sweep_reclaim"] is True
    assert float(sig_u3.diagnostics["close_pos"]) >= 0.65
    assert sig_u3.exit_contract.stop_price == round(float(l3[-1]) * 0.992, 4)

    # Negative: weak close failing to reclaim prev_10d_lo -> rejected
    c3_bad = c3.copy()
    c3_bad[-1] = prev_10d_lo * 0.992
    assert sp_mod.eval_us_connors_mr(o3, h3, l3, c3_bad, v3, meta_u3) is None


# ---------------------------------------------------------------------------
# 5. CN 3 Pods: RRG Consensus + Overheat Freeze, Ice-Point >=2.8% Amp, 20cm HTF
# ---------------------------------------------------------------------------


def test_cn_pods_rrg_consensus_icepoint_resilient_and_20cm_htf() -> None:
    """Verify CN Pod 1 overheat freeze, CN Pod 2 <2.8% slow-bank filter, and CN Pod 3 300/688-only guard."""
    # --- CN Pod 1: RRG Leading/Improving divergence-to-consensus + sentiment_crowded=True freeze ---
    o1, h1, l1, c1, v1 = _stochastic_ohlcv(4044, n_bars=85, start_px=40.0, drift=0.001, sigma=0.007, base_vol=2_000_000.0)
    t0 = 81  # 3 days ago: >=6% & >=1.6x vol launch bar
    prev_c = float(c1[t0 - 1])
    o1[t0] = prev_c * 1.008
    c1[t0] = prev_c * 1.085
    l1[t0] = prev_c * 1.002
    h1[t0] = prev_c * 1.092
    v1[t0] = 4_800_000.0
    # 2 days shrunk-volume pullback holding above launch body bottom & MA10
    o1[82], h1[82], l1[82], c1[82], v1[82] = prev_c * 1.080, prev_c * 1.084, prev_c * 1.052, prev_c * 1.064, 2_500_000.0
    o1[83], h1[83], l1[83], c1[83], v1[83] = prev_c * 1.062, prev_c * 1.066, prev_c * 1.046, prev_c * 1.056, 2_200_000.0
    # Today bullish consensus reclaim
    o1[84], h1[84], l1[84], c1[84], v1[84] = prev_c * 1.058, prev_c * 1.112, prev_c * 1.055, prev_c * 1.106, 3_800_000.0

    meta_c1 = sp_mod.SymbolMeta(
        symbol="601138.SH",
        market="CN",
        sector="CN_AI",
        rs_pct_rank=84.0,
        liquidity_pct_rank=88.0,
        sector_rrg_quadrant="LEADING",
        sentiment_crowded=False,
    )
    sig_c1 = sp_mod.eval_cn_leader_first_yin(o1, h1, l1, c1, v1, meta_c1)
    assert sig_c1 is not None
    assert sig_c1.tactical_tag == "主线分歧转一致"

    # sentiment_crowded=True MUST freeze CN Pod 1 completely
    meta_c1_hot = sp_mod.SymbolMeta(**{**meta_c1.__dict__, "sentiment_crowded": True, "sentiment_level": "OVERHEAT"})
    assert sp_mod.eval_cn_leader_first_yin(o1, h1, l1, c1, v1, meta_c1_hot) is None

    # --- CN Pod 2: Ice-point/RISK_OFF resilient rebound (>=2.8% 20d avg amplitude) filters out <2.8% slow bank ---
    _, _, _, b_cn, _ = _stochastic_ohlcv(5055, n_bars=90, start_px=4.0, drift=0.0002, sigma=0.006)
    b_cn[-6:] = b_cn[-7] * np.linspace(0.992, 0.945, 6)  # index drops -5.5% in 5d

    # Elastic survivor with ~3.8% 20d avg amplitude + volume-backed rebound (+3.2%, 1.4x vol) above MA60
    o2, h2, l2, c2, v2 = _stochastic_ohlcv(5056, n_bars=90, start_px=45.0, drift=0.0018, sigma=0.018, base_vol=3_000_000.0)
    h2[-25:] = np.maximum(o2[-25:], c2[-25:]) * 1.020
    l2[-25:] = np.minimum(o2[-25:], c2[-25:]) * 0.980
    # 3d shrunk-vol stabilization holding above MA60
    base_lv = float(c2[-6])
    for idx in (-4, -3, -2):
        c2[idx] = base_lv * 0.995
        o2[idx] = base_lv * 1.002
        h2[idx] = base_lv * 1.018
        l2[idx] = base_lv * 0.980
        v2[idx] = 2_100_000.0
    # Today volume-backed rebound bar (+3.4%, 1.45x MA20 vol)
    o2[-1] = c2[-2] * 1.002
    l2[-1] = c2[-2] * 0.996
    c2[-1] = c2[-2] * 1.034
    h2[-1] = c2[-2] * 1.038
    v2[-1] = 4_400_000.0

    meta_c2 = sp_mod.SymbolMeta(
        symbol="300308.SZ",
        market="CN",
        sector="CN_AI",
        rs_pct_rank=85.0,
        liquidity_pct_rank=90.0,
        regime_state="RISK_OFF",
        sentiment_level="FREEZE",
        sentiment_freeze=True,
    )
    sig_c2 = sp_mod.eval_cn_freeze_survivor(o2, h2, l2, c2, v2, meta_c2, benchmark_close=b_cn)
    assert sig_c2 is not None
    assert sig_c2.pod_id == "CN_FREEZE_SURVIVOR"
    assert float(sig_c2.diagnostics["avg_amp_20d_pct"]) >= 2.80

    # Slow bank with ~2.1% 20d avg amplitude (< 2.8% hard floor, even though ATR% ~ 1.8% > 1.6%) MUST be filtered out!
    o_bk, h_bk, l_bk, c_bk, v_bk = _stochastic_ohlcv(5057, n_bars=90, start_px=7.0, drift=0.0012, sigma=0.007, base_vol=8_000_000.0)
    h_bk[-25:] = c_bk[-25:] * 1.0105
    l_bk[-25:] = c_bk[-25:] * 0.9895  # daily amplitude ~ 2.1% < 2.8%
    o_bk[-1] = c_bk[-2] * 1.001
    c_bk[-1] = c_bk[-2] * 1.022
    h_bk[-1] = c_bk[-1] * 1.003
    l_bk[-1] = o_bk[-1] * 0.997
    v_bk[-1] = 12_000_000.0
    meta_bank = sp_mod.SymbolMeta(**{**meta_c2.__dict__, "symbol": "601398.SH", "sector": "CN_BANK"})
    assert sp_mod.eval_cn_freeze_survivor(o_bk, h_bk, l_bk, c_bk, v_bk, meta_bank, benchmark_close=b_cn) is None

    # --- CN Pod 3: 300/688 20cm HTF upper-1/3 shelf (C_i >= L + 0.66*(H-L)) & 600* mainboard blocked ---
    o3, h3, l3, c3, v3 = _stochastic_ohlcv(6066, n_bars=85, start_px=35.0, drift=0.001, sigma=0.010, base_vol=2_000_000.0)
    k0 = 79
    pc3 = float(c3[k0 - 1])
    o3[k0] = pc3 * 1.005
    l3[k0] = pc3 * 0.998
    c3[k0] = pc3 * 1.125  # +12.5% >= 9%
    h3[k0] = pc3 * 1.132
    v3[k0] = 5_800_000.0  # 2.9x MA20 vol >= 1.8x
    upper_1_3 = float(l3[k0]) + 0.66 * (float(h3[k0]) - float(l3[k0]))
    for idx, fc in enumerate([c3[k0] * 0.992, c3[k0] * 0.988, c3[k0] * 0.996, c3[k0] * 0.994], start=k0 + 1):
        c3[idx] = fc
        o3[idx] = fc * 0.997
        h3[idx] = c3[k0] * 1.010  # <= H_k0 * 1.06
        l3[idx] = max(upper_1_3, fc * 0.988)
        v3[idx] = 2_400_000.0
    o3[-1], l3[-1], c3[-1], h3[-1], v3[-1] = c3[k0] * 0.995, c3[k0] * 0.992, c3[k0] * 1.028, c3[k0] * 1.032, 4_500_000.0

    meta_300 = sp_mod.SymbolMeta(symbol="300502.SZ", market="CN", sector="CN_COMM", rs_pct_rank=88.0, liquidity_pct_rank=90.0)
    meta_688 = sp_mod.SymbolMeta(**{**meta_300.__dict__, "symbol": "688041.SH"})
    meta_600 = sp_mod.SymbolMeta(**{**meta_300.__dict__, "symbol": "600519.SH"})

    sig_300 = sp_mod.eval_cn_20cm_htf_breakout(o3, h3, l3, c3, v3, meta_300)
    sig_688 = sp_mod.eval_cn_20cm_htf_breakout(o3, h3, l3, c3, v3, meta_688)
    assert sig_300 is not None and sig_300.pod_id == "CN_20CM_HTF"
    assert sig_300.exit_contract.stop_price < upper_1_3
    assert sig_688 is not None and sig_688.pod_id == "CN_20CM_HTF"
    # Mainboard 600* MUST NEVER trigger CN Pod 3
    assert sp_mod.eval_cn_20cm_htf_breakout(o3, h3, l3, c3, v3, meta_600) is None
    # Runaway flag high (> H_k0 * 1.06) MUST be rejected
    h3_runaway = h3.copy()
    h3_runaway[k0 + 2] = h3[k0] * 1.09
    assert sp_mod.eval_cn_20cm_htf_breakout(o3, h3_runaway, l3, c3, v3, meta_300) is None


# ---------------------------------------------------------------------------
# 6. Self-Critique Dead-Angles A/B/C, Track-Tactic Parity & CN L0->L1 Sector Coverage
# ---------------------------------------------------------------------------


def test_near_52w_high_pullback_never_labeled_bottom_ignition_and_value_pe_copy() -> None:
    """Dead-Angle A: -4.8% off 52w high in PULLBACK_DIP MUST NOT carry 底部启动/底部潜伏 or 高景气成长溢价 on coal/utility."""
    from backend.conviction_engine import build_valuation_tag_and_score
    from backend.self_critique_gate import enforce_card_consistency

    shenhua_card = {
        "symbol": "601088.SH",
        "name": "中国神华",
        "market": "CN",
        "asset_class": "equity",
        "cluster": "CN_ENERGY",
        "signal_track": "PULLBACK_DIP",
        "category": "ignition",
        "category_label": "底部启动",
        "tactic": "底部启动",
        "tactical_tag": "底部潜伏",
        "bottom_vol_ignition": True,
        "drawdown_52w_pct": 4.8,
        "valuation": {
            "forward_pe": 14.5,
            "pe_discount_pct": -16.0,
            "drawdown_52w_pct": 4.8,
            "quality_grade": "A",
            "ni_yoy_pct": 26.0,
        },
        "valuation_tag": "高景气成长溢价 (14.50x 动态PE / 较同业中枢溢价16.0%)",
        "catalyst_note": "底部启动放量信号，低位潜伏配置。",
        "indicators": {"dist_high252_pct": -4.8, "pos60_pct": 46.0, "resid_ir60": 0.65},
        "reasoning": {"why_now": "底部启动叠加高景气成长溢价", "short_why": "底部潜伏"},
    }
    res = enforce_card_consistency(shenhua_card)
    assert res["critique_passed"] is True
    assert res["bottom_vol_ignition"] is False
    assert res["category"] == "dip"
    assert res["category_label"] == "强势回踩"
    assert res["tactic"] == "强势回踩"
    for forbidden in ("底部启动", "底部潜伏", "低位潜伏", "高景气成长溢价"):
        assert forbidden not in res["category_label"]
        assert forbidden not in res["tactic"]
        assert forbidden not in res["tactical_tag"]
        assert forbidden not in res["valuation_tag"]
        assert forbidden not in res["catalyst_note"]
        assert forbidden not in res["reasoning"]["why_now"]
    assert "估值高于同业中枢" in res["valuation_tag"]

    # Upstream valuation tag builder must also refuse 高景气成长溢价 on traditional coal/utility stocks
    v_tag, _ = build_valuation_tag_and_score(
        "CN",
        {"symbol": "601088.SH", "name": "中国神华", "cluster": "CN_ENERGY", "asset_class": "equity"},
        {"trailing_pe": 29.0, "pe_discount_pct": -14.0, "quality_grade": "A", "ni_yoy_pct": 28.0},
        "dip",
    )
    assert "高景气成长溢价" not in v_tag
    assert "估值高于同业中枢" in v_tag

    # Generic non-pod PULLBACK_DIP card must never retain contradictory 右侧主升 tactic
    generic_pb = enforce_card_consistency(
        {
            "symbol": "000333.SZ",
            "name": "美的集团",
            "market": "CN",
            "asset_class": "equity",
            "signal_track": "PULLBACK_DIP",
            "category": "leader",
            "category_label": "右侧主升",
            "tactic": "右侧主升",
            "tactical_tag": "右侧主升",
            "indicators": {"dist_high252_pct": -18.5, "pos60_pct": 48.0, "resid_ir60": 0.8},
        }
    )
    assert generic_pb["category"] == "dip"
    assert generic_pb["category_label"] != "右侧主升"
    assert generic_pb["tactic"] != "右侧主升"


def test_pullback_dip_high_osr_triggers_score_deduction_and_bounce_warning() -> None:
    """Dead-Angle C: osr >= 0.65 in PULLBACK_DIP must deduct 6~10 pts, cap tier at B, and warn fast bounce only."""
    from backend.self_critique_gate import enforce_card_consistency

    tcl_card = {
        "symbol": "000100.SZ",
        "name": "TCL科技",
        "market": "CN",
        "asset_class": "equity",
        "signal_track": "PULLBACK_DIP",
        "category": "dip",
        "category_label": "错杀回撤",
        "conviction_score": 78,
        "raw_total_score": 78,
        "conviction_tier": "A",
        "rank_score": 79.0,
        "dual_track": {"assigned_track": "PULLBACK_DIP", "track_b_eligible": True, "track_b_score": 76.0},
        "decision_plan": {"conviction_score": 78, "conviction_tier": "A", "core_resistance_notes": []},
    }
    res = enforce_card_consistency(tcl_card, osr=0.74, vol_thrust=1.05)
    assert res["critique_passed"] is True
    assert res["conviction_score"] == 70  # 78 - 8 = 70
    assert res["conviction_tier"] == "B"  # A-tier capped at B
    assert res["decision_plan"]["conviction_tier"] == "B"
    assert float(res["dual_track"]["track_b_score"]) == 68.0
    assert any("pullback_high_osr_penalty" in a for a in res["critique_adjustments"])
    assert any("上方密集套牢区（OSR 0.74），仅限快进快出博反抽" in n for n in res["core_resistance_notes"])


def test_extreme_crowding_plus_high_ivol_penalized_and_demoted_in_leader_track() -> None:
    """Dead-Angle B: sector crowding >= 95% + high IVOL in RIGHT_SIDE_LEADER must deduct score, cap B, and lose #1 seat."""
    from backend.regime_router import route_dual_track_portfolio
    from backend.self_critique_gate import enforce_card_consistency

    crowded_leader = enforce_card_consistency(
        {
            "symbol": "000700.SZ",
            "name": "模塑科技",
            "market": "CN",
            "asset_class": "equity",
            "cluster": "CN_AUTO",
            "signal_track": "RIGHT_SIDE_LEADER",
            "category": "leader",
            "category_label": "右侧主升",
            "action": "BUY_BREAKOUT",
            "conviction_score": 76,
            "conviction_tier": "A",
            "rank_score": 88.0,
            "sector_crowding_pct": 99.0,
            "quant_signals": {"high_ivol_top_decile": True},
            "indicators": {
                "dist_high252_pct": -3.0,
                "ret_60d_pct": 42.0,
                "resid_ir60": 1.35,
                "above_bbi": True,
                "rs_new_high_60": True,
            },
            "rs_pct_rank": 0.96,
            "liquidity_pct_rank": 0.92,
            "track_a_liquidity_ok": True,
            "avg_amount_20d_yi": 18.0,
            "trade_plan": {"price": 10.0, "stop_loss": 9.2, "ideal_buy_low": 9.7, "ideal_buy_high": 10.1, "target_1": 11.2, "target_2": 12.0},
        }
    )
    assert crowded_leader["crowded_high_ivol_penalized"] is True
    assert crowded_leader["conviction_score"] == 66  # 76 - 10
    assert crowded_leader["conviction_tier"] == "B"
    assert crowded_leader["action"] == "WAIT_PULLBACK"
    assert any("crowded_high_ivol_leader_penalty" in a for a in crowded_leader["critique_adjustments"])

    clean_leader = enforce_card_consistency(
        {
            "symbol": "300760.SZ",
            "name": "迈瑞医疗",
            "market": "CN",
            "asset_class": "equity",
            "cluster": "CN_PHARMA",
            "signal_track": "RIGHT_SIDE_LEADER",
            "category": "leader",
            "category_label": "右侧主升",
            "action": "BUY_NOW",
            "conviction_score": 84,
            "conviction_tier": "A",
            "rank_score": 85.0,
            "sector_crowding_pct": 58.0,
            "quant_signals": {"high_ivol_top_decile": False},
            "indicators": {
                "dist_high252_pct": -6.0,
                "ret_60d_pct": 24.0,
                "resid_ir60": 1.15,
                "above_bbi": True,
                "rs_new_high_60": True,
            },
            "rs_pct_rank": 0.90,
            "liquidity_pct_rank": 0.94,
            "track_a_liquidity_ok": True,
            "avg_amount_20d_yi": 25.0,
            "trade_plan": {"price": 260.0, "stop_loss": 245.0, "ideal_buy_low": 255.0, "ideal_buy_high": 262.0, "target_1": 285.0, "target_2": 305.0},
        }
    )
    routed, _ = route_dual_track_portfolio(
        [crowded_leader, clean_leader],
        market="CN",
        regime_result={"regime_state": "RISK_ON"},
        max_picks=6,
    )
    assert routed[0]["symbol"] == "300760.SZ", "Clean A-tier leader must rank #1 ahead of 99%-crowded high-IVOL stock"


def test_cn_l0_to_l1_industry_resolution_prevents_unknown_bucket_starvation(tmp_path: Path) -> None:
    """Verify CN L0->L1 maps real A-share rows via industry/SW/name/sub-board instead of dumping 85%+ into UNKNOWN."""
    real_samples = [
        ("601088.SH", "中国神华", ""),
        ("000100.SZ", "TCL科技", "光学光电子"),
        ("300760.SZ", "迈瑞医疗", "医疗器械"),
        ("000700.SZ", "模塑科技", "汽车零部件"),
        ("600519.SH", "贵州茅台", ""),
        ("688981.SH", "中芯国际", ""),
        ("601318.SH", "中国平安", ""),
        ("002594.SZ", "比亚迪", ""),
        ("300750.SZ", "宁德时代", ""),
        ("600036.SH", "招商银行", ""),
        ("601899.SH", "紫金矿业", ""),
        ("000333.SZ", "美的集团", ""),
        ("600900.SH", "长江电力", ""),
        ("601888.SH", "中国中免", ""),
        ("600309.SH", "万华化学", ""),
        ("600150.SH", "中国船舶", ""),
        ("002475.SZ", "立讯精密", ""),
        ("300059.SZ", "东方财富", ""),
        ("600030.SH", "中信证券", ""),
        ("600600.SH", "青岛啤酒", ""),
    ]
    # Generate 420 realistic L0 anomaly rows (including holding-company names without f100 industry)
    prefixes = ("600", "601", "603", "688", "000", "002", "300", "301")
    name_roots = (
        "华芯微电", "神州软件", "康泰生物", "精工机械", "远洋航运", "天赐新材",
        "东方电力", "北方矿业", "国信证券", "海信家电", "中航防务", "阳光光伏",
        "厦门国贸", "浙江东方", "鲁信实业", "申达股份",
    )
    l0_batch: list[dict[str, Any]] = []
    for idx, (sym, nm, ind_lbl) in enumerate(real_samples):
        l0_batch.append(
            {
                "symbol": sym,
                "name": nm,
                "industry": ind_lbl,
                "price": 30.0 + idx,
                "prev_close": 29.0 + idx,
                "turnover_yi": 6.0 + (idx % 5),
                "float_cap_yi": 200.0,
                "vol_ratio": 1.8,
            }
        )
    for k in range(400):
        pfx = prefixes[k % len(prefixes)]
        sfx = "SH" if pfx.startswith("6") else "SZ"
        sym_k = f"{pfx}{100 + (k % 800):03d}.{sfx}"
        if any(r["symbol"] == sym_k for r in l0_batch):
            continue
        nm_k = f"{name_roots[k % len(name_roots)]}"
        l0_batch.append(
            {
                "symbol": sym_k,
                "name": nm_k,
                "price": 20.0 + (k % 30),
                "prev_close": 19.2 + (k % 30),
                "turnover_yi": 3.2 + (k % 9) * 0.5,
                "float_cap_yi": 85.0 + (k % 120),
                "vol_ratio": 1.9,
            }
        )

    added, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        max_additions=360,
        cache_dir=tmp_path,
        l0_rows=l0_batch,
        trade_date="2026-12-11",
    )
    exp_disk = json.loads((tmp_path / "dynamic_universe_expansion_CN.json").read_text(encoding="utf-8"))
    audit = exp_disk["ttl_sector_audit"]
    unk_count = int((audit.get("sector_counts") or {}).get("UNKNOWN") or 0)
    assert unk_count == 0, f"Live L0 rows must map to industry or board bucket, got UNKNOWN={unk_count}"
    assert len(added) >= 320, f"Expected L1 dynamic budget (~360) to fill without UNKNOWN starvation, got {len(added)}"


def test_bidirectional_track_tactic_alignment_and_rule2_high_pos_regression() -> None:
    """Verify RIGHT_SIDE_LEADER forbids pullback/bottom tags, PULLBACK_DIP forbids leader tags, and Rule 2 高位博弈 is never overwritten."""
    # 1. Reverse misalignment: CVNA on RIGHT_SIDE_LEADER tagged 错杀回撤 with pos60=94.1% -> calibrated to 高位博弈
    cvna_high = enforce_card_consistency(
        {
            "symbol": "CVNA",
            "name": "Carvana",
            "market": "US",
            "asset_class": "equity",
            "signal_track": "RIGHT_SIDE_LEADER",
            "category": "dip",
            "category_label": "错杀回撤",
            "tactic": "错杀回撤",
            "tactical_tag": "错杀回撤",
            "action": "BUY_NOW",
            "conviction_score": 76,
            "conviction_tier": "A",
            "indicators": {
                "pos60_pct": 94.1,
                "dist_high252_pct": -19.0,
                "ema20": 195.0,
            },
            "trade_plan": {"price": 210.0, "stop_loss": 196.0},
        }
    )
    assert cvna_high["tactic"] == "高位博弈"
    assert cvna_high["category_label"] == "高位博弈"
    assert cvna_high["category"] == "leader"
    assert any("rule2_high_pos_aligned(高位博弈)" in a for a in cvna_high["critique_adjustments"])

    # 2. Mid-position RIGHT_SIDE_LEADER mistakenly carrying 错杀回撤 / 底部启动 / 强势回踩 -> aligned to 右侧主升
    for bad_tag in ("错杀回撤", "底部启动", "强势回踩", "观察等待"):
        mid_leader = enforce_card_consistency(
            {
                "symbol": "ABBV",
                "name": "AbbVie",
                "market": "US",
                "asset_class": "equity",
                "signal_track": "RIGHT_SIDE_LEADER",
                "category": "dip",
                "category_label": bad_tag,
                "tactic": bad_tag,
                "tactical_tag": bad_tag,
                "action": "BUY_NOW",
                "conviction_score": 72,
                "conviction_tier": "B",
                "indicators": {
                    "pos60_pct": 58.0,
                    "dist_high252_pct": -16.5,
                    "ema20": 182.0,
                },
                "trade_plan": {"price": 186.0, "stop_loss": 176.0},
            }
        )
        assert mid_leader["tactic"] == "右侧主升", f"RIGHT_SIDE_LEADER must forbid {bad_tag}"
        assert mid_leader["category_label"] == "右侧主升"
        assert any("track_tactic_aligned(右侧主升)" in a for a in mid_leader["critique_adjustments"])

    # 3. Rule 2 override regression: 300760.SZ 迈瑞医疗 (pos60=91.6%, dist252=-9.0%, RIGHT_SIDE_LEADER, pod=None)
    # MUST trigger rule2_high_pos_aligned(高位博弈) and NEVER be overwritten back to 右侧主升!
    mindray = enforce_card_consistency(
        {
            "symbol": "300760.SZ",
            "name": "迈瑞医疗",
            "market": "CN",
            "asset_class": "equity",
            "signal_track": "RIGHT_SIDE_LEADER",
            "category": "leader",
            "category_label": "右侧主升",
            "tactic": "右侧主升",
            "tactical_tag": "右侧主升",
            "action": "BUY_NOW",
            "conviction_score": 77,
            "conviction_tier": "A",
            "indicators": {
                "pos60_pct": 91.6,
                "dist_high252_pct": -9.0,
                "ema20": 250.0,
            },
            "trade_plan": {"price": 262.0, "stop_loss": 246.0},
        }
    )
    assert mindray["tactic"] == "高位博弈"
    assert mindray["tactical_tag"] == "高位博弈"
    assert mindray["category_label"] == "高位博弈"
    assert any("rule2_high_pos_aligned(高位博弈)" in a for a in mindray["critique_adjustments"])

    # 4. Active breakout Pod on RIGHT_SIDE_LEADER preserves specific Pod name and pod_id
    htf_leader = enforce_card_consistency(
        {
            "symbol": "688692.SH",
            "name": "达梦数据",
            "market": "CN",
            "asset_class": "equity",
            "signal_track": "RIGHT_SIDE_LEADER",
            "category": "leader",
            "category_label": "右侧主升",
            "strategy_pod": {
                "pod_id": "CN_20CM_HTF",
                "pod_ids": ["CN_20CM_HTF"],
                "pod_label": "20cm强势揉搓突破",
                "tactical_tag": "20cm强势揉搓突破",
            },
            "indicators": {"pos60_pct": 88.0, "dist_high252_pct": -5.0},
            "trade_plan": {"price": 320.0, "stop_loss": 298.0},
        }
    )
    assert htf_leader["pod_id"] == "CN_20CM_HTF"
    assert htf_leader["tactic"] == "20cm强势揉搓突破"

    # 5. PULLBACK_DIP strictly forbids 右侧主升 / 高位博弈 (low/mid pos -> 回踩低吸, high pos -> 强势回踩)
    pb_wrong = enforce_card_consistency(
        {
            "symbol": "600519.SH",
            "name": "贵州茅台",
            "market": "CN",
            "asset_class": "equity",
            "signal_track": "PULLBACK_DIP",
            "category": "leader",
            "category_label": "右侧主升",
            "tactic": "右侧主升",
            "tactical_tag": "右侧主升",
            "indicators": {"pos60_pct": 42.0, "dist_high252_pct": -18.0},
            "trade_plan": {"price": 1520.0, "stop_loss": 1445.0},
        }
    )
    assert pb_wrong["tactic"] == "回踩低吸"
    assert pb_wrong["category"] == "dip"
    assert any("track_tactic_aligned(回踩低吸)" in a for a in pb_wrong["critique_adjustments"])

    pb_high_wrong = enforce_card_consistency(
        {
            "symbol": "000333.SZ",
            "name": "美的集团",
            "market": "CN",
            "asset_class": "equity",
            "signal_track": "PULLBACK_DIP",
            "category": "leader",
            "category_label": "右侧主升",
            "tactic": "高位博弈",
            "tactical_tag": "高位博弈",
            "indicators": {"pos60_pct": 78.0, "dist_high252_pct": -8.0},
            "trade_plan": {"price": 74.0, "stop_loss": 70.2},
        }
    )
    assert pb_high_wrong["tactic"] == "强势回踩"
    assert pb_high_wrong["category"] == "dip"
    assert any("track_tactic_aligned(强势回踩)" in a for a in pb_high_wrong["critique_adjustments"])


def test_pod_hit_counts_telemetry_and_rebalance_memory_release() -> None:
    """Verify _build_pod_hit_counts reports all Phase 3B Pods and release_rebalance_memory executes cleanly."""
    import backend.picks_engine as pe

    us_counts = pe._build_pod_hit_counts(
        "US",
        orthogonal_pod_routing={
            "routing_audit": {
                "pod_trigger_counts": {
                    "US_PEAD_AVWAP": 4,
                    "US_VCP_PIVOT": 3,
                    "US_CONNORS_MR": 12,
                    "etf_momentum": 9,
                }
            }
        },
        top_picks=[
            {"symbol": "NVDA", "strategy_pod": {"pod_id": "US_VCP_PIVOT", "pod_ids": ["US_VCP_PIVOT"]}},
            {"symbol": "LLY", "strategy_pod": {"pod_id": "US_PEAD_AVWAP", "pod_ids": ["US_PEAD_AVWAP"]}},
        ],
        etf_top_picks=[
            {"symbol": "SMH", "strategy_pod": {"pod_id": "etf_momentum", "pod_ids": ["etf_momentum"]}},
        ],
    )
    assert us_counts["market"] == "US"
    assert us_counts["phase3b_core_pods"] == {"US_PEAD_AVWAP": 4, "US_VCP_PIVOT": 3, "US_CONNORS_MR": 12}
    assert us_counts["equity_universe_pod_hits"] == 19
    assert us_counts["top_picks_pod_hits"] == 2
    assert us_counts["by_pod"]["US_VCP_PIVOT"]["top_picks_hits"] == 1
    assert us_counts["by_pod"]["etf_momentum"]["etf_top_picks_hits"] == 1

    cn_counts = pe._build_pod_hit_counts(
        "CN",
        orthogonal_pod_routing={
            "routing_audit": {
                "sentiment_freeze": True,
                "pod_trigger_counts": {
                    "CN_LEADER_FIRST_YIN": 0,
                    "CN_FREEZE_SURVIVOR": 7,
                    "CN_20CM_HTF": 0,
                    "CN_LOCK_LEFT_PEAK": 2,
                    "etf_momentum": 11,
                },
            }
        },
        top_picks=[
            {"symbol": "300454.SZ", "strategy_pod": {"pod_id": "CN_FREEZE_SURVIVOR", "pod_ids": ["CN_FREEZE_SURVIVOR"]}},
        ],
        etf_top_picks=[],
    )
    assert cn_counts["phase3b_core_pods"] == {
        "CN_LEADER_FIRST_YIN": 0,
        "CN_FREEZE_SURVIVOR": 7,
        "CN_20CM_HTF": 0,
    }
    assert cn_counts["regime_gated_pods"] == {
        "CN_LEADER_FIRST_YIN": "SENTIMENT_FREEZE_CIRCUIT_BREAKER",
        "CN_20CM_HTF": "SENTIMENT_FREEZE_CIRCUIT_BREAKER",
    }
    assert cn_counts["equity_universe_pod_hits"] == 9
    assert cn_counts["by_pod"]["CN_FREEZE_SURVIVOR"]["top_picks_hits"] == 1

    # Verify disk-backed equity frame compaction preserves base_stats, ETF frames, is_warm(), lazy reload & full re-hydration
    import tempfile
    import time as _time
    from backend.cn_realtime_engine import CNUniverseWarmCache

    with tempfile.TemporaryDirectory() as tmp_d:
        csv_eq = Path(tmp_d) / "300760.SZ.csv"
        dates = pd.date_range("2026-07-01", periods=80, freq="B", tz="UTC")
        df_disk = pd.DataFrame(
            {
                "timestamp": dates.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "open": np.linspace(200.0, 240.0, 80),
                "high": np.linspace(202.0, 242.0, 80),
                "low": np.linspace(198.0, 238.0, 80),
                "close": np.linspace(201.0, 241.0, 80),
                "volume": np.full(80, 3_000_000.0),
            }
        )
        df_disk.to_csv(csv_eq, index=False)

        c_test = CNUniverseWarmCache()
        df_loaded = c_test._load_symbol_frame_from_disk("300760.SZ", {"csv_path": str(csv_eq)})
        assert len(df_loaded) == 80
        c_test.frames = {"510300.SH": df_loaded.copy(), "300760.SZ": df_loaded.copy(), "INMEM.SZ": df_loaded.copy()}
        c_test.meta_map = {
            "510300.SH": {"asset_class": "etf"},
            "300760.SZ": {"asset_class": "equity", "csv_path": str(csv_eq)},
            "INMEM.SZ": {"asset_class": "equity"},
        }
        c_test.loaded_trade_day = "2026-12-11"
        c_test.warmed_at = _time.monotonic()

        evicted_cnt = c_test.trim_transient_buffers(drop_spots=True, compact_equity_frames=True)
        assert evicted_cnt == 1
        assert "300760.SZ" not in c_test.frames
        assert "510300.SH" in c_test.frames
        assert "INMEM.SZ" in c_test.frames  # in-memory-only frame without disk backing is never lost
        assert "300760.SZ" in c_test.base_stats
        assert c_test.is_warm("2026-12-11") is True

        # Lazy on-demand disk reload in get_overlaid_frame
        lazy_df = c_test.get_overlaid_frame("300760.SZ")
        assert lazy_df is not None and len(lazy_df) == 80

        # Pre-rebalance hydration restores disk-backed equity frames
        assert c_test.hydrate_missing_disk_frames() == 3
        assert "300760.SZ" in c_test.frames

    pe._LIVE_FUND_STORE = object()  # type: ignore[assignment]
    mem_res = pe.release_rebalance_memory("ALL")
    assert pe._LIVE_FUND_STORE is None
    assert mem_res["market"] == "ALL"
    assert isinstance(mem_res["evicted_equity_frames"], int)
    assert isinstance(mem_res["gc_collected"], int)
    assert isinstance(mem_res["malloc_trimmed"], bool)


def test_high_osr_cannot_escape_via_cn_freeze_survivor_into_leader_or_a_tier() -> None:
    """000100.SZ regression: osr=0.74 hitting CN_FREEZE_SURVIVOR can NEVER enter RIGHT_SIDE_LEADER or earn A-tier."""
    from backend.conviction_engine import enforce_hard_risk_gates
    from backend.regime_router import evaluate_dual_track_profile
    from backend.self_critique_gate import enforce_card_consistency

    raw_tcl = {
        "symbol": "000100.SZ",
        "name": "TCL科技",
        "market": "CN",
        "asset_class": "equity",
        "cluster": "CN_TECH",
        "osr": 0.74,
        "osr_vol_thrust": 1.08,
        "category": "leader",
        "category_label": "高位博弈",
        "action": "BUY_BREAKOUT",
        "conviction_score": 76,
        "raw_total_score": 76,
        "conviction_tier": "A",
        "rank_score": 82.0,
        "avg_amount_20d_yi": 48.0,
        "liquidity_pct_rank": 0.95,
        "full_universe_rs_pct_rank": 0.88,
        "track_a_liquidity_ok": True,
        "overhead_supply_pct": 18.0,
        "stage": {"code": "STAGE_2_UPTREND", "short_cn": "二阶段主升"},
        "indicators": {
            "dist_high252_pct": -6.5,
            "ret_60d_pct": 24.0,
            "resid_ir60": 0.92,
            "vol_ratio20": 1.18,
            "above_bbi": True,
        },
        "trade_plan": {"price": 5.12, "stop_loss": 4.86, "ideal_buy_low": 5.02, "ideal_buy_high": 5.15, "target_1": 5.55, "target_2": 5.88},
        "strategy_pod": {
            "pod_id": "CN_FREEZE_SURVIVOR",
            "pod_ids": ["CN_FREEZE_SURVIVOR"],
            "pod_label": "冰点逆势活口",
            "tactical_tag": "冰点逆势活口",
            "track": "MEAN_REVERSION",
            "pod_score": 88.0,
            "in_buy_zone": True,
            "buy_zone_low": 5.04,
            "buy_zone_high": 5.18,
            "exit_contract": {"stop_price": 4.92, "stop_rule": "跌破冰点止跌低点", "target_rule": "分批止盈", "max_hold_days": 8},
        },
    }

    dt_prof = evaluate_dual_track_profile(raw_tcl, market="CN", regime_state="NEUTRAL")
    assert dt_prof["track_a_eligible"] is False
    assert dt_prof["assigned_track"] == "PULLBACK_DIP"

    escaped_card = {
        **raw_tcl,
        "signal_track": "RIGHT_SIDE_LEADER",
        "signal_track_label": "主线进攻突破轨",
        "dual_track": {**dt_prof, "track_a_eligible": True, "assigned_track": "RIGHT_SIDE_LEADER"},
        "decision_plan": {"conviction_score": 76, "conviction_tier": "A", "signal_track": "RIGHT_SIDE_LEADER", "core_resistance_notes": []},
    }
    gated = enforce_card_consistency(escaped_card, osr=0.74, vol_thrust=1.08)
    assert gated["signal_track"] == "PULLBACK_DIP"
    assert gated["conviction_tier"] == "B"
    assert gated["conviction_score"] <= 68
    assert gated["decision_plan"]["conviction_tier"] == "B"
    assert gated["decision_plan"]["signal_track"] == "PULLBACK_DIP"
    assert any(a.startswith("high_osr_leader_downgraded") for a in gated["critique_adjustments"])
    assert any(a.startswith("pullback_high_osr_penalty") for a in gated["critique_adjustments"])

    # Even if downstream allocator re-runs enforce_hard_risk_gates with score >= 75, tier remains locked <= B
    _, alloc_tier, _, gate_rs = enforce_hard_risk_gates(
        gated,
        score=79,
        category="dip",
        net_rr=1.85,
        market="CN",
    )
    assert alloc_tier == "B"
    assert any("OSR" in r or "密集套牢" in r for r in gate_rs)

    # Pure right-side chase with osr=0.74, vol_ratio20 < 1.8x, and zero pullback/reversal basis -> outright vetoed
    naked_chase = {
        "symbol": "600999.SH",
        "name": "纯追高无支撑",
        "market": "CN",
        "asset_class": "equity",
        "signal_track": "RIGHT_SIDE_LEADER",
        "category": "leader",
        "action": "BUY_BREAKOUT",
        "conviction_score": 77,
        "conviction_tier": "A",
        "indicators": {"vol_ratio20": 1.05, "above_bbi": False, "liquidity_sweep_bull": False, "resid_ir60": 0.4},
        "dual_track": {"track_a_eligible": True, "track_b_eligible": False, "assigned_track": "RIGHT_SIDE_LEADER"},
    }
    vetoed_res = enforce_card_consistency(naked_chase, osr=0.74, vol_thrust=1.02)
    assert vetoed_res["critique_passed"] is False
    assert vetoed_res["veto_reason"] == "high_osr_right_side_veto"


def test_cn_freeze_survivor_rejects_high_altitude_overextended_speculative_flyer() -> None:
    """603626.SH regression: >+55% 60d gain & price_pos_60d > 0.88 speculative flyer must NEVER trigger CN_FREEZE_SURVIVOR."""
    _, _, _, b_cn, _ = _stochastic_ohlcv(8101, n_bars=90, start_px=4.0, drift=-0.0005, sigma=0.007, base_vol=9_000_000.0)
    b_cn[-10:] = b_cn[-11] * (1.0 - np.arange(1, 11, dtype=np.float64) * 0.0035)

    o_hi, h_hi, l_hi, c_hi, v_hi = _stochastic_ohlcv(8102, n_bars=90, start_px=18.0, drift=0.0085, sigma=0.026, base_vol=5_000_000.0)
    # Ensure 60d gain > +55% and price_pos_60d > 0.88
    c_hi[-1] = max(float(c_hi[-1]), float(c_hi[-61]) * 1.62)
    o_hi[-1] = c_hi[-1] * 0.975
    h_hi[-1] = max(float(np.max(h_hi[-60:])), c_hi[-1] * 1.012)
    l_hi[-1] = c_hi[-1] * 0.968

    meta_flyer = sp_mod.SymbolMeta(
        symbol="603626.SH",
        market="CN",
        sector="CN_TECH",
        rs_pct_rank=95.0,
        liquidity_pct_rank=88.0,
        regime_state="NEUTRAL",
        sentiment_level="NEUTRAL",
        sentiment_freeze=False,
        has_high_valuation_or_loss_risk=True,
    )
    assert sp_mod.eval_cn_freeze_survivor(o_hi, h_hi, l_hi, c_hi, v_hi, meta_flyer, benchmark_close=b_cn) is None

    # Even under strict FREEZE / RISK_OFF, >+55% 60d gain at pos60 > 0.88 is rejected
    meta_flyer_frz = sp_mod.SymbolMeta(
        **{**meta_flyer.__dict__, "regime_state": "RISK_OFF", "sentiment_level": "FREEZE", "sentiment_freeze": True}
    )
    assert sp_mod.eval_cn_freeze_survivor(o_hi, h_hi, l_hi, c_hi, v_hi, meta_flyer_frz, benchmark_close=b_cn) is None


def test_analyze_stock_wires_strategy_pods_into_playbooks_and_aligns_track_stop_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Step 2 regression: analyze_stock wires Strategy Pods into playbooks (hit >= 1, zero '0/6') and matches list track/score/stop."""
    import json
    import backend.engine as eng

    o_s, h_s, l_s, c_s, v_s = _stochastic_ohlcv(8201, n_bars=120, start_px=26.0, drift=0.0012, sigma=0.021, base_vol=3_200_000.0)
    dates = pd.date_range("2026-06-01", periods=120, freq="B", tz="UTC")
    stock_df = pd.DataFrame(
        {
            "timestamp": dates.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "date_str": dates.strftime("%Y-%m-%d"),
            "open": o_s,
            "high": h_s,
            "low": l_s,
            "close": c_s,
            "volume": v_s,
            "amount": c_s * v_s,
        }
    )
    _, h_b, l_b, c_b, v_b = _stochastic_ohlcv(8202, n_bars=120, start_px=4.0, drift=-0.0006, sigma=0.007, base_vol=20_000_000.0)
    c_b[-10:] = c_b[-11] * (1.0 - np.arange(1, 11, dtype=np.float64) * 0.003)
    bench_df = pd.DataFrame(
        {
            "timestamp": dates.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "date_str": dates.strftime("%Y-%m-%d"),
            "open": c_b * 0.998,
            "high": np.maximum(h_b, c_b * 1.004),
            "low": np.minimum(l_b, c_b * 0.995),
            "close": c_b,
            "volume": v_b,
            "amount": c_b * v_b,
        }
    )
    as_of = str(stock_df["date_str"].iloc[-1])
    px_now = round(float(stock_df["close"].iloc[-1]), 2)
    stop_snap = round(px_now * 0.912, 2)

    snap_card = {
        "symbol": "603100.SH",
        "name": "弹性测试股",
        "market": "CN",
        "asset_class": "equity",
        "as_of_date": as_of,
        "signal_track": "PULLBACK_DIP",
        "signal_track_label": "好票回踩潜伏轨",
        "conviction_score": 66,
        "conviction_tier": "B",
        "campaign_max_pct": 8.0,
        "position_label": "回踩试仓 (8%)",
        "position_tone": "ochre",
        "track_a_liquidity_ok": False,
        "avg_amount_20d_yi": 4.2,
        "liquidity_pct_rank": 0.72,
        "full_universe_rs_pct_rank": 0.84,
        "trade_plan": {
            "price": px_now,
            "ideal_buy_low": round(px_now * 0.975, 2),
            "ideal_buy_high": round(px_now * 0.995, 2),
            "buy_zone_anchor_label": "日线EMA20结构买区",
            "stop_loss": stop_snap,
            "stop_loss_anchor_label": "日线EMA20·沪深主板(10cm)买区止损上限(9.0%)",
            "stop_width_pct": 9.0,
            "target_1": round(px_now * 1.09, 2),
            "target_1_label": "T1",
            "target_2": round(px_now * 1.16, 2),
            "target_2_label": "T2",
            "breakout_trigger": round(px_now * 1.03, 2),
            "chase_redline": round(px_now * 1.07, 2),
            "chase_limit": round(px_now * 1.07, 2),
        },
        "strategy_pod": {
            "pod_id": "CN_FREEZE_SURVIVOR",
            "pod_ids": ["CN_FREEZE_SURVIVOR"],
            "pod_label": "冰点错杀修复",
            "tactical_tag": "冰点错杀修复",
            "track": "MEAN_REVERSION",
            "pod_score": 86.0,
            "last_close": px_now,
            "buy_zone_low": round(px_now * 0.98, 2),
            "buy_zone_high": round(px_now * 1.01, 2),
            "in_buy_zone": True,
            "resonance_count": 1,
            "exit_contract": {
                "stop_price": stop_snap,
                "stop_rule": "跌破冰点止跌低点(-1.2%)即刻止损",
                "target_rule": "反抽EMA10分批止盈",
                "max_hold_days": 8,
            },
            "diagnostics": {"avg_amp_20d_pct": 3.4, "rel_excess_5d_pct": 3.1},
        },
    }
    snap_dir = tmp_path / "data" / "daily_picks"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "latest_CN.json").write_text(
        json.dumps(
            {
                "market": "CN",
                "date": as_of,
                "regime": {"regime": "SELECTIVE", "score": 32.0, "regime_router": {"regime_state": "NEUTRAL"}, "details": {}},
                "mainlines": [{"id": "M1", "title": "测试主线", "score": 64}],
                "top_picks": [snap_card],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class _StubFundStore:
        def get_snapshot(self, market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any]:
            return {"available": True, "source": "PIT_SINA", "grade": "B", "roe_pct": 11.0, "metrics": {"roe_pct": 11.0}}

    monkeypatch.setattr(eng, "APP_ROOT", tmp_path)
    monkeypatch.setattr(eng, "_STOCK_CACHE", {})
    monkeypatch.setattr(eng, "is_market_live_intraday", lambda m, **kw: {"is_intraday": False, "trade_date": as_of, "session": "CN_CLOSED", "label_cn": "已收盘"})
    monkeypatch.setattr(
        eng,
        "fetch_single_stock_live",
        lambda sym: (
            "CN",
            "603100.SH",
            stock_df,
            None,
            {
                "symbol": "603100.SH",
                "name": "弹性测试股",
                "asset_class": "equity",
                "cluster": "CN_TECH",
                "cn_spot_valuation": {"pe_ttm": 28.0, "pe_dyn": 26.0, "pb": 2.9, "total_cap_yi": 68.0},
            },
        ),
    )
    monkeypatch.setattr(eng, "_get_cached_series", lambda sym, force=False: bench_df)
    monkeypatch.setattr(eng, "_get_cached_profile", lambda m, s, ac, force=False: {"status": "OK"})
    monkeypatch.setattr(eng, "_get_cached_macro_snapshot", lambda m, force=False: {})
    monkeypatch.setattr(eng, "_get_cached_news", lambda m, s, n, force=False: {"items": []})
    monkeypatch.setattr(eng, "_get_fund_store", lambda: _StubFundStore())
    monkeypatch.setattr(eng, "_get_calibration", lambda: {})
    monkeypatch.setattr(eng, "load_cn_cluster_pe_cache", lambda: {"CN_TECH": 32.0})
    monkeypatch.setattr(eng, "load_cached_cn_weather", lambda: {})

    res = eng.analyze_stock("603100.SH", force_refresh=True)
    assert res["ok"] is True
    diag = res["diagnosis"]
    trig_pbs = [p for p in diag["playbooks"] if p.get("triggered")]
    assert len(trig_pbs) >= 1
    assert diag["triggered_playbook_count"] == len(trig_pbs) >= 1
    assert any(p.get("is_strategy_pod") and "正交战术" in str(p.get("label") or "") for p in trig_pbs)
    assert diag["signal_track"] == "PULLBACK_DIP"
    assert diag["signal_track_label"] == "好票回踩潜伏轨"
    assert diag["conviction_score"] == 66
    assert diag["conviction_tier"] == "B"
    assert "右侧试错观察" not in str(diag.get("conviction_label") or "")
    assert float(diag["trade_plan"]["stop_loss"]) == stop_snap
    assert float(diag["strategy_pod"]["exit_contract"]["stop_price"]) == stop_snap


def test_us_risk_off_guarantees_tactical_pod_seats_through_router_and_hysteresis() -> None:
    """Step 3.3 regression: US RISK_OFF guarantees 1~2 US_CONNORS_MR / US_PEAD_AVWAP seats through router & hysteresis lock."""
    import backend.picks_engine as pe
    from backend.regime_router import route_dual_track_portfolio

    def _mk_us_cand(sym: str, score: int, tier: str, *, cat: str = "leader", pod_id: str = "", is_etf: bool = False, osr: float = 0.12) -> dict[str, Any]:
        item: dict[str, Any] = {
            "symbol": sym,
            "name": sym,
            "market": "US",
            "asset_class": "etf" if is_etf else "equity",
            "is_etf": is_etf,
            "cluster": "US_BOND" if is_etf else f"US_{sym[:3]}",
            "category": cat,
            "category_label": "防御底仓锚" if is_etf else ("高位博弈" if cat == "leader" else "强势回踩"),
            "tactical_tag": "高位博弈" if cat == "leader" else "强势回踩",
            "action": "BUY_NOW",
            "conviction_score": score,
            "raw_total_score": score,
            "conviction_tier": tier,
            "net_reward_risk": 1.65,
            "critique_passed": True,
            "osr": 0.0 if is_etf else osr,
            "overhead_supply_pct": 62.0 if pod_id == "US_CONNORS_MR" else 18.0,
            "avg_dollar_vol_20d_m": 650.0,
            "liquidity_pct_rank": 0.92,
            "full_universe_rs_pct_rank": 0.85,
            "track_a_liquidity_ok": True,
            "stage": {"code": "STAGE_2_UPTREND", "short_cn": "二阶段主升"},
            "indicators": {"dist_high252_pct": -6.0, "ret_60d_pct": 16.0, "resid_ir60": 0.85, "above_bbi": True, "ret_1d_pct": 1.1},
            "trade_plan": {"price": 120.0, "stop_loss": 114.0, "ideal_buy_low": 118.0, "ideal_buy_high": 121.0, "chase_limit": 128.0, "target_1": 130.0, "target_2": 136.0},
            "veto": {},
        }
        if pod_id:
            item["strategy_pod"] = {
                "pod_id": pod_id,
                "pod_ids": [pod_id],
                "tactical_tag": "慢牛恐慌反抽" if pod_id == "US_CONNORS_MR" else "跳空AVWAP回踩企稳",
                "track": "MEAN_REVERSION" if pod_id == "US_CONNORS_MR" else "OFFENSIVE",
                "pod_score": 89.0,
                "in_buy_zone": True,
            }
        return item

    pool = [
        _mk_us_cand("BIL", 78, "B", cat="hedge", is_etf=True),
        _mk_us_cand("CVNA", 78, "A", cat="leader"),
        _mk_us_cand("COR", 75, "A", cat="leader"),
        _mk_us_cand("AMT", 75, "A", cat="dip"),
        _mk_us_cand("GE", 74, "B", cat="leader"),
        _mk_us_cand("ABBV", 69, "B", cat="leader"),
        _mk_us_cand("MSFT", 71, "B", cat="dip", pod_id="US_CONNORS_MR", osr=0.18),
        _mk_us_cand("NVDA", 72, "B", cat="leader", pod_id="US_PEAD_AVWAP", osr=0.15),
    ]
    routed, _ = route_dual_track_portfolio(
        pool,
        market="US",
        regime_result={"regime_state": "RISK_OFF"},
        max_picks=6,
        max_etf_seats=2,
    )
    routed_syms = {x["symbol"] for x in routed}
    assert {"MSFT", "NVDA"} <= routed_syms

    # Now verify hysteresis lock does NOT wipe out those RISK_OFF tactical pods when 6 non-pod incumbents exist!
    prev_snap = {"top_picks": [pool[0], pool[1], pool[2], pool[3], pool[4], pool[5]]}
    enriched_map = {x["symbol"]: x for x in (pool[:6] + routed)}
    locked, _ = pe._apply_anchor_hysteresis_lock(
        prev_snap,
        enriched_map,
        routed,
        market="US",
        max_picks=6,
        regime_state="RISK_OFF",
    )
    locked_pod_syms = {
        x["symbol"]
        for x in locked
        if not x.get("is_etf") and isinstance(x.get("strategy_pod"), dict) and x["strategy_pod"].get("pod_id")
    }
    assert len(locked_pod_syms) >= 2
    assert {"MSFT", "NVDA"} <= locked_pod_syms


def test_frontend_incumbent_default_collapsed_badge_dedup_and_pod_playbook_sync() -> None:
    """Step 1 & Step 2 frontend contract: incumbent tracking defaults to collapsed, dedupes Pod/calibration badges, wires Pod playbooks."""
    from pathlib import Path
    import re

    html_path = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    spa = html_path.read_text(encoding="utf-8")

    # 1. Default collapsed incumbent tracking state + single-line compact summary without hardcoded `open`
    assert "incumbentExpanded: false," in spa
    inc_fold_match = re.search(r'<details[^>]*id="picksIncumbentFold"[^>]*>', spa)
    assert inc_fold_match is not None
    inc_tag = inc_fold_match.group(0)
    assert 'STATE.incumbentExpanded ? " open" : ""' in inc_tag
    assert not re.search(r'\bopen(?:\s|>)', inc_tag.replace('STATE.incumbentExpanded ? " open" : ""', ""))
    assert "上一日持仓跟踪" in spa
    assert "正常持有" in spa
    assert "关注/预警" in spa

    # 2. Duplicate Pod & calibration badge suppression on setup cards
    assert 'if (podTagHtml && qb.key === "strategy_pod") return false;' in spa
    assert "shownTacticSet" in spa

    # 3. Unified stop hierarchy helper & Pod-aware playbook resolver on single-stock diagnosis
    assert "function formatPodStopHierarchy(" in spa
    assert "function resolveEffectivePlaybooks(" in spa


def test_pullback_dip_label_preserved_through_allocator_and_server_harmonizer_and_fund_snap_cache() -> None:
    """Verify PULLBACK_DIP B-tier in-buy-zone picks never revert to '右侧试错观察' in allocator/server and single-stock fund cache doesn't pin _FUND_STORE."""
    import backend.engine as eng
    from backend.conviction_engine import allocate_portfolio_positions
    from backend.server import harmonize_picks_response, harmonize_stock_response

    pb_item: dict[str, Any] = {
        "symbol": "000100.SZ",
        "name": "TCL科技",
        "market": "CN",
        "asset_class": "equity",
        "is_etf": False,
        "cluster": "CN_SEMI",
        "category": "dip",
        "category_label": "强势回踩",
        "signal_track": "PULLBACK_DIP",
        "signal_track_label": "好票回踩潜伏轨",
        "action": "BUY_NOW",
        "action_state": "IN_BUY_ZONE",
        "conviction_score": 66,
        "raw_total_score": 66,
        "conviction_tier": "B",
        "conviction_label": "B级 · 回踩买区试仓",
        "net_reward_risk": 1.65,
        "osr": 0.74,
        "high_osr_tier_capped": True,
        "overhead_supply_pct": 52.0,
        "regime_sizing_mult": 1.0,
        "indicators": {"atr_ratio": 1.0, "ret_1d_pct": 0.6},
        "trade_plan": {
            "price": 4.50,
            "ideal_buy_low": 4.42,
            "ideal_buy_high": 4.55,
            "stop_loss": 4.22,
            "target_1": 4.88,
            "target_2": 5.10,
            "chase_limit": 4.78,
        },
        "decision_plan": {
            "signal_track": "PULLBACK_DIP",
            "signal_track_label": "好票回踩潜伏轨",
            "action_state": "IN_BUY_ZONE",
            "conviction_tier": "B",
            "conviction_score": 66,
            "conviction_label": "B级 · 回踩买区试仓",
        },
        "veto": {},
    }
    allocated, _ = allocate_portfolio_positions(
        [pb_item],
        market="CN",
        macro_budget_pct=60,
        target_portfolio_pct=45,
        cfg={"cn_equity": 1_000_000.0, "us_equity": 500_000.0, "risk_pct": 0.5},
    )
    assert len(allocated) == 1
    assert allocated[0]["conviction_tier"] == "B"
    assert "右侧试错观察" not in allocated[0]["conviction_label"]
    assert allocated[0]["conviction_label"] == "B级 · 回踩买区试仓"

    picks_resp = harmonize_picks_response({"market": "CN", "snapshot": {"market": "CN", "top_picks": [dict(allocated[0])]}})
    card_after = picks_resp["snapshot"]["top_picks"][0]
    assert card_after["conviction_label"] == "B级 · 回踩买区试仓"

    stock_resp = harmonize_stock_response(
        {
            "ok": True,
            "diagnosis": dict(allocated[0]),
            "sizing": {"exec_shares": allocated[0]["exec_shares"], "campaign_max_pct": allocated[0]["campaign_max_pct"]},
            "reasoning": {"action_short": "已入买区", "conviction_cn": "B级 · 右侧试错观察"},
        }
    )
    assert stock_resp["diagnosis"]["conviction_label"] == "B级 · 回踩买区试仓"
    assert stock_resp["reasoning"]["conviction_cn"] == "B级 · 回踩买区试仓"

    eng.trim_engine_transient_caches(drop_fund_store=True)
    assert eng._FUND_STORE is None
    snap_fund = eng._get_symbol_fund_snapshot("CN", "000100.SZ", as_of_date="2026-12-12")
    assert isinstance(snap_fund, dict)
    assert eng._FUND_STORE is None




