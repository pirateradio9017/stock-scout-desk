"""Phase 3B Verification Suite (锐度与活水):
1. L0 -> L1 Dynamic Pool Pullback-Retention TTL (5~8 trading days) + expiry reclamation + <=1,400 cap.
2. Single-Industry Promotion Quota Cap (Sector Cap) preventing one-day themes from crowding out L1 slots.
3. US 3 Pods Deepening (Institutional Forced-Behavior Operators):
   - US_PEAD_AVWAP: Gap + volume surge catalyst + Anchored VWAP low-volume pullback stabilization.
   - US_VCP_PIVOT: RS line 60D new high leading price + VCP volatility contraction breakout.
   - US_CONNORS_MR: Uptrend Liquidity Sweep undercut-and-reclaim + RSI(2) extreme reversion.
4. CN 3 Pods Deepening (Regime + L0 Sentiment Thermometer + 20cm Elasticity):
   - CN_LEADER_FIRST_YIN: RRG leading/improving first-yin & divergence-to-consensus (auto-frozen in overheat).
   - CN_FREEZE_SURVIVOR: Freeze/RISK_OFF high-liquidity counter-trend resilient survivor breaking slow-bank inertia.
   - CN_20CM_HTF: ChiNext/STAR (300/688) >=9% landmark accumulation bar + upper-1/3 High-Tight Flag breakout.
5. True Entrypoint E2E (`run_daily_picks("CN")` & `run_daily_picks("US")`) with stochastic OHLCV proving live wiring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend import picks_engine as pe_mod
from backend import regime_router as rr_mod
from backend import strategy_pods as sp_mod
from backend import universe_pool as up_mod
from backend.cn_realtime_engine import CNUniverseWarmCache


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
    amt = np.maximum(c * v, 1.0)
    return pd.DataFrame(
        {
            "date_str": dates,
            "open": np.round(o, 4),
            "high": np.round(h, 4),
            "low": np.round(low_arr, 4),
            "close": np.round(c, 4),
            "raw_close": np.round(c, 4),
            "volume": np.round(v, 1),
            "amount": np.round(amt, 2),
        }
    )


def _stochastic_base(
    seed: int,
    *,
    n_bars: int = 120,
    start_px: float = 30.0,
    drift: float = 0.0015,
    sigma: float = 0.012,
    base_vol: float = 2_000_000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, sigma, size=n_bars)
    c = start_px * np.exp(np.cumsum(rets))
    o = c * np.exp(rng.normal(0.0, sigma * 0.25, size=n_bars))
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(sigma * 0.45, sigma * 0.15, size=n_bars)))
    low_arr = np.minimum(o, c) * (1.0 - np.abs(rng.normal(sigma * 0.45, sigma * 0.15, size=n_bars)))
    v = base_vol * np.exp(rng.normal(0.0, 0.15, size=n_bars))
    return o, h, low_arr, c, v


# ============================================================================
# 1. L0 -> L1 Pullback TTL (5~8 Trading Days) & Single-Sector Promotion Cap
# ============================================================================


def test_l0_to_l1_pullback_ttl_retention_and_expiry_under_1400_cap(tmp_path: Path) -> None:
    """Day-1 mainline leader MUST survive Days 2~4 low-volume pullback washout via 5~8d TTL, then expire cleanly after TTL."""
    # Day 1 (2026-12-01): 300476.SZ surges with turnover 6.5亿 + 3.4x vol at 20D high -> gets 7~8d TTL
    day1 = "2026-12-01"
    l0_day1 = [
        {
            "symbol": "300476.SZ",
            "name": "胜宏科技",
            "cluster": "CN_SEMI",
            "price": 52.0,
            "prev_close": 48.0,
            "high": 52.5,
            "low": 48.2,
            "turnover_yi": 6.5,
            "float_cap_yi": 180.0,
            "total_cap_yi": 200.0,
            "vol_ratio": 3.4,
            "high_20d_ref": 51.8,
        },
        {
            "symbol": "603019.SH",
            "name": "中科曙光",
            "cluster": "CN_AI",
            "price": 68.0,
            "prev_close": 65.0,
            "high": 68.4,
            "low": 64.9,
            "turnover_yi": 3.1,
            "float_cap_yi": 900.0,
            "total_cap_yi": 950.0,
            "vol_ratio": 1.6,
            "high_20d_ref": 72.0,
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
    assert "300476.SZ" in added_d1 and "603019.SH" in added_d1
    assert 5 <= added_d1["300476.SZ"]["ttl_trading_days"] <= 8
    assert added_d1["300476.SZ"]["ttl_trading_days"] == 8  # dual trigger gets max 8 trading days
    assert added_d1["603019.SH"]["ttl_trading_days"] == 6  # standard turnover trigger gets 6 trading days

    # Day 4 (2026-12-04, 3 trading days later): 300476.SZ & 603019.SH undergo low-volume washout (0.55亿, vr=0.65)
    # Neither triggers fresh L0 anomaly today, yet BOTH MUST remain retained via cross-day TTL!
    day4 = "2026-12-04"
    l0_day4 = [
        {
            "symbol": "300476.SZ",
            "name": "胜宏科技",
            "cluster": "CN_SEMI",
            "price": 50.6,
            "prev_close": 51.4,
            "high": 51.5,
            "low": 50.2,
            "turnover_yi": 0.55,
            "float_cap_yi": 175.0,
            "vol_ratio": 0.65,
            "high_20d_ref": 52.5,
        },
        {
            "symbol": "603019.SH",
            "name": "中科曙光",
            "cluster": "CN_AI",
            "price": 66.2,
            "prev_close": 67.1,
            "high": 67.2,
            "low": 66.0,
            "turnover_yi": 0.62,
            "float_cap_yi": 880.0,
            "vol_ratio": 0.70,
            "high_20d_ref": 72.0,
        },
    ]
    added_d4, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=l0_day4,
        trade_date=day4,
    )
    assert "300476.SZ" in added_d4, "Day-4 low-volume washout leader MUST stay retained in L1 via Pullback TTL"
    assert added_d4["300476.SZ"]["pullback_retained"] is True
    assert added_d4["300476.SZ"]["ttl_remaining_days"] == 5
    assert "603019.SH" in added_d4 and added_d4["603019.SH"]["pullback_retained"] is True
    assert added_d4["603019.SH"]["ttl_remaining_days"] == 3

    # Verify enforce_cn_l1_pool_cap_and_eviction protects TTL-active washouts even below 0.85亿,
    # while evicting non-TTL faded entries and expired TTL entries, and NEVER exceeding 1,400.
    cache = CNUniverseWarmCache()
    o_s, h_s, l_s, c_s, v_s = _stochastic_base(31, n_bars=80)
    fresh_df = _make_df(o_s, h_s, l_s, c_s, v_s, last_date=day4)

    cache.meta_map["300476.SZ"] = dict(added_d4["300476.SZ"])
    cache.frames["300476.SZ"] = fresh_df
    # Expired dynamic entry (last triggered 10 trading days earlier, 6d TTL already elapsed)
    cache.meta_map["002999.SZ"] = {
        "symbol": "002999.SZ",
        "name": "过期异动股",
        "asset_class": "equity",
        "cluster": "CN_AUTO",
        "discovered_dynamic": True,
        "promoted_date": "2026-11-16",
        "last_trigger_date": "2026-11-16",
        "ttl_trading_days": 6,
        "l0_turnover_yi": 0.60,
    }
    cache.frames["002999.SZ"] = fresh_df
    # Legacy dynamic entry without TTL metadata fading below 0.85亿 -> still evicted immediately
    cache.meta_map["002998.SZ"] = {
        "symbol": "002998.SZ",
        "name": "无TTL褪色股",
        "asset_class": "equity",
        "cluster": "CN_CHEM",
        "discovered_dynamic": True,
        "l0_turnover_yi": 0.40,
    }
    cache.frames["002998.SZ"] = fresh_df

    l0_map_d4 = {
        "300476.SZ": {"symbol": "300476.SZ", "turnover_yi": 0.55, "vol_ratio": 0.65},
        "002999.SZ": {"symbol": "002999.SZ", "turnover_yi": 0.60, "vol_ratio": 0.80},
        "002998.SZ": {"symbol": "002998.SZ", "turnover_yi": 0.40, "vol_ratio": 0.70},
    }
    audit_d4 = up_mod.enforce_cn_l1_pool_cap_and_eviction(
        cache,
        l0_map=l0_map_d4,
        today_date=day4,
        max_l1_size=1400,
    )
    assert "300476.SZ" in cache.meta_map, "TTL-protected pullback leader must NOT be evicted during Day 4 low-vol dip"
    assert audit_d4["pullback_ttl_retained_count"] == 1
    assert "002999.SZ" not in cache.meta_map and "002999.SZ" in audit_d4["evicted_ttl_expired"]
    assert "002998.SZ" not in cache.meta_map

    # Advance to Day 10 trading days later (2026-12-15, 10 trading days after 2026-12-01 > 8d TTL)
    day10 = "2026-12-15"
    assert up_mod.count_cn_trading_days_between(day1, day10) >= 9
    added_d10, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=l0_day4,
        trade_date=day10,
    )
    assert "300476.SZ" not in added_d10, "Leader without renewed catalyst MUST expire after 8 trading days"
    assert "603019.SH" not in added_d10


def test_l0_single_sector_promotion_cap_prevents_one_day_theme_monopoly(tmp_path: Path) -> None:
    """A one-day speculative surge of 35 stocks in one sector MUST be capped so diverse mainline leaders enter L1."""
    rows: list[dict[str, Any]] = []
    # 35 hot one-day theme stocks all in CN_AI with high turnover (synthetic unused codes avoiding real taxonomy overrides)
    for i in range(35):
        rows.append(
            {
                "symbol": f"302{700 + i:03d}.SZ",
                "name": f"一日游AI题材{i}",
                "cluster": "CN_AI",
                "price": 20.0 + i * 0.2,
                "prev_close": 18.0 + i * 0.2,
                "high": 20.5 + i * 0.2,
                "low": 18.1 + i * 0.2,
                "turnover_yi": 15.0 - i * 0.15,
                "float_cap_yi": 85.0,
                "vol_ratio": 3.8,
                "high_20d_ref": 19.5 + i * 0.2,
            }
        )
    # 12 real leaders distributed across 4 other industries with moderately lower turnover
    other_clusters = ("CN_SEMI", "CN_NEW_ENERGY", "CN_DEFENSE", "CN_PHARMA")
    for j in range(12):
        cl = other_clusters[j % len(other_clusters)]
        rows.append(
            {
                "symbol": f"605{700 + j:03d}.SH",
                "name": f"主线分支{j}",
                "cluster": cl,
                "price": 35.0,
                "prev_close": 33.0,
                "high": 35.4,
                "low": 32.9,
                "turnover_yi": 4.2,
                "float_cap_yi": 160.0,
                "vol_ratio": 2.1,
                "high_20d_ref": 34.8,
            }
        )

    added, _ = up_mod.discover_additive_dynamic_universe(
        "CN",
        {},
        allow_network=False,
        cache_dir=tmp_path,
        l0_rows=rows,
        max_additions=20,
        max_per_sector=6,
        trade_date="2026-12-11",
    )
    assert len(added) == 18  # 6 capped CN_AI + all 12 diverse-sector leaders
    ai_cnt = sum(1 for v in added.values() if v["cluster"] == "CN_AI")
    assert ai_cnt == 6, f"Expected CN_AI strictly capped at 6, got {ai_cnt}"
    for cl in other_clusters:
        assert sum(1 for v in added.values() if v["cluster"] == cl) == 3


# ============================================================================
# 2. US 3 Pods Deepening (AVWAP Stabilization, RS Leads Price + VCP, Liquidity Sweep + RSI2)
# ============================================================================


def test_us_pead_avwap_pullback_stabilization_and_rejects_heavy_dump() -> None:
    o, h, low_arr, c, v = _stochastic_base(101, n_bars=90, start_px=95.0, drift=0.0005, sigma=0.006, base_vol=1_000_000.0)
    t0 = 84
    prev_c = c[t0 - 1]
    o[t0] = prev_c * 1.055
    c[t0] = prev_c * 1.095
    low_arr[t0] = prev_c * 1.045
    h[t0] = prev_c * 1.102
    v[t0] = 4_200_000.0

    # Days t0+1..88: gentle low-volume pullback kissing Anchored VWAP and stabilizing on Day 89
    av0 = (h[t0] + low_arr[t0] + c[t0]) / 3.0
    path = [av0 * 1.018, av0 * 1.010, av0 * 1.004, av0 * 1.002, av0 * 1.012]
    for idx, px in enumerate(path, start=t0 + 1):
        c[idx] = px
        o[idx] = px * 0.996 if idx == 89 else px * 1.002
        h[idx] = px * 1.006
        low_arr[idx] = av0 * 0.998 if idx == 88 else px * 0.995
        v[idx] = 1_150_000.0

    meta = sp_mod.SymbolMeta(symbol="APP", market="US", sector="US_TECH", rs_pct_rank=94.0, has_recent_catalyst=True)
    sig = sp_mod.eval_us_pead_avwap(o, h, low_arr, c, v, meta)
    assert sig is not None
    assert sig.pod_id == "US_PEAD_AVWAP"
    assert sig.tactical_tag == "跳空AVWAP回踩企稳"
    assert sig.diagnostics["avwap_retest_held"] is True

    # Heavy bearish dump on last bar must be rejected even if close is still near AVWAP
    o_bad, h_bad, l_bad, c_bad, v_bad = o.copy(), h.copy(), low_arr.copy(), c.copy(), v.copy()
    o_bad[-1] = av0 * 1.032
    h_bad[-1] = av0 * 1.035
    c_bad[-1] = av0 * 1.002
    l_bad[-1] = av0 * 0.999
    v_bad[-1] = 2_100_000.0
    assert sp_mod.eval_us_pead_avwap(o_bad, h_bad, l_bad, c_bad, v_bad, meta) is None


def test_us_vcp_pivot_rs_leads_price_60d_new_high_and_rejects_rs_divergence() -> None:
    n = 220
    rng = np.random.default_rng(202)
    base_up = 55.0 * np.exp(np.cumsum(rng.normal(0.0038, 0.006, size=160)))
    peak_px = float(base_up[-1])
    # 3 progressive VCP waves strictly below peak_px (price has NOT broken 60D high yet!)
    w1 = peak_px * (1.0 - 0.045 * (1.0 - np.cos(np.linspace(0, 2 * np.pi, 20))))
    w2 = peak_px * (1.0 - 0.024 * (1.0 - np.cos(np.linspace(0, 2 * np.pi, 20))))
    w3 = peak_px * (1.0 - 0.011 * (1.0 - np.cos(np.linspace(0, 2 * np.pi, 20))))
    c = np.concatenate([base_up, w1, w2, w3])
    c[-1] = peak_px * 0.990  # still 1% below 60D price peak!
    o = c * 0.998
    h = c * 1.004
    low_arr = c * 0.996
    h[160] = peak_px * 1.015  # 60d price high slightly above current close
    v = np.full(n, 900_000.0)
    for idx in range(n - 11, n - 1):
        if idx % 2 == 0:
            c[idx] = peak_px * 0.980
            v[idx] = 680_000.0
        else:
            c[idx] = peak_px * 0.984
            v[idx] = 620_000.0
        o[idx] = c[idx]
        h[idx] = c[idx] * 1.003
        low_arr[idx] = c[idx] * 0.997
    o[-1] = peak_px * 0.982
    low_arr[-1] = peak_px * 0.980
    c[-1] = peak_px * 0.991
    h[-1] = peak_px * 0.993
    v[-1] = 1_450_000.0

    # Benchmark pulls back -8% over the last 60 bars -> Stock's RS line makes a decisive 60D NEW HIGH AHEAD OF PRICE!
    bench_pullback = np.concatenate([np.linspace(450.0, 520.0, 160), np.linspace(520.0, 476.0, 60)])
    rs_m = sp_mod.compute_rs_line_lead_metrics(c, bench_pullback, lookback=60)
    assert rs_m["rs_new_high_60d"] is True
    assert rs_m["price_new_high_60d"] is False
    assert rs_m["rs_leads_price_60d"] is True

    meta = sp_mod.SymbolMeta(symbol="ANET", market="US", sector="US_TECH", rs_pct_rank=92.0)
    sig_lead = sp_mod.eval_us_vcp_pivot(o, h, low_arr, c, v, meta, benchmark_close=bench_pullback)
    assert sig_lead is not None
    assert sig_lead.pod_id == "US_VCP_PIVOT"
    assert sig_lead.tactical_tag == "RS领先·VCP支点"
    assert sig_lead.diagnostics["rs_leads_price_60d"] is True

    # Conversely, if benchmark surged +22% while stock stayed flat -> RS line deeply lagging -> rejected!
    bench_surge = np.concatenate([np.linspace(450.0, 500.0, 160), np.linspace(500.0, 610.0, 60)])
    assert sp_mod.eval_us_vcp_pivot(o, h, low_arr, c, v, meta, benchmark_close=bench_surge) is None


def test_us_connors_mr_liquidity_sweep_reclaim_plus_rsi2_and_zero_repainting() -> None:
    o, h, low_arr, c, v = _stochastic_base(303, n_bars=220, start_px=100.0, drift=0.0022, sigma=0.007, base_vol=3_000_000.0)
    # Build a 10-day consolidation shelf well above MA200, then 3-day panic selloff (RSI2 < 10) + Day-final Liquidity Sweep Reclaim!
    base_lv = float(c[-12])
    for i in range(-11, -3):
        c[i] = base_lv * (1.0 + 0.004 * (i + 11))
        o[i] = c[i] * 0.999
        h[i] = c[i] * 1.006
        low_arr[i] = base_lv * 0.992
        v[i] = 2_800_000.0
    # 2 panic down bars driving RSI(2) near 2..5
    c[-3] = base_lv * 0.975
    o[-3] = base_lv * 0.995
    h[-3] = base_lv * 0.997
    low_arr[-3] = base_lv * 0.972
    v[-3] = 3_100_000.0

    c[-2] = base_lv * 0.954
    o[-2] = base_lv * 0.974
    h[-2] = base_lv * 0.975
    low_arr[-2] = base_lv * 0.952
    v[-2] = 3_400_000.0

    prior_10d_low = float(np.min(low_arr[-11:-1]))
    # Final bar undercuts prior_10d_low (stop-run sweep) then surges back above prior_10d_low & engulfs prior bar!
    o[-1] = prior_10d_low * 0.996
    low_arr[-1] = prior_10d_low * 0.982
    c[-1] = base_lv * 0.979
    h[-1] = base_lv * 0.982
    v[-1] = 4_900_000.0

    meta = sp_mod.SymbolMeta(symbol="MSFT", market="US", sector="US_CLOUD", liquidity_pct_rank=97.0)
    sig = sp_mod.eval_us_connors_mr(o, h, low_arr, c, v, meta)
    assert sig is not None
    assert sig.pod_id == "US_CONNORS_MR"
    assert sig.tactical_tag == "扫损反包·RSI2回归"
    assert sig.diagnostics["liquidity_sweep_reclaim"] is True
    assert sig.exit_contract.stop_price < low_arr[-1]

    # Strict causal prefix invariance (zero repainting)
    df_t = _make_df(o, h, low_arr, c, v)
    sigs_now = sp_mod.evaluate_symbol_pods(df_t, meta)
    crash_tail = pd.DataFrame(
        {
            "date_str": ["2026-12-14", "2026-12-15", "2026-12-16"],
            "open": [90.0, 80.0, 70.0],
            "high": [91.0, 81.0, 71.0],
            "low": [82.0, 72.0, 62.0],
            "close": [83.0, 73.0, 63.0],
            "raw_close": [83.0, 73.0, 63.0],
            "volume": [1e7, 1e7, 1e7],
            "amount": [8e8, 7e8, 6e8],
        }
    )
    assert sigs_now == sp_mod.evaluate_symbol_pods(pd.concat([df_t, crash_tail], ignore_index=True).iloc[: len(df_t)], meta)


# ============================================================================
# 3. CN 3 Pods Deepening (Divergence-to-Consensus + Overheat Freeze, Freeze Survivor, 20cm HTF)
# ============================================================================


def test_cn_leader_divergence_to_consensus_and_overheat_chase_freeze() -> None:
    o, h, low_arr, c, v = _stochastic_base(404, n_bars=85, start_px=45.0, drift=0.001, sigma=0.007, base_vol=2_000_000.0)
    t0 = 82  # Launch bar 2 days ago
    prev_c = c[t0 - 1]
    o[t0] = prev_c * 1.01
    c[t0] = prev_c * 1.088
    low_arr[t0] = prev_c * 1.005
    h[t0] = prev_c * 1.094
    v[t0] = 5_400_000.0

    # Day 83: Low-volume first-yin divergence washout holding above t0 low
    o[83] = prev_c * 1.082
    h[83] = prev_c * 1.085
    low_arr[83] = prev_c * 1.050
    c[83] = prev_c * 1.064
    v[83] = 2_600_000.0

    # Day 84 (today): Divergence-to-consensus bullish reclaim engulfing yesterday's yin bar
    o[84] = prev_c * 1.065
    low_arr[84] = prev_c * 1.058
    c[84] = prev_c * 1.115
    h[84] = prev_c * 1.119
    v[84] = 4_300_000.0

    meta_ok = sp_mod.SymbolMeta(
        symbol="601138.SH",
        market="CN",
        sector="CN_AI",
        rs_pct_rank=90.0,
        liquidity_pct_rank=95.0,
        sector_rrg_quadrant="IMPROVING",
        sector_turnover_pct_rank=72.0,
        sentiment_level="HOT",
        sentiment_crowded=False,
    )
    sig_ok = sp_mod.eval_cn_leader_first_yin(o, h, low_arr, c, v, meta_ok)
    assert sig_ok is not None
    assert sig_ok.tactical_tag == "主线分歧转一致"
    assert sig_ok.diagnostics["mode"] == "DIVERGENCE_TO_CONSENSUS"

    # When L0 sentiment thermometer hits OVERHEAT / sentiment_crowded=True, chasing divergence-to-consensus is frozen!
    meta_overheat = sp_mod.SymbolMeta(**{**meta_ok.__dict__, "sentiment_crowded": True, "sentiment_level": "OVERHEAT"})
    assert sp_mod.eval_cn_leader_first_yin(o, h, low_arr, c, v, meta_overheat) is None


def test_cn_freeze_survivor_breaks_slow_bank_inertia_in_risk_off() -> None:
    """In FREEZE/RISK_OFF, high-liquidity resilient elastic survivor fires CN_FREEZE_SURVIVOR & beats slow banks in router."""
    # Benchmark falls -5% over last 10 bars
    _, _, _, b_c, _ = _stochastic_base(501, n_bars=90, start_px=4.0, drift=0.0005, sigma=0.006)
    b_c[-10:] = b_c[-11] * np.linspace(0.995, 0.945, 10)

    # Elastic liquid AI/Tech survivor holds above EMA20/EMA50 and gains +4% against falling market (ATR% ~ 2.6%)
    o_s, h_s, l_s, c_s, v_s = _stochastic_base(502, n_bars=90, start_px=40.0, drift=0.0025, sigma=0.022, base_vol=4_000_000.0)
    c_s[-10:] = c_s[-11] * np.linspace(0.995, 1.045, 10)
    o_s[-10:] = c_s[-10:] * 0.988
    h_s[-10:] = c_s[-10:] * 1.016
    l_s[-10:] = c_s[-10:] * 0.978
    o_s[-1] = c_s[-1] * 0.985
    h_s[-1] = c_s[-1] * 1.006
    l_s[-1] = c_s[-1] * 0.976

    meta_surv = sp_mod.SymbolMeta(
        symbol="300308.SZ",
        market="CN",
        sector="CN_AI",
        rs_pct_rank=91.0,
        liquidity_pct_rank=96.0,
        regime_state="RISK_OFF",
        sentiment_level="FREEZE",
        sentiment_freeze=True,
    )
    sig_surv = sp_mod.eval_cn_freeze_survivor(o_s, h_s, l_s, c_s, v_s, meta_surv, benchmark_close=b_c)
    assert sig_surv is not None
    assert sig_surv.pod_id == "CN_FREEZE_SURVIVOR"
    assert sig_surv.track == "MEAN_REVERSION"
    assert sig_surv.tactical_tag == "冰点逆势活口"
    assert sig_surv.diagnostics["atr_pct_14d"] >= 1.6

    # Ultra-low-volatility slow bank stock (ATR% ~ 0.8%) MUST NOT falsely trigger CN_FREEZE_SURVIVOR
    o_b, h_b, l_b, c_b, v_b = _stochastic_base(503, n_bars=90, start_px=7.0, drift=0.0006, sigma=0.004, base_vol=9_000_000.0)
    h_b = np.maximum(o_b, c_b) * 1.003
    l_b = np.minimum(o_b, c_b) * 0.997
    meta_bank = sp_mod.SymbolMeta(**{**meta_surv.__dict__, "symbol": "601398.SH", "sector": "CN_BANK"})
    assert sp_mod.eval_cn_freeze_survivor(o_b, h_b, l_b, c_b, v_b, meta_bank, benchmark_close=b_c) is None

    # Verify RISK_OFF router ranks DEFENSIVE_HEDGE #1, CN_FREEZE_SURVIVOR #2 (ahead of higher-conviction slow bank!)
    hedge_etf = {
        "symbol": "518880.SH",
        "name": "黄金ETF",
        "asset_class": "etf",
        "cluster": "CN_GOLD",
        "category": "hedge",
        "conviction_tier": "A",
        "conviction_score": 82,
        "trade_plan": {"price": 6.2},
        "indicators": {"close": 6.2, "ema20": 6.0, "above_bbi": True},
        "as_of_date": "2026-12-11",
    }
    slow_bank = {
        "symbol": "601398.SH",
        "name": "工商银行",
        "asset_class": "equity",
        "cluster": "CN_BANK",
        "category": "dip",
        "conviction_tier": "A",
        "conviction_score": 88,  # higher raw conviction score than survivor
        "liquidity_pct_rank": 0.95,
        "avg_amount_20d_yi": 25.0,
        "trade_plan": {"price": 6.8},
        "indicators": {"close": 6.8, "ema20": 6.7, "above_bbi": True, "ret_60d_pct": 4.0},
        "as_of_date": "2026-12-11",
    }
    survivor_card = {
        "symbol": "300308.SZ",
        "name": "中际旭创",
        "asset_class": "equity",
        "cluster": "CN_AI",
        "category": "dip",
        "conviction_tier": "B",
        "conviction_score": 80,
        "liquidity_pct_rank": 0.96,
        "avg_amount_20d_yi": 65.0,
        "strategy_pod": sp_mod.serialize_pod_signal(sig_surv),
        "trade_plan": {"price": 135.0},
        "indicators": {"close": 135.0, "ema20": 132.0, "above_bbi": True, "ret_60d_pct": 18.0},
        "as_of_date": "2026-12-11",
    }
    routed, _ = rr_mod.route_dual_track_portfolio(
        [slow_bank, survivor_card, hedge_etf],
        market="CN",
        regime_result={"regime_state": "RISK_OFF"},
        max_picks=5,
        max_etf_seats=2,
    )
    syms_order = [x["symbol"] for x in routed]
    assert syms_order[0] == "518880.SH", "DEFENSIVE_HEDGE still leads RISK_OFF"
    assert syms_order[1] == "300308.SZ", f"CN_FREEZE_SURVIVOR must outrank slow bank in RISK_OFF, got {syms_order}"


def test_cn_20cm_htf_upper_third_consolidation_breakout_and_board_guard() -> None:
    """ChiNext/STAR (300*/688*) >=9% landmark accumulation bar + upper-1/3 High-Tight Flag breakout triggers CN_20CM_HTF."""
    o, h, low_arr, c, v = _stochastic_base(606, n_bars=85, start_px=40.0, drift=0.001, sigma=0.010, base_vol=2_000_000.0)
    t0 = 79  # 5 trading days ago: landmark +13.5% 20cm accumulation bar
    prev_c = c[t0 - 1]
    o[t0] = prev_c * 1.005
    c[t0] = prev_c * 1.135
    low_arr[t0] = prev_c * 0.998
    h[t0] = prev_c * 1.142
    v[t0] = 6_200_000.0

    body_lo, body_hi = o[t0], c[t0]
    upper_third = body_hi - (body_hi - body_lo) / 3.0  # ~1.0917 * prev_c

    # Days 80..83: tight upper-1/3 flag holding strictly above upper_third on shrunk volume
    flag_closes = [body_hi * 0.992, body_hi * 0.985, body_hi * 0.996, body_hi * 0.990]
    for idx, fc in enumerate(flag_closes, start=80):
        c[idx] = fc
        o[idx] = fc * (1.006 if idx % 2 == 0 else 0.994)
        h[idx] = body_hi * 1.008
        low_arr[idx] = max(upper_third * 0.996, fc * 0.985)
        v[idx] = 2_800_000.0

    # Day 84 (today): volume expansion breakout above flag high
    o[84] = body_hi * 0.994
    low_arr[84] = body_hi * 0.990
    c[84] = body_hi * 1.028
    h[84] = body_hi * 1.032
    v[84] = 4_900_000.0

    meta_300 = sp_mod.SymbolMeta(symbol="300502.SZ", market="CN", sector="CN_AI", rs_pct_rank=90.0, liquidity_pct_rank=92.0)
    sig_300 = sp_mod.eval_cn_20cm_htf_breakout(o, h, low_arr, c, v, meta_300)
    assert sig_300 is not None
    assert sig_300.pod_id == "CN_20CM_HTF"
    assert sig_300.tactical_tag == "20cm强势揉搓突破"
    assert sig_300.exit_contract.stop_price < upper_third

    # STAR 688* also qualifies
    meta_688 = sp_mod.SymbolMeta(**{**meta_300.__dict__, "symbol": "688041.SH"})
    assert sp_mod.eval_cn_20cm_htf_breakout(o, h, low_arr, c, v, meta_688) is not None

    # Mainboard 10% stock (600519.SH) MUST NOT trigger 20cm HTF pod
    meta_main = sp_mod.SymbolMeta(**{**meta_300.__dict__, "symbol": "600519.SH"})
    assert sp_mod.eval_cn_20cm_htf_breakout(o, h, low_arr, c, v, meta_main) is None

    # Breaking below the upper-1/3 body floor invalidates the High-Tight Flag
    c_broken = c.copy()
    c_broken[81] = body_lo + (body_hi - body_lo) * 0.45
    assert sp_mod.eval_cn_20cm_htf_breakout(o, h, low_arr, c_broken, v, meta_300) is None


# ============================================================================
# 4. True Entrypoint E2E (`run_daily_picks`): Phase 3B Pods Live Production Wiring
# ============================================================================


def test_e2e_run_daily_picks_wires_cn_freeze_survivor_in_risk_off(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """True entrypoint E2E via run_daily_picks('CN') in RISK_OFF proving CN_FREEZE_SURVIVOR attaches and outranks slow banks."""
    import scripts.scan_picks as scan_picks_mod

    monkeypatch.setattr(pe_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe_mod, "PICKS_DIR", tmp_path / "daily_picks")
    monkeypatch.setattr(pe_mod, "SCHEDULE_CONFIG_PATH", tmp_path / "schedule_config.json")
    monkeypatch.setattr(pe_mod, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    monkeypatch.setenv("SCOUT_NO_LEDGER_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_BRIDGE_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_CACHE_WRITE", "1")

    n_bars = 160
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-04-01", periods=n_bars)]

    def _df_from_arrays(o: np.ndarray, h: np.ndarray, l_a: np.ndarray, c: np.ndarray, amt_yi: float) -> pd.DataFrame:
        v = np.maximum(1000.0, (amt_yi * 1e8) / np.maximum(c, 0.1))
        return pd.DataFrame(
            {
                "date_str": dates,
                "open": np.round(o, 4),
                "high": np.round(h, 4),
                "low": np.round(l_a, 4),
                "close": np.round(c, 4),
                "raw_close": np.round(c, 4),
                "volume": np.round(v, 1),
                "amount": np.round(c * v, 2),
            }
        )

    frames: dict[str, pd.DataFrame] = {}
    meta: dict[str, dict[str, Any]] = {}

    # Weak broad indices -> triggers canonical RISK_OFF
    for idx_i, (sym, nm, cl, px0) in enumerate(
        [
            ("510300.SH", "沪深300ETF", "CN_INDEX", 4.0),
            ("159915.SZ", "创业板ETF", "CN_CHINEXT", 2.3),
            ("588000.SH", "科创50ETF", "CN_STAR", 1.1),
        ]
    ):
        o_i, h_i, l_i, c_i, _ = _stochastic_base(700 + idx_i, n_bars=n_bars, start_px=px0, drift=-0.0018, sigma=0.008)
        c_i[-12:] = c_i[-13] * np.linspace(0.995, 0.935, 12)
        o_i[-12:] = c_i[-12:] * 1.003
        h_i[-12:] = np.maximum(o_i[-12:], c_i[-12:]) * 1.005
        l_i[-12:] = np.minimum(o_i[-12:], c_i[-12:]) * 0.995
        frames[sym] = _df_from_arrays(o_i, h_i, l_i, c_i, amt_yi=35.0)
        meta[sym] = {"symbol": sym, "name": nm, "market": "CN", "asset_class": "etf", "cluster": cl, "leveraged": False}

    # Defensive Hedge ETF
    o_g, h_g, l_g, c_g, _ = _stochastic_base(710, n_bars=n_bars, start_px=6.0, drift=0.0008, sigma=0.004)
    frames["518880.SH"] = _df_from_arrays(o_g, h_g, l_g, c_g, amt_yi=18.0)
    meta["518880.SH"] = {"symbol": "518880.SH", "name": "黄金ETF", "market": "CN", "asset_class": "etf", "cluster": "CN_GOLD", "leveraged": False}

    # Resilient High-Liquidity Elastic Survivor (300308.SZ) holding strong against market selloff -> hits CN_FREEZE_SURVIVOR!
    o_s, h_s, l_s, c_s, _ = _stochastic_base(720, n_bars=n_bars, start_px=55.0, drift=0.0022, sigma=0.022)
    c_s[-12:] = c_s[-13] * np.linspace(0.992, 1.038, 12)
    o_s[-12:] = c_s[-12:] * 0.988
    h_s[-12:] = c_s[-12:] * 1.015
    l_s[-12:] = c_s[-12:] * 0.978
    o_s[-1] = c_s[-1] * 0.986
    h_s[-1] = c_s[-1] * 1.006
    l_s[-1] = c_s[-1] * 0.978
    frames["300308.SZ"] = _df_from_arrays(o_s, h_s, l_s, c_s, amt_yi=72.0)
    meta["300308.SZ"] = {
        "symbol": "300308.SZ",
        "name": "中际旭创",
        "market": "CN",
        "asset_class": "equity",
        "cluster": "CN_AI",
        "leveraged": False,
        "market_cap_yi": 1600.0,
        "avg_amount_20d_yi": 72.0,
        "cn_spot_valuation": {"pe_ttm": 22.0, "pe_dyn": 20.0, "pb": 3.5, "total_cap_yi": 1600.0},
    }

    # 3 Slow Low-Volatility Bank Stocks (steady low vol, ATR% ~ 0.8%)
    for b_i, (bsym, bnm) in enumerate([("601398.SH", "工商银行"), ("601939.SH", "建设银行"), ("601288.SH", "农业银行")]):
        o_b, h_b, l_b, c_b, _ = _stochastic_base(730 + b_i, n_bars=n_bars, start_px=6.5 + b_i, drift=0.0005, sigma=0.004)
        h_b = np.maximum(o_b, c_b) * 1.003
        l_b = np.minimum(o_b, c_b) * 0.997
        frames[bsym] = _df_from_arrays(o_b, h_b, l_b, c_b, amt_yi=24.0)
        meta[bsym] = {
            "symbol": bsym,
            "name": bnm,
            "market": "CN",
            "asset_class": "equity",
            "cluster": "CN_BANK",
            "leveraged": False,
            "market_cap_yi": 18000.0,
            "avg_amount_20d_yi": 24.0,
            "cn_spot_valuation": {"pe_ttm": 6.2, "pe_dyn": 6.0, "pb": 0.65, "total_cap_yi": 18000.0},
        }

    # 38 weak background stocks to ensure pool >= 40 and bearish market breadth -> RISK_OFF
    for bg_i in range(38):
        sym = f"60{4100 + bg_i:04d}.SH"
        o_bg, h_bg, l_bg, c_bg, _ = _stochastic_base(800 + bg_i, n_bars=n_bars, start_px=18.0 + (bg_i % 6) * 2.0, drift=-0.0022, sigma=0.014)
        frames[sym] = _df_from_arrays(o_bg, h_bg, l_bg, c_bg, amt_yi=4.5)
        meta[sym] = {
            "symbol": sym,
            "name": f"弱势样本{bg_i}",
            "market": "CN",
            "asset_class": "equity",
            "cluster": "CN_CHEM",
            "leveraged": False,
            "market_cap_yi": 160.0,
            "avg_amount_20d_yi": 4.5,
            "cn_spot_valuation": {"pe_ttm": 24.0, "pe_dyn": 22.0, "pb": 2.2, "total_cap_yi": 160.0},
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

    class _FundFixture:
        def get_snapshot(self, market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any]:
            if str(symbol).startswith(("51", "15", "58")):
                return {"available": False}
            return {
                "available": True,
                "source": "PHASE3B_E2E",
                "ttm_roe_pct": 18.0,
                "roe_pct": 18.0,
                "roe": 0.18,
                "gross_prof": 0.34,
                "cfo_to_ni_pct": 1.2,
                "rev_yoy_pct": 24.0,
                "ni_yoy_pct": 28.0,
                "net_margin_pct": 16.0,
            }

    monkeypatch.setattr(scan_picks_mod, "load_market_universe", lambda market, **kw: (frames, meta, cov))
    monkeypatch.setattr(pe_mod, "_get_live_fund_and_cal", lambda: (_FundFixture(), {}))
    monkeypatch.setattr(pe_mod, "load_cached_national_team_overview", lambda **kw: {})
    with scan_picks_mod._EVAL_CACHE_LOCK:
        scan_picks_mod._EVAL_CACHE_BY_MKT["CN"].clear()

    snap = pe_mod.run_daily_picks("CN", top_n=10, live=False, apply_hysteresis=False)
    assert snap["regime"]["regime_state"] == "RISK_OFF"
    picks = snap["top_picks"]
    assert picks and picks[0]["symbol"] == "518880.SH"

    by_sym = {p["symbol"]: p for p in picks}
    assert "300308.SZ" in by_sym, f"CN_FREEZE_SURVIVOR must surface in RISK_OFF top_picks, got {[p['symbol'] for p in picks]}"
    sp_300 = by_sym["300308.SZ"].get("strategy_pod") or {}
    assert sp_300.get("pod_id") == "CN_FREEZE_SURVIVOR"
    # Survivor must rank ahead of any slow bank stock present in RISK_OFF top_picks
    idx_surv = [p["symbol"] for p in picks].index("300308.SZ")
    for bsym in ("601398.SH", "601939.SH", "601288.SH"):
        if bsym in by_sym:
            assert idx_surv < [p["symbol"] for p in picks].index(bsym), (
                f"CN_FREEZE_SURVIVOR (idx={idx_surv}) must outrank slow bank {bsym} in RISK_OFF"
            )
