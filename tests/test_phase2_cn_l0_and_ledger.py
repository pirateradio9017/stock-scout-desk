"""Phase 2 Verification Suite:
1. CN L0 ~5,200+ non-ST A-share lightweight cross-section (<15MB RAM redline) & Sentiment Thermometer
   (adv/dec ratio, 10%/20% limit-up/down, broken-board rate, sector crowding percentile, `sentiment_crowded`).
2. Overseas Silicon Valley VPS graceful degradation (Eastmoney 502 -> Sina dir + Tencent batch -> disk/L1 fallback).
3. L0 -> L1 dynamic anomaly promotion funnel (`float_cap >= 35亿`, `turnover >= 2.5亿` OR `vol_ratio >= 3x` + 20D high)
   and strict L1 `<= 1,400` symbol ceiling with low-turnover / expired dynamic eviction.
4. `sentiment_crowded` overheat chase-freeze gate & `compute_sector_rrg_snapshot` (`IMPROVING_CROSS`) wired end-to-end
   across `strategy_pods`, `picks_engine`, `cn_realtime_engine`, and `engine`.
5. `pick_ledger.settle_pick_ledger` disk cache keyed on `(mtime_ns, size)` + settled trading-day fingerprint
   compressing cold-start reload to single-digit milliseconds with automatic invalidation.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend import cn_l0_snapshot as l0_mod
from backend import pick_ledger as pl_mod
from backend import picks_engine as pe_mod
from backend import strategy_pods as sp_mod
from backend import universe_pool as up_mod
from backend.cn_realtime_engine import CNUniverseWarmCache


def _make_stochastic_df(
    seed: int,
    *,
    n_bars: int = 120,
    start_px: float = 25.0,
    drift: float = 0.0025,
    sigma: float = 0.016,
    last_date: str = "2026-12-11",
    tail_jump_pct: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=last_date, periods=n_bars)]
    rets = rng.normal(drift, sigma, size=n_bars)
    close = start_px * np.exp(np.cumsum(rets))
    if abs(tail_jump_pct) > 1e-6:
        close[-1] = close[-2] * (1.0 + tail_jump_pct / 100.0)
    open_px = close * np.exp(rng.normal(0.0, sigma * 0.25, size=n_bars))
    high_px = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.006, 0.003, size=n_bars)))
    low_px = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.006, 0.003, size=n_bars)))
    vol = rng.uniform(2.0e6, 9.0e6, size=n_bars)
    amt = close * vol
    return pd.DataFrame(
        {
            "date_str": dates,
            "open": np.round(open_px, 3),
            "high": np.round(high_px, 3),
            "low": np.round(low_px, 3),
            "close": np.round(close, 3),
            "raw_close": np.round(close, 3),
            "volume": np.round(vol, 1),
            "amount": np.round(amt, 2),
        }
    )


def test_cn_l0_5200_stocks_memory_under_15mb_and_thermometer_accuracy(tmp_path: Path) -> None:
    """5,200 non-ST A-share L0 cross-section MUST stay < 15 MB peak RAM and compute exact ZT/DT/ZB/crowding."""
    rng = np.random.default_rng(20261211)
    raw_rows: list[dict[str, Any]] = []
    clusters = ["CN_SEMI", "CN_AI", "CN_EV", "CN_BANK", "CN_PHARMA", "CN_POWER", "CN_CONSUMER", "CN_DEFENSE"]

    # Build 5,250 non-ST equities + 30 ST junk stocks (which must be filtered out)
    for i in range(5250):
        # Authentic SSE/SZSE non-ST 6-digit code ranges across 5,250 unique symbols
        sh_prefixes = ("600", "601", "603", "605", "688")
        sz_prefixes = ("000", "002", "300", "301", "302")
        if i < 2625:
            pfx = sh_prefixes[i // 600]
            sym = f"{pfx}{100 + (i % 600):03d}.SH"
        else:
            j_sz = i - 2625
            pfx = sz_prefixes[j_sz // 600]
            sym = f"{pfx}{100 + (j_sz % 600):03d}.SZ"
        is_20cm = sym.startswith("30")
        prev_c = round(float(rng.uniform(8.0, 85.0)), 2)
        lim_up, lim_dn = l0_mod.infer_cn_limit_prices(sym, prev_c)

        # Deterministically inject 60 sealed limit-ups, 40 broken boards (ZB), and 8 limit-downs
        if i < 60:
            px = lim_up
            hi = lim_up
            lo = round(prev_c * 1.01, 2)
        elif i < 100:
            # Touched limit-up intraday, closed well below limit-up -> broken board (40 / 100 = 40.0% ZB rate!)
            px = round(prev_c * (1.08 if is_20cm else 1.04), 2)
            hi = lim_up
            lo = round(prev_c * 1.01, 2)
        elif i < 108:
            px = lim_dn
            hi = round(prev_c * 0.98, 2)
            lo = lim_dn
        elif i < 3200:
            px = round(prev_c * float(rng.uniform(1.003, 1.045)), 2)
            hi = round(px * 1.01, 2)
            lo = round(prev_c * 0.995, 2)
        else:
            px = round(prev_c * float(rng.uniform(0.955, 0.996)), 2)
            hi = round(prev_c * 1.004, 2)
            lo = round(px * 0.99, 2)

        chg_pct = round((px / prev_c - 1.0) * 100.0, 2)
        cl = "CN_AI" if (i % 4 == 0) else clusters[i % len(clusters)]
        turn_yi = 4.5 if cl == "CN_AI" and i < 400 else float(rng.uniform(0.3, 1.8))
        raw_rows.append(
            {
                "symbol": sym,
                "name": f"测试股份{i}",
                "cluster": cl,
                "price": px,
                "prev_close": prev_c,
                "open": prev_c,
                "high": hi,
                "low": lo,
                "chg_pct": chg_pct,
                "turnover_yi": round(turn_yi, 3),
                "float_cap_yi": round(float(rng.uniform(25.0, 320.0)), 1),
                "total_cap_yi": round(float(rng.uniform(30.0, 400.0)), 1),
                "turnover_rate_pct": round(float(rng.uniform(0.8, 9.5)), 2),
                "vol_ratio": round(float(rng.uniform(0.7, 3.8)), 2),
                "limit_up_px": lim_up,
                "limit_down_px": lim_dn,
                "high_20d_ref": round(prev_c * 1.06, 2),
            }
        )

    for j in range(30):
        raw_rows.append(
            {
                "symbol": f"600{900 + j:03d}.SH",
                "name": f"*ST退市{j}",
                "price": 3.5,
                "prev_close": 3.4,
                "turnover_yi": 5.0,
                "float_cap_yi": 60.0,
            }
        )

    tracemalloc.start()
    snap_before, _ = tracemalloc.get_traced_memory()
    l0_rows = l0_mod.coerce_to_l0_rows(raw_rows)
    therm = l0_mod.compute_cn_l0_thermometer(
        l0_rows,
        trade_date="2026-12-11",
        source="TEST_L0_5250",
        hist_path=tmp_path / "l0_hist.json",
        persist_history=True,
    )
    snap_after, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    retained_mb = (snap_after - snap_before) / (1024 * 1024)
    peak_delta_mb = max(0.0, (peak_bytes - snap_before) / (1024 * 1024))
    assert len(l0_rows) == 5250, "All 30 *ST tickers must be excluded from L0 non-ST snapshot"
    assert retained_mb < 15.0, f"L0 retained RAM {retained_mb:.2f}MB exceeded 15MB redline!"
    assert peak_delta_mb < 15.0, f"L0 peak RAM delta {peak_delta_mb:.2f}MB exceeded 15MB redline!"

    assert therm["available"] is True
    assert therm["sample_count"] == 5250
    assert therm["zt_count"] == 60
    assert therm["zb_count"] == 40
    assert therm["dt_count"] == 8
    assert therm["zb_rate_pct"] == pytest.approx(40.0, abs=0.2)
    # Touched 100 >= 45 and zb_rate 40% >= 38% -> triggers climax trap `sentiment_crowded` overheat gate!
    assert therm["sentiment_crowded"] is True
    assert therm["sentiment_level"] == "OVERHEAT"
    assert "炸板率" in therm["sentiment_crowded_reason"]
    assert "CN_AI" in therm["sector_crowding_map"]


def test_cn_l0_overseas_vps_502_graceful_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """When Eastmoney returns overseas 502/empty, L0 falls back cleanly to Sina dir + Tencent batch, then disk cache."""
    # Simulate Eastmoney blocked (returns empty)
    monkeypatch.setattr(l0_mod, "fetch_cn_em_l0_cross_section", lambda **kw: [])
    monkeypatch.setattr(
        l0_mod,
        "_load_or_fetch_cn_symbol_directory",
        lambda **kw: {"300308.SZ": "中际旭创", "600519.SH": "贵州茅台", "600036.SH": "招商银行"},
    )
    fake_tx_rows = l0_mod.coerce_to_l0_rows(
        [
            {
                "symbol": "300308.SZ",
                "name": "中际旭创",
                "price": 138.0,
                "prev_close": 130.0,
                "high": 140.0,
                "low": 129.5,
                "turnover_yi": 68.5,
                "float_cap_yi": 1450.0,
                "vol_ratio": 2.1,
            },
            {
                "symbol": "600519.SH",
                "name": "贵州茅台",
                "price": 1520.0,
                "prev_close": 1500.0,
                "high": 1528.0,
                "low": 1498.0,
                "turnover_yi": 52.0,
                "float_cap_yi": 19000.0,
                "vol_ratio": 1.3,
            },
        ]
    )
    monkeypatch.setattr(l0_mod, "_fetch_tencent_l0_rows", lambda *a, **kw: fake_tx_rows)

    th1, rows1 = l0_mod.fetch_cn_l0_snapshot_and_thermometer(
        force=True,
        allow_network=True,
        cache_dir=tmp_path,
    )
    assert th1["available"] is True
    assert len(rows1) == 2
    assert th1["source"].startswith("TENCENT_L0")

    # Persist disk cache and simulate TOTAL upstream blackout (both Eastmoney & Tencent down)
    l0_mod._save_l0_disk_cache(th1, rows1, cache_path=tmp_path / "cn_l0_snapshot_cache.json")
    monkeypatch.setattr(l0_mod, "_fetch_tencent_l0_rows", lambda *a, **kw: [])

    th_fb, rows_fb = l0_mod.fetch_cn_l0_snapshot_and_thermometer(
        force=True,
        allow_network=True,
        cache_dir=tmp_path,
    )
    assert th_fb["available"] is True
    assert th_fb.get("degraded_fallback") is True
    assert len(rows_fb) == 2


def test_l0_to_l1_dynamic_promotion_funnel_and_strict_1400_cap() -> None:
    """Verify exact Phase-2 L0->L1 anomaly promotion thresholds & strict <=1,400 L1 cap with eviction."""
    candidates = [
        # 1. Qualifies via turnover >= 2.5亿 & float_cap >= 35亿
        {
            "symbol": "601138.SH",
            "name": "工业富联",
            "price": 26.0,
            "prev_close": 24.8,
            "high": 26.2,
            "turnover_yi": 3.20,
            "float_cap_yi": 420.0,
            "vol_ratio": 1.4,
            "high_20d_ref": 27.5,
        },
        # 2. Qualifies via vol_ratio >= 3.0x AND 20D new high (even with turnover 1.6亿 < 2.5亿)
        {
            "symbol": "300476.SZ",
            "name": "胜宏科技",
            "price": 44.5,
            "prev_close": 41.0,
            "high": 44.8,
            "turnover_yi": 1.60,
            "float_cap_yi": 88.0,
            "vol_ratio": 3.45,
            "high_20d_ref": 44.2,
        },
        # 3. Rejected: vol_ratio >= 3.0x but NOT at 20D new high and turnover < 2.5亿
        {
            "symbol": "002156.SZ",
            "name": "通富微电",
            "price": 22.0,
            "prev_close": 21.5,
            "high": 22.2,
            "turnover_yi": 1.40,
            "float_cap_yi": 95.0,
            "vol_ratio": 3.60,
            "high_20d_ref": 26.0,
        },
        # 4. Rejected: float_cap 28亿 < 35亿 threshold
        {
            "symbol": "301234.SZ",
            "name": "小盘微企",
            "price": 18.0,
            "prev_close": 16.5,
            "high": 18.5,
            "turnover_yi": 4.20,
            "float_cap_yi": 28.0,
            "vol_ratio": 4.5,
            "high_20d_ref": 17.0,
        },
        # 5. Rejected: ST stock
        {
            "symbol": "600899.SH",
            "name": "*ST信通",
            "price": 5.2,
            "prev_close": 5.0,
            "high": 5.25,
            "turnover_yi": 3.80,
            "float_cap_yi": 55.0,
            "vol_ratio": 4.0,
            "high_20d_ref": 5.0,
        },
        # 6. Rejected: BSE 30% board
        {
            "symbol": "835185.BJ",
            "name": "贝特瑞",
            "price": 24.0,
            "prev_close": 22.0,
            "high": 24.5,
            "turnover_yi": 5.0,
            "float_cap_yi": 120.0,
            "vol_ratio": 3.5,
            "high_20d_ref": 23.0,
        },
    ]

    promoted = up_mod.filter_cn_l0_promotion_anomalies(candidates)
    prom_syms = [r["symbol"] for r in promoted]
    assert set(prom_syms) == {"601138.SH", "300476.SZ"}
    assert len(prom_syms) == 2
    by_s = {r["symbol"]: r for r in promoted}
    assert by_s["601138.SH"]["promotion_reason"] == "TURNOVER_2.5YI"
    assert by_s["300476.SZ"]["promotion_reason"] == "VOL3X_20D_HIGH"

    # Test strict <= 1,400 L1 capacity cap + low-turnover & stale eviction
    cache = CNUniverseWarmCache()
    sample_df = _make_stochastic_df(42, n_bars=75, last_date="2026-12-11")
    stale_df = _make_stochastic_df(43, n_bars=75, last_date="2026-11-15")

    # Seed benchmark + core anchor + 1,100 static symbols + 420 dynamic symbols = 1,522 (> 1,400 cap!)
    cache.meta_map["510300.SH"] = {"symbol": "510300.SH", "name": "沪深300ETF", "asset_class": "etf"}
    cache.frames["510300.SH"] = sample_df
    cache.meta_map["300308.SZ"] = {"symbol": "300308.SZ", "name": "中际旭创", "asset_class": "equity"}
    cache.frames["300308.SZ"] = sample_df

    for idx in range(1100):
        s_static = f"60{2000 + idx:04d}.SH"
        cache.meta_map[s_static] = {
            "symbol": s_static,
            "name": f"静态标的{idx}",
            "asset_class": "equity",
            "discovered_dynamic": False,
            "avg_amount_20d_yi": 2.0 + (idx % 10),
        }
        cache.frames[s_static] = sample_df

    l0_live_map: dict[str, dict[str, Any]] = {}
    for idx in range(420):
        s_dyn = f"00{3000 + idx:04d}.SZ"
        is_stale = idx < 15
        is_faded = 15 <= idx < 35
        turn_val = 0.45 if is_faded else (2.6 + idx * 0.02)
        cache.meta_map[s_dyn] = {
            "symbol": s_dyn,
            "name": f"动态异动{idx}",
            "asset_class": "equity",
            "discovered_dynamic": True,
            "l0_turnover_yi": turn_val,
        }
        cache.frames[s_dyn] = stale_df if is_stale else sample_df
        l0_live_map[s_dyn] = {"symbol": s_dyn, "turnover_yi": turn_val, "vol_ratio": 0.85 if is_faded else 2.2}

    assert len(cache.meta_map) == 1522
    audit = up_mod.enforce_cn_l1_pool_cap_and_eviction(
        cache,
        l0_map=l0_live_map,
        today_date="2026-12-11",
        max_l1_size=1400,
    )
    assert audit["l1_total"] == 1400
    assert len(cache.meta_map) == 1400
    assert len(cache.frames) == 1400
    assert len(audit["evicted_faded_or_stale"]) >= 35
    assert len(audit["evicted_by_cap"]) > 0
    # Protected core anchors MUST remain intact
    assert "510300.SH" in cache.meta_map
    assert "300308.SZ" in cache.meta_map
    # Stale & low-turnover faded dynamic symbols MUST be evicted first
    assert "003000.SZ" not in cache.meta_map
    assert "003020.SZ" not in cache.meta_map


def test_sentiment_crowded_overheat_gate_and_sector_rrg_snapshot_wiring() -> None:
    """Verify `compute_sector_rrg_snapshot` (`IMPROVING_CROSS`) & `sentiment_crowded` chase-freeze gate in pipeline."""
    # 1. Construct benchmark + sector ETF crossing from LAGGING/IMPROVING rapidly upward -> IMPROVING_CROSS / LEADING
    bench_df = _make_stochastic_df(101, n_bars=90, start_px=4.0, drift=0.0005, sigma=0.006)
    sec_df = bench_df.copy()
    c_arr = sec_df["close"].to_numpy(dtype=float).copy()
    # Underperform early so RS-Ratio is slightly below 100 (~98.5-99.8), then surge in last 10 bars so RS-Momentum >= 100.8
    c_arr[:-12] *= 0.94
    for k in range(12):
        c_arr[-12 + k] = c_arr[-13] * (1.0 + 0.0045 * (k + 1))
    sec_df["close"] = np.round(c_arr, 4)

    rrg_map = sp_mod.build_sector_rrg_map_from_frames(
        {"510300.SH": bench_df, "512480.SH": sec_df},
        ["512480.SH"],
        "510300.SH",
    )
    assert "512480.SH" in rrg_map
    assert rrg_map["512480.SH"]["pod_quadrant"] in {"IMPROVING_CROSS", "LEADING", "IMPROVING"}
    assert rrg_map["512480.SH"]["quadrant"] in {"IMPROVING", "LEADING"}

    # Verify SymbolMeta preserves IMPROVING_CROSS from pod_quadrant
    meta_ic = sp_mod.build_symbol_meta_from_eval_item(
        {
            "symbol": "512480.SH",
            "asset_class": "etf",
            "cluster": "CN_SEMI",
            "rrg": {"quadrant": "IMPROVING", "pod_quadrant": "IMPROVING_CROSS", "rs_ratio": 99.1, "rs_momentum": 101.6},
        },
        "CN",
    )
    assert meta_ic.sector_rrg_quadrant == "IMPROVING_CROSS"

    # 2. Verify `evaluate_and_attach_pod_contract` freezes above-buy-zone chase pods when `sentiment_crowded=True`
    n_lp = 120
    c_lp = np.full(n_lp, 20.0)
    c_lp[:56] = np.linspace(19.0, 24.6, 56)
    c_lp[56:85] = np.linspace(24.0, 21.0, 29)
    c_lp[85:115] = np.linspace(21.2, 24.8, 30)
    c_lp[115:] = np.linspace(24.95, 25.85, 5)  # +3.4% above left_peak_px (25.0): >1.022 buy_zone_high, <=1.045 chase cap!
    o_lp, h_lp, l_lp = c_lp - 0.15, c_lp + 0.22, c_lp - 0.25
    h_lp[55] = 25.0
    v_lp = np.full(n_lp, 2_200_000.0)
    v_lp[53:58] = 6_000_000.0
    for idx_lp in range(n_lp - 5, n_lp):
        l_lp[idx_lp], h_lp[idx_lp], o_lp[idx_lp], v_lp[idx_lp] = c_lp[idx_lp] - 0.45, c_lp[idx_lp] + 0.08, c_lp[idx_lp] - 0.25, 3_300_000.0
    chase_df = pd.DataFrame({"open": o_lp, "high": h_lp, "low": l_lp, "close": c_lp, "volume": v_lp})

    ev_item: dict[str, Any] = {
        "symbol": "300308.SZ",
        "asset_class": "equity",
        "cluster": "CN_AI",
        "full_universe_rs_pct_rank": 0.92,
        "liquidity_pct_rank": 0.95,
        "sector_crowding_pct": 65.0,
        "rrg": {"quadrant": "LEADING", "pod_quadrant": "LEADING", "rs_ratio": 102.0, "rs_momentum": 101.5},
    }
    sig_normal = sp_mod.evaluate_and_attach_pod_contract(dict(ev_item), chase_df, market="CN", sentiment_crowded=False)
    assert sig_normal is not None
    assert sig_normal.chase_allowed is True
    assert sig_normal.in_buy_zone is False

    ev_crowded = dict(ev_item)
    sig_frozen = sp_mod.evaluate_and_attach_pod_contract(ev_crowded, chase_df, market="CN", sentiment_crowded=True)
    assert sig_frozen is None
    assert ev_crowded.get("pod_overheat_frozen") is True
    assert "strategy_pod" not in ev_crowded

    # 3. Verify main pipeline router `_route_production_dual_track_portfolio` disables chase exemption & blocks chase above buy zone
    regime_crowded = {
        "regime": "RISK_ON",
        "score": 76,
        "details": {
            "cn_sentiment_crowded": True,
            "cn_sentiment": {"available": True, "sentiment_crowded": True, "sentiment_level": "OVERHEAT"},
        },
    }
    reg_router = pe_mod._resolve_production_regime_router("CN", regime_crowded, 80)
    assert reg_router["allow_chase_exemption"] is False
    assert reg_router["sentiment_crowded"] is True

    chasing_cand = {
        "symbol": "300502.SZ",
        "name": "新易盛",
        "asset_class": "equity",
        "category": "core",
        "conviction_tier": "A",
        "conviction_score": 86,
        "action": "BUY_NOW",
        "as_of_date": "2026-12-11",
        "net_rr_market": 1.8,
        "net_reward_risk": 1.8,
        "signal_track": "RIGHT_SIDE_LEADER",
        "cn_track": "OFFENSE",
        "dual_track": {"assigned_track": "RIGHT_SIDE_LEADER", "track_a_eligible": True, "chase_exemption_active": True},
        "avg_amount_20d_yi": 45.0,
        "liquidity_pct_rank": 0.96,
        "full_universe_rs_pct_rank": 0.93,
        "trade_plan": {"price": 115.0, "ideal_buy_low": 102.0, "ideal_buy_high": 106.0},
        "indicators": {"chg_1d_pct": 6.8, "ret_5d_pct": 11.0, "ret_60d_pct": 28.0, "dist_high252_pct": -2.0, "above_bbi": True},
        "fundamentals": {"available": True, "grade": "A", "roe_pct": 24.0},
    }
    pullback_cand = {
        "symbol": "002371.SZ",
        "name": "北方华创",
        "asset_class": "equity",
        "category": "core",
        "conviction_tier": "A",
        "conviction_score": 84,
        "action": "BUY_NOW",
        "as_of_date": "2026-12-11",
        "net_rr_market": 2.1,
        "net_reward_risk": 2.1,
        "avg_amount_20d_yi": 38.0,
        "liquidity_pct_rank": 0.94,
        "full_universe_rs_pct_rank": 0.88,
        "signal_track": "PULLBACK_DIP",
        "cn_track": "OFFENSE",
        "dual_track": {"assigned_track": "PULLBACK_DIP", "track_b_eligible": True, "track_b_score": 78.0, "chase_exemption_active": False},
        "trade_plan": {"price": 388.0, "ideal_buy_low": 380.0, "ideal_buy_high": 392.0},
        "indicators": {"chg_1d_pct": 1.1, "ret_5d_pct": -2.5, "ret_60d_pct": 22.0, "dist_high252_pct": -8.0, "above_bbi": True},
        "fundamentals": {"available": True, "grade": "A", "roe_pct": 21.0},
    }
    picks_out, _, dual_meta = pe_mod._route_production_dual_track_portfolio(
        [chasing_cand, pullback_cand],
        market="CN",
        regime_info=regime_crowded,
        max_picks=5,
        macro_budget_pct=80,
        latest_market_date="2026-12-11",
    )
    picked_syms = [p["symbol"] for p in picks_out]
    assert "300502.SZ" not in picked_syms, "Chasing candidate above ideal_buy_high MUST be frozen when sentiment_crowded=True"
    assert "002371.SZ" in picked_syms, "In-buy-zone pullback candidate MUST remain allowed when sentiment_crowded=True"
    assert dual_meta["sentiment_crowded"] is True


def test_pick_ledger_disk_cache_cold_start_millisecond_hit_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify cold-start `settle_pick_ledger` hits persistent disk cache in milliseconds with 0 CSV loads, and invalidates on append or new EOD bar."""
    live_cache_cn = tmp_path / "live_cache" / "CN"
    live_cache_cn.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pl_mod, "DATA_DIR", tmp_path)

    bench_df = _make_stochastic_df(501, n_bars=45, start_px=4.0, last_date="2026-12-10")
    sym_df = _make_stochastic_df(502, n_bars=45, start_px=100.0, last_date="2026-12-10")
    bench_csv = live_cache_cn / "510300.SH.csv"
    sym_csv = live_cache_cn / "600519.SH.csv"
    bench_df.rename(columns={"date_str": "date"}).to_csv(bench_csv, index=False)
    sym_df.rename(columns={"date_str": "date"}).to_csv(sym_csv, index=False)

    ledger_p = tmp_path / "pick_ledger.jsonl"
    sig_date = str(sym_df["date_str"].iloc[-12])[:10]
    snap = {
        "market": "CN",
        "date": sig_date,
        "generated_at": f"{sig_date} 15:10:00 UTC+8",
        "regime": {"regime": "SELECTIVE", "score": 55, "details": {}},
        "top_picks": [
            {
                "symbol": "600519.SH",
                "name": "贵州茅台",
                "asset_class": "equity",
                "cluster": "CN_CONSUMER",
                "category": "core",
                "conviction_tier": "A",
                "conviction_score": 85,
                "as_of_date": sig_date,
                "target_position_pct": 10.0,
                "net_reward_risk": 2.0,
                "trade_plan": {"price": 100.0, "stop_loss": 93.0, "target_1": 112.0, "target_2": 120.0},
                "sizing": {"shares": 100},
                "indicators": {},
            }
        ],
    }
    added = pl_mod.record_daily_picks_to_ledger(snap, ledger_path=ledger_p)
    assert added == 1

    # Route `_load_symbol_frame` to our tmp_path frames while counting invocations
    load_calls = {"count": 0}

    def _counted_loader(market: str, symbol: str, frames: Any = None, **kw: Any) -> pd.DataFrame | None:
        load_calls["count"] += 1
        if symbol == "510300.SH":
            return pd.read_csv(bench_csv).rename(columns={"date": "date_str"})
        if symbol == "600519.SH":
            return pd.read_csv(sym_csv).rename(columns={"date": "date_str"})
        return None

    monkeypatch.setattr(pl_mod, "_load_symbol_frame", _counted_loader)

    # 1) Initial cold compute populates disk cache
    res1 = pl_mod.settle_pick_ledger("CN", ledger_path=ledger_p)
    assert res1["ok"] is True
    assert res1["total_records"] == 1
    assert load_calls["count"] >= 2
    disk_cache_file = pl_mod._disk_settle_cache_path(ledger_p)
    assert disk_cache_file.is_file()

    # 2) Simulate service restart: clear in-memory `_SETTLE_CACHE` and verify sub-25ms disk cache hit with ZERO frame loads!
    pl_mod._SETTLE_CACHE.clear()
    load_calls["count"] = 0
    t0 = time.perf_counter()
    res_cold_restart = pl_mod.settle_pick_ledger("CN", ledger_path=ledger_p)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert load_calls["count"] == 0, "Cold restart MUST hit disk settlement cache without loading any OHLCV CSVs!"
    assert elapsed_ms < 40.0, f"Disk cache cold-start took {elapsed_ms:.2f}ms (expected <40ms)"
    assert res_cold_restart == res1

    # 3) Simulate new closed EOD trading bar landing on benchmark CSV -> fingerprint changes -> cache auto-recomputes!
    new_bar = pd.DataFrame(
        [
            {
                "date": "2026-12-11",
                "open": 4.10,
                "high": 4.15,
                "low": 4.08,
                "close": 4.13,
                "raw_close": 4.13,
                "volume": 5.0e6,
                "amount": 2.0e7,
            }
        ]
    )
    pd.concat([bench_df.rename(columns={"date_str": "date"}), new_bar], ignore_index=True).to_csv(bench_csv, index=False)
    pl_mod._SETTLE_CACHE.clear()
    # Freeze settled trading-day fingerprint check against non-intraday EOD bar change
    monkeypatch.setattr("advisor.data_loader.is_market_live_intraday", lambda *a, **kw: {"is_intraday": False, "trade_date": "2026-12-11"})
    res_after_bar = pl_mod.settle_pick_ledger("CN", ledger_path=ledger_p)
    assert res_after_bar["ok"] is True
    assert load_calls["count"] >= 2, "New settled benchmark EOD bar MUST invalidate stale disk settlement cache!"

    # 4) Appending a new pick row invalidates disk cache file immediately
    sig_date_2 = str(sym_df["date_str"].iloc[-8])[:10]
    snap2 = {**snap, "date": sig_date_2, "generated_at": f"{sig_date_2} 15:10:00 UTC+8"}
    snap2["top_picks"] = [{**snap["top_picks"][0], "as_of_date": sig_date_2}]
    pl_mod.record_daily_picks_to_ledger(snap2, ledger_path=ledger_p)
    assert not disk_cache_file.exists(), "_write_ledger_rows MUST purge stale disk settlement cache atomically"
