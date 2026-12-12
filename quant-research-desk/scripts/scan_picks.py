"""Feature 1: Multi-Playbook Live Stock Recommender (`scan_picks.py`).

Usage:
  .venv/Scripts/python.exe scripts/scan_picks.py --market ALL --top 5 --live
  .venv/Scripts/python.exe scripts/scan_picks.py --market US --top 5 --live --watchlist PLTR,APP
  .venv/Scripts/python.exe scripts/scan_picks.py --market CN --top 5 --offline
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from advisor.advanced_signals import assess_market_regime, compute_rrg_quadrant  # noqa: E402
from advisor.cross_section_factors import (  # noqa: E402
    compute_low_vol_and_ivol,
    evaluate_dm_momentum_crash_switch,
)
from advisor.data_loader import (  # noqa: E402
    CN_CLUSTER_FALLBACK_ETF,
    CN_CLUSTER_TO_ETF,
    CN_DEFENSIVE_SYMBOLS,
    US_CLUSTER_FALLBACK_ETF,
    US_CLUSTER_TO_ETF,
    US_DEFENSIVE_SYMBOLS,
    FundamentalsStore,
    load_macro_snapshot,
    load_market_universe,
    resolve_cn_style_benchmark,
)
from advisor.playbooks import (  # noqa: E402
    PLAYBOOK_RULES_VERSION,
    evaluate_stock_fusion,
    load_calibration_weights,
)
from desk.indicators import compute_bbi  # noqa: E402

_EVAL_CACHE_LOCK = threading.RLock()
_EVAL_CACHE_BY_MKT: dict[str, dict[str, tuple[tuple[Any, ...], dict[str, Any]]]] = {"US": {}, "CN": {}}


def clear_scan_eval_cache(market: str | None = None) -> None:
    """Release transient full-universe evaluation dicts so multi-hundred-MB dicts never linger after rebalance."""
    with _EVAL_CACHE_LOCK:
        if market:
            mkt_k = str(market).upper()
            if mkt_k in _EVAL_CACHE_BY_MKT:
                _EVAL_CACHE_BY_MKT[mkt_k].clear()
        else:
            for bucket in _EVAL_CACHE_BY_MKT.values():
                bucket.clear()


def _frame_tail_sig(df: pd.DataFrame | None) -> tuple[Any, ...]:
    if df is None or df.empty:
        return ()
    last = df.iloc[-1]
    d_last = str(last.get("date_str", ""))[:10] if "date_str" in df.columns else ""
    d_prev = str(df["date_str"].iloc[-2])[:10] if ("date_str" in df.columns and len(df) >= 2) else ""
    c_prev = round(float(df["close"].iloc[-2]), 4) if len(df) >= 2 else 0.0
    return (
        len(df),
        d_last,
        round(float(last.get("open", 0.0)), 4),
        round(float(last.get("high", 0.0)), 4),
        round(float(last.get("low", 0.0)), 4),
        round(float(last.get("close", 0.0)), 4),
        round(float(last.get("volume", 0.0)), 1),
        d_prev,
        c_prev,
    )


def _fund_sig(fund: dict[str, Any] | None) -> tuple[Any, ...]:
    if not isinstance(fund, dict) or not fund:
        return ()
    return (
        str(fund.get("as_of_period") or fund.get("latest_quarter") or ""),
        fund.get("grade"),
        fund.get("roe_pct"),
        fund.get("rev_yoy_pct"),
        fund.get("ni_yoy_pct"),
        fund.get("eps_surprise_pct"),
    )

JOURNAL_PATH = ROOT_DIR / "advisor" / "signal_journal.jsonl"

HARD_TECH_CLUSTERS: dict[str, set[str]] = {
    "US": {"US_SEMI", "US_TECH", "US_COMM", "US_CLOUD", "US_CYBER", "US_ROBOT", "US_NUCLEAR", "US_DEFENSE"},
    "CN": {"CN_SEMI", "CN_CHIP_EQ", "CN_TECH", "CN_AI", "CN_SOFT", "CN_COMM", "CN_ROBOT"},
}
HARD_TECH_EXTRA_SYMBOLS: set[str] = {
    # AI datacenter power / cooling / nuclear / smart EV / robotics / semiconductor target metals
    "BE",
    "VRT",
    "GEV",
    "VST",
    "CEG",
    "ETN",
    "601689.SH",
    "601127.SH",
    "601958.SH",
}
NON_HARD_TECH_EXCLUSIONS: set[str] = {
    # Traditional telecom carriers, ad agencies & legacy media (keep Hard-Tech board pure)
    "600941.SH",
    "601728.SH",
    "600050.SH",
    "002027.SZ",
    "T",
    "VZ",
    "TMUS",
    "CMCSA",
    "DIS",
    "CHTR",
    "OMC",
    "IPG",
    "FOXA",
    "FOX",
    "NWSA",
    "NWS",
    "WBD",
    "PARA",
    "PSKY",
    "LYV",
    "MTCH",
    "TKO",
}


def is_hard_tech_equity(market: str, item: dict[str, Any]) -> bool:
    if item.get("asset_class") != "equity":
        return False
    sym = item.get("symbol", "")
    if sym in NON_HARD_TECH_EXCLUSIONS:
        return False
    if sym in HARD_TECH_EXTRA_SYMBOLS:
        return True
    return item.get("cluster", "") in HARD_TECH_CLUSTERS.get(market.upper(), set())


def compute_pick_rank_score(item: dict[str, Any]) -> float:
    """Institutional quality-first ranking score (replaces naive playbook-count sorting).

    Rewards Stage-2 leaders, RS 60d new highs, high conviction, solid fundamentals & clean overhead supply;
    penalizes Stage-4 downtrends, heavy trapped overhead supply (>=65%), and D-grade financials.
    """
    score = float(item.get("fusion_score") or 0.0)
    conv = item.get("conviction")
    if conv == "HIGH":
        score += 4.5
    elif conv == "MEDIUM":
        score += 1.5
    if len(item.get("triggered_playbooks") or []) >= 2:
        score += 2.5

    st_code = (item.get("stage") or {}).get("code", "")
    if st_code == "STAGE_2_UPTREND":
        score += 3.0
    elif st_code == "STAGE_3_TOP":
        score -= 4.0
    elif st_code == "STAGE_4_DOWNTREND":
        score -= 8.0

    ind = item.get("indicators") or {}
    if ind.get("rs_new_high_60"):
        score += 2.5
    down_res = ind.get("down_mkt_resilience_pct")
    if down_res is not None and float(down_res) >= 0.4:
        score += 1.5

    tp = item.get("trade_plan") or {}
    rr_now = float(tp.get("rr_now") or 0.0)
    score += min(4.0, max(0.0, rr_now - 1.8) * 2.0)

    ov = float((item.get("volume_profile") or {}).get("overhead_supply_pct") or 0.0)
    if ov >= 0.65:
        score -= 5.0
    elif ov <= 0.20:
        score += 1.5

    f_grade = (item.get("fundamentals") or {}).get("grade", "")
    f_metrics = (item.get("fundamentals") or {}).get("metrics") or {}
    if f_grade == "A":
        score += 2.0
    elif f_grade == "D":
        score -= 6.0

    rev_g = f_metrics.get("rev_yoy_pct")
    ni_g = f_metrics.get("ni_yoy_pct")
    if (rev_g is not None and float(rev_g) >= 18.0) or (ni_g is not None and float(ni_g) >= 20.0):
        score += 2.5

    rrg_q = (item.get("rrg") or {}).get("quadrant", "NEUTRAL")
    if rrg_q == "LEADING":
        score += 2.5
    elif rrg_q == "IMPROVING":
        score += 1.2
    elif rrg_q == "LAGGING":
        score -= 2.5

    # CN-specific empirically validated alpha adjustments (exempt Track A right-side leaders from low-heat bias!)
    dt_ctx = item.get("dual_track") if isinstance(item.get("dual_track"), dict) else {}
    is_track_a_leader = str(item.get("signal_track") or dt_ctx.get("assigned_track") or "").upper() == "RIGHT_SIDE_LEADER"
    if str(item.get("market") or "").upper() == "CN" and item.get("asset_class") == "equity":
        vh = ind.get("vol_heat_20_120")
        if vh is not None and not is_track_a_leader:
            vh_f = float(vh)
            if vh_f <= 0.95:
                score += 3.5
            elif vh_f <= 1.25:
                score += 1.5
            elif vh_f >= 2.00:
                score -= 6.5
            elif vh_f >= 1.65:
                score -= 3.5
        elif vh is not None and is_track_a_leader:
            vh_f = float(vh)
            if 0.90 <= vh_f <= 2.30:
                score += 2.5
            elif vh_f >= 2.80:
                score -= 3.0
        cfo_v = f_metrics.get("cfo_to_ni_pct")
        if cfo_v is not None:
            if float(cfo_v) >= 1.0:
                score += 2.5
            elif float(cfo_v) < 0.20:
                score -= 3.0
        rev_acc = f_metrics.get("rev_accel_pct")
        ni_acc = f_metrics.get("ni_accel_pct")
        if (rev_acc is not None and float(rev_acc) >= 5.0) or (ni_acc is not None and float(ni_acc) >= 15.0):
            score += 2.5
        crowd = item.get("sector_crowding_pct")
        if crowd is not None:
            cf = float(crowd)
            if cf >= 88.0:
                score -= 5.0
            elif cf >= 82.0:
                score -= 2.5
            elif 30.0 <= cf <= 75.0 and rrg_q in {"LEADING", "IMPROVING"}:
                score += 2.0

    # Prevent low-beta non-growth defensive utilities/hotels/pharmacies from dominating offensive leader slots
    beta60 = ind.get("beta60")
    cluster = str(item.get("cluster") or "")
    if (
        item.get("asset_class") == "equity"
        and beta60 is not None
        and float(beta60) < 0.72
        and cluster in {
            "US_STAPLE", "US_UTIL", "US_REIT", "US_HEALTH", "US_IND", "US_CONS",
            "CN_CONS", "CN_PHARMA", "CN_BANK", "CN_DIV", "CN_UTIL", "CN_TRANS", "CN_REAL",
        }
        and not (item.get("fundamentals") or {}).get("recent_pead")
        and (rev_g is None or float(rev_g) < 12.0)
        and (ni_g is None or float(ni_g) < 15.0)
    ):
        score -= 6.5

    # Wave 2/3/4 empirically validated quant strategy overlays
    qs = item.get("quant_signals") or {}
    mkt_u = str(item.get("market") or "").upper()
    veto_ice = bool((item.get("veto") or {}).get("ice_veto"))
    is_def_pb = "P6_DEFENSIVE_SHELTER" in (item.get("triggered_playbooks") or [])

    # #24 Lagged Donchian Breakout (Wave 3: US + Ice-God Veto PASS t=4.10; CN FAIL -> US only)
    if mkt_u == "US" and not veto_ice:
        if qs.get("donchian_break55"):
            score += 3.5
        elif qs.get("donchian_break20"):
            score += 2.5

    # #37 Z-AVWAP institutional cost sweet-spot vs extended overheat
    if qs.get("avwap_sweet_spot") and not veto_ice:
        score += 1.5
    elif qs.get("avwap_overheat"):
        score -= 3.5

    # #42 GP/A quality & #40 Price-standardized PEAD SUE + CAR[-1,+1]
    gpa_tier = str(qs.get("gpa_tier") or (f_metrics.get("gpa_quality") or {}).get("tier") or "")
    if gpa_tier == "HIGH":
        score += 2.0
    elif gpa_tier == "LOW":
        score -= 3.0

    pead_pass = bool(qs.get("pead_sue_car_pass") or (item.get("fundamentals") or {}).get("pead_sue_car", {}).get("pead_sue_car_pass"))
    if pead_pass:
        score += 3.0
        if gpa_tier == "HIGH":
            score += 1.5

    # #44 Low Vol (252D) & Residual IVOL (60D): penalize lottery high-IVOL decile in offense, reward low-vol defense
    if not is_def_pb and qs.get("high_ivol_top_decile") and not pead_pass:
        score -= 4.0
    low_vol_rk = qs.get("low_vol_defensive_rank")
    if is_def_pb and (qs.get("defensive_low_vol") or (low_vol_rk is not None and float(low_vol_rk) >= 0.70)):
        score += 2.5

    # #29 Composite TSMOM ETF Bear-Gate (downweights offensive ETFs in negative multi-horizon momentum)
    if item.get("asset_class") == "etf" and not is_def_pb:
        if qs.get("tsmom_bear_gate"):
            score -= 4.0
        elif qs.get("tsmom_bull"):
            score += 1.5

    # Phase 2 Liquidity & Visibility Boost (blocks obscure cold small-caps from top ranks)
    vis_boost = item.get("visibility_boost")
    if vis_boost is None and isinstance(item.get("visibility"), dict):
        vis_boost = item["visibility"].get("visibility_boost")
    if vis_boost is not None:
        try:
            score += max(-10.0, min(6.0, float(vis_boost)))
        except (TypeError, ValueError):
            pass

    return round(score, 2)


def _compute_etf_tsmom_signal(df: pd.DataFrame | None) -> dict[str, Any]:
    """#29 Strictly causal 1M/3M/12M composite TSMOM bear-gate telemetry for ETF screening."""
    if df is None or df.empty or "close" not in df.columns or len(df) < 65:
        return {"tsmom_composite_pct": None, "tsmom_bull": False, "tsmom_bear_gate": False}
    close = pd.to_numeric(df["close"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(close) < 65 or close[-1] <= 0:
        return {"tsmom_composite_pct": None, "tsmom_bull": False, "tsmom_bear_gate": False}
    rets: list[float] = []
    for lb in (21, 63, 252):
        if len(close) > lb and close[-1 - lb] > 0:
            rets.append((close[-1] / close[-1 - lb]) - 1.0)
    if not rets:
        return {"tsmom_composite_pct": None, "tsmom_bull": False, "tsmom_bear_gate": False}
    comp = float(np.mean(rets))
    return {
        "tsmom_composite_pct": round(comp * 100.0, 2),
        "tsmom_bull": bool(comp > 0.0),
        "tsmom_bear_gate": bool(comp <= 0.0),
    }


def _compute_cn_sector_crowding(
    frames: dict[str, pd.DataFrame],
    meta_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute strictly causal 120d turnover-share crowding percentile per CN cluster over a consistent symbol cohort."""
    eq_series: list[tuple[str, np.ndarray, np.ndarray]] = []
    date_cov: dict[str, int] = {}
    for sym, df in frames.items():
        m = meta_map.get(sym, {})
        if m.get("asset_class") != "equity" or df is None or len(df) < 30 or "date_str" not in df.columns:
            continue
        cl = str(m.get("cluster") or "CN_OTHER")
        tail = df.tail(140)
        amts = pd.to_numeric(tail["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "amount" in tail.columns else (
            pd.to_numeric(tail["close"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            * pd.to_numeric(tail["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
        d_arr = tail["date_str"].astype(str).str[:10].to_numpy()
        eq_series.append((cl, d_arr, amts))
        for d_s, av in zip(d_arr, amts):
            if av > 0:
                date_cov[d_s] = date_cov.get(d_s, 0) + 1

    if not eq_series or not date_cov:
        return {}
    peak_cov = max(date_cov.values())
    min_cov = max(5, int(peak_cov * 0.60))
    bench_latest = (
        str(frames["510300.SH"]["date_str"].iloc[-1])[:10]
        if ("510300.SH" in frames and frames["510300.SH"] is not None and not frames["510300.SH"].empty)
        else None
    )
    valid_dates = sorted(d for d, c in date_cov.items() if c >= min_cov)
    ref_date = bench_latest if (bench_latest and date_cov.get(bench_latest, 0) >= min_cov) else (valid_dates[-1] if valid_dates else None)
    if not ref_date:
        return {}

    # Restrict strictly to symbols with valid turnover on ref_date (eliminates partial-fetch distortion!)
    mkt_amt: dict[str, float] = {}
    cl_amt: dict[str, dict[str, float]] = {}
    for cl, d_arr, amts in eq_series:
        if ref_date not in d_arr:
            continue
        for d_s, av in zip(d_arr, amts):
            if d_s <= ref_date and av > 0:
                mkt_amt[d_s] = mkt_amt.get(d_s, 0.0) + float(av)
                cl_amt.setdefault(cl, {})[d_s] = cl_amt.setdefault(cl, {}).get(d_s, 0.0) + float(av)

    if len(mkt_amt) < 25 or ref_date not in mkt_amt:
        return {}
    mkt_s = pd.Series(mkt_amt).sort_index()
    out: dict[str, dict[str, float]] = {}
    for cl, dmap in cl_amt.items():
        if ref_date not in dmap:
            continue
        cs = pd.Series(dmap).sort_index()
        share = (cs / mkt_s.reindex(cs.index)).dropna()
        if len(share) < 20 or ref_date not in share.index:
            continue
        win = share.loc[:ref_date].tail(120).to_numpy(dtype=float)
        cur = float(win[-1])
        pct = float(np.mean(win <= cur) * 100.0)
        out[cl] = {
            "crowding_pct": round(pct, 1),
            "turnover_share_pct": round(cur * 100.0, 2),
        }
    return out


def _compute_breadth(frames: dict[str, pd.DataFrame], bench_sym: str) -> tuple[float, float]:
    above_bbi, above_ma50, total = 0, 0, 0
    for sym, df in frames.items():
        if sym == bench_sym or len(df) < 60:
            continue
        c = df["close"].astype(float)
        px = float(c.iloc[-1])
        bbi = float(compute_bbi(c).iloc[-1])
        ma50 = float(c.rolling(50).mean().iloc[-1])
        if np.isfinite(px) and np.isfinite(bbi) and np.isfinite(ma50):
            total += 1
            if px >= bbi:
                above_bbi += 1
            if px >= ma50:
                above_ma50 += 1
    if total == 0:
        return 0.5, 0.5
    return above_bbi / total, above_ma50 / total


def scan_single_market(
    market: str,
    top_n: int = 5,
    live: bool = True,
    watchlist: list[str] | None = None,
    fund_store: FundamentalsStore | None = None,
    calibration: dict[str, Any] | None = None,
    progress_cb: Any = None,
    return_context: bool = False,
    extra_macro_info: dict[str, Any] | None = None,
    preloaded_universe: tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    def _emit(stage: str, done: int = 0, total: int = 0) -> None:
        if callable(progress_cb):
            try:
                progress_cb(stage, done, total)
            except Exception:
                pass

    fund_store = fund_store or FundamentalsStore()
    calibration = calibration if calibration is not None else load_calibration_weights()
    if preloaded_universe is not None:
        frames, meta_map, coverage = preloaded_universe
    else:
        frames, meta_map, coverage = load_market_universe(
            market=market,
            live=live,
            extra_tickers=watchlist,
            include_watchlist=True,
            progress_cb=progress_cb,
        )

    _emit("computing_regime", 0, len(frames))
    bench_sym = "SPY" if market == "US" else "510300.SH"
    bench_df = frames.get(bench_sym)
    bench_eval = bench_df.tail(460).reset_index(drop=True) if bench_df is not None and len(bench_df) > 460 else bench_df
    b_bbi, b_ma50 = _compute_breadth(frames, bench_sym)
    macro_info = load_macro_snapshot(market, frames, live=live)
    if isinstance(extra_macro_info, dict) and extra_macro_info:
        macro_info.update({k: v for k, v in extra_macro_info.items() if v is not None})
    regime_info = assess_market_regime(market, bench_eval, b_bbi, b_ma50, macro_info=macro_info)
    dm_crash = evaluate_dm_momentum_crash_switch(bench_eval)
    if isinstance(regime_info.get("details"), dict):
        regime_info["details"]["dm_crash_switch"] = dm_crash
    cluster_map = {sym: meta_map.get(sym, {}).get("cluster", "") for sym in frames}
    low_vol_ivol_map = compute_low_vol_and_ivol(frames, bench_eval, cluster_map=cluster_map)

    # Compute RRG across all sector ETFs (primary + fallback proxies)
    etf_map = US_CLUSTER_TO_ETF if market == "US" else CN_CLUSTER_TO_ETF
    fallback_etf_map = US_CLUSTER_FALLBACK_ETF if market == "US" else CN_CLUSTER_FALLBACK_ETF
    all_proxy_etfs = sorted(set(etf_map.values()) | set(fallback_etf_map.values()))
    bench_s = bench_eval.set_index("date_str")["close"] if bench_eval is not None and not bench_eval.empty else pd.Series(dtype=float)
    rrg_by_etf: dict[str, dict[str, Any]] = {}
    for etf_sym in all_proxy_etfs:
        if etf_sym in frames and not frames[etf_sym].empty and etf_sym != bench_sym:
            ef = frames[etf_sym]
            ef_tail = ef.tail(460) if len(ef) > 460 else ef
            s_c = ef_tail.set_index("date_str")["close"]
            rrg_by_etf[etf_sym] = compute_rrg_quadrant(s_c, bench_s)

    cn_crowding_map: dict[str, dict[str, float]] = (
        _compute_cn_sector_crowding(frames, meta_map) if str(market).upper() == "CN" else {}
    )
    cn_style_bench_cache: dict[str, pd.DataFrame] = {}
    if str(market).upper() == "CN":
        for sb_sym in ("510300.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH", "510880.SH"):
            sb_df = frames.get(sb_sym)
            if sb_df is not None and len(sb_df) >= 60:
                cn_style_bench_cache[sb_sym] = sb_df.tail(460).reset_index(drop=True) if len(sb_df) > 460 else sb_df

    evaluated: list[dict[str, Any]] = []
    eval_items = [(sym, df) for sym, df in frames.items() if sym != bench_sym and len(df) >= 60]
    total_eval = len(eval_items)
    mkt_u = str(market).upper()
    reg_sig = (str(regime_info.get("regime") or ""), round(float(regime_info.get("score") or 50.0), 1))
    bench_sigs: dict[str, tuple[Any, ...]] = {bench_sym: _frame_tail_sig(bench_eval)}
    for sb_k, sb_df in cn_style_bench_cache.items():
        bench_sigs[sb_k] = _frame_tail_sig(sb_df)
    with _EVAL_CACHE_LOCK:
        prev_eval_cache = dict(_EVAL_CACHE_BY_MKT.get(mkt_u) or {})
    next_eval_cache: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    eval_cache_hits = 0

    _emit("evaluating", 0, total_eval)
    for idx, (sym, df) in enumerate(eval_items, 1):
        m = meta_map.get(sym, {})
        cluster = m.get("cluster", f"{market}_OTHER")
        etf_proxy = etf_map.get(cluster)
        rrg = rrg_by_etf.get(etf_proxy)
        if rrg is None and cluster in fallback_etf_map:
            rrg = rrg_by_etf.get(fallback_etf_map[cluster])
        if rrg is None:
            rrg = {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}
        df_eval = df.tail(420).reset_index(drop=True) if len(df) > 420 else df
        as_of_date = str(df_eval["date_str"].iloc[-1])[:10] if ("date_str" in df_eval.columns and len(df_eval) > 0) else None
        fund = fund_store.get_snapshot(market, sym, as_of_date=as_of_date)

        # For CN equities, align RS/beta to style-matched benchmark (STAR50 / ChiNext / CSI500 / Dividend / CSI300)
        eff_bench_df = bench_eval
        style_bench_sym = bench_sym
        if mkt_u == "CN" and m.get("asset_class", "equity") == "equity":
            sb_sym = resolve_cn_style_benchmark(sym, cluster)
            if sb_sym in cn_style_bench_cache:
                eff_bench_df = cn_style_bench_cache[sb_sym]
                style_bench_sym = sb_sym

        sym_fp = (
            PLAYBOOK_RULES_VERSION,
            mkt_u,
            sym,
            str(m.get("name", sym)),
            str(m.get("asset_class", "equity")),
            str(cluster),
            bool(m.get("leveraged", False)),
            _frame_tail_sig(df_eval),
            style_bench_sym,
            bench_sigs.get(style_bench_sym, ()),
            str(rrg.get("quadrant") or "NEUTRAL"),
            round(float(rrg.get("rs_ratio") or 100.0), 2),
            round(float(rrg.get("rs_momentum") or 100.0), 2),
            reg_sig,
            _fund_sig(fund),
        )
        cached_pair = prev_eval_cache.get(sym)
        if cached_pair is not None and cached_pair[0] == sym_fp:
            res = copy.deepcopy(cached_pair[1])
            next_eval_cache[sym] = cached_pair
            eval_cache_hits += 1
        else:
            res = evaluate_stock_fusion(
                market=market,
                symbol=sym,
                name=m.get("name", sym),
                asset_class=m.get("asset_class", "equity"),
                cluster=cluster,
                df_1d=df_eval,
                bench_df=eff_bench_df,
                rrg=rrg,
                fund=fund,
                regime_info=regime_info,
                df_1h=None,
                calibration=calibration,
                leveraged=bool(m.get("leveraged", False)),
            )
            next_eval_cache[sym] = (sym_fp, copy.deepcopy(res))
        res["is_watchlist"] = bool(m.get("is_watchlist", False))
        if m.get("cn_spot_valuation"):
            res["cn_spot_valuation"] = m["cn_spot_valuation"]
        if mkt_u == "CN":
            res["style_benchmark"] = style_bench_sym
            c_info = cn_crowding_map.get(cluster)
            if c_info:
                res["sector_crowding_pct"] = c_info["crowding_pct"]
                res["sector_turnover_share_pct"] = c_info["turnover_share_pct"]

        # Merge Wave 2/4 cross-sectional & ETF TSMOM signals before final pick ranking
        qs = res.setdefault("quant_signals", {})
        lv_info = low_vol_ivol_map.get(sym) or {}
        if lv_info:
            qs["ann_vol_252_pct"] = lv_info.get("ann_vol_252d_pct")
            qs["ivol_60_pct"] = lv_info.get("ivol_60d_pct")
            qs["ivol_pct_rank"] = lv_info.get("ivol_pct_rank")
            qs["high_ivol_top_decile"] = bool(lv_info.get("lottery_high_ivol", False))
            qs["low_vol_defensive_rank"] = lv_info.get("low_vol_sector_rank")
            qs["defensive_low_vol"] = bool(lv_info.get("defensive_low_vol", False))
        if res.get("asset_class") == "etf":
            qs.update(_compute_etf_tsmom_signal(df_eval))

        res["rank_score"] = compute_pick_rank_score(res)
        evaluated.append(res)
        if idx % 60 == 0 or idx == total_eval:
            _emit("evaluating", idx, total_eval)

    with _EVAL_CACHE_LOCK:
        if return_context:
            # Daemon rebalance/radar callers pass return_context=True: never retain ~1,900 deepcopied dicts (~95MB) in RAM
            _EVAL_CACHE_BY_MKT[mkt_u] = {}
        else:
            _EVAL_CACHE_BY_MKT[mkt_u] = next_eval_cache
    prev_eval_cache.clear()
    next_eval_cache = {}
    if isinstance(coverage, dict):
        coverage["eval_cache_hits"] = eval_cache_hits

    # Partition into Actionable Picks (BUY_NOW / BUY_BREAKOUT), Pullback Watchlist (WAIT_PULLBACK), and Defensive Shelter
    # Exclude leveraged ETFs/ETNs from regular swing top picks to prevent volatility-decay products sneaking in
    def_syms = US_DEFENSIVE_SYMBOLS | CN_DEFENSIVE_SYMBOLS
    actionable = [
        x for x in evaluated
        if x["action"] in {"BUY_NOW", "BUY_BREAKOUT"}
        and "P6_DEFENSIVE_SHELTER" not in x["triggered_playbooks"]
        and x["symbol"] not in def_syms
        and not x.get("leveraged", False)
        and not x["veto"]["blacklist_veto"]
    ]
    actionable.sort(key=lambda x: (x["rank_score"], x["fusion_score"], x["trade_plan"]["rr_now"]), reverse=True)

    # Diversify: max 2 names from same sector cluster in Top N
    picked: list[dict[str, Any]] = []
    cluster_cnt: dict[str, int] = {}
    for item in actionable:
        c = item["cluster"]
        if cluster_cnt.get(c, 0) >= 2:
            continue
        picked.append(item)
        cluster_cnt[c] = cluster_cnt.get(c, 0) + 1
        if len(picked) >= top_n:
            break

    pullback_watch = [
        x for x in evaluated
        if x["action"] == "WAIT_PULLBACK"
        and len(x["triggered_playbooks"]) >= 1
        and not x["veto"]["blacklist_veto"]
    ]
    pullback_watch.sort(key=lambda x: (x["rank_score"], x["fusion_score"]), reverse=True)
    pullback_watch = pullback_watch[: max(3, top_n)]

    defensive_picks = [
        x for x in evaluated
        if any(p["id"] == "P6_DEFENSIVE_SHELTER" and p["triggered"] for p in x["playbooks"])
        and not x["veto"]["blacklist_veto"]
    ]
    defensive_picks.sort(
        key=lambda x: (
            (x.get("quant_signals") or {}).get("low_vol_defensive_rank", 0.5)
            if (x.get("quant_signals") or {}).get("low_vol_defensive_rank") is not None
            else 0.5,
            x["fusion_score"],
        ),
        reverse=True,
    )
    defensive_picks = defensive_picks[:3]

    # Top RRG sectors summary
    rrg_summary = [
        {"etf": etf, "name": meta_map.get(etf, {}).get("name", etf), **vals}
        for etf, vals in rrg_by_etf.items()
    ]
    rrg_summary.sort(key=lambda x: (x["quadrant"] == "LEADING", x["quadrant"] == "IMPROVING", x["rs_ratio"] + x["rs_momentum"]), reverse=True)

    watchlist_snapshot = [x for x in evaluated if x.get("is_watchlist")]
    watchlist_snapshot.sort(key=lambda x: (x["fusion_score"], x["symbol"]), reverse=True)

    # Pure Hard-Tech / Hardware Dedicated Board (Equities only, zero telecom carriers / bond ETFs)
    tech_pool = [
        x for x in evaluated
        if is_hard_tech_equity(market, x) and not x["veto"]["blacklist_veto"]
    ]
    tech_actionable = [
        x for x in tech_pool
        if x["action"] in {"BUY_NOW", "BUY_BREAKOUT"}
        and "P6_DEFENSIVE_SHELTER" not in x["triggered_playbooks"]
    ]
    tech_actionable.sort(
        key=lambda x: (x["rank_score"], x["fusion_score"], x["trade_plan"]["rr_now"]),
        reverse=True,
    )

    tech_top_picks: list[dict[str, Any]] = list(tech_actionable[:top_n])
    picked_tech_syms = {x["symbol"] for x in tech_top_picks}

    # In defensive/selective tapes when fewer than top_n hard-tech names hit immediate BUY_NOW,
    # surface top multi-playbook / high-conviction hard-tech setups (preserving honest action tags).
    if len(tech_top_picks) < top_n:
        tech_runners = [
            x for x in tech_pool
            if x["symbol"] not in picked_tech_syms
            and not x["veto"]["ice_veto"]
            and x["action"] != "AVOID_EXIT"
            and len(x["triggered_playbooks"]) >= 1
            and x["fusion_score"] >= 56.0
        ]
        tech_runners.sort(
            key=lambda x: (
                x["action"] == "WAIT_PULLBACK",
                x["rank_score"],
                x["fusion_score"],
            ),
            reverse=True,
        )
        for cand in tech_runners:
            tech_top_picks.append(cand)
            picked_tech_syms.add(cand["symbol"])
            if len(tech_top_picks) >= top_n:
                break

    tech_pullback_watch = [
        x for x in tech_pool
        if x["symbol"] not in picked_tech_syms
        and not x["veto"]["ice_veto"]
        and x["action"] in {"WAIT_PULLBACK", "BUY_NOW", "BUY_BREAKOUT", "NO_BUY"}
        and (len(x["triggered_playbooks"]) >= 1 or x["fusion_score"] >= 54.0)
    ]
    tech_pullback_watch.sort(
        key=lambda x: (
            x["action"] in {"BUY_NOW", "BUY_BREAKOUT"},
            x["action"] == "WAIT_PULLBACK",
            x["rank_score"],
            x["fusion_score"],
        ),
        reverse=True,
    )
    tech_pullback_watch = tech_pullback_watch[:10]

    # Dedicated ETF Board (Non-leveraged broad, sector, thematic, cross-border, commodity, dividend & bond ETFs)
    etf_pool = [
        x for x in evaluated
        if x.get("asset_class") == "etf"
        and not x.get("leveraged", False)
        and not x["veto"]["blacklist_veto"]
    ]
    etf_actionable = [
        x for x in etf_pool
        if x["action"] in {"BUY_NOW", "BUY_BREAKOUT"}
    ]
    etf_actionable.sort(
        key=lambda x: (x["rank_score"], x["fusion_score"], x["trade_plan"]["rr_now"]),
        reverse=True,
    )
    etf_top_picks: list[dict[str, Any]] = []
    etf_cluster_cnt: dict[str, int] = {}
    for cand in etf_actionable:
        c = cand["cluster"]
        if etf_cluster_cnt.get(c, 0) >= 2:
            continue
        etf_top_picks.append(cand)
        etf_cluster_cnt[c] = etf_cluster_cnt.get(c, 0) + 1
        if len(etf_top_picks) >= top_n:
            break
    picked_etf_syms = {x["symbol"] for x in etf_top_picks}
    if len(etf_top_picks) < top_n:
        etf_runners = [
            x for x in etf_pool
            if x["symbol"] not in picked_etf_syms
            and not x["veto"]["ice_veto"]
            and x["action"] != "AVOID_EXIT"
            and (len(x["triggered_playbooks"]) >= 1 or x["fusion_score"] >= 58.0)
        ]
        etf_runners.sort(
            key=lambda x: (
                x["action"] == "WAIT_PULLBACK",
                x["rank_score"],
                x["fusion_score"],
            ),
            reverse=True,
        )
        for cand in etf_runners:
            c = cand["cluster"]
            if etf_cluster_cnt.get(c, 0) >= 2:
                continue
            etf_top_picks.append(cand)
            picked_etf_syms.add(cand["symbol"])
            etf_cluster_cnt[c] = etf_cluster_cnt.get(c, 0) + 1
            if len(etf_top_picks) >= top_n:
                break

    etf_pullback_watch = [
        x for x in etf_pool
        if x["symbol"] not in picked_etf_syms
        and not x["veto"]["ice_veto"]
        and x["action"] in {"WAIT_PULLBACK", "BUY_NOW", "BUY_BREAKOUT", "NO_BUY"}
        and (len(x["triggered_playbooks"]) >= 1 or x["fusion_score"] >= 54.0)
    ]
    etf_pullback_watch.sort(
        key=lambda x: (
            x["action"] in {"BUY_NOW", "BUY_BREAKOUT"},
            x["action"] == "WAIT_PULLBACK",
            x["rank_score"],
            x["fusion_score"],
        ),
        reverse=True,
    )
    etf_pullback_watch = etf_pullback_watch[:10]

    # Bottom Strong-Volume Ignition Candidates (低位放量启动专项池)
    bottom_ignition_picks = [
        x for x in evaluated
        if x.get("bottom_vol_ignition")
        and not x.get("leveraged", False)
        and not x["veto"]["blacklist_veto"]
        and not x["veto"]["ice_veto"]
        and x["action"] != "AVOID_EXIT"
    ]
    bottom_ignition_picks.sort(
        key=lambda x: (x["action"] in {"BUY_NOW", "BUY_BREAKOUT"}, x["rank_score"], x["indicators"].get("vol_ratio20", 0)),
        reverse=True,
    )
    bottom_ignition_picks = bottom_ignition_picks[:8]

    out_payload: dict[str, Any] = {
        "market": market,
        "coverage": coverage,
        "regime": regime_info,
        "rrg_top": rrg_summary[:6],
        "actionable_total": len(actionable),
        "top_picks": picked,
        "pullback_watch": pullback_watch,
        "defensive_picks": defensive_picks,
        "watchlist_snapshot": watchlist_snapshot,
        "tech_pool_size": len(tech_pool),
        "tech_actionable_total": len(tech_actionable),
        "tech_top_picks": tech_top_picks,
        "tech_pullback_watch": tech_pullback_watch,
        "etf_pool_size": len(etf_pool),
        "etf_actionable_total": len(etf_actionable),
        "etf_top_picks": etf_top_picks,
        "etf_pullback_watch": etf_pullback_watch,
        "bottom_ignition_picks": bottom_ignition_picks,
    }
    if return_context:
        out_payload["_context"] = {
            "evaluated": evaluated,
            "frames": frames,
            "meta_map": meta_map,
            "rrg_by_etf": rrg_by_etf,
            "cn_crowding_map": cn_crowding_map,
        }
    return out_payload


def render_scan_markdown(results: list[dict[str, Any]]) -> str:
    tz8 = timezone(timedelta(hours=8))
    now_str = datetime.now(tz8).strftime("%Y-%m-%d %H:%M UTC+8")
    lines = [
        f"# 多打法融合推票看板（{now_str}）",
        "",
        "> 定位：纯研究决策参考（只研不交易）。融合 6 大机构+实战打法（VCP 蓄势、残差动量回踩 AVWAP、财报惊喜 PEAD、SMC 扫损回收、RRG 板块轮动放量、逆风债金防守）+ 量价否决/放飞线硬否决门。无合格机会时宁缺毋滥。",
        "",
    ]

    for res in results:
        mkt = res["market"]
        cur = "$" if mkt == "US" else "¥"
        cov = res["coverage"]
        reg = res["regime"]
        det = reg["details"]
        mkt_cn = "美股 (US)" if mkt == "US" else "A 股 (CN)"

        lines.extend(
            [
                f"## {mkt_cn} · 扫描结果",
                f"> **大盘天气**：`{reg['regime']}`（评分 `{reg['score']}/100`）— {reg['summary']}",
                f"> **实测覆盖**：共扫 `{cov['loaded_symbols']}/{cov['total_universe']}` 只（实时更新 `{cov['live_updated']}` / 失败 `{cov['live_failed']}`）| 最新数据日 `{cov['latest_date']}` | 站上 BBI `{det.get('breadth_above_bbi_pct', '-')}%` / 站上 MA50 `{det.get('breadth_above_ma50_pct', '-')}%`"
                + (f" | VIX `{det['vix']}`" if det.get("vix") is not None else ""),
                "",
            ]
        )

        # RRG Sector Heatmap
        leading = [f"{r['etf']}({r['name']})" for r in res["rrg_top"] if r["quadrant"] == "LEADING"]
        improving = [f"{r['etf']}({r['name']})" for r in res["rrg_top"] if r["quadrant"] == "IMPROVING"]
        lines.append(
            f"**RRG 资金主线**：领涨主升 `{', '.join(leading[:4]) or '暂无'}` ｜ 底部改善切入 `{', '.join(improving[:4]) or '暂无'}`"
        )
        lines.append("")

        # 1. Actionable Top Picks
        lines.append(f"### 一、优先可操作推票（共达标 `{res['actionable_total']}` 只，精选前 `{len(res['top_picks'])}` 只）")
        if not res["top_picks"]:
            lines.append("- **当前暂无满足盈亏比与风控红线的直接击球票**，建议严格遵守“宁可错过不追高/不硬做”，看下方回踩埋伏池或防守避险资产。")
        else:
            lines.append("| 标的 | 动作结论 | 综合分 | 现价 | 理想买入区 | 突破触发 | 硬止损(失效) | T1 减仓 | T2 目标 | 现价/回踩 R:R | 触发打法 |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for x in res["top_picks"]:
                tp = x["trade_plan"]
                pbs = " + ".join(x["triggered_labels"])
                lines.append(
                    f"| **{x['symbol']}** {x['name'][:8]} | `{x['action']}` | **{x['fusion_score']}** | "
                    f"{cur}{tp['price']} | {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']} | "
                    f"{cur}{tp['breakout_trigger']} | {cur}{tp['stop_loss']} (-{tp['stop_pct_from_now']}%) | "
                    f"{cur}{tp['target_1']} | {cur}{tp['target_2']} | {tp['rr_now']}:1 / {tp['rr_ideal']}:1 | {pbs} |"
                )
            lines.append("")
            for idx, x in enumerate(res["top_picks"], 1):
                tp = x["trade_plan"]
                ind = x["indicators"]
                reasons: list[str] = []
                for p in x["playbooks"]:
                    if p["triggered"]:
                        reasons.extend(p["reasons"][:2])
                fund_str = "、".join(x["fundamentals"]["notes"][:2]) if x["fundamentals"]["notes"] else "财报中性"
                lines.append(
                    f"{idx}. **{x['symbol']} ({x['name']})** — **{x['action_label']}**："
                    f"{'；'.join(reasons[:3])}。基本面：{fund_str}。"
                    f"量化读数：残差IR `{ind['resid_ir60']}` / 平滑R2 `{ind['clenow_r2']}` / CMF `{ind['cmf20']:+.2f}` / 量比 `{ind['vol_ratio20']}x` / 结构 `{x['smc']['structure']}`。"
                    f"\n   - *最弱一环*：{x['weakest_link']}"
                )
        lines.append("")

        # 2. Pullback Watchlist (Strong stocks that are currently extended -> set limit alerts)
        lines.append("### 二、强票回踩埋伏池（逻辑强但现价偏贵，挂提醒等回踩买）")
        if not res["pullback_watch"]:
            lines.append("- 暂无。")
        else:
            lines.append("| 标的 | 综合分 | 现价 | 理想回踩买入区 | 追高红线 | 硬止损 | T2 目标 | 回踩 R:R | 命中打法 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for x in res["pullback_watch"]:
                tp = x["trade_plan"]
                pbs = " + ".join(x["triggered_labels"])
                lines.append(
                    f"| **{x['symbol']}** {x['name'][:8]} | {x['fusion_score']} | {cur}{tp['price']} | "
                    f"{cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']} | {cur}{tp['chase_limit']} | "
                    f"{cur}{tp['stop_loss']} | {cur}{tp['target_2']} | {tp['rr_ideal']}:1 | {pbs} |"
                )
        lines.append("")

        # 3. Defensive / Shelter Options
        if res["defensive_picks"]:
            lines.append("### 三、防守/底仓避险参考（大盘波动时用于压回撤）")
            for x in res["defensive_picks"]:
                tp = x["trade_plan"]
                lines.append(
                    f"- **{x['symbol']} ({x['name']})**：现价 `{cur}{tp['price']}` | "
                    f"参考低吸 `{cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']}` | 止损 `{cur}{tp['stop_loss']}` | "
                    f"Beta `{x['indicators']['beta60']}` / 平滑R2 `{x['indicators']['clenow_r2']}`"
                )
            lines.append("")

        # 4. Persistent Custom Watchlist Snapshot
        wl_items = res.get("watchlist_snapshot") or []
        if wl_items:
            lines.append(f"### 四、自选池专项体检（共 `{len(wl_items)}` 只，固定全量汇报）")
            lines.append("| 标的 | 动作结论 | 综合分 | 现价 | 理想回踩区 | 硬止损(失效) | T1 目标 | 板块RRG | 命中打法 / 最弱一环 |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---|---|")
            for x in wl_items:
                tp = x["trade_plan"]
                pbs = " + ".join(x["triggered_labels"]) if x["triggered_labels"] else "无进攻打法"
                note = f"{pbs}｜*{x['weakest_link']}*"
                lines.append(
                    f"| **{x['symbol']}** {x['name'][:10]} | `{x['action']}` | **{x['fusion_score']}** | "
                    f"{cur}{tp['price']} | {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']} | "
                    f"{cur}{tp['stop_loss']} (-{tp['stop_pct_from_now']}%) | {cur}{tp['target_1']} | "
                    f"`{x['rrg']['quadrant']}` | {note} |"
                )
            lines.append("")

    lines.append("*注：筹码峰（POC/VAH/VAL）基于近 90 日 OHLCV 量价分布近似估算，非付费 Level-2 逐笔筹码；所有点位均为量化结构测算，不构成实盘自动下单指令。*")
    return "\n".join(lines)


def append_journal(results: list[dict[str, Any]]) -> None:
    tz8 = timezone(timedelta(hours=8))
    now_iso = datetime.now(tz8).isoformat(timespec="seconds")
    JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL_PATH.open("a", encoding="utf-8") as f:
        for res in results:
            for item in res["top_picks"]:
                tp = item["trade_plan"]
                rec = {
                    "logged_at_utc8": now_iso,
                    "market": item["market"],
                    "symbol": item["symbol"],
                    "name": item["name"],
                    "as_of_date": item["as_of_date"],
                    "regime": res["regime"]["regime"],
                    "action": item["action"],
                    "fusion_score": item["fusion_score"],
                    "playbooks": item["triggered_playbooks"],
                    "price": tp["price"],
                    "ideal_buy_low": tp["ideal_buy_low"],
                    "ideal_buy_high": tp["ideal_buy_high"],
                    "stop_loss": tp["stop_loss"],
                    "target_1": tp["target_1"],
                    "target_2": tp["target_2"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="多打法融合推票引擎 (US + CN)")
    parser.add_argument("--market", choices=["US", "CN", "ALL"], default="ALL")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--live", action="store_true", default=False, help="增量拉取最新实时行情")
    parser.add_argument("--offline", action="store_true", default=False, help="仅使用本地缓存快速扫描")
    parser.add_argument("--watchlist", type=str, default="", help="额外加入扫描的逗号分隔代码，如 PLTR,APP,600519")
    parser.add_argument("--no-save", action="store_true", default=False)
    args = parser.parse_args()

    live = True if args.live or not args.offline else False
    extra = [x.strip() for x in args.watchlist.split(",") if x.strip()] if args.watchlist else None
    markets = ["US", "CN"] if args.market == "ALL" else [args.market]

    fund_store = FundamentalsStore()
    cal = load_calibration_weights()
    results = [
        scan_single_market(mkt, top_n=args.top, live=live, watchlist=extra, fund_store=fund_store, calibration=cal)
        for mkt in markets
    ]
    md = render_scan_markdown(results)
    print(md)

    if not args.no_save:
        tz8 = timezone(timedelta(hours=8))
        d_str = datetime.now(tz8).strftime("%Y-%m-%d")
        out_p = ROOT_DIR / "reports" / f"picks_{d_str}.md"
        out_p.write_text(md, encoding="utf-8")
        append_journal(results)
        print(f"\n[已保存推票报告] {out_p}")
        print(f"[已记录跟踪日志] {JOURNAL_PATH}")


if __name__ == "__main__":
    main()
