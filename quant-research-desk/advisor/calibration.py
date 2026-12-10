"""Empirical Historical Calibration for the 5 Offensive Playbooks + Consensus.

Strictly causal bar-N signal -> bar-(N+1) open entry -> 10d/20d net return
after realistic transaction costs (US 20 bps, CN 25 bps round-trip), enforcing:
- Point-in-time (PIT) SEC/YF/Sina fundamentals via FundamentalsStore(as_of_date=bar_date)
- Unified P3_PEAD_QUALITY trigger definition shared with live advisor/playbooks.py
- CN limit-up entry rejection, limit-down delayed exit, and suspension filtering
- Synchronized benchmark return [entry_open -> exit_close] with explicit missing-benchmark coverage
- Explicit rule version, PF definition, and independent Verifier audit status metadata
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advisor.advanced_signals import build_symbol_feature_frame, compute_event_avwaps
from advisor.data_loader import (
    CN_CLUSTER_TO_ETF,
    FundamentalsStore,
    US_CLUSTER_TO_ETF,
    load_market_universe,
)
from advisor.playbooks import (
    P3_RULE_VERSION,
    PF_DEFINITION_CN,
    PLAYBOOK_RULES_VERSION,
    evaluate_p1_vcp_breakout_signal,
    evaluate_p2_residual_pullback_signal,
    evaluate_p3_pead_quality_signal,
    evaluate_p4_liquidity_sweep_signal,
    evaluate_p5_rrg_ignition_signal,
    score_fundamentals,
)
from desk.backtester import _is_limit_locked

ROOT_DIR = Path(__file__).resolve().parents[1]
STATS_PATH = ROOT_DIR / "advisor" / "playbook_stats.json"


def _compute_rrg_series(sector_close: pd.Series, bench_close: pd.Series) -> pd.Series:
    """Vectorized causal RRG quadrant series ('LEADING', 'IMPROVING', 'WEAKENING', 'LAGGING')."""
    df = pd.DataFrame({"sec": sector_close.astype(float), "ben": bench_close.astype(float)}).dropna()
    if len(df) < 70:
        return pd.Series("NEUTRAL", index=sector_close.index)
    rs = 100.0 * df["sec"] / df["ben"].replace(0.0, np.nan)
    rs_ema10 = rs.ewm(span=10, adjust=False).mean()
    rs_mean = rs_ema10.rolling(50, min_periods=30).mean()
    rs_std = rs_ema10.rolling(50, min_periods=30).std().replace(0.0, np.nan)
    rs_ratio = 100.0 + ((rs_ema10 - rs_mean) / rs_std) * 2.5

    roc = rs_ratio - rs_ratio.shift(10)
    roc_mean = roc.rolling(30, min_periods=15).mean()
    roc_std = roc.rolling(30, min_periods=15).std().replace(0.0, np.nan)
    rs_mom = 100.0 + ((roc - roc_mean) / roc_std) * 2.5

    quad = np.where(
        (rs_ratio >= 100.0) & (rs_mom >= 100.0),
        "LEADING",
        np.where(
            (rs_ratio < 100.0) & (rs_mom >= 100.0),
            "IMPROVING",
            np.where((rs_ratio >= 100.0) & (rs_mom < 100.0), "WEAKENING", "LAGGING"),
        ),
    )
    return pd.Series(quad, index=df.index).reindex(sector_close.index).fillna("NEUTRAL")


def _compute_causal_avwap_from_date(feat_df: pd.DataFrame, bar_idx: int, anchor_date: str | None) -> float | None:
    """Compute strictly causal AVWAP from anchor_date up to bar_idx inclusive."""
    if not anchor_date or "date_str" not in feat_df.columns:
        return None
    sub = feat_df.iloc[: bar_idx + 1]
    ev_slice = sub[sub["date_str"].astype(str).str[:10] >= str(anchor_date)[:10]]
    if ev_slice.empty or len(ev_slice) > 120:
        return None
    tp = (
        ev_slice["high"].astype(float)
        + ev_slice["low"].astype(float)
        + ev_slice["close"].astype(float)
    ) / 3.0
    vol = ev_slice["volume"].astype(float).clip(lower=0.0)
    v_sum = float(vol.sum())
    if v_sum <= 0.0:
        return None
    val = float((tp * vol).sum() / v_sum)
    return val if np.isfinite(val) and val > 0 else None


def compute_unified_p3_signal_series(
    market: str,
    symbol: str,
    asset_class: str,
    feat_df: pd.DataFrame,
    fund_store: FundamentalsStore,
    *,
    candidate_mask: np.ndarray | None = None,
) -> pd.Series:
    """Compute strictly causal day-by-day P3_PEAD_QUALITY trigger series using the exact live rule."""
    n = len(feat_df)
    out = np.zeros(n, dtype=bool)
    if asset_class == "etf" or n == 0:
        return pd.Series(out, index=feat_df.index)

    if "date_str" in feat_df.columns:
        dates = feat_df["date_str"].astype(str).str[:10].to_numpy()
    elif "timestamp" in feat_df.columns:
        dates = pd.to_datetime(feat_df["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()
    else:
        return pd.Series(out, index=feat_df.index)
    closes = pd.to_numeric(feat_df["close"], errors="coerce").to_numpy(dtype=float)
    ema50s = pd.to_numeric(feat_df["ema50"], errors="coerce").to_numpy(dtype=float)
    ma200s = pd.to_numeric(feat_df["ma200"], errors="coerce").to_numpy(dtype=float) if "ma200" in feat_df.columns else np.full(n, np.nan)
    ema120s = pd.to_numeric(feat_df["ema120"], errors="coerce").to_numpy(dtype=float) if "ema120" in feat_df.columns else np.full(n, np.nan)
    ice_arr = feat_df["ice_veto_any"].fillna(True).to_numpy(dtype=bool) if "ice_veto_any" in feat_df.columns else np.zeros(n, dtype=bool)
    ud50s = pd.to_numeric(feat_df["ud_vol_ratio50"], errors="coerce").to_numpy(dtype=float)
    difs = pd.to_numeric(feat_df["macd_dif"], errors="coerce").to_numpy(dtype=float)
    deas = pd.to_numeric(feat_df["macd_dea"], errors="coerce").to_numpy(dtype=float)

    if candidate_mask is None:
        long_ma = np.where(np.isfinite(ma200s), ma200s, ema120s)
        trend_arr = (
            np.isfinite(closes)
            & np.isfinite(ema50s)
            & (closes > ema50s)
            & (~np.isfinite(long_ma) | (closes > long_ma * 0.97))
        )
        cand = (~ice_arr) & trend_arr & np.isfinite(ud50s) & (ud50s >= 1.10) & np.isfinite(difs) & np.isfinite(deas) & (difs >= deas)
    else:
        cand = np.asarray(candidate_mask, dtype=bool)

    for i in np.where(cand)[0]:
        bar_date = str(dates[i])
        snap = fund_store.get_snapshot(market, symbol, as_of_date=bar_date)
        if not snap.get("available"):
            continue
        fund_eval = score_fundamentals(market, asset_class, snap, bar_date)
        if not fund_eval.get("recent_pead") or float(fund_eval.get("score") or 0.0) < 66.0:
            continue
        ev_anchor = snap.get("last_earnings_date") if market == "US" else snap.get("last_report_date")
        av_ev = _compute_causal_avwap_from_date(feat_df, int(i), ev_anchor)
        trig, _, _ = evaluate_p3_pead_quality_signal(
            asset_class=asset_class,
            fund_eval=fund_eval,
            close=float(closes[i]),
            ema50=float(ema50s[i]),
            ma200=float(ma200s[i]),
            ema120=float(ema120s[i]),
            ice_veto=bool(ice_arr[i]),
            ud_vol50=float(ud50s[i]),
            dif=float(difs[i]),
            dea=float(deas[i]),
            avwap_event=av_ev,
        )
        out[i] = bool(trig)

    return pd.Series(out, index=feat_df.index)


def _dedup_signal_indices(sig_mask: np.ndarray, cooldown: int = 15) -> list[int]:
    """Keep non-overlapping trade triggers separated by at least `cooldown` bars per stock."""
    idxs = np.where(sig_mask)[0]
    kept: list[int] = []
    last_i = -9999
    for i in idxs:
        if i - last_i >= cooldown:
            kept.append(int(i))
            last_i = int(i)
    return kept


def _row_is_suspended(row: pd.Series) -> bool:
    if bool(row.get("is_suspended", False)):
        return True
    try:
        vol = float(row.get("volume", 1.0))
        return not np.isfinite(vol) or vol <= 0.0
    except (TypeError, ValueError):
        return True


def evaluate_calibration_trade_window(
    df: pd.DataFrame,
    signal_idx: int,
    *,
    bench_open_map: dict[str, float],
    bench_close_map: dict[str, float],
    cost_rt: float,
    enforce_cn_limits: bool,
    horizon_short: int = 10,
    horizon_long: int = 20,
    symbol: str = "",
    asset_class: str = "equity",
) -> dict[str, Any]:
    """Evaluate one bar-N signal -> bar-(N+1) open fill -> horizon close exit with anti-lookahead limit/benchmark rigor."""
    n = len(df)
    entry_i = signal_idx + 1
    target10_i = entry_i + horizon_short
    target20_i = entry_i + horizon_long
    if target20_i >= n:
        return {"status": "OUT_OF_RANGE"}

    mkt_code = "CN" if enforce_cn_limits else "US"
    entry_row = df.iloc[entry_i]
    prev_entry_close = float(df.iloc[entry_i - 1]["close"]) if entry_i > 0 else None
    if _row_is_suspended(entry_row):
        return {"status": "SKIPPED_ENTRY_SUSPENDED"}
    if enforce_cn_limits and _is_limit_locked(
        entry_row,
        prev_entry_close,
        "UP",
        symbol=symbol,
        asset_class=asset_class,
        market=mkt_code,
        use_open_only=True,
    ):
        return {"status": "SKIPPED_ENTRY_LIMIT_UP"}

    entry_px = float(entry_row["open"])
    if not np.isfinite(entry_px) or entry_px <= 0.0:
        return {"status": "SKIPPED_ENTRY_INVALID_PX"}

    def _find_fillable_exit(target_i: int) -> tuple[int | None, bool]:
        cur_i = target_i
        delayed = False
        while cur_i < n:
            r = df.iloc[cur_i]
            prev_c = float(df.iloc[cur_i - 1]["close"]) if cur_i > 0 else None
            blocked = _row_is_suspended(r) or (
                enforce_cn_limits
                and _is_limit_locked(
                    r,
                    prev_c,
                    "DOWN",
                    symbol=symbol,
                    asset_class=asset_class,
                    market=mkt_code,
                    use_open_only=False,
                )
            )
            if not blocked:
                return cur_i, delayed
            delayed = True
            cur_i += 1
        return None, delayed

    exit10_i, delayed10 = _find_fillable_exit(target10_i)
    exit20_i, delayed20 = _find_fillable_exit(target20_i)
    if exit10_i is None or exit20_i is None:
        # Preserve censored mark-to-market tail return so locked limit-down losses are never hidden
        last_close_px = float(df.iloc[-1]["close"])
        mtm_r20 = ((last_close_px / entry_px - 1.0) - cost_rt) if (np.isfinite(last_close_px) and last_close_px > 0) else None
        return {
            "status": "SKIPPED_EXIT_LIMIT_DOWN_LOCKED",
            "censored": True,
            "signal_date": str(df.iloc[signal_idx]["date_str"])[:10],
            "entry_date": str(df.iloc[entry_i]["date_str"])[:10],
            "mtm_r20": float(mtm_r20) if mtm_r20 is not None else None,
            "realizable_r20": None,
        }

    exit10_px = float(df.iloc[exit10_i]["close"])
    exit20_px = float(df.iloc[exit20_i]["close"])
    if not (np.isfinite(exit10_px) and exit10_px > 0 and np.isfinite(exit20_px) and exit20_px > 0):
        return {"status": "SKIPPED_EXIT_INVALID_PX"}

    r10 = (exit10_px / entry_px - 1.0) - cost_rt
    r20 = (exit20_px / entry_px - 1.0) - cost_rt

    entry_date = str(df.iloc[entry_i]["date_str"])[:10]
    exit20_date = str(df.iloc[exit20_i]["date_str"])[:10]
    b_open = bench_open_map.get(entry_date)
    b_close = bench_close_map.get(exit20_date)
    bench_valid = bool(
        b_open is not None
        and b_close is not None
        and np.isfinite(b_open)
        and np.isfinite(b_close)
        and b_open > 0.0
        and b_close > 0.0
    )
    b20 = (float(b_close) / float(b_open) - 1.0) if bench_valid else None
    alpha20 = (float(r20) - float(b20)) if b20 is not None else None

    return {
        "status": "FILLED",
        "censored": False,
        "signal_date": str(df.iloc[signal_idx]["date_str"])[:10],
        "entry_date": entry_date,
        "exit10_date": str(df.iloc[exit10_i]["date_str"])[:10],
        "exit20_date": exit20_date,
        "exit10_delayed": delayed10,
        "exit20_delayed": delayed20,
        "r10": float(r10),
        "r20": float(r20),
        "mtm_r20": float(r20),
        "realizable_r20": float(r20),
        "bench_ret20": float(b20) if b20 is not None else None,
        "alpha20": float(alpha20) if alpha20 is not None else None,
        "bench_valid": bench_valid,
    }


def _derive_weight_multiplier(
    pf20: float | None,
    mean20: float,
    alpha20: float | None,
    *,
    verified: bool = True,
) -> float:
    """Honest calibration weight multiplier: positive boost requires verified status + finite PF + positive alpha."""
    if pf20 is None or not np.isfinite(pf20):
        return 1.0 if mean20 >= 0.0 else 0.72
    has_pos_alpha = alpha20 is not None and np.isfinite(alpha20) and alpha20 > 0.0
    if verified and pf20 >= 1.35 and mean20 > 0.008 and has_pos_alpha:
        return 1.18
    if verified and pf20 >= 1.15 and mean20 > 0.003 and has_pos_alpha:
        return 1.08
    if pf20 >= 1.15 and mean20 > 0.003:
        return 1.0
    if pf20 >= 1.0 and mean20 >= 0.0:
        return 0.96
    return 0.72


def calibrate_market_from_frames(
    market: str,
    frames: dict[str, pd.DataFrame],
    meta_map: dict[str, dict[str, Any]],
    *,
    fund_store: FundamentalsStore | None = None,
    start_date: str = "2018-01-01",
) -> dict[str, Any]:
    """Run strictly causal historical event study over provided frames (reused by live calibration & unit tests)."""
    mkt = market.upper()
    bench_sym = "SPY" if mkt == "US" else "510300.SH"
    bench_df = frames.get(bench_sym)
    if bench_df is None or bench_df.empty:
        return {}

    fund_store = fund_store or FundamentalsStore()

    bench_idx = bench_df.copy()
    bench_idx["date_str"] = bench_idx["date_str"].astype(str).str[:10]
    bench_idx = bench_idx.drop_duplicates("date_str", keep="last").set_index("date_str")
    bench_s = pd.to_numeric(bench_idx["close"], errors="coerce")
    bench_open_map = {
        str(k): float(v)
        for k, v in pd.to_numeric(bench_idx["open"], errors="coerce").dropna().items()
        if float(v) > 0
    }
    bench_close_map = {
        str(k): float(v)
        for k, v in bench_s.dropna().items()
        if float(v) > 0
    }
    bench_ma50 = bench_s.rolling(50).mean()
    bench_risk_on = (bench_s > bench_ma50).to_dict()

    etf_map = US_CLUSTER_TO_ETF if mkt == "US" else CN_CLUSTER_TO_ETF
    rrg_by_etf: dict[str, pd.Series] = {}
    for etf_sym in set(etf_map.values()):
        if etf_sym in frames and etf_sym != bench_sym and not frames[etf_sym].empty:
            s_close = frames[etf_sym].set_index("date_str")["close"]
            rrg_by_etf[etf_sym] = _compute_rrg_series(s_close, bench_s)

    cost_rt = 0.0020 if mkt == "US" else 0.0025
    enforce_cn_limits = mkt == "CN"
    pb_ids = (
        "P1_VCP_BREAKOUT",
        "P2_RESIDUAL_PULLBACK",
        "P3_PEAD_QUALITY",
        "P4_LIQUIDITY_SWEEP",
        "P5_RRG_IGNITION",
        "CONSENSUS_2PLUS",
    )
    buckets: dict[str, list[dict[str, Any]]] = {pid: [] for pid in pb_ids}
    censored_mtm_buckets: dict[str, list[float]] = {pid: [] for pid in pb_ids}
    exec_audit: dict[str, dict[str, int]] = {
        pid: {
            "skipped_entry_unfillable": 0,
            "skipped_exit_locked": 0,
            "delayed_exit_count": 0,
        }
        for pid in pb_ids
    }

    for sym, df in frames.items():
        if sym == bench_sym or len(df) < 180:
            continue
        m = meta_map.get(sym, {})
        cluster = m.get("cluster", "")
        asset_class = m.get("asset_class", "equity")
        if asset_class == "etf" and sym in {"TLT", "IEF", "SHY", "511010.SH", "511260.SH"}:
            continue

        work_df = df.reset_index(drop=True).copy()
        work_df["date_str"] = work_df["date_str"].astype(str).str[:10]
        b_aligned = work_df["date_str"].map(bench_s)
        feat = build_symbol_feature_frame(work_df, bench_close=b_aligned)
        feat["date_str"] = work_df["date_str"].to_numpy()
        dates = work_df["date_str"]
        valid_date = dates >= start_date

        etf_proxy = etf_map.get(cluster)
        if etf_proxy and etf_proxy in rrg_by_etf:
            rrg_q = dates.map(rrg_by_etf[etf_proxy]).fillna("NEUTRAL")
        else:
            rrg_q = pd.Series("NEUTRAL", index=work_df.index)

        close = feat["close"]
        open_ = feat["open"]
        low = feat["low"]
        bbi = feat["bbi"]
        ema50 = feat["ema50"]
        ma200 = feat["ma200"].fillna(feat["ema120"])
        ice_veto = feat["ice_veto_any"].fillna(True)
        z35 = feat["zscore35"].fillna(0.0)
        not_overheat = z35 < 2.0

        min_px = 5.0 if mkt == "US" else (0.5 if asset_class == "etf" else 2.0)
        min_amt = 5_000_000.0 if mkt == "US" else 30_000_000.0
        liquid_ok = (feat["raw_close"] >= min_px) & (feat["amount_ma20"] >= min_amt) & (~ice_veto) & not_overheat & valid_date
        trend_ok = (close > ema50) & (close > ma200 * 0.97)

        # Unified per-bar triggers calling the exact live playbook rules (P1, P2, P3, P4, P5)
        n_bars = len(feat)
        p1_arr = np.zeros(n_bars, dtype=bool)
        p2_arr = np.zeros(n_bars, dtype=bool)
        p4_arr = np.zeros(n_bars, dtype=bool)
        p5_arr = np.zeros(n_bars, dtype=bool)

        liq_mask = liquid_ok.to_numpy(dtype=bool)
        prior_lo20 = low.shift(1).rolling(20, min_periods=15).min()
        bar_rng = (feat["high"] - low).replace(0.0, np.nan)
        close_pos = (close - low) / bar_rng
        sweep_arr = (
            (low < prior_lo20 * 1.002)
            & (close > prior_lo20 * 1.001)
            & (close_pos >= 0.55)
            & (feat["vol_ratio20"] >= 0.95)
        ).fillna(False).to_numpy(dtype=bool)

        for i in np.where(liq_mask)[0]:
            r_i = feat.iloc[i]
            prev_i = feat.iloc[i - 1] if i > 0 else r_i
            c_i = float(r_i["close"])
            o_i = float(r_i["open"])
            lo_i = float(r_i["low"])
            prev_lo_i = float(prev_i["low"])
            bbi_i = float(r_i["bbi"]) if pd.notna(r_i.get("bbi")) else np.nan
            ema20_i = float(r_i["ema20"]) if pd.notna(r_i.get("ema20")) else np.nan
            ema50_i = float(r_i["ema50"]) if pd.notna(r_i.get("ema50")) else np.nan
            ema120_i = float(r_i["ema120"]) if pd.notna(r_i.get("ema120")) else np.nan
            ma200_i = float(r_i["ma200"]) if pd.notna(r_i.get("ma200")) else ema120_i
            rrg_i = str(rrg_q.iloc[i])

            p1_t, _, _ = evaluate_p1_vcp_breakout_signal(
                asset_class=asset_class,
                close=c_i,
                ema50=ema50_i,
                ma200=ma200_i,
                ema120=ema120_i,
                bb_pct=float(r_i.get("bb_pct_120", 0.5)) if pd.notna(r_i.get("bb_pct_120")) else 0.5,
                squeeze_recent=float(r_i.get("squeeze_recent", 0.0)) if pd.notna(r_i.get("squeeze_recent")) else 0.0,
                atr_ratio=float(r_i.get("atr_ratio", 1.0)) if pd.notna(r_i.get("atr_ratio")) else 1.0,
                tight_close_5d=float(r_i.get("tight_close_5d", 0.05)) if pd.notna(r_i.get("tight_close_5d")) else 0.05,
                dist_p20=float(r_i.get("dist_pivot20", -0.1)) if pd.notna(r_i.get("dist_pivot20")) else -0.1,
                rising_lows=bool(r_i.get("rising_lows", False)) if pd.notna(r_i.get("rising_lows")) else False,
                vol_dryup=float(r_i.get("vol_dryup_prev5", 1.0)) if pd.notna(r_i.get("vol_dryup_prev5")) else 1.0,
                pocket=bool(r_i.get("pocket_pivot", False)) if pd.notna(r_i.get("pocket_pivot")) else False,
                vol_ratio20=float(r_i.get("vol_ratio20", 1.0)) if pd.notna(r_i.get("vol_ratio20")) else 1.0,
                ud_vol50=float(r_i.get("ud_vol_ratio50", 1.0)) if pd.notna(r_i.get("ud_vol_ratio50")) else 1.0,
                rs_new_high=bool(r_i.get("rs_new_high_60", False)) if pd.notna(r_i.get("rs_new_high_60")) else False,
                ret60=float(r_i.get("ret_60d", 0.0)) if pd.notna(r_i.get("ret_60d")) else 0.0,
                ann_vol20=float(r_i.get("ann_vol20", 0.25)) if pd.notna(r_i.get("ann_vol20")) else 0.25,
                rs_excess=float(r_i.get("rs_excess60", 0.0)) if pd.notna(r_i.get("rs_excess60")) else 0.0,
                z35=float(r_i.get("zscore35", 0.0)) if pd.notna(r_i.get("zscore35")) else 0.0,
                ice_veto=False,
                rrg_quad=rrg_i,
            )
            p1_arr[i] = p1_t

            anchors_i: list[tuple[str, float]] = []
            if np.isfinite(bbi_i):
                anchors_i.append(("BBI", bbi_i))
            if np.isfinite(ema20_i):
                anchors_i.append(("EMA20", ema20_i))
            p2_t, _, _ = evaluate_p2_residual_pullback_signal(
                close=c_i,
                ema50=ema50_i,
                ma200=ma200_i,
                ema120=ema120_i,
                resid_ir=float(r_i.get("resid_ir60", 0.0)) if pd.notna(r_i.get("resid_ir60")) else 0.0,
                rs_excess=float(r_i.get("rs_excess60", 0.0)) if pd.notna(r_i.get("rs_excess60")) else 0.0,
                clenow_slope=float(r_i.get("clenow_slope", 0.0)) if pd.notna(r_i.get("clenow_slope")) else 0.0,
                clenow_r2=float(r_i.get("clenow_r2", 0.0)) if pd.notna(r_i.get("clenow_r2")) else 0.0,
                anchors=anchors_i,
                ret1=float(r_i.get("ret_1d", 0.0)) if pd.notna(r_i.get("ret_1d")) else 0.0,
                clv=float(r_i.get("clv", 0.0)) if pd.notna(r_i.get("clv")) else 0.0,
                vol_ratio20=float(r_i.get("vol_ratio20", 1.0)) if pd.notna(r_i.get("vol_ratio20")) else 1.0,
                healthy_pb=bool(r_i.get("healthy_pullback", False)) if pd.notna(r_i.get("healthy_pullback")) else False,
                rsi2=float(r_i.get("rsi2", 50.0)) if pd.notna(r_i.get("rsi2")) else 50.0,
                ret5=float(r_i.get("ret_5d", 0.0)) if pd.notna(r_i.get("ret_5d")) else 0.0,
                cmf20=float(r_i.get("cmf20", 0.0)) if pd.notna(r_i.get("cmf20")) else 0.0,
                down_res=float(r_i.get("down_mkt_resilience", 0.0)) if pd.notna(r_i.get("down_mkt_resilience")) else 0.0,
                ice_veto=False,
            )
            p2_arr[i] = p2_t

            p4_t, _, _ = evaluate_p4_liquidity_sweep_signal(
                close=c_i,
                open_=o_i,
                low=lo_i,
                prev_low=prev_lo_i,
                bbi=bbi_i,
                ma200=ma200_i,
                ema120=ema120_i,
                hist=float(r_i.get("macd_hist", 0.0)) if pd.notna(r_i.get("macd_hist")) else 0.0,
                prev_hist=float(prev_i.get("macd_hist", 0.0)) if pd.notna(prev_i.get("macd_hist")) else 0.0,
                rsi2=float(r_i.get("rsi2", 50.0)) if pd.notna(r_i.get("rsi2")) else 50.0,
                prev_rsi2=float(prev_i.get("rsi2", 50.0)) if pd.notna(prev_i.get("rsi2")) else 50.0,
                vol_ratio20=float(r_i.get("vol_ratio20", 1.0)) if pd.notna(r_i.get("vol_ratio20")) else 1.0,
                cmf20=float(r_i.get("cmf20", 0.0)) if pd.notna(r_i.get("cmf20")) else 0.0,
                liquidity_sweep_bull=bool(sweep_arr[i]),
                ice_veto=False,
            )
            p4_arr[i] = p4_t

            p5_t, _, _ = evaluate_p5_rrg_ignition_signal(
                market=mkt,
                symbol=sym,
                close=c_i,
                open_=o_i,
                bbi=bbi_i,
                bbi_slope=float(r_i.get("bbi_slope", 0.0)) if pd.notna(r_i.get("bbi_slope")) else 0.0,
                dif=float(r_i.get("macd_dif", 0.0)) if pd.notna(r_i.get("macd_dif")) else 0.0,
                dea=float(r_i.get("macd_dea", 0.0)) if pd.notna(r_i.get("macd_dea")) else 0.0,
                hist=float(r_i.get("macd_hist", 0.0)) if pd.notna(r_i.get("macd_hist")) else 0.0,
                prev_hist=float(prev_i.get("macd_hist", 0.0)) if pd.notna(prev_i.get("macd_hist")) else 0.0,
                vr=float(r_i.get("vr", 100.0)) if pd.notna(r_i.get("vr")) else 100.0,
                pos60=float(r_i.get("pos60", 0.5)) if pd.notna(r_i.get("pos60")) else 0.5,
                ret5=float(r_i.get("ret_5d", 0.0)) if pd.notna(r_i.get("ret_5d")) else 0.0,
                ret20=float(r_i.get("ret_20d", 0.0)) if pd.notna(r_i.get("ret_20d")) else 0.0,
                z35=float(r_i.get("zscore35", 0.0)) if pd.notna(r_i.get("zscore35")) else 0.0,
                vol_ratio20=float(r_i.get("vol_ratio20", 1.0)) if pd.notna(r_i.get("vol_ratio20")) else 1.0,
                ud_vol50=float(r_i.get("ud_vol_ratio50", 1.0)) if pd.notna(r_i.get("ud_vol_ratio50")) else 1.0,
                rs_excess=float(r_i.get("rs_excess60", 0.0)) if pd.notna(r_i.get("rs_excess60")) else 0.0,
                cmf20=float(r_i.get("cmf20", 0.0)) if pd.notna(r_i.get("cmf20")) else 0.0,
                pocket=bool(r_i.get("pocket_pivot", False)) if pd.notna(r_i.get("pocket_pivot")) else False,
                bottom_ign=bool(r_i.get("bottom_vol_ignition", False)) if pd.notna(r_i.get("bottom_vol_ignition")) else False,
                rs_new_high=bool(r_i.get("rs_new_high_60", False)) if pd.notna(r_i.get("rs_new_high_60")) else False,
                ice_veto=False,
                rrg_quad=rrg_i,
            )
            p5_arr[i] = p5_t

        p1 = pd.Series(p1_arr, index=feat.index)
        p2 = pd.Series(p2_arr, index=feat.index)
        # Unified P3_PEAD_QUALITY (identical rule to live evaluate_playbooks)
        p3_cand = (
            liquid_ok
            & trend_ok
            & (feat["ud_vol_ratio50"] >= 1.10)
            & (feat["macd_dif"] >= feat["macd_dea"])
        ).to_numpy(dtype=bool)
        p3 = compute_unified_p3_signal_series(
            mkt,
            sym,
            asset_class,
            feat,
            fund_store,
            candidate_mask=p3_cand,
        )
        p4 = pd.Series(p4_arr, index=feat.index)
        p5 = pd.Series(p5_arr, index=feat.index)

        pb_count = p1.astype(int) + p2.astype(int) + p3.astype(int) + p4.astype(int) + p5.astype(int)
        consensus = pb_count >= 2

        pb_masks = {
            "P1_VCP_BREAKOUT": p1.to_numpy(dtype=bool),
            "P2_RESIDUAL_PULLBACK": p2.to_numpy(dtype=bool),
            "P3_PEAD_QUALITY": p3.to_numpy(dtype=bool),
            "P4_LIQUIDITY_SWEEP": p4.to_numpy(dtype=bool),
            "P5_RRG_IGNITION": p5.to_numpy(dtype=bool),
            "CONSENSUS_2PLUS": consensus.to_numpy(dtype=bool),
        }

        for pb_id, mask in pb_masks.items():
            # Non-overlapping 20-bar cooldown prevents overlapping 20d windows on the same symbol
            for idx in _dedup_signal_indices(mask, cooldown=20):
                ev = evaluate_calibration_trade_window(
                    work_df,
                    idx,
                    bench_open_map=bench_open_map,
                    bench_close_map=bench_close_map,
                    cost_rt=cost_rt,
                    enforce_cn_limits=enforce_cn_limits,
                    symbol=sym,
                    asset_class=asset_class,
                )
                st = ev["status"]
                if st == "FILLED":
                    if ev["exit20_delayed"]:
                        exec_audit[pb_id]["delayed_exit_count"] += 1
                    buckets[pb_id].append(
                        {
                            "date": ev["signal_date"],
                            "entry_date": ev["entry_date"],
                            "exit20_date": ev["exit20_date"],
                            "r10": ev["r10"],
                            "r20": ev["r20"],
                            "alpha20": ev["alpha20"],
                            "bench_valid": ev["bench_valid"],
                            "risk_on": bool(bench_risk_on.get(ev["signal_date"], True)),
                        }
                    )
                elif st in {"SKIPPED_ENTRY_LIMIT_UP", "SKIPPED_ENTRY_SUSPENDED", "SKIPPED_ENTRY_INVALID_PX"}:
                    exec_audit[pb_id]["skipped_entry_unfillable"] += 1
                elif st in {"SKIPPED_EXIT_LIMIT_DOWN_LOCKED", "SKIPPED_EXIT_INVALID_PX"}:
                    exec_audit[pb_id]["skipped_exit_locked"] += 1
                    if ev.get("mtm_r20") is not None and np.isfinite(float(ev["mtm_r20"])):
                        censored_mtm_buckets[pb_id].append(float(ev["mtm_r20"]))

    summary: dict[str, Any] = {}
    for pb_id, recs in buckets.items():
        pb_rule_ver = P3_RULE_VERSION if pb_id == "P3_PEAD_QUALITY" else PLAYBOOK_RULES_VERSION
        aud = exec_audit[pb_id]
        if not recs:
            summary[pb_id] = {
                "rule_version": pb_rule_ver,
                "trades": 0,
                "skipped_entry_unfillable": aud["skipped_entry_unfillable"],
                "skipped_exit_locked": aud["skipped_exit_locked"],
                "delayed_exit_count": aud["delayed_exit_count"],
                "benchmark_valid_trades": 0,
                "benchmark_missing_trades": 0,
                "benchmark_coverage_pct": 0.0,
                "pf_definition": PF_DEFINITION_CN,
                "verification_status": "UNVERIFIED",
                "weight_multiplier": 0.85,
            }
            continue

        r10 = np.array([x["r10"] for x in recs], dtype=float)
        r20 = np.array([x["r20"] for x in recs], dtype=float)
        ro = np.array([x["risk_on"] for x in recs], dtype=bool)
        valid_alphas = np.array([x["alpha20"] for x in recs if x["bench_valid"] and x["alpha20"] is not None], dtype=float)
        bench_valid_cnt = int(len(valid_alphas))
        bench_missing_cnt = int(len(recs) - bench_valid_cnt)
        bench_cov_pct = round(bench_valid_cnt / len(recs) * 100.0, 2)

        win20 = float(np.mean(r20 > 0))
        mean20 = float(np.mean(r20))
        med20 = float(np.median(r20))
        mean10 = float(np.mean(r10))
        alpha20 = float(np.mean(valid_alphas)) if bench_valid_cnt > 0 else None
        pos_sum = float(r20[r20 > 0].sum())
        neg_sum = float(abs(r20[r20 < 0].sum()))
        if pos_sum <= 1e-9 and neg_sum <= 1e-9:
            pf20: float | None = None
            pf_status = "ALL_ZERO"
        elif neg_sum <= 1e-9:
            pf20 = None
            pf_status = "NO_LOSSES"
        else:
            pf20 = pos_sum / neg_sum
            pf_status = "FINITE"

        # MTM-inclusive PF including censored locked-exit positions so tail losses are never omitted
        censored_r20 = censored_mtm_buckets.get(pb_id) or []
        all_r20 = np.concatenate([r20, np.asarray(censored_r20, dtype=float)]) if censored_r20 else r20
        all_pos = float(all_r20[all_r20 > 0].sum())
        all_neg = float(abs(all_r20[all_r20 < 0].sum()))
        mtm_pf20 = round(all_pos / all_neg, 2) if all_neg > 1e-9 else None

        # Date-clustered independent sample count & alpha confidence lower bound
        by_sig_date: dict[str, list[float]] = {}
        for x in recs:
            if x["bench_valid"] and x["alpha20"] is not None:
                by_sig_date.setdefault(str(x["date"]), []).append(float(x["alpha20"]))
        unique_sig_dates = len({str(x["date"]) for x in recs})
        date_alpha_means = np.array([float(np.mean(v)) for v in by_sig_date.values()], dtype=float)
        if len(date_alpha_means) >= 2:
            dc_mean = float(np.mean(date_alpha_means))
            dc_se = float(np.std(date_alpha_means, ddof=1) / np.sqrt(len(date_alpha_means)))
            dc_ci_low: float | None = round((dc_mean - 1.96 * dc_se) * 100.0, 2)
            dc_alpha_pct: float | None = round(dc_mean * 100.0, 2)
        elif len(date_alpha_means) == 1:
            dc_alpha_pct = round(float(date_alpha_means[0]) * 100.0, 2)
            dc_ci_low = None
        else:
            dc_alpha_pct = None
            dc_ci_low = None

        ro_mean20 = float(np.mean(r20[ro])) if ro.any() else np.nan
        ro_off_mean20 = float(np.mean(r20[~ro])) if (~ro).any() else np.nan
        # Unverified calibration output MUST NOT emit >1.0x boost multiplier
        mult = _derive_weight_multiplier(pf20, mean20, alpha20, verified=False)

        summary[pb_id] = {
            "rule_version": pb_rule_ver,
            "trades": int(len(recs)),
            "unique_signal_dates": int(unique_sig_dates),
            "skipped_entry_unfillable": aud["skipped_entry_unfillable"],
            "skipped_exit_locked": aud["skipped_exit_locked"],
            "censored_locked_mtm_count": int(len(censored_r20)),
            "delayed_exit_count": aud["delayed_exit_count"],
            "benchmark_valid_trades": bench_valid_cnt,
            "benchmark_missing_trades": bench_missing_cnt,
            "benchmark_coverage_pct": bench_cov_pct,
            "win_rate_20d_pct": round(win20 * 100.0, 1),
            "mean_net_10d_pct": round(mean10 * 100.0, 2),
            "mean_net_20d_pct": round(mean20 * 100.0, 2),
            "median_net_20d_pct": round(med20 * 100.0, 2),
            "mean_alpha_20d_pct": round(alpha20 * 100.0, 2) if alpha20 is not None else None,
            "date_clustered_alpha_20d_pct": dc_alpha_pct,
            "date_clustered_alpha_20d_ci_low_pct": dc_ci_low,
            "profit_factor_20d": round(pf20, 2) if pf20 is not None else None,
            "profit_factor_status": pf_status,
            "mtm_inclusive_pf_20d": mtm_pf20,
            "pf_definition": PF_DEFINITION_CN,
            "risk_on_mean_20d_pct": round(ro_mean20 * 100.0, 2) if np.isfinite(ro_mean20) else None,
            "risk_off_mean_20d_pct": round(ro_off_mean20 * 100.0, 2) if np.isfinite(ro_off_mean20) else None,
            "verification_status": "UNVERIFIED",
            "weight_multiplier": mult,
        }
    return summary


def calibrate_market(market: str, start_date: str = "2018-01-01") -> dict[str, Any]:
    """Run strictly causal historical event study across all 5 offensive playbooks + consensus."""
    frames, meta_map, _ = load_market_universe(market=market, live=False, include_delisted=(market == "CN"))
    return calibrate_market_from_frames(market, frames, meta_map, start_date=start_date)


def run_full_calibration(save: bool = True) -> dict[str, Any]:
    us_frames, us_meta, _ = load_market_universe(market="US", live=False, include_delisted=False)
    cn_frames, cn_meta, _ = load_market_universe(market="CN", live=False, include_delisted=True)
    fund_store = FundamentalsStore()
    us_stats = calibrate_market_from_frames("US", us_frames, us_meta, fund_store=fund_store, start_date="2018-01-01")
    cn_stats = calibrate_market_from_frames("CN", cn_frames, cn_meta, fund_store=fund_store, start_date="2018-01-01")

    us_end = str(us_frames["SPY"]["date_str"].iloc[-1])[:10] if "SPY" in us_frames and not us_frames["SPY"].empty else "latest"
    cn_end = str(cn_frames["510300.SH"]["date_str"].iloc[-1])[:10] if "510300.SH" in cn_frames and not cn_frames["510300.SH"].empty else "latest"
    tz8 = timezone(timedelta(hours=8))
    payload = {
        "rule_version": PLAYBOOK_RULES_VERSION,
        "p3_rule_version": P3_RULE_VERSION,
        "calibrated_at_utc8": datetime.now(tz8).isoformat(timespec="seconds"),
        "window": f"2018-01-01 ~ US:{us_end} / CN:{cn_end}",
        "sample_summary": {
            "US": {"start_date": "2018-01-01", "end_date": us_end, "loaded_symbols": len(us_frames), "benchmark": "SPY"},
            "CN": {"start_date": "2018-01-01", "end_date": cn_end, "loaded_symbols": len(cn_frames), "benchmark": "510300.SH"},
        },
        "cost_model": (
            "US 20 bps RT / CN 25 bps RT; Bar N signal -> Bar N+1 open fill (CN limit-up/suspension skipped, "
            "CN limit-down exit delayed to next fillable close); benchmark synchronized [entry_open -> exit_close]"
        ),
        "pf_definition": "gross_profit_sum / abs(gross_loss_sum) (总盈利/总亏损，基于扣费后20日收益)",
        "verifier_audit": {
            "strategy_id": None,
            "status": "UNVERIFIED",
            "status_cn": "未验证",
            "ledger_ref": "reports/oos_lock_ledger.json",
            "verdict_ref": None,
            "unrelated_verdicts": {
                "cn_pit_dualbucket_allweather_qtr_v20": "REJECTED (reports/verifier_batch20_v20_verdict.md — 独立全天候配置策略，非本打法校准)"
            },
            "note": "仅完成统一规则历史事件研究校准；当前缺少同版本独立只读 Verifier OOS 审定通过记录，展示状态标记为未验证。",
        },
        "playbooks": {"US": us_stats, "CN": cn_stats},
    }
    if save:
        STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
