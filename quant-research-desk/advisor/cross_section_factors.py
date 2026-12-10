"""Wave 4 Strictly Causal Cross-Sectional Factor Engine (#38 12-1 Momentum + DM Crash Switch, #44 Low Vol & IVOL).

Every computation at bar t strictly uses information <= bar t (zero lookahead).
- #38 Cross-Sectional Momentum (12-1): skips trailing 21 trading days to avoid 1M reversal,
  ranks across the full universe, and applies the Daniel-Moskowitz (2016) bear-rebound crash switch
  (when benchmark 24M return < 0 and 21D vol > 75th pct of trailing 252D vol -> 0.5x momentum weight).
- #44 Low Volatility (252D) & Residual IVOL (60D): computes 252D annualized total vol and 60D
  beta-stripped residual vol (using lagged beta_{t-1}); supports sector-neutral P6 defensive ranking
  and flags top-decile high-IVOL lottery/speculative stocks for offensive penalty.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _close_series(df: pd.DataFrame | None) -> pd.Series | None:
    if df is None or df.empty or "close" not in df.columns:
        return None
    if "timestamp" in df.columns:
        idx = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    elif "date_str" in df.columns:
        idx = pd.to_datetime(df["date_str"], utc=True, errors="coerce")
    else:
        idx = pd.RangeIndex(len(df))
    s = pd.Series(pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float), index=idx)
    s = s[s.index.notna()].dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s > 0.0]
    return s if len(s) >= 30 else None


def evaluate_dm_momentum_crash_switch(bench_df: pd.DataFrame | None) -> dict[str, Any]:
    """#38 Daniel-Moskowitz (2016) Momentum Crash Switch strictly from trailing benchmark bars."""
    s = _close_series(bench_df)
    if s is None or len(s) < 260:
        return {
            "crash_switch_active": False,
            "momentum_weight_mult": 1.0,
            "bench_ret_24m_pct": None,
            "bench_vol_21d_ann": None,
            "bench_vol_p75_ann": None,
        }
    rets = s.pct_change().dropna()
    lb_24m = min(504, len(s) - 1)
    ret_24m = float(s.iloc[-1] / s.iloc[-1 - lb_24m] - 1.0)
    vol_21_s = rets.rolling(21, min_periods=15).std() * math.sqrt(252.0)
    vol_21_now = float(vol_21_s.iloc[-1]) if np.isfinite(float(vol_21_s.iloc[-1])) else 0.0
    valid_v = vol_21_s.iloc[-min(252, len(vol_21_s)) :].dropna()
    vol_p75 = float(np.percentile(valid_v, 75)) if len(valid_v) >= 20 else 0.22

    # Crash risk peaks during bear market rebounds (trailing 24M negative + elevated realized volatility)
    active = bool(ret_24m < 0.0 and vol_21_now >= max(vol_p75, 0.20))
    return {
        "crash_switch_active": active,
        "momentum_weight_mult": 0.50 if active else 1.0,
        "bench_ret_24m_pct": round(ret_24m * 100.0, 2),
        "bench_vol_21d_ann": round(vol_21_now * 100.0, 2),
        "bench_vol_p75_ann": round(vol_p75 * 100.0, 2),
    }


def compute_xsec_momentum_12_1(
    frames: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame | None = None,
    *,
    skip_days: int = 21,
    lookback_days: int = 252,
) -> dict[str, Any]:
    """#38 Compute cross-sectional 12-1 momentum percentile rank + DM crash switch across universe."""
    crash_info = evaluate_dm_momentum_crash_switch(bench_df)
    raw_mom: dict[str, float] = {}
    for sym, df in frames.items():
        s = _close_series(df)
        if s is None or len(s) < skip_days + 60:
            continue
        lb = min(lookback_days, len(s) - 1)
        if lb <= skip_days + 20:
            continue
        c_end = float(s.iloc[-1 - skip_days])
        c_start = float(s.iloc[-1 - lb])
        if c_start > 0 and c_end > 0:
            val = (c_end / c_start) - 1.0
            if math.isfinite(val):
                raw_mom[sym] = val

    ranks: dict[str, dict[str, Any]] = {}
    if raw_mom:
        ser = pd.Series(raw_mom)
        pct = ser.rank(pct=True)
        mult = float(crash_info["momentum_weight_mult"])
        for sym, m_val in raw_mom.items():
            p_rank = float(pct.loc[sym])
            # Shrink extreme rank deviation toward 0.50 when DM crash switch is active
            eff_rank = 0.50 + mult * (p_rank - 0.50)
            ranks[sym] = {
                "mom_12_1_pct": round(m_val * 100.0, 2),
                "mom_12_1_rank": round(p_rank, 4),
                "mom_12_1_eff_rank": round(eff_rank, 4),
                "crash_switch_active": crash_info["crash_switch_active"],
            }
    return {"crash_switch": crash_info, "by_symbol": ranks}


def compute_low_vol_and_ivol(
    frames: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame | None = None,
    *,
    cluster_map: dict[str, str] | None = None,
    vol_window: int = 252,
    ivol_window: int = 60,
) -> dict[str, dict[str, Any]]:
    """#44 Compute 252D annualized total volatility & 60D beta-stripped residual IVOL (lagged beta_{t-1})."""
    bench_s = _close_series(bench_df)
    bench_r = bench_s.pct_change().dropna() if bench_s is not None else None

    raw_vol: dict[str, float] = {}
    raw_ivol: dict[str, float] = {}
    for sym, df in frames.items():
        s = _close_series(df)
        if s is None or len(s) < 65:
            continue
        r = s.pct_change().dropna()
        if len(r) < 60:
            continue
        w_v = min(vol_window, len(r))
        ann_vol = float(r.iloc[-w_v:].std(ddof=1)) * math.sqrt(252.0)
        if not math.isfinite(ann_vol) or ann_vol <= 0:
            continue
        raw_vol[sym] = ann_vol

        # Strictly causal lagged beta_{t-1} residual idiosyncratic volatility over trailing 60D
        if bench_r is not None:
            aligned = pd.DataFrame({"s": r, "b": bench_r}).dropna()
            if len(aligned) >= ivol_window + 5:
                cov = aligned["s"].rolling(ivol_window, min_periods=30).cov(aligned["b"])
                var = aligned["b"].rolling(ivol_window, min_periods=30).var().replace(0.0, np.nan)
                beta_lag = (cov / var).clip(-1.0, 3.5).shift(1).fillna(1.0)
                resid = aligned["s"] - beta_lag * aligned["b"]
                iv = float(resid.iloc[-ivol_window:].std(ddof=1)) * math.sqrt(252.0)
                if math.isfinite(iv) and iv > 0:
                    raw_ivol[sym] = iv
        if sym not in raw_ivol:
            raw_ivol[sym] = ann_vol

    if not raw_vol:
        return {}

    vol_ser = pd.Series(raw_vol)
    ivol_ser = pd.Series(raw_ivol)
    uni_low_vol_rank = 1.0 - vol_ser.rank(pct=True)  # 1.0 = lowest volatility
    uni_ivol_rank = ivol_ser.rank(pct=True)          # 1.0 = highest idiosyncratic volatility

    # Sector-neutral low-vol rank for P6 defensive selection (falls back to universe rank if < 3 peers)
    sec_low_vol_rank: dict[str, float] = {}
    if cluster_map:
        by_cl: dict[str, list[str]] = {}
        for sym in raw_vol:
            by_cl.setdefault(str(cluster_map.get(sym) or "OTHER"), []).append(sym)
        for cl, syms in by_cl.items():
            if len(syms) >= 3:
                sub = vol_ser.loc[syms]
                sub_r = 1.0 - sub.rank(pct=True)
                for s in syms:
                    sec_low_vol_rank[s] = float(sub_r.loc[s])
            else:
                for s in syms:
                    sec_low_vol_rank[s] = float(uni_low_vol_rank.loc[s])
    else:
        for s in raw_vol:
            sec_low_vol_rank[s] = float(uni_low_vol_rank.loc[s])

    out: dict[str, dict[str, Any]] = {}
    for sym in raw_vol:
        iv_r = float(uni_ivol_rank.loc[sym])
        lv_r = float(sec_low_vol_rank[sym])
        out[sym] = {
            "ann_vol_252d_pct": round(raw_vol[sym] * 100.0, 2),
            "ivol_60d_pct": round(raw_ivol[sym] * 100.0, 2),
            "low_vol_sector_rank": round(lv_r, 4),
            "ivol_pct_rank": round(iv_r, 4),
            "lottery_high_ivol": bool(iv_r >= 0.90),
            "defensive_low_vol": bool(lv_r >= 0.70 and iv_r <= 0.45),
        }
    return out
