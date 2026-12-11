"""Institutional-grade causal signal, structure, volume-profile & regime algorithms.

Every computation at bar t strictly uses information <= bar t (zero lookahead).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_bbi, compute_macd, compute_rsi, compute_vr


# ---------------------------------------------------------------------------
# 1. Core Trend, Momentum Quality & Residual (Idiosyncratic) Momentum
# ---------------------------------------------------------------------------


def compute_ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_clenow_momentum(close: pd.Series, window: int = 90) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Clenow regression momentum: annualized log slope, R^2 smoothness, and score (slope * R^2).

    Rewards smooth institutional uptrends and penalizes erratic spikes.
    """
    log_p = np.log(close.replace(0, np.nan).astype(float))
    n = len(log_p)
    slopes = np.full(n, np.nan)
    r2s = np.full(n, np.nan)

    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_var = np.sum((x - x_mean) ** 2)
    vals = log_p.to_numpy()

    if n >= window:
        # Vectorized sliding window via stride_tricks
        from numpy.lib.stride_tricks import sliding_window_view

        win = sliding_window_view(vals, window)
        y_mean = np.mean(win, axis=1, keepdims=True)
        y_centered = win - y_mean
        cov = np.sum(y_centered * (x - x_mean), axis=1)
        slope = cov / x_var
        ss_tot = np.sum(y_centered ** 2, axis=1)
        ss_reg = (slope ** 2) * x_var
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(ss_tot > 1e-12, np.clip(ss_reg / ss_tot, 0.0, 1.0), 0.0)
        ann_slope = np.expm1(slope * 252.0)
        slopes[window - 1 :] = ann_slope
        r2s[window - 1 :] = r2

    s_slope = pd.Series(slopes, index=close.index)
    s_r2 = pd.Series(r2s, index=close.index)
    s_score = s_slope * s_r2
    return s_slope, s_r2, s_score


def compute_residual_momentum(
    stock_close: pd.Series,
    bench_close: pd.Series,
    window: int = 60,
) -> dict[str, pd.Series]:
    """Idiosyncratic (Residual) Momentum stripping out market Beta (Blitz/Huij/Martens).

    Returns dict of Series aligned to stock_close index:
    - beta: rolling market beta
    - resid_ir: annualized residual Information Ratio (mean(eps) / std(eps) * sqrt(252))
    - resid_ret_60: cumulative residual return over window
    - rs_ratio_60: simple 60d excess return over benchmark
    """
    df = pd.DataFrame({"s": stock_close.astype(float), "b": bench_close.astype(float)})
    df["b"] = df["b"].ffill()
    rs = df["s"].pct_change()
    rb = df["b"].pct_change()

    cov = rs.rolling(window, min_periods=max(20, window // 2)).cov(rb)
    var = rb.rolling(window, min_periods=max(20, window // 2)).var().replace(0.0, np.nan)
    beta = (cov / var).clip(-1.0, 3.5)

    # Strictly causal residual using lagged rolling beta (beta_{t-1})
    # Floor residual daily vol against benchmark vol / 18% ann floor so sleepy utilities don't inflate IR
    resid = rs - beta.shift(1).fillna(1.0) * rb
    r_mean = resid.rolling(window, min_periods=max(20, window // 2)).mean()
    r_std = resid.rolling(window, min_periods=max(20, window // 2)).std().replace(0.0, np.nan)
    b_std = rb.rolling(window, min_periods=max(20, window // 2)).std().fillna(0.0115)
    eff_std = np.maximum(r_std, np.maximum(b_std * 0.90, 0.0115))
    resid_ir = (r_mean / eff_std) * np.sqrt(252.0)
    resid_cum = resid.rolling(window, min_periods=max(20, window // 2)).sum()
    rs_excess = df["s"].pct_change(window) - df["b"].pct_change(window)

    # Strictly causal RS Line (stock / benchmark) 60d range & new-high detector
    rs_line = df["s"] / df["b"].replace(0.0, np.nan)
    rs_hi = rs_line.rolling(window, min_periods=max(20, window // 2)).max()
    rs_lo = rs_line.rolling(window, min_periods=max(20, window // 2)).min()
    rs_line_pos60 = ((rs_line - rs_lo) / (rs_hi - rs_lo).replace(0.0, np.nan)).clip(0.0, 1.0)
    rs_new_high_60 = (rs_line >= rs_hi * 0.995) & rs_hi.notna()

    # Strictly causal Down-Market Resilience (average excess return on benchmark down days <= -0.6% over last 40 bars)
    dn_mask = rb <= -0.006
    dn_cnt = dn_mask.astype(float).rolling(40, min_periods=10).sum()
    dn_ex_sum = pd.Series(np.where(dn_mask, rs - rb, 0.0), index=df.index).rolling(40, min_periods=10).sum()
    down_mkt_resilience = pd.Series(
        np.where(dn_cnt >= 3, dn_ex_sum / dn_cnt, np.nan),
        index=df.index,
    )

    return {
        "beta": beta.reindex(stock_close.index),
        "resid_ir": resid_ir.reindex(stock_close.index),
        "resid_cum": resid_cum.reindex(stock_close.index),
        "rs_excess": rs_excess.reindex(stock_close.index),
        "rs_line_pos60": rs_line_pos60.reindex(stock_close.index),
        "rs_new_high_60": rs_new_high_60.reindex(stock_close.index).fillna(False),
        "down_mkt_resilience": down_mkt_resilience.reindex(stock_close.index),
    }


# ---------------------------------------------------------------------------
# 2. Volatility Contraction (Minervini VCP & TTM Squeeze)
# ---------------------------------------------------------------------------


def compute_vcp_squeeze_metrics(
    df: pd.DataFrame,
    *,
    precomputed_tr: pd.Series | None = None,
    precomputed_atr14: pd.Series | None = None,
    precomputed_ema20: pd.Series | None = None,
) -> pd.DataFrame:
    """Detect Volatility Contraction Pattern (VCP) and Bollinger/Keltner Squeeze."""
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    if precomputed_tr is None:
        prev_c = close.shift(1)
        tr_arr = np.maximum(
            (high - low).to_numpy(dtype=float),
            np.maximum(
                np.abs((high - prev_c).to_numpy(dtype=float)),
                np.abs((low - prev_c).to_numpy(dtype=float)),
            ),
        )
        tr_s = pd.Series(tr_arr, index=df.index)
    else:
        tr_s = precomputed_tr

    atr14 = precomputed_atr14 if precomputed_atr14 is not None else tr_s.rolling(14, min_periods=14).mean()
    atr10 = tr_s.rolling(10, min_periods=10).mean()
    atr50 = tr_s.rolling(50, min_periods=50).mean()
    atr_ratio = atr10 / atr50.replace(0.0, np.nan)

    # Bollinger Bands (20, 2.0) vs Keltner Channel (20, 1.5 * ATR)
    sma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    bb_width = (4.0 * std20) / sma20.replace(0.0, np.nan)
    kc_width = (3.0 * atr14) / sma20.replace(0.0, np.nan)
    ttm_squeeze = bb_width < kc_width

    # #28 & #31 Exact standard TTM Squeeze: BB(SMA20, 2.0) strictly inside KC(EMA20, 1.5 * Wilder ATR20)
    ema20_kc = precomputed_ema20 if precomputed_ema20 is not None else compute_ema(close, 20)
    atr20_wilder = tr_s.ewm(alpha=1.0 / 20.0, adjust=False, min_periods=20).mean()
    kc_upper_exact = ema20_kc + 1.5 * atr20_wilder
    kc_lower_exact = ema20_kc - 1.5 * atr20_wilder
    ttm_squeeze_exact = (bb_upper < kc_upper_exact) & (bb_lower > kc_lower_exact)
    bb_zscore20 = (close - sma20) / std20.replace(0.0, np.nan)
    bb_pct_b = (close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_overheat = bb_zscore20 >= 2.2

    # Percentile rank of BB width over past 120 bars (low = tightly coiled)
    # Vectorized NumPy sliding_window_view (exact bit-for-bit match with rolling.apply, ~8x faster)
    from numpy.lib.stride_tricks import sliding_window_view

    bb_vals = bb_width.to_numpy(dtype=float, copy=False)
    n_bb = len(bb_vals)
    bb_pct_arr = np.full(n_bb, np.nan, dtype=float)
    if n_bb >= 40:
        prefix_end = min(n_bb, 119)
        for i in range(39, prefix_end):
            w = bb_vals[: i + 1]
            cur = w[-1]
            valid_w = w[np.isfinite(w)]
            if np.isfinite(cur) and len(valid_w) >= 40:
                bb_pct_arr[i] = float(np.mean(valid_w <= cur))
        if n_bb >= 120:
            win120 = sliding_window_view(bb_vals, 120)
            finite_mask = np.isfinite(win120)
            valid_cnt = np.count_nonzero(finite_mask, axis=1)
            cur_finite = np.isfinite(win120[:, -1])
            with np.errstate(invalid="ignore"):
                le_cnt = np.sum(finite_mask & (win120 <= win120[:, -1:]), axis=1)
                ranks120 = np.divide(
                    le_cnt,
                    valid_cnt,
                    out=np.full(len(valid_cnt), np.nan, dtype=float),
                    where=(valid_cnt >= 40) & cur_finite,
                )
            bb_pct_arr[119:] = ranks120
    bb_pct_120 = pd.Series(bb_pct_arr, index=bb_width.index)

    # Range contraction: 10d high-low range vs 60d range
    rng10 = (high.rolling(10, min_periods=10).max() - low.rolling(10, min_periods=10).min()) / close.replace(0.0, np.nan)
    rng60 = (high.rolling(60, min_periods=30).max() - low.rolling(60, min_periods=30).min()) / close.replace(0.0, np.nan)
    range_contraction = rng10 / rng60.replace(0.0, np.nan)

    # Higher lows progression: 10d low >= 30d low and 30d low >= 60d low * 0.99
    low10 = low.rolling(10, min_periods=10).min()
    low30 = low.rolling(30, min_periods=20).min()
    low60 = low.rolling(60, min_periods=40).min()
    rising_lows = (low10 >= low30 * 0.995) & (low30 >= low60 * 0.99)

    # Volume dry-up prior to breakout (prev 5d avg vol vs 50d avg vol)
    vol_ma50 = vol.rolling(50, min_periods=20).mean().replace(0.0, np.nan)
    vol_dryup_prev5 = vol.shift(1).rolling(5, min_periods=5).mean() / vol_ma50

    # Pivot proximity: distance to prior 20d & 60d highs (strictly excluding bar t)
    pivot20 = high.shift(1).rolling(20, min_periods=15).max()
    pivot60 = high.shift(1).rolling(60, min_periods=30).max()
    dist_pivot20 = (close - pivot20) / pivot20.replace(0.0, np.nan)
    dist_pivot60 = (close - pivot60) / pivot60.replace(0.0, np.nan)

    # Recent squeeze count in past 10 bars
    squeeze_recent = ttm_squeeze.rolling(10, min_periods=5).sum()

    # Minervini 5-bar tight closes (low std/mean indicates locked supply before breakout)
    c_ma5 = close.rolling(5, min_periods=5).mean().replace(0.0, np.nan)
    tight_close_5d = close.rolling(5, min_periods=5).std() / c_ma5

    return pd.DataFrame(
        {
            "atr14": atr14,
            "atr_ratio": atr_ratio,
            "bb_width": bb_width,
            "bb_pct_120": bb_pct_120,
            "ttm_squeeze": ttm_squeeze,
            "ttm_squeeze_exact": ttm_squeeze_exact.fillna(False),
            "bb_zscore20": bb_zscore20,
            "bb_pct_b": bb_pct_b,
            "bb_overheat": bb_overheat.fillna(False),
            "squeeze_recent": squeeze_recent,
            "tight_close_5d": tight_close_5d,
            "range_contraction": range_contraction,
            "rising_lows": rising_lows,
            "vol_dryup_prev5": vol_dryup_prev5,
            "pivot20": pivot20,
            "pivot60": pivot60,
            "dist_pivot20": dist_pivot20,
            "dist_pivot60": dist_pivot60,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# 3. Institutional Money Flow, Fly-Line V2 (Z-Score + CMF) & Upgraded Ice-God Veto
# ---------------------------------------------------------------------------


def compute_cmf(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Chaikin Money Flow (20d): measures buying vs selling pressure by close location."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    hl = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / hl
    mfm = mfm.fillna(0.0)
    mfv = mfm * vol
    vol_sum = vol.rolling(window, min_periods=window).sum().replace(0.0, np.nan)
    return mfv.rolling(window, min_periods=window).sum() / vol_sum


def compute_institutional_flow_and_veto(
    df: pd.DataFrame,
    *,
    precomputed_bbi: pd.Series | None = None,
    precomputed_bbi_slope: pd.Series | None = None,
    precomputed_ret_1d: pd.Series | None = None,
    precomputed_ret_5d: pd.Series | None = None,
    precomputed_macd: tuple[pd.Series, pd.Series, pd.Series] | None = None,
) -> pd.DataFrame:
    """Upgraded accumulation/distribution metrics + Fly-Line V2 + detailed Ice-God Veto."""
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    vol_ma20_raw = vol.rolling(20, min_periods=15).mean()
    vol_ma20 = vol_ma20_raw.replace(0.0, np.nan)
    vol_ratio20 = vol / vol_ma20
    ret_1d = precomputed_ret_1d if precomputed_ret_1d is not None else close.pct_change(1)
    bbi = precomputed_bbi if precomputed_bbi is not None else compute_bbi(close)
    bbi_slope = precomputed_bbi_slope if precomputed_bbi_slope is not None else (bbi - bbi.shift(3))
    close_prev = close.shift(1)

    # Up/Down volume demand ratio (50d O'Neil institutional accumulation)
    up_v = pd.Series(np.where(close > close_prev, vol, 0.0), index=df.index)
    dn_v = pd.Series(np.where(close < close_prev, vol, 0.0), index=df.index)
    ud_vol_ratio50 = up_v.rolling(50, min_periods=20).sum() / dn_v.rolling(50, min_periods=20).sum().replace(0.0, np.nan)

    # Pocket Pivot: up day whose volume exceeds max down-day volume in prior 10 sessions
    max_dn_vol_10 = dn_v.shift(1).rolling(10, min_periods=5).max()
    pocket_pivot = (close > close_prev) & (close > open_) & (vol > max_dn_vol_10) & (vol_ratio20 >= 1.15)

    # Fly-Line V2.0 (Z-Score 35d + CMF reverse warning)
    ma35 = close.rolling(35, min_periods=25).mean()
    std35 = close.rolling(35, min_periods=25).std().replace(0.0, np.nan)
    zscore35 = (close - ma35) / std35
    cmf20 = compute_cmf(df, 20)
    # Bearish CMF divergence: price near 20d high, zscore elevated, but CMF declining & weak
    near_hi20 = close >= high.rolling(20, min_periods=15).max() * 0.97
    fly_overheat = (zscore35 >= 2.2) | ((zscore35 >= 1.7) & (cmf20 < 0.0) & near_hi20)
    fly_cmf_div = near_hi20 & (zscore35 >= 1.3) & (cmf20 < cmf20.shift(5) - 0.06) & (cmf20 < 0.05)

    # Detailed Ice-God Volume-Price Veto components
    high60 = high.rolling(60, min_periods=20).max()
    low60 = low.rolling(60, min_periods=20).min()
    rng60 = (high60 - low60).replace(0.0, np.nan)
    pos60 = (close - low60) / rng60
    prev_pos60 = (close.shift(1) - low60) / rng60
    high_zone = (pos60 >= 0.72) | (prev_pos60 >= 0.72) | (high >= high60 * 0.96)
    bar_range = (high - low).replace(0.0, np.nan)
    upper_wick = (high - np.maximum(open_, close)) / bar_range
    pullback_from_high = (high - close) / high.replace(0.0, np.nan)
    clv = (((close - low) - (high - close)) / bar_range).clip(-1.0, 1.0).fillna(0.0)

    veto_high_bear = high_zone & (ret_1d <= -0.025) & (vol_ratio20 >= 1.5)
    # Stagnation OR heavy-volume shooting-star rejection off intraday high (eliminates +/-1% cliff)
    veto_stagnation = (
        ((vol_ratio20 >= 1.65) & (ret_1d.abs() < 0.01) & (upper_wick >= 0.45) & (pos60 >= 0.55))
        | (
            (vol_ratio20 >= 1.80)
            & (upper_wick >= 0.50)
            & (pullback_from_high >= 0.035)
            & (clv <= 0.0)
            & (pos60 >= 0.60)
        )
    )
    veto_broken_bounce = (close < bbi) & (bbi_slope < 0) & (vol_ratio20 < 0.85)
    # Distribution cluster: >= 3 heavy-volume down days (>1.25x vol & <-1.5%) in last 10 sessions
    heavy_dn_day = (ret_1d <= -0.015) & (vol_ratio20 >= 1.25)
    dist_days_10 = heavy_dn_day.rolling(10, min_periods=5).sum()
    veto_distribution = dist_days_10 >= 3

    # Causal False-Breakout / Bull-Trap detector (yesterday broke 20d pivot, today reversed hard on volume)
    prior_piv20 = high.shift(2).rolling(20, min_periods=15).max()
    prev_broke_out = (close.shift(1) > prior_piv20) & (vol_ratio20.shift(1) >= 1.10)
    veto_false_breakout = prev_broke_out & (ret_1d <= -0.025) & (close < open_.shift(1)) & (vol_ratio20 >= 1.20)

    # Strictly causal 3-session memory for unreclaimed severe supply breakdown (veto_high_bear / veto_false_breakout)
    severe_supply_bar = veto_high_bear | veto_false_breakout
    breakdown_top = np.maximum(open_, close)
    veto_recent_supply_overhang = pd.Series(False, index=df.index)
    for lag in (1, 2, 3):
        prev_severe = severe_supply_bar.shift(lag, fill_value=False).astype(bool)
        ref_close = close.shift(lag)
        ref_top = breakdown_top.shift(lag)
        still_below_supply = (close < ref_top) & ((close < ref_close * 1.005) | (clv < 0.25))
        veto_recent_supply_overhang = veto_recent_supply_overhang | (prev_severe & still_below_supply)

    ice_veto_any = (
        veto_high_bear
        | veto_stagnation
        | veto_broken_bounce
        | veto_distribution
        | veto_false_breakout
        | veto_recent_supply_overhang
    )

    # Smooth anti-cliff caution buffer BEFORE full ice_veto (heavy upper-wick fade / weak close on elevated vol)
    supply_fade_warn = (~ice_veto_any) & (
        (
            (pos60 >= 0.55)
            & (vol_ratio20 >= 1.40)
            & (upper_wick >= 0.42)
            & (clv <= 0.15)
            & (ret_1d < 0.035)
        )
        | (
            (pos60 >= 0.55)
            & (pullback_from_high >= 0.030)
            & (vol_ratio20 >= 1.45)
            & (clv <= 0.05)
        )
    )

    # Healthy pullback: above rising BBI or within 2% of BBI, 3d down/flat on shrinking volume
    healthy_pullback = (
        (bbi_slope > 0)
        & (close >= bbi * 0.985)
        & (close <= bbi * 1.04)
        & (vol_ratio20 <= 0.90)
        & (~ice_veto_any)
    )

    # 20d/120d Abnormal Volume Heat (empirically #1 strongest CN alpha factor: low heat outperforms high churning)
    vol_ma120 = vol.rolling(120, min_periods=40).mean().replace(0.0, np.nan)
    vol_heat_20_120 = vol_ma20_raw / vol_ma120
    ret_5d_loc = precomputed_ret_5d if precomputed_ret_5d is not None else close.pct_change(5)

    # Bottom Strong-Volume Ignition (低位显著放量 + 重回BBI + MACD(5,15,5)修复 + 收盘有力 + 排除5日已爆拉追高)
    dif5, dea5, hist5 = precomputed_macd if precomputed_macd is not None else compute_macd(close, fast=5, slow=15, signal=5)
    macd_repair = (dif5 >= dea5) | (hist5 > hist5.shift(1))
    bottom_vol_ignition = (
        (pos60 <= 0.58)
        & (close >= bbi)
        & (bbi_slope >= -close * 0.004)
        & (close > open_)
        & (clv >= 0.25)
        & ((vol_ratio20 >= 1.45) | pocket_pivot)
        & (ret_5d_loc <= 0.16)
        & (ret_1d <= 0.12)
        & macd_repair
        & (~ice_veto_any)
        & (~veto_false_breakout)
    )

    # 20-day annualized realized volatility (for leveraged ETF drag & volatility regime awareness)
    ann_vol20 = ret_1d.rolling(20, min_periods=15).std() * np.sqrt(252.0)

    return pd.DataFrame(
        {
            "vol_ratio20": vol_ratio20,
            "vol_heat_20_120": vol_heat_20_120,
            "ud_vol_ratio50": ud_vol_ratio50,
            "pocket_pivot": pocket_pivot,
            "zscore35": zscore35,
            "cmf20": cmf20,
            "clv": clv,
            "upper_wick": upper_wick.fillna(0.0),
            "pullback_from_high": pullback_from_high.fillna(0.0),
            "ann_vol20": ann_vol20,
            "fly_overheat": fly_overheat,
            "fly_cmf_div": fly_cmf_div,
            "pos60": pos60,
            "dist_days_10": dist_days_10,
            "veto_high_bear": veto_high_bear,
            "veto_stagnation": veto_stagnation,
            "veto_broken_bounce": veto_broken_bounce,
            "veto_distribution": veto_distribution,
            "veto_false_breakout": veto_false_breakout,
            "veto_recent_supply_overhang": veto_recent_supply_overhang,
            "ice_veto_any": ice_veto_any,
            "supply_fade_warn": supply_fade_warn,
            "healthy_pullback": healthy_pullback,
            "bottom_vol_ignition": bottom_vol_ignition,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# 4. Anchored VWAP (Institutional Cost Basis)
# ---------------------------------------------------------------------------


def compute_anchored_vwap_value(df: pd.DataFrame, anchor_pos: int) -> float | None:
    """Compute Anchored VWAP from integer position `anchor_pos` through the latest bar."""
    if df is None or df.empty or anchor_pos < 0 or anchor_pos >= len(df):
        return None
    sub = df.iloc[anchor_pos:]
    tp = (sub["high"].astype(float) + sub["low"].astype(float) + sub["close"].astype(float)) / 3.0
    vol = sub["volume"].astype(float).clip(lower=0.0)
    v_sum = float(vol.sum())
    if v_sum <= 0:
        return None
    return float((tp * vol).sum() / v_sum)


def compute_event_avwaps(df: pd.DataFrame, last_event_date: str | None = None) -> dict[str, Any]:
    """Compute institutional Anchored VWAPs anchored at:
    - Last earnings / report effective date (if provided and within recent 120 bars)
    - 60-bar swing low (demand anchor)
    - 60-bar swing high (overhead supply anchor)
    """
    n = len(df)
    if n < 20:
        return {"avwap_low60": None, "avwap_high60": None, "avwap_event": None, "event_anchor_date": None}

    lookback = min(60, n)
    recent = df.iloc[n - lookback :]
    low_pos = (n - lookback) + int(np.argmin(recent["low"].to_numpy(dtype=float)))
    high_pos = (n - lookback) + int(np.argmax(recent["high"].to_numpy(dtype=float)))

    avwap_low = compute_anchored_vwap_value(df, low_pos)
    avwap_high = compute_anchored_vwap_value(df, high_pos)

    avwap_event = None
    event_anchor_date = None
    if last_event_date:
        if "date_str" in df.columns:
            ts_dates = df["date_str"].astype(str).str[:10]
        else:
            ts_dates = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        matches = np.where(ts_dates.to_numpy() >= str(last_event_date)[:10])[0]
        if len(matches) > 0:
            ev_pos = int(matches[0])
            # Only meaningful if anchor isn't >180 bars ago
            if n - ev_pos <= 180:
                avwap_event = compute_anchored_vwap_value(df, ev_pos)
                event_anchor_date = str(ts_dates.iloc[ev_pos])

    # #37 Volatility-standardized distance from AVWAP (Z-AVWAP = (close - AVWAP) / ATR14)
    last_close = float(df["close"].iloc[-1])
    atr14_s = compute_atr(df, 14)
    last_atr = float(atr14_s.iloc[-1]) if len(atr14_s) and np.isfinite(float(atr14_s.iloc[-1])) else 0.0
    z_low60 = round((last_close - avwap_low) / last_atr, 2) if (avwap_low is not None and last_atr > 1e-9) else None
    z_event = round((last_close - avwap_event) / last_atr, 2) if (avwap_event is not None and last_atr > 1e-9) else None

    return {
        "avwap_low60": round(avwap_low, 4) if avwap_low is not None else None,
        "avwap_high60": round(avwap_high, 4) if avwap_high is not None else None,
        "avwap_event": round(avwap_event, 4) if avwap_event is not None else None,
        "event_anchor_date": event_anchor_date,
        "z_avwap_low60": z_low60,
        "z_avwap_event": z_event,
        "avwap_sweet_spot": bool(z_low60 is not None and -0.30 <= z_low60 <= 1.00),
        "avwap_overheat": bool(z_low60 is not None and z_low60 >= 2.80),
    }


# ---------------------------------------------------------------------------
# 5. Volume Profile (OHLCV Approximation of Chip Distribution: POC / VAH / VAL)
# ---------------------------------------------------------------------------


def compute_volume_profile(df: pd.DataFrame, lookback: int = 90, bins: int = 36) -> dict[str, Any]:
    """Approximate Volume Profile from OHLCV bars (explicitly NOT paid Level-2)."""
    if df is None or len(df) < 20:
        return {"poc": None, "vah": None, "val": None, "support_hvn": None, "resist_hvn": None}

    sub = df.tail(min(lookback, len(df)))
    lo = float(sub["low"].min())
    hi = float(sub["high"].max())
    last_close = float(sub["close"].iloc[-1])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return {"poc": None, "vah": None, "val": None, "support_hvn": None, "resist_hvn": None}

    edges = np.linspace(lo, hi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = np.zeros(bins, dtype=float)

    lows = sub["low"].to_numpy(dtype=float)
    highs = sub["high"].to_numpy(dtype=float)
    vols = sub["volume"].to_numpy(dtype=float)

    for b_lo, b_hi, b_vol in zip(lows, highs, vols):
        if not np.isfinite(b_vol) or b_vol <= 0:
            continue
        mask = (edges[1:] >= b_lo) & (edges[:-1] <= b_hi)
        cnt = int(mask.sum())
        if cnt > 0:
            hist[mask] += b_vol / cnt

    total_vol = float(hist.sum())
    if total_vol <= 0:
        return {"poc": None, "vah": None, "val": None, "support_hvn": None, "resist_hvn": None}

    poc_idx = int(np.argmax(hist))
    poc = float(centers[poc_idx])

    # 70% Value Area expanding outwards from POC
    va_vol = hist[poc_idx]
    l_idx, r_idx = poc_idx, poc_idx
    target_vol = 0.70 * total_vol
    while va_vol < target_vol and (l_idx > 0 or r_idx < bins - 1):
        lv = hist[l_idx - 1] if l_idx > 0 else -1.0
        rv = hist[r_idx + 1] if r_idx < bins - 1 else -1.0
        if lv >= rv:
            l_idx -= 1
            va_vol += hist[l_idx]
        else:
            r_idx += 1
            va_vol += hist[r_idx]

    val = float(edges[l_idx])
    vah = float(edges[r_idx + 1])

    # Nearest High-Volume Node strictly below / above current close
    thresh = float(np.percentile(hist, 65))
    below_idx = [i for i in range(bins) if centers[i] < last_close * 0.992 and hist[i] >= thresh]
    above_idx = [i for i in range(bins) if centers[i] > last_close * 1.008 and hist[i] >= thresh]
    support_hvn = float(centers[below_idx[-1]]) if below_idx else val
    resist_hvn = float(centers[above_idx[0]]) if above_idx else vah

    # Overhead trapped supply ratio (% of 90d volume situated above current close)
    above_vol_pct = float(hist[centers > last_close * 1.01].sum() / total_vol)

    return {
        "poc": round(poc, 4),
        "vah": round(vah, 4),
        "val": round(val, 4),
        "support_hvn": round(support_hvn, 4),
        "resist_hvn": round(resist_hvn, 4),
        "overhead_supply_pct": round(above_vol_pct, 3),
    }


# ---------------------------------------------------------------------------
# 6. SMC Market Structure, Order Blocks, FVG, Spring/Sweep & MACD Platform Support
# ---------------------------------------------------------------------------


def compute_smc_and_structure(df: pd.DataFrame) -> dict[str, Any]:
    """Extract causal Smart Money Concepts structure, Order Blocks, FVG, Spring & MACD platform."""
    n = len(df)
    if n < 40:
        return {
            "structure": "INSUFFICIENT_DATA",
            "last_swing_high": None,
            "last_swing_low": None,
            "bull_ob_zone": None,
            "bull_fvg_zone": None,
            "macd_platform_support": None,
            "liquidity_sweep_bull": False,
        }

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    atr14 = compute_atr(df, 14).to_numpy(dtype=float)

    # Causal 3-bar fractal pivots (only confirmed up to n-4)
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    start_i = max(3, n - 120)
    for i in range(start_i, n - 3):
        if high[i] == np.max(high[i - 3 : i + 4]) and high[i] > high[i - 1] and high[i] >= high[i + 1]:
            swing_highs.append((i, float(high[i])))
        if low[i] == np.min(low[i - 3 : i + 4]) and low[i] < low[i - 1] and low[i] <= low[i + 1]:
            swing_lows.append((i, float(low[i])))

    last_sh = swing_highs[-1][1] if swing_highs else float(np.max(high[-20:]))
    prev_sh = swing_highs[-2][1] if len(swing_highs) >= 2 else last_sh
    last_sl = swing_lows[-1][1] if swing_lows else float(np.min(low[-20:]))
    prev_sl = swing_lows[-2][1] if len(swing_lows) >= 2 else last_sl

    curr_close = float(close[-1])
    if curr_close > last_sh and last_sl >= prev_sl * 0.99:
        structure = "BULL_BOS"
    elif curr_close > last_sh and last_sl < prev_sl:
        structure = "BULL_CHOCH"
    elif curr_close < last_sl and last_sh <= prev_sh * 1.01:
        structure = "BEAR_BOS"
    elif curr_close < last_sl and last_sh > prev_sh:
        structure = "BEAR_CHOCH"
    elif last_sh > prev_sh and last_sl > prev_sl:
        structure = "BULL_HH_HL"
    elif last_sh < prev_sh and last_sl < prev_sl:
        structure = "BEAR_LH_LL"
    else:
        structure = "RANGE_CONSOLIDATION"

    # Most recent Bullish Order Block below current price (down candle right before impulsive up leg)
    bull_ob_zone = None
    for i in range(n - 3, max(10, n - 65), -1):
        if close[i] < open_[i]:
            move_up = np.max(close[i + 1 : min(n, i + 4)]) - close[i]
            cur_atr = atr14[i] if np.isfinite(atr14[i]) and atr14[i] > 0 else (high[i] - low[i])
            if cur_atr > 0 and move_up >= 1.5 * cur_atr and low[i] < curr_close:
                # Make sure OB hasn't been decisively broken downward since formation
                if np.min(close[i + 1 :]) >= low[i] * 0.985:
                    bull_ob_zone = (round(float(low[i]), 4), round(float(open_[i]), 4))
                    break

    # Most recent unfilled Bullish FVG below current price
    bull_fvg_zone = None
    for i in range(n - 1, max(5, n - 45), -1):
        if low[i] > high[i - 2] and high[i - 2] < curr_close:
            gap_lo, gap_hi = float(high[i - 2]), float(low[i])
            # Unfilled if subsequent lows haven't closed below gap_lo
            if i == n - 1 or np.min(close[i + 1 :]) >= gap_lo:
                bull_fvg_zone = (round(gap_lo, 4), round(gap_hi, 4))
                break

    # Pirateradio MACD(12,26,9) red-histogram bearish-bar max open platform support
    _, _, macd12_hist = compute_macd(df["close"].astype(float), fast=12, slow=26, signal=9)
    macd_platform_support = None
    h_arr = macd12_hist.to_numpy(dtype=float)
    # Find most recent completed or active red-histogram block in last 80 bars
    red_opens: list[float] = []
    in_block = False
    for i in range(n - 1, max(0, n - 80), -1):
        if np.isfinite(h_arr[i]) and h_arr[i] > 0:
            in_block = True
            if close[i] < open_[i] and open_[i] <= curr_close * 1.03:
                red_opens.append(float(open_[i]))
        elif in_block:
            if red_opens:
                break
            in_block = False
    if red_opens:
        macd_platform_support = round(max(red_opens), 4)

    # Causal Liquidity Sweep / Wyckoff Spring in last 3 bars:
    # Low pierced prior 20-bar low (or swing low) while close snapped back above prior low & upper half of bar
    liquidity_sweep_bull = False
    for k in range(1, 4):
        idx = n - k
        if idx < 25:
            continue
        prior_lo20 = float(np.min(low[idx - 20 : idx]))
        bar_rng = high[idx] - low[idx]
        close_pos = (close[idx] - low[idx]) / bar_rng if bar_rng > 0 else 0.5
        avg_v20 = float(np.mean(vol[idx - 20 : idx]))
        if (
            low[idx] < prior_lo20 * 1.002
            and close[idx] > prior_lo20 * 1.001
            and close_pos >= 0.55
            and (avg_v20 > 0 and vol[idx] >= 0.9 * avg_v20)
        ):
            liquidity_sweep_bull = True
            break

    return {
        "structure": structure,
        "last_swing_high": round(last_sh, 4),
        "last_swing_low": round(last_sl, 4),
        "bull_ob_zone": bull_ob_zone,
        "bull_fvg_zone": bull_fvg_zone,
        "macd_platform_support": macd_platform_support,
        "liquidity_sweep_bull": liquidity_sweep_bull,
    }


# ---------------------------------------------------------------------------
# 7. RRG Relative Rotation Graph (Sector Strength & Rotation Quadrant)
# ---------------------------------------------------------------------------


def compute_rrg_quadrant(sector_close: pd.Series, bench_close: pd.Series) -> dict[str, Any]:
    """Compute JdK-inspired RS-Ratio and RS-Momentum for sector rotation."""
    df = pd.DataFrame({"sec": sector_close.astype(float), "ben": bench_close.astype(float)}).dropna()
    if len(df) < 70:
        return {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}

    rs = 100.0 * df["sec"] / df["ben"].replace(0.0, np.nan)
    rs_ema10 = rs.ewm(span=10, adjust=False).mean()
    rs_mean = rs_ema10.rolling(50, min_periods=30).mean()
    rs_std = rs_ema10.rolling(50, min_periods=30).std().replace(0.0, np.nan)
    rs_ratio = 100.0 + ((rs_ema10 - rs_mean) / rs_std) * 2.5

    roc = rs_ratio - rs_ratio.shift(10)
    roc_mean = roc.rolling(30, min_periods=15).mean()
    roc_std = roc.rolling(30, min_periods=15).std().replace(0.0, np.nan)
    rs_mom = 100.0 + ((roc - roc_mean) / roc_std) * 2.5

    r_val = float(rs_ratio.iloc[-1]) if np.isfinite(rs_ratio.iloc[-1]) else 100.0
    m_val = float(rs_mom.iloc[-1]) if np.isfinite(rs_mom.iloc[-1]) else 100.0

    if r_val >= 100.0 and m_val >= 100.0:
        quad = "LEADING"
    elif r_val < 100.0 and m_val >= 100.0:
        quad = "IMPROVING"
    elif r_val >= 100.0 and m_val < 100.0:
        quad = "WEAKENING"
    else:
        quad = "LAGGING"

    return {"rs_ratio": round(r_val, 2), "rs_momentum": round(m_val, 2), "quadrant": quad}


# ---------------------------------------------------------------------------
# 8. Market Regime Engine (US & CN Weather Switch)
# ---------------------------------------------------------------------------


def assess_market_regime(
    market: str,
    bench_df: pd.DataFrame,
    breadth_above_bbi: float,
    breadth_above_ma50: float,
    macro_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize macro, benchmark trend, and breadth into RISK_ON / SELECTIVE / DEFENSIVE."""
    macro_info = macro_info or {}
    if bench_df is None or len(bench_df) < 60:
        return {
            "market": market,
            "regime": "SELECTIVE",
            "score": 50.0,
            "summary": "基准行情不足，按谨慎精选模式运行",
            "details": {},
        }

    close = bench_df["close"].astype(float)
    px = float(close.iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else ma50
    bbi = float(compute_bbi(close).iloc[-1])
    ret20 = float(close.pct_change(20).iloc[-1])

    score = 50.0
    notes: list[str] = []

    if px > ma200:
        score += 12
    else:
        score -= 15
        notes.append("大盘位于年线下方")

    if px > ma50 and ma20 >= ma50 * 0.99:
        score += 12
    elif px < ma50:
        score -= 12
        notes.append("大盘跌破50日线")

    if px > bbi:
        score += 8
    else:
        score -= 8
        notes.append("短线跌破BBI")

    # Breadth contribution
    if breadth_above_ma50 >= 0.58:
        score += 12
    elif breadth_above_ma50 <= 0.35:
        score -= 14
        notes.append(f"市场广度偏弱(仅{breadth_above_ma50:.0%}站上MA50)")

    if breadth_above_bbi >= 0.55:
        score += 6
    elif breadth_above_bbi <= 0.35:
        score -= 6

    # US-specific macro stress (VIX + term structure + credit)
    vix = macro_info.get("vix")
    vix_ratio = macro_info.get("vix_vix3m")
    hyg_ief_trend = macro_info.get("hyg_ief_above_ma50")
    if vix is not None:
        if vix >= 28:
            score -= 18
            notes.append(f"VIX恐慌高位({vix:.1f})")
        elif vix >= 22:
            score -= 8
            notes.append(f"VIX偏高({vix:.1f})")
        elif vix <= 16:
            score += 6
    if vix_ratio is not None:
        if vix_ratio >= 1.05:
            score -= 16
            notes.append(f"VIX深度倒挂熔断({vix_ratio:.2f}>=1.05)")
        elif vix_ratio >= 1.00:
            score -= 10
            notes.append(f"VIX期限倒挂警戒({vix_ratio:.2f}>=1.00)")
    if hyg_ief_trend is False:
        score -= 8
        notes.append("高收益信用利差走弱")

    # CN-native weather regime: Liquidity (turnover vs 20d avg) + Multi-style divergence + Short-term sentiment freeze
    cn_amt_ratio = macro_info.get("cn_amt_ratio")
    cn_style_bbi = macro_info.get("cn_style_above_bbi_count")
    cn_style_total = macro_info.get("cn_style_total")
    cn_dom_style = macro_info.get("cn_dominant_style")
    cn_sentiment = macro_info.get("cn_sentiment") if isinstance(macro_info.get("cn_sentiment"), dict) else None
    cn_sentiment_freeze = False
    cn_track_mode: str | None = None

    if str(market).upper() == "CN":
        # 1) Correct single-CSI300 lag distortion when multi-style indices + breadth are healthy
        if (
            px < ma50
            and cn_style_bbi is not None
            and cn_style_total
            and int(cn_style_bbi) >= 3
            and breadth_above_bbi >= 0.55
            and (cn_amt_ratio is None or float(cn_amt_ratio) >= 0.90)
        ):
            style_lift = 22 if int(cn_style_bbi) >= 4 else 16
            score += style_lift
            if int(cn_style_bbi) >= 4 and breadth_above_bbi >= 0.60 and (cn_amt_ratio is None or float(cn_amt_ratio) >= 0.95):
                score = max(score, 50.0)
            notes.append(f"多风格指数共振偏强({int(cn_style_bbi)}/{int(cn_style_total)}站上BBI，修正单沪深300偏弱失真)")
        elif cn_style_bbi is not None and cn_style_total and int(cn_style_bbi) == 0 and breadth_above_bbi < 0.35:
            score -= 8
            notes.append("五大宽基风格全线跌破BBI")

        # 2) Market turnover liquidity factor (empirically proven: <0.88x shrinking liq OOS PF=0.94)
        if cn_amt_ratio is not None:
            ar = float(cn_amt_ratio)
            if ar < 0.85:
                score -= 14
                notes.append(f"两市显著缩量({ar:.2f}x 20日均额，突破易诱多，切防守/红利轨)")
            elif ar < 0.90:
                score -= 8
                notes.append(f"两市偏缩量({ar:.2f}x 20日均额，收缩进攻预算)")
            elif ar >= 1.08 and breadth_above_bbi >= 0.50:
                score += 6
                notes.append(f"两市放量承接({ar:.2f}x 20日均额)")

        # 3) Live short-term sentiment thermometer (limit-up/down, broken rate, prev-ZT premium)
        if cn_sentiment and cn_sentiment.get("available"):
            zt_c = int(cn_sentiment.get("zt_count") or 0)
            dt_c = int(cn_sentiment.get("dt_count") or 0)
            zb_r = float(cn_sentiment.get("zb_rate_pct") or 0.0)
            prev_zt = cn_sentiment.get("prev_zt_avg_chg_pct")
            prev_zt_v = float(prev_zt) if prev_zt is not None else None
            if (prev_zt_v is not None and prev_zt_v <= -1.5) or (dt_c >= 25 and dt_c >= zt_c):
                cn_sentiment_freeze = True
                score -= 18
                pz_txt = f"昨涨停今均{prev_zt_v:+.2f}%、" if prev_zt_v is not None else ""
                notes.append(f"短线情绪冰点({pz_txt}涨停{zt_c}/跌停{dt_c}，冻结追高突破、切防守轨)")
            elif zb_r >= 45.0 or (prev_zt_v is not None and prev_zt_v <= -0.5) or dt_c >= 20:
                score -= 9
                notes.append(f"短线接力分歧偏大(炸板率{zb_r:.0f}%、涨停{zt_c}/跌停{dt_c})")
            elif prev_zt_v is not None and prev_zt_v >= 1.5 and zt_c >= 50 and dt_c <= 8:
                score += 6
                notes.append(f"短线赚钱效应活跃(昨涨停今均{prev_zt_v:+.2f}%、涨停{zt_c})")

        if macro_info.get("cn_bond_gold_risk_off"):
            score -= 6
            notes.append("国债与黄金同步跑赢权益(避险偏好上升)")

    score = float(np.clip(score, 0.0, 100.0))
    if str(market).upper() == "CN" and cn_sentiment_freeze:
        score = min(score, 40.0)

    if score >= 65.0:
        regime = "RISK_ON"
        summary = "顺风进攻：大盘趋势与市场广度共振偏强，适合聚焦领涨突破与回踩主升。"
    elif score >= 42.0:
        regime = "SELECTIVE"
        summary = "结构震荡：指数分化或短线承压，严禁追高，仅精选高赔率回踩与强催化龙头。"
    else:
        regime = "DEFENSIVE"
        summary = "逆风防守：大盘与广度转弱，进攻策略大幅收紧，优先防守资产（债/金/高股息）或空仓等待。"

    if str(market).upper() == "CN":
        liq_shrink = cn_amt_ratio is not None and float(cn_amt_ratio) < 0.90
        if regime == "DEFENSIVE" or cn_sentiment_freeze or liq_shrink:
            cn_track_mode = "DEFENSIVE_SHELTER"
            summary = "A股防守/缩量冰点期：冻结右侧追高与高波题材，优先红利低波/国债/黄金底仓轨，或留足现金待放量修复。"
        elif regime == "RISK_ON":
            cn_track_mode = "OFFENSE_MAINLINE"
            summary = f"A股顺风主线期（{cn_dom_style or '多风格共振'}）：聚焦未拥挤强势主线、低换手热度与现金流业绩加速龙头。"
        else:
            cn_track_mode = "BALANCED_SELECTIVE"
            summary = f"A股结构分化期（{cn_dom_style or '风格轮动'}）：双轨并行，严防板块拥挤与追高，聚焦未拥挤主线回踩 + 红利底仓。"

    details_out: dict[str, Any] = {
        "bench_close": round(px, 3),
        "bench_ma20": round(ma20, 3),
        "bench_ma50": round(ma50, 3),
        "bench_ma200": round(ma200, 3),
        "bench_ret20_pct": round(ret20 * 100.0, 2),
        "breadth_above_bbi_pct": round(breadth_above_bbi * 100.0, 1),
        "breadth_above_ma50_pct": round(breadth_above_ma50 * 100.0, 1),
        "vix": round(float(vix), 2) if vix is not None else None,
        "vix_vix3m": round(float(vix_ratio), 3) if vix_ratio is not None else None,
        "hyg_ief_above_ma50": hyg_ief_trend if isinstance(hyg_ief_trend, bool) else None,
    }
    if str(market).upper() == "CN":
        details_out.update(
            {
                "cn_amt_ratio": round(float(cn_amt_ratio), 3) if cn_amt_ratio is not None else None,
                "cn_total_turnover_yi": macro_info.get("cn_total_turnover_yi") or macro_info.get("cn_universe_amt_yi"),
                "cn_dominant_style": cn_dom_style,
                "cn_style_above_bbi_count": cn_style_bbi,
                "cn_style_above_ma20_count": macro_info.get("cn_style_above_ma20_count"),
                "cn_style_total": cn_style_total,
                "cn_style_scores": macro_info.get("cn_style_scores"),
                "cn_sentiment": cn_sentiment,
                "cn_sentiment_freeze": cn_sentiment_freeze,
                "cn_track_mode": cn_track_mode,
                "cn_bond_gold_risk_off": macro_info.get("cn_bond_gold_risk_off"),
            }
        )

    return {
        "market": market,
        "regime": regime,
        "score": round(score, 1),
        "summary": summary,
        "notes": notes,
        "details": details_out,
    }


# ---------------------------------------------------------------------------
# 8b. Wave 3 Causal Technical Execution Modules (#27 ADX, #25 Ratchet/Supertrend, #24 Donchian)
# ---------------------------------------------------------------------------


def compute_wilder_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """#27 Strictly causal Wilder-smoothed ADX(14), +DI(14), and -DI(14)."""
    high = df["high"].astype(float).to_numpy()
    low = df["low"].astype(float).to_numpy()
    close = df["close"].astype(float).to_numpy()
    n = len(close)
    adx_arr = np.full(n, np.nan, dtype=float)
    pdi_arr = np.full(n, np.nan, dtype=float)
    mdi_arr = np.full(n, np.nan, dtype=float)
    if n < period * 2 + 2:
        return pd.DataFrame({"adx14": adx_arr, "plus_di14": pdi_arr, "minus_di14": mdi_arr}, index=df.index)

    tr = np.zeros(n, dtype=float)
    pdm = np.zeros(n, dtype=float)
    mdm = np.zeros(n, dtype=float)
    for i in range(1, n):
        if not (np.isfinite(high[i]) and np.isfinite(low[i]) and np.isfinite(close[i]) and np.isfinite(close[i - 1]) and np.isfinite(high[i - 1]) and np.isfinite(low[i - 1])):
            continue
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        pdm[i] = up if (up > dn and up > 0.0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0.0) else 0.0
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr_w = float(np.sum(tr[1 : period + 1]))
    pdm_w = float(np.sum(pdm[1 : period + 1]))
    mdm_w = float(np.sum(mdm[1 : period + 1]))
    dx = np.full(n, np.nan, dtype=float)
    for i in range(period + 1, n):
        atr_w = atr_w - (atr_w / period) + tr[i]
        pdm_w = pdm_w - (pdm_w / period) + pdm[i]
        mdm_w = mdm_w - (mdm_w / period) + mdm[i]
        if atr_w > 1e-12:
            pdi = 100.0 * pdm_w / atr_w
            mdi = 100.0 * mdm_w / atr_w
            pdi_arr[i] = pdi
            mdi_arr[i] = mdi
            s_di = pdi + mdi
            dx[i] = 100.0 * abs(pdi - mdi) / s_di if s_di > 1e-12 else 0.0

    # Seed ADX from the first period finite DX values (prevents early suspended/flat bars from deadlocking ADX)
    seed_buf: list[float] = []
    adx_val: float | None = None
    for i in range(period + 1, n):
        if not np.isfinite(dx[i]):
            continue
        if adx_val is None:
            seed_buf.append(float(dx[i]))
            if len(seed_buf) == period:
                adx_val = float(np.mean(seed_buf))
                adx_arr[i] = adx_val
        else:
            adx_val = ((adx_val * (period - 1)) + float(dx[i])) / period
            adx_arr[i] = adx_val

    return pd.DataFrame({"adx14": adx_arr, "plus_di14": pdi_arr, "minus_di14": mdi_arr}, index=df.index)


def compute_ratchet_chandelier_and_supertrend(
    df: pd.DataFrame,
    *,
    chand_period: int = 22,
    chand_mult: float = 2.8,
    st_period: int = 10,
    st_mult: float = 3.0,
    precomputed_tr: pd.Series | None = None,
    precomputed_atr14: pd.Series | None = None,
) -> pd.DataFrame:
    """#25 Strictly causal One-Way Ratchet Chandelier Exit & Wilder-ATR Supertrend."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    n = len(close)
    c_arr = close.to_numpy(dtype=float)
    h_arr = high.to_numpy(dtype=float)
    l_arr = low.to_numpy(dtype=float)

    if precomputed_tr is None:
        prev_c = close.shift(1)
        tr_arr = np.maximum(
            (high - low).to_numpy(dtype=float),
            np.maximum(
                np.abs((high - prev_c).to_numpy(dtype=float)),
                np.abs((low - prev_c).to_numpy(dtype=float)),
            ),
        )
        tr = pd.Series(tr_arr, index=df.index)
    else:
        tr = precomputed_tr

    atr14_s = precomputed_atr14 if precomputed_atr14 is not None else tr.rolling(14, min_periods=14).mean()
    raw_chand = (high.rolling(chand_period, min_periods=14).max() - chand_mult * atr14_s).to_numpy(dtype=float)
    ratchet = np.full(n, np.nan, dtype=float)
    for i in range(n):
        rc = raw_chand[i]
        if not np.isfinite(rc):
            continue
        if i == 0 or not np.isfinite(ratchet[i - 1]):
            ratchet[i] = rc
        elif c_arr[i - 1] >= ratchet[i - 1]:
            # Strictly monotone upward ratchet while position/trend intact
            ratchet[i] = max(rc, ratchet[i - 1])
        else:
            # Trend broken on prior close -> reset to fresh chandelier anchor
            ratchet[i] = rc

    # Supertrend (Wilder ATR st_period, mult st_mult)
    st_atr = tr.ewm(alpha=1.0 / st_period, adjust=False, min_periods=st_period).mean().to_numpy(dtype=float)
    hl2 = 0.5 * (h_arr + l_arr)
    basic_ub = hl2 + st_mult * st_atr
    basic_lb = hl2 - st_mult * st_atr

    final_ub = np.full(n, np.nan, dtype=float)
    final_lb = np.full(n, np.nan, dtype=float)
    st_line = np.full(n, np.nan, dtype=float)
    st_bull = np.zeros(n, dtype=bool)
    for i in range(n):
        if not (np.isfinite(basic_ub[i]) and np.isfinite(basic_lb[i])):
            continue
        if i == 0 or not np.isfinite(final_ub[i - 1]):
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            st_bull[i] = c_arr[i] >= hl2[i]
            st_line[i] = final_lb[i] if st_bull[i] else final_ub[i]
            continue
        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i - 1] or c_arr[i - 1] > final_ub[i - 1]) else final_ub[i - 1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i - 1] or c_arr[i - 1] < final_lb[i - 1]) else final_lb[i - 1]
        if st_bull[i - 1]:
            st_bull[i] = c_arr[i] >= final_lb[i]
        else:
            st_bull[i] = c_arr[i] > final_ub[i]
        st_line[i] = final_lb[i] if st_bull[i] else final_ub[i]

    return pd.DataFrame(
        {
            "chandelier_ratchet_22": ratchet,
            "supertrend_10_3": st_line,
            "supertrend_bull": st_bull,
        },
        index=df.index,
    )


def compute_donchian_channels(df: pd.DataFrame) -> pd.DataFrame:
    """#24 Strictly t-1 lagged Donchian 20D/55D breakout anchors & 10D/20D trailing exit lines."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    d_hi20 = high.shift(1).rolling(20, min_periods=15).max()
    d_hi55 = high.shift(1).rolling(55, min_periods=35).max()
    d_lo10 = low.shift(1).rolling(10, min_periods=8).min()
    d_lo20 = low.shift(1).rolling(20, min_periods=15).min()

    return pd.DataFrame(
        {
            "donchian_hi20": d_hi20,
            "donchian_hi55": d_hi55,
            "donchian_lo10": d_lo10,
            "donchian_lo20": d_lo20,
            "donchian_break20": (close > d_hi20).fillna(False),
            "donchian_break55": (close > d_hi55).fillna(False),
            "donchian_exit10": (close < d_lo10).fillna(False),
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# 9. Unified Feature Frame Builder (Fast Vectorized per-symbol Snapshot + History)
# ---------------------------------------------------------------------------


def build_symbol_feature_frame(df: pd.DataFrame, bench_close: pd.Series | None = None) -> pd.DataFrame:
    """Compute full causal daily feature frame for both historical calibration and live scoring."""
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    out["open"] = df["open"].astype(float)
    out["high"] = df["high"].astype(float)
    out["low"] = df["low"].astype(float)
    out["close"] = close
    out["raw_close"] = df["raw_close"].astype(float) if "raw_close" in df.columns else close
    out["volume"] = vol
    out["amount"] = df["amount"].astype(float) if "amount" in df.columns else (close * vol)
    out["amount_ma20"] = out["amount"].rolling(20, min_periods=10).mean()

    # Classic pirateradio indicators (as foundation)
    out["bbi"] = compute_bbi(close)
    out["bbi_slope"] = out["bbi"] - out["bbi"].shift(3)
    out["ema5"] = compute_ema(close, 5)
    out["ema10"] = compute_ema(close, 10)
    out["ema20"] = compute_ema(close, 20)
    out["ema50"] = compute_ema(close, 50)
    out["ema120"] = compute_ema(close, 120)
    out["ma200"] = close.rolling(200, min_periods=100).mean()
    out["ma200_slope20"] = out["ma200"] - out["ma200"].shift(20)
    high252 = out["high"].rolling(252, min_periods=60).max()
    low252 = out["low"].rolling(252, min_periods=60).min()
    out["high252"] = high252
    out["dist_high252"] = (close - high252) / high252.replace(0.0, np.nan)
    out["from_low252"] = (close - low252) / low252.replace(0.0, np.nan)
    dif, dea, hist = compute_macd(close, fast=5, slow=15, signal=5)
    out["macd_dif"] = dif
    out["macd_dea"] = dea
    out["macd_hist"] = hist
    out["vr"] = compute_vr(close, vol, window=26)
    out["rsi14"] = compute_rsi(close, 14)
    out["rsi2"] = compute_rsi(close, 2)
    out["ret_1d"] = close.pct_change(1)
    out["ret_5d"] = close.pct_change(5)
    out["ret_20d"] = close.pct_change(20)
    out["ret_60d"] = close.pct_change(60)
    out["ret_120d"] = close.pct_change(120)

    # Upgraded institutional indicators
    slope, r2, clenow = compute_clenow_momentum(close, window=90)
    out["clenow_slope"] = slope
    out["clenow_r2"] = r2
    out["clenow_score"] = clenow

    # Precompute shared True Range & ATR14 once across VCP, Chandelier and Supertrend
    prev_c_shared = close.shift(1)
    tr_shared = pd.Series(
        np.maximum(
            (out["high"] - out["low"]).to_numpy(dtype=float),
            np.maximum(
                np.abs((out["high"] - prev_c_shared).to_numpy(dtype=float)),
                np.abs((out["low"] - prev_c_shared).to_numpy(dtype=float)),
            ),
        ),
        index=df.index,
    )
    atr14_shared = tr_shared.rolling(14, min_periods=14).mean()

    vcp_df = compute_vcp_squeeze_metrics(
        df,
        precomputed_tr=tr_shared,
        precomputed_atr14=atr14_shared,
        precomputed_ema20=out["ema20"],
    )
    flow_df = compute_institutional_flow_and_veto(
        df,
        precomputed_bbi=out["bbi"],
        precomputed_bbi_slope=out["bbi_slope"],
        precomputed_ret_1d=out["ret_1d"],
        precomputed_ret_5d=out["ret_5d"],
        precomputed_macd=(dif, dea, hist),
    )
    out = pd.concat([out, vcp_df, flow_df], axis=1)

    if bench_close is not None and not bench_close.empty:
        rm = compute_residual_momentum(close, bench_close, window=60)
        out["beta60"] = rm["beta"]
        out["resid_ir60"] = rm["resid_ir"]
        out["resid_cum60"] = rm["resid_cum"]
        out["rs_excess60"] = rm["rs_excess"]
        out["rs_line_pos60"] = rm["rs_line_pos60"]
        out["rs_new_high_60"] = rm["rs_new_high_60"]
        out["down_mkt_resilience"] = rm["down_mkt_resilience"]
    else:
        out["beta60"] = np.nan
        out["resid_ir60"] = np.nan
        out["resid_cum60"] = np.nan
        out["rs_excess60"] = np.nan
        out["rs_line_pos60"] = np.nan
        out["rs_new_high_60"] = False
        out["down_mkt_resilience"] = np.nan

    # Chandelier Exit trailing reference (22d high - 2.8 * ATR14) + Wave 3 causal execution features
    out["chandelier_22"] = out["high"].rolling(22, min_periods=14).max() - 2.8 * out["atr14"]
    adx_df = compute_wilder_adx(df, period=14)
    stop_df = compute_ratchet_chandelier_and_supertrend(
        df,
        precomputed_tr=tr_shared,
        precomputed_atr14=atr14_shared,
    )
    donch_df = compute_donchian_channels(df)
    out = pd.concat([out, adx_df, stop_df, donch_df], axis=1)
    return out


def classify_market_stage(row: pd.Series, smc: dict[str, Any]) -> dict[str, Any]:
    """Classify Weinstein / Minervini Stage 1-4 strictly from causal daily features & SMC structure."""
    def _num(col: str, default: float = np.nan) -> float:
        v = row.get(col, default)
        try:
            f = float(v)
            return f if np.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    close = _num("close")
    bbi = _num("bbi")
    ema20 = _num("ema20")
    ema50 = _num("ema50")
    ma200 = _num("ma200")
    ma200_slope = _num("ma200_slope20")
    dist_hi252 = _num("dist_high252")
    from_lo252 = _num("from_low252")
    pos60 = _num("pos60", 0.5)
    dist_days = _num("dist_days_10", 0.0)
    cmf20 = _num("cmf20", 0.0)
    fly_div = bool(row.get("fly_cmf_div", False))
    structure = str(smc.get("structure") or "RANGE_CONSOLIDATION")

    above_ma200 = (not np.isfinite(ma200)) or (close > ma200)
    ma200_rising_or_flat = (not np.isfinite(ma200_slope)) or (not np.isfinite(ma200)) or (ma200_slope >= -ma200 * 0.005)
    above_ema50 = np.isfinite(ema50) and close > ema50
    high_zone = (pos60 >= 0.65) or (np.isfinite(from_lo252) and from_lo252 >= 0.45)

    if high_zone and (
        dist_days >= 3
        or fly_div
        or structure == "BEAR_CHOCH"
        or (np.isfinite(ema20) and close < ema20 and cmf20 <= -0.05)
    ):
        return {
            "code": "STAGE_3_TOP",
            "label_cn": "三阶段·高位震荡派发",
            "short_cn": "三阶段高位",
            "tone": "warn",
            "note": "高位放量分歧或资金背离，警惕顶部派发与假突破",
        }

    if (
        (np.isfinite(ma200) and close < ma200 * 0.98 and (not np.isfinite(ma200_slope) or ma200_slope < 0) and not above_ema50)
        or (structure in {"BEAR_BOS", "BEAR_LH_LL"} and not above_ema50 and np.isfinite(bbi) and close < bbi)
        or (np.isfinite(dist_hi252) and dist_hi252 <= -0.35 and not above_ema50)
    ):
        return {
            "code": "STAGE_4_DOWNTREND",
            "label_cn": "四阶段·下跌通道",
            "short_cn": "四阶段下跌",
            "tone": "bad",
            "note": "均线空头压制或深幅回撤，反弹多为解套盘抛压，严禁左侧硬接",
        }

    if (
        above_ema50
        and above_ma200
        and ma200_rising_or_flat
        and (not np.isfinite(dist_hi252) or dist_hi252 >= -0.28)
        and structure not in {"BEAR_BOS", "BEAR_LH_LL"}
    ):
        return {
            "code": "STAGE_2_UPTREND",
            "label_cn": "二阶段·主升通道",
            "short_cn": "二阶段主升",
            "tone": "good",
            "note": "站稳中长期均线且年线走平向上，处于机构主导的趋势主升阶段",
        }

    return {
        "code": "STAGE_1_BASE",
        "label_cn": "一阶段·筑底修复",
        "short_cn": "一阶段筑底",
        "tone": "neutral",
        "note": "尚处底部构造或中继修复期，上方仍有筹码待消化，需量价右侧确认",
    }
