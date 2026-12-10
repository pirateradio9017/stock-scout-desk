"""Strictly causal technical indicators aligned with pirateradio's trading system.

Every indicator uses only bar t and earlier (t-1, t-2, ...) data. Zero centering, zero future peeks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_bbi(close: pd.Series) -> pd.Series:
    """Bull and Bear Index: (MA3 + MA6 + MA12 + MA24) / 4."""
    ma3 = close.rolling(3, min_periods=3).mean()
    ma6 = close.rolling(6, min_periods=6).mean()
    ma12 = close.rolling(12, min_periods=12).mean()
    ma24 = close.rolling(24, min_periods=24).mean()
    return (ma3 + ma6 + ma12 + ma24) / 4.0


def compute_macd(
    close: pd.Series,
    fast: int = 5,
    slow: int = 15,
    signal: int = 5,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD(5, 15, 5) returning (DIF, DEA, HIST)."""
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = (dif - dea) * 2.0
    return dif, dea, hist


def compute_vr(close: pd.Series, volume: pd.Series, window: int = 26) -> pd.Series:
    """Volume Ratio (VR, 26-period): 100 * (AV + 0.5*FV) / (BV + 0.5*FV)."""
    prev_close = close.shift(1)
    up_vol = np.where(close > prev_close, volume, 0.0)
    dn_vol = np.where(close < prev_close, volume, 0.0)
    eq_vol = np.where(close == prev_close, volume, 0.0)

    av = pd.Series(up_vol, index=close.index).rolling(window, min_periods=window).sum()
    bv = pd.Series(dn_vol, index=close.index).rolling(window, min_periods=window).sum()
    fv = pd.Series(eq_vol, index=close.index).rolling(window, min_periods=window).sum()

    denom = (bv + 0.5 * fv).replace(0.0, np.nan)
    return 100.0 * (av + 0.5 * fv) / denom


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range (Wilder / SMA rolling) using only causal past bars."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def compute_ice_volume_veto(df: pd.DataFrame) -> pd.Series:
    """Volume-Price Veto Gate (量价最高否决门).

    Returns boolean Series where True means entry is VETOED due to toxic volume-price behavior:
    1. High-position heavy-volume bearish bar (高位放量大阴): close near/at 60d high zone & down >2.5% on >1.5x 20d vol
    2. Heavy-volume stagnation (放量滞涨): volume >= 1.6x 20d vol but net body gain < 0.8% and upper wick > body
    3. Weak-volume bounce below BBI (破位反抽 / 反弹无量): close <= BBI or close > open with vol < 0.7x 20d vol after drop
    """
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    vol_ratio = vol / vol_ma20.replace(0.0, np.nan)
    high_60 = high.rolling(60, min_periods=20).max()
    low_60 = low.rolling(60, min_periods=20).min()
    pos_60 = (close - low_60) / (high_60 - low_60).replace(0.0, np.nan)
    ret_1d = close.pct_change(1)
    bbi = compute_bbi(close)

    # 1. 高位放量大阴
    high_heavy_bear = (pos_60 >= 0.75) & (ret_1d <= -0.025) & (vol_ratio >= 1.5)
    # 2. 放量滞涨
    bar_range = (high - low).replace(0.0, np.nan)
    upper_wick = (high - np.maximum(open_, close)) / bar_range
    stagnation = (vol_ratio >= 1.6) & (ret_1d.abs() < 0.008) & (upper_wick >= 0.45)
    # 3. 破位反抽 / 反弹无量 (below downward BBI)
    bbi_slope = bbi - bbi.shift(3)
    broken_bounce = (close < bbi) & (bbi_slope < 0) & (vol_ratio < 0.85)

    return (high_heavy_bear | stagnation | broken_bounce).fillna(True)


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Strictly causal Wilder/EMA RSI using only bar t and earlier."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
