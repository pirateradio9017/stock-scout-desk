"""Research Batch 03: Gate A In-Sample mechanisms designed from Batch 01/02 failure diagnostics.

1. us_deep_dip_trend_ema_v3: Triple bull regime (SPY>SMA200 & SMA50>SMA200 & stock>SMA200) + deep ATR dip + EMA10 reversion
2. us_lowvol_high_momentum_breakout_v3: Volatility compression + heavy-volume 50d breakout + causal ATR trailing stop
3. cn_etf_min_notional_dip_v3: CN liquid ETFs only (0 stamp duty, >=¥10k notional filter) under CSI300 bull regime dip recovery
4. cn_whitehorse_min_notional_dip_v3: Same structure across 35 CN liquid equities + ETFs with >=¥10k notional & Ice Veto gate
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_bbi, compute_ice_volume_veto, compute_macd, compute_rsi
from desk.models import StrategySpec


SPEC_US_DEEP_DIP_V3 = StrategySpec(
    strategy_id="us_deep_dip_trend_ema_v3",
    name="US Triple-Regime Bull + ATR Oversold Dip Reversion to EMA10",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在SPY中长期黄金交叉牛市且个股处于SMA200上升趋势时，短期连续抛售导致价格跌破EMA10至少1.5倍ATR且RSI(3)<=15，"
        "机构配置盘与流动性做市商吸收恐慌抛盘并推动价格回归EMA10。"
    ),
    invalidation_regime=(
        "突发宏观黑天鹅造成市场跳空跌破200日线且伴随连续缺口低开击穿3倍ATR止损。"
    ),
    trial_count=4,
    params={
        "rsi_entry": 15.0,
        "dip_atr_mult": 1.5,
        "stop_atr_mult": 3.0,
    },
    correlation_cluster="US_DIP",
)


SPEC_US_BREAKOUT_TRAIL_V3 = StrategySpec(
    strategy_id="us_lowvol_high_momentum_breakout_v3",
    name="US Volatility Compression + Volume 50d Breakout + ATR Trailing Stop",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "长期低波动盘整出清短线浮筹后，突发>=1.5倍均量阳线突破50日新高，迫使空头回补与踏空机构追买；"
        "通过ATR移动跟踪止损捕获趋势肥尾效应。"
    ),
    invalidation_regime=(
        "高波动无序宽幅震荡市导致突破频频假突破，引发移动止损连续被扫。"
    ),
    trial_count=4,
    params={
        "breakout_win": 50,
        "vol_mult": 1.5,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_MOMENTUM",
)


SPEC_CN_ETF_DIP_V3 = StrategySpec(
    strategy_id="cn_etf_min_notional_dip_v3",
    name="CN Liquid ETF CSI300-Bull Dip Reclaim (>=¥10k Notional, Zero Stamp Duty)",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在沪深300ETF中期多头(MA60>MA120且站上MA120)保护下，强势行业ETF短期急跌至BBI下方并收阳企稳时，"
        "免印花税且强制>=¥10,000名义仓位压低往返摩擦至<=20bps，赚取轮动资金回补收益。"
    ),
    invalidation_regime=(
        "系统性长熊阴跌与T+1隔夜连续跳空低开。"
    ),
    trial_count=4,
    params={
        "rsi_entry": 25.0,
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="CN_ETF_DIP",
)


SPEC_CN_WHITEHORSE_DIP_V3 = StrategySpec(
    strategy_id="cn_whitehorse_min_notional_dip_v3",
    name="CN Whitehorse + ETF Bull-Regime Dip Reclaim (Ice Veto + >=¥10k Notional)",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在A股大盘非熊市护航与量价否决门过滤下，高流动性龙头与ETF回踩MA20/BBI企稳收阳时，"
        "短线恐慌筹码出清且>=¥10,000仓位滤除低消佣金拖累。"
    ),
    invalidation_regime=(
        "A股全面流动性枯竭熊市或高价股频繁一字跌停导致T+1无法止损。"
    ),
    trial_count=4,
    params={
        "rsi_entry": 25.0,
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="CN_WH_DIP",
)


def prepare_us_triple_regime(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach strictly contemporaneous SPY triple bull flag (close>SMA200 & SMA50>SMA200)."""
    if "SPY" not in frames_1d:
        return {}
    spy = frames_1d["SPY"].sort_values("timestamp").copy()
    sma50 = spy["close"].rolling(50, min_periods=50).mean()
    sma200 = spy["close"].rolling(200, min_periods=120).mean()
    spy["spy_triple_bull"] = ((spy["close"] > sma200) & (sma50 > sma200)).astype(float)
    reg = spy[["timestamp", "spy_triple_bull"]]

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        merged = pd.merge(df.sort_values("timestamp"), reg, on="timestamp", how="inner").reset_index(drop=True)
        out[sym] = merged
    return out


def signal_us_deep_dip(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    sma200 = close.rolling(200, min_periods=120).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    rsi3 = compute_rsi(close, window=3)
    atr = compute_atr(out, 14)

    regime_ok = (close > sma200) & (out["spy_triple_bull"] == 1.0)
    deep_dip = (rsi3 <= float(params["rsi_entry"])) & (close <= ema10 - float(params["dip_atr_mult"]) * atr)

    buy_cond = regime_ok & deep_dip & atr.notna()
    exit_cond = (close >= ema10) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out


def signal_us_breakout_trail(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    high = out["high"]
    vol = out["volume"]

    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    atr_pct_med = atr_pct.rolling(60, min_periods=40).median()
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    prev_high_n = high.shift(1).rolling(int(params["breakout_win"]), min_periods=30).max()
    sma20 = close.rolling(20, min_periods=20).mean()
    dif, dea, _ = compute_macd(close, 5, 15, 5)

    compressed_recent = atr_pct.shift(1) <= atr_pct_med.shift(1) * 1.05
    breakout = (close > prev_high_n) & (close > open_) & (vol >= float(params["vol_mult"]) * vol_ma20)
    regime_ok = out["spy_triple_bull"] == 1.0

    buy_cond = regime_ok & compressed_recent & breakout & atr.notna()
    exit_cond = (close < sma20) & (dif < dea)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["trailing_stop_price"] = np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr)
    return out


def prepare_cn_regime_frames(frames_1d: dict[str, pd.DataFrame], etf_only: bool) -> dict[str, pd.DataFrame]:
    if "510300.SH" not in frames_1d:
        return {}
    hs300 = frames_1d["510300.SH"].sort_values("timestamp").copy()
    ma60 = hs300["close"].rolling(60, min_periods=60).mean()
    ma120 = hs300["close"].rolling(120, min_periods=90).mean()
    hs300["cn_regime_bull"] = ((hs300["close"] > ma120) & (ma60 > ma120)).astype(float)
    reg = hs300[["timestamp", "cn_regime_bull"]]

    etf_syms = {
        "510300.SH", "510500.SH", "159915.SZ", "512480.SH", "512010.SH",
        "512800.SH", "512660.SH", "515790.SH", "512690.SH", "512880.SH",
    }
    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if etf_only and sym not in etf_syms:
            continue
        merged = pd.merge(df.sort_values("timestamp"), reg, on="timestamp", how="inner").reset_index(drop=True)
        out[sym] = merged
    return out


def signal_cn_dip_reclaim(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    ma120 = close.rolling(120, min_periods=90).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    bbi = compute_bbi(close)
    rsi3 = compute_rsi(close, window=3)
    atr = compute_atr(out, 14)
    ice_veto = compute_ice_volume_veto(out)

    regime_ok = (out["cn_regime_bull"] == 1.0) & (close > ma120)
    dip_reclaim = (rsi3.shift(1) <= float(params["rsi_entry"])) & (close > open_) & (close <= bbi * 1.01)

    buy_cond = regime_ok & dip_reclaim & (~ice_veto) & atr.notna()
    exit_cond = (close >= ema10) | (close < ma120)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out
