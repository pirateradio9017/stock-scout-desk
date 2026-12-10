"""Research Batch 02: Three orthogonal, regime-filtered strategies (fresh IDs, zero batch-01 reuse).

1. us_mtf_regime_pullback_v2: US 1d Trend + SPY Bull Regime aligned strictly (t-1 closed) onto 1h RSI(2) oversold pullback
2. us_rsi2_trend_reversion_v2: US 1d Macro Bull + SMA200 Uptrend + RSI(2) extreme oversold reversion to SMA5
3. cn_etf_regime_momentum_v2: CN Broad/Sector ETF Trend Momentum under CSI300 Regime (0 stamp duty, lot-friendly)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.data_engineer import align_higher_timeframe
from desk.indicators import compute_atr, compute_bbi, compute_macd, compute_rsi
from desk.models import StrategySpec


# ---------------------------------------------------------------------------
# Strategy 1 (Batch 02): US Multi-Timeframe (1d Regime -> 1h Oversold Pullback)
# ---------------------------------------------------------------------------
SPEC_US_MTF_PULLBACK_V2 = StrategySpec(
    strategy_id="us_mtf_regime_pullback_v2",
    name="US Multi-Timeframe (1d Bull Regime -> 1h RSI2 Pullback)",
    market="US",
    timeframe="1h",
    higher_timeframe="1d",
    counterparty_thesis=(
        "在日线中期上涨趋势且大盘(SPY)处于牛市Regime期间，盘中1h级别因短线流动性冲击或日内止损触发出现"
        "RSI(2)<=15急跌超卖，做市商与配置盘逢低承接推动1h价格向10小时均线均值回归。"
    ),
    invalidation_regime=(
        "宏观系统性突发黑天鹅导致SPY日线跌破趋势并伴随跨夜连续跳空低开，或1h交易滑点显著高于10 bps/边。"
    ),
    trial_count=3,
    params={
        "rsi_entry": 15.0,
        "exit_sma": 10,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_MTF",
)


def prepare_us_mtf_frames(
    frames_1h: dict[str, pd.DataFrame],
    frames_1d: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Attach strictly closed (t-1) daily trend & SPY bull regime onto 1h bars."""
    if "SPY" not in frames_1d:
        return {}
    spy_d = frames_1d["SPY"].sort_values("close_time").copy()
    spy_d["spy_bull"] = (spy_d["close"] > spy_d["close"].rolling(100, min_periods=50).mean()).astype(float)

    prepared: dict[str, pd.DataFrame] = {}
    for sym, df_1h in frames_1h.items():
        if sym not in frames_1d:
            continue
        df_1d = frames_1d[sym].sort_values("close_time").copy()
        df_1d["d_close"] = df_1d["close"]
        df_1d["d_sma50"] = df_1d["close"].rolling(50, min_periods=50).mean()

        aligned = align_higher_timeframe(df_1h, df_1d, high_cols=["d_close", "d_sma50"], prefix="htf_")
        aligned = align_higher_timeframe(aligned, spy_d, high_cols=["spy_bull"], prefix="mkt_")
        prepared[sym] = aligned
    return prepared


def signal_us_mtf_pullback(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Strictly causal 1h entry guided by t-1 closed 1d trend & SPY regime."""
    out = df.copy()
    close = out["close"]
    rsi2 = compute_rsi(close, window=2)
    sma_exit = close.rolling(int(params["exit_sma"]), min_periods=int(params["exit_sma"])).mean()
    atr = compute_atr(out, 14)

    daily_uptrend = (out["htf_d_close"] > out["htf_d_sma50"]) & (out["mkt_spy_bull"] == 1.0)
    oversold = rsi2 <= float(params["rsi_entry"])

    buy_cond = daily_uptrend & oversold & atr.notna() & sma_exit.notna()
    exit_cond = (close > sma_exit) | (~daily_uptrend)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out


# ---------------------------------------------------------------------------
# Strategy 2 (Batch 02): US Daily Macro-Filtered RSI(2) Short-Term Reversion
# ---------------------------------------------------------------------------
SPEC_US_RSI2_REVERSION_V2 = StrategySpec(
    strategy_id="us_rsi2_trend_reversion_v2",
    name="US 1d Macro-Filtered SMA200 + RSI(2) Short-Term Reversion",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "处于SMA200长期多头通道中的优质美股/ETF，在无长线趋势破坏下遭遇连续抛压(RSI(2)<=10)，"
        "被动止损盘与短线恐慌筹码交出流动性折价，机构配置盘在2-5个交易日内将其推回SMA5均衡区。"
    ),
    invalidation_regime=(
        "长熊切换期(SPY跌破200日线)或财报季跳空风险集中爆发导致单日缺口击穿2.5倍ATR止损。"
    ),
    trial_count=3,
    params={
        "rsi_entry": 10.0,
        "exit_sma": 5,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_REVERSION",
)


def prepare_us_daily_with_spy(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach same-day close SPY > SMA200 regime flag onto daily bars."""
    if "SPY" not in frames_1d:
        return {}
    spy = frames_1d["SPY"].sort_values("timestamp").copy()
    spy["spy_sma200"] = spy["close"].rolling(200, min_periods=120).mean()
    spy["spy_bull_200"] = (spy["close"] > spy["spy_sma200"]).astype(float)
    spy_reg = spy[["timestamp", "spy_bull_200"]]

    out_map: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        merged = pd.merge(df.sort_values("timestamp"), spy_reg, on="timestamp", how="inner").reset_index(drop=True)
        out_map[sym] = merged
    return out_map


def signal_us_rsi2_reversion(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Causal 1d RSI(2) oversold reversion inside SMA200 uptrend."""
    out = df.copy()
    close = out["close"]
    sma200 = close.rolling(200, min_periods=120).mean()
    sma_exit = close.rolling(int(params["exit_sma"]), min_periods=int(params["exit_sma"])).mean()
    rsi2 = compute_rsi(close, window=2)
    atr = compute_atr(out, 14)

    regime_ok = (close > sma200) & (out["spy_bull_200"] == 1.0)
    buy_cond = regime_ok & (rsi2 <= float(params["rsi_entry"])) & atr.notna() & sma_exit.notna()
    exit_cond = (close > sma_exit) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out


# ---------------------------------------------------------------------------
# Strategy 3 (Batch 02): CN ETF Regime-Filtered Momentum (Zero Stamp Duty)
# ---------------------------------------------------------------------------
SPEC_CN_ETF_MOMENTUM_V2 = StrategySpec(
    strategy_id="cn_etf_regime_momentum_v2",
    name="CN Liquid ETF CSI300-Regime Momentum + BBI (Zero Stamp Duty)",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股行业轮动显著且ETF免征5 bps卖出印花税，仅在沪深300ETF处于60日多头Regime时追随20日相对强势、"
        "站上BBI且MACD(5,15,5)多头的行业ETF，赚取公募/配置资金趋势抱团溢价并规避熊市回撤。"
    ),
    invalidation_regime=(
        "A股陷入高频电风扇式一日游极短轮动，或连续跳空低开导致T+1次日开盘止损滑点大幅放大。"
    ),
    trial_count=3,
    params={
        "roc_min": 0.03,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="CN_ETF_ROTATION",
)


def prepare_cn_etf_frames(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Filter strictly to liquid CN ETFs and attach CSI300 ETF (510300.SH) MA60 regime."""
    if "510300.SH" not in frames_1d:
        return {}
    hs300 = frames_1d["510300.SH"].sort_values("timestamp").copy()
    hs300["hs300_ma60"] = hs300["close"].rolling(60, min_periods=60).mean()
    hs300["cn_bull_regime"] = (hs300["close"] > hs300["hs300_ma60"]).astype(float)
    reg = hs300[["timestamp", "cn_bull_regime"]]

    etf_syms = {
        "510300.SH", "510500.SH", "159915.SZ", "512480.SH", "512010.SH",
        "512800.SH", "512660.SH", "515790.SH", "512690.SH", "512880.SH",
    }
    out_map: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if sym not in etf_syms:
            continue
        merged = pd.merge(df.sort_values("timestamp"), reg, on="timestamp", how="inner").reset_index(drop=True)
        out_map[sym] = merged
    return out_map


def signal_cn_etf_momentum(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Causal CN ETF trend momentum under CSI300 bull regime."""
    out = df.copy()
    close = out["close"]
    bbi = compute_bbi(close)
    ma20 = close.rolling(20, min_periods=20).mean()
    roc20 = close.pct_change(20)
    dif, dea, _ = compute_macd(close, 5, 15, 5)
    atr = compute_atr(out, 14)

    regime_ok = out["cn_bull_regime"] == 1.0
    trend_up = (close > bbi) & (close > ma20) & (roc20 >= float(params["roc_min"])) & (dif > dea) & (dif > 0)

    buy_cond = regime_ok & trend_up & atr.notna()
    exit_cond = (~regime_ok) | (close < ma20)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out
