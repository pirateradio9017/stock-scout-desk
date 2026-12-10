"""Research Batch 05: Four orthogonal mechanisms targeting US pure-ETF, US smooth momentum, and CN low-friction edges.

1. us_etf_only_mean_reversion_v5: 26 US multi-asset ETFs ONLY (near-zero single-stock survivorship bias), own SMA200 trend + RSI(2) panic dip
2. us_smooth_momentum_breakout_v5: 129 US multi-asset Frog-in-the-Pan smooth momentum (60d IR top 20%) + 20d breakout + ATR trailing stop
3. cn_etf_oversold_reversion_v5: 16 CN liquid ETFs ONLY (0 stamp duty, >=¥10k notional) structural floor + RSI(2) T+1 panic reversion
4. cn_cs_lowvol_pullback_v5: 81 CN broad universe (incl. 21 delisted) low-vol (ATR<=2.5%) 60d RS leader pullback + Ice Veto
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_ice_volume_veto, compute_rsi
from desk.models import StrategySpec


SPEC_US_ETF_REVERSION_V5 = StrategySpec(
    strategy_id="us_etf_only_mean_reversion_v5",
    name="US 26-ETF Multi-Asset SMA200 + RSI(2) Dislocation Reversion",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "仅在26只高流动性美股宽基/行业/美债/黄金/大宗ETF池中运作(消除个股退市幸存者偏差)；"
        "当ETF自身处于200日长期多头且遭遇短期集中赎回或止损冲击(RSI(2)<=12且收盘低于EMA10至少0.7倍ATR)时，"
        "流动性提供方承接折价筹码并等待价格均值回归至EMA8。"
    ),
    invalidation_regime=(
        "跨资产系统性流动性危机(股债金同步跳空暴跌)导致同时击穿200日线与2.5倍ATR止损。"
    ),
    trial_count=4,
    params={
        "rsi_entry": 12.0,
        "dip_atr_mult": 0.70,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_ETF_REV",
)


SPEC_US_SMOOTH_MOM_V5 = StrategySpec(
    strategy_id="us_smooth_momentum_breakout_v5",
    name="US Multi-Asset Smooth Momentum (60d IR Top 20%) 20d Breakout",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "依据温水煮青蛙效应(Frog-in-the-Pan)，60日风险调整动量(收益/波动率信息比)排名前20%且波动率未失控的标的，"
        "市场对持续温和基本面改善反应不足；当其以阳线突破20日新高时，踏空机构与空头回补推动趋势延续。"
    ),
    invalidation_regime=(
        "宽幅无趋势拉锯市或动量因子突发剧烈反转导致20日突破频繁假突破止损。"
    ),
    trial_count=4,
    params={
        "cs_ir_min": 0.80,
        "breakout_win": 20,
        "vol_q_max": 0.75,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_SMOOTH_MOM",
)


SPEC_CN_ETF_REVERSION_V5 = StrategySpec(
    strategy_id="cn_etf_oversold_reversion_v5",
    name="CN 16-ETF Zero-Stamp-Duty RSI(2) Panic Reversion (>=¥10k Notional)",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股16只高流动性宽基/行业/红利/黄金ETF免征印花税，配合1.6倍ATR止损与>=¥10,000名义仓位将往返总成本压至~18 bps；"
        "在中期非弱势(站上MA120或60日截面动量位于前半区)背景下，T+1恐慌盘集中抛售引发RSI(2)<=15急跌，"
        "配置盘逢低回补推动价格修复至EMA5。"
    ),
    invalidation_regime=(
        "A股系统性熊市流动性冻结与连续跳空低开，导致T+1次日开盘止损滑点大幅扩大。"
    ),
    trial_count=4,
    params={
        "rsi_entry": 15.0,
        "dip_atr_mult": 0.80,
        "cs_roc60_min": 0.50,
        "stop_atr_mult": 1.6,
    },
    correlation_cluster="CN_ETF_REV",
)


SPEC_CN_LOWVOL_PULLBACK_V5 = StrategySpec(
    strategy_id="cn_cs_lowvol_pullback_v5",
    name="CN 81-Symbol Low-Volatility 60d RS Leader Pullback + Ice Veto",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股散户偏好高波动彩票题材股而低估低波稳健龙头(ATR/Close<=2.5%且60日截面相对强弱前35%、站稳MA120)；"
        "低波动特征天然使1.4倍ATR止损在¥250风险预算下买足>=¥8,000仓位(避开小单低消陷阱)，"
        "短线回踩(RSI(3)<=25且通过量价否决门)后赚取机构核心资产承接回补收益。"
    ),
    invalidation_regime=(
        "高股息/低波白马风格集体抱团瓦解，或A股长期单边阴跌导致MA120下方持续破位。"
    ),
    trial_count=4,
    params={
        "max_atr_pct": 0.025,
        "cs_rs_min": 0.65,
        "rsi_entry": 25.0,
        "dip_atr_mult": 0.40,
        "stop_atr_mult": 1.4,
    },
    correlation_cluster="CN_LOWVOL",
)


def prepare_us_etf_only_frames(frames_1d: dict[str, pd.DataFrame], etf_map: dict[str, bool]) -> dict[str, pd.DataFrame]:
    """Filter strictly to liquid US ETFs (eliminating single-stock delisting survivorship bias)."""
    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if etf_map.get(sym, False) and df is not None and not df.empty:
            out[sym] = df.sort_values("timestamp").reset_index(drop=True)
    return out


def signal_us_etf_reversion(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    sma200 = close.rolling(200, min_periods=120).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
    rsi2 = compute_rsi(close, window=2)
    atr = compute_atr(out, 14)

    buy_cond = (
        (close > sma200)
        & (rsi2 <= float(params["rsi_entry"]))
        & (close <= ema10 - float(params["dip_atr_mult"]) * atr)
        & atr.notna()
    )
    exit_cond = (close >= ema8) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = 100.0 - rsi2.fillna(50.0)
    return out


def prepare_us_smooth_mom_frames(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach strictly contemporaneous causal 60d Information Ratio (smooth momentum) cross-sectional percentile."""
    series_map = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        series_map[sym] = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]

    close_panel = pd.DataFrame(series_map).sort_index()
    ret1 = close_panel.pct_change(1, fill_method=None)
    roc60 = close_panel.pct_change(60, fill_method=None)
    vol60 = ret1.rolling(60, min_periods=40).std() * np.sqrt(60.0)
    ir60 = roc60 / vol60.replace(0.0, np.nan)
    cs_ir60_pct = ir60.rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        work = df.sort_values("timestamp").reset_index(drop=True).copy()
        work["cs_ir60_pct"] = work["timestamp"].map(cs_ir60_pct[sym])
        out[sym] = work
    return out


def signal_us_smooth_momentum(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    high = out["high"]

    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=120).mean()
    prev_high = high.shift(1).rolling(int(params["breakout_win"]), min_periods=15).max()
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    vol_cap = atr_pct.rolling(120, min_periods=60).quantile(float(params["vol_q_max"]))

    trend_ok = (close > sma50) & (sma50 > sma200) & (out["cs_ir60_pct"] >= float(params["cs_ir_min"]))
    breakout = (close > prev_high) & (close > open_) & (atr_pct <= vol_cap)

    buy_cond = trend_ok & breakout & atr.notna() & sma20.notna()
    exit_cond = close < sma20

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["trailing_stop_price"] = np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr)
    out["priority"] = out["cs_ir60_pct"].fillna(0.0)
    return out


def prepare_cn_etf_reversion_frames(
    frames_1d: dict[str, pd.DataFrame], etf_map: dict[str, bool]
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal 60d cross-sectional percentile rank across the 16 CN ETFs."""
    etf_series = {}
    for sym, df in frames_1d.items():
        if etf_map.get(sym, False) and df is not None and not df.empty:
            etf_series[sym] = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]

    close_panel = pd.DataFrame(etf_series).sort_index()
    roc60_panel = close_panel.pct_change(60, fill_method=None)
    cs_roc60_pct = roc60_panel.rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym in etf_series:
        work = frames_1d[sym].sort_values("timestamp").reset_index(drop=True).copy()
        work["cs_roc60_pct"] = work["timestamp"].map(cs_roc60_pct[sym])
        out[sym] = work
    return out


def signal_cn_etf_reversion(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ma120 = close.rolling(120, min_periods=80).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    ema5 = close.ewm(span=5, adjust=False, min_periods=5).mean()
    rsi2 = compute_rsi(close, window=2)
    atr = compute_atr(out, 14)

    floor_ok = (close > ma120) | (out["cs_roc60_pct"] >= float(params["cs_roc60_min"]))
    oversold = (rsi2 <= float(params["rsi_entry"])) & (close <= ema10 - float(params["dip_atr_mult"]) * atr)

    buy_cond = floor_ok & oversold & atr.notna() & ema5.notna()
    exit_cond = (close >= ema5) | (close < ma120 * 0.97)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = 100.0 - rsi2.fillna(50.0)
    return out


def prepare_cn_lowvol_frames(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach strictly contemporaneous causal 60d RS percentile across all 81 CN symbols (incl. 21 delisted)."""
    series_map = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        series_map[sym] = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]

    close_panel = pd.DataFrame(series_map).sort_index()
    roc60_panel = close_panel.pct_change(60, fill_method=None)
    cs_rs_pct = roc60_panel.rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        work = df.sort_values("timestamp").reset_index(drop=True).copy()
        work["cs_rs_pct"] = work["timestamp"].map(cs_rs_pct[sym])
        out[sym] = work
    return out


def signal_cn_lowvol_pullback(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ma120 = close.rolling(120, min_periods=80).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
    rsi3 = compute_rsi(close, window=3)
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    ice_veto = compute_ice_volume_veto(out)

    quality_ok = (
        (close > ma120)
        & (atr_pct <= float(params["max_atr_pct"]))
        & (out["cs_rs_pct"] >= float(params["cs_rs_min"]))
        & (~ice_veto)
    )
    dip = (rsi3 <= float(params["rsi_entry"])) & (close <= ema10 - float(params["dip_atr_mult"]) * atr)

    buy_cond = quality_ok & dip & atr.notna() & ema8.notna()
    exit_cond = (close >= ema8) | (close < ma120)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = out["cs_rs_pct"].fillna(0.0)
    return out
