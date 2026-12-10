"""Research Batch 04: Four fresh orthogonal mechanisms designed for 15y/130-US & 2014+/81-CN universes.

1. us_cs_leader_pullback_v4: Cross-sectional 60d relative-strength leaders (top 25%) + short-term oversold pullback in bull regime
2. us_bb_squeeze_regime_breakout_v4: Multi-asset Bollinger BandWidth causal 120d-Q25 compression + volume 20d Donchian breakout
3. cn_etf_cs_rotation_v4: CN 16-ETF cross-sectional 20d momentum top-3 rotation + BBI filter (0 stamp duty, >=¥10k notional)
4. cn_panic_reclaim_ice_v4: CN broad universe (81 symbols incl. 21 delisted) 3d panic selloff + volume-confirmed reclaim + Ice Veto
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_bbi, compute_ice_volume_veto, compute_macd, compute_rsi
from desk.models import StrategySpec


SPEC_US_CS_LEADER_PULLBACK_V4 = StrategySpec(
    strategy_id="us_cs_leader_pullback_v4",
    name="US Cross-Sectional 60d RS Leader Pullback Reversion",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在130只美股与ETF大池中，60日截面相对强弱排名前25%的领涨标的受机构基准配置资金持续买入；"
        "当其短期获利了结引发3日急跌(RSI(3)<=25且收盘跌破EMA10至少0.6倍ATR)时，短线止损盘交出流动性折价，"
        "随后在趋势未破(SMA200之上)的前提下向EMA10均值回补。"
    ),
    invalidation_regime=(
        "发生剧烈动量崩盘(Momentum Crash)或风格极端切换，导致高RS领涨股集体连续跳空低开并击穿200日线。"
    ),
    trial_count=4,
    params={
        "cs_pct_min": 0.75,
        "rsi_entry": 25.0,
        "dip_atr_mult": 0.6,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_CS_LEADER",
)


SPEC_US_BB_SQUEEZE_BREAKOUT_V4 = StrategySpec(
    strategy_id="us_bb_squeeze_regime_breakout_v4",
    name="US Multi-Asset Bollinger Squeeze + Volume 20d Breakout",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "覆盖股票、利率、黄金、商品与行业ETF的多资产池中，当20日布林带宽度收缩至过去120日因果分位25%以下时，"
        "期权做市商Gamma对冲与突破止损单密集堆积在20日区间外沿；随后放量(>=1.4x)阳线突破20日高点会迫使空头回补与被动追买。"
    ),
    invalidation_regime=(
        "低趋势延续性的宽幅拉锯震荡市，真假突破切换过快导致趋势跟踪移动止损频繁被扫。"
    ),
    trial_count=4,
    params={
        "breakout_win": 20,
        "squeeze_q": 0.25,
        "vol_mult": 1.4,
        "stop_atr_mult": 2.2,
    },
    correlation_cluster="US_SQUEEZE",
)


SPEC_CN_ETF_CS_ROTATION_V4 = StrategySpec(
    strategy_id="cn_etf_cs_rotation_v4",
    name="CN ETF Cross-Sectional Top-3 Momentum Rotation (0 Stamp Duty)",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股行业主题轮动效应显著，且ETF免征5 bps印花税并配合>=¥10,000名义仓位将单边佣金压至~5 bps；"
        "在沪深300ETF站上90日均线的非熊环境下，轮动买入20日截面动量排名前3、站稳BBI且MACD(5,15,5)多头的强势行业ETF，"
        "赚取公募与配置盘追逐主线的动量溢价。"
    ),
    invalidation_regime=(
        "A股陷入高频电风扇一日游行情，主线连续性低于T+1隔夜持有周期，导致频繁换手磨损。"
    ),
    trial_count=4,
    params={
        "top_k": 3,
        "exit_rank": 6,
        "roc_min": 0.015,
        "stop_atr_mult": 1.6,
    },
    correlation_cluster="CN_ETF_ROTATION",
)


SPEC_CN_PANIC_RECLAIM_ICE_V4 = StrategySpec(
    strategy_id="cn_panic_reclaim_ice_v4",
    name="CN Broad Universe 3d Panic Selloff + Ice-Veto Volume Reclaim",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在A股T+1制度下，个股与ETF在中期支撑(MA120之上或大盘非熊)遭遇3日急跌<=-4.5%后，"
        "散户恐慌割肉盘集中出清；次日出现放量(>=1.15x 20日均量)阳线收复且通过量价否决门检验时，"
        "短线承接盘赚取向EMA8修复的超跌回补收益(全额计提¥5最低佣金与印花税)。"
    ),
    invalidation_regime=(
        "全面熊市流动性枯竭或连续一字跌停导致T+1无法在次日开盘正常止损；低消¥5佣金占比过高吞噬小单收益。"
    ),
    trial_count=4,
    params={
        "drop_3d_max": -0.045,
        "vol_mult": 1.15,
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="CN_RECLAIM",
)


def prepare_us_batch04_frames(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach strictly contemporaneous SPY regime & causal cross-sectional 60d RS rank onto US daily bars."""
    if "SPY" not in frames_1d:
        return {}

    spy = frames_1d["SPY"].sort_values("timestamp").copy()
    spy_sma150 = spy["close"].rolling(150, min_periods=100).mean()
    spy["spy_bull_150"] = (spy["close"] > spy_sma150).astype(float)
    reg = spy[["timestamp", "spy_bull_150"]]

    # Build strictly contemporaneous close panel for causal date-by-date cross-sectional rank
    series_map = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        s = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        series_map[sym] = s
    close_panel = pd.DataFrame(series_map).sort_index()
    roc60_panel = close_panel.pct_change(60, fill_method=None)
    # Cross-sectional percentile rank on each date t ONLY (axis=1, zero lookahead)
    cs_rs_pct = roc60_panel.rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        work = df.sort_values("timestamp").copy()
        work["cs_rs_pct"] = work["timestamp"].map(cs_rs_pct[sym])
        merged = pd.merge(work, reg, on="timestamp", how="inner").reset_index(drop=True)
        out[sym] = merged
    return out


def signal_us_cs_leader_pullback(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    sma200 = close.rolling(200, min_periods=120).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    rsi3 = compute_rsi(close, window=3)
    atr = compute_atr(out, 14)

    regime_ok = (out["spy_bull_150"] == 1.0) & (close > sma200)
    leader_ok = out["cs_rs_pct"] >= float(params["cs_pct_min"])
    pullback = (rsi3 <= float(params["rsi_entry"])) & (close <= ema10 - float(params["dip_atr_mult"]) * atr)

    buy_cond = regime_ok & leader_ok & pullback & atr.notna()
    exit_cond = (close >= ema10) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out


def signal_us_bb_squeeze_breakout(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    high = out["high"]
    vol = out["volume"]

    ma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std()
    bb_width = (4.0 * std20) / ma20.replace(0.0, np.nan)
    bb_q = bb_width.rolling(120, min_periods=60).quantile(float(params["squeeze_q"]))

    prev_high = high.shift(1).rolling(int(params["breakout_win"]), min_periods=15).max()
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    atr = compute_atr(out, 14)

    # Prior 3 bars experienced squeeze compression; today breaks out cleanly on volume
    squeezed_recently = (bb_width.shift(1) <= bb_q.shift(1)) | (bb_width.shift(2) <= bb_q.shift(2))
    breakout = (close > prev_high) & (close > open_) & (vol >= float(params["vol_mult"]) * vol_ma20)

    buy_cond = squeezed_recently & breakout & atr.notna() & ema20.notna()
    exit_cond = close < ema20

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["trailing_stop_price"] = np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr)
    return out


def prepare_cn_etf_cs_frames(frames_1d: dict[str, pd.DataFrame], etf_map: dict[str, bool]) -> dict[str, pd.DataFrame]:
    """Build strictly contemporaneous 20d momentum ranks across CN ETFs + CSI300 MA90 regime."""
    if "510300.SH" not in frames_1d:
        return {}
    hs300 = frames_1d["510300.SH"].sort_values("timestamp").copy()
    hs300_ma90 = hs300["close"].rolling(90, min_periods=60).mean()
    hs300["cn_bull_90"] = (hs300["close"] > hs300_ma90).astype(float)
    reg = hs300[["timestamp", "cn_bull_90"]]

    etf_series = {}
    for sym, df in frames_1d.items():
        if etf_map.get(sym, False) and df is not None and not df.empty:
            etf_series[sym] = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]

    close_panel = pd.DataFrame(etf_series).sort_index()
    roc20_panel = close_panel.pct_change(20, fill_method=None)
    cs_rank = roc20_panel.rank(axis=1, ascending=False, method="min")

    out: dict[str, pd.DataFrame] = {}
    for sym in etf_series:
        work = frames_1d[sym].sort_values("timestamp").copy()
        work["cs_roc20_rank"] = work["timestamp"].map(cs_rank[sym])
        work["roc20"] = work["timestamp"].map(roc20_panel[sym])
        merged = pd.merge(work, reg, on="timestamp", how="inner").reset_index(drop=True)
        out[sym] = merged
    return out


def signal_cn_etf_cs_rotation(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    bbi = compute_bbi(close)
    ma20 = close.rolling(20, min_periods=20).mean()
    dif, dea, _ = compute_macd(close, 5, 15, 5)
    atr = compute_atr(out, 14)

    regime_ok = out["cn_bull_90"] == 1.0
    leader = (out["cs_roc20_rank"] <= float(params["top_k"])) & (out["roc20"] >= float(params["roc_min"]))
    trend = (close > bbi) & (dif > dea)

    buy_cond = regime_ok & leader & trend & atr.notna()
    exit_cond = (~regime_ok) | (out["cs_roc20_rank"] > float(params["exit_rank"])) | (close < ma20)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out


def prepare_cn_broad_frames(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach CSI300 MA90 regime flag onto all CN stocks & ETFs (including delisted samples)."""
    if "510300.SH" not in frames_1d:
        return {}
    hs300 = frames_1d["510300.SH"].sort_values("timestamp").copy()
    hs300_ma90 = hs300["close"].rolling(90, min_periods=60).mean()
    hs300["cn_bull_90"] = (hs300["close"] > hs300_ma90).astype(float)
    reg = hs300[["timestamp", "cn_bull_90"]]

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        merged = pd.merge(df.sort_values("timestamp"), reg, on="timestamp", how="inner").reset_index(drop=True)
        out[sym] = merged
    return out


def signal_cn_panic_reclaim(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    vol = out["volume"]

    ma120 = close.rolling(120, min_periods=80).mean()
    ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    prev_ret3 = close.shift(1).pct_change(3)
    atr = compute_atr(out, 14)
    ice_veto = compute_ice_volume_veto(out)

    support_ok = (out["cn_bull_90"] == 1.0) | (close > ma120)
    panic_then_reclaim = (
        (prev_ret3 <= float(params["drop_3d_max"]))
        & (close > open_)
        & (close > close.shift(1))
        & (vol >= float(params["vol_mult"]) * vol_ma20)
    )

    buy_cond = support_ok & panic_then_reclaim & (~ice_veto) & atr.notna() & ema8.notna()
    exit_cond = close >= ema8

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out
