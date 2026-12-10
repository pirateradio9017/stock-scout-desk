"""Research Batch 06: Four fresh orthogonal mechanisms informed by Batch 01-05 IS diagnostics.

1. cn_vol_impulse_drift_v6: CN 81-symbol (incl. 21 delisted) T+1 volume-confirmed upward impulse continuation drift + Ice Veto
2. cn_cs_top_momentum_hold_v6: CN 81-symbol cross-sectional top-15% smooth momentum (60d IR) trend persistence under CSI300 bull regime
3. us_cs_5d_laggard_reversal_v6: US 129-symbol cross-sectional bottom-10% 5-day liquidity-provision reversal (orthogonal to 60d leader v4)
4. us_pead_volume_gap_drift_v6: US 129-symbol high-volume bullish gap/impulse Post-Earnings-Announcement Drift (PEAD)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_bbi, compute_ice_volume_veto, compute_macd
from desk.models import StrategySpec


SPEC_CN_VOL_IMPULSE_DRIFT_V6 = StrategySpec(
    strategy_id="cn_vol_impulse_drift_v6",
    name="CN 81-Symbol T+1 Volume-Confirmed Impulse Continuation Drift + Ice Veto",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "Batch 05 样本内实证显示A股T+1急跌抄底呈负期望(t=-3.23)，反向验证了A股短期情绪惯性；"
        "当标的在中期多头(MA60之上)、BBI与MACD(5,15,5)多头共振下出现非涨停板(+2.5%~+7.5%)放量(>=1.6x)强收盘阳线"
        "且通过量价否决门(排除高位出货与放量滞涨)时，次日踏空资金与机构顺势加仓推动短期正向漂移。"
    ),
    invalidation_regime=(
        "A股陷入高频一日游电风扇轮动，放量首阳次日即遭遇主力反手派发与T+1次日低开套牢。"
    ),
    trial_count=4,
    params={
        "min_ret1d": 0.025,
        "max_ret1d": 0.075,
        "vol_mult": 1.6,
        "stop_atr_mult": 1.8,
    },
    correlation_cluster="CN_IMPULSE",
)


SPEC_CN_CS_SMOOTH_MOM_V6 = StrategySpec(
    strategy_id="cn_cs_top_momentum_hold_v6",
    name="CN 81-Symbol Cross-Sectional Top-15% Smooth Momentum (60d IR) Trend",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在沪深300ETF站上120日线的非熊环境下，81只A股(含21只吸收合并退市样本)中60日风险调整动量(信息比)前15%"
        "且日波幅受控(ATR/Close<=3.2%)的稳健领涨标的，持续吸引公募与北向配置资金抱团推升；"
        "通过MA20/排名跌出前45%退出机制截断轮动反转。"
    ),
    invalidation_regime=(
        "A股全面单边熊市或大小盘极端风格切换，导致前期稳健强势股集中补跌。"
    ),
    trial_count=4,
    params={
        "cs_ir_min": 0.85,
        "cs_ir_exit": 0.55,
        "max_atr_pct": 0.032,
        "stop_atr_mult": 1.6,
    },
    correlation_cluster="CN_CS_MOM",
)


SPEC_US_CS_5D_REVERSAL_V6 = StrategySpec(
    strategy_id="us_cs_5d_laggard_reversal_v6",
    name="US 129-Symbol Cross-Sectional 5d Bottom-Decile Liquidity Reversal",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "依据Lehmann/Lo-MacKinlay短期横截面反转机制，在SPY与个股均处于SMA200结构多头下，"
        "129只高流动性美股/ETF中过去5日截面跌幅最深的前10%(且5日跌幅<=-4%)常因被动调仓与止损踩踏产生暂时性流动性折价，"
        "流动性提供方次日开盘承接并在5日相对强弱修复至中位数或回归SMA5时平仓。"
    ),
    invalidation_regime=(
        "高频财报暴雷或宏观系统性危机导致5日领跌股反映永久性基本面恶化而非暂时流动性冲击。"
    ),
    trial_count=4,
    params={
        "cs_ret5_max": 0.10,
        "ret5_max": -0.04,
        "cs_ret5_exit": 0.55,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_CS_REV5",
)


SPEC_US_PEAD_DRIFT_V6 = StrategySpec(
    strategy_id="us_pead_volume_gap_drift_v6",
    name="US 129-Symbol High-Volume Positive Impulse / PEAD Drift",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "依据盈余公告后漂移效应(PEAD)，当大盘多头(SPY>SMA200)且个股站上SMA50时，"
        "单日出现>=+3.5%放量(>=2.2x 20日均量)强势收盘阳线(收盘位于当日振幅前30%)通常对应重大正面基本面或业绩超预期，"
        "卖方盈利预测上调与机构建仓的渐进过程在未来数周形成正向价格漂移。"
    ),
    invalidation_regime=(
        "事件驱动量化资金在消息首日即充分定价完毕，导致次日开盘追入面临获利回吐均值回归。"
    ),
    trial_count=4,
    params={
        "min_ret1d": 0.035,
        "vol_mult": 2.2,
        "close_pos_min": 0.70,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_PEAD",
)


def prepare_cn_batch06_frames(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach strictly causal CSI300 MA120 regime & cross-sectional 60d Information Ratio rank across 81 CN symbols."""
    if "510300.SH" not in frames_1d:
        return {}
    hs300 = frames_1d["510300.SH"].sort_values("timestamp").copy()
    hs300_ma120 = hs300["close"].rolling(120, min_periods=80).mean()
    hs300["cn_bull_120"] = (hs300["close"] > hs300_ma120).astype(float)
    reg = hs300[["timestamp", "cn_bull_120"]]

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
        work = df.sort_values("timestamp").copy()
        work["cs_ir60_pct"] = work["timestamp"].map(cs_ir60_pct[sym])
        merged = pd.merge(work, reg, on="timestamp", how="inner").reset_index(drop=True)
        out[sym] = merged
    return out


def signal_cn_vol_impulse_drift(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    high = out["high"]
    low = out["low"]
    vol = out["volume"]

    ma60 = close.rolling(60, min_periods=50).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    bbi = compute_bbi(close)
    dif, dea, _ = compute_macd(close, 5, 15, 5)
    atr = compute_atr(out, 14)
    ice_veto = compute_ice_volume_veto(out)

    ret_1d = close.pct_change(1)
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    impulse = (
        (ret_1d >= float(params["min_ret1d"]))
        & (ret_1d <= float(params["max_ret1d"]))
        & (close > open_)
        & (close_pos >= 0.70)
        & (vol >= float(params["vol_mult"]) * vol_ma20)
    )
    structure_ok = (close > ma60) & (close > bbi) & (dif > dea) & (~ice_veto)

    buy_cond = structure_ok & impulse & atr.notna() & ema10.notna()
    exit_cond = (close < ema10) | (close < bbi)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = (vol / vol_ma20.replace(0.0, np.nan)).fillna(0.0)
    return out


def signal_cn_cs_smooth_momentum(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=50).mean()
    ma120 = close.rolling(120, min_periods=80).mean()
    dif, dea, _ = compute_macd(close, 5, 15, 5)
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    ice_veto = compute_ice_volume_veto(out)

    regime_ok = out["cn_bull_120"] == 1.0
    leader = (
        (out["cs_ir60_pct"] >= float(params["cs_ir_min"]))
        & (atr_pct <= float(params["max_atr_pct"]))
        & (close > ma20)
        & (close > ma60)
        & (ma60 > ma120)
        & (dif > dea)
        & (~ice_veto)
    )

    buy_cond = regime_ok & leader & atr.notna()
    exit_cond = (~regime_ok) | (close < ma20) | (out["cs_ir60_pct"] < float(params["cs_ir_exit"]))

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = out["cs_ir60_pct"].fillna(0.0)
    return out


def prepare_us_batch06_frames(frames_1d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Attach strictly causal SPY SMA200 regime & contemporaneous 5-day cross-sectional return rank."""
    if "SPY" not in frames_1d:
        return {}
    spy = frames_1d["SPY"].sort_values("timestamp").copy()
    spy_sma200 = spy["close"].rolling(200, min_periods=120).mean()
    spy["spy_bull_200"] = (spy["close"] > spy_sma200).astype(float)
    reg = spy[["timestamp", "spy_bull_200"]]

    series_map = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        series_map[sym] = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]

    close_panel = pd.DataFrame(series_map).sort_index()
    ret5_panel = close_panel.pct_change(5, fill_method=None)
    cs_ret5_pct = ret5_panel.rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        work = df.sort_values("timestamp").copy()
        work["ret_5d"] = work["timestamp"].map(ret5_panel[sym])
        work["cs_ret5_pct"] = work["timestamp"].map(cs_ret5_pct[sym])
        merged = pd.merge(work, reg, on="timestamp", how="inner").reset_index(drop=True)
        out[sym] = merged
    return out


def signal_us_cs_5d_reversal(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    sma5 = close.rolling(5, min_periods=5).mean()
    sma200 = close.rolling(200, min_periods=120).mean()
    atr = compute_atr(out, 14)

    regime_ok = (out["spy_bull_200"] == 1.0) & (close > sma200)
    laggard = (out["cs_ret5_pct"] <= float(params["cs_ret5_max"])) & (out["ret_5d"] <= float(params["ret5_max"]))

    buy_cond = regime_ok & laggard & atr.notna() & sma5.notna()
    exit_cond = (out["cs_ret5_pct"] >= float(params["cs_ret5_exit"])) | (close >= sma5) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = 1.0 - out["cs_ret5_pct"].fillna(1.0)
    return out


def signal_us_pead_drift(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    high = out["high"]
    low = out["low"]
    vol = out["volume"]

    sma50 = close.rolling(50, min_periods=50).mean()
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    ret_1d = close.pct_change(1)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range
    atr = compute_atr(out, 14)

    regime_ok = (out["spy_bull_200"] == 1.0) & (close > sma50)
    pead_bar = (
        (ret_1d >= float(params["min_ret1d"]))
        & (close > open_)
        & (close_pos >= float(params["close_pos_min"]))
        & (vol >= float(params["vol_mult"]) * vol_ma20)
    )

    buy_cond = regime_ok & pead_bar & atr.notna() & ema20.notna()
    exit_cond = close < ema20

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["trailing_stop_price"] = np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr)
    out["priority"] = ret_1d.fillna(0.0)
    return out
