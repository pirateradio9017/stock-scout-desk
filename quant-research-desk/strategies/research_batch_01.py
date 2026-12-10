"""Research Batch 01: Three pre-registered, falsifiable strategies from Quant Strategist.

Strategy 1 (US): Bottom Heavy-Volume Reclaim BBI + MACD(5,15,5) Repair
Strategy 2 (CN): Da-A Tactics (Ice-God Volume-Price Veto + BBI + EMA + VR + MACD(5,15,5))
Strategy 3 (US & CN): Sector ETF vs Component Leader Rolling Residual Z-Score Reversion

All signal generators are strictly causal (Bar N close decides Bar N+1 open execution).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import (
    compute_atr,
    compute_bbi,
    compute_ice_volume_veto,
    compute_macd,
    compute_vr,
)
from desk.models import StrategySpec


# ---------------------------------------------------------------------------
# Strategy 1: US Bottom Heavy-Volume + BBI Reclaim + MACD(5,15,5)
# ---------------------------------------------------------------------------
SPEC_US_BOTTOM_VOL = StrategySpec(
    strategy_id="us_bottom_vol_bbi_macd_v1",
    name="US Bottom Heavy-Volume Reclaim BBI + MACD(5,15,5)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "前期下跌末端恐慌割肉盘与被动调仓抛盘在低位集中出清，放量阳线重回 BBI 且 MACD(5,15,5) "
        "修复时机构接盘完成换手，迫使空头回补与动量资金跟进。"
    ),
    invalidation_regime=(
        "持续性系统熊市（全市场流动性萎缩导致突破即假突破）或极低波动率时期（振幅无法覆盖 20 bps 往返摩擦成本）。"
    ),
    trial_count=4,  # Pre-registered batch of 4 independent strategy runs
    params={
        "pullback_max_ratio": 0.92,   # Pullback >= 8% off 60d high
        "vol_mult": 1.4,              # Volume >= 1.4x 20d avg
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="US_EQUITIES",
)


def signal_us_bottom_vol(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Causal signal generator for Strategy 1."""
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    high = out["high"]
    vol = out["volume"]

    bbi = compute_bbi(close)
    dif, dea, hist = compute_macd(close, 5, 15, 5)
    atr = compute_atr(out, 14)
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    high_60 = high.rolling(60, min_periods=20).max()

    in_pullback_zone = (close.shift(1) <= params["pullback_max_ratio"] * high_60.shift(1)) | (
        close <= params["pullback_max_ratio"] * high_60
    )
    reclaim_bbi = (close > bbi) & (close.shift(1) <= bbi.shift(1) * 1.01)
    heavy_bull = (close > open_) & (vol >= params["vol_mult"] * vol_ma20)
    macd_repair = (dif > dea) & (hist > hist.shift(1))

    buy_cond = in_pullback_zone & reclaim_bbi & heavy_bull & macd_repair & atr.notna()
    exit_cond = (close < bbi) & (hist < 0)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - params["stop_atr_mult"] * atr), 0.0)
    return out


# ---------------------------------------------------------------------------
# Strategy 2: CN Da-A Tactics (Ice Veto + BBI + EMA + VR + MACD(5,15,5))
# ---------------------------------------------------------------------------
SPEC_CN_DA_A = StrategySpec(
    strategy_id="cn_da_a_ice_bbi_macd_v1",
    name="CN Da-A Tactics (Ice Veto + BBI + EMA + VR + MACD(5,15,5))",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "通过量价否决门剔除高位出货与破位反抽后，在温和放量（VR 处于健康多头区）与 BBI/EMA/MACD(5,15,5) "
        "共振时，短线洗盘抛盘枯竭，顺势资金推进引发跟风买盘。"
    ),
    invalidation_regime=(
        "A 股单边缩量阴跌熊市、T+1 制度下隔夜频繁大幅低开击穿止损，或小本金 ¥5 最低佣金与印花税吞噬波段收益。"
    ),
    trial_count=4,
    params={
        "vol_mult": 1.2,
        "vr_min": 80.0,
        "vr_max": 240.0,
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="CN_EQUITIES",
)


def signal_cn_da_a(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Causal signal generator for Strategy 2."""
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    vol = out["volume"]

    bbi = compute_bbi(close)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    dif, dea, hist = compute_macd(close, 5, 15, 5)
    vr = compute_vr(close, vol, 26)
    atr = compute_atr(out, 14)
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    ice_veto = compute_ice_volume_veto(out)

    trend_ok = (close > bbi) & (bbi > bbi.shift(3)) & (ema12 > ema26)
    macd_ok = (dif > dea) & (dif > 0) & (hist > 0)
    vol_ok = (close > open_) & (vol >= params["vol_mult"] * vol_ma20) & (vr >= params["vr_min"]) & (vr <= params["vr_max"])

    buy_cond = (~ice_veto) & trend_ok & macd_ok & vol_ok & atr.notna()
    exit_cond = ice_veto | ((close < bbi) & (dif < dea))

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - params["stop_atr_mult"] * atr), 0.0)
    return out


# ---------------------------------------------------------------------------
# Strategy 3: Cross-Asset Sector ETF vs Component Leader Z-Score Reversion
# ---------------------------------------------------------------------------
US_PAIR_MAP: dict[str, str] = {
    "NVDA": "SMH",
    "AMD": "SMH",
    "AVGO": "SMH",
    "MU": "SMH",
    "QCOM": "SMH",
    "TSM": "SMH",
    "AAPL": "XLK",
    "MSFT": "XLK",
    "CRM": "XLK",
    "ORCL": "XLK",
    "JPM": "XLF",
    "GS": "XLF",
    "BAC": "XLF",
    "V": "XLF",
    "XOM": "XLE",
    "CVX": "XLE",
    "UNH": "XLV",
    "LLY": "XLV",
    "AMZN": "XLY",
    "HD": "XLY",
    "CAT": "XLI",
    "BA": "XLI",
}

CN_PAIR_MAP: dict[str, str] = {
    "688008.SH": "512480.SH",
    "603986.SH": "512480.SH",
    "002371.SZ": "512480.SH",
    "000001.SZ": "512800.SH",
    "600036.SH": "512800.SH",
    "600030.SH": "512880.SH",
    "300059.SZ": "512880.SH",
    "600276.SH": "512010.SH",
    "300760.SZ": "512010.SH",
    "601012.SH": "515790.SH",
    "300274.SZ": "515790.SH",
    "300750.SZ": "159915.SZ",
    "002475.SZ": "159915.SZ",
}

SPEC_PAIR_ZSCORE_US = StrategySpec(
    strategy_id="us_pair_etf_leader_zscore_v1",
    name="US Sector ETF vs Component Leader Rolling Z-Score Reversion",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "成分股受短期单一抛压或指数被动调仓流冲击与所属行业 ETF 出现统计脱锚（滚动 60 日对数价差 Z <= -2.0），"
        "当行业 ETF 仍在多头趋势且个股止跌收阳时，套利与配置资金买回推动价差收敛。"
    ),
    invalidation_regime=(
        "成分股基本面永久性恶化或暴雷导致与行业 ETF 永久脱钩，或套利拥挤导致残差收敛空间不足以覆盖往返摩擦。"
    ),
    trial_count=4,
    params={
        "z_window": 60,
        "z_entry": -1.8,
        "z_exit": 0.0,
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="US_PAIR",
)

SPEC_PAIR_ZSCORE_CN = StrategySpec(
    strategy_id="cn_pair_etf_leader_zscore_v1",
    name="CN Sector ETF vs Component Leader Rolling Z-Score Reversion",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A 股成分龙头相对所属行业 ETF 短期错杀导致 60 日滚动价差 Z <= -1.8，行业趋势未坏且个股止跌时，机构配置盘修复滞后价差。"
    ),
    invalidation_regime=(
        "个股基本面独立暴雷与行业 ETF 永久脱钩，或 T+1 与最低佣金摩擦覆盖了短线均值回归幅度。"
    ),
    trial_count=4,
    params={
        "z_window": 60,
        "z_entry": -1.8,
        "z_exit": 0.0,
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="CN_PAIR",
)


def attach_benchmark_columns(
    frames: dict[str, pd.DataFrame],
    pair_map: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Attach strictly contemporaneous (bar t close) benchmark close & BBI onto target symbols."""
    paired: dict[str, pd.DataFrame] = {}
    for sym, bench_sym in pair_map.items():
        if sym not in frames or bench_sym not in frames:
            continue
        asset_df = frames[sym].sort_values("timestamp").copy()
        bench_df = frames[bench_sym].sort_values("timestamp")[["timestamp", "close"]].rename(
            columns={"close": "bench_close"}
        )
        bench_df["bench_bbi"] = compute_bbi(bench_df["bench_close"])
        merged = pd.merge(asset_df, bench_df, on="timestamp", how="inner").reset_index(drop=True)
        if len(merged) >= 80:
            paired[sym] = merged
    return paired


def signal_pair_zscore(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Strictly causal rolling Z-score reversion signal (requires attach_benchmark_columns)."""
    out = df.copy()
    if "bench_close" not in out.columns:
        raise ValueError("缺少 bench_close 列，请先调用 attach_benchmark_columns")

    w = int(params["z_window"])
    log_spread = np.log(out["close"] / out["bench_close"].replace(0.0, np.nan))
    roll_mean = log_spread.rolling(w, min_periods=w).mean()
    roll_std = log_spread.rolling(w, min_periods=w).std(ddof=1).replace(0.0, np.nan)
    z_score = (log_spread - roll_mean) / roll_std

    atr = compute_atr(out, 14)
    sector_healthy = out["bench_close"] > out["bench_bbi"]
    reversal_bar = out["close"] > out["open"]

    buy_cond = (z_score <= params["z_entry"]) & sector_healthy & reversal_bar & atr.notna() & z_score.notna()
    exit_cond = (z_score >= params["z_exit"]) | (~sector_healthy)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, out["close"] - params["stop_atr_mult"] * atr), 0.0)
    return out
