"""Research Batch 08: De-clustered US idiosyncratic/macro edges & variance-controlled CN mechanisms.

1. us_idiosyncratic_alpha_dip_v8: US Beta-Neutral Idiosyncratic 3d Residual Selloff on CALM market days (spy_ret3d >= -1%) inside VIX contango + HYG/IEF credit bull (specifically engineered to eliminate macro-day clustering)
2. us_breadth_rate_ema20_trend_v8: US Internal Breadth (>55% above SMA50) + VIX/VIX3M contango + 10Y Treasury stability + EMA20 institutional support bounce
3. cn_margin_velocity_harvest_v8: CN 81-symbol (incl. 21 delisted) T-1 margin-buy velocity + quiet abnormal-turnover EMA10 pullback + EMA10+1.5*ATR profit harvest
4. cn_turn_of_month_liquidity_v8: CN 81-symbol Turn-of-Month (TOM) institutional cash-flow release gated by T-1 China 10Y yield / margin liquidity
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_ice_volume_veto
from desk.models import StrategySpec


SPEC_US_IDIO_DIP_V8 = StrategySpec(
    strategy_id="us_idiosyncratic_alpha_dip_v8",
    name="US Beta-Neutral Idiosyncratic Dip on Calm Market Days (VIX Contango + HY Credit)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在期权升水(VIX/VIX3M<0.98)、信用健康(HYG/IEF>MA50)且标普近3日平稳(SPY 3日涨跌>=-1%，主动剔除大盘同步恐慌聚类日)下，"
        "处于SMA200多头的个股出现非放量暴雷(Vol<=2.5x)的特质性3日跑输大盘<=-3.5%，多由单一机构调仓/大宗减持冲击引发，"
        "流动性提供方次日开盘承接并赚取特质残差向EMA8修复的去相关性收益。"
    ),
    invalidation_regime=(
        "高频无征兆个股基本面造假/退市或突发宏观黑天鹅导致单票特质急跌演变为连续崩盘。"
    ),
    trial_count=4,
    params={
        "spy_calm_min": -0.01,
        "resid_3d_max": -0.035,
        "ret_3d_max": -0.025,
        "vol_cap_mult": 2.5,
        "cs_rs120_min": 0.50,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_IDIO_DIP",
)


SPEC_US_BREADTH_EMA20_V8 = StrategySpec(
    strategy_id="us_breadth_rate_ema20_trend_v8",
    name="US Breadth + VIX Contango + TNX Stability EMA20 Institutional Support Bounce",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "当129只美股内部宽度健康(>=55%站上SMA50且高于20日均宽度)、VIX深升水(<0.95)、信用健康且10年期美债20日未出现>35bps利率冲击时，"
        "120日领涨龙头(前30%)回踩机构生命线EMA20并收阳确认，迫使观望配置盘入场推动中线趋势延续。"
    ),
    invalidation_regime=(
        "滞胀/利率急升或宽度背离假突破导致趋势跟踪止损反复被扫。"
    ),
    trial_count=4,
    params={
        "breadth_min": 0.55,
        "vix_ratio_max": 0.95,
        "tnx_shock_max": 0.35,
        "cs_rs120_min": 0.70,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_BREADTH_TREND",
)


SPEC_CN_MARGIN_HARVEST_V8 = StrategySpec(
    strategy_id="cn_margin_velocity_harvest_v8",
    name="CN 81-Symbol T-1 Margin Velocity + Quiet EMA10 Pullback + Asymmetric Harvest",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在严格T-1滞后的全市场融资余额扩张且5日融资买入额高于20日均值(杠杆资金净流入加速)、中国10年国债利率未急升背景下，"
        "缩量低波趋势标的(MA60之上、ATR<=2.8%、异常成交额收缩<=0.90)回踩EMA10收阳获支撑且通过量价否决门；"
        "随后在偏离EMA10达+1.5倍ATR或成交额飙升至2.2x时主动向追高散户派发收割，压低方差提升胜率。"
    ),
    invalidation_regime=(
        "A股全面去杠杆单边熊市或T+1隔夜连续跳空击穿1.6倍ATR止损。"
    ),
    trial_count=4,
    params={
        "abn_ratio_max": 0.90,
        "max_atr_pct": 0.028,
        "harvest_atr_mult": 1.5,
        "spike_exit_mult": 2.2,
        "stop_atr_mult": 1.6,
    },
    correlation_cluster="CN_MARGIN_HARVEST",
)


SPEC_CN_TOM_LIQUIDITY_V8 = StrategySpec(
    strategy_id="cn_turn_of_month_liquidity_v8",
    name="CN 81-Symbol Turn-of-Month Cash-Flow Release + T-1 Bond/Margin Gate",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股月末常受银行MPA考核、逆回购资金面趋紧及散户赎回压制，而月初伴随机构配置与工资定投资金回流呈现显著月初效应(TOM)。"
        "在严格T-1中国10年国债利率下行或两融余额扩张的流动性友好环境下，于月末(26日及以后)承接站稳MA60、未提前拉升(5日涨跌<=1%)的低波稳健标的，"
        "并于次月初(4~10日)或提前达标+1.2倍ATR时兑现流动性溢价。"
    ),
    invalidation_regime=(
        "季末/年末系统性流动性危机延烧至次月初，导致月初资金回流缺席并击穿止损。"
    ),
    trial_count=4,
    params={
        "entry_day_min": 26,
        "exit_day_min": 4,
        "ret5_max": 0.01,
        "max_atr_pct": 0.026,
        "harvest_atr_mult": 1.2,
        "stop_atr_mult": 1.5,
    },
    correlation_cluster="CN_TOM",
)


def _us_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def _cn_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()


def prepare_us_batch08_frames(
    frames_1d: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal VIX/VIX3M, TNX 20d change, HYG/IEF credit, SPY 3d return, Universe Breadth50 & CS RS120."""
    if "SPY" not in frames_1d or "HYG" not in frames_1d or "IEF" not in frames_1d:
        return {}

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for col in ["vix", "vix3m", "tnx", "irx"]:
        if col in macro.columns:
            macro[col] = pd.to_numeric(macro[col], errors="coerce").ffill()
    macro["vix_ratio"] = macro["vix"] / macro["vix3m"].replace(0.0, np.nan)
    macro["tnx_chg20"] = macro["tnx"] - macro["tnx"].shift(20)

    # Credit spread HYG / IEF
    hyg = frames_1d["HYG"].sort_values("timestamp").copy()
    ief = frames_1d["IEF"].sort_values("timestamp").copy()
    hyg["date"] = _us_date_key(hyg["timestamp"])
    ief["date"] = _us_date_key(ief["timestamp"])
    cred = pd.merge(
        hyg[["date", "close"]].rename(columns={"close": "hyg_c"}),
        ief[["date", "close"]].rename(columns={"close": "ief_c"}),
        on="date",
        how="inner",
    ).sort_values("date")
    cred["hyg_ief"] = cred["hyg_c"] / cred["ief_c"].replace(0.0, np.nan)
    cred["credit_bull_50"] = (cred["hyg_ief"] > cred["hyg_ief"].rolling(50, min_periods=30).mean()).astype(float)

    # SPY 3-day return
    spy = frames_1d["SPY"].sort_values("timestamp").copy()
    spy["date"] = _us_date_key(spy["timestamp"])
    spy["spy_ret3d"] = spy["close"].pct_change(3)

    # Universe Breadth (% of 129 US symbols > own SMA50) & CS 120d RS percentile
    series_map = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        series_map[sym] = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
    close_panel = pd.DataFrame(series_map).sort_index()
    sma50_panel = close_panel.rolling(50, min_periods=40).mean()
    above_50 = (close_panel > sma50_panel).where(sma50_panel.notna())
    breadth_50 = above_50.mean(axis=1)
    breadth_50_ma20 = breadth_50.rolling(20, min_periods=15).mean()
    roc120_panel = close_panel.pct_change(120, fill_method=None)
    cs_rs120_pct = roc120_panel.rank(axis=1, pct=True)

    breadth_df = pd.DataFrame(
        {
            "timestamp": breadth_50.index,
            "breadth_50": breadth_50.values,
            "breadth_50_ma20": breadth_50_ma20.values,
        }
    )

    macro_full = pd.merge(macro[["date", "vix_ratio", "tnx_chg20"]], cred[["date", "credit_bull_50"]], on="date", how="inner")
    macro_full = pd.merge(macro_full, spy[["date", "spy_ret3d"]], on="date", how="inner")

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        work = df.sort_values("timestamp").copy()
        work["date"] = _us_date_key(work["timestamp"])
        work["cs_rs120_pct"] = work["timestamp"].map(cs_rs120_pct[sym])
        merged = pd.merge(work, macro_full, on="date", how="inner")
        merged = pd.merge(merged, breadth_df, on="timestamp", how="inner").drop(columns=["date"]).reset_index(drop=True)
        out[sym] = merged
    return out


def signal_us_idio_dip(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    vol = out["volume"]

    sma200 = close.rolling(200, min_periods=120).mean()
    ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    ret3d = close.pct_change(3)
    resid_3d = ret3d - out["spy_ret3d"]
    atr = compute_atr(out, 14)

    macro_calm = (
        (out["vix_ratio"] < 0.98)
        & (out["credit_bull_50"] == 1.0)
        & (out["spy_ret3d"] >= float(params["spy_calm_min"]))
    )
    idio_selloff = (
        (close > sma200)
        & (out["cs_rs120_pct"] >= float(params["cs_rs120_min"]))
        & (resid_3d <= float(params["resid_3d_max"]))
        & (ret3d <= float(params["ret_3d_max"]))
        & (vol <= float(params["vol_cap_mult"]) * vol_ma20)
    )

    buy_cond = macro_calm & idio_selloff & atr.notna() & ema8.notna()
    exit_cond = (close >= ema8) | (resid_3d >= 0.01) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = (-resid_3d).fillna(0.0)
    return out


def signal_us_breadth_ema20_trend(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    low = out["low"]

    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=120).mean()
    atr = compute_atr(out, 14)

    macro_ok = (
        (out["breadth_50"] >= float(params["breadth_min"]))
        & (out["breadth_50"] >= out["breadth_50_ma20"])
        & (out["vix_ratio"] < float(params["vix_ratio_max"]))
        & (out["credit_bull_50"] == 1.0)
        & (out["tnx_chg20"] <= float(params["tnx_shock_max"]))
    )
    support_bounce = (
        (out["cs_rs120_pct"] >= float(params["cs_rs120_min"]))
        & (close > sma50)
        & (sma50 > sma200)
        & (low <= ema20 * 1.005)
        & (close > ema20)
        & (close > open_)
    )

    buy_cond = macro_ok & support_bounce & atr.notna()
    exit_cond = (close < sma50) | (out["vix_ratio"] >= 1.02) | (out["breadth_50"] < 0.40)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["trailing_stop_price"] = np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr)
    out["priority"] = out["cs_rs120_pct"].fillna(0.0)
    return out


def prepare_cn_batch08_frames(
    frames_1d: dict[str, pd.DataFrame],
    cn_bond_yield_df: pd.DataFrame,
    cn_margin_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach STRICT T-1 lagged China 10Y yield, T-1 margin balance & buy velocity, and abnormal dollar-turnover."""
    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    by["cn_10y_lag1"] = pd.to_numeric(by["cn_10y"], errors="coerce").ffill().shift(1)
    by["cn_10y_ma60_lag1"] = by["cn_10y_lag1"].rolling(60, min_periods=40).mean()
    by["cn_yield_calm_lag1"] = (by["cn_10y_lag1"] <= by["cn_10y_ma60_lag1"] + 0.15).astype(float)
    by["cn_yield_down_lag1"] = (by["cn_10y_lag1"] <= by["cn_10y_ma60_lag1"]).astype(float)

    mg = cn_margin_df.copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    mg["margin_bal_lag1"] = pd.to_numeric(mg["margin_balance"], errors="coerce").ffill().shift(1)
    mg["margin_ma60_lag1"] = mg["margin_bal_lag1"].rolling(60, min_periods=40).mean()
    mg["margin_buy_lag1"] = pd.to_numeric(mg["margin_buy"], errors="coerce").ffill().shift(1)
    mg["margin_buy_5d_lag1"] = mg["margin_buy_lag1"].rolling(5, min_periods=3).mean()
    mg["margin_buy_20d_lag1"] = mg["margin_buy_lag1"].rolling(20, min_periods=15).mean()
    mg["margin_bull_lag1"] = (mg["margin_bal_lag1"] > mg["margin_ma60_lag1"]).astype(float)
    mg["margin_vel_pos_lag1"] = (mg["margin_buy_5d_lag1"] > mg["margin_buy_20d_lag1"]).astype(float)

    macro = pd.merge(
        mg[["date", "margin_bull_lag1", "margin_vel_pos_lag1"]],
        by[["date", "cn_yield_calm_lag1", "cn_yield_down_lag1"]],
        on="date",
        how="inner",
    )

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        work = df.sort_values("timestamp").copy()
        work["date"] = _cn_date_key(work["timestamp"])
        amt = work["amount"]
        work["abn_turn_ratio"] = amt.rolling(20, min_periods=15).mean() / amt.rolling(120, min_periods=60).mean().replace(0.0, np.nan)
        merged = pd.merge(work, macro, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        out[sym] = merged
    return out


def signal_cn_margin_harvest(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    low = out["low"]
    amt = out["amount"]

    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=45).mean()
    amt_ma20 = amt.rolling(20, min_periods=15).mean()
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    ice_veto = compute_ice_volume_veto(out)

    macro_ok = (
        (out["margin_bull_lag1"] == 1.0)
        & (out["margin_vel_pos_lag1"] == 1.0)
        & (out["cn_yield_calm_lag1"] == 1.0)
    )
    pullback_support = (
        (close > ma60)
        & (close > ma20)
        & (low <= ema10 * 1.005)
        & (close > open_)
        & (out["abn_turn_ratio"] <= float(params["abn_ratio_max"]))
        & (atr_pct <= float(params["max_atr_pct"]))
        & (~ice_veto)
    )

    buy_cond = macro_ok & pullback_support & atr.notna() & amt_ma20.notna()
    harvest_exit = (close >= ema10 + float(params["harvest_atr_mult"]) * atr) | (
        amt >= float(params["spike_exit_mult"]) * amt_ma20
    )
    exit_cond = harvest_exit | (close < ma20) | (out["margin_bull_lag1"] == 0.0)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = (1.0 - out["abn_turn_ratio"]).fillna(0.0)
    return out


def signal_cn_tom_liquidity(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ts_local = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert("Asia/Shanghai")
    day_of_month = ts_local.dt.day

    ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
    ma60 = close.rolling(60, min_periods=45).mean()
    ret5 = close.pct_change(5)
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    ice_veto = compute_ice_volume_veto(out)

    liq_ok = (out["cn_yield_down_lag1"] == 1.0) | (out["margin_bull_lag1"] == 1.0)
    buy_cond = (
        liq_ok
        & (day_of_month >= int(params["entry_day_min"]))
        & (close > ma60)
        & (ret5 <= float(params["ret5_max"]))
        & (atr_pct <= float(params["max_atr_pct"]))
        & (~ice_veto)
        & atr.notna()
        & ema8.notna()
    )
    exit_cond = (
        ((day_of_month >= int(params["exit_day_min"])) & (day_of_month <= 15))
        | (close >= ema8 + float(params["harvest_atr_mult"]) * atr)
        | (close < ma60)
    )

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = (-ret5).fillna(0.0)
    return out
