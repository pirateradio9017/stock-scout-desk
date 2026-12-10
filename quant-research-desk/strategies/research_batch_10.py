"""Research Batch 10: Paradigm shift — True China ERP + Sovereign Bond ETFs + Wide Stops + Pure 32-ETF US Smart-Beta.

1. cn_erp_bond_gold_defensive_v10: CN 18-ETF (incl. 511010.SH & 511260.SH sovereign bond ETFs, Gold, Dividend, Bank + Sector ETFs) guided by STRICT lagged China ERP (1/PE - CN10Y) & T-1 margin/yield with wide stops (3.5-5.0*ATR)
2. cn_erp_lowvol_wide_reclaim_v10: CN 83-symbol (incl. 2 bond ETFs & 21 delisted) ERP-gated ultra-low-vol quality (ATR<=2.2%) pullback with wide 3.0*ATR stop & EMA15 exit
3. us_factor_etf_quality_pullback_v10: US PURE 32-ETF ONLY (26 macro/sector + 6 smart-beta SCHD/USMV/VIG/SPLV/QUAL/MTUM, ZERO single-stock survivorship bias) VIX/Credit + smooth momentum pullback to EMA12
4. us_smartbeta_vol_target_trend_v10: US PURE 32-ETF ONLY Moreira-Muir Volatility-Managed Trend Carry (buy calm low-vol top-30% 120d IR uptrend with wide 3.5*ATR stop, exit on vol explosion or SMA100 break)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_ice_volume_veto, compute_rsi
from desk.models import StrategySpec


SPEC_CN_ERP_BOND_GOLD_V10 = StrategySpec(
    strategy_id="cn_erp_bond_gold_defensive_v10",
    name="CN 18-ETF True ERP (1/PE - CN10Y) + Sovereign Bond/Gold/Div Wide-Stop Regime",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "引入新浪国债ETF(511010.SH、511260.SH)与乐咕沪深300滚动PE构建严格因果滞后的中国股债性价比ERP(100/PE - 10Y国债)；"
        "在宽止损(国债5.0*ATR、权益/黄金3.5*ATR)与MA60慢离场保护下，避免T+1盘中噪音扫损："
        "防御端赚取利率下行/风险厌恶期国债+黄金+红利配置票息与趋势，进攻端仅在ERP高性价比且两融扩张期切入强势宽基/行业ETF。"
    ),
    invalidation_regime=(
        "中国国内发生长期股债金三杀（极端通胀加息叠加信用收缩），所有防御与进攻ETF同步跌破MA60。"
    ),
    trial_count=4,
    params={
        "erp_cheap_pct": 0.55,
        "eq_top_k": 4,
        "bond_stop_atr": 5.0,
        "std_stop_atr": 3.5,
    },
    correlation_cluster="CN_ERP_CROSS",
)


SPEC_CN_ERP_LOWVOL_WIDE_V10 = StrategySpec(
    strategy_id="cn_erp_lowvol_wide_reclaim_v10",
    name="CN 83-Symbol ERP-Gated Ultra-Low-Vol Quality (ATR<=2.2%) Wide-Stop Pullback",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "Batch 05证实A股高波板块短线抄底呈负期望(t=-3.23)；本策略彻底剥离高波题材股，仅限超低波稳健核心资产"
        "(ATR/Close<=2.2%，覆盖国债/黄金/红利ETF及长江电力/神华/大行等低波龙头，含21只退市样本)，"
        "在ERP估值保护(不买泡沫顶部)与3.0倍ATR宽止损下承接机构调仓引发的RSI(4)<=25短线回踩并持有至EMA15修复。"
    ),
    invalidation_regime=(
        "利率急升叠加高股息/稳健蓝筹板块估值体系重构，导致超低波资产跌破MA120持续下行。"
    ),
    trial_count=4,
    params={
        "max_atr_pct": 0.022,
        "erp_min_pct": 0.40,
        "rsi_entry": 25.0,
        "stop_atr_mult": 3.0,
    },
    correlation_cluster="CN_LOWVOL_WIDE",
)


SPEC_US_FACTOR_ETF_PULLBACK_V10 = StrategySpec(
    strategy_id="us_factor_etf_quality_pullback_v10",
    name="US Pure 32-ETF (Smart-Beta + Macro/Sector) VIX/Credit Smooth-Leader Pullback",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "纯32只高流动性美股ETF池(26只宽基/行业/股债金 + 6只Smart-Beta红利/质量/低波/动量ETF，彻底消除个股退市幸存者偏差)；"
        "在期权升水(VIX/VIX3M<0.98)与信用健康(HYG/IEF>MA50)下，60日风险调整动量前40%的强势ETF遭遇短线被动赎回回调"
        "(RSI(3)<=25且低于EMA10 0.6*ATR)，用3.0倍ATR宽止损承接并持有至EMA12充分修复(克服v5过早止盈毛利不足问题)。"
    ),
    invalidation_regime=(
        "美股跨资产流动性危机导致股债金与质量/低波ETF同步连续跳空击穿SMA200与3倍ATR止损。"
    ),
    trial_count=4,
    params={
        "cs_ir_min": 0.60,
        "rsi_entry": 25.0,
        "dip_atr_mult": 0.60,
        "stop_atr_mult": 3.0,
    },
    correlation_cluster="US_ETF32_PULL",
)


SPEC_US_VOL_MANAGED_TREND_V10 = StrategySpec(
    strategy_id="us_smartbeta_vol_target_trend_v10",
    name="US Pure 32-ETF Moreira-Muir Volatility-Managed Trend Carry (Wide 3.5*ATR Stop)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "依据Moreira & Muir (2017 Journal of Finance)波动率管理组合效应，在纯32只美股跨资产/Smart-Beta ETF池(零个股幸存者偏差)中，"
        "于低实现波动稳态期(20日波动率<=120日中位波动率0.95倍)持有120日信息比前30%且处于SMA100/SMA200多头通道的趋势资产，"
        "用3.5倍ATR宽止损抗震荡，仅在波动率骤爆(>1.35倍中位)或跌破SMA100时机械降杠杆离场。"
    ),
    invalidation_regime=(
        "低波动阴跌熊市或波动率骤升后立刻V型暴涨（导致机械波动率减仓卖在最低点）。"
    ),
    trial_count=4,
    params={
        "cs_ir_min": 0.70,
        "vol_entry_max": 0.95,
        "vol_exit_min": 1.35,
        "stop_atr_mult": 3.5,
    },
    correlation_cluster="US_VOL_CARRY",
)


CN_BOND_ETFS = {"511010.SH", "511260.SH"}
CN_DEFENSIVE_CORE = {"511010.SH", "511260.SH", "518880.SH", "510880.SH", "512800.SH"}


def _us_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def _cn_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()


def prepare_cn_batch10_frames(
    cn_1d: dict[str, pd.DataFrame],
    cn_bond_etfs: dict[str, pd.DataFrame],
    cn_etf_map: dict[str, bool],
    cn_bond_yield_df: pd.DataFrame,
    cn_margin_df: pd.DataFrame,
    csi300_pe_df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Build (cn_18_etfs, cn_83_all) frames with STRICT backward-lagged China ERP, T-1 CN10Y & T-1 margin."""
    # 1. Build strictly causal daily macro table (T-1 yield, T-1 margin, backward-lagged PE -> ERP)
    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    by["cn_10y_lag1"] = pd.to_numeric(by["cn_10y"], errors="coerce").ffill().shift(1)
    by["cn_10y_ma60_lag1"] = by["cn_10y_lag1"].rolling(60, min_periods=40).mean()
    by["cn_yield_down_lag1"] = (by["cn_10y_lag1"] < by["cn_10y_ma60_lag1"]).astype(float)

    pe = csi300_pe_df.copy()
    pe["date"] = pd.to_datetime(pe["date"]).dt.normalize()
    # Add +2 calendar days publication lag so month-end PE is strictly readable only AFTER month closes!
    pe["avail_date"] = pe["date"] + pd.Timedelta(days=2)
    pe = pe.sort_values("avail_date").drop_duplicates("avail_date", keep="last")

    macro = pd.merge_asof(
        by[["date", "cn_10y_lag1", "cn_yield_down_lag1"]].sort_values("date"),
        pe[["avail_date", "csi300_pe_ttm"]].sort_values("avail_date"),
        left_on="date",
        right_on="avail_date",
        direction="backward",
    ).drop(columns=["avail_date"])

    # True China Equity Risk Premium: Earnings Yield (%) - 10Y China Sovereign Yield (%)
    macro["cn_erp"] = (100.0 / macro["csi300_pe_ttm"].replace(0.0, np.nan)) - macro["cn_10y_lag1"]
    # Strictly causal expanding/rolling 5-year percentile of ERP (no future lookahead!)
    macro["cn_erp_pct"] = macro["cn_erp"].rolling(1250, min_periods=200).apply(
        lambda x: float(np.mean(x <= x[-1])), raw=True
    )

    mg = cn_margin_df.copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    mg["margin_bal_lag1"] = pd.to_numeric(mg["margin_balance"], errors="coerce").ffill().shift(1)
    mg["margin_ma40_lag1"] = mg["margin_bal_lag1"].rolling(40, min_periods=25).mean()
    mg["margin_bull_lag1"] = (mg["margin_bal_lag1"] > mg["margin_ma40_lag1"]).astype(float)

    macro = pd.merge(
        macro[["date", "cn_yield_down_lag1", "cn_erp", "cn_erp_pct"]],
        mg[["date", "margin_bull_lag1"]],
        on="date",
        how="inner",
    )

    # 2. Combine 81 cached CN symbols + 2 Sina Bond ETFs (511010.SH, 511260.SH)
    all_pool: dict[str, pd.DataFrame] = {}
    for sym, df in cn_1d.items():
        if df is not None and not df.empty:
            all_pool[sym] = df.sort_values("timestamp").reset_index(drop=True)
    for sym, df in cn_bond_etfs.items():
        if df is not None and not df.empty:
            all_pool[sym] = df.sort_values("timestamp").reset_index(drop=True)

    # 3. 18-ETF pool with cross-sectional 40d IR rank among non-defensive equity ETFs
    etf_pool = {sym: df for sym, df in all_pool.items() if cn_etf_map.get(sym, False) or sym in CN_BOND_ETFS}
    eq_series = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym, df in etf_pool.items()
        if sym not in CN_DEFENSIVE_CORE
    }
    eq_panel = pd.DataFrame(eq_series).sort_index()
    eq_r1 = eq_panel.pct_change(1, fill_method=None)
    eq_roc40 = eq_panel.pct_change(40, fill_method=None)
    eq_vol40 = eq_r1.rolling(40, min_periods=25).std() * np.sqrt(40.0)
    eq_ir40 = eq_roc40 / eq_vol40.replace(0.0, np.nan)
    eq_rank = eq_ir40.rank(axis=1, ascending=False, method="min")

    cn_18_out: dict[str, pd.DataFrame] = {}
    for sym, df in etf_pool.items():
        work = df.sort_values("timestamp").copy()
        work["date"] = _cn_date_key(work["timestamp"])
        if sym in eq_series:
            work["eq_ir40_rank"] = work["timestamp"].map(eq_rank[sym])
            work["eq_ir40"] = work["timestamp"].map(eq_ir40[sym])
        else:
            work["eq_ir40_rank"] = np.nan
            work["eq_ir40"] = np.nan
        merged = pd.merge(work, macro, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        cn_18_out[sym] = merged

    cn_83_out: dict[str, pd.DataFrame] = {}
    for sym, df in all_pool.items():
        work = df.sort_values("timestamp").copy()
        work["date"] = _cn_date_key(work["timestamp"])
        merged = pd.merge(work, macro, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        cn_83_out[sym] = merged

    return cn_18_out, cn_83_out


def signal_cn_erp_bond_gold(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    sym = str(out["symbol"].iloc[0]).upper() if "symbol" in out.columns and not out.empty else ""
    close = out["close"]
    ma20 = close.rolling(20, min_periods=20).mean()
    ma40 = close.rolling(40, min_periods=30).mean()
    ma60 = close.rolling(60, min_periods=45).mean()
    atr = compute_atr(out, 14)

    if sym in CN_DEFENSIVE_CORE:
        def_macro = (out["cn_yield_down_lag1"] == 1.0) | (out["margin_bull_lag1"] == 0.0) | (out["cn_erp_pct"] < 0.70)
        buy_cond = def_macro & (close > ma40) & (ma20 > ma60) & atr.notna()
        exit_cond = (close < ma60) | ((~def_macro) & (close < ma40))
        stop_mult = float(params["bond_stop_atr"]) if sym in CN_BOND_ETFS else float(params["std_stop_atr"])
        out["priority"] = 0.95 if sym in CN_BOND_ETFS else (0.90 if sym == "518880.SH" else 0.85)
    else:
        eq_macro = (out["cn_erp_pct"] >= float(params["erp_cheap_pct"])) & (out["margin_bull_lag1"] == 1.0)
        buy_cond = (
            eq_macro
            & (out["eq_ir40_rank"] <= float(params["eq_top_k"]))
            & (out["eq_ir40"] > 0.2)
            & (close > ma40)
            & (ma20 > ma60)
            & atr.notna()
        )
        exit_cond = (close < ma60) | (out["cn_erp_pct"] < 0.25) | (out["eq_ir40_rank"] > 8.0)
        stop_mult = float(params["std_stop_atr"])
        out["priority"] = (10.0 - out["eq_ir40_rank"].fillna(10.0)) / 10.0

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - stop_mult * atr), 0.0)
    return out


def signal_cn_erp_lowvol_wide(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ema15 = close.ewm(span=15, adjust=False, min_periods=15).mean()
    ma120 = close.rolling(120, min_periods=80).mean()
    rsi4 = compute_rsi(close, window=4)
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    ice_veto = compute_ice_volume_veto(out)

    val_ok = out["cn_erp_pct"] >= float(params["erp_min_pct"])
    buy_cond = (
        val_ok
        & (close > ma120)
        & (atr_pct <= float(params["max_atr_pct"]))
        & (rsi4 <= float(params["rsi_entry"]))
        & (~ice_veto)
        & atr.notna()
        & ema15.notna()
    )
    exit_cond = (close >= ema15) | (close < ma120)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = (1.0 - atr_pct).fillna(0.0)
    return out


def prepare_us_32_etf_frames(
    us_1d: dict[str, pd.DataFrame],
    us_factor_etfs: dict[str, pd.DataFrame],
    us_etf_map: dict[str, bool],
    us_macro_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build pure 32-ETF US universe (zero single-stock survivorship bias) with VIX/Credit & causal CS IR60/IR120."""
    if "HYG" not in us_1d or "IEF" not in us_1d:
        return {}

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for col in ["vix", "vix3m"]:
        macro[col] = pd.to_numeric(macro[col], errors="coerce").ffill()
    macro["vix_ratio"] = macro["vix"] / macro["vix3m"].replace(0.0, np.nan)

    hyg = us_1d["HYG"].sort_values("timestamp").copy()
    ief = us_1d["IEF"].sort_values("timestamp").copy()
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

    macro_full = pd.merge(macro[["date", "vix_ratio"]], cred[["date", "credit_bull_50"]], on="date", how="inner")

    pool: dict[str, pd.DataFrame] = {}
    for sym, df in us_1d.items():
        if us_etf_map.get(sym, False) and df is not None and not df.empty:
            pool[sym] = df.sort_values("timestamp").reset_index(drop=True)
    for sym, df in us_factor_etfs.items():
        if df is not None and not df.empty:
            pool[sym] = df.sort_values("timestamp").reset_index(drop=True)

    series_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym, df in pool.items()
    }
    close_panel = pd.DataFrame(series_map).sort_index()
    r1 = close_panel.pct_change(1, fill_method=None)

    roc60 = close_panel.pct_change(60, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(60.0)
    cs_ir60_pct = (roc60 / vol60.replace(0.0, np.nan)).rank(axis=1, pct=True)

    roc120 = close_panel.pct_change(120, fill_method=None)
    vol120 = r1.rolling(120, min_periods=80).std() * np.sqrt(120.0)
    cs_ir120_pct = (roc120 / vol120.replace(0.0, np.nan)).rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym, df in pool.items():
        work = df.sort_values("timestamp").copy()
        work["date"] = _us_date_key(work["timestamp"])
        work["cs_ir60_pct"] = work["timestamp"].map(cs_ir60_pct[sym])
        work["cs_ir120_pct"] = work["timestamp"].map(cs_ir120_pct[sym])
        merged = pd.merge(work, macro_full, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        out[sym] = merged
    return out


def signal_us_factor_etf_pullback(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    sma200 = close.rolling(200, min_periods=120).mean()
    ema10 = close.ewm(span=10, adjust=False, min_periods=10).mean()
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    rsi3 = compute_rsi(close, window=3)
    atr = compute_atr(out, 14)

    macro_ok = (out["vix_ratio"] < 0.98) & (out["credit_bull_50"] == 1.0)
    buy_cond = (
        macro_ok
        & (close > sma200)
        & (out["cs_ir60_pct"] >= float(params["cs_ir_min"]))
        & (rsi3 <= float(params["rsi_entry"]))
        & (close <= ema10 - float(params["dip_atr_mult"]) * atr)
        & atr.notna()
        & ema12.notna()
    )
    exit_cond = (close >= ema12) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = out["cs_ir60_pct"].fillna(0.0)
    return out


def signal_us_vol_managed_trend(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ret1 = close.pct_change(1)
    vol20 = ret1.rolling(20, min_periods=15).std()
    vol120_med = vol20.rolling(120, min_periods=60).median()
    vol_ratio = vol20 / vol120_med.replace(0.0, np.nan)

    sma50 = close.rolling(50, min_periods=50).mean()
    sma100 = close.rolling(100, min_periods=75).mean()
    sma200 = close.rolling(200, min_periods=120).mean()
    atr = compute_atr(out, 14)

    buy_cond = (
        (close > sma100)
        & (sma50 > sma200)
        & (out["cs_ir120_pct"] >= float(params["cs_ir_min"]))
        & (vol_ratio <= float(params["vol_entry_max"]))
        & atr.notna()
    )
    exit_cond = (vol_ratio >= float(params["vol_exit_min"])) | (close < sma100)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = out["cs_ir120_pct"].fillna(0.0)
    return out
