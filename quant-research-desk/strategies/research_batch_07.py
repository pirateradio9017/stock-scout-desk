"""Research Batch 07: Four orthogonal non-OHLCV / macro-factor / cross-asset mechanisms.

1. us_vix_credit_regime_v7: US Options VIX/VIX3M contango + HYG/IEF credit risk-on + VIX spike mean-reversion entry/exit
2. us_macro_rate_vol_etf_v7: US 26-ETF ONLY (zero single-stock survivorship bias) TNX/VIX/Credit cross-asset macro regime switching
3. cn_turnover_margin_velocity_v7: CN 81-symbol (incl. 21 delisted) abnormal dollar-turnover contraction + T-1 margin expansion + retail volume euphoria exit
4. cn_macro_yield_gold_div_etf_v7: CN 16-ETF zero-stamp-duty macro regime switching (Equity Sector ETFs vs Gold/Dividend/Bank defensive triad) guided by STRICT T-1 China 10Y bond yield & T-1 All-A margin flow
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_bbi, compute_ice_volume_veto
from desk.models import StrategySpec


SPEC_US_VIX_CREDIT_V7 = StrategySpec(
    strategy_id="us_vix_credit_regime_v7",
    name="US Options VIX/VIX3M Contango + HYG/IEF Credit + VIX-Spike Reversion",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "当期权市场保持健康升水(VIX/VIX3M<0.98)且高收益债信用利差健康(HYG/IEF>MA50)时，"
        "VIX短期脉冲至10日均值1.05倍以上代表机构恐慌性买入短期保护性看跌期权；"
        "随着隐含波动率回落至VIX 10日均线下方，期权做市商解除对冲空头推动趋势良好的强势股修复上涨。"
    ),
    invalidation_regime=(
        "突发宏观信用危机使VIX期限结构迅速倒挂(VIX>VIX3M)并伴随高收益债同步崩盘。"
    ),
    trial_count=4,
    params={
        "vix_ratio_max": 0.98,
        "vix_spike_mult": 1.05,
        "cs_rs_min": 0.55,
        "ret2d_max": -0.02,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_VIX_CREDIT",
)


SPEC_US_MACRO_ETF_V7 = StrategySpec(
    strategy_id="us_macro_rate_vol_etf_v7",
    name="US 26-ETF Multi-Asset Macro Regime (VIX Term Structure + TNX + HYG/IEF)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "仅在26只高流动性跨资产ETF(股/债/金/宗/行业，消除个股退市幸存者偏差)上按宏观Regime动态切换："
        "VIX升水且信用扩张期配置风险调整动量领涨的股票/行业ETF；当VIX趋近倒挂或10年美债利率下行期，"
        "切换至美债(TLT/IEF)、黄金(GLD/SLV)与防御板块ETF，捕获跨资产配置再平衡流。"
    ),
    invalidation_regime=(
        "股债金高相关性齐跌(如极端美元流动性冲击)导致进攻与防御资产同步触发止损。"
    ),
    trial_count=4,
    params={
        "cs_ir_min": 0.70,
        "stop_atr_mult": 2.2,
    },
    correlation_cluster="US_MACRO_ETF",
)


SPEC_CN_TURNOVER_MARGIN_V7 = StrategySpec(
    strategy_id="cn_turnover_margin_velocity_v7",
    name="CN 81-Symbol Abnormal Turnover Contraction + T-1 Margin Flow + Euphoria Exit",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股散户倾向在情绪亢奋时蜂拥追逐高异常成交额标的，而在缩量潜伏期交出廉价筹码。"
        "在严格T-1滞后的全市场两融余额扩张(融资余额>60日均线)且通过量价否决门护航下，"
        "买入横截面异常成交额收缩(20日均额/120日均额位于后40%且低波ATR<=3.0%)、站稳BBI与MA60的稳健趋势标的，"
        "并在散户情绪爆发致单日成交额飙升至20日均额2.4倍以上时顺势向追高盘派发离场。"
    ),
    invalidation_regime=(
        "A股流动性彻底枯竭的长期单边阴跌，或T+1隔夜跳空低开导致止损失效。"
    ),
    trial_count=4,
    params={
        "cs_abn_max": 0.40,
        "abn_ratio_max": 0.85,
        "spike_exit_mult": 2.4,
        "max_atr_pct": 0.030,
        "stop_atr_mult": 1.6,
    },
    correlation_cluster="CN_TURNOVER_MARGIN",
)


SPEC_CN_MACRO_YIELD_ETF_V7 = StrategySpec(
    strategy_id="cn_macro_yield_gold_div_etf_v7",
    name="CN 16-ETF Zero-Stamp-Duty Macro Regime (T-1 CN10Y Yield + T-1 Margin Flow)",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股16只免印花税ETF同时涵盖周期成长行业与防御避险三剑客(黄金ETF 518880.SH、红利ETF 510880.SH、银行ETF 512800.SH)。"
        "利用严格T-1滞后的中国10年期国债收益率趋势与全市场两融余额动量：两融扩张且沪深300多头时轮动强势股票ETF，"
        "两融收缩或10年国债收益率下行期切换至黄金/红利/银行防御ETF，赚取国内跨资产宏观配置溢价。"
    ),
    invalidation_regime=(
        "国内滞胀环境下利率急升叠加两融去杠杆导致黄金、红利与权益资产同步回调。"
    ),
    trial_count=4,
    params={
        "eq_top_k": 3,
        "eq_exit_rank": 6,
        "stop_atr_mult": 1.6,
    },
    correlation_cluster="CN_MACRO_ETF",
)


def _us_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def _cn_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()


def prepare_us_macro_v7_frames(
    frames_1d: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
    etf_only: bool = False,
    etf_map: dict[str, bool] | None = None,
) -> dict[str, pd.DataFrame]:
    """Attach strictly contemporaneous VIX/VIX3M, TNX/IRX, HYG/IEF credit spread, and causal CS ranks."""
    if "HYG" not in frames_1d or "IEF" not in frames_1d:
        return {}

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    # Forward-fill isolated 2-3 holiday NaNs strictly causally (past value only)
    for col in ["vix", "vix3m", "tnx", "irx"]:
        if col in macro.columns:
            macro[col] = pd.to_numeric(macro[col], errors="coerce").ffill()
    macro["vix_ratio"] = macro["vix"] / macro["vix3m"].replace(0.0, np.nan)
    macro["vix_ma10"] = macro["vix"].rolling(10, min_periods=5).mean()
    macro["tnx_ma40"] = macro["tnx"].rolling(40, min_periods=20).mean()
    macro["tnx_falling"] = (macro["tnx"] < macro["tnx_ma40"]).astype(float)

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
    cred["credit_bull_60"] = (cred["hyg_ief"] > cred["hyg_ief"].rolling(60, min_periods=40).mean()).astype(float)

    macro_full = pd.merge(
        macro[["date", "vix", "vix3m", "vix_ratio", "vix_ma10", "tnx", "tnx_falling"]],
        cred[["date", "credit_bull_50", "credit_bull_60"]],
        on="date",
        how="inner",
    )

    etf_map = etf_map or {}
    target_syms = [
        sym
        for sym, df in frames_1d.items()
        if df is not None and not df.empty and (not etf_only or etf_map.get(sym, False))
    ]
    series_map = {
        sym: frames_1d[sym].sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym in target_syms
    }
    close_panel = pd.DataFrame(series_map).sort_index()
    ret1 = close_panel.pct_change(1, fill_method=None)
    roc60 = close_panel.pct_change(60, fill_method=None)
    cs_rs60_pct = roc60.rank(axis=1, pct=True)

    roc40 = close_panel.pct_change(40, fill_method=None)
    vol40 = ret1.rolling(40, min_periods=25).std() * np.sqrt(40.0)
    ir40 = roc40 / vol40.replace(0.0, np.nan)
    cs_ir40_pct = ir40.rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym in target_syms:
        work = frames_1d[sym].sort_values("timestamp").copy()
        work["date"] = _us_date_key(work["timestamp"])
        work["cs_rs60_pct"] = work["timestamp"].map(cs_rs60_pct[sym])
        work["cs_ir40_pct"] = work["timestamp"].map(cs_ir40_pct[sym])
        merged = pd.merge(work, macro_full, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        out[sym] = merged
    return out


def signal_us_vix_credit_regime(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    sma150 = close.rolling(150, min_periods=100).mean()
    ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
    ret2d = close.pct_change(2)
    atr = compute_atr(out, 14)

    macro_ok = (
        (out["vix_ratio"] < float(params["vix_ratio_max"]))
        & (out["credit_bull_50"] == 1.0)
        & (out["vix"] >= out["vix_ma10"] * float(params["vix_spike_mult"]))
    )
    stock_ok = (
        (close > sma150)
        & (out["cs_rs60_pct"] >= float(params["cs_rs_min"]))
        & (ret2d <= float(params["ret2d_max"]))
    )

    buy_cond = macro_ok & stock_ok & atr.notna() & ema8.notna()
    exit_cond = (out["vix"] <= out["vix_ma10"]) | (close >= ema8) | (out["vix_ratio"] >= 1.05)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = out["cs_rs60_pct"].fillna(0.0)
    return out


US_DEFENSIVE_ETFS = {"TLT", "IEF", "GLD", "SLV", "XLU", "XLP"}
US_INFLATION_ETFS = {"XLE", "GLD", "SLV", "XLB"}


def signal_us_macro_etf_regime(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    sym = str(out["symbol"].iloc[0]).upper() if "symbol" in out.columns and not out.empty else ""
    close = out["close"]
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    sma60 = close.rolling(60, min_periods=45).mean()
    sma100 = close.rolling(100, min_periods=75).mean()
    atr = compute_atr(out, 14)

    risk_on = (out["vix_ratio"] < 1.0) & (out["credit_bull_60"] == 1.0)
    if sym in US_DEFENSIVE_ETFS:
        def_macro = (out["tnx_falling"] == 1.0) | (out["vix_ratio"] >= 0.95) | (out["credit_bull_60"] == 0.0)
        buy_cond = def_macro & (close > ema20) & (close > sma60) & (out["cs_ir40_pct"] >= 0.60) & atr.notna()
        exit_cond = (close < ema20) | ((~def_macro) & (out["cs_ir40_pct"] < 0.40))
    elif sym in US_INFLATION_ETFS:
        inf_macro = (out["tnx_falling"] == 0.0) | risk_on
        buy_cond = inf_macro & (close > ema20) & (close > sma100) & (out["cs_ir40_pct"] >= float(params["cs_ir_min"])) & atr.notna()
        exit_cond = (close < ema20) | (out["vix_ratio"] >= 1.08)
    else:
        buy_cond = risk_on & (close > ema20) & (close > sma100) & (out["cs_ir40_pct"] >= float(params["cs_ir_min"])) & atr.notna()
        exit_cond = (~risk_on) | (close < ema20) | (out["vix_ratio"] >= 1.05)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = out["cs_ir40_pct"].fillna(0.0)
    return out


def prepare_cn_turnover_margin_v7_frames(
    frames_1d: dict[str, pd.DataFrame],
    cn_margin_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach cross-sectional abnormal dollar-turnover ratio (amount_20d / amount_120d) & STRICT T-1 margin flow."""
    margin = cn_margin_df.copy()
    margin["date"] = pd.to_datetime(margin["date"]).dt.normalize()
    margin = margin.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    # STRICT T-1 PUBLICATION LAG: Bar N close ONLY sees Day N-1 published margin balance!
    margin["margin_bal_lag1"] = pd.to_numeric(margin["margin_balance"], errors="coerce").shift(1)
    margin["margin_ma60_lag1"] = margin["margin_bal_lag1"].rolling(60, min_periods=40).mean()
    margin["margin_expanding_lag1"] = (margin["margin_bal_lag1"] > margin["margin_ma60_lag1"]).astype(float)
    margin_reg = margin[["date", "margin_expanding_lag1"]]

    abn_series = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        w = df.sort_values("timestamp").drop_duplicates("timestamp").copy()
        w["date"] = _cn_date_key(w["timestamp"])
        amt = w.set_index("date")["amount"]
        amt20 = amt.rolling(20, min_periods=15).mean()
        amt120 = amt.rolling(120, min_periods=60).mean()
        abn_series[sym] = amt20 / amt120.replace(0.0, np.nan)

    abn_panel = pd.DataFrame(abn_series).sort_index()
    cs_abn_pct = abn_panel.rank(axis=1, pct=True)

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if sym not in abn_series:
            continue
        work = df.sort_values("timestamp").copy()
        work["date"] = _cn_date_key(work["timestamp"])
        work["abn_turn_ratio"] = work["date"].map(abn_series[sym])
        work["cs_abn_pct"] = work["date"].map(cs_abn_pct[sym])
        merged = pd.merge(work, margin_reg, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        out[sym] = merged
    return out


def signal_cn_turnover_margin(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    open_ = out["open"]
    amt = out["amount"]

    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=45).mean()
    bbi = compute_bbi(close)
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    amt_ma20 = amt.rolling(20, min_periods=15).mean()
    ice_veto = compute_ice_volume_veto(out)

    quiet_accum = (
        (out["cs_abn_pct"] <= float(params["cs_abn_max"]))
        & (out["abn_turn_ratio"] <= float(params["abn_ratio_max"]))
    )
    trend_resume = (
        (out["margin_expanding_lag1"] == 1.0)
        & (close > ma60)
        & (close > ma20)
        & (close > bbi)
        & (close > open_)
        & (atr_pct <= float(params["max_atr_pct"]))
        & (~ice_veto)
    )

    buy_cond = quiet_accum & trend_resume & atr.notna() & amt_ma20.notna()
    euphoria_exit = amt >= float(params["spike_exit_mult"]) * amt_ma20
    exit_cond = euphoria_exit | (close < ma20) | (out["margin_expanding_lag1"] == 0.0)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = 1.0 - out["cs_abn_pct"].fillna(1.0)
    return out


CN_DEFENSIVE_ETFS = {"518880.SH", "510880.SH", "512800.SH"}


def prepare_cn_macro_yield_etf_v7_frames(
    frames_1d: dict[str, pd.DataFrame],
    etf_map: dict[str, bool],
    cn_bond_yield_df: pd.DataFrame,
    cn_margin_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build 16-ETF CN cross-asset pool with STRICT T-1 lagged China 10Y bond yield & margin momentum."""
    if "510300.SH" not in frames_1d:
        return {}

    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    # STRICT T-1 PUBLICATION LAG on bond yields
    by["cn_10y_lag1"] = pd.to_numeric(by["cn_10y"], errors="coerce").ffill().shift(1)
    by["cn_10y_ma60_lag1"] = by["cn_10y_lag1"].rolling(60, min_periods=40).mean()
    by["cn_yield_falling_lag1"] = (by["cn_10y_lag1"] < by["cn_10y_ma60_lag1"]).astype(float)

    mg = cn_margin_df.copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    # STRICT T-1 PUBLICATION LAG on margin balance
    mg["margin_bal_lag1"] = pd.to_numeric(mg["margin_balance"], errors="coerce").ffill().shift(1)
    mg["margin_ma40_lag1"] = mg["margin_bal_lag1"].rolling(40, min_periods=25).mean()
    mg["margin_bull_lag1"] = (mg["margin_bal_lag1"] > mg["margin_ma40_lag1"]).astype(float)

    hs300 = frames_1d["510300.SH"].sort_values("timestamp").copy()
    hs300["date"] = _cn_date_key(hs300["timestamp"])
    hs300["hs300_bull_60"] = (hs300["close"] > hs300["close"].rolling(60, min_periods=45).mean()).astype(float)

    macro = pd.merge(hs300[["date", "hs300_bull_60"]], mg[["date", "margin_bull_lag1"]], on="date", how="inner")
    macro = pd.merge(macro, by[["date", "cn_yield_falling_lag1"]], on="date", how="inner")

    pool = {
        sym: df.sort_values("timestamp").reset_index(drop=True)
        for sym, df in frames_1d.items()
        if etf_map.get(sym, False) and df is not None and not df.empty
    }

    eq_series = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym, df in pool.items()
        if sym not in CN_DEFENSIVE_ETFS
    }
    eq_panel = pd.DataFrame(eq_series).sort_index()
    eq_ret1 = eq_panel.pct_change(1, fill_method=None)
    eq_roc40 = eq_panel.pct_change(40, fill_method=None)
    eq_vol40 = eq_ret1.rolling(40, min_periods=25).std() * np.sqrt(40.0)
    eq_ir40 = eq_roc40 / eq_vol40.replace(0.0, np.nan)
    eq_rank = eq_ir40.rank(axis=1, ascending=False, method="min")

    out: dict[str, pd.DataFrame] = {}
    for sym, df in pool.items():
        work = df.sort_values("timestamp").copy()
        work["date"] = _cn_date_key(work["timestamp"])
        if sym in eq_series:
            work["eq_ir40_rank"] = work["timestamp"].map(eq_rank[sym])
            work["eq_ir40"] = work["timestamp"].map(eq_ir40[sym])
        else:
            work["eq_ir40_rank"] = np.nan
            work["eq_ir40"] = np.nan
        merged = pd.merge(work, macro, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        out[sym] = merged
    return out


def signal_cn_macro_yield_etf(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    sym = str(out["symbol"].iloc[0]).upper() if "symbol" in out.columns and not out.empty else ""
    close = out["close"]
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=45).mean()
    atr = compute_atr(out, 14)

    risk_on = (out["margin_bull_lag1"] == 1.0) & (out["hs300_bull_60"] == 1.0)
    def_mode = (out["margin_bull_lag1"] == 0.0) | (out["cn_yield_falling_lag1"] == 1.0)

    if sym in CN_DEFENSIVE_ETFS:
        buy_cond = def_mode & (close > ma20) & (close > ma60) & atr.notna()
        exit_cond = (close < ma20) | ((~def_mode) & (close < ma60))
        out["priority"] = 0.90 if sym == "518880.SH" else (0.85 if sym == "510880.SH" else 0.80)
    else:
        buy_cond = (
            risk_on
            & (out["eq_ir40_rank"] <= float(params["eq_top_k"]))
            & (out["eq_ir40"] > 0.3)
            & (close > ma20)
            & (close > ma60)
            & atr.notna()
        )
        exit_cond = (~risk_on) | (close < ma20) | (out["eq_ir40_rank"] > float(params["eq_exit_rank"]))
        out["priority"] = (10.0 - out["eq_ir40_rank"].fillna(10.0)) / 10.0

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    return out
