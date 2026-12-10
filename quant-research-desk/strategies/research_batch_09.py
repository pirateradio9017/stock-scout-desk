"""Research Batch 09: Sector-ETF spillover leaders & continuous multi-factor composite rank long-horizon swings.

1. us_sector_etf_spillover_leader_v9: US sector-ETF non-informed outflow spillover into sector relative-strength leaders (avoids toxic single-stock blowups & diversifies entry dates across 11 sectors)
2. us_multifactor_rank_swing_v9: US 129-symbol continuous multi-factor composite rank (120d IR + low-vol + FIP smoothness) multi-week swing under VIX/Credit bull
3. cn_multifactor_rank_macro_v9: CN 81-symbol (incl. 21 delisted) continuous multi-factor composite rank (60d IR + low-vol + abnormal-turnover contraction) + T-1 margin/bond liquidity gate + long hold
4. cn_etf_risk_parity_trend_v9: CN 16 zero-stamp-duty ETFs continuous vol-adjusted trend rank + MA40 low-churn swing + T-1 macro regime
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from desk.indicators import compute_atr, compute_ice_volume_veto
from desk.models import StrategySpec


SPEC_US_SECTOR_SPILLOVER_V9 = StrategySpec(
    strategy_id="us_sector_etf_spillover_leader_v9",
    name="US Sector-ETF Outflow Spillover into Sector Relative-Strength Leaders",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "Batch 08证明平静日单票独立暴跌存在知情卖方逆向选择(OOS t=-0.43)；"
        "当对应行业ETF本身出现3日被动赎回回调(<=-2.5%)且行业仍处SMA150多头、VIX升水与信用健康时，"
        "行业内60日跑赢本行业ETF且跌幅未显著偏离行业的强势龙头所受抛压为非知情篮子溢出卖盘，"
        "承接后在行业ETF或个股修复至EMA8时离场，且各行业在不同周期轮动回调天然分散入场日。"
    ),
    invalidation_regime=(
        "行业基本面遭遇系统性监管/周期拐点导致行业ETF持续跌破SMA150并带动龙头补跌。"
    ),
    trial_count=4,
    params={
        "sec_dip_3d": -0.025,
        "stk_dip_3d": -0.020,
        "max_lag_vs_sec": -0.030,
        "stop_atr_mult": 2.5,
    },
    correlation_cluster="US_SEC_SPILLOVER",
)


SPEC_US_MULTIFACTOR_SWING_V9 = StrategySpec(
    strategy_id="us_multifactor_rank_swing_v9",
    name="US 129-Symbol Continuous Multi-Factor Rank (IR120 + LowVol + FIP) Long Swing",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "摒弃易过拟合的多重二元AND阈值，将120日风险调整动量(IR)、60日低实现波动率(BAB)与60日上涨天数比例(FIP平滑度)"
        "合成为连续横截面复合秩分数(0~1)；在期权升水与高收益债信用健康期持有前20%高分标的并拉长持有期至SMA50/分数跌破0.55退出，"
        "放大单笔毛收益以彻底稀释20 bps往返摩擦。"
    ),
    invalidation_regime=(
        "剧烈动量反转或低波质量因子长期跑输高Beta垃圾股。"
    ),
    trial_count=4,
    params={
        "score_entry": 0.80,
        "score_exit": 0.55,
        "stop_atr_mult": 3.0,
    },
    correlation_cluster="US_MF_SWING",
)


SPEC_CN_MULTIFACTOR_MACRO_V9 = StrategySpec(
    strategy_id="cn_multifactor_rank_macro_v9",
    name="CN 81-Symbol Continuous Multi-Factor Rank (IR60 + LowVol + QuietTurn) + T-1 Macro",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在81只A股(含21只退市样本)中用连续横截面复合秩替代脆弱二元规则："
        "40% 60日信息比 + 35% 60日低波动 + 25% 异常成交额收缩(缩量潜伏)，叠加严格T-1两融扩张或10年国债利率下行流动性门禁"
        "与量价否决门；以MA30/复合分跌破0.50/单日爆量2.6x作为中线退出，降低换手磨损并捕获机构抱团溢价。"
    ),
    invalidation_regime=(
        "A股系统性熊市流动性冻结或低波稳健白马板块集体风格崩塌。"
    ),
    trial_count=4,
    params={
        "score_entry": 0.78,
        "score_exit": 0.50,
        "max_atr_pct": 0.028,
        "spike_exit_mult": 2.6,
        "stop_atr_mult": 2.0,
    },
    correlation_cluster="CN_MF_MACRO",
)


SPEC_CN_ETF_RP_TREND_V9 = StrategySpec(
    strategy_id="cn_etf_risk_parity_trend_v9",
    name="CN 16-ETF Continuous Vol-Adjusted Trend Rank + MA40 Low-Churn Swing",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在16只免印花税A股ETF池上以连续风险调整趋势分(50% 60日信息比秩 + 50% 60日阳线平稳度秩)遴选前28%领涨品种，"
        "配合严格T-1两融/国债利率门禁切换权益与防御三剑客(黄金/红利/银行ETF)，并将离场线放宽至MA40与移动跟踪止损，"
        "消除MA20高频假破位磨损，把17~19 bps低成本优势转化为中线趋势收益。"
    ),
    invalidation_regime=(
        "A股全市场跨资产无趋势宽幅拉锯，所有行业与黄金/红利ETF均围绕MA40反复穿插。"
    ),
    trial_count=4,
    params={
        "score_entry": 0.72,
        "score_exit": 0.40,
        "stop_atr_mult": 2.0,
        "trail_atr_mult": 2.2,
    },
    correlation_cluster="CN_ETF_RP",
)


CLUSTER_TO_SECTOR_ETF: dict[str, str] = {
    "US_SEMI": "SMH",
    "US_TECH": "XLK",
    "US_FIN": "XLF",
    "US_ENERGY": "XLE",
    "US_HEALTH": "XLV",
    "US_IND": "XLI",
    "US_CONS": "XLY",
    "US_STAPLE": "XLP",
    "US_UTIL": "XLU",
    "US_MAT": "XLB",
    "US_COMM": "QQQ",
    "US_AUTO": "XLY",
    "US_REIT": "IYR",
    "US_BROAD": "SPY",
    "US_SMALL": "IWM",
    "US_RATES": "TLT",
    "US_COMMOD": "GLD",
    "US_INTL": "EFA",
    "US_CREDIT": "HYG",
}

CN_DEFENSIVE_ETFS = {"518880.SH", "510880.SH", "512800.SH"}


def _us_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def _cn_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()


def prepare_us_batch09_frames(
    frames_1d: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
    cluster_map: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal VIX/Credit macro, matched Sector-ETF stats, and continuous Multi-Factor composite rank."""
    if "HYG" not in frames_1d or "IEF" not in frames_1d or "SPY" not in frames_1d:
        return {}

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for col in ["vix", "vix3m"]:
        macro[col] = pd.to_numeric(macro[col], errors="coerce").ffill()
    macro["vix_ratio"] = macro["vix"] / macro["vix3m"].replace(0.0, np.nan)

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
        macro[["date", "vix_ratio"]],
        cred[["date", "credit_bull_50", "credit_bull_60"]],
        on="date",
        how="inner",
    )

    # Precompute causal Sector ETF indicator tables keyed by date
    sec_tables: dict[str, pd.DataFrame] = {}
    for etf_sym in set(CLUSTER_TO_SECTOR_ETF.values()):
        if etf_sym not in frames_1d:
            continue
        edf = frames_1d[etf_sym].sort_values("timestamp").copy()
        edf["date"] = _us_date_key(edf["timestamp"])
        c = edf["close"]
        edf["sec_ret3d"] = c.pct_change(3)
        edf["sec_ret60d"] = c.pct_change(60)
        edf["sec_bull_150"] = (c > c.rolling(150, min_periods=100).mean()).astype(float)
        edf["sec_above_ema8"] = (c >= c.ewm(span=8, adjust=False, min_periods=8).mean()).astype(float)
        sec_tables[etf_sym] = edf[["date", "sec_ret3d", "sec_ret60d", "sec_bull_150", "sec_above_ema8"]].drop_duplicates("date", keep="last")

    # Continuous Multi-Factor Composite Rank across all 129 US symbols (strictly row-by-row axis=1)
    series_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym, df in frames_1d.items()
        if df is not None and not df.empty
    }
    close_panel = pd.DataFrame(series_map).sort_index()
    ret1 = close_panel.pct_change(1, fill_method=None)
    roc120 = close_panel.pct_change(120, fill_method=None)
    vol120 = ret1.rolling(120, min_periods=80).std() * np.sqrt(120.0)
    ir120 = roc120 / vol120.replace(0.0, np.nan)
    vol60 = ret1.rolling(60, min_periods=40).std()
    fip60 = (ret1 > 0).astype(float).rolling(60, min_periods=40).mean()

    r_mom = ir120.rank(axis=1, pct=True)
    r_lowvol = (-vol60).rank(axis=1, pct=True)
    r_fip = fip60.rank(axis=1, pct=True)
    mf_score_panel = 0.40 * r_mom + 0.30 * r_lowvol + 0.30 * r_fip

    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        sec_sym = CLUSTER_TO_SECTOR_ETF.get(cluster_map.get(sym, ""), "SPY")
        sec_df = sec_tables.get(sec_sym, sec_tables["SPY"])

        work = df.sort_values("timestamp").copy()
        work["date"] = _us_date_key(work["timestamp"])
        work["mf_score"] = work["timestamp"].map(mf_score_panel[sym])
        merged = pd.merge(work, macro_full, on="date", how="inner")
        merged = pd.merge(merged, sec_df, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        out[sym] = merged
    return out


def signal_us_sector_spillover(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    sma200 = close.rolling(200, min_periods=120).mean()
    ema8 = close.ewm(span=8, adjust=False, min_periods=8).mean()
    ret3d = close.pct_change(3)
    ret60d = close.pct_change(60)
    atr = compute_atr(out, 14)

    macro_ok = (out["vix_ratio"] < 0.98) & (out["credit_bull_50"] == 1.0) & (out["sec_bull_150"] == 1.0)
    sector_dip = out["sec_ret3d"] <= float(params["sec_dip_3d"])
    leader_spillover = (
        (close > sma200)
        & (ret60d > out["sec_ret60d"])
        & (ret3d <= float(params["stk_dip_3d"]))
        & ((ret3d - out["sec_ret3d"]) >= float(params["max_lag_vs_sec"]))
    )

    buy_cond = macro_ok & sector_dip & leader_spillover & atr.notna() & ema8.notna()
    exit_cond = (out["sec_above_ema8"] == 1.0) | (close >= ema8) | (close < sma200)

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = (ret60d - out["sec_ret60d"]).fillna(0.0)
    return out


def signal_us_multifactor_swing(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=120).mean()
    atr = compute_atr(out, 14)

    macro_ok = (out["vix_ratio"] < 1.0) & (out["credit_bull_60"] == 1.0)
    buy_cond = (
        macro_ok
        & (out["mf_score"] >= float(params["score_entry"]))
        & (close > sma50)
        & (close > sma200)
        & (close <= ema20 + 1.0 * atr)
        & atr.notna()
    )
    exit_cond = (
        (out["mf_score"] < float(params["score_exit"]))
        | (close < sma50)
        | ((out["credit_bull_60"] == 0.0) & (out["vix_ratio"] >= 1.02))
    )

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["trailing_stop_price"] = np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr)
    out["priority"] = out["mf_score"].fillna(0.0)
    return out


def prepare_cn_batch09_frames(
    frames_1d: dict[str, pd.DataFrame],
    etf_map: dict[str, bool],
    cn_bond_yield_df: pd.DataFrame,
    cn_margin_df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Build (cn_all_81_mf, cn_16_etf_rp) frames with STRICT T-1 bond/margin lags & continuous CS factor ranks."""
    if "510300.SH" not in frames_1d:
        return {}, {}

    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    by["cn_10y_lag1"] = pd.to_numeric(by["cn_10y"], errors="coerce").ffill().shift(1)
    by["cn_10y_ma60_lag1"] = by["cn_10y_lag1"].rolling(60, min_periods=40).mean()
    by["cn_yield_down_lag1"] = (by["cn_10y_lag1"] < by["cn_10y_ma60_lag1"]).astype(float)

    mg = cn_margin_df.copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    mg["margin_bal_lag1"] = pd.to_numeric(mg["margin_balance"], errors="coerce").ffill().shift(1)
    mg["margin_ma60_lag1"] = mg["margin_bal_lag1"].rolling(60, min_periods=40).mean()
    mg["margin_bull_lag1"] = (mg["margin_bal_lag1"] > mg["margin_ma60_lag1"]).astype(float)

    hs300 = frames_1d["510300.SH"].sort_values("timestamp").copy()
    hs300["date"] = _cn_date_key(hs300["timestamp"])
    hs300["hs300_bull_60"] = (hs300["close"] > hs300["close"].rolling(60, min_periods=45).mean()).astype(float)

    macro = pd.merge(hs300[["date", "hs300_bull_60"]], mg[["date", "margin_bull_lag1"]], on="date", how="inner")
    macro = pd.merge(macro, by[["date", "cn_yield_down_lag1"]], on="date", how="inner")

    # 1. All 81 CN symbols continuous multi-factor composite (IR60 + LowVol + Quiet Abnormal Turnover)
    c_map = {}
    abn_map = {}
    for sym, df in frames_1d.items():
        if df is None or df.empty:
            continue
        w = df.sort_values("timestamp").drop_duplicates("timestamp").copy()
        w["date"] = _cn_date_key(w["timestamp"])
        c_map[sym] = w.set_index("date")["close"]
        amt = w.set_index("date")["amount"]
        abn_map[sym] = amt.rolling(20, min_periods=15).mean() / amt.rolling(120, min_periods=60).mean().replace(0.0, np.nan)

    c_panel = pd.DataFrame(c_map).sort_index()
    r1_panel = c_panel.pct_change(1, fill_method=None)
    roc60_panel = c_panel.pct_change(60, fill_method=None)
    vol60_panel = r1_panel.rolling(60, min_periods=40).std()
    ir60_panel = roc60_panel / (vol60_panel * np.sqrt(60.0)).replace(0.0, np.nan)
    abn_panel = pd.DataFrame(abn_map).sort_index()

    r_ir60 = ir60_panel.rank(axis=1, pct=True)
    r_lowvol = (-vol60_panel).rank(axis=1, pct=True)
    r_lowturn = (-abn_panel).rank(axis=1, pct=True)
    cn_mf_panel = 0.40 * r_ir60 + 0.35 * r_lowvol + 0.25 * r_lowturn

    cn_all_out: dict[str, pd.DataFrame] = {}
    for sym, df in frames_1d.items():
        if sym not in c_map:
            continue
        work = df.sort_values("timestamp").copy()
        work["date"] = _cn_date_key(work["timestamp"])
        work["cn_mf_score"] = work["date"].map(cn_mf_panel[sym])
        merged = pd.merge(work, macro, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        cn_all_out[sym] = merged

    # 2. 16 CN ETFs continuous risk-parity trend rank (IR60 + FIP60)
    etf_syms = [s for s in c_map if etf_map.get(s, False)]
    etf_c = c_panel[etf_syms]
    etf_r1 = etf_c.pct_change(1, fill_method=None)
    etf_roc60 = etf_c.pct_change(60, fill_method=None)
    etf_vol60 = etf_r1.rolling(60, min_periods=40).std() * np.sqrt(60.0)
    etf_ir60 = etf_roc60 / etf_vol60.replace(0.0, np.nan)
    etf_fip60 = (etf_r1 > 0).astype(float).rolling(60, min_periods=40).mean()
    etf_score_panel = 0.50 * etf_ir60.rank(axis=1, pct=True) + 0.50 * etf_fip60.rank(axis=1, pct=True)

    cn_etf_out: dict[str, pd.DataFrame] = {}
    for sym in etf_syms:
        work = frames_1d[sym].sort_values("timestamp").copy()
        work["date"] = _cn_date_key(work["timestamp"])
        work["etf_rp_score"] = work["date"].map(etf_score_panel[sym])
        merged = pd.merge(work, macro, on="date", how="inner").drop(columns=["date"]).reset_index(drop=True)
        cn_etf_out[sym] = merged

    return cn_all_out, cn_etf_out


def signal_cn_multifactor_macro(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    amt = out["amount"]

    ma30 = close.rolling(30, min_periods=25).mean()
    ma60 = close.rolling(60, min_periods=45).mean()
    amt_ma20 = amt.rolling(20, min_periods=15).mean()
    atr = compute_atr(out, 14)
    atr_pct = atr / close.replace(0.0, np.nan)
    ice_veto = compute_ice_volume_veto(out)

    liq_ok = (out["margin_bull_lag1"] == 1.0) | (out["cn_yield_down_lag1"] == 1.0)
    buy_cond = (
        liq_ok
        & (out["cn_mf_score"] >= float(params["score_entry"]))
        & (close > ma60)
        & (atr_pct <= float(params["max_atr_pct"]))
        & (~ice_veto)
        & atr.notna()
        & amt_ma20.notna()
    )
    euphoria_exit = amt >= float(params["spike_exit_mult"]) * amt_ma20
    exit_cond = (out["cn_mf_score"] < float(params["score_exit"])) | (close < ma30) | euphoria_exit

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["priority"] = out["cn_mf_score"].fillna(0.0)
    return out


def signal_cn_etf_rp_trend(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    sym = str(out["symbol"].iloc[0]).upper() if "symbol" in out.columns and not out.empty else ""
    close = out["close"]
    ma20 = close.rolling(20, min_periods=20).mean()
    ma40 = close.rolling(40, min_periods=30).mean()
    ma60 = close.rolling(60, min_periods=45).mean()
    atr = compute_atr(out, 14)

    if sym in CN_DEFENSIVE_ETFS:
        macro_ok = (out["cn_yield_down_lag1"] == 1.0) | (out["margin_bull_lag1"] == 0.0) | (out["hs300_bull_60"] == 1.0)
    else:
        macro_ok = (out["margin_bull_lag1"] == 1.0) | (out["hs300_bull_60"] == 1.0)

    buy_cond = (
        macro_ok
        & (out["etf_rp_score"] >= float(params["score_entry"]))
        & (close > ma60)
        & (ma20 > ma60)
        & atr.notna()
    )
    exit_cond = (close < ma40) | (out["etf_rp_score"] < float(params["score_exit"]))

    out["signal"] = np.where(buy_cond, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(buy_cond, np.maximum(0.01, close - float(params["stop_atr_mult"]) * atr), 0.0)
    out["trailing_stop_price"] = np.maximum(0.01, close - float(params["trail_atr_mult"]) * atr)
    out["priority"] = out["etf_rp_score"].fillna(0.0)
    return out
