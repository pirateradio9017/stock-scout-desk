"""Research Batch 13: Direction A — Point-in-Time (PIT) Fundamental & Earnings Strategies.

Two strictly causal paradigms built on 100%-covered non-Eastmoney PIT fundamentals:
- US SEC EDGAR XBRL 10-K/10-Q (104/104 stocks, exact filed_date + 1d)
- US yfinance Historical Analyst EPS Surprises (104/104 stocks, exact earnings_date + 1d)
- CN Sina Financial Analysis Indicators (65/65 stocks incl. 21/21 delisted, conservative CSRC statutory deadline)

Paradigm A — Event-Driven Discrete Portfolio Engine (3 slots + 1-per-cluster + vol decay + clustered t > 3.0):
1. us_pit_pead_quality_drift_v13: Real Post-Earnings Announcement Drift (PEAD) + SEC FCF/Accrual Quality
2. us_pit_pead_pullback_cont_v13: Quality Earnings-Winner Short-Term Pullback Continuation
3. cn_pit_quality_trend_pullback_v13: CN (incl. 21 delisted) PIT High-ROE/Cash-Flow Trend Pullback

Paradigm B — Low-Turnover Multi-Factor Cross-Cluster Portfolio Rebalance Engine (excess-over-rf daily t > 3.0):
4. us_pit_qmj_fcf_buyback_qtr_v13: US SEC QMJ (ROA + FCF + Low Accruals + Net Buyback) Cross-Cluster Quarterly
5. us_pit_quality_pead_blend_port_v13: US SEC Quality + Real Earnings Surprise Cross-Cluster Monthly Blend
6. cn_pit_quality_val_bond_gold_qtr_v13: CN (incl. 21 delisted) PIT ROE/CF/Value + Bond/Gold Quarterly Mix
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.fundamentals import align_pit_to_bars, bar_local_date
from desk.indicators import compute_atr
from desk.models import StrategySpec
from strategies.research_batch_12_portfolio import _cap_and_normalize, _close_matrix

# ---------------------------------------------------------------------------
# Strategy Specifications
# ---------------------------------------------------------------------------

SPEC_US_PEAD_DRIFT_V13 = StrategySpec(
    strategy_id="us_pit_pead_quality_drift_v13",
    name="US PIT Real Earnings Surprise PEAD + SEC Cash-Flow Quality Drift",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "依托Bernard-Thomas(1989)盈余公告后漂移(PEAD)与Sloan(1996)现金流质量检验："
        "仅在真实财报公告生效次日后(彻底避开盘前/盘后跳空偷看)，筛选实际EPS超预期>=5%、"
        "且最新SEC 10-K/10-Q自由现金流/总资产>2%、低应计(<3%)、ROA>3%的真盈利公司，在大盘多头与温和确认涨幅下持有约30交易日漂移期。"
        "对手盘为卖方分析师盈利上修锚定滞后及买方机构投委会缓慢调仓资金流。"
    ),
    invalidation_regime=(
        "高频财报语义交易彻底抹平公告后4-6周漂移，或系统性宏观熊市引发好财报标的同步被无差别抛售。"
    ),
    trial_count=6,
    params={"min_surprise_pct": 5.0, "max_hold_cal_days": 42, "stop_atr_mult": 2.5},
    correlation_cluster="US_EVT_PEAD_V13",
)

SPEC_US_PEAD_PULLBACK_V13 = StrategySpec(
    strategy_id="us_pit_pead_pullback_cont_v13",
    name="US PIT Quality Earnings-Winner Short-Term Pullback Continuation",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在过去7-55个日历日内发布真实正面盈利惊喜(>=3%)且SEC PIT现金流与盈利质量优秀(ROA>5%、FCF/Assets>4%、营收YoY>3%)的财报赢家池中，"
        "不追公告日跳空，等待短线事件套利资金获利回吐制造的RSI(3)<30缩量回踩(仍稳居SMA50之上且SPY>SMA150)介入，"
        "赚取基本面配置机构在回踩处承接的二次上攻。对手盘为短线财报事件套利平仓盘。"
    ),
    invalidation_regime=(
        "财报虽EPS超预期但业绩指引下修，导致财报后回踩直接演变为基本面见顶破位下跌。"
    ),
    trial_count=6,
    params={"min_surprise_pct": 3.0, "rsi_max": 30.0, "stop_atr_mult": 2.5},
    correlation_cluster="US_EVT_PEAD_PB_V13",
)

SPEC_CN_QUALITY_PB_V13 = StrategySpec(
    strategy_id="cn_pit_quality_trend_pullback_v13",
    name="CN PIT (incl. 21 Delisted) High-ROE/True-Cash-Flow White-Horse Trend Pullback",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在含21只吸收合并退市股的65只A股长池上，按证监会法定最晚披露日滞后的新浪PIT季报筛选高ROE(横截面>=55%分位)、"
        "高现金流含金量(经营现金流/净利>=0.70)、净利正增长(>5%)、低杠杆(资产负债率<75%)且¥50k单手可达(<=¥150)的真白马，"
        "仅在沪深300站稳MA120且T-1全A两融扩张期，于个股中期上升趋势(close>MA60)回踩MA20收阳确认后顺势介入。"
        "对手盘为偏爱题材博弈、在绩优白马技术洗盘期缺乏耐心换仓的散户资金。"
    ),
    invalidation_regime=(
        "A股进入长期基本面失效、纯小微题材炒作与绩优蓝筹持续杀估值周期。"
    ),
    trial_count=6,
    params={"min_roe_rank": 0.55, "min_cfo_ni": 0.70, "stop_atr_mult": 2.5},
    correlation_cluster="CN_EVT_QUAL_PB_V13",
)

SPEC_US_QMJ_QTR_V13 = StrategySpec(
    strategy_id="us_pit_qmj_fcf_buyback_qtr_v13",
    name="US SEC PIT Four-Pillar Quality/FCF/Low-Accrual/Buyback Cross-Cluster Quarterly Portfolio",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "依托Asness-Frazzini-Pedersen(2019) QMJ、Sloan应计异象与净回购收益，每季度仅用SEC 10-K/10-Q PIT财报构建四维截面排名"
        "(ROA + FCF/Assets - Accruals - 股本稀释率，过滤盲目资产扩张)，强制单行业集群最多入选1只(共6只，杜绝US_SEMI霸榜)，"
        "配SMA200趋势过滤防价值陷阱，空余仓位转入趋势美债/黄金或保守^IRX短息。对手盘为追逐高扩张故事股与虚胖应计利润的投资者。"
    ),
    invalidation_regime=(
        "流动性泡沫驱动低质无盈利故事股连续多年碾压高质量自由现金流蓝筹。"
    ),
    trial_count=6,
    params={"top_k": 6, "rebal_days": 60, "drift_threshold": 0.10, "max_single_w": 0.35},
    correlation_cluster="US_PORT_QMJ_V13",
)

SPEC_US_QUAL_PEAD_PORT_V13 = StrategySpec(
    strategy_id="us_pit_quality_pead_blend_port_v13",
    name="US SEC Quality + Real Earnings Surprise Cross-Cluster Monthly Portfolio + Cash Carry",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "将慢变量SEC PIT盈利现金流质量(50%)与快变量近180天真实EPS盈余惊喜(50%)正交合成，月度低换手(12%漂移死区)遴选"
        "跨行业集群各最多1只的Top 6高质量盈利加速龙头(配合SMA150过滤)，其余预算配置趋势向好IEF/GLD或^IRX短息。"
        "对手盘为忽视缓慢质量复利且对真实盈利上修反应滞后的机构与散户资金。"
    ),
    invalidation_regime=(
        "宏观衰退导致前期盈利惊喜迅速逆转为全市场盈利下修与估值收缩。"
    ),
    trial_count=6,
    params={"top_k": 6, "rebal_days": 20, "drift_threshold": 0.12, "max_single_w": 0.35},
    correlation_cluster="US_PORT_QPEAD_V13",
)

SPEC_CN_QUAL_VAL_PORT_V13 = StrategySpec(
    strategy_id="cn_pit_quality_val_bond_gold_qtr_v13",
    name="CN PIT (incl. 21 Delisted) ROE/CF/Value White-Horse + Bond/Gold Quarterly Mix",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在含21只退市股的无幸存者偏差A股池上，按法定最晚披露日滞后的新浪PIT季报构建ROE+现金流回报+盈利增长+低PB四维价值质量分，"
        "剔除¥50k单手买不起高价股(>¥140)，跨行业各最多1只优选Top 4站稳MA120白马(权益上限55%)，"
        "并搭配整手友好国债(511010.SH 30%)与黄金(518880.SH 15%)及保守短息削平A股剧震。"
        "对手盘为在业绩暴雷与高估值主题间频繁追高杀跌的博弈资金。"
    ),
    invalidation_regime=(
        "国内深度通缩导致传统蓝筹盈利与估值连续多年下杀，叠加股债金同步回撤。"
    ),
    trial_count=6,
    params={"top_k": 4, "rebal_days": 60, "drift_threshold": 0.10, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_QVAL_V13",
)


# ---------------------------------------------------------------------------
# Causal Feature Frame Preparers (Verified by Truncation Invariance!)
# ---------------------------------------------------------------------------

def _rsi_wilder(close: pd.Series, period: int = 3) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_l = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def prepare_us_pit_event_frames(
    stock_frames: dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    sec_pit_df: pd.DataFrame,
    earn_pit_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal SPY trend, SEC PIT fundamentals, and earnings surprise columns to each US stock."""
    spy = spy_df.sort_values("timestamp").drop_duplicates("timestamp").copy()
    spy["spy_sma150"] = spy["close"].rolling(150, min_periods=100).mean()
    spy["spy_bull"] = (spy["close"] > spy["spy_sma150"]).astype(float)
    spy_map = spy.set_index("timestamp")["spy_bull"]

    sec_by_sym = {s: g for s, g in sec_pit_df.groupby("symbol")} if not sec_pit_df.empty else {}
    earn_by_sym = {s: g for s, g in earn_pit_df.groupby("symbol")} if not earn_pit_df.empty else {}

    sec_cols = ["roa", "roe", "fcf_to_assets", "accruals", "asset_growth", "rev_q_yoy_pct", "share_change_yoy", "op_prof"]
    earn_cols = ["surprise_pct", "reported_eps", "eps_estimate"]

    prepared: dict[str, pd.DataFrame] = {}
    for sym, raw_df in stock_frames.items():
        if raw_df is None or raw_df.empty:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True).copy()
        df = align_pit_to_bars(df, sec_by_sym.get(sym, pd.DataFrame()), "US", sec_cols, prefix="sec_")
        df = align_pit_to_bars(df, earn_by_sym.get(sym, pd.DataFrame()), "US", earn_cols, prefix="earn_")
        df["spy_bull"] = df["timestamp"].map(spy_map).ffill().fillna(0.0)
        prepared[sym] = df
    return prepared


def prepare_cn_pit_event_frames(
    stock_frames: dict[str, pd.DataFrame],
    hs300_df: pd.DataFrame,
    cn_margin_df: pd.DataFrame,
    cn_pit_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal CSI300 trend, T-1 margin regime, and cross-sectional CN PIT fundamental ranks."""
    hs = hs300_df.sort_values("timestamp").drop_duplicates("timestamp").copy()
    hs["hs_sma120"] = hs["close"].rolling(120, min_periods=80).mean()
    hs["hs300_bull"] = (hs["close"] > hs["hs_sma120"]).astype(float)
    hs_map = hs.set_index("timestamp")["hs300_bull"]

    mg = cn_margin_df.copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    mg["mb_lag1"] = pd.to_numeric(mg["margin_balance"], errors="coerce").ffill().shift(1)
    mg["mb_ma60"] = mg["mb_lag1"].rolling(60, min_periods=40).mean()
    mg["margin_bull"] = (mg["mb_lag1"] > mg["mb_ma60"]).astype(float)
    mg_map = mg.set_index("date")["margin_bull"]

    pit_by_sym = {s: g for s, g in cn_pit_df.groupby("symbol")} if not cn_pit_df.empty else {}
    cn_cols = [
        "roe_pct", "roa_pct", "eps", "bvps", "cfps",
        "cfo_to_ni_pct", "cfo_to_assets_pct", "rev_yoy_pct", "ni_yoy_pct", "debt_to_assets_pct",
    ]

    temp: dict[str, pd.DataFrame] = {}
    roe_panel: dict[str, pd.Series] = {}
    cfo_panel: dict[str, pd.Series] = {}
    for sym, raw_df in stock_frames.items():
        if raw_df is None or raw_df.empty:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True).copy()
        df = align_pit_to_bars(df, pit_by_sym.get(sym, pd.DataFrame()), "CN", cn_cols, prefix="cn_")
        df["hs300_bull"] = df["timestamp"].map(hs_map).ffill().fillna(0.0)
        loc_dates = bar_local_date(df["timestamp"], "CN")
        df["margin_bull"] = loc_dates.map(mg_map).ffill().fillna(0.0)
        # Strictly causal eligibility: only enter cross-sectional rank once >= 60 bars elapsed for this symbol
        bar_age = np.arange(1, len(df) + 1)
        temp[sym] = df
        idx_df = df.drop_duplicates("timestamp").set_index("timestamp")
        age_s = pd.Series(bar_age[: len(idx_df)], index=idx_df.index)
        roe_panel[sym] = idx_df["cn_roe_pct"].where(age_s >= 60)
        cfo_panel[sym] = idx_df["cn_cfo_to_assets_pct"].where(age_s >= 60)

    # Strictly same-day cross-sectional percentile ranks (eliminates CN YTD quarterly seasonality!)
    roe_rank_df = pd.DataFrame(roe_panel).sort_index().rank(axis=1, pct=True)
    cfo_rank_df = pd.DataFrame(cfo_panel).sort_index().rank(axis=1, pct=True)

    prepared: dict[str, pd.DataFrame] = {}
    for sym, df in temp.items():
        df["cn_roe_rank"] = df["timestamp"].map(roe_rank_df[sym]).fillna(0.0)
        df["cn_cfo_rank"] = df["timestamp"].map(cfo_rank_df[sym]).fillna(0.0)
        prepared[sym] = df
    return prepared


# ---------------------------------------------------------------------------
# Paradigm A Signal Functions (Strictly Causal Bar N -> Bar N+1)
# ---------------------------------------------------------------------------

def signal_us_pead_quality_drift_v13(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma20 = c.rolling(20, min_periods=15).mean()
    ret5 = c.pct_change(5, fill_method=None)
    atr14 = compute_atr(out, 14)

    min_surp = float(params.get("min_surprise_pct", 5.0))
    max_days = float(params.get("max_hold_cal_days", 42.0))
    stop_mult = float(params.get("stop_atr_mult", 2.5))

    # Real earnings release just became effective (0..3 calendar days), quality verified by SEC PIT
    entry = (
        (out["earn_days_since"] >= 0.0)
        & (out["earn_days_since"] <= 3.0)
        & (out["earn_surprise_pct"] >= min_surp)
        & (out["earn_reported_eps"] > 0.0)
        & (out["sec_fcf_to_assets"] > 0.02)
        & (out["sec_accruals"] < 0.03)
        & (out["sec_roa"] > 0.03)
        & (out["spy_bull"] == 1.0)
        & (c > sma20)
        & (ret5 > 0.0)
        & (ret5 <= 0.12)
        & (out["raw_close"] <= 1500.0)
    )
    # Exit when 30 trading days (~42 calendar days) drift window ends or trend breaks below SMA20
    exit_cond = (out["earn_days_since"] >= max_days) | (c < sma20)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["trailing_stop_price"] = (c - (stop_mult + 0.3) * atr14).clip(lower=0.01)
    out["priority"] = out["earn_surprise_pct"].fillna(0.0).clip(0.0, 100.0) + out["sec_fcf_to_assets"].fillna(0.0) * 100.0
    return out


def signal_us_pead_pullback_cont_v13(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    h = out["high"]
    sma50 = c.rolling(50, min_periods=35).mean()
    rsi3 = _rsi_wilder(c, 3)
    atr14 = compute_atr(out, 14)
    high5_prev = h.shift(1).rolling(5, min_periods=3).max()

    min_surp = float(params.get("min_surprise_pct", 3.0))
    rsi_max = float(params.get("rsi_max", 30.0))
    stop_mult = float(params.get("stop_atr_mult", 2.5))

    entry = (
        (out["earn_days_since"] >= 7.0)
        & (out["earn_days_since"] <= 55.0)
        & (out["earn_surprise_pct"] >= min_surp)
        & (out["earn_reported_eps"] > 0.0)
        & (out["sec_roa"] > 0.05)
        & (out["sec_fcf_to_assets"] > 0.04)
        & (out["sec_rev_q_yoy_pct"] > 0.03)
        & (out["spy_bull"] == 1.0)
        & (c > sma50 * 1.005)
        & (rsi3 < rsi_max)
        & (out["raw_close"] <= 1500.0)
    )
    exit_cond = (c > high5_prev) | (c < sma50)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["priority"] = out["sec_fcf_to_assets"].fillna(0.0) * 100.0 + out["earn_surprise_pct"].fillna(0.0).clip(0.0, 50.0)
    return out


def signal_cn_quality_trend_pullback_v13(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    o = out["open"]
    lo = out["low"]
    sma20 = c.rolling(20, min_periods=15).mean()
    sma60 = c.rolling(60, min_periods=45).mean()
    atr14 = compute_atr(out, 14)

    min_roe_r = float(params.get("min_roe_rank", 0.55))
    min_cfo_ni = float(params.get("min_cfo_ni", 0.70))
    stop_mult = float(params.get("stop_atr_mult", 2.5))

    # Trend continuation after pullback touch to SMA20 (strictly avoids falsified CN T+1 oversold RSI dip buying)
    entry = (
        (out["cn_roe_rank"] >= min_roe_r)
        & (out["cn_cfo_to_ni_pct"] >= min_cfo_ni)
        & (out["cn_ni_yoy_pct"] > 5.0)
        & (out["cn_debt_to_assets_pct"] < 75.0)
        & (out["hs300_bull"] == 1.0)
        & (out["margin_bull"] == 1.0)
        & (c > sma60)
        & (sma20 > sma60)
        & (lo <= sma20 * 1.02)
        & (c > sma20)
        & (c > o)
        & (out["raw_close"] <= 150.0)  # Affordable 100-share lot within ¥50k * 35% cap
    )
    below_20_2d = (c < sma20) & (c.shift(1) < sma20.shift(1))
    exit_cond = below_20_2d | (c < sma60)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["priority"] = out["cn_roe_rank"].fillna(0.0) + out["cn_cfo_rank"].fillna(0.0)
    return out


# ---------------------------------------------------------------------------
# Paradigm B Portfolio Weight Builders (Cross-Cluster Capped, Strictly Causal)
# ---------------------------------------------------------------------------

def _build_pit_factor_panels(
    frames: dict[str, pd.DataFrame],
    pit_df: pd.DataFrame,
    market: str,
    cols: list[str],
    prefix: str = "pit_",
) -> dict[str, pd.DataFrame]:
    """Align PIT columns for every symbol and return {col_name: DataFrame(index=timestamp, columns=symbols)}."""
    by_sym = {s: g for s, g in pit_df.groupby("symbol")} if not pit_df.empty else {}
    panel_maps: dict[str, dict[str, pd.Series]] = {c: {} for c in cols}
    panel_maps["days_since"] = {}

    for sym, raw_df in frames.items():
        if raw_df is None or raw_df.empty:
            continue
        aligned = align_pit_to_bars(raw_df, by_sym.get(sym, pd.DataFrame()), market, cols, prefix=prefix)
        idx_df = aligned.drop_duplicates("timestamp").set_index("timestamp")
        for c in cols:
            panel_maps[c][sym] = idx_df[f"{prefix}{c}"]
        panel_maps["days_since"][sym] = idx_df[f"{prefix}days_since"]

    return {k: pd.DataFrame(v).sort_index() for k, v in panel_maps.items()}


def build_us_qmj_qtr_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    sec_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    top_k: int = 6,
) -> pd.DataFrame:
    """US SEC PIT Four-Pillar QMJ + FCF + Low-Accrual + Net-Buyback Cross-Cluster Quarterly Portfolio."""
    all_frames = {**stock_frames, **defensive_etf_frames}
    close = _close_matrix(all_frames)
    raw_close_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["raw_close"]
        for sym, df in all_frames.items()
        if df is not None and not df.empty
    }
    raw_close = pd.DataFrame(raw_close_map).reindex(close.index)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    sma200 = close.rolling(200, min_periods=120).mean()
    sma150 = close.rolling(150, min_periods=100).mean()

    stock_syms = sorted(stock_frames.keys())
    panels = _build_pit_factor_panels(
        stock_frames, sec_pit_df, "US",
        ["roa", "fcf_to_assets", "accruals", "share_change_yoy", "asset_growth"],
        prefix="sec_",
    )
    r_roa = panels["roa"].reindex(close.index).rank(axis=1, pct=True)
    r_fcf = panels["fcf_to_assets"].reindex(close.index).rank(axis=1, pct=True)
    r_acc = (-panels["accruals"].reindex(close.index)).rank(axis=1, pct=True)
    r_buy = (-panels["share_change_yoy"].reindex(close.index)).rank(axis=1, pct=True)
    ag_df = panels["asset_growth"].reindex(close.index)
    composite = 0.25 * r_roa + 0.30 * r_fcf + 0.25 * r_acc + 0.20 * r_buy

    def_syms = [s for s in ["IEF", "GLD"] if s in close.columns]

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        rc_row = raw_close.loc[ts]
        v_row = vol60.loc[ts]
        s200_row = sma200.loc[ts]
        s150_row = sma150.loc[ts]
        sc_row = composite.loc[ts]
        ag_row = ag_df.loc[ts]

        # Cross-cluster capped top-K fundamental leaders (max 1 stock per industry cluster!)
        cands = []
        for s in stock_syms:
            if (
                s in sc_row.index and pd.notna(sc_row[s]) and pd.notna(c_row[s]) and pd.notna(s200_row[s])
                and pd.notna(v_row[s]) and v_row[s] > 0.05 and pd.notna(rc_row[s]) and rc_row[s] <= 600.0
                and c_row[s] > s200_row[s]
                and (pd.isna(ag_row[s]) or float(ag_row[s]) < 0.35)
            ):
                cands.append((s, float(sc_row[s]), float(v_row[s])))
        cands.sort(key=lambda x: x[1], reverse=True)

        chosen: list[tuple[str, float]] = []
        used_clusters: set[str] = set()
        for sym, _sc, vol in cands:
            cl = cluster_map.get(sym, sym)
            if cl in used_clusters:
                continue
            used_clusters.add(cl)
            chosen.append((sym, vol))
            if len(chosen) >= top_k:
                break

        w_map: dict[str, float] = {}
        if chosen:
            eq_budget = min(0.75, len(chosen) * 0.13)
            w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in chosen}, max_w=0.15, target_sum=eq_budget))

        # Remaining defensive sleeve in trending IEF / GLD (fallback -> idle cash T-bill)
        rem = max(0.0, 1.0 - sum(w_map.values()))
        def_ok = [
            d for d in def_syms
            if pd.notna(c_row[d]) and pd.notna(s150_row[d]) and pd.notna(v_row[d]) and v_row[d] > 0 and c_row[d] > s150_row[d]
        ]
        if def_ok and rem > 0.05:
            d_target = min(rem, len(def_ok) * 0.25)
            w_map.update(_cap_and_normalize({d: 1.0 / float(v_row[d]) for d in def_ok}, max_w=0.25, target_sum=d_target))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_us_quality_pead_blend_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    sec_pit_df: pd.DataFrame,
    earn_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    top_k: int = 6,
) -> pd.DataFrame:
    """US SEC Quality (50%) + Real Analyst Earnings Surprise (50%) Cross-Cluster Monthly Portfolio."""
    all_frames = {**stock_frames, **defensive_etf_frames}
    close = _close_matrix(all_frames)
    raw_close_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["raw_close"]
        for sym, df in all_frames.items()
        if df is not None and not df.empty
    }
    raw_close = pd.DataFrame(raw_close_map).reindex(close.index)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    sma150 = close.rolling(150, min_periods=100).mean()

    stock_syms = sorted(stock_frames.keys())
    sec_p = _build_pit_factor_panels(stock_frames, sec_pit_df, "US", ["roa", "fcf_to_assets", "accruals"], prefix="sec_")
    earn_p = _build_pit_factor_panels(stock_frames, earn_pit_df, "US", ["surprise_pct", "reported_eps"], prefix="earn_")

    qual_score = (
        sec_p["roa"].reindex(close.index).rank(axis=1, pct=True)
        + sec_p["fcf_to_assets"].reindex(close.index).rank(axis=1, pct=True)
        + (-sec_p["accruals"].reindex(close.index)).rank(axis=1, pct=True)
    ) / 3.0

    surp_df = earn_p["surprise_pct"].reindex(close.index)
    rep_df = earn_p["reported_eps"].reindex(close.index)
    days_df = earn_p["days_since"].reindex(close.index)
    fresh_surp = surp_df.where((days_df <= 180.0) & (rep_df > 0.0))
    surp_rank = fresh_surp.rank(axis=1, pct=True)

    blend = 0.50 * qual_score + 0.50 * surp_rank
    def_syms = [s for s in ["IEF", "GLD"] if s in close.columns]

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        rc_row = raw_close.loc[ts]
        v_row = vol60.loc[ts]
        s150_row = sma150.loc[ts]
        b_row = blend.loc[ts]
        su_row = fresh_surp.loc[ts]

        cands = []
        for s in stock_syms:
            if (
                s in b_row.index and pd.notna(b_row[s]) and pd.notna(su_row[s]) and float(su_row[s]) > 0.0
                and pd.notna(c_row[s]) and pd.notna(s150_row[s]) and pd.notna(v_row[s]) and v_row[s] > 0.05
                and pd.notna(rc_row[s]) and rc_row[s] <= 600.0
                and c_row[s] > s150_row[s]
            ):
                cands.append((s, float(b_row[s]), float(v_row[s])))
        cands.sort(key=lambda x: x[1], reverse=True)

        chosen: list[tuple[str, float]] = []
        used_clusters: set[str] = set()
        for sym, _sc, vol in cands:
            cl = cluster_map.get(sym, sym)
            if cl in used_clusters:
                continue
            used_clusters.add(cl)
            chosen.append((sym, vol))
            if len(chosen) >= top_k:
                break

        w_map: dict[str, float] = {}
        if chosen:
            eq_budget = min(0.75, len(chosen) * 0.13)
            w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in chosen}, max_w=0.15, target_sum=eq_budget))

        rem = max(0.0, 1.0 - sum(w_map.values()))
        def_ok = [
            d for d in def_syms
            if pd.notna(c_row[d]) and pd.notna(s150_row[d]) and pd.notna(v_row[d]) and v_row[d] > 0 and c_row[d] > s150_row[d]
        ]
        if def_ok and rem > 0.05:
            d_target = min(rem, len(def_ok) * 0.25)
            w_map.update(_cap_and_normalize({d: 1.0 / float(v_row[d]) for d in def_ok}, max_w=0.25, target_sum=d_target))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_cn_quality_val_bond_gold_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    cn_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    top_k: int = 4,
) -> pd.DataFrame:
    """CN (incl. 21 delisted) PIT ROE/Cash-Flow/Growth/Value Cross-Cluster + Bond/Gold Quarterly Portfolio."""
    all_frames = {**stock_frames, **defensive_etf_frames}
    close = _close_matrix(all_frames)
    raw_close_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["raw_close"]
        for sym, df in all_frames.items()
        if df is not None and not df.empty
    }
    raw_close = pd.DataFrame(raw_close_map).reindex(close.index)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    ma120 = close.rolling(120, min_periods=80).mean()

    stock_syms = sorted(stock_frames.keys())
    p = _build_pit_factor_panels(
        stock_frames, cn_pit_df, "CN",
        ["roe_pct", "cfo_to_assets_pct", "cfo_to_ni_pct", "ni_yoy_pct", "bvps", "eps", "debt_to_assets_pct"],
        prefix="cn_",
    )
    roe_df = p["roe_pct"].reindex(close.index)
    cfo_a_df = p["cfo_to_assets_pct"].reindex(close.index)
    cfo_ni_df = p["cfo_to_ni_pct"].reindex(close.index)
    ni_g_df = p["ni_yoy_pct"].reindex(close.index)
    bvps_df = p["bvps"].reindex(close.index)
    eps_df = p["eps"].reindex(close.index)
    debt_df = p["debt_to_assets_pct"].reindex(close.index)
    bp_df = (bvps_df / raw_close[stock_syms].replace(0.0, np.nan)).where(bvps_df > 0.0)

    comp = (
        0.25 * roe_df.rank(axis=1, pct=True)
        + 0.25 * cfo_a_df.rank(axis=1, pct=True)
        + 0.25 * ni_g_df.clip(-50.0, 200.0).rank(axis=1, pct=True)
        + 0.25 * bp_df.rank(axis=1, pct=True)
    )

    bond_sym = "511010.SH"
    gold_sym = "518880.SH"

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        rc_row = raw_close.loc[ts]
        v_row = vol60.loc[ts]
        m120_row = ma120.loc[ts]
        sc_row = comp.loc[ts]

        cands = []
        for s in stock_syms:
            if (
                s in sc_row.index and pd.notna(sc_row[s]) and pd.notna(c_row[s]) and pd.notna(m120_row[s])
                and pd.notna(v_row[s]) and v_row[s] > 0.05 and pd.notna(rc_row[s]) and 2.0 <= rc_row[s] <= 140.0
                and c_row[s] > m120_row[s]
                and pd.notna(eps_df.loc[ts, s]) and float(eps_df.loc[ts, s]) > 0.0
                and pd.notna(cfo_ni_df.loc[ts, s]) and float(cfo_ni_df.loc[ts, s]) >= 0.50
                and pd.notna(debt_df.loc[ts, s]) and float(debt_df.loc[ts, s]) < 75.0
            ):
                cands.append((s, float(sc_row[s]), float(v_row[s])))
        cands.sort(key=lambda x: x[1], reverse=True)

        chosen: list[tuple[str, float]] = []
        used_clusters: set[str] = set()
        for sym, _sc, vol in cands:
            cl = cluster_map.get(sym, sym)
            if cl in used_clusters:
                continue
            used_clusters.add(cl)
            chosen.append((sym, vol))
            if len(chosen) >= top_k:
                break

        w_map: dict[str, float] = {}
        # Lot-aware Bond anchor (30% >= 100-share lot ~¥13k)
        if bond_sym in close.columns and pd.notna(c_row[bond_sym]) and pd.notna(m120_row[bond_sym]) and c_row[bond_sym] > m120_row[bond_sym]:
            w_map[bond_sym] = 0.30
        if gold_sym in close.columns and pd.notna(c_row[gold_sym]) and pd.notna(m120_row[gold_sym]) and c_row[gold_sym] > m120_row[gold_sym]:
            w_map[gold_sym] = 0.15

        eq_budget = min(0.55, max(0.0, 0.98 - sum(w_map.values())), len(chosen) * 0.15)
        if chosen and eq_budget >= 0.10:
            w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in chosen}, max_w=0.18, target_sum=eq_budget))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)
