"""Research Batch 14: PIT Fundamental Moat + Cross-Sector Event-Driven Strategies (Strict 3-Slot Portfolio Engine).

Built on 100%-covered non-Eastmoney PIT fundamentals (US SEC 104/104, US yfinance earnings 104/104,
CN Sina 65/65 incl. 21/21 delisted stocks). Strictly causal (verified by full-chain truncation invariance).

US Strategies (strict 3-slot + 1-per-cluster + vol decay + mandatory ex-US_SEMI & +50% cost red-team):
1. us_pit_consec_sue_liquidity_v14:
   2-Quarter Consecutive Positive Earnings Surprise + SEC FCF/Low-Accrual/No-Dilution Moat + Short-Term Liquidity Dip
2. us_pit_qmj_moat_cross_dip_v14:
   SEC 4-Pillar QMJ Cross-Sectional Top-35% Moat (Cross-Sector) + Trend Liquidity Pullback
3. us_pit_consec_sue_rev_swing_v14:
   2-Quarter Consecutive Earnings Surprise (>=5%) + >=10% YoY Revenue Growth + Post-Earnings Breakout Swing

CN Strategies (65 stocks incl. 21 delisted, zero survivorship bias, ¥50k 100-share lot & T+1):
4. cn_pit_post_filing_quality_drift_v14:
   Post-Statutory-Filing-Window True-Cash-Flow High-Growth White-Horse Relative-Strength Drift (streamlined, no over-filtering)
5. cn_pit_qval_breakout_trend_v14:
   CN 4-Pillar Quality+Value (ROE + CFO/Assets + NI Growth + B/P) Top-35% Moat + 20d Breakout Trend Continuation
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.fundamentals import align_pit_to_bars, bar_local_date
from desk.indicators import compute_atr
from desk.models import StrategySpec

# ---------------------------------------------------------------------------
# Strategy Specifications
# ---------------------------------------------------------------------------

SPEC_US_CONSEC_SUE_DIP_V14 = StrategySpec(
    strategy_id="us_pit_consec_sue_liquidity_v14",
    name="US PIT 2-Quarter Consecutive Earnings Surprise + SEC Quality/Buyback Moat Liquidity Dip",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "连续两季实现真实EPS正惊喜(排除单季会计调节)且经SEC PIT财报验证具备高自由现金流(FCF/Assets>3%)、"
        "低应计(<2%)与不恶意增发稀释(股本YoY<=+2%)的跨行业高质量龙头，在中期多头趋势(close>SMA100且SPY>SMA150)中"
        "遭遇短线指数/CTA非基本面抛压(RSI2<15或偏离5日均线)时提供流动性承接，反弹站回5日均线即干脆兑现。"
        "对手盘为短期情绪止损与被动调仓盘，跨行业自然分散且实扣20 bps往返成本。"
    ),
    invalidation_regime=(
        "宏观系统性流动性危机或高频做市商完全消除大盘高质量股短线非基本面回撤折价。"
    ),
    trial_count=5,
    params={"min_surp": 2.0, "rsi2_max": 15.0, "stop_atr_mult": 2.5},
    correlation_cluster="US_EVT_SUE_DIP_V14",
)

SPEC_US_QMJ_DIP_V14 = StrategySpec(
    strategy_id="us_pit_qmj_moat_cross_dip_v14",
    name="US SEC PIT 4-Pillar QMJ Cross-Sectional Top-35% Moat Liquidity Pullback",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "每日仅用SEC 10-K/10-Q PIT财报构建四维质量截面排名(ROA + FCF/Assets - Accruals - AssetGrowth)前35%的跨行业护城河池，"
        "确保覆盖医疗/必选/金融/工业/能源/科技避免半导体单赛道集中；当护城河个股处于稳健上升趋势(close>SMA150且SPY>SMA150)"
        "出现短期超卖回踩(RSI3<22且低于SMA10)时提供流动性承接，站回SMA10止盈。"
        "对手盘为被短期情绪洗出基本面扎实护城河公司的非理性抛盘。"
    ),
    invalidation_regime=(
        "基本面高质量因子发生长期拥挤踩踏或持续阴跌型熊市导致回踩屡次演变为趋势破位。"
    ),
    trial_count=5,
    params={"min_qmj_rank": 0.65, "rsi3_max": 22.0, "stop_atr_mult": 2.5},
    correlation_cluster="US_EVT_QMJ_DIP_V14",
)

SPEC_US_SUE_SWING_V14 = StrategySpec(
    strategy_id="us_pit_consec_sue_rev_swing_v14",
    name="US PIT 2-Quarter Consecutive Surprise (>=5%) + Revenue Acceleration Breakout Swing",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "捕捉真实基本面景气周期加速：要求连续两季EPS正惊喜(最新>=5%)、SEC PIT营收同比>=10%、自由现金流为正(FCF/Assets>3%)，"
        "在财报生效后3-30个日历日内若收盘创20日新高确认机构资金抢筹(且大盘SPY>SMA150)，以3*ATR宽止损+追踪止损持有至跌破SMA20，"
        "完整收割分析师持续上修目标价与机构建仓带来的中期基本面重估波段。"
    ),
    invalidation_regime=(
        "市场风格切换为极度厌恶成长/高估值，财报利好突破后频繁成为机构逢高派发陷阱。"
    ),
    trial_count=5,
    params={"min_surp": 5.0, "min_rev_yoy": 0.10, "stop_atr_mult": 3.0},
    correlation_cluster="US_EVT_SUE_SWING_V14",
)

SPEC_CN_FILING_DRIFT_V14 = StrategySpec(
    strategy_id="cn_pit_post_filing_quality_drift_v14",
    name="CN PIT (incl. 21 Delisted) Post-Statutory-Filing True-Cash-Flow Growth Drift",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在含21只退市股的无幸存者偏差A股池上做减法去过拟合：剔除繁冗宏观与形态叠罗汉，"
        "严格在证监会法定披露生效窗口后(0-45个日历日)，筛选ROE排名前45%、经营现金流/净利>=0.75、"
        "净利同比>=10%、低负债(<75%)且¥50k单手可达(<=¥150)的真白马，仅要求个股处于中期多头(close>MA60且60日跑赢沪深300)，"
        "顺势持有至跌破MA20连续2日或止损。对手盘为业绩披露后反应滞后及偏好小微题材的博弈资金。"
    ),
    invalidation_regime=(
        "A股全面进入业绩失真与绩优白马单边杀估值熊市。"
    ),
    trial_count=5,
    params={"min_roe_rank": 0.55, "min_ni_yoy": 10.0, "stop_atr_mult": 2.5},
    correlation_cluster="CN_EVT_FILING_DRIFT_V14",
)

SPEC_CN_QVAL_BREAKOUT_V14 = StrategySpec(
    strategy_id="cn_pit_qval_breakout_trend_v14",
    name="CN PIT (incl. 21 Delisted) 4-Pillar Quality-Value Top-35% Moat 20d Breakout Trend",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "复用Batch 13在含21只退市股A股池上已展现强正信号的四维PIT基本面护城河(ROE + 现金流回报 + 净利增长 + 低PB倒数前35%，"
        "严格过滤亏损/低现金流/高负债/超¥150高价股)，改为高流动性事件触发：当低估质优白马在中期多头(close>MA60)下"
        "收盘突破20日高点启动趋势时顺势入场，以2.8*ATR追踪止损或跌破MA30离场。对手盘为长期忽视低估绩优白马的滞后资金。"
    ),
    invalidation_regime=(
        "A股低估高质量板块陷入长期震荡假突破陷阱，突破20日高点后迅速回落。"
    ),
    trial_count=5,
    params={"min_qval_rank": 0.65, "stop_atr_mult": 2.8},
    correlation_cluster="CN_EVT_QVAL_BO_V14",
)


# ---------------------------------------------------------------------------
# Causal Feature Preparers (With 2-Quarter Consecutive Surprise & QMJ Ranks)
# ---------------------------------------------------------------------------

def _rsi_wilder(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_l = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _enrich_earnings_consecutive(earn_pit_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal within-symbol lag of previous quarter's earnings surprise (zero lookahead)."""
    if earn_pit_df.empty:
        return earn_pit_df.copy()
    df = earn_pit_df.sort_values(["symbol", "effective_date", "earnings_date"], kind="mergesort").copy()
    df["prev_surprise_pct"] = df.groupby("symbol")["surprise_pct"].shift(1)
    df["consec_pos_surp"] = (
        (pd.to_numeric(df["surprise_pct"], errors="coerce") > 0.0)
        & (pd.to_numeric(df["prev_surprise_pct"], errors="coerce") > 0.0)
        & (pd.to_numeric(df["reported_eps"], errors="coerce") > 0.0)
    ).astype(float)
    return df


def prepare_us_batch14_frames(
    stock_frames: dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    sec_pit_df: pd.DataFrame,
    earn_pit_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal SPY trend, consecutive earnings surprise, and cross-sectional SEC QMJ ranks."""
    spy = spy_df.sort_values("timestamp").drop_duplicates("timestamp").copy()
    spy["spy_sma150"] = spy["close"].rolling(150, min_periods=100).mean()
    spy["spy_bull"] = (spy["close"] > spy["spy_sma150"]).astype(float)
    spy_map = spy.set_index("timestamp")["spy_bull"]

    earn_enriched = _enrich_earnings_consecutive(earn_pit_df)
    sec_by_sym = {s: g for s, g in sec_pit_df.groupby("symbol")} if not sec_pit_df.empty else {}
    earn_by_sym = {s: g for s, g in earn_enriched.groupby("symbol")} if not earn_enriched.empty else {}

    sec_cols = ["roa", "fcf_to_assets", "accruals", "asset_growth", "rev_q_yoy_pct", "share_change_yoy"]
    earn_cols = ["surprise_pct", "prev_surprise_pct", "consec_pos_surp", "reported_eps"]

    temp: dict[str, pd.DataFrame] = {}
    roa_p, fcf_p, acc_p, ag_p = {}, {}, {}, {}
    for sym, raw_df in stock_frames.items():
        if raw_df is None or raw_df.empty:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True).copy()
        df = align_pit_to_bars(df, sec_by_sym.get(sym, pd.DataFrame()), "US", sec_cols, prefix="sec_")
        df = align_pit_to_bars(df, earn_by_sym.get(sym, pd.DataFrame()), "US", earn_cols, prefix="earn_")
        df["spy_bull"] = df["timestamp"].map(spy_map).ffill().fillna(0.0)
        age = np.arange(1, len(df) + 1)
        temp[sym] = df
        idx_df = df.drop_duplicates("timestamp").set_index("timestamp")
        age_s = pd.Series(age[: len(idx_df)], index=idx_df.index)
        mask = age_s >= 60
        roa_p[sym] = idx_df["sec_roa"].where(mask)
        fcf_p[sym] = idx_df["sec_fcf_to_assets"].where(mask)
        acc_p[sym] = (-idx_df["sec_accruals"]).where(mask)
        ag_p[sym] = (-idx_df["sec_asset_growth"]).where(mask)

    r_roa = pd.DataFrame(roa_p).sort_index().rank(axis=1, pct=True)
    r_fcf = pd.DataFrame(fcf_p).sort_index().rank(axis=1, pct=True)
    r_acc = pd.DataFrame(acc_p).sort_index().rank(axis=1, pct=True)
    r_ag = pd.DataFrame(ag_p).sort_index().rank(axis=1, pct=True)
    qmj_raw = (0.30 * r_roa + 0.30 * r_fcf + 0.25 * r_acc + 0.15 * r_ag)
    qmj_rank = qmj_raw.rank(axis=1, pct=True)

    prepared: dict[str, pd.DataFrame] = {}
    for sym, df in temp.items():
        df["sec_qmj_rank"] = df["timestamp"].map(qmj_rank[sym]).fillna(0.0)
        prepared[sym] = df
    return prepared


def prepare_cn_batch14_frames(
    stock_frames: dict[str, pd.DataFrame],
    hs300_df: pd.DataFrame,
    cn_pit_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal CSI300 relative strength & CN 4-pillar Quality-Value PIT cross-sectional ranks."""
    hs = hs300_df.sort_values("timestamp").drop_duplicates("timestamp").copy()
    hs["hs_roc60"] = hs["close"].pct_change(60, fill_method=None)
    hs_roc_map = hs.set_index("timestamp")["hs_roc60"]

    pit_by_sym = {s: g for s, g in cn_pit_df.groupby("symbol")} if not cn_pit_df.empty else {}
    cn_cols = [
        "roe_pct", "cfo_to_assets_pct", "cfo_to_ni_pct",
        "ni_yoy_pct", "bvps", "eps", "debt_to_assets_pct",
    ]

    temp: dict[str, pd.DataFrame] = {}
    roe_p, cfo_p, nig_p, bp_p = {}, {}, {}, {}
    for sym, raw_df in stock_frames.items():
        if raw_df is None or raw_df.empty:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True).copy()
        df = align_pit_to_bars(df, pit_by_sym.get(sym, pd.DataFrame()), "CN", cn_cols, prefix="cn_")
        df["hs_roc60"] = df["timestamp"].map(hs_roc_map).ffill().fillna(0.0)
        df["cn_bp"] = np.where(
            (df["cn_bvps"] > 0.0) & (df["raw_close"] > 0.0),
            df["cn_bvps"] / df["raw_close"],
            np.nan,
        )
        age = np.arange(1, len(df) + 1)
        temp[sym] = df
        idx_df = df.drop_duplicates("timestamp").set_index("timestamp")
        age_s = pd.Series(age[: len(idx_df)], index=idx_df.index)
        mask = age_s >= 60
        roe_p[sym] = idx_df["cn_roe_pct"].where(mask)
        cfo_p[sym] = idx_df["cn_cfo_to_assets_pct"].where(mask)
        nig_p[sym] = idx_df["cn_ni_yoy_pct"].clip(-50.0, 200.0).where(mask)
        bp_p[sym] = idx_df["cn_bp"].where(mask)

    r_roe = pd.DataFrame(roe_p).sort_index().rank(axis=1, pct=True)
    r_cfo = pd.DataFrame(cfo_p).sort_index().rank(axis=1, pct=True)
    r_nig = pd.DataFrame(nig_p).sort_index().rank(axis=1, pct=True)
    r_bp = pd.DataFrame(bp_p).sort_index().rank(axis=1, pct=True)
    qval_rank = (0.25 * r_roe + 0.25 * r_cfo + 0.25 * r_nig + 0.25 * r_bp).rank(axis=1, pct=True)

    prepared: dict[str, pd.DataFrame] = {}
    for sym, df in temp.items():
        df["cn_roe_rank"] = df["timestamp"].map(r_roe[sym]).fillna(0.0)
        df["cn_qval_rank"] = df["timestamp"].map(qval_rank[sym]).fillna(0.0)
        prepared[sym] = df
    return prepared


# ---------------------------------------------------------------------------
# Signal Functions (All Strictly Causal Bar N Close -> Bar N+1 Open)
# ---------------------------------------------------------------------------

def signal_us_consec_sue_liquidity_v14(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma5 = c.rolling(5, min_periods=4).mean()
    sma100 = c.rolling(100, min_periods=70).mean()
    rsi2 = _rsi_wilder(c, 2)
    atr14 = compute_atr(out, 14)

    min_surp = float(params.get("min_surp", 2.0))
    rsi2_max = float(params.get("rsi2_max", 15.0))
    stop_mult = float(params.get("stop_atr_mult", 2.5))

    entry = (
        (out["earn_days_since"] >= 3.0)
        & (out["earn_days_since"] <= 95.0)
        & (out["earn_consec_pos_surp"] == 1.0)
        & (out["earn_surprise_pct"] >= min_surp)
        & (out["sec_fcf_to_assets"] > 0.03)
        & (out["sec_accruals"] < 0.02)
        & (out["sec_share_change_yoy"].fillna(0.0) <= 0.02)
        & (out["spy_bull"] == 1.0)
        & (c > sma100)
        & (c < sma5)
        & (rsi2 < rsi2_max)
        & (out["raw_close"] <= 1500.0)
    )
    exit_cond = (c > sma5) | (c < sma100)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["priority"] = (100.0 - rsi2.fillna(50.0)) + out["sec_qmj_rank"].fillna(0.0) * 50.0
    return out


def signal_us_qmj_moat_cross_dip_v14(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma10 = c.rolling(10, min_periods=8).mean()
    sma150 = c.rolling(150, min_periods=100).mean()
    rsi3 = _rsi_wilder(c, 3)
    atr14 = compute_atr(out, 14)

    min_qmj = float(params.get("min_qmj_rank", 0.65))
    rsi3_max = float(params.get("rsi3_max", 22.0))
    stop_mult = float(params.get("stop_atr_mult", 2.5))

    entry = (
        (out["sec_qmj_rank"] >= min_qmj)
        & (out["sec_fcf_to_assets"] > 0.03)
        & (out["spy_bull"] == 1.0)
        & (c > sma150)
        & (c < sma10)
        & (rsi3 < rsi3_max)
        & (out["raw_close"] <= 1500.0)
    )
    exit_cond = (c > sma10) | (c < sma150)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["priority"] = out["sec_qmj_rank"].fillna(0.0) * 100.0 + (50.0 - rsi3.fillna(50.0))
    return out


def signal_us_consec_sue_rev_swing_v14(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma20 = c.rolling(20, min_periods=15).mean()
    sma50 = c.rolling(50, min_periods=35).mean()
    high20_prev = c.shift(1).rolling(20, min_periods=15).max()
    atr14 = compute_atr(out, 14)

    min_surp = float(params.get("min_surp", 5.0))
    min_rev = float(params.get("min_rev_yoy", 0.10))
    stop_mult = float(params.get("stop_atr_mult", 3.0))

    entry = (
        (out["earn_days_since"] >= 3.0)
        & (out["earn_days_since"] <= 35.0)
        & (out["earn_consec_pos_surp"] == 1.0)
        & (out["earn_surprise_pct"] >= min_surp)
        & (out["sec_rev_q_yoy_pct"] >= min_rev)
        & (out["sec_fcf_to_assets"] > 0.03)
        & (out["spy_bull"] == 1.0)
        & (c > sma50)
        & (c > high20_prev)
        & (out["raw_close"] <= 1500.0)
    )
    below_20_2d = (c < sma20) & (c.shift(1) < sma20.shift(1))
    exit_cond = below_20_2d | (out["earn_days_since"] >= 85.0)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["trailing_stop_price"] = (c - stop_mult * atr14).clip(lower=0.01)
    out["priority"] = out["earn_surprise_pct"].fillna(0.0).clip(0.0, 100.0) + out["sec_rev_q_yoy_pct"].fillna(0.0) * 100.0
    return out


def signal_cn_post_filing_quality_drift_v14(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma20 = c.rolling(20, min_periods=15).mean()
    sma60 = c.rolling(60, min_periods=45).mean()
    roc60 = c.pct_change(60, fill_method=None)
    atr14 = compute_atr(out, 14)

    min_roe = float(params.get("min_roe_rank", 0.55))
    min_ni = float(params.get("min_ni_yoy", 10.0))
    stop_mult = float(params.get("stop_atr_mult", 2.5))

    entry = (
        (out["cn_days_since"] >= 0.0)
        & (out["cn_days_since"] <= 45.0)
        & (out["cn_roe_rank"] >= min_roe)
        & (out["cn_cfo_to_ni_pct"] >= 0.75)
        & (out["cn_ni_yoy_pct"] >= min_ni)
        & (out["cn_debt_to_assets_pct"] < 75.0)
        & (out["cn_eps"] > 0.0)
        & (c > sma60)
        & (c > sma20)
        & (roc60 > out["hs_roc60"])
        & (out["raw_close"] >= 2.0)
        & (out["raw_close"] <= 150.0)
    )
    below_20_2d = (c < sma20) & (c.shift(1) < sma20.shift(1))
    exit_cond = below_20_2d | (c < sma60)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["priority"] = out["cn_qval_rank"].fillna(0.0) * 100.0 + (roc60 - out["hs_roc60"]).fillna(0.0) * 100.0
    return out


def signal_cn_qval_breakout_trend_v14(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma30 = c.rolling(30, min_periods=20).mean()
    sma60 = c.rolling(60, min_periods=45).mean()
    high20_prev = c.shift(1).rolling(20, min_periods=15).max()
    atr14 = compute_atr(out, 14)

    min_qval = float(params.get("min_qval_rank", 0.65))
    stop_mult = float(params.get("stop_atr_mult", 2.8))

    entry = (
        (out["cn_qval_rank"] >= min_qval)
        & (out["cn_eps"] > 0.0)
        & (out["cn_cfo_to_ni_pct"] >= 0.60)
        & (out["cn_debt_to_assets_pct"] < 75.0)
        & (c > sma60)
        & (c > high20_prev)
        & (out["raw_close"] >= 2.0)
        & (out["raw_close"] <= 150.0)
    )
    exit_cond = (c < sma30) | (c < sma60)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["trailing_stop_price"] = (c - stop_mult * atr14).clip(lower=0.01)
    out["priority"] = out["cn_qval_rank"].fillna(0.0) * 100.0
    return out
