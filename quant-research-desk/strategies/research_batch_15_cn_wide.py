"""Research Batch 15: Wide 160+ CN A-Share (incl. 22 Delisted) Non-Eastmoney PIT Fundamental Event Family.

Strategies (trial_count=4, strict 3-slot + 1-per-cluster + vol-decay Portfolio Gate A):
1. cn_pit_qval_breakout_trend_v15_wide:
   ZERO-TWEAK replication of Batch 14 `cn_pit_qval_breakout_trend_v14` (imports and calls exact v14 signal
   function with exact v14 parameters {"min_qval_rank": 0.65, "stop_atr_mult": 2.8}) on the expanded
   160+ balanced cross-sector CN universe (keeping all 21 baseline + 1 new absorbed delisted stock).
2. cn_pit_roe_cfo_inflection_trend_v15:
   Orthogonal Axis A — Same-Fiscal-Quarter YoY Fundamental Inflection (ΔROE + ΔCFO/Assets + NI YoY)
   Top-35% acceleration rank + 20d breakout & relative strength vs CSI 300.
3. cn_pit_cashyield_lowpb_trend_v15:
   Orthogonal Axis B — Deep-Value Annualized Cash-Flow / Earnings / Book Yield (E/P + CFO/P + B/P + ROE)
   Top-30% trend continuation WITHOUT the <75% debt cap (unlocking high-dividend banks/insurers/utilities/SOEs).
4. cn_pit_qval_pullback_cont_v15:
   Orthogonal Axis C — Top-35% Quality-Value leaders in established uptrend (close>MA60, MA20>MA60, RS>CSI300)
   entering on shallow pullback + bullish reversal confirmation bar (no breakout chasing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.fundamentals import align_pit_to_bars
from desk.indicators import compute_atr
from desk.models import StrategySpec
from strategies.research_batch_14_pit_events import signal_cn_qval_breakout_trend_v14

# ---------------------------------------------------------------------------
# Strategy Specifications (Explicit Physical Counterparty & Invalidation Regimes)
# ---------------------------------------------------------------------------

SPEC_CN_QVAL_BO_V15_WIDE = StrategySpec(
    strategy_id="cn_pit_qval_breakout_trend_v15_wide",
    name="CN Wide 160+ PIT (Zero-Tweak v14) 4-Pillar Quality-Value Top-35% 20d Breakout Trend",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "原参数零微调复现Batch 14的cn_pit_qval_breakout_trend_v14，检验Grinold-Kahn截面广度定律："
        "在扩展至160+跨20个行业均衡无幸存者偏差A股池(保留全部22只吸收合并退市股)上，四维PIT质量价值护城河"
        "(ROE + 经营现金流回报 + 净利增长 + 低PB倒数前35%，剔除亏损/低收现比/高负债/超¥150高价股)叠加"
        "close>MA60与20日突破启动趋势，2.8*ATR追踪止损+跌破MA30/MA60离场。对手盘为长期忽视低估绩优白马、"
        "直到趋势确立后才追高的滞后资金与偏好短期题材的博弈盘。"
    ),
    invalidation_regime=(
        "A股低估高质量板块陷入长期震荡假突破市，突破20日高点后迅速均值回归跌破MA30。"
    ),
    trial_count=4,
    params={"min_qval_rank": 0.65, "stop_atr_mult": 2.8},
    correlation_cluster="CN_EVT_QVAL_BO_V15",
)

SPEC_CN_INFLECTION_TREND_V15 = StrategySpec(
    strategy_id="cn_pit_roe_cfo_inflection_trend_v15",
    name="CN Wide 160+ PIT Same-Quarter YoY ROE & CFO Inflection Breakout Trend",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "捕捉基本面二阶拐点(增速与盈利能力边际改善)：严格按同一报告期(Q1对Q1、H1对H1、Q3对Q3、FY对FY)"
        "计算同比ΔROE、同比ΔCFO/Assets与净利增速三因子截面排名前35%，要求盈利为正、收现比>=0.50、资产负债率<75%，"
        "在中期多头(close>MA60且60日跑赢沪深300)中以20日突破确认机构建仓，3.0*ATR追踪止损持有至跌破MA30/MA60。"
        "对手盘为锚定过去一年低迷盈利预期、对边际景气反转反应滞后的卖方与慢钱。"
    ),
    invalidation_regime=(
        "量化与机构高度拥挤博弈单季盈利边际变化，或周期股一次性盈利脉冲见顶即崩塌。"
    ),
    trial_count=4,
    params={"min_inflect_rank": 0.65, "stop_atr_mult": 3.0},
    correlation_cluster="CN_EVT_INFLECT_V15",
)

SPEC_CN_CASHYIELD_LOWPB_V15 = StrategySpec(
    strategy_id="cn_pit_cashyield_lowpb_trend_v15",
    name="CN Wide 160+ PIT High Cash-Flow & Earnings Yield Low-PB Trend Continuation",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "解除资产负债率<75%限制以完整纳入银行、保险、电力公用事业、交运与高股息国企蓝筹：使用季节性年化"
        "经营现金流收益率(CFO/P)、盈利收益率(E/P)、账面市值比(B/P)与ROE构建截面高现金价值前30%池，"
        "剔除亏损与负现金流陷阱及高波动题材炒作(ATR/close<4.5%)，在均线多头(close>MA60且MA20>MA60)突破20日高点顺势上车。"
        "对手盘为追逐高弹性题材而系统性低配低波高现金流资产、直到红利价值重估趋势形成后被动补仓的资金。"
    ),
    invalidation_regime=(
        "系统性通缩或信用危机破坏银行/国企账面净资产真实性，或极端小微成长泡沫期价值股持续跑输失血。"
    ),
    trial_count=4,
    params={"min_valdiv_rank": 0.70, "max_atr_pct": 0.045, "stop_atr_mult": 2.8},
    correlation_cluster="CN_EVT_VALDIV_V15",
)

SPEC_CN_QVAL_PULLBACK_V15 = StrategySpec(
    strategy_id="cn_pit_qval_pullback_cont_v15",
    name="CN Wide 160+ PIT Quality-Value Established Trend Shallow Pullback Reversal",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "避免20日新高追涨滑点，正交切入强趋势健康回踩：在四维PIT质量价值前35%真白马中，要求已确立中期多头"
        "与相对强度(close>MA60、MA20>MA60、60日收益为正且跑赢沪深300)，当短线获利盘兑现导致温和回踩"
        "(close<MA10且守住MA30、近3日回调)并出现阳线反包企稳(close>open且close>前收)时于次日开盘低成本承接，"
        "以2.5*ATR初始止损+3.0*ATR追踪止损持有至连破MA20两日或跌破MA60。"
        "对手盘为强趋势中因短期波动提前获利了结或情绪洗出的短线筹码。"
    ),
    invalidation_regime=(
        "市场进入高位派发震荡市，强趋势白马的每次缩量回踩反抽均演变为次高点破位。"
    ),
    trial_count=4,
    params={"min_qval_rank": 0.65, "stop_atr_mult": 2.5, "trail_atr_mult": 3.0},
    correlation_cluster="CN_EVT_QVAL_PB_V15",
)


# ---------------------------------------------------------------------------
# Strictly Causal PIT Feature Enrichment & Cross-Sectional Frame Builder
# ---------------------------------------------------------------------------

def enrich_cn_pit_table_causal(cn_pit_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal same-fiscal-quarter YoY deltas & annualized per-share yields on PIT rows.

    Because (year-1, same report_month) always has effective_date exactly 1 year earlier than (year, report_month),
    truncating cn_pit_df to any effective_date <= cutoff produces bit-for-bit identical historical features.
    """
    if cn_pit_df is None or cn_pit_df.empty:
        return cn_pit_df.copy()

    df = cn_pit_df.copy()
    rd = pd.to_datetime(df["report_date"], errors="coerce")
    df["_ryear"] = rd.dt.year
    df["_rmonth"] = rd.dt.month
    df = df.sort_values(["symbol", "_rmonth", "_ryear", "report_date"], kind="mergesort").reset_index(drop=True)

    grp = df.groupby(["symbol", "_rmonth"], sort=False)
    is_consec_yr = (df["_ryear"] - grp["_ryear"].shift(1)) == 1
    df["delta_roe_yoy"] = np.where(is_consec_yr, df["roe_pct"] - grp["roe_pct"].shift(1), np.nan)
    df["delta_cfo_assets_yoy"] = np.where(
        is_consec_yr, df["cfo_to_assets_pct"] - grp["cfo_to_assets_pct"].shift(1), np.nan
    )
    df["delta_roa_yoy"] = np.where(is_consec_yr, df["roa_pct"] - grp["roa_pct"].shift(1), np.nan)

    ann_mult = np.where(df["_rmonth"].isin([3, 6, 9, 12]), 12.0 / df["_rmonth"], np.nan)
    df["ann_eps"] = df["eps"] * ann_mult
    df["ann_cfps"] = df["cfps"] * ann_mult

    df = df.drop(columns=["_ryear", "_rmonth"]).sort_values(["symbol", "report_date"], kind="mergesort").reset_index(drop=True)
    return df


def prepare_cn_batch15_frames(
    stock_frames: dict[str, pd.DataFrame],
    hs300_df: pd.DataFrame,
    cn_pit_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Attach strictly causal CSI300 relative strength & all Batch 15 PIT cross-sectional ranks.

    Preserves exact Batch 14 `cn_qval_rank` computation (identical formula, weights, clipping, and age>=60 mask)
    so `cn_pit_qval_breakout_trend_v15_wide` is 100% zero-tweak identical to v14.
    """
    hs = hs300_df.sort_values("timestamp").drop_duplicates("timestamp").copy()
    hs["hs_roc60"] = hs["close"].pct_change(60, fill_method=None)
    hs_roc_map = hs.set_index("timestamp")["hs_roc60"]

    enriched_pit = enrich_cn_pit_table_causal(cn_pit_df)
    pit_by_sym = {s: g for s, g in enriched_pit.groupby("symbol")} if not enriched_pit.empty else {}
    cn_cols = [
        "roe_pct",
        "roa_pct",
        "cfo_to_assets_pct",
        "cfo_to_ni_pct",
        "ni_yoy_pct",
        "rev_yoy_pct",
        "bvps",
        "eps",
        "cfps",
        "debt_to_assets_pct",
        "delta_roe_yoy",
        "delta_cfo_assets_yoy",
        "delta_roa_yoy",
        "ann_eps",
        "ann_cfps",
    ]

    temp: dict[str, pd.DataFrame] = {}
    # Pillar dicts for exact Batch 14 qval_rank
    roe_p, cfo_p, nig_p, bp_p = {}, {}, {}, {}
    # Pillar dicts for Axis A (Inflection) & Axis B (Cash/Earnings/Book Yield)
    droe_p, dcfo_p, ey_p, cfy_p = {}, {}, {}, {}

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
        df["cn_ey"] = np.where(
            (df["cn_ann_eps"] > 0.0) & (df["raw_close"] > 0.0),
            df["cn_ann_eps"] / df["raw_close"],
            np.nan,
        )
        df["cn_cfy"] = np.where(
            (df["cn_ann_cfps"] > 0.0) & (df["raw_close"] > 0.0),
            df["cn_ann_cfps"] / df["raw_close"],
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

        droe_p[sym] = idx_df["cn_delta_roe_yoy"].clip(-20.0, 20.0).where(mask)
        dcfo_p[sym] = idx_df["cn_delta_cfo_assets_yoy"].clip(-0.15, 0.15).where(mask)
        ey_p[sym] = idx_df["cn_ey"].clip(0.0, 0.40).where(mask)
        cfy_p[sym] = idx_df["cn_cfy"].clip(0.0, 0.60).where(mask)

    # 1. Exact Batch 14 4-pillar Quality-Value rank
    r_roe = pd.DataFrame(roe_p).sort_index().rank(axis=1, pct=True)
    r_cfo = pd.DataFrame(cfo_p).sort_index().rank(axis=1, pct=True)
    r_nig = pd.DataFrame(nig_p).sort_index().rank(axis=1, pct=True)
    r_bp = pd.DataFrame(bp_p).sort_index().rank(axis=1, pct=True)
    qval_rank = (0.25 * r_roe + 0.25 * r_cfo + 0.25 * r_nig + 0.25 * r_bp).rank(axis=1, pct=True)

    # 2. Orthogonal Axis A: YoY Fundamental Inflection rank
    r_droe = pd.DataFrame(droe_p).sort_index().rank(axis=1, pct=True)
    r_dcfo = pd.DataFrame(dcfo_p).sort_index().rank(axis=1, pct=True)
    inflect_rank = (0.40 * r_droe + 0.30 * r_dcfo + 0.30 * r_nig).rank(axis=1, pct=True)

    # 3. Orthogonal Axis B: Deep-Value Cash-Flow & Earnings Yield rank
    r_ey = pd.DataFrame(ey_p).sort_index().rank(axis=1, pct=True)
    r_cfy = pd.DataFrame(cfy_p).sort_index().rank(axis=1, pct=True)
    valdiv_rank = (0.30 * r_bp + 0.30 * r_ey + 0.25 * r_cfy + 0.15 * r_roe).rank(axis=1, pct=True)

    prepared: dict[str, pd.DataFrame] = {}
    for sym, df in temp.items():
        df["cn_roe_rank"] = df["timestamp"].map(r_roe[sym]).fillna(0.0)
        df["cn_qval_rank"] = df["timestamp"].map(qval_rank[sym]).fillna(0.0)
        df["cn_inflect_rank"] = df["timestamp"].map(inflect_rank[sym]).fillna(0.0)
        df["cn_valdiv_rank"] = df["timestamp"].map(valdiv_rank[sym]).fillna(0.0)
        prepared[sym] = df
    return prepared


# ---------------------------------------------------------------------------
# Signal Functions (All Strictly Causal: Bar N Close -> Bar N+1 Open)
# ---------------------------------------------------------------------------

def signal_cn_qval_breakout_trend_v15_wide(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Zero-tweak delegation to exact Batch 14 `signal_cn_qval_breakout_trend_v14`."""
    return signal_cn_qval_breakout_trend_v14(frame, params)


def signal_cn_roe_cfo_inflection_trend_v15(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma30 = c.rolling(30, min_periods=20).mean()
    sma60 = c.rolling(60, min_periods=45).mean()
    high20_prev = c.shift(1).rolling(20, min_periods=15).max()
    roc60 = c.pct_change(60, fill_method=None)
    atr14 = compute_atr(out, 14)

    min_inflect = float(params.get("min_inflect_rank", 0.65))
    stop_mult = float(params.get("stop_atr_mult", 3.0))

    entry = (
        (out["cn_inflect_rank"] >= min_inflect)
        & (out["cn_delta_roe_yoy"] > 0.0)
        & (out["cn_delta_cfo_assets_yoy"] > 0.0)
        & (out["cn_eps"] > 0.0)
        & (out["cn_cfo_to_ni_pct"] >= 0.50)
        & (out["cn_debt_to_assets_pct"] < 75.0)
        & (c > sma60)
        & (c > high20_prev)
        & (roc60 > out["hs_roc60"])
        & (out["raw_close"] >= 2.0)
        & (out["raw_close"] <= 150.0)
    )
    exit_cond = (c < sma30) | (c < sma60)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["trailing_stop_price"] = (c - stop_mult * atr14).clip(lower=0.01)
    out["priority"] = out["cn_inflect_rank"].fillna(0.0) * 100.0 + (roc60 - out["hs_roc60"]).fillna(0.0) * 50.0
    return out


def signal_cn_cashyield_lowpb_trend_v15(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    sma20 = c.rolling(20, min_periods=15).mean()
    sma30 = c.rolling(30, min_periods=20).mean()
    sma60 = c.rolling(60, min_periods=45).mean()
    high20_prev = c.shift(1).rolling(20, min_periods=15).max()
    atr14 = compute_atr(out, 14)
    atr_pct = atr14 / c.replace(0.0, np.nan)

    min_valdiv = float(params.get("min_valdiv_rank", 0.70))
    max_atr_pct = float(params.get("max_atr_pct", 0.045))
    stop_mult = float(params.get("stop_atr_mult", 2.8))

    entry = (
        (out["cn_valdiv_rank"] >= min_valdiv)
        & (out["cn_eps"] > 0.0)
        & (out["cn_cfps"] > 0.0)
        & (out["cn_bvps"] > 0.0)
        & (atr_pct < max_atr_pct)
        & (c > sma60)
        & (sma20 > sma60)
        & (c > high20_prev)
        & (out["raw_close"] >= 2.0)
        & (out["raw_close"] <= 150.0)
    )
    exit_cond = (c < sma30) | (c < sma60)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["trailing_stop_price"] = (c - stop_mult * atr14).clip(lower=0.01)
    out["priority"] = out["cn_valdiv_rank"].fillna(0.0) * 100.0
    return out


def signal_cn_qval_pullback_cont_v15(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    c = out["close"]
    o = out["open"]
    sma10 = c.rolling(10, min_periods=8).mean()
    sma20 = c.rolling(20, min_periods=15).mean()
    sma30 = c.rolling(30, min_periods=20).mean()
    sma60 = c.rolling(60, min_periods=45).mean()
    roc60 = c.pct_change(60, fill_method=None)
    ret3 = c.pct_change(3, fill_method=None)
    atr14 = compute_atr(out, 14)

    min_qval = float(params.get("min_qval_rank", 0.65))
    stop_mult = float(params.get("stop_atr_mult", 2.5))
    trail_mult = float(params.get("trail_atr_mult", 3.0))

    # Shallow pullback inside an established uptrend + bullish reversal confirmation bar
    was_pulled_back = (c.shift(1) < sma10.shift(1)) & (ret3.shift(1) < -0.02)
    reversal_bar = (c > o) & (c > c.shift(1))

    entry = (
        (out["cn_qval_rank"] >= min_qval)
        & (out["cn_eps"] > 0.0)
        & (out["cn_cfo_to_ni_pct"] >= 0.60)
        & (out["cn_debt_to_assets_pct"] < 75.0)
        & (c > sma60)
        & (sma20 > sma60)
        & (c > sma30)
        & (roc60 > 0.0)
        & (roc60 > out["hs_roc60"])
        & was_pulled_back
        & reversal_bar
        & (out["raw_close"] >= 2.0)
        & (out["raw_close"] <= 150.0)
    )
    below_20_2d = (c < sma20) & (c.shift(1) < sma20.shift(1))
    exit_cond = below_20_2d | (c < sma60)

    out["signal"] = np.where(entry, 1, np.where(exit_cond, -1, 0))
    out["stop_price"] = np.where(entry, (c - stop_mult * atr14).clip(lower=0.01), 0.0)
    out["trailing_stop_price"] = (c - trail_mult * atr14).clip(lower=0.01)
    out["priority"] = out["cn_qval_rank"].fillna(0.0) * 100.0 + (roc60 - out["hs_roc60"]).fillna(0.0) * 50.0
    return out
