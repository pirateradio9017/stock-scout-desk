"""Research Batch 16: Wide 185-Stock CN (incl. 22 Delisted) PIT Multi-Factor + Sovereign Bond & Gold Defensive Portfolios.

All 4 strategies run on the non-Eastmoney 185-equity (20 balanced clusters, 22 non-ST delisted) +
CN sovereign bond ETFs (511010.SH, 511260.SH) + Gold ETF (518880.SH) universe via `simulate_weight_rebalance_split`:
- Strict hard single-symbol cap <= 35%, zero leverage (sum(w) <= 1.0), 100-share lots, T+1, real stamp duty/slippage.
- Exact lot-feasibility filter (`raw_close <= 45.0`, covering ~150+ stocks) to eliminate Batch 13's accidental lot-truncation cash drag.
- Strictly causal PIT alignment + T-1 causal cash interest (`cn_2y_lag1 - 50 bps`) deducted against higher `rf` (`cn_2y_lag1 - 30 bps`).
- All 4 weight builders verified by full-chain truncation invariance (`verify_causal_weights` with OHLCV + PIT + macro truncated).

Strategies (trial_count=4):
1. cn_pit_qval_bond_gold_wide_qtr_v16:
   Wide 185-stock upgrade of Batch 13 QVal + Dual CGB Bond (511010/511260) + Gold quarterly portfolio (lot-feasible).
2. cn_pit_qval_cashyield_rp_bi_v16:
   3-Engine Volatility-Balanced Risk Parity: Dual-bucket PIT Equities (3 QVal + 3 High Cash/Earnings-Yield Low-PB incl. Banks/Utils)
   + Dual CGB Bonds + Gold (bi-monthly rebalance, true inverse-vol risk balance).
3. cn_pit_allweather_core_bond_gold_v16:
   All-Weather Core Sovereign Bond (always-on ballast, MA200 trim only) + Trend Gold + Regime-Adaptive Top-4 PIT QVal/CashYield satellite.
4. cn_pit_multifactor_regime_switch_v16:
   Internal 185-Stock Market Breadth (`% > MA120`) Regime Switcher: 5-Pillar PIT Quality-Value-Inflection Equity Core (60% in bull breadth,
   20% in bear breadth) rotating dynamically into Dual CGB Bonds + Gold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.models import StrategySpec
from strategies.research_batch_12_portfolio import _cap_and_normalize, _close_matrix
from strategies.research_batch_13_fundamentals import _build_pit_factor_panels
from strategies.research_batch_15_cn_wide import enrich_cn_pit_table_causal

# ---------------------------------------------------------------------------
# Strategy Specifications (Physical Mechanism & Invalidation Regimes)
# ---------------------------------------------------------------------------

SPEC_CN_QVAL_BG_WIDE_QTR_V16 = StrategySpec(
    strategy_id="cn_pit_qval_bond_gold_wide_qtr_v16",
    name="CN 185-Stock (incl. 22 Delisted) PIT QVal + Dual CGB Bond & Gold Quarterly Portfolio",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "将Batch 13已验证高超额Sharpe(0.81 vs 沪深300 0.33)的低换手PIT质量价值组合从65股扩至185股跨20行业含22退市宽池，"
        "修复100股整手截断损耗(严格raw_close<=45元)并引入5年/10年双国债ETF(511010/511260)与黄金ETF(518880)承接弱市闲置权益预算。"
        "剥离高频20日突破磨损，按季(60交易日)低换手持有跨行业低估真白马+国债黄金防御底仓。"
        "对手盘为追逐短线题材轮动而低配低估高质量现金牛及无视大类相关性分散的博弈资金。"
    ),
    invalidation_regime=(
        "国内股债金三类资产同时进入长期下跌（滞胀叠加汇率利率双杀），且高质量低估因子持续跑输市场。"
    ),
    trial_count=4,
    params={"top_k": 5, "max_raw_close": 45.0, "rebal_days": 60, "drift_threshold": 0.06, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_QVAL_BG_V16",
)

SPEC_CN_QVAL_CY_RP_BI_V16 = StrategySpec(
    strategy_id="cn_pit_qval_cashyield_rp_bi_v16",
    name="CN 185-Stock PIT Dual-Bucket (QVal + High CashYield/Dividend) + CGB Bond + Gold 3-Engine Risk Parity",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "解决Batch 13权益方差占比85%失衡与<75%负债率排斥银行/公用事业红利蓝筹两大痛点：权益引擎拆分为"
        "3只四维质量价值白马 + 3只高经营现金流/盈利收益率低PB蓝筹(开放银行/保险/电力/交运参与，严格单行业1只且raw_close<=45元)，"
        "与双国债ETF、黄金ETF组成三大低相关资产引擎按60日逆波动率做真实风险预算平衡，每40交易日低换手再平衡。"
        "对手盘为全仓押注单一股票风险因子、在熊市高波期被迫情绪割肉的传统资金。"
    ),
    invalidation_regime=(
        "利率急升刺破国债与高股息类债资产估值，同时黄金与高质量白马同步回撤。"
    ),
    trial_count=4,
    params={"n_qval": 3, "n_cy": 3, "max_raw_close": 45.0, "rebal_days": 40, "drift_threshold": 0.06, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_3ENG_RP_V16",
)

SPEC_CN_ALLWEATHER_CORE_V16 = StrategySpec(
    strategy_id="cn_pit_allweather_core_bond_gold_v16",
    name="CN All-Weather Core CGB Bond + Trend Gold + Adaptive Top-4 PIT Quality-CashYield Satellite",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "以低波中国国债ETF(511010/511260，仅跌破MA200减半以防2017式债熊)与黄金ETF(518880)作为全天候低相关性压舱石，"
        "剩余25%-42%权益仓位动态配置185股含退市宽池中四维质量价值+现金收益率综合得分最高、且站上MA120并跑赢沪深300的"
        "跨行业Top-4真白马。熊市(2018/2022/2024)自动缩权益保净值，牛市与结构市由高纯度选股Alpha+黄金国债复利驱动。"
        "对手盘为受纯多头股票仓位下限约束、在熊市无法平滑切换债金防御的公募与满仓散户。"
    ),
    invalidation_regime=(
        "长期恶性通胀导致国债收益率持续单边飙升，叠加A股基本面因子与黄金同步失效。"
    ),
    trial_count=4,
    params={"top_k": 4, "max_raw_close": 45.0, "rebal_days": 40, "drift_threshold": 0.05, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_AW_CORE_V16",
)

SPEC_CN_BREADTH_SWITCH_V16 = StrategySpec(
    strategy_id="cn_pit_multifactor_regime_switch_v16",
    name="CN 185-Stock Internal Breadth Regime Switch: 5-Pillar PIT Equity Core <-> Dual CGB Bond & Gold",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "利用185股宽池自身因果内部市场广度(全池站上MA120比例>=45%为广度多头，否则转防御)驱动权益与债金大类切换："
        "多头广度期将60%仓位配置于5因子PIT基本面(ROE+CFO/Assets+B/P+年化CFO/P+同报告期ΔROE)跨行业Top-6低估质优股"
        "+25%国债+15%黄金；弱势广度期果断降权益至20%并切入双国债(至多65%)+黄金(15%)，避开2018/2022/2024系统性下跌。"
        "对手盘为在市场内部广度已坍塌后仍逆势补仓死扛的滞后资金。"
    ),
    invalidation_regime=(
        "A股出现高频V型反转使MA120广度切换信号反复踏空与追高，同时债金无法对冲权益回撤。"
    ),
    trial_count=4,
    params={"breadth_thresh": 0.45, "max_raw_close": 45.0, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_BREADTH_V16",
)


# ---------------------------------------------------------------------------
# Shared Strictly Causal PIT Panel Builder (Reusable & Truncation-Invariant)
# ---------------------------------------------------------------------------

def _build_cn_wide_port_panels(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    cn_pit_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Construct all strictly causal aligned price, volatility, MA, and cross-sectional PIT rank matrices."""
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
    ma60 = close.rolling(60, min_periods=45).mean()
    ma120 = close.rolling(120, min_periods=80).mean()
    ma200 = close.rolling(200, min_periods=120).mean()
    roc60 = close.pct_change(60, fill_method=None)

    stock_syms = sorted(stock_frames.keys())
    # Strictly causal listing-age mask (>= 60 trading bars for each stock)
    age_df = close[stock_syms].notna().cumsum()
    valid_mask = age_df >= 60

    enriched_pit = enrich_cn_pit_table_causal(cn_pit_df)
    p = _build_pit_factor_panels(
        stock_frames,
        enriched_pit,
        "CN",
        [
            "roe_pct",
            "cfo_to_assets_pct",
            "cfo_to_ni_pct",
            "ni_yoy_pct",
            "bvps",
            "eps",
            "cfps",
            "debt_to_assets_pct",
            "delta_roe_yoy",
            "ann_eps",
            "ann_cfps",
        ],
        prefix="cn_",
    )

    roe_df = p["roe_pct"].reindex(close.index).where(valid_mask)
    cfo_a_df = p["cfo_to_assets_pct"].reindex(close.index).where(valid_mask)
    cfo_ni_df = p["cfo_to_ni_pct"].reindex(close.index).where(valid_mask)
    ni_g_df = p["ni_yoy_pct"].reindex(close.index).clip(-50.0, 200.0).where(valid_mask)
    bvps_df = p["bvps"].reindex(close.index).where(valid_mask)
    eps_df = p["eps"].reindex(close.index).where(valid_mask)
    cfps_df = p["cfps"].reindex(close.index).where(valid_mask)
    debt_df = p["debt_to_assets_pct"].reindex(close.index).where(valid_mask)
    droe_df = p["delta_roe_yoy"].reindex(close.index).clip(-20.0, 20.0).where(valid_mask)
    ann_eps_df = p["ann_eps"].reindex(close.index).where(valid_mask)
    ann_cfps_df = p["ann_cfps"].reindex(close.index).where(valid_mask)

    rc_st = raw_close[stock_syms].replace(0.0, np.nan)
    bp_df = (bvps_df / rc_st).where(bvps_df > 0.0)
    ey_df = (ann_eps_df / rc_st).where(ann_eps_df > 0.0).clip(0.0, 0.40)
    cfy_df = (ann_cfps_df / rc_st).where(ann_cfps_df > 0.0).clip(0.0, 0.60)

    r_roe = roe_df.rank(axis=1, pct=True)
    r_cfo_a = cfo_a_df.rank(axis=1, pct=True)
    r_nig = ni_g_df.rank(axis=1, pct=True)
    r_bp = bp_df.rank(axis=1, pct=True)
    r_ey = ey_df.rank(axis=1, pct=True)
    r_cfy = cfy_df.rank(axis=1, pct=True)
    r_droe = droe_df.rank(axis=1, pct=True)

    qval_score = (0.25 * r_roe + 0.25 * r_cfo_a + 0.25 * r_nig + 0.25 * r_bp).rank(axis=1, pct=True)
    valdiv_score = (0.30 * r_bp + 0.30 * r_ey + 0.25 * r_cfy + 0.15 * r_roe).rank(axis=1, pct=True)
    mf5_score = (
        0.25 * r_roe + 0.20 * r_cfo_a + 0.20 * r_bp + 0.20 * r_cfy + 0.15 * r_droe.fillna(0.5)
    ).rank(axis=1, pct=True)

    # Strictly causal internal breadth: fraction of eligible stocks currently trading above MA120
    st_above_120 = (close[stock_syms] > ma120[stock_syms]).where(valid_mask & ma120[stock_syms].notna())
    breadth_120 = st_above_120.sum(axis=1) / st_above_120.notna().sum(axis=1).replace(0, np.nan)

    return {
        "close": close,
        "raw_close": raw_close,
        "vol60": vol60,
        "ma60": ma60,
        "ma120": ma120,
        "ma200": ma200,
        "roc60": roc60,
        "eps": eps_df,
        "cfps": cfps_df,
        "cfo_ni": cfo_ni_df,
        "debt": debt_df,
        "qval_score": qval_score,
        "valdiv_score": valdiv_score,
        "mf5_score": mf5_score,
        "breadth_120": breadth_120,
        "stock_syms": stock_syms,
    }


def _select_cross_cluster(
    cands: list[tuple[str, float, float]],
    cluster_map: dict[str, str],
    top_k: int,
    exclude_clusters: set[str] | None = None,
    exclude_syms: set[str] | None = None,
) -> list[tuple[str, float]]:
    cands_sorted = sorted(cands, key=lambda x: (-x[1], x[0]))
    chosen: list[tuple[str, float]] = []
    used_cl = set(exclude_clusters or set())
    used_sym = set(exclude_syms or set())
    for sym, _sc, vol in cands_sorted:
        if sym in used_sym:
            continue
        cl = cluster_map.get(sym, sym)
        if cl in used_cl:
            continue
        used_cl.add(cl)
        used_sym.add(sym)
        chosen.append((sym, vol))
        if len(chosen) >= top_k:
            break
    return chosen


# ---------------------------------------------------------------------------
# 4 Weight Builders (All Strictly Causal, Zero Leverage, <= 35% Per Symbol)
# ---------------------------------------------------------------------------

def build_cn_qval_bond_gold_wide_qtr_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    cn_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    top_k: int = 5,
    max_raw_close: float = 45.0,
) -> pd.DataFrame:
    """Strategy 1: Wide 185-Stock PIT QVal + Dual CGB Bond + Gold Quarterly Portfolio."""
    d = _build_cn_wide_port_panels(stock_frames, defensive_etf_frames, cn_pit_df)
    close, raw_close, vol60, ma120 = d["close"], d["raw_close"], d["vol60"], d["ma120"]
    qval, eps, cfo_ni, debt = d["qval_score"], d["eps"], d["cfo_ni"], d["debt"]
    stock_syms = d["stock_syms"]

    bond5, bond10, gold = "511010.SH", "511260.SH", "518880.SH"
    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row, rc_row, v_row, m120_row = close.loc[ts], raw_close.loc[ts], vol60.loc[ts], ma120.loc[ts]
        sc_row = qval.loc[ts]
        eps_row, cni_row, dbt_row = eps.loc[ts], cfo_ni.loc[ts], debt.loc[ts]

        cands = []
        for s in stock_syms:
            sc = sc_row.get(s, np.nan)
            px = c_row.get(s, np.nan)
            m1 = m120_row.get(s, np.nan)
            v = v_row.get(s, np.nan)
            rc = rc_row.get(s, np.nan)
            if (
                pd.notna(sc) and pd.notna(px) and pd.notna(m1) and pd.notna(v) and v > 0.05
                and pd.notna(rc) and 2.0 <= rc <= max_raw_close
                and px > m1
                and pd.notna(eps_row.get(s)) and float(eps_row[s]) > 0.0
                and pd.notna(cni_row.get(s)) and float(cni_row[s]) >= 0.50
                and pd.notna(dbt_row.get(s)) and float(dbt_row[s]) < 75.0
            ):
                cands.append((s, float(sc), float(v)))

        chosen = _select_cross_cluster(cands, cluster_map, top_k=top_k)
        w_map: dict[str, float] = {}

        # Equity sleeve up to 50% (10% avg per stock -> ¥5,000 >= 100 * ¥45)
        eq_budget = min(0.50, len(chosen) * 0.105)
        if chosen and eq_budget >= 0.09:
            w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in chosen}, max_w=0.14, target_sum=eq_budget))

        # Active defensive sleeves absorb remaining budget (strictly <= 0.35 each)
        rem = max(0.0, 0.98 - sum(w_map.values()))
        b5_ok = bond5 in close.columns and pd.notna(c_row[bond5]) and pd.notna(m120_row[bond5]) and c_row[bond5] > m120_row[bond5]
        b10_ok = bond10 in close.columns and pd.notna(c_row[bond10]) and pd.notna(m120_row[bond10]) and c_row[bond10] > m120_row[bond10]
        g_ok = gold in close.columns and pd.notna(c_row[gold]) and pd.notna(m120_row[gold]) and c_row[gold] > m120_row[gold]

        if g_ok and rem > 0.05:
            gw = min(0.20, rem * 0.35)
            w_map[gold] = gw
            rem -= gw
        if b5_ok and rem >= 0.24:
            b5w = min(0.35, rem * (0.55 if b10_ok else 1.0))
            if b5w >= 0.24:
                w_map[bond5] = b5w
                rem -= b5w
        if b10_ok and rem >= 0.24:
            b10w = min(0.35, rem)
            w_map[bond10] = b10w
            rem -= b10w

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_cn_qval_cashyield_rp_bi_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    cn_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    n_qval: int = 3,
    n_cy: int = 3,
    max_raw_close: float = 45.0,
) -> pd.DataFrame:
    """Strategy 2: 3-Engine Volatility-Balanced Risk Parity (Dual-Bucket PIT Equities + CGB Bonds + Gold)."""
    d = _build_cn_wide_port_panels(stock_frames, defensive_etf_frames, cn_pit_df)
    close, raw_close, vol60, ma120 = d["close"], d["raw_close"], d["vol60"], d["ma120"]
    qval, valdiv, eps, cfps, cfo_ni, debt = d["qval_score"], d["valdiv_score"], d["eps"], d["cfps"], d["cfo_ni"], d["debt"]
    stock_syms = d["stock_syms"]

    bond5, bond10, gold = "511010.SH", "511260.SH", "518880.SH"
    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row, rc_row, v_row, m120_row = close.loc[ts], raw_close.loc[ts], vol60.loc[ts], ma120.loc[ts]
        qv_row, vd_row = qval.loc[ts], valdiv.loc[ts]
        eps_row, cfps_row, cni_row, dbt_row = eps.loc[ts], cfps.loc[ts], cfo_ni.loc[ts], debt.loc[ts]

        qv_cands = []
        cy_cands = []
        for s in stock_syms:
            px = c_row.get(s, np.nan)
            m1 = m120_row.get(s, np.nan)
            v = v_row.get(s, np.nan)
            rc = rc_row.get(s, np.nan)
            if not (pd.notna(px) and pd.notna(m1) and pd.notna(v) and v > 0.05 and pd.notna(rc) and 2.0 <= rc <= max_raw_close and px > m1):
                continue
            if pd.isna(eps_row.get(s)) or float(eps_row[s]) <= 0.0:
                continue
            # Bucket 1: Non-financial Quality-Value white horses
            if (
                pd.notna(qv_row.get(s)) and pd.notna(cni_row.get(s)) and float(cni_row[s]) >= 0.60
                and pd.notna(dbt_row.get(s)) and float(dbt_row[s]) < 75.0
            ):
                qv_cands.append((s, float(qv_row[s]), float(v)))
            # Bucket 2: High Cash-Yield / Earnings-Yield Low-PB (includes Banks, Insurers, Utilities, SOEs!)
            if pd.notna(vd_row.get(s)) and pd.notna(cfps_row.get(s)) and float(cfps_row[s]) > 0.0:
                cy_cands.append((s, float(vd_row[s]), float(v)))

        chosen_qv = _select_cross_cluster(qv_cands, cluster_map, top_k=n_qval)
        used_cl = {cluster_map.get(s, s) for s, _ in chosen_qv}
        used_sym = {s for s, _ in chosen_qv}
        chosen_cy = _select_cross_cluster(cy_cands, cluster_map, top_k=n_cy, exclude_clusters=used_cl, exclude_syms=used_sym)
        chosen_eq = chosen_qv + chosen_cy

        # Compute 3-engine inverse-vol risk-parity weights (with realistic floors/caps for ¥50k lots)
        b5_ok = bond5 in close.columns and pd.notna(c_row[bond5]) and pd.notna(m120_row[bond5]) and c_row[bond5] > m120_row[bond5]
        b10_ok = bond10 in close.columns and pd.notna(c_row[bond10]) and pd.notna(m120_row[bond10]) and c_row[bond10] > m120_row[bond10]
        g_ok = gold in close.columns and pd.notna(c_row[gold]) and pd.notna(m120_row[gold]) and c_row[gold] > m120_row[gold] and pd.notna(v_row[gold]) and v_row[gold] > 0.02

        # Engine vols (bounded cleanly to avoid corner collapse)
        eq_vol = float(np.median([v for _, v in chosen_eq])) * 0.72 if chosen_eq else np.nan
        gold_vol = float(v_row[gold]) if g_ok else np.nan
        bond_vols = [float(v_row[b]) for b, ok in ((bond5, b5_ok), (bond10, b10_ok)) if ok and pd.notna(v_row.get(b)) and float(v_row[b]) > 0.005]
        bond_vol = float(np.mean(bond_vols)) if bond_vols else np.nan

        eng_raw: dict[str, float] = {}
        if chosen_eq and np.isfinite(eq_vol):
            eng_raw["EQ"] = 1.0 / max(eq_vol, 0.12)
        if g_ok and np.isfinite(gold_vol):
            eng_raw["GOLD"] = 1.0 / max(gold_vol, 0.09)
        if bond_vols and np.isfinite(bond_vol):
            # Cap effective bond inverse-vol at 1/0.055 so 2% bond vol doesn't crowd out equity/gold completely
            eng_raw["BOND"] = 1.0 / max(bond_vol, 0.055)

        w_map: dict[str, float] = {}
        if eng_raw:
            tot_iv = sum(eng_raw.values())
            eq_target = (eng_raw.get("EQ", 0.0) / tot_iv) * 0.98
            gold_target = min(0.28, (eng_raw.get("GOLD", 0.0) / tot_iv) * 0.98)
            bond_target = min(0.66 if (b5_ok and b10_ok) else 0.35, (eng_raw.get("BOND", 0.0) / tot_iv) * 0.98)

            # Ensure equity budget can fund chosen stocks cleanly (at least ~9.5% per stock for ¥50k lots)
            max_eq_by_cnt = len(chosen_eq) * 0.105
            eq_w = min(max_eq_by_cnt, max(eq_target, 0.98 - gold_target - bond_target))
            # If equity budget is smaller than 9.5% * len(chosen_eq), trim stock count to keep every slot lot-feasible
            if chosen_eq and eq_w >= 0.095:
                k_fit = max(1, min(len(chosen_eq), int(eq_w / 0.095)))
                sub_eq = chosen_eq[:k_fit]
                w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in sub_eq}, max_w=0.14, target_sum=eq_w))

            if g_ok and gold_target >= 0.04:
                w_map[gold] = gold_target

            rem_for_bond = max(0.0, 0.98 - sum(w_map.values()))
            b_alloc = min(bond_target, rem_for_bond)
            if b5_ok and b10_ok:
                if b_alloc >= 0.50:
                    w_map[bond5] = min(0.35, b_alloc * 0.52)
                    w_map[bond10] = min(0.35, b_alloc - w_map[bond5])
                elif b_alloc >= 0.25:
                    w_map[bond5] = min(0.35, b_alloc)
            elif b5_ok and b_alloc >= 0.25:
                w_map[bond5] = min(0.35, b_alloc)
            elif b10_ok and b_alloc >= 0.25:
                w_map[bond10] = min(0.35, b_alloc)

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_cn_allweather_core_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    cn_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    top_k: int = 4,
    max_raw_close: float = 45.0,
) -> pd.DataFrame:
    """Strategy 3: All-Weather Core Sovereign Bond + Trend Gold + Adaptive Top-4 PIT Quality-CashYield Satellite."""
    d = _build_cn_wide_port_panels(stock_frames, defensive_etf_frames, cn_pit_df)
    close, raw_close, vol60, ma120, ma200, roc60 = d["close"], d["raw_close"], d["vol60"], d["ma120"], d["ma200"], d["roc60"]
    qval, valdiv, eps, cfps = d["qval_score"], d["valdiv_score"], d["eps"], d["cfps"]
    stock_syms = d["stock_syms"]

    blend = 0.50 * qval.fillna(0.5) + 0.50 * valdiv.fillna(0.5)
    bond5, bond10, gold, bench = "511010.SH", "511260.SH", "518880.SH", "510300.SH"

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row, rc_row, v_row = close.loc[ts], raw_close.loc[ts], vol60.loc[ts]
        m120_row, m200_row, roc_row = ma120.loc[ts], ma200.loc[ts], roc60.loc[ts]
        bl_row, eps_row, cfps_row = blend.loc[ts], eps.loc[ts], cfps.loc[ts]
        hs_roc = float(roc_row.get(bench, 0.0)) if pd.notna(roc_row.get(bench, np.nan)) else 0.0

        w_map: dict[str, float] = {}
        # 1. Always-on sovereign bond core (only cut if below MA200 to protect against 2017 bond bear)
        b5_avail = bond5 in close.columns and pd.notna(c_row[bond5])
        b10_avail = bond10 in close.columns and pd.notna(c_row[bond10]) and pd.notna(m120_row[bond10])
        if b5_avail:
            b5_up = pd.isna(m200_row[bond5]) or (c_row[bond5] >= m200_row[bond5])
            if b5_up:
                w_map[bond5] = 0.30 if b10_avail else 0.35
        if b10_avail:
            b10_up = pd.isna(m200_row[bond10]) or (c_row[bond10] >= m200_row[bond10])
            if b10_up:
                w_map[bond10] = 0.28

        # 2. Gold trend/all-weather hedge
        if gold in close.columns and pd.notna(c_row[gold]) and pd.notna(m120_row[gold]):
            w_map[gold] = 0.18 if c_row[gold] > m120_row[gold] else 0.06

        # 3. Adaptive high-conviction Top-4 cross-sector PIT Quality+CashYield equity satellite
        cands = []
        for s in stock_syms:
            px, m1, v, rc = c_row.get(s, np.nan), m120_row.get(s, np.nan), v_row.get(s, np.nan), rc_row.get(s, np.nan)
            r60 = roc_row.get(s, np.nan)
            if (
                pd.notna(px) and pd.notna(m1) and pd.notna(v) and v > 0.05
                and pd.notna(rc) and 2.0 <= rc <= max_raw_close
                and px > m1 and pd.notna(r60) and float(r60) > hs_roc
                and pd.notna(eps_row.get(s)) and float(eps_row[s]) > 0.0
                and pd.notna(cfps_row.get(s)) and float(cfps_row[s]) > 0.0
                and pd.notna(bl_row.get(s))
            ):
                cands.append((s, float(bl_row[s]), float(v)))

        chosen = _select_cross_cluster(cands, cluster_map, top_k=top_k)
        rem = max(0.0, 0.98 - sum(w_map.values()))
        eq_budget = min(rem, len(chosen) * 0.11, 0.42)
        if chosen and eq_budget >= 0.095:
            k_fit = max(1, min(len(chosen), int(eq_budget / 0.095)))
            w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in chosen[:k_fit]}, max_w=0.14, target_sum=eq_budget))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_cn_breadth_regime_switch_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    cn_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    breadth_thresh: float = 0.45,
    max_raw_close: float = 45.0,
) -> pd.DataFrame:
    """Strategy 4: 185-Stock Internal Breadth Regime Switch (5-Pillar PIT Equity Core <-> Dual CGB Bond & Gold)."""
    d = _build_cn_wide_port_panels(stock_frames, defensive_etf_frames, cn_pit_df)
    close, raw_close, vol60, ma60, ma120 = d["close"], d["raw_close"], d["vol60"], d["ma60"], d["ma120"]
    mf5, eps, cfps, breadth = d["mf5_score"], d["eps"], d["cfps"], d["breadth_120"]
    stock_syms = d["stock_syms"]

    bond5, bond10, gold = "511010.SH", "511260.SH", "518880.SH"
    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row, rc_row, v_row = close.loc[ts], raw_close.loc[ts], vol60.loc[ts]
        m60_row, m120_row = ma60.loc[ts], ma120.loc[ts]
        sc_row, eps_row, cfps_row = mf5.loc[ts], eps.loc[ts], cfps.loc[ts]
        br = float(breadth.loc[ts]) if pd.notna(breadth.loc[ts]) else 0.0
        risk_on = br >= breadth_thresh

        cands = []
        for s in stock_syms:
            px, v, rc = c_row.get(s, np.nan), v_row.get(s, np.nan), rc_row.get(s, np.nan)
            gate_ma = m60_row.get(s, np.nan) if risk_on else m120_row.get(s, np.nan)
            if (
                pd.notna(px) and pd.notna(gate_ma) and pd.notna(v) and v > 0.05
                and pd.notna(rc) and 2.0 <= rc <= max_raw_close
                and px > gate_ma
                and pd.notna(eps_row.get(s)) and float(eps_row[s]) > 0.0
                and pd.notna(cfps_row.get(s)) and float(cfps_row[s]) > 0.0
                and pd.notna(sc_row.get(s))
            ):
                cands.append((s, float(sc_row[s]), float(v)))

        top_k = 6 if risk_on else 2
        chosen = _select_cross_cluster(cands, cluster_map, top_k=top_k)
        w_map: dict[str, float] = {}

        eq_cap = 0.60 if risk_on else 0.20
        eq_budget = min(eq_cap, len(chosen) * 0.105)
        if chosen and eq_budget >= 0.095:
            w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in chosen}, max_w=0.14, target_sum=eq_budget))

        rem = max(0.0, 0.98 - sum(w_map.values()))
        g_ok = gold in close.columns and pd.notna(c_row[gold]) and pd.notna(m120_row[gold]) and c_row[gold] > m120_row[gold]
        b5_ok = bond5 in close.columns and pd.notna(c_row[bond5]) and pd.notna(m120_row[bond5]) and c_row[bond5] > m120_row[bond5]
        b10_ok = bond10 in close.columns and pd.notna(c_row[bond10]) and pd.notna(m120_row[bond10]) and c_row[bond10] > m120_row[bond10]

        if g_ok and rem > 0.05:
            gw = min(0.18, rem * 0.30)
            w_map[gold] = gw
            rem -= gw
        if risk_on:
            if b5_ok and rem >= 0.24:
                w_map[bond5] = min(0.30, rem)
        else:
            if b5_ok and rem >= 0.24:
                b5w = min(0.35, rem * (0.52 if b10_ok else 1.0))
                w_map[bond5] = b5w
                rem -= b5w
            if b10_ok and rem >= 0.24:
                w_map[bond10] = min(0.35, rem)

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)
