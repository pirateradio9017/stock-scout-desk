"""Research Batch 19 (Route 1): Global Cross-Market Multi-Engine Portfolios (USD Single-Account 20.8Y & US+CN Dual-Desk Unified).

All weight builders are strictly causal (verified by full-chain OHLCV + PIT + macro truncation invariance),
zero leverage (sum(w) <= 1.0), and obey hard `max_single_weight <= 0.35`.

Strategies (trial_count=3):
1. us_global_5engine_allweather_v19:
   USD Single-Account 20.8Y (2006-02 .. 2026-11) 5-Engine Global All-Weather:
   US Core/Def Equity (SPY/XLP/XLV) + Non-US/China Equity (EFA/EWJ/FXI) + Rate-Shock-Guarded Bond/TIPS (IEF/TIP)
   + Gold (GLD) + MA200-Filtered Broad Commodities (DBC). Zero QQQ/XLK tech concentration!
2. us_global_5engine_invvol_rp_v19:
   USD Single-Account 20.8Y (2006-02 .. 2026-11) 5-Engine Volatility-Balanced Global Risk Parity across the same
   5 macroeconomic buckets using 60-day inverse volatility + TNX shock & DBC trend guards.
3. global_us_cn_dual_desk_unified_v19:
   True Cross-Border Household Dual-Desk Portfolio (2014-01 .. 2026-11, native USD `US_PAPER` + native CNY `CN_PAPER`,
   evaluated in BOTH FX-converted CNY-base and USD-base via daily `CNY=X` FX spot!):
   - US Sleeve (50% household capital): Global 5-Engine Defensive Core (SPY/XLP/EFA/IEF[TNX guard]/TIP/GLD/DBC[MA200])
   - CN Sleeve (50% household capital): 185-Stock (incl. 22 Delisted) Dual-Bucket PIT Quality+CashYield Top-4 Core
     (no noisy MA120 whip-saw; raw_close <= ¥45; max 1/cluster) + Always-On Dual CGB Bonds (511010/511260) + Gold (518880).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.models import StrategySpec
from strategies.research_batch_12_portfolio import _cap_and_normalize, _close_matrix
from strategies.research_batch_16_cn_wide_port import _build_cn_wide_port_panels, _select_cross_cluster
from strategies.research_batch_17_us_22y import _align_us_macro_lag1

SPEC_US_GLOBAL_5ENG_AW_V19 = StrategySpec(
    strategy_id="us_global_5engine_allweather_v19",
    name="US Single-Account 20.8Y Global 5-Engine All-Weather (US/Intl Equity + TNX-Guarded Bond/TIPS + Gold + MA200 Commodities)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "突破单一美股/美债二元局限，在USD单账户(20.8年全周期纯ETF，零QQQ/XLK科技偏置)中配置五大宏观正交引擎："
        "美股防御核心(18% SPY+8% XLP+8% XLV) + 欧日中跨国权益(8% EFA+4% EWJ+4% FXI) + 利率冲击保护美债/TIPS"
        "(14% IEF[仅^TNX超120日均线+0.65%暂避短息]+10% TIP) + 16% 黄金(GLD) + 10% 大宗商品(DBC，仅站上MA200配置避开"
        "2012-2016商品熊市负展期磨损、完整捕获2006-2008与2022通胀爆发)。季频(60日)+8%死区极低换手。"
        "对手盘为单一押注本国股债、在2008通缩危机或2022通胀加息周期被迫承受剧烈回撤的本土集中配置资金。"
    ),
    invalidation_regime=(
        "全球五大宏观资产（美股、非美股、通胀债、黄金、大宗商品）同时长期跑输美元无风险短债利率。"
    ),
    trial_count=3,
    params={"tnx_shock_thresh": 0.65, "rebal_days": 60, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_GLOBAL_5ENG_AW_V19",
)

SPEC_US_GLOBAL_5ENG_RP_V19 = StrategySpec(
    strategy_id="us_global_5engine_invvol_rp_v19",
    name="US Single-Account 20.8Y Global 5-Engine Inverse-Volatility Risk Parity + Macro Shock Shields",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在五大全球宏观引擎间用60日逆波动率动态均衡风险预算（防止高波权益独占方差），叠加^TNX极端加息保护避开债崩"
        "及DBC MA200趋势滤网避开大宗商品负展期磨损，单标的严格<=35%、零杠杆、季频低换手。"
        "对手盘为资本加权配置导致90%波动来自单一股票因子的传统组合。"
    ),
    invalidation_regime=(
        "股债金商品相关性长期趋同为+1且波动率结构剧烈跳变，使逆波风险平价失去分散增益。"
    ),
    trial_count=3,
    params={"tnx_shock_thresh": 0.65, "rebal_days": 60, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_GLOBAL_5ENG_RP_V19",
)

SPEC_GLOBAL_US_CN_DUAL_DESK_V19 = StrategySpec(
    strategy_id="global_us_cn_dual_desk_unified_v19",
    name="Global US+CN Dual-Desk Unified Portfolio (Native USD Global 5-Engine + Native CNY 185-Stock PIT Core & Dual CGB)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "利用灏哥天然分账结构(US_PAPER美元账本 + CN_PAPER人民币账本)实现零跨境换汇摩擦的中美跨周期低相关联合组合："
        "美股端(50%)配置全球5引擎防御核心(SPY/XLP/EFA/IEF/TIP/GLD/DBC)；A股端(50%)配置185股含22退市宽池"
        "双桶PIT基本面(质量价值+高现金流红利低PB，开放银行公用事业参与，去MA120高频磨损)+双国债(511010/511260)+黄金。"
        "中美货币周期与股市周期深度错位（如2022美熊中稳、2023/2026中弱美强），真实按CNY=X汇率同时在CNY和USD双本位下"
        "实现显著高于单一市场的风险调整收益与回撤压缩。对手盘为受单一国别本土偏见(Home Bias)限制的资金。"
    ),
    invalidation_regime=(
        "中美股市与双边国债在极端全球金融危机下相关性同步飙升至高位，且人民币/美元汇率出现剧烈单边损耗。"
    ),
    trial_count=3,
    params={"us_weight": 0.50, "cn_weight": 0.50, "rebal_days": 60, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="GLOBAL_DUAL_DESK_V19",
)


def build_us_global_5engine_allweather_weights(
    frames: dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    tnx_shock_thresh: float = 0.65,
) -> pd.DataFrame:
    """Strategy 1: 20.8Y USD Global 5-Engine All-Weather Core."""
    close = _close_matrix(frames)
    ma200 = close.rolling(200, min_periods=120).mean()
    mac = _align_us_macro_lag1(close.index, macro_df)
    tnx_l1 = mac["tnx_lag1"].ffill()
    tnx_ma120 = tnx_l1.rolling(120, min_periods=60).mean()
    tnx_shock = (tnx_l1 - tnx_ma120) > float(tnx_shock_thresh)

    base = {
        "SPY": 0.18,
        "XLP": 0.08,
        "XLV": 0.08,
        "EFA": 0.08,
        "EWJ": 0.04,
        "FXI": 0.04,
        "IEF": 0.14,
        "TIP": 0.10,
        "GLD": 0.16,
        "DBC": 0.10,
    }
    avail = {s for s in base if s in close.columns}

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        m200_row = ma200.loc[ts]
        shock_on = bool(tnx_shock.iloc[i]) if pd.notna(tnx_shock.iloc[i]) else False
        w_map: dict[str, float] = {}
        for sym, w in base.items():
            if sym not in avail or pd.isna(c_row[sym]):
                continue
            if sym == "IEF" and shock_on:
                continue
            if sym == "DBC":
                if pd.isna(m200_row[sym]) or c_row[sym] <= m200_row[sym]:
                    continue
            w_map[sym] = w
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_us_global_5engine_invvol_rp_weights(
    frames: dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    tnx_shock_thresh: float = 0.65,
) -> pd.DataFrame:
    """Strategy 2: 20.8Y USD Global 5-Engine Volatility-Balanced Risk Parity."""
    close = _close_matrix(frames)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    ma200 = close.rolling(200, min_periods=120).mean()
    ret126 = close.pct_change(126, fill_method=None)

    mac = _align_us_macro_lag1(close.index, macro_df)
    tnx_l1 = mac["tnx_lag1"].ffill()
    tnx_ma120 = tnx_l1.rolling(120, min_periods=60).mean()
    tnx_shock = (tnx_l1 - tnx_ma120) > float(tnx_shock_thresh)

    us_eq_pool = [s for s in ["SPY", "XLP", "XLV"] if s in close.columns]
    intl_eq_pool = [s for s in ["EFA", "EWJ", "FXI"] if s in close.columns]

    rows = []
    for i, ts in enumerate(close.index):
        if i < 130:
            rows.append({})
            continue
        c, v, m200, r6 = close.loc[ts], vol60.loc[ts], ma200.loc[ts], ret126.loc[ts]
        shock_on = bool(tnx_shock.iloc[i]) if pd.notna(tnx_shock.iloc[i]) else False

        # Build 5 engine inverse-vol targets (each capped so no engine hogs > 35%)
        eng_iv: dict[str, float] = {}
        eng_members: dict[str, list[tuple[str, float]]] = {}

        # Engine 1: US Core/Def Equity (top-2 by 6m risk-adj return, always on)
        us_c = [
            (s, float(r6[s]) / float(v[s]), float(v[s]))
            for s in us_eq_pool
            if pd.notna(c[s]) and pd.notna(v[s]) and v[s] > 0.04 and pd.notna(r6[s])
        ]
        us_c.sort(key=lambda x: (-x[1], x[0]))
        if us_c:
            top_us = us_c[:2]
            eng_members["US_EQ"] = [(s, vol) for s, _sc, vol in top_us]
            eng_iv["US_EQ"] = 1.35 / max(float(np.mean([vol for _, _, vol in top_us])), 0.10)

        # Engine 2: Intl/China Equity (top-1 > MA200, else EFA at 0.5x)
        intl_c = [
            (s, float(r6[s]) / float(v[s]), float(v[s]))
            for s in intl_eq_pool
            if pd.notna(c[s]) and pd.notna(m200[s]) and pd.notna(v[s]) and v[s] > 0.05 and pd.notna(r6[s]) and c[s] > m200[s]
        ]
        intl_c.sort(key=lambda x: (-x[1], x[0]))
        if intl_c:
            s0, _sc0, v0 = intl_c[0]
            eng_members["INTL_EQ"] = [(s0, v0)]
            eng_iv["INTL_EQ"] = 0.85 / max(v0, 0.12)
        elif "EFA" in close.columns and pd.notna(v.get("EFA")) and float(v["EFA"]) > 0.05:
            eng_members["INTL_EQ"] = [("EFA", float(v["EFA"]))]
            eng_iv["INTL_EQ"] = 0.40 / max(float(v["EFA"]), 0.12)

        # Engine 3: Sovereign + Inflation Bonds (IEF guarded by TNX shock, TIP always on)
        b_mems = []
        if (not shock_on) and "IEF" in close.columns and pd.notna(v.get("IEF")) and float(v["IEF"]) > 0.01:
            b_mems.append(("IEF", float(v["IEF"])))
        if "TIP" in close.columns and pd.notna(v.get("TIP")) and float(v["TIP"]) > 0.01:
            b_mems.append(("TIP", float(v["TIP"])))
        if b_mems:
            eng_members["BONDS"] = b_mems
            b_scale = 1.0 if not shock_on else 0.45
            eng_iv["BONDS"] = b_scale / max(float(np.mean([vol for _, vol in b_mems])), 0.07)

        # Engine 4: Monetary Gold (always on)
        if "GLD" in close.columns and pd.notna(v.get("GLD")) and float(v["GLD"]) > 0.02:
            eng_members["GOLD"] = [("GLD", float(v["GLD"]))]
            eng_iv["GOLD"] = 1.0 / max(float(v["GLD"]), 0.10)

        # Engine 5: Physical Commodities DBC (active only > MA200)
        if "DBC" in close.columns and pd.notna(c.get("DBC")) and pd.notna(m200.get("DBC")) and pd.notna(v.get("DBC")) and float(v["DBC"]) > 0.04 and c["DBC"] > m200["DBC"]:
            eng_members["COMM"] = [("DBC", float(v["DBC"]))]
            eng_iv["COMM"] = 0.75 / max(float(v["DBC"]), 0.12)

        w_map: dict[str, float] = {}
        if eng_iv:
            # Leave cash naturally when TNX shock or DBC bear disables engines
            max_total = 0.99 if (not shock_on and "COMM" in eng_iv) else (0.85 if shock_on else 0.92)
            eng_w = _cap_and_normalize(eng_iv, max_w=0.35, target_sum=max_total)
            for ename, ew in eng_w.items():
                mems = eng_members[ename]
                sub_w = _cap_and_normalize({s: 1.0 / max(vol, 0.04) for s, vol in mems}, max_w=0.34, target_sum=ew)
                for s, sw in sub_w.items():
                    w_map[s] = w_map.get(s, 0.0) + sw
            # Final hard cap safety
            w_map = _cap_and_normalize(w_map, max_w=0.34, target_sum=min(0.99, sum(w_map.values())))
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_cn_dual_desk_sleeve_weights(
    stock_frames: dict[str, pd.DataFrame],
    defensive_etf_frames: dict[str, pd.DataFrame],
    cn_pit_df: pd.DataFrame,
    cluster_map: dict[str, str],
    top_k: int = 4,
    max_raw_close: float = 45.0,
) -> pd.DataFrame:
    """CN Sleeve for Strategy 3: Permanent Low-Turnover Dual-Bucket PIT (QVal+CashYield) + Always-On Dual CGB + Gold.

    Eliminates noisy MA120 stock/bond whip-sawing so the CN sleeve delivers steady fundamental + sovereign bond + gold
    carry in CNY, pairing cleanly with the US Global 5-Engine sleeve!
    """
    d = _build_cn_wide_port_panels(stock_frames, defensive_etf_frames, cn_pit_df)
    close, raw_close, vol60 = d["close"], d["raw_close"], d["vol60"]
    qval, valdiv, eps, cfps = d["qval_score"], d["valdiv_score"], d["eps"], d["cfps"]
    stock_syms = d["stock_syms"]

    blend = 0.50 * qval.fillna(0.5) + 0.50 * valdiv.fillna(0.5)
    bond5, bond10, gold = "511010.SH", "511260.SH", "518880.SH"

    rows = []
    for i, ts in enumerate(close.index):
        if i < 60:
            rows.append({})
            continue
        c_row, rc_row, v_row = close.loc[ts], raw_close.loc[ts], vol60.loc[ts]
        bl_row, eps_row, cfps_row = blend.loc[ts], eps.loc[ts], cfps.loc[ts]

        cands = []
        for s in stock_syms:
            px, v, rc = c_row.get(s, np.nan), v_row.get(s, np.nan), rc_row.get(s, np.nan)
            if (
                pd.notna(px) and pd.notna(v) and v > 0.05
                and pd.notna(rc) and 2.0 <= rc <= max_raw_close
                and pd.notna(eps_row.get(s)) and float(eps_row[s]) > 0.0
                and pd.notna(cfps_row.get(s)) and float(cfps_row[s]) > 0.0
                and pd.notna(bl_row.get(s))
            ):
                cands.append((s, float(bl_row[s]), float(v)))

        chosen = _select_cross_cluster(cands, cluster_map, top_k=top_k)
        w_map: dict[str, float] = {}
        # Always-on low-turnover sovereign bond ballast (lot-feasible on ¥50k)
        b10_ready = bond10 in close.columns and pd.notna(c_row.get(bond10))
        if bond5 in close.columns and pd.notna(c_row.get(bond5)):
            w_map[bond5] = 0.28 if b10_ready else 0.34
        if b10_ready:
            w_map[bond10] = 0.24
        if gold in close.columns and pd.notna(c_row.get(gold)):
            w_map[gold] = 0.14

        rem = max(0.0, 0.98 - sum(w_map.values()))
        eq_budget = min(rem, 0.42, len(chosen) * 0.11)
        if chosen and eq_budget >= 0.095:
            k_fit = max(1, min(len(chosen), int(eq_budget / 0.095)))
            w_map.update(_cap_and_normalize({s: 1.0 / v for s, v in chosen[:k_fit]}, max_w=0.14, target_sum=eq_budget))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_us_dual_desk_sleeve_weights(
    frames: dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    tnx_shock_thresh: float = 0.65,
) -> pd.DataFrame:
    """US Sleeve for Strategy 3 (strictly distinct from locked v18): Global Defensive + Intl + Commodity/Gold Core."""
    close = _close_matrix(frames)
    ma200 = close.rolling(200, min_periods=120).mean()
    mac = _align_us_macro_lag1(close.index, macro_df)
    tnx_l1 = mac["tnx_lag1"].ffill()
    tnx_ma120 = tnx_l1.rolling(120, min_periods=60).mean()
    tnx_shock = (tnx_l1 - tnx_ma120) > float(tnx_shock_thresh)

    base = {
        "SPY": 0.22,
        "XLP": 0.14,
        "EFA": 0.10,
        "IEF": 0.18,
        "TIP": 0.12,
        "GLD": 0.14,
        "DBC": 0.10,
    }
    avail = {s for s in base if s in close.columns}

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row, m200_row = close.loc[ts], ma200.loc[ts]
        shock_on = bool(tnx_shock.iloc[i]) if pd.notna(tnx_shock.iloc[i]) else False
        w_map: dict[str, float] = {}
        for sym, w in base.items():
            if sym not in avail or pd.isna(c_row[sym]):
                continue
            if sym == "IEF" and shock_on:
                continue
            if sym == "DBC" and (pd.isna(m200_row[sym]) or c_row[sym] <= m200_row[sym]):
                continue
            w_map[sym] = w
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)
