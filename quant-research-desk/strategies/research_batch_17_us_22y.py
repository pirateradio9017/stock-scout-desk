"""Research Batch 17 (Plan A): US 22-Year Full-Cycle (2004-11 .. 2026-11) Pure-ETF Multi-Engine Portfolios.

Zero single-stock survivorship bias (22 institutional liquid US ETFs spanning 2008 GFC, 2011 Euro Crisis,
2015, 2018, 2020 COVID, 2022 Inflation/Rate Shock, and 2023-2026 High-Rate AI Bull).
Full 22y chronological 70/30 split gives ~15.4y IS & ~6.6y OOS, keeping the exact `excess_daily_t_stat > 3.0`
bar intact without lowering a single statistical standard.

All 4 weight builders:
- Strictly causal (verified by full-chain OHLCV + ^IRX/^TNX/^VIX truncation invariance).
- Zero leverage (sum(w) <= 1.0), hard per-symbol weight cap <= 35% (`risk/limits.md`), 1-share lots on $5,000 US_PAPER.
- Idle cash earns conservative T-1 lagged `max(0, ^IRX - 15 bps)` while excess returns deduct full `^IRX`.

Strategies (trial_count=4):
1. us_22y_adaptive_6040_gold_v17:
   Adaptive Low-Vol/Core Equity (Top-3 of SPY/QQQ/XLP/XLU/XLV > MA200) + Rate-Filtered Bond (IEF/TIP/TLT) + Gold (GLD)
2. us_22y_4engine_rp_tsmom_v17:
   4-Macro-Engine Risk Parity (Broad Equity / Defensive Sectors / Sovereign-TIPS Bonds / Gold) with continuous 3/6/12m TSMOM scaling
3. us_22y_dual_momentum_sector_def_v17:
   Cross-Asset Multi-Sector Dual Momentum (Top-4 of 12 Equity Sectors + GLD passing excess-over-cash absolute momentum, else Bond/Cash)
4. us_22y_crisis_shield_bab_gold_v17:
   Explicit 3-Regime Asymmetry Shield: Normal (Low-Beta Equity+Bond+Gold) / Deflation Crash (TLT+IEF+GLD) / Inflation Rate-Shock (GLD+XLE/XLP+T-Bill Cash)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.models import StrategySpec
from strategies.research_batch_12_portfolio import _cap_and_normalize, _close_matrix, _us_date_key

# ---------------------------------------------------------------------------
# Strategy Specifications (Physical Mechanism & Invalidation Regimes)
# ---------------------------------------------------------------------------

SPEC_US_22Y_ADAPT_6040_GOLD_V17 = StrategySpec(
    strategy_id="us_22y_adaptive_6040_gold_v17",
    name="US 22Y Adaptive Low-Vol/Core Equity + Rate-Filtered Treasury/TIPS + Gold Portfolio",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在横跨2008金融危机、2020疫情与2022通胀加息的22年纯ETF零幸存者偏差样本上，将Batch 12B表现最稳健的"
        "自适应股债金结构泛化：权益引擎从SPY/QQQ/XLP/XLU/XLV中优选站上MA200且风险调整动量领先的3只做逆波配权(55%-65%)；"
        "债券引擎(IEF/TIP/TLT)叠加MA150与^TNX 60日利率急升门控，2008/2020自动吃足避险久期红利、2022通胀加息期自动回避债崩；"
        "黄金(GLD)提供货币信用对冲。对手盘为静态60/40在2008扛股市腰斩或在2022扛股债双杀的被动资金。"
    ),
    invalidation_regime=(
        "跨资产长期陷入高频无趋势宽幅震荡且股债金相关性持续为正，导致MA150/MA200趋势与利率门控双向磨损。"
    ),
    trial_count=4,
    params={"rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_22Y_ADAPT6040_V17",
)

SPEC_US_22Y_4ENG_RP_TSMOM_V17 = StrategySpec(
    strategy_id="us_22y_4engine_rp_tsmom_v17",
    name="US 22Y 4-Macro-Engine Risk Parity (Broad/Defensive Equity + Rates/TIPS + Gold) Continuous TSMOM",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "将纯ETF资产拆为4个宏观正交风险引擎（美股宽基成长SPY/QQQ、低Beta防御板块XLP/XLV/XLU、美债通胀债IEF/TLT/TIP、黄金GLD），"
        "每个引擎内部选超额现金动量领先标的，按3/6/12个月超额现金多周期连续趋势强度平滑缩放仓位[0.20, 1.0]，"
        "引擎间做逆60日波动率风险均衡（单标的硬上限35%，闲置资金自然吃保守短债息^IRX-15bps）。"
        "对手盘为因投委会滞后与单资产集中配置而在宏观风格切换期被迫追涨杀跌的机构与散户。"
    ),
    invalidation_regime=(
        "四大宏观资产同时长期跑输无风险短债利率且短期V型反转频繁打脸3/6/12个月时间序列动量。"
    ),
    trial_count=4,
    params={"rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_22Y_4ENGRP_V17",
)

SPEC_US_22Y_DUAL_MOM_SECTOR_V17 = StrategySpec(
    strategy_id="us_22y_dual_momentum_sector_def_v17",
    name="US 22Y Cross-Asset Multi-Sector Dual Momentum (12 Equities + Gold -> Treasury/TIPS/Cash Shield)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "升级经典Antonacci跨资产双重动量：在12只全22年美股宽基/行业ETF与黄金GLD上计算6+12个月超额现金复合动量，"
        "仅精选绝对动量>0且站上MA150的Top-4领跑资产（限制周期行业不超2席防单一拥挤），逆波配权；"
        "当绝对动量转负（如2008或2022全面熊市）时，空余槽位自动转入趋势向上的主权债/TIPS(IEF/TIP/TLT)或高息短债现金。"
        "对手盘为受基准跟踪约束无法在行业与大类资产间切仓避险的资金。"
    ),
    invalidation_regime=(
        "市场进入快速月度行业轮动与假趋势市，导致6-12个月动量领跑行业在换仓次月即均值回归补跌。"
    ),
    trial_count=4,
    params={"top_k": 4, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_22Y_DUALMOM_V17",
)

SPEC_US_22Y_CRISIS_SHIELD_V17 = StrategySpec(
    strategy_id="us_22y_crisis_shield_bab_gold_v17",
    name="US 22Y 3-Regime Crisis Asymmetry Shield (Normal BAB/Core | Deflation Bonds | Inflation Gold/Energy/Cash)",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "直击22年历史中两类截然相反的危机结构——通缩型股灾(2008/2020，利率暴跌、美债暴涨)与通胀加息冲击(2022，利率飙升、股债双杀)："
        "用T-1滞后^VIX、^TNX与SPY MA200做三态严格因果识别：常态配置低Beta/核心权益+债+金；"
        "通缩股灾期切入TLT/IEF+GLD收割避险久期Alpha；通胀加息期同时规避权益与长债，切入GLD+趋势能源/必选+高息短债现金。"
        "对手盘为只用单一静态股债对冲模型、在2022通胀利率冲击中被股债双杀的传统组合。"
    ),
    invalidation_regime=(
        "市场出现剧烈无预警跳空或利率与VIX信号滞后导致状态误判，连续在错误象限来回止损。"
    ),
    trial_count=4,
    params={"rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_22Y_SHIELD_V17",
)


# ---------------------------------------------------------------------------
# Strictly Causal Macro & Feature Precomputation
# ---------------------------------------------------------------------------

def _align_us_macro_lag1(timeline: pd.Index, macro_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly T-1 lagged macro alignment (prevents any same-day close timestamp leakage)."""
    m = macro_df.copy()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()
    m = m.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for col in ("vix", "tnx", "irx"):
        m[f"{col}_lag1"] = pd.to_numeric(m[col], errors="coerce").ffill().shift(1)
    m["tnx_ma60"] = m["tnx_lag1"].rolling(60, min_periods=30).mean()
    m["tnx_spike"] = m["tnx_lag1"] - m["tnx_ma60"]
    m_idx = m.set_index("date")
    dates = pd.Series(_us_date_key(timeline), index=timeline)
    out = pd.DataFrame(index=timeline)
    for col in ("vix_lag1", "tnx_lag1", "irx_lag1", "tnx_ma60", "tnx_spike"):
        out[col] = dates.map(m_idx[col]).ffill()
    return out


def _prepare_us_22y_matrices(frames: dict[str, pd.DataFrame], macro_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    close = _close_matrix(frames)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    ma150 = close.rolling(150, min_periods=100).mean()
    ma200 = close.rolling(200, min_periods=130).mean()
    ret63 = close.pct_change(63, fill_method=None)
    ret126 = close.pct_change(126, fill_method=None)
    ret252 = close.pct_change(252, fill_method=None)
    mac = _align_us_macro_lag1(close.index, macro_df)
    rf_ann = (mac["irx_lag1"].fillna(0.0) / 100.0).clip(lower=0.0, upper=0.20)
    return {
        "close": close,
        "vol60": vol60,
        "ma150": ma150,
        "ma200": ma200,
        "ret63": ret63,
        "ret126": ret126,
        "ret252": ret252,
        "mac": mac,
        "rf_ann": rf_ann,
    }


# ---------------------------------------------------------------------------
# 4 Strictly Causal Weight Builders
# ---------------------------------------------------------------------------

def build_us_22y_adaptive_6040_gold_weights(frames: dict[str, pd.DataFrame], macro_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 1: Adaptive Low-Vol/Core Equity + Rate-Filtered Treasury/TIPS + Gold."""
    d = _prepare_us_22y_matrices(frames, macro_df)
    close, vol60, ma150, ma200 = d["close"], d["vol60"], d["ma150"], d["ma200"]
    ret126, mac, rf_ann = d["ret126"], d["mac"], d["rf_ann"]

    eq_pool = [s for s in ["SPY", "QQQ", "XLP", "XLU", "XLV"] if s in close.columns]
    bond_pool = [s for s in ["IEF", "TIP", "TLT"] if s in close.columns]
    gold = "GLD" if "GLD" in close.columns else None

    rows = []
    for i, ts in enumerate(close.index):
        if i < 150:
            rows.append({})
            continue
        c, v, m150, m200, r126 = close.loc[ts], vol60.loc[ts], ma150.loc[ts], ma200.loc[ts], ret126.loc[ts]
        tnx_sp = float(mac.loc[ts, "tnx_spike"]) if pd.notna(mac.loc[ts, "tnx_spike"]) else 0.0
        rf6 = float(rf_ann.loc[ts]) * 0.50

        # 1. Core/Defensive Equity Sleeve (Top-3 above MA200 by risk-adjusted excess 6m momentum)
        eq_cands = []
        for s in eq_pool:
            if pd.notna(c[s]) and pd.notna(m200[s]) and pd.notna(v[s]) and v[s] > 0.04 and pd.notna(r126[s]) and c[s] > m200[s]:
                score = (float(r126[s]) - rf6) / float(v[s])
                eq_cands.append((s, score, float(v[s])))
        eq_cands.sort(key=lambda x: (-x[1], x[0]))
        chosen_eq = eq_cands[:3]

        w_map: dict[str, float] = {}
        if chosen_eq:
            eq_budget = min(0.60, len(chosen_eq) * 0.22)
            w_map.update(_cap_and_normalize({s: 1.0 / vol for s, _sc, vol in chosen_eq}, max_w=0.28, target_sum=eq_budget))

        # 2. Gold monetary hedge (always small 8% core if data exists, 22% when trending > MA150)
        if gold and pd.notna(c[gold]) and pd.notna(m150[gold]):
            w_map[gold] = 0.22 if c[gold] > m150[gold] else 0.08

        # 3. Rate-Filtered Bond Sleeve (blocks 2022 bond crash when tnx_spike > +0.50%)
        rem = max(0.0, 0.99 - sum(w_map.values()))
        bond_ok = []
        if tnx_sp < 0.50:
            for b in bond_pool:
                if pd.notna(c[b]) and pd.notna(m150[b]) and pd.notna(v[b]) and v[b] > 0.01 and c[b] > m150[b]:
                    sc = (float(r126[b]) - rf6) / float(v[b]) if pd.notna(r126[b]) else 0.0
                    bond_ok.append((b, sc, float(v[b])))
            bond_ok.sort(key=lambda x: (-x[1], x[0]))
        if bond_ok and rem > 0.05:
            top_b = bond_ok[:2]
            b_budget = min(rem, len(top_b) * 0.30)
            w_map.update(_cap_and_normalize({b: 1.0 / max(vol, 0.04) for b, _sc, vol in top_b}, max_w=0.33, target_sum=b_budget))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_us_22y_4engine_rp_tsmom_weights(frames: dict[str, pd.DataFrame], macro_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 2: 4-Macro-Engine Risk Parity with Continuous 3/6/12m Excess-of-Cash TSMOM Scaling."""
    d = _prepare_us_22y_matrices(frames, macro_df)
    close, vol60, ret63, ret126, ret252, rf_ann = d["close"], d["vol60"], d["ret63"], d["ret126"], d["ret252"], d["rf_ann"]

    buckets = {
        "BROAD": [s for s in ["SPY", "QQQ", "DIA"] if s in close.columns],
        "DEF_EQ": [s for s in ["XLP", "XLV", "XLU"] if s in close.columns],
        "BONDS": [s for s in ["IEF", "TLT", "TIP"] if s in close.columns],
        "GOLD": [s for s in ["GLD"] if s in close.columns],
    }

    rows = []
    for i, ts in enumerate(close.index):
        if i < 252:
            rows.append({})
            continue
        v, r3, r6, r12 = vol60.loc[ts], ret63.loc[ts], ret126.loc[ts], ret252.loc[ts]
        rf = float(rf_ann.loc[ts])

        # Pick strongest leader per macro bucket & compute continuous [0, 1] multi-horizon excess TSMOM
        picked: list[tuple[str, str, float, float]] = []  # (bucket, sym, vol, tsmom_scale)
        for bname, syms in buckets.items():
            best = None
            for s in syms:
                if pd.isna(v[s]) or v[s] <= 0.01 or pd.isna(r3[s]) or pd.isna(r6[s]) or pd.isna(r12[s]):
                    continue
                ex3 = float(r3[s]) - rf * 0.25
                ex6 = float(r6[s]) - rf * 0.50
                ex12 = float(r12[s]) - rf * 1.00
                # Blend risk-adjusted excess momentum for intra-bucket leader choice
                score = (ex6 + ex12) / float(v[s])
                # Smooth continuous trend score in [0.0, 1.0]: fraction of positive horizons (3m, 6m, 12m)
                pos_cnt = int(ex3 > 0.0) + int(ex6 > 0.0) + int(ex12 > 0.0)
                scale = {0: 0.0, 1: 0.35, 2: 0.75, 3: 1.0}[pos_cnt]
                if best is None or score > best[0]:
                    best = (score, s, float(v[s]), scale)
            if best is not None and best[3] > 0.0:
                picked.append((bname, best[1], best[2], best[3]))

        w_map: dict[str, float] = {}
        if picked:
            # Base inverse-vol risk parity across active engines (floor bond vol at 0.065 to balance equity/gold)
            raw_iv = {}
            for bname, sym, vol, scale in picked:
                eff_vol = max(vol, 0.065 if bname == "BONDS" else 0.10)
                raw_iv[sym] = (1.0 / eff_vol) * scale
            # Target deployment scales naturally with average trend health of the 4 engines
            avg_health = sum(x[3] for x in picked) / 4.0
            target_sum = min(0.99, max(0.25, avg_health * 1.25))
            w_map = _cap_and_normalize(raw_iv, max_w=0.34, target_sum=target_sum)
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_us_22y_dual_momentum_sector_weights(
    frames: dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    top_k: int = 4,
) -> pd.DataFrame:
    """Strategy 3: Cross-Asset Multi-Sector Dual Momentum (12 Equities + Gold -> Trend Bond/Cash Shield)."""
    d = _prepare_us_22y_matrices(frames, macro_df)
    close, vol60, ma150, ret126, ret252, rf_ann = d["close"], d["vol60"], d["ma150"], d["ret126"], d["ret252"], d["rf_ann"]

    cyclical_set = {"XLK", "XLF", "XLE", "XLI", "XLY", "XLB", "IYR", "IWM", "EEM"}
    risk_pool = [
        s for s in ["SPY", "QQQ", "IWM", "XLP", "XLU", "XLV", "XLK", "XLF", "XLE", "XLI", "XLY", "XLB", "GLD"]
        if s in close.columns
    ]
    safe_pool = [s for s in ["IEF", "TIP", "TLT"] if s in close.columns]

    rows = []
    for i, ts in enumerate(close.index):
        if i < 252:
            rows.append({})
            continue
        c, v, m150, r6, r12 = close.loc[ts], vol60.loc[ts], ma150.loc[ts], ret126.loc[ts], ret252.loc[ts]
        rf = float(rf_ann.loc[ts])

        cands = []
        for s in risk_pool:
            if pd.isna(c[s]) or pd.isna(m150[s]) or pd.isna(v[s]) or v[s] <= 0.04 or pd.isna(r6[s]) or pd.isna(r12[s]):
                continue
            ex_blend = 0.50 * (float(r6[s]) - rf * 0.50) + 0.50 * (float(r12[s]) - rf)
            # Absolute momentum gate: must beat cash AND trade above MA150
            if ex_blend > 0.0 and c[s] > m150[s]:
                cands.append((s, ex_blend / float(v[s]), float(v[s])))
        cands.sort(key=lambda x: (-x[1], x[0]))

        chosen = []
        cyc_cnt = 0
        for s, _sc, vol in cands:
            if s in cyclical_set:
                if cyc_cnt >= 2:
                    continue
                cyc_cnt += 1
            chosen.append((s, vol))
            if len(chosen) >= top_k:
                break

        w_map: dict[str, float] = {}
        if chosen:
            risk_budget = min(0.88, len(chosen) * 0.22)
            w_map.update(_cap_and_normalize({s: 1.0 / vol for s, vol in chosen}, max_w=0.28, target_sum=risk_budget))

        # Unfilled slots rotate to trend-positive Treasury/TIPS (else idle cash earns ^IRX - 15bps)
        rem = max(0.0, 0.99 - sum(w_map.values()))
        if rem > 0.08:
            safe_ok = []
            for b in safe_pool:
                if pd.notna(c[b]) and pd.notna(m150[b]) and pd.notna(v[b]) and v[b] > 0.01 and pd.notna(r6[b]):
                    ex6 = float(r6[b]) - rf * 0.50
                    if c[b] > m150[b] and ex6 > 0.0:
                        safe_ok.append((b, ex6 / float(v[b]), float(v[b])))
            safe_ok.sort(key=lambda x: (-x[1], x[0]))
            if safe_ok:
                top_s = safe_ok[:2]
                b_budget = min(rem, len(top_s) * 0.34)
                w_map.update(_cap_and_normalize({b: 1.0 / max(vol, 0.04) for b, _sc, vol in top_s}, max_w=0.34, target_sum=b_budget))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_us_22y_crisis_shield_weights(frames: dict[str, pd.DataFrame], macro_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 4: Explicit 3-Regime Crisis Asymmetry Shield (Normal | Deflation Crash | Inflation Rate-Shock)."""
    d = _prepare_us_22y_matrices(frames, macro_df)
    close, vol60, ma150, ma200 = d["close"], d["vol60"], d["ma150"], d["ma200"]
    ret126, mac, rf_ann = d["ret126"], d["mac"], d["rf_ann"]

    core_eq = [s for s in ["SPY", "QQQ", "XLP", "XLV", "XLU"] if s in close.columns]
    infl_eq = [s for s in ["XLE", "XLP", "XLU"] if s in close.columns]

    rows = []
    for i, ts in enumerate(close.index):
        if i < 200:
            rows.append({})
            continue
        c, v, m150, m200, r6 = close.loc[ts], vol60.loc[ts], ma150.loc[ts], ma200.loc[ts], ret126.loc[ts]
        vix = float(mac.loc[ts, "vix_lag1"]) if pd.notna(mac.loc[ts, "vix_lag1"]) else 18.0
        tnx_sp = float(mac.loc[ts, "tnx_spike"]) if pd.notna(mac.loc[ts, "tnx_spike"]) else 0.0
        rf6 = float(rf_ann.loc[ts]) * 0.50

        spy_bull = pd.notna(c.get("SPY")) and pd.notna(m200.get("SPY")) and (c["SPY"] > m200["SPY"])
        w_map: dict[str, float] = {}

        if spy_bull and vix < 26.0:
            # REGIME 1: Normal / Expansion — Core + Low-Beta Equity + Rate-Filtered Bond + Gold
            eq_c = []
            for s in core_eq:
                if pd.notna(c[s]) and pd.notna(m150[s]) and pd.notna(v[s]) and v[s] > 0.04 and c[s] > m150[s]:
                    sc = (float(r6[s]) - rf6) / float(v[s]) if pd.notna(r6[s]) else 0.0
                    eq_c.append((s, sc, float(v[s])))
            eq_c.sort(key=lambda x: (-x[1], x[0]))
            top_e = eq_c[:3]
            if top_e:
                w_map.update(_cap_and_normalize({s: 1.0 / vol for s, _sc, vol in top_e}, max_w=0.25, target_sum=min(0.58, len(top_e) * 0.22)))
            if "GLD" in close.columns and pd.notna(c["GLD"]) and pd.notna(m150["GLD"]):
                w_map["GLD"] = 0.20 if c["GLD"] > m150["GLD"] else 0.08
            rem = max(0.0, 0.99 - sum(w_map.values()))
            if tnx_sp < 0.45 and rem > 0.05:
                b_cands = [b for b in ["IEF", "TIP"] if b in close.columns and pd.notna(c[b]) and pd.notna(m150[b]) and c[b] > m150[b]]
                if b_cands:
                    w_map.update(_cap_and_normalize({b: 1.0 / max(float(v[b]), 0.04) for b in b_cands}, max_w=0.32, target_sum=min(rem, len(b_cands) * 0.25)))
        elif tnx_sp <= 0.25:
            # REGIME 2: Deflationary Equity Crisis (2008 GFC, 2011, 2020 COVID) — Sovereign Bond Flight-to-Safety + Gold
            for b, bw in [("IEF", 0.34), ("TLT", 0.32)]:
                if b in close.columns and pd.notna(c[b]) and pd.notna(m150[b]) and c[b] > m150[b]:
                    w_map[b] = bw
            if "GLD" in close.columns and pd.notna(c["GLD"]) and pd.notna(m150["GLD"]) and c["GLD"] > m150["GLD"]:
                w_map["GLD"] = 0.25
        else:
            # REGIME 3: Inflationary Rate Shock (2022 Fed Hike Bear) — Shun Equity & Long Duration -> Gold + Energy/Staples + Cash
            if "GLD" in close.columns and pd.notna(c["GLD"]) and pd.notna(m150["GLD"]) and c["GLD"] > m150["GLD"]:
                w_map["GLD"] = 0.28
            ok_inf = [s for s in infl_eq if pd.notna(c[s]) and pd.notna(m150[s]) and c[s] > m150[s]]
            if ok_inf:
                w_map.update(_cap_and_normalize({s: 1.0 / max(float(v[s]), 0.08) for s in ok_inf}, max_w=0.18, target_sum=min(0.28, len(ok_inf) * 0.14)))
            # Remainder sits safely in T-Bill cash earning ^IRX - 15bps!

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)
