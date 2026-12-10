"""Research Batch 12: Cross-Asset Pure-ETF Risk Parity, Vol-Targeting & Causal Cash Carry.

Zero single-stock survivorship bias (US 32 pure ETFs, CN 18 stamp-duty-exempt pure ETFs).
All weight builders are strictly causal (verified by truncation invariance: prefix(full) == IS-only).

US Strategies (US_PAPER = $5,000, 1-share integer lots, 10 bps/side, max single weight <= 35%):
1. us_etf_cluster_erc_voltarget_v12:
   4-Asset-Cluster Covariance Equal-Risk-Contribution (ERC) + SMA Trend + Moreira-Muir Vol Target (9%) + VIX Term Guard
2. us_etf_defensive_bab_carry_v12:
   6-Core Low-Beta/Dividend/Defensive BAB (SCHD/USMV/XLP/XLU) + Rate-Filtered IEF + GLD Risk Parity + Vol Target (8.5%)
3. us_etf_multi_horizon_tsmom_rp_v12:
   Moskowitz-Ooi-Pedersen Continuous Multi-Horizon (1/3/6/12m) Excess-of-Cash TSMOM Bucketed Risk Parity + Vol Target (9%)
4. us_etf_canary_defensive_rotation_v12:
   HYG/VIX-Term/SPY Macro Canary Regime Switcher + Bucketed Risk Parity + Cash Carry Fallback

CN Strategies (CN_PAPER = ¥50,000, 100-share lots, T+1, ¥5 min commission + 5 bps slip, max single weight <= 35%):
5. cn_etf_bond_gold_div_erc_v12:
   Lot-Aware CN Sovereign Bond (511010/511260) + Gold (518880) + Dividend (510880) Core + Lagged ERP/Margin Satellite + Vol Target
6. cn_etf_macro_rate_tsmom_v12:
   CN 18-ETF Multi-Horizon Continuous TSMOM + CN-10Y Yield Spike Guard + Lot-Aware Bond/Gold/Equity Bucket Parity
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.models import StrategySpec

# ---------------------------------------------------------------------------
# Strategy Specifications (Explicit Counterparty Thesis & Invalidation Regime)
# ---------------------------------------------------------------------------

SPEC_US_CLUSTER_ERC_V12 = StrategySpec(
    strategy_id="us_etf_cluster_erc_voltarget_v12",
    name="US 4-Cluster Covariance ERC + Trend Filter + 9% Vol-Target + Cash Carry",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "将纯32美股ETF拆分为4个低相关大类簇（低波红利质量权益、防御/成长核心行业、主权美债、黄金），"
        "簇内优选趋势领跑代表消除重复计票，簇间用60日收缩协方差求解真实等风险贡献（ERC），"
        "再叠加Moreira-Muir组合9%波动率目标与VIX期限倒挂降仓，闲置美元停泊保守短息(^IRX-15bps)。"
        "对手盘为受静态60/40权重约束、在高波危机期被迫同步扛损或去杠杆的传统配置资金。"
    ),
    invalidation_regime=(
        "股债金多资产相关性长期转正且同步陷入低波温和阴跌，使趋势滤网与波动率目标同时失效。"
    ),
    trial_count=6,
    params={"target_vol": 0.09, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_PORT_ERC_V12",
)

SPEC_US_DEFENSIVE_BAB_V12 = StrategySpec(
    strategy_id="us_etf_defensive_bab_carry_v12",
    name="US 6-ETF Low-Beta/Dividend BAB + TNX Rate-Filtered Bond + Gold Risk Parity",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "依托Frazzini-Pedersen低波异象（Betting Against Beta），精选6只全15年历史、单价友好、"
        "低碎股损耗的核心ETF（SCHD/USMV/XLP/XLU + IEF + GLD），用超额无风险短息的120日趋势"
        "与^TNX利率急升门控剔除熊市久期风险，按大类上限分层逆波动率配权并做8.5%波动率目标。"
        "对手盘为受杠杆限制与基准跟踪误差约束、被迫追逐高Beta资产而低配低波防御资产的公募与散户。"
    ),
    invalidation_regime=(
        "持续高通胀+激进加息导致红利/公用事业/必选消费等类债股票与美债同步杀估值，同时黄金滞涨。"
    ),
    trial_count=6,
    params={"target_vol": 0.085, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_PORT_BAB_V12",
)

SPEC_US_TSMOM_RP_V12 = StrategySpec(
    strategy_id="us_etf_multi_horizon_tsmom_rp_v12",
    name="US Cross-Asset Continuous Multi-Horizon (1/3/6/12m) TSMOM Bucket Risk Parity",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "基于Moskowitz-Ooi-Pedersen(2012)多周期时间序列动量，在纯ETF跨资产（权益/债信/贵金属能源）上"
        "以1/3/6/12个月超额现金风险调整趋势构建[0,1]连续仓位信号替代脆性二元开关，"
        "按三大资产桶分限逆波动率配权与9%波动率目标，趋势转弱时平滑回流短息现金。"
        "对手盘为投委会决策滞后、再平衡缓慢及恐慌羊群追杀的机构与散户资金流。"
    ),
    invalidation_regime=(
        "跨资产频繁出现宏观事件驱动的V型急跌暴涨，导致多周期趋势信号反复滞后打脸。"
    ),
    trial_count=6,
    params={"target_vol": 0.09, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_PORT_TSMOM_V12",
)

SPEC_US_CANARY_V12 = StrategySpec(
    strategy_id="us_etf_canary_defensive_rotation_v12",
    name="US Macro Canary (HYG + VIX Term + SPY) Regime Defensive Rotation + Cash Carry",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "以信用利差代理(HYG趋势)、波动率期限结构(VIX/VIX3M)与大盘趋势(SPY>SMA150)组成三元金丝雀宏观健康灯："
        "三灯全亮配置攻守均衡风险平价，一灯熄灭切入低波防御+债金，两灯以上熄灭全面撤出权益仅留趋势向好的美债/黄金与短息现金。"
        "对手盘为流动性拐点初期滞后于信用与期权市场反应的被动权益资金。"
    ),
    invalidation_regime=(
        "信用债与VIX高频发出短暂假警报引发反复切换，错失牛市急跌后的迅速V型修复。"
    ),
    trial_count=6,
    params={"target_vol": 0.095, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_PORT_CANARY_V12",
)

SPEC_CN_CORE_ERC_V12 = StrategySpec(
    strategy_id="cn_etf_bond_gold_div_erc_v12",
    name="CN Lot-Aware Bond/Gold/Dividend Core Risk Parity + Lagged ERP/Margin Satellite",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "针对A股¥50,000本金与100股整手硬约束（511010/511260单手约¥12,000-13,000），"
        "确保趋势向好的国债ETF获得30%-35%整手可达锚定权重，联合黄金(518880)与高股息红利(510880)构成三足低相关防御核；"
        "仅在严格滞后中国股债性价比ERP>=50%分位且T-1两融扩张时激活最多25%趋势权益卫星，叠加7%波动率目标与保守短息管理。"
        "对手盘为高仓位下限约束的公募权益与追涨杀跌高波主题的散户资金。"
    ),
    invalidation_regime=(
        "国内极端流动性紧缩导致国债、黄金、红利同时出现持续性大回撤（股债金三杀）。"
    ),
    trial_count=6,
    params={"target_vol": 0.07, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_ERC_V12",
)

SPEC_CN_RATE_TSMOM_V12 = StrategySpec(
    strategy_id="cn_etf_macro_rate_tsmom_v12",
    name="CN 18-ETF Multi-Horizon Continuous TSMOM + CN-10Y Yield Spike Guard",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在A股纯18只免印花税ETF上运行1/3/6个月超额短息连续趋势信号，分国债(整手友好30-35%上限)、"
        "黄金(上限35%)、权益(最多2只低单价领涨ETF、总上限40%)三桶配权，"
        "并加入中债10Y收益率60日急升(>35 bps)债券保护阀，在债熊与股熊期果断切换黄金或保守短息逆回购。"
        "对手盘为受仓位下限和考核排名约束、被迫在单边熊市硬扛回撤的相对收益机构。"
    ),
    invalidation_regime=(
        "A股权益与黄金长期无趋势窄幅电风扇轮动，叠加债券收益率反复拉锯。"
    ),
    trial_count=8,
    params={"target_vol": 0.075, "rebal_days": 20, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_TSMOM_V12",
)

SPEC_US_ASYM_ERC_V12B = StrategySpec(
    strategy_id="us_etf_asym_equity_core_rate_erc_v12b",
    name="US Asymmetric Core Equity (SPY/USMV/SCHD) + Rate-Adaptive Bond/Cash + Gold ERC",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "利用股票与主权债券的非对称趋势机制：美股急跌常迅速V型修复，故保留低波红利与宽基核心(SPY/USMV/SCHD)常驻风险预算"
        "（仅在VIX/VIX3M>=1.10极端危机倒挂时温和降权至0.75x，避免频繁踏空）；"
        "而主权长债(IEF/TLT)受央行平滑加息/降息周期驱动呈强趋势性，仅在close>SMA200时配置久期，跌破时自动切回无风险短息(^IRX-15bps)，"
        "联合黄金(GLD)用60日收缩协方差ERC月度低换手配权。对手盘为受静态60/40久期束缚、在加息期被迫承受股债双杀的传统配置资金。"
    ),
    invalidation_regime=(
        "美国出现类似1970年代长期滞胀导致美股多年持续阴跌且无V型修复，同时长债与黄金无法抵消权益回撤。"
    ),
    trial_count=8,
    params={"rebal_days": 20, "drift_threshold": 0.10, "max_single_w": 0.35},
    correlation_cluster="US_PORT_ASYM_ERC_V12B",
)

SPEC_US_6040_ADAPTIVE_V12B = StrategySpec(
    strategy_id="us_etf_lowvol_6040_adaptive_defense_v12b",
    name="US Low-Vol/Div 60% Core (USMV/SCHD/VIG) + 40% Trend-Filtered Bond/Gold/Cash Quarterly",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "极简低换手季度再平衡组合：60%常驻三只15年完整历史的BAB低波红利核心ETF(USMV/SCHD/VIG各20%)赚取股权与低波风险溢价；"
        "40%防御层在趋势向好(close>SMA150)的IEF/TLT/GLD间按60日逆波动率分配（单标的<=25%），趋势走坏的防御槽位直接停泊无风险短息(^IRX-15bps)。"
        "对手盘为追高高Beta资产且在加息债熊周期被迫持有长久期静态债券指数的传统60/40基金。"
    ),
    invalidation_regime=(
        "美股低波红利板块长期大幅跑输无风险利率，且长债/黄金频繁围绕SMA150震荡磨损。"
    ),
    trial_count=8,
    params={"rebal_days": 60, "drift_threshold": 0.10, "max_single_w": 0.35},
    correlation_cluster="US_PORT_6040_ADAPT_V12B",
)

ALL_BATCH12_SPECS = [
    SPEC_US_CLUSTER_ERC_V12,
    SPEC_US_DEFENSIVE_BAB_V12,
    SPEC_US_TSMOM_RP_V12,
    SPEC_US_CANARY_V12,
    SPEC_CN_CORE_ERC_V12,
    SPEC_CN_RATE_TSMOM_V12,
    SPEC_US_ASYM_ERC_V12B,
    SPEC_US_6040_ADAPTIVE_V12B,
]


# ---------------------------------------------------------------------------
# Causal Rate Builders & Portfolio Math Helpers
# ---------------------------------------------------------------------------

def _us_date_key(ts_index: pd.Index) -> pd.Series:
    return pd.to_datetime(ts_index, utc=True).tz_convert("America/New_York").tz_localize(None).normalize()


def _cn_date_key(ts_index: pd.Index) -> pd.Series:
    return pd.to_datetime(ts_index, utc=True).tz_convert("Asia/Shanghai").tz_localize(None).normalize()


def build_us_causal_rate_series(
    timeline: pd.Index,
    us_macro_df: pd.DataFrame,
    cash_spread_bps: float = 15.0,
) -> tuple[pd.Series, pd.Series]:
    """Return (cash_rate_series, rf_rate_series) in annualized decimal form aligned to US timestamps.

    Strictly causal: ffill only forward; engine additionally applies T-1 lag on accrual.
    """
    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    irx_pct = pd.to_numeric(macro["irx"], errors="coerce").ffill().fillna(0.0)
    dates = pd.Series(_us_date_key(timeline), index=timeline)
    irx_aligned = dates.map(irx_pct).ffill().fillna(0.0)
    rf_dec = (irx_aligned / 100.0).clip(lower=0.0, upper=0.25)
    cash_dec = ((irx_aligned - (cash_spread_bps / 100.0)) / 100.0).clip(lower=0.0, upper=0.25)
    return cash_dec, rf_dec


def build_cn_causal_rate_series(
    timeline: pd.Index,
    cn_bond_yield_df: pd.DataFrame,
    cash_spread_bps: float = 50.0,
    rf_spread_bps: float = 30.0,
) -> tuple[pd.Series, pd.Series]:
    """Return conservative CN (cash_rate_series, rf_rate_series) from lagged CN 2Y Treasury yield.

    Uses explicit shift(1) on yield table + engine T-1 lag; cash_rate <= rf_rate strictly prevents
    idle cash from generating any positive excess-over-rf t-stat.
    """
    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    by["cn_2y_lag1"] = pd.to_numeric(by["cn_2y"], errors="coerce").ffill().shift(1).fillna(0.0)
    by_s = by.set_index("date")["cn_2y_lag1"]
    dates = pd.Series(_cn_date_key(timeline), index=timeline)
    y_aligned = dates.map(by_s).ffill().fillna(0.0)
    rf_dec = ((y_aligned - (rf_spread_bps / 100.0)) / 100.0).clip(lower=0.0, upper=0.15)
    cash_dec = ((y_aligned - (cash_spread_bps / 100.0)) / 100.0).clip(lower=0.0, upper=0.15)
    return cash_dec, rf_dec


def _close_matrix(frames: dict[str, pd.DataFrame], symbols: list[str] | None = None) -> pd.DataFrame:
    keys = symbols if symbols is not None else sorted(frames.keys())
    series_map = {
        sym: frames[sym].sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym in keys
        if sym in frames and frames[sym] is not None and not frames[sym].empty
    }
    return pd.DataFrame(series_map).sort_index()


def _cap_and_normalize(raw_w: dict[str, float], max_w: float = 0.35, target_sum: float = 1.0) -> dict[str, float]:
    pos = {k: float(v) for k, v in raw_w.items() if float(v) > 0.0 and np.isfinite(v)}
    if not pos or target_sum <= 0.0:
        return {}
    out = dict(pos)
    for _ in range(10):
        s = sum(out.values())
        if s <= 0.0:
            return {}
        scale = min(target_sum, len(out) * max_w) / s
        out = {k: v * scale for k, v in out.items()}
        over = [k for k, v in out.items() if v > max_w + 1e-9]
        if not over:
            break
        fixed = {k: max_w for k in over}
        rem_target = max(0.0, target_sum - sum(fixed.values()))
        under = {k: v for k, v in out.items() if k not in fixed}
        if not under or rem_target <= 0.0:
            out = fixed
            break
        u_sum = sum(under.values())
        out = {**fixed, **{k: v * (rem_target / u_sum) for k, v in under.items()}}
    return {k: round(v, 6) for k, v in out.items() if v > 1e-4}


def _solve_erc_weights(ret_window: pd.DataFrame, cols: list[str], max_w: float = 0.35, target_sum: float = 1.0) -> dict[str, float]:
    """Deterministic shrinkage-covariance Equal Risk Contribution (ERC) via multiplicative updates."""
    if not cols:
        return {}
    if len(cols) == 1:
        return {cols[0]: round(min(max_w, target_sum), 6)}
    sub = ret_window[cols].dropna(how="all").fillna(0.0)
    if len(sub) < 20:
        inv_v = {c: 1.0 for c in cols}
        return _cap_and_normalize(inv_v, max_w=max_w, target_sum=target_sum)

    cov = sub.cov().to_numpy(dtype=float) * 252.0
    # Diagonal shrinkage (20% toward diagonal variance matrix) for numerical stability
    diag = np.diag(np.maximum(np.diag(cov), 1e-4))
    cov_s = 0.80 * cov + 0.20 * diag

    vols = np.sqrt(np.maximum(np.diag(cov_s), 1e-4))
    w = (1.0 / vols)
    w = w / np.sum(w)
    for _ in range(40):
        port_var = float(w @ cov_s @ w)
        if port_var <= 1e-10:
            break
        mrc = cov_s @ w
        rc = w * mrc
        target_rc = port_var / len(cols)
        ratio = np.clip(target_rc / np.maximum(rc, 1e-10), 0.5, 2.0)
        w = w * np.sqrt(ratio)
        w = w / np.sum(w)
    raw_map = {cols[i]: float(w[i]) for i in range(len(cols))}
    return _cap_and_normalize(raw_map, max_w=max_w, target_sum=target_sum)


def _apply_portfolio_vol_target(
    w_map: dict[str, float],
    ret_window_20: pd.DataFrame,
    target_vol: float,
    extra_mult: float = 1.0,
) -> dict[str, float]:
    """Scale portfolio weights down (never lever up > 1.0) if 20d realized portfolio vol exceeds target_vol."""
    if not w_map:
        return {}
    cols = [c for c in w_map.keys() if c in ret_window_20.columns]
    if not cols:
        return {}
    sub = ret_window_20[cols].dropna(how="all").fillna(0.0)
    scale = extra_mult
    if len(sub) >= 12:
        w_vec = np.array([w_map[c] for c in cols], dtype=float)
        cov = sub.cov().to_numpy(dtype=float) * 252.0
        # Slight diagonal floor for numerical stability
        port_var = float(w_vec @ cov @ w_vec)
        port_vol = float(np.sqrt(max(port_var, 1e-8)))
        if port_vol > target_vol:
            scale = min(scale, (target_vol / port_vol) * extra_mult)
    scale = float(np.clip(scale, 0.0, 1.0))
    return {k: round(v * scale, 6) for k, v in w_map.items() if v * scale > 1e-4}


def verify_causal_weights(weights_full: pd.DataFrame, weights_prefix: pd.DataFrame) -> None:
    """Strictly verify zero lookahead bias: prefix of full weights must match IS-only weights."""
    common_idx = weights_prefix.index
    left = weights_full.reindex(index=common_idx, columns=weights_prefix.columns).fillna(0.0)
    right = weights_prefix.fillna(0.0)
    if not np.allclose(left.values, right.values, atol=1e-6):
        max_diff = float(np.max(np.abs(left.values - right.values)))
        raise ValueError(f"LOOKAHEAD_BIAS_DETECTED: 组合目标权重截断未来数据后发生偏移 (max_diff={max_diff:.6e})!")


# ---------------------------------------------------------------------------
# Strategy 1: US 4-Cluster Covariance ERC + Trend + 9% Vol-Target
# ---------------------------------------------------------------------------

def build_us_cluster_erc_weights(
    us_32_frames: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
    target_vol: float = 0.09,
) -> pd.DataFrame:
    c_quality = ["USMV", "SPLV", "SCHD", "VIG", "QUAL"]
    c_sector = ["XLP", "XLU", "XLV", "SPY", "QQQ"]
    c_bond = ["IEF", "TLT"]
    c_gold = ["GLD"]
    all_syms = sorted(set(c_quality + c_sector + c_bond + c_gold))
    close = _close_matrix(us_32_frames, all_syms)
    r1 = close.pct_change(1, fill_method=None)
    roc60 = close.pct_change(60, fill_method=None)
    roc120 = close.pct_change(120, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    sma150 = close.rolling(150, min_periods=100).mean()
    sma120 = close.rolling(120, min_periods=80).mean()
    score = (0.5 * roc60 + 0.5 * roc120) / vol60.replace(0.0, np.nan)

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    vix_ratio = (
        pd.to_numeric(macro["vix"], errors="coerce").ffill()
        / pd.to_numeric(macro["vix3m"], errors="coerce").ffill().replace(0.0, np.nan)
    )
    irx_pct = pd.to_numeric(macro["irx"], errors="coerce").ffill().fillna(0.0)
    dates = pd.Series(_us_date_key(close.index), index=close.index)
    vix_r_ts = dates.map(vix_ratio).ffill().fillna(0.90)
    cash_60d = (dates.map(irx_pct).ffill().fillna(0.0).clip(lower=0.0) / 100.0) * (60.0 / 252.0)

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        s150_row = sma150.loc[ts]
        s120_row = sma120.loc[ts]
        sc_row = score.loc[ts]
        r60_row = roc60.loc[ts]
        c60_rf = float(cash_60d.loc[ts])

        selected: list[str] = []
        # Cluster 1: top 2 trending low-vol/dividend/quality ETFs
        q_ok = [
            s for s in c_quality
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(s150_row[s]) and pd.notna(sc_row[s])
            and c_row[s] > s150_row[s]
        ]
        q_ok.sort(key=lambda s: float(sc_row[s]), reverse=True)
        selected.extend(q_ok[:2])

        # Cluster 2: top 1 trending core/defensive sector ETF
        sec_ok = [
            s for s in c_sector
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(s150_row[s]) and pd.notna(sc_row[s])
            and c_row[s] > s150_row[s] and float(r60_row[s]) > c60_rf
        ]
        sec_ok.sort(key=lambda s: float(sc_row[s]), reverse=True)
        selected.extend(sec_ok[:1])

        # Cluster 3: top 1 trending Treasury ETF beating cash carry
        b_ok = [
            s for s in c_bond
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(s120_row[s]) and pd.notna(r60_row[s])
            and c_row[s] > s120_row[s] and float(r60_row[s]) > c60_rf
        ]
        b_ok.sort(key=lambda s: float(sc_row[s]) if pd.notna(sc_row[s]) else -99.0, reverse=True)
        selected.extend(b_ok[:1])

        # Cluster 4: Gold trend
        for s in c_gold:
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(s150_row[s]) and c_row[s] > s150_row[s]:
                selected.append(s)

        if not selected:
            rows.append({})
            continue

        # Target total allocation scales gracefully with active breadth (avoids 1-asset concentration)
        target_sum = min(1.0, len(selected) * 0.30)
        ret_win_60 = r1.iloc[max(0, i - 60): i + 1]
        ret_win_20 = r1.iloc[max(0, i - 20): i + 1]
        erc_w = _solve_erc_weights(ret_win_60, selected, max_w=0.35, target_sum=target_sum)

        vr = float(vix_r_ts.loc[ts])
        extra_mult = 0.70 if vr >= 1.05 else 1.0
        final_w = _apply_portfolio_vol_target(erc_w, ret_win_20, target_vol=target_vol, extra_mult=extra_mult)
        rows.append(final_w)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


# ---------------------------------------------------------------------------
# Strategy 2: US 6-Core Low-Beta/Dividend BAB + TNX Rate-Filtered Bond + Gold
# ---------------------------------------------------------------------------

def build_us_defensive_bab_weights(
    us_32_frames: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
    target_vol: float = 0.085,
) -> pd.DataFrame:
    eq_def = ["SCHD", "USMV", "XLP", "XLU"]
    bond_syms = ["IEF"]
    gold_syms = ["GLD"]
    all_syms = eq_def + bond_syms + gold_syms
    close = _close_matrix(us_32_frames, all_syms)
    r1 = close.pct_change(1, fill_method=None)
    roc120 = close.pct_change(120, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    sma150 = close.rolling(150, min_periods=100).mean()
    sma100 = close.rolling(100, min_periods=75).mean()

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    irx_pct = pd.to_numeric(macro["irx"], errors="coerce").ffill().fillna(0.0)
    tnx_pct = pd.to_numeric(macro["tnx"], errors="coerce").ffill()
    tnx_ma60 = tnx_pct.rolling(60, min_periods=40).mean()
    rate_spike = (tnx_pct - tnx_ma60) > 0.50

    dates = pd.Series(_us_date_key(close.index), index=close.index)
    cash_120d = (dates.map(irx_pct).ffill().fillna(0.0).clip(lower=0.0) / 100.0) * (120.0 / 252.0)
    rate_spike_ts = dates.map(rate_spike).ffill().fillna(False)

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        v_row = vol60.loc[ts]
        s150_row = sma150.loc[ts]
        s100_row = sma100.loc[ts]
        r120_row = roc120.loc[ts]
        c120_rf = float(cash_120d.loc[ts])
        spiking = bool(rate_spike_ts.loc[ts])

        w_map: dict[str, float] = {}
        # Bucket 1: Defensive Low-Beta Equities (capped at 55% total, <= 25% each)
        eq_ok = [
            s for s in eq_def
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(s150_row[s]) and pd.notna(v_row[s])
            and v_row[s] > 0 and c_row[s] > s150_row[s] and pd.notna(r120_row[s]) and float(r120_row[s]) > c120_rf
        ]
        if eq_ok:
            eq_budget = min(0.55, len(eq_ok) * 0.20)
            w_map.update(_cap_and_normalize({s: 1.0 / float(v_row[s]) for s in eq_ok}, max_w=0.25, target_sum=eq_budget))

        # Bucket 2: Treasury IEF (capped 35%, guarded by TNX spike & SMA100)
        if (
            "IEF" in close.columns
            and pd.notna(c_row["IEF"])
            and pd.notna(s100_row["IEF"])
            and pd.notna(r120_row["IEF"])
            and c_row["IEF"] > s100_row["IEF"]
            and float(r120_row["IEF"]) > c120_rf
            and not spiking
        ):
            w_map["IEF"] = 0.30

        # Bucket 3: Gold GLD (capped 25%)
        if (
            "GLD" in close.columns
            and pd.notna(c_row["GLD"])
            and pd.notna(s150_row["GLD"])
            and pd.notna(r120_row["GLD"])
            and c_row["GLD"] > s150_row["GLD"]
            and float(r120_row["GLD"]) > c120_rf
        ):
            w_map["GLD"] = 0.25

        # Normalize only if sum > 1.0; keep natural cash buffer otherwise
        tot = sum(w_map.values())
        if tot > 1.0:
            w_map = _cap_and_normalize(w_map, max_w=0.35, target_sum=1.0)

        ret_win_20 = r1.iloc[max(0, i - 20): i + 1]
        final_w = _apply_portfolio_vol_target(w_map, ret_win_20, target_vol=target_vol)
        rows.append(final_w)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)

# ---------------------------------------------------------------------------
# Strategy 3: US Cross-Asset Continuous Multi-Horizon (1/3/6/12m) TSMOM RP
# ---------------------------------------------------------------------------

def build_us_tsmom_rp_weights(
    us_32_frames: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
    target_vol: float = 0.09,
) -> pd.DataFrame:
    b_eq = ["SPY", "QQQ", "USMV", "SCHD", "EFA", "EEM"]
    b_fi = ["IEF", "TLT", "HYG"]
    b_cmd = ["GLD", "SLV", "XLE"]
    all_syms = b_eq + b_fi + b_cmd
    close = _close_matrix(us_32_frames, all_syms)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    irx_pct = pd.to_numeric(macro["irx"], errors="coerce").ffill().fillna(0.0)
    dates = pd.Series(_us_date_key(close.index), index=close.index)
    rf_ann = (dates.map(irx_pct).ffill().fillna(0.0).clip(lower=0.0) / 100.0)

    # Multi-horizon excess-of-cash risk-adjusted signals mapped smoothly into [0, 1]
    horizons = [21, 63, 126, 252]
    sig_sum = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for h in horizons:
        roc_h = close.pct_change(h, fill_method=None)
        rf_h = rf_ann * (h / 252.0)
        ex_h = roc_h.sub(rf_h, axis=0)
        vol_h = vol60 * np.sqrt(h / 252.0)
        z_h = (ex_h / vol_h.replace(0.0, np.nan)).clip(-2.0, 2.0)
        # Long-only continuous ramp: 0 when z<=0, linearly up to 1 at z>=1.0
        s_h = (z_h.clip(lower=0.0) / 1.0).clip(0.0, 1.0).fillna(0.0)
        sig_sum = sig_sum + (0.25 * s_h)

    rows = []
    for i, ts in enumerate(close.index):
        if i < 252:
            rows.append({})
            continue
        s_row = sig_sum.loc[ts]
        v_row = vol60.loc[ts]

        w_map: dict[str, float] = {}
        buckets = [
            (b_eq, 0.55, 0.25, 3),
            (b_fi, 0.40, 0.30, 2),
            (b_cmd, 0.30, 0.25, 2),
        ]
        for syms, bucket_cap, single_cap, top_n in buckets:
            cands = [
                (sym, float(s_row[sym]), float(v_row[sym]))
                for sym in syms
                if sym in close.columns and pd.notna(v_row[sym]) and v_row[sym] > 0.02 and float(s_row[sym]) >= 0.25
            ]
            cands.sort(key=lambda x: x[1], reverse=True)
            chosen = cands[:top_n]
            if not chosen:
                continue
            avg_strength = float(np.mean([x[1] for x in chosen]))
            b_target = bucket_cap * avg_strength
            raw_inv = {sym: strength / vol for sym, strength, vol in chosen}
            b_w = _cap_and_normalize(raw_inv, max_w=single_cap, target_sum=b_target)
            w_map.update(b_w)

        if sum(w_map.values()) > 1.0:
            w_map = _cap_and_normalize(w_map, max_w=0.35, target_sum=1.0)

        ret_win_20 = r1.iloc[max(0, i - 20): i + 1]
        final_w = _apply_portfolio_vol_target(w_map, ret_win_20, target_vol=target_vol)
        rows.append(final_w)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)

# ---------------------------------------------------------------------------
# Strategy 4: US Macro Canary (HYG + VIX Term + SPY) Defensive Rotation
# ---------------------------------------------------------------------------

def build_us_canary_weights(
    us_32_frames: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
    target_vol: float = 0.095,
) -> pd.DataFrame:
    risk_on_eq = ["SCHD", "VIG", "USMV", "QUAL", "QQQ", "SPY", "XLV", "XLP", "XLK"]
    def_eq = ["USMV", "SPLV", "SCHD", "XLP", "XLV"]
    safe_havens = ["IEF", "TLT", "GLD"]
    canary_syms = ["HYG", "SPY"]
    all_syms = sorted(set(risk_on_eq + def_eq + safe_havens + canary_syms))
    close = _close_matrix(us_32_frames, all_syms)
    r1 = close.pct_change(1, fill_method=None)
    roc120 = close.pct_change(120, fill_method=None)
    roc60 = close.pct_change(60, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    sma150 = close.rolling(150, min_periods=100).mean()
    sma120 = close.rolling(120, min_periods=80).mean()
    score = (0.5 * roc60 + 0.5 * roc120) / vol60.replace(0.0, np.nan)

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    vix_ratio = (
        pd.to_numeric(macro["vix"], errors="coerce").ffill()
        / pd.to_numeric(macro["vix3m"], errors="coerce").ffill().replace(0.0, np.nan)
    )
    irx_pct = pd.to_numeric(macro["irx"], errors="coerce").ffill().fillna(0.0)
    dates = pd.Series(_us_date_key(close.index), index=close.index)
    vix_r_ts = dates.map(vix_ratio).ffill().fillna(0.90)
    cash_120d = (dates.map(irx_pct).ffill().fillna(0.0).clip(lower=0.0) / 100.0) * (120.0 / 252.0)

    rows = []
    for i, ts in enumerate(close.index):
        if i < 150:
            rows.append({})
            continue
        c_row = close.loc[ts]
        v_row = vol60.loc[ts]
        s150_row = sma150.loc[ts]
        s120_row = sma120.loc[ts]
        r120_row = roc120.loc[ts]
        sc_row = score.loc[ts]
        c120_rf = float(cash_120d.loc[ts])

        # 3-Signal Macro Canary Health Score (0..3)
        hyg_ok = (
            "HYG" in close.columns and pd.notna(c_row["HYG"]) and pd.notna(s120_row["HYG"])
            and pd.notna(r120_row["HYG"]) and c_row["HYG"] > s120_row["HYG"] and float(r120_row["HYG"]) > c120_rf
        )
        vix_ok = float(vix_r_ts.loc[ts]) < 1.02
        spy_ok = (
            "SPY" in close.columns and pd.notna(c_row["SPY"]) and pd.notna(s150_row["SPY"])
            and c_row["SPY"] > s150_row["SPY"]
        )
        health = int(hyg_ok) + int(vix_ok) + int(spy_ok)

        w_map: dict[str, float] = {}
        if health == 3:
            eq_pool, eq_budget, safe_budget = risk_on_eq, 0.60, 0.40
        elif health == 2:
            eq_pool, eq_budget, safe_budget = def_eq, 0.35, 0.55
        else:
            eq_pool, eq_budget, safe_budget = [], 0.0, 0.70

        if eq_budget > 0.0:
            eq_ok = [
                s for s in eq_pool
                if s in close.columns and pd.notna(sc_row[s]) and pd.notna(v_row[s]) and v_row[s] > 0
                and pd.notna(s150_row[s]) and c_row[s] > s150_row[s]
            ]
            eq_ok.sort(key=lambda s: float(sc_row[s]), reverse=True)
            chosen_eq = eq_ok[:3]
            if chosen_eq:
                w_map.update(
                    _cap_and_normalize({s: 1.0 / float(v_row[s]) for s in chosen_eq}, max_w=0.25, target_sum=eq_budget)
                )

        # Trending Safe Havens (IEF / TLT / GLD)
        sh_ok = [
            s for s in safe_havens
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(s120_row[s]) and pd.notna(v_row[s])
            and v_row[s] > 0 and c_row[s] > s120_row[s] and pd.notna(r120_row[s]) and float(r120_row[s]) > c120_rf
        ]
        if sh_ok and safe_budget > 0.0:
            rem_cap = min(safe_budget, 1.0 - sum(w_map.values()), len(sh_ok) * 0.35)
            w_map.update(_cap_and_normalize({s: 1.0 / float(v_row[s]) for s in sh_ok}, max_w=0.35, target_sum=rem_cap))

        ret_win_20 = r1.iloc[max(0, i - 20): i + 1]
        final_w = _apply_portfolio_vol_target(w_map, ret_win_20, target_vol=target_vol)
        rows.append(final_w)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)

# ---------------------------------------------------------------------------
# Strategy 5: CN Lot-Aware Bond/Gold/Dividend Core + Lagged ERP/Margin Satellite
# ---------------------------------------------------------------------------

def build_cn_core_erc_weights(
    cn_18_frames: dict[str, pd.DataFrame],
    cn_bond_yield_df: pd.DataFrame,
    cn_margin_df: pd.DataFrame,
    csi300_pe_df: pd.DataFrame,
    target_vol: float = 0.07,
) -> pd.DataFrame:
    close = _close_matrix(cn_18_frames)
    r1 = close.pct_change(1, fill_method=None)
    roc60 = close.pct_change(60, fill_method=None)
    roc120 = close.pct_change(120, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    ma60 = close.rolling(60, min_periods=45).mean()
    ma120 = close.rolling(120, min_periods=80).mean()
    score = roc60 / vol60.replace(0.0, np.nan)

    # Strictly lagged CN ERP & Margin
    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    by["cn_10y_lag1"] = pd.to_numeric(by["cn_10y"], errors="coerce").ffill().shift(1)
    by["cn_10y_chg60"] = by["cn_10y_lag1"] - by["cn_10y_lag1"].shift(60)

    pe = csi300_pe_df.copy()
    pe["date"] = pd.to_datetime(pe["date"]).dt.normalize()
    pe["avail_date"] = pe["date"] + pd.Timedelta(days=2)
    pe = pe.sort_values("avail_date").drop_duplicates("avail_date", keep="last")

    macro = pd.merge_asof(
        by[["date", "cn_10y_lag1", "cn_10y_chg60"]].sort_values("date"),
        pe[["avail_date", "csi300_pe_ttm"]].sort_values("avail_date"),
        left_on="date",
        right_on="avail_date",
        direction="backward",
    ).drop(columns=["avail_date"])
    macro["cn_erp"] = (100.0 / macro["csi300_pe_ttm"].replace(0.0, np.nan)) - macro["cn_10y_lag1"]
    macro["cn_erp_pct"] = macro["cn_erp"].rolling(1250, min_periods=200).apply(
        lambda x: float(np.mean(x <= x[-1])), raw=True
    )

    mg = cn_margin_df.copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    mg["margin_bal_lag1"] = pd.to_numeric(mg["margin_balance"], errors="coerce").ffill().shift(1)
    mg["margin_ma60_lag1"] = mg["margin_bal_lag1"].rolling(60, min_periods=40).mean()
    mg["margin_bull_lag1"] = (mg["margin_bal_lag1"] > mg["margin_ma60_lag1"]).astype(float)

    macro = pd.merge(
        macro[["date", "cn_erp_pct", "cn_10y_chg60"]],
        mg[["date", "margin_bull_lag1"]],
        on="date",
        how="inner",
    ).set_index("date")
    ts_dates = pd.Series(_cn_date_key(close.index), index=close.index)
    erp_ts = ts_dates.map(macro["cn_erp_pct"]).ffill()
    mg_ts = ts_dates.map(macro["margin_bull_lag1"]).ffill().fillna(0.0)
    y_chg_ts = ts_dates.map(macro["cn_10y_chg60"]).ffill().fillna(0.0)

    bond_syms = ["511010.SH", "511260.SH"]
    gold_sym = "518880.SH"
    div_sym = "510880.SH"
    core_set = set(bond_syms) | {gold_sym, div_sym}
    eq_sat = [c for c in close.columns if c not in core_set]

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        v_row = vol60.loc[ts]
        m60_row = ma60.loc[ts]
        m120_row = ma120.loc[ts]
        r60_row = roc60.loc[ts]
        r120_row = roc120.loc[ts]
        sc_row = score.loc[ts]
        bond_stress = float(y_chg_ts.loc[ts]) > 0.35  # CN 10Y jumped > 35 bps in 60d

        w_map: dict[str, float] = {}

        # 1. Lot-aware Sovereign Bond Anchor (each 100-share lot ~¥11k-¥13k -> needs >=30% of ¥50k)
        if not bond_stress:
            b_ok = [
                b for b in bond_syms
                if b in close.columns and pd.notna(c_row[b]) and pd.notna(m120_row[b])
                and c_row[b] > m120_row[b] and pd.notna(r120_row[b]) and float(r120_row[b]) > 0.0
            ]
            if b_ok:
                # Pick 1 trending bond ETF at 32% (or both at 30% each if both healthy & room allows)
                for b in b_ok[:2]:
                    w_map[b] = 0.32 if len(b_ok) == 1 else 0.30

        # 2. Gold Anchor (518880.SH, ~¥400/lot, fine granularity)
        if (
            gold_sym in close.columns and pd.notna(c_row[gold_sym]) and pd.notna(m120_row[gold_sym])
            and c_row[gold_sym] > m120_row[gold_sym]
        ):
            w_map[gold_sym] = 0.25 if (pd.notna(r60_row[gold_sym]) and float(r60_row[gold_sym]) > 0.0) else 0.15

        # 3. Dividend Value Anchor (510880.SH, ~¥260/lot)
        if (
            div_sym in close.columns and pd.notna(c_row[div_sym]) and pd.notna(m120_row[div_sym])
            and c_row[div_sym] > m120_row[div_sym]
        ):
            w_map[div_sym] = 0.15

        # 4. Macro Satellite Equity (only if ERP >= 50% pct & T-1 margin expanding)
        erp_ok = pd.notna(erp_ts.loc[ts]) and float(erp_ts.loc[ts]) >= 0.50
        mg_ok = float(mg_ts.loc[ts]) == 1.0
        rem = max(0.0, 0.98 - sum(w_map.values()))
        if erp_ok and mg_ok and rem >= 0.10:
            sat_ok = [
                s for s in eq_sat
                if pd.notna(sc_row[s]) and pd.notna(v_row[s]) and v_row[s] > 0
                and pd.notna(m60_row[s]) and c_row[s] > m60_row[s] and float(r60_row[s]) > 0.0
            ]
            sat_ok.sort(key=lambda s: float(sc_row[s]), reverse=True)
            if sat_ok:
                w_map[sat_ok[0]] = min(0.20, rem)

        if sum(w_map.values()) > 1.0:
            w_map = _cap_and_normalize(w_map, max_w=0.35, target_sum=1.0)

        ret_win_20 = r1.iloc[max(0, i - 20): i + 1]
        final_w = _apply_portfolio_vol_target(w_map, ret_win_20, target_vol=target_vol)
        rows.append(final_w)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)

# ---------------------------------------------------------------------------
# Strategy 6: CN 18-ETF Multi-Horizon Continuous TSMOM + CN-10Y Yield Guard
# ---------------------------------------------------------------------------

def build_cn_rate_tsmom_weights(
    cn_18_frames: dict[str, pd.DataFrame],
    cn_bond_yield_df: pd.DataFrame,
    target_vol: float = 0.075,
) -> pd.DataFrame:
    close = _close_matrix(cn_18_frames)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)

    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    by["cn_2y_lag1"] = pd.to_numeric(by["cn_2y"], errors="coerce").ffill().shift(1).fillna(0.0)
    by["cn_10y_lag1"] = pd.to_numeric(by["cn_10y"], errors="coerce").ffill().shift(1)
    by["cn_10y_chg60"] = by["cn_10y_lag1"] - by["cn_10y_lag1"].shift(60)
    by_idx = by.set_index("date")

    dates = pd.Series(_cn_date_key(close.index), index=close.index)
    rf_ann = ((dates.map(by_idx["cn_2y_lag1"]).ffill().fillna(0.0) - 0.30).clip(lower=0.0) / 100.0)
    y_chg_ts = dates.map(by_idx["cn_10y_chg60"]).ffill().fillna(0.0)

    horizons = [21, 63, 126]
    sig_sum = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for h in horizons:
        roc_h = close.pct_change(h, fill_method=None)
        rf_h = rf_ann * (h / 252.0)
        ex_h = roc_h.sub(rf_h, axis=0)
        vol_h = vol60.clip(lower=0.03) * np.sqrt(h / 252.0)
        z_h = (ex_h / vol_h).clip(-2.0, 2.0)
        s_h = (z_h.clip(lower=0.0) / 1.0).clip(0.0, 1.0).fillna(0.0)
        sig_sum = sig_sum + (s_h / len(horizons))

    bond_syms = ["511010.SH", "511260.SH"]
    gold_sym = "518880.SH"
    eq_syms = [c for c in close.columns if c not in set(bond_syms) | {gold_sym}]

    rows = []
    for i, ts in enumerate(close.index):
        if i < 126:
            rows.append({})
            continue
        s_row = sig_sum.loc[ts]
        v_row = vol60.loc[ts]
        bond_stress = float(y_chg_ts.loc[ts]) > 0.35

        w_map: dict[str, float] = {}
        # Bond bucket (lot-aware: 32% if healthy)
        if not bond_stress:
            b_ok = [b for b in bond_syms if b in close.columns and float(s_row[b]) >= 0.35]
            b_ok.sort(key=lambda b: float(s_row[b]), reverse=True)
            for b in b_ok[:2]:
                w_map[b] = 0.32 if len(b_ok) == 1 else 0.30

        # Gold bucket (up to 30%)
        if gold_sym in close.columns and float(s_row[gold_sym]) >= 0.25:
            w_map[gold_sym] = round(0.30 * float(s_row[gold_sym]), 6)

        # Equity bucket (top 2 strong continuous trends, capped 35% total)
        eq_cands = [
            (s, float(s_row[s]), float(v_row[s]))
            for s in eq_syms
            if pd.notna(v_row[s]) and v_row[s] > 0.05 and float(s_row[s]) >= 0.40
        ]
        eq_cands.sort(key=lambda x: x[1], reverse=True)
        top_eq = eq_cands[:2]
        if top_eq:
            eq_strength = float(np.mean([x[1] for x in top_eq]))
            eq_budget = min(0.35 * eq_strength, max(0.0, 1.0 - sum(w_map.values())))
            if eq_budget >= 0.05:
                w_map.update(
                    _cap_and_normalize(
                        {s: st / vol for s, st, vol in top_eq},
                        max_w=0.20,
                        target_sum=eq_budget,
                    )
                )

        if sum(w_map.values()) > 1.0:
            w_map = _cap_and_normalize(w_map, max_w=0.35, target_sum=1.0)

        ret_win_20 = r1.iloc[max(0, i - 20): i + 1]
        final_w = _apply_portfolio_vol_target(w_map, ret_win_20, target_vol=target_vol)
        rows.append(final_w)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


# ---------------------------------------------------------------------------
# Strategy 7 (12B): US Asymmetric Core Equity + Rate-Adaptive Bond/Cash + Gold ERC
# ---------------------------------------------------------------------------

def build_us_asym_erc_weights(
    us_32_frames: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
) -> pd.DataFrame:
    eq_syms = ["SPY", "USMV", "SCHD"]
    bond_syms = ["IEF", "TLT"]
    gold_sym = "GLD"
    all_syms = eq_syms + bond_syms + [gold_sym]
    close = _close_matrix(us_32_frames, all_syms)
    r1 = close.pct_change(1, fill_method=None)
    sma200 = close.rolling(200, min_periods=120).mean()

    # Build 3 asset-class proxy return series for true cross-asset cluster ERC
    cluster_ret = pd.DataFrame(
        {
            "EQ": r1[[s for s in eq_syms if s in r1.columns]].mean(axis=1),
            "BOND": r1[[s for s in bond_syms if s in r1.columns]].mean(axis=1),
            "GOLD": r1[gold_sym],
        },
        index=r1.index,
    )

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    vix_ratio = (
        pd.to_numeric(macro["vix"], errors="coerce").ffill()
        / pd.to_numeric(macro["vix3m"], errors="coerce").ffill().replace(0.0, np.nan)
    )
    dates = pd.Series(_us_date_key(close.index), index=close.index)
    vix_r_ts = dates.map(vix_ratio).ffill().fillna(0.90)

    rows = []
    for i, ts in enumerate(close.index):
        if i < 120:
            rows.append({})
            continue
        c_row = close.loc[ts]
        s200_row = sma200.loc[ts]

        # True 3-asset-class ERC on past 60 trading days (strictly causal)
        c_win = cluster_ret.iloc[max(0, i - 60): i + 1]
        c_erc = _solve_erc_weights(c_win, ["EQ", "BOND", "GOLD"], max_w=0.60, target_sum=1.0)
        w_eq = c_erc.get("EQ", 0.34)
        w_bond = c_erc.get("BOND", 0.33)
        w_gold = c_erc.get("GOLD", 0.33)

        # Mild panic haircut only on extreme VIX backwardation (>= 1.10)
        if float(vix_r_ts.loc[ts]) >= 1.10:
            w_eq *= 0.75

        w_map: dict[str, float] = {}
        eq_avail = [s for s in eq_syms if s in close.columns and pd.notna(c_row[s])]
        if eq_avail:
            per_eq = min(0.35, w_eq / len(eq_avail))
            for s in eq_avail:
                w_map[s] = round(per_eq, 6)

        # Asymmetric rate-cycle trend filter on long-duration Treasuries (fallback -> idle cash T-bill)
        b_ok = [
            b for b in bond_syms
            if b in close.columns and pd.notna(c_row[b]) and pd.notna(s200_row[b]) and c_row[b] > s200_row[b]
        ]
        if b_ok:
            b_alloc = min(w_bond, len(b_ok) * 0.35)
            for b in b_ok:
                w_map[b] = round(min(0.35, b_alloc / len(b_ok)), 6)

        # Gold keeps full budget in uptrend, half budget in downtrend
        if gold_sym in close.columns and pd.notna(c_row[gold_sym]) and pd.notna(s200_row[gold_sym]):
            g_mult = 1.0 if c_row[gold_sym] > s200_row[gold_sym] else 0.50
            w_map[gold_sym] = round(min(0.35, w_gold * g_mult), 6)

        if sum(w_map.values()) > 1.0:
            w_map = _cap_and_normalize(w_map, max_w=0.35, target_sum=1.0)
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


# ---------------------------------------------------------------------------
# Strategy 8 (12B): US Low-Vol/Div 60% Core + 40% Adaptive Bond/Gold/Cash
# ---------------------------------------------------------------------------

def build_us_lowvol_6040_adaptive_weights(
    us_32_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    eq_core = ["USMV", "SCHD", "VIG"]
    def_pool = ["IEF", "TLT", "GLD"]
    all_syms = eq_core + def_pool
    close = _close_matrix(us_32_frames, all_syms)
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    sma150 = close.rolling(150, min_periods=100).mean()

    rows = []
    for i, ts in enumerate(close.index):
        if i < 100:
            rows.append({})
            continue
        c_row = close.loc[ts]
        v_row = vol60.loc[ts]
        s150_row = sma150.loc[ts]

        w_map: dict[str, float] = {}
        eq_avail = [s for s in eq_core if s in close.columns and pd.notna(c_row[s])]
        if eq_avail:
            per_eq = 0.60 / len(eq_avail)
            for s in eq_avail:
                w_map[s] = round(min(0.35, per_eq), 6)

        def_ok = [
            s for s in def_pool
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(s150_row[s])
            and pd.notna(v_row[s]) and v_row[s] > 0 and c_row[s] > s150_row[s]
        ]
        if def_ok:
            def_target = min(0.40, len(def_ok) * 0.20)
            inv_v = {s: 1.0 / float(v_row[s]) for s in def_ok}
            w_map.update(_cap_and_normalize(inv_v, max_w=0.25, target_sum=def_target))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)

