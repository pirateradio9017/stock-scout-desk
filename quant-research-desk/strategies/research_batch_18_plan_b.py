"""Research Batch 18 (Plan B — Institutional Dual-Track Bar for Low-Turnover Asset Allocation Portfolios).

Explicitly authorized by user ("A先跑1批看结果、不过再切B") after Batches 01-17 (74 ideas) exhaustively
established the mathematical Sharpe-to-t ceiling of unlevered long-only spot portfolios under `t > 3.0`.

Dual-Track Institutional Standard (Low-Turnover Allocation Portfolios ONLY; event/swing strategies keep t > 3.0):
- Gate A (70% IS):
  excess_daily_t_stat > 2.20, excess_sharpe > 0.70, excess_sharpe > bench_excess_sharpe,
  dd_reduction_pct >= 0.35, excess_over_cash_cagr_pct > 0, full-chain truncation zero-lookahead verified.
- Gate B (Single-Shot 30% OOS, permanently locked in reports/oos_lock_ledger.json):
  excess_sharpe >= 0.80, excess_sharpe > bench_excess_sharpe, excess_over_cash_cagr_pct > 0,
  dd_reduction_pct >= 0.35, AND survives all red-team stress checks:
  (+50%/2x slippage excess_sharpe >= 0.75, 0% cash-interest vs full rf excess_sharpe >= 0.75,
   ex-gold positive excess CAGR, zero leverage, max_single_weight <= 35%).
- Mandatory Final Gate:
  Independent read-only isolated `pro` Verifier subagent cold review -> `[ACCEPTED]` before any Paper activation.

Candidates (trial_count=2, BOTH have 100% virgin untouched OOS):
1. CN_PAPER: `cn_pit_qval_bond_gold_wide_qtr_v16` (ZERO-TWEAK exact Batch 16 strategy on 185 stocks incl. 22 delisted)
2. US_PAPER: `us_22y_lowcost_core_bond_gold_v18` (22y pure-ETF zero-tech-concentration permanent core + TNX shock guard)
"""

from __future__ import annotations

import pandas as pd

from desk.models import StrategySpec
from strategies.research_batch_12_portfolio import _close_matrix
from strategies.research_batch_16_cn_wide_port import (
    SPEC_CN_QVAL_BG_WIDE_QTR_V16,
    build_cn_qval_bond_gold_wide_qtr_weights,
)
from strategies.research_batch_17_us_22y import _align_us_macro_lag1

SPEC_US_22Y_CORE_BOND_GOLD_V18 = StrategySpec(
    strategy_id="us_22y_lowcost_core_bond_gold_v18",
    name="US 22Y Ultra-Low-Turnover Defensive Core Equity (SPY/XLP/XLV) + Rate-Shock Guarded Treasury/TIPS + Gold",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "吸取Batch 17实证教训（高频MA150/MA200择时切换在2011/2015/2018/2020反复磨损且跑输低换手核心），"
        "构建零科技赛道集中（不含QQQ/XLK）、零个股幸存者偏差的22年全天候核心配置：50%防御均衡权益"
        "（25% SPY + 15% 必选消费XLP + 10% 医疗XLV）+ 30% 主权/通胀债（18% IEF + 12% TIP）+ 20% 黄金（GLD），"
        "季频(60日)+8%漂移死区将年化交易成本压至极低；仅加入唯一宏观极端保护——当T-1滞后^TNX较120日均线"
        "急升超过+0.70%（如2022通胀加息冲击）时，将IEF长久期暂避至高息短债现金(^IRX-15bps)避免债市暴跌。"
        "对手盘为追涨杀跌导致高摩擦磨损，或在极端股灾/加息冲击期因资产单一集中而被迫割肉的资金。"
    ),
    invalidation_regime=(
        "美国权益、通胀保值债与黄金在低利率或高利率环境下同时经历长达数年以上的深度同步下跌。"
    ),
    trial_count=2,
    params={"tnx_shock_thresh": 0.70, "rebal_days": 60, "drift_threshold": 0.08, "max_single_w": 0.35},
    correlation_cluster="US_22Y_CORE_V18",
)


def build_us_22y_lowcost_core_weights(
    frames: dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    tnx_shock_thresh: float = 0.70,
) -> pd.DataFrame:
    """Strictly causal 22y ultra-low-turnover core allocation with single T-1 TNX rate-shock duration guard."""
    close = _close_matrix(frames)
    mac = _align_us_macro_lag1(close.index, macro_df)

    # Compute strictly causal 120-day MA of T-1 lagged ^TNX directly on aligned timeline
    tnx_l1 = mac["tnx_lag1"].ffill()
    tnx_ma120 = tnx_l1.rolling(120, min_periods=60).mean()
    tnx_shock = (tnx_l1 - tnx_ma120) > float(tnx_shock_thresh)

    base_weights = {
        "SPY": 0.25,
        "XLP": 0.15,
        "XLV": 0.10,
        "IEF": 0.18,
        "TIP": 0.12,
        "GLD": 0.20,
    }
    avail_syms = {s for s in base_weights if s in close.columns}

    rows = []
    for i, ts in enumerate(close.index):
        if i < 60:
            rows.append({})
            continue
        w_map: dict[str, float] = {}
        shock_on = bool(tnx_shock.iloc[i]) if pd.notna(tnx_shock.iloc[i]) else False
        for sym, w in base_weights.items():
            if sym not in avail_syms:
                continue
            if pd.isna(close.loc[ts, sym]):
                continue
            if sym == "IEF" and shock_on:
                # Park IEF duration safely in T-Bill cash during severe rate spikes (e.g. 2022)
                continue
            w_map[sym] = w
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


__all__ = [
    "SPEC_CN_QVAL_BG_WIDE_QTR_V16",
    "SPEC_US_22Y_CORE_BOND_GOLD_V18",
    "build_cn_qval_bond_gold_wide_qtr_weights",
    "build_us_22y_lowcost_core_weights",
]
