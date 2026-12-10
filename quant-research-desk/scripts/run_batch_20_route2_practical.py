"""Run Batch 20 (Route 2): Practical Institutional Allocation Baseline Verification (3 Virgin-OOS Portfolios).

Explicitly authorized by user ("先1后2") upon completion of Route 1 (Batch 19).
Tests 3 100%-virgin-OOS, zero-tweak, ultra-low-turnover core allocation portfolios:
1. `global_us_cn_dual_desk_unified_v19` (Household US_PAPER + CN_PAPER Dual-Desk Unified, CNY & USD FX-converted)
2. `us_global_5engine_allweather_v19` (US_PAPER Single-Account 20.8Y Global 5-Engine All-Weather, zero QQQ/XLK)
3. `cn_pit_dualbucket_allweather_qtr_v20` (CN_PAPER Single-Account 185-Stock incl. 22 Delisted Dual-Bucket PIT + Dual CGB + Gold)

Pre-Committed Route 2 Practical Institutional Bar (Zero Post-Hoc Goalpost Moving):
- Gate A (70% IS):
  excess_sharpe >= 0.65 AND excess_sharpe >= 1.25 * bench_excess_sharpe AND dd_reduction >= 40% AND excess_over_cash_cagr > 0.
- Gate B (Single-Shot 30% OOS, permanently locked in reports/oos_lock_ledger.json):
  1) OOS excess_over_cash_cagr > 0 AND OOS excess_sharpe >= 0.60
  2) EITHER OOS excess_sharpe >= 1.20 * OOS bench_excess_sharpe
     OR (OOS dd_reduction >= 40% AND OOS excess_sharpe >= 0.85 * OOS bench_excess_sharpe AND bear-year alpha >= +8%)
  3) Red-Team survival (ALL 3 MANDATORY):
     - +50%/2x slippage stress: OOS excess_sharpe >= 0.58 & excess_over_cash_cagr > 0
     - 0% cash interest vs full rf: OOS excess_sharpe >= 0.55 & excess_over_cash_cagr > 0
     - Ex-Gold (GLD / 518880.SH zeroed): excess_over_cash_cagr > 0
  4) For Dual-Desk: CNY primary must pass ALL checks AND USD base must ALSO satisfy excess_sharpe >= 0.60 & dd_reduction >= 40%.
- Mandatory Final Gate:
  Every Gate-B passer is submitted to an isolated read-only `pro` Verifier subagent for formal `[ACCEPTED]` / `[REJECTED]` ruling!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.backtester import (  # noqa: E402
    _params_hash,
    _split_frames_chronological,
    simulate_weight_rebalance_split,
)
from desk.fundamentals import truncate_pit_table  # noqa: E402
from desk.models import StrategySpec, now_utc8_iso  # noqa: E402
from scripts.run_batch_12_portfolio import _timeline_of, _truncate_macro  # noqa: E402
from scripts.run_batch_15_cn_wide import load_cn_wide_universe  # noqa: E402
from scripts.run_batch_16_cn_wide_port import (  # noqa: E402
    _build_passive_bond_gold_weights,
    _load_cn_defensive_etfs,
    _sleeve_allocation_summary,
    _yearly_nav_breakdown,
)
from scripts.run_batch_17_us_22y import _yearly_us_nav_breakdown, load_us_22y_dataset  # noqa: E402
from scripts.run_batch_19_route1_global import (  # noqa: E402
    DATA_22Y_DIR,
    _combine_dual_desk_metrics,
    _simulate_equity_curve_with_nav,
)
from strategies.research_batch_12_portfolio import (  # noqa: E402
    build_cn_causal_rate_series,
    build_us_causal_rate_series,
    verify_causal_weights,
)
from strategies.research_batch_19_route1_global import (  # noqa: E402
    SPEC_GLOBAL_US_CN_DUAL_DESK_V19,
    SPEC_US_GLOBAL_5ENG_AW_V19,
    build_cn_dual_desk_sleeve_weights,
    build_us_dual_desk_sleeve_weights,
    build_us_global_5engine_allweather_weights,
)

SPEC_CN_DUALBUCKET_AW_V20 = StrategySpec(
    strategy_id="cn_pit_dualbucket_allweather_qtr_v20",
    name="CN 185-Stock (incl. 22 Delisted) Permanent Dual-Bucket PIT Quality+CashYield + Always-On Dual CGB & Gold",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股单账户务实全天候核心：结合185股含22退市宽池中四维质量价值+高经营现金流低PB综合排名前4的跨行业"
        "低估真白马(开放银行/电力/交运参与，严格raw_close<=45元与单行业1只，去除MA120高频择时磨损)+常驻双国债"
        "(511010/511260)+黄金(518880)压舱石，季频(60日)+6%死区低成本复利。"
        "对手盘为频繁择时追涨杀跌导致高磨损，或满仓单一高波股票缺乏债金缓冲的资金。"
    ),
    invalidation_regime=(
        "国内股债金三类资产长期同步下跌且高质量低PB因子持续跑输沪深300。"
    ),
    trial_count=3,
    params={"top_k": 4, "max_raw_close": 45.0, "rebal_days": 60, "drift_threshold": 0.06, "max_single_w": 0.35},
    correlation_cluster="CN_DUALBUCKET_AW_V20",
)


def _passes_route2_gate_a(res: dict[str, Any]) -> bool:
    bench_sr = max(0.0, float(res.get("bench_excess_sharpe", 0.0)))
    return bool(
        res["excess_sharpe"] >= 0.65
        and res["excess_sharpe"] >= 1.25 * bench_sr
        and res.get("dd_reduction_pct", 0.0) >= 0.40
        and res["excess_over_cash_cagr_pct"] > 0.0
    )


def _best_bear_year_alpha(yearly: dict[str, dict[str, Any]]) -> float:
    """Find worst benchmark calendar year in OOS and return (strategy_ret - bench_ret) in pct points."""
    worst_b = 999.0
    alpha = -999.0
    for _yr, d in yearly.items():
        b = d.get("spy_ret_pct", d.get("bench_ret_pct", d.get("bench5050_pct", 999.0)))
        s = d.get("total_ret_pct", d.get("ret_pct", 0.0))
        if b < worst_b:
            worst_b = b
            alpha = s - b
    return round(float(alpha), 2)


def _passes_route2_gate_b(
    oos_res: dict[str, Any],
    oos_stress: dict[str, Any],
    oos_no_int: dict[str, Any],
    oos_ex_gold: dict[str, Any],
    yearly: dict[str, dict[str, Any]],
) -> tuple[bool, list[str], float]:
    fails: list[str] = []
    bear_alpha = _best_bear_year_alpha(yearly)
    bench_sr = max(0.0, float(oos_res.get("bench_excess_sharpe", 0.0)))
    sr = float(oos_res["excess_sharpe"])
    dd_red = float(oos_res.get("dd_reduction_pct", 0.0))

    if oos_res["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"ex_cagr={oos_res['excess_over_cash_cagr_pct']:.4f}<=0")
    if sr < 0.60:
        fails.append(f"oos_sr={sr:.2f}<0.60")

    cond_dom = sr >= 1.20 * bench_sr
    cond_resil = (dd_red >= 0.40) and (sr >= 0.85 * bench_sr) and (bear_alpha >= 8.0)
    if not (cond_dom or cond_resil):
        fails.append(f"neither sr({sr:.2f})>=1.2*bench({bench_sr:.2f}) nor (dd_red={dd_red:.0%}>=40% & sr>=0.85*bench & bear_alpha={bear_alpha:+.1f}%>=8%)")

    if oos_stress["excess_sharpe"] < 0.58 or oos_stress["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"stress_sr={oos_stress['excess_sharpe']:.2f}<0.58")
    if oos_no_int["excess_sharpe"] < 0.55 or oos_no_int["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"zero_int_sr={oos_no_int['excess_sharpe']:.2f}<0.55")
    if oos_ex_gold["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"ex_gold_cagr={oos_ex_gold['excess_over_cash_cagr_pct']:.4f}<=0")

    return len(fails) == 0, fails, bear_alpha


def main() -> int:
    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    # Load all datasets once
    us_frames_all, us_is_etf, us_macro = load_us_22y_dataset()
    cn_stocks, _hs300, cn_clusters, cn_is_etf, meta_by_sym, cn_pit_df = load_cn_wide_universe()
    def_etfs, def_is_etf, def_clusters = _load_cn_defensive_etfs()
    cn_bond_yield_df = pd.read_csv(ROOT_DIR / "data" / "factors" / "cn_bond_us_yield_1d.csv")
    fx_df = pd.read_csv(DATA_22Y_DIR / "usdcny_fx_1d.csv")

    cn_all = {**cn_stocks, **def_etfs}
    cn_etf_map = {**cn_is_etf, **def_is_etf}
    cn_cl_map = {**cn_clusters, **def_clusters}
    stock_sym_set = set(cn_stocks.keys())

    cn_in, cn_oos = _split_frames_chronological(cn_all, 0.70)
    cn_st_in = {k: v for k, v in cn_in.items() if k in stock_sym_set}
    cn_def_in = {k: v for k, v in cn_in.items() if k in def_etfs}
    cn_def_oos = {k: v for k, v in cn_oos.items() if k in def_etfs}
    cn_cutoff_str = (
        pd.Timestamp(max(df["timestamp"].max() for df in cn_in.values() if not df.empty))
        .tz_convert("Asia/Shanghai")
        .strftime("%Y-%m-%d")
    )
    cn_pit_is = truncate_pit_table(cn_pit_df, cn_cutoff_str)
    cn_bond_is = _truncate_macro(cn_bond_yield_df, cn_cutoff_str)

    tl_cn_full, tl_cn_in, tl_cn_oos = _timeline_of(cn_all), _timeline_of(cn_in), _timeline_of(cn_oos)
    cn_cash_full, cn_rf_full = build_cn_causal_rate_series(tl_cn_full, cn_bond_yield_df)
    cn_cash_in, cn_rf_in = cn_cash_full.reindex(tl_cn_in), cn_rf_full.reindex(tl_cn_in)
    cn_cash_oos, cn_rf_oos = cn_cash_full.reindex(tl_cn_oos), cn_rf_full.reindex(tl_cn_oos)

    # Precompute CN dual-bucket weights once & verify causality
    w_cn_full = build_cn_dual_desk_sleeve_weights(cn_stocks, def_etfs, cn_pit_df, cn_cl_map)
    w_cn_is = build_cn_dual_desk_sleeve_weights(cn_st_in, cn_def_in, cn_pit_is, cn_cl_map)
    verify_causal_weights(w_cn_full, w_cn_is)

    results_out: list[dict[str, Any]] = []

    # =========================================================================
    # 1. US Single-Account 20.8Y Global 5-Engine All-Weather (Virgin OOS!)
    # =========================================================================
    spec1 = SPEC_US_GLOBAL_5ENG_AW_V19
    print(f"=== [1/3] Route 2 Testing {spec1.strategy_id} (US 20.8Y Virgin OOS) ===", flush=True)
    dbc_start = us_frames_all["DBC"]["timestamp"].min()
    us_20y = {s: df[df["timestamp"] >= dbc_start].reset_index(drop=True) for s, df in us_frames_all.items()}
    us_in_20y, us_oos_20y = _split_frames_chronological(us_20y, 0.70)
    us_cut_20y = (
        pd.Timestamp(max(df["timestamp"].max() for df in us_in_20y.values() if not df.empty))
        .tz_convert("America/New_York")
        .strftime("%Y-%m-%d")
    )
    us_mac_is20 = _truncate_macro(us_macro, us_cut_20y)
    tl_u20_f, tl_u20_i, tl_u20_o = _timeline_of(us_20y), _timeline_of(us_in_20y), _timeline_of(us_oos_20y)
    u20_cf, u20_rf = build_us_causal_rate_series(tl_u20_f, us_macro)
    u20_ci, u20_ri = u20_cf.reindex(tl_u20_i), u20_rf.reindex(tl_u20_i)
    u20_co, u20_ro = u20_cf.reindex(tl_u20_o), u20_rf.reindex(tl_u20_o)

    w1_full = build_us_global_5engine_allweather_weights(us_20y, us_macro, float(spec1.params["tnx_shock_thresh"]))
    w1_is = build_us_global_5engine_allweather_weights(us_in_20y, us_mac_is20, float(spec1.params["tnx_shock_thresh"]))
    verify_causal_weights(w1_full, w1_is)

    is1 = simulate_weight_rebalance_split(
        us_in_20y, w1_full, market="US", split_name="IS_70", is_etf_map=us_is_etf,
        rebalance_every_n_days=60, benchmark_symbol="SPY", cash_rate_series=u20_ci, rf_rate_series=u20_ri,
        max_single_weight=0.35, drift_threshold=0.08,
    )
    ga1 = _passes_route2_gate_a(is1)
    print(f"  IS: CAGR={is1['cagr_pct']:+.2%}, ex_SR={is1['excess_sharpe']:.2f} (SPY={is1.get('bench_excess_sharpe',0):.2f}), dd_red={is1.get('dd_reduction_pct',0):.0%}, GateA={ga1}", flush=True)

    oos1_pack = None
    if ga1:
        if spec1.strategy_id in ledger:
            raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec1.strategy_id} already locked!")
        o1 = simulate_weight_rebalance_split(
            us_oos_20y, w1_full, market="US", split_name="OOS_30", is_etf_map=us_is_etf,
            rebalance_every_n_days=60, benchmark_symbol="SPY", cash_rate_series=u20_co, rf_rate_series=u20_ro,
            max_single_weight=0.35, drift_threshold=0.08,
        )
        o1_str = simulate_weight_rebalance_split(
            us_oos_20y, w1_full, market="US", split_name="OOS_30_15BPS", is_etf_map=us_is_etf,
            rebalance_every_n_days=60, us_side_bps=15.0, benchmark_symbol="SPY", cash_rate_series=u20_co, rf_rate_series=u20_ro,
            max_single_weight=0.35, drift_threshold=0.08,
        )
        o1_ni = simulate_weight_rebalance_split(
            us_oos_20y, w1_full, market="US", split_name="OOS_30_NO_INT", is_etf_map=us_is_etf,
            rebalance_every_n_days=60, benchmark_symbol="SPY", cash_rate_series=None, rf_rate_series=u20_ro,
            max_single_weight=0.35, drift_threshold=0.08,
        )
        w1_eg = w1_full.copy()
        if "GLD" in w1_eg.columns:
            w1_eg["GLD"] = 0.0
        o1_eg = simulate_weight_rebalance_split(
            us_oos_20y, w1_eg, market="US", split_name="OOS_30_EX_GOLD", is_etf_map=us_is_etf,
            rebalance_every_n_days=60, benchmark_symbol="SPY", cash_rate_series=u20_co, rf_rate_series=u20_ro,
            max_single_weight=0.35, drift_threshold=0.08,
        )
        y1 = _yearly_us_nav_breakdown(us_oos_20y, w1_full, us_is_etf, 60, 0.08, u20_co, u20_ro)
        p1, f1, ba1 = _passes_route2_gate_b(o1, o1_str, o1_ni, o1_eg, y1)
        ledger[spec1.strategy_id] = {
            "params_hash": _params_hash(spec1.params),
            "track": "ROUTE2_PRACTICAL",
            "passed_oos_route2": p1,
            "route2_fails": f1,
            "oos_excess_sharpe": o1["excess_sharpe"],
            "oos_t_stat": o1["excess_daily_t_stat"],
            "oos_cagr_pct": o1["cagr_pct"],
            "oos_max_dd_pct": o1["max_drawdown_pct"],
            "oos_dd_reduction_pct": o1.get("dd_reduction_pct", 0.0),
            "oos_bear_year_alpha_pct": ba1,
            "oos_stress_sr": o1_str["excess_sharpe"],
            "oos_zero_int_sr": o1_ni["excess_sharpe"],
            "oos_ex_gold_sr": o1_eg["excess_sharpe"],
            "oos_trades": o1["rebalance_count"],
            "tested_at": pd.Timestamp.now("UTC").isoformat(),
        }
        oos1_pack = {"res": o1, "stress": o1_str, "no_int": o1_ni, "ex_gold": o1_eg, "yearly": y1, "passed": p1, "fails": f1, "bear_alpha": ba1}
        print(
            f"  >>> OOS: CAGR={o1['cagr_pct']:+.2%}, ex_SR={o1['excess_sharpe']:.2f} (SPY={o1.get('bench_excess_sharpe',0):.2f}), "
            f"ex_t={o1['excess_daily_t_stat']:.2f}, dd=-{o1['max_drawdown_pct']:.2%} (red={o1.get('dd_reduction_pct',0):.0%}), "
            f"bear_alpha={ba1:+.1f}%, Stress={o1_str['excess_sharpe']:.2f}, 0%Int={o1_ni['excess_sharpe']:.2f}, "
            f"ExGold={o1_eg['excess_sharpe']:.2f} ({o1_eg['excess_over_cash_cagr_pct']:+.2%}), PASS={p1}, fails={f1}",
            flush=True,
        )
    results_out.append({"kind": "US_SINGLE", "spec": spec1, "is": is1, "ga": ga1, "oos": oos1_pack})

    # =========================================================================
    # 2. CN Single-Account 185-Stock Dual-Bucket All-Weather (Virgin OOS!)
    # =========================================================================
    spec2 = SPEC_CN_DUALBUCKET_AW_V20
    print(f"\n=== [2/3] Route 2 Testing {spec2.strategy_id} (CN 185-Stock incl. 22 Delisted Virgin OOS) ===", flush=True)
    is2 = simulate_weight_rebalance_split(
        cn_in, w_cn_full, market="CN", split_name="CN_IS_70", is_etf_map=cn_etf_map,
        rebalance_every_n_days=60, benchmark_symbol="510300.SH", cash_rate_series=cn_cash_in, rf_rate_series=cn_rf_in,
        max_single_weight=0.35, drift_threshold=0.06,
    )
    ga2 = _passes_route2_gate_a(is2)
    with is_ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"tested_at": pd.Timestamp.now("UTC").isoformat(), "strategy_id": spec2.strategy_id, "market": "CN", "params_hash": _params_hash(spec2.params), "mode": "ROUTE2_CN_GATE_A", "cagr_pct": is2["cagr_pct"], "excess_sharpe": is2["excess_sharpe"], "excess_daily_t_stat": is2["excess_daily_t_stat"], "max_drawdown_pct": is2["max_drawdown_pct"], "passed_gate_a": ga2}, ensure_ascii=False) + "\n")
    print(f"  IS: CAGR={is2['cagr_pct']:+.2%}, ex_SR={is2['excess_sharpe']:.2f} (300={is2.get('bench_excess_sharpe',0):.2f}), ex_t={is2['excess_daily_t_stat']:.2f}, dd=-{is2['max_drawdown_pct']:.2%} (red={is2.get('dd_reduction_pct',0):.0%}), GateA={ga2}", flush=True)

    oos2_pack = None
    if ga2:
        if spec2.strategy_id in ledger:
            raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec2.strategy_id} already locked!")
        o2 = simulate_weight_rebalance_split(
            cn_oos, w_cn_full, market="CN", split_name="CN_OOS_30", is_etf_map=cn_etf_map,
            rebalance_every_n_days=60, benchmark_symbol="510300.SH", cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos,
            max_single_weight=0.35, drift_threshold=0.06,
        )
        o2_str = simulate_weight_rebalance_split(
            cn_oos, w_cn_full, market="CN", split_name="CN_OOS_30_2X_SLIP", is_etf_map=cn_etf_map,
            rebalance_every_n_days=60, cn_slippage_bps=10.0, benchmark_symbol="510300.SH", cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos,
            max_single_weight=0.35, drift_threshold=0.06,
        )
        o2_ni = simulate_weight_rebalance_split(
            cn_oos, w_cn_full, market="CN", split_name="CN_OOS_30_NO_INT", is_etf_map=cn_etf_map,
            rebalance_every_n_days=60, benchmark_symbol="510300.SH", cash_rate_series=None, rf_rate_series=cn_rf_oos,
            max_single_weight=0.35, drift_threshold=0.06,
        )
        w2_eg = w_cn_full.copy()
        if "518880.SH" in w2_eg.columns:
            w2_eg["518880.SH"] = 0.0
        o2_eg = simulate_weight_rebalance_split(
            cn_oos, w2_eg, market="CN", split_name="CN_OOS_30_EX_GOLD", is_etf_map=cn_etf_map,
            rebalance_every_n_days=60, benchmark_symbol="510300.SH", cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos,
            max_single_weight=0.35, drift_threshold=0.06,
        )
        # Equity-only sleeve attribution
        w2_eq = w_cn_full.copy()
        for ds in ("511010.SH", "511260.SH", "518880.SH", "510300.SH"):
            if ds in w2_eq.columns:
                w2_eq[ds] = 0.0
        rs2 = w2_eq.sum(axis=1)
        w2_eq_n = w2_eq.div(rs2.replace(0.0, np.nan), axis=0).fillna(0.0) * 0.96
        o2_eq = simulate_weight_rebalance_split(
            cn_oos, w2_eq_n, market="CN", split_name="CN_OOS_30_EQ_ONLY", is_etf_map=cn_etf_map,
            rebalance_every_n_days=60, benchmark_symbol="510300.SH", cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos,
            max_single_weight=0.35, drift_threshold=0.06,
        )
        y2 = _yearly_nav_breakdown(cn_oos, w_cn_full, cn_etf_map, 60, 0.06, cn_cash_oos, cn_rf_oos)
        sl2 = _sleeve_allocation_summary(w_cn_full.reindex(tl_cn_oos).fillna(0.0), stock_sym_set, meta_by_sym)
        p2, f2, ba2 = _passes_route2_gate_b(o2, o2_str, o2_ni, o2_eg, y2)
        ledger[spec2.strategy_id] = {
            "params_hash": _params_hash(spec2.params),
            "track": "ROUTE2_PRACTICAL",
            "passed_oos_route2": p2,
            "route2_fails": f2,
            "oos_excess_sharpe": o2["excess_sharpe"],
            "oos_t_stat": o2["excess_daily_t_stat"],
            "oos_cagr_pct": o2["cagr_pct"],
            "oos_max_dd_pct": o2["max_drawdown_pct"],
            "oos_dd_reduction_pct": o2.get("dd_reduction_pct", 0.0),
            "oos_bear_year_alpha_pct": ba2,
            "oos_stress_sr": o2_str["excess_sharpe"],
            "oos_zero_int_sr": o2_ni["excess_sharpe"],
            "oos_ex_gold_sr": o2_eg["excess_sharpe"],
            "oos_eq_only_cagr_pct": o2_eq["cagr_pct"],
            "oos_trades": o2["rebalance_count"],
            "tested_at": pd.Timestamp.now("UTC").isoformat(),
        }
        oos2_pack = {"res": o2, "stress": o2_str, "no_int": o2_ni, "ex_gold": o2_eg, "eq_only": o2_eq, "sleeve": sl2, "yearly": y2, "passed": p2, "fails": f2, "bear_alpha": ba2}
        print(
            f"  >>> OOS: CAGR={o2['cagr_pct']:+.2%}, ex_SR={o2['excess_sharpe']:.2f} (300={o2.get('bench_excess_sharpe',0):.2f}), "
            f"ex_t={o2['excess_daily_t_stat']:.2f}, dd=-{o2['max_drawdown_pct']:.2%} (red={o2.get('dd_reduction_pct',0):.0%}), "
            f"bear_alpha={ba2:+.1f}%, Stress={o2_str['excess_sharpe']:.2f}, 0%Int={o2_ni['excess_sharpe']:.2f}, "
            f"ExGold={o2_eg['excess_sharpe']:.2f} ({o2_eg['excess_over_cash_cagr_pct']:+.2%}), EqOnly={o2_eq['cagr_pct']:+.2%} (300={o2.get('bench_cagr_pct',0):+.2%}), PASS={p2}, fails={f2}",
            flush=True,
        )
    results_out.append({"kind": "CN_SINGLE", "spec": spec2, "is": is2, "ga": ga2, "oos": oos2_pack})

    # =========================================================================
    # 3. Household US+CN Dual-Desk Unified Portfolio (Virgin OOS!)
    # =========================================================================
    spec3 = SPEC_GLOBAL_US_CN_DUAL_DESK_V19
    print(f"\n=== [3/3] Route 2 Testing {spec3.strategy_id} (US+CN Dual-Desk Virgin OOS) ===", flush=True)
    us_2014_start = pd.Timestamp("2014-01-01", tz="America/New_York")
    us_14 = {s: df[df["timestamp"] >= us_2014_start].reset_index(drop=True) for s, df in us_frames_all.items()}
    us_cut_ts = pd.Timestamp(cn_cutoff_str, tz="America/New_York") + pd.Timedelta(hours=23, minutes=59)
    us_14_in = {s: df[df["timestamp"] <= us_cut_ts].reset_index(drop=True) for s, df in us_14.items()}
    us_14_oos = {s: df[df["timestamp"] > us_cut_ts].reset_index(drop=True) for s, df in us_14.items()}
    us_mac_is14 = _truncate_macro(us_macro, cn_cutoff_str)

    w_us3_full = build_us_dual_desk_sleeve_weights(us_14, us_macro)
    w_us3_is = build_us_dual_desk_sleeve_weights(us_14_in, us_mac_is14)
    verify_causal_weights(w_us3_full, w_us3_is)

    tl_u14_f, tl_u14_i, tl_u14_o = _timeline_of(us_14), _timeline_of(us_14_in), _timeline_of(us_14_oos)
    u14_cf, u14_rf = build_us_causal_rate_series(tl_u14_f, us_macro)
    u14_ci, u14_ri = u14_cf.reindex(tl_u14_i), u14_rf.reindex(tl_u14_i)
    u14_co, u14_ro = u14_cf.reindex(tl_u14_o), u14_rf.reindex(tl_u14_o)

    def _bc(df: pd.DataFrame, tz: str) -> pd.Series:
        d = df.sort_values("timestamp").copy()
        idx = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
        return pd.Series(d["close"].to_numpy(dtype=float), index=idx).groupby(level=0).last()

    spy_i, spy_o = _bc(us_14_in["SPY"], "America/New_York"), _bc(us_14_oos["SPY"], "America/New_York")
    hs_i, hs_o = _bc(cn_in["510300.SH"], "Asia/Shanghai"), _bc(cn_oos["510300.SH"], "Asia/Shanghai")

    u_ni, u_rfi, _ = _simulate_equity_curve_with_nav(us_14_in, w_us3_full, "US", us_is_etf, 60, 0.08, u14_ci, u14_ri)
    c_ni, c_rfi, _ = _simulate_equity_curve_with_nav(cn_in, w_cn_full, "CN", cn_etf_map, 60, 0.06, cn_cash_in, cn_rf_in)
    dd_is_cny = _combine_dual_desk_metrics(u_ni, u_rfi, c_ni, c_rfi, spy_i, hs_i, fx_df, "CNY")
    dd_is_usd = _combine_dual_desk_metrics(u_ni, u_rfi, c_ni, c_rfi, spy_i, hs_i, fx_df, "USD")

    # Home currency CNY passes Route 2 Gate A AND USD also beats 50/50 benchmark with >=40% DD reduction
    ga3 = _passes_route2_gate_a(dd_is_cny) and (dd_is_usd["excess_sharpe"] >= 1.25 * dd_is_usd["bench_excess_sharpe"]) and (dd_is_usd["dd_reduction_pct"] >= 0.40)
    print(f"  IS [CNY]: CAGR={dd_is_cny['cagr_pct']:+.2%}, ex_SR={dd_is_cny['excess_sharpe']:.2f} (50/50={dd_is_cny['bench_excess_sharpe']:.2f}), dd=-{dd_is_cny['max_drawdown_pct']:.2%} (red={dd_is_cny['dd_reduction_pct']:.0%}), corr={dd_is_cny['us_cn_daily_corr']:.3f} | IS [USD]: ex_SR={dd_is_usd['excess_sharpe']:.2f} (50/50={dd_is_usd['bench_excess_sharpe']:.2f}) | GateA={ga3}", flush=True)

    oos3_pack = None
    if ga3:
        if spec3.strategy_id in ledger:
            raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec3.strategy_id} already locked!")
        u_no, u_rfo, u_off = _simulate_equity_curve_with_nav(us_14_oos, w_us3_full, "US", us_is_etf, 60, 0.08, u14_co, u14_ro)
        c_no, c_rfo, c_off = _simulate_equity_curve_with_nav(cn_oos, w_cn_full, "CN", cn_etf_map, 60, 0.06, cn_cash_oos, cn_rf_oos)
        o3_cny = _combine_dual_desk_metrics(u_no, u_rfo, c_no, c_rfo, spy_o, hs_o, fx_df, "CNY")
        o3_usd = _combine_dual_desk_metrics(u_no, u_rfo, c_no, c_rfo, spy_o, hs_o, fx_df, "USD")

        u_ns, _, _ = _simulate_equity_curve_with_nav(us_14_oos, w_us3_full, "US", us_is_etf, 60, 0.08, u14_co, u14_ro, us_side_bps=15.0)
        c_ns, _, _ = _simulate_equity_curve_with_nav(cn_oos, w_cn_full, "CN", cn_etf_map, 60, 0.06, cn_cash_oos, cn_rf_oos, cn_slippage_bps=10.0)
        o3_sc = _combine_dual_desk_metrics(u_ns, u_rfo, c_ns, c_rfo, spy_o, hs_o, fx_df, "CNY")
        o3_su = _combine_dual_desk_metrics(u_ns, u_rfo, c_ns, c_rfo, spy_o, hs_o, fx_df, "USD")

        u_n0, _, _ = _simulate_equity_curve_with_nav(us_14_oos, w_us3_full, "US", us_is_etf, 60, 0.08, None, u14_ro)
        c_n0, _, _ = _simulate_equity_curve_with_nav(cn_oos, w_cn_full, "CN", cn_etf_map, 60, 0.06, None, cn_rf_oos)
        o3_0c = _combine_dual_desk_metrics(u_n0, u_rfo, c_n0, c_rfo, spy_o, hs_o, fx_df, "CNY")
        o3_0u = _combine_dual_desk_metrics(u_n0, u_rfo, c_n0, c_rfo, spy_o, hs_o, fx_df, "USD")

        wu_eg, wc_eg = w_us3_full.copy(), w_cn_full.copy()
        if "GLD" in wu_eg.columns:
            wu_eg["GLD"] = 0.0
        if "518880.SH" in wc_eg.columns:
            wc_eg["518880.SH"] = 0.0
        u_neg, _, _ = _simulate_equity_curve_with_nav(us_14_oos, wu_eg, "US", us_is_etf, 60, 0.08, u14_co, u14_ro)
        c_neg, _, _ = _simulate_equity_curve_with_nav(cn_oos, wc_eg, "CN", cn_etf_map, 60, 0.06, cn_cash_oos, cn_rf_oos)
        o3_egc = _combine_dual_desk_metrics(u_neg, u_rfo, c_neg, c_rfo, spy_o, hs_o, fx_df, "CNY")
        o3_egu = _combine_dual_desk_metrics(u_neg, u_rfo, c_neg, c_rfo, spy_o, hs_o, fx_df, "USD")

        p3_cny, f3_cny, ba3_cny = _passes_route2_gate_b(o3_cny, o3_sc, o3_0c, o3_egc, o3_cny["yearly"])
        p3_usd_guard = (o3_usd["excess_sharpe"] >= 0.60) and (o3_usd["dd_reduction_pct"] >= 0.40) and (o3_usd["excess_over_cash_cagr_pct"] > 0.0)
        p3 = p3_cny and p3_usd_guard
        f3_all = list(f3_cny) + ([] if p3_usd_guard else [f"usd_guard_fail(sr={o3_usd['excess_sharpe']:.2f},dd_red={o3_usd['dd_reduction_pct']:.0%})"])

        ledger[spec3.strategy_id] = {
            "params_hash": _params_hash(spec3.params),
            "track": "ROUTE2_PRACTICAL_DUAL_DESK",
            "passed_oos_route2": p3,
            "route2_fails": f3_all,
            "oos_cny_excess_sharpe": o3_cny["excess_sharpe"],
            "oos_cny_t_stat": o3_cny["excess_daily_t_stat"],
            "oos_cny_cagr_pct": o3_cny["cagr_pct"],
            "oos_cny_max_dd_pct": o3_cny["max_drawdown_pct"],
            "oos_cny_dd_reduction_pct": o3_cny["dd_reduction_pct"],
            "oos_usd_excess_sharpe": o3_usd["excess_sharpe"],
            "oos_usd_t_stat": o3_usd["excess_daily_t_stat"],
            "oos_usd_cagr_pct": o3_usd["cagr_pct"],
            "oos_usd_max_dd_pct": o3_usd["max_drawdown_pct"],
            "us_cn_daily_corr": o3_cny["us_cn_daily_corr"],
            "oos_stress_cny_sr": o3_sc["excess_sharpe"],
            "oos_zero_int_cny_sr": o3_0c["excess_sharpe"],
            "oos_ex_gold_cny_sr": o3_egc["excess_sharpe"],
            "tested_at": pd.Timestamp.now("UTC").isoformat(),
        }
        oos3_pack = {
            "cny": o3_cny, "usd": o3_usd, "stress_cny": o3_sc, "stress_usd": o3_su,
            "no_int_cny": o3_0c, "no_int_usd": o3_0u, "ex_gold_cny": o3_egc, "ex_gold_usd": o3_egu,
            "us_sleeve": u_off, "cn_sleeve": c_off, "passed": p3, "fails": f3_all, "bear_alpha": ba3_cny,
        }
        print(
            f"  >>> OOS [CNY]: CAGR={o3_cny['cagr_pct']:+.2%}, ex_SR={o3_cny['excess_sharpe']:.2f} (50/50={o3_cny['bench_excess_sharpe']:.2f}), "
            f"ex_t={o3_cny['excess_daily_t_stat']:.2f}, dd=-{o3_cny['max_drawdown_pct']:.2%} (red={o3_cny['dd_reduction_pct']:.0%}), "
            f"corr={o3_cny['us_cn_daily_corr']:.3f}, Stress={o3_sc['excess_sharpe']:.2f}, 0%Int={o3_0c['excess_sharpe']:.2f}, "
            f"ExGold={o3_egc['excess_sharpe']:.2f} ({o3_egc['excess_over_cash_cagr_pct']:+.2%})",
            flush=True,
        )
        print(
            f"  >>> OOS [USD]: CAGR={o3_usd['cagr_pct']:+.2%}, ex_SR={o3_usd['excess_sharpe']:.2f} (50/50={o3_usd['bench_excess_sharpe']:.2f}), "
            f"ex_t={o3_usd['excess_daily_t_stat']:.2f}, dd=-{o3_usd['max_drawdown_pct']:.2%} (red={o3_usd['dd_reduction_pct']:.0%}) | PASS={p3}, fails={f3_all}",
            flush=True,
        )
    results_out.append({"kind": "DUAL_DESK", "spec": spec3, "is_cny": dd_is_cny, "is_usd": dd_is_usd, "ga": ga3, "oos": oos3_pack})

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    ga_cnt = sum(1 for r in results_out if r["ga"])
    pass_cnt = sum(1 for r in results_out if r["oos"] and r["oos"]["passed"])

    lines = [
        f"[TEST SUMMARY] 本次共测试路线 2 务实实战配置核心策略: {len(results_out)} (100% 未动 OOS) | 通过路线 2 Gate A: {ga_cnt} | 通过路线 2 单次 30% OOS + 三维红队硬线: {pass_cnt}",
        "",
        f"# Research Batch 20 (Route 2) · 务实实战配置基线单次 OOS 与独立冷审前置审计报告 ({now_utc8_iso()})",
        "",
        "- **路线 2 实战验收硬线（预先锁定，零事后改标）**：",
        "  - Gate A (70% IS)：`excess_sharpe >= 0.65` 且 `>= 1.25x 基准`、回撤缩减 `>= 40%`、跑赢纯现金、全链路零未来校验通过。",
        "  - Gate B (单次 30% OOS 永久锁死 + 强制红队)：`OOS excess_sharpe >= 0.60` 且跑赢现金；满足「`SR >= 1.20x 基准`」或「回撤缩减 `>= 40%` 且 `SR >= 0.85x 基准` 且最差熊年超额 `>= +8%`」；且同时扛住 `+50%/2x` 成本 (`SR >= 0.58`)、`0%` 现金息 (`SR >= 0.55`)、去黄金后仍跑赢现金；双账本策略须同时满足 USD 本位 `SR >= 0.60` 与回撤降 `>= 40%`。",
        "  - 终极门槛：所有通过 Gate B 策略立即派发全新隔离只读 `pro` 档位 `quant_verifier` 独立冷审，仅 `[ACCEPTED]` 方可具备 Paper 资格。",
        "",
        "## Gate A & Gate B 总览",
        "",
    ]

    for r in results_out:
        sid = r["spec"].strategy_id
        op = r["oos"]
        if r["kind"] in ("US_SINGLE", "CN_SINGLE"):
            ir = r["is"]
            lines.append(f"### `{sid}` ({r['kind']})")
            lines.append(
                f"- **IS (70%)**：CAGR `{ir['cagr_pct']:+.2%}` | 超额 SR `{ir['excess_sharpe']:.2f}` (基准 `{ir.get('bench_excess_sharpe',0):.2f}`) | 超额日 `t = {ir['excess_daily_t_stat']:.2f}` | 回撤 `-{ir['max_drawdown_pct']:.2%}`（降 `+{ir.get('dd_reduction_pct',0):.0%}`）| 年成本 `{ir['ann_cost_bps']:.1f} bps` | Gate A: `{'PASS' if r['ga'] else 'FAIL'}`"
            )
            if op:
                o, st, ni, eg = op["res"], op["stress"], op["no_int"], op["ex_gold"]
                verdict = "✅ 过路线 2 硬线 -> 立即派发 pro Verifier 冷审" if op["passed"] else f"❌ 淘汰锁死 ({'; '.join(op['fails'])})"
                lines.append(
                    f"- **OOS (30% 单次锁死, `{o['start_time'][:10]}~{o['end_time'][:10]}`)** -> **{verdict}**\n"
                    f"  - OOS CAGR `{o['cagr_pct']:+.2%}` (现金 `{o['cash_only_cagr_pct']:+.2%}` / 基准 `{o.get('bench_cagr_pct',0):+.2%}`) | **超额 SR `{o['excess_sharpe']:.2f}`** (基准 `{o.get('bench_excess_sharpe',0):.2f}`) | 超额日 `t = {o['excess_daily_t_stat']:.2f}` (总 `t = {o['daily_t_stat']:.2f}`)\n"
                    f"  - 回撤 `-{o['max_drawdown_pct']:.2%}` vs 基准 `-{o.get('bench_max_dd_pct',0):.2%}`（降 `+{o.get('dd_reduction_pct',0):.0%}`）| 最差熊年超额 `{op['bear_alpha']:+.1f}%` | 年成本 `{o['ann_cost_bps']:.1f} bps`\n"
                    f"  - 红队：+50%/2x成本 SR `{st['excess_sharpe']:.2f}` (`{st['ann_cost_bps']:.1f}bps`) | 0%息 SR `{ni['excess_sharpe']:.2f}` | 去黄金 SR `{eg['excess_sharpe']:.2f}` (超现金 `{eg['excess_over_cash_cagr_pct']:+.2%}`)"
                )
                if "eq_only" in op:
                    eq = op["eq_only"]
                    lines.append(f"  - CN 纯股票分仓归因：CAGR `{eq['cagr_pct']:+.2%}` / 超额 SR `{eq['excess_sharpe']:.2f}` / IR `{eq.get('information_ratio',0):+.2f}` vs 沪深300 `{o.get('bench_cagr_pct',0):+.2%}` | 分仓：`{json.dumps(op['sleeve'], ensure_ascii=False)}`")
                lines.append(f"  - 分年度：`{json.dumps(op['yearly'], ensure_ascii=False)}`")
        else:
            ic, iu = r["is_cny"], r["is_usd"]
            lines.append(f"### `{sid}` (US_PAPER + CN_PAPER 原生双账本联合)")
            lines.append(
                f"- **IS (70%, `{ic['start_time']}~{ic['end_time']}`)**：CNY CAGR `{ic['cagr_pct']:+.2%}` / 超额 SR **`{ic['excess_sharpe']:.2f}`** (50/50 `{ic['bench_excess_sharpe']:.2f}`) / 回撤 `-{ic['max_drawdown_pct']:.2%}` (降 `+{ic['dd_reduction_pct']:.0%}`) | USD 超额 SR `{iu['excess_sharpe']:.2f}` (50/50 `{iu['bench_excess_sharpe']:.2f}`) / 回撤降 `+{iu['dd_reduction_pct']:.0%}` | 中美相关性 `{ic['us_cn_daily_corr']:.3f}` | Gate A: `{'PASS' if r['ga'] else 'FAIL'}`"
            )
            if op:
                oc, ou = op["cny"], op["usd"]
                sc, su = op["stress_cny"], op["stress_usd"]
                nc, nu = op["no_int_cny"], op["no_int_usd"]
                ec, eu = op["ex_gold_cny"], op["ex_gold_usd"]
                verdict = "✅ 过路线 2 双本位硬线 -> 立即派发 pro Verifier 冷审" if op["passed"] else f"❌ 淘汰锁死 ({'; '.join(op['fails'])})"
                lines.append(
                    f"- **OOS (30% 单次锁死, `{oc['start_time']}~{oc['end_time']}`, 中美日相关性 `{oc['us_cn_daily_corr']:.3f}`)** -> **{verdict}**\n"
                    f"  - **CNY 本位**：CAGR `{oc['cagr_pct']:+.2%}` (rf `{oc['cash_only_cagr_pct']:+.2%}` / 50-50基准 `{oc['bench_cagr_pct']:+.2%}`) | **超额 SR `{oc['excess_sharpe']:.2f}`** (基准 `{oc['bench_excess_sharpe']:.2f}`) | 超额日 `t = {oc['excess_daily_t_stat']:.2f}` (总 `t = {oc['daily_t_stat']:.2f}`) | 回撤 `-{oc['max_drawdown_pct']:.2%}` vs `-{oc['bench_max_dd_pct']:.2%}` (降 `+{oc['dd_reduction_pct']:.0%}`)\n"
                    f"    - 红队[CNY]：2x成本 SR `{sc['excess_sharpe']:.2f}` | 0%息 SR `{nc['excess_sharpe']:.2f}` | 去黄金 SR `{ec['excess_sharpe']:.2f}` (超现金 `{ec['excess_over_cash_cagr_pct']:+.2%}`)\n"
                    f"  - **USD 本位**：CAGR `{ou['cagr_pct']:+.2%}` | **超额 SR `{ou['excess_sharpe']:.2f}`** (基准 `{ou['bench_excess_sharpe']:.2f}`) | 超额日 `t = {ou['excess_daily_t_stat']:.2f}` | 回撤 `-{ou['max_drawdown_pct']:.2%}` (降 `+{ou['dd_reduction_pct']:.0%}`) | 红队[USD]：2x成本 `{su['excess_sharpe']:.2f}` / 0%息 `{nu['excess_sharpe']:.2f}` / 去黄金 `{eu['excess_sharpe']:.2f}`\n"
                    f"  - 原生单账户明细：US 账本 OOS CAGR `{op['us_sleeve']['cagr_pct']:+.2%}` / SR `{op['us_sleeve']['excess_sharpe']:.2f}` / DD `-{op['us_sleeve']['max_drawdown_pct']:.2%}` | CN 账本 OOS CAGR `{op['cn_sleeve']['cagr_pct']:+.2%}` / SR `{op['cn_sleeve']['excess_sharpe']:.2f}` / DD `-{op['cn_sleeve']['max_drawdown_pct']:.2%}`\n"
                    f"  - 分年度[CNY]：`{json.dumps(oc['yearly'], ensure_ascii=False)}`"
                )
        lines.append("")

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_20_route2_audit.md").write_text(md, encoding="utf-8")
    (ROOT_DIR / "reports" / "batch_20_route2_results.json").write_text(
        json.dumps({"updated_at_utc8": now_utc8_iso(), "results": [{k: v for k, v in r.items() if k != "spec"} | {"strategy_id": r["spec"].strategy_id} for r in results_out]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
