"""Run Batch 18 (Plan B — Institutional Dual-Track Allocation Verification for CN_PAPER & US_PAPER).

Tests EXACTLY 2 virgin-OOS core allocation portfolios under the Plan B Dual-Track Institutional Bar:
1. CN_PAPER: `cn_pit_qval_bond_gold_wide_qtr_v16` (ZERO-TWEAK Batch 16 strategy on 185 stocks incl. 22 delisted)
2. US_PAPER: `us_22y_lowcost_core_bond_gold_v18` (22y pure-ETF zero-tech-concentration permanent core + TNX shock guard)

Strict Protocol:
1. Full-chain zero-lookahead truncation verification (OHLCV + PIT + macro truncated to IS cutoff).
2. Plan B Gate A on 70% IS ONLY:
   - excess_daily_t_stat > 2.20
   - excess_sharpe > 0.70 and excess_sharpe > bench_excess_sharpe
   - dd_reduction_pct >= 0.35
   - excess_over_cash_cagr_pct > 0
3. Single-Shot 30% OOS ONLY for Plan B Gate-A passers; permanently locked in reports/oos_lock_ledger.json.
4. Plan B Gate B (OOS + Mandatory 5-Axis Red-Team Stress):
   - OOS excess_sharpe >= 0.80 and excess_sharpe > bench_excess_sharpe
   - OOS excess_over_cash_cagr_pct > 0 and dd_reduction_pct >= 0.35
   - +50% / 2x slippage stress excess_sharpe >= 0.75
   - 0% cash-interest vs full rf excess_sharpe >= 0.75
   - Ex-Gold (GLD / 518880.SH zeroed) excess_over_cash_cagr_pct > 0
   - Transparent per-year breakdown + Passive counterfactual & CN Equity-Only sleeve attribution!
5. Any Plan B Gate-B passer is flagged for mandatory independent read-only `pro` Verifier cold review.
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
from desk.models import now_utc8_iso  # noqa: E402
from scripts.run_batch_12_portfolio import _timeline_of, _truncate_macro  # noqa: E402
from scripts.run_batch_15_cn_wide import load_cn_wide_universe  # noqa: E402
from scripts.run_batch_16_cn_wide_port import (  # noqa: E402
    _build_passive_bond_gold_weights,
    _load_cn_defensive_etfs,
    _sleeve_allocation_summary,
    _yearly_nav_breakdown,
)
from scripts.run_batch_17_us_22y import (  # noqa: E402
    _build_passive_weights,
    _yearly_us_nav_breakdown,
    load_us_22y_dataset,
)
from strategies.research_batch_12_portfolio import (  # noqa: E402
    build_cn_causal_rate_series,
    build_us_causal_rate_series,
    verify_causal_weights,
)
from strategies.research_batch_18_plan_b import (  # noqa: E402
    SPEC_CN_QVAL_BG_WIDE_QTR_V16,
    SPEC_US_22Y_CORE_BOND_GOLD_V18,
    build_cn_qval_bond_gold_wide_qtr_weights,
    build_us_22y_lowcost_core_weights,
)


def _passes_plan_b_gate_a(res: dict[str, Any]) -> bool:
    return bool(
        res["excess_daily_t_stat"] > 2.20
        and res["excess_sharpe"] > 0.70
        and res["excess_sharpe"] > res.get("bench_excess_sharpe", 0.0)
        and res.get("dd_reduction_pct", 0.0) >= 0.35
        and res["excess_over_cash_cagr_pct"] > 0.0
    )


def _passes_plan_b_gate_b(
    oos_res: dict[str, Any],
    oos_stress: dict[str, Any],
    oos_no_int: dict[str, Any],
    oos_ex_gold: dict[str, Any],
) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if oos_res["excess_sharpe"] < 0.80:
        fails.append(f"oos_excess_sharpe={oos_res['excess_sharpe']:.2f}<0.80")
    if oos_res["excess_sharpe"] <= oos_res.get("bench_excess_sharpe", 0.0):
        fails.append(f"oos_sr={oos_res['excess_sharpe']:.2f}<=bench_sr={oos_res.get('bench_excess_sharpe',0):.2f}")
    if oos_res["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"oos_excess_cagr={oos_res['excess_over_cash_cagr_pct']:.4f}<=0")
    if oos_res.get("dd_reduction_pct", 0.0) < 0.35:
        fails.append(f"oos_dd_red={oos_res.get('dd_reduction_pct',0):.2%}<35%")
    if oos_stress["excess_sharpe"] < 0.75:
        fails.append(f"stress_sr={oos_stress['excess_sharpe']:.2f}<0.75")
    if oos_no_int["excess_sharpe"] < 0.75:
        fails.append(f"zero_int_sr={oos_no_int['excess_sharpe']:.2f}<0.75")
    if oos_ex_gold["excess_over_cash_cagr_pct"] <= 0.0:
        fails.append(f"ex_gold_excess_cagr={oos_ex_gold['excess_over_cash_cagr_pct']:.4f}<=0")
    return len(fails) == 0, fails


def main() -> int:
    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    report_entries: list[dict[str, Any]] = []

    # =========================================================================
    # 1. CN_PAPER Candidate: `cn_pit_qval_bond_gold_wide_qtr_v16` (ZERO-TWEAK!)
    # =========================================================================
    print("=== [1/2] CN_PAPER Candidate: cn_pit_qval_bond_gold_wide_qtr_v16 (ZERO-TWEAK) ===", flush=True)
    cn_stocks, _hs300, cn_clusters, cn_is_etf, meta_by_sym, cn_pit_df = load_cn_wide_universe()
    def_etfs, def_is_etf, def_clusters = _load_cn_defensive_etfs()
    cn_bond_yield_df = pd.read_csv(ROOT_DIR / "data" / "factors" / "cn_bond_us_yield_1d.csv")

    cn_all = {**cn_stocks, **def_etfs}
    cn_etf_map = {**cn_is_etf, **def_is_etf}
    cn_cl_map = {**cn_clusters, **def_clusters}
    stock_sym_set = set(cn_stocks.keys())

    cn_in, cn_oos = _split_frames_chronological(cn_all, 0.70)
    cn_st_in = {k: v for k, v in cn_in.items() if k in stock_sym_set}
    cn_def_in = {k: v for k, v in cn_in.items() if k in def_etfs}
    cn_def_oos = {k: v for k, v in cn_oos.items() if k in def_etfs}

    cn_cutoff = (
        pd.Timestamp(max(df["timestamp"].max() for df in cn_in.values() if not df.empty))
        .tz_convert("Asia/Shanghai")
        .strftime("%Y-%m-%d")
    )
    cn_pit_is = truncate_pit_table(cn_pit_df, cn_cutoff)
    cn_bond_is = _truncate_macro(cn_bond_yield_df, cn_cutoff)

    cn_tl_full, cn_tl_in, cn_tl_oos = _timeline_of(cn_all), _timeline_of(cn_in), _timeline_of(cn_oos)
    cn_cash_full, cn_rf_full = build_cn_causal_rate_series(cn_tl_full, cn_bond_yield_df)
    cn_cash_is_only, cn_rf_is_only = build_cn_causal_rate_series(cn_tl_in, cn_bond_is)
    assert float((cn_cash_full.reindex(cn_tl_in) - cn_cash_is_only).abs().max()) <= 1e-12
    assert float((cn_rf_full.reindex(cn_tl_in) - cn_rf_is_only).abs().max()) <= 1e-12
    cn_cash_in, cn_rf_in = cn_cash_full.reindex(cn_tl_in), cn_rf_full.reindex(cn_tl_in)
    cn_cash_oos, cn_rf_oos = cn_cash_full.reindex(cn_tl_oos), cn_rf_full.reindex(cn_tl_oos)

    w_cn_full = build_cn_qval_bond_gold_wide_qtr_weights(cn_stocks, def_etfs, cn_pit_df, cn_cl_map)
    w_cn_is = build_cn_qval_bond_gold_wide_qtr_weights(cn_st_in, cn_def_in, cn_pit_is, cn_cl_map)
    verify_causal_weights(w_cn_full, w_cn_is)
    print("  CN zero-lookahead truncation check PASSED.", flush=True)

    cn_spec = SPEC_CN_QVAL_BG_WIDE_QTR_V16
    cn_rb = int(cn_spec.params["rebal_days"])
    cn_dt = float(cn_spec.params["drift_threshold"])
    cn_mw = float(cn_spec.params["max_single_w"])

    cn_is_res = simulate_weight_rebalance_split(
        cn_in, w_cn_full, market="CN", split_name="CN_IS_70",
        is_etf_map=cn_etf_map, rebalance_every_n_days=cn_rb, benchmark_symbol="510300.SH",
        cash_rate_series=cn_cash_in, rf_rate_series=cn_rf_in, max_single_weight=cn_mw, drift_threshold=cn_dt,
    )
    cn_is_no_int = simulate_weight_rebalance_split(
        cn_in, w_cn_full, market="CN", split_name="CN_IS_70_NO_INT",
        is_etf_map=cn_etf_map, rebalance_every_n_days=cn_rb, benchmark_symbol="510300.SH",
        cash_rate_series=None, rf_rate_series=cn_rf_in, max_single_weight=cn_mw, drift_threshold=cn_dt,
    )
    cn_ga = _passes_plan_b_gate_a(cn_is_res)
    print(
        f"  CN IS: CAGR={cn_is_res['cagr_pct']:+.2%}, ex_SR={cn_is_res['excess_sharpe']:.2f} "
        f"(300={cn_is_res.get('bench_excess_sharpe',0):.2f}), ex_t={cn_is_res['excess_daily_t_stat']:.2f}, "
        f"dd=-{cn_is_res['max_drawdown_pct']:.2%} (red={cn_is_res.get('dd_reduction_pct',0):.0%}), PlanB_GateA={cn_ga}",
        flush=True,
    )

    cn_oos_pack = None
    if cn_ga:
        if cn_spec.strategy_id in ledger:
            raise RuntimeError(f"OOS_LOCK_VIOLATION: {cn_spec.strategy_id} already locked!")
        print("  >>> Running CN SINGLE-SHOT 30% OOS + 5-Axis Red-Team...", flush=True)
        w_bg = _build_passive_bond_gold_weights(def_etfs)
        bg_oos = simulate_weight_rebalance_split(
            cn_def_oos, w_bg, market="CN", split_name="CN_PASSIVE_BG_OOS",
            is_etf_map=def_is_etf, rebalance_every_n_days=60, benchmark_symbol="510300.SH",
            cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos, max_single_weight=0.35, drift_threshold=0.05,
        )
        cn_oos_res = simulate_weight_rebalance_split(
            cn_oos, w_cn_full, market="CN", split_name="CN_OOS_30",
            is_etf_map=cn_etf_map, rebalance_every_n_days=cn_rb, benchmark_symbol="510300.SH",
            cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos, max_single_weight=cn_mw, drift_threshold=cn_dt,
        )
        cn_oos_stress = simulate_weight_rebalance_split(
            cn_oos, w_cn_full, market="CN", split_name="CN_OOS_30_2X_SLIP",
            is_etf_map=cn_etf_map, rebalance_every_n_days=cn_rb, cn_slippage_bps=10.0, benchmark_symbol="510300.SH",
            cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos, max_single_weight=cn_mw, drift_threshold=cn_dt,
        )
        cn_oos_no_int = simulate_weight_rebalance_split(
            cn_oos, w_cn_full, market="CN", split_name="CN_OOS_30_NO_INT",
            is_etf_map=cn_etf_map, rebalance_every_n_days=cn_rb, benchmark_symbol="510300.SH",
            cash_rate_series=None, rf_rate_series=cn_rf_oos, max_single_weight=cn_mw, drift_threshold=cn_dt,
        )
        w_cn_ex_gold = w_cn_full.copy()
        if "518880.SH" in w_cn_ex_gold.columns:
            w_cn_ex_gold["518880.SH"] = 0.0
        cn_oos_ex_gold = simulate_weight_rebalance_split(
            cn_oos, w_cn_ex_gold, market="CN", split_name="CN_OOS_30_EX_GOLD",
            is_etf_map=cn_etf_map, rebalance_every_n_days=cn_rb, benchmark_symbol="510300.SH",
            cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos, max_single_weight=cn_mw, drift_threshold=cn_dt,
        )
        w_cn_eq = w_cn_full.copy()
        for ds in ("511010.SH", "511260.SH", "518880.SH", "510300.SH"):
            if ds in w_cn_eq.columns:
                w_cn_eq[ds] = 0.0
        rs = w_cn_eq.sum(axis=1)
        w_cn_eq_norm = w_cn_eq.div(rs.replace(0.0, np.nan), axis=0).fillna(0.0) * 0.96
        cn_oos_eq_only = simulate_weight_rebalance_split(
            cn_oos, w_cn_eq_norm, market="CN", split_name="CN_OOS_30_EQ_ONLY",
            is_etf_map=cn_etf_map, rebalance_every_n_days=cn_rb, benchmark_symbol="510300.SH",
            cash_rate_series=cn_cash_oos, rf_rate_series=cn_rf_oos, max_single_weight=0.35, drift_threshold=cn_dt,
        )
        cn_yearly = _yearly_nav_breakdown(cn_oos, w_cn_full, cn_etf_map, cn_rb, cn_dt, cn_cash_oos, cn_rf_oos)
        cn_sleeve = _sleeve_allocation_summary(w_cn_full.reindex(cn_tl_oos).fillna(0.0), stock_sym_set, meta_by_sym)

        cn_pass_b, cn_fails = _passes_plan_b_gate_b(cn_oos_res, cn_oos_stress, cn_oos_no_int, cn_oos_ex_gold)
        ledger[cn_spec.strategy_id] = {
            "params_hash": _params_hash(cn_spec.params),
            "track": "PLAN_B_ALLOCATION",
            "passed_oos_t3": bool(cn_oos_res["excess_daily_t_stat"] > 3.0),
            "passed_oos_plan_b": cn_pass_b,
            "plan_b_fails": cn_fails,
            "oos_t_stat": cn_oos_res["excess_daily_t_stat"],
            "oos_raw_daily_t_stat": cn_oos_res["daily_t_stat"],
            "oos_excess_sharpe": cn_oos_res["excess_sharpe"],
            "oos_cagr_pct": cn_oos_res["cagr_pct"],
            "oos_max_dd_pct": cn_oos_res["max_drawdown_pct"],
            "oos_stress_excess_sr": cn_oos_stress["excess_sharpe"],
            "oos_zero_int_excess_sr": cn_oos_no_int["excess_sharpe"],
            "oos_ex_gold_excess_sr": cn_oos_ex_gold["excess_sharpe"],
            "oos_eq_only_cagr_pct": cn_oos_eq_only["cagr_pct"],
            "oos_trades": cn_oos_res["rebalance_count"],
            "tested_at": pd.Timestamp.now("UTC").isoformat(),
        }
        cn_oos_pack = {
            "res": cn_oos_res,
            "stress": cn_oos_stress,
            "no_int": cn_oos_no_int,
            "ex_gold": cn_oos_ex_gold,
            "extra": {"eq_only": cn_oos_eq_only, "passive_bg": bg_oos, "sleeve": cn_sleeve},
            "yearly": cn_yearly,
            "passed_plan_b": cn_pass_b,
            "fails": cn_fails,
        }
        print(
            f"  >>> CN OOS: CAGR={cn_oos_res['cagr_pct']:+.2%}, ex_SR={cn_oos_res['excess_sharpe']:.2f} "
            f"(300={cn_oos_res.get('bench_excess_sharpe',0):.2f}), ex_t={cn_oos_res['excess_daily_t_stat']:.2f}, "
            f"dd=-{cn_oos_res['max_drawdown_pct']:.2%} (red={cn_oos_res.get('dd_reduction_pct',0):.0%}), "
            f"Stress_SR={cn_oos_stress['excess_sharpe']:.2f}, 0%Int_SR={cn_oos_no_int['excess_sharpe']:.2f}, "
            f"ExGold_SR={cn_oos_ex_gold['excess_sharpe']:.2f}, EqOnly_CAGR={cn_oos_eq_only['cagr_pct']:+.2%} "
            f"(300={cn_oos_res.get('bench_cagr_pct',0):+.2%}), PlanB_PASS={cn_pass_b}, fails={cn_fails}",
            flush=True,
        )

    report_entries.append(
        {"market": "CN", "spec": cn_spec, "is_res": cn_is_res, "is_no_int": cn_is_no_int, "passed_ga": cn_ga, "oos_pack": cn_oos_pack}
    )

    # =========================================================================
    # 2. US_PAPER Candidate: `us_22y_lowcost_core_bond_gold_v18` (22Y Pure ETF)
    # =========================================================================
    print("\n=== [2/2] US_PAPER Candidate: us_22y_lowcost_core_bond_gold_v18 (22Y Pure ETF) ===", flush=True)
    us_frames, us_is_etf, us_macro = load_us_22y_dataset()
    us_in, us_oos = _split_frames_chronological(us_frames, 0.70)
    us_cutoff = (
        pd.Timestamp(max(df["timestamp"].max() for df in us_in.values() if not df.empty))
        .tz_convert("America/New_York")
        .strftime("%Y-%m-%d")
    )
    us_macro_is = _truncate_macro(us_macro, us_cutoff)

    us_tl_full, us_tl_in, us_tl_oos = _timeline_of(us_frames), _timeline_of(us_in), _timeline_of(us_oos)
    us_cash_full, us_rf_full = build_us_causal_rate_series(us_tl_full, us_macro)
    us_cash_is_only, us_rf_is_only = build_us_causal_rate_series(us_tl_in, us_macro_is)
    assert float((us_cash_full.reindex(us_tl_in) - us_cash_is_only).abs().max()) <= 1e-12
    assert float((us_rf_full.reindex(us_tl_in) - us_rf_is_only).abs().max()) <= 1e-12
    us_cash_in, us_rf_in = us_cash_full.reindex(us_tl_in), us_rf_full.reindex(us_tl_in)
    us_cash_oos, us_rf_oos = us_cash_full.reindex(us_tl_oos), us_rf_full.reindex(us_tl_oos)

    us_spec = SPEC_US_22Y_CORE_BOND_GOLD_V18
    us_rb = int(us_spec.params["rebal_days"])
    us_dt = float(us_spec.params["drift_threshold"])
    us_mw = float(us_spec.params["max_single_w"])

    w_us_full = build_us_22y_lowcost_core_weights(us_frames, us_macro, tnx_shock_thresh=float(us_spec.params["tnx_shock_thresh"]))
    w_us_is = build_us_22y_lowcost_core_weights(us_in, us_macro_is, tnx_shock_thresh=float(us_spec.params["tnx_shock_thresh"]))
    verify_causal_weights(w_us_full, w_us_is)
    print("  US zero-lookahead truncation check PASSED.", flush=True)

    us_is_res = simulate_weight_rebalance_split(
        us_in, w_us_full, market="US", split_name="US_IS_70",
        is_etf_map=us_is_etf, rebalance_every_n_days=us_rb, benchmark_symbol="SPY",
        cash_rate_series=us_cash_in, rf_rate_series=us_rf_in, max_single_weight=us_mw, drift_threshold=us_dt,
    )
    us_is_no_int = simulate_weight_rebalance_split(
        us_in, w_us_full, market="US", split_name="US_IS_70_NO_INT",
        is_etf_map=us_is_etf, rebalance_every_n_days=us_rb, benchmark_symbol="SPY",
        cash_rate_series=None, rf_rate_series=us_rf_in, max_single_weight=us_mw, drift_threshold=us_dt,
    )
    us_ga = _passes_plan_b_gate_a(us_is_res)
    with is_ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "tested_at": pd.Timestamp.now("UTC").isoformat(),
                    "strategy_id": us_spec.strategy_id,
                    "market": "US",
                    "params_hash": _params_hash(us_spec.params),
                    "mode": "PLAN_B_US22Y_GATE_A",
                    "cagr_pct": us_is_res["cagr_pct"],
                    "excess_sharpe": us_is_res["excess_sharpe"],
                    "excess_daily_t_stat": us_is_res["excess_daily_t_stat"],
                    "daily_t_stat": us_is_res["daily_t_stat"],
                    "max_drawdown_pct": us_is_res["max_drawdown_pct"],
                    "passed_gate_a": us_ga,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    print(
        f"  US IS: CAGR={us_is_res['cagr_pct']:+.2%}, ex_SR={us_is_res['excess_sharpe']:.2f} "
        f"(SPY={us_is_res.get('bench_excess_sharpe',0):.2f}), ex_t={us_is_res['excess_daily_t_stat']:.2f}, "
        f"dd=-{us_is_res['max_drawdown_pct']:.2%} (red={us_is_res.get('dd_reduction_pct',0):.0%}), "
        f"cost={us_is_res['ann_cost_bps']:.1f}bps, PlanB_GateA={us_ga}",
        flush=True,
    )

    us_oos_pack = None
    if us_ga:
        if us_spec.strategy_id in ledger:
            raise RuntimeError(f"OOS_LOCK_VIOLATION: {us_spec.strategy_id} already locked!")
        print("  >>> Running US SINGLE-SHOT 30% OOS (~6.6y, incl. 2022) + 5-Axis Red-Team...", flush=True)
        w_p503020 = _build_passive_weights(us_tl_full, sorted(us_frames.keys()), {"SPY": 0.35, "DIA": 0.15, "IEF": 0.30, "GLD": 0.20})
        p503020_oos = simulate_weight_rebalance_split(
            us_oos, w_p503020, market="US", split_name="US_PASSIVE_503020_OOS",
            is_etf_map=us_is_etf, rebalance_every_n_days=60, benchmark_symbol="SPY",
            cash_rate_series=us_cash_oos, rf_rate_series=us_rf_oos, max_single_weight=0.35, drift_threshold=0.05,
        )
        us_oos_res = simulate_weight_rebalance_split(
            us_oos, w_us_full, market="US", split_name="US_OOS_30",
            is_etf_map=us_is_etf, rebalance_every_n_days=us_rb, benchmark_symbol="SPY",
            cash_rate_series=us_cash_oos, rf_rate_series=us_rf_oos, max_single_weight=us_mw, drift_threshold=us_dt,
        )
        us_oos_stress = simulate_weight_rebalance_split(
            us_oos, w_us_full, market="US", split_name="US_OOS_30_15BPS",
            is_etf_map=us_is_etf, rebalance_every_n_days=us_rb, us_side_bps=15.0, benchmark_symbol="SPY",
            cash_rate_series=us_cash_oos, rf_rate_series=us_rf_oos, max_single_weight=us_mw, drift_threshold=us_dt,
        )
        us_oos_no_int = simulate_weight_rebalance_split(
            us_oos, w_us_full, market="US", split_name="US_OOS_30_NO_INT",
            is_etf_map=us_is_etf, rebalance_every_n_days=us_rb, benchmark_symbol="SPY",
            cash_rate_series=None, rf_rate_series=us_rf_oos, max_single_weight=us_mw, drift_threshold=us_dt,
        )
        w_us_ex_gold = w_us_full.copy()
        if "GLD" in w_us_ex_gold.columns:
            w_us_ex_gold["GLD"] = 0.0
        us_oos_ex_gold = simulate_weight_rebalance_split(
            us_oos, w_us_ex_gold, market="US", split_name="US_OOS_30_EX_GOLD",
            is_etf_map=us_is_etf, rebalance_every_n_days=us_rb, benchmark_symbol="SPY",
            cash_rate_series=us_cash_oos, rf_rate_series=us_rf_oos, max_single_weight=us_mw, drift_threshold=us_dt,
        )
        us_yearly = _yearly_us_nav_breakdown(us_oos, w_us_full, us_is_etf, us_rb, us_dt, us_cash_oos, us_rf_oos)

        us_pass_b, us_fails = _passes_plan_b_gate_b(us_oos_res, us_oos_stress, us_oos_no_int, us_oos_ex_gold)
        ledger[us_spec.strategy_id] = {
            "params_hash": _params_hash(us_spec.params),
            "track": "PLAN_B_ALLOCATION",
            "passed_oos_t3": bool(us_oos_res["excess_daily_t_stat"] > 3.0),
            "passed_oos_plan_b": us_pass_b,
            "plan_b_fails": us_fails,
            "oos_t_stat": us_oos_res["excess_daily_t_stat"],
            "oos_raw_daily_t_stat": us_oos_res["daily_t_stat"],
            "oos_excess_sharpe": us_oos_res["excess_sharpe"],
            "oos_cagr_pct": us_oos_res["cagr_pct"],
            "oos_max_dd_pct": us_oos_res["max_drawdown_pct"],
            "oos_stress_excess_sr": us_oos_stress["excess_sharpe"],
            "oos_zero_int_excess_sr": us_oos_no_int["excess_sharpe"],
            "oos_ex_gold_excess_sr": us_oos_ex_gold["excess_sharpe"],
            "oos_trades": us_oos_res["rebalance_count"],
            "tested_at": pd.Timestamp.now("UTC").isoformat(),
        }
        us_oos_pack = {
            "res": us_oos_res,
            "stress": us_oos_stress,
            "no_int": us_oos_no_int,
            "ex_gold": us_oos_ex_gold,
            "extra": {"passive_503020": p503020_oos},
            "yearly": us_yearly,
            "passed_plan_b": us_pass_b,
            "fails": us_fails,
        }
        print(
            f"  >>> US OOS: CAGR={us_oos_res['cagr_pct']:+.2%}, ex_SR={us_oos_res['excess_sharpe']:.2f} "
            f"(SPY={us_oos_res.get('bench_excess_sharpe',0):.2f}), ex_t={us_oos_res['excess_daily_t_stat']:.2f}, "
            f"dd=-{us_oos_res['max_drawdown_pct']:.2%} (red={us_oos_res.get('dd_reduction_pct',0):.0%}), "
            f"Stress_SR={us_oos_stress['excess_sharpe']:.2f}, 0%Int_SR={us_oos_no_int['excess_sharpe']:.2f}, "
            f"ExGold_SR={us_oos_ex_gold['excess_sharpe']:.2f}, Passive503020_SR={p503020_oos['excess_sharpe']:.2f}, "
            f"PlanB_PASS={us_pass_b}, fails={us_fails}",
            flush=True,
        )

    report_entries.append(
        {"market": "US", "spec": us_spec, "is_res": us_is_res, "is_no_int": us_is_no_int, "passed_ga": us_ga, "oos_pack": us_oos_pack}
    )

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    ga_cnt = sum(1 for e in report_entries if e["passed_ga"])
    pb_cnt = sum(1 for e in report_entries if e["oos_pack"] and e["oos_pack"]["passed_plan_b"])
    t3_cnt = sum(1 for e in report_entries if e["oos_pack"] and e["oos_pack"]["res"]["excess_daily_t_stat"] > 3.0)

    lines = [
        f"[TEST SUMMARY] 本次共测试方案 B 低换手配置核心策略: {len(report_entries)} (CN 185股零微调 1 + US 22年纯ETF 1) | 通过方案 B Gate A: {ga_cnt} | 通过方案 B 30% OOS + 红队压测: {pb_cnt} (其中同时超 t>3.0: {t3_cnt})",
        "",
        f"# Research Batch 18 (Plan B) · 中美双核心低换手配置组合单次 OOS 与五维红队审计报告 ({now_utc8_iso()})",
        "",
        "- **方案 B 双轨机构验收口径（仅用于低换手资产配置组合；事件/波段策略仍严守 `t > 3.0`）**：",
        "  - Gate A (70% IS)：扣息超额日 `t > 2.20`、超额 Sharpe `> 0.70` 且胜同期基准、回撤缩减 `>= 35%`、跑赢纯现金、全链路零未来校验通过。",
        "  - Gate B (单次 30% OOS 锁死 + 红队压测)：OOS 超额 Sharpe `>= 0.80` 且胜同期基准、跑赢纯现金、回撤缩减 `>= 35%`、+50%/2x滑点超额 Sharpe `>= 0.75`、0%现金息扣 `rf` 超额 Sharpe `>= 0.75`、去黄金后仍跑赢现金。",
        "  - 终极门槛：任何过线策略必须经独立只读 `pro` 档位 `quant_verifier` 冷审出具 `[ACCEPTED]`，方可进入 2 周实时 Paper。",
        "",
        "## Gate A · 70% 样本内表现",
        "",
        "| 策略 ID | 市场 | IS 跨度 | IS CAGR (0%息) | 超额 Sharpe (基准) | 超额日 `t` | 回撤 (基准 / 缩减) | 年成本(bps) | Gate A |",
        "|---|---|---|---:|---|---:|---|---:|---|",
    ]
    for e in report_entries:
        s, ir, ni = e["spec"], e["is_res"], e["is_no_int"]
        span = f"{ir['start_time'][:10]}~{ir['end_time'][:10]}"
        flag = "✅ 晋级 OOS" if e["passed_ga"] else "❌ IS 淘汰"
        lines.append(
            f"| `{s.strategy_id}` | {e['market']} | {span} | {ir['cagr_pct']:+.2%} ({ni['cagr_pct']:+.2%}) | "
            f"**{ir['excess_sharpe']:.2f}** ({ir.get('bench_excess_sharpe',0):.2f}) | {ir['excess_daily_t_stat']:.2f} | "
            f"-{ir['max_drawdown_pct']:.2%} (-{ir.get('bench_max_dd_pct',0):.2%} / +{ir.get('dd_reduction_pct',0):.0%}) | "
            f"{ir['ann_cost_bps']:.1f} | {flag} |"
        )

    lines.extend(
        [
            "",
            "## Gate B · 单次 30% OOS 锁死 + 五维红队压测",
            "",
            "| 策略 ID | OOS 跨度 | OOS CAGR (0%息) | 纯现金 | **超额 Sharpe** (基准) | 超额日 `t` (总 `t`) | 回撤 (基准 / 缩减) | 压力成本 SR | 0%息 SR | 去黄金 SR (超现金CAGR) | 裁决 |",
            "|---|---|---:|---:|---|---|---|---:|---:|---|---|",
        ]
    )
    for e in report_entries:
        op = e["oos_pack"]
        if op is None:
            continue
        ores, ostr, oni, oeg = op["res"], op["stress"], op["no_int"], op["ex_gold"]
        span = f"{ores['start_time'][:10]}~{ores['end_time'][:10]}"
        verdict = "✅ 过方案 B OOS(立即送 pro Verifier 冷审)" if op["passed_plan_b"] else f"❌ 淘汰锁死 ({'; '.join(op['fails'])})"
        lines.append(
            f"| `{e['spec'].strategy_id}` | {span} | {ores['cagr_pct']:+.2%} ({oni['cagr_pct']:+.2%}) | "
            f"{ores['cash_only_cagr_pct']:+.2%} | **{ores['excess_sharpe']:.2f}** ({ores.get('bench_excess_sharpe',0):.2f}) | "
            f"{ores['excess_daily_t_stat']:.2f} ({ores['daily_t_stat']:.2f}) | "
            f"-{ores['max_drawdown_pct']:.2%} (-{ores.get('bench_max_dd_pct',0):.2%} / +{ores.get('dd_reduction_pct',0):.0%}) | "
            f"{ostr['excess_sharpe']:.2f} ({ostr['ann_cost_bps']:.1f}bps) | {oni['excess_sharpe']:.2f} | "
            f"{oeg['excess_sharpe']:.2f} ({oeg['excess_over_cash_cagr_pct']:+.2%}) | {verdict} |"
        )
        if e["market"] == "CN":
            eqo = op["extra"]["eq_only"]
            pbg = op["extra"]["passive_bg"]
            lines.append(
                f"  - CN 归因核验：纯股票分仓 OOS CAGR `{eqo['cagr_pct']:+.2%}` / 超额 SR `{eqo['excess_sharpe']:.2f}` / IR `{eqo.get('information_ratio',0):+.2f}`"
                f" vs 沪深300 `{ores.get('bench_cagr_pct',0):+.2%}` | 被动债金对照 CAGR `{pbg['cagr_pct']:+.2%}` / SR `{pbg['excess_sharpe']:.2f}`"
            )
            lines.append(f"  - CN 分仓与退市参与：`{json.dumps(op['extra']['sleeve'], ensure_ascii=False)}`")
        else:
            p50 = op["extra"]["passive_503020"]
            lines.append(
                f"  - US 被动 50/30/20 OOS 对照：CAGR `{p50['cagr_pct']:+.2%}` / 超额 SR `{p50['excess_sharpe']:.2f}` / 回撤 `-{p50['max_drawdown_pct']:.2%}`"
            )
        lines.append(f"  - OOS 分年度拆解 (`{e['spec'].strategy_id}`): `{json.dumps(op['yearly'], ensure_ascii=False)}`")

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_18_plan_b_audit.md").write_text(md, encoding="utf-8")

    payload = {
        "updated_at_utc8": now_utc8_iso(),
        "entries": [
            {
                "market": e["market"],
                "strategy_id": e["spec"].strategy_id,
                "params": e["spec"].params,
                "passed_ga": e["passed_ga"],
                "is": e["is_res"],
                "is_no_int": e["is_no_int"],
                "oos": e["oos_pack"],
            }
            for e in report_entries
        ],
    }
    (ROOT_DIR / "reports" / "batch_18_plan_b_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
