"""Run Batch 16: Wide 185-Stock CN (incl. 22 Delisted) PIT Multi-Factor + Bond/Gold Defensive Portfolios.

Strict Protocol:
1. Full-chain zero-lookahead truncation verification (all 185 stock OHLCV + defensive ETFs + Sina PIT table +
   CN bond yield macro table truncated strictly to IS cutoff `2023-01-05`, weights & rates recomputed from scratch).
2. Gate A on 70% IS ONLY (`excess_daily_t_stat > 3.0`, `daily_t_stat > 3.0`, `excess_period_t_stat > 2.0`,
   `excess_over_cash_cagr_pct > 0`, `max_drawdown_pct < 0.30`). Logs every trial to `reports/is_trial_ledger.jsonl`.
3. Single-shot 30% OOS ONLY for Gate-A passers; permanently locked in `reports/oos_lock_ledger.json`.
4. Mandatory 5-Axis Red-Team Stress Audit on every OOS run:
   - 2x slippage cost stress (`cn_slippage_bps=10.0`)
   - 0% cash-interest vs full `rf` stress (`cash_rate_series=None, rf_rate_series=rf_oos`)
   - Ex-Gold (`518880.SH` zeroed out) stress
   - Equity-only sleeve vs `510300.SH` attribution audit (verifies stock selection alpha isn't hiding behind bonds/gold)
   - Passive Bond+Gold (`35% 511010 + 30% 511260 + 20% 518880`) counterfactual benchmark.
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
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.fundamentals import truncate_pit_table  # noqa: E402
from desk.models import now_utc8_iso  # noqa: E402
from scripts.run_batch_12_portfolio import _passes_strict_bar, _timeline_of, _truncate_macro  # noqa: E402
from scripts.run_batch_15_cn_wide import load_cn_wide_universe  # noqa: E402
from strategies.research_batch_12_portfolio import build_cn_causal_rate_series, verify_causal_weights  # noqa: E402
from strategies.research_batch_16_cn_wide_port import (  # noqa: E402
    SPEC_CN_ALLWEATHER_CORE_V16,
    SPEC_CN_BREADTH_SWITCH_V16,
    SPEC_CN_QVAL_BG_WIDE_QTR_V16,
    SPEC_CN_QVAL_CY_RP_BI_V16,
    build_cn_allweather_core_weights,
    build_cn_breadth_regime_switch_weights,
    build_cn_qval_bond_gold_wide_qtr_weights,
    build_cn_qval_cashyield_rp_bi_weights,
)


def _load_cn_defensive_etfs() -> tuple[dict[str, pd.DataFrame], dict[str, bool], dict[str, str]]:
    etf_paths = {
        "510300.SH": ROOT_DIR / "data" / "raw" / "cn" / "1d" / "510300.SH.csv",
        "518880.SH": ROOT_DIR / "data" / "raw" / "cn" / "1d" / "518880.SH.csv",
        "511010.SH": ROOT_DIR / "data" / "factors" / "batch10" / "cn_bond_etfs" / "511010.SH.csv",
        "511260.SH": ROOT_DIR / "data" / "factors" / "batch10" / "cn_bond_etfs" / "511260.SH.csv",
    }
    frames: dict[str, pd.DataFrame] = {}
    is_etf: dict[str, bool] = {}
    clusters: dict[str, str] = {
        "510300.SH": "CN_BROAD",
        "518880.SH": "CN_GOLD",
        "511010.SH": "CN_BOND",
        "511260.SH": "CN_BOND",
    }
    for sym, path in etf_paths.items():
        frames[sym] = standardize_ohlcv(pd.read_csv(path), market="CN", timeframe="1d", symbol=sym)
        is_etf[sym] = True
    return frames, is_etf, clusters


def _build_passive_bond_gold_weights(def_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Strictly causal passive defensive counterfactual (no stock picking): 35% 511010 + 30% 511260 (once listed) + 20% 518880."""
    tl = _timeline_of(def_frames)
    b10_start = def_frames["511260.SH"]["timestamp"].min() if "511260.SH" in def_frames else pd.Timestamp.max.tz_localize("UTC")
    cols = sorted(def_frames.keys())
    rows = []
    for ts in tl:
        w = {"511010.SH": 0.35, "518880.SH": 0.20}
        if ts >= b10_start:
            w["511260.SH"] = 0.30
        rows.append(w)
    return pd.DataFrame(rows, index=tl, columns=cols).fillna(0.0)


def _yearly_nav_breakdown(
    frames: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    is_etf_map: dict[str, bool],
    rebal_days: int,
    drift_threshold: float,
    cash_rate: pd.Series,
    rf_rate: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Compute per-calendar-year CAGR & excess_daily_t by slicing OOS chronologically by calendar year (pure diagnostic)."""
    tl = _timeline_of(frames)
    years = sorted({ts.tz_convert("Asia/Shanghai").year for ts in tl})
    out: dict[str, dict[str, Any]] = {}
    for yr in years:
        sub_f = {}
        for sym, df in frames.items():
            yr_mask = pd.to_datetime(df["timestamp"]).dt.tz_convert("Asia/Shanghai").dt.year == yr
            sdf = df.loc[yr_mask].reset_index(drop=True)
            if len(sdf) >= 10:
                sub_f[sym] = sdf
        if not sub_f:
            continue
        res = simulate_weight_rebalance_split(
            sub_f,
            weights,
            market="CN",
            split_name=f"YR_{yr}",
            is_etf_map=is_etf_map,
            rebalance_every_n_days=rebal_days,
            benchmark_symbol="510300.SH",
            cash_rate_series=cash_rate,
            rf_rate_series=rf_rate,
            max_single_weight=0.35,
            drift_threshold=drift_threshold,
        )
        out[str(yr)] = {
            "days": res["days"],
            "total_ret_pct": round(res["total_return_pct"] * 100.0, 2),
            "bench_ret_pct": round(res.get("bench_total_return_pct", 0.0) * 100.0, 2),
            "excess_sharpe": res["excess_sharpe"],
            "excess_daily_t": res["excess_daily_t_stat"],
            "max_dd_pct": round(res["max_drawdown_pct"] * 100.0, 2),
        }
    return out


def _sleeve_allocation_summary(weights: pd.DataFrame, stock_syms: set[str], meta_by_sym: dict[str, dict[str, Any]]) -> dict[str, Any]:
    w = weights.copy()
    eq_cols = [c for c in w.columns if c in stock_syms]
    delist_cols = [c for c in eq_cols if meta_by_sym.get(c, {}).get("is_delisted")]
    b5 = float(w["511010.SH"].mean()) if "511010.SH" in w.columns else 0.0
    b10 = float(w["511260.SH"].mean()) if "511260.SH" in w.columns else 0.0
    gold = float(w["518880.SH"].mean()) if "518880.SH" in w.columns else 0.0
    eq_tot = float(w[eq_cols].sum(axis=1).mean()) if eq_cols else 0.0
    delist_days = int((w[delist_cols].sum(axis=1) > 0.0).sum()) if delist_cols else 0
    unique_eq = int((w[eq_cols].max(axis=0) > 0.0).sum()) if eq_cols else 0
    unique_delist = int((w[delist_cols].max(axis=0) > 0.0).sum()) if delist_cols else 0
    return {
        "avg_eq_w": round(eq_tot, 3),
        "avg_bond_w": round(b5 + b10, 3),
        "avg_gold_w": round(gold, 3),
        "unique_equities_held": unique_eq,
        "unique_delisted_held": unique_delist,
        "delisted_active_days": delist_days,
    }


def main() -> int:
    cn_stocks, _hs300_df, cn_clusters, cn_is_etf, meta_by_sym, cn_pit_df = load_cn_wide_universe()
    def_etfs, def_is_etf, def_clusters = _load_cn_defensive_etfs()
    cn_bond_yield_df = pd.read_csv(ROOT_DIR / "data" / "factors" / "cn_bond_us_yield_1d.csv")

    all_frames = {**cn_stocks, **def_etfs}
    all_is_etf = {**cn_is_etf, **def_is_etf}
    all_clusters = {**cn_clusters, **def_clusters}
    stock_sym_set = set(cn_stocks.keys())
    delisted_cnt = sum(1 for v in meta_by_sym.values() if v.get("is_delisted"))
    cluster_cnt = len(set(v["correlation_cluster"] for v in meta_by_sym.values()))

    print(
        f"Loaded Batch 16 Universe: {len(cn_stocks)} CN equities (delisted={delisted_cnt}, clusters={cluster_cnt}) "
        f"+ {len(def_etfs)} defensive/bench ETFs | PIT rows={len(cn_pit_df)}",
        flush=True,
    )

    # Exact chronological 70/30 split across entire combined universe
    all_in, all_oos = _split_frames_chronological(all_frames, 0.70)
    st_in = {k: v for k, v in all_in.items() if k in stock_sym_set}
    def_in = {k: v for k, v in all_in.items() if k in def_etfs}

    cn_is_cutoff = (
        pd.Timestamp(max(df["timestamp"].max() for df in all_in.values() if not df.empty))
        .tz_convert("Asia/Shanghai")
        .strftime("%Y-%m-%d")
    )
    cn_pit_is = truncate_pit_table(cn_pit_df, cn_is_cutoff)
    cn_bond_is = _truncate_macro(cn_bond_yield_df, cn_is_cutoff)
    print(f"Chronological 70% IS cutoff = {cn_is_cutoff} | PIT <= cutoff: {len(cn_pit_is)} rows", flush=True)

    # Strictly causal T-1 CN cash interest (cn_2y_lag1 - 50 bps) & higher rf benchmark (cn_2y_lag1 - 30 bps)
    tl_full = _timeline_of(all_frames)
    tl_in = _timeline_of(all_in)
    tl_oos = _timeline_of(all_oos)

    cash_full, rf_full = build_cn_causal_rate_series(tl_full, cn_bond_yield_df)
    cash_is_only, rf_is_only = build_cn_causal_rate_series(tl_in, cn_bond_is)
    assert float((cash_full.reindex(tl_in) - cash_is_only).abs().max()) <= 1e-12, "CN cash rate lookahead!"
    assert float((rf_full.reindex(tl_in) - rf_is_only).abs().max()) <= 1e-12, "CN rf rate lookahead!"

    cash_in = cash_full.reindex(tl_in)
    rf_in = rf_full.reindex(tl_in)
    cash_oos = cash_full.reindex(tl_oos)
    rf_oos = rf_full.reindex(tl_oos)

    configs = [
        (
            SPEC_CN_QVAL_BG_WIDE_QTR_V16,
            lambda st, df_e, pit: build_cn_qval_bond_gold_wide_qtr_weights(st, df_e, pit, all_clusters),
        ),
        (
            SPEC_CN_QVAL_CY_RP_BI_V16,
            lambda st, df_e, pit: build_cn_qval_cashyield_rp_bi_weights(st, df_e, pit, all_clusters),
        ),
        (
            SPEC_CN_ALLWEATHER_CORE_V16,
            lambda st, df_e, pit: build_cn_allweather_core_weights(st, df_e, pit, all_clusters),
        ),
        (
            SPEC_CN_BREADTH_SWITCH_V16,
            lambda st, df_e, pit: build_cn_breadth_regime_switch_weights(st, df_e, pit, all_clusters),
        ),
    ]

    # Passive Bond+Gold counterfactual benchmark (zero stock picking)
    w_passive_bg = _build_passive_bond_gold_weights(def_etfs)
    bg_is = simulate_weight_rebalance_split(
        def_in,
        w_passive_bg,
        market="CN",
        split_name="PASSIVE_BG_IS",
        is_etf_map=def_is_etf,
        rebalance_every_n_days=60,
        benchmark_symbol="510300.SH",
        cash_rate_series=cash_in,
        rf_rate_series=rf_in,
        max_single_weight=0.35,
        drift_threshold=0.05,
    )
    print(
        f"[Baseline Passive Bond+Gold IS] CAGR={bg_is['cagr_pct']:+.2%}, ex_SR={bg_is['excess_sharpe']:.2f}, "
        f"ex_daily_t={bg_is['excess_daily_t_stat']:.2f}, max_dd=-{bg_is['max_drawdown_pct']:.2%}",
        flush=True,
    )

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    bg_oos_cache = None
    results = []
    for spec, builder in configs:
        print(f"\n[Gate A] Building & verifying zero-lookahead weights: {spec.strategy_id}...", flush=True)
        w_full = builder(cn_stocks, def_etfs, cn_pit_df)
        w_is_only = builder(st_in, def_in, cn_pit_is)
        verify_causal_weights(w_full, w_is_only)
        print("  Zero-lookahead truncation invariance PASSED (max_diff <= 1e-6).", flush=True)

        rebal_days = int(spec.params["rebal_days"])
        drift_th = float(spec.params["drift_threshold"])
        max_w = float(spec.params["max_single_w"])

        is_res = simulate_weight_rebalance_split(
            all_in,
            w_full,
            market="CN",
            split_name="IN_SAMPLE_70",
            is_etf_map=all_is_etf,
            rebalance_every_n_days=rebal_days,
            benchmark_symbol="510300.SH",
            cash_rate_series=cash_in,
            rf_rate_series=rf_in,
            max_single_weight=max_w,
            drift_threshold=drift_th,
        )
        is_no_int = simulate_weight_rebalance_split(
            all_in,
            w_full,
            market="CN",
            split_name="IN_SAMPLE_70_NO_INT",
            is_etf_map=all_is_etf,
            rebalance_every_n_days=rebal_days,
            benchmark_symbol="510300.SH",
            cash_rate_series=None,
            rf_rate_series=rf_in,
            max_single_weight=max_w,
            drift_threshold=drift_th,
        )
        is_sleeve = _sleeve_allocation_summary(w_full.reindex(tl_in).fillna(0.0), stock_sym_set, meta_by_sym)
        passed_ga = _passes_strict_bar(is_res)

        with is_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "tested_at": pd.Timestamp.now("UTC").isoformat(),
                        "strategy_id": spec.strategy_id,
                        "market": "CN",
                        "params_hash": _params_hash(spec.params),
                        "mode": "WEIGHT_REBALANCE_WIDE185_GATE_A",
                        "cagr_pct": is_res["cagr_pct"],
                        "excess_sharpe": is_res["excess_sharpe"],
                        "excess_daily_t_stat": is_res["excess_daily_t_stat"],
                        "daily_t_stat": is_res["daily_t_stat"],
                        "excess_period_t_stat": is_res["excess_period_t_stat"],
                        "max_drawdown_pct": is_res["max_drawdown_pct"],
                        "passed_gate_a": passed_ga,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        print(
            f"  IS result: CAGR={is_res['cagr_pct']:+.2%} (0%int={is_no_int['cagr_pct']:+.2%}), "
            f"ex_SR={is_res['excess_sharpe']:.2f}, ex_daily_t={is_res['excess_daily_t_stat']:.2f} "
            f"(raw_t={is_res['daily_t_stat']:.2f}, 0%int_ex_t={is_no_int['excess_daily_t_stat']:.2f}), "
            f"ex_period_t={is_res['excess_period_t_stat']:.2f}, dd=-{is_res['max_drawdown_pct']:.2%}, "
            f"cash={is_res['avg_cash_weight_pct']:.0%}, cost={is_res['ann_cost_bps']:.1f}bps, passed_ga={passed_ga}",
            flush=True,
        )

        oos_pack = None
        if passed_ga:
            if spec.strategy_id in ledger:
                raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec.strategy_id} already locked!")
            print(f"  >>> {spec.strategy_id} PASSED Gate A! Running SINGLE-SHOT 30% OOS + 5-Axis Red-Team Suite...", flush=True)

            if bg_oos_cache is None:
                def_oos = {k: v for k, v in all_oos.items() if k in def_etfs}
                bg_oos_cache = simulate_weight_rebalance_split(
                    def_oos,
                    w_passive_bg,
                    market="CN",
                    split_name="PASSIVE_BG_OOS",
                    is_etf_map=def_is_etf,
                    rebalance_every_n_days=60,
                    benchmark_symbol="510300.SH",
                    cash_rate_series=cash_oos,
                    rf_rate_series=rf_oos,
                    max_single_weight=0.35,
                    drift_threshold=0.05,
                )

            oos_res = simulate_weight_rebalance_split(
                all_oos,
                w_full,
                market="CN",
                split_name="OOS_30",
                is_etf_map=all_is_etf,
                rebalance_every_n_days=rebal_days,
                benchmark_symbol="510300.SH",
                cash_rate_series=cash_oos,
                rf_rate_series=rf_oos,
                max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            # Red-Team 1: 2x Slippage Stress
            oos_stress = simulate_weight_rebalance_split(
                all_oos,
                w_full,
                market="CN",
                split_name="OOS_30_STRESS_2X_SLIP",
                is_etf_map=all_is_etf,
                rebalance_every_n_days=rebal_days,
                cn_slippage_bps=10.0,
                benchmark_symbol="510300.SH",
                cash_rate_series=cash_oos,
                rf_rate_series=rf_oos,
                max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            # Red-Team 2: 0% Cash Interest vs Full rf
            oos_no_int = simulate_weight_rebalance_split(
                all_oos,
                w_full,
                market="CN",
                split_name="OOS_30_ZERO_CASH_INT",
                is_etf_map=all_is_etf,
                rebalance_every_n_days=rebal_days,
                benchmark_symbol="510300.SH",
                cash_rate_series=None,
                rf_rate_series=rf_oos,
                max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            # Red-Team 3: Ex-Gold (518880.SH zeroed out)
            w_ex_gold = w_full.copy()
            if "518880.SH" in w_ex_gold.columns:
                w_ex_gold["518880.SH"] = 0.0
            oos_ex_gold = simulate_weight_rebalance_split(
                all_oos,
                w_ex_gold,
                market="CN",
                split_name="OOS_30_EX_GOLD",
                is_etf_map=all_is_etf,
                rebalance_every_n_days=rebal_days,
                benchmark_symbol="510300.SH",
                cash_rate_series=cash_oos,
                rf_rate_series=rf_oos,
                max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            # Red-Team 4: Equity-Only Sleeve (bonds & gold zeroed, scaled up to 100% equity to audit pure stock alpha vs CSI300!)
            w_eq_only = w_full.copy()
            for def_s in ("511010.SH", "511260.SH", "518880.SH", "510300.SH"):
                if def_s in w_eq_only.columns:
                    w_eq_only[def_s] = 0.0
            row_sums = w_eq_only.sum(axis=1)
            w_eq_norm = w_eq_only.div(row_sums.replace(0.0, np.nan), axis=0).fillna(0.0) * 0.96
            oos_eq_only = simulate_weight_rebalance_split(
                all_oos,
                w_eq_norm,
                market="CN",
                split_name="OOS_30_EQUITY_SLEEVE_ONLY",
                is_etf_map=all_is_etf,
                rebalance_every_n_days=rebal_days,
                benchmark_symbol="510300.SH",
                cash_rate_series=cash_oos,
                rf_rate_series=rf_oos,
                max_single_weight=0.35,
                drift_threshold=drift_th,
            )
            oos_yearly = _yearly_nav_breakdown(all_oos, w_full, all_is_etf, rebal_days, drift_th, cash_oos, rf_oos)
            oos_sleeve = _sleeve_allocation_summary(w_full.reindex(tl_oos).fillna(0.0), stock_sym_set, meta_by_sym)

            passed_oos = _passes_strict_bar(oos_res)
            ledger[spec.strategy_id] = {
                "params_hash": _params_hash(spec.params),
                "passed_oos": passed_oos,
                "oos_t_stat": oos_res["excess_daily_t_stat"],
                "oos_raw_daily_t_stat": oos_res["daily_t_stat"],
                "oos_excess_period_t_stat": oos_res["excess_period_t_stat"],
                "oos_excess_sharpe": oos_res["excess_sharpe"],
                "oos_cagr_pct": oos_res["cagr_pct"],
                "oos_max_dd_pct": oos_res["max_drawdown_pct"],
                "oos_stress_excess_t": oos_stress["excess_daily_t_stat"],
                "oos_zero_int_excess_t": oos_no_int["excess_daily_t_stat"],
                "oos_ex_gold_excess_t": oos_ex_gold["excess_daily_t_stat"],
                "oos_eq_only_cagr_pct": oos_eq_only["cagr_pct"],
                "oos_eq_only_ir": oos_eq_only.get("information_ratio", 0.0),
                "oos_trades": oos_res["rebalance_count"],
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
            oos_pack = {
                "res": oos_res,
                "stress": oos_stress,
                "no_int": oos_no_int,
                "ex_gold": oos_ex_gold,
                "eq_only": oos_eq_only,
                "yearly": oos_yearly,
                "sleeve": oos_sleeve,
                "passed_oos": passed_oos,
            }
            print(
                f"  >>> OOS result: CAGR={oos_res['cagr_pct']:+.2%}, ex_SR={oos_res['excess_sharpe']:.2f}, "
                f"ex_daily_t={oos_res['excess_daily_t_stat']:.2f} (raw={oos_res['daily_t_stat']:.2f}), "
                f"ex_period_t={oos_res['excess_period_t_stat']:.2f}, dd=-{oos_res['max_drawdown_pct']:.2%}, "
                f"2xSlip_t={oos_stress['excess_daily_t_stat']:.2f}, 0%Int_t={oos_no_int['excess_daily_t_stat']:.2f}, "
                f"ExGold_t={oos_ex_gold['excess_daily_t_stat']:.2f}, EqOnly_CAGR={oos_eq_only['cagr_pct']:+.2%} "
                f"(CSI300={oos_res.get('bench_cagr_pct', 0.0):+.2%}), passed_oos={passed_oos}",
                flush=True,
            )

        results.append(
            {
                "spec": spec,
                "is_res": is_res,
                "is_no_int": is_no_int,
                "is_sleeve": is_sleeve,
                "passed_ga": passed_ga,
                "oos_pack": oos_pack,
            }
        )

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    ga_passed = sum(1 for r in results if r["passed_ga"])
    oos_passed = sum(1 for r in results if r["oos_pack"] and r["oos_pack"]["passed_oos"])

    lines = [
        f"[TEST SUMMARY] 本次共测试 A 股 185 股含退市宽池低换手多因子+债金防御组合想法: {len(results)} | 通过 Gate A (70% IS 扣息超额日 t>3.0 & 周期 t>2.0): {ga_passed} | 通过 30% OOS 硬线: {oos_passed}",
        "",
        f"# Research Batch 16 · A 股 {len(cn_stocks)} 股含 {delisted_cnt} 退市宽池低换手 PIT 多因子 + 股债金防御审计报告 ({now_utc8_iso()})",
        "",
        f"- **数据底座**：{len(cn_stocks)} 只跨 {cluster_cnt} 行业非东财含 {delisted_cnt} 退市 A 股 + 5Y/10Y 国债 ETF（`511010.SH`/`511260.SH`）+ 黄金 ETF（`518880.SH`）+ 沪深 300 基准（`510300.SH`）；新浪 PIT 季报 `{len(cn_pit_df)}` 条（100% 覆盖）。",
        f"- **因果现金生息与防作弊统计**：IS 截至 `{cn_is_cutoff}`（70/30 严格隔离）；闲置现金按 `T-1` 滞后 `cn_2y_lag1 - 50 bps` 计息，超额基准 `rf = cn_2y_lag1 - 30 bps`（高于现金息，绝不可靠空仓刷正 `t`）；硬约束 `max_single_weight <= 35%`、零杠杆、`raw_close <= ¥45` 消除 100 股整手截断浪费；4/4 策略通过全链路截断零未来校验。",
        f"- **被动股债金对照组（无个股选股，35% 511010 + 30% 511260 + 20% 518880）**：IS CAGR `{bg_is['cagr_pct']:+.2%}` / 超额 Sharpe `{bg_is['excess_sharpe']:.2f}` / 超额日 `t = {bg_is['excess_daily_t_stat']:.2f}` / 回撤 `-{bg_is['max_drawdown_pct']:.2%}`。",
        "",
        "## Gate A · 70% 样本内表现（因果现金生息 vs 0% 现金息对照）",
        "",
        "| 策略 ID | IS CAGR (0%息) | 纯现金 CAGR | 超额 Sharpe | **超额日 `t`** (总日 `t` / 0%息超额 `t`) | 超额周期 `t` | 回撤 (基准) | 平均现金 / 息贡献 / 成本(bps) | 基准 CAGR / 超额 Sharpe / IR | 平均仓位(股/债/金) | Gate A |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|---|---|",
    ]
    for r in results:
        s = r["spec"]
        ir = r["is_res"]
        ni = r["is_no_int"]
        sl = r["is_sleeve"]
        flag = "✅ 晋级 OOS" if r["passed_ga"] else "❌ IS 淘汰(未动 OOS)"
        lines.append(
            f"| `{s.strategy_id}` | {ir['cagr_pct']:+.2%} ({ni['cagr_pct']:+.2%}) | {ir['cash_only_cagr_pct']:+.2%} | "
            f"{ir['excess_sharpe']:.2f} | **{ir['excess_daily_t_stat']:.2f}** ({ir['daily_t_stat']:.2f} / {ni['excess_daily_t_stat']:.2f}) | "
            f"{ir['excess_period_t_stat']:.2f} | -{ir['max_drawdown_pct']:.2%} (-{ir.get('bench_max_dd_pct', 0.0):.2%}) | "
            f"{ir['avg_cash_weight_pct']:.0%} / +{ir['cash_interest_ann_bps']:.0f} / -{ir['ann_cost_bps']:.1f} | "
            f"300: {ir.get('bench_cagr_pct', 0.0):+.2%} / {ir.get('bench_excess_sharpe', 0.0):.2f} / IR {ir.get('information_ratio', 0.0):+.2f} | "
            f"{sl['avg_eq_w']:.0%}/{sl['avg_bond_w']:.0%}/{sl['avg_gold_w']:.0%} (退市{sl['unique_delisted_held']}只) | {flag} |"
        )

    if any(r["oos_pack"] is not None for r in results):
        lines.extend(
            [
                "",
                "## Gate B · 30% OOS 单次锁死 + 五维红队压力审计",
                "",
                f"- **被动股债金 OOS 对照组（零选股）**：CAGR `{bg_oos_cache['cagr_pct']:+.2%}` / 超额 Sharpe `{bg_oos_cache['excess_sharpe']:.2f}` / 超额日 `t = {bg_oos_cache['excess_daily_t_stat']:.2f}` / 回撤 `-{bg_oos_cache['max_drawdown_pct']:.2%}`。",
                "",
                "| 策略 ID | OOS CAGR (0%息) | 超额 Sharpe | **超额日 `t`** (总日 `t`) | 超额周期 `t` | 回撤 (300回撤) | 2x滑点超额 `t` | 0%息超额 `t` | 去黄金超额 `t` | 纯股票分仓 CAGR / IR (vs 300) | 裁决 |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in results:
            op = r["oos_pack"]
            if op is None:
                continue
            ores = op["res"]
            ostr = op["stress"]
            oni = op["no_int"]
            oeg = op["ex_gold"]
            oeq = op["eq_only"]
            verdict = "✅ 过 OOS 硬线(待 Verifier 冷审)" if op["passed_oos"] else "❌ OOS 淘汰锁死"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {ores['cagr_pct']:+.2%} ({oni['cagr_pct']:+.2%}) | {ores['excess_sharpe']:.2f} | "
                f"**{ores['excess_daily_t_stat']:.2f}** ({ores['daily_t_stat']:.2f}) | {ores['excess_period_t_stat']:.2f} | "
                f"-{ores['max_drawdown_pct']:.2%} (-{ores.get('bench_max_dd_pct', 0.0):.2%}) | "
                f"{ostr['excess_daily_t_stat']:.2f} ({ostr['ann_cost_bps']:.1f}bps) | {oni['excess_daily_t_stat']:.2f} | "
                f"{oeg['excess_daily_t_stat']:.2f} (SR {oeg['excess_sharpe']:.2f}) | "
                f"{oeq['cagr_pct']:+.2%} / IR {oeq.get('information_ratio', 0.0):+.2f} (300: {ores.get('bench_cagr_pct', 0.0):+.2%}) | {verdict} |"
            )
            lines.append(f"  - OOS 分仓与退市参与 (`{r['spec'].strategy_id}`): `{json.dumps(op['sleeve'], ensure_ascii=False)}`")
            lines.append(f"  - OOS 分年度拆解 (`{r['spec'].strategy_id}`): `{json.dumps(op['yearly'], ensure_ascii=False)}`")

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_16_audit.md").write_text(md, encoding="utf-8")

    payload = {
        "updated_at_utc8": now_utc8_iso(),
        "universe_equities": len(cn_stocks),
        "delisted_count": delisted_cnt,
        "is_cutoff": cn_is_cutoff,
        "passive_bond_gold_is": bg_is,
        "passive_bond_gold_oos": bg_oos_cache,
        "strategies": [
            {
                "strategy_id": r["spec"].strategy_id,
                "params": r["spec"].params,
                "passed_ga": r["passed_ga"],
                "is": r["is_res"],
                "is_no_int": r["is_no_int"],
                "is_sleeve": r["is_sleeve"],
                "oos": (
                    {
                        "res": r["oos_pack"]["res"],
                        "stress": r["oos_pack"]["stress"],
                        "no_int": r["oos_pack"]["no_int"],
                        "ex_gold": r["oos_pack"]["ex_gold"],
                        "eq_only": r["oos_pack"]["eq_only"],
                        "yearly": r["oos_pack"]["yearly"],
                        "sleeve": r["oos_pack"]["sleeve"],
                        "passed_oos": r["oos_pack"]["passed_oos"],
                    }
                    if r["oos_pack"]
                    else None
                ),
            }
            for r in results
        ],
    }
    (ROOT_DIR / "reports" / "batch_16_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
