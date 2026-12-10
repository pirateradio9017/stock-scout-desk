"""Run Batch 13 Direction A — PIT Fundamental Event-Driven & Cross-Cluster Multi-Factor Backtests.

Strict Protocol:
1. Full-chain zero-lookahead truncation check (OHLCV + PIT fundamentals + macro tables all truncated to IS cutoff).
2. Paradigm A (Event-Driven): Portfolio-level Gate A (3 slots + 1-per-cluster + vol decay + clustered t > 3.0 & dates >= 100).
3. Paradigm B (Low-Turnover Multi-Factor Portfolios): Causal cash interest + excess-over-rf daily t > 3.0 & period t > 2.0.
4. Single-shot 30% OOS ONLY for Gate-A passers; permanently locked in reports/oos_lock_ledger.json.
5. Mandatory Red-Team Sensitivity Checks on every OOS run: ex-US_SEMI subset, +50% cost stress, yearly breakdown.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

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
    run_portfolio_gate_a_screen,
    simulate_portfolio_split,
    simulate_weight_rebalance_split,
)
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.fundamentals import load_cn_fundamentals, load_us_fundamentals, truncate_pit_table  # noqa: E402
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE, US_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import is_cn_etf  # noqa: E402
from scripts.run_batch_12_portfolio import _passes_strict_bar, _timeline_of, _truncate_macro  # noqa: E402
from strategies.research_batch_12_portfolio import (  # noqa: E402
    build_cn_causal_rate_series,
    build_us_causal_rate_series,
    verify_causal_weights,
)
from strategies.research_batch_13_fundamentals import (  # noqa: E402
    SPEC_CN_QUAL_VAL_PORT_V13,
    SPEC_CN_QUALITY_PB_V13,
    SPEC_US_PEAD_DRIFT_V13,
    SPEC_US_PEAD_PULLBACK_V13,
    SPEC_US_QMJ_QTR_V13,
    SPEC_US_QUAL_PEAD_PORT_V13,
    build_cn_quality_val_bond_gold_weights,
    build_us_qmj_qtr_weights,
    build_us_quality_pead_blend_weights,
    prepare_cn_pit_event_frames,
    prepare_us_pit_event_frames,
    signal_cn_quality_trend_pullback_v13,
    signal_us_pead_pullback_cont_v13,
    signal_us_pead_quality_drift_v13,
)


def _load_market_frames(market: MarketType) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, str], dict[str, bool]]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / "1d"
    uni = US_LONG_UNIVERSE if market == "US" else CN_LONG_UNIVERSE
    etf_set = {x.symbol for x in uni if x.asset_class == "etf"}
    cluster_map = {x.symbol: x.correlation_cluster for x in uni}

    stock_frames: dict[str, pd.DataFrame] = {}
    etf_frames: dict[str, pd.DataFrame] = {}
    is_etf_map: dict[str, bool] = {}

    for p in sorted(raw_dir.glob("*.csv")):
        sym = p.stem
        is_etf = is_cn_etf(sym) if market == "CN" else (sym in etf_set)
        df = standardize_ohlcv(pd.read_csv(p), market=market, timeframe="1d", symbol=sym)
        is_etf_map[sym] = is_etf
        if is_etf:
            etf_frames[sym] = df
        else:
            stock_frames[sym] = df

    # Load CN bond ETFs from batch10 factor directory
    if market == "CN":
        b10_bond = ROOT_DIR / "data" / "factors" / "batch10" / "cn_bond_etfs"
        for p in sorted(b10_bond.glob("*.csv")):
            sym = p.stem
            etf_frames[sym] = standardize_ohlcv(pd.read_csv(p), market="CN", timeframe="1d", symbol=sym)
            is_etf_map[sym] = True
            cluster_map.setdefault(sym, "CN_BOND")

    return stock_frames, etf_frames, cluster_map, is_etf_map


def _verify_event_frames_causal(full_prep: dict[str, pd.DataFrame], is_prep: dict[str, pd.DataFrame], signal_fn, params: dict) -> None:
    """Strictly verify full-chain truncation invariance across prepared features and signals."""
    for sym, df_is in is_prep.items():
        if sym not in full_prep:
            continue
        df_full = full_prep[sym]
        n = len(df_is)
        sub_full = df_full.iloc[:n].reset_index(drop=True)
        sig_is = signal_fn(df_is.copy(), params)
        sig_full = signal_fn(sub_full.copy(), params)
        if not np.array_equal(sig_is["signal"].to_numpy(), sig_full["signal"].to_numpy()):
            raise ValueError(f"LOOKAHEAD_BIAS_DETECTED in event pipeline for {sym}!")


def _yearly_trade_breakdown(trades: list) -> dict[str, dict]:
    by_yr: dict[str, list[float]] = defaultdict(list)
    by_yr_pnl: dict[str, float] = defaultdict(float)
    for t in trades:
        yr = str(t.entry_time)[:4]
        by_yr[yr].append(t.net_return)
        by_yr_pnl[yr] += t.net_pnl
    out = {}
    for yr in sorted(by_yr.keys()):
        arr = np.array(by_yr[yr], dtype=float)
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        t_val = float(np.mean(arr) / (std / math.sqrt(len(arr)))) if std > 0 else 0.0
        out[yr] = {
            "trades": len(arr),
            "mean_ret_pct": round(float(np.mean(arr)) * 100.0, 3),
            "t_stat": round(t_val, 2),
            "net_pnl": round(by_yr_pnl[yr], 2),
        }
    return out


def _ex_best_year_stats(trades: list) -> dict:
    if not trades:
        return {"removed_year": None, "trades": 0, "t_stat": 0.0, "clustered_t_stat": 0.0}
    yr_pnl: dict[str, float] = defaultdict(float)
    for t in trades:
        yr_pnl[str(t.entry_time)[:4]] += t.net_pnl
    best_yr = max(yr_pnl.keys(), key=lambda y: yr_pnl[y])
    rem = [t for t in trades if str(t.entry_time)[:4] != best_yr]
    if len(rem) < 5:
        return {"removed_year": best_yr, "trades": len(rem), "t_stat": 0.0, "clustered_t_stat": 0.0}
    arr = np.array([t.net_return for t in rem], dtype=float)
    std = float(np.std(arr, ddof=1))
    t_val = float(np.mean(arr) / (std / math.sqrt(len(arr)))) if std > 0 else 0.0
    by_d: dict[str, list[float]] = defaultdict(list)
    for t in rem:
        by_d[t.entry_time].append(t.net_return)
    d_arr = np.array([float(np.mean(v)) for v in by_d.values()], dtype=float)
    d_std = float(np.std(d_arr, ddof=1)) if len(d_arr) > 1 else 0.0
    ct_val = float(np.mean(d_arr) / (d_std / math.sqrt(len(d_arr)))) if d_std > 0 else 0.0
    return {"removed_year": best_yr, "trades": len(rem), "t_stat": round(t_val, 3), "clustered_t_stat": round(ct_val, 3)}


def main() -> int:
    factors_dir = ROOT_DIR / "data" / "factors"
    us_stocks, us_etfs, us_clusters, us_is_etf = _load_market_frames("US")
    cn_stocks, cn_etfs, cn_clusters, cn_is_etf = _load_market_frames("CN")

    us_sec_df, us_earn_df = load_us_fundamentals()
    cn_pit_df = load_cn_fundamentals()
    us_macro_df = pd.read_csv(factors_dir / "us_macro_1d.csv")
    cn_bond_yield_df = pd.read_csv(factors_dir / "cn_bond_us_yield_1d.csv")
    cn_margin_df = pd.read_csv(factors_dir / "cn_margin_1d.csv")

    # Chronological 70/30 split across full market universe
    us_all = {**us_stocks, **us_etfs}
    cn_all = {**cn_stocks, **cn_etfs}
    us_all_in, us_all_oos = _split_frames_chronological(us_all, 0.70)
    cn_all_in, cn_all_oos = _split_frames_chronological(cn_all, 0.70)

    us_st_in = {k: v for k, v in us_all_in.items() if k in us_stocks}
    us_st_oos = {k: v for k, v in us_all_oos.items() if k in us_stocks}
    us_def_in = {k: us_all_in[k] for k in ["IEF", "GLD", "SPY"] if k in us_all_in}
    us_def_oos = {k: us_all_oos[k] for k in ["IEF", "GLD", "SPY"] if k in us_all_oos}
    us_def_full = {k: us_etfs[k] for k in ["IEF", "GLD", "SPY"] if k in us_etfs}

    cn_st_in = {k: v for k, v in cn_all_in.items() if k in cn_stocks}
    cn_st_oos = {k: v for k, v in cn_all_oos.items() if k in cn_stocks}
    cn_def_in = {k: cn_all_in[k] for k in ["511010.SH", "518880.SH", "510300.SH"] if k in cn_all_in}
    cn_def_oos = {k: cn_all_oos[k] for k in ["511010.SH", "518880.SH", "510300.SH"] if k in cn_all_oos}
    cn_def_full = {k: cn_etfs[k] for k in ["511010.SH", "518880.SH", "510300.SH"] if k in cn_etfs}

    us_is_cutoff = pd.Timestamp(max(df["timestamp"].max() for df in us_all_in.values() if not df.empty)).tz_convert("America/New_York").strftime("%Y-%m-%d")
    cn_is_cutoff = pd.Timestamp(max(df["timestamp"].max() for df in cn_all_in.values() if not df.empty)).tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
    print(f"US IS cutoff={us_is_cutoff}, stocks={len(us_stocks)} | CN IS cutoff={cn_is_cutoff}, stocks={len(cn_stocks)}", flush=True)

    # Strictly truncated IS-only PIT & macro tables for causality proofs
    us_sec_is = truncate_pit_table(us_sec_df, us_is_cutoff)
    us_earn_is = truncate_pit_table(us_earn_df, us_is_cutoff)
    us_macro_is = _truncate_macro(us_macro_df, us_is_cutoff)
    cn_pit_is = truncate_pit_table(cn_pit_df, cn_is_cutoff)
    cn_bond_is = _truncate_macro(cn_bond_yield_df, cn_is_cutoff)
    cn_margin_is = _truncate_macro(cn_margin_df, cn_is_cutoff)

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    # =========================================================================
    # PARADIGM A: Event-Driven PIT Strategies (Real 3-Slot + Cluster + VolDecay)
    # =========================================================================
    print("\n[Paradigm A] Preparing & verifying zero-lookahead event frames...", flush=True)
    us_evt_full = prepare_us_pit_event_frames(us_stocks, us_etfs["SPY"], us_sec_df, us_earn_df)
    us_evt_is_only = prepare_us_pit_event_frames(us_st_in, us_def_in["SPY"], us_sec_is, us_earn_is)
    cn_evt_full = prepare_cn_pit_event_frames(cn_stocks, cn_etfs["510300.SH"], cn_margin_df, cn_pit_df)
    cn_evt_is_only = prepare_cn_pit_event_frames(cn_st_in, cn_def_in["510300.SH"], cn_margin_is, cn_pit_is)

    # Verify full-chain truncation invariance for every event strategy
    _verify_event_frames_causal(us_evt_full, us_evt_is_only, signal_us_pead_quality_drift_v13, SPEC_US_PEAD_DRIFT_V13.params)
    _verify_event_frames_causal(us_evt_full, us_evt_is_only, signal_us_pead_pullback_cont_v13, SPEC_US_PEAD_PULLBACK_V13.params)
    _verify_event_frames_causal(cn_evt_full, cn_evt_is_only, signal_cn_quality_trend_pullback_v13, SPEC_CN_QUALITY_PB_V13.params)
    print("[Paradigm A] Zero-lookahead truncation check PASSED 3/3.", flush=True)

    # Split full prepared event frames identically on 70/30 boundary for OOS execution
    _, us_evt_oos = _split_frames_chronological(us_evt_full, 0.70)
    _, cn_evt_oos = _split_frames_chronological(cn_evt_full, 0.70)

    event_configs = [
        (SPEC_US_PEAD_DRIFT_V13, us_evt_full, us_evt_oos, signal_us_pead_quality_drift_v13, us_is_etf, us_clusters),
        (SPEC_US_PEAD_PULLBACK_V13, us_evt_full, us_evt_oos, signal_us_pead_pullback_cont_v13, us_is_etf, us_clusters),
        (SPEC_CN_QUALITY_PB_V13, cn_evt_full, cn_evt_oos, signal_cn_quality_trend_pullback_v13, cn_is_etf, cn_clusters),
    ]

    event_results = []
    for spec, full_f, oos_f, sig_fn, etf_m, cl_m in event_configs:
        print(f"[Paradigm A] Running Portfolio Gate A: {spec.strategy_id}...", flush=True)
        gate_a = run_portfolio_gate_a_screen(
            full_f, sig_fn, spec,
            is_etf_map=etf_m, cluster_map=cl_m,
            split_ratio=0.70, is_ledger_path=is_ledger_path,
            min_notional=5000.0 if spec.market == "CN" else 0.0,
        )
        passed_ga = bool(gate_a["passed_portfolio_gate_a"])
        oos_pack = None
        if passed_ga:
            if spec.strategy_id in ledger:
                raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec.strategy_id} already locked!")
            print(f"  >>> {spec.strategy_id} PASSED Gate A! Running single-shot 30% OOS + Red-Team checks...", flush=True)
            oos_res = simulate_portfolio_split(
                oos_f, sig_fn, spec, "OOS_30_PORTFOLIO",
                is_etf_map=etf_m, cluster_map=cl_m,
                min_notional=5000.0 if spec.market == "CN" else 0.0,
                enable_vol_decay=True,
            )
            oos_stress = simulate_portfolio_split(
                oos_f, sig_fn, spec, "OOS_30_STRESS",
                is_etf_map=etf_m, cluster_map=cl_m,
                us_side_bps=15.0, cn_slippage_bps=10.0,
                min_notional=5000.0 if spec.market == "CN" else 0.0,
                enable_vol_decay=True,
            )
            oos_ex_semi = None
            if spec.market == "US":
                ex_semi_f = {k: v for k, v in oos_f.items() if cl_m.get(k) != "US_SEMI"}
                oos_ex_semi = simulate_portfolio_split(
                    ex_semi_f, sig_fn, spec, "OOS_30_EX_SEMI",
                    is_etf_map=etf_m, cluster_map=cl_m,
                    enable_vol_decay=True,
                )
            st = oos_res["stats"]
            passed_oos = bool(st.passed_bar and oos_res["clustered_t_stat"] > 3.0 and oos_res["unique_entry_dates"] >= 100)
            ledger[spec.strategy_id] = {
                "params_hash": _params_hash(spec.params),
                "passed_oos": passed_oos,
                "oos_t_stat": st.t_stat,
                "oos_clustered_t_stat": oos_res["clustered_t_stat"],
                "oos_unique_entry_dates": oos_res["unique_entry_dates"],
                "oos_trades": st.trade_count,
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
            oos_pack = {
                "res": oos_res,
                "stress": oos_stress,
                "ex_semi": oos_ex_semi,
                "yearly": _yearly_trade_breakdown(oos_res["trades"]),
                "ex_best_year": _ex_best_year_stats(oos_res["trades"]),
                "passed_oos": passed_oos,
            }
        event_results.append({"spec": spec, "gate_a": gate_a, "oos_pack": oos_pack})

    # =========================================================================
    # PARADIGM B: Low-Turnover Cross-Cluster PIT Fundamental Portfolios
    # =========================================================================
    print("\n[Paradigm B] Building & verifying zero-lookahead portfolio weights...", flush=True)
    us_port_in = {**us_st_in, **us_def_in}
    us_port_oos = {**us_st_oos, **us_def_oos}
    us_port_full = {**us_stocks, **us_def_full}
    us_cash_full, us_rf_full = build_us_causal_rate_series(_timeline_of(us_port_full), us_macro_df, cash_spread_bps=15.0)
    us_cash_is, us_rf_is = build_us_causal_rate_series(_timeline_of(us_port_in), us_macro_is, cash_spread_bps=15.0)

    cn_port_in = {**cn_st_in, **cn_def_in}
    cn_port_oos = {**cn_st_oos, **cn_def_oos}
    cn_port_full = {**cn_stocks, **cn_def_full}
    cn_cash_full, cn_rf_full = build_cn_causal_rate_series(_timeline_of(cn_port_full), cn_bond_yield_df, cash_spread_bps=50.0, rf_spread_bps=30.0)
    cn_cash_is, cn_rf_is = build_cn_causal_rate_series(_timeline_of(cn_port_in), cn_bond_is, cash_spread_bps=50.0, rf_spread_bps=30.0)

    w_qmj_is = build_us_qmj_qtr_weights(us_st_in, us_def_in, us_sec_is, us_clusters, top_k=6)
    w_qmj_full = build_us_qmj_qtr_weights(us_stocks, us_def_full, us_sec_df, us_clusters, top_k=6)
    verify_causal_weights(w_qmj_full, w_qmj_is)

    w_qpead_is = build_us_quality_pead_blend_weights(us_st_in, us_def_in, us_sec_is, us_earn_is, us_clusters, top_k=6)
    w_qpead_full = build_us_quality_pead_blend_weights(us_stocks, us_def_full, us_sec_df, us_earn_df, us_clusters, top_k=6)
    verify_causal_weights(w_qpead_full, w_qpead_is)

    w_cnqv_is = build_cn_quality_val_bond_gold_weights(cn_st_in, cn_def_in, cn_pit_is, cn_clusters, top_k=4)
    w_cnqv_full = build_cn_quality_val_bond_gold_weights(cn_stocks, cn_def_full, cn_pit_df, cn_clusters, top_k=4)
    verify_causal_weights(w_cnqv_full, w_cnqv_is)
    print("[Paradigm B] Zero-lookahead weight truncation check PASSED 3/3.", flush=True)

    port_configs = [
        (SPEC_US_QMJ_QTR_V13, us_port_in, us_port_oos, us_is_etf, "SPY", us_cash_is, us_rf_is, us_cash_full, us_rf_full, w_qmj_is, w_qmj_full, us_clusters),
        (SPEC_US_QUAL_PEAD_PORT_V13, us_port_in, us_port_oos, us_is_etf, "SPY", us_cash_is, us_rf_is, us_cash_full, us_rf_full, w_qpead_is, w_qpead_full, us_clusters),
        (SPEC_CN_QUAL_VAL_PORT_V13, cn_port_in, cn_port_oos, cn_is_etf, "510300.SH", cn_cash_is, cn_rf_is, cn_cash_full, cn_rf_full, w_cnqv_is, w_cnqv_full, cn_clusters),
    ]

    port_results = []
    for spec, in_f, oos_f, etf_m, bench, c_is, rf_is, c_full, rf_full, w_is, w_full, cl_m in port_configs:
        spec.validate()
        rebal_n = int(spec.params["rebal_days"])
        drift_th = float(spec.params["drift_threshold"])
        max_w = float(spec.params["max_single_w"])
        print(f"[Paradigm B] Running Gate A: {spec.strategy_id}...", flush=True)

        is_res = simulate_weight_rebalance_split(
            in_f, w_is, spec.market, "IN_SAMPLE_70_REBAL_CASH",
            is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
            benchmark_symbol=bench, cash_rate_series=c_is, rf_rate_series=rf_is,
            max_single_weight=max_w, drift_threshold=drift_th,
        )
        is_nocash = simulate_weight_rebalance_split(
            in_f, w_is, spec.market, "IN_SAMPLE_70_REBAL_NOCASH",
            is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
            benchmark_symbol=bench, cash_rate_series=None, rf_rate_series=rf_is,
            max_single_weight=max_w, drift_threshold=drift_th,
        )
        passed_ga = _passes_strict_bar(is_res)
        with is_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "tested_at": pd.Timestamp.now("UTC").isoformat(),
                        "strategy_id": spec.strategy_id,
                        "market": spec.market,
                        "params_hash": _params_hash(spec.params),
                        "mode": "FUNDAMENTAL_REBAL_GATE_A",
                        "cagr_pct": is_res["cagr_pct"],
                        "excess_sharpe": is_res["excess_sharpe"],
                        "excess_daily_t_stat": is_res["excess_daily_t_stat"],
                        "daily_t_stat": is_res["daily_t_stat"],
                        "excess_period_t_stat": is_res["excess_period_t_stat"],
                        "max_drawdown_pct": is_res["max_drawdown_pct"],
                        "information_ratio": is_res.get("information_ratio"),
                        "passed_gate_a": passed_ga,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        oos_pack = None
        if passed_ga:
            if spec.strategy_id in ledger:
                raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec.strategy_id} already locked!")
            print(f"  >>> {spec.strategy_id} PASSED Gate A! Running single-shot 30% OOS + Red-Team checks...", flush=True)
            oos_res = simulate_weight_rebalance_split(
                oos_f, w_full, spec.market, "OOS_30_REBAL_CASH",
                is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
                benchmark_symbol=bench, cash_rate_series=c_full, rf_rate_series=rf_full,
                max_single_weight=max_w, drift_threshold=drift_th,
            )
            oos_nocash = simulate_weight_rebalance_split(
                oos_f, w_full, spec.market, "OOS_30_REBAL_NOCASH",
                is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
                benchmark_symbol=bench, cash_rate_series=None, rf_rate_series=rf_full,
                max_single_weight=max_w, drift_threshold=drift_th,
            )
            oos_stress = simulate_weight_rebalance_split(
                oos_f, w_full, spec.market, "OOS_30_REBAL_STRESS",
                is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
                us_side_bps=15.0, cn_slippage_bps=10.0,
                benchmark_symbol=bench, cash_rate_series=c_full, rf_rate_series=rf_full,
                max_single_weight=max_w, drift_threshold=drift_th,
            )
            oos_ex_semi = None
            if spec.market == "US":
                # Zero out US_SEMI weights & frames to verify strategy doesn't depend on semi survivorship
                non_semi_cols = [c for c in w_full.columns if cl_m.get(c) != "US_SEMI"]
                w_ex = w_full[non_semi_cols].copy()
                f_ex = {k: v for k, v in oos_f.items() if cl_m.get(k) != "US_SEMI"}
                oos_ex_semi = simulate_weight_rebalance_split(
                    f_ex, w_ex, "US", "OOS_30_REBAL_EX_SEMI",
                    is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
                    benchmark_symbol=bench, cash_rate_series=c_full, rf_rate_series=rf_full,
                    max_single_weight=max_w, drift_threshold=drift_th,
                )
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
                "oos_trades": oos_res["rebalance_count"],
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
            oos_pack = {
                "res": oos_res,
                "nocash": oos_nocash,
                "stress": oos_stress,
                "ex_semi": oos_ex_semi,
                "passed_oos": passed_oos,
            }

        port_results.append({"spec": spec, "is": is_res, "is_nocash": is_nocash, "oos_pack": oos_pack})

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    # =========================================================================
    # Render Batch 13 Comprehensive Audit Report
    # =========================================================================
    total_tested = len(event_results) + len(port_results)
    ga_passed = sum(1 for r in event_results if r["oos_pack"] is not None) + sum(1 for r in port_results if r["oos_pack"] is not None)
    oos_passed = sum(1 for r in event_results if r["oos_pack"] and r["oos_pack"]["passed_oos"]) + sum(1 for r in port_results if r["oos_pack"] and r["oos_pack"]["passed_oos"])

    lines = [
        f"[TEST SUMMARY] 本次共测试 PIT 基本面与财报策略想法: {total_tested} (事件驱动 3 + 跨行业低换手组合 3) | 通过 Gate A: {ga_passed} | 通过 30% OOS 硬线: {oos_passed}",
        "",
        f"# Research Batch 13 方向 A · 真实 PIT 财报/基本面因子审计报告 ({now_utc8_iso()})",
        "",
        "## 数据与防未来校验",
        "- **美股 PIT 库（104/104 满覆盖）**：SEC EDGAR XBRL 10-K/10-Q（`6,590` 条，严格 `filed_date + 1d` 生效）+ `yfinance` 历史分析师 EPS 预期与惊喜（`9,805` 条，`earnings_date + 1d` 生效）。注意美股个股池 `delisted_included = 0`，凡进入 OOS 强制追加「去 `US_SEMI`」与「+50% 成本压力」红队核验。",
        "- **A 股 PIT 库（65/65 含 21/21 退市股 100% 满覆盖）**：新浪全历史季报（`2,989` 条，按证监会最晚法定披露日 `05-01/09-01/11-01/次年05-01` 生效），天然无幸存者偏差。",
        "- **全链路截断校验**：6/6 策略均已通过「价格 + 宏观 + PIT 财报同步截断至 IS 末日」零未来函数验证。",
        "",
        "## 范式 A · 真实财报事件驱动（Portfolio Gate A：3 仓并发 + 单赛道 1 槽 + 高波降仓 + 日聚类 `t > 3.0` & 独立入场日 `>= 100`）",
        "",
        "| 策略 ID | 市场 | IS 笔数 | 独立入场日 | 胜率 | 均净收益 | 常规 `t` | **日聚类 `t`** | 总收益 | 最大回撤 | 均成本(bps) | Gate A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in event_results:
        s = r["spec"]
        g = r["gate_a"]
        st = g["stats"]
        flag = "✅ 晋级 OOS" if r["oos_pack"] is not None else "❌ IS 淘汰(未动 OOS)"
        lines.append(
            f"| `{s.strategy_id}` | {s.market} | {st.trade_count} | {g['unique_entry_dates']} | {st.win_rate:.1%} | "
            f"{st.mean_net_return:+.3%} | {st.t_stat:.3f} | **{g['clustered_t_stat']:.3f}** | "
            f"{st.total_return_pct:+.2%} | -{st.max_drawdown_pct:.2%} | {st.avg_roundtrip_cost_bps:.1f} | {flag} |"
        )

    if any(r["oos_pack"] is not None for r in event_results):
        lines.extend(
            [
                "",
                "### 范式 A · 30% OOS 单次锁死 + 红队敏感度审计",
                "",
                "| 策略 ID | OOS 笔数 / 独立日 | 常规 `t` / **日聚类 `t`** | OOS 总收益 / 回撤 | 压力成本聚类 `t` | 去 `US_SEMI` 聚类 `t` | 去最佳单年聚类 `t` | 裁决 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in event_results:
            op = r["oos_pack"]
            if op is None:
                continue
            ores = op["res"]
            ost = ores["stats"]
            str_ct = op["stress"]["clustered_t_stat"]
            ex_semi_ct = f"{op['ex_semi']['clustered_t_stat']:.3f} ({op['ex_semi']['stats'].trade_count}笔)" if op["ex_semi"] else "N/A"
            ex_yr = op["ex_best_year"]
            ex_yr_str = f"{ex_yr['clustered_t_stat']:.3f} (去{ex_yr['removed_year']})"
            verdict = "✅ 过 OOS 硬线(待冷审)" if op["passed_oos"] else "❌ OOS 淘汰锁死"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {ost.trade_count} / {ores['unique_entry_dates']} | "
                f"{ost.t_stat:.3f} / **{ores['clustered_t_stat']:.3f}** | {ost.total_return_pct:+.2%} / -{ost.max_drawdown_pct:.2%} | "
                f"{str_ct:.3f} | {ex_semi_ct} | {ex_yr_str} | {verdict} |"
            )

    lines.extend(
        [
            "",
            "## 范式 B · 跨行业低换手 PIT 基本面多因子组合（Gate A：因果现金生息 + 扣息超额日 `t > 3.0` & 周期 `t > 2.0`）",
            "",
            "| 策略 ID | 市场 | IS CAGR (0%息对照) | 纯现金 CAGR | 超额 Sharpe | **超额日 `t`** (总日 `t`) | 超额周期 `t` | 回撤 (基准回撤) | 平均现金 / 息贡献 / 成本(bps) | 基准 CAGR / 超额 Sharpe / IR | Gate A |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for r in port_results:
        s = r["spec"]
        i = r["is"]
        nc = r["is_nocash"]
        flag = "✅ 晋级 OOS" if r["oos_pack"] is not None else "❌ IS 淘汰(未动 OOS)"
        bench_str = f"{i.get('benchmark','')}: {i.get('bench_cagr_pct',0):+.2%} / {i.get('bench_excess_sharpe',0):.2f} / IR {i.get('information_ratio',0):+.2f}"
        lines.append(
            f"| `{s.strategy_id}` | {s.market} | {i['cagr_pct']:+.2%} ({nc['cagr_pct']:+.2%}) | {i['cash_only_cagr_pct']:+.2%} | "
            f"{i['excess_sharpe']:.2f} | **{i['excess_daily_t_stat']:.2f}** ({i['daily_t_stat']:.2f}) | {i['excess_period_t_stat']:.2f} | "
            f"-{i['max_drawdown_pct']:.2%} (-{i.get('bench_max_dd_pct',0):.2%}) | "
            f"{i['avg_cash_weight_pct']:.0%} / +{i['cash_interest_ann_bps']:.0f} / -{i['ann_cost_bps']:.1f} | {bench_str} | {flag} |"
        )

    if any(r["oos_pack"] is not None for r in port_results):
        lines.extend(
            [
                "",
                "### 范式 B · 30% OOS 单次锁死 + 红队敏感度审计",
                "",
                "| 策略 ID | OOS CAGR (0%息) | 纯现金 CAGR | 超额 Sharpe | **超额日 `t`** (总日 `t`) | 超额周期 `t` | 回撤 (基准 / 缩减) | 压力成本超额 `t` | 去 `US_SEMI` 超额 `t` | 基准 CAGR / Sharpe / IR | 裁决 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in port_results:
            op = r["oos_pack"]
            if op is None:
                continue
            o = op["res"]
            onc = op["nocash"]
            ost = op["stress"]
            ex_s = f"{op['ex_semi']['excess_daily_t_stat']:.2f} (SR {op['ex_semi']['excess_sharpe']:.2f})" if op["ex_semi"] else "N/A"
            bench_str = f"{o.get('benchmark','')}: {o.get('bench_cagr_pct',0):+.2%} / {o.get('bench_excess_sharpe',0):.2f} / IR {o.get('information_ratio',0):+.2f}"
            verdict = "✅ 过 OOS 硬线(待冷审)" if op["passed_oos"] else "❌ OOS 淘汰锁死"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {o['cagr_pct']:+.2%} ({onc['cagr_pct']:+.2%}) | {o['cash_only_cagr_pct']:+.2%} | "
                f"{o['excess_sharpe']:.2f} | **{o['excess_daily_t_stat']:.2f}** ({o['daily_t_stat']:.2f}) | {o['excess_period_t_stat']:.2f} | "
                f"-{o['max_drawdown_pct']:.2%} (-{o.get('bench_max_dd_pct',0):.2%} / {o.get('dd_reduction_pct',0):+.0%}) | "
                f"{ost['excess_daily_t_stat']:.2f} | {ex_s} | {bench_str} | {verdict} |"
            )

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_13_audit.md").write_text(md, encoding="utf-8")

    def _serialize_event(r: dict) -> dict:
        g = r["gate_a"]
        st = g["stats"]
        out = {
            "strategy_id": r["spec"].strategy_id,
            "market": r["spec"].market,
            "paradigm": "EVENT_PORTFOLIO",
            "gate_a": {
                "trade_count": st.trade_count,
                "unique_entry_dates": g["unique_entry_dates"],
                "win_rate": st.win_rate,
                "mean_net_return": st.mean_net_return,
                "t_stat": st.t_stat,
                "clustered_t_stat": g["clustered_t_stat"],
                "total_return_pct": st.total_return_pct,
                "max_drawdown_pct": st.max_drawdown_pct,
                "avg_roundtrip_cost_bps": st.avg_roundtrip_cost_bps,
                "passed": g["passed_portfolio_gate_a"],
            },
            "oos": None,
        }
        if r["oos_pack"]:
            op = r["oos_pack"]
            ores = op["res"]
            ost = ores["stats"]
            out["oos"] = {
                "trade_count": ost.trade_count,
                "unique_entry_dates": ores["unique_entry_dates"],
                "win_rate": ost.win_rate,
                "mean_net_return": ost.mean_net_return,
                "t_stat": ost.t_stat,
                "clustered_t_stat": ores["clustered_t_stat"],
                "total_return_pct": ost.total_return_pct,
                "max_drawdown_pct": ost.max_drawdown_pct,
                "avg_roundtrip_cost_bps": ost.avg_roundtrip_cost_bps,
                "stress_clustered_t_stat": op["stress"]["clustered_t_stat"],
                "ex_semi_clustered_t_stat": op["ex_semi"]["clustered_t_stat"] if op["ex_semi"] else None,
                "yearly": op["yearly"],
                "ex_best_year": op["ex_best_year"],
                "passed_oos": op["passed_oos"],
            }
        return out

    json_payload = {
        "events": [_serialize_event(r) for r in event_results],
        "portfolios": [
            {
                "strategy_id": r["spec"].strategy_id,
                "market": r["spec"].market,
                "paradigm": "WEIGHT_REBAL_PORTFOLIO",
                "is": r["is"],
                "is_nocash": r["is_nocash"],
                "oos": r["oos_pack"]["res"] if r["oos_pack"] else None,
                "oos_nocash": r["oos_pack"]["nocash"] if r["oos_pack"] else None,
                "oos_stress": r["oos_pack"]["stress"] if r["oos_pack"] else None,
                "oos_ex_semi": r["oos_pack"]["ex_semi"] if r["oos_pack"] else None,
                "passed_oos": r["oos_pack"]["passed_oos"] if r["oos_pack"] else False,
            }
            for r in port_results
        ],
    }
    (ROOT_DIR / "reports" / "batch_13_results.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
