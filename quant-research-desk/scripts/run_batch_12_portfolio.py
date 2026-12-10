"""Run Batch 12 Cross-Asset Pure-ETF Risk Parity + Causal Cash Interest Backtests.

Strict Protocol:
1. Full-chain zero-lookahead truncation verification (both OHLCV & macro tables truncated to IS cutoff).
2. Gate A on 70% IS ONLY (strict excess-over-rf daily t > 3.0, raw daily t > 3.0, excess period t > 2.0,
   positive CAGR over cash-only, max drawdown < 30%). Every trial logged to reports/is_trial_ledger.jsonl.
3. Single-shot 30% OOS ONLY for Gate-A passers; permanently locked in reports/oos_lock_ledger.json.
4. Parallel display of zero-cash-interest counterfactual, cash-interest contribution, cost sensitivity,
   and relative-to-benchmark (SPY / 510300.SH) metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from scripts.fetch_long_universe import US_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import is_cn_etf  # noqa: E402
from strategies.research_batch_12_portfolio import (  # noqa: E402
    SPEC_CN_CORE_ERC_V12,
    SPEC_CN_RATE_TSMOM_V12,
    SPEC_US_CANARY_V12,
    SPEC_US_CLUSTER_ERC_V12,
    SPEC_US_DEFENSIVE_BAB_V12,
    SPEC_US_TSMOM_RP_V12,
    build_cn_causal_rate_series,
    build_cn_core_erc_weights,
    build_cn_rate_tsmom_weights,
    build_us_canary_weights,
    build_us_causal_rate_series,
    build_us_cluster_erc_weights,
    build_us_defensive_bab_weights,
    build_us_tsmom_rp_weights,
    verify_causal_weights,
)


def _load_cached_etfs(market: MarketType) -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / "1d"
    us_etfs = {item.symbol for item in US_LONG_UNIVERSE if item.asset_class == "etf"}
    frames: dict[str, pd.DataFrame] = {}
    etf_map: dict[str, bool] = {}
    for p in sorted(raw_dir.glob("*.csv")):
        sym = p.stem
        is_etf = is_cn_etf(sym) if market == "CN" else (sym in us_etfs)
        if not is_etf:
            continue
        frames[sym] = standardize_ohlcv(pd.read_csv(p), market=market, timeframe="1d", symbol=sym)
        etf_map[sym] = True
    return frames, etf_map


def _load_extra_dir(directory: Path, market: MarketType) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for p in sorted(directory.glob("*.csv")):
        out[p.stem] = standardize_ohlcv(pd.read_csv(p), market=market, timeframe="1d", symbol=p.stem)
    return out


def _timeline_of(frames: dict[str, pd.DataFrame]) -> pd.Index:
    ts_set = set()
    for df in frames.values():
        if df is not None and not df.empty:
            ts_set.update(pd.to_datetime(df["timestamp"]))
    return pd.Index(sorted(ts_set))


def _truncate_macro(df: pd.DataFrame, cutoff_date_str: str) -> pd.DataFrame:
    out = df.copy()
    d = pd.to_datetime(out["date"]).dt.normalize()
    return out.loc[d <= pd.Timestamp(cutoff_date_str)].reset_index(drop=True)


def _passes_strict_bar(res: dict) -> bool:
    return bool(
        res["excess_daily_t_stat"] > 3.0
        and res["daily_t_stat"] > 3.0
        and res["excess_period_t_stat"] > 2.0
        and res["excess_over_cash_cagr_pct"] > 0.0
        and res["max_drawdown_pct"] < 0.30
    )


def main() -> int:
    factors_dir = ROOT_DIR / "data" / "factors"
    b10_dir = factors_dir / "batch10"

    us_etfs, us_etf_map = _load_cached_etfs("US")
    for sym, df in _load_extra_dir(b10_dir / "us_factor_etfs", "US").items():
        us_etfs[sym] = df
        us_etf_map[sym] = True

    cn_etfs, cn_etf_map = _load_cached_etfs("CN")
    for sym, df in _load_extra_dir(b10_dir / "cn_bond_etfs", "CN").items():
        cn_etfs[sym] = df
        cn_etf_map[sym] = True

    us_macro_df = pd.read_csv(factors_dir / "us_macro_1d.csv")
    cn_bond_yield_df = pd.read_csv(factors_dir / "cn_bond_us_yield_1d.csv")
    cn_margin_df = pd.read_csv(factors_dir / "cn_margin_1d.csv")
    csi300_pe_df = pd.read_csv(b10_dir / "csi300_pe_lg.csv")

    us_in, us_oos = _split_frames_chronological(us_etfs, 0.70)
    cn_in, cn_oos = _split_frames_chronological(cn_etfs, 0.70)

    us_is_cutoff = pd.Timestamp(max(df["timestamp"].max() for df in us_in.values() if not df.empty)).tz_convert("America/New_York").strftime("%Y-%m-%d")
    cn_is_cutoff = pd.Timestamp(max(df["timestamp"].max() for df in cn_in.values() if not df.empty)).tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")

    us_macro_is = _truncate_macro(us_macro_df, us_is_cutoff)
    cn_bond_is = _truncate_macro(cn_bond_yield_df, cn_is_cutoff)
    cn_margin_is = _truncate_macro(cn_margin_df, cn_is_cutoff)
    csi300_pe_is = _truncate_macro(csi300_pe_df, cn_is_cutoff)

    # Build causal cash & risk-free rate series (verify full prefix == IS-only too!)
    us_tl_full = _timeline_of(us_etfs)
    us_tl_is = _timeline_of(us_in)
    us_cash_full, us_rf_full = build_us_causal_rate_series(us_tl_full, us_macro_df, cash_spread_bps=15.0)
    us_cash_is, us_rf_is = build_us_causal_rate_series(us_tl_is, us_macro_is, cash_spread_bps=15.0)
    assert (us_cash_full.reindex(us_tl_is) - us_cash_is).abs().max() < 1e-12, "US cash rate lookahead!"

    cn_tl_full = _timeline_of(cn_etfs)
    cn_tl_is = _timeline_of(cn_in)
    cn_cash_full, cn_rf_full = build_cn_causal_rate_series(cn_tl_full, cn_bond_yield_df, cash_spread_bps=50.0, rf_spread_bps=30.0)
    cn_cash_is, cn_rf_is = build_cn_causal_rate_series(cn_tl_is, cn_bond_is, cash_spread_bps=50.0, rf_spread_bps=30.0)
    assert (cn_cash_full.reindex(cn_tl_is) - cn_cash_is).abs().max() < 1e-12, "CN cash rate lookahead!"

    # Build weights & strictly verify zero lookahead on EVERY strategy (both prices + macro truncated)
    builders = [
        (
            SPEC_US_CLUSTER_ERC_V12,
            us_in, us_oos, us_etf_map, "SPY",
            us_cash_is, us_rf_is, us_cash_full, us_rf_full,
            build_us_cluster_erc_weights(us_in, us_macro_is, target_vol=0.09),
            build_us_cluster_erc_weights(us_etfs, us_macro_df, target_vol=0.09),
        ),
        (
            SPEC_US_DEFENSIVE_BAB_V12,
            us_in, us_oos, us_etf_map, "SPY",
            us_cash_is, us_rf_is, us_cash_full, us_rf_full,
            build_us_defensive_bab_weights(us_in, us_macro_is, target_vol=0.085),
            build_us_defensive_bab_weights(us_etfs, us_macro_df, target_vol=0.085),
        ),
        (
            SPEC_US_TSMOM_RP_V12,
            us_in, us_oos, us_etf_map, "SPY",
            us_cash_is, us_rf_is, us_cash_full, us_rf_full,
            build_us_tsmom_rp_weights(us_in, us_macro_is, target_vol=0.09),
            build_us_tsmom_rp_weights(us_etfs, us_macro_df, target_vol=0.09),
        ),
        (
            SPEC_US_CANARY_V12,
            us_in, us_oos, us_etf_map, "SPY",
            us_cash_is, us_rf_is, us_cash_full, us_rf_full,
            build_us_canary_weights(us_in, us_macro_is, target_vol=0.095),
            build_us_canary_weights(us_etfs, us_macro_df, target_vol=0.095),
        ),
        (
            SPEC_CN_CORE_ERC_V12,
            cn_in, cn_oos, cn_etf_map, "510300.SH",
            cn_cash_is, cn_rf_is, cn_cash_full, cn_rf_full,
            build_cn_core_erc_weights(cn_in, cn_bond_is, cn_margin_is, csi300_pe_is, target_vol=0.07),
            build_cn_core_erc_weights(cn_etfs, cn_bond_yield_df, cn_margin_df, csi300_pe_df, target_vol=0.07),
        ),
        (
            SPEC_CN_RATE_TSMOM_V12,
            cn_in, cn_oos, cn_etf_map, "510300.SH",
            cn_cash_is, cn_rf_is, cn_cash_full, cn_rf_full,
            build_cn_rate_tsmom_weights(cn_in, cn_bond_is, target_vol=0.075),
            build_cn_rate_tsmom_weights(cn_etfs, cn_bond_yield_df, target_vol=0.075),
        ),
    ]

    for spec, *_rest, w_is, w_full in builders:
        verify_causal_weights(w_full, w_is)

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    results = []
    for (
        spec, in_f, oos_f, etf_m, bench,
        cash_is, rf_is, cash_full, rf_full,
        w_is, w_full,
    ) in builders:
        spec.validate()
        rebal_n = int(spec.params.get("rebal_days", 20))
        drift_th = float(spec.params.get("drift_threshold", 0.08))
        max_w = float(spec.params.get("max_single_w", 0.35))

        is_res = simulate_weight_rebalance_split(
            in_f, w_is, spec.market, "IN_SAMPLE_70_REBAL_CASH",
            is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
            benchmark_symbol=bench, cash_rate_series=cash_is,
            rf_rate_series=rf_is, max_single_weight=max_w,
            drift_threshold=drift_th,
        )
        # Counterfactual with 0% cash interest (transparent attribution)
        is_nocash = simulate_weight_rebalance_split(
            in_f, w_is, spec.market, "IN_SAMPLE_70_REBAL_NOCASH",
            is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
            benchmark_symbol=bench, cash_rate_series=None,
            rf_rate_series=rf_is, max_single_weight=max_w,
            drift_threshold=drift_th,
        )

        is_gate_pass = _passes_strict_bar(is_res)
        with is_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "tested_at": pd.Timestamp.now("UTC").isoformat(),
                        "strategy_id": spec.strategy_id,
                        "market": spec.market,
                        "params_hash": _params_hash(spec.params),
                        "mode": "WEIGHT_REBAL_CASH_GATE_A",
                        "cagr_pct": is_res["cagr_pct"],
                        "cash_only_cagr_pct": is_res["cash_only_cagr_pct"],
                        "excess_sharpe": is_res["excess_sharpe"],
                        "raw_sharpe": is_res["raw_sharpe"],
                        "excess_daily_t_stat": is_res["excess_daily_t_stat"],
                        "daily_t_stat": is_res["daily_t_stat"],
                        "excess_period_t_stat": is_res["excess_period_t_stat"],
                        "max_drawdown_pct": is_res["max_drawdown_pct"],
                        "information_ratio": is_res.get("information_ratio"),
                        "passed_gate_a": is_gate_pass,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        oos_res = None
        oos_nocash = None
        oos_stress = None
        if is_gate_pass:
            if spec.strategy_id in ledger:
                raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec.strategy_id} already locked in oos_lock_ledger.json!")
            oos_res = simulate_weight_rebalance_split(
                oos_f, w_full, spec.market, "OOS_30_REBAL_CASH",
                is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
                benchmark_symbol=bench, cash_rate_series=cash_full,
                rf_rate_series=rf_full, max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            oos_nocash = simulate_weight_rebalance_split(
                oos_f, w_full, spec.market, "OOS_30_REBAL_NOCASH",
                is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
                benchmark_symbol=bench, cash_rate_series=None,
                rf_rate_series=rf_full, max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            # Cost stress test (+50% friction: US 15 bps/side, CN 10 bps slip)
            oos_stress = simulate_weight_rebalance_split(
                oos_f, w_full, spec.market, "OOS_30_REBAL_STRESS",
                is_etf_map=etf_m, rebalance_every_n_days=rebal_n,
                us_side_bps=15.0, cn_slippage_bps=10.0,
                benchmark_symbol=bench, cash_rate_series=cash_full,
                rf_rate_series=rf_full, max_single_weight=max_w,
                drift_threshold=drift_th,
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
                "oos_cash_only_cagr_pct": oos_res["cash_only_cagr_pct"],
                "oos_max_dd_pct": oos_res["max_drawdown_pct"],
                "oos_trades": oos_res["rebalance_count"],
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }

        results.append(
            {
                "spec": spec,
                "is": is_res,
                "is_nocash": is_nocash,
                "oos": oos_res,
                "oos_nocash": oos_nocash,
                "oos_stress": oos_stress,
            }
        )

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    passed_is = sum(1 for r in results if r["oos"] is not None)
    passed_oos = sum(1 for r in results if r["oos"] is not None and _passes_strict_bar(r["oos"]))

    lines = [
        f"[TEST SUMMARY] 本次共测试纯 ETF 组合配置想法: {len(builders)} | 通过 Gate A (70% IS 超额日 t>3.0 & 周期 t>2.0 & 跑赢纯现金): {passed_is} | 30% OOS 硬线通过数: {passed_oos}",
        "",
        f"# Research Batch 12 跨资产纯 ETF 风险平价 + 现金生息核算审计报告 ({now_utc8_iso()})",
        "",
        "## 核心实验设定（全链路严格防未来 & 防现金吃息虚增 t 值）",
        "- **零个股幸存者偏差**：美股纯 32 ETF（`2011-11-28 ~ 2026-11-27`，IS 截止 `2022-05-24`）；A 股纯 18 免印花税 ETF（`2014-01-02 ~ 2026-11-27`，IS 截止 `2023-01-05`）。",
        "- **因果现金生息与防作弊统计**：",
        "  - 美股闲置现金按 `T-1` 滞后 `max(0, ^IRX - 15 bps)` 逐日历日计息（`rf` 基准用未扣减 `^IRX`）。",
        "  - A 股闲置现金按 `T-1` 滞后 `max(0, cn_2y_lag1 - 50 bps)` 逐日历日计息（`rf` 基准用 `cn_2y_lag1 - 30 bps`，高于现金息确保纯空仓无法刷出正超额 `t`）。",
        "  - 所有 6 组策略均已通过「价格 + 宏观表同步截断至 IS 末日」零未来函数校验（`max_diff <= 1e-6`），引擎层强制单标的权重 `<= 35%`、总权重 `<= 100%`（零杠杆）、真实整数股/100股整手、双边全成本实扣与 `8%` 漂移死区降换手。",
        "",
        "## Gate A · 70% 样本内表现（含现金生息 vs 0% 现金对照 & 同期基准）",
        "",
        "| 策略 ID | 市场 | IS CAGR (0%息对照) | 纯现金 CAGR | 超额 Sharpe | 超额日 `t` (总日 `t`) | 超额周期 `t` | 回撤 (基准回撤) | 平均现金 / 息贡献(bps) / 成本(bps) | 基准 CAGR / 超额 Sharpe / IR | Gate A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        s = r["spec"]
        i = r["is"]
        nc = r["is_nocash"]
        st = "✅ 晋级 OOS" if r["oos"] is not None else "❌ IS 淘汰(未动 OOS)"
        bench_str = f"{i.get('benchmark','')}: {i.get('bench_cagr_pct',0):+.2%} / {i.get('bench_excess_sharpe',0):.2f} / IR {i.get('information_ratio',0):+.2f}"
        lines.append(
            f"| `{s.strategy_id}` | {s.market} | {i['cagr_pct']:+.2%} ({nc['cagr_pct']:+.2%}) | {i['cash_only_cagr_pct']:+.2%} | "
            f"{i['excess_sharpe']:.2f} | {i['excess_daily_t_stat']:.2f} ({i['daily_t_stat']:.2f}) | {i['excess_period_t_stat']:.2f} | "
            f"-{i['max_drawdown_pct']:.2%} (-{i.get('bench_max_dd_pct',0):.2%}) | "
            f"{i['avg_cash_weight_pct']:.0%} / +{i['cash_interest_ann_bps']:.0f} / -{i['ann_cost_bps']:.1f} | "
            f"{bench_str} | {st} |"
        )

    if any(r["oos"] is not None for r in results):
        lines.extend(
            [
                "",
                "## Gate B · 30% 样本外单次锁死表现 vs 同期基准与成本压力测试",
                "",
                "| 策略 ID | 市场 | OOS CAGR (0%息对照) | 纯现金 CAGR | 超额 Sharpe | 超额日 `t` (总日 `t`) | 超额周期 `t` | OOS 回撤 (基准回撤 / 缩减) | 调仓次 / 息贡献 / 成本(bps) | 压力成本超额日 `t` | 基准 CAGR / 超额 Sharpe / IR | 裁决 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in results:
            o = r["oos"]
            if o is None:
                continue
            onc = r["oos_nocash"]
            ost = r["oos_stress"]
            ok = _passes_strict_bar(o)
            st = "✅ 过 OOS 硬线(待冷审 Verifier)" if ok else "❌ OOS 未过硬线(永久锁死)"
            bench_str = f"{o.get('benchmark','')}: {o.get('bench_cagr_pct',0):+.2%} / {o.get('bench_excess_sharpe',0):.2f} / IR {o.get('information_ratio',0):+.2f}"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {r['spec'].market} | {o['cagr_pct']:+.2%} ({onc['cagr_pct']:+.2%}) | {o['cash_only_cagr_pct']:+.2%} | "
                f"{o['excess_sharpe']:.2f} | {o['excess_daily_t_stat']:.2f} ({o['daily_t_stat']:.2f}) | {o['excess_period_t_stat']:.2f} | "
                f"-{o['max_drawdown_pct']:.2%} (-{o.get('bench_max_dd_pct',0):.2%} / {o.get('dd_reduction_pct',0):+.0%}) | "
                f"{o['rebalance_count']} / +{o['cash_interest_ann_bps']:.0f} / -{o['ann_cost_bps']:.1f} | "
                f"{ost['excess_daily_t_stat']:.2f} | {bench_str} | {st} |"
            )

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_12_audit.md").write_text(md, encoding="utf-8")
    (ROOT_DIR / "reports" / "batch_12_results.json").write_text(
        json.dumps(
            [
                {
                    "strategy_id": r["spec"].strategy_id,
                    "market": r["spec"].market,
                    "is": r["is"],
                    "is_nocash": r["is_nocash"],
                    "oos": r["oos"],
                    "oos_nocash": r["oos_nocash"],
                    "oos_stress": r["oos_stress"],
                }
                for r in results
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
