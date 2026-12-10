"""Run Batch 12B Asymmetric Equity-Core + Rate-Adaptive Bond/Gold Strategies and merge Batch 12 audit."""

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
from desk.models import now_utc8_iso  # noqa: E402
from scripts.run_batch_12_portfolio import (  # noqa: E402
    _load_cached_etfs,
    _load_extra_dir,
    _passes_strict_bar,
    _timeline_of,
    _truncate_macro,
)
from strategies.research_batch_12_portfolio import (  # noqa: E402
    SPEC_US_6040_ADAPTIVE_V12B,
    SPEC_US_ASYM_ERC_V12B,
    build_us_asym_erc_weights,
    build_us_causal_rate_series,
    build_us_lowvol_6040_adaptive_weights,
    verify_causal_weights,
)


def main() -> int:
    factors_dir = ROOT_DIR / "data" / "factors"
    b10_dir = factors_dir / "batch10"

    us_etfs, us_etf_map = _load_cached_etfs("US")
    for sym, df in _load_extra_dir(b10_dir / "us_factor_etfs", "US").items():
        us_etfs[sym] = df
        us_etf_map[sym] = True

    us_macro_df = pd.read_csv(factors_dir / "us_macro_1d.csv")
    us_in, us_oos = _split_frames_chronological(us_etfs, 0.70)
    us_is_cutoff = pd.Timestamp(max(df["timestamp"].max() for df in us_in.values() if not df.empty)).tz_convert("America/New_York").strftime("%Y-%m-%d")
    us_macro_is = _truncate_macro(us_macro_df, us_is_cutoff)

    us_tl_full = _timeline_of(us_etfs)
    us_tl_is = _timeline_of(us_in)
    us_cash_full, us_rf_full = build_us_causal_rate_series(us_tl_full, us_macro_df, cash_spread_bps=15.0)
    us_cash_is, us_rf_is = build_us_causal_rate_series(us_tl_is, us_macro_is, cash_spread_bps=15.0)

    builders = [
        (
            SPEC_US_ASYM_ERC_V12B,
            build_us_asym_erc_weights(us_in, us_macro_is),
            build_us_asym_erc_weights(us_etfs, us_macro_df),
        ),
        (
            SPEC_US_6040_ADAPTIVE_V12B,
            build_us_lowvol_6040_adaptive_weights(us_in),
            build_us_lowvol_6040_adaptive_weights(us_etfs),
        ),
    ]

    for spec, w_is, w_full in builders:
        verify_causal_weights(w_full, w_is)

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    b12_json_path = ROOT_DIR / "reports" / "batch_12_results.json"
    prior_results = json.loads(b12_json_path.read_text(encoding="utf-8")) if b12_json_path.exists() else []
    prior_results = [r for r in prior_results if r["strategy_id"] not in {b[0].strategy_id for b in builders}]

    new_records = []
    for spec, w_is, w_full in builders:
        spec.validate()
        rebal_n = int(spec.params["rebal_days"])
        drift_th = float(spec.params["drift_threshold"])
        max_w = float(spec.params["max_single_w"])

        is_res = simulate_weight_rebalance_split(
            us_in, w_is, "US", "IN_SAMPLE_70_REBAL_CASH",
            is_etf_map=us_etf_map, rebalance_every_n_days=rebal_n,
            benchmark_symbol="SPY", cash_rate_series=us_cash_is,
            rf_rate_series=us_rf_is, max_single_weight=max_w,
            drift_threshold=drift_th,
        )
        is_nocash = simulate_weight_rebalance_split(
            us_in, w_is, "US", "IN_SAMPLE_70_REBAL_NOCASH",
            is_etf_map=us_etf_map, rebalance_every_n_days=rebal_n,
            benchmark_symbol="SPY", cash_rate_series=None,
            rf_rate_series=us_rf_is, max_single_weight=max_w,
            drift_threshold=drift_th,
        )
        is_gate_pass = _passes_strict_bar(is_res)
        with is_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "tested_at": pd.Timestamp.now("UTC").isoformat(),
                        "strategy_id": spec.strategy_id,
                        "market": "US",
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
                raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec.strategy_id} already locked!")
            oos_res = simulate_weight_rebalance_split(
                us_oos, w_full, "US", "OOS_30_REBAL_CASH",
                is_etf_map=us_etf_map, rebalance_every_n_days=rebal_n,
                benchmark_symbol="SPY", cash_rate_series=us_cash_full,
                rf_rate_series=us_rf_full, max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            oos_nocash = simulate_weight_rebalance_split(
                us_oos, w_full, "US", "OOS_30_REBAL_NOCASH",
                is_etf_map=us_etf_map, rebalance_every_n_days=rebal_n,
                benchmark_symbol="SPY", cash_rate_series=None,
                rf_rate_series=us_rf_full, max_single_weight=max_w,
                drift_threshold=drift_th,
            )
            oos_stress = simulate_weight_rebalance_split(
                us_oos, w_full, "US", "OOS_30_REBAL_STRESS",
                is_etf_map=us_etf_map, rebalance_every_n_days=rebal_n,
                us_side_bps=15.0,
                benchmark_symbol="SPY", cash_rate_series=us_cash_full,
                rf_rate_series=us_rf_full, max_single_weight=max_w,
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

        new_records.append(
            {
                "strategy_id": spec.strategy_id,
                "market": "US",
                "is": is_res,
                "is_nocash": is_nocash,
                "oos": oos_res,
                "oos_nocash": oos_nocash,
                "oos_stress": oos_stress,
            }
        )

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    all_results = prior_results + new_records
    b12_json_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    passed_is = sum(1 for r in all_results if r["oos"] is not None)
    passed_oos = sum(1 for r in all_results if r["oos"] is not None and _passes_strict_bar(r["oos"]))

    lines = [
        f"[TEST SUMMARY] 本次共测试纯 ETF 组合配置想法: {len(all_results)} (Batch 12A: 6 + Batch 12B: 2) | 通过 Gate A (70% IS 超额日 t>3.0 & 周期 t>2.0 & 跑赢纯现金): {passed_is} | 30% OOS 硬线通过数: {passed_oos}",
        "",
        f"# Research Batch 12 跨资产纯 ETF 风险平价 + 现金生息核算完整审计报告 ({now_utc8_iso()})",
        "",
        "## 核心实验设定（全链路严格防未来 & 防现金吃息虚增 t 值）",
        "- **零个股幸存者偏差**：美股纯 32 ETF（`2011-11-28 ~ 2026-11-27`，IS 截止 `2022-05-24`）；A 股纯 18 免印花税 ETF（`2014-01-02 ~ 2026-11-27`，IS 截止 `2023-01-05`）。",
        "- **因果现金生息与防作弊统计**：",
        "  - 美股闲置现金按 `T-1` 滞后 `max(0, ^IRX - 15 bps)` 逐日历日计息（`rf` 基准用未扣减 `^IRX`）。",
        "  - A 股闲置现金按 `T-1` 滞后 `max(0, cn_2y_lag1 - 50 bps)` 逐日历日计息（`rf` 基准用 `cn_2y_lag1 - 30 bps`，高于现金息确保纯空仓无法刷出正超额 `t`）。",
        "  - 全部 8 组策略均通过「价格 + 宏观表同步截断至 IS 末日」零未来函数校验（`max_diff <= 1e-6`），引擎层强制单标的权重 `<= 35%`、总权重 `<= 100%`（零杠杆）、真实整数股/100股整手、双边全成本实扣与漂移死区降换手。",
        "",
        "## Gate A · 70% 样本内表现（含现金生息 vs 0% 现金对照 & 同期基准）",
        "",
        "| 策略 ID | 市场 | IS CAGR (0%息对照) | 纯现金 CAGR | 超额 Sharpe | 超额日 `t` (总日 `t`) | 超额周期 `t` | 回撤 (基准回撤) | 平均现金 / 息贡献(bps) / 成本(bps) | 基准 CAGR / 超额 Sharpe / IR | Gate A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in all_results:
        i = r["is"]
        nc = r["is_nocash"]
        st = "✅ 晋级 OOS" if r["oos"] is not None else "❌ IS 淘汰(未动 OOS)"
        bench_str = f"{i.get('benchmark','')}: {i.get('bench_cagr_pct',0):+.2%} / {i.get('bench_excess_sharpe',0):.2f} / IR {i.get('information_ratio',0):+.2f}"
        lines.append(
            f"| `{r['strategy_id']}` | {r['market']} | {i['cagr_pct']:+.2%} ({nc['cagr_pct']:+.2%}) | {i['cash_only_cagr_pct']:+.2%} | "
            f"{i['excess_sharpe']:.2f} | {i['excess_daily_t_stat']:.2f} ({i['daily_t_stat']:.2f}) | {i['excess_period_t_stat']:.2f} | "
            f"-{i['max_drawdown_pct']:.2%} (-{i.get('bench_max_dd_pct',0):.2%}) | "
            f"{i['avg_cash_weight_pct']:.0%} / +{i['cash_interest_ann_bps']:.0f} / -{i['ann_cost_bps']:.1f} | "
            f"{bench_str} | {st} |"
        )

    if any(r["oos"] is not None for r in all_results):
        lines.extend(
            [
                "",
                "## Gate B · 30% 样本外单次锁死表现 vs 同期基准与成本压力测试",
                "",
                "| 策略 ID | 市场 | OOS CAGR (0%息对照) | 纯现金 CAGR | 超额 Sharpe | 超额日 `t` (总日 `t`) | 超额周期 `t` | OOS 回撤 (基准回撤 / 缩减) | 调仓次 / 息贡献 / 成本(bps) | 压力成本超额日 `t` | 基准 CAGR / 超额 Sharpe / IR | 裁决 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in all_results:
            o = r["oos"]
            if o is None:
                continue
            onc = r["oos_nocash"]
            ost = r["oos_stress"]
            ok = _passes_strict_bar(o)
            st = "✅ 过 OOS 硬线(待冷审 Verifier)" if ok else "❌ OOS 未过硬线(永久锁死)"
            bench_str = f"{o.get('benchmark','')}: {o.get('bench_cagr_pct',0):+.2%} / {o.get('bench_excess_sharpe',0):.2f} / IR {o.get('information_ratio',0):+.2f}"
            lines.append(
                f"| `{r['strategy_id']}` | {r['market']} | {o['cagr_pct']:+.2%} ({onc['cagr_pct']:+.2%}) | {o['cash_only_cagr_pct']:+.2%} | "
                f"{o['excess_sharpe']:.2f} | {o['excess_daily_t_stat']:.2f} ({o['daily_t_stat']:.2f}) | {o['excess_period_t_stat']:.2f} | "
                f"-{o['max_drawdown_pct']:.2%} (-{o.get('bench_max_dd_pct',0):.2%} / {o.get('dd_reduction_pct',0):+.0%}) | "
                f"{o['rebalance_count']} / +{o['cash_interest_ann_bps']:.0f} / -{o['ann_cost_bps']:.1f} | "
                f"{ost['excess_daily_t_stat']:.2f} | {bench_str} | {st} |"
            )

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_12_audit.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
