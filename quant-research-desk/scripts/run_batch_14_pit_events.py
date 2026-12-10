"""Run Batch 14 PIT Fundamental Moat Event-Driven Strategies (Strict 3-Slot Portfolio Gate A + Single-Shot OOS + Red-Team).

1. Full-chain zero-lookahead truncation verification across all 5 strategies (OHLCV + PIT tables truncated to IS cutoff).
2. Strict Portfolio Gate A (3 slots + 1-per-cluster + vol decay + clustered t > 3.0 & unique_entry_dates >= 100).
3. Single-shot 30% OOS ONLY for Gate-A passers; permanently locked in reports/oos_lock_ledger.json.
4. Mandatory Red-Team checks on any OOS run: ex-US_SEMI, +50% cost stress, yearly breakdown, ex-best-year.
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
    run_portfolio_gate_a_screen,
    simulate_portfolio_split,
)
from desk.fundamentals import load_cn_fundamentals, load_us_fundamentals, truncate_pit_table  # noqa: E402
from desk.models import now_utc8_iso  # noqa: E402
from scripts.run_batch_13_fundamentals import (  # noqa: E402
    _ex_best_year_stats,
    _load_market_frames,
    _verify_event_frames_causal,
    _yearly_trade_breakdown,
)
from strategies.research_batch_14_pit_events import (  # noqa: E402
    SPEC_CN_FILING_DRIFT_V14,
    SPEC_CN_QVAL_BREAKOUT_V14,
    SPEC_US_CONSEC_SUE_DIP_V14,
    SPEC_US_QMJ_DIP_V14,
    SPEC_US_SUE_SWING_V14,
    prepare_cn_batch14_frames,
    prepare_us_batch14_frames,
    signal_cn_post_filing_quality_drift_v14,
    signal_cn_qval_breakout_trend_v14,
    signal_us_consec_sue_liquidity_v14,
    signal_us_consec_sue_rev_swing_v14,
    signal_us_qmj_moat_cross_dip_v14,
)


def main() -> int:
    us_stocks, us_etfs, us_clusters, us_is_etf = _load_market_frames("US")
    cn_stocks, cn_etfs, cn_clusters, cn_is_etf = _load_market_frames("CN")

    us_sec_df, us_earn_df = load_us_fundamentals()
    cn_pit_df = load_cn_fundamentals()

    us_all_in, _ = _split_frames_chronological({**us_stocks, **us_etfs}, 0.70)
    cn_all_in, _ = _split_frames_chronological({**cn_stocks, **cn_etfs}, 0.70)
    us_st_in = {k: v for k, v in us_all_in.items() if k in us_stocks}
    cn_st_in = {k: v for k, v in cn_all_in.items() if k in cn_stocks}

    us_is_cutoff = pd.Timestamp(max(df["timestamp"].max() for df in us_all_in.values() if not df.empty)).tz_convert("America/New_York").strftime("%Y-%m-%d")
    cn_is_cutoff = pd.Timestamp(max(df["timestamp"].max() for df in cn_all_in.values() if not df.empty)).tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")

    us_sec_is = truncate_pit_table(us_sec_df, us_is_cutoff)
    us_earn_is = truncate_pit_table(us_earn_df, us_is_cutoff)
    cn_pit_is = truncate_pit_table(cn_pit_df, cn_is_cutoff)

    print("Preparing & verifying full-chain zero-lookahead Batch 14 frames...", flush=True)
    us_full = prepare_us_batch14_frames(us_stocks, us_etfs["SPY"], us_sec_df, us_earn_df)
    us_is_only = prepare_us_batch14_frames(us_st_in, us_all_in["SPY"], us_sec_is, us_earn_is)
    cn_full = prepare_cn_batch14_frames(cn_stocks, cn_etfs["510300.SH"], cn_pit_df)
    cn_is_only = prepare_cn_batch14_frames(cn_st_in, cn_all_in["510300.SH"], cn_pit_is)

    # Strict zero-lookahead check across all 5 strategies
    _verify_event_frames_causal(us_full, us_is_only, signal_us_consec_sue_liquidity_v14, SPEC_US_CONSEC_SUE_DIP_V14.params)
    _verify_event_frames_causal(us_full, us_is_only, signal_us_qmj_moat_cross_dip_v14, SPEC_US_QMJ_DIP_V14.params)
    _verify_event_frames_causal(us_full, us_is_only, signal_us_consec_sue_rev_swing_v14, SPEC_US_SUE_SWING_V14.params)
    _verify_event_frames_causal(cn_full, cn_is_only, signal_cn_post_filing_quality_drift_v14, SPEC_CN_FILING_DRIFT_V14.params)
    _verify_event_frames_causal(cn_full, cn_is_only, signal_cn_qval_breakout_trend_v14, SPEC_CN_QVAL_BREAKOUT_V14.params)
    print("Zero-lookahead truncation check PASSED 5/5.", flush=True)

    _, us_oos = _split_frames_chronological(us_full, 0.70)
    _, cn_oos = _split_frames_chronological(cn_full, 0.70)

    configs = [
        (SPEC_US_CONSEC_SUE_DIP_V14, us_full, us_oos, signal_us_consec_sue_liquidity_v14, us_is_etf, us_clusters),
        (SPEC_US_QMJ_DIP_V14, us_full, us_oos, signal_us_qmj_moat_cross_dip_v14, us_is_etf, us_clusters),
        (SPEC_US_SUE_SWING_V14, us_full, us_oos, signal_us_consec_sue_rev_swing_v14, us_is_etf, us_clusters),
        (SPEC_CN_FILING_DRIFT_V14, cn_full, cn_oos, signal_cn_post_filing_quality_drift_v14, cn_is_etf, cn_clusters),
        (SPEC_CN_QVAL_BREAKOUT_V14, cn_full, cn_oos, signal_cn_qval_breakout_trend_v14, cn_is_etf, cn_clusters),
    ]

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    results = []
    for spec, full_f, oos_f, sig_fn, etf_m, cl_m in configs:
        print(f"[Gate A] Running {spec.strategy_id}...", flush=True)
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
        results.append({"spec": spec, "gate_a": gate_a, "oos_pack": oos_pack})

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    ga_passed = sum(1 for r in results if r["oos_pack"] is not None)
    oos_passed = sum(1 for r in results if r["oos_pack"] and r["oos_pack"]["passed_oos"])

    lines = [
        f"[TEST SUMMARY] 本次共测试 PIT 基本面事件策略: {len(results)} (美股 3 + A 股含 21 退市 2) | 通过 Portfolio Gate A: {ga_passed} | 通过 30% OOS 硬线: {oos_passed}",
        "",
        f"# Research Batch 14 · PIT 基本面护城河事件驱动审计报告 ({now_utc8_iso()})",
        "",
        "- **严格组合级并发门槛**：全部走 `run_portfolio_gate_a_screen`（3 仓位并发 + 单赛道 1 槽 + `atr_ratio > 1.5` 高波降仓 + `clustered_t > 3.0` & 独立入场日 `>= 100`）。",
        "- **全链路零未来校验**：5/5 策略通过价格 + PIT 财报同步截断至 IS 末日校验。",
        "",
        "## Gate A · 70% 样本内表现（真实 3 仓并发 + 单赛道 1 槽 + 高波降仓）",
        "",
        "| 策略 ID | 市场 | IS 笔数 | 独立入场日 | 胜率 | 均净收益 | 常规 `t` | **日聚类 `t`** | 总收益 | 最大回撤 | 均成本(bps) | Gate A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        s = r["spec"]
        g = r["gate_a"]
        st = g["stats"]
        flag = "✅ 晋级 OOS" if r["oos_pack"] is not None else "❌ IS 淘汰(未动 OOS)"
        lines.append(
            f"| `{s.strategy_id}` | {s.market} | {st.trade_count} | {g['unique_entry_dates']} | {st.win_rate:.1%} | "
            f"{st.mean_net_return:+.3%} | {st.t_stat:.3f} | **{g['clustered_t_stat']:.3f}** | "
            f"{st.total_return_pct:+.2%} | -{st.max_drawdown_pct:.2%} | {st.avg_roundtrip_cost_bps:.1f} | {flag} |"
        )

    if any(r["oos_pack"] is not None for r in results):
        lines.extend(
            [
                "",
                "## Gate B · 30% OOS 单次锁死 + 红队敏感度审计",
                "",
                "| 策略 ID | OOS 笔数 / 独立日 | 胜率 / 均净收益 | 常规 `t` / **日聚类 `t`** | 总收益 / 回撤 | 压力成本聚类 `t` | 去 `US_SEMI` 聚类 `t` | 去最佳单年聚类 `t` | 裁决 |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in results:
            op = r["oos_pack"]
            if op is None:
                continue
            ores = op["res"]
            ost = ores["stats"]
            str_ct = op["stress"]["clustered_t_stat"]
            ex_semi_ct = f"{op['ex_semi']['clustered_t_stat']:.3f} ({op['ex_semi']['stats'].trade_count}笔)" if op["ex_semi"] else "N/A"
            ex_yr = op["ex_best_year"]
            ex_yr_str = f"{ex_yr['clustered_t_stat']:.3f} (去{ex_yr['removed_year']})"
            verdict = "✅ 过 OOS 硬线(待冷审 Verifier)" if op["passed_oos"] else "❌ OOS 淘汰锁死"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {ost.trade_count} / {ores['unique_entry_dates']} | "
                f"{ost.win_rate:.1%} / {ost.mean_net_return:+.3%} | {ost.t_stat:.3f} / **{ores['clustered_t_stat']:.3f}** | "
                f"{ost.total_return_pct:+.2%} / -{ost.max_drawdown_pct:.2%} | {str_ct:.3f} | {ex_semi_ct} | {ex_yr_str} | {verdict} |"
            )
            lines.append(f"  - 分年度拆解 (`{r['spec'].strategy_id}`): `{json.dumps(op['yearly'], ensure_ascii=False)}`")

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_14_audit.md").write_text(md, encoding="utf-8")

    payload = []
    for r in results:
        g = r["gate_a"]
        st = g["stats"]
        item = {
            "strategy_id": r["spec"].strategy_id,
            "market": r["spec"].market,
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
            item["oos"] = {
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
        payload.append(item)
    (ROOT_DIR / "reports" / "batch_14_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
