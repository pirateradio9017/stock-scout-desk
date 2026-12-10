"""Run Batch 15: Wide 160+ CN A-Share (incl. 22 Delisted) PIT Fundamental Event Backtest & Red-Team Suite.

Strict Protocol:
1. Loads 160+ balanced cross-sector CN equities from data/factors/cn_wide_160/universe_manifest.json
   (65 untouched baseline incl. 21 delisted + Tencent non-Eastmoney expansion incl. 1 new delisted)
   plus baseline 510300.SH ETF as CSI 300 benchmark, and Sina PIT table cn_sina_pit_quarterly_wide160.csv.
2. Full-chain zero-lookahead truncation verification across ALL 4 strategies (OHLCV + PIT table truncated
   strictly to IS cutoff, cross-sectional ranks recomputed from scratch, exact signal equality asserted).
3. Strict Portfolio Gate A (3 slots + 1-per-cluster + vol decay + clustered_t > 3.0 & unique_entry_dates >= 100).
4. Single-shot 30% OOS ONLY for Gate-A passers; permanently locked in reports/oos_lock_ledger.json.
5. Mandatory 4-Axis Red-Team Stress Audit on every OOS run:
   - +50% / 2x slippage cost stress (cn_slippage_bps=10.0, ~40+ bps roundtrip)
   - Yearly trade breakdown + Ex-Best-Year clustered t-stat
   - Sector/Cluster PnL breakdown + Ex-Top-Cluster (re-simulated portfolio without best industry cluster!)
   - Delisted-stock trade audit & Tier (baseline-65 vs expansion) contribution check.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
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
    run_portfolio_gate_a_screen,
    simulate_portfolio_split,
)
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.fundamentals import FUNDAMENTALS_DIR, truncate_pit_table  # noqa: E402
from desk.models import now_utc8_iso  # noqa: E402
from scripts.run_batch_13_fundamentals import (  # noqa: E402
    _ex_best_year_stats,
    _verify_event_frames_causal,
    _yearly_trade_breakdown,
)
from strategies.research_batch_15_cn_wide import (  # noqa: E402
    SPEC_CN_CASHYIELD_LOWPB_V15,
    SPEC_CN_INFLECTION_TREND_V15,
    SPEC_CN_QVAL_BO_V15_WIDE,
    SPEC_CN_QVAL_PULLBACK_V15,
    prepare_cn_batch15_frames,
    signal_cn_cashyield_lowpb_trend_v15,
    signal_cn_qval_breakout_trend_v15_wide,
    signal_cn_qval_pullback_cont_v15,
    signal_cn_roe_cfo_inflection_trend_v15,
)

WIDE_DIR = ROOT_DIR / "data" / "factors" / "cn_wide_160"


def load_cn_wide_universe() -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    dict[str, str],
    dict[str, bool],
    dict[str, dict[str, Any]],
    pd.DataFrame,
]:
    manifest_path = WIDE_DIR / "universe_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing wide CN manifest: {manifest_path}. Run scripts/fetch_cn_wide_universe.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    stock_frames: dict[str, pd.DataFrame] = {}
    cluster_map: dict[str, str] = {}
    is_etf_map: dict[str, bool] = {}
    meta_by_sym: dict[str, dict[str, Any]] = {}

    for item in manifest:
        sym = item["symbol"]
        csv_path = ROOT_DIR / item["csv_relpath"]
        df = standardize_ohlcv(pd.read_csv(csv_path), market="CN", timeframe="1d", symbol=sym)
        stock_frames[sym] = df
        cluster_map[sym] = item["correlation_cluster"]
        is_etf_map[sym] = False
        meta_by_sym[sym] = item

    hs300_path = ROOT_DIR / "data" / "raw" / "cn" / "1d" / "510300.SH.csv"
    hs300_df = standardize_ohlcv(pd.read_csv(hs300_path), market="CN", timeframe="1d", symbol="510300.SH")
    is_etf_map["510300.SH"] = True
    cluster_map["510300.SH"] = "CN_BROAD"

    pit_path = FUNDAMENTALS_DIR / "cn_sina_pit_quarterly_wide160.csv"
    cn_pit_df = pd.read_csv(pit_path)
    return stock_frames, hs300_df, cluster_map, is_etf_map, meta_by_sym, cn_pit_df


def _cluster_trade_breakdown(trades: list, cluster_map: dict[str, str]) -> dict[str, dict[str, Any]]:
    by_cl: dict[str, list[float]] = defaultdict(list)
    by_pnl: dict[str, float] = defaultdict(float)
    for t in trades:
        cl = cluster_map.get(t.symbol, "UNKNOWN")
        by_cl[cl].append(t.net_return)
        by_pnl[cl] += t.net_pnl
    out = {}
    for cl, rets in sorted(by_cl.items(), key=lambda kv: -by_pnl[kv[0]]):
        arr = np.array(rets, dtype=float)
        out[cl] = {
            "trades": len(arr),
            "mean_ret_pct": round(float(np.mean(arr)) * 100.0, 3),
            "net_pnl": round(by_pnl[cl], 2),
        }
    return out


def _delisted_and_tier_audit(trades: list, meta_by_sym: dict[str, dict[str, Any]]) -> dict[str, Any]:
    delisted_trades = [t for t in trades if meta_by_sym.get(t.symbol, {}).get("is_delisted")]
    base_trades = [t for t in trades if meta_by_sym.get(t.symbol, {}).get("tier") == "baseline_65"]
    exp_trades = [t for t in trades if meta_by_sym.get(t.symbol, {}).get("tier") == "wide_expansion"]
    return {
        "delisted_trades": len(delisted_trades),
        "delisted_net_pnl": round(sum(t.net_pnl for t in delisted_trades), 2),
        "baseline_65_trades": len(base_trades),
        "baseline_65_net_pnl": round(sum(t.net_pnl for t in base_trades), 2),
        "expansion_trades": len(exp_trades),
        "expansion_net_pnl": round(sum(t.net_pnl for t in exp_trades), 2),
    }


def _re_sim_ex_top_cluster(
    frames: dict[str, pd.DataFrame],
    sig_fn,
    spec,
    trades: list,
    is_etf_map: dict[str, bool],
    cluster_map: dict[str, str],
    split_name: str,
) -> dict[str, Any]:
    if not trades:
        return {"removed_cluster": None, "trades": 0, "t_stat": 0.0, "clustered_t_stat": 0.0, "total_return_pct": 0.0}
    cl_pnl: dict[str, float] = defaultdict(float)
    for t in trades:
        cl_pnl[cluster_map.get(t.symbol, "UNKNOWN")] += t.net_pnl
    top_cl = max(cl_pnl.keys(), key=lambda c: cl_pnl[c])
    sub_frames = {sym: df for sym, df in frames.items() if cluster_map.get(sym) != top_cl}
    res = simulate_portfolio_split(
        sub_frames,
        sig_fn,
        spec,
        split_name,
        is_etf_map=is_etf_map,
        cluster_map=cluster_map,
        min_notional=5000.0,
        enable_vol_decay=True,
    )
    st = res["stats"]
    return {
        "removed_cluster": top_cl,
        "removed_cluster_pnl": round(cl_pnl[top_cl], 2),
        "trades": st.trade_count,
        "unique_entry_dates": res["unique_entry_dates"],
        "t_stat": st.t_stat,
        "clustered_t_stat": res["clustered_t_stat"],
        "total_return_pct": st.total_return_pct,
        "max_drawdown_pct": st.max_drawdown_pct,
    }


def main() -> int:
    cn_stocks, hs300_df, cn_clusters, cn_is_etf, meta_by_sym, cn_pit_df = load_cn_wide_universe()
    delisted_cnt = sum(1 for v in meta_by_sym.values() if v.get("is_delisted"))
    cluster_cnt = len(set(v["correlation_cluster"] for v in meta_by_sym.values()))
    print(
        f"Loaded Wide CN Universe: {len(cn_stocks)} equities (delisted={delisted_cnt}, clusters={cluster_cnt}), "
        f"PIT rows={len(cn_pit_df)} ({cn_pit_df['symbol'].nunique()} symbols).",
        flush=True,
    )

    # Exact chronological 70/30 split across all stocks + CSI300 ETF
    cn_all_in, _ = _split_frames_chronological({**cn_stocks, "510300.SH": hs300_df}, 0.70)
    cn_st_in = {k: v for k, v in cn_all_in.items() if k in cn_stocks}
    hs300_in = cn_all_in["510300.SH"]

    cn_is_cutoff = (
        pd.Timestamp(max(df["timestamp"].max() for df in cn_all_in.values() if not df.empty))
        .tz_convert("Asia/Shanghai")
        .strftime("%Y-%m-%d")
    )
    cn_pit_is = truncate_pit_table(cn_pit_df, cn_is_cutoff)
    print(f"CN chronological 70% IS cutoff = {cn_is_cutoff} | PIT rows <= cutoff: {len(cn_pit_is)}", flush=True)

    print("Preparing & verifying full-chain zero-lookahead Batch 15 frames (OHLCV + PIT truncated)...", flush=True)
    cn_full = prepare_cn_batch15_frames(cn_stocks, hs300_df, cn_pit_df)
    cn_is_only = prepare_cn_batch15_frames(cn_st_in, hs300_in, cn_pit_is)

    configs = [
        (SPEC_CN_QVAL_BO_V15_WIDE, signal_cn_qval_breakout_trend_v15_wide),
        (SPEC_CN_INFLECTION_TREND_V15, signal_cn_roe_cfo_inflection_trend_v15),
        (SPEC_CN_CASHYIELD_LOWPB_V15, signal_cn_cashyield_lowpb_trend_v15),
        (SPEC_CN_QVAL_PULLBACK_V15, signal_cn_qval_pullback_cont_v15),
    ]

    for spec, sig_fn in configs:
        _verify_event_frames_causal(cn_full, cn_is_only, sig_fn, spec.params)
    print(f"Zero-lookahead full-chain truncation check PASSED {len(configs)}/{len(configs)}.", flush=True)

    cn_in_frames, cn_oos_frames = _split_frames_chronological(cn_full, 0.70)

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    results = []
    for spec, sig_fn in configs:
        print(f"\n[Gate A] Running {spec.strategy_id} on {len(cn_full)} CN equities...", flush=True)
        gate_a = run_portfolio_gate_a_screen(
            cn_full,
            sig_fn,
            spec,
            is_etf_map=cn_is_etf,
            cluster_map=cn_clusters,
            split_ratio=0.70,
            is_ledger_path=is_ledger_path,
            min_notional=5000.0,
        )
        is_st = gate_a["stats"]
        is_diag = {
            "yearly": _yearly_trade_breakdown(gate_a["trades"]),
            "ex_best_year": _ex_best_year_stats(gate_a["trades"]),
            "ex_top_cluster": _re_sim_ex_top_cluster(
                cn_in_frames, sig_fn, spec, gate_a["trades"], cn_is_etf, cn_clusters, "IS_70_EX_TOP_CLUSTER"
            ),
            "clusters": _cluster_trade_breakdown(gate_a["trades"], cn_clusters),
            "tier_delisted": _delisted_and_tier_audit(gate_a["trades"], meta_by_sym),
        }
        is_stress = simulate_portfolio_split(
            cn_in_frames,
            sig_fn,
            spec,
            "IS_70_STRESS_2X_SLIP",
            is_etf_map=cn_is_etf,
            cluster_map=cn_clusters,
            cn_slippage_bps=10.0,
            min_notional=5000.0,
            enable_vol_decay=True,
        )
        is_diag["stress_clustered_t"] = is_stress["clustered_t_stat"]
        is_diag["stress_cost_bps"] = is_stress["stats"].avg_roundtrip_cost_bps

        passed_ga = bool(gate_a["passed_portfolio_gate_a"])
        print(
            f"  IS result: trades={is_st.trade_count}, dates={gate_a['unique_entry_dates']}, "
            f"mean={is_st.mean_net_return:+.3%}, t={is_st.t_stat:.3f}, clustered_t={gate_a['clustered_t_stat']:.3f}, "
            f"dd=-{is_st.max_drawdown_pct:.2%}, passed_ga={passed_ga}",
            flush=True,
        )

        oos_pack = None
        if passed_ga:
            if spec.strategy_id in ledger:
                raise RuntimeError(f"OOS_LOCK_VIOLATION: {spec.strategy_id} already locked!")
            print(f"  >>> {spec.strategy_id} PASSED Gate A! Running SINGLE-SHOT 30% OOS + 4-Axis Red-Team Suite...", flush=True)
            oos_res = simulate_portfolio_split(
                cn_oos_frames,
                sig_fn,
                spec,
                "OOS_30_PORTFOLIO",
                is_etf_map=cn_is_etf,
                cluster_map=cn_clusters,
                min_notional=5000.0,
                enable_vol_decay=True,
            )
            oos_stress = simulate_portfolio_split(
                cn_oos_frames,
                sig_fn,
                spec,
                "OOS_30_STRESS_2X_SLIP",
                is_etf_map=cn_is_etf,
                cluster_map=cn_clusters,
                cn_slippage_bps=10.0,
                min_notional=5000.0,
                enable_vol_decay=True,
            )
            oos_ex_cl = _re_sim_ex_top_cluster(
                cn_oos_frames, sig_fn, spec, oos_res["trades"], cn_is_etf, cn_clusters, "OOS_30_EX_TOP_CLUSTER"
            )
            ost = oos_res["stats"]
            passed_oos_strict = bool(
                ost.passed_bar and oos_res["clustered_t_stat"] > 3.0 and oos_res["unique_entry_dates"] >= 100
            )
            total_unique_dates = gate_a["unique_entry_dates"] + oos_res["unique_entry_dates"]
            passed_oos_t_bar = bool(
                ost.t_stat > 3.0 and oos_res["clustered_t_stat"] > 3.0 and ost.mean_net_return > 0 and total_unique_dates >= 100
            )
            ledger[spec.strategy_id] = {
                "params_hash": _params_hash(spec.params),
                "passed_oos": passed_oos_strict,
                "passed_oos_t_with_total_n100": passed_oos_t_bar,
                "oos_t_stat": ost.t_stat,
                "oos_clustered_t_stat": oos_res["clustered_t_stat"],
                "oos_unique_entry_dates": oos_res["unique_entry_dates"],
                "oos_trades": ost.trade_count,
                "is_trades": is_st.trade_count,
                "oos_stress_clustered_t": oos_stress["clustered_t_stat"],
                "oos_ex_top_cluster_t": oos_ex_cl["clustered_t_stat"],
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
            oos_pack = {
                "res": oos_res,
                "stress": oos_stress,
                "yearly": _yearly_trade_breakdown(oos_res["trades"]),
                "ex_best_year": _ex_best_year_stats(oos_res["trades"]),
                "ex_top_cluster": oos_ex_cl,
                "clusters": _cluster_trade_breakdown(oos_res["trades"], cn_clusters),
                "tier_delisted": _delisted_and_tier_audit(oos_res["trades"], meta_by_sym),
                "passed_oos_strict": passed_oos_strict,
                "passed_oos_t_with_total_n100": passed_oos_t_bar,
            }
            print(
                f"  >>> OOS result: trades={ost.trade_count}, dates={oos_res['unique_entry_dates']}, "
                f"mean={ost.mean_net_return:+.3%}, t={ost.t_stat:.3f}, clustered_t={oos_res['clustered_t_stat']:.3f}, "
                f"stress_ct={oos_stress['clustered_t_stat']:.3f}, ex_cl_ct={oos_ex_cl['clustered_t_stat']:.3f}, "
                f"passed_strict={passed_oos_strict}",
                flush=True,
            )

        results.append({"spec": spec, "gate_a": gate_a, "is_diag": is_diag, "oos_pack": oos_pack})

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    ga_passed = sum(1 for r in results if r["oos_pack"] is not None)
    oos_passed_strict = sum(1 for r in results if r["oos_pack"] and r["oos_pack"]["passed_oos_strict"])
    oos_passed_total_n = sum(1 for r in results if r["oos_pack"] and r["oos_pack"]["passed_oos_t_with_total_n100"])

    lines = [
        f"[TEST SUMMARY] 本次共测试 A 股 160+ 宽池 PIT 基本面事件策略: {len(results)} | 通过 Portfolio Gate A: {ga_passed} | 通过 30% OOS 严格硬线(OOS日>=100且t>3): {oos_passed_strict} (若按总独立样本>=100且OOS t>3: {oos_passed_total_n})",
        "",
        f"# Research Batch 15 · A 股 {len(cn_stocks)} 股非东财含退市宽池 PIT 基本面事件审计报告 ({now_utc8_iso()})",
        "",
        f"- **数据底座**：**{len(cn_stocks)} 只**跨 **{cluster_cnt} 个均衡行业** A 股（65 只既有基线 + {len(cn_stocks) - 65} 只新增沪深300/中证500非东财腾讯几何前复权蓝筹），完整保留 **{delisted_cnt} 只非 ST 吸收合并退市股**；新浪 PIT 季报 `{len(cn_pit_df)}` 条（`100%` 覆盖，按证监会最晚法定披露日生效），零触碰 `data/raw/`。",
        f"- **严格切分与防未来**：按时间严格 `70%` IS（截至 `{cn_is_cutoff}`）/ `30%` OOS 隔离；{len(results)}/{len(results)} 策略通过「OHLCV + PIT 季报同步截断至 IS 末日 + 重算截面排名」逐行零未来函数校验。",
        "- **组合级执行约束**：3 仓位并发 + 单行业 1 槽 + `atr_ratio > 1.5` 高波降仓 + `100` 股整手 + `¥5,000` 最小名义金额 + `T+1` + 真实 A 股印花税/佣金/滑点（默认 `5 bps`/边，压力测试 `10 bps`/边）。",
        "",
        "## Gate A · 70% 样本内表现（真实 3 仓并发 + 单行业 1 槽 + 高波降仓）",
        "",
        "| 策略 ID | IS 笔数 | 独立入场日 | 胜率 | 均净收益 | 常规 `t` | **日聚类 `t`** | 总收益 | 最大回撤 | 均成本(bps) | IS 2x滑点聚类 `t` | IS 去最佳年 / 去最大行业 `t` | Gate A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        s = r["spec"]
        g = r["gate_a"]
        st = g["stats"]
        d = r["is_diag"]
        flag = "✅ 晋级 OOS" if r["oos_pack"] is not None else "❌ IS 淘汰(未动 OOS)"
        ex_str = (
            f"{d['ex_best_year']['clustered_t_stat']:.2f}(去{d['ex_best_year']['removed_year']}) / "
            f"{d['ex_top_cluster']['clustered_t_stat']:.2f}(去{d['ex_top_cluster']['removed_cluster']})"
        )
        lines.append(
            f"| `{s.strategy_id}` | {st.trade_count} | {g['unique_entry_dates']} | {st.win_rate:.1%} | "
            f"{st.mean_net_return:+.3%} | {st.t_stat:.3f} | **{g['clustered_t_stat']:.3f}** | "
            f"{st.total_return_pct:+.2%} | -{st.max_drawdown_pct:.2%} | {st.avg_roundtrip_cost_bps:.1f} | "
            f"{d['stress_clustered_t']:.3f} ({d['stress_cost_bps']:.1f}bps) | {ex_str} | {flag} |"
        )

    lines.append("")
    lines.append("### Gate A 分年度与退市/分层参与明细")
    for r in results:
        sid = r["spec"].strategy_id
        d = r["is_diag"]
        lines.append(f"- **`{sid}`**：分层/退市={json.dumps(d['tier_delisted'], ensure_ascii=False)}")
        lines.append(f"  - IS 分年度：`{json.dumps(d['yearly'], ensure_ascii=False)}`")

    if any(r["oos_pack"] is not None for r in results):
        lines.extend(
            [
                "",
                "## Gate B · 30% OOS 单次锁死 + 四维红队压力审计",
                "",
                "| 策略 ID | OOS 笔数 / 独立日 | 胜率 / 均净收益 | 常规 `t` / **日聚类 `t`** | 总收益 / 回撤 | 均成本(bps) | 2x滑点聚类 `t` | 去最佳单年聚类 `t` | 去最大单行业聚类 `t` | 裁决 |",
                "|---|---|---|---|---|---:|---:|---|---|---|",
            ]
        )
        for r in results:
            op = r["oos_pack"]
            if op is None:
                continue
            ores = op["res"]
            ost = ores["stats"]
            str_ct = op["stress"]["clustered_t_stat"]
            str_bps = op["stress"]["stats"].avg_roundtrip_cost_bps
            ex_yr = op["ex_best_year"]
            ex_cl = op["ex_top_cluster"]
            if op["passed_oos_strict"]:
                verdict = "✅ 过严标 OOS(待 Verifier 冷审)"
            elif op["passed_oos_t_with_total_n100"]:
                verdict = "⚠️ OOS t>3 但 OOS 独立日<100(需冷审界定)"
            else:
                verdict = "❌ OOS 淘汰锁死"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {ost.trade_count} / {ores['unique_entry_dates']} | "
                f"{ost.win_rate:.1%} / {ost.mean_net_return:+.3%} | {ost.t_stat:.3f} / **{ores['clustered_t_stat']:.3f}** | "
                f"{ost.total_return_pct:+.2%} / -{ost.max_drawdown_pct:.2%} | {ost.avg_roundtrip_cost_bps:.1f} | "
                f"{str_ct:.3f} ({str_bps:.1f}bps) | {ex_yr['clustered_t_stat']:.3f} (去{ex_yr['removed_year']}, {ex_yr['trades']}笔) | "
                f"{ex_cl['clustered_t_stat']:.3f} (去{ex_cl['removed_cluster']}, {ex_cl['trades']}笔) | {verdict} |"
            )
            lines.append(f"  - OOS 分年度 (`{r['spec'].strategy_id}`): `{json.dumps(op['yearly'], ensure_ascii=False)}`")
            lines.append(f"  - OOS 行业分布 (`{r['spec'].strategy_id}`): `{json.dumps(op['clusters'], ensure_ascii=False)}`")
            lines.append(f"  - OOS 分层/退市 (`{r['spec'].strategy_id}`): `{json.dumps(op['tier_delisted'], ensure_ascii=False)}`")

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_15_audit.md").write_text(md, encoding="utf-8")

    payload = []
    for r in results:
        g = r["gate_a"]
        st = g["stats"]
        item: dict[str, Any] = {
            "strategy_id": r["spec"].strategy_id,
            "market": r["spec"].market,
            "params": r["spec"].params,
            "universe_equities": len(cn_stocks),
            "delisted_count": delisted_cnt,
            "is_cutoff": cn_is_cutoff,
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
                "diag": r["is_diag"],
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
                "stress_cost_bps": op["stress"]["stats"].avg_roundtrip_cost_bps,
                "yearly": op["yearly"],
                "ex_best_year": op["ex_best_year"],
                "ex_top_cluster": op["ex_top_cluster"],
                "clusters": op["clusters"],
                "tier_delisted": op["tier_delisted"],
                "passed_oos_strict": op["passed_oos_strict"],
                "passed_oos_t_with_total_n100": op["passed_oos_t_with_total_n100"],
            }
        payload.append(item)

    (ROOT_DIR / "reports" / "batch_15_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
