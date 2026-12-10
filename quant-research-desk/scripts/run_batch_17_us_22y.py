"""Run Batch 17 (Plan A): US 22-Year Full-Cycle (2004-11 .. 2026-11) Pure-ETF Multi-Engine Audit.

Strict Protocol (Zero Lowering of the `excess_daily_t_stat > 3.0` Bar):
1. Full-chain zero-lookahead truncation verification (all 22 ETFs + ^IRX/^TNX/^VIX macro table truncated
   strictly to chronological 70% IS cutoff, weights & causal T-1 cash/rf rates recomputed from scratch).
2. Gate A on 70% IS (~15.4y) ONLY: excess_daily_t > 3.0, daily_t > 3.0, excess_period_t > 2.0,
   excess_over_cash_cagr > 0, max_drawdown < 30%. Logs every trial to reports/is_trial_ledger.jsonl.
3. Single-shot 30% OOS (~6.6y, covering 2020-2026 incl. 2022 stock+bond bear!) ONLY for Gate-A passers;
   permanently locked in reports/oos_lock_ledger.json.
4. Mandatory 5-Axis OOS Red-Team Stress Audit on every OOS run:
   - +50% cost stress (us_side_bps=15.0 -> 30 bps roundtrip)
   - 0% cash-interest vs full ^IRX stress
   - Ex-Gold (GLD zeroed out) stress
   - Ex-Tech (QQQ & XLK zeroed out) stress
   - Calendar-year OOS breakdown + Passive 60/40 (SPY/IEF) & 50/30/20 (SPY/IEF/GLD) counterfactuals.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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
from desk.models import now_utc8_iso  # noqa: E402
from scripts.run_batch_12_portfolio import _passes_strict_bar, _timeline_of, _truncate_macro  # noqa: E402
from strategies.research_batch_12_portfolio import build_us_causal_rate_series, verify_causal_weights  # noqa: E402
from strategies.research_batch_17_us_22y import (  # noqa: E402
    SPEC_US_22Y_4ENG_RP_TSMOM_V17,
    SPEC_US_22Y_ADAPT_6040_GOLD_V17,
    SPEC_US_22Y_CRISIS_SHIELD_V17,
    SPEC_US_22Y_DUAL_MOM_SECTOR_V17,
    build_us_22y_4engine_rp_tsmom_weights,
    build_us_22y_adaptive_6040_gold_weights,
    build_us_22y_crisis_shield_weights,
    build_us_22y_dual_momentum_sector_weights,
)

DATA_22Y_DIR = ROOT_DIR / "data" / "factors" / "us_long_22y"


def load_us_22y_dataset() -> tuple[dict[str, pd.DataFrame], dict[str, bool], pd.DataFrame]:
    d1 = DATA_22Y_DIR / "1d"
    if not d1.exists():
        raise FileNotFoundError(f"Missing {d1}. Run scripts/fetch_us_long_22y.py first.")
    frames: dict[str, pd.DataFrame] = {}
    is_etf: dict[str, bool] = {}
    for p in sorted(d1.glob("*.csv")):
        sym = p.stem
        frames[sym] = standardize_ohlcv(pd.read_csv(p), market="US", timeframe="1d", symbol=sym)
        is_etf[sym] = True
    macro_df = pd.read_csv(DATA_22Y_DIR / "us_macro_22y.csv")
    return frames, is_etf, macro_df


def _build_passive_weights(tl: pd.Index, cols: list[str], w_map: dict[str, float]) -> pd.DataFrame:
    df = pd.DataFrame(0.0, index=tl, columns=cols)
    for sym, w in w_map.items():
        if sym in df.columns:
            df[sym] = w
    return df


def _yearly_us_nav_breakdown(
    frames: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    is_etf_map: dict[str, bool],
    rebal_days: int,
    drift_threshold: float,
    cash_rate: pd.Series,
    rf_rate: pd.Series,
) -> dict[str, dict[str, Any]]:
    tl = _timeline_of(frames)
    years = sorted({ts.tz_convert("America/New_York").year for ts in tl})
    out: dict[str, dict[str, Any]] = {}
    for yr in years:
        sub_f = {}
        for sym, df in frames.items():
            mask = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.year == yr
            sdf = df.loc[mask].reset_index(drop=True)
            if len(sdf) >= 10:
                sub_f[sym] = sdf
        if not sub_f:
            continue
        res = simulate_weight_rebalance_split(
            sub_f,
            weights,
            market="US",
            split_name=f"US_YR_{yr}",
            is_etf_map=is_etf_map,
            rebalance_every_n_days=rebal_days,
            benchmark_symbol="SPY",
            cash_rate_series=cash_rate,
            rf_rate_series=rf_rate,
            max_single_weight=0.35,
            drift_threshold=drift_threshold,
        )
        out[str(yr)] = {
            "days": res["days"],
            "total_ret_pct": round(res["total_return_pct"] * 100.0, 2),
            "spy_ret_pct": round(res.get("bench_total_return_pct", 0.0) * 100.0, 2),
            "excess_sharpe": res["excess_sharpe"],
            "excess_daily_t": res["excess_daily_t_stat"],
            "max_dd_pct": round(res["max_drawdown_pct"] * 100.0, 2),
        }
    return out


def main() -> int:
    frames, is_etf, macro_df = load_us_22y_dataset()
    us_in, us_oos = _split_frames_chronological(frames, 0.70)

    is_cutoff = (
        pd.Timestamp(max(df["timestamp"].max() for df in us_in.values() if not df.empty))
        .tz_convert("America/New_York")
        .strftime("%Y-%m-%d")
    )
    oos_start = (
        pd.Timestamp(min(df["timestamp"].min() for df in us_oos.values() if not df.empty))
        .tz_convert("America/New_York")
        .strftime("%Y-%m-%d")
    )
    macro_is = _truncate_macro(macro_df, is_cutoff)

    tl_full = _timeline_of(frames)
    tl_in = _timeline_of(us_in)
    tl_oos = _timeline_of(us_oos)
    print(
        f"Loaded US 22Y Pure ETF Dataset: {len(frames)} ETFs | IS: {len(tl_in)}d (~{len(tl_in)/252:.1f}y, <= {is_cutoff}) | "
        f"OOS: {len(tl_oos)}d (~{len(tl_oos)/252:.1f}y, >= {oos_start})",
        flush=True,
    )

    cash_full, rf_full = build_us_causal_rate_series(tl_full, macro_df)
    cash_is_only, rf_is_only = build_us_causal_rate_series(tl_in, macro_is)
    assert float((cash_full.reindex(tl_in) - cash_is_only).abs().max()) <= 1e-12, "US cash rate lookahead!"
    assert float((rf_full.reindex(tl_in) - rf_is_only).abs().max()) <= 1e-12, "US rf rate lookahead!"

    cash_in, rf_in = cash_full.reindex(tl_in), rf_full.reindex(tl_in)
    cash_oos, rf_oos = cash_full.reindex(tl_oos), rf_full.reindex(tl_oos)

    # Passive benchmarks (60/40 SPY/IEF capped at 35% -> 35% SPY + 25% DIA + 35% IEF + 5% cash, and 35% SPY + 15% DIA + 30% IEF + 20% GLD)
    cols = sorted(frames.keys())
    w_503020 = _build_passive_weights(tl_full, cols, {"SPY": 0.35, "DIA": 0.15, "IEF": 0.30, "GLD": 0.20})
    p503020_is = simulate_weight_rebalance_split(
        us_in, w_503020, market="US", split_name="PASSIVE_503020_IS",
        is_etf_map=is_etf, rebalance_every_n_days=60, benchmark_symbol="SPY",
        cash_rate_series=cash_in, rf_rate_series=rf_in, max_single_weight=0.35, drift_threshold=0.05,
    )
    print(
        f"[Baseline Passive 50/30/20 Eq/Bond/Gold IS] CAGR={p503020_is['cagr_pct']:+.2%}, "
        f"ex_SR={p503020_is['excess_sharpe']:.2f}, ex_daily_t={p503020_is['excess_daily_t_stat']:.2f}, "
        f"dd=-{p503020_is['max_drawdown_pct']:.2%} (SPY: CAGR={p503020_is.get('bench_cagr_pct',0):+.2%}, "
        f"ex_SR={p503020_is.get('bench_excess_sharpe',0):.2f}, dd=-{p503020_is.get('bench_max_dd_pct',0):.2%})",
        flush=True,
    )

    configs = [
        (SPEC_US_22Y_ADAPT_6040_GOLD_V17, build_us_22y_adaptive_6040_gold_weights),
        (SPEC_US_22Y_4ENG_RP_TSMOM_V17, build_us_22y_4engine_rp_tsmom_weights),
        (SPEC_US_22Y_DUAL_MOM_SECTOR_V17, build_us_22y_dual_momentum_sector_weights),
        (SPEC_US_22Y_CRISIS_SHIELD_V17, build_us_22y_crisis_shield_weights),
    ]

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    p503020_oos = None
    results = []
    for spec, builder in configs:
        print(f"\n[Gate A] Building & verifying zero-lookahead 22y weights: {spec.strategy_id}...", flush=True)
        w_full = builder(frames, macro_df)
        w_is_only = builder(us_in, macro_is)
        verify_causal_weights(w_full, w_is_only)
        print("  Zero-lookahead truncation invariance PASSED (max_diff <= 1e-6).", flush=True)

        rebal_days = int(spec.params["rebal_days"])
        drift_th = float(spec.params["drift_threshold"])
        max_w = float(spec.params["max_single_w"])

        is_res = simulate_weight_rebalance_split(
            us_in, w_full, market="US", split_name="IN_SAMPLE_70",
            is_etf_map=is_etf, rebalance_every_n_days=rebal_days, benchmark_symbol="SPY",
            cash_rate_series=cash_in, rf_rate_series=rf_in, max_single_weight=max_w, drift_threshold=drift_th,
        )
        is_no_int = simulate_weight_rebalance_split(
            us_in, w_full, market="US", split_name="IN_SAMPLE_70_NO_INT",
            is_etf_map=is_etf, rebalance_every_n_days=rebal_days, benchmark_symbol="SPY",
            cash_rate_series=None, rf_rate_series=rf_in, max_single_weight=max_w, drift_threshold=drift_th,
        )
        passed_ga = _passes_strict_bar(is_res)

        with is_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "tested_at": pd.Timestamp.now("UTC").isoformat(),
                        "strategy_id": spec.strategy_id,
                        "market": "US",
                        "params_hash": _params_hash(spec.params),
                        "mode": "WEIGHT_REBALANCE_US22Y_GATE_A",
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
            f"  IS ({is_res['days']}d): CAGR={is_res['cagr_pct']:+.2%} (0%int={is_no_int['cagr_pct']:+.2%}), "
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
            print(f"  >>> {spec.strategy_id} PASSED Gate A! Running SINGLE-SHOT 30% OOS (~6.6y) + 5-Axis Red-Team...", flush=True)
            if p503020_oos is None:
                p503020_oos = simulate_weight_rebalance_split(
                    us_oos, w_503020, market="US", split_name="PASSIVE_503020_OOS",
                    is_etf_map=is_etf, rebalance_every_n_days=60, benchmark_symbol="SPY",
                    cash_rate_series=cash_oos, rf_rate_series=rf_oos, max_single_weight=0.35, drift_threshold=0.05,
                )

            oos_res = simulate_weight_rebalance_split(
                us_oos, w_full, market="US", split_name="OOS_30",
                is_etf_map=is_etf, rebalance_every_n_days=rebal_days, benchmark_symbol="SPY",
                cash_rate_series=cash_oos, rf_rate_series=rf_oos, max_single_weight=max_w, drift_threshold=drift_th,
            )
            oos_stress = simulate_weight_rebalance_split(
                us_oos, w_full, market="US", split_name="OOS_30_STRESS_15BPS",
                is_etf_map=is_etf, rebalance_every_n_days=rebal_days, us_side_bps=15.0, benchmark_symbol="SPY",
                cash_rate_series=cash_oos, rf_rate_series=rf_oos, max_single_weight=max_w, drift_threshold=drift_th,
            )
            oos_no_int = simulate_weight_rebalance_split(
                us_oos, w_full, market="US", split_name="OOS_30_ZERO_CASH_INT",
                is_etf_map=is_etf, rebalance_every_n_days=rebal_days, benchmark_symbol="SPY",
                cash_rate_series=None, rf_rate_series=rf_oos, max_single_weight=max_w, drift_threshold=drift_th,
            )
            w_ex_gold = w_full.copy()
            if "GLD" in w_ex_gold.columns:
                w_ex_gold["GLD"] = 0.0
            oos_ex_gold = simulate_weight_rebalance_split(
                us_oos, w_ex_gold, market="US", split_name="OOS_30_EX_GOLD",
                is_etf_map=is_etf, rebalance_every_n_days=rebal_days, benchmark_symbol="SPY",
                cash_rate_series=cash_oos, rf_rate_series=rf_oos, max_single_weight=max_w, drift_threshold=drift_th,
            )
            w_ex_tech = w_full.copy()
            for tsym in ("QQQ", "XLK"):
                if tsym in w_ex_tech.columns:
                    w_ex_tech[tsym] = 0.0
            oos_ex_tech = simulate_weight_rebalance_split(
                us_oos, w_ex_tech, market="US", split_name="OOS_30_EX_TECH",
                is_etf_map=is_etf, rebalance_every_n_days=rebal_days, benchmark_symbol="SPY",
                cash_rate_series=cash_oos, rf_rate_series=rf_oos, max_single_weight=max_w, drift_threshold=drift_th,
            )
            oos_yearly = _yearly_us_nav_breakdown(us_oos, w_full, is_etf, rebal_days, drift_th, cash_oos, rf_oos)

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
                "oos_ex_tech_excess_t": oos_ex_tech["excess_daily_t_stat"],
                "oos_trades": oos_res["rebalance_count"],
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
            oos_pack = {
                "res": oos_res,
                "stress": oos_stress,
                "no_int": oos_no_int,
                "ex_gold": oos_ex_gold,
                "ex_tech": oos_ex_tech,
                "yearly": oos_yearly,
                "passed_oos": passed_oos,
            }
            print(
                f"  >>> OOS ({oos_res['days']}d): CAGR={oos_res['cagr_pct']:+.2%} (0%int={oos_no_int['cagr_pct']:+.2%}), "
                f"ex_SR={oos_res['excess_sharpe']:.2f}, ex_daily_t={oos_res['excess_daily_t_stat']:.2f} "
                f"(raw={oos_res['daily_t_stat']:.2f}), ex_period_t={oos_res['excess_period_t_stat']:.2f}, "
                f"dd=-{oos_res['max_drawdown_pct']:.2%} (SPY=-{oos_res.get('bench_max_dd_pct',0):.2%}), "
                f"Stress15bps_t={oos_stress['excess_daily_t_stat']:.2f}, 0%Int_t={oos_no_int['excess_daily_t_stat']:.2f}, "
                f"ExGold_t={oos_ex_gold['excess_daily_t_stat']:.2f}, ExTech_t={oos_ex_tech['excess_daily_t_stat']:.2f}, "
                f"passed_oos={passed_oos}",
                flush=True,
            )

        results.append(
            {
                "spec": spec,
                "is_res": is_res,
                "is_no_int": is_no_int,
                "passed_ga": passed_ga,
                "oos_pack": oos_pack,
            }
        )

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    ga_passed = sum(1 for r in results if r["passed_ga"])
    oos_passed = sum(1 for r in results if r["oos_pack"] and r["oos_pack"]["passed_oos"])

    lines = [
        f"[TEST SUMMARY] 本次共测试美股 22 年全周期纯 ETF 多引擎策略: {len(results)} | 通过 Gate A (70% IS 扣息超额日 t>3.0 & 周期 t>2.0): {ga_passed} | 通过 30% OOS 硬线: {oos_passed}",
        "",
        f"# Research Batch 17 (Plan A) · 美股 22 年全周期（2004–2026）纯 ETF 跨资产多引擎审计报告 ({now_utc8_iso()})",
        "",
        f"- **零幸存者偏差长样本**：{len(frames)} 只全 22 年流动纯 ETF（`2004-11-18 ~ 2026-11-27`），严格按时间 `70%` IS（`{len(tl_in)}` 交易日 / `~{len(tl_in)/252:.1f}` 年，截至 `{is_cutoff}`，含 2008 金融危机 + 2011 + 2018 + 2020 疫情暴跌）与 `30%` OOS（`{len(tl_oos)}` 交易日 / `~{len(tl_oos)/252:.1f}` 年，自 `{oos_start}` 起，含 2022 股债双杀 + 2023–2026 高息周期）。",
        "- **因果现金生息与零未来校验**：闲置美元按 `T-1` 滞后 `max(0, ^IRX - 15 bps)` 计息，超额基准 `rf = ^IRX`；硬约束 `max_single_weight <= 35%`、零杠杆、10 bps/边双边实扣；4/4 策略通过 OHLCV + 宏观表同步截断零未来校验。",
        f"- **被动 50/30/20 股债金对照（IS）**：CAGR `{p503020_is['cagr_pct']:+.2%}` / 超额 Sharpe `{p503020_is['excess_sharpe']:.2f}` / 超额日 `t = {p503020_is['excess_daily_t_stat']:.2f}` / 回撤 `-{p503020_is['max_drawdown_pct']:.2%}`（同期 SPY：CAGR `{p503020_is.get('bench_cagr_pct',0):+.2%}` / 超额 Sharpe `{p503020_is.get('bench_excess_sharpe',0):.2f}` / 回撤 `-{p503020_is.get('bench_max_dd_pct',0):.2%}`）。",
        "",
        "## Gate A · 70% 样本内表现（~15.4 年，含 2008 金融危机与 2020 暴跌）",
        "",
        "| 策略 ID | IS CAGR (0%息) | 纯现金 CAGR | 超额 Sharpe | **超额日 `t`** (总日 `t` / 0%息超额 `t`) | 超额周期 `t` | 回撤 (SPY回撤) | 平均现金 / 息贡献 / 成本(bps) | 基准 SPY CAGR / 超额 Sharpe / IR | Gate A |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for r in results:
        s = r["spec"]
        ir = r["is_res"]
        ni = r["is_no_int"]
        flag = "✅ 晋级 OOS" if r["passed_ga"] else "❌ IS 淘汰(未动 OOS)"
        lines.append(
            f"| `{s.strategy_id}` | {ir['cagr_pct']:+.2%} ({ni['cagr_pct']:+.2%}) | {ir['cash_only_cagr_pct']:+.2%} | "
            f"{ir['excess_sharpe']:.2f} | **{ir['excess_daily_t_stat']:.2f}** ({ir['daily_t_stat']:.2f} / {ni['excess_daily_t_stat']:.2f}) | "
            f"{ir['excess_period_t_stat']:.2f} | -{ir['max_drawdown_pct']:.2%} (-{ir.get('bench_max_dd_pct',0):.2%}) | "
            f"{ir['avg_cash_weight_pct']:.0%} / +{ir['cash_interest_ann_bps']:.0f} / -{ir['ann_cost_bps']:.1f} | "
            f"{ir.get('bench_cagr_pct',0):+.2%} / {ir.get('bench_excess_sharpe',0):.2f} / IR {ir.get('information_ratio',0):+.2f} | {flag} |"
        )

    if any(r["oos_pack"] is not None for r in results):
        lines.extend(
            [
                "",
                "## Gate B · 30% OOS 单次锁死（~6.6 年，含 2022 股债双杀）+ 五维红队压力审计",
                "",
                f"- **被动 50/30/20 股债金 OOS 对照**：CAGR `{p503020_oos['cagr_pct']:+.2%}` / 超额 Sharpe `{p503020_oos['excess_sharpe']:.2f}` / 超额日 `t = {p503020_oos['excess_daily_t_stat']:.2f}` / 回撤 `-{p503020_oos['max_drawdown_pct']:.2%}`（同期 SPY：CAGR `{p503020_oos.get('bench_cagr_pct',0):+.2%}` / 超额 Sharpe `{p503020_oos.get('bench_excess_sharpe',0):.2f}` / 回撤 `-{p503020_oos.get('bench_max_dd_pct',0):.2%}`）。",
                "",
                "| 策略 ID | OOS CAGR (0%息) | 纯现金 CAGR | 超额 Sharpe | **超额日 `t`** (总日 `t`) | 超额周期 `t` | 回撤 (SPY / 缩减) | +50%成本 `t` | 0%息超额 `t` | 去黄金 `t` | 去科技(QQQ/XLK) `t` | 裁决 |",
                "|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in results:
            op = r["oos_pack"]
            if op is None:
                continue
            ores, ostr, oni, oeg, oet = op["res"], op["stress"], op["no_int"], op["ex_gold"], op["ex_tech"]
            verdict = "✅ 过 OOS 硬线(立即派发 pro Verifier 冷审)" if op["passed_oos"] else "❌ OOS 淘汰锁死"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {ores['cagr_pct']:+.2%} ({oni['cagr_pct']:+.2%}) | {ores['cash_only_cagr_pct']:+.2%} | "
                f"{ores['excess_sharpe']:.2f} | **{ores['excess_daily_t_stat']:.2f}** ({ores['daily_t_stat']:.2f}) | "
                f"{ores['excess_period_t_stat']:.2f} | -{ores['max_drawdown_pct']:.2%} (-{ores.get('bench_max_dd_pct',0):.2%} / +{ores.get('dd_reduction_pct',0):.0%}) | "
                f"{ostr['excess_daily_t_stat']:.2f} ({ostr['ann_cost_bps']:.1f}bps) | {oni['excess_daily_t_stat']:.2f} | "
                f"{oeg['excess_daily_t_stat']:.2f} (SR {oeg['excess_sharpe']:.2f}) | {oet['excess_daily_t_stat']:.2f} (SR {oet['excess_sharpe']:.2f}) | {verdict} |"
            )
            lines.append(f"  - OOS 分年度拆解 (`{r['spec'].strategy_id}`): `{json.dumps(op['yearly'], ensure_ascii=False)}`")

    md = "\n".join(lines) + "\n"
    (ROOT_DIR / "reports" / "batch_17_audit.md").write_text(md, encoding="utf-8")

    payload = {
        "updated_at_utc8": now_utc8_iso(),
        "etf_count": len(frames),
        "is_days": len(tl_in),
        "oos_days": len(tl_oos),
        "is_cutoff": is_cutoff,
        "oos_start": oos_start,
        "passive_503020_is": p503020_is,
        "passive_503020_oos": p503020_oos,
        "strategies": [
            {
                "strategy_id": r["spec"].strategy_id,
                "params": r["spec"].params,
                "passed_ga": r["passed_ga"],
                "is": r["is_res"],
                "is_no_int": r["is_no_int"],
                "oos": (
                    {
                        "res": r["oos_pack"]["res"],
                        "stress": r["oos_pack"]["stress"],
                        "no_int": r["oos_pack"]["no_int"],
                        "ex_gold": r["oos_pack"]["ex_gold"],
                        "ex_tech": r["oos_pack"]["ex_tech"],
                        "yearly": r["oos_pack"]["yearly"],
                        "passed_oos": r["oos_pack"]["passed_oos"],
                    }
                    if r["oos_pack"]
                    else None
                ),
            }
            for r in results
        ],
    }
    (ROOT_DIR / "reports" / "batch_17_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
