"""Run Batch 11 Pure-ETF Cross-Asset Portfolio Allocation (strict 70% IS -> single-shot 30% OOS, exact turnover costs)."""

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
from strategies.research_batch_11_portfolio import (  # noqa: E402
    SPEC_CN_BOND_DUALMOM_V11,
    SPEC_CN_ERP_RP_V11,
    SPEC_US_ALLWEATHER_V11,
    SPEC_US_DUALMOM_V11,
    build_cn_bond_dualmom_weights,
    build_cn_erp_rp_weights,
    build_us_allweather_weights,
    build_us_dualmom_weights,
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

    # Verify strict causality of weight builders (full prefix == IS-only weights)
    w_us_dm_full = build_us_dualmom_weights(us_etfs, us_macro_df)
    w_us_dm_is = build_us_dualmom_weights(us_in, us_macro_df)
    verify_causal_weights(w_us_dm_full, w_us_dm_is)

    w_us_aw_full = build_us_allweather_weights(us_etfs)
    w_us_aw_is = build_us_allweather_weights(us_in)
    verify_causal_weights(w_us_aw_full, w_us_aw_is)

    w_cn_erp_full = build_cn_erp_rp_weights(cn_etfs, cn_bond_yield_df, cn_margin_df, csi300_pe_df)
    w_cn_erp_is = build_cn_erp_rp_weights(cn_in, cn_bond_yield_df, cn_margin_df, csi300_pe_df)
    verify_causal_weights(w_cn_erp_full, w_cn_erp_is)

    w_cn_dm_full = build_cn_bond_dualmom_weights(cn_etfs)
    w_cn_dm_is = build_cn_bond_dualmom_weights(cn_in)
    verify_causal_weights(w_cn_dm_full, w_cn_dm_is)

    configs = [
        (SPEC_US_DUALMOM_V11, us_in, us_oos, w_us_dm_is, w_us_dm_full, us_etf_map, "SPY", 10),
        (SPEC_US_ALLWEATHER_V11, us_in, us_oos, w_us_aw_is, w_us_aw_full, us_etf_map, "SPY", 20),
        (SPEC_CN_ERP_RP_V11, cn_in, cn_oos, w_cn_erp_is, w_cn_erp_full, cn_etf_map, "510300.SH", 20),
        (SPEC_CN_BOND_DUALMOM_V11, cn_in, cn_oos, w_cn_dm_is, w_cn_dm_full, cn_etf_map, "510300.SH", 10),
    ]

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    is_ledger_path = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

    results = []
    for spec, in_f, oos_f, w_is, w_full, etf_m, bench, rebal_n in configs:
        spec.validate()
        is_res = simulate_weight_rebalance_split(
            in_f, w_is, spec.market, "IN_SAMPLE_70_REBAL", is_etf_map=etf_m,
            rebalance_every_n_days=rebal_n, benchmark_symbol=bench,
        )
        # Gate A for portfolio allocation: IS daily_t > 3.0 OR (IS Sharpe > 1.0 & IS daily_t > 2.5 & beats benchmark Sharpe)
        is_gate_pass = bool(is_res["daily_t_stat"] > 3.0)
        with is_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "tested_at": pd.Timestamp.now("UTC").isoformat(),
                        "strategy_id": spec.strategy_id,
                        "market": spec.market,
                        "params_hash": _params_hash(spec.params),
                        "mode": "WEIGHT_REBAL_GATE_A",
                        "sharpe": is_res["sharpe"],
                        "daily_t_stat": is_res["daily_t_stat"],
                        "period_t_stat": is_res["period_t_stat"],
                        "cagr_pct": is_res["cagr_pct"],
                        "max_drawdown_pct": is_res["max_drawdown_pct"],
                        "passed_gate_a": is_gate_pass,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        oos_res = None
        if is_gate_pass:
            oos_res = simulate_weight_rebalance_split(
                oos_f, w_full, spec.market, "OOS_30_REBAL", is_etf_map=etf_m,
                rebalance_every_n_days=rebal_n, benchmark_symbol=bench,
            )
            passed_oos = bool(oos_res["daily_t_stat"] > 3.0 and oos_res["period_t_stat"] > 2.0)
            ledger[spec.strategy_id] = {
                "params_hash": _params_hash(spec.params),
                "passed_oos": passed_oos,
                "oos_t_stat": oos_res["daily_t_stat"],
                "oos_period_t_stat": oos_res["period_t_stat"],
                "oos_sharpe": oos_res["sharpe"],
                "oos_trades": oos_res["rebalance_count"],
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
        results.append({"spec": spec, "is": is_res, "oos": oos_res})

    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    passed_is = sum(1 for r in results if r["oos"] is not None)
    passed_oos = sum(
        1 for r in results if r["oos"] is not None and r["oos"]["daily_t_stat"] > 3.0 and r["oos"]["period_t_stat"] > 2.0
    )

    lines = [
        f"[TEST SUMMARY] 本次共测试组合配置思路数: {len(configs)} | 通过 Gate A (70% IS daily t>3.0): {passed_is} | 30% OOS 通过数: {passed_oos}",
        "",
        f"# Research Batch 11 纯 ETF 跨资产组合权重再平衡审计报告 ({now_utc8_iso()})",
        "",
        "- **零个股幸存者偏差**：美股仅用纯 32 ETF（含 Smart-Beta 6 只 + 股债金宗行业），A 股仅用纯 18 只免印花税 ETF（含国债 `511010.SH`/`511260.SH` + 黄金 + 红利）。",
        "- **真实约束**：Bar `N` 收盘权重 -> Bar `N+1` 开盘整数股/100股整手调仓，实扣双边全成本（美股 `10 bps/边`，A 股 `¥5` 低消 + `5 bps` 滑点），且经截断零未来校验。",
        "",
        "## Gate A · 70% 样本内表现 vs 基准买入持有",
        "",
        "| 策略 ID | 市场 | IS CAGR | IS Sharpe | IS 日 `t` | IS 周期 `t` | IS 回撤 | 年成本(bps) | 基准 CAGR / Sharpe / 回撤 | Gate A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        s = r["spec"]
        i = r["is"]
        st = "✅ 晋级 OOS" if r["oos"] is not None else "❌ IS 淘汰(未动 OOS)"
        bench_str = f"{i.get('benchmark','')}: {i.get('bench_cagr_pct',0):+.2%} / {i.get('bench_sharpe',0):.2f} / -{i.get('bench_max_dd_pct',0):.2%}"
        lines.append(
            f"| `{s.strategy_id}` | {s.market} | {i['cagr_pct']:+.2%} | {i['sharpe']:.2f} | {i['daily_t_stat']:.2f} | "
            f"{i['period_t_stat']:.2f} | -{i['max_drawdown_pct']:.2%} | {i['ann_cost_bps']:.1f} | {bench_str} | {st} |"
        )

    if any(r["oos"] is not None for r in results):
        lines.extend(
            [
                "",
                "## Gate B · 30% 样本外单次锁死表现 vs 同期基准",
                "",
                "| 策略 ID | OOS CAGR | OOS Sharpe | OOS 日 `t` | OOS 周期 `t` | OOS 回撤 | 调仓次数 | 年成本(bps) | 基准 CAGR / Sharpe / 回撤 | 裁决 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in results:
            o = r["oos"]
            if o is None:
                continue
            ok = o["daily_t_stat"] > 3.0 and o["period_t_stat"] > 2.0
            st = "✅ 过 OOS 硬线(待冷审 Verifier)" if ok else "❌ OOS 未过 t>3.0 锁死"
            bench_str = f"{o.get('benchmark','')}: {o.get('bench_cagr_pct',0):+.2%} / {o.get('bench_sharpe',0):.2f} / -{o.get('bench_max_dd_pct',0):.2%}"
            lines.append(
                f"| `{r['spec'].strategy_id}` | {o['cagr_pct']:+.2%} | {o['sharpe']:.2f} | {o['daily_t_stat']:.2f} | "
                f"{o['period_t_stat']:.2f} | -{o['max_drawdown_pct']:.2%} | {o['rebalance_count']} | {o['ann_cost_bps']:.1f} | {bench_str} | {st} |"
            )

    md = "\n".join(lines)
    (ROOT_DIR / "reports" / "batch_11_audit.md").write_text(md, encoding="utf-8")
    (ROOT_DIR / "reports" / "batch_11_results.json").write_text(
        json.dumps(
            [{"strategy_id": r["spec"].strategy_id, "is": r["is"], "oos": r["oos"]} for r in results],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
