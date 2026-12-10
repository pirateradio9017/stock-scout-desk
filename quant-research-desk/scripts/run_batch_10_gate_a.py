"""Two-stage Batch 10 runner: China ERP + Sovereign Bond ETFs + Wide Stops + Pure 32-ETF US Smart-Beta."""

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
    _split_frames_chronological,
    run_in_sample_screen,
    run_strict_backtest,
    simulate_portfolio_split,
)
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from desk.paper_monitor import render_morning_brief  # noqa: E402
from scripts.fetch_batch10_factors import US_FACTOR_ETFS  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE, US_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import is_cn_etf  # noqa: E402
from strategies.research_batch_10 import (  # noqa: E402
    SPEC_CN_ERP_BOND_GOLD_V10,
    SPEC_CN_ERP_LOWVOL_WIDE_V10,
    SPEC_US_FACTOR_ETF_PULLBACK_V10,
    SPEC_US_VOL_MANAGED_TREND_V10,
    prepare_cn_batch10_frames,
    prepare_us_32_etf_frames,
    signal_cn_erp_bond_gold,
    signal_cn_erp_lowvol_wide,
    signal_us_factor_etf_pullback,
    signal_us_vol_managed_trend,
)


def _load_cached_frames(market: MarketType, timeframe: str = "1d") -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / timeframe
    frames: dict[str, pd.DataFrame] = {}
    is_etf_map: dict[str, bool] = {}
    us_etfs = {item.symbol for item in US_LONG_UNIVERSE if item.asset_class == "etf"}
    for csv_path in sorted(raw_dir.glob("*.csv")):
        symbol = csv_path.stem
        df = pd.read_csv(csv_path)
        frames[symbol] = standardize_ohlcv(df, market=market, timeframe=timeframe, symbol=symbol)
        is_etf_map[symbol] = is_cn_etf(symbol) if market == "CN" else (symbol in us_etfs)
    return frames, is_etf_map


def _load_extra_dir(directory: Path, market: MarketType) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if not directory.exists():
        return out
    for p in sorted(directory.glob("*.csv")):
        sym = p.stem
        out[sym] = standardize_ohlcv(pd.read_csv(p), market=market, timeframe="1d", symbol=sym)
    return out


def main() -> int:
    factors_dir = ROOT_DIR / "data" / "factors"
    b10_dir = factors_dir / "batch10"

    us_1d, us_etf = _load_cached_frames("US", "1d")
    cn_1d, cn_etf = _load_cached_frames("CN", "1d")

    us_factor_etfs = _load_extra_dir(b10_dir / "us_factor_etfs", "US")
    cn_bond_etfs = _load_extra_dir(b10_dir / "cn_bond_etfs", "CN")

    us_etf_full = {**us_etf, **{sym: True for sym in us_factor_etfs}}
    cn_etf_full = {**cn_etf, **{sym: True for sym in cn_bond_etfs}}

    us_clusters = {item.symbol: item.correlation_cluster for item in US_LONG_UNIVERSE}
    for sym, cluster in US_FACTOR_ETFS:
        us_clusters[sym] = cluster

    cn_clusters = {item.symbol: item.correlation_cluster for item in CN_LONG_UNIVERSE}
    cn_clusters["511010.SH"] = "CN_BOND"
    cn_clusters["511260.SH"] = "CN_BOND"

    us_macro_df = pd.read_csv(factors_dir / "us_macro_1d.csv")
    cn_bond_yield_df = pd.read_csv(factors_dir / "cn_bond_us_yield_1d.csv")
    cn_margin_df = pd.read_csv(factors_dir / "cn_margin_1d.csv")
    csi300_pe_df = pd.read_csv(b10_dir / "csi300_pe_lg.csv")

    cn_18_etf, cn_83_all = prepare_cn_batch10_frames(
        cn_1d, cn_bond_etfs, cn_etf_full, cn_bond_yield_df, cn_margin_df, csi300_pe_df
    )
    us_32_etf = prepare_us_32_etf_frames(us_1d, us_factor_etfs, us_etf, us_macro_df)

    candidates = [
        (SPEC_CN_ERP_BOND_GOLD_V10, cn_18_etf, signal_cn_erp_bond_gold, cn_etf_full, cn_clusters, 6_000.0),
        (SPEC_CN_ERP_LOWVOL_WIDE_V10, cn_83_all, signal_cn_erp_lowvol_wide, cn_etf_full, cn_clusters, 6_000.0),
        (SPEC_US_FACTOR_ETF_PULLBACK_V10, us_32_etf, signal_us_factor_etf_pullback, us_etf_full, us_clusters, 0.0),
        (SPEC_US_VOL_MANAGED_TREND_V10, us_32_etf, signal_us_vol_managed_trend, us_etf_full, us_clusters, 0.0),
    ]

    gate_a_rows = []
    oos_reports = []
    portfolio_audits = {}
    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"

    for spec, frames, sig_fn, etf_map, cluster_map, min_notional in candidates:
        is_stats = run_in_sample_screen(
            frames, sig_fn, spec, is_etf_map=etf_map, min_notional=min_notional
        )
        gate_a_rows.append((spec, is_stats))
        if is_stats.passed_bar:
            rep = run_strict_backtest(
                frames, sig_fn, spec, is_etf_map=etf_map, oos_ledger_path=ledger_path, min_notional=min_notional
            )
            oos_reports.append(rep)
            _, oos_frames = _split_frames_chronological(frames, split_ratio=0.70)
            p_res = simulate_portfolio_split(
                oos_frames,
                sig_fn,
                spec,
                split_name="OOS_30_PORTFOLIO_3SLOT",
                is_etf_map=etf_map,
                cluster_map=cluster_map,
                min_notional=min_notional,
                max_open_positions=3,
                enforce_cluster_cap=True,
            )
            portfolio_audits[spec.strategy_id] = {
                "stats": p_res["stats"].__dict__,
                "clustered_t_stat": p_res["clustered_t_stat"],
                "unique_entry_dates": p_res["unique_entry_dates"],
                "skipped_slot_cap": p_res["skipped_slot_cap"],
                "skipped_cluster_cap": p_res["skipped_cluster_cap"],
                "skipped_cash": p_res["skipped_cash"],
                "max_concurrent_positions": p_res["max_concurrent_positions"],
            }

    passed_is = sum(1 for _, s in gate_a_rows if s.passed_bar)
    passed_oos = sum(1 for r in oos_reports if r.out_of_sample.passed_bar)

    lines = [
        f"[TEST SUMMARY] 本次共测试思路/变体数: {len(candidates)} | 通过初筛数(Gate A 70% IS): {passed_is} | 30% 样本外通过数: {passed_oos}",
        "",
        f"# Research Batch 10 ERP估值+国债ETF宽止损与纯美股32-ETF审计报告 ({now_utc8_iso()})",
        "",
        "- **新增非东财数据源**：新浪国债 ETF（`511010.SH`、`511260.SH`）、乐咕沪深 300 历史滚动 PE（严格+2日发布滞后构建中国股债性价比 `ERP`）、美股 6 只 Smart-Beta 因子 ETF（`SCHD/VIG/USMV/SPLV/QUAL/MTUM`，纯 32 ETF 池零个股幸存者偏差）。",
        "",
        "## Gate A · 70% 样本内初筛结果",
        "",
        "| 策略 ID | 市场 | IS 笔数 | IS 胜率 | IS 平均单笔净收益 | IS t-stat | IS 总收益 | IS 回撤 | IS 成本(bps) | Gate A 结论 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for spec, s in gate_a_rows:
        st = "✅ 晋级 OOS" if s.passed_bar else "❌ 样本内淘汰(未动用OOS)"
        lines.append(
            f"| `{spec.strategy_id}` | {spec.market} | {s.trade_count} | {s.win_rate:.1%} | {s.mean_net_return:+.4%} | "
            f"{s.t_stat:.2f} | {s.total_return_pct:+.2%} | -{s.max_drawdown_pct:.2%} | {s.avg_roundtrip_cost_bps:.1f} | {st} |"
        )

    if oos_reports:
        lines.extend(
            [
                "",
                "## Gate B · 30% 样本外单次锁死考核（仅限 Gate A 晋级策略）",
                "",
                "| 策略 ID | OOS 笔数 | OOS 胜率 | OOS 平均单笔净收益 | OOS t-stat | OOS 总收益 | OOS 回撤 | OOS 成本(bps) | 裁决 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for r in oos_reports:
            o = r.out_of_sample
            st = "✅ 过 OOS 硬门槛(待 Verifier 裁决)" if o.passed_bar else "❌ OOS 失败锁死"
            lines.append(
                f"| `{r.strategy_id}` | {o.trade_count} | {o.win_rate:.1%} | {o.mean_net_return:+.4%} | "
                f"{o.t_stat:.2f} | {o.total_return_pct:+.2%} | -{o.max_drawdown_pct:.2%} | {o.avg_roundtrip_cost_bps:.1f} | {st} |"
            )

        lines.extend(
            [
                "",
                "## Gate B+ · 真实 3 仓位并发 + 赛道集群去重 + 入场日聚类 t-stat 审计",
                "",
                "| 策略 ID | 3仓笔数 | 胜率 | 单笔净收益 | 3仓 t-stat | 日聚类 t-stat | 独立入场日 | 3仓总收益 | 3仓回撤 | 拦截(仓位/赛道/现金) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for sid, p in portfolio_audits.items():
            ps = p["stats"]
            lines.append(
                f"| `{sid}` | {ps['trade_count']} | {ps['win_rate']:.1%} | {ps['mean_net_return']:+.4%} | "
                f"{ps['t_stat']:.2f} | {p['clustered_t_stat']:.2f} | {p['unique_entry_dates']} | "
                f"{ps['total_return_pct']:+.2%} | -{ps['max_drawdown_pct']:.2%} | "
                f"{p['skipped_slot_cap']}/{p['skipped_cluster_cap']}/{p['skipped_cash']} |"
            )

    md = "\n".join(lines)
    (ROOT_DIR / "reports" / "batch_10_audit.md").write_text(md, encoding="utf-8")
    (ROOT_DIR / "reports" / "batch_10_results.json").write_text(
        json.dumps(
            {"oos_reports": [r.to_dict() for r in oos_reports], "portfolio_audits": portfolio_audits},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
