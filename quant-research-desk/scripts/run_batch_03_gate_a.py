"""Two-stage Batch 03 runner: Gate A (70% IS ONLY) -> single-shot 30% OOS ONLY if Gate A passes."""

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

from desk.backtester import run_in_sample_screen, run_strict_backtest  # noqa: E402
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.models import MarketType, now_utc8_iso  # noqa: E402
from desk.paper_monitor import render_morning_brief  # noqa: E402
from risk_gate import is_cn_etf  # noqa: E402
from strategies.research_batch_03 import (  # noqa: E402
    SPEC_CN_ETF_DIP_V3,
    SPEC_CN_WHITEHORSE_DIP_V3,
    SPEC_US_BREAKOUT_TRAIL_V3,
    SPEC_US_DEEP_DIP_V3,
    prepare_cn_regime_frames,
    prepare_us_triple_regime,
    signal_cn_dip_reclaim,
    signal_us_breakout_trail,
    signal_us_deep_dip,
)


def _load_cached_frames(market: MarketType, timeframe: str = "1d") -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / timeframe
    frames: dict[str, pd.DataFrame] = {}
    is_etf_map: dict[str, bool] = {}
    us_etfs = {"SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY"}
    for csv_path in sorted(raw_dir.glob("*.csv")):
        symbol = csv_path.stem
        df = pd.read_csv(csv_path)
        frames[symbol] = standardize_ohlcv(df, market=market, timeframe=timeframe, symbol=symbol)
        is_etf_map[symbol] = is_cn_etf(symbol) if market == "CN" else (symbol in us_etfs)
    return frames, is_etf_map


def main() -> int:
    us_1d, us_etf = _load_cached_frames("US", "1d")
    cn_1d, cn_etf = _load_cached_frames("CN", "1d")

    us_frames = prepare_us_triple_regime(us_1d)
    cn_etf_frames = prepare_cn_regime_frames(cn_1d, etf_only=True)
    cn_all_frames = prepare_cn_regime_frames(cn_1d, etf_only=False)

    candidates = [
        (SPEC_US_DEEP_DIP_V3, us_frames, signal_us_deep_dip, us_etf, 0.0),
        (SPEC_US_BREAKOUT_TRAIL_V3, us_frames, signal_us_breakout_trail, us_etf, 0.0),
        (SPEC_CN_ETF_DIP_V3, cn_etf_frames, signal_cn_dip_reclaim, cn_etf, 10_000.0),
        (SPEC_CN_WHITEHORSE_DIP_V3, cn_all_frames, signal_cn_dip_reclaim, cn_etf, 10_000.0),
    ]

    gate_a_rows = []
    oos_reports = []
    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"

    for spec, frames, sig_fn, etf_map, min_notional in candidates:
        is_stats = run_in_sample_screen(
            frames, sig_fn, spec, is_etf_map=etf_map, min_notional=min_notional
        )
        gate_a_rows.append((spec, is_stats))
        if is_stats.passed_bar:
            rep = run_strict_backtest(
                frames, sig_fn, spec, is_etf_map=etf_map, oos_ledger_path=ledger_path, min_notional=min_notional
            )
            oos_reports.append(rep)

    passed_is = sum(1 for _, s in gate_a_rows if s.passed_bar)
    passed_oos = sum(1 for r in oos_reports if r.out_of_sample.passed_bar)

    lines = [
        f"[TEST SUMMARY] 本次共测试思路/变体数: {len(candidates)} | 通过初筛数(Gate A 70% IS): {passed_is} | 30% 样本外通过数: {passed_oos}",
        "",
        f"# Research Batch 03 两阶段审计报告 ({now_utc8_iso()})",
        "",
        "- **执行机制**：先运行 Gate A（物理屏蔽后 30% OOS），仅 IS `t-stat > 3.0` 且笔数 `>= 100` 者获准进入单次 OOS 考核。",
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
            st = "✅ 待送异构 Verifier" if o.passed_bar else "❌ OOS 失败锁死"
            lines.append(
                f"| `{r.strategy_id}` | {o.trade_count} | {o.win_rate:.1%} | {o.mean_net_return:+.4%} | "
                f"{o.t_stat:.2f} | {o.total_return_pct:+.2%} | -{o.max_drawdown_pct:.2%} | {o.avg_roundtrip_cost_bps:.1f} | {st} |"
            )

    md = "\n".join(lines)
    (ROOT_DIR / "reports" / "batch_03_audit.md").write_text(md, encoding="utf-8")
    (ROOT_DIR / "reports" / "batch_03_results.json").write_text(
        json.dumps([r.to_dict() for r in oos_reports], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pending_v = [
        f"{r.strategy_id}（待异构 Verifier 核验）：OOS t-stat={r.out_of_sample.t_stat:.2f}, 笔数={r.out_of_sample.trade_count}, 往返成本={r.out_of_sample.avg_roundtrip_cost_bps:.1f} bps"
        for r in oos_reports
        if r.out_of_sample.passed_bar
    ]
    rejected_items = [
        f"{spec.strategy_id}：Gate A 样本内淘汰 (IS t-stat={s.t_stat:.2f}, 笔数={s.trade_count})"
        for spec, s in gate_a_rows
        if not s.passed_bar
    ] + [
        f"{r.strategy_id}：OOS 淘汰 (OOS t-stat={r.out_of_sample.t_stat:.2f}, 笔数={r.out_of_sample.trade_count})"
        for r in oos_reports
        if not r.out_of_sample.passed_bar
    ]
    brief = render_morning_brief(
        date_str="2026-11-28",
        tested_ideas=len(candidates),
        passed_is=passed_is,
        accepted_items=[],
        rejected_items=rejected_items + [f"[PENDING_VERIFIER] {p}" for p in pending_v],
        decision_prompt=(
            "Batch 03 有策略跨过 Backtester 30% OOS 硬门槛，请确认由异构模型 Verifier 执行独立 [ACCEPTED]/[REJECTED] 验收。"
            if pending_v
            else "Batch 03 未通过 Gate A 或 OOS 门槛（未动用 OOS 的思路已保护样本外纯净度），请指示下一轮研究方向。"
        ),
    )
    (ROOT_DIR / "reports" / "morning_brief_2026-11-28.txt").write_text(brief, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
