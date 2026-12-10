"""Execute Research Batch 01 across US & CN expanded daily universes (strict 70/30 split)."""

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

from desk.backtester import run_strict_backtest  # noqa: E402
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.models import BacktestReport, MarketType, now_utc8_iso  # noqa: E402
from desk.paper_monitor import render_morning_brief  # noqa: E402
from risk_gate import is_cn_etf  # noqa: E402
from strategies.research_batch_01 import (  # noqa: E402
    CN_PAIR_MAP,
    SPEC_CN_DA_A,
    SPEC_PAIR_ZSCORE_CN,
    SPEC_PAIR_ZSCORE_US,
    SPEC_US_BOTTOM_VOL,
    US_PAIR_MAP,
    attach_benchmark_columns,
    signal_cn_da_a,
    signal_pair_zscore,
    signal_us_bottom_vol,
)


def _load_cached_frames(market: MarketType, timeframe: str = "1d") -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / timeframe
    frames: dict[str, pd.DataFrame] = {}
    is_etf_map: dict[str, bool] = {}
    for csv_path in sorted(raw_dir.glob("*.csv")):
        symbol = csv_path.stem
        df = pd.read_csv(csv_path)
        std = standardize_ohlcv(df, market=market, timeframe=timeframe, symbol=symbol)
        frames[symbol] = std
        if market == "CN":
            is_etf_map[symbol] = is_cn_etf(symbol)
        else:
            is_etf_map[symbol] = symbol in {"SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY"}
    return frames, is_etf_map


def _format_report_md(reports: list[BacktestReport], us_count: int, cn_count: int) -> str:
    total_trials = len(reports)
    passed_is = sum(1 for r in reports if r.in_sample.passed_bar)
    passed_oos = sum(1 for r in reports if r.out_of_sample.passed_bar)

    lines = [
        f"[TEST SUMMARY] 本次共测试思路/变体数: {total_trials} | 通过初筛数: {passed_is} | 30% 样本外通过数: {passed_oos}",
        "",
        f"# Research Batch 01 严格全成本回测报告 ({now_utc8_iso()})",
        "",
        f"- **美股有效样本池**：`{us_count}` 只标的多周期日线（*注：`yfinance` 免费源不含已退市美股，存在幸存者偏差限制*）",
        f"- **A 股有效样本池**：`{cn_count}` 只标的日线（含 `T+1` 次日开盘约束、100 股整数手、`¥5` 单边最低佣金、卖出 `5 bps` 印花税与涨跌停过滤）",
        "- **硬验收门槛**：`t-stat > 3.0` 且 `交易笔数 >= 100`，后 `30%` 样本外仅运行 1 次，失败即锁死作废。",
        "",
        "## 各策略 70% 样本内 vs 30% 样本外对照",
        "",
        "| 策略 ID | 市场 | IS(70%) 笔数 | IS t-stat | IS 总收益 | OOS(30%) 笔数 | OOS 胜率 | OOS 平均单笔净收益 | OOS t-stat | OOS 最大回撤 | OOS 往返成本(bps) | 是否达标 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in reports:
        is_s = r.in_sample
        oos = r.out_of_sample
        status = "✅ 待送 Verifier" if oos.passed_bar else "❌ 未达标作废"
        lines.append(
            f"| `{r.strategy_id}` | {r.market} | {is_s.trade_count} | {is_s.t_stat:.2f} | {is_s.total_return_pct:+.2%} | "
            f"{oos.trade_count} | {oos.win_rate:.1%} | {oos.mean_net_return:+.4%} | {oos.t_stat:.2f} | "
            f"-{oos.max_drawdown_pct:.2%} | {oos.avg_roundtrip_cost_bps:.1f} | {status} |"
        )

    lines.append("")
    lines.append("## 物理机制双问审计摘要")
    for spec, r in zip(
        [SPEC_US_BOTTOM_VOL, SPEC_CN_DA_A, SPEC_PAIR_ZSCORE_US, SPEC_PAIR_ZSCORE_CN],
        reports,
    ):
        lines.extend(
            [
                f"### `{spec.strategy_id}`",
                f"- **谁在付钱**：{spec.counterparty_thesis}",
                f"- **失效条件**：{spec.invalidation_regime}",
                f"- **OOS 区间**：`{r.out_of_sample.start_time}` ~ `{r.out_of_sample.end_time}`",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    us_frames, us_etf = _load_cached_frames("US", "1d")
    cn_frames, cn_etf = _load_cached_frames("CN", "1d")

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"

    r1 = run_strict_backtest(
        us_frames, signal_us_bottom_vol, SPEC_US_BOTTOM_VOL, is_etf_map=us_etf, oos_ledger_path=ledger_path
    )
    r2 = run_strict_backtest(
        cn_frames, signal_cn_da_a, SPEC_CN_DA_A, is_etf_map=cn_etf, oos_ledger_path=ledger_path
    )

    us_paired = attach_benchmark_columns(us_frames, US_PAIR_MAP)
    r3 = run_strict_backtest(
        us_paired, signal_pair_zscore, SPEC_PAIR_ZSCORE_US, is_etf_map=us_etf, oos_ledger_path=ledger_path
    )

    cn_paired = attach_benchmark_columns(cn_frames, CN_PAIR_MAP)
    r4 = run_strict_backtest(
        cn_paired, signal_pair_zscore, SPEC_PAIR_ZSCORE_CN, is_etf_map=cn_etf, oos_ledger_path=ledger_path
    )

    reports = [r1, r2, r3, r4]
    md = _format_report_md(reports, len(us_frames), len(cn_frames))

    md_path = ROOT_DIR / "reports" / "batch_01_audit.md"
    json_path = ROOT_DIR / "reports" / "batch_01_results.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(
        json.dumps([r.to_dict() for r in reports], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Also update morning brief draft
    passed_list = [
        f"{r.strategy_id}（待异构 Verifier 核验）：样本外 t-stat={r.out_of_sample.t_stat:.2f}, 笔数={r.out_of_sample.trade_count}, 往返成本={r.out_of_sample.avg_roundtrip_cost_bps:.1f} bps"
        for r in reports
        if r.out_of_sample.passed_bar
    ]
    rejected_list = [
        f"{r.strategy_id}：OOS t-stat={r.out_of_sample.t_stat:.2f}, 笔数={r.out_of_sample.trade_count}, OOS平均净收益={r.out_of_sample.mean_net_return:+.4%}"
        for r in reports
        if not r.out_of_sample.passed_bar
    ]
    brief = render_morning_brief(
        date_str="2026-11-28",
        tested_ideas=len(reports),
        passed_is=sum(1 for r in reports if r.in_sample.passed_bar),
        accepted_items=[],  # None accepted yet until heterogeneous Verifier signs off!
        rejected_items=rejected_list + [f"[PENDING_VERIFIER] {x}" for x in passed_list],
        decision_prompt=(
            "请确认是否将通过 Backtester 门槛的策略包送交异构模型 Verifier（Claude/GPT）独立重跑裁决。"
            if passed_list
            else "Batch 01 均未过 OOS 硬门槛并已锁死作废，请拍板下一批新思路方向。"
        ),
    )
    (ROOT_DIR / "reports" / "morning_brief_2026-11-28.txt").write_text(brief, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
