"""Execute Research Batch 02 (geometric-qfq fixed CN 1d + US 1d/1h MTF, strict 70/30 OOS)."""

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
from strategies.research_batch_02 import (  # noqa: E402
    SPEC_CN_ETF_MOMENTUM_V2,
    SPEC_US_MTF_PULLBACK_V2,
    SPEC_US_RSI2_REVERSION_V2,
    prepare_cn_etf_frames,
    prepare_us_daily_with_spy,
    prepare_us_mtf_frames,
    signal_cn_etf_momentum,
    signal_us_mtf_pullback,
    signal_us_rsi2_reversion,
)


def _load_cached_frames(market: MarketType, timeframe: str) -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    raw_dir = ROOT_DIR / "data" / "raw" / market.lower() / timeframe
    frames: dict[str, pd.DataFrame] = {}
    is_etf_map: dict[str, bool] = {}
    us_etfs = {"SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY"}
    for csv_path in sorted(raw_dir.glob("*.csv")):
        symbol = csv_path.stem
        df = pd.read_csv(csv_path)
        std = standardize_ohlcv(df, market=market, timeframe=timeframe, symbol=symbol)
        frames[symbol] = std
        is_etf_map[symbol] = is_cn_etf(symbol) if market == "CN" else (symbol in us_etfs)
    return frames, is_etf_map


def _format_report_md(reports: list[BacktestReport]) -> str:
    total_trials = len(reports)
    passed_is = sum(1 for r in reports if r.in_sample.passed_bar)
    passed_oos = sum(1 for r in reports if r.out_of_sample.passed_bar)

    lines = [
        f"[TEST SUMMARY] 本次共测试思路/变体数: {total_trials} | 通过初筛数: {passed_is} | 30% 样本外通过数: {passed_oos}",
        "",
        f"# Research Batch 02 严格全成本回测报告 ({now_utc8_iso()})",
        "",
        "- **数据底座修复确认**：A 股 `1d` 已全面切换为**等比前复权**（全量 `> 0`，零负股价隐患）。",
        "- **多周期协同验证**：引入美股 `1h`（2 年）+ `1d`（`t-1` 已收盘防未来函数对齐）实测。",
        "- **硬验收门槛**：`t-stat > 3.0` 且 `有效交易笔数 >= 100`，后 `30%` 样本外仅运行 1 次。",
        "",
        "## 70% 样本内 vs 30% 样本外对照",
        "",
        "| 策略 ID | 市场/周期 | IS(70%) 笔数 | IS t-stat | IS 总收益 | OOS(30%) 笔数 | OOS 胜率 | OOS 平均单笔净收益 | OOS t-stat | OOS 最大回撤 | OOS 往返成本(bps) | 裁决 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in reports:
        is_s = r.in_sample
        oos = r.out_of_sample
        status = "✅ 待送异构 Verifier" if oos.passed_bar else "❌ 未达标作废"
        lines.append(
            f"| `{r.strategy_id}` | {r.market} | {is_s.trade_count} | {is_s.t_stat:.2f} | {is_s.total_return_pct:+.2%} | "
            f"{oos.trade_count} | {oos.win_rate:.1%} | {oos.mean_net_return:+.4%} | {oos.t_stat:.2f} | "
            f"-{oos.max_drawdown_pct:.2%} | {oos.avg_roundtrip_cost_bps:.1f} | {status} |"
        )
    return "\n".join(lines)


def main() -> int:
    us_1d, us_etf = _load_cached_frames("US", "1d")
    us_1h, _ = _load_cached_frames("US", "1h")
    cn_1d, cn_etf = _load_cached_frames("CN", "1d")

    # Sanity check: zero negative geometric qfq prices in CN_1d
    neg_cn = [s for s, d in cn_1d.items() if (d["close"] <= 0).any()]
    if neg_cn:
        raise RuntimeError(f"CN_1d 仍存在非正复权股价: {neg_cn}")

    ledger_path = ROOT_DIR / "reports" / "oos_lock_ledger.json"

    mtf_frames = prepare_us_mtf_frames(us_1h, us_1d)
    r1 = run_strict_backtest(
        mtf_frames, signal_us_mtf_pullback, SPEC_US_MTF_PULLBACK_V2, is_etf_map=us_etf, oos_ledger_path=ledger_path
    )

    us_daily_reg = prepare_us_daily_with_spy(us_1d)
    r2 = run_strict_backtest(
        us_daily_reg, signal_us_rsi2_reversion, SPEC_US_RSI2_REVERSION_V2, is_etf_map=us_etf, oos_ledger_path=ledger_path
    )

    cn_etf_frames = prepare_cn_etf_frames(cn_1d)
    r3 = run_strict_backtest(
        cn_etf_frames, signal_cn_etf_momentum, SPEC_CN_ETF_MOMENTUM_V2, is_etf_map=cn_etf, oos_ledger_path=ledger_path
    )

    reports = [r1, r2, r3]
    md = _format_report_md(reports)
    (ROOT_DIR / "reports" / "batch_02_audit.md").write_text(md, encoding="utf-8")
    (ROOT_DIR / "reports" / "batch_02_results.json").write_text(
        json.dumps([r.to_dict() for r in reports], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pending_verifier = [
        f"{r.strategy_id}（待异构 Verifier 核验）：OOS t-stat={r.out_of_sample.t_stat:.2f}，笔数={r.out_of_sample.trade_count}，平均单笔={r.out_of_sample.mean_net_return:+.4%}，往返成本={r.out_of_sample.avg_roundtrip_cost_bps:.1f} bps"
        for r in reports
        if r.out_of_sample.passed_bar
    ]
    rejected = [
        f"{r.strategy_id}：OOS t-stat={r.out_of_sample.t_stat:.2f}，笔数={r.out_of_sample.trade_count}，平均单笔={r.out_of_sample.mean_net_return:+.4%}"
        for r in reports
        if not r.out_of_sample.passed_bar
    ]
    brief = render_morning_brief(
        date_str="2026-11-28",
        tested_ideas=len(reports),
        passed_is=sum(1 for r in reports if r.in_sample.passed_bar),
        accepted_items=[],
        rejected_items=rejected + [f"[PENDING_VERIFIER] {p}" for p in pending_verifier],
        decision_prompt=(
            "Batch 02 有策略跨过 Backtester 硬门槛，请指定异构模型 Verifier（如 Claude / GPT）执行独立 [ACCEPTED]/[REJECTED] 裁决。"
            if pending_verifier
            else "Batch 02 均未跨过 OOS 硬门槛并已锁死作废，请决定下一步全新探索方向。"
        ),
    )
    (ROOT_DIR / "reports" / "morning_brief_2026-11-28.txt").write_text(brief, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
