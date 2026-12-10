"""Closed-loop self-audit: grade past picks logged in `advisor/signal_journal.jsonl`.

Checks how every past recommended pick performed since recommendation date:
- Current return vs recommendation price
- Whether it reached T1 / T2 or hit Stop Loss
- Breakdown by playbook so weak playbooks can be tuned or dropped over time
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from advisor.data_loader import fetch_single_stock_live  # noqa: E402

JOURNAL_PATH = ROOT_DIR / "advisor" / "signal_journal.jsonl"


def main() -> None:
    if not JOURNAL_PATH.exists():
        print("暂无历史推票记录（请先运行 scripts/scan_picks.py 生成推票日志）。")
        return

    rows = [json.loads(line) for line in JOURNAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("历史推票日志为空。")
        return

    print(f"# 历史推票自动复盘（共 `{len(rows)}` 条记录）\n")
    print("| 推荐日期 | 市场 | 标的 | 推荐价 | 最新价 | 涨跌幅 | 状态 | 命中打法 |")
    print("|---|---|---|---:|---:|---:|---|---|")

    cache: dict[str, Any] = {}
    rets: list[float] = []
    for r in rows:
        sym = r["symbol"]
        if sym not in cache:
            _, _, df, _, _ = fetch_single_stock_live(sym)
            cache[sym] = df
        df = cache[sym]
        rec_date = str(r.get("as_of_date", ""))
        rec_px = float(r["price"])
        stop_px = float(r["stop_loss"])
        t1_px = float(r["target_1"])
        t2_px = float(r["target_2"])

        if df is None or df.empty:
            print(f"| {rec_date} | {r['market']} | {sym} | {rec_px} | DATA_PENDING | - | 待更新 | {','.join(r.get('playbooks', []))} |")
            continue

        after = df[df["date_str"] > rec_date]
        cur_px = float(df["close"].iloc[-1])
        chg = (cur_px / rec_px - 1.0) * 100.0
        rets.append(chg)

        status = "跟踪中(当日)"
        if not after.empty:
            hit_stop = bool((after["low"] <= stop_px).any())
            hit_t2 = bool((after["high"] >= t2_px).any())
            hit_t1 = bool((after["high"] >= t1_px).any())
            if hit_stop and not hit_t1:
                status = "❌ 触发止损"
            elif hit_t2:
                status = "🎯 达成T2主目标"
            elif hit_t1:
                status = "✅ 达成T1减仓"
            else:
                status = "⏳ 持仓跟踪中"

        print(f"| {rec_date} | {r['market']} | **{sym}** {r.get('name','')[:6]} | {rec_px} | {round(cur_px, 2)} | {chg:+.2f}% | {status} | {','.join(r.get('playbooks', []))} |")

    if rets:
        print(f"\n> 汇总：平均浮动收益 `{np.mean(rets):+.2f}%` | 胜率 `{np.mean(np.array(rets) > 0)*100:.1f}%`")


if __name__ == "__main__":
    main()
