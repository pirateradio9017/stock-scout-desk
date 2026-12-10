"""Initialize quant research desk directories and segregated US/CN paper ledgers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.paper_monitor import load_or_init_paper_state, render_morning_brief  # noqa: E402


def main() -> int:
    for rel in ("data/raw", "data/metadata", "strategies", "backtest", "paper", "reports"):
        (ROOT_DIR / rel).mkdir(parents=True, exist_ok=True)

    us_state, us_path = load_or_init_paper_state("US")
    cn_state, cn_path = load_or_init_paper_state("CN")

    brief = render_morning_brief(
        date_str="INIT",
        tested_ideas=0,
        passed_is=0,
        accepted_items=[],
        rejected_items=[],
        decision_prompt="基础设施已初始化，请指定首条待立项测试的美股或 A 股策略思路。",
    )
    brief_path = ROOT_DIR / "reports" / "morning_brief_init.txt"
    brief_path.write_text(brief, encoding="utf-8")

    print(f"US_PAPER initialized at {us_path} (equity=${us_state['equity']:,.2f} {us_state['currency']})")
    print(f"CN_PAPER initialized at {cn_path} (equity=¥{cn_state['equity']:,.2f} {cn_state['currency']})")
    print(f"Morning brief template saved to {brief_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
