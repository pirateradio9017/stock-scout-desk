"""Run 8-year strictly causal historical calibration for the 5 upgraded playbooks + consensus."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from advisor.calibration import STATS_PATH, run_full_calibration  # noqa: E402
from advisor.playbooks import PLAYBOOK_LABELS  # noqa: E402


def main() -> None:
    res = run_full_calibration(save=True)
    print(f"=== 六大打法 8 年实证胜率体检 ({res['window']}) ===")
    print(f"成交与成本口径: {res['cost_model']}\n")
    for mkt in ("US", "CN"):
        print(f"## {mkt} 市场实测体检")
        print("| 打法 | 触发笔数 | 20日胜率 | 10日均净收益 | 20日均净收益 | 20日超额Alpha | 20日盈亏比(PF) | 顺风20日 | 逆风20日 | 自动权重 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        stats = res["playbooks"].get(mkt, {})
        for pb_id, s in stats.items():
            label = PLAYBOOK_LABELS.get(pb_id, "多打法共振(>=2套)")
            if s.get("trades", 0) == 0:
                print(f"| {label} | 0 | - | - | - | - | - | - | - | {s.get('weight_multiplier')} |")
                continue
            ro = f"{s['risk_on_mean_20d_pct']:+.2f}%" if s.get("risk_on_mean_20d_pct") is not None else "-"
            roff = f"{s['risk_off_mean_20d_pct']:+.2f}%" if s.get("risk_off_mean_20d_pct") is not None else "-"
            print(
                f"| {label} | {s['trades']} | {s['win_rate_20d_pct']:.1f}% | "
                f"{s['mean_net_10d_pct']:+.2f}% | {s['mean_net_20d_pct']:+.2f}% | "
                f"{s['mean_alpha_20d_pct']:+.2f}% | {s['profit_factor_20d']:.2f} | "
                f"{ro} | {roff} | {s['weight_multiplier']:.2f}x |"
            )
        print()
    print(f"已落盘校准权重至: {STATS_PATH}")


if __name__ == "__main__":
    main()
