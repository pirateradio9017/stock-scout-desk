"""Agent 6 + Risk Integration: Paper Monitor & Morning/Weekly Brief generator.

Strict Paper-Only ledger:
- Separate US_PAPER ($5,000 USD) and CN_PAPER (¥50,000 CNY) accounts
- Every open order MUST pass scripts/risk_gate.evaluate_order()
- Never touches any live brokerage API
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from desk.models import ACCOUNT_DEFAULTS, MarketType, now_utc8_iso

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from risk_gate import GateResult, evaluate_order  # noqa: E402


def default_paper_state(market: MarketType) -> dict[str, Any]:
    """Create initial segregated paper account state."""
    cfg = ACCOUNT_DEFAULTS[market]
    return {
        "account_id": cfg["account_id"],
        "market": market,
        "currency": cfg["currency"],
        "mode": "PAPER_ONLY_NO_LIVE_EXECUTION",
        "initial_equity": cfg["initial_equity"],
        "equity": cfg["initial_equity"],
        "cash": cfg["initial_equity"],
        "peak_equity": cfg["initial_equity"],
        "current_drawdown_pct": 0.0,
        "daily_pnl_pct": 0.0,
        "halted": False,
        "halt_reason": "",
        "feed_stale": False,
        "open_positions": [],
        "closed_trades": [],
        "updated_at_utc8": now_utc8_iso(),
    }


def load_or_init_paper_state(market: MarketType, paper_dir: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load segregated US_PAPER or CN_PAPER ledger JSON, initializing if absent."""
    target_dir = paper_dir or (ROOT_DIR / "paper")
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{market.lower()}_paper_state.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), path
    state = default_paper_state(market)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state, path


def save_paper_state(state: dict[str, Any], path: Path) -> None:
    state["updated_at_utc8"] = now_utc8_iso()
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def submit_paper_signal(
    market: MarketType,
    order: dict[str, Any],
    strategy: dict[str, Any],
    simulated_fill_price: float,
    paper_dir: Path | None = None,
) -> tuple[GateResult, dict[str, Any]]:
    """Validate signal through deterministic risk_gate.py and record paper fill if approved."""
    state, state_path = load_or_init_paper_state(market, paper_dir)
    if state.get("halted"):
        raise RuntimeError(f"ACCOUNT_HALTED: {state['account_id']} 已停机 ({state.get('halt_reason')})")

    cluster = str(order.get("correlation_cluster", "")).strip()
    cluster_risk = 0.0
    if cluster:
        cluster_risk = sum(
            float(pos.get("risk_pct", 0.0))
            for pos in state["open_positions"]
            if pos.get("correlation_cluster") == cluster
        )

    payload = {
        "order": {**order, "market": market},
        "account": {
            "equity": state["equity"],
            "daily_pnl_pct": state["daily_pnl_pct"],
            "current_drawdown_pct": state["current_drawdown_pct"],
            "open_positions_count": len(state["open_positions"]),
            "risk_per_trade_pct": ACCOUNT_DEFAULTS[market]["risk_per_trade_pct"],
            "max_single_position_pct": ACCOUNT_DEFAULTS[market]["max_single_position_pct"],
            "feed_stale": state["feed_stale"],
            "cluster_existing_risk_pct": cluster_risk,
        },
        "strategy": strategy,
    }

    gate_res = evaluate_order(payload)
    if not gate_res.approved:
        return gate_res, state

    signal_px = float(order["entry_price"])
    fill_px = float(simulated_fill_price)
    slippage_bps = ((fill_px - signal_px) / signal_px) * 10_000.0 if signal_px > 0 else 0.0
    notional = gate_res.shares * fill_px
    if notional > float(state["cash"]):
        gate_res.approved = False
        gate_res.reasons.append(
            f"INSUFFICIENT_PAPER_CASH: 模拟可用资金 {state['cash']:.2f} < 所需名义金额 {notional:.2f}"
        )
        return gate_res, state

    state["cash"] = round(float(state["cash"]) - notional, 2)
    state["open_positions"].append(
        {
            "symbol": gate_res.symbol,
            "strategy_id": strategy.get("strategy_id", "UNKNOWN"),
            "shares": gate_res.shares,
            "signal_price": signal_px,
            "entry_price": fill_px,
            "slippage_bps": round(slippage_bps, 2),
            "stop_price": gate_res.stop_price,
            "risk_pct": gate_res.effective_risk_pct,
            "correlation_cluster": cluster,
            "opened_at_utc8": now_utc8_iso(),
        }
    )
    save_paper_state(state, state_path)
    return gate_res, state


def render_morning_brief(
    date_str: str,
    tested_ideas: int,
    passed_is: int,
    accepted_items: list[str],
    rejected_items: list[str],
    decision_prompt: str,
    paper_dir: Path | None = None,
) -> str:
    """Render standardized Night Shift Morning Brief matching README.md template."""
    us_state, _ = load_or_init_paper_state("US", paper_dir)
    cn_state, _ = load_or_init_paper_state("CN", paper_dir)

    us_ret = (us_state["equity"] / us_state["initial_equity"]) - 1.0
    cn_ret = (cn_state["equity"] / cn_state["initial_equity"]) - 1.0

    lines = [
        f"[早报 {date_str} | 北京时间 08:30]",
        f"测试统计：昨晚共测试 {tested_ideas} 个想法 | 通过初筛 {passed_is} 个 | Verifier [ACCEPTED] {len(accepted_items)} 个",
        "",
        "1. 策略审计结果：",
    ]
    for item in accepted_items:
        lines.append(f"   - [ACCEPTED] {item}")
    for item in rejected_items:
        lines.append(f"   - [REJECTED] {item}")
    if not accepted_items and not rejected_items:
        lines.append("   - 本周期暂无已送审策略。")

    lines.extend(
        [
            "2. Paper 模拟账户状态（只研不交易）：",
            (
                f"   - US_PAPER：净值 ${us_state['equity']:,.2f} "
                f"(累计 {us_ret:+.2%} | 回撤 -{us_state['current_drawdown_pct']:.2%}) "
                f"| 持仓 {len(us_state['open_positions'])}/3"
            ),
            (
                f"   - CN_PAPER：净值 ¥{cn_state['equity']:,.2f} "
                f"(累计 {cn_ret:+.2%} | 回撤 -{cn_state['current_drawdown_pct']:.2%}) "
                f"| 持仓 {len(cn_state['open_positions'])}/3"
            ),
            "3. 今日唯一需要灏哥拍板的 1 件事：",
            f"   - {decision_prompt}",
        ]
    )
    return "\n".join(lines)
