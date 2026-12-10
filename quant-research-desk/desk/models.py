"""Shared data models, market constants, and account specifications for the research desk."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
import math
from typing import Any, Literal

MarketType = Literal["US", "CN"]
TimeframeType = Literal["5m", "15m", "1h", "4h", "1d"]

UTC8 = timezone(timedelta(hours=8))

TIMEFRAME_MINUTES: dict[str, int] = {
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}

ACCOUNT_DEFAULTS: dict[str, dict[str, Any]] = {
    "US": {
        "account_id": "US_PAPER",
        "currency": "USD",
        "initial_equity": 5_000.0,
        "risk_per_trade_pct": 0.005,
        "max_single_position_pct": 0.35,
        "max_open_positions": 3,
        "daily_loss_halt_pct": 0.02,
        "max_drawdown_halt_pct": 0.30,
        "lot_size": 1,
        "t_plus_one": False,
    },
    "CN": {
        "account_id": "CN_PAPER",
        "currency": "CNY",
        "initial_equity": 50_000.0,
        "risk_per_trade_pct": 0.005,
        "max_single_position_pct": 0.35,
        "max_open_positions": 3,
        "daily_loss_halt_pct": 0.02,
        "max_drawdown_halt_pct": 0.30,
        "lot_size": 100,
        "t_plus_one": True,
    },
}


def get_order_lot_rules(
    market: str,
    symbol: str = "",
    asset_class: str = "equity",
    name: str = "",
) -> dict[str, Any]:
    """Return board-aware exchange trading rules (min_order_qty, qty_step, limit_pct, t_plus_one).

    Enforces SSE Rule 6.7 for STAR Market (688/689): minimum 200 shares, 1-share increment >= 200,
    and 20% daily price limit; ChiNext (300/301): 100-share lot, 20% limit; BSE: 100-share min /
    1-share increment, 30% limit; ST: 5% limit (20% on STAR/ChiNext); Main board & ETF: 100-share lot.
    """
    mkt = str(market or "").strip().upper()
    if mkt != "CN":
        return {
            "board": "US",
            "min_order_qty": 1,
            "qty_step": 1,
            "limit_pct": None,
            "t_plus_one": False,
        }

    sym = str(symbol or "").strip().upper()
    ac = str(asset_class or "equity").strip().lower()
    nm = str(name or "").strip().upper()
    is_etf = ac == "etf" or sym.startswith(("51", "15", "56", "58"))
    if is_etf:
        lim = 0.20 if sym.startswith(("588", "589", "159915", "159949", "159977", "159781", "159782", "159783")) else 0.10
        return {
            "board": "CN_ETF",
            "min_order_qty": 100,
            "qty_step": 100,
            "limit_pct": lim,
            "t_plus_one": True,
        }

    is_star = sym.startswith(("688", "689"))
    is_chinext = sym.startswith(("300", "301"))
    is_bse = sym.endswith(".BJ") or sym.startswith(("8", "4", "920"))
    is_st = ("ST" in nm) or ("退" in nm)

    if is_star:
        return {
            "board": "STAR_ST" if is_st else "STAR",
            "min_order_qty": 200,
            "qty_step": 1,
            "limit_pct": 0.20,
            "t_plus_one": True,
        }
    if is_chinext:
        return {
            "board": "CHINEXT_ST" if is_st else "CHINEXT",
            "min_order_qty": 100,
            "qty_step": 100,
            "limit_pct": 0.20,
            "t_plus_one": True,
        }
    if is_bse:
        return {
            "board": "BSE",
            "min_order_qty": 100,
            "qty_step": 1,
            "limit_pct": 0.30,
            "t_plus_one": True,
        }
    return {
        "board": "CN_ST" if is_st else "MAIN",
        "min_order_qty": 100,
        "qty_step": 100,
        "limit_pct": 0.05 if is_st else 0.10,
        "t_plus_one": True,
    }


def round_order_shares(
    raw_shares: float,
    market: str,
    symbol: str = "",
    asset_class: str = "equity",
    name: str = "",
) -> int:
    """Round continuous share estimate down to an exchange-valid buy quantity (returns 0 if below min_order_qty)."""
    try:
        val = float(raw_shares)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(val) or val <= 0.0:
        return 0
    rules = get_order_lot_rules(market, symbol=symbol, asset_class=asset_class, name=name)
    min_q = int(rules["min_order_qty"])
    step = max(1, int(rules["qty_step"]))
    if val + 1e-9 < min_q:
        return 0
    extra = int(math.floor((val + 1e-9 - min_q) / step)) * step
    return min_q + max(0, extra)


def now_utc8_iso() -> str:
    """Return current Beijing time (UTC+8) in ISO-8601 format."""
    return datetime.now(UTC8).isoformat(timespec="seconds")


@dataclass
class UniverseSymbol:
    """Metadata for a candidate equity or ETF in the research universe."""

    market: MarketType
    symbol: str
    name: str = ""
    asset_class: str = "equity"  # "equity" or "etf"
    is_otc: bool = False
    is_delisted: bool = False
    delisted_date: str | None = None
    correlation_cluster: str = ""


@dataclass
class DataBatchMetadata:
    """Standardized delivery metadata required from Data Engineer."""

    source: str
    fetched_at_utc8: str
    market: MarketType
    timeframe: str
    universe_count: int
    delisted_included: int
    excluded_blacklist_count: int
    excluded_reasons: dict[str, list[str]] = field(default_factory=dict)
    gap_flags: list[dict[str, Any]] = field(default_factory=list)
    feed_stale: bool = False
    coverage_start: str | None = None
    coverage_end: str | None = None
    missing_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StrategySpec:
    """Formal, falsifiable strategy specification from Quant Strategist."""

    strategy_id: str
    name: str
    market: MarketType
    timeframe: TimeframeType
    higher_timeframe: TimeframeType | None
    counterparty_thesis: str  # Who is on the other side paying you?
    invalidation_regime: str  # What market structure change destroys this edge?
    trial_count: int  # Total ideas/variants tested in this batch (must be pre-registered)
    params: dict[str, Any] = field(default_factory=dict)
    correlation_cluster: str = ""

    def validate(self) -> None:
        if not self.counterparty_thesis.strip():
            raise ValueError("Quant Strategist 必须先回答：谁在另一边为你付钱（counterparty_thesis）")
        if not self.invalidation_regime.strip():
            raise ValueError("Quant Strategist 必须先回答：什么情况会让这个 Edge 消失（invalidation_regime）")
        if self.trial_count < 1:
            raise ValueError("trial_count 必须 >= 1")


@dataclass
class TradeRecord:
    """Single closed trade emitted by Backtester."""

    symbol: str
    side: str
    signal_time: str
    entry_time: str
    exit_time: str
    shares: int
    entry_price: float
    exit_price: float
    gross_pnl: float
    total_cost: float
    net_pnl: float
    net_return: float
    exit_reason: str
    cost_bps: float
    is_etf: bool = False


@dataclass
class SplitStats:
    """Statistics for a single backtest split (70% In-Sample or 30% Out-of-Sample)."""

    split_name: str
    start_time: str
    end_time: str
    trade_count: int
    win_rate: float
    mean_net_return: float
    std_net_return: float
    t_stat: float
    total_net_pnl: float
    total_return_pct: float
    max_drawdown_pct: float
    avg_roundtrip_cost_bps: float
    kelly_fraction: float
    passed_bar: bool
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    open_position_count: int = 0


@dataclass
class BacktestReport:
    """Full backtest output adhering to AGENTS.md and 03_backtester.md."""

    header_summary: str
    strategy_id: str
    market: MarketType
    currency: str
    trial_count: int
    passed_in_sample_count: int
    passed_oos_count: int
    in_sample: SplitStats
    out_of_sample: SplitStats | None
    trades_oos: list[TradeRecord] = field(default_factory=list)
    verifier_status: str = "PENDING"
    oos_locked_used: bool = True
    oos_status: str = "EVALUATED"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
