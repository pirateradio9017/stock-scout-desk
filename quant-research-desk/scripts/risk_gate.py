"""Deterministic non-AI risk gate and position sizer for US ($5,000 USD) & CN (¥50,000 CNY) paper desks.

Enforces hard constraints from risk/limits.md without any LLM/AI involvement:
- Native currency per market (USD for US, CNY for CN)
- Blacklist rejection (Crypto, US penny/OTC stocks, A-share ST/penny stocks; CN ETFs exempt from ¥2 price floor)
- Account-level kill switches (stale feed, -2% daily loss, 30% max drawdown & 1.5x backtest DD)
- Correlation cluster cap and max 3 open positions
- Quarter-Kelly / volatility-scaled sizing with A-share 100-share lot & minimum-commission awareness
- Strict paper_only enforcement (never places real orders)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, asdict
from typing import Any

CRYPTO_PATTERNS = (
    r"(^|[-_/])(BTC|ETH|SOL|DOGE|XRP|ADA|AVAX|BNB|LTC|PEPE|SHIB|TON|SUI)($|[-_/])",
    r"(USDT|USDC|BUSD|PERP)$",
    r"^(BINANCE|COINBASE|OKX|BYBIT):",
)

US_MIN_PRICE = 5.0
US_MIN_DOLLAR_VOL_20D = 5_000_000.0
CN_MIN_PRICE = 2.0
CN_MIN_TURNOVER_20D = 30_000_000.0

DEFAULT_MAX_OPEN_POSITIONS = 3
DEFAULT_DAILY_LOSS_HALT = 0.02
DEFAULT_ACCOUNT_MAX_DD_HALT = 0.30
DEFAULT_BACKTEST_DD_MULTIPLIER = 1.5
DEFAULT_BASE_RISK_PCT = 0.005
DEFAULT_MAX_POSITION_NOTIONAL_PCT = 0.35
DEFAULT_MAX_CLUSTER_RISK_PCT = 0.01

DEFAULT_CPPI_MULTIPLIER = 3.0
DEFAULT_CPPI_MIN_MULTIPLIER = 2.5
DEFAULT_CPPI_MAX_MULTIPLIER = 3.0
DEFAULT_CPPI_EXEMPT_DD_PCT = 0.05
DEFAULT_CPPI_CASH_LOCK_CUSHION_PCT = 0.03

DEFAULT_US_TARGET_VOL_ANN = 0.15
DEFAULT_CN_TARGET_VOL_ANN = 0.18
DEFAULT_VOL_MIN_FLOOR = 0.04
DEFAULT_VOL_DEADBAND = 0.05
DEFAULT_KELLY_OOS_HAIRCUT = 0.70
WILSON_Z_95_ONE_SIDED = 1.6448536269514722

FORBIDDEN_STRATEGY_TAGS = frozenset({
    "martingale",
    "scale_up_after_loss",
    "short_vol",
    "short_vix",
    "inverse_vix_etp",
    "naked_short_option",
    "box_spread_american",
    "crypto_arb",
    "crypto_spot_or_perp",
    "merger_arb_concentrated",
    "hft_market_making",
    "renko_daily_backtest",
    "dividend_capture",
    "calendar_superstition",
})


@dataclass
class GateResult:
    approved: bool
    mode: str
    market: str
    currency: str
    symbol: str
    shares: int
    lot_size: int
    entry_price: float
    stop_price: float
    notional: float
    notional_pct: float
    effective_risk_pct: float
    risk_amount: float
    estimated_roundtrip_cost_bps: float
    reasons: list[str]
    warnings: list[str]
    cppi_scale: float = 1.0
    vol_target_scale: float = 1.0
    shrunk_quarter_kelly: float | None = None


def compute_wilson_lower_bound(
    win_rate: float,
    n_trades: int,
    z: float = WILSON_Z_95_ONE_SIDED,
) -> float:
    """#53 One-sided 95% Wilson score lower confidence bound for binomial win rate."""
    if n_trades <= 0 or not math.isfinite(win_rate):
        return 0.0
    p = max(0.0, min(1.0, float(win_rate)))
    n = float(n_trades)
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    rad = float(z) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return max(0.0, min(1.0, (center - rad) / denom))


def compute_shrunk_quarter_kelly(
    win_rate: float,
    avg_win_r: float,
    avg_loss_r: float = 1.0,
    n_trades: int = 100,
    t_stat: float = 3.0,
    oos_haircut: float = DEFAULT_KELLY_OOS_HAIRCUT,
) -> dict[str, float]:
    """#53 Confidence-bound shrunk Quarter-Kelly risk fraction.

    Steps (strictly per QuantLeak #53):
    1. 95% one-sided Wilson lower confidence bound p_lcb on win_rate.
    2. Net R-multiple Kelly: f_r = max(0, p_lcb - (1 - p_lcb) / R_net).
    3. Bayesian estimation-error shrinkage t^2 / (t^2 + 1) * oos_haircut * 0.25.
    """
    if (
        not math.isfinite(win_rate)
        or not math.isfinite(avg_win_r)
        or not math.isfinite(avg_loss_r)
        or not math.isfinite(t_stat)
        or avg_win_r <= 0.0
        or avg_loss_r <= 0.0
        or n_trades <= 0
        or t_stat <= 0.0
    ):
        return {
            "p_lcb": 0.0,
            "r_net": 0.0,
            "raw_kelly_r": 0.0,
            "t_shrink": 0.0,
            "shrunk_quarter_kelly": 0.0,
        }
    p_lcb = compute_wilson_lower_bound(win_rate, n_trades)
    r_net = float(avg_win_r) / float(avg_loss_r)
    raw_kelly_r = max(0.0, p_lcb - (1.0 - p_lcb) / r_net)
    t_shrink = (float(t_stat) ** 2) / (float(t_stat) ** 2 + 1.0)
    haircut = max(0.0, min(1.0, float(oos_haircut)))
    quarter_k = max(0.0, 0.25 * haircut * t_shrink * raw_kelly_r)
    return {
        "p_lcb": round(p_lcb, 6),
        "r_net": round(r_net, 4),
        "raw_kelly_r": round(raw_kelly_r, 6),
        "t_shrink": round(t_shrink, 6),
        "shrunk_quarter_kelly": round(quarter_k, 6),
    }


def _parse_finite_float(val: Any, default: float | None = None) -> tuple[float | None, bool]:
    """Parse float strictly rejecting bool, NaN, and Inf. Returns (value, is_valid)."""
    if val is None:
        return default, (default is not None)
    if isinstance(val, bool):
        return None, False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(f):
        return None, False
    return f, True


def compute_tipp_cppi_scale(
    current_drawdown_pct: float,
    max_drawdown_halt_pct: float = DEFAULT_ACCOUNT_MAX_DD_HALT,
    *,
    multiplier: float = DEFAULT_CPPI_MULTIPLIER,
    exempt_dd_pct: float = DEFAULT_CPPI_EXEMPT_DD_PCT,
    cash_lock_cushion_pct: float = DEFAULT_CPPI_CASH_LOCK_CUSHION_PCT,
) -> dict[str, Any]:
    """#52 TIPP-CPPI smooth drawdown throttle protecting the 30% hard kill-switch floor.

    Floor F_t = (1 - d_max) * H_t, normalized cushion c_t = max(0, 1 - (1 - d_max)/(1 - DD_t)).
    Exposure throttle phi_t = min(1.0, m * c_t) with conservative m in [2.5, 3.0] and
    exempt band DD <= 5% to prevent normal-noise whipsaw. Rejects NaN/Inf safely into cash_lock.
    """
    dd_v, dd_ok = _parse_finite_float(current_drawdown_pct)
    dmax_v, dmax_ok = _parse_finite_float(max_drawdown_halt_pct)
    mult_v, mult_ok = _parse_finite_float(multiplier)
    ex_v, ex_ok = _parse_finite_float(exempt_dd_pct, DEFAULT_CPPI_EXEMPT_DD_PCT)
    cl_v, cl_ok = _parse_finite_float(cash_lock_cushion_pct, DEFAULT_CPPI_CASH_LOCK_CUSHION_PCT)
    if not (dd_ok and dmax_ok and mult_ok and ex_ok and cl_ok):
        return {
            "scale": 0.0,
            "cushion_ratio": 0.0,
            "multiplier": DEFAULT_CPPI_MIN_MULTIPLIER,
            "floor_pct": round(1.0 - DEFAULT_ACCOUNT_MAX_DD_HALT, 4),
            "cash_lock": True,
            "manual_review_required": True,
        }
    assert dd_v is not None and dmax_v is not None and mult_v is not None and ex_v is not None and cl_v is not None
    dd = max(0.0, dd_v)
    d_max = max(0.01, min(0.95, dmax_v))
    m = max(DEFAULT_CPPI_MIN_MULTIPLIER, min(DEFAULT_CPPI_MAX_MULTIPLIER, mult_v))

    if dd >= d_max or dd >= 0.9999:
        return {
            "scale": 0.0,
            "cushion_ratio": 0.0,
            "multiplier": m,
            "floor_pct": round(1.0 - d_max, 4),
            "cash_lock": True,
            "manual_review_required": True,
        }

    cushion_ratio = max(0.0, 1.0 - (1.0 - d_max) / (1.0 - dd))
    if dd <= max(0.0, ex_v):
        scale = 1.0
    else:
        scale = min(1.0, m * cushion_ratio)

    cash_lock = cushion_ratio < max(0.0, cl_v)
    return {
        "scale": round(scale, 4),
        "cushion_ratio": round(cushion_ratio, 4),
        "multiplier": m,
        "floor_pct": round(1.0 - d_max, 4),
        "cash_lock": cash_lock,
        "manual_review_required": cash_lock,
    }


def compute_vol_target_scale(
    realized_vol_ann: float,
    target_vol_ann: float = DEFAULT_US_TARGET_VOL_ANN,
    *,
    max_leverage: float = 1.0,
    min_vol_floor: float = DEFAULT_VOL_MIN_FLOOR,
    prev_scale: float | None = None,
    deadband: float = DEFAULT_VOL_DEADBAND,
) -> dict[str, Any]:
    """#51 Strictly no-leverage (L_max <= 1.0) portfolio volatility targeting scaler with deadband."""
    eff_max_lev = min(1.0, max(0.0, float(max_leverage)))
    if not math.isfinite(realized_vol_ann) or realized_vol_ann <= 0.0:
        return {
            "scale": eff_max_lev,
            "raw_scale": eff_max_lev,
            "deadband_held": False,
            "max_leverage": eff_max_lev,
        }
    denom = max(float(realized_vol_ann), max(1e-4, float(min_vol_floor)))
    raw_scale = min(eff_max_lev, max(0.0, float(target_vol_ann)) / denom)
    final_scale = raw_scale
    deadband_held = False
    if prev_scale is not None and math.isfinite(prev_scale):
        clamped_prev = min(eff_max_lev, max(0.0, float(prev_scale)))
        if abs(raw_scale - clamped_prev) < max(0.0, float(deadband)):
            final_scale = clamped_prev
            deadband_held = True
    return {
        "scale": round(final_scale, 4),
        "raw_scale": round(raw_scale, 4),
        "deadband_held": deadband_held,
        "max_leverage": eff_max_lev,
    }


def check_forbidden_strategy_and_martingale(payload: dict[str, Any]) -> list[str]:
    """Enforce Section 3.4 permanent strategy redlines and Anti-Martingale rule."""
    reasons: list[str] = []
    order = payload.get("order", {}) or {}
    account = payload.get("account", {}) or {}
    strategy = payload.get("strategy", {}) or {}

    raw_tags: list[str] = []
    for k in ("tags", "strategy_tags"):
        vals = strategy.get(k) or []
        if isinstance(vals, (list, tuple, set)):
            raw_tags.extend(str(v).strip().lower() for v in vals)
    if strategy.get("strategy_type"):
        raw_tags.append(str(strategy["strategy_type"]).strip().lower())
    if order.get("strategy_type"):
        raw_tags.append(str(order["strategy_type"]).strip().lower())

    hit_tags = sorted(t for t in set(raw_tags) if t in FORBIDDEN_STRATEGY_TAGS)
    if hit_tags:
        reasons.append(
            f"BLACKLIST_STRATEGY_REDLINE: 触犯 3.4 永久禁用红线策略标签 ({', '.join(hit_tags)})"
        )

    req_lev, req_ok = _parse_finite_float(account.get("requested_leverage", order.get("leverage", 1.0)), 1.0)
    if not req_ok or req_lev is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: requested_leverage 含非有限数值(NaN/Inf)")
    elif req_lev > 1.0:
        reasons.append(f"LEVERAGE_FORBIDDEN: 严格禁止杠杆 (requested={req_lev:.2f}x > 1.00x)")

    mart_mult, mart_ok = _parse_finite_float(order.get("martingale_multiplier", 1.0), 1.0)
    scale_up_after_loss = bool(order.get("scale_up_after_loss", False))
    consec_losses = int(account.get("consecutive_losses", 0) or 0)
    prev_risk_pct, prev_ok = _parse_finite_float(account.get("previous_trade_risk_pct", 0.0), 0.0)
    base_risk_pct, base_ok = _parse_finite_float(account.get("risk_per_trade_pct", DEFAULT_BASE_RISK_PCT), DEFAULT_BASE_RISK_PCT)

    if not (mart_ok and prev_ok and base_ok) or mart_mult is None or prev_risk_pct is None or base_risk_pct is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: 仓位/马丁参数含非有限数值(NaN/Inf)")
    elif mart_mult > 1.0 or scale_up_after_loss:
        reasons.append(
            f"ANTI_MARTINGALE_VIOLATION: 严禁亏损后加倍摊平/马丁格尔加注 (mult={mart_mult:.2f})"
        )
    elif consec_losses >= 1 and prev_risk_pct > 0.0 and base_risk_pct > prev_risk_pct * 1.0001:
        reasons.append(
            f"ANTI_MARTINGALE_VIOLATION: 连续亏损 {consec_losses} 笔后禁止提高单笔风险 "
            f"({prev_risk_pct:.3%} -> {base_risk_pct:.3%})"
        )
    return reasons


def is_crypto_symbol(symbol: str, asset_class: str = "") -> bool:
    """Return True if symbol or asset_class appears to be cryptocurrency."""
    if asset_class.strip().lower() in {"crypto", "cryptocurrency", "perp", "defi"}:
        return True
    upper = symbol.strip().upper()
    return any(re.search(pat, upper) for pat in CRYPTO_PATTERNS)


def is_cn_etf(symbol: str, asset_class: str = "") -> bool:
    """Return True if CN instrument is an ETF (exempt from ¥2 stock penny floor & stamp duty)."""
    return asset_class.strip().lower() == "etf" or symbol.strip().upper().startswith(
        ("51", "15", "56", "58")
    )


def check_blacklist(order: dict[str, Any]) -> list[str]:
    """Check zero-tolerance asset blacklist (Crypto & Penny/ST stocks)."""
    reasons: list[str] = []
    market = str(order.get("market", "")).upper()
    symbol = str(order.get("symbol", "")).strip()
    name = str(order.get("name", "")).upper()
    asset_class = str(order.get("asset_class", ""))
    price_v, price_ok = _parse_finite_float(order.get("entry_price", 0.0), 0.0)
    adv_v, adv_ok = _parse_finite_float(order.get("avg_dollar_volume_20d", 0.0), 0.0)
    is_otc = bool(order.get("is_otc", False))
    if not price_ok or price_v is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: entry_price 含非有限数值(NaN/Inf)")
    if not adv_ok or adv_v is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: avg_dollar_volume_20d 含非有限数值(NaN/Inf)")
    price = price_v if (price_ok and price_v is not None) else 0.0
    avg_dollar_vol = adv_v if (adv_ok and adv_v is not None) else 0.0

    if is_crypto_symbol(symbol, asset_class):
        reasons.append(f"BLACKLIST_CRYPTO: 禁止交易加密货币/衍生品 ({symbol})")

    if market == "US":
        if is_otc:
            reasons.append(f"BLACKLIST_OTC: 禁止美股 OTC 标的 ({symbol})")
        if price < US_MIN_PRICE:
            reasons.append(f"BLACKLIST_US_PENNY: 股价 ${price:.2f} < ${US_MIN_PRICE:.2f} 仙股红线")
        if avg_dollar_vol < US_MIN_DOLLAR_VOL_20D:
            reasons.append(
                f"BLACKLIST_US_ILLIQUID: 20日均成交额 ${avg_dollar_vol:,.0f} < ${US_MIN_DOLLAR_VOL_20D:,.0f}"
            )
    elif market == "CN":
        etf = is_cn_etf(symbol, asset_class)
        if "ST" in name or "退" in name:
            reasons.append(f"BLACKLIST_CN_ST: 禁止 ST/退市风险股 ({symbol} {name})")
        if not etf and price < CN_MIN_PRICE:
            reasons.append(f"BLACKLIST_CN_PENNY: 股价 ¥{price:.2f} < ¥{CN_MIN_PRICE:.2f} 低价仙股红线")
        if avg_dollar_vol < CN_MIN_TURNOVER_20D:
            reasons.append(
                f"BLACKLIST_CN_ILLIQUID: 20日均成交额 ¥{avg_dollar_vol:,.0f} < ¥{CN_MIN_TURNOVER_20D:,.0f}"
            )
    else:
        reasons.append(f"INVALID_MARKET: 不支持的市场 '{market}'，仅允许 'US' 或 'CN'")

    return reasons


def estimate_roundtrip_cost_bps(market: str, notional: float, is_etf: bool = False) -> float:
    """Estimate realistic roundtrip cost in bps in the market's native currency."""
    if notional <= 0:
        return 0.0
    if market == "US":
        # Minimum 10 bps per side = 20 bps roundtrip baseline
        return 20.0
    if market == "CN":
        # Commission ~2.5 bps per side with ¥5 minimum each side + 5 bps stamp duty (stocks only) + ~10 bps slippage
        buy_comm = max(5.0, notional * 0.00025)
        sell_comm = max(5.0, notional * 0.00025)
        stamp_duty = 0.0 if is_etf else notional * 0.0005
        slippage = notional * 0.0010
        total_cost = buy_comm + sell_comm + stamp_duty + slippage
        return (total_cost / notional) * 10_000.0
    return 0.0


def _resolve_equity(account: dict[str, Any], market: str) -> float:
    """Resolve native account equity (USD for US, CNY for CN)."""
    if "equity" in account:
        return float(account["equity"])
    if market == "US" and "equity_usd" in account:
        return float(account["equity_usd"])
    if market == "CN" and "equity_cny" in account:
        return float(account["equity_cny"])
    return 0.0


def evaluate_order(payload: dict[str, Any]) -> GateResult:
    """Evaluate a proposed paper signal against all non-AI hard risk rules."""
    reasons: list[str] = []
    warnings: list[str] = []

    order = payload.get("order", {})
    account = payload.get("account", {})
    strategy = payload.get("strategy", {})

    market = str(order.get("market", "")).upper()
    currency = "USD" if market == "US" else ("CNY" if market == "CN" else "UNKNOWN")
    symbol = str(order.get("symbol", "")).strip().upper()
    entry_v, entry_ok = _parse_finite_float(order.get("entry_price", 0.0), 0.0)
    stop_v, stop_ok = _parse_finite_float(order.get("stop_price", 0.0), 0.0)
    entry = entry_v if (entry_ok and entry_v is not None) else 0.0
    stop = stop_v if (stop_ok and stop_v is not None) else 0.0
    side = str(order.get("side", "BUY")).upper()

    if side != "BUY":
        reasons.append(f"UNSUPPORTED_SIDE: 当前纯研究模拟台默认仅评估多头开仓 (收到 {side})")
    if not (entry_ok and stop_ok) or entry <= 0 or stop <= 0 or entry <= stop:
        reasons.append(f"INVALID_PRICES: 多头开仓必须满足有限值 entry ({entry}) > stop ({stop}) > 0")

    # 1. Blacklist, Section 3.4 permanent strategy redlines & anti-martingale checks
    reasons.extend(check_blacklist(order))
    reasons.extend(check_forbidden_strategy_and_martingale(payload))

    # 2. Account kill-switches (strictly finite checks — NaN/Inf NEVER bypasses any kill-switch)
    equity_raw = _resolve_equity(account, market)
    equity_v, eq_ok = _parse_finite_float(equity_raw)
    equity = equity_v if (eq_ok and equity_v is not None) else 0.0
    if not eq_ok or equity <= 0:
        reasons.append(f"INVALID_EQUITY: 账户净值必须为有限正数 (当前 {equity_raw})")

    if bool(account.get("feed_stale", False)):
        reasons.append("KILL_SWITCH_STALE_FEED: 行情数据断流或超时，禁止开仓")

    daily_pnl_v, dp_ok = _parse_finite_float(account.get("daily_pnl_pct", 0.0), 0.0)
    daily_halt_v, dh_ok = _parse_finite_float(account.get("daily_loss_halt_pct", DEFAULT_DAILY_LOSS_HALT), DEFAULT_DAILY_LOSS_HALT)
    if not (dp_ok and dh_ok) or daily_pnl_v is None or daily_halt_v is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: daily_pnl_pct / daily_loss_halt_pct 含非有限数值")
    elif daily_pnl_v <= -abs(daily_halt_v):
        reasons.append(
            f"KILL_SWITCH_DAILY_LOSS: 当日亏损 {daily_pnl_v:.2%} 触及 -{abs(daily_halt_v):.2%} 熔断线"
        )

    cur_dd_v, dd_ok = _parse_finite_float(account.get("current_drawdown_pct", 0.0), 0.0)
    max_dd_v, mdd_ok = _parse_finite_float(account.get("max_drawdown_halt_pct", DEFAULT_ACCOUNT_MAX_DD_HALT), DEFAULT_ACCOUNT_MAX_DD_HALT)
    bt_dd_v, bdd_ok = _parse_finite_float(strategy.get("backtest_max_drawdown_pct", 0.0), 0.0)
    if not (dd_ok and mdd_ok and bdd_ok) or cur_dd_v is None or max_dd_v is None or bt_dd_v is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: 回撤参数含非有限数值(NaN/Inf)")
        current_dd = 1.0
        effective_dd_halt = DEFAULT_ACCOUNT_MAX_DD_HALT
    else:
        current_dd = cur_dd_v
        effective_dd_halt = (
            min(max_dd_v, bt_dd_v * DEFAULT_BACKTEST_DD_MULTIPLIER)
            if bt_dd_v > 0
            else max_dd_v
        )
        if current_dd >= effective_dd_halt:
            reasons.append(
                f"KILL_SWITCH_DRAWDOWN: 当前回撤 {current_dd:.2%} >= 熔断线 {effective_dd_halt:.2%}"
            )

    open_positions = int(account.get("open_positions_count", 0))
    max_positions = int(account.get("max_open_positions", DEFAULT_MAX_OPEN_POSITIONS))
    if open_positions >= max_positions:
        reasons.append(f"MAX_POSITIONS_REACHED: 当前持仓 {open_positions} >= 上限 {max_positions}")

    # 3. Strategy verification gate (strictly finite checks)
    require_verified = bool(strategy.get("require_verified_edge", True))
    exp_v, exp_ok = _parse_finite_float(strategy.get("expectancy_after_costs", 0.0), 0.0)
    t_v, t_ok = _parse_finite_float(strategy.get("t_stat", 0.0), 0.0)
    bt_trades = int(strategy.get("backtest_trades", 0) or 0)
    kf_v, kf_ok = _parse_finite_float(strategy.get("kelly_fraction", 0.0), 0.0)
    verifier_status = str(strategy.get("verifier_status", "")).upper()

    expectancy = exp_v if (exp_ok and exp_v is not None) else 0.0
    t_stat = t_v if (t_ok and t_v is not None) else 0.0
    kelly_fraction = kf_v if (kf_ok and kf_v is not None) else 0.0

    if not exp_ok or expectancy <= 0:
        reasons.append(f"NON_POSITIVE_EXPECTANCY: 扣费后期望值 {strategy.get('expectancy_after_costs')} 非正或非有限，强制仓位为 0")
    if not kf_ok:
        reasons.append("INVALID_NUMERIC_NAN_INF: kelly_fraction 含非有限数值")
    if require_verified:
        if verifier_status != "ACCEPTED":
            reasons.append(f"VERIFIER_NOT_ACCEPTED: 策略未通过独立 Verifier 验收 ({verifier_status or 'MISSING'})")
        if not t_ok or t_stat <= 3.0:
            reasons.append(f"T_STAT_TOO_LOW: t-stat={strategy.get('t_stat')} 未超过 3.0 硬门槛或非有限")
        if bt_trades < 100:
            reasons.append(f"INSUFFICIENT_TRADES: 样本笔数 {bt_trades} < 100 笔门槛")

    # 4. Position sizing (#53 Shrunk Quarter-Kelly + #52 TIPP-CPPI + #51 No-Leverage Vol Targeting)
    br_v, br_ok = _parse_finite_float(account.get("risk_per_trade_pct", DEFAULT_BASE_RISK_PCT), DEFAULT_BASE_RISK_PCT)
    mnp_v, mnp_ok = _parse_finite_float(account.get("max_single_position_pct", DEFAULT_MAX_POSITION_NOTIONAL_PCT), DEFAULT_MAX_POSITION_NOTIONAL_PCT)
    atr_v, atr_ok = _parse_finite_float(order.get("atr_ratio", 1.0), 1.0)
    if not (br_ok and mnp_ok and atr_ok) or br_v is None or mnp_v is None or atr_v is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: risk_per_trade_pct / max_single_position_pct / atr_ratio 含非有限数值")
    base_risk_pct = br_v if (br_ok and br_v is not None and br_v > 0) else 0.0
    if not mnp_ok or mnp_v is None or mnp_v <= 0:
        reasons.append("INVALID_MAX_POSITION_PCT: max_single_position_pct 必须在 (0, 1.0] 范围内")
        max_notional_pct = 0.0
    elif mnp_v > 1.0:
        reasons.append(f"LEVERAGE_FORBIDDEN: max_single_position_pct={mnp_v:.2f} > 1.00 违反无杠杆红线")
        max_notional_pct = 1.0
    else:
        max_notional_pct = mnp_v
    atr_ratio = atr_v if (atr_ok and atr_v is not None and atr_v > 0) else 1.0
    effective_risk_pct = base_risk_pct
    if atr_ratio > 1.5:
        effective_risk_pct = base_risk_pct / atr_ratio
        warnings.append(f"VOLATILITY_SCALE_DOWN: ATR 倍数 {atr_ratio:.2f} > 1.5，单笔风险降为 {effective_risk_pct:.3%}")

    # #53 Confidence-bound shrunk Quarter-Kelly ceiling
    shrunk_qk_val: float | None = None
    if strategy.get("win_rate") is not None and strategy.get("avg_win_r") is not None:
        sk = compute_shrunk_quarter_kelly(
            win_rate=float(strategy["win_rate"]),
            avg_win_r=float(strategy["avg_win_r"]),
            avg_loss_r=float(strategy.get("avg_loss_r", 1.0)),
            n_trades=int(strategy.get("backtest_trades", 0) or 0),
            t_stat=float(t_stat),
            oos_haircut=float(strategy.get("oos_haircut", DEFAULT_KELLY_OOS_HAIRCUT)),
        )
        shrunk_qk_val = sk["shrunk_quarter_kelly"]
        if shrunk_qk_val <= 0.0:
            reasons.append(
                f"SHRUNK_KELLY_NON_POSITIVE: Wilson 95%下界胜率({sk['p_lcb']:.2%})与净盈亏比({sk['r_net']:.2f})收缩后凯利上限为 0"
            )
        elif effective_risk_pct > shrunk_qk_val:
            effective_risk_pct = shrunk_qk_val
            warnings.append(
                f"SHRUNK_QUARTER_KELLY_CAP: 风险上限被置信界收缩 1/4 Kelly 限制在 {effective_risk_pct:.3%}"
            )
    elif kelly_fraction > 0:
        t_shrink = (t_stat * t_stat) / (t_stat * t_stat + 1.0) if t_stat > 0 else 1.0
        quarter_kelly = 0.25 * t_shrink * kelly_fraction
        shrunk_qk_val = round(quarter_kelly, 6)
        if effective_risk_pct > quarter_kelly:
            effective_risk_pct = quarter_kelly
            warnings.append(f"QUARTER_KELLY_CAP: 风险上限被 1/4 Kelly 限制在 {effective_risk_pct:.3%}")

    # Optional continuous nominal Quarter-Kelly cap (prevents narrow-stop implicit full-margin trap)
    exp_ann_ret = strategy.get("expected_ann_return")
    ann_vol_strat = strategy.get("ann_volatility")
    if exp_ann_ret is not None and ann_vol_strat is not None:
        mu_v = float(exp_ann_ret)
        sig_v = float(ann_vol_strat)
        if sig_v > 1e-6 and mu_v > 0:
            t_sh = (t_stat * t_stat) / (t_stat * t_stat + 1.0) if t_stat > 0 else 1.0
            nom_qk = min(1.0, 0.25 * t_sh * mu_v / (sig_v * sig_v))
            if nom_qk < max_notional_pct:
                max_notional_pct = nom_qk
                warnings.append(
                    f"NOMINAL_QUARTER_KELLY_CAP: 连续名义 1/4 Kelly 将单票上限收紧至 {max_notional_pct:.1%}"
                )

    # #52 TIPP-CPPI smooth drawdown throttle protecting the 30% hard kill-switch floor
    cppi_mult = float(account.get("cppi_multiplier", DEFAULT_CPPI_MULTIPLIER))
    cppi_exempt = float(account.get("cppi_exempt_dd_pct", DEFAULT_CPPI_EXEMPT_DD_PCT))
    cppi_info = compute_tipp_cppi_scale(
        current_drawdown_pct=current_dd,
        max_drawdown_halt_pct=effective_dd_halt,
        multiplier=cppi_mult,
        exempt_dd_pct=cppi_exempt,
    )
    cppi_scale = float(cppi_info["scale"])
    if cppi_info["cash_lock"] and current_dd < effective_dd_halt:
        if bool(account.get("manual_cppi_unlock", False)):
            warnings.append(
                f"CPPI_CASH_LOCK_MANUAL_OVERRIDE: 安全垫仅 {cppi_info['cushion_ratio']:.1%}，已按人工复核覆盖放行"
            )
        else:
            reasons.append(
                f"KILL_SWITCH_CPPI_CASH_LOCK: 安全垫 {cppi_info['cushion_ratio']:.1%} 低于 3.0% 锁仓线，须人工复核后解锁"
            )
    if cppi_scale < 1.0 and current_dd < effective_dd_halt:
        effective_risk_pct *= cppi_scale
        max_notional_pct *= cppi_scale
        warnings.append(
            f"TIPP_CPPI_THROTTLE: 回撤 {current_dd:.1%} (底线 {effective_dd_halt:.1%})，CPPI(m={cppi_info['multiplier']:.1f}) 软降仓至 {cppi_scale:.1%}"
        )

    # #51 No-leverage portfolio volatility targeting (L_max <= 1.0)
    vol_target_scale = 1.0
    port_vol_raw = account.get("portfolio_realized_vol_ann")
    if port_vol_raw is not None and float(port_vol_raw) > 0:
        default_tv = DEFAULT_US_TARGET_VOL_ANN if market == "US" else DEFAULT_CN_TARGET_VOL_ANN
        target_vol = float(account.get("target_portfolio_vol_ann", default_tv))
        prev_vs = account.get("prev_vol_target_scale")
        vt_info = compute_vol_target_scale(
            realized_vol_ann=float(port_vol_raw),
            target_vol_ann=target_vol,
            max_leverage=1.0,
            prev_scale=float(prev_vs) if prev_vs is not None else None,
        )
        vol_target_scale = float(vt_info["scale"])
        if vol_target_scale < 1.0:
            effective_risk_pct *= vol_target_scale
            max_notional_pct *= vol_target_scale
            warnings.append(
                f"PORTFOLIO_VOL_TARGET_SCALE: 组合波动 {float(port_vol_raw):.1%} > 目标 {target_vol:.1%}，无杠杆缩仓至 {vol_target_scale:.1%}"
            )

    # Correlation cluster check (two correlated positions share one bet budget)
    cr_v, cr_ok = _parse_finite_float(account.get("cluster_existing_risk_pct", 0.0), 0.0)
    mcr_v, mcr_ok = _parse_finite_float(
        account.get("max_cluster_risk_pct", max(DEFAULT_MAX_CLUSTER_RISK_PCT, base_risk_pct)),
        max(DEFAULT_MAX_CLUSTER_RISK_PCT, base_risk_pct),
    )
    if not (cr_ok and mcr_ok) or cr_v is None or mcr_v is None:
        reasons.append("INVALID_NUMERIC_NAN_INF: cluster_existing_risk_pct / max_cluster_risk_pct 含非有限数值")
    elif cr_v > 0 and cr_v + effective_risk_pct > mcr_v:
        reasons.append(
            f"CORRELATION_CLUSTER_CAP: 同相关性板块已有风险 {cr_v:.2%} + 本笔 {effective_risk_pct:.2%} > 上限 {mcr_v:.2%}"
        )

    cn_etf = market == "CN" and is_cn_etf(symbol, str(order.get("asset_class", "")))
    is_cn_star = market == "CN" and (not cn_etf) and symbol.startswith(("688", "689"))
    lot_size = 200 if is_cn_star else (100 if market == "CN" else 1)
    qty_step = 1 if is_cn_star else lot_size
    shares = 0
    notional = 0.0
    notional_pct = 0.0
    actual_risk_amount = 0.0

    if not reasons and equity > 0 and entry > stop:
        stop_dist = round(entry - stop, 8)
        risk_budget = equity * effective_risk_pct
        max_notional = equity * max_notional_pct

        raw_shares_by_risk = risk_budget / stop_dist
        raw_shares_by_cap = max_notional / entry
        raw_shares = round(min(raw_shares_by_risk, raw_shares_by_cap), 9)

        if market == "CN":
            if raw_shares < lot_size:
                shares = 0
            else:
                shares = lot_size + int(math.floor((raw_shares - lot_size) / float(qty_step)) * qty_step)
            if shares < lot_size:
                min_lot_notional = lot_size * entry
                min_lot_risk = lot_size * stop_dist
                lot_lbl = f"科创板最小申报({lot_size}股)" if is_cn_star else f"1手({lot_size}股)"
                reasons.append(
                    f"CN_LOT_CONSTRAINT: {lot_lbl}需 ¥{min_lot_notional:,.0f} ({min_lot_notional/equity:.1%}仓位), "
                    f"止损风险 ¥{min_lot_risk:,.1f} ({min_lot_risk/equity:.2%}) 超出当前单笔/仓位预算"
                )
        else:
            shares = int(math.floor(raw_shares))
            if shares < 1:
                reasons.append("US_ZERO_SHARES: 按当前止损距离与风险预算计算不足 1 股")

        if shares > 0:
            notional = shares * entry
            notional_pct = notional / equity
            actual_risk_amount = shares * stop_dist
            effective_risk_pct = actual_risk_amount / equity

    est_cost_bps = estimate_roundtrip_cost_bps(market, notional, is_etf=cn_etf)
    if market == "CN" and est_cost_bps > 35.0 and shares > 0:
        warnings.append(
            f"CN_MIN_COMMISSION_DRAG: 小单笔成交额导致往返摩擦成本约 {est_cost_bps:.1f} bps（含最低 ¥5 佣金）"
        )

    approved = len(reasons) == 0 and shares > 0
    return GateResult(
        approved=approved,
        mode="PAPER_ONLY_NO_LIVE_EXECUTION",
        market=market,
        currency=currency,
        symbol=symbol,
        shares=shares,
        lot_size=lot_size,
        entry_price=entry,
        stop_price=stop,
        notional=round(notional, 2),
        notional_pct=round(notional_pct, 4),
        effective_risk_pct=round(effective_risk_pct, 4),
        risk_amount=round(actual_risk_amount, 2),
        estimated_roundtrip_cost_bps=round(est_cost_bps, 2),
        reasons=reasons,
        warnings=warnings,
        cppi_scale=round(cppi_scale, 4),
        vol_target_scale=round(vol_target_scale, 4),
        shrunk_quarter_kelly=shrunk_qk_val,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Non-AI hard risk gate for US ($5k) & CN (¥50k) paper desks.")
    parser.add_argument("input_json", nargs="?", help="Path to order+account+strategy JSON file (or stdin if omitted)")
    args = parser.parse_args()

    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        payload = json.load(sys.stdin)

    result = evaluate_order(payload)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return 0 if result.approved else 2


if __name__ == "__main__":
    raise SystemExit(main())
