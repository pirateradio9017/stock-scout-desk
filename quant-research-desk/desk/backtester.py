"""Agent 3: Backtester — strict full-cost, anti-lookahead, 70/30 OOS-locked backtest engine.

Enforces:
- Bar N decision -> Bar N+1 open execution
- Causal lookahead self-audit (perturbing future bars cannot change past signals)
- US >= 10 bps/side baseline; CN >= ¥5 min commission + 2.5 bps + 5 bps stamp duty (non-ETF) + slippage + T+1 + 100-share lot + limit-up/down lock
- 70% In-Sample / 30% Out-of-Sample single-shot lock (Fail = dead, not tweaked)
- Mandatory t-stat > 3.0 and trades >= 100 bar + [TEST SUMMARY] header
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from desk.indicators import compute_atr
from desk.models import (
    ACCOUNT_DEFAULTS,
    BacktestReport,
    MarketType,
    SplitStats,
    StrategySpec,
    TradeRecord,
    get_order_lot_rules,
    round_order_shares,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OOS_LEDGER = ROOT_DIR / "reports" / "oos_lock_ledger.json"
DEFAULT_IS_LEDGER = ROOT_DIR / "reports" / "is_trial_ledger.jsonl"

SignalFn = Callable[[pd.DataFrame, dict[str, Any]], pd.DataFrame]


def _params_hash(params: dict[str, Any]) -> str:
    encoded = json.dumps(params, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


CAUSAL_DECISION_FLOAT_COLS: tuple[str, ...] = (
    "stop_price",
    "trailing_stop_price",
    "priority",
    "cs_rs_pct",
    "target_weight",
)


def verify_causal_signals(
    df: pd.DataFrame,
    signal_fn: SignalFn,
    params: dict[str, Any],
    probe_ratio: float = 0.6,
    extra_check_cols: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Detect lookahead bias across multiple prefixes (exhaustive for short series, multi-point + trigger probes for long series)."""
    n = len(df)
    if n < 12:
        return
    base_out = signal_fn(df.copy(), params)
    if "signal" not in base_out.columns:
        raise ValueError("信号函数输出必须包含 'signal' 列 (1=买入信号, -1=卖出信号, 0=观望)")

    min_pref = min(10, n - 1)
    if n <= 60:
        cutoffs = list(range(min_pref, n))
    else:
        cset: set[int] = {
            max(min_pref, int(n * 0.25)),
            max(min_pref, int(n * 0.50)),
            max(min_pref, int(n * probe_ratio)),
            max(min_pref, int(n * 0.85)),
            n - 5,
            n - 2,
            n - 1,
        }
        sig_s = base_out["signal"].fillna(0).astype(int).to_numpy()
        trig_idxs = [i for i in range(min_pref, n - 1) if sig_s[i] != 0]
        if trig_idxs:
            step = max(1, len(trig_idxs) // 10)
            for ti in trig_idxs[::step][:10]:
                cset.add(min(n - 1, ti + 1))
            cset.add(min(n - 1, trig_idxs[-1] + 1))
        cutoffs = sorted(c for c in cset if min_pref <= c < n)

    cols_to_check = list(CAUSAL_DECISION_FLOAT_COLS)
    if extra_check_cols:
        for c in extra_check_cols:
            if c not in cols_to_check and c != "signal":
                cols_to_check.append(c)

    for cutoff in cutoffs:
        prefix_out = signal_fn(df.iloc[:cutoff].copy(), params)
        if "signal" not in prefix_out.columns:
            raise ValueError("LOOKAHEAD_BIAS_DETECTED: 截断未来数据后缺少 'signal' 列")

        left = base_out["signal"].iloc[:cutoff].fillna(0).astype(int).reset_index(drop=True)
        right = prefix_out["signal"].iloc[:cutoff].fillna(0).astype(int).reset_index(drop=True)
        if not left.equals(right):
            diff_idx = int((left != right).idxmax())
            raise ValueError(
                f"LOOKAHEAD_BIAS_DETECTED: 列 'signal' 在截断长度 {cutoff} 的索引 {diff_idx} 处发生变化 "
                f"(全样本={int(left.iloc[diff_idx])}, 截断后={int(right.iloc[diff_idx])})，疑似使用未来函数或全样本归一化"
            )

        for col in cols_to_check:
            in_base = col in base_out.columns
            in_pref = col in prefix_out.columns
            if not in_base and not in_pref:
                continue
            if in_base != in_pref:
                raise ValueError(
                    f"LOOKAHEAD_BIAS_DETECTED: 决策列 '{col}' 在全样本与截断样本({cutoff})中存在性不一致 (base={in_base}, prefix={in_pref})"
                )
            l_arr = pd.to_numeric(base_out[col].iloc[:cutoff], errors="coerce").to_numpy(dtype=float)
            r_arr = pd.to_numeric(prefix_out[col].iloc[:cutoff], errors="coerce").to_numpy(dtype=float)
            both_nan = np.isnan(l_arr) & np.isnan(r_arr)
            close_eq = np.isclose(l_arr, r_arr, rtol=1e-9, atol=1e-9, equal_nan=False)
            match = both_nan | close_eq
            if not bool(np.all(match)):
                diff_idx = int(np.argmax(~match))
                raise ValueError(
                    f"LOOKAHEAD_BIAS_DETECTED: 决策列 '{col}' 在截断长度 {cutoff} 的索引 {diff_idx} 处发生变化 "
                    f"(全样本={l_arr[diff_idx]}, 截断后={r_arr[diff_idx]})，疑似止损/移动止损/排序列包含未来信息"
                )


def _calc_side_cost(
    market: MarketType,
    notional: float,
    is_sell: bool,
    is_etf: bool,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
) -> float:
    """Compute realistic one-way transaction cost in native currency."""
    if notional <= 0:
        return 0.0
    if market == "US":
        effective_bps = max(10.0, us_side_bps)
        return notional * (effective_bps / 10_000.0)
    # CN A-share: 2.5 bps commission (min ¥5/side) + 5 bps stamp duty on sell (stocks only) + transfer fee + slippage
    commission = max(5.0, notional * 0.00025)
    stamp_duty = 0.0 if (not is_sell or is_etf) else notional * 0.0005
    transfer_fee = notional * 0.00001
    slippage = notional * (max(5.0, cn_slippage_bps) / 10_000.0)
    return commission + stamp_duty + transfer_fee + slippage


def _is_limit_locked(
    row: pd.Series,
    prev_close: float | None,
    direction: str,
    *,
    symbol: str = "",
    asset_class: str = "equity",
    market: str = "CN",
    use_open_only: bool = True,
) -> bool:
    """Strictly causal limit-lock check with board-aware daily price limits.

    When `use_open_only=True` (default for Bar N open entries/exits), NEVER inspects intraday
    `high`, `low`, or `close` so future price realizations within Bar N cannot retroactively
    alter morning open fillability. Only `prev_close`, `open`, explicit causal auction flags,
    and effective board price limits (Main 10%, STAR/ChiNext 20%, BSE 30%, ST 5%) are used.
    """
    dir_u = str(direction or "").upper()
    if dir_u == "UP" and (bool(row.get("limit_up_locked", False)) or (use_open_only and bool(row.get("open_limit_up_locked", False)))):
        return True
    if dir_u == "DOWN" and (bool(row.get("limit_down_locked", False)) or (use_open_only and bool(row.get("open_limit_down_locked", False)))):
        return True
    if str(market or "CN").upper() != "CN":
        return False
    if use_open_only and row.get("open_auction_fillable") is True:
        return False
    if prev_close is None or not math.isfinite(float(prev_close)) or float(prev_close) <= 0.0:
        return False

    explicit_lim = row.get("limit_up_pct" if dir_u == "UP" else "limit_down_pct")
    if explicit_lim is None:
        explicit_lim = row.get("limit_pct")
    lim_pct: float | None = None
    if explicit_lim is not None:
        try:
            v = float(explicit_lim)
            if math.isfinite(v) and v > 0.0:
                lim_pct = v
        except (TypeError, ValueError):
            lim_pct = None
    if lim_pct is None:
        rules = get_order_lot_rules("CN", symbol=symbol, asset_class=asset_class, name=str(row.get("name", "")))
        lim_pct = float(rules["limit_pct"] or 0.10)

    tol = 0.002 if lim_pct <= 0.11 else (0.003 if lim_pct <= 0.21 else 0.005)
    thresh = max(0.01, lim_pct - tol)
    prev_c = float(prev_close)

    if use_open_only:
        o = float(row["open"])
        if not math.isfinite(o) or o <= 0.0:
            return True
        open_ret = (o / prev_c) - 1.0
        if dir_u == "UP" and open_ret >= thresh:
            return True
        if dir_u == "DOWN" and open_ret <= -thresh:
            return True
        return False

    # Close / end-of-bar check (full bar already observed)
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c)):
        return False
    close_ret = (c / prev_c) - 1.0
    if dir_u == "UP":
        if (o == h == l == c and close_ret >= thresh) or (close_ret >= thresh and l >= prev_c * (1.0 + thresh)):
            return True
    elif dir_u == "DOWN":
        if (o == h == l == c and close_ret <= -thresh) or (close_ret <= -thresh and h <= prev_c * (1.0 - thresh)):
            return True
    return False


def _size_affordable_entry_shares(
    *,
    market: MarketType,
    symbol: str,
    is_etf: bool,
    open_px: float,
    stop_px: float,
    equity: float,
    available_cash: float,
    risk_pct: float,
    max_single_pct: float,
    min_notional: float,
    us_side_bps: float,
    cn_slippage_bps: float,
    name: str = "",
) -> tuple[int, float, float, bool]:
    """Shared exchange-rule-aware & cash-bounded position sizer for IS, OOS, and portfolio backtests."""
    if open_px <= 0.0 or stop_px <= 0.0 or open_px <= stop_px or equity <= 0.0 or available_cash <= 0.0:
        return 0, 0.0, 0.0, available_cash <= 0.0

    asset_class = "etf" if is_etf else "equity"
    rules = get_order_lot_rules(market, symbol=symbol, asset_class=asset_class, name=name)
    min_q = int(rules["min_order_qty"])
    step = max(1, int(rules["qty_step"]))

    risk_budget = max(0.0, equity * float(risk_pct))
    max_notional = max(0.0, equity * float(max_single_pct))
    affordable_notional = max(0.0, available_cash)

    raw_by_risk = risk_budget / (open_px - stop_px)
    raw_by_cap = max_notional / open_px
    raw_by_cash = affordable_notional / open_px
    raw_shares = min(raw_by_risk, raw_by_cap, raw_by_cash)

    shares = round_order_shares(raw_shares, market, symbol=symbol, asset_class=asset_class, name=name)
    if shares < min_q:
        blocked_cash = (raw_by_cash < min_q) and (min(raw_by_risk, raw_by_cap) >= min_q)
        return 0, 0.0, 0.0, blocked_cash

    while shares >= min_q:
        entry_notional = shares * open_px
        entry_cost = _calc_side_cost(
            market,
            entry_notional,
            is_sell=False,
            is_etf=is_etf,
            us_side_bps=us_side_bps,
            cn_slippage_bps=cn_slippage_bps,
        )
        if entry_notional + entry_cost <= available_cash + 1e-9:
            if entry_notional < min_notional:
                return 0, 0.0, 0.0, False
            return shares, entry_notional, entry_cost, False
        shares -= step

    return 0, 0.0, 0.0, True


def _simulate_single_split(
    frames: dict[str, pd.DataFrame],
    signal_fn: SignalFn,
    spec: StrategySpec,
    split_name: str,
    is_etf_map: dict[str, bool] | None = None,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
    min_notional: float = 0.0,
) -> tuple[SplitStats, list[TradeRecord]]:
    """Simulate Bar N decision -> Bar N+1 open execution on a unified chronological timeline."""
    cfg = ACCOUNT_DEFAULTS[spec.market]
    initial_equity = float(cfg["initial_equity"])
    cash = initial_equity
    peak_equity = initial_equity
    max_dd = 0.0
    lot_size = int(cfg["lot_size"])
    t_plus_one = bool(cfg["t_plus_one"])
    slot_cap = int(cfg.get("max_open_positions", 3))

    trades: list[TradeRecord] = []
    all_starts: list[str] = []
    all_ends: list[str] = []
    is_etf_map = is_etf_map or {}

    bar_lookup: dict[str, dict[pd.Timestamp, dict[str, Any]]] = {}
    all_ts_set: set[pd.Timestamp] = set()

    for symbol in sorted(frames.keys()):
        raw_df = frames[symbol]
        if raw_df is None or len(raw_df) < 10:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True)
        verify_causal_signals(df, signal_fn, spec.params)
        sig_df = signal_fn(df.copy(), spec.params).reset_index(drop=True)
        if sig_df.empty:
            continue

        all_starts.append(str(sig_df["timestamp"].iloc[0]))
        all_ends.append(str(sig_df["timestamp"].iloc[-1]))

        sym_map: dict[pd.Timestamp, dict[str, Any]] = {}
        n_rows = len(sig_df)
        prev_c: float | None = None
        for i in range(n_rows):
            rec = sig_df.iloc[i].to_dict()
            ts = pd.Timestamp(rec["timestamp"])
            rec["_prev_close"] = prev_c
            rec["_is_last_bar"] = i == (n_rows - 1)
            sym_map[ts] = rec
            all_ts_set.add(ts)
            prev_c = float(rec["close"])
        bar_lookup[symbol] = sym_map

    timeline = sorted(all_ts_set)
    open_positions: dict[str, dict[str, Any]] = {}
    last_known_close: dict[str, float] = {}
    pending_exits: dict[str, str] = {}
    pending_entries: dict[str, tuple[float, str]] = {}

    for ts in timeline:
        bar_date = ts.date()

        # 1. Execute Bar N-1 pending exits at Bar N open (chronological, deterministic symbol order)
        for symbol in sorted(list(pending_exits.keys())):
            if symbol not in open_positions:
                pending_exits.pop(symbol, None)
                continue
            row = bar_lookup[symbol].get(ts)
            if row is None:
                continue
            pos = open_positions[symbol]
            prev_close = row["_prev_close"]
            suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
            can_sell_today = (not t_plus_one) or (bar_date > pos["entry_date"])
            is_etf_exit = is_etf_map.get(symbol, False)
            if can_sell_today and not suspended and not _is_limit_locked(
                pd.Series(row),
                prev_close,
                "DOWN",
                symbol=symbol,
                asset_class="etf" if is_etf_exit else "equity",
                market=spec.market,
                use_open_only=True,
            ):
                exit_px = float(row["open"])
                shares = pos["shares"]
                is_etf = is_etf_map.get(symbol, False)
                exit_notional = shares * exit_px
                exit_cost = _calc_side_cost(
                    spec.market, exit_notional, is_sell=True, is_etf=is_etf,
                    us_side_bps=us_side_bps, cn_slippage_bps=cn_slippage_bps
                )
                cash += exit_notional - exit_cost
                gross_pnl = (exit_px - pos["entry_price"]) * shares
                total_cost = pos["entry_cost"] + exit_cost
                net_pnl = gross_pnl - total_cost
                entry_notional = shares * pos["entry_price"]
                net_ret = net_pnl / entry_notional if entry_notional > 0 else 0.0
                cost_bps = (total_cost / entry_notional) * 10_000.0 if entry_notional > 0 else 0.0
                trades.append(
                    TradeRecord(
                        symbol=symbol,
                        side="BUY",
                        signal_time=pos["signal_time"],
                        entry_time=pos["entry_time"],
                        exit_time=str(ts),
                        shares=shares,
                        entry_price=round(pos["entry_price"], 4),
                        exit_price=round(exit_px, 4),
                        gross_pnl=round(gross_pnl, 4),
                        total_cost=round(total_cost, 4),
                        net_pnl=round(net_pnl, 4),
                        net_return=round(net_ret, 6),
                        exit_reason=pending_exits[symbol],
                        cost_bps=round(cost_bps, 2),
                        is_etf=is_etf,
                    )
                )
                del open_positions[symbol]
                del pending_exits[symbol]

        # 2. Execute Bar N-1 pending entries at Bar N open using unified bar-open live equity snapshot
        if pending_entries:
            open_mkt_val = sum(
                p["shares"] * float(
                    bar_lookup[s][ts]["open"] if ts in bar_lookup[s] else last_known_close.get(s, p["entry_price"])
                )
                for s, p in open_positions.items()
            )
            bar_open_equity = cash + open_mkt_val
            for symbol in sorted(list(pending_entries.keys())):
                row = bar_lookup[symbol].get(ts)
                if row is None:
                    continue
                pending_stop, pending_signal_time = pending_entries.pop(symbol)
                if symbol in open_positions:
                    continue
                if len(open_positions) >= slot_cap:
                    continue
                prev_close = row["_prev_close"]
                is_etf = is_etf_map.get(symbol, False)
                suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
                if not suspended and not _is_limit_locked(
                    pd.Series(row),
                    prev_close,
                    "UP",
                    symbol=symbol,
                    asset_class="etf" if is_etf else "equity",
                    market=spec.market,
                    use_open_only=True,
                ):
                    open_px = float(row["open"])
                    calc_shares, entry_notional, entry_cost, _ = _size_affordable_entry_shares(
                        market=spec.market,
                        symbol=symbol,
                        is_etf=is_etf,
                        open_px=open_px,
                        stop_px=pending_stop,
                        equity=bar_open_equity,
                        available_cash=cash,
                        risk_pct=float(cfg["risk_per_trade_pct"]),
                        max_single_pct=float(cfg["max_single_position_pct"]),
                        min_notional=min_notional,
                        us_side_bps=us_side_bps,
                        cn_slippage_bps=cn_slippage_bps,
                        name=str(row.get("name", "")),
                    )
                    if calc_shares > 0:
                        cash -= entry_notional + entry_cost
                        open_positions[symbol] = {
                            "shares": calc_shares,
                            "entry_price": open_px,
                            "entry_cost": entry_cost,
                            "entry_time": str(ts),
                            "entry_date": bar_date,
                            "signal_time": pending_signal_time,
                            "stop_price": pending_stop,
                        }

        # 3. Check intrabar stop-loss when allowed to exit (T+1 enforced for CN)
        stopped_today: set[str] = set()
        for symbol in sorted(list(open_positions.keys())):
            if symbol in pending_exits:
                continue
            row = bar_lookup[symbol].get(ts)
            if row is None:
                continue
            pos = open_positions[symbol]
            prev_close = row["_prev_close"]
            suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
            can_stop_today = (not t_plus_one) or (bar_date > pos["entry_date"])
            if can_stop_today and not suspended and min(float(row["open"]), float(row["low"])) <= pos["stop_price"]:
                is_etf_st = is_etf_map.get(symbol, False)
                stop_at_open = float(row["open"]) <= pos["stop_price"]
                if not _is_limit_locked(
                    pd.Series(row),
                    prev_close,
                    "DOWN",
                    symbol=symbol,
                    asset_class="etf" if is_etf_st else "equity",
                    market=spec.market,
                    use_open_only=stop_at_open,
                ):
                    exit_px = min(float(row["open"]), pos["stop_price"])
                    shares = pos["shares"]
                    is_etf = is_etf_map.get(symbol, False)
                    exit_notional = shares * exit_px
                    exit_cost = _calc_side_cost(
                        spec.market, exit_notional, is_sell=True, is_etf=is_etf,
                        us_side_bps=us_side_bps, cn_slippage_bps=cn_slippage_bps
                    )
                    cash += exit_notional - exit_cost
                    gross_pnl = (exit_px - pos["entry_price"]) * shares
                    total_cost = pos["entry_cost"] + exit_cost
                    net_pnl = gross_pnl - total_cost
                    entry_notional = shares * pos["entry_price"]
                    net_ret = net_pnl / entry_notional if entry_notional > 0 else 0.0
                    cost_bps = (total_cost / entry_notional) * 10_000.0 if entry_notional > 0 else 0.0
                    trades.append(
                        TradeRecord(
                            symbol=symbol,
                            side="BUY",
                            signal_time=pos["signal_time"],
                            entry_time=pos["entry_time"],
                            exit_time=str(ts),
                            shares=shares,
                            entry_price=round(pos["entry_price"], 4),
                            exit_price=round(exit_px, 4),
                            gross_pnl=round(gross_pnl, 4),
                            total_cost=round(total_cost, 4),
                            net_pnl=round(net_pnl, 4),
                            net_return=round(net_ret, 6),
                            exit_reason="STOP_LOSS",
                            cost_bps=round(cost_bps, 2),
                            is_etf=is_etf,
                        )
                    )
                    del open_positions[symbol]
                    stopped_today.add(symbol)
                else:
                    pending_exits[symbol] = "STOP_LOSS_DELAYED_LIMIT_DOWN"

        # 4. At Bar N close, update MTM close, trailing stop & Bar N+1 decisions
        for symbol in sorted(bar_lookup.keys()):
            row = bar_lookup[symbol].get(ts)
            if row is None:
                continue
            last_known_close[symbol] = float(row["close"])
            if symbol in stopped_today or row["_is_last_bar"]:
                continue
            if symbol in open_positions and "trailing_stop_price" in row:
                cand_trail = float(row.get("trailing_stop_price", 0.0))
                if math.isfinite(cand_trail) and cand_trail > open_positions[symbol]["stop_price"]:
                    open_positions[symbol]["stop_price"] = cand_trail
            sig_val = int(row.get("signal", 0))
            if symbol in open_positions and sig_val == -1 and symbol not in pending_exits:
                pending_exits[symbol] = "SIGNAL_EXIT"
            elif symbol not in open_positions and sig_val == 1:
                cand_stop = float(row.get("stop_price", 0.0))
                if math.isfinite(cand_stop) and cand_stop > 0:
                    pending_entries[symbol] = (cand_stop, str(ts))

        mtm_val = sum(p["shares"] * last_known_close.get(s, p["entry_price"]) for s, p in open_positions.items())
        mtm_equity = cash + mtm_val
        peak_equity = max(peak_equity, mtm_equity)
        max_dd = max(max_dd, (peak_equity - mtm_equity) / peak_equity if peak_equity > 0 else 0.0)

    final_mtm_val = sum(p["shares"] * last_known_close.get(s, p["entry_price"]) for s, p in open_positions.items())
    final_equity = cash + final_mtm_val
    total_equity_pnl = final_equity - initial_equity
    total_ret_pct = (total_equity_pnl / initial_equity) if initial_equity > 0 else 0.0
    realized_pnl = float(sum(t.net_pnl for t in trades))
    unrealized_pnl = total_equity_pnl - realized_pnl

    n_trades = len(trades)
    if n_trades == 0:
        stats = SplitStats(
            split_name=split_name,
            start_time=min(all_starts) if all_starts else "",
            end_time=max(all_ends) if all_ends else "",
            trade_count=0,
            win_rate=0.0,
            mean_net_return=0.0,
            std_net_return=0.0,
            t_stat=0.0,
            total_net_pnl=round(total_equity_pnl, 2),
            total_return_pct=round(total_ret_pct, 6),
            max_drawdown_pct=round(max_dd, 4),
            avg_roundtrip_cost_bps=0.0,
            kelly_fraction=0.0,
            passed_bar=False,
            realized_pnl=0.0,
            unrealized_pnl=round(unrealized_pnl, 2),
            open_position_count=len(open_positions),
        )
        return stats, trades

    rets = np.array([t.net_return for t in trades], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    win_rate = float(len(wins) / n_trades)
    mean_ret = float(np.mean(rets))
    std_ret = float(np.std(rets, ddof=1)) if n_trades > 1 else 0.0
    t_stat = float(mean_ret / (std_ret / math.sqrt(n_trades))) if std_ret > 0 else 0.0
    avg_cost_bps = float(np.mean([t.cost_bps for t in trades]))
    total_pnl = total_equity_pnl

    # Kelly estimate = W - (1 - W) / (avg_win / avg_loss)
    kelly = 0.0
    if len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 0:
        b = float(np.mean(wins) / abs(np.mean(losses)))
        kelly = max(0.0, win_rate - ((1.0 - win_rate) / b))

    passed_bar = (t_stat > 3.0) and (n_trades >= 100) and (mean_ret > 0)
    stats = SplitStats(
        split_name=split_name,
        start_time=min(all_starts) if all_starts else "",
        end_time=max(all_ends) if all_ends else "",
        trade_count=n_trades,
        win_rate=round(win_rate, 4),
        mean_net_return=round(mean_ret, 6),
        std_net_return=round(std_ret, 6),
        t_stat=round(t_stat, 3),
        total_net_pnl=round(total_pnl, 2),
        total_return_pct=round(total_ret_pct, 4),
        max_drawdown_pct=round(max_dd, 4),
        avg_roundtrip_cost_bps=round(avg_cost_bps, 2),
        kelly_fraction=round(kelly, 4),
        passed_bar=passed_bar,
    )
    return stats, trades


def _split_frames_chronological(
    frames: dict[str, pd.DataFrame],
    split_ratio: float,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Split all symbols at one unified calendar timestamp so delisted/newer listings share the same IS/OOS boundary."""
    all_ts: list[pd.Timestamp] = []
    ordered_map: dict[str, pd.DataFrame] = {}
    for sym, df in frames.items():
        if df is None or df.empty:
            continue
        ordered = df.sort_values("timestamp").reset_index(drop=True)
        ordered_map[sym] = ordered
        all_ts.extend(ordered["timestamp"].tolist())

    if not all_ts:
        return {}, {}

    unique_ts = sorted(set(all_ts))
    cut_idx = min(max(1, int(len(unique_ts) * split_ratio)), len(unique_ts) - 1) if len(unique_ts) > 1 else len(unique_ts)
    cutoff_ts = unique_ts[cut_idx] if cut_idx < len(unique_ts) else unique_ts[-1]

    in_frames: dict[str, pd.DataFrame] = {}
    oos_frames: dict[str, pd.DataFrame] = {}
    for sym, ordered in ordered_map.items():
        in_df = ordered[ordered["timestamp"] < cutoff_ts].reset_index(drop=True)
        oos_df = ordered[ordered["timestamp"] >= cutoff_ts].reset_index(drop=True)
        if not in_df.empty:
            in_frames[sym] = in_df
        if not oos_df.empty:
            oos_frames[sym] = oos_df
    return in_frames, oos_frames


def run_in_sample_screen(
    frames: dict[str, pd.DataFrame],
    signal_fn: SignalFn,
    spec: StrategySpec,
    is_etf_map: dict[str, bool] | None = None,
    split_ratio: float = 0.70,
    is_ledger_path: Path | None = None,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
    min_notional: float = 0.0,
) -> SplitStats:
    """Gate A: Screen strategy strictly on the first 70% In-Sample slice ONLY.

    Out-of-Sample (30%) data is physically excluded from this function, while every screen trial
    is permanently appended to reports/is_trial_ledger.jsonl for full multiple-testing transparency.
    """
    spec.validate()
    if not (0.5 <= split_ratio <= 0.85):
        raise ValueError("split_ratio 必须在 [0.50, 0.85] 之间，默认 0.70")

    in_frames, _ = _split_frames_chronological(frames, split_ratio)

    is_stats, _ = _simulate_single_split(
        in_frames,
        signal_fn,
        spec,
        "IN_SAMPLE_70",
        is_etf_map=is_etf_map,
        us_side_bps=us_side_bps,
        cn_slippage_bps=cn_slippage_bps,
        min_notional=min_notional,
    )

    ledger_path = is_ledger_path or DEFAULT_IS_LEDGER
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "tested_at": pd.Timestamp.now("UTC").isoformat(),
        "strategy_id": spec.strategy_id,
        "market": spec.market,
        "params_hash": _params_hash(spec.params),
        "trade_count": is_stats.trade_count,
        "t_stat": is_stats.t_stat,
        "mean_net_return": is_stats.mean_net_return,
        "win_rate": is_stats.win_rate,
        "total_return_pct": is_stats.total_return_pct,
        "max_drawdown_pct": is_stats.max_drawdown_pct,
        "passed_gate_a": is_stats.passed_bar,
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return is_stats


@contextlib.contextmanager
def _interprocess_file_lock(lock_path: Path, timeout_sec: float = 10.0):
    """Cross-process exclusive lock for OOS ledger read-check-write integrity."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    fh = open(lock_path, "a+b")
    locked = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"OOS_LEDGER_LOCK_TIMEOUT: {lock_path}")
                time.sleep(0.05)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
            tmpf.write(payload)
            tmpf.flush()
            os.fsync(tmpf.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _compute_oos_run_fingerprint(
    spec: StrategySpec,
    frames: dict[str, pd.DataFrame],
    split_ratio: float,
    us_side_bps: float,
    cn_slippage_bps: float,
    min_notional: float,
) -> str:
    data_sig: list[dict[str, Any]] = []
    for sym in sorted(frames.keys()):
        df = frames[sym]
        if df is None or df.empty:
            continue
        ts_col = df["timestamp"] if "timestamp" in df.columns else df.index
        c_col = df["close"] if "close" in df.columns else []
        data_sig.append(
            {
                "s": sym,
                "n": len(df),
                "t0": str(ts_col.iloc[0]) if hasattr(ts_col, "iloc") else str(ts_col[0]),
                "t1": str(ts_col.iloc[-1]) if hasattr(ts_col, "iloc") else str(ts_col[-1]),
                "c0": round(float(c_col.iloc[0]), 4) if len(c_col) else 0.0,
                "c1": round(float(c_col.iloc[-1]), 4) if len(c_col) else 0.0,
            }
        )
    blob = json.dumps(
        {
            "strategy_id": spec.strategy_id,
            "market": spec.market,
            "params_hash": _params_hash(spec.params),
            "split_ratio": round(float(split_ratio), 4),
            "us_side_bps": round(float(us_side_bps), 4),
            "cn_slippage_bps": round(float(cn_slippage_bps), 4),
            "min_notional": round(float(min_notional), 4),
            "data": data_sig,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def run_strict_backtest(
    frames: dict[str, pd.DataFrame],
    signal_fn: SignalFn,
    spec: StrategySpec,
    is_etf_map: dict[str, bool] | None = None,
    split_ratio: float = 0.70,
    oos_ledger_path: Path | None = None,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
    min_notional: float = 0.0,
    require_is_pass_before_oos: bool = True,
) -> BacktestReport:
    """Run 70/30 isolated backtest with IS gate, pre-registered fingerprint & atomic single-shot OOS lock."""
    spec.validate()
    if not (0.5 <= split_ratio <= 0.85):
        raise ValueError("split_ratio 必须在 [0.50, 0.85] 之间，默认 0.70")

    ledger_path = oos_ledger_path or DEFAULT_OOS_LEDGER
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    p_hash = _params_hash(spec.params)
    run_fp = _compute_oos_run_fingerprint(spec, frames, split_ratio, us_side_bps, cn_slippage_bps, min_notional)
    currency = ACCOUNT_DEFAULTS[spec.market]["currency"]

    with _interprocess_file_lock(lock_path):
        ledger: dict[str, Any] = {}
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

        if spec.strategy_id in ledger:
            prev = ledger[spec.strategy_id]
            if not prev.get("passed_oos", False):
                raise RuntimeError(
                    f"OOS_LOCK_VIOLATION: 策略 '{spec.strategy_id}' 已于 {prev.get('tested_at')} 在 30% 样本外失败，"
                    "按 AGENTS.md 铁律『失败即作废，绝不微调复活』，禁止重跑同一策略 ID！"
                )
            prev_fp = prev.get("run_fingerprint")
            if prev.get("params_hash") != p_hash or (prev_fp is not None and prev_fp != run_fp):
                raise RuntimeError(
                    f"OOS_LOCK_VIOLATION: 策略 '{spec.strategy_id}' 已经耗尽唯一一次 30% 样本外测试机会，"
                    "禁止修改参数、数据窗口、切分比例或成本复测！"
                )

        in_frames, oos_frames = _split_frames_chronological(frames, split_ratio)
        is_stats, _ = _simulate_single_split(
            in_frames, signal_fn, spec, "IN_SAMPLE_70", is_etf_map, us_side_bps, cn_slippage_bps, min_notional
        )
        passed_is = 1 if is_stats.passed_bar else 0

        if require_is_pass_before_oos and not is_stats.passed_bar:
            header = (
                f"[TEST SUMMARY] 本次共测试思路/变体数: {spec.trial_count} | "
                f"通过初筛数: 0 | 30% 样本外通过数: 0 (IS未达标，封存OOS未读取)"
            )
            return BacktestReport(
                header_summary=header,
                strategy_id=spec.strategy_id,
                market=spec.market,
                currency=currency,
                trial_count=spec.trial_count,
                passed_in_sample_count=0,
                passed_oos_count=0,
                in_sample=is_stats,
                out_of_sample=None,
                trades_oos=[],
                verifier_status="SKIPPED_IS_FAILED",
                oos_locked_used=False,
                oos_status="SKIPPED_IS_FAILED",
            )

        oos_stats, oos_trades = _simulate_single_split(
            oos_frames, signal_fn, spec, "OUT_OF_SAMPLE_30", is_etf_map, us_side_bps, cn_slippage_bps, min_notional
        )
        passed_oos = 1 if oos_stats.passed_bar else 0
        header = (
            f"[TEST SUMMARY] 本次共测试思路/变体数: {spec.trial_count} | "
            f"通过初筛数: {passed_is} | 30% 样本外通过数: {passed_oos}"
        )

        # Record immutable OOS lock atomically
        if spec.strategy_id not in ledger:
            ledger[spec.strategy_id] = {
                "params_hash": p_hash,
                "run_fingerprint": run_fp,
                "split_ratio": round(float(split_ratio), 4),
                "us_side_bps": round(float(us_side_bps), 4),
                "cn_slippage_bps": round(float(cn_slippage_bps), 4),
                "passed_oos": oos_stats.passed_bar,
                "oos_t_stat": oos_stats.t_stat,
                "oos_trades": oos_stats.trade_count,
                "tested_at": pd.Timestamp.now("UTC").isoformat(),
            }
            _atomic_write_json(ledger_path, ledger)

    return BacktestReport(
        header_summary=header,
        strategy_id=spec.strategy_id,
        market=spec.market,
        currency=currency,
        trial_count=spec.trial_count,
        passed_in_sample_count=passed_is,
        passed_oos_count=passed_oos,
        in_sample=is_stats,
        out_of_sample=oos_stats,
        trades_oos=oos_trades,
        verifier_status="PENDING",
        oos_locked_used=True,
        oos_status="EVALUATED",
    )


def simulate_portfolio_split(
    frames: dict[str, pd.DataFrame],
    signal_fn: SignalFn,
    spec: StrategySpec,
    split_name: str,
    is_etf_map: dict[str, bool] | None = None,
    cluster_map: dict[str, str] | None = None,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
    min_notional: float = 0.0,
    max_open_positions: int | None = None,
    enforce_cluster_cap: bool = True,
    enable_vol_decay: bool = True,
) -> dict[str, Any]:
    """Synchronized multi-symbol portfolio clock simulation enforcing real slot, cluster, vol-decay, and cash caps.

    Executes Bar N close signals at Bar N+1 open across all symbols simultaneously, enforces
    max_open_positions (default 3), optional 1-per-cluster cap, risk/limits.md high-vol decay
    (atr_ratio > 1.5 -> risk_pct / atr_ratio), T+1/lot/limit rules, and computes both per-trade
    t-stat and entry-date-clustered t-stat.
    """
    cfg = ACCOUNT_DEFAULTS[spec.market]
    initial_equity = float(cfg["initial_equity"])
    cash = initial_equity
    peak_equity = initial_equity
    max_dd = 0.0
    lot_size = int(cfg["lot_size"])
    t_plus_one = bool(cfg["t_plus_one"])
    slot_cap = int(max_open_positions if max_open_positions is not None else cfg["max_open_positions"])
    is_etf_map = is_etf_map or {}
    cluster_map = cluster_map or {}

    # Precompute causal signal tables + causal ATR volatility ratio and index by timestamp
    bar_lookup: dict[str, dict[pd.Timestamp, dict[str, Any]]] = {}
    all_timestamps_set: set[pd.Timestamp] = set()
    for sym, raw_df in frames.items():
        if raw_df is None or len(raw_df) < 10:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True)
        verify_causal_signals(df, signal_fn, spec.params)
        sig_df = signal_fn(df.copy(), spec.params).reset_index(drop=True)
        atr14 = compute_atr(sig_df, 14)
        atr_base = atr14.rolling(60, min_periods=20).median()
        atr_ratio_series = (atr14 / atr_base.replace(0.0, np.nan)).fillna(1.0)
        sym_map: dict[pd.Timestamp, dict[str, Any]] = {}
        prev_c: float | None = None
        for idx in range(len(sig_df)):
            row = sig_df.iloc[idx]
            ts = pd.Timestamp(row["timestamp"])
            rec = row.to_dict()
            rec["_prev_close"] = prev_c
            rec["_is_last_bar"] = idx == (len(sig_df) - 1)
            rec["_atr_ratio"] = float(atr_ratio_series.iloc[idx]) if math.isfinite(float(atr_ratio_series.iloc[idx])) else 1.0
            sym_map[ts] = rec
            all_timestamps_set.add(ts)
            prev_c = float(row["close"])
        bar_lookup[sym] = sym_map

    timeline = sorted(all_timestamps_set)
    if not timeline:
        empty_stats = SplitStats(
            split_name=split_name,
            start_time="",
            end_time="",
            trade_count=0,
            win_rate=0.0,
            mean_net_return=0.0,
            std_net_return=0.0,
            t_stat=0.0,
            total_net_pnl=0.0,
            total_return_pct=0.0,
            max_drawdown_pct=0.0,
            avg_roundtrip_cost_bps=0.0,
            kelly_fraction=0.0,
            passed_bar=False,
        )
        return {
            "stats": empty_stats,
            "clustered_t_stat": 0.0,
            "unique_entry_dates": 0,
            "skipped_slot_cap": 0,
            "skipped_cluster_cap": 0,
            "skipped_cash": 0,
            "max_concurrent_positions": 0,
            "trades": [],
        }

    open_positions: dict[str, dict[str, Any]] = {}
    pending_exits: dict[str, str] = {}
    pending_entries: list[tuple[float, str, float, str, float]] = []  # (-priority, sym, stop_price, signal_time, atr_ratio)
    last_known_close: dict[str, float] = {}
    trades: list[TradeRecord] = []

    skipped_slot_cap = 0
    skipped_cluster_cap = 0
    skipped_cash = 0
    max_concurrent = 0
    daily_equities: list[float] = []

    for ts in timeline:
        bar_date = ts.date()

        # 1. Process Bar N-1 pending exits at Bar N open
        for sym in list(open_positions.keys()):
            if sym not in pending_exits:
                continue
            row = bar_lookup[sym].get(ts)
            if row is None:
                continue
            pos = open_positions[sym]
            prev_close = row["_prev_close"]
            suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
            can_sell_today = (not t_plus_one) or (bar_date > pos["entry_date"])
            is_etf_p_exit = is_etf_map.get(sym, False)
            if can_sell_today and not suspended and not _is_limit_locked(
                pd.Series(row),
                prev_close,
                "DOWN",
                symbol=sym,
                asset_class="etf" if is_etf_p_exit else "equity",
                market=spec.market,
                use_open_only=True,
            ):
                exit_px = float(row["open"])
                shares = pos["shares"]
                exit_notional = shares * exit_px
                is_etf = is_etf_map.get(sym, False)
                exit_cost = _calc_side_cost(
                    spec.market, exit_notional, is_sell=True, is_etf=is_etf,
                    us_side_bps=us_side_bps, cn_slippage_bps=cn_slippage_bps,
                )
                cash += exit_notional - exit_cost
                gross_pnl = (exit_px - pos["entry_price"]) * shares
                total_cost = pos["entry_cost"] + exit_cost
                net_pnl = gross_pnl - total_cost
                entry_notional = shares * pos["entry_price"]
                net_ret = net_pnl / entry_notional if entry_notional > 0 else 0.0
                cost_bps = (total_cost / entry_notional) * 10_000.0 if entry_notional > 0 else 0.0
                trades.append(
                    TradeRecord(
                        symbol=sym,
                        side="BUY",
                        signal_time=pos["signal_time"],
                        entry_time=pos["entry_time"],
                        exit_time=str(ts),
                        shares=shares,
                        entry_price=round(pos["entry_price"], 4),
                        exit_price=round(exit_px, 4),
                        gross_pnl=round(gross_pnl, 4),
                        total_cost=round(total_cost, 4),
                        net_pnl=round(net_pnl, 4),
                        net_return=round(net_ret, 6),
                        exit_reason=pending_exits[sym],
                        cost_bps=round(cost_bps, 2),
                        is_etf=is_etf,
                    )
                )
                del open_positions[sym]
                del pending_exits[sym]

        # 2. Process Bar N-1 pending entries at Bar N open (deterministic priority order)
        if pending_entries:
            pending_entries.sort(key=lambda item: (item[0], item[1]))
            current_entries = pending_entries
            pending_entries = []
            for _neg_prio, sym, p_stop, p_sig_time, p_atr_ratio in current_entries:
                if sym in open_positions:
                    continue
                if len(open_positions) >= slot_cap:
                    skipped_slot_cap += 1
                    continue
                sym_cluster = cluster_map.get(sym, "")
                if enforce_cluster_cap and sym_cluster:
                    held_clusters = {pos["cluster"] for pos in open_positions.values() if pos["cluster"]}
                    if sym_cluster in held_clusters:
                        skipped_cluster_cap += 1
                        continue
                row = bar_lookup[sym].get(ts)
                if row is None:
                    continue
                prev_close = row["_prev_close"]
                is_etf = is_etf_map.get(sym, False)
                suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
                if suspended or _is_limit_locked(
                    pd.Series(row),
                    prev_close,
                    "UP",
                    symbol=sym,
                    asset_class="etf" if is_etf else "equity",
                    market=spec.market,
                    use_open_only=True,
                ):
                    continue
                open_px = float(row["open"])
                if open_px <= 0 or p_stop <= 0 or open_px <= p_stop:
                    continue

                # Live causal equity at Bar N open + risk/limits.md high-vol decay (atr_ratio > 1.5)
                open_mkt_val = sum(
                    p["shares"] * float(bar_lookup[s][ts]["open"] if ts in bar_lookup[s] else last_known_close.get(s, p["entry_price"]))
                    for s, p in open_positions.items()
                )
                live_equity = cash + open_mkt_val
                base_risk_pct = float(cfg["risk_per_trade_pct"])
                eff_risk_pct = (base_risk_pct / p_atr_ratio) if (enable_vol_decay and p_atr_ratio > 1.5) else base_risk_pct
                calc_shares, entry_notional, entry_cost, blocked_cash = _size_affordable_entry_shares(
                    market=spec.market,
                    symbol=sym,
                    is_etf=is_etf,
                    open_px=open_px,
                    stop_px=p_stop,
                    equity=live_equity,
                    available_cash=cash,
                    risk_pct=eff_risk_pct,
                    max_single_pct=float(cfg["max_single_position_pct"]),
                    min_notional=min_notional,
                    us_side_bps=us_side_bps,
                    cn_slippage_bps=cn_slippage_bps,
                    name=str(row.get("name", "")),
                )
                if calc_shares <= 0:
                    if blocked_cash:
                        skipped_cash += 1
                    continue
                cash -= entry_notional + entry_cost
                open_positions[sym] = {
                    "shares": calc_shares,
                    "entry_price": open_px,
                    "entry_cost": entry_cost,
                    "entry_time": str(ts),
                    "entry_date": bar_date,
                    "signal_time": p_sig_time,
                    "stop_price": p_stop,
                    "cluster": sym_cluster,
                }
                max_concurrent = max(max_concurrent, len(open_positions))

        # 3. Intrabar stop checks
        for sym in list(open_positions.keys()):
            if sym in pending_exits:
                continue
            row = bar_lookup[sym].get(ts)
            if row is None:
                continue
            pos = open_positions[sym]
            prev_close = row["_prev_close"]
            suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
            can_stop_today = (not t_plus_one) or (bar_date > pos["entry_date"])
            if can_stop_today and not suspended and min(float(row["open"]), float(row["low"])) <= pos["stop_price"]:
                is_etf_ps = is_etf_map.get(sym, False)
                stop_at_open = float(row["open"]) <= pos["stop_price"]
                if not _is_limit_locked(
                    pd.Series(row),
                    prev_close,
                    "DOWN",
                    symbol=sym,
                    asset_class="etf" if is_etf_ps else "equity",
                    market=spec.market,
                    use_open_only=stop_at_open,
                ):
                    exit_px = min(float(row["open"]), pos["stop_price"])
                    shares = pos["shares"]
                    exit_notional = shares * exit_px
                    is_etf = is_etf_map.get(sym, False)
                    exit_cost = _calc_side_cost(
                        spec.market, exit_notional, is_sell=True, is_etf=is_etf,
                        us_side_bps=us_side_bps, cn_slippage_bps=cn_slippage_bps,
                    )
                    cash += exit_notional - exit_cost
                    gross_pnl = (exit_px - pos["entry_price"]) * shares
                    total_cost = pos["entry_cost"] + exit_cost
                    net_pnl = gross_pnl - total_cost
                    entry_notional = shares * pos["entry_price"]
                    net_ret = net_pnl / entry_notional if entry_notional > 0 else 0.0
                    cost_bps = (total_cost / entry_notional) * 10_000.0 if entry_notional > 0 else 0.0
                    trades.append(
                        TradeRecord(
                            symbol=sym,
                            side="BUY",
                            signal_time=pos["signal_time"],
                            entry_time=pos["entry_time"],
                            exit_time=str(ts),
                            shares=shares,
                            entry_price=round(pos["entry_price"], 4),
                            exit_price=round(exit_px, 4),
                            gross_pnl=round(gross_pnl, 4),
                            total_cost=round(total_cost, 4),
                            net_pnl=round(net_pnl, 4),
                            net_return=round(net_ret, 6),
                            exit_reason="STOP_LOSS",
                            cost_bps=round(cost_bps, 2),
                            is_etf=is_etf,
                        )
                    )
                    del open_positions[sym]
                else:
                    pending_exits[sym] = "STOP_LOSS_DELAYED_LIMIT_DOWN"

        # 4. Close MTM & Bar N signals for Bar N+1
        for sym, sym_map in bar_lookup.items():
            row = sym_map.get(ts)
            if row is None:
                continue
            last_known_close[sym] = float(row["close"])
            if row["_is_last_bar"]:
                continue
            if sym in open_positions and "trailing_stop_price" in row:
                cand_trail = float(row.get("trailing_stop_price", 0.0))
                if math.isfinite(cand_trail) and cand_trail > open_positions[sym]["stop_price"]:
                    open_positions[sym]["stop_price"] = cand_trail
            sig_val = int(row.get("signal", 0))
            if sym in open_positions and sig_val == -1 and sym not in pending_exits:
                pending_exits[sym] = "SIGNAL_EXIT"
            elif sym not in open_positions and sig_val == 1:
                cand_stop = float(row.get("stop_price", 0.0))
                if cand_stop > 0:
                    prio = float(row.get("priority", row.get("cs_rs_pct", 0.0)))
                    if not math.isfinite(prio):
                        prio = 0.0
                    pending_entries.append((-prio, sym, cand_stop, str(ts), float(row.get("_atr_ratio", 1.0))))

        mtm_val = sum(p["shares"] * last_known_close.get(s, p["entry_price"]) for s, p in open_positions.items())
        mtm_equity = cash + mtm_val
        daily_equities.append(mtm_equity)
        peak_equity = max(peak_equity, mtm_equity)
        max_dd = max(max_dd, (peak_equity - mtm_equity) / peak_equity if peak_equity > 0 else 0.0)

    final_equity = daily_equities[-1] if daily_equities else initial_equity
    total_equity_pnl = final_equity - initial_equity
    total_ret_pct = (total_equity_pnl / initial_equity) if initial_equity > 0 else 0.0
    realized_pnl = float(sum(t.net_pnl for t in trades))
    unrealized_pnl = total_equity_pnl - realized_pnl

    n_trades = len(trades)
    if n_trades == 0:
        stats = SplitStats(
            split_name=split_name,
            start_time=str(timeline[0]),
            end_time=str(timeline[-1]),
            trade_count=0,
            win_rate=0.0,
            mean_net_return=0.0,
            std_net_return=0.0,
            t_stat=0.0,
            total_net_pnl=round(total_equity_pnl, 2),
            total_return_pct=round(total_ret_pct, 6),
            max_drawdown_pct=round(max_dd, 4),
            avg_roundtrip_cost_bps=0.0,
            kelly_fraction=0.0,
            passed_bar=False,
            realized_pnl=0.0,
            unrealized_pnl=round(unrealized_pnl, 2),
            open_position_count=len(open_positions),
        )
        return {
            "stats": stats,
            "clustered_t_stat": 0.0,
            "unique_entry_dates": 0,
            "skipped_slot_cap": skipped_slot_cap,
            "skipped_cluster_cap": skipped_cluster_cap,
            "skipped_cash": skipped_cash,
            "max_concurrent_positions": max_concurrent,
            "trades": trades,
        }

    rets = np.array([t.net_return for t in trades], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    win_rate = float(len(wins) / n_trades)
    mean_ret = float(np.mean(rets))
    std_ret = float(np.std(rets, ddof=1)) if n_trades > 1 else 0.0
    t_stat = float(mean_ret / (std_ret / math.sqrt(n_trades))) if std_ret > 0 else 0.0
    avg_cost_bps = float(np.mean([t.cost_bps for t in trades]))
    total_pnl = total_equity_pnl

    kelly = 0.0
    if len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 0:
        b = float(np.mean(wins) / abs(np.mean(losses)))
        kelly = max(0.0, win_rate - ((1.0 - win_rate) / b))

    # Entry-date clustered t-stat: average concurrent trades entering on the same calendar timestamp
    by_entry_date: dict[str, list[float]] = {}
    for t in trades:
        by_entry_date.setdefault(t.entry_time, []).append(t.net_return)
    date_means = np.array([float(np.mean(v)) for v in by_entry_date.values()], dtype=float)
    n_dates = len(date_means)
    date_std = float(np.std(date_means, ddof=1)) if n_dates > 1 else 0.0
    clustered_t = float(np.mean(date_means) / (date_std / math.sqrt(n_dates))) if date_std > 0 else 0.0

    passed_bar = (t_stat > 3.0) and (n_trades >= 100) and (mean_ret > 0)
    stats = SplitStats(
        split_name=split_name,
        start_time=str(timeline[0]),
        end_time=str(timeline[-1]),
        trade_count=n_trades,
        win_rate=round(win_rate, 4),
        mean_net_return=round(mean_ret, 6),
        std_net_return=round(std_ret, 6),
        t_stat=round(t_stat, 3),
        total_net_pnl=round(total_pnl, 2),
        total_return_pct=round(total_ret_pct, 4),
        max_drawdown_pct=round(max_dd, 4),
        avg_roundtrip_cost_bps=round(avg_cost_bps, 2),
        kelly_fraction=round(kelly, 4),
        passed_bar=passed_bar,
    )
    return {
        "stats": stats,
        "clustered_t_stat": round(clustered_t, 3),
        "unique_entry_dates": n_dates,
        "skipped_slot_cap": skipped_slot_cap,
        "skipped_cluster_cap": skipped_cluster_cap,
        "skipped_cash": skipped_cash,
        "max_concurrent_positions": max_concurrent,
        "trades": trades,
    }


def run_portfolio_gate_a_screen(
    frames: dict[str, pd.DataFrame],
    signal_fn: SignalFn,
    spec: StrategySpec,
    is_etf_map: dict[str, bool] | None = None,
    cluster_map: dict[str, str] | None = None,
    split_ratio: float = 0.70,
    is_ledger_path: Path | None = None,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
    min_notional: float = 0.0,
    max_open_positions: int | None = None,
    enforce_cluster_cap: bool = True,
) -> dict[str, Any]:
    """Strict Portfolio-Level Gate A: evaluates 70% IS ONLY under real 3-slot + cluster cap + vol decay + clustered t-stat."""
    spec.validate()
    if not (0.5 <= split_ratio <= 0.85):
        raise ValueError("split_ratio 必须在 [0.50, 0.85] 之间，默认 0.70")

    in_frames, _ = _split_frames_chronological(frames, split_ratio)
    res = simulate_portfolio_split(
        in_frames,
        signal_fn,
        spec,
        split_name="IN_SAMPLE_70_PORTFOLIO",
        is_etf_map=is_etf_map,
        cluster_map=cluster_map,
        us_side_bps=us_side_bps,
        cn_slippage_bps=cn_slippage_bps,
        min_notional=min_notional,
        max_open_positions=max_open_positions,
        enforce_cluster_cap=enforce_cluster_cap,
        enable_vol_decay=True,
    )
    is_stats: SplitStats = res["stats"]
    passed_strict = bool(
        is_stats.passed_bar and res["clustered_t_stat"] > 3.0 and res["unique_entry_dates"] >= 100
    )
    res["passed_portfolio_gate_a"] = passed_strict

    ledger_path = is_ledger_path or DEFAULT_IS_LEDGER
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "tested_at": pd.Timestamp.now("UTC").isoformat(),
        "strategy_id": spec.strategy_id,
        "market": spec.market,
        "params_hash": _params_hash(spec.params),
        "mode": "PORTFOLIO_GATE_A",
        "trade_count": is_stats.trade_count,
        "t_stat": is_stats.t_stat,
        "clustered_t_stat": res["clustered_t_stat"],
        "unique_entry_dates": res["unique_entry_dates"],
        "mean_net_return": is_stats.mean_net_return,
        "win_rate": is_stats.win_rate,
        "total_return_pct": is_stats.total_return_pct,
        "max_drawdown_pct": is_stats.max_drawdown_pct,
        "passed_gate_a": passed_strict,
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return res


def simulate_weight_rebalance_split(
    frames: dict[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    market: MarketType,
    split_name: str,
    is_etf_map: dict[str, bool] | None = None,
    rebalance_every_n_days: int = 20,
    us_side_bps: float = 10.0,
    cn_slippage_bps: float = 5.0,
    benchmark_symbol: str | None = None,
    min_trade_notional: float = 200.0,
    cash_rate_series: pd.Series | None = None,
    rf_rate_series: pd.Series | None = None,
    max_single_weight: float | None = None,
    drift_threshold: float = 0.0,
) -> dict[str, Any]:
    """Strictly causal Bar N close -> Bar N+1 open portfolio weight rebalancing backtest.

    target_weights: DataFrame indexed by timestamp (strictly causal values computed <= Bar N close),
    columns = symbols, row sums <= 1.0 (unallocated weight stays in cash).
    cash_rate_series: optional annualized decimal rate (e.g. 0.04 for 4%) indexed by timestamp;
      interest on idle cash from day i-1 close to day i open strictly uses day i-1 rate (T-1 causal)
      accrued over actual calendar days / 365.
    rf_rate_series: optional annualized decimal risk-free rate for excess-return Sharpe & t-stat
      (defaults to cash_rate_series if provided, else 0.0) so idle cash interest can never inflate
      risk-premium t-stats.
    max_single_weight: optional hard per-symbol weight cap (e.g. 0.35 per risk/limits.md).
    drift_threshold: optional L1-weight-change threshold (0.0 = always rebalance on schedule;
      e.g. 0.05 = skip rebalance if sum(|target_w - current_w|) < 5%) to curb unnecessary churn.
    Enforces exact integer shares (100-share lots for CN, 1-share for US), T+1 for CN,
    suspended/limit-locked skips, and full real transaction costs on exact share turnover.
    """
    cfg = ACCOUNT_DEFAULTS[market]
    initial_equity = float(cfg["initial_equity"])
    cash = initial_equity
    lot_size = int(cfg["lot_size"])
    t_plus_one = bool(cfg["t_plus_one"])
    is_etf_map = is_etf_map or {}

    bar_lookup: dict[str, dict[pd.Timestamp, dict[str, Any]]] = {}
    all_ts_set: set[pd.Timestamp] = set()
    for sym, raw_df in frames.items():
        if raw_df is None or len(raw_df) < 5:
            continue
        df = raw_df.sort_values("timestamp").reset_index(drop=True)
        sym_map: dict[pd.Timestamp, dict[str, Any]] = {}
        prev_c: float | None = None
        for idx in range(len(df)):
            row = df.iloc[idx]
            ts = pd.Timestamp(row["timestamp"])
            rec = row.to_dict()
            rec["_prev_close"] = prev_c
            sym_map[ts] = rec
            all_ts_set.add(ts)
            prev_c = float(row["close"])
        bar_lookup[sym] = sym_map

    timeline = sorted(all_ts_set)
    if len(timeline) < 5:
        return {
            "split_name": split_name,
            "days": 0,
            "cagr_pct": 0.0,
            "sharpe": 0.0,
            "daily_t_stat": 0.0,
            "excess_daily_t_stat": 0.0,
        }

    def _align_rate_series(rate_s: pd.Series | None) -> np.ndarray:
        if rate_s is None or len(rate_s) == 0:
            return np.zeros(len(timeline), dtype=float)
        s = pd.Series(rate_s).copy()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        aligned = s.reindex(timeline, method="ffill").fillna(0.0)
        vals = pd.to_numeric(aligned, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return np.clip(vals, 0.0, 0.50)

    cash_rates = _align_rate_series(cash_rate_series)
    rf_rates = _align_rate_series(rf_rate_series if rf_rate_series is not None else cash_rate_series)

    weights_aligned = target_weights.reindex(timeline).fillna(0.0)
    holdings: dict[str, int] = {}
    last_buy_date: dict[str, Any] = {}
    last_close: dict[str, float] = {}
    pending_target_w: dict[str, float] | None = None

    equities: list[float] = []
    cash_only_equities: list[float] = [initial_equity]
    cash_only_val = initial_equity
    rf_daily_list: list[float] = []
    cash_weights: list[float] = []
    rebal_equities: list[float] = [initial_equity]
    rebal_rf_equities: list[float] = [initial_equity]
    rf_bench_val = initial_equity
    total_cost_paid = 0.0
    total_cash_interest = 0.0
    total_turnover_notional = 0.0
    rebalance_count = 0

    for day_idx, ts in enumerate(timeline):
        bar_date = ts.date()

        # 0. Accrue overnight/weekend cash interest strictly from day_idx-1 rate (T-1 causal)
        if day_idx > 0:
            cal_days = max(1, min(15, (bar_date - timeline[day_idx - 1].date()).days))
            dt_yr = cal_days / 365.0
            c_rate_prev = float(cash_rates[day_idx - 1])
            rf_rate_prev = float(rf_rates[day_idx - 1])
            if cash > 0.0 and c_rate_prev > 0.0:
                interest = cash * c_rate_prev * dt_yr
                cash += interest
                total_cash_interest += interest
            cash_only_val *= 1.0 + c_rate_prev * dt_yr
            cash_only_equities.append(cash_only_val)
            rf_step = rf_rate_prev * dt_yr
            rf_daily_list.append(rf_step)
            rf_bench_val *= 1.0 + rf_step

        # 1. Execute queued Bar N-1 rebalance target weights at Bar N open
        if pending_target_w is not None:
            open_mkt_val = 0.0
            open_prices: dict[str, float] = {}
            for sym in set(holdings.keys()) | set(pending_target_w.keys()):
                row = bar_lookup.get(sym, {}).get(ts)
                if row is not None and float(row["open"]) > 0:
                    open_prices[sym] = float(row["open"])
                elif sym in last_close:
                    open_prices[sym] = last_close[sym]
            for sym, sh in holdings.items():
                open_mkt_val += sh * open_prices.get(sym, 0.0)
            open_equity = cash + open_mkt_val

            # Compute desired weights (hard per-symbol cap + sum(w) <= 1.0)
            capped_w: dict[str, float] = {}
            for sym, raw_w in pending_target_w.items():
                w = max(0.0, float(raw_w))
                if max_single_weight is not None:
                    w = min(w, float(max_single_weight))
                if w > 0.0:
                    capped_w[sym] = w
            w_sum = sum(capped_w.values())
            w_scale = (1.0 / w_sum) if w_sum > 1.0 else 1.0
            norm_w = {sym: w * w_scale for sym, w in capped_w.items()}

            # Optional drift dead-band check (skip tiny churn if total L1 drift < drift_threshold)
            skip_for_deadband = False
            if drift_threshold > 0.0 and open_equity > 0.0 and holdings:
                cur_w_map = {sym: (sh * open_prices.get(sym, 0.0)) / open_equity for sym, sh in holdings.items()}
                all_syms = set(cur_w_map.keys()) | set(norm_w.keys())
                l1_drift = sum(abs(norm_w.get(s, 0.0) - cur_w_map.get(s, 0.0)) for s in all_syms)
                if l1_drift < drift_threshold:
                    skip_for_deadband = True

            if not skip_for_deadband:
                desired_shares: dict[str, int] = {}
                for sym in set(holdings.keys()) | set(norm_w.keys()):
                    w = norm_w.get(sym, 0.0)
                    px = open_prices.get(sym, 0.0)
                    if w <= 0.0 or px <= 0.0:
                        desired_shares[sym] = 0
                    else:
                        sh = int(math.floor((open_equity * w * 0.995) / px / lot_size) * lot_size)
                        desired_shares[sym] = max(0, sh)

                did_trade = False
                # Pass A: Sells first to free cash
                for sym in sorted(set(holdings.keys()) | set(desired_shares.keys())):
                    cur_sh = holdings.get(sym, 0)
                    tgt_sh = desired_shares.get(sym, 0)
                    if tgt_sh >= cur_sh:
                        continue
                    row = bar_lookup.get(sym, {}).get(ts)
                    if row is None:
                        continue
                    suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
                    can_sell = (not t_plus_one) or (last_buy_date.get(sym) is None) or (bar_date > last_buy_date[sym])
                    if suspended or (not can_sell) or _is_limit_locked(
                        pd.Series(row),
                        row["_prev_close"],
                        "DOWN",
                        symbol=sym,
                        asset_class="etf" if is_etf_map.get(sym, True) else "equity",
                        market=market,
                        use_open_only=True,
                    ):
                        continue
                    sell_sh = cur_sh - tgt_sh
                    sell_px = float(row["open"])
                    notional = sell_sh * sell_px
                    if notional < min_trade_notional and tgt_sh > 0:
                        continue
                    cost = _calc_side_cost(
                        market, notional, is_sell=True, is_etf=is_etf_map.get(sym, True),
                        us_side_bps=us_side_bps, cn_slippage_bps=cn_slippage_bps,
                    )
                    cash += notional - cost
                    total_cost_paid += cost
                    total_turnover_notional += notional
                    if tgt_sh == 0:
                        holdings.pop(sym, None)
                    else:
                        holdings[sym] = tgt_sh
                    did_trade = True

                # Pass B: Buys second using available cash
                for sym in sorted(desired_shares.keys()):
                    cur_sh = holdings.get(sym, 0)
                    tgt_sh = desired_shares.get(sym, 0)
                    if tgt_sh <= cur_sh:
                        continue
                    row = bar_lookup.get(sym, {}).get(ts)
                    if row is None:
                        continue
                    suspended = bool(row.get("is_suspended", False)) or float(row.get("volume", 0.0)) <= 0.0
                    if suspended or _is_limit_locked(
                        pd.Series(row),
                        row["_prev_close"],
                        "UP",
                        symbol=sym,
                        asset_class="etf" if is_etf_map.get(sym, True) else "equity",
                        market=market,
                        use_open_only=True,
                    ):
                        continue
                    buy_px = float(row["open"])
                    buy_sh = tgt_sh - cur_sh
                    max_afford_sh = int(math.floor((cash * 0.995) / buy_px / lot_size) * lot_size)
                    buy_sh = min(buy_sh, max_afford_sh)
                    if buy_sh < lot_size:
                        continue
                    notional = buy_sh * buy_px
                    if notional < min_trade_notional and cur_sh > 0:
                        continue
                    cost = _calc_side_cost(
                        market, notional, is_sell=False, is_etf=is_etf_map.get(sym, True),
                        us_side_bps=us_side_bps, cn_slippage_bps=cn_slippage_bps,
                    )
                    if notional + cost > cash:
                        continue
                    cash -= notional + cost
                    total_cost_paid += cost
                    total_turnover_notional += notional
                    holdings[sym] = cur_sh + buy_sh
                    last_buy_date[sym] = bar_date
                    did_trade = True

                if did_trade:
                    rebalance_count += 1
            pending_target_w = None

        # 2. Close MTM
        for sym, sym_map in bar_lookup.items():
            row = sym_map.get(ts)
            if row is not None:
                last_close[sym] = float(row["close"])
        mtm_equity = cash + sum(sh * last_close.get(sym, 0.0) for sym, sh in holdings.items())
        equities.append(mtm_equity)
        cash_weights.append(cash / mtm_equity if mtm_equity > 0 else 1.0)

        # 3. Schedule rebalance decision at Bar N close -> Bar N+1 open
        if (day_idx % max(1, rebalance_every_n_days) == 0) and (day_idx < len(timeline) - 1):
            row_w = weights_aligned.loc[ts]
            pending_target_w = {str(col): float(val) for col, val in row_w.items() if float(val) > 0.0}
            if day_idx > 0:
                rebal_equities.append(mtm_equity)
                rebal_rf_equities.append(rf_bench_val)

    rebal_equities.append(equities[-1])
    rebal_rf_equities.append(rf_bench_val)
    eq_arr = np.array(equities, dtype=float)
    daily_rets = np.diff(eq_arr) / eq_arr[:-1]
    rf_daily_arr = np.array(rf_daily_list, dtype=float)
    excess_daily_rets = daily_rets - rf_daily_arr
    n_days = len(daily_rets)
    years = max(n_days / 252.0, 1.0 / 252.0)

    total_ret = float((eq_arr[-1] / initial_equity) - 1.0)
    cagr = float((eq_arr[-1] / initial_equity) ** (1.0 / years) - 1.0) if eq_arr[-1] > 0 else -1.0
    cash_only_cagr = float((cash_only_equities[-1] / initial_equity) ** (1.0 / years) - 1.0) if cash_only_equities[-1] > 0 else 0.0

    mean_d = float(np.mean(daily_rets)) if n_days > 0 else 0.0
    std_d = float(np.std(daily_rets, ddof=1)) if n_days > 1 else 0.0
    raw_sharpe = float((mean_d / std_d) * math.sqrt(252.0)) if std_d > 0 else 0.0
    daily_t = float(mean_d / (std_d / math.sqrt(n_days))) if std_d > 0 else 0.0

    ex_mean_d = float(np.mean(excess_daily_rets)) if n_days > 0 else 0.0
    ex_std_d = float(np.std(excess_daily_rets, ddof=1)) if n_days > 1 else 0.0
    excess_sharpe = float((ex_mean_d / ex_std_d) * math.sqrt(252.0)) if ex_std_d > 1e-12 else 0.0
    excess_daily_t = float(ex_mean_d / (ex_std_d / math.sqrt(n_days))) if ex_std_d > 1e-12 else 0.0

    # Periodic (rebalance-window) return t-stat (raw & excess over rf)
    rb_arr = np.array(rebal_equities, dtype=float)
    rb_rets = np.diff(rb_arr) / rb_arr[:-1]
    rb_rf_arr = np.array(rebal_rf_equities, dtype=float)
    rb_rf_rets = np.diff(rb_rf_arr) / rb_rf_arr[:-1]
    rb_ex_rets = rb_rets - rb_rf_rets
    n_rb = len(rb_rets)
    rb_std = float(np.std(rb_rets, ddof=1)) if n_rb > 1 else 0.0
    period_t = float(np.mean(rb_rets) / (rb_std / math.sqrt(n_rb))) if rb_std > 1e-12 else 0.0
    rb_ex_std = float(np.std(rb_ex_rets, ddof=1)) if n_rb > 1 else 0.0
    excess_period_t = float(np.mean(rb_ex_rets) / (rb_ex_std / math.sqrt(n_rb))) if rb_ex_std > 1e-12 else 0.0

    peaks = np.maximum.accumulate(eq_arr)
    max_dd = float(np.max((peaks - eq_arr) / peaks)) if len(eq_arr) > 0 else 0.0
    calmar = float(cagr / max_dd) if max_dd > 0 else 0.0
    avg_eq = float(np.mean(eq_arr)) if len(eq_arr) > 0 else initial_equity
    ann_turnover = float((total_turnover_notional / avg_eq) / years) if avg_eq > 0 else 0.0
    ann_cost_bps = float(((total_cost_paid / avg_eq) / years) * 10_000.0) if avg_eq > 0 else 0.0
    avg_cash_weight = float(np.mean(cash_weights)) if cash_weights else 1.0
    cash_interest_ann_bps = float(((total_cash_interest / avg_eq) / years) * 10_000.0) if avg_eq > 0 else 0.0

    # Benchmark buy-and-hold over exact aligned dates
    bench_stats: dict[str, Any] = {}
    if benchmark_symbol and benchmark_symbol in bar_lookup:
        b_series = pd.Series({ts: bar_lookup[benchmark_symbol][ts]["close"] for ts in timeline if ts in bar_lookup[benchmark_symbol]})
        if len(b_series) > 5:
            eq_series = pd.Series(equities, index=timeline)
            rf_series_idx = pd.Series([0.0] + rf_daily_list, index=timeline)
            aligned_df = pd.DataFrame({"eq": eq_series, "bench": b_series, "rf": rf_series_idx}).dropna()
            if len(aligned_df) > 5:
                b_arr = aligned_df["bench"].to_numpy(dtype=float)
                p_arr = aligned_df["eq"].to_numpy(dtype=float)
                b_rets = np.diff(b_arr) / b_arr[:-1]
                p_rets = np.diff(p_arr) / p_arr[:-1]
                rf_al = aligned_df["rf"].to_numpy(dtype=float)[1:]
                b_years = max(len(b_rets) / 252.0, 1.0 / 252.0)
                b_cagr = float((b_arr[-1] / b_arr[0]) ** (1.0 / b_years) - 1.0)
                b_std = float(np.std(b_rets, ddof=1)) if len(b_rets) > 1 else 0.0
                b_raw_sharpe = float((np.mean(b_rets) / b_std) * math.sqrt(252.0)) if b_std > 0 else 0.0
                b_ex_rets = b_rets - rf_al
                b_ex_std = float(np.std(b_ex_rets, ddof=1)) if len(b_ex_rets) > 1 else 0.0
                b_ex_sharpe = float((np.mean(b_ex_rets) / b_ex_std) * math.sqrt(252.0)) if b_ex_std > 1e-12 else 0.0
                b_ex_t = float(np.mean(b_ex_rets) / (b_ex_std / math.sqrt(len(b_ex_rets)))) if b_ex_std > 1e-12 else 0.0
                b_peaks = np.maximum.accumulate(b_arr)
                b_dd = float(np.max((b_peaks - b_arr) / b_peaks))
                active_rets = p_rets - b_rets
                act_std = float(np.std(active_rets, ddof=1)) if len(active_rets) > 1 else 0.0
                ir = float((np.mean(active_rets) / act_std) * math.sqrt(252.0)) if act_std > 1e-12 else 0.0
                act_t = float(np.mean(active_rets) / (act_std / math.sqrt(len(active_rets)))) if act_std > 1e-12 else 0.0
                bench_stats = {
                    "benchmark": benchmark_symbol,
                    "bench_total_return_pct": round(float((b_arr[-1] / b_arr[0]) - 1.0), 4),
                    "bench_cagr_pct": round(b_cagr, 4),
                    "bench_sharpe": round(b_ex_sharpe if rf_rate_series is not None or cash_rate_series is not None else b_raw_sharpe, 3),
                    "bench_raw_sharpe": round(b_raw_sharpe, 3),
                    "bench_excess_sharpe": round(b_ex_sharpe, 3),
                    "bench_excess_daily_t_stat": round(b_ex_t, 3),
                    "bench_max_dd_pct": round(b_dd, 4),
                    "active_cagr_pct": round(cagr - b_cagr, 4),
                    "information_ratio": round(ir, 3),
                    "active_daily_t_stat": round(act_t, 3),
                    "dd_reduction_pct": round((b_dd - max_dd) / b_dd, 4) if b_dd > 0 else 0.0,
                }

    has_rf = (cash_rate_series is not None) or (rf_rate_series is not None)
    return {
        "split_name": split_name,
        "start_time": str(timeline[0]),
        "end_time": str(timeline[-1]),
        "days": n_days,
        "rebalance_count": rebalance_count,
        "periods": n_rb,
        "total_return_pct": round(total_ret, 4),
        "cagr_pct": round(cagr, 4),
        "cash_only_cagr_pct": round(cash_only_cagr, 4),
        "excess_over_cash_cagr_pct": round(cagr - cash_only_cagr, 4),
        "ann_vol_pct": round(std_d * math.sqrt(252.0), 4),
        "sharpe": round(excess_sharpe if has_rf else raw_sharpe, 3),
        "raw_sharpe": round(raw_sharpe, 3),
        "excess_sharpe": round(excess_sharpe, 3),
        "max_drawdown_pct": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "daily_t_stat": round(daily_t, 3),
        "excess_daily_t_stat": round(excess_daily_t, 3),
        "period_t_stat": round(period_t, 3),
        "excess_period_t_stat": round(excess_period_t, 3),
        "total_cost": round(total_cost_paid, 2),
        "ann_cost_bps": round(ann_cost_bps, 2),
        "total_cash_interest": round(total_cash_interest, 2),
        "cash_interest_ann_bps": round(cash_interest_ann_bps, 2),
        "avg_cash_weight_pct": round(avg_cash_weight, 4),
        "ann_turnover_pct": round(ann_turnover, 4),
        **bench_stats,
    }
