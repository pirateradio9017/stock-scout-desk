"""Orthogonal Strategy Pods (3 US + 3 CN) & Production SSOT Enricher for Stock Scout Desk.

Design invariants:
1. Strict Non-Repainting (Causal Prefix Invariance): Evaluating bars [0..t] produces
   identical signals regardless of future bars [t+1..T].
2. Zero DataFrame Deep-Copy: Operates on 1D float64 NumPy views per symbol so a
   1,400-symbol universe runs well inside a 780M/950M VPS systemd memory cap.
3. Single Source of Truth (SSOT): Attaches immutable `strategy_pod` contracts (tactical
   badge, strategy-specific buy zone, and ExitContract with stop price, target rule, and
   time stop) identically across `run_daily_picks` and single-stock `analyze_stock`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Literal, Mapping

import numpy as np
import pandas as pd

from backend.holding_lifecycle import classify_asset_track

MarketType = Literal["US", "CN"]
TrackType = Literal["OFFENSIVE", "MEAN_REVERSION", "ETF_CORE"]
RegimeType = Literal["RISK_ON", "NEUTRAL", "RISK_OFF"]
RRGQuadrant = Literal["LEADING", "IMPROVING_CROSS", "IMPROVING", "WEAKENING", "LAGGING"]

MIN_BARS_REQUIRED = 60
EPS = 1e-9
DEFAULT_MAX_ETF_SEATS = 2

REGIME_TRACK_QUOTAS: dict[RegimeType, dict[TrackType, int]] = {
    "RISK_ON": {"OFFENSIVE": 8, "MEAN_REVERSION": 0, "ETF_CORE": 2},
    "NEUTRAL": {"OFFENSIVE": 5, "MEAN_REVERSION": 3, "ETF_CORE": 2},
    "RISK_OFF": {"OFFENSIVE": 0, "MEAN_REVERSION": 3, "ETF_CORE": 7},
}


@dataclass(frozen=True)
class ExitContract:
    """Immutable exit & invalidation contract bound to a specific tactical setup."""

    stop_price: float
    stop_rule: str
    target_rule: str
    max_hold_days: int


@dataclass(frozen=True)
class SymbolMeta:
    """Cross-sectional & event metadata normalized to [0, 100] percentile scale."""

    symbol: str
    market: MarketType
    sector: str = "UNCLASSIFIED"
    is_etf: bool = False
    is_hedge_etf: bool = False
    rs_pct_rank: float = 50.0
    liquidity_pct_rank: float = 50.0
    has_earnings_within_5d: bool = False
    has_major_unlock_or_veto: bool = False
    has_recent_catalyst: bool = False
    iopv_premium_pct: float = 0.0
    etf_share_change_10d_pct: float | None = None
    sector_breadth_ma20_pct: float | None = None
    sector_rrg_quadrant: RRGQuadrant = "LEADING"
    sector_turnover_pct_rank: float = 50.0
    is_intraday_t0: bool | None = None
    regime_state: RegimeType = "NEUTRAL"
    sentiment_level: str = "NEUTRAL"
    sentiment_crowded: bool = False
    sentiment_freeze: bool = False
    has_high_valuation_or_loss_risk: bool = False


@dataclass(frozen=True)
class PodSignal:
    """Unified output emitted by any US or CN orthogonal strategy pod."""

    symbol: str
    market: MarketType
    sector: str
    is_etf: bool
    pod_id: str
    pod_ids: tuple[str, ...]
    tactical_tag: str
    track: TrackType
    pod_score: float
    last_close: float
    buy_zone_low: float
    buy_zone_high: float
    chase_allowed: bool
    exit_contract: ExitContract
    diagnostics: Mapping[str, float | str | bool]

    @property
    def in_buy_zone(self) -> bool:
        return self.buy_zone_low <= self.last_close <= self.buy_zone_high


@dataclass(frozen=True)
class RoutingReport:
    """Complete output of the 10-seat orthogonal auction router."""

    market: MarketType
    regime: RegimeType
    selected_seats: list[PodSignal]
    etf_top_picks: list[PodSignal]
    unfilled_cash_seats: int
    vetoed_symbols: list[str]
    sector_capped_symbols: list[str]
    pod_trigger_counts: dict[str, int]


# ============================================================================
# 1. Causal Vectorized Indicator Primitives (1D NumPy, O(N) time, O(N) stack)
# ============================================================================


def extract_ohlcv_arrays(
    df: pd.DataFrame | Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts 1D float64 views without copying the parent DataFrame."""
    if isinstance(df, pd.DataFrame):
        col_map = {str(c).lower(): c for c in df.columns}
        c_key = col_map.get("close") or col_map.get("raw_close")
        if c_key is None or "open" not in col_map or "high" not in col_map or "low" not in col_map:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty, empty, empty
        v_key = col_map.get("volume") or col_map.get("amount")
        o = np.asarray(df[col_map["open"]].to_numpy(copy=False), dtype=np.float64)
        h = np.asarray(df[col_map["high"]].to_numpy(copy=False), dtype=np.float64)
        low_arr = np.asarray(df[col_map["low"]].to_numpy(copy=False), dtype=np.float64)
        c = np.asarray(df[c_key].to_numpy(copy=False), dtype=np.float64)
        v = (
            np.asarray(df[v_key].to_numpy(copy=False), dtype=np.float64)
            if v_key is not None
            else np.ones(len(c), dtype=np.float64)
        )
    else:
        o = np.asarray(df["open"], dtype=np.float64)
        h = np.asarray(df["high"], dtype=np.float64)
        low_arr = np.asarray(df["low"], dtype=np.float64)
        c = np.asarray(df["close"], dtype=np.float64)
        v = np.asarray(df["volume"], dtype=np.float64)
    return o, h, low_arr, c, v


def compute_sma(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period or period <= 0:
        return out
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out[period - 1 :] = (csum[period:] - csum[:-period]) / float(period)
    return out


def compute_ema(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or period <= 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = arr[0]
    for i in range(1, n):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder's Average True Range."""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return out
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    prev_c = close[:-1]
    tr[1:] = np.maximum.reduce([
        high[1:] - low[1:],
        np.abs(high[1:] - prev_c),
        np.abs(low[1:] - prev_c),
    ])
    out[period - 1] = float(np.mean(tr[:period]))
    alpha = 1.0 / float(period)
    for i in range(period, n):
        out[i] = alpha * tr[i] + (1.0 - alpha) * out[i - 1]
    return out


def compute_wilder_rsi(close: np.ndarray, period: int = 2) -> np.ndarray:
    """Causal Wilder RSI(period) for Connors short-horizon mean reversion."""
    n = len(close)
    out = np.full(n, 50.0, dtype=np.float64)
    if n <= period:
        return out
    delta = np.diff(close)
    gains = np.where(delta > 0.0, delta, 0.0)
    losses = np.where(delta < 0.0, -delta, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    out[period] = 100.0 if avg_loss <= EPS else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))

    alpha = 1.0 / float(period)
    for i in range(period, len(delta)):
        avg_gain = alpha * gains[i] + (1.0 - alpha) * avg_gain
        avg_loss = alpha * losses[i] + (1.0 - alpha) * avg_loss
        if avg_loss <= EPS:
            out[i + 1] = 100.0 if avg_gain > EPS else 50.0
        else:
            rs = avg_gain / avg_loss
            out[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return out


def compute_clv(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Close Location Value in [-1, 1], handling A-share one-word limit boards."""
    n = len(close)
    span = high - low
    clv = np.zeros(n, dtype=np.float64)
    valid = span > EPS
    clv[valid] = ((close[valid] - low[valid]) - (high[valid] - close[valid])) / span[valid]
    if n > 1:
        flat_idx = np.where(~valid)[0]
        for idx in flat_idx:
            if idx > 0:
                ret = close[idx] / max(close[idx - 1], EPS) - 1.0
                if ret >= 0.045:
                    clv[idx] = 1.0
                elif ret <= -0.045:
                    clv[idx] = -1.0
    return np.clip(clv, -1.0, 1.0)


def compute_anchored_vwap(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    anchor_idx: int,
) -> np.ndarray:
    """Cumulative volume-weighted typical price starting strictly at anchor_idx."""
    tp = (high[anchor_idx:] + low[anchor_idx:] + close[anchor_idx:]) / 3.0
    vol = np.maximum(volume[anchor_idx:], 0.0)
    cum_pv = np.cumsum(tp * vol)
    cum_v = np.cumsum(vol)
    return np.where(cum_v > EPS, cum_pv / np.maximum(cum_v, EPS), tp)


def compute_bollinger_bandwidth(close: np.ndarray, period: int = 20, num_std: float = 2.0) -> np.ndarray:
    """Normalized Bollinger Bandwidth: (Upper - Lower) / Middle."""
    n = len(close)
    bbw = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return bbw
    sma = compute_sma(close, period)
    windows = np.lib.stride_tricks.sliding_window_view(close, period)
    stds = np.std(windows, axis=1, ddof=0)
    bbw[period - 1 :] = (2.0 * num_std * stds) / np.maximum(sma[period - 1 :], EPS)
    return bbw


def compute_obv_slope_tstat(close: np.ndarray, volume: np.ndarray, window: int = 15) -> float:
    """OLS t-statistic of On-Balance Volume over `window` bars (scale-free accumulation proxy)."""
    if len(close) < window + 1:
        return 0.0
    c_win = close[-(window + 1) :]
    v_win = volume[-window:]
    direction = np.sign(np.diff(c_win))
    obv = np.cumsum(direction * v_win)
    x = np.arange(window, dtype=np.float64)
    x_centered = x - np.mean(x)
    y_centered = obv - np.mean(obv)
    sxx = float(np.sum(x_centered**2))
    if sxx <= EPS:
        return 0.0
    slope = float(np.sum(x_centered * y_centered)) / sxx
    resid = y_centered - slope * x_centered
    dof = max(window - 2, 1)
    se = float(np.sqrt(np.sum(resid**2) / dof / sxx))
    if se <= EPS:
        return 10.0 if slope > 0 else (-10.0 if slope < 0 else 0.0)
    return slope / se


def is_utad_distribution_bar(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> bool:
    """Detects Wyckoff UTAD / blow-off distribution bar (high effort, bearish upper-wick rejection)."""
    if len(close) < 22:
        return False
    vol_ma20 = float(np.mean(volume[-21:-1]))
    if vol_ma20 <= EPS:
        return False
    vol_ratio = float(volume[-1]) / vol_ma20
    bar_range = float(high[-1] - low[-1])
    if bar_range <= EPS:
        return False
    upper_wick_ratio = float(high[-1] - close[-1]) / bar_range
    made_20d_high = float(high[-1]) >= float(np.max(high[-21:-1])) * 0.995
    bearish_close = float(close[-1]) < float(open_[-1]) or float(close[-1]) < float(close[-2])
    return bool(made_20d_high and vol_ratio >= 2.1 and upper_wick_ratio >= 0.62 and bearish_close)


def compute_rs_line_lead_metrics(
    close: np.ndarray,
    benchmark_close: np.ndarray | None,
    lookback: int = 60,
) -> dict[str, Any]:
    """Causal Relative Strength (RS = close / benchmark) breakout & RS-leads-price detector.

    Detects institutional stealth accumulation where the RS line hits a 60-day new high BEFORE
    price itself breaks its 60-day high (classic forced institutional bidding during pullbacks/bases).
    """
    if benchmark_close is None:
        return {
            "available": False,
            "rs_new_high_60d": False,
            "price_new_high_60d": False,
            "rs_leads_price_60d": False,
            "rs_60_pct_rank": 0.0,
            "rs_line_pct_of_high": 1.0,
            "rs_line_slope_20d": 0.0,
        }
    m = min(len(close), len(benchmark_close))
    eff_lb = max(20, int(lookback))
    if m < eff_lb + 1:
        return {
            "available": False,
            "rs_new_high_60d": False,
            "price_new_high_60d": False,
            "rs_leads_price_60d": False,
            "rs_60_pct_rank": 0.0,
            "rs_line_pct_of_high": 1.0,
            "rs_line_slope_20d": 0.0,
        }
    c_al = close[-m:]
    b_al = benchmark_close[-m:]
    if np.any(b_al[-eff_lb:] <= EPS) or np.any(c_al[-eff_lb:] <= EPS):
        return {
            "available": False,
            "rs_new_high_60d": False,
            "price_new_high_60d": False,
            "rs_leads_price_60d": False,
            "rs_60_pct_rank": 0.0,
            "rs_line_pct_of_high": 1.0,
            "rs_line_slope_20d": 0.0,
        }
    rs_line = c_al / np.maximum(b_al, EPS)
    rs_win = rs_line[-eff_lb:]
    prior_rs_hi = float(np.max(rs_line[-eff_lb:-1]))
    rs_now = float(rs_line[-1])
    rs_recent_hi = float(np.max(rs_line[-3:]))
    rs_pct_of_hi = rs_now / max(prior_rs_hi, EPS)
    rs_60_pct_rank = float(np.mean(rs_win <= rs_now) * 100.0)
    rs_new_high = bool(
        rs_now >= prior_rs_hi * 0.998
        or rs_60_pct_rank >= 97.0
        or (rs_recent_hi >= prior_rs_hi * 0.999 and rs_pct_of_hi >= 0.992)
    )

    prior_px_hi = float(np.max(c_al[-eff_lb:-1]))
    px_now = float(c_al[-1])
    px_new_high = bool(px_now >= prior_px_hi * 0.998)
    rs_leads_price = bool(rs_new_high and not px_new_high)
    rs_slope_20d = float(rs_now / max(float(rs_line[-21]), EPS) - 1.0) if m >= 21 else 0.0
    return {
        "available": True,
        "rs_new_high_60d": rs_new_high,
        "price_new_high_60d": px_new_high,
        "rs_leads_price_60d": rs_leads_price,
        "rs_60_pct_rank": round(rs_60_pct_rank, 2),
        "rs_line_pct_of_high": round(rs_pct_of_hi, 4),
        "rs_line_slope_20d": round(rs_slope_20d, 4),
    }


def detect_liquidity_sweep_reclaim(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    lookback: int = 10,
) -> dict[str, Any]:
    """Detect institutional stop-run Liquidity Sweep & Reclaim/Engulfing bar (causal, non-repainting).

    Triggered when today's intraday low undercuts the prior N-day swing low (forcing stop-loss
    liquidation) yet closes decisively back above that prior low with strong intraday position (>=0.65).
    """
    n = len(close)
    lb = max(2, int(lookback))
    if n < lb + 2:
        return {
            "swept_and_reclaimed": False,
            "prior_swing_low": 0.0,
            "sweep_depth_pct": 0.0,
            "lower_wick_ratio": 0.0,
            "vol_ratio20": 0.0,
            "bullish_engulfing": False,
            "clv": 0.0,
            "close_pos": 0.0,
        }
    prior_swing_low = float(np.min(low[-(lb + 1) : -1]))
    cur_low = float(low[-1])
    cur_open = float(open_[-1])
    cur_high = float(high[-1])
    cur_close = float(close[-1])
    bar_span = max(cur_high - cur_low, 1e-6)
    close_pos = float(np.clip((cur_close - cur_low) / bar_span, 0.0, 1.0))
    clv_now = float(compute_clv(high[-2:], low[-2:], close[-2:])[-1])
    lower_wick = max(0.0, min(cur_open, cur_close) - cur_low)
    lower_wick_ratio = lower_wick / bar_span

    v_win = min(20, n - 1)
    vol_ma20 = float(np.mean(volume[-(v_win + 1) : -1]))
    vol_ratio20 = float(volume[-1]) / max(vol_ma20, EPS) if vol_ma20 > EPS else 1.0

    undercut = prior_swing_low > EPS and cur_low < prior_swing_low * 0.999
    reclaimed = cur_close > prior_swing_low
    sweep_depth_pct = ((prior_swing_low - cur_low) / max(prior_swing_low, EPS)) * 100.0 if undercut else 0.0
    prev_body_top = max(float(open_[-2]), float(close[-2]))
    bullish_engulf = bool(cur_close > cur_open and cur_close >= prev_body_top and cur_close > float(close[-2]))
    hammer_reclaim = bool(lower_wick_ratio >= 0.42 and clv_now >= 0.35)
    strong_bull_reclaim = bool(cur_close > cur_open and clv_now >= 0.45)
    upper_pos_reclaim = bool(close_pos >= 0.65)

    swept_ok = bool(
        undercut
        and reclaimed
        and (
            upper_pos_reclaim
            or (vol_ratio20 >= 1.10 and (bullish_engulf or hammer_reclaim or strong_bull_reclaim))
        )
    )
    return {
        "swept_and_reclaimed": swept_ok,
        "prior_swing_low": round(prior_swing_low, 4),
        "sweep_depth_pct": round(sweep_depth_pct, 2),
        "lower_wick_ratio": round(lower_wick_ratio, 3),
        "vol_ratio20": round(vol_ratio20, 2),
        "bullish_engulfing": bullish_engulf,
        "clv": round(clv_now, 3),
        "close_pos": round(close_pos, 3),
    }


def compute_sector_rrg_snapshot(
    sector_closes: Mapping[str, np.ndarray],
    benchmark_close: np.ndarray,
    short_win: int = 10,
    long_win: int = 40,
) -> dict[str, tuple[RRGQuadrant, float, float]]:
    """Computes Relative Rotation Graph (RS-Ratio, RS-Momentum) centered at 100."""
    results: dict[str, tuple[RRGQuadrant, float, float]] = {}
    b_len = len(benchmark_close)
    if b_len < long_win + short_win + 5:
        return results

    for sector, s_close in sector_closes.items():
        m = min(len(s_close), b_len)
        if m < long_win + short_win + 5:
            continue
        rs_raw = s_close[-m:] / np.maximum(benchmark_close[-m:], EPS)
        rs_ema = compute_ema(rs_raw, short_win)
        rs_sma_long = compute_sma(rs_ema, long_win)

        rel_dev = (rs_ema[-long_win:] - rs_sma_long[-long_win:]) / np.maximum(rs_sma_long[-long_win:], EPS)
        dev_scale = max(float(np.nanstd(rel_dev)), 0.01)
        rs_ratio = 100.0 + (float(rel_dev[-1]) / dev_scale) * 2.0

        rs_roc_series = rs_ema[short_win:] / np.maximum(rs_ema[:-short_win], EPS) - 1.0
        roc_scale = max(float(np.nanstd(rs_roc_series[-long_win:])), 0.008)
        rs_momentum = 100.0 + (float(rs_roc_series[-1]) / roc_scale) * 2.0

        if rs_ratio >= 100.0 and rs_momentum >= 100.0:
            quad: RRGQuadrant = "LEADING"
        elif rs_ratio >= 98.2 and rs_momentum >= 100.8:
            quad = "IMPROVING_CROSS"
        elif rs_ratio < 100.0 and rs_momentum >= 100.0:
            quad = "IMPROVING"
        elif rs_ratio >= 100.0 and rs_momentum < 100.0:
            quad = "WEAKENING"
        else:
            quad = "LAGGING"
        results[sector] = (quad, round(rs_ratio, 2), round(rs_momentum, 2))
    return results


def build_sector_rrg_map_from_frames(
    frames: Mapping[str, pd.DataFrame],
    etf_symbols: Iterable[str],
    bench_sym: str,
    *,
    short_win: int = 10,
    long_win: int = 40,
) -> dict[str, dict[str, Any]]:
    """Adapter computing date-aligned sector ETF RRG dicts via `compute_sector_rrg_snapshot`.

    Preserves `pod_quadrant` (including `IMPROVING_CROSS`) for Strategy Pods while keeping
    `quadrant` 4-state compatible (`IMPROVING` for `IMPROVING_CROSS`) for legacy playbook scoring.
    """
    bench_df = frames.get(bench_sym)
    if bench_df is None or bench_df.empty or "close" not in bench_df.columns:
        return {}
    min_len = long_win + short_win + 5
    if len(bench_df) < min_len:
        return {}

    has_bench_dates = "date_str" in bench_df.columns
    if has_bench_dates:
        bench_ser = pd.to_numeric(
            bench_df.drop_duplicates(subset=["date_str"], keep="last").set_index("date_str")["close"],
            errors="coerce",
        ).dropna()
    else:
        bench_ser = pd.to_numeric(bench_df["close"], errors="coerce").dropna()
    if len(bench_ser) < min_len:
        return {}

    bench_arr = bench_ser.to_numpy(dtype=np.float64, copy=False)
    bench_idx = bench_ser.index
    same_grid_closes: dict[str, np.ndarray] = {}
    custom_aligned: list[tuple[str, np.ndarray, np.ndarray]] = []

    for raw_sym in etf_symbols:
        etf_sym = str(raw_sym or "").strip().upper()
        if not etf_sym or etf_sym == bench_sym:
            continue
        ef = frames.get(etf_sym)
        if ef is None or ef.empty or "close" not in ef.columns or len(ef) < min_len:
            continue
        if has_bench_dates and "date_str" in ef.columns:
            ef_ser = pd.to_numeric(
                ef.drop_duplicates(subset=["date_str"], keep="last").set_index("date_str")["close"],
                errors="coerce",
            ).dropna()
            m = min(len(ef_ser), len(bench_ser))
            if m >= min_len and ef_ser.index[-m:].equals(bench_idx[-m:]):
                same_grid_closes[etf_sym] = ef_ser.to_numpy(dtype=np.float64, copy=False)[-m:]
            else:
                s_al, b_al = ef_ser.align(bench_ser, join="inner")
                if len(s_al) >= min_len:
                    custom_aligned.append(
                        (
                            etf_sym,
                            s_al.to_numpy(dtype=np.float64, copy=False),
                            b_al.to_numpy(dtype=np.float64, copy=False),
                        )
                    )
        else:
            ef_arr = pd.to_numeric(ef["close"], errors="coerce").dropna().to_numpy(dtype=np.float64, copy=False)
            if len(ef_arr) >= min_len:
                same_grid_closes[etf_sym] = ef_arr

    out: dict[str, dict[str, Any]] = {}
    if same_grid_closes:
        snap_batch = compute_sector_rrg_snapshot(
            same_grid_closes,
            bench_arr,
            short_win=short_win,
            long_win=long_win,
        )
        for k_sym, (p_quad, r_rat, r_mom) in snap_batch.items():
            compat_q = "IMPROVING" if p_quad == "IMPROVING_CROSS" else p_quad
            out[k_sym] = {
                "quadrant": compat_q,
                "pod_quadrant": p_quad,
                "rs_ratio": r_rat,
                "rs_momentum": r_mom,
            }

    for k_sym, s_arr, b_arr in custom_aligned:
        snap_one = compute_sector_rrg_snapshot(
            {k_sym: s_arr},
            b_arr,
            short_win=short_win,
            long_win=long_win,
        )
        if k_sym in snap_one:
            p_quad, r_rat, r_mom = snap_one[k_sym]
            compat_q = "IMPROVING" if p_quad == "IMPROVING_CROSS" else p_quad
            out[k_sym] = {
                "quadrant": compat_q,
                "pod_quadrant": p_quad,
                "rs_ratio": r_rat,
                "rs_momentum": r_mom,
            }
    return out


# ============================================================================
# 2. US Orthogonal Strategy Pods (3 Pods)
# ============================================================================


def eval_us_pead_avwap(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
) -> PodSignal | None:
    """US-1: Gap/Surge Catalyst ([2..12]d, >=4.5% ret or >=2% bullish gap, >=1.8x MA20 vol) + Anchored VWAP Pullback Stabilization."""
    n = len(close)
    if n < MIN_BARS_REQUIRED or meta.is_etf:
        return None
    if is_utad_distribution_bar(open_, high, low, close, volume):
        return None

    clv = compute_clv(high, low, close)
    ema20 = compute_ema(close, 20)

    best_anchor: int | None = None
    best_vol_mult = 0.0
    best_gap_pct = 0.0

    max_lookback = min(12, n - 21)
    for k in range(2, max_lookback + 1):
        t0 = n - 1 - k
        prev_c = float(close[t0 - 1])
        if prev_c <= EPS:
            continue
        gap_pct = float(open_[t0]) / prev_c - 1.0
        day_ret = float(close[t0]) / prev_c - 1.0
        vol_base = float(np.mean(volume[t0 - 20 : t0]))
        if vol_base <= EPS:
            continue
        vol_mult = float(volume[t0]) / vol_base
        bull_gap = gap_pct >= 0.02 and float(close[t0]) > float(open_[t0])
        strong_surge = day_ret >= 0.045 and float(close[t0]) >= float(open_[t0]) * 0.995
        if (strong_surge or bull_gap) and vol_mult >= 1.80 and float(clv[t0]) >= 0.10:
            if vol_mult > best_vol_mult:
                best_vol_mult = vol_mult
                best_gap_pct = float(gap_pct)
                best_anchor = t0

    if best_anchor is None:
        return None

    t0 = best_anchor
    avwap_series = compute_anchored_vwap(high, low, close, volume, t0)
    avwap_now = float(avwap_series[-1])
    last_c = float(close[-1])
    stop_floor = min(float(low[t0]), avwap_now * 0.97)
    if float(np.min(close[t0 + 1 :])) < stop_floor * 0.995:
        return None

    dist_to_avwap = last_c / max(avwap_now, EPS) - 1.0
    if not (-0.015 <= dist_to_avwap <= 0.035):
        return None

    recent_vol2 = float(np.mean(volume[-2:]))
    vol_contraction = recent_vol2 / max(float(volume[t0]), EPS)
    if vol_contraction > 0.65:
        return None

    # Pullback stabilization bar: bullish close OR close in upper half of intraday range (>= 0.50); reject heavy bear dump
    bar_span = max(float(high[-1] - low[-1]), 1e-6)
    close_pos = (last_c - float(low[-1])) / bar_span
    cur_bar_bear_dump = bool(
        last_c < float(open_[-1]) * 0.992
        and float(clv[-1]) < -0.25
        and float(volume[-1]) > recent_vol2 * 1.15
    )
    if cur_bar_bear_dump:
        return None
    stabilized_bar = bool(last_c >= float(open_[-1]) or close_pos >= 0.50)
    if not stabilized_bar:
        return None

    # Institutional AVWAP defense fingerprint: pulled back to kiss AVWAP and held on closing basis
    post_lows = low[t0 + 1 :]
    post_closes = close[t0 + 1 :]
    avwap_post = avwap_series[1:]
    avwap_retest_held = bool(
        len(post_lows) >= 2
        and np.any(post_lows <= avwap_post * 1.018)
        and np.all(post_closes >= avwap_post * 0.980)
    )

    tightness_score = max(0.0, 1.0 - abs(dist_to_avwap) / 0.035) * 28.0
    vol_score = min(28.0, (best_vol_mult / 5.0) * 28.0)
    rs_score = (np.clip(meta.rs_pct_rank, 0.0, 100.0) / 100.0) * 38.0
    defense_bonus = 6.0 if avwap_retest_held else 0.0
    score = round(float(np.clip(tightness_score + vol_score + rs_score + defense_bonus, 55.0, 100.0)), 2)

    stop_px = round(stop_floor, 4)
    return PodSignal(
        symbol=meta.symbol,
        market="US",
        sector=meta.sector,
        is_etf=False,
        pod_id="US_PEAD_AVWAP",
        pod_ids=("US_PEAD_AVWAP",),
        tactical_tag="跳空AVWAP回踩企稳" if avwap_retest_held else "财报漂移窄旗形",
        track="OFFENSIVE",
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=round(avwap_now * 0.985, 4),
        buy_zone_high=round(max(avwap_now * 1.035, last_c * 1.005), 4),
        chase_allowed=bool(dist_to_avwap <= 0.035),
        exit_contract=ExitContract(
            stop_price=stop_px,
            stop_rule="跌破催化日最低价或锚定AVWAP(-3%)",
            target_rule="沿EMA20移动止盈，下次财报前3日锁定半仓",
            max_hold_days=25,
        ),
        diagnostics={
            "anchor_bars_ago": int(n - 1 - t0),
            "gap_pct": round(best_gap_pct * 100.0, 2),
            "gap_vol_mult": round(best_vol_mult, 2),
            "vol_contraction": round(vol_contraction, 3),
            "avwap": round(avwap_now, 4),
            "avwap_retest_held": avwap_retest_held,
            "close_pos": round(close_pos, 3),
            "ema20": round(float(ema20[-1]), 4),
        },
    )


def eval_us_vcp_pivot(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
    benchmark_close: np.ndarray | None = None,
) -> PodSignal | None:
    """US-2: RS-Line 60D >=97% Percentile New High Leading Price + VCP Volatility Contraction (ATR5/ATR20 <= 0.78)."""
    n = len(close)
    if n < 70 or meta.is_etf or meta.rs_pct_rank < 78.0:
        return None
    if is_utad_distribution_bar(open_, high, low, close, volume):
        return None

    last_c = float(close[-1])
    ma50 = compute_sma(close, 50)
    if n >= 200:
        ma150 = compute_sma(close, 150)
        ma200 = compute_sma(close, 200)
        trend_ok = (
            last_c > ma50[-1] > ma150[-1] > ma200[-1]
            and ma200[-1] >= ma200[-20]
        )
    elif n >= 120:
        ma100 = compute_sma(close, 100)
        trend_ok = last_c > ma50[-1] > ma100[-1] and ma50[-1] > ma50[-15]
    else:
        ma20 = compute_sma(close, 20)
        trend_ok = bool(
            np.isfinite(ma20[-1])
            and np.isfinite(ma50[-1])
            and last_c > ma20[-1] > ma50[-1]
            and ma50[-1] >= ma50[-10]
        )
    if not trend_ok:
        return None

    high_52w = float(np.max(high[-min(n, 252) :]))
    if last_c < 0.85 * high_52w:
        return None
    high_60d = float(np.max(high[-min(n, 60) :]))
    dist_60d_hi = last_c / max(high_60d, EPS) - 1.0
    in_60d_pivot_band = bool(-0.08 <= dist_60d_hi <= 0.025)

    rs_lead = compute_rs_line_lead_metrics(close, benchmark_close, lookback=60)
    if rs_lead["available"]:
        if (not rs_lead["rs_new_high_60d"]) and float(rs_lead["rs_60_pct_rank"]) < 88.0:
            return None

    # Reject heavy-volume long bearish breakdown bars in trailing 10 days
    vol_ma20 = float(np.mean(volume[-21:-1]))
    if vol_ma20 <= EPS:
        return None
    for idx_chk in range(max(1, n - 11), n - 1):
        bar_r = float(close[idx_chk]) / max(float(close[idx_chk - 1]), EPS) - 1.0
        if bar_r <= -0.035 and float(close[idx_chk]) < float(open_[idx_chk]) and float(volume[idx_chk]) >= 1.60 * vol_ma20:
            return None

    atr5 = compute_atr(high, low, close, period=5)
    atr20 = compute_atr(high, low, close, period=20)
    atr5_to_atr20 = (
        float(atr5[-1]) / max(float(atr20[-1]), EPS)
        if (np.isfinite(atr5[-1]) and np.isfinite(atr20[-1]) and float(atr20[-1]) > EPS)
        else 1.0
    )
    atr_ratio_contracted = bool(atr5_to_atr20 <= 0.86 and in_60d_pivot_band)

    def _seg_depth(h_seg: np.ndarray, l_seg: np.ndarray) -> float:
        pk = float(np.max(h_seg))
        return (pk - float(np.min(l_seg))) / max(pk, EPS)

    d1 = _seg_depth(high[-60:-40], low[-60:-40])
    d2 = _seg_depth(high[-40:-20], low[-40:-20])
    d3 = _seg_depth(high[-20:], low[-20:])

    atr10 = compute_atr(high, low, close, period=10)
    atr_pct = atr10[-min(n, 120) :] / np.maximum(close[-min(n, 120) :], EPS)
    valid_atr = atr_pct[~np.isnan(atr_pct)]
    atr_rank = float(np.mean(valid_atr <= valid_atr[-1])) * 100.0 if len(valid_atr) >= 20 else 50.0

    strict_3wave = (d1 > d2 > d3) and (d3 <= 0.12)
    compressed_2wave = (d3 <= 0.105) and (d3 < d1 * 0.70) and (atr_rank <= 30.0)
    rs_lead_vcp = bool(
        (rs_lead["rs_leads_price_60d"] or float(rs_lead["rs_60_pct_rank"]) >= 97.0)
        and d3 <= 0.125
        and d3 < d1 * 0.85
        and atr_rank <= 42.0
    )
    if not (strict_3wave or compressed_2wave or rs_lead_vcp or atr_ratio_contracted):
        return None

    clv = compute_clv(high, low, close)
    bull_pivot_bar = bool(
        last_c > float(close[-2])
        and float(clv[-1]) >= 0.20
        and (
            last_c > float(open_[-1])
            or (last_c >= float(open_[-1]) * 0.996 and last_c > float(close[-2]) * 1.004)
        )
    )
    if not bull_pivot_bar:
        return None

    ema10 = compute_ema(close, 10)
    ema20 = compute_ema(close, 20)
    near_ma = min(abs(float(low[-1]) - float(ema10[-1])), abs(float(low[-1]) - float(ema20[-1]))) / last_c
    breaks_short_pivot = last_c >= float(np.max(high[-11:-1])) * 0.995
    if (
        near_ma > 0.024
        and not (rs_lead["rs_leads_price_60d"] and breaks_short_pivot)
        and not atr_ratio_contracted
    ) or last_c < float(ema10[-1]):
        return None

    vol_ratio20 = float(volume[-1]) / max(vol_ma20, EPS)
    prior_3d_vol = float(np.mean(volume[-4:-1])) if n >= 5 else vol_ma20
    vcp_dryup_inflection = bool(
        atr5_to_atr20 <= 0.82
        and in_60d_pivot_band
        and prior_3d_vol <= 0.92 * vol_ma20
        and float(volume[-1]) >= prior_3d_vol * 1.02
        and vol_ratio20 >= 0.72
    )
    if vol_ratio20 < 1.05 and not vcp_dryup_inflection:
        return None

    prior_closes = close[-12:-1]
    prior_vols = volume[-11:-1]
    down_mask = np.diff(prior_closes) < 0.0
    if np.any(down_mask):
        max_down_vol = float(np.max(prior_vols[down_mask]))
        if float(volume[-1]) <= max_down_vol and not vcp_dryup_inflection:
            return None
        vol_ratio = max(float(volume[-1]) / max(max_down_vol, EPS), float(volume[-1]) / max(prior_3d_vol, EPS))
    else:
        avg_vol10 = float(np.mean(prior_vols))
        if float(volume[-1]) <= 1.15 * avg_vol10 and not vcp_dryup_inflection:
            return None
        vol_ratio = float(volume[-1]) / max(avg_vol10, EPS)

    contraction_quality = max(0.0, (0.12 - d3) / 0.12) * 28.0
    vol_score = min(24.0, (vol_ratio - 1.0) * 24.0)
    rs_score = (np.clip(meta.rs_pct_rank, 0.0, 100.0) / 100.0) * 42.0
    rs_lead_bonus = 8.0 if rs_lead["rs_leads_price_60d"] else (4.0 if rs_lead["rs_new_high_60d"] else 0.0)
    score = round(float(np.clip(contraction_quality + vol_score + rs_score + rs_lead_bonus, 60.0, 100.0)), 2)

    stop_px = round(min(float(low[-1]), float(ema20[-1])) * 0.99, 4)
    return PodSignal(
        symbol=meta.symbol,
        market="US",
        sector=meta.sector,
        is_etf=False,
        pod_id="US_VCP_PIVOT",
        pod_ids=("US_VCP_PIVOT",),
        tactical_tag="RS领先·VCP支点" if (rs_lead["rs_leads_price_60d"] or rs_lead["rs_60_pct_rank"] >= 95.0) else "VCP口袋支点",
        track="OFFENSIVE",
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=round(min(float(ema10[-1]), last_c * 0.99), 4),
        buy_zone_high=round(last_c * 1.018, 4),
        chase_allowed=False,
        exit_contract=ExitContract(
            stop_price=stop_px,
            stop_rule="跌破口袋支点阳线最低价与EMA20(-1%)",
            target_rule="突破箱体前高后沿EMA20移动止盈",
            max_hold_days=30,
        ),
        diagnostics={
            "d1_d2_d3": f"{d1:.3f}>{d2:.3f}>{d3:.3f}",
            "atr_pct_rank": round(atr_rank, 1),
            "atr5_to_atr20": round(atr5_to_atr20, 3),
            "dist_60d_high_pct": round(dist_60d_hi * 100.0, 2),
            "vol_ratio20": round(vol_ratio20, 2),
            "pivot_vol_ratio": round(vol_ratio, 2),
            "rs_60_pct_rank": float(rs_lead["rs_60_pct_rank"]),
            "rs_new_high_60d": bool(rs_lead["rs_new_high_60d"]),
            "rs_leads_price_60d": bool(rs_lead["rs_leads_price_60d"]),
            "rs_line_pct_of_high": float(rs_lead["rs_line_pct_of_high"]),
        },
    )


def eval_us_connors_mr(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
) -> PodSignal | None:
    """US-3: Bull-Trend (MA50>MA150 / MA20>MA60) Liquidity Sweep Reclaim + RSI(2) <= 20 Reversal."""
    n = len(close)
    if n < 65 or meta.is_hedge_etf:
        return None
    if not (meta.is_etf or meta.liquidity_pct_rank >= 50.0):
        return None

    last_c = float(close[-1])
    if n >= 150:
        ma50 = compute_sma(close, 50)
        ma150 = compute_sma(close, 150)
        trend_ok = bool(np.isfinite(ma50[-1]) and np.isfinite(ma150[-1]) and float(ma50[-1]) > float(ma150[-1]))
        if n >= 200:
            trend_ma = compute_sma(close, 200)
            trend_ma_now = float(trend_ma[-1])
            trend_label = "MA200"
            connors_trend_ok = bool(trend_ok and np.isfinite(trend_ma_now) and last_c > trend_ma_now)
        else:
            trend_ma_now = float(ma150[-1])
            trend_label = "MA150"
            connors_trend_ok = False
    else:
        ma20 = compute_sma(close, 20)
        ma60 = compute_sma(close, 60)
        trend_ok = bool(
            np.isfinite(ma20[-1])
            and np.isfinite(ma60[-1])
            and np.isfinite(ma60[-5])
            and float(ma20[-1]) > float(ma60[-1])
            and float(ma60[-1]) > float(ma60[-5])
        )
        trend_ma_now = float(ma60[-1]) if np.isfinite(ma60[-1]) else 0.0
        trend_label = "MA60"
        connors_trend_ok = False

    if not trend_ok:
        return None

    rsi2 = compute_wilder_rsi(close, period=2)
    rsi2_now = float(rsi2[-1])
    rsi2_prev = float(rsi2[-2]) if n >= 2 else rsi2_now
    rsi2_min2 = min(rsi2_now, rsi2_prev)
    ema20 = compute_ema(close, 20)
    atr14 = compute_atr(high, low, close, period=14)
    if np.isnan(atr14[-1]) or float(atr14[-1]) <= EPS:
        return None
    atr_now = float(atr14[-1])

    three_down = bool(close[-1] < close[-2] < close[-3] < close[-4])
    atr_stretch = (float(ema20[-1]) - last_c) / atr_now
    connors_panic_hit = bool(
        n >= 200
        and connors_trend_ok
        and (meta.is_etf or meta.liquidity_pct_rank >= 80.0)
        and rsi2_now < 10.0
        and (three_down or atr_stretch >= 2.0)
    )

    sweep_info = detect_liquidity_sweep_reclaim(open_, high, low, close, volume, lookback=10)
    sweep_rsi_hit = bool(
        sweep_info["swept_and_reclaimed"]
        and float(sweep_info["close_pos"]) >= 0.65
        and rsi2_min2 <= 20.0
    )

    if not (connors_panic_hit or sweep_rsi_hit):
        return None

    oversold_intensity = max(0.0, (20.0 - rsi2_min2) / 20.0) * 42.0 if sweep_rsi_hit else (10.0 - rsi2_now) / 10.0 * 50.0
    sweep_bonus = 22.0 if sweep_rsi_hit else 0.0
    stretch_bonus = min(26.0, max(0.0, atr_stretch - 1.2) * 14.0)
    liq_bonus = (meta.liquidity_pct_rank / 100.0) * 18.0
    score = round(float(np.clip(oversold_intensity + sweep_bonus + stretch_bonus + liq_bonus + 14.0, 58.0, 99.0)), 2)

    track: TrackType = "ETF_CORE" if meta.is_etf else "MEAN_REVERSION"
    if sweep_rsi_hit:
        stop_px = round(float(low[-1]) * 0.992, 4)
        stop_rule = f"跌破扫损反包最低点下方0.8%({stop_px:.2f})即刻紧止损，或连续2日收于{trend_label}下方"
        tag_lbl = "扫损反包·RSI2回归"
    else:
        stop_px = round(last_c - 1.8 * atr_now, 4)
        stop_rule = f"继续下杀破1.8倍ATR硬止损，或连续2日收于{trend_label}下方"
        tag_lbl = "慢牛恐慌反抽"

    return PodSignal(
        symbol=meta.symbol,
        market="US",
        sector="BROAD_ETF" if (meta.is_etf and meta.sector == "BROAD_ETF") else meta.sector,
        is_etf=meta.is_etf,
        pod_id="US_CONNORS_MR",
        pod_ids=("US_CONNORS_MR",),
        tactical_tag=tag_lbl,
        track=track,
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=round(last_c * 0.985, 4),
        buy_zone_high=round(last_c * 1.008 if sweep_rsi_hit else last_c * 1.005, 4),
        chase_allowed=False,
        exit_contract=ExitContract(
            stop_price=stop_px,
            stop_rule=stop_rule,
            target_rule="收盘价重新站回MA5当日即刻止盈（短平快）",
            max_hold_days=7,
        ),
        diagnostics={
            "rsi2": round(rsi2_now, 2),
            "rsi2_prev": round(rsi2_prev, 2),
            "atr_stretch": round(atr_stretch, 2),
            "ma200": round(trend_ma_now, 4),
            "liquidity_sweep_reclaim": bool(sweep_rsi_hit),
            "close_pos": float(sweep_info["close_pos"]),
            "swept_prior_low": float(sweep_info["prior_swing_low"]),
            "sweep_vol_ratio20": float(sweep_info["vol_ratio20"]),
        },
    )


# ============================================================================
# 3. CN (A-Share) Orthogonal Strategy Pods (3 Equity Pods + ETF Pods)
# ============================================================================


def eval_cn_leader_first_yin(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
) -> PodSignal | None:
    """CN-1: Warmup/Uptrend RRG Leader First-Yin Pullback & Divergence-to-Consensus (auto-frozen in overheat)."""
    n = len(close)
    if n < MIN_BARS_REQUIRED or meta.is_etf:
        return None
    overheat_active = bool(meta.sentiment_crowded or str(meta.sentiment_level or "").upper() == "OVERHEAT")
    if overheat_active or meta.sentiment_freeze:
        return None
    rrg_ok = meta.sector_rrg_quadrant in ("LEADING", "IMPROVING_CROSS", "IMPROVING") or (
        meta.rs_pct_rank >= 82.0 and meta.sector_rrg_quadrant != "LAGGING"
    )
    if not rrg_ok:
        return None
    if meta.sector_turnover_pct_rank > 92.0:
        return None
    if is_utad_distribution_bar(open_, high, low, close, volume):
        return None

    min_rs_liq = 72.0
    if meta.liquidity_pct_rank < min_rs_liq or meta.rs_pct_rank < min_rs_liq:
        return None

    last_c = float(close[-1])
    clv = compute_clv(high, low, close)
    ma10 = compute_sma(close, 10)
    day_change = last_c / max(float(close[-2]), EPS) - 1.0

    # --- Mode A: First-Yin / Controlled 1~3d Volume-Contracted Pullback ('主线中军首阴') ---
    is_pullback_bar = (last_c < float(open_[-1])) or (last_c < float(close[-2]))
    if is_pullback_bar and clv[-1] >= -0.40 and day_change > -0.065:
        anchor_t0: int | None = None
        for k in range(1, 5):
            t0 = n - 1 - k
            if t0 < 21:
                continue
            ret_t0 = close[t0] / max(close[t0 - 1], EPS) - 1.0
            vol_ma20 = float(np.mean(volume[t0 - 20 : t0]))
            if vol_ma20 <= EPS:
                continue
            vol_mult = float(volume[t0]) / vol_ma20
            prior_20d_high = float(np.max(high[t0 - 20 : t0]))
            if ret_t0 >= 0.048 and vol_mult >= 1.50 and close[t0] >= prior_20d_high * 0.97:
                yin_cnt = sum(
                    1 for j in range(t0 + 1, n)
                    if (close[j] < open_[j] or close[j] < close[j - 1])
                )
                heavy_prior_dump = any(
                    (close[j] / max(close[j - 1], EPS) - 1.0 <= -0.055 or volume[j] > volume[t0] * 0.85)
                    and (close[j] < open_[j] or close[j] < close[j - 1])
                    for j in range(t0 + 1, n - 1)
                )
                if 1 <= yin_cnt <= 2 and not heavy_prior_dump:
                    anchor_t0 = t0
                    break

        if anchor_t0 is not None:
            t0 = anchor_t0
            vol_ratio_vs_t0 = float(volume[-1]) / max(float(volume[t0]), EPS)
            avwap_now = float(compute_anchored_vwap(high, low, close, volume, t0)[-1])
            midpoint_t0 = 0.5 * float(open_[t0] + close[t0])
            support_floor = min(midpoint_t0, avwap_now * 0.992)
            post_min_low = float(np.min(low[t0 + 1 :]))
            if vol_ratio_vs_t0 <= 0.75 and last_c >= support_floor and post_min_low >= float(low[t0]) * 0.995:
                shrink_bonus = max(0.0, (0.75 - vol_ratio_vs_t0) / 0.75) * 25.0
                rrg_bonus = 15.0 if meta.sector_rrg_quadrant == "IMPROVING_CROSS" else (10.0 if meta.sector_rrg_quadrant == "LEADING" else 7.0)
                rs_liq_score = (0.5 * meta.rs_pct_rank + 0.5 * meta.liquidity_pct_rank) * 0.60
                score = round(float(np.clip(shrink_bonus + rrg_bonus + rs_liq_score, 62.0, 100.0)), 2)
                return PodSignal(
                    symbol=meta.symbol,
                    market="CN",
                    sector=meta.sector,
                    is_etf=False,
                    pod_id="CN_LEADER_FIRST_YIN",
                    pod_ids=("CN_LEADER_FIRST_YIN",),
                    tactical_tag="主线中军首阴",
                    track="OFFENSIVE",
                    pod_score=score,
                    last_close=round(last_c, 4),
                    buy_zone_low=round(min(avwap_now, last_c * 0.99), 4),
                    buy_zone_high=round(last_c * 1.012, 4),
                    chase_allowed=False,
                    exit_contract=ExitContract(
                        stop_price=round(float(low[t0]) * 0.99, 4),
                        stop_rule="跌破倍量启动阳线最低价，或板块单日炸板率超40%退潮",
                        target_rule="反包前高分批止盈，余仓沿EMA10趋势持有",
                        max_hold_days=12,
                    ),
                    diagnostics={
                        "mode": "FIRST_YIN_PULLBACK",
                        "launch_bars_ago": int(n - 1 - t0),
                        "yin_vol_vs_launch": round(vol_ratio_vs_t0, 2),
                        "avwap": round(avwap_now, 4),
                        "overheat_chase_frozen": False,
                    },
                )

    # --- Mode B (Phase 3B): Low-Volume Divergence-to-Consensus Reclaim ('主线分歧转一致') ---
    if not (last_c > float(open_[-1]) and 0.010 <= day_change <= 0.115 and float(clv[-1]) >= 0.30):
        return None
    prev_was_yin = bool(float(close[-2]) < float(open_[-2]) or float(close[-2]) < float(close[-3]))
    if not prev_was_yin:
        return None
    prev_typ = (float(high[-2]) + float(low[-2]) + float(close[-2])) / 3.0
    reclaimed_yin = last_c >= min(float(open_[-2]), prev_typ) * 0.998
    if not reclaimed_yin:
        return None

    anchor_d2c: int | None = None
    for k in range(2, 6):
        t0 = n - 1 - k
        if t0 < 21:
            continue
        ret_t0 = float(close[t0]) / max(float(close[t0 - 1]), EPS) - 1.0
        vol_ma20 = float(np.mean(volume[t0 - 20 : t0]))
        if vol_ma20 <= EPS:
            continue
        vol_mult = float(volume[t0]) / vol_ma20
        prior_20d_high = float(np.max(high[t0 - 20 : t0]))
        if ret_t0 >= 0.048 and vol_mult >= 1.50 and float(close[t0]) >= prior_20d_high * 0.97:
            launch_body_bottom = min(float(open_[t0]), float(close[t0]))
            pb_lows = low[t0 + 1 : n - 1]
            pb_vols = volume[t0 + 1 : n - 1]
            if len(pb_lows) < 1 or len(pb_lows) > 3:
                continue
            held_body = float(np.min(pb_lows)) >= min(float(low[t0]), launch_body_bottom) * 0.992
            held_ma10 = (not np.isfinite(ma10[-2])) or (float(np.min(pb_lows)) >= float(ma10[-2]) * 0.980)
            pb_vol_shrunk = float(np.mean(pb_vols)) <= float(volume[t0]) * 0.75 and float(volume[-2]) <= float(volume[t0]) * 0.78
            if held_body and held_ma10 and pb_vol_shrunk and float(low[-1]) >= float(low[t0]) * 0.995:
                anchor_d2c = t0
                break
    if anchor_d2c is None:
        return None

    t0 = anchor_d2c
    yin_vol_ratio = float(np.mean(volume[t0 + 1 : n - 1])) / max(float(volume[t0]), EPS)
    turn_vol_ratio = float(volume[-1]) / max(float(volume[t0]), EPS)
    if not (0.50 <= turn_vol_ratio <= 1.45):
        return None
    avwap_now = float(compute_anchored_vwap(high, low, close, volume, t0)[-1])
    if last_c < avwap_now * 0.995:
        return None

    rrg_bonus = 15.0 if meta.sector_rrg_quadrant == "IMPROVING_CROSS" else (11.0 if meta.sector_rrg_quadrant == "LEADING" else 7.0)
    reclaim_bonus = min(22.0, float(clv[-1]) * 14.0 + max(0.0, 0.70 - yin_vol_ratio) * 20.0)
    rs_liq_score = (0.5 * meta.rs_pct_rank + 0.5 * meta.liquidity_pct_rank) * 0.62
    score = round(float(np.clip(reclaim_bonus + rrg_bonus + rs_liq_score, 64.0, 100.0)), 2)

    return PodSignal(
        symbol=meta.symbol,
        market="CN",
        sector=meta.sector,
        is_etf=False,
        pod_id="CN_LEADER_FIRST_YIN",
        pod_ids=("CN_LEADER_FIRST_YIN",),
        tactical_tag="主线分歧转一致",
        track="OFFENSIVE",
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=round(min(avwap_now, float(open_[-1])), 4),
        buy_zone_high=round(last_c * 1.015, 4),
        chase_allowed=bool(day_change <= 0.055),
        exit_contract=ExitContract(
            stop_price=round(min(float(low[-2]), float(low[t0])) * 0.99, 4),
            stop_rule="跌破分歧日/启动阳线低点(-1%)，或板块炸板退潮即刻退出",
            target_rule="突破前高后沿EMA10趋势持有，高位放巨量滞涨分批止盈",
            max_hold_days=12,
        ),
        diagnostics={
            "mode": "DIVERGENCE_TO_CONSENSUS",
            "launch_bars_ago": int(n - 1 - t0),
            "yin_vol_vs_launch": round(yin_vol_ratio, 2),
            "turn_vol_vs_launch": round(turn_vol_ratio, 2),
            "avwap": round(avwap_now, 4),
            "overheat_chase_frozen": False,
        },
    )


def eval_cn_freeze_survivor(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
    benchmark_close: np.ndarray | None = None,
) -> PodSignal | None:
    """CN-2B (Phase 3B): Sentiment Freeze / RISK_OFF High-Elasticity (20d avg amplitude >= 2.8%) Resilient Rebound.

    Breaks pure slow-bank inertia during defensive regimes by hard-filtering `< 2.8%` 20d avg amplitude
    dead-water banks/utilities and selecting liquid elastic survivors showing relative alpha or
    volume-backed rebound above 60d structural support.
    """
    n = len(close)
    if n < MIN_BARS_REQUIRED or meta.is_etf:
        return None
    if meta.liquidity_pct_rank < 60.0:
        return None
    if is_utad_distribution_bar(open_, high, low, close, volume):
        return None

    bench_ret_5d: float | None = None
    bench_ret_10d: float | None = None
    if benchmark_close is not None and len(benchmark_close) >= 11:
        b_now = float(benchmark_close[-1])
        b_5 = float(benchmark_close[-6])
        b_10 = float(benchmark_close[-11])
        if b_now > EPS and b_5 > EPS and b_10 > EPS:
            bench_ret_5d = (b_now / b_5 - 1.0) * 100.0
            bench_ret_10d = (b_now / b_10 - 1.0) * 100.0

    sent_lvl = str(meta.sentiment_level or "NEUTRAL").upper()
    strict_defensive_env = bool(
        meta.sentiment_freeze
        or sent_lvl in {"FREEZE", "COLD"}
        or meta.regime_state == "RISK_OFF"
        or (bench_ret_5d is not None and bench_ret_5d <= -1.5)
        or (bench_ret_10d is not None and bench_ret_10d <= -2.5)
    )
    mild_defensive_pullback = bool(
        not meta.sentiment_crowded
        and sent_lvl != "OVERHEAT"
        and ((bench_ret_10d is not None and bench_ret_10d <= -2.0) or (bench_ret_5d is not None and bench_ret_5d <= -1.1))
        and meta.rs_pct_rank >= 82.0
        and meta.liquidity_pct_rank >= 75.0
    )
    if not (strict_defensive_env or mild_defensive_pullback):
        return None

    last_c = float(close[-1])
    win60 = min(n, 60)
    hi60 = float(np.max(high[-win60:]))
    lo60 = float(np.min(low[-win60:]))
    price_pos_60d = (last_c - lo60) / max(hi60 - lo60, EPS)
    range_60d_pct = (hi60 - lo60) / max(lo60, EPS) * 100.0
    ret_60d_pct = (last_c / max(float(close[-min(n, 61)]), EPS) - 1.0) * 100.0
    is_true_freeze_or_risk_off = bool(
        meta.sentiment_freeze
        or sent_lvl in {"FREEZE", "COLD"}
        or meta.regime_state == "RISK_OFF"
    )
    # High-altitude & momentum-exhaustion guard: block >+42% 60d run-ups, non-freeze pos60 > 0.85,
    # or high-pos (>0.85) wide-swing / high-valuation speculative flyers from masquerading as freeze survivors.
    if ret_60d_pct > 42.0:
        return None
    if (not is_true_freeze_or_risk_off) and price_pos_60d > 0.85:
        return None
    if price_pos_60d > 0.85 and (
        ret_60d_pct > 35.0
        or range_60d_pct > 50.0
        or meta.has_high_valuation_or_loss_risk
    ):
        return None
    if meta.has_high_valuation_or_loss_risk and (price_pos_60d > 0.72 or ret_60d_pct > 25.0):
        return None

    atr14 = compute_atr(high, low, close, period=14)
    if np.isnan(atr14[-1]) or float(atr14[-1]) <= EPS:
        return None
    atr_now = float(atr14[-1])
    atr_pct = (atr_now / max(last_c, EPS)) * 100.0
    # Hard anti-dead-water filter: 20-day average daily amplitude >= 2.8% (rejects slow low-vol banks/utilities)
    prev_c20 = np.maximum(close[-21:-1], EPS)
    avg_amp_20d_pct = float(np.mean((high[-20:] - low[-20:]) / prev_c20) * 100.0)
    if avg_amp_20d_pct < 2.80 or atr_pct < 1.60:
        return None

    ema20 = compute_ema(close, 20)
    ema50 = compute_ema(close, 50)
    ma60 = compute_sma(close, 60)
    clv = compute_clv(high, low, close)
    rsi2 = compute_wilder_rsi(close, period=2)
    rsi2_min2 = min(float(rsi2[-1]), float(rsi2[-2]))

    day_ret_pct = (last_c / max(float(close[-2]), EPS) - 1.0) * 100.0
    vol_ma20 = float(np.mean(volume[-21:-1]))
    vol_ratio20 = float(volume[-1]) / max(vol_ma20, EPS) if vol_ma20 > EPS else 1.0
    prev_vol_shrunk = bool(vol_ma20 > EPS and float(np.mean(volume[-4:-1])) <= vol_ma20 * 1.05)

    ret_5d = (last_c / max(float(close[-6]), EPS) - 1.0) * 100.0
    ret_10d = (last_c / max(float(close[-11]), EPS) - 1.0) * 100.0
    rel_5d = (ret_5d - bench_ret_5d) if bench_ret_5d is not None else None
    rel_10d = (ret_10d - bench_ret_10d) if bench_ret_10d is not None else None

    # Path A: Counter-trend resilient survivor holding EMA20/EMA50 while market bleeds
    resilient_alpha = bool(
        (rel_5d is not None and rel_5d >= 2.5)
        or (rel_10d is not None and rel_10d >= 4.0)
        or (rel_5d is None and meta.rs_pct_rank >= 80.0 and ret_5d >= -1.0)
    )
    resilient_hit = bool(
        resilient_alpha
        and last_c >= float(ema20[-1]) * 0.985
        and last_c >= float(ema50[-1])
        and float(clv[-1]) >= 0.20
        and last_c >= float(close[-2]) * 0.985
    )

    # Path B: Oversold dislocation reclaim (panic washout absorbed & reclaimed)
    peak_5d = float(np.max(high[-6:-1]))
    dd_5d_pct = (peak_5d - float(np.min(low[-3:]))) / max(peak_5d, EPS) * 100.0
    sweep_cn = detect_liquidity_sweep_reclaim(open_, high, low, close, volume, lookback=10)
    reclaim_bar = bool(
        sweep_cn["swept_and_reclaimed"]
        or (last_c > float(open_[-1]) and last_c >= float(close[-2]) and float(clv[-1]) >= 0.35)
        or (float(clv[-1]) >= 0.45 and (min(float(open_[-1]), last_c) - float(low[-1])) / max(float(high[-1] - low[-1]), EPS) >= 0.40)
    )
    trend_intact = bool((np.isfinite(ma60[-1]) and last_c >= float(ma60[-1]) * 0.95) or meta.rs_pct_rank >= 72.0)
    dislocation_hit = bool(
        trend_intact
        and price_pos_60d <= 0.85
        and ((5.5 <= dd_5d_pct <= 18.5) or rsi2_min2 <= 15.0)
        and reclaim_bar
    )

    # Path C: Relative 5d resilience above 60d structural support + shrunk-vol base + volume-backed rebound (>=1.8%, >=1.15x vol)
    rebound_hit = bool(
        trend_intact
        and price_pos_60d <= 0.85
        and ((rel_5d is not None and rel_5d > 0.0) or (rel_5d is None and meta.rs_pct_rank >= 70.0))
        and prev_vol_shrunk
        and last_c > float(open_[-1])
        and day_ret_pct >= 1.80
        and vol_ratio20 >= 1.15
    )

    if not (resilient_hit or dislocation_hit or rebound_hit):
        return None

    alpha_pts = min(28.0, max(0.0, (rel_5d if rel_5d is not None else ret_5d) * 3.5))
    liq_pts = (np.clip(meta.liquidity_pct_rank, 0.0, 100.0) / 100.0) * 28.0
    elastic_pts = min(18.0, max(0.0, (avg_amp_20d_pct - 2.4) * 4.5))
    reclaim_pts = 16.0 if sweep_cn["swept_and_reclaimed"] else max(0.0, float(clv[-1]) * 14.0)
    score = round(float(np.clip(alpha_pts + liq_pts + elastic_pts + reclaim_pts + 18.0, 62.0, 98.0)), 2)

    low_anchor = min(float(low[-1]), float(np.min(low[-3:])))
    stop_px = round(max(0.01, min(low_anchor * 0.988, last_c - 1.6 * atr_now)), 4)
    mode_tag = "RESILIENT_SURVIVOR" if resilient_hit else ("VOLUME_REBOUND" if rebound_hit else "DISLOCATION_RECLAIM")
    tact_lbl = "冰点逆势活口" if resilient_hit else "冰点错杀修复"

    return PodSignal(
        symbol=meta.symbol,
        market="CN",
        sector=meta.sector,
        is_etf=False,
        pod_id="CN_FREEZE_SURVIVOR",
        pod_ids=("CN_FREEZE_SURVIVOR",),
        tactical_tag=tact_lbl,
        track="MEAN_REVERSION",
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=round(max(stop_px * 1.015, last_c * 0.985), 4),
        buy_zone_high=round(last_c * 1.012, 4),
        chase_allowed=False,
        exit_contract=ExitContract(
            stop_price=stop_px,
            stop_rule="跌破冰点活口止跌低点(-1.2%)即刻止损，严禁逆势补仓",
            target_rule="情绪回暖反抽前高/EMA10上方分批止盈兑现",
            max_hold_days=8,
        ),
        diagnostics={
            "mode": mode_tag,
            "atr_pct_14d": round(atr_pct, 2),
            "avg_amp_20d_pct": round(avg_amp_20d_pct, 2),
            "day_ret_pct": round(day_ret_pct, 2),
            "vol_ratio20": round(vol_ratio20, 2),
            "ret_5d_pct": round(ret_5d, 2),
            "rel_excess_5d_pct": round(rel_5d, 2) if rel_5d is not None else 0.0,
            "rsi2_min2": round(rsi2_min2, 2),
            "price_pos_60d": round(price_pos_60d, 3),
            "ret_60d_pct": round(ret_60d_pct, 2),
            "swept_and_reclaimed": bool(sweep_cn["swept_and_reclaimed"]),
            "above_ma60_95": bool(np.isfinite(ma60[-1]) and last_c >= float(ma60[-1]) * 0.95),
            "above_ema50": bool(np.isfinite(ema50[-1]) and last_c >= float(ema50[-1])),
            "sentiment_level": sent_lvl,
            "regime_state": meta.regime_state,
        },
    )


def eval_cn_etf_squeeze_flow(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
) -> PodSignal | None:
    """CN-2: ETF Smart-Money Share Inflow (with OBV graceful fallback) + Bollinger Squeeze."""
    n = len(close)
    if n < 120 or not meta.is_etf or meta.is_hedge_etf:
        return None
    if meta.iopv_premium_pct > 1.5:
        return None

    last_c = float(close[-1])
    ema20 = compute_ema(close, 20)
    if last_c <= float(ema20[-1]) or last_c <= float(close[-2]):
        return None

    vol_ma20 = float(np.mean(volume[-21:-1]))
    if vol_ma20 <= EPS or float(volume[-1]) < 1.15 * vol_ma20:
        return None

    bbw = compute_bollinger_bandwidth(close, period=20, num_std=2.0)
    valid_bbw = bbw[-120:]
    valid_bbw = valid_bbw[~np.isnan(valid_bbw)]
    if len(valid_bbw) < 60:
        return None
    recent_min_bbw = float(np.min(valid_bbw[-6:]))
    bbw_pct_rank = float(np.mean(valid_bbw <= recent_min_bbw)) * 100.0
    if bbw_pct_rank > 22.0:
        return None

    flow_mode = "SHARE_INFLOW"
    if meta.etf_share_change_10d_pct is not None:
        breadth_ok = (meta.sector_breadth_ma20_pct or 0.0) >= 40.0
        flow_ok = meta.etf_share_change_10d_pct >= 4.0 or (
            meta.etf_share_change_10d_pct >= 1.5 and breadth_ok
        )
        flow_strength = min(35.0, max(0.0, meta.etf_share_change_10d_pct) * 5.0)
    else:
        flow_mode = "OBV_ACCUMULATION_FALLBACK"
        base_ret_15d = float(close[-2]) / max(float(close[-17]), EPS) - 1.0
        obv_t = compute_obv_slope_tstat(close[:-1], volume[:-1], window=15)
        flow_ok = (-0.045 <= base_ret_15d <= 0.045) and (obv_t >= 1.5)
        flow_strength = min(30.0, max(0.0, obv_t) * 8.0)

    if not flow_ok:
        return None

    squeeze_score = max(0.0, (22.0 - bbw_pct_rank) / 22.0) * 35.0
    rs_score = (np.clip(meta.rs_pct_rank, 0.0, 100.0) / 100.0) * 30.0
    score = round(float(np.clip(flow_strength + squeeze_score + rs_score + 15.0, 58.0, 98.0)), 2)

    box_low = float(np.min(low[-20:]))
    return PodSignal(
        symbol=meta.symbol,
        market="CN",
        sector=meta.sector,
        is_etf=True,
        pod_id="CN_ETF_SQUEEZE_FLOW",
        pod_ids=("CN_ETF_SQUEEZE_FLOW",),
        tactical_tag="ETF潜伏挤压",
        track="ETF_CORE",
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=round(float(ema20[-1]) * 0.995, 4),
        buy_zone_high=round(last_c * 1.012, 4),
        chase_allowed=False,
        exit_contract=ExitContract(
            stop_price=round(box_low * 0.99, 4),
            stop_rule="放量跌破20日挤压箱体下沿(-1%)",
            target_rule="沿MA20波段持有，IOPV溢价率超3%减半",
            max_hold_days=30,
        ),
        diagnostics={
            "flow_mode": flow_mode,
            "bbw_pct_rank": round(bbw_pct_rank, 1),
            "iopv_premium_pct": round(meta.iopv_premium_pct, 2),
        },
    )


def eval_cn_lock_left_peak(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
) -> PodSignal | None:
    """CN-3: Volume-Shrunk Crossover of Prior Left Peak ('缩量锁仓过左峰')."""
    n = len(close)
    if n < 90 or meta.is_etf or meta.rs_pct_rank < 75.0:
        return None
    if is_utad_distribution_bar(open_, high, low, close, volume):
        return None

    last_c = float(close[-1])
    ema20 = compute_ema(close, 20)
    ema50 = compute_ema(close, 50)
    if not (last_c > float(ema20[-1]) > float(ema50[-1])):
        return None

    search_start = max(5, n - 120)
    search_end = n - 25
    if search_end <= search_start + 5:
        return None

    rel_idx = int(np.argmax(high[search_start:search_end]))
    t_peak = search_start + rel_idx
    left_peak_px = float(high[t_peak])

    if float(np.max(high[t_peak + 1 : n - 5])) > left_peak_px * 1.01:
        return None
    if float(np.min(low[t_peak + 1 : n - 5])) > left_peak_px * 0.92:
        return None

    if not (0.985 * left_peak_px <= last_c <= 1.045 * left_peak_px):
        return None

    peak_win_vols = np.sort(volume[max(0, t_peak - 2) : min(n, t_peak + 3)])
    v_peak = float(np.mean(peak_win_vols[-3:]))
    if v_peak <= EPS:
        return None
    recent_v3 = float(np.mean(volume[-3:]))
    vol_ratio = recent_v3 / v_peak
    if not (0.35 <= vol_ratio <= 0.75):
        return None

    clv = compute_clv(high, low, close)
    clv_mean5 = float(np.mean(clv[-5:]))
    if clv_mean5 < 0.30 or float(clv[-1]) < 0.25:
        return None

    lock_quality = (1.0 - abs(vol_ratio - 0.55) / 0.25) * 30.0
    clv_score = min(25.0, clv_mean5 * 30.0)
    rs_score = (np.clip(meta.rs_pct_rank, 0.0, 100.0) / 100.0) * 45.0
    score = round(float(np.clip(lock_quality + clv_score + rs_score, 60.0, 100.0)), 2)

    return PodSignal(
        symbol=meta.symbol,
        market="CN",
        sector=meta.sector,
        is_etf=False,
        pod_id="CN_LOCK_LEFT_PEAK",
        pod_ids=("CN_LOCK_LEFT_PEAK",),
        tactical_tag="缩量锁仓过左峰",
        track="OFFENSIVE",
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=round(left_peak_px * 0.985, 4),
        buy_zone_high=round(left_peak_px * 1.022, 4),
        chase_allowed=bool(last_c <= left_peak_px * 1.045),
        exit_contract=ExitContract(
            stop_price=round(left_peak_px * 0.965, 4),
            stop_rule="有效跌回左峰颈线下方3.5%锁仓逻辑证伪",
            target_rule="高位放出左峰2倍天量长上影止盈，否则沿EMA15持有",
            max_hold_days=20,
        ),
        diagnostics={
            "left_peak_bars_ago": int(n - 1 - t_peak),
            "left_peak_price": round(left_peak_px, 4),
            "vol_vs_left_peak": round(vol_ratio, 2),
            "clv_5d_mean": round(clv_mean5, 2),
        },
    )


def eval_cn_20cm_htf_breakout(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
) -> PodSignal | None:
    """CN-3B (Phase 3B): ChiNext/STAR (300*/688* 20cm) Landmark >=9% Accumulation Bar + Upper-1/3 High-Tight Flag Breakout."""
    n = len(close)
    sym_u = str(meta.symbol or "").strip().upper()
    if n < MIN_BARS_REQUIRED or meta.is_etf:
        return None
    if not sym_u.startswith(("300", "301", "302", "688", "689")):
        return None
    if meta.rs_pct_rank < 75.0 or meta.liquidity_pct_rank < 65.0:
        return None
    if meta.sentiment_freeze or is_utad_distribution_bar(open_, high, low, close, volume):
        return None

    last_c = float(close[-1])
    clv = compute_clv(high, low, close)
    if not (last_c > float(open_[-1]) and float(clv[-1]) >= 0.25):
        return None

    best_t0: int | None = None
    best_vol_mult = 0.0
    best_bar_ret = 0.0
    best_upper_floor = 0.0
    best_flag_hi = 0.0
    best_flag_lo = 0.0
    best_flag_vol_ratio = 1.0
    best_break_vol_ratio = 0.0
    best_is_breakout = False

    max_k = min(12, n - 22)
    for k in range(3, max_k + 1):
        t0 = n - 1 - k
        prev_c = float(close[t0 - 1])
        if prev_c <= EPS:
            continue
        bar_ret = float(close[t0]) / prev_c - 1.0
        body_lo = min(float(open_[t0]), float(close[t0]))
        body_hi = max(float(open_[t0]), float(close[t0]))
        body_span = body_hi - body_lo
        if bar_ret < 0.09 or float(close[t0]) <= float(open_[t0]) or (body_span / max(body_lo, EPS)) < 0.055:
            continue
        if float(clv[t0]) < 0.40:
            continue
        vol_ma20 = float(np.mean(volume[t0 - 20 : t0]))
        if vol_ma20 <= EPS:
            continue
        vol_mult = float(volume[t0]) / vol_ma20
        if vol_mult < 1.75:
            continue

        # Upper-1/3 consolidation shelf: C_i >= L_k0 + 0.66 * (H_k0 - L_k0), flag high <= H_k0 * 1.06
        upper_third_floor = float(low[t0]) + 0.66 * (float(high[t0]) - float(low[t0]))
        mid_body_floor = body_lo + 0.38 * body_span
        flag_c = close[t0 + 1 : n - 1]
        flag_h = high[t0 + 1 : n - 1]
        flag_l = low[t0 + 1 : n - 1]
        flag_v = volume[t0 + 1 : n - 1]
        if len(flag_c) < 2:
            continue
        if float(np.min(flag_c)) < upper_third_floor * 0.995:
            continue
        if float(np.min(flag_l)) < mid_body_floor:
            continue

        flag_hi = float(np.max(flag_h))
        flag_lo = float(np.min(flag_l))
        if flag_hi > float(high[t0]) * 1.06:
            continue
        flag_amp = (flag_hi - flag_lo) / max(float(close[t0]), EPS)
        if flag_amp > 0.175:
            continue
        avg_flag_v = float(np.mean(flag_v))
        flag_vol_ratio = avg_flag_v / max(float(volume[t0]), EPS)
        if flag_vol_ratio > 0.85:
            continue

        # Entry Mode A: Volume-backed breakout above upper-1/3 shelf
        flag_max_c = float(np.max(flag_c))
        break_vol_ratio = float(volume[-1]) / max(avg_flag_v, EPS)
        is_breakout_bar = bool(
            float(clv[-1]) >= 0.35
            and last_c >= flag_max_c * 1.001
            and last_c >= flag_hi * 0.988
            and break_vol_ratio >= 1.12
        )
        # Entry Mode B: Shrunk-volume bullish pocket stabilization strictly inside upper-1/3 shelf
        is_shelf_pocket_bar = bool(
            last_c >= upper_third_floor
            and flag_hi * 0.935 <= last_c <= flag_hi * 1.012
            and last_c >= float(close[-2]) * 0.995
            and float(volume[-1]) <= float(volume[t0]) * 0.78
        )
        if not (is_breakout_bar or is_shelf_pocket_bar):
            continue

        rank_tuple = (1 if is_breakout_bar else 0, vol_mult)
        best_tuple = (1 if best_is_breakout else 0, best_vol_mult)
        if best_t0 is None or rank_tuple > best_tuple:
            best_t0 = t0
            best_vol_mult = vol_mult
            best_bar_ret = bar_ret
            best_upper_floor = upper_third_floor
            best_flag_hi = flag_hi
            best_flag_lo = flag_lo
            best_flag_vol_ratio = flag_vol_ratio
            best_break_vol_ratio = break_vol_ratio
            best_is_breakout = is_breakout_bar

    if best_t0 is None:
        return None

    if best_is_breakout:
        buy_lo = round(max(best_upper_floor, best_flag_hi * 0.985), 4)
        buy_hi = round(max(best_flag_hi * 1.028, buy_lo * 1.015), 4)
        htf_tag = "20cm强势揉搓突破"
    else:
        buy_lo = round(best_upper_floor * 0.995, 4)
        buy_hi = round(max(last_c * 1.015, best_flag_hi * 1.005), 4)
        htf_tag = "20cm强势揉搓企稳"
    overheat_active = bool(meta.sentiment_crowded or str(meta.sentiment_level or "").upper() == "OVERHEAT")
    if overheat_active and last_c > buy_hi:
        return None

    flag_tight_pts = max(0.0, (0.85 - best_flag_vol_ratio) / 0.85) * 24.0
    break_pts = min(24.0, max(4.0, (best_break_vol_ratio - 0.85) * 18.0)) if best_is_breakout else 12.0
    rs_pts = (np.clip(meta.rs_pct_rank, 0.0, 100.0) / 100.0) * 38.0
    bar_pts = min(14.0, (best_bar_ret * 100.0 - 8.0) * 1.8)
    score = round(float(np.clip(flag_tight_pts + break_pts + rs_pts + bar_pts + 8.0, 64.0, 100.0)), 2)

    stop_px = round(max(0.01, min(best_upper_floor, best_flag_lo) * 0.99), 4)
    return PodSignal(
        symbol=meta.symbol,
        market="CN",
        sector=meta.sector,
        is_etf=False,
        pod_id="CN_20CM_HTF",
        pod_ids=("CN_20CM_HTF",),
        tactical_tag=htf_tag,
        track="OFFENSIVE",
        pod_score=score,
        last_close=round(last_c, 4),
        buy_zone_low=buy_lo,
        buy_zone_high=buy_hi,
        chase_allowed=bool(not overheat_active and last_c <= best_flag_hi * 1.045),
        exit_contract=ExitContract(
            stop_price=stop_px,
            stop_rule="跌破20cm标志性建仓大阳实体上1/3揉搓平台下沿(-1%)即刻止损",
            target_rule="突破后沿EMA10/5日线趋势持有，高位放巨量长上影分批兑现",
            max_hold_days=15,
        ),
        diagnostics={
            "landmark_bars_ago": int(n - 1 - best_t0),
            "landmark_ret_pct": round(best_bar_ret * 100.0, 2),
            "landmark_vol_mult": round(best_vol_mult, 2),
            "upper_third_floor": round(best_upper_floor, 4),
            "flag_high": round(best_flag_hi, 4),
            "flag_vol_vs_landmark": round(best_flag_vol_ratio, 2),
            "breakout_vol_vs_flag": round(best_break_vol_ratio, 2),
        },
    )


# ============================================================================
# 3B. Dedicated Cross-Market ETF Track Pod (`etf_momentum`)
# ============================================================================


def eval_etf_momentum(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    meta: SymbolMeta,
    benchmark_close: np.ndarray | None = None,
) -> PodSignal | None:
    """Dedicated ETF Momentum Pod (`etf_momentum`) physically separated from equity funnels.

    Exempts ETFs from single-stock PE/PB penalties, single-stock earnings loss vetoes,
    and single-stock banker trapped-chip penalties. Scores on 3 orthogonal ETF dimensions:
      1. Dual-Momentum Resonance (45%): close > MA20 & MA20 slope >= 0 + 20d/60d RS excess vs benchmark.
      2. Volatility Contraction & Breakout Health (35%): ATR% compression or mild volume breakout;
         penalizes short-term overheat when `(close - MA20) / ATR14 > 2.8`.
      3. Liquidity & Settlement Transparency (20%): adequate turnover + exact settlement label
         (`T+0回转` for US ETFs & CN QDII/Bond/Gold T+0 ETFs; `行业/宽基ETF` for CN T+1 stock ETFs).
    ExitContract: MA20 trend break & 1.8~2.2 * ATR trailing stop (never aggressive single-stock board stops).
    """
    n = len(close)
    track_info = classify_asset_track(
        meta.symbol,
        meta.market,
        {"is_etf": meta.is_etf, "is_hedge_etf": meta.is_hedge_etf},
    )
    if n < MIN_BARS_REQUIRED or not bool(track_info["is_etf"]):
        return None
    if meta.iopv_premium_pct > 2.0:
        return None

    last_c = float(close[-1])
    if last_c <= EPS:
        return None
    ma20 = compute_sma(close, 20)
    ma20_now = float(ma20[-1])
    ma20_prev5 = float(ma20[-6]) if n >= 26 and np.isfinite(ma20[-6]) else ma20_now
    if not np.isfinite(ma20_now) or ma20_now <= EPS:
        return None
    ma20_slope = ma20_now / max(ma20_prev5, EPS) - 1.0
    if last_c <= ma20_now or ma20_slope < 0.0:
        return None

    atr14 = compute_atr(high, low, close, period=14)
    atr_now = float(atr14[-1]) if np.isfinite(atr14[-1]) and float(atr14[-1]) > EPS else max(last_c * 0.012, EPS)
    dist_ma20_atr = (last_c - ma20_now) / max(atr_now, EPS)

    # Dimension 1: Dual-Momentum Resonance (45%)
    ret_20d = (last_c / max(float(close[-21]), EPS) - 1.0) if n >= 21 else 0.0
    ret_60d = (last_c / max(float(close[-min(n, 61)]), EPS) - 1.0) if n >= 40 else ret_20d
    rs_excess_20d_pct: float | None = None
    rs_excess_60d_pct: float | None = None
    if benchmark_close is not None and len(benchmark_close) >= 21:
        b_now = float(benchmark_close[-1])
        b_20 = float(benchmark_close[-21])
        b_60 = float(benchmark_close[-min(len(benchmark_close), 61)])
        if b_now > EPS and b_20 > EPS and b_60 > EPS:
            rs_excess_20d_pct = (ret_20d - (b_now / b_20 - 1.0)) * 100.0
            rs_excess_60d_pct = (ret_60d - (b_now / b_60 - 1.0)) * 100.0
            rs_blend = 0.45 * rs_excess_20d_pct + 0.55 * rs_excess_60d_pct
            rs_norm = float(np.clip(0.50 + rs_blend / 20.0, 0.0, 1.0))
        else:
            rs_norm = float(np.clip(meta.rs_pct_rank / 100.0, 0.0, 1.0))
    else:
        abs_mom_norm = float(np.clip(0.50 + (0.45 * ret_20d + 0.55 * ret_60d) * 2.5, 0.0, 1.0))
        rs_norm = 0.60 * float(np.clip(meta.rs_pct_rank / 100.0, 0.0, 1.0)) + 0.40 * abs_mom_norm

    slope_norm = float(np.clip(ma20_slope / 0.025, 0.0, 1.0))
    dim1_score = round(45.0 * (0.35 + 0.20 * slope_norm + 0.45 * rs_norm), 2)

    # Dimension 2: Volatility Contraction & Breakout Health (35%)
    atr_win = min(n, 120)
    atr_pct_arr = atr14[-atr_win:] / np.maximum(close[-atr_win:], EPS)
    valid_atr_pct = atr_pct_arr[np.isfinite(atr_pct_arr)]
    if len(valid_atr_pct) >= 20:
        atr_pct_rank = float(np.mean(valid_atr_pct <= valid_atr_pct[-1])) * 100.0
    else:
        atr_pct_rank = 50.0
    contraction_norm = float(np.clip(1.0 - (atr_pct_rank / 100.0), 0.10, 1.0))

    vol_ma20 = float(np.mean(volume[-21:-1])) if n >= 21 else float(np.mean(volume))
    vol_ratio = float(volume[-1]) / max(vol_ma20, EPS)
    if 1.05 <= vol_ratio <= 2.30 and last_c >= float(close[-2]):
        breakout_health = 1.0
    elif 0.75 <= vol_ratio <= 2.60:
        breakout_health = 0.78
    else:
        breakout_health = 0.50

    dim2_raw = 35.0 * (0.55 * contraction_norm + 0.45 * breakout_health)
    overheated = bool(dist_ma20_atr > 2.8)
    overheat_penalty = 0.0
    if overheated:
        overheat_penalty = min(22.0, 10.0 + (dist_ma20_atr - 2.8) * 6.0)
        dim2_raw = max(0.0, dim2_raw - overheat_penalty)
    dim2_score = round(dim2_raw, 2)

    # Dimension 3: Liquidity & Settlement Transparency (20%)
    avg_turnover_20d = float(np.mean(close[-20:] * np.maximum(volume[-20:], 0.0)))
    min_turn_target = 2.0e7 if meta.market == "US" else 5.0e7
    turn_norm = float(np.clip(avg_turnover_20d / max(min_turn_target, EPS), 0.25, 1.0))
    liq_rank_norm = float(np.clip(meta.liquidity_pct_rank / 100.0, 0.0, 1.0))
    is_t0 = bool(meta.is_intraday_t0) if meta.is_intraday_t0 is not None else bool(track_info["is_intraday_t0"])
    settlement_badge = "T+0回转" if is_t0 else "行业/宽基ETF"
    t0_clarity_bonus = 1.5 if is_t0 else 0.5
    dim3_score = round(min(20.0, 18.5 * (0.60 * liq_rank_norm + 0.40 * turn_norm) + t0_clarity_bonus), 2)

    total_score = round(float(np.clip(dim1_score + dim2_score + dim3_score, 0.0, 100.0)), 2)

    # Exclusive ETF ExitContract: MA20 trend break & 1.8~2.2 * ATR trailing stop
    stop_lo_band = last_c - 2.2 * atr_now
    stop_hi_band = last_c - 1.8 * atr_now
    ma20_stop = ma20_now * 0.992
    if stop_lo_band <= ma20_stop <= stop_hi_band:
        raw_stop = ma20_stop
        atr_mult_used = round((last_c - raw_stop) / max(atr_now, EPS), 2)
    else:
        raw_stop = last_c - 2.0 * atr_now
        atr_mult_used = 2.0
    buy_zone_low = round(max(0.01, min(ma20_now * 1.005, last_c * 0.99)), 4)
    buy_zone_high = round(max(buy_zone_low * 1.005, min(ma20_now + 1.4 * atr_now, last_c * 1.012)), 4)
    stop_px = round(max(0.01, min(raw_stop, buy_zone_low * 0.992)), 4)

    return PodSignal(
        symbol=meta.symbol,
        market=meta.market,
        sector="BROAD_ETF" if meta.sector in {"CN_INDEX", "US_INDEX", "BROAD_ETF"} else meta.sector,
        is_etf=True,
        pod_id="etf_momentum",
        pod_ids=("etf_momentum",),
        tactical_tag=f"ETF动量轮动·{settlement_badge}",
        track="ETF_CORE",
        pod_score=total_score,
        last_close=round(last_c, 4),
        buy_zone_low=buy_zone_low,
        buy_zone_high=buy_zone_high,
        chase_allowed=bool(not overheated and dist_ma20_atr <= 1.8),
        exit_contract=ExitContract(
            stop_price=stop_px,
            stop_rule=f"跌破MA20趋势位({ma20_now:.3f})或触发{atr_mult_used:.1f}倍ATR追踪止损（免除个股断板止损）",
            target_rule="沿MA20趋势波段持有，偏离MA20超2.8倍ATR过热时分批兑现",
            max_hold_days=35,
        ),
        diagnostics={
            "dim1_dual_momentum": dim1_score,
            "dim2_vol_health": dim2_score,
            "dim3_liquidity_t0": dim3_score,
            "ma20": round(ma20_now, 4),
            "ma20_slope_pct": round(ma20_slope * 100.0, 2),
            "atr14": round(atr_now, 4),
            "atr_pct_rank": round(atr_pct_rank, 1),
            "dist_ma20_atr": round(dist_ma20_atr, 2),
            "overheated": overheated,
            "overheat_penalty": round(overheat_penalty, 2),
            "vol_ratio20": round(vol_ratio, 2),
            "rs_excess_20d_pct": round(rs_excess_20d_pct, 2) if rs_excess_20d_pct is not None else 0.0,
            "rs_excess_60d_pct": round(rs_excess_60d_pct, 2) if rs_excess_60d_pct is not None else 0.0,
            "is_intraday_t0": is_t0,
            "settlement_badge": settlement_badge,
            "atr_stop_mult": atr_mult_used,
        },
    )


# ============================================================================
# 4. Market Dispatchers, 10-Seat Auction Router & Production SSOT Enricher
# ============================================================================


def evaluate_symbol_pods(
    df: pd.DataFrame | Mapping[str, Any],
    meta: SymbolMeta,
    *,
    benchmark_df: pd.DataFrame | Mapping[str, Any] | None = None,
) -> list[PodSignal]:
    """Physically splits ETFs vs Equities and evaluates orthogonal strategy pods."""
    o, h, low_arr, c, v = extract_ohlcv_arrays(df)
    if len(c) < MIN_BARS_REQUIRED:
        return []

    track_info = classify_asset_track(
        meta.symbol,
        meta.market,
        {"is_etf": meta.is_etf, "is_hedge_etf": meta.is_hedge_etf},
    )
    is_etf_eff = bool(track_info["is_etf"])
    eff_meta = (
        replace(
            meta,
            is_etf=is_etf_eff,
            is_intraday_t0=bool(track_info["is_intraday_t0"]) if meta.is_intraday_t0 is None else meta.is_intraday_t0,
        )
        if (meta.is_etf != is_etf_eff or meta.is_intraday_t0 is None)
        else meta
    )

    bench_c: np.ndarray | None = None
    if benchmark_df is not None:
        _, _, _, b_close, _ = extract_ohlcv_arrays(benchmark_df)
        if len(b_close) >= 21:
            bench_c = b_close

    out: list[PodSignal] = []
    if is_etf_eff:
        sig_etf = eval_etf_momentum(o, h, low_arr, c, v, eff_meta, benchmark_close=bench_c)
        if sig_etf is not None:
            out.append(sig_etf)
        secondary_etf_pod = eval_us_connors_mr if eff_meta.market == "US" else eval_cn_etf_squeeze_flow
        sig_sec = secondary_etf_pod(o, h, low_arr, c, v, eff_meta)
        if sig_sec is not None:
            out.append(sig_sec)
        return out

    if eff_meta.market == "US":
        for sig in (
            eval_us_pead_avwap(o, h, low_arr, c, v, eff_meta),
            eval_us_vcp_pivot(o, h, low_arr, c, v, eff_meta, benchmark_close=bench_c),
            eval_us_connors_mr(o, h, low_arr, c, v, eff_meta),
        ):
            if sig is not None:
                out.append(sig)
    else:
        for sig in (
            eval_cn_leader_first_yin(o, h, low_arr, c, v, eff_meta),
            eval_cn_freeze_survivor(o, h, low_arr, c, v, eff_meta, benchmark_close=bench_c),
            eval_cn_lock_left_peak(o, h, low_arr, c, v, eff_meta),
            eval_cn_20cm_htf_breakout(o, h, low_arr, c, v, eff_meta),
        ):
            if sig is not None:
                out.append(sig)
    return out


def evaluate_universe_pods(
    ohlcv_by_symbol: Mapping[str, pd.DataFrame | Mapping[str, Any]],
    meta_by_symbol: Mapping[str, SymbolMeta],
) -> list[PodSignal]:
    """Streaming evaluation across an entire CN or US symbol pool."""
    signals: list[PodSignal] = []
    for sym, meta in meta_by_symbol.items():
        bars = ohlcv_by_symbol.get(sym)
        if bars is None:
            continue
        signals.extend(evaluate_symbol_pods(bars, meta))
    return signals


def merge_symbol_pod_signals(sym_sigs: list[PodSignal]) -> PodSignal:
    """Merges 1 or more orthogonal PodSignals on the same symbol with resonance bonus."""
    ordered = sorted(sym_sigs, key=lambda s: s.pod_score, reverse=True)
    primary = ordered[0]
    if len(ordered) <= 1:
        return primary
    bonus = 8.0 * (len(ordered) - 1)
    combined_tags = " + ".join(dict.fromkeys(s.tactical_tag for s in ordered))
    combined_ids = tuple(dict.fromkeys(s.pod_id for s in ordered))
    narrow_stop = max(s.exit_contract.stop_price for s in ordered)
    bz_low = round(max(s.buy_zone_low for s in ordered), 4)
    bz_high_cand = round(min(s.buy_zone_high for s in ordered), 4)
    bz_high = bz_high_cand if bz_low <= bz_high_cand else primary.buy_zone_high
    return replace(
        primary,
        pod_ids=combined_ids,
        tactical_tag=combined_tags,
        pod_score=round(min(100.0, primary.pod_score + bonus), 2),
        buy_zone_low=bz_low,
        buy_zone_high=bz_high,
        exit_contract=replace(primary.exit_contract, stop_price=narrow_stop),
    )


def route_orthogonal_pods(
    signals: Iterable[PodSignal],
    meta_by_symbol: Mapping[str, SymbolMeta],
    market: MarketType,
    regime: RegimeType,
    sentiment_crowded: bool = False,
    extra_hard_vetoes: set[str] | None = None,
    max_seats: int = 10,
    max_per_sector: int = 3,
    max_etf_seats: int = DEFAULT_MAX_ETF_SEATS,
) -> RoutingReport:
    """10-Seat Orthogonal Auction & Sector-Correlation Cap Router with ETF <=2 seat guardrail.

    Default ETF cap (`max_etf_seats=2`) prevents low-volatility broad ETFs from crowding out
    high-sharpness equities during bull markets; additional ETFs may backfill ONLY when
    qualified equity candidates are insufficient to fill remaining seats.
    """
    veto_set = set(extra_hard_vetoes or ())
    pod_counts: dict[str, int] = defaultdict(int)
    by_symbol: dict[str, list[PodSignal]] = defaultdict(list)
    vetoed_hit: set[str] = set()

    for sig in signals:
        if sig.market != market:
            continue
        pod_counts[sig.pod_id] += 1
        meta = meta_by_symbol.get(sig.symbol)
        is_vetoed = (
            sig.symbol in veto_set
            or (meta is not None and (meta.has_earnings_within_5d or meta.has_major_unlock_or_veto))
        )
        if is_vetoed:
            vetoed_hit.add(sig.symbol)
            continue
        if sentiment_crowded and sig.chase_allowed:
            sig = replace(sig, chase_allowed=False)
            if not sig.in_buy_zone:
                continue
        by_symbol[sig.symbol].append(sig)

    merged_pool = [merge_symbol_pod_signals(sym_sigs) for sym_sigs in by_symbol.values()]
    merged_pool.sort(key=lambda s: (-s.pod_score, s.symbol))

    etf_top_picks = [
        s for s in merged_pool
        if s.is_etf and not (meta_by_symbol.get(s.symbol) and meta_by_symbol[s.symbol].is_hedge_etf)
    ]

    eff_regime: RegimeType = regime if regime in REGIME_TRACK_QUOTAS else "NEUTRAL"
    quotas = dict(REGIME_TRACK_QUOTAS[eff_regime])
    eff_etf_cap = max(0, int(max_etf_seats))
    sector_counts: dict[str, int] = defaultdict(int)
    selected: list[PodSignal] = []
    selected_syms: set[str] = set()
    sector_capped: list[str] = []
    deferred_equities: list[PodSignal] = []
    deferred_etfs: list[PodSignal] = []
    etf_selected_cnt = 0

    # Pass 1: Strict regime track quotas + default ETF <= 2 seat guardrail
    for cand in merged_pool:
        if len(selected) >= max_seats:
            break
        is_broad_etf = cand.is_etf and cand.sector == "BROAD_ETF"
        if not is_broad_etf and sector_counts[cand.sector] >= max_per_sector:
            sector_capped.append(cand.symbol)
            continue
        if cand.is_etf and etf_selected_cnt >= eff_etf_cap:
            deferred_etfs.append(cand)
            continue
        if quotas.get(cand.track, 0) <= 0:
            if cand.is_etf:
                deferred_etfs.append(cand)
            elif not (eff_regime == "RISK_OFF" and cand.track == "OFFENSIVE"):
                deferred_equities.append(cand)
            continue

        selected.append(cand)
        selected_syms.add(cand.symbol)
        quotas[cand.track] -= 1
        if cand.is_etf:
            etf_selected_cnt += 1
        if not is_broad_etf:
            sector_counts[cand.sector] += 1

    # Pass 2: Backfill remaining seats with qualified non-ETF equities FIRST
    for cand in deferred_equities:
        if len(selected) >= max_seats:
            break
        if cand.symbol in selected_syms:
            continue
        if sector_counts[cand.sector] >= max_per_sector:
            if cand.symbol not in sector_capped:
                sector_capped.append(cand.symbol)
            continue
        selected.append(cand)
        selected_syms.add(cand.symbol)
        sector_counts[cand.sector] += 1

    # Pass 3: Backfill remaining seats with deferred ETFs ONLY when qualified equities could not fill them
    for cand in deferred_etfs:
        if len(selected) >= max_seats:
            break
        if cand.symbol in selected_syms:
            continue
        is_broad_etf = cand.is_etf and cand.sector == "BROAD_ETF"
        if not is_broad_etf and sector_counts[cand.sector] >= max_per_sector:
            if cand.symbol not in sector_capped:
                sector_capped.append(cand.symbol)
            continue
        selected.append(cand)
        selected_syms.add(cand.symbol)
        etf_selected_cnt += 1
        if not is_broad_etf:
            sector_counts[cand.sector] += 1

    return RoutingReport(
        market=market,
        regime=eff_regime,
        selected_seats=selected,
        etf_top_picks=etf_top_picks,
        unfilled_cash_seats=max(0, max_seats - len(selected)),
        vetoed_symbols=sorted(vetoed_hit),
        sector_capped_symbols=sector_capped,
        pod_trigger_counts=dict(pod_counts),
    )


def adapt_to_scout_ssot_payload(report: RoutingReport) -> dict[str, Any]:
    """Serializes RoutingReport into Stock Scout Desk's JSON schema."""
    seat_weight = round(1.0 / 10.0, 4)
    active_positions = [
        {
            "symbol": s.symbol,
            "market": s.market,
            "sector": s.sector,
            "is_etf": s.is_etf,
            "track": s.track,
            "rank_score": s.pod_score,
            "pod_id": s.pod_id,
            "pod_ids": list(s.pod_ids),
            "tactical_tag": s.tactical_tag,
            "last_close": s.last_close,
            "buy_zone_low": s.buy_zone_low,
            "buy_zone_high": s.buy_zone_high,
            "in_buy_zone": s.in_buy_zone,
            "chase_exemption_active": s.chase_allowed,
            "target_weight": seat_weight,
            "exit_contract": asdict(s.exit_contract),
            "diagnostics": dict(s.diagnostics),
        }
        for s in report.selected_seats
    ]
    return {
        "market": report.market,
        "regime": report.regime,
        "max_active_positions": 10,
        "allocated_seat_count": len(active_positions),
        "unfilled_cash_seats": report.unfilled_cash_seats,
        "cash_reserve_weight": round(report.unfilled_cash_seats * seat_weight, 4),
        "active_positions": active_positions,
        "etf_top_picks": [
            {
                "symbol": e.symbol,
                "sector": e.sector,
                "rank_score": e.pod_score,
                "tactical_tag": e.tactical_tag,
                "buy_zone_low": e.buy_zone_low,
                "buy_zone_high": e.buy_zone_high,
                "in_buy_zone": e.in_buy_zone,
                "exit_contract": asdict(e.exit_contract),
            }
            for e in report.etf_top_picks
        ],
        "routing_audit": {
            "vetoed_symbols": report.vetoed_symbols,
            "sector_capped_symbols": report.sector_capped_symbols,
            "pod_trigger_counts": report.pod_trigger_counts,
        },
    }


def _scale_unit_or_pct_rank(raw_val: Any, default: float = 50.0) -> float:
    """Normalizes Stock Scout Desk's [0.0, 1.0] percentile ranks (or [0, 100] ranks) to [0, 100]."""
    if raw_val is None:
        return default
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(val):
        return default
    if 0.0 <= val <= 1.0:
        return round(val * 100.0, 2)
    return round(float(np.clip(val, 0.0, 100.0)), 2)


def build_symbol_meta_from_eval_item(ev: Mapping[str, Any], market: str) -> SymbolMeta:
    """Constructs `SymbolMeta` directly from a Stock Scout Desk evaluated/diagnosis item."""
    mkt: MarketType = "US" if str(market).upper() == "US" else "CN"
    sym = str(ev.get("symbol") or "").strip().upper()
    track_info = classify_asset_track(sym, mkt, ev)
    is_etf = bool(track_info["is_etf"])
    is_hedge = bool(track_info["is_hedge_etf"])
    cluster = str(ev.get("cluster") or "UNCLASSIFIED").strip() or "UNCLASSIFIED"
    sector = "BROAD_ETF" if (is_etf and cluster in {"CN_INDEX", "US_INDEX", "BROAD_ETF"}) else cluster

    raw_rs = ev.get("full_universe_rs_pct_rank")
    if raw_rs is None:
        raw_rs = ev.get("rs_pct_rank")
    if raw_rs is None:
        ind = ev.get("indicators") or {}
        if bool(ind.get("rs_new_high_60")) or float(ind.get("ret_60d_pct") or 0.0) >= 18.0:
            raw_rs = 0.88
    rs_pct = _scale_unit_or_pct_rank(raw_rs, default=55.0)

    raw_liq = ev.get("liquidity_pct_rank")
    if raw_liq is None:
        if mkt == "CN" and float(ev.get("avg_amount_20d_yi") or 0.0) >= 12.0:
            raw_liq = 0.88
        elif mkt == "US" and float(ev.get("avg_dollar_vol_20d_m") or 0.0) >= 280.0:
            raw_liq = 0.88
    liq_pct = _scale_unit_or_pct_rank(raw_liq, default=60.0)

    rrg_obj = ev.get("rrg") if isinstance(ev.get("rrg"), Mapping) else {}
    raw_quad = str(
        rrg_obj.get("pod_quadrant")
        or rrg_obj.get("quadrant")
        or ev.get("rrg_quadrant")
        or "LEADING"
    ).upper()
    rs_mom = float(rrg_obj.get("rs_momentum") or 100.0)
    if raw_quad == "LEADING":
        rrg_quad: RRGQuadrant = "LEADING"
    elif raw_quad == "IMPROVING_CROSS" or (raw_quad == "IMPROVING" and rs_mom >= 100.8):
        rrg_quad = "IMPROVING_CROSS"
    elif raw_quad == "IMPROVING":
        rrg_quad = "IMPROVING"
    elif raw_quad == "WEAKENING":
        rrg_quad = "WEAKENING"
    elif raw_quad == "LAGGING":
        rrg_quad = "LAGGING"
    else:
        rrg_quad = "LEADING" if rs_pct >= 82.0 else "IMPROVING"

    ev_risk = ev.get("event_risk") if isinstance(ev.get("event_risk"), Mapping) else {}
    d_earn = ev_risk.get("days_to_earnings")
    has_earn_5d = False
    if d_earn is not None:
        try:
            has_earn_5d = 0 <= int(d_earn) <= 5
        except (TypeError, ValueError):
            has_earn_5d = False

    cn_ev = ev.get("cn_event_risk") if isinstance(ev.get("cn_event_risk"), Mapping) else {}
    unlock_pct = float(((cn_ev.get("unlock") or {}).get("float_ratio_pct")) or 0.0) if isinstance(cn_ev.get("unlock"), Mapping) else 0.0
    has_cn_veto = bool(cn_ev.get("severe_risk") or unlock_pct >= 5.0)

    fund = ev.get("fundamentals") if isinstance(ev.get("fundamentals"), Mapping) else {}
    pead_sc = fund.get("pead_sue_car") if isinstance(fund.get("pead_sue_car"), Mapping) else {}
    has_cat = bool(pead_sc.get("pead_sue_car_pass") or ((cn_ev.get("earnings_forecast") or {}).get("positive") if isinstance(cn_ev.get("earnings_forecast"), Mapping) else False))

    crowding = float(ev.get("sector_crowding_pct") or 50.0)
    iopv_prem = float(ev.get("iopv_premium_pct") or 0.0)
    raw_share_chg = ev.get("etf_share_change_10d_pct")
    share_chg = float(raw_share_chg) if raw_share_chg is not None else None
    raw_reg = str(ev.get("regime_state") or "NEUTRAL").strip().upper()
    reg_norm: RegimeType = raw_reg if raw_reg in ("RISK_ON", "NEUTRAL", "RISK_OFF") else "NEUTRAL"  # type: ignore[assignment]
    sent_lvl = str(ev.get("sentiment_level") or "NEUTRAL").strip().upper() or "NEUTRAL"
    sent_crowd = bool(ev.get("sentiment_crowded", False))
    sent_frz = bool(ev.get("sentiment_freeze", False) or sent_lvl == "FREEZE")

    val_d = ev.get("valuation") if isinstance(ev.get("valuation"), Mapping) else (
        ev.get("setup_valuation") if isinstance(ev.get("setup_valuation"), Mapping) else {}
    )
    spot_v = ev.get("cn_spot_valuation") if isinstance(ev.get("cn_spot_valuation"), Mapping) else {}
    fund_m = fund.get("metrics") if isinstance(fund.get("metrics"), Mapping) else {}

    def _opt_f(v: Any) -> float | None:
        if v is None or isinstance(v, bool):
            return None
        try:
            fv = float(v)
            return fv if np.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    pe_v = (
        _opt_f(val_d.get("forward_pe"))
        or _opt_f(val_d.get("trailing_pe"))
        or _opt_f(spot_v.get("pe_dyn"))
        or _opt_f(spot_v.get("pe_ttm"))
    )
    disc_v = _opt_f(val_d.get("pe_discount_pct"))
    prem_v = _opt_f(val_d.get("peer_premium_pct"))
    roe_v = _opt_f(val_d.get("roe_pct")) if val_d.get("roe_pct") is not None else _opt_f(fund_m.get("roe_pct"))
    ded_v = (
        _opt_f(val_d.get("deducted_net_profit"))
        if val_d.get("deducted_net_profit") is not None
        else _opt_f(fund_m.get("deducted_net_profit"))
    )
    q_grade = str(val_d.get("quality_grade") or fund.get("grade") or "").strip().upper()
    has_val_or_loss_risk = bool(
        (not is_etf)
        and (
            bool(ev.get("valuation_risk") or ev.get("high_valuation_warning") or ev.get("is_loss_making"))
            or (pe_v is not None and (pe_v >= 85.0 or pe_v < 0.0))
            or (prem_v is not None and prem_v >= 85.0)
            or (disc_v is not None and disc_v <= -85.0)
            or (roe_v is not None and roe_v <= 0.0)
            or (ded_v is not None and ded_v < 0.0)
            or q_grade == "D"
        )
    )

    return SymbolMeta(
        symbol=sym,
        market=mkt,
        sector=sector,
        is_etf=is_etf,
        is_hedge_etf=is_hedge,
        rs_pct_rank=rs_pct,
        liquidity_pct_rank=liq_pct,
        has_earnings_within_5d=has_earn_5d,
        has_major_unlock_or_veto=has_cn_veto,
        has_recent_catalyst=has_cat,
        iopv_premium_pct=iopv_prem,
        etf_share_change_10d_pct=share_chg,
        sector_rrg_quadrant=rrg_quad,
        sector_turnover_pct_rank=crowding,
        is_intraday_t0=bool(track_info["is_intraday_t0"]),
        regime_state=reg_norm,
        sentiment_level=sent_lvl,
        sentiment_crowded=sent_crowd,
        sentiment_freeze=sent_frz,
        has_high_valuation_or_loss_risk=has_val_or_loss_risk,
    )


def serialize_pod_signal(sig: PodSignal) -> dict[str, Any]:
    """Serializes a `PodSignal` into a JSON-clean SSOT dictionary for backend & Worker SPA."""
    return {
        "pod_id": sig.pod_id,
        "pod_ids": list(sig.pod_ids),
        "pod_label": sig.tactical_tag,
        "tactical_tag": sig.tactical_tag,
        "track": sig.track,
        "pod_score": sig.pod_score,
        "last_close": sig.last_close,
        "buy_zone_low": sig.buy_zone_low,
        "buy_zone_high": sig.buy_zone_high,
        "in_buy_zone": sig.in_buy_zone,
        "chase_allowed": sig.chase_allowed,
        "resonance_count": len(sig.pod_ids),
        "exit_contract": asdict(sig.exit_contract),
        "diagnostics": dict(sig.diagnostics),
    }


def evaluate_and_attach_pod_contract(
    ev: dict[str, Any],
    df: pd.DataFrame | Mapping[str, Any] | None,
    *,
    market: str,
    sentiment_crowded: bool = False,
    benchmark_df: pd.DataFrame | Mapping[str, Any] | None = None,
    regime_state: str | None = None,
    sentiment_level: str | None = None,
    sentiment_freeze: bool = False,
) -> PodSignal | None:
    """
    Production SSOT hook called in BOTH `picks_engine.py` (pre-shortlist universe pass)
    AND `engine.py` (`analyze_stock` single-stock diagnosis).
    Enforces `sentiment_crowded` overheat chase-exemption freeze identically to `route_orthogonal_pods`.
    """
    track_info = classify_asset_track(str(ev.get("symbol") or ""), market, ev)
    ev["asset_track"] = track_info["asset_track"]
    ev["asset_class"] = track_info["asset_class"]
    ev["is_etf"] = track_info["is_etf"]
    ev["is_intraday_t0"] = track_info["is_intraday_t0"]
    ev["etf_settlement_label"] = track_info["etf_settlement_label"]
    if df is None:
        return None
    meta = build_symbol_meta_from_eval_item(ev, market)
    eff_reg: RegimeType = (
        str(regime_state).strip().upper()  # type: ignore[assignment]
        if regime_state and str(regime_state).strip().upper() in ("RISK_ON", "NEUTRAL", "RISK_OFF")
        else meta.regime_state
    )
    eff_sent_lvl = str(sentiment_level).strip().upper() if sentiment_level else meta.sentiment_level
    crowded_active = bool(sentiment_crowded or ev.get("sentiment_crowded") or meta.sentiment_crowded)
    freeze_active = bool(sentiment_freeze or ev.get("sentiment_freeze") or meta.sentiment_freeze or eff_sent_lvl == "FREEZE")
    if (
        eff_reg != meta.regime_state
        or eff_sent_lvl != meta.sentiment_level
        or crowded_active != meta.sentiment_crowded
        or freeze_active != meta.sentiment_freeze
    ):
        meta = replace(
            meta,
            regime_state=eff_reg,
            sentiment_level=eff_sent_lvl,
            sentiment_crowded=crowded_active,
            sentiment_freeze=freeze_active,
        )
    if (not meta.is_etf) and (meta.has_earnings_within_5d or meta.has_major_unlock_or_veto):
        return None
    sigs = evaluate_symbol_pods(df, meta, benchmark_df=benchmark_df)
    if not sigs:
        return None
    if crowded_active and not meta.is_etf:
        kept_sigs: list[PodSignal] = []
        for s_item in sigs:
            if s_item.chase_allowed:
                s_item = replace(s_item, chase_allowed=False)
                if not s_item.in_buy_zone:
                    continue
            kept_sigs.append(s_item)
        if not kept_sigs:
            ev["pod_overheat_frozen"] = True
            ev.pop("strategy_pod", None)
            return None
        sigs = kept_sigs
    merged = merge_symbol_pod_signals(sigs)
    payload = serialize_pod_signal(merged)
    ev["strategy_pod"] = payload
    ev["pod_label"] = merged.tactical_tag
    ev["tactical_tag"] = merged.tactical_tag
    ev["tactic"] = merged.tactical_tag
    if merged.pod_id == "etf_momentum" or "etf_momentum" in merged.pod_ids:
        ev["etf_momentum_score"] = merged.pod_score
    qs = ev.get("quant_signals")
    if not isinstance(qs, dict):
        qs = {}
    qs["pod_id"] = merged.pod_id
    qs["pod_ids"] = list(merged.pod_ids)
    qs["tactical_tag"] = merged.tactical_tag
    qs["pod_in_buy_zone"] = merged.in_buy_zone
    if meta.is_etf:
        qs["etf_settlement_label"] = track_info["etf_settlement_label"]
        qs["is_intraday_t0"] = track_info["is_intraday_t0"]
    ev["quant_signals"] = qs
    return merged


def reconcile_pod_exit_with_trade_plan(ev: dict[str, Any], market: str) -> None:
    """Unify rounding precision and protective stop hierarchy between `strategy_pod.exit_contract` & `trade_plan`.

    Eliminates two-stop card confusion (e.g. ¥26.86 vs ¥27.65) and 1-cent List/Detail rounding splits:
      - Normalizes `exit_contract.stop_price` & `trade_plan.stop_loss` to identical market display precision.
      - Adopts the stricter (higher) protective stop as the primary execution stop whenever compatible with
        the buy zone, or explicitly annotates `stop_hierarchy` when a tighter tactical stop coexists with a
        deeper pullback structural floor.
    """
    sp = ev.get("strategy_pod")
    tp = ev.get("trade_plan")
    if not isinstance(sp, dict) or not isinstance(tp, dict):
        return
    ec = sp.get("exit_contract")
    if not isinstance(ec, dict):
        return

    mkt_u = str(market or ev.get("market") or "CN").strip().upper()
    px = float(tp.get("price") or sp.get("last_close") or 0.0)
    if px <= 0.0:
        return
    nd = 2 if (mkt_u == "US" or px >= 10.0) else 3

    sp_cp = dict(sp)
    ec_cp = dict(ec)
    if sp_cp.get("buy_zone_low") is not None:
        sp_cp["buy_zone_low"] = round(float(sp_cp["buy_zone_low"]), nd)
    if sp_cp.get("buy_zone_high") is not None:
        sp_cp["buy_zone_high"] = round(float(sp_cp["buy_zone_high"]), nd)

    raw_pod_stop = float(ec_cp.get("raw_pod_stop_price") or ec_cp.get("stop_price") or 0.0)
    struct_stop = round(float(tp.get("structural_stop_loss") or tp.get("stop_loss") or 0.0), nd)
    struct_anchor = str(tp.get("structural_stop_anchor_label") or tp.get("stop_loss_anchor_label") or tp.get("support_1_label") or "日线结构止损")
    tp.setdefault("structural_stop_loss", struct_stop)
    tp.setdefault("structural_stop_anchor_label", struct_anchor)

    if raw_pod_stop <= 0.0:
        sp_cp["exit_contract"] = ec_cp
        ev["strategy_pod"] = sp_cp
        return

    pod_stop_r = round(raw_pod_stop, nd)
    ec_cp["raw_pod_stop_price"] = pod_stop_r
    ec_cp["stop_price"] = pod_stop_r
    in_bz = bool(sp_cp.get("in_buy_zone"))
    pod_tag = str(sp_cp.get("tactical_tag") or sp_cp.get("pod_label") or "战术").strip()
    b_lo = float(tp.get("ideal_buy_low") or px)
    b_hi = float(tp.get("ideal_buy_high") or px)

    if 0.0 < pod_stop_r < px:
        pod_risk_frac = (px - pod_stop_r) / px
        if pod_stop_r > struct_stop + 1e-6 and 0.006 <= pod_risk_frac <= 0.125:
            if in_bz or pod_stop_r < b_lo * 0.996:
                tp["stop_loss"] = pod_stop_r
                tp["stop_pct_from_now"] = round(pod_risk_frac * 100.0, 2)
                tp["stop_loss_anchor_label"] = f"{pod_tag}契约紧止损"
                if b_lo <= pod_stop_r:
                    step_up = 0.002 if nd == 3 else 0.02
                    safe_lo = round(max(pod_stop_r + step_up, px * (1.0 - min(0.025, pod_risk_frac * 0.55))), nd)
                    tp["ideal_buy_low"] = min(safe_lo, round(px, nd))
                    tp["ideal_buy_high"] = max(round(b_hi, nd), tp["ideal_buy_low"])
                b_mid_new = 0.5 * (float(tp.get("ideal_buy_low") or px) + float(tp.get("ideal_buy_high") or px))
                if b_mid_new > 0:
                    tp["stop_width_pct"] = round(max(0.0, (b_mid_new - pod_stop_r) / b_mid_new * 100.0), 2)
                ec_cp["stop_price"] = pod_stop_r
                ec_cp["stop_hierarchy"] = "UNIFIED_POD_PRIMARY"
            else:
                tp["stop_loss"] = struct_stop
                tp["stop_pct_from_now"] = round(max(0.0, (px - struct_stop) / px * 100.0), 2)
                ec_cp["stop_hierarchy"] = "TACTICAL_TIGHTER_PULLBACK_FLOOR"
        elif 0.0 < pod_stop_r < struct_stop - 1e-6 < px:
            # Structural / board-capped stop is ALREADY tighter than raw tactical stop -> unify to stricter stop!
            tp["stop_loss"] = struct_stop
            tp["stop_pct_from_now"] = round(max(0.0, (px - struct_stop) / px * 100.0), 2)
            ec_cp["stop_price"] = struct_stop
            ec_cp["stop_hierarchy"] = "UNIFIED_STRUCTURAL_STRICTER"
        else:
            tp["stop_loss"] = struct_stop
            tp["stop_pct_from_now"] = round(max(0.0, (px - struct_stop) / px * 100.0), 2)
            ec_cp["stop_price"] = struct_stop if abs(pod_stop_r - struct_stop) <= 0.01 else pod_stop_r
            ec_cp["stop_hierarchy"] = "UNIFIED_EQUAL"

    is_etf_ev = bool(ev.get("is_etf")) or str(ev.get("asset_class") or "equity").strip().lower() == "etf"
    osr_raw = ev.get("osr")
    osr_ok = True
    if osr_raw is not None and not isinstance(osr_raw, bool):
        try:
            osr_ok = float(osr_raw) < 0.85
        except (TypeError, ValueError):
            osr_ok = True
    eff_stop = float(tp.get("stop_loss") or 0.0)
    if (
        not is_etf_ev
        and bool(sp_cp.get("pod_id"))
        and not bool(ev.get("overhead_supply_veto"))
        and osr_ok
        and 0.0 < eff_stop < px
    ):
        buy_mid = 0.5 * (float(tp.get("ideal_buy_low") or px) + float(tp.get("ideal_buy_high") or px))
        old_t1 = float(tp.get("target_1") or 0.0)
        old_t2 = float(tp.get("target_2") or 0.0)
        risk_unit = max(px - eff_stop, px * 0.022)
        if old_t1 <= px or (old_t1 - buy_mid) < 1.45 * max(buy_mid - eff_stop, px * 0.02):
            ref_mid = max(buy_mid, px - 0.25 * risk_unit)
            tp["target_1"] = round(max(old_t1, ref_mid + 1.65 * risk_unit), nd)
            tp["target_2"] = round(max(old_t2, float(tp["target_1"]) * 1.03, ref_mid + 2.60 * risk_unit), nd)

    sp_cp["exit_contract"] = ec_cp
    ev["strategy_pod"] = sp_cp
