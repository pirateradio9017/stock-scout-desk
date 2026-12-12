"""Stateful Position Lifecycle & Anti-Whipsaw Exit State Machine (SSOT for US T+0 & CN T+1).

Eliminates intraday stop-loss & main-board flip-flopping across both US (T+0) and A-Shares (T+1):
1. Entry-vs-Exit Hard Decoupling:
   When `current_price > stop_loss`, new-entry filters (`tier == 'D'`, B-tier `net_rr < 1.0`, unclosed intraday
   `ice_veto` / `sharp_drop` / `imminent_2d`) NEVER trigger red stop-out alerts on held positions.
2. Two-Tier Stop + Opening Whip-Saw Filter (US 09:30–09:50 ET / CN 09:30–09:45 CST):
   - Catastrophic Hard Stop (`stop_loss * (1 - max(1.0%, 0.45 * ATR%))`, 0.6% for ETFs): 0-delay immediate exit + latch.
   - Marginal Stop Probe (`catastrophic_stop < price <= stop_loss`): first sample inside opening window (or `<0.15%`
     mid-day micro-pierce) emits amber `STOP_BREACH_PENDING` (`刺破止损·待确认`); 2nd consecutive pulse (>=20s apart)
     confirms exit and latches for the day.
3. A-Share T+1 Physical Settlement & Limit-Down Lock Awareness:
   - Same-day CN picks (`INTRADAY_PRIOR`, e.g. 10:15 morning picks, or `lot_buy_date == trade_date`) cannot be sold
     until T+1 under SSE/SZSE rules: breaking stop emits `T+1锁仓破位·禁补仓` (forbidding averaging-down / fake T+0
     and queuing next-morning call-auction exit) instead of impossible same-day sell orders.
   - Detects A-share 10%/20% limit-down board lock (`跌停封死·挂单排撤` for T+1 unlocked holdings vs
     `T+1锁仓跌停·禁补仓` for same-day T+1 locked lots).
4. Main-Board Intraday Circuit-Breaker Latch & Bounded Intraday Volume Projection:
   - Projects unclosed intraday cumulative volume via market elapsed-time volume curves (capped at `1.15x MA20`) so
     early-morning low cumulative volume NEVER triggers fake `veto_broken_bounce` (`vol_ratio20 < 0.85`), without
     artificially inflating normal volume into fake `veto_stagnation` (`>= 1.65x`).
   - Latches confirmed main-board `top_picks` invalidations per official batch (`generated_at`) so an evicted card
     NEVER flickers back onto the buy board 90s later to trap T+1 buyers.
5. Intraday One-Way Exit Latch & 8-Point Schmitt-Trigger Hysteresis (`<56` downgrade vs `>=64` upgrade).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
TZ_CN = timezone(timedelta(hours=8))
TZ_ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Single Source of Truth (SSOT): Asset Track (Equity vs ETF) & Intraday T+0
# ---------------------------------------------------------------------------
# SSE/SZSE real settlement rules:
# - Ordinary A-share stock ETFs (510*/512*/515*/560*/588*/159915 etc.) are T+1!
# - ONLY Cross-border QDII (513*), Bond/Money (511*), Gold/Commodity (518*),
#   and explicitly whitelisted SZSE 159* cross-border/gold/commodity/bond ETFs settle T+0.
CN_ETF_PREFIXES: tuple[str, ...] = ("51", "56", "58", "15")
CN_T0_ETF_PREFIXES: tuple[str, ...] = ("511", "513", "518")
CN_T0_SZ_ETFS: frozenset[str] = frozenset({
    # SZSE Gold & Commodity Futures ETFs (T+0)
    "159934", "159937", "159812", "159830", "159831", "159834",
    "159980", "159981", "159985",
    # SZSE Cross-border QDII ETFs (HK/US/Japan/Global, T+0)
    "159920", "159941", "159501", "159506", "159509", "159513", "159518",
    "159529", "159570", "159605", "159607", "159612", "159632", "159636",
    "159655", "159659", "159696", "159718", "159740", "159741", "159742",
    "159792", "159866", "159892",
    # SZSE Bond & Money-Market ETFs (T+0)
    "159001", "159003", "159005", "159649", "159650", "159651", "159816", "159972",
})
US_KNOWN_ETFS: frozenset[str] = frozenset({
    # Core broad / style / factor ETFs
    "SPY", "QQQ", "QQQM", "VOO", "VTI", "RSP", "IWM", "MDY", "IJR", "DIA",
    "IWF", "IWD", "MTUM", "QUAL", "VIG", "VYM", "MOAT", "SCHD", "USMV", "SPLV",
    # Core sector & thematic ETFs
    "SMH", "SOXX", "XSD", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP",
    "XLU", "XLB", "XLRE", "XLC", "IGV", "CIBR", "HACK", "SKYY", "BOTZ", "AIQ",
    "ARKK", "QTUM", "KBE", "KRE", "XOP", "USO", "URA", "NLR", "TAN", "XBI",
    "IBB", "IHI", "ITA", "XAR", "PAVE", "GRID", "JETS", "XRT", "ITB", "XHB",
    "COPX", "CPER", "XME", "LIT", "IYR",
    # Rates, gold, commodities, crypto & international ETFs
    "TLT", "IEF", "SHY", "SGOV", "BIL", "AGG", "LQD", "TIP", "HYG",
    "GLD", "IAU", "SLV", "GDX", "GDXJ", "SIL", "DBC", "IBIT", "FBTC",
    "EFA", "EEM", "EWJ", "EWY", "EWT", "INDA", "VGK", "EWZ", "KWEB", "FXI",
    "MCHI", "ASHR", "YINN",
    # Leveraged / inverse ETFs
    "TQQQ", "SQQQ", "SOXL", "SOXS", "UVXY", "VIXY",
})
HEDGE_ETF_BARE_SYMS: frozenset[str] = frozenset({
    "510880", "512890", "515080", "515180", "518880", "517520",
    "511010", "511260", "511090", "511360", "159934", "159937",
    "GLD", "IAU", "TLT", "IEF", "SHY", "SGOV", "BIL", "AGG", "LQD", "TIP", "USMV", "SPLV",
})


def classify_asset_track(
    symbol: str,
    market: str = "CN",
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Single Source of Truth (SSOT) classifying equity vs ETF track and real exchange T+0 vs T+1 settlement.

    - US: All equities & ETFs settle T+0 (`is_intraday_t0=True`). ETFs are recognized via
      `meta` (`quoteType`/`type`/`asset_type == 'ETF'`, `asset_class == 'etf'`, `is_etf == True`)
      OR membership in `US_KNOWN_ETFS`.
    - CN: Ordinary A-share stock ETFs (`510*/512*/515*/560*/588*/159915` etc.) are `is_etf=True, is_intraday_t0=False` (T+1!).
      ONLY cross-border QDII (`513*`), bond/money (`511*`), gold/commodity (`518*`), and explicitly whitelisted
      SZSE `159*` T+0 ETFs (`CN_T0_SZ_ETFS`) are `is_etf=True, is_intraday_t0=True`.
    """
    sym_u = str(symbol or "").strip().upper()
    bare = sym_u.split(".", 1)[0]
    m_dict = meta if isinstance(meta, Mapping) else {}
    mkt_raw = str(market or m_dict.get("market") or "").strip().upper()
    if mkt_raw in {"US", "CN"}:
        mkt = mkt_raw
    elif sym_u.endswith((".SH", ".SZ", ".BJ")) or (len(bare) == 6 and bare.isdigit()):
        mkt = "CN"
    else:
        mkt = "US"

    meta_qt = str(
        m_dict.get("quoteType")
        or m_dict.get("quote_type")
        or m_dict.get("asset_type")
        or m_dict.get("type")
        or ""
    ).strip().upper()
    meta_ac = str(m_dict.get("asset_class") or "").strip().lower()
    meta_is_etf = bool(
        m_dict.get("is_etf") is True
        or meta_ac == "etf"
        or meta_qt == "ETF"
    )

    if mkt == "US":
        is_etf = bool(meta_is_etf or bare in US_KNOWN_ETFS)
        is_intraday_t0 = True
    else:
        is_cn_code_etf = bool(len(bare) == 6 and bare.isdigit() and bare.startswith(CN_ETF_PREFIXES))
        is_etf = bool(is_cn_code_etf or meta_is_etf)
        is_intraday_t0 = bool(
            is_etf
            and (bare.startswith(CN_T0_ETF_PREFIXES) or bare in CN_T0_SZ_ETFS)
        )

    is_hedge_etf = bool(
        is_etf
        and (
            m_dict.get("is_hedge_etf") is True
            or str(m_dict.get("category") or "").strip().lower() == "hedge"
            or str(m_dict.get("signal_track") or "").strip().upper() == "DEFENSIVE_HEDGE"
            or bare in HEDGE_ETF_BARE_SYMS
        )
    )
    etf_settlement_label = ("T+0回转" if is_intraday_t0 else "行业/宽基ETF") if is_etf else ""
    return {
        "symbol": sym_u,
        "bare_symbol": bare,
        "market": mkt,
        "asset_track": "ETF" if is_etf else "EQUITY",
        "asset_class": "etf" if is_etf else "equity",
        "is_etf": is_etf,
        "is_intraday_t0": is_intraday_t0,
        "settlement_cycle": "T+0" if is_intraday_t0 else "T+1",
        "etf_settlement_label": etf_settlement_label,
        "is_hedge_etf": is_hedge_etf,
    }

US_OPENING_GRACE_MINUTES = 20  # 09:30:00 - 09:49:59 ET
CN_OPENING_GRACE_MINUTES = 15  # 09:30:00 - 09:44:59 CST
MIN_PROBE_CONFIRM_INTERVAL_SEC = 20.0
HYSTERESIS_DOWNGRADE_SCORE = 56.0
HYSTERESIS_UPGRADE_SCORE = 64.0

_LIFECYCLE_LOCK = threading.RLock()
_LIFECYCLE_MEM: dict[str, dict[str, dict[str, Any]]] = {}
_LIFECYCLE_LOADED_DIRS: set[str] = set()


@dataclass(slots=True, frozen=True)
class HoldingLifecycleDecision:
    status: str
    status_cn: str
    note: str
    catastrophic_stop: float | None
    latched_exit: bool
    probe_count: int
    in_opening_grace: bool
    t1_locked: bool = False
    limit_down_locked: bool = False


@dataclass(slots=True, frozen=True)
class MainBoardBreakerDecision:
    action: str  # "INVALIDATE" | "OPENING_BUFFER_HOLD"
    latched: bool
    probe_count: int
    in_opening_grace: bool
    reason_override: str = ""


def _sf(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _state_file_path(market: str, state_dir: Path | None = None) -> Path:
    base = state_dir if state_dir is not None else DATA_DIR
    return base / f"holding_lifecycle_state_{market.upper()}.json"


def _bucket_id(market: str, state_dir: Path | None = None) -> str:
    base = (state_dir if state_dir is not None else DATA_DIR).resolve()
    return f"{base.as_posix()}::{market.upper()}"


def _entry_key(trade_date: str, scope: str, symbol: str, stop_loss: float) -> str:
    stop_tok = f"{round(max(0.0, stop_loss), 3):.3f}"
    return f"{trade_date[:10]}|{scope.upper()}|{symbol.upper()}|{stop_tok}"


def _board_breaker_key(trade_date: str, batch_id: str, symbol: str) -> str:
    clean_batch = str(batch_id or trade_date)[:28].replace("|", "_")
    return f"{trade_date[:10]}|MAIN_BOARD|{clean_batch}|{symbol.upper()}"


def reset_holding_lifecycle_memory() -> None:
    """Clear in-memory lifecycle cache (used by deterministic test fixtures)."""
    with _LIFECYCLE_LOCK:
        _LIFECYCLE_MEM.clear()
        _LIFECYCLE_LOADED_DIRS.clear()


def _ensure_bucket_loaded(market: str, state_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    mkt = market.upper()
    bid = _bucket_id(mkt, state_dir)
    with _LIFECYCLE_LOCK:
        if bid not in _LIFECYCLE_LOADED_DIRS:
            _LIFECYCLE_LOADED_DIRS.add(bid)
            bucket: dict[str, dict[str, Any]] = {}
            can_read_disk = (state_dir is not None) or (os.environ.get("SCOUT_NO_CACHE_WRITE") != "1")
            fp = _state_file_path(mkt, state_dir)
            if can_read_disk and fp.is_file():
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                        for k, v in raw["entries"].items():
                            if isinstance(v, dict):
                                bucket[str(k)] = dict(v)
                except Exception:
                    bucket = {}
            _LIFECYCLE_MEM[bid] = bucket
        return _LIFECYCLE_MEM.setdefault(bid, {})


def _persist_bucket(market: str, trade_date: str, state_dir: Path | None = None) -> None:
    if state_dir is None and os.environ.get("SCOUT_NO_CACHE_WRITE") == "1":
        return
    mkt = market.upper()
    bid = _bucket_id(mkt, state_dir)
    fp = _state_file_path(mkt, state_dir)
    with _LIFECYCLE_LOCK:
        raw_bucket = dict(_LIFECYCLE_MEM.get(bid) or {})
        all_dates = sorted({k.split("|", 1)[0] for k in raw_bucket.keys() if "|" in k})
        keep_dates = set(all_dates[-5:])
        if trade_date:
            keep_dates.add(trade_date[:10])
        pruned = {k: v for k, v in raw_bucket.items() if k.split("|", 1)[0] in keep_dates}
        _LIFECYCLE_MEM[bid] = pruned
        payload = {"schema": 1, "market": mkt, "updated_date": trade_date[:10], "entries": pruned}
    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        tmp = fp.with_name(f".{fp.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, fp)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    except Exception:
        pass


def is_in_opening_grace_window(market: str, now_utc: datetime | None) -> bool:
    """True during the high-noise opening stop-sweep window (US 09:30–09:50 ET, CN 09:30–09:45 CST)."""
    if now_utc is None:
        return False
    dt_utc = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    mkt = str(market or "US").upper()
    if mkt == "US":
        loc = dt_utc.astimezone(TZ_ET)
        if loc.weekday() >= 5:
            return False
        mins = loc.hour * 60 + loc.minute
        return (9 * 60 + 30) <= mins < (9 * 60 + 30 + US_OPENING_GRACE_MINUTES)
    loc_cn = dt_utc.astimezone(TZ_CN)
    if loc_cn.weekday() >= 5:
        return False
    mins_cn = loc_cn.hour * 60 + loc_cn.minute
    return (9 * 60 + 30) <= mins_cn < (9 * 60 + 30 + CN_OPENING_GRACE_MINUTES)


def estimate_intraday_expected_volume_share(market: str, now_utc: datetime | None) -> float:
    """Empirical U-shaped cumulative intraday volume share (0.08..1.0) for CN (240m) and US (390m) regular sessions."""
    if now_utc is None:
        return 1.0
    dt_utc = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    mkt = str(market or "CN").upper()
    if mkt == "CN":
        loc = dt_utc.astimezone(TZ_CN)
        if loc.weekday() >= 5:
            return 1.0
        m = loc.hour * 60 + loc.minute + loc.second / 60.0
        if m < 9 * 60 + 30:
            return 1.0
        if m <= 11 * 60 + 30:
            el = m - (9 * 60 + 30)
        elif m < 13 * 60:
            el = 120.0
        elif m <= 15 * 60:
            el = 120.0 + (m - 13 * 60)
        else:
            return 1.0
        # Piecewise empirical A-share cumulative turnover curve (240 trading minutes)
        knots_t = (0.0, 15.0, 30.0, 60.0, 120.0, 180.0, 210.0, 240.0)
        knots_s = (0.06, 0.14, 0.24, 0.38, 0.56, 0.74, 0.85, 1.00)
        for i in range(len(knots_t) - 1):
            if el <= knots_t[i + 1]:
                w = (el - knots_t[i]) / max(1e-6, knots_t[i + 1] - knots_t[i])
                return round(max(0.08, min(1.0, knots_s[i] + w * (knots_s[i + 1] - knots_s[i]))), 4)
        return 1.0

    loc_us = dt_utc.astimezone(TZ_ET)
    if loc_us.weekday() >= 5:
        return 1.0
    m_us = loc_us.hour * 60 + loc_us.minute + loc_us.second / 60.0
    if m_us < 9 * 60 + 30 or m_us >= 16 * 60:
        return 1.0
    el_us = m_us - (9 * 60 + 30)
    # Piecewise empirical US regular-session U-shaped cumulative volume curve (390 trading minutes)
    us_t = (0.0, 15.0, 30.0, 60.0, 120.0, 240.0, 330.0, 360.0, 390.0)
    us_s = (0.06, 0.13, 0.20, 0.31, 0.46, 0.67, 0.81, 0.88, 1.00)
    for i in range(len(us_t) - 1):
        if el_us <= us_t[i + 1]:
            w = (el_us - us_t[i]) / max(1e-6, us_t[i + 1] - us_t[i])
            return round(max(0.08, min(1.0, us_s[i] + w * (us_s[i + 1] - us_s[i]))), 4)
    return 1.0


def normalize_intraday_bar_volume_for_eval(
    df: Any,
    *,
    market: str,
    now_utc: datetime | None,
    is_intraday: bool,
) -> Any:
    """Project unclosed intraday last-bar volume up to at most `1.15x MA20` to eliminate fake low-volume `veto_broken_bounce`
    without ever inflating normal volume into fake heavy-volume `veto_stagnation` (`>= 1.65x`)."""
    if not is_intraday or now_utc is None or df is None or len(df) < 22 or "volume" not in df.columns:
        return df
    share = estimate_intraday_expected_volume_share(market, now_utc)
    if share >= 0.96 or share <= 0.0:
        return df
    try:
        vols = df["volume"].to_numpy(dtype=float, copy=False)
        raw_last = float(vols[-1])
        prior_slice = vols[-21:-1]
        valid_prior = prior_slice[prior_slice > 0]
        if raw_last <= 0 or len(valid_prior) < 10:
            return df
        v_ma20 = float(valid_prior.mean())
        if v_ma20 <= 0 or raw_last >= v_ma20 * 1.15:
            return df
        eff_vol = max(raw_last, min(raw_last / share, v_ma20 * 1.15))
        if eff_vol <= raw_last * 1.01:
            return df
        out = df.copy()
        idx_last = out.index[-1]
        scale_v = eff_vol / raw_last
        out.loc[idx_last, "volume"] = round(eff_vol, 1)
        if "amount" in out.columns:
            raw_amt = _sf(out.loc[idx_last, "amount"], 0.0)
            if raw_amt > 0:
                out.loc[idx_last, "amount"] = round(raw_amt * scale_v, 2)
        return out
    except Exception:
        return df


def is_cn_spot_limit_down_locked(
    symbol: str,
    current_price: float,
    *,
    prev_close: float = 0.0,
    high_price: float = 0.0,
    asset_class: str = "equity",
    bid1_volume: float | None = None,
) -> bool:
    """Detect whether an A-share equity/ETF is pinned at its rounded 10%/20% limit-down board."""
    if current_price <= 0 or prev_close <= 0:
        return False
    sym_u = str(symbol or "").strip().upper()
    track_info = classify_asset_track(sym_u, "CN", {"asset_class": asset_class})
    is_etf = bool(track_info["is_etf"])
    bare = str(track_info["bare_symbol"])
    if is_etf:
        mult = 0.20 if bare.startswith(("588", "589", "159915", "159949")) else 0.10
        tick_factor = 1000.0
        tol = 0.0015
    else:
        mult = 0.20 if bare.startswith(("300", "301", "302", "688", "689")) else 0.10
        tick_factor = 100.0
        tol = 0.012
    lim_dn = math.floor(prev_close * (1.0 - mult) * tick_factor + 0.5000001) / tick_factor
    if current_price > lim_dn + tol:
        return False
    if bid1_volume is not None and bid1_volume > 0:
        return False
    # One-price limit-down board or pinned at limit-down
    if high_price > 0 and high_price <= lim_dn + tol:
        return True
    return current_price <= lim_dn + tol


def _format_local_hhmm(market: str, now_utc: datetime | None) -> str:
    dt_utc = (
        (now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc))
        if now_utc is not None
        else datetime.now(timezone.utc)
    )
    if str(market or "US").upper() == "US":
        return dt_utc.astimezone(TZ_ET).strftime("%H:%M ET")
    return dt_utc.astimezone(TZ_CN).strftime("%H:%M")


def compute_catastrophic_stop_price(
    stop_loss: float,
    *,
    asset_class: str = "equity",
    atr_pct: float | None = None,
) -> float:
    """Compute catastrophic instant-exit line below `stop_loss` (`max(1.0%, 0.45 * ATR%)` equity; `0.6%` ETF)."""
    if stop_loss <= 0 or not math.isfinite(stop_loss):
        return 0.0
    is_etf = str(asset_class or "equity").lower() == "etf"
    if is_etf:
        buf = 0.006
        if atr_pct is not None and atr_pct > 0:
            buf = max(0.005, min(0.015, 0.45 * float(atr_pct)))
    else:
        buf = 0.012
        if atr_pct is not None and atr_pct > 0:
            buf = max(0.010, min(0.025, 0.45 * float(atr_pct)))
    return round(stop_loss * (1.0 - buf), 4)


def evaluate_holding_lifecycle_state(
    *,
    market: str,
    symbol: str,
    scope: str = "INCUMBENT",
    current_price: float,
    stop_loss: float,
    new_stop_loss: float | None = None,
    prev_close: float = 0.0,
    high_price: float = 0.0,
    asset_class: str = "equity",
    atr_pct: float | None = None,
    conviction_tier: str | None = None,
    conviction_score: int | float | None = None,
    net_rr: float | None = None,
    blacklist_veto: bool = False,
    ext_gap_below_stop: bool = False,
    cn_event_severe: bool = False,
    cn_event_reason: str = "",
    chase_hot: bool = False,
    fade_or_tail: bool = False,
    is_tail_window: bool = False,
    ice_veto: bool = False,
    sharp_drop: bool = False,
    imminent_earnings_2d: bool = False,
    retained_in_current: bool = False,
    rr_or_plan_only_cap: bool = False,
    rr_or_plan_reason: str = "",
    reason_hint: str = "",
    prior_status: str | None = None,
    lot_buy_date: str = "",
    trade_date: str = "",
    now_utc: datetime | None = None,
    is_intraday_live: bool = False,
    persist_state: bool = True,
    state_dir: Path | None = None,
) -> HoldingLifecycleDecision:
    """Single Source of Truth (SSOT) state machine for prior-day & earlier-session holding tracking (US T+0 & CN T+1)."""
    mkt = str(market or "US").strip().upper()
    sym = str(symbol or "").strip().upper()
    sc = str(scope or "INCUMBENT").strip().upper()
    cur_sym = "$" if mkt == "US" else "¥"
    px = _sf(current_price, 0.0)
    sl = _sf(stop_loss, 0.0)
    cat_stop = compute_catastrophic_stop_price(sl, asset_class=asset_class, atr_pct=atr_pct) if sl > 0 else None
    tier_u = str(conviction_tier or "").strip().upper()
    score_txt = f"{int(round(float(conviction_score)))}分" if conviction_score is not None else "--"
    tier_badge = f"{tier_u}级 {score_txt}".strip() if tier_u else score_txt
    in_open_grace = is_in_opening_grace_window(mkt, now_utc) if (is_intraday_live and now_utc is not None) else False
    eval_epoch = (
        (now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)).timestamp()
        if now_utc is not None
        else time.time()
    )
    hhmm_lbl = _format_local_hhmm(mkt, now_utc)
    stop_lbl_noun = "早盘止损" if sc == "INTRADAY_PRIOR" else "原止损位"

    # A-Share T+1 physical lock: same-day purchases (e.g. CN 10:15 morning picks tracked in INTRADAY_PRIOR,
    # or any CN T+1 lot with lot_buy_date == trade_date) cannot be sold until T+1 call auction!
    # Reuses SSOT `classify_asset_track` so T+0 QDII/Bond/Gold ETFs are exempt while ordinary CN stock ETFs remain T+1.
    asset_track = classify_asset_track(sym, mkt, {"asset_class": asset_class})
    is_cn_equity_t1 = (
        mkt == "CN"
        and not bool(asset_track["is_intraday_t0"])
        and (sc == "INTRADAY_PRIOR" or (bool(lot_buy_date and trade_date) and lot_buy_date[:10] == trade_date[:10]))
    )
    is_lim_dn_locked = (
        mkt == "CN"
        and is_cn_spot_limit_down_locked(
            sym,
            px,
            prev_close=_sf(prev_close, 0.0),
            high_price=_sf(high_price, 0.0),
            asset_class=asset_class,
        )
    )

    if is_lim_dn_locked:
        exit_cn = "T+1锁仓跌停·禁补仓" if is_cn_equity_t1 else "跌停封死·挂单排撤"
    elif is_cn_equity_t1:
        exit_cn = "T+1锁仓破位·禁补仓"
    else:
        exit_cn = "触发止损/风控退出" if sc == "INTRADAY_PRIOR" else "触发风控/止损离场"

    use_store = bool(persist_state and trade_date and sym)
    ekey = _entry_key(trade_date, sc, sym, sl) if use_store else ""
    mem_entry: dict[str, Any] = {}
    if use_store:
        with _LIFECYCLE_LOCK:
            bucket = _ensure_bucket_loaded(mkt, state_dir)
            mem_entry = dict(bucket.get(ekey) or {})

    # 1. Intraday One-Way Exit Latch: never reverse a confirmed exit on the same trading day
    if mem_entry.get("latched_exit"):
        lat_hhmm = str(mem_entry.get("latched_hhmm") or hhmm_lbl)
        trig_px = _sf(mem_entry.get("trigger_price"), px)
        lat_kind = str(mem_entry.get("latch_kind") or "STOP")
        lat_rsn = str(mem_entry.get("latch_reason") or "")
        saved_cn = str(mem_entry.get("last_status_cn") or exit_cn)
        eff_lat_cn = exit_cn if is_lim_dn_locked else saved_cn
        if is_lim_dn_locked:
            note_lat = (
                f"现价 {cur_sym}{px:.2f} 封死跌停且当日新仓受 T+1 锁定不可卖，严禁补仓接刀，列入次日集合竞价优先纠错"
                if is_cn_equity_t1
                else f"现价 {cur_sym}{px:.2f} 触及跌停板封死（流动性受限），已持老仓挂单排队/开板即走，严禁抄底补仓"
            )
        elif lat_kind == "STOP" and sl > 0 and px > sl:
            if is_cn_equity_t1:
                note_lat = (
                    f"已于 {lat_hhmm} 跌破{stop_lbl_noun} {cur_sym}{sl:.2f}（触发价 {cur_sym}{trig_px:.2f}）；"
                    f"A股当日新仓 T+1 锁仓期内严禁加仓做假T+0，反抽至 {cur_sym}{px:.2f} 仍待次日开盘复核去留"
                )
            else:
                note_lat = (
                    f"已于 {lat_hhmm} 确认跌破{stop_lbl_noun} {cur_sym}{sl:.2f}（触发价 {cur_sym}{trig_px:.2f}）锁定离场；"
                    f"现反抽至 {cur_sym}{px:.2f} 按纪律当日不反悔追回"
                )
        elif lat_kind == "STOP" and sl > 0 and px > 0:
            if is_cn_equity_t1:
                note_lat = (
                    f"现价 {cur_sym}{px:.2f} 跌破{stop_lbl_noun} {cur_sym}{sl:.2f}（{lat_hhmm} 已锁定）；"
                    f"A股当日新仓受 T+1 锁定今日不可卖，严禁逆势补仓摊平，列入次日竞价/开盘优先纠错（仅原有老底仓可先减）"
                )
            else:
                note_lat = f"现价 {cur_sym}{px:.2f} 跌破{stop_lbl_noun} {cur_sym}{sl:.2f}（已于 {lat_hhmm} 确认锁定），按纪律止损离场"
        else:
            note_lat = lat_rsn or "触发硬风控排雷，当日已锁定离场"
        if use_store and px > 0:
            with _LIFECYCLE_LOCK:
                b_lat = _ensure_bucket_loaded(mkt, state_dir)
                if ekey in b_lat:
                    b_lat[ekey] = {
                        **b_lat[ekey],
                        "last_status_cn": eff_lat_cn,
                        "last_price": round(px, 4),
                        "last_note": note_lat,
                        "t1_locked": is_cn_equity_t1,
                        "limit_down_locked": is_lim_dn_locked,
                        "updated_epoch": round(eval_epoch, 3),
                    }
            _persist_bucket(mkt, trade_date, state_dir)
        return HoldingLifecycleDecision(
            status="EXIT_STOP_OR_VETO",
            status_cn=eff_lat_cn,
            note=note_lat,
            catastrophic_stop=cat_stop,
            latched_exit=True,
            probe_count=int(mem_entry.get("probe_count") or 2),
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
            limit_down_locked=is_lim_dn_locked,
        )

    def _save_state(
        st_code: str,
        st_cn_val: str,
        note_val: str,
        *,
        latch: bool = False,
        latch_kind: str = "STOP",
        latch_reason: str = "",
        probes: int = 0,
        probe_epoch: float = 0.0,
    ) -> None:
        if not use_store:
            return
        upd = {
            "symbol": sym,
            "scope": sc,
            "trade_date": trade_date[:10],
            "stop_loss": round(sl, 4),
            "last_status": st_code,
            "last_status_cn": st_cn_val,
            "last_note": note_val,
            "last_price": round(px, 4) if px > 0 else None,
            "latched_exit": bool(latch),
            "latch_kind": latch_kind if latch else "",
            "latch_reason": latch_reason if latch else "",
            "latched_hhmm": hhmm_lbl if latch else str(mem_entry.get("latched_hhmm") or ""),
            "trigger_price": round(px, 4) if (latch and px > 0) else mem_entry.get("trigger_price"),
            "probe_count": int(probes),
            "last_probe_epoch": round(probe_epoch, 3) if probe_epoch > 0 else 0.0,
            "t1_locked": is_cn_equity_t1,
            "limit_down_locked": is_lim_dn_locked,
            "updated_epoch": round(eval_epoch, 3),
        }
        with _LIFECYCLE_LOCK:
            b_ref = _ensure_bucket_loaded(mkt, state_dir)
            b_ref[ekey] = upd
        _persist_bucket(mkt, trade_date, state_dir)

    # 2. A-Share Limit-Down Board Lock (immediate high-priority liquidity lock alert)
    if is_lim_dn_locked:
        ld_note = (
            f"现价 {cur_sym}{px:.2f} 封死跌停且当日新仓受 T+1 锁定不可卖，严禁补仓接刀，列入次日集合竞价优先纠错"
            if is_cn_equity_t1
            else f"现价 {cur_sym}{px:.2f} 触及跌停板封死（流动性受限），已持老仓挂单排队/盯防撬板即走，严禁抄底补仓"
        )
        _save_state("EXIT_STOP_OR_VETO", exit_cn, ld_note, latch=True, latch_kind="LIMIT_DOWN", latch_reason=ld_note, probes=2)
        return HoldingLifecycleDecision(
            status="EXIT_STOP_OR_VETO",
            status_cn=exit_cn,
            note=ld_note,
            catastrophic_stop=cat_stop,
            latched_exit=True,
            probe_count=2,
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
            limit_down_locked=True,
        )

    # 3. Genuine Non-Price Hard Risk Vetoes (compliance blacklist / overnight stop gap / severe exchange filing)
    hard_event_reason = ""
    if ext_gap_below_stop:
        hard_event_reason = "扩展盘/夜盘跳空跌破原止损位，按纪律离场"
    elif blacklist_veto:
        hard_event_reason = reason_hint or "触发合规黑名单/退市风控否决，按纪律离场"
    elif mkt == "CN" and cn_event_severe:
        ev_core = cn_event_reason or reason_hint or "公告高危风险"
        hard_event_reason = (
            f"A股重度事件排雷({ev_core})；当日新仓受 T+1 锁定严禁补仓，次日竞价优先纠错离场"
            if is_cn_equity_t1
            else f"A股重度事件排雷({ev_core})，按纪律离场"
        )

    if hard_event_reason:
        _save_state("EXIT_STOP_OR_VETO", exit_cn, hard_event_reason, latch=True, latch_kind="EVENT", latch_reason=hard_event_reason, probes=2)
        return HoldingLifecycleDecision(
            status="EXIT_STOP_OR_VETO",
            status_cn=exit_cn,
            note=hard_event_reason,
            catastrophic_stop=cat_stop,
            latched_exit=True,
            probe_count=2,
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
            limit_down_locked=False,
        )

    # 4. Two-Tier Stop-Loss Evaluation (Catastrophic Instant Exit vs Opening Whip-Saw Confirmation Buffer)
    if sl > 0 and px > 0 and px <= sl:
        breach_pct = (sl - px) / sl
        is_catastrophic = bool(cat_stop is not None and px <= cat_stop)
        prev_probes = int(mem_entry.get("probe_count") or 0)
        prev_probe_ep = _sf(mem_entry.get("last_probe_epoch"), 0.0)
        if prev_probes <= 0 or (eval_epoch - prev_probe_ep) >= MIN_PROBE_CONFIRM_INTERVAL_SEC:
            cur_probes = prev_probes + 1
            eff_probe_ep = eval_epoch
        else:
            cur_probes = prev_probes
            eff_probe_ep = prev_probe_ep

        needs_second_confirm = bool(
            not is_catastrophic
            and cur_probes < 2
            and (
                in_open_grace
                or (is_intraday_live and now_utc is not None and breach_pct < 0.0015)
            )
        )
        if needs_second_confirm:
            pending_cn = "T+1刺破止损·禁补仓" if is_cn_equity_t1 else "刺破止损·待确认"
            if is_cn_equity_t1:
                pending_note = (
                    f"盘中现价 {cur_sym}{px:.2f} 微刺{stop_lbl_noun} {cur_sym}{sl:.2f}；"
                    f"当日新仓受 T+1 锁定不可卖，严禁盘中补仓摊平，待下次采样确认"
                )
            elif in_open_grace and cat_stop is not None:
                win_m = US_OPENING_GRACE_MINUTES if mkt == "US" else CN_OPENING_GRACE_MINUTES
                pending_note = (
                    f"开盘{win_m}分防扫损窗内现价 {cur_sym}{px:.2f} 轻微刺破{stop_lbl_noun} {cur_sym}{sl:.2f}"
                    f"（未破灾难线 {cur_sym}{cat_stop:.2f}），待下次脉冲确认防开盘假摔"
                )
            else:
                pending_note = (
                    f"盘中现价 {cur_sym}{px:.2f} 微刺{stop_lbl_noun} {cur_sym}{sl:.2f}"
                    f"（偏离 {breach_pct * 100.0:.2f}%），待下次脉冲采样确认防单笔毛刺"
                )
            _save_state(
                "STOP_BREACH_PENDING",
                pending_cn,
                pending_note,
                latch=False,
                probes=cur_probes,
                probe_epoch=eff_probe_ep,
            )
            return HoldingLifecycleDecision(
                status="STOP_BREACH_PENDING",
                status_cn=pending_cn,
                note=pending_note,
                catastrophic_stop=cat_stop,
                latched_exit=False,
                probe_count=cur_probes,
                in_opening_grace=in_open_grace,
                t1_locked=is_cn_equity_t1,
                limit_down_locked=False,
            )

        if is_cn_equity_t1:
            stop_note = (
                f"现价 {cur_sym}{px:.2f} 跌破{stop_lbl_noun} {cur_sym}{sl:.2f}；"
                f"A股当日新仓受 T+1 锁定今日不可卖，严禁逆势补仓摊平，列入次日竞价/开盘优先纠错（仅原有老底仓可先减）"
            )
        else:
            stop_note = f"现价 {cur_sym}{px:.2f} 跌破{stop_lbl_noun} {cur_sym}{sl:.2f}，按纪律止损离场"
        _save_state(
            "EXIT_STOP_OR_VETO",
            exit_cn,
            stop_note,
            latch=True,
            latch_kind="STOP",
            latch_reason=stop_note,
            probes=max(2, cur_probes),
            probe_epoch=eff_probe_ep,
        )
        return HoldingLifecycleDecision(
            status="EXIT_STOP_OR_VETO",
            status_cn=exit_cn,
            note=stop_note,
            catastrophic_stop=cat_stop,
            latched_exit=True,
            probe_count=max(2, cur_probes),
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
            limit_down_locked=False,
        )

    # 5. Price is ABOVE stop_loss (any prior unconfirmed opening pierce recovered cleanly -> reset probe_count=0)
    if sc == "INTRADAY_PRIOR" and retained_in_current:
        ret_cn = "本批续选保留"
        ret_note = f"本批继续入选核心推票（实时 {tier_badge}），原止损参考 {cur_sym}{sl:.2f}"
        _save_state("RETAINED", ret_cn, ret_note, probes=0)
        return HoldingLifecycleDecision(
            status="RETAINED",
            status_cn=ret_cn,
            note=ret_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
        )

    if chase_hot:
        rsn_ch = reason_hint or "急涨/过热防追高门控"
        if sc == "INTRADAY_PRIOR":
            ch_code = "HOLD_OUT_OF_ZONE"
            ch_cn = "已涨超买区·勿新追"
            ch_note = f"因{rsn_ch}未续选新开仓（结构未破，实时 {tier_badge}）；已买者守原止损 {cur_sym}{sl:.2f}"
        else:
            ch_code = "HOLD_TRIM"
            ch_cn = "冲高分批止盈(勿新追)"
            ch_note = f"已持仓可沿移动止损持有/分批兑现（新开仓因{rsn_ch}勿追高 · 实时 {tier_badge}）"
        _save_state(ch_code, ch_cn, ch_note, probes=0)
        return HoldingLifecycleDecision(
            status=ch_code,
            status_cn=ch_cn,
            note=ch_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
        )

    if fade_or_tail:
        rsn_fd = reason_hint or "放量冲高回落警戒"
        if sc == "INTRADAY_PRIOR":
            fd_code = "HOLD_WATCH"
            fd_cn = "冲高回落/尾盘警戒" if is_tail_window else "盘中冲高回落/VWAP警戒"
            fd_note = f"{rsn_fd}，未续选新开仓；已买者守原止损 {cur_sym}{sl:.2f} 观察承接"
        elif not ice_veto and tier_u != "D":
            fd_code = "HOLD_TRIM"
            fd_cn = "冲高分批止盈(勿新追)"
            fd_note = f"已持仓可沿移动止损持有/分批兑现（新开仓因{rsn_fd}勿追高 · 实时 {tier_badge}）"
        else:
            fd_code = "HOLD_WATCH"
            fd_cn = "转弱观察(守止损)"
            fd_note = f"盘中冲高回落转弱（实时 {tier_badge}），未破原止损 {cur_sym}{sl:.2f} 暂观察不加仓"
        _save_state(fd_code, fd_cn, fd_note, probes=0)
        return HoldingLifecycleDecision(
            status=fd_code,
            status_cn=fd_cn,
            note=fd_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
        )

    # 6. Schmitt-Trigger Hysteresis (`56` downgrade vs `64` upgrade) between HOLD_HEALTHY and HOLD_WATCH
    has_soft_caution = bool(ice_veto or sharp_drop or imminent_earnings_2d)
    prev_st = str(mem_entry.get("last_status") or prior_status or "").upper()
    if conviction_score is not None:
        score_val = float(conviction_score)
    else:
        score_val = 78.0 if tier_u == "A" else (66.0 if tier_u == "B" else (52.0 if tier_u == "C" else 40.0))

    rr_ok = (net_rr is None) or (float(net_rr) >= 1.0) or (sc == "INTRADAY_PRIOR")
    if has_soft_caution:
        is_healthy = False
    elif prev_st == "HOLD_HEALTHY":
        is_healthy = bool(score_val >= HYSTERESIS_DOWNGRADE_SCORE and tier_u != "D")
    elif prev_st == "HOLD_WATCH":
        is_healthy = bool(tier_u in {"A", "B"} and score_val >= HYSTERESIS_UPGRADE_SCORE and rr_ok)
    else:
        is_healthy = bool(tier_u in {"A", "B"} and rr_ok)

    if is_healthy:
        ref_def_sl = _sf(new_stop_loss, sl) if (_sf(new_stop_loss, 0.0) > 0) else sl
        if sc == "INTRADAY_PRIOR":
            ok_cn = "结构健康·轮换让位"
            ok_note = f"未触发风控（实时 {tier_badge}），因本批组合名额/赔率排序轮换未续选；已买者守原止损 {cur_sym}{sl:.2f}"
        else:
            ok_cn = "继续持有/跟踪"
            ok_note = (
                f"结构健康（实时 {tier_badge}），防守参考 {cur_sym}{ref_def_sl:.2f}"
                if ref_def_sl > 0
                else f"结构健康（实时 {tier_badge}）"
            )
        _save_state("HOLD_HEALTHY", ok_cn, ok_note, probes=0)
        return HoldingLifecycleDecision(
            status="HOLD_HEALTHY",
            status_cn=ok_cn,
            note=ok_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
            t1_locked=is_cn_equity_t1,
        )

    # 7. Stable HOLD_WATCH
    if sc == "INTRADAY_PRIOR":
        if rr_or_plan_only_cap:
            w_cn = "新买赔率偏紧·守原止损"
            rr_txt = rr_or_plan_reason or "新买赔率偏紧"
            w_note = f"结构未破，仅新开仓{rr_txt}未续选（实时 {tier_badge}）；已买者守原止损 {cur_sym}{sl:.2f} 暂不加仓"
        else:
            w_cn = "动能转弱·守止损"
            caut = reason_hint or "动能转弱降级观察"
            w_note = f"{caut}（实时 {tier_badge}）；未破早盘止损 {cur_sym}{sl:.2f} 暂观察不加仓"
    else:
        w_cn = "转弱观察(守止损)"
        if imminent_earnings_2d:
            caut_inc = "临近财报窗口(<=2天)"
        elif sharp_drop:
            caut_inc = "盘中波动偏大/回撤承压"
        elif ice_veto:
            caut_inc = reason_hint or "盘中量价承压(待收盘确认)"
        elif tier_u in {"A", "B"} and not rr_ok:
            caut_inc = "新开仓扣费盈亏比偏紧"
        else:
            caut_inc = reason_hint or "动能转弱"
        sl_clause = f"未破原止损 {cur_sym}{sl:.2f} 守止损观察、不加仓" if sl > 0 else "暂观察不加仓"
        w_note = f"{caut_inc}（实时 {tier_badge}），{sl_clause}"

    _save_state("HOLD_WATCH", w_cn, w_note, probes=0)
    return HoldingLifecycleDecision(
        status="HOLD_WATCH",
        status_cn=w_cn,
        note=w_note,
        catastrophic_stop=cat_stop,
        latched_exit=False,
        probe_count=0,
        in_opening_grace=in_open_grace,
        t1_locked=is_cn_equity_t1,
    )


def evaluate_main_board_intraday_breaker(
    *,
    market: str,
    symbol: str,
    trade_date: str,
    batch_id: str,
    is_hard_bad_now: bool,
    current_price: float,
    orig_stop: float,
    asset_class: str = "equity",
    atr_pct: float | None = None,
    blacklist_veto: bool = False,
    cn_event_severe: bool = False,
    limit_down_locked: bool = False,
    raw_reason: str = "",
    now_utc: datetime | None = None,
    is_intraday_live: bool = True,
    persist_state: bool = True,
    state_dir: Path | None = None,
) -> MainBoardBreakerDecision:
    """One-way batch circuit-breaker latch + opening grace buffer for actionable main-board `top_picks` cards.

    Prevents a main-board recommendation card from flickering into `0% 盘中风控熔断` and hopping back onto
    `top_picks` 90 seconds later (critical for A-share T+1 where a false re-entry traps buyers until tomorrow).
    """
    mkt = str(market or "CN").strip().upper()
    sym = str(symbol or "").strip().upper()
    px = _sf(current_price, 0.0)
    sl = _sf(orig_stop, 0.0)
    in_open_grace = is_in_opening_grace_window(mkt, now_utc) if (is_intraday_live and now_utc is not None) else False
    eval_epoch = (
        (now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)).timestamp()
        if now_utc is not None
        else time.time()
    )
    hhmm_lbl = _format_local_hhmm(mkt, now_utc)

    use_store = bool(persist_state and trade_date and batch_id and sym)
    bkey = _board_breaker_key(trade_date, batch_id, sym) if use_store else ""
    mem_b: dict[str, Any] = {}
    if use_store:
        with _LIFECYCLE_LOCK:
            bucket = _ensure_bucket_loaded(mkt, state_dir)
            mem_b = dict(bucket.get(bkey) or {})

    # 1. Already latched as invalidated on this official batch -> NEVER re-admit onto actionable buy board!
    if mem_b.get("latched_invalidated"):
        lat_t = str(mem_b.get("latched_hhmm") or hhmm_lbl)
        saved_r = str(mem_b.get("latch_reason") or raw_reason or "盘中已触发风控熔断锁定")
        if is_hard_bad_now and raw_reason:
            rsn_out = raw_reason
        else:
            rsn_out = (
                saved_r
                if ("已锁定" in saved_r or lat_t in saved_r)
                else f"{saved_r}（{lat_t} 熔断已锁定，反抽本批不恢复跟买）"
            )
        return MainBoardBreakerDecision(
            action="INVALIDATE",
            latched=True,
            probe_count=int(mem_b.get("probe_count") or 2),
            in_opening_grace=in_open_grace,
            reason_override=rsn_out,
        )

    if not is_hard_bad_now:
        if use_store and mem_b.get("probe_count"):
            with _LIFECYCLE_LOCK:
                b_ref = _ensure_bucket_loaded(mkt, state_dir)
                b_ref[bkey] = {**mem_b, "probe_count": 0, "last_probe_epoch": 0.0, "updated_epoch": round(eval_epoch, 3)}
            _persist_bucket(mkt, trade_date, state_dir)
        return MainBoardBreakerDecision(
            action="KEEP_HEALTHY",
            latched=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
        )

    # 2. `is_hard_bad_now` is True: check whether immediate eviction or opening-grace 1st-probe buffer applies
    cat_stop = compute_catastrophic_stop_price(sl, asset_class=asset_class, atr_pct=atr_pct) if sl > 0 else 0.0
    is_severe_instant = bool(
        blacklist_veto
        or cn_event_severe
        or limit_down_locked
        or (cat_stop > 0 and px > 0 and px <= cat_stop)
    )
    prev_p = int(mem_b.get("probe_count") or 0)
    prev_ep = _sf(mem_b.get("last_probe_epoch"), 0.0)
    if prev_p <= 0 or (eval_epoch - prev_ep) >= MIN_PROBE_CONFIRM_INTERVAL_SEC:
        cur_p = prev_p + 1
        eff_ep = eval_epoch
    else:
        cur_p = prev_p
        eff_ep = prev_ep

    if in_open_grace and not is_severe_instant and cur_p < 2:
        win_m = US_OPENING_GRACE_MINUTES if mkt == "US" else CN_OPENING_GRACE_MINUTES
        buf_rsn = f"开盘{win_m}分防抖观察（{raw_reason or '早盘波动'}，暂锁0%待二次确认，勿抢开盘冲动单）"
        if use_store:
            with _LIFECYCLE_LOCK:
                b_ref = _ensure_bucket_loaded(mkt, state_dir)
                b_ref[bkey] = {
                    "symbol": sym,
                    "trade_date": trade_date[:10],
                    "batch_id": batch_id,
                    "latched_invalidated": False,
                    "probe_count": cur_p,
                    "last_probe_epoch": round(eff_ep, 3),
                    "updated_epoch": round(eval_epoch, 3),
                }
            _persist_bucket(mkt, trade_date, state_dir)
        return MainBoardBreakerDecision(
            action="OPENING_BUFFER_HOLD",
            latched=False,
            probe_count=cur_p,
            in_opening_grace=True,
            reason_override=buf_rsn,
        )

    # Confirm invalidation and latch for this official batch
    if use_store:
        with _LIFECYCLE_LOCK:
            b_ref = _ensure_bucket_loaded(mkt, state_dir)
            b_ref[bkey] = {
                "symbol": sym,
                "trade_date": trade_date[:10],
                "batch_id": batch_id,
                "latched_invalidated": True,
                "latched_hhmm": hhmm_lbl,
                "latch_reason": raw_reason or "触发盘中风控熔断",
                "trigger_price": round(px, 4) if px > 0 else None,
                "probe_count": max(2, cur_p),
                "last_probe_epoch": round(eff_ep, 3),
                "updated_epoch": round(eval_epoch, 3),
            }
        _persist_bucket(mkt, trade_date, state_dir)

    return MainBoardBreakerDecision(
        action="INVALIDATE",
        latched=True,
        probe_count=max(2, cur_p),
        in_opening_grace=in_open_grace,
        reason_override=raw_reason,
    )


def overlay_persisted_lifecycle_on_snapshot(
    snapshot: dict[str, Any] | None,
    market: str,
    *,
    state_dir: Path | None = None,
) -> None:
    """Fast (<0.2ms, zero network) read-path sync ensuring cold/disk snapshot reads NEVER revert a latched exit or main-board breaker."""
    if not isinstance(snapshot, dict):
        return
    mkt = str(market or snapshot.get("market") or "US").strip().upper()
    trade_date = str(snapshot.get("date") or "")[:10]
    if not trade_date:
        return
    cur_sym = "$" if mkt == "US" else "¥"

    with _LIFECYCLE_LOCK:
        bucket = dict(_ensure_bucket_loaded(mkt, state_dir))
    if not bucket:
        return

    # 1. Overlay latched main-board invalidations so cold disk reads never flash an already-breaker-evicted card back as BUY
    batch_id = str(snapshot.get("generated_at") or trade_date)
    existing_inv = snapshot.get("live_invalidated_picks")
    inv_list: list[dict[str, Any]] = list(existing_inv) if isinstance(existing_inv, list) else []
    inv_seen = {str(x.get("symbol") or "").upper() for x in inv_list if isinstance(x, dict) and x.get("symbol")}
    evicted_any_main = False

    for board_k in ("top_picks", "tech_top_picks", "etf_top_picks"):
        arr = snapshot.get(board_k)
        if not isinstance(arr, list) or not arr:
            continue
        kept_b: list[dict[str, Any]] = []
        for it in arr:
            if not isinstance(it, dict) or not it.get("symbol"):
                kept_b.append(it)
                continue
            sym_b = str(it["symbol"]).upper()
            bkey = _board_breaker_key(trade_date, batch_id, sym_b)
            bent = bucket.get(bkey)
            if isinstance(bent, dict) and bent.get("latched_invalidated"):
                evicted_any_main = True
                if sym_b not in inv_seen:
                    inv_seen.add(sym_b)
                    cp = dict(it)
                    lat_t = str(bent.get("latched_hhmm") or "")
                    rsn_b = str(bent.get("latch_reason") or "触发盘中风控熔断")
                    cp["position_pct"] = 0.0
                    cp["target_position_pct"] = 0.0
                    cp["executable_position_pct"] = 0.0
                    cp["position_label"] = "0% 盘中风控熔断 · 严禁跟买"
                    cp["position_tone"] = "terra"
                    cp["live_status"] = "INVALIDATED"
                    cp["live_status_reason"] = f"{rsn_b}（{lat_t} 熔断已锁定）" if lat_t else rsn_b
                    cp["from_top_picks"] = board_k == "top_picks"
                    inv_list.append(cp)
                continue
            kept_b.append(it)
        snapshot[board_k] = kept_b
    if evicted_any_main:
        snapshot["live_invalidated_picks"] = inv_list

    # 2. Overlay holding tracking rows (`incumbent_tracking` & `intraday_prior_picks`)
    for list_key, sc, stop_field, px_ref_field, chg_field in (
        ("incumbent_tracking", "INCUMBENT", "prev_stop", "prev_price", "chg_since_prev_pct"),
        ("intraday_prior_picks", "INTRADAY_PRIOR", "prior_stop", "prior_price", "chg_since_prior_pct"),
    ):
        rows = snapshot.get(list_key)
        if not isinstance(rows, list) or not rows:
            continue
        for row in rows:
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            sym = str(row["symbol"]).upper()
            sl = _sf(row.get(stop_field), 0.0)
            ekey = _entry_key(trade_date, sc, sym, sl)
            ent = bucket.get(ekey)
            if not isinstance(ent, dict):
                continue
            saved_px = _sf(ent.get("last_price"), 0.0)
            cur_px = _sf(row.get("current_price"), 0.0)
            eff_px = cur_px if (row.get("live_synced_at") and cur_px > 0) else (saved_px if saved_px > 0 else cur_px)
            if eff_px > 0:
                row["current_price"] = round(eff_px, 3)
                ref_p = _sf(row.get(px_ref_field), 0.0)
                if ref_p > 0:
                    row[chg_field] = round((eff_px / ref_p - 1.0) * 100.0, 2)

            if ent.get("latched_exit"):
                is_t1 = bool(ent.get("t1_locked"))
                is_ld = bool(ent.get("limit_down_locked"))
                default_cn = (
                    ("T+1锁仓跌停·禁补仓" if is_t1 else "跌停封死·挂单排撤")
                    if is_ld
                    else ("T+1锁仓破位·禁补仓" if is_t1 else ("触发止损/风控退出" if sc == "INTRADAY_PRIOR" else "触发风控/止损离场"))
                )
                row["status"] = "EXIT_STOP_OR_VETO"
                row["status_cn"] = str(ent.get("last_status_cn") or default_cn)
                row["latched_exit"] = True
                row["t1_locked"] = is_t1
                lat_hhmm = str(ent.get("latched_hhmm") or "")
                trig_px = _sf(ent.get("trigger_price"), eff_px)
                if str(ent.get("latch_kind") or "STOP") == "STOP" and sl > 0 and eff_px > sl:
                    noun = "早盘止损" if sc == "INTRADAY_PRIOR" else "原止损位"
                    if is_t1:
                        row["note"] = (
                            f"已于 {lat_hhmm} 跌破{noun} {cur_sym}{sl:.2f}（触发价 {cur_sym}{trig_px:.2f}）；"
                            f"A股当日新仓 T+1 锁仓期内严禁加仓做假T+0，反抽至 {cur_sym}{eff_px:.2f} 仍待次日开盘复核去留"
                        )
                    else:
                        row["note"] = (
                            f"已于 {lat_hhmm} 确认跌破{noun} {cur_sym}{sl:.2f}（触发价 {cur_sym}{trig_px:.2f}）锁定离场；"
                            f"现反抽至 {cur_sym}{eff_px:.2f} 按纪律当日不反悔追回"
                        )
                else:
                    row["note"] = str(ent.get("last_note") or row.get("note") or "")
            elif not row.get("live_synced_at") and ent.get("last_status"):
                row["status"] = str(ent["last_status"])
                row["status_cn"] = str(ent.get("last_status_cn") or row.get("status_cn") or ent["last_status"])
                if ent.get("last_note"):
                    row["note"] = str(ent["last_note"])


def trim_holding_lifecycle_memory() -> None:
    """Release disk-backed holding lifecycle ledger mirrors from RAM after rebalance."""
    with _LIFECYCLE_LOCK:
        _LIFECYCLE_MEM.clear()
        _LIFECYCLE_LOADED_DIRS.clear()
