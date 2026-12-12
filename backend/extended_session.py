"""US Extended-Hours & 24/5 Overnight (Blue Ocean / Bruce ATS) Live Quote & Execution Guard.

Provides three-tier resilient, zero-API-key real-time extended session pricing for US equities & ETFs:
  Tier 1 (Primary, Batch): Robinhood MarketData Public API (`bounds=24_5`), delivering live
         24/5 Overnight (BOATS / Bruce ATS), Pre-Market (04:00-09:30 ET), and After-Hours
         (16:00-20:00 ET) prints plus Bid/Ask spread (bps) and millisecond UTC timestamps.
  Tier 2 (Fallback): Yahoo Finance v8 Chart (`includePrePost=true`, crumb-free), reading
         `fulldayPrice` (24h overnight) and latest extended 5m print.
  Tier 3 (Tertiary): Sina US Quote (`hq.sinajs.cn/list=gb_<sym>`) pre/post fallback.

Crucial Quant Discipline:
  Extended-hours / overnight quotes are NEVER blended directly into daily OHLCV bars (which would
  corrupt BBI/EMA/ATR/volume-ratio/distribution vetoes due to thin 1%-5% volume). Instead, they
  drive an independent `extended_session` execution & gap-risk guard layer.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time as dt_time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

TZ_ET = ZoneInfo("America/New_York")
TZ_CN = timezone(timedelta(hours=8))

_CNBC_BATCH_URL = "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
CNBC_NIGHT_MKT_TYPES: frozenset[str] = frozenset({"NIGHT_MKT", "OVERNIGHT", "OVERNIGHT_MKT", "24HR"})
MAX_EXTENDED_ABS_CHG_PCT = 250.0

_CALENDAR_PATH = Path(__file__).resolve().parent / "us_market_calendar.json"
try:
    _US_CALENDAR: dict[str, Any] = json.loads(_CALENDAR_PATH.read_text(encoding="utf-8")) if _CALENDAR_PATH.exists() else {}
except Exception:
    _US_CALENDAR = {}

_NIGHT_23H_CFG: dict[str, Any] = _US_CALENDAR.get("night_session_23h") or {}
NIGHT_SESSION_23H_EFFECTIVE_ET: datetime = datetime.fromisoformat(
    str(_NIGHT_23H_CFG.get("effective_start_et", "2026-12-06T21:00:00"))
).replace(tzinfo=TZ_ET)
EARLY_CLOSE_DATES: frozenset[date] = frozenset(
    date.fromisoformat(d_str)
    for d_str in (_US_CALENDAR.get("early_close_dates") or [])
)
EXTRA_HOLIDAYS: dict[date, str] = {
    date.fromisoformat(k): str(v)
    for k, v in (_US_CALENDAR.get("extra_holidays") or {}).items()
}

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
}

_EXT_CACHE_LOCK = threading.RLock()
_EXT_QUOTE_CACHE: dict[str, tuple[float, str, dict[str, Any]]] = {}
_EXT_FUTURES_CACHE: tuple[float, list[dict[str, Any]]] | None = None
_OVERSEAS_CHIP_CACHE: tuple[float, list[dict[str, Any]]] | None = None

EXT_QUOTE_TTL_SEC = 45.0
EXT_FUTURES_TTL_SEC = 60.0
OVERSEAS_CHIP_TTL_SEC = 180.0

SESSION_LABELS_CN: dict[str, str] = {
    "REGULAR": "美股盘中",
    "PRE_MARKET": "美股盘前",
    "AFTER_HOURS": "美股盘后",
    "NIGHT_SESSION": "美股23H夜盘",
    "OVERNIGHT": "美股夜盘(24h)",
    "DAILY_PAUSE": "美股日结暂停",
    "HOLIDAY": "美股休市",
    "CLOSED_WEEKEND": "美股休市",
}

VENUE_LABELS_CN: dict[str, str] = {
    "boats": "Blue Ocean夜盘",
    "bruce": "Bruce ATS夜盘",
    "consolidated": "全美综合扩展盘",
    "cnbc_ext": "全美综合扩展盘",
    "cnbc_night": "CNBC 23H夜盘",
    "nls": "Nasdaq直连",
    "yahoo_overnight": "Yahoo 23H夜盘",
    "yahoo_fullday": "Yahoo 24h夜盘",
    "yahoo_prepost": "Yahoo盘前/盘后",
    "sina_ext": "新浪盘前/盘后",
}


def _to_et(dt: datetime | None = None) -> datetime:
    if dt is None:
        return datetime.now(TZ_ET)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).astimezone(TZ_ET)
    return dt.astimezone(TZ_ET)


def _easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_weekday(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (nth - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


@lru_cache(maxsize=16)
def get_us_holidays_for_year(year: int) -> dict[date, str]:
    """Return observed NYSE full-day holidays in `year` (honors NYSE Rule 7.2: Dec 31 prior to Saturday Jan 1 stays open)."""
    holidays: dict[date, str] = {}
    nyd_obs = _observed_weekday(date(year, 1, 1))
    if nyd_obs.year == year:
        holidays[nyd_obs] = "New Year's Day"
    holidays[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    holidays[_nth_weekday(year, 2, 0, 3)] = "Presidents' Day"
    holidays[_easter_sunday(year) - timedelta(days=2)] = "Good Friday"
    holidays[_last_weekday(year, 5, 0)] = "Memorial Day"
    if year >= 2022:
        holidays[_observed_weekday(date(year, 6, 19))] = "Juneteenth"
    holidays[_observed_weekday(date(year, 7, 4))] = "Independence Day"
    holidays[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    holidays[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving Day"
    holidays[_observed_weekday(date(year, 12, 25))] = "Christmas Day"
    for hd, nm in EXTRA_HOLIDAYS.items():
        if hd.year == year:
            holidays[hd] = nm
    return holidays


def is_us_market_holiday(d: date) -> bool:
    return d in get_us_holidays_for_year(d.year)


def get_us_holiday_name(d: date) -> str | None:
    return get_us_holidays_for_year(d.year).get(d)


def is_us_trading_day(d: date) -> bool:
    return d.weekday() < 5 and not is_us_market_holiday(d)


def get_last_us_trading_day(d: date) -> date:
    cur = d
    for _ in range(14):
        if is_us_trading_day(cur):
            return cur
        cur -= timedelta(days=1)
    return d


def get_next_us_trading_day(d: date, *, strict: bool = False) -> date:
    cur = d + timedelta(days=1) if strict else d
    for _ in range(14):
        if is_us_trading_day(cur):
            return cur
        cur += timedelta(days=1)
    return cur


def get_us_market_close(d: date) -> dt_time:
    return dt_time(13, 0) if d in EARLY_CLOSE_DATES else dt_time(16, 0)


def get_us_after_hours_close(d: date) -> dt_time:
    """NYSE/Nasdaq post-market closes at 17:00 ET on 13:00 ET early-close half-days, else 20:00 ET."""
    return dt_time(17, 0) if get_us_market_close(d).hour == 13 else dt_time(20, 0)


def is_cme_futures_open(dt: datetime | None = None) -> bool:
    """Return True when CME Globex equity/commodity futures are open (Sun 18:00 ET -> Fri 17:00 ET)."""
    et = _to_et(dt)
    d = et.date()
    t = et.time()
    wd = et.weekday()
    if wd == 5:
        return False
    if wd == 6:
        if t < dt_time(18, 0):
            return False
        next_hol = get_us_holiday_name(d + timedelta(days=1))
        return next_hol not in {"New Year's Day", "Christmas Day"}
    if wd == 4 and t >= dt_time(17, 0):
        return False
    if dt_time(17, 0) <= t < dt_time(18, 0):
        return False
    hol = get_us_holiday_name(d)
    if hol in {"New Year's Day", "Good Friday", "Christmas Day"}:
        if t < dt_time(18, 0):
            return False
        return is_us_trading_day(d + timedelta(days=1))
    if hol is not None and dt_time(13, 0) <= t < dt_time(18, 0):
        return False
    return True


def is_23h_trading_active(dt: datetime | None = None) -> bool:
    """Return True once US 23/5 trading (effective 2026-12-06 21:00 ET) is in force."""
    return _to_et(dt) >= NIGHT_SESSION_23H_EFFECTIVE_ET


def get_us_trade_date(dt: datetime | None = None) -> date:
    """Return valid exchange trade date in ET (rolls to next trading day during 23/5 night, falls back to last trading day on weekend/holiday)."""
    et = _to_et(dt)
    d = et.date()
    if et >= NIGHT_SESSION_23H_EFFECTIVE_ET and et.time() >= dt_time(21, 0):
        next_day = d + timedelta(days=1)
        if is_us_trading_day(next_day):
            return next_day
    if not is_us_trading_day(d):
        return get_last_us_trading_day(d)
    return d


def is_daily_clearing_pause(dt: datetime | None = None) -> bool:
    """Return True during the 23/5 workday 20:00-21:00 ET clearing/maintenance pause (Mon-Thu trading evenings only)."""
    et = _to_et(dt)
    if et < NIGHT_SESSION_23H_EFFECTIVE_ET:
        return False
    t = et.time()
    d = et.date()
    return (
        dt_time(20, 0) <= t < dt_time(21, 0)
        and is_us_trading_day(d)
        and is_us_trading_day(d + timedelta(days=1))
    )


def is_us_cash_overnight_symbol(sym: str) -> bool:
    """Return True if symbol is a US cash equity/ETF eligible for 23/5 Night Session prints."""
    s = (sym or "").strip().upper()
    if not s or any(ch in s for ch in ("^", "=")) or s.endswith((".SH", ".SZ", "-USD")):
        return False
    return True


def extract_yahoo_overnight_quote(
    meta: dict[str, Any],
    reg_price: float | None,
    *,
    now_utc: datetime,
) -> tuple[float, float, datetime] | None:
    """Extract live US 23/5 Night Session price from Yahoo chart/spark meta.

    CRITICAL: Yahoo's `fulldayChangePercent` is unreliable (measures vs T-2 close before 03:55 ET
    and resets to 0.0 at 03:55 ET). Always compute change manually vs `regularMarketPrice`.
    """
    if not isinstance(meta, dict) or reg_price is None or reg_price <= 0:
        return None
    if not meta.get("hasPrePostMarketData"):
        return None
    ov_px = _safe_float(meta.get("overnightMarketPrice"))
    ov_ts = meta.get("overnightMarketTime")
    if ov_px is not None and ov_px > 0:
        cand_px = ov_px
        if isinstance(ov_ts, (int, float)) and ov_ts > 0:
            ts_dt = datetime.fromtimestamp(int(ov_ts), tz=timezone.utc)
            if ts_dt > now_utc + timedelta(seconds=30):
                ts_dt = now_utc
        else:
            ts_dt = now_utc
    else:
        cand_px = _safe_float(meta.get("fulldayPrice"))
        ts_dt = now_utc
    if cand_px is None or cand_px <= 0:
        return None
    ratio = cand_px / reg_price
    if ratio < 0.15 or ratio > 3.5:
        return None
    chg = ((cand_px / reg_price) - 1.0) * 100.0
    if not math.isfinite(chg) or abs(chg) > MAX_EXTENDED_ABS_CHG_PCT:
        return None
    px_digits = 4 if cand_px < 10 else 2
    return round(cand_px, px_digits), round(chg, 2), ts_dt


def _safe_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def classify_us_session(now_et: datetime | None = None) -> dict[str, Any]:
    """Classify the current US market trading window in America/New_York (23/5 + NYSE holiday & early-close aware)."""
    dt = _to_et(now_et)
    d = dt.date()
    t = dt.time()
    wd = dt.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
    mins = dt.hour * 60 + dt.minute
    active_23h = dt >= NIGHT_SESSION_23H_EFFECTIVE_ET
    holiday_name = get_us_holiday_name(d)
    next_d = d + timedelta(days=1)
    next_hol_name = get_us_holiday_name(next_d)
    eff_holiday_name = holiday_name

    if active_23h:
        # 23/5 schedule effective 2026-12-06 21:00 ET:
        #   21:00-24:00 ET -> NIGHT_SESSION if next calendar day is a US trading day
        #   00:00-04:00 ET -> NIGHT_SESSION if today is a US trading day
        #   20:00-21:00 ET -> DAILY_PAUSE only on a US trading day ahead of another US trading day
        if t >= dt_time(21, 0):
            if is_us_trading_day(next_d):
                code = "NIGHT_SESSION"
            elif next_hol_name is not None:
                code = "HOLIDAY"
                eff_holiday_name = next_hol_name
            else:
                code = "CLOSED_WEEKEND"
        elif t < dt_time(4, 0):
            if is_us_trading_day(d):
                code = "TRANSITION_PAUSE" if t >= dt_time(3, 55) else "NIGHT_SESSION"
            else:
                code = "HOLIDAY" if holiday_name else "CLOSED_WEEKEND"
        elif holiday_name is not None:
            code = "HOLIDAY"
        elif wd >= 5:
            code = "CLOSED_WEEKEND"
        else:
            close_t = get_us_market_close(d)
            ah_end_t = get_us_after_hours_close(d)
            if dt_time(4, 0) <= t < dt_time(9, 30):
                code = "PRE_MARKET"
            elif dt_time(9, 30) <= t < close_t:
                code = "REGULAR"
            elif close_t <= t < ah_end_t:
                code = "AFTER_HOURS"
            elif dt_time(20, 0) <= t < dt_time(21, 0) and is_us_trading_day(next_d):
                code = "DAILY_PAUSE"
            elif next_hol_name is not None:
                code = "HOLIDAY"
                eff_holiday_name = next_hol_name
            else:
                code = "CLOSED_WEEKEND"
    else:
        # Pre-23/5 ATS 24/5 schedule (Sun 20:00 ET -> Fri 20:00 ET)
        if holiday_name is not None:
            if t >= dt_time(20, 0) and is_us_trading_day(next_d):
                code = "OVERNIGHT"
            else:
                code = "HOLIDAY"
        elif wd == 5:
            code = "CLOSED_WEEKEND"
        elif wd == 6:
            code = "OVERNIGHT" if (mins >= 20 * 60 and is_us_trading_day(next_d)) else "CLOSED_WEEKEND"
        elif wd == 4 and t >= get_us_after_hours_close(d):
            code = "CLOSED_WEEKEND"
        else:
            close_t = get_us_market_close(d)
            ah_end_t = get_us_after_hours_close(d)
            if dt_time(9, 30) <= t < close_t:
                code = "REGULAR"
            elif dt_time(4, 0) <= t < dt_time(9, 30):
                code = "PRE_MARKET"
            elif close_t <= t < ah_end_t:
                code = "AFTER_HOURS"
            elif t >= ah_end_t:
                if is_us_trading_day(next_d) and t >= dt_time(20, 0):
                    code = "OVERNIGHT"
                elif next_hol_name is not None:
                    code = "HOLIDAY"
                    eff_holiday_name = next_hol_name
                else:
                    code = "CLOSED_WEEKEND"
            else:
                code = "OVERNIGHT"

    weekday_cn = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[wd]
    next_td = get_next_us_trading_day(d, strict=not is_us_trading_day(d))
    label_cn = SESSION_LABELS_CN.get(code, code)
    if code == "TRANSITION_PAUSE":
        label_cn = "美股夜盘→盘前过渡暂停(03:55-04:00 ET)"
    elif code == "CLOSED_WEEKEND":
        label_cn = "美股周末休市"
    elif code == "HOLIDAY" and eff_holiday_name:
        label_cn = f"美股休市({eff_holiday_name})"

    return {
        "session": code,
        "label_cn": label_cn,
        "is_extended": code in {"PRE_MARKET", "AFTER_HOURS", "OVERNIGHT", "NIGHT_SESSION"},
        "is_overnight": code in {"OVERNIGHT", "NIGHT_SESSION"},
        "is_23h_active": active_23h,
        "is_daily_pause": code == "DAILY_PAUSE",
        "is_transition_pause": code == "TRANSITION_PAUSE",
        "is_holiday": code == "HOLIDAY",
        "is_weekend": code == "CLOSED_WEEKEND",
        "is_closed": code in {"CLOSED_WEEKEND", "HOLIDAY"},
        "holiday_name": eff_holiday_name if code == "HOLIDAY" else None,
        "weekday_cn": weekday_cn,
        "trade_date": get_us_trade_date(dt).isoformat(),
        "next_trading_day": next_td.isoformat(),
        "now_et": dt.strftime("%Y-%m-%d %H:%M ET"),
        "now_cn": dt.astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8"),
    }


def _classify_timestamp_session(ts_utc: datetime | None) -> str:
    if ts_utc is None:
        return "AFTER_HOURS"
    et = ts_utc.astimezone(TZ_ET)
    d = et.date()
    t = et.time()
    if et >= NIGHT_SESSION_23H_EFFECTIVE_ET:
        if t >= dt_time(21, 0):
            return "NIGHT_SESSION" if is_us_trading_day(d + timedelta(days=1)) else "CLOSED_WEEKEND"
        if t < dt_time(4, 0):
            if is_us_trading_day(d):
                return "TRANSITION_PAUSE" if t >= dt_time(3, 55) else "NIGHT_SESSION"
            return "CLOSED_WEEKEND"
    if not is_us_trading_day(d):
        if et.weekday() == 6 and t >= dt_time(20, 0) and is_us_trading_day(d + timedelta(days=1)):
            return "OVERNIGHT"
        return "HOLIDAY" if is_us_market_holiday(d) else "CLOSED_WEEKEND"
    close_t = get_us_market_close(d)
    ah_end_t = get_us_after_hours_close(d)
    if dt_time(9, 30) <= t < close_t:
        return "REGULAR"
    if dt_time(4, 0) <= t < dt_time(9, 30):
        return "PRE_MARKET"
    if close_t <= t < ah_end_t:
        return "AFTER_HOURS"
    if et >= NIGHT_SESSION_23H_EFFECTIVE_ET:
        if dt_time(20, 0) <= t < dt_time(21, 0) and is_us_trading_day(d + timedelta(days=1)):
            return "DAILY_PAUSE"
        return "CLOSED_WEEKEND"
    return "OVERNIGHT" if is_us_trading_day(d + timedelta(days=1)) else "CLOSED_WEEKEND"


def _parse_price_val(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    cleaned = str(raw).replace("$", "").replace(",", "").strip()
    if not cleaned:
        return None
    val = _safe_float(cleaned)
    return val if (val is not None and val > 0) else None


def _latest_regular_close_utc(now_et: datetime) -> datetime:
    """Return UTC timestamp of the most recent completed US regular session close (holiday & early-close aware)."""
    dt = _to_et(now_et)
    d = dt.date()
    t = dt.time()
    if is_us_trading_day(d) and t >= get_us_market_close(d):
        close_date = d
    else:
        close_date = d - timedelta(days=1)
        for _ in range(10):
            if is_us_trading_day(close_date):
                break
            close_date -= timedelta(days=1)
    close_t = get_us_market_close(close_date)
    return datetime(
        close_date.year, close_date.month, close_date.day, close_t.hour, close_t.minute, 0, tzinfo=TZ_ET
    ).astimezone(timezone.utc)


def _is_valid_post_close_print(
    t_ext: datetime | None,
    close_utc: datetime,
    ext_px: float | None,
    ref_close: float | None,
    *,
    now_utc: datetime | None = None,
    max_future_skew_sec: float = 120.0,
) -> bool:
    """Validate stub-tick bounds, strict post-close window, and reject future/clock-skewed prints."""
    if t_ext is None or ext_px is None or ref_close is None or ext_px <= 0 or ref_close <= 0:
        return False
    ratio = ext_px / ref_close
    if ratio < 0.15 or ratio > 3.5:
        return False
    t_ext_utc = t_ext.astimezone(timezone.utc)
    delta_sec = (t_ext_utc - close_utc).total_seconds()
    if delta_sec < 0.0:
        return False
    # Reject prints strictly beyond the next regular market open after close_utc (prevents multi-day future/stale prints)
    close_et = close_utc.astimezone(TZ_ET)
    next_td = get_next_us_trading_day(close_et.date(), strict=True)
    next_open_utc = datetime(next_td.year, next_td.month, next_td.day, 9, 30, 0, tzinfo=TZ_ET).astimezone(timezone.utc)
    if t_ext_utc > next_open_utc:
        return False
    # Reject prints ahead of current decision time beyond allowable clock skew
    if now_utc is not None:
        skew_sec = (t_ext_utc - now_utc.astimezone(timezone.utc)).total_seconds()
        if skew_sec > max_future_skew_sec:
            return False
    # Reject 16:00:00..16:00:10 ET closing-auction echo ticks with zero price move
    if delta_sec <= 10.0 and abs(ext_px - ref_close) < 1e-4:
        return False
    return True


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip()
    if not s or ("T" not in s and " " not in s):
        return None
    try:
        # Handle nanosecond ISO timestamps (2026-12-02T06:28:07.453224015Z) and -0500 offsets
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        elif len(s) >= 5 and s[-5] in "+-" and s[-4:].isdigit():
            s = s[:-2] + ":" + s[-2:]
        if "." in s:
            head, tail = s.split(".", 1)
            tz_pos = max(tail.find("+"), tail.find("-"))
            if tz_pos > 0:
                frac = tail[:tz_pos][:6]
                tz_part = tail[tz_pos:]
                s = f"{head}.{frac}{tz_part}"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _parse_cnbc_ext_ts(ext: dict[str, Any], now_et: datetime) -> datetime | None:
    t_iso = _parse_iso_utc(ext.get("last_time"))
    if t_iso is not None:
        return t_iso
    lt = str(ext.get("last_time") or "").strip()
    ltd = str(ext.get("last_timedate") or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", lt) and ltd:
        ltd_clean = re.sub(r"\s+(EST|EDT|ET)$", "", ltd, flags=re.IGNORECASE).strip()
        for fmt in ("%Y-%m-%d %I:%M %p", "%Y-%m-%d %I:%M%p", "%Y-%m-%d %I:%M:%S %p"):
            try:
                dt_et = datetime.strptime(f"{lt} {ltd_clean}", fmt).replace(tzinfo=TZ_ET)
                return dt_et.astimezone(timezone.utc)
            except ValueError:
                continue
    return None


def _to_rh_symbol(sym: str) -> str:
    """Convert Yahoo-style class ticker (BRK-B, BF-B) to Robinhood/CNBC dot syntax (BRK.B, BF.B)."""
    s = sym.strip().upper()
    if "-" in s and not s.startswith("^") and "=" not in s:
        parts = s.split("-", 1)
        if len(parts) == 2 and len(parts[1]) == 1 and parts[1].isalpha():
            return f"{parts[0]}.{parts[1]}"
    return s


def _to_sina_symbol(sym: str) -> str:
    """Convert US ticker (e.g. CSX, BRK-B, BF.B) to Sina US quote code (`gb_csx`, `gb_brk$b`)."""
    up = sym.strip().upper()
    if not up or up.startswith("^") or "=" in up or up.endswith((".SH", ".SZ")):
        return ""
    m = re.match(r"^([A-Z0-9]+)[-.]([A-Z])$", up)
    if m:
        return f"gb_{m.group(1).lower()}${m.group(2).lower()}"
    if "." in up or "-" in up:
        return f"gb_{up.lower().replace('-', '$').replace('.', '$')}"
    return f"gb_{up.lower()}"


def _parse_sina_ext_ts(raw_ts: str, raw_year: str, now_et: datetime) -> datetime | None:
    s = (raw_ts or "").strip()
    if not s:
        return None
    cleaned = re.sub(r"\s+(EST|EDT|ET)$", "", s, flags=re.IGNORECASE).strip()
    year = int(raw_year) if (raw_year and raw_year.isdigit() and len(raw_year) == 4) else now_et.year
    for fmt in ("%Y %b %d %I:%M%p", "%Y %b %d %I:%M %p", "%Y %b %d %I:%M:%S%p", "%Y %b %d %I:%M:%S %p"):
        try:
            dt_et = datetime.strptime(f"{year} {cleaned}", fmt).replace(tzinfo=TZ_ET)
            if (dt_et - now_et) > timedelta(days=2):
                dt_et = dt_et.replace(year=dt_et.year - 1)
            return dt_et.astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def _fetch_robinhood_24_5_chunk(
    symbols: list[str],
    timeout: float = 5.0,
    *,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    rh_to_orig: dict[str, str] = {}
    rh_syms: list[str] = []
    for sym in symbols:
        up = sym.strip().upper()
        if not up or up.startswith("^") or "=" in up or ("." in up and up.endswith((".SH", ".SZ"))):
            continue
        rh_s = _to_rh_symbol(up)
        if rh_s not in rh_to_orig:
            rh_to_orig[rh_s] = up
            rh_syms.append(rh_s)
    if not rh_syms:
        return {}

    url = "https://api.robinhood.com/marketdata/quotes/"
    try:
        resp = requests.get(
            url,
            params={"bounds": "24_5", "symbols": ",".join(rh_syms)},
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {}
        rows = resp.json().get("results") or []
    except Exception:
        return {}

    cur_utc = now_utc or datetime.now(timezone.utc)
    close_utc = _latest_regular_close_utc(cur_utc.astimezone(TZ_ET))
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        rh_sym = str(row.get("symbol") or "").strip().upper()
        orig_sym = rh_to_orig.get(rh_sym, rh_sym)
        if not orig_sym:
            continue

        ext_px = _safe_float(row.get("last_extended_hours_trade_price")) or _safe_float(
            row.get("last_non_reg_trade_price")
        )
        reg_last = _safe_float(row.get("last_trade_price"))
        prev_c = _safe_float(row.get("previous_close"))
        bid_px = _safe_float(row.get("bid_price"))
        ask_px = _safe_float(row.get("ask_price"))
        bid_sz = _safe_float(row.get("bid_size"))
        ask_sz = _safe_float(row.get("ask_size"))

        # Strictly separate venue execution timestamp from row message updated_at (NEVER disguise updated_at as trade time)
        t_ext = _parse_iso_utc(row.get("venue_last_non_reg_trade_time"))
        t_received = _parse_iso_utc(row.get("updated_at"))
        t_reg = _parse_iso_utc(row.get("venue_last_trade_time"))
        src_raw = str(row.get("last_non_reg_trade_price_source") or "consolidated").strip().lower()

        if ext_px is None or ext_px <= 0 or t_ext is None:
            continue

        sess = _classify_timestamp_session(t_ext)
        close_date_str = close_utc.astimezone(TZ_ET).date().isoformat()
        reg_date_str = t_reg.astimezone(TZ_ET).date().isoformat() if t_reg is not None else None
        # Anchor gap strictly to verifiable regular-session close (reg_last when present for current close; never switch to stale previous_close when reg_last is valid!)
        if reg_last and reg_last > 0 and (reg_date_str is None or reg_date_str == close_date_str):
            ref_close = reg_last
            ref_close_date = reg_date_str or close_date_str
        elif prev_c and prev_c > 0 and (reg_last is None or reg_last <= 0):
            ref_close = prev_c
            ref_close_date = str(row.get("previous_close_date") or "")[:10] or None
        else:
            ref_close = reg_last or prev_c
            ref_close_date = reg_date_str or close_date_str

        if not _is_valid_post_close_print(t_ext, close_utc, ext_px, ref_close, now_utc=cur_utc):
            continue
        assert t_ext is not None and ref_close is not None

        chg = ext_px - ref_close
        chg_pct = (chg / ref_close) * 100.0

        spread_bps = None
        if bid_px and ask_px and ask_px >= bid_px > 0:
            mid = 0.5 * (bid_px + ask_px)
            if mid > 0:
                spread_bps = round((ask_px - bid_px) / mid * 10000.0, 1)

        raw_age_sec = (cur_utc - t_ext).total_seconds()
        clock_skew_sec = round(-raw_age_sec, 1) if raw_age_sec < 0.0 else 0.0
        age_sec = round(max(0.0, raw_age_sec), 1)
        out[orig_sym] = {
            "available": True,
            "symbol": orig_sym,
            "session": sess,
            "session_label": SESSION_LABELS_CN.get(sess, sess),
            "price": round(ext_px, 4),
            "ref_close": round(ref_close, 4),
            "ref_close_date": ref_close_date,
            "chg": round(chg, 4),
            "chg_pct": round(chg_pct, 2),
            "bid_price": round(bid_px, 4) if bid_px else None,
            "ask_price": round(ask_px, 4) if ask_px else None,
            "bid_size": int(bid_sz) if bid_sz is not None else None,
            "ask_size": int(ask_sz) if ask_sz is not None else None,
            "spread_bps": spread_bps,
            "venue": src_raw,
            "venue_label": VENUE_LABELS_CN.get(src_raw, src_raw.upper()),
            "source": "ROBINHOOD_24_5",
            "trade_time_utc": t_ext.isoformat(),
            "received_time_utc": t_received.isoformat() if t_received is not None else None,
            "clock_skew_sec": clock_skew_sec,
            "updated_at_cn": t_ext.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
            "updated_at_et": t_ext.astimezone(TZ_ET).strftime("%m-%d %H:%M ET"),
            "age_sec": age_sec,
            "trade_ts": round(t_ext.timestamp(), 3),
            "trading_halted": bool(row.get("trading_halted", False)),
        }
    return out


def _fetch_cnbc_ext_chunk(
    symbols: list[str],
    timeout: float = 5.0,
    *,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Batch CNBC consolidated tape (`PRE_MKT` / `POST_MKT` / `POST_MKT_PREV`) quote fetcher."""
    cnbc_to_orig: dict[str, str] = {}
    cnbc_syms: list[str] = []
    for sym in symbols:
        up = sym.strip().upper()
        if not up or up.startswith("^") or "=" in up or ("." in up and up.endswith((".SH", ".SZ"))):
            continue
        cs = _to_rh_symbol(up)
        if cs not in cnbc_to_orig:
            cnbc_to_orig[cs] = up
            cnbc_syms.append(cs)
    if not cnbc_syms:
        return {}

    try:
        resp = requests.get(
            _CNBC_BATCH_URL,
            params={
                "symbols": "|".join(cnbc_syms),
                "requestMethod": "itv",
                "noform": "1",
                "partnerId": "2",
                "fund": "1",
                "exthrs": "1",
                "output": "json",
                "events": "1",
            },
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            return {}
        raw_items = (resp.json().get("FormattedQuoteResult") or {}).get("FormattedQuote")
    except Exception:
        return {}

    items = raw_items if isinstance(raw_items, list) else ([raw_items] if isinstance(raw_items, dict) else [])
    cur_utc = now_utc or datetime.now(timezone.utc)
    now_et = cur_utc.astimezone(TZ_ET)
    close_utc = _latest_regular_close_utc(now_et)

    out: dict[str, dict[str, Any]] = {}
    for row in items:
        if not isinstance(row, dict):
            continue
        c_sym = str(row.get("symbol") or "").strip().upper()
        orig_sym = cnbc_to_orig.get(c_sym, c_sym)
        if not orig_sym:
            continue
        ext = row.get("ExtendedMktQuote")
        if not isinstance(ext, dict):
            continue
        ext_type = str(ext.get("type") or "").strip().upper()
        if ext_type not in ({"PRE_MKT", "POST_MKT", "AFTER_HOURS", "POST_MKT_PREV"} | CNBC_NIGHT_MKT_TYPES):
            continue

        reg_px = _parse_price_val(row.get("last"))
        ext_px = _parse_price_val(ext.get("last"))
        t_ext = _parse_cnbc_ext_ts(ext, now_et)
        if not _is_valid_post_close_print(t_ext, close_utc, ext_px, reg_px, now_utc=cur_utc):
            continue
        assert t_ext is not None and ext_px is not None and reg_px is not None

        if ext_type in CNBC_NIGHT_MKT_TYPES:
            sess = "NIGHT_SESSION" if is_23h_trading_active(t_ext) else "OVERNIGHT"
            venue_k = "cnbc_night"
        elif ext_type == "PRE_MKT":
            sess = "PRE_MARKET"
            venue_k = "cnbc_ext"
        else:
            sess = _classify_timestamp_session(t_ext)
            if sess == "REGULAR":
                sess = "AFTER_HOURS"
            venue_k = "cnbc_ext"
        chg = ext_px - reg_px
        chg_pct = (chg / reg_px) * 100.0
        age_sec = round(max(0.0, (cur_utc - t_ext).total_seconds()), 1)

        out[orig_sym] = {
            "available": True,
            "symbol": orig_sym,
            "session": sess,
            "session_label": SESSION_LABELS_CN.get(sess, sess),
            "price": round(ext_px, 4),
            "ref_close": round(reg_px, 4),
            "chg": round(chg, 4),
            "chg_pct": round(chg_pct, 2),
            "bid_price": None,
            "ask_price": None,
            "bid_size": None,
            "ask_size": None,
            "spread_bps": None,
            "venue": venue_k,
            "venue_label": VENUE_LABELS_CN[venue_k],
            "source": "CNBC_EXT",
            "updated_at_cn": t_ext.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
            "updated_at_et": t_ext.astimezone(TZ_ET).strftime("%m-%d %H:%M ET"),
            "age_sec": age_sec,
            "trade_ts": round(t_ext.timestamp(), 3),
            "trading_halted": False,
        }
    return out


def _fetch_sina_us_ext_chunk(
    symbols: list[str],
    timeout: float = 4.5,
    *,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Batch Sina US consolidated pre/post quote fetcher (`hq.sinajs.cn/list=gb_...`)."""
    code_to_orig: dict[str, str] = {}
    sina_codes: list[str] = []
    for sym in symbols:
        up = sym.strip().upper()
        sc = _to_sina_symbol(up)
        if sc and sc not in code_to_orig:
            code_to_orig[sc] = up
            sina_codes.append(sc)
    if not sina_codes:
        return {}

    try:
        r = requests.get(
            f"https://hq.sinajs.cn/list={','.join(sina_codes)}",
            headers={**_HTTP_HEADERS, "Referer": "https://finance.sina.com.cn/"},
            timeout=timeout,
        )
        if r.status_code != 200 or '"' not in r.text:
            return {}
        r.encoding = "gbk"
        raw_text = r.text
    except Exception:
        return {}

    cur_utc = now_utc or datetime.now(timezone.utc)
    now_et = cur_utc.astimezone(TZ_ET)
    close_utc = _latest_regular_close_utc(now_et)

    out: dict[str, dict[str, Any]] = {}
    for line in raw_text.splitlines():
        if '"' not in line or "hq_str_" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        code = lhs.split("hq_str_", 1)[-1].strip().lower()
        orig_sym = code_to_orig.get(code)
        if not orig_sym or '"' not in rhs:
            continue
        body = rhs.split('"', 1)[1].rsplit('"', 1)[0]
        if not body:
            continue
        parts = body.split(",")
        if len(parts) < 26:
            continue

        reg_px = _safe_float(parts[1])
        ext_px = _safe_float(parts[21])
        ext_pct = _safe_float(parts[22])
        ext_chg = _safe_float(parts[23])
        ext_ts_raw = parts[24].strip()
        ext_vol = _safe_float(parts[27]) if len(parts) > 27 else None
        raw_year = parts[29].strip() if len(parts) > 29 else ""

        if ext_vol is not None and ext_vol <= 0:
            continue
        t_ext = _parse_sina_ext_ts(ext_ts_raw, raw_year, now_et)
        if not _is_valid_post_close_print(t_ext, close_utc, ext_px, reg_px, now_utc=cur_utc):
            continue
        assert t_ext is not None and ext_px is not None and reg_px is not None

        if ext_chg is None:
            ext_chg = ext_px - reg_px
        if ext_pct is None:
            ext_pct = (ext_chg / reg_px) * 100.0
        sess = _classify_timestamp_session(t_ext)
        if sess == "REGULAR":
            sess = "PRE_MARKET" if "AM" in ext_ts_raw.upper() else "AFTER_HOURS"
        age_sec = round(max(0.0, (cur_utc - t_ext).total_seconds()), 1)

        out[orig_sym] = {
            "available": True,
            "symbol": orig_sym,
            "session": sess,
            "session_label": SESSION_LABELS_CN.get(sess, sess),
            "price": round(ext_px, 4),
            "ref_close": round(reg_px, 4),
            "chg": round(ext_chg, 4),
            "chg_pct": round(ext_pct, 2),
            "bid_price": None,
            "ask_price": None,
            "bid_size": None,
            "ask_size": None,
            "spread_bps": None,
            "venue": "sina_ext",
            "venue_label": VENUE_LABELS_CN["sina_ext"],
            "source": "SINA_US_EXT",
            "updated_at_cn": t_ext.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
            "updated_at_et": t_ext.astimezone(TZ_ET).strftime("%m-%d %H:%M ET"),
            "age_sec": age_sec,
            "trade_ts": round(t_ext.timestamp(), 3),
            "trading_halted": False,
        }
    return out


def _fetch_yahoo_v8_extended_one(
    sym: str,
    timeout: float = 5.0,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    """Crumb-free Yahoo Finance v8 Chart fallback (supports 24h `fulldayPrice` and pre/post 5m prints)."""
    up = sym.strip().upper()
    if not up or up.startswith("^") or "=" in up:
        return None
    cur_utc = now_utc or datetime.now(timezone.utc)
    now_et = cur_utc.astimezone(TZ_ET)
    cur_sess = classify_us_session(now_et)
    if cur_sess["session"] == "REGULAR":
        return None
    close_utc = _latest_regular_close_utc(now_et)

    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            r = requests.get(
                f"https://{host}/v8/finance/chart/{up}",
                params={"interval": "5m", "range": "1d", "includePrePost": "true"},
                headers=_HTTP_HEADERS,
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            res_list = (r.json().get("chart") or {}).get("result") or []
            if not res_list:
                continue
            d = res_list[0]
            meta = d.get("meta") or {}
            reg_px = _safe_float(meta.get("regularMarketPrice"))
            fullday_px = _safe_float(meta.get("fulldayPrice"))

            ext_px = None
            venue = "yahoo_prepost"
            ts_dt: datetime | None = None

            if cur_sess["is_overnight"]:
                extracted = extract_yahoo_overnight_quote(meta, reg_px, now_utc=cur_utc)
                if extracted is not None:
                    ext_px, _chg_pct, ts_dt = extracted
                    venue = "yahoo_overnight" if cur_sess.get("is_23h_active") else "yahoo_fullday"
                elif (
                    fullday_px
                    and fullday_px > 0
                    and reg_px
                    and reg_px > 0
                    and meta.get("hasPrePostMarketData") is not False
                    and 0.15 <= (fullday_px / reg_px) <= 3.5
                ):
                    ext_px = fullday_px
                    venue = "yahoo_fullday"
                    ts_dt = cur_utc
            else:
                ts_arr = d.get("timestamp") or []
                q_arr = ((d.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
                for t_val, c_val in reversed(list(zip(ts_arr, q_arr))):
                    cf = _safe_float(c_val)
                    if not cf or cf <= 0:
                        continue
                    cand_dt = datetime.fromtimestamp(float(t_val), tz=timezone.utc)
                    if _classify_timestamp_session(cand_dt) == "REGULAR":
                        continue
                    if _is_valid_post_close_print(cand_dt, close_utc, cf, reg_px, now_utc=cur_utc):
                        ext_px = cf
                        ts_dt = cand_dt
                        break

            if not ext_px or not reg_px or reg_px <= 0 or ts_dt is None:
                return None

            if venue in {"yahoo_overnight", "yahoo_fullday"}:
                sess = "NIGHT_SESSION" if cur_sess.get("is_23h_active") else "OVERNIGHT"
            else:
                sess = _classify_timestamp_session(ts_dt)
            chg = ext_px - reg_px
            chg_pct = (chg / reg_px) * 100.0
            post_px = _safe_float(meta.get("postMarketPrice"))
            vs_post_chg_pct = (
                round(((ext_px / post_px) - 1.0) * 100.0, 2)
                if (sess in {"NIGHT_SESSION", "OVERNIGHT"} and post_px and post_px > 0 and 0.15 <= (ext_px / post_px) <= 3.5)
                else None
            )
            return {
                "available": True,
                "symbol": up,
                "session": sess,
                "session_label": SESSION_LABELS_CN.get(sess, sess),
                "price": round(ext_px, 4),
                "ref_close": round(reg_px, 4),
                "chg": round(chg, 4),
                "chg_pct": round(chg_pct, 2),
                "post_close_price": round(post_px, 4) if (post_px and post_px > 0) else None,
                "vs_post_chg_pct": vs_post_chg_pct,
                "bid_price": None,
                "ask_price": None,
                "bid_size": None,
                "ask_size": None,
                "spread_bps": None,
                "venue": venue,
                "venue_label": VENUE_LABELS_CN.get(venue, "Yahoo扩展盘"),
                "source": "YAHOO_V8_EXT",
                "updated_at_cn": ts_dt.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
                "updated_at_et": ts_dt.astimezone(TZ_ET).strftime("%m-%d %H:%M ET"),
                "age_sec": round(max(0.0, (cur_utc - ts_dt).total_seconds()), 1),
                "trade_ts": round(ts_dt.timestamp(), 3),
                "trading_halted": False,
            }
        except Exception:
            continue
    return None


def _fetch_yahoo_v7_overnight_batch(
    symbols: list[str],
    timeout: float = 4.5,
    *,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Batch live 23/5 Night Session quotes via Yahoo v7 spark (`overnightMarketPrice` / `fulldayPrice` vs `regularMarketPrice`)."""
    us_syms = [s for s in dict.fromkeys(sym.strip().upper() for sym in symbols if sym) if is_us_cash_overnight_symbol(s)]
    if not us_syms:
        return {}
    cur_utc = now_utc or datetime.now(timezone.utc)
    active_23h = is_23h_trading_active(cur_utc)
    sess = "NIGHT_SESSION" if active_23h else "OVERNIGHT"
    venue = "yahoo_overnight" if active_23h else "yahoo_fullday"

    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(us_syms), 25):
        chunk = us_syms[i : i + 25]
        try:
            r = requests.get(
                "https://query2.finance.yahoo.com/v7/finance/spark",
                params={"symbols": ",".join(chunk), "range": "1d", "interval": "5m"},
                headers=_HTTP_HEADERS,
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            rows = (r.json().get("spark") or {}).get("result") or []
        except Exception:
            continue
        for row in rows:
            try:
                meta = row["response"][0]["meta"]
                sym = str(meta.get("symbol") or "").strip().upper()
                if sym not in chunk:
                    continue
                reg_px = _safe_float(meta.get("regularMarketPrice"))
                extracted = extract_yahoo_overnight_quote(meta, reg_px, now_utc=cur_utc)
                if extracted is None or reg_px is None or reg_px <= 0:
                    continue
                night_px, night_chg, ts_dt = extracted
                post_px = _safe_float(meta.get("postMarketPrice"))
                vs_post_chg = (
                    round(((night_px / post_px) - 1.0) * 100.0, 2)
                    if (post_px and post_px > 0 and 0.15 <= (night_px / post_px) <= 3.5)
                    else None
                )
                out[sym] = {
                    "available": True,
                    "symbol": sym,
                    "session": sess,
                    "session_label": SESSION_LABELS_CN.get(sess, sess),
                    "price": round(night_px, 4),
                    "ref_close": round(reg_px, 4),
                    "chg": round(night_px - reg_px, 4),
                    "chg_pct": round(night_chg, 2),
                    "post_close_price": round(post_px, 4) if (post_px and post_px > 0) else None,
                    "vs_post_chg_pct": vs_post_chg,
                    "bid_price": None,
                    "ask_price": None,
                    "bid_size": None,
                    "ask_size": None,
                    "spread_bps": None,
                    "venue": venue,
                    "venue_label": VENUE_LABELS_CN[venue],
                    "source": "YAHOO_OVERNIGHT",
                    "updated_at_cn": ts_dt.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
                    "updated_at_et": ts_dt.astimezone(TZ_ET).strftime("%m-%d %H:%M ET"),
                    "age_sec": round(max(0.0, (cur_utc - ts_dt).total_seconds()), 1),
                    "trade_ts": round(ts_dt.timestamp(), 3),
                    "trading_halted": False,
                }
            except (KeyError, IndexError, TypeError, ValueError):
                continue
    return out


def _fetch_sina_us_ext_one(sym: str, timeout: float = 4.0) -> dict[str, Any] | None:
    """Single-symbol wrapper around batch Sina US extended-hours quote fetcher."""
    up = sym.strip().upper()
    if not up:
        return None
    return _fetch_sina_us_ext_chunk([up], timeout=timeout).get(up)


# M6 Strict Session Isolation:
# - NIGHT_SESSION / OVERNIGHT NEVER fall back to stale prior-evening AFTER_HOURS prints!
# - PRE_MARKET NEVER falls back to stale prior-evening AFTER_HOURS prints (may fall back to same-trade-day NIGHT_SESSION only).
# - AFTER_HOURS NEVER leaks PRE_MARKET or OVERNIGHT prints.
_SESSION_PRIORITY: dict[str, dict[str, int]] = {
    "PRE_MARKET": {"PRE_MARKET": 3, "NIGHT_SESSION": 1, "OVERNIGHT": 1},
    "NIGHT_SESSION": {"NIGHT_SESSION": 3, "OVERNIGHT": 3},
    "OVERNIGHT": {"OVERNIGHT": 3, "NIGHT_SESSION": 3},
    "AFTER_HOURS": {"AFTER_HOURS": 3},
    "DAILY_PAUSE": {"AFTER_HOURS": 3},
    "HOLIDAY": {},
    "CLOSED_WEEKEND": {},
}


def _pick_best_ext_quote(cur_session: str, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Fuse multi-source candidates by strict M6 session fit first, then freshest timestamp & spread richness."""
    prio_map = _SESSION_PRIORITY.get(cur_session)
    if not prio_map:
        return None
    valid = [
        c for c in candidates
        if isinstance(c, dict)
        and c.get("available")
        and prio_map.get(str(c.get("session") or ""), 0) > 0
    ]
    if not valid:
        return None

    best_prio = max(prio_map[str(c["session"])] for c in valid)
    top = [c for c in valid if prio_map[str(c["session"])] == best_prio]
    max_ts = max(float(c.get("trade_ts") or 0.0) for c in top)

    if cur_session in {"OVERNIGHT", "NIGHT_SESSION"}:
        src_rank = {"ROBINHOOD_24_5": 5, "CNBC_EXT": 4, "YAHOO_OVERNIGHT": 3, "SINA_US_EXT": 2, "YAHOO_V8_EXT": 1}
    else:
        src_rank = {"CNBC_EXT": 5, "ROBINHOOD_24_5": 4, "SINA_US_EXT": 3, "YAHOO_OVERNIGHT": 2, "YAHOO_V8_EXT": 1}

    near_latest = [c for c in top if (max_ts - float(c.get("trade_ts") or 0.0)) <= 45.0]
    chosen = max(
        near_latest or top,
        key=lambda c: (src_rank.get(str(c.get("source") or ""), 0), float(c.get("trade_ts") or 0.0)),
    )
    winner = dict(chosen)

    # Compute overnight vs prior 20:00 ET post-market terminal reversal contrast when both exist (never leaks AH as price!)
    if cur_session in {"OVERNIGHT", "NIGHT_SESSION"} and winner.get("vs_post_chg_pct") is None:
        ah_ref = next(
            (
                c for c in candidates
                if isinstance(c, dict)
                and c.get("available")
                and str(c.get("session") or "") == "AFTER_HOURS"
                and _safe_float(c.get("price"))
            ),
            None,
        )
        if ah_ref is not None:
            post_px = _safe_float(ah_ref.get("price"))
            win_px = _safe_float(winner.get("price"))
            if post_px and win_px and post_px > 0 and 0.15 <= (win_px / post_px) <= 3.5:
                winner["post_close_price"] = round(post_px, 4)
                winner["vs_post_chg_pct"] = round(((win_px / post_px) - 1.0) * 100.0, 2)

    # Enrich bid/ask spread from Robinhood book even when spread > 500 bps so abnormal liquidity is never silently dropped
    if winner.get("bid_price") is None:
        rh = next((c for c in candidates if isinstance(c, dict) and c.get("source") == "ROBINHOOD_24_5"), None)
        if rh and rh.get("bid_price") and rh.get("ask_price"):
            rh_age = _safe_float(rh.get("age_sec"))
            rh_sp = _safe_float(rh.get("spread_bps"))
            if rh_sp is not None and rh_sp >= 0.0:
                winner["bid_price"] = rh.get("bid_price")
                winner["ask_price"] = rh.get("ask_price")
                winner["bid_size"] = rh.get("bid_size")
                winner["ask_size"] = rh.get("ask_size")
                winner["spread_bps"] = rh.get("spread_bps")
                winner["book_age_sec"] = rh_age
                if rh_age is not None and rh_age > 1800.0:
                    winner["book_status"] = "STALE"
                elif rh_sp > 500.0:
                    winner["book_status"] = "ABNORMAL_WIDE"
                elif rh_sp >= 80.0:
                    winner["book_status"] = "EXTREME_WIDE"
                elif rh_sp >= 35.0:
                    winner["book_status"] = "WIDE"
                else:
                    winner["book_status"] = "NORMAL"
    else:
        w_age = _safe_float(winner.get("age_sec"))
        w_sp = _safe_float(winner.get("spread_bps"))
        if w_age is not None and w_age > 1800.0:
            winner["book_status"] = "STALE"
        elif w_sp is not None and w_sp > 500.0:
            winner["book_status"] = "ABNORMAL_WIDE"
        elif w_sp is not None and w_sp >= 80.0:
            winner["book_status"] = "EXTREME_WIDE"
        elif w_sp is not None and w_sp >= 35.0:
            winner["book_status"] = "WIDE"
        elif w_sp is not None:
            winner["book_status"] = "NORMAL"
    return winner


def fetch_us_extended_quotes_batch(
    symbols: list[str],
    *,
    force: bool = False,
    allow_fallback: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch live US Overnight / Pre-Market / After-Hours quotes via 3-source batch fusion with 45s TTL."""
    clean_syms = list(dict.fromkeys(s.strip().upper() for s in symbols if s and s.strip()))
    if not clean_syms:
        return {}

    cur_utc = now_utc or datetime.now(timezone.utc)
    cur_sess = classify_us_session(cur_utc.astimezone(TZ_ET))
    sess_code = cur_sess["session"]
    if sess_code in {"REGULAR", "CLOSED_WEEKEND", "HOLIDAY"}:
        return {}

    now_mono = time.monotonic()
    out: dict[str, dict[str, Any]] = {}
    to_fetch: list[str] = []
    with _EXT_CACHE_LOCK:
        for s in clean_syms:
            hit = _EXT_QUOTE_CACHE.get(s)
            if (
                hit
                and not force
                and hit[1] == sess_code
                and (now_mono - hit[0]) < EXT_QUOTE_TTL_SEC
            ):
                out[s] = hit[2]
            else:
                to_fetch.append(s)

    if not to_fetch:
        return out

    def _run_rh(syms: list[str]) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for i in range(0, len(syms), 45):
            res.update(_fetch_robinhood_24_5_chunk(syms[i : i + 45], now_utc=cur_utc))
        return res

    def _run_cnbc(syms: list[str]) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for i in range(0, len(syms), 35):
            res.update(_fetch_cnbc_ext_chunk(syms[i : i + 35], now_utc=cur_utc))
        return res

    def _run_sina(syms: list[str]) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for i in range(0, len(syms), 40):
            res.update(_fetch_sina_us_ext_chunk(syms[i : i + 40], now_utc=cur_utc))
        return res

    def _run_yh_night(syms: list[str]) -> dict[str, dict[str, Any]]:
        return _fetch_yahoo_v7_overnight_batch(syms, now_utc=cur_utc)

    by_sym: dict[str, list[dict[str, Any]]] = {s: [] for s in to_fetch}
    is_night_now = sess_code in {"OVERNIGHT", "NIGHT_SESSION"}
    with ThreadPoolExecutor(max_workers=4 if is_night_now else 3, thread_name_prefix="ext_batch") as pool:
        futs = [
            pool.submit(_run_rh, to_fetch),
            pool.submit(_run_cnbc, to_fetch),
            pool.submit(_run_sina, to_fetch),
        ]
        if is_night_now:
            futs.append(pool.submit(_run_yh_night, to_fetch))
        for fut in as_completed(futs):
            try:
                part = fut.result(timeout=7.0)
                for sym_k, q_val in (part or {}).items():
                    if sym_k in by_sym:
                        by_sym[sym_k].append(q_val)
            except Exception:
                pass

    fetched: dict[str, dict[str, Any]] = {}
    for sym_k, cands in by_sym.items():
        best = _pick_best_ext_quote(sess_code, cands)
        if best is not None:
            fetched[sym_k] = best

    # Surgical per-symbol Yahoo v8 fallback in parallel only when <= 6 tickers still missing
    if allow_fallback:
        missing = [s for s in to_fetch if s not in fetched]
        if 0 < len(missing) <= 6:
            with ThreadPoolExecutor(max_workers=len(missing), thread_name_prefix="ext_fb") as fb_pool:
                fb_futs = {
                    fb_pool.submit(_fetch_yahoo_v8_extended_one, s, 3.0, now_utc=cur_utc): s
                    for s in missing
                }
                for fut in as_completed(fb_futs):
                    s = fb_futs[fut]
                    try:
                        q = fut.result(timeout=3.5)
                        if q:
                            best_fb = _pick_best_ext_quote(sess_code, [q])
                            if best_fb is not None:
                                fetched[s] = best_fb
                    except Exception:
                        pass

    now_save = time.monotonic()
    with _EXT_CACHE_LOCK:
        for s, q in fetched.items():
            _EXT_QUOTE_CACHE[s] = (now_save, sess_code, q)
            out[s] = q
        if len(_EXT_QUOTE_CACHE) > 900:
            for old_k in list(_EXT_QUOTE_CACHE.keys())[:250]:
                _EXT_QUOTE_CACHE.pop(old_k, None)
    return out


def fetch_us_extended_quote(
    symbol: str,
    ref_close: float | None = None,
    *,
    force: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fetch single US symbol extended-hours / overnight quote and anchor chg% against canonical regular close."""
    sym = symbol.strip().upper()
    cur_utc = now_utc or datetime.now(timezone.utc)
    sess_meta = classify_us_session(cur_utc.astimezone(TZ_ET))
    q_map = fetch_us_extended_quotes_batch([sym], force=force, allow_fallback=True, now_utc=cur_utc)
    q = dict(q_map.get(sym) or {})
    if not q or not q.get("available"):
        return {
            "available": False,
            "symbol": sym,
            "current_market_session": sess_meta["session"],
            "current_market_session_label": sess_meta["label_cn"],
            "status": "DATA_PENDING",
        }

    # Re-anchor change vs official daily regular close when provided for 100% chart/price consistency
    if ref_close and ref_close > 0:
        px = float(q["price"])
        q["ref_close"] = round(float(ref_close), 4)
        q["chg"] = round(px - float(ref_close), 4)
        q["chg_pct"] = round((px / float(ref_close) - 1.0) * 100.0, 2)

    q["current_market_session"] = sess_meta["session"]
    q["current_market_session_label"] = sess_meta["label_cn"]
    q["is_live_extended_now"] = bool(sess_meta["is_extended"])
    q_age = _safe_float(q.get("age_sec"))
    is_stale_q = bool(q_age is not None and q_age > 1800.0)
    is_sess_fb = bool(
        sess_meta.get("session")
        and q.get("session")
        and str(q["session"]).upper() != str(sess_meta["session"]).upper()
    )
    q["is_stale_quote"] = is_stale_q
    q["is_session_fallback"] = is_sess_fb
    if str(sess_meta.get("session") or "").upper() == "PRE_MARKET" and str(q.get("session") or "").upper() in {"NIGHT_SESSION", "OVERNIGHT"}:
        q["session_label"] = "夜盘陈旧价(盘前暂未成交)" if is_stale_q else "夜盘旧价(盘前暂未成交)"
    elif is_stale_q and q.get("session_label") and "陈旧" not in str(q["session_label"]):
        q["session_label"] = f"{q['session_label']}(报价陈旧)"
    return q


def fetch_us_futures_overnight(force: bool = False) -> list[dict[str, Any]]:
    """Fetch 24h CME US equity index futures (ES=F, NQ=F) via crumb-free Yahoo v8 chart."""
    global _EXT_FUTURES_CACHE
    now = time.monotonic()
    with _EXT_CACHE_LOCK:
        if _EXT_FUTURES_CACHE and not force and (now - _EXT_FUTURES_CACHE[0]) < EXT_FUTURES_TTL_SEC:
            return _EXT_FUTURES_CACHE[1]

    specs = [("ES=F", "标普期指"), ("NQ=F", "纳指期指")]
    items: list[dict[str, Any]] = []
    for sym, label in specs:
        got = None
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            try:
                r = requests.get(
                    f"https://{host}/v8/finance/chart/{sym}",
                    params={"interval": "5m", "range": "1d"},
                    headers=_HTTP_HEADERS,
                    timeout=4.5,
                )
                if r.status_code != 200:
                    continue
                res = (r.json().get("chart") or {}).get("result") or []
                if not res:
                    continue
                meta = res[0].get("meta") or {}
                px = _safe_float(meta.get("regularMarketPrice"))
                pc = _safe_float(meta.get("chartPreviousClose")) or _safe_float(meta.get("previousClose"))
                if px and pc and pc > 0:
                    chg_pct = round((px / pc - 1.0) * 100.0, 2)
                    got = {
                        "symbol": sym,
                        "label": label,
                        "price": round(px, 2),
                        "chg_pct": chg_pct,
                        "status": "OK",
                    }
                    break
            except Exception:
                continue
        items.append(got or {"symbol": sym, "label": label, "price": None, "chg_pct": None, "status": "DATA_PENDING"})

    with _EXT_CACHE_LOCK:
        _EXT_FUTURES_CACHE = (time.monotonic(), items)
    return items


def fetch_overseas_chip_snapshot(force: bool = False) -> list[dict[str, Any]]:
    """Fetch lightweight same-day Asia/Europe semiconductor proxy snapshot (zero API key, 180s cache)."""
    global _OVERSEAS_CHIP_CACHE
    now = time.monotonic()
    with _EXT_CACHE_LOCK:
        if _OVERSEAS_CHIP_CACHE and not force and (now - _OVERSEAS_CHIP_CACHE[0]) < OVERSEAS_CHIP_TTL_SEC:
            return list(_OVERSEAS_CHIP_CACHE[1])

    specs = [
        ("2330.TW", "台积电台股"),
        ("000660.KS", "SK海力士"),
        ("005930.KS", "三星电子"),
        ("ASML.AS", "阿斯麦欧股"),
    ]
    items: list[dict[str, Any]] = []
    for sym, label in specs:
        got = None
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            try:
                r = requests.get(
                    f"https://{host}/v8/finance/chart/{sym}",
                    params={"interval": "1d", "range": "5d"},
                    headers=_HTTP_HEADERS,
                    timeout=3.5,
                )
                if r.status_code != 200:
                    continue
                res = (r.json().get("chart") or {}).get("result") or []
                if not res:
                    continue
                meta = res[0].get("meta") or {}
                px = _safe_float(meta.get("regularMarketPrice"))
                # Compute authentic 1D previous close from daily bar array (NEVER range=5d chartPreviousClose!)
                ts_arr = res[0].get("timestamp") or []
                q_closes = ((res[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
                valid_bars = [
                    (float(t), float(c))
                    for t, c in zip(ts_arr, q_closes)
                    if _safe_float(t) is not None and (_safe_float(c) or 0.0) > 0.0
                ]
                pc = None
                if len(valid_bars) >= 2:
                    reg_t = _safe_float(meta.get("regularMarketTime"))
                    last_t, last_c = valid_bars[-1]
                    if reg_t is not None and (reg_t - last_t) > 18 * 3600:
                        pc = last_c
                    else:
                        pc = valid_bars[-2][1]
                elif len(valid_bars) == 1:
                    pc = _safe_float(meta.get("previousClose")) or _safe_float(meta.get("chartPreviousClose"))
                else:
                    pc = _safe_float(meta.get("previousClose")) or _safe_float(meta.get("chartPreviousClose"))
                if px and pc and pc > 0:
                    chg_pct = round((px / pc - 1.0) * 100.0, 2)
                    got = {
                        "symbol": sym,
                        "label": label,
                        "price": round(px, 2),
                        "chg_pct": chg_pct,
                        "status": "OK",
                    }
                    break
            except Exception:
                continue
        if got:
            items.append(got)
    with _EXT_CACHE_LOCK:
        _OVERSEAS_CHIP_CACHE = (time.monotonic(), items)
    return list(items)


def evaluate_extended_guard(
    ext_quote: dict[str, Any] | None,
    trade_plan: dict[str, Any],
    action: str,
    *,
    leveraged: bool = False,
    category: str = "",
    conviction_tier: str = "",
) -> dict[str, Any]:
    """Evaluate extended-hours / overnight gap & liquidity risk against structural trade levels.

    Returns guard metadata, execution advice, and optional `action_override` when an overnight/pre-market
    gap invalidates an immediate buy signal (either breaking stop_loss or gapping past chase_limit).
    """
    if not ext_quote or not ext_quote.get("available"):
        return {
            "active": False,
            "code": "NO_EXT_DATA",
            "severity": "neutral",
            "label": "无扩展盘报价",
            "action_override": None,
            "summary": "",
            "warnings": [],
        }

    ext_px = _safe_float(ext_quote.get("price"))
    gap_pct = _safe_float(ext_quote.get("chg_pct")) or 0.0
    spread_bps = _safe_float(ext_quote.get("spread_bps"))
    sess_lbl = str(ext_quote.get("session_label") or "扩展盘")

    stop_loss = _safe_float(trade_plan.get("stop_loss")) or 0.0
    buy_lo = _safe_float(trade_plan.get("ideal_buy_low")) or 0.0
    buy_hi = _safe_float(trade_plan.get("ideal_buy_high")) or 0.0
    brk = _safe_float(trade_plan.get("breakout_trigger")) or 0.0
    chase = _safe_float(trade_plan.get("chase_limit")) or 0.0

    if ext_px is None or ext_px <= 0:
        return {
            "active": False,
            "code": "NO_EXT_DATA",
            "severity": "neutral",
            "label": "无扩展盘报价",
            "action_override": None,
            "summary": "",
            "warnings": [],
        }

    warnings: list[str] = []
    # Priority 0 (HIGHEST): Trading halt / circuit breaker MUST immediately block any positive buy-zone status
    if ext_quote.get("trading_halted"):
        halt_msg = f"{sess_lbl}处于停牌/熔断状态，暂停扩展盘新增仓位，须待复牌并以新报价重算后再评估"
        warnings.append(halt_msg)
        return {
            "active": True,
            "code": "EXT_TRADING_HALTED",
            "severity": "bad",
            "label": f"{sess_lbl}停牌/熔断不可交易",
            "liquidity_status": "HALTED",
            "spread_bps": spread_bps,
            "action_override": "NO_BUY",
            "summary": halt_msg,
            "warnings": warnings,
        }

    clock_skew_sec = _safe_float(ext_quote.get("clock_skew_sec")) or 0.0
    if ext_quote.get("clock_skew_quarantined") or clock_skew_sec > 120.0:
        skew_msg = f"{sess_lbl}报价时间戳超前决策时钟 {clock_skew_sec:.0f}s，已隔离此报价并暂停追单"
        warnings.append(skew_msg)
        return {
            "active": True,
            "code": "EXT_CLOCK_SKEW_QUARANTINE",
            "severity": "bad",
            "label": f"{sess_lbl}时钟异常隔离",
            "liquidity_status": "QUARANTINED",
            "spread_bps": spread_bps,
            "action_override": "WAIT_PULLBACK",
            "summary": skew_msg,
            "warnings": warnings,
        }

    age_sec = _safe_float(ext_quote.get("age_sec"))
    book_age_sec = _safe_float(ext_quote.get("book_age_sec"))
    eff_age = max(age_sec or 0.0, book_age_sec or 0.0) if (age_sec is not None or book_age_sec is not None) else None
    is_stale = eff_age is not None and eff_age > 1800.0

    liquidity_status = "NORMAL"
    if is_stale:
        liquidity_status = "STALE"
        stale_mins = int(round(eff_age / 60.0)) if eff_age is not None else 30
        warnings.append(
            f"{sess_lbl}报价/盘口已过期（距今约 {stale_mins} 分钟），盘口深度失真不可用，切勿按此价市价下单"
        )
    elif spread_bps is not None:
        if spread_bps > 500.0:
            liquidity_status = "ABNORMAL_WIDE"
            warnings.append(
                f"{sess_lbl}盘口异常/不可用（买卖价差 {spread_bps:.0f} bps > 500 bps），流动性枯竭或报价失真，严禁市价单及扩展盘成交，须等常规盘开盘后再议"
            )
        elif spread_bps >= 80.0:
            liquidity_status = "EXTREME_WIDE"
            warnings.append(
                f"{sess_lbl}买卖价差极宽（{spread_bps:.0f} bps），夜盘/盘前流动性稀薄，严禁市价单，建议等常规盘开盘15分钟后再议"
            )
        elif spread_bps >= 35.0:
            liquidity_status = "WIDE"
            warnings.append(
                f"{sess_lbl}买卖价差偏宽（{spread_bps:.0f} bps），如交易务必用限价单 LMT + Outside RTH 并控制仓位"
            )
    else:
        liquidity_status = "UNAVAILABLE"

    code = "EXT_NORMAL"
    severity = "info"
    label = f"{sess_lbl}平稳"
    action_override: str | None = None
    summary = (
        f"{sess_lbl}最新 ${ext_px:.2f}（较常规收盘 {gap_pct:+.2f}%），"
        "暂未触发关键结构价位异动，常规盘按既定挂单计划执行。"
    )

    vs_post = _safe_float(ext_quote.get("vs_post_chg_pct"))
    post_px_ref = _safe_float(ext_quote.get("post_close_price"))
    if vs_post is not None and post_px_ref and vs_post <= -2.5 and str(ext_quote.get("session") or "") in {"NIGHT_SESSION", "OVERNIGHT"}:
        warnings.append(
            f"{sess_lbl}相对上日20:00盘后(${post_px_ref:.2f})倒跌 {vs_post:+.2f}%，夜盘出现明显回吐反转"
        )

    action_u = str(action or "").strip().upper()
    buy_guidance_blocked = (
        action_u in {"AVOID_EXIT", "NO_BUY", "HOLD_TRIM"}
        or str(category or "").strip().lower() == "avoid"
        or str(conviction_tier or "").strip().upper() == "D"
    )

    # Priority 1: Extended price already pierced hard structural stop loss!
    if stop_loss > 0 and ext_px < stop_loss:
        code = "EXT_GAP_BELOW_STOP"
        severity = "bad"
        label = f"{sess_lbl}跌破止损位"
        if action in {"BUY_NOW", "BUY_BREAKOUT"}:
            action_override = "NO_BUY"
        summary = (
            f"{sess_lbl}价 ${ext_px:.2f}（{gap_pct:+.2f}%）已低于结构硬止损 ${stop_loss:.2f}，"
            "原日线多头买点失效，严禁盘前/夜盘盲目接飞刀，须等美股常规盘开盘 15~30 分钟确认能否放量收回支撑。"
        )
        warnings.insert(0, f"{sess_lbl}已跌破硬止损 ${stop_loss:.2f}（当前 ${ext_px:.2f}，{gap_pct:+.2f}%），暂停一切买单")

    # Priority 2: Extended price gapped far past chase limit (or >= +4.5% gap)
    elif (chase > 0 and ext_px > chase) or gap_pct >= (6.5 if leveraged else 4.5):
        code = "EXT_GAP_CHASE_GUARD"
        severity = "warn"
        over_chase = bool(chase > 0 and ext_px > chase)
        if action in {"BUY_NOW", "BUY_BREAKOUT"}:
            action_override = "WAIT_PULLBACK"
        if over_chase:
            label = f"{sess_lbl}跳空超追高线"
            summary = (
                f"{sess_lbl}价 ${ext_px:.2f}（{gap_pct:+.2f}%）已高于追高红线 ${chase:.2f}，"
                "跳空透支盈亏比，严禁开盘市价追高；等常规盘开盘回踩分时 VWAP 或回落至理想买区再评估。"
            )
            warnings.insert(0, f"{sess_lbl}跳空走高至 ${ext_px:.2f}（{gap_pct:+.2f}%），已超追高红线 ${chase:.2f}，切忌追买")
        else:
            near_chase = bool(chase > 0 and ext_px >= chase * 0.985)
            label = f"{sess_lbl}大幅高开防追高"
            chase_clause = (
                f"逼近追高红线 ${chase:.2f}"
                if near_chase
                else (f"追高红线 ${chase:.2f}" if chase > 0 else "短线跳空过大")
            )
            summary = (
                f"{sess_lbl}大幅跳空至 ${ext_px:.2f}（{gap_pct:+.2f}%，{chase_clause}），"
                "跳空透支盈亏比，严禁开盘市价追高；等常规盘开盘回踩分时 VWAP 或回落至理想买区再评估。"
            )
            warnings.insert(0, f"{sess_lbl}大幅跳空至 ${ext_px:.2f}（{gap_pct:+.2f}%，{chase_clause}），切忌开盘市价追买")

    # Priority 3: Sharp overnight/pre-market drop >= -3% (or -6% leveraged) even if above stop
    elif gap_pct <= (-6.0 if leveraged else -3.0):
        code = "EXT_GAP_DOWN_ALERT"
        severity = "warn"
        label = f"{sess_lbl}大幅低开预警"
        if action == "BUY_NOW":
            action_override = "WAIT_PULLBACK"
        summary = (
            f"{sess_lbl}大幅回落 {gap_pct:+.2f}% 至 ${ext_px:.2f}，临近防守区（止损 ${stop_loss:.2f}）；"
            "扩展盘量能单薄易诱空或继续下探，务必等常规盘开盘放量承接确认后再决定是否低吸。"
        )
        warnings.insert(0, f"{sess_lbl}大幅低开 {gap_pct:+.2f}%（${ext_px:.2f}），开盘前15分钟忌盲目挂市价接盘")

    # Priority 4: Extended price pulled back cleanly into ideal buy zone (never emit buy-zone for vetoed/avoid/no-buy setups)
    elif not buy_guidance_blocked and buy_lo > 0 and buy_hi > 0 and buy_lo <= ext_px <= buy_hi:
        code = "EXT_IN_BUY_ZONE"
        severity = "good"
        label = f"{sess_lbl}落入买区"
        summary = (
            f"{sess_lbl}价 ${ext_px:.2f}（{gap_pct:+.2f}%）恰好处于理想回踩买区 ${buy_lo:.2f}~${buy_hi:.2f}；"
            "若常规盘开盘量能稳定且未破止损，可按限价分批承接（夜盘/盘前需用 LMT 限价单防滑点）。"
        )

    # Priority 5: Extended price pushed above breakout trigger without chasing (never emit for vetoed/avoid/no-buy setups)
    elif not buy_guidance_blocked and brk > 0 and ext_px >= brk and (chase <= 0 or ext_px <= chase):
        code = "EXT_BREAKOUT_TRIGGERED"
        severity = "good"
        label = f"{sess_lbl}试探突破位"
        summary = (
            f"{sess_lbl}价 ${ext_px:.2f}（{gap_pct:+.2f}%）已站上右侧突破临界位 ${brk:.2f} 且未超追高线；"
            "重点观察常规盘开盘 30 分钟放量跟进与回踩不破确认。"
        )

    # Priority 6: Notable moderate gap up
    elif gap_pct >= (3.5 if leveraged else 2.0):
        code = "EXT_GAP_UP_ALERT"
        severity = "info"
        label = f"{sess_lbl}偏强高开"
        summary = (
            f"{sess_lbl}偏强高开 {gap_pct:+.2f}% 至 ${ext_px:.2f}，开盘留意获利盘回吐测试，"
            f"严守不超过追高线 ${chase:.2f} 的纪律。"
        )

    # M10: Primary status label MUST NOT mask abnormal/extreme illiquidity or stale quotes as "平稳"
    if liquidity_status == "STALE":
        if code in {"EXT_NORMAL", "EXT_IN_BUY_ZONE", "EXT_BREAKOUT_TRIGGERED", "EXT_GAP_UP_ALERT"}:
            code = "EXT_STALE_QUOTE"
            severity = "warn"
            label = f"{sess_lbl}报价过期"
            summary = f"{sess_lbl}最新报价或盘口已过期，价格与流动性参考失效；请等常规盘开盘或实时刷新后再评估。"
            if action in {"BUY_NOW", "BUY_BREAKOUT"} and action_override is None:
                action_override = "WAIT_PULLBACK"
        else:
            label = f"{label}·报价过期"
            if severity in {"info", "good"}:
                severity = "warn"
    elif liquidity_status == "ABNORMAL_WIDE":
        sp_txt = f"{spread_bps:.0f}bp" if spread_bps is not None else ">500bp"
        if code in {"EXT_NORMAL", "EXT_IN_BUY_ZONE", "EXT_BREAKOUT_TRIGGERED", "EXT_GAP_UP_ALERT"}:
            code = "EXT_BOOK_ABNORMAL"
            severity = "bad"
            label = f"{sess_lbl}盘口异常({sp_txt})"
            summary = (
                f"{sess_lbl}买卖价差达 {spread_bps:.0f} bps（超过 500 bps 异常阈值），盘口失真不可用，"
                "严禁市价单或扩展盘抢筹，须等常规盘开盘流动性恢复后再议。"
            )
            if action in {"BUY_NOW", "BUY_BREAKOUT"} and action_override is None:
                action_override = "WAIT_PULLBACK"
        else:
            label = f"{label}·盘口异常({sp_txt})"
            severity = "bad"
    elif liquidity_status == "EXTREME_WIDE":
        sp_txt = f"{spread_bps:.0f}bp" if spread_bps is not None else "≥80bp"
        if code == "EXT_NORMAL":
            code = "EXT_ILLIQUID_SPREAD"
            severity = "warn"
            label = f"{sess_lbl}盘口极宽({sp_txt})"
            summary = (
                f"{sess_lbl}价 ${ext_px:.2f}（{gap_pct:+.2f}%）本身未破结构位，但买卖价差高达 {spread_bps:.0f} bps，"
                "流动性极度稀薄，严禁市价单，建议等常规盘开盘15分钟后再议。"
            )
        elif code in {"EXT_IN_BUY_ZONE", "EXT_BREAKOUT_TRIGGERED", "EXT_GAP_UP_ALERT"}:
            severity = "warn"
            label = f"{label}·盘口极宽({sp_txt})"

    return {
        "active": True,
        "code": code,
        "severity": severity,
        "label": label,
        "liquidity_status": liquidity_status,
        "spread_bps": spread_bps,
        "action_override": action_override,
        "summary": summary,
        "warnings": warnings,
    }


def trim_extended_session_memory() -> None:
    """Clear short-TTL extended-session quote caches after rebalance completion."""
    global _EXT_FUTURES_CACHE, _OVERSEAS_CHIP_CACHE
    with _EXT_CACHE_LOCK:
        _EXT_QUOTE_CACHE.clear()
        _EXT_FUTURES_CACHE = None
        _OVERSEAS_CHIP_CACHE = None
