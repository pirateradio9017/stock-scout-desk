"""Hybrid data loader for the Multi-Playbook Advisor.

- Reuses local historical OHLCV & PIT fundamental databases without mutating `data/raw/`.
- Supports fast live incremental refresh (`yfinance` batch for US; Tencent `akshare` thread pool for CN).
- Supports on-demand live fetching of ANY US or CN ticker (even outside the default 300-stock universe).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.data_engineer import standardize_ohlcv  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE, US_LONG_UNIVERSE  # noqa: E402

LIVE_CACHE_DIR = ROOT_DIR / "data" / "live_cache"
WATCHLIST_PATH = ROOT_DIR / "advisor" / "watchlist.json"
WATCHLIST_CACHE_DIR = ROOT_DIR / "data" / "watchlist_cache"

# Sector ETF proxies for RRG Relative Rotation Graph
US_CLUSTER_TO_ETF: dict[str, str] = {
    "US_SEMI": "SMH",
    "US_TECH": "XLK",
    "US_CLOUD": "IGV",
    "US_CYBER": "CIBR",
    "US_COMM": "XLC",
    "US_FIN": "XLF",
    "US_ENERGY": "XLE",
    "US_NUCLEAR": "URA",
    "US_HEALTH": "XLV",
    "US_BIOTECH": "XBI",
    "US_IND": "XLI",
    "US_DEFENSE": "ITA",
    "US_INFRA": "PAVE",
    "US_ROBOT": "BOTZ",
    "US_CONS": "XLY",
    "US_AUTO": "XLY",
    "US_STAPLE": "XLP",
    "US_UTIL": "XLU",
    "US_MAT": "XLB",
    "US_REIT": "IYR",
    "US_BROAD": "SPY",
    "US_SMALL": "IWM",
    "US_RATES": "TLT",
    "US_COMMOD": "GLD",
    "US_GOLD": "GDX",
    "US_INTL": "EFA",
    "US_CREDIT": "HYG",
}

US_CLUSTER_FALLBACK_ETF: dict[str, str] = {
    "US_COMM": "QQQ",
    "US_CLOUD": "XLK",
    "US_CYBER": "XLK",
    "US_NUCLEAR": "XLE",
    "US_BIOTECH": "XLV",
    "US_DEFENSE": "XLI",
    "US_INFRA": "XLI",
    "US_ROBOT": "XLK",
    "US_GOLD": "GLD",
}

CN_CLUSTER_TO_ETF: dict[str, str] = {
    "CN_SEMI": "512480.SH",
    "CN_CHIP_EQ": "561980.SH",
    "CN_TECH": "515000.SH",
    "CN_AI": "159819.SZ",
    "CN_SOFT": "515230.SH",
    "CN_COMM": "515880.SH",
    "CN_MEDIA": "512980.SH",
    "CN_PHARMA": "512010.SH",
    "CN_INNOV_PHARMA": "159992.SZ",
    "CN_BANK": "512800.SH",
    "CN_DEFENSE": "512660.SH",
    "CN_SOLAR": "515790.SH",
    "CN_BATT": "516160.SH",
    "CN_AUTO": "515030.SH",
    "CN_ROBOT": "562500.SH",
    "CN_CONS": "159928.SZ",
    "CN_BROKER": "512880.SH",
    "CN_FIN": "512880.SH",
    "CN_INS": "512800.SH",
    "CN_IND": "510500.SH",
    "CN_MAT": "516020.SH",
    "CN_RES": "512400.SH",
    "CN_UTIL": "159611.SZ",
    "CN_ENERGY": "515220.SH",
    "CN_OIL": "561360.SH",
    "CN_TRANS": "510880.SH",
    "CN_REAL": "512200.SH",
    "CN_GOLD": "518880.SH",
    "CN_DIV": "510880.SH",
    "CN_BROAD": "510300.SH",
    "CN_MID": "510500.SH",
    "CN_SMALL": "512100.SH",
    "CN_GROWTH": "159915.SZ",
    "CN_CROSSBORDER": "513100.SH",
    "CN_HK": "513180.SH",
    "CN_BOND": "511010.SH",
}

CN_CLUSTER_FALLBACK_ETF: dict[str, str] = {
    "CN_RES": "518880.SH",
    "CN_AUTO": "515000.SH",
    "CN_BATT": "159915.SZ",
    "CN_CONS": "512690.SH",
    "CN_UTIL": "510880.SH",
    "CN_ENERGY": "510880.SH",
    "CN_OIL": "515220.SH",
    "CN_MAT": "510500.SH",
    "CN_REAL": "510300.SH",
    "CN_MEDIA": "515000.SH",
    "CN_AI": "515000.SH",
    "CN_SOFT": "515000.SH",
    "CN_ROBOT": "515000.SH",
    "CN_CHIP_EQ": "512480.SH",
    "CN_INNOV_PHARMA": "512010.SH",
    "CN_CROSSBORDER": "510300.SH",
    "CN_HK": "510300.SH",
}

US_DEFENSIVE_SYMBOLS = {
    "GLD", "SLV", "TLT", "IEF", "XLP", "XLU", "SCHD", "SPLV", "USMV", "SHY", "TIP",
    "SGOV", "BIL", "AGG", "BND", "LQD", "VYM", "VIG",
}
CN_DEFENSIVE_SYMBOLS = {
    "518880.SH", "511010.SH", "511260.SH", "511090.SH", "511360.SH",
    "510880.SH", "512890.SH", "515080.SH", "515180.SH", "512800.SH",
}


def normalize_ticker(raw_ticker: str) -> tuple[str, str]:
    """Normalize user ticker input into (market, canonical_symbol)."""
    t = raw_ticker.strip().upper()
    if t.endswith(".SH") or t.endswith(".SZ"):
        return "CN", t
    if t.startswith(("SH", "SZ")) and len(t) == 8 and t[2:].isdigit():
        suffix = ".SH" if t.startswith("SH") else ".SZ"
        return "CN", f"{t[2:]}{suffix}"
    if t.isdigit() and len(t) == 6:
        if t.startswith(("6", "5", "9")):
            return "CN", f"{t}.SH"
        return "CN", f"{t}.SZ"
    return "US", t


def _cn_tx_code(symbol: str) -> str:
    bare = symbol.split(".")[0]
    if symbol.endswith(".SH") or bare.startswith(("6", "5")):
        return f"sh{bare}"
    return f"sz{bare}"


def load_watchlist_meta(
    market: str | None = None,
    watchlist_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load user's persistent custom watchlist metadata from `advisor/watchlist.json`."""
    path = watchlist_path or WATCHLIST_PATH
    if not path.exists() and watchlist_path is None:
        seed_path = path.with_name("watchlist.seed.json")
        if seed_path.exists():
            path = seed_path
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    markets = [market.upper()] if market else ["US", "CN"]
    out: dict[str, dict[str, Any]] = {}
    for mkt in markets:
        for item in raw.get(mkt, []):
            norm_mkt, sym = normalize_ticker(str(item.get("symbol", "")))
            if not sym or norm_mkt != mkt:
                continue
            entry: dict[str, Any] = {
                "symbol": sym,
                "name": str(item.get("name") or sym),
                "market": mkt,
                "asset_class": str(item.get("asset_class") or "equity"),
                "cluster": str(item.get("cluster") or f"{mkt}_OTHER"),
                "leveraged": bool(item.get("leveraged", False)),
                "tags": list(item.get("tags") or []),
                "is_watchlist": True,
            }
            cache_p = WATCHLIST_CACHE_DIR / mkt.lower() / "1d" / f"{sym}.csv"
            if cache_p.exists():
                entry["csv_path"] = cache_p
            out[sym] = entry
    return out


def _merge_watchlist_into_meta(
    meta: dict[str, dict[str, Any]],
    market: str,
    watchlist_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    wl = load_watchlist_meta(market=market, watchlist_path=watchlist_path)
    for sym, info in wl.items():
        if sym in meta:
            meta[sym]["is_watchlist"] = True
            meta[sym]["leveraged"] = bool(info.get("leveraged", meta[sym].get("leveraged", False)))
            if info.get("tags"):
                meta[sym]["tags"] = info["tags"]
        else:
            meta[sym] = info
    return meta


def get_us_universe_meta(
    include_watchlist: bool = False,
    watchlist_path: Path | None = None,
    include_wide_expansion: bool = True,
    require_csv: bool = True,
) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for item in US_LONG_UNIVERSE:
        csv_path = ROOT_DIR / "data" / "raw" / "us" / "1d" / f"{item.symbol}.csv"
        if require_csv and not csv_path.exists():
            continue
        meta[item.symbol] = {
            "symbol": item.symbol,
            "name": item.name,
            "market": "US",
            "asset_class": item.asset_class,
            "cluster": item.correlation_cluster,
            "is_otc": bool(getattr(item, "is_otc", False)),
            "is_delisted": bool(getattr(item, "is_delisted", False)),
            "delisted_date": getattr(item, "delisted_date", None),
            "exchange": getattr(item, "exchange", ""),
            "csv_path": csv_path,
        }
    if include_wide_expansion:
        for us_manifest in (
            ROOT_DIR / "data" / "factors" / "us_wide_expansion" / "universe_manifest.json",
            ROOT_DIR / "data" / "factors" / "us_extra_expansion" / "universe_manifest.json",
        ):
            if not us_manifest.exists():
                continue
            rows = json.loads(us_manifest.read_text(encoding="utf-8"))
            for r in rows:
                sym = str(r.get("symbol", "")).strip()
                if not sym or sym in meta:
                    continue
                p = ROOT_DIR / r["csv_relpath"]
                if require_csv and not p.exists():
                    continue
                meta[sym] = {
                    "symbol": sym,
                    "name": r.get("name", sym),
                    "market": "US",
                    "asset_class": r.get("asset_class", "equity"),
                    "cluster": r.get("correlation_cluster", "US_OTHER"),
                    "leveraged": bool(r.get("leveraged", False)),
                    "is_otc": bool(r.get("is_otc", False)),
                    "is_delisted": bool(r.get("is_delisted", False)),
                    "delisted_date": r.get("delisted_date"),
                    "effective_from": r.get("effective_from"),
                    "effective_to": r.get("effective_to"),
                    "exchange": r.get("exchange", ""),
                    "csv_path": p,
                }
    if include_watchlist:
        _merge_watchlist_into_meta(meta, "US", watchlist_path=watchlist_path)
    return meta


def get_cn_universe_meta(
    include_delisted: bool = False,
    include_watchlist: bool = False,
    watchlist_path: Path | None = None,
    include_tech_expansion: bool = True,
    include_wide_expansion: bool = True,
    require_csv: bool = True,
) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    # 1. Core CN ETFs (broad, sector, gold, bond)
    for item in CN_LONG_UNIVERSE:
        if item.asset_class != "etf":
            continue
        p = ROOT_DIR / "data" / "raw" / "cn" / "1d" / f"{item.symbol}.csv"
        if (not require_csv) or p.exists():
            meta[item.symbol] = {
                "symbol": item.symbol,
                "name": item.name,
                "market": "CN",
                "asset_class": "etf",
                "cluster": item.correlation_cluster,
                "is_delisted": False,
                "csv_path": p,
            }
    # Add bond ETFs from batch10 cache
    for sym, nm in [("511010.SH", "国债ETF"), ("511260.SH", "十年国债ETF")]:
        p = ROOT_DIR / "data" / "factors" / "batch10" / "cn_bond_etfs" / f"{sym}.csv"
        if (not require_csv) or p.exists():
            meta[sym] = {
                "symbol": sym,
                "name": nm,
                "market": "CN",
                "asset_class": "etf",
                "cluster": "CN_BOND",
                "is_delisted": False,
                "csv_path": p,
            }

    # 2. Expanded manifests (baseline wide160 -> curated hard-tech -> CSI300+CSI500 wide800)
    manifest_specs: list[tuple[Path, bool]] = [
        (ROOT_DIR / "data" / "factors" / "cn_wide_160" / "universe_manifest.json", True),
    ]
    if include_tech_expansion:
        manifest_specs.append((ROOT_DIR / "data" / "factors" / "cn_tech_expansion" / "universe_manifest.json", True))
    if include_wide_expansion:
        manifest_specs.append((ROOT_DIR / "data" / "factors" / "cn_wide_expansion" / "universe_manifest.json", False))
        manifest_specs.append((ROOT_DIR / "data" / "factors" / "cn_extra_expansion" / "universe_manifest.json", False))

    for manifest_path, allow_override in manifest_specs:
        if not manifest_path.exists():
            continue
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        for r in rows:
            is_del = bool(r.get("is_delisted", False))
            if is_del and not include_delisted:
                continue
            sym = r["symbol"]
            if not allow_override and sym in meta:
                continue
            p = ROOT_DIR / r["csv_relpath"]
            if require_csv and not p.exists():
                continue
            meta[sym] = {
                "symbol": sym,
                "name": r.get("name", sym),
                "market": "CN",
                "asset_class": r.get("asset_class", "equity"),
                "cluster": r.get("correlation_cluster", "CN_OTHER"),
                "is_delisted": is_del,
                "delisted_date": r.get("delisted_date"),
                "effective_from": r.get("effective_from"),
                "effective_to": r.get("effective_to"),
                "exchange": r.get("exchange", ""),
                "csv_path": p,
            }
    if include_watchlist:
        _merge_watchlist_into_meta(meta, "CN", watchlist_path=watchlist_path)
    return meta


def filter_universe_meta_as_of(
    meta: dict[str, dict[str, Any]],
    as_of_date: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Filter universe metadata to constituents active on `as_of_date` and report survivorship coverage."""
    cutoff = str(as_of_date or "").strip()[:10]
    has_pit_intervals = any(bool(v.get("effective_from") or v.get("effective_to")) for v in meta.values())
    delisted_total = sum(1 for v in meta.values() if v.get("is_delisted"))
    if not cutoff or not has_pit_intervals:
        return dict(meta), {
            "as_of_date": cutoff or None,
            "total_symbols": len(meta),
            "active_symbols": len(meta),
            "delisted_included": delisted_total,
            "has_pit_constituent_intervals": has_pit_intervals,
            "survivorship_bias_status": "UNVERIFIED_STATIC_MANIFEST" if not has_pit_intervals else "PIT_INTERVAL_FILTERED",
        }

    filtered: dict[str, dict[str, Any]] = {}
    for sym, info in meta.items():
        ef = str(info.get("effective_from") or "").strip()[:10]
        et = str(info.get("effective_to") or info.get("delisted_date") or "").strip()[:10]
        if ef and cutoff < ef:
            continue
        if et and cutoff > et:
            continue
        filtered[sym] = info
    return filtered, {
        "as_of_date": cutoff,
        "total_symbols": len(meta),
        "active_symbols": len(filtered),
        "delisted_included": sum(1 for v in filtered.values() if v.get("is_delisted")),
        "has_pit_constituent_intervals": True,
        "survivorship_bias_status": "PIT_INTERVAL_FILTERED",
    }


def _read_local_ohlcv(csv_path: Path, market: str, symbol: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "raw_close" not in df.columns:
        df["raw_close"] = df["close"]
    if "amount" not in df.columns:
        df["amount"] = df["close"] * df["volume"]
    df["date_str"] = df["timestamp"].dt.tz_convert("America/New_York" if market == "US" else "Asia/Shanghai").dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates("date_str", keep="last").reset_index(drop=True)
    return df


CN_CALENDAR_PATH = ROOT_DIR / "advisor" / "cn_market_calendar.json"
_US_EARLY_CLOSE_FALLBACK: frozenset[date] = frozenset({
    date(2026, 11, 27),
    date(2026, 12, 24),
    date(2027, 11, 26),
    date(2028, 7, 3),
    date(2028, 11, 24),
})


@lru_cache(maxsize=1)
def _load_cn_holidays_map() -> dict[date, str]:
    out: dict[date, str] = {}
    if CN_CALENDAR_PATH.is_file():
        try:
            raw = json.loads(CN_CALENDAR_PATH.read_text(encoding="utf-8"))
            for k, v in (raw.get("holidays") or {}).items():
                out[date.fromisoformat(str(k)[:10])] = str(v)
        except Exception:
            pass
    return out


def get_cn_holiday_name(d: date) -> str | None:
    return _load_cn_holidays_map().get(d)


def is_cn_market_holiday(d: date) -> bool:
    return d in _load_cn_holidays_map()


def is_cn_trading_day(d: date) -> bool:
    return d.weekday() < 5 and not is_cn_market_holiday(d)


def get_last_cn_trading_day(d: date) -> date:
    cur = d
    for _ in range(25):
        if is_cn_trading_day(cur):
            return cur
        cur -= timedelta(days=1)
    return d


def get_next_cn_trading_day(d: date, *, strict: bool = False) -> date:
    cur = d + timedelta(days=1) if strict else d
    for _ in range(25):
        if is_cn_trading_day(cur):
            return cur
        cur += timedelta(days=1)
    return cur


def _dl_easter_sunday(year: int) -> date:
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


def _dl_observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _dl_nth_weekday(year: int, month: int, wd: int, n: int) -> date:
    first = date(year, month, 1)
    off = (wd - first.weekday()) % 7
    return first + timedelta(days=off + (n - 1) * 7)


def _dl_last_weekday(year: int, month: int, wd: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    off = (last.weekday() - wd) % 7
    return last - timedelta(days=off)


@lru_cache(maxsize=16)
def _dl_us_holidays_for_year(year: int) -> dict[date, str]:
    hols: dict[date, str] = {}
    nyd = _dl_observed(date(year, 1, 1))
    if nyd.year == year:
        hols[nyd] = "New Year's Day"
    hols[_dl_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    hols[_dl_nth_weekday(year, 2, 0, 3)] = "Presidents' Day"
    hols[_dl_easter_sunday(year) - timedelta(days=2)] = "Good Friday"
    hols[_dl_last_weekday(year, 5, 0)] = "Memorial Day"
    if year >= 2022:
        hols[_dl_observed(date(year, 6, 19))] = "Juneteenth"
    hols[_dl_observed(date(year, 7, 4))] = "Independence Day"
    hols[_dl_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    hols[_dl_nth_weekday(year, 11, 3, 4)] = "Thanksgiving Day"
    hols[_dl_observed(date(year, 12, 25))] = "Christmas Day"
    return hols


def _dl_is_us_holiday(d: date) -> bool:
    return d in _dl_us_holidays_for_year(d.year)


def _dl_us_holiday_name(d: date) -> str | None:
    return _dl_us_holidays_for_year(d.year).get(d)


def _dl_is_us_trading_day(d: date) -> bool:
    return d.weekday() < 5 and not _dl_is_us_holiday(d)


def _dl_last_us_trading_day(d: date) -> date:
    cur = d
    for _ in range(14):
        if _dl_is_us_trading_day(cur):
            return cur
        cur -= timedelta(days=1)
    return d


def _dl_us_close_minutes(d: date) -> int:
    return 13 * 60 if d in _US_EARLY_CLOSE_FALLBACK else 16 * 60


def _has_missing_weekdays(last_date_str: str, target_date_str: str, market: str = "CN") -> bool:
    """Return True if any actual exchange trading day sits strictly between last_date_str and target_date_str."""
    try:
        d1 = pd.Timestamp(last_date_str).date()
        d2 = pd.Timestamp(target_date_str).date()
    except Exception:
        return True
    if d2 <= d1:
        return False
    mkt = (market or "CN").upper()
    cur = d1 + timedelta(days=1)
    while cur < d2:
        if mkt == "CN":
            if is_cn_trading_day(cur):
                return True
        elif mkt == "US":
            if _dl_is_us_trading_day(cur):
                return True
        elif cur.weekday() < 5:
            return True
        cur += timedelta(days=1)
    return False


def _u_curve_fraction(elapsed_min: float, knots: tuple[tuple[float, float], ...]) -> float:
    """Piecewise-linear interpolation along an empirical intraday U-shaped volume cumulative curve."""
    if elapsed_min <= knots[0][0]:
        return knots[0][1]
    if elapsed_min >= knots[-1][0]:
        return knots[-1][1]
    for (x0, y0), (x1, y1) in zip(knots[:-1], knots[1:]):
        if x0 <= elapsed_min <= x1:
            t = (elapsed_min - x0) / max(x1 - x0, 1e-6)
            return y0 + t * (y1 - y0)
    return 1.0


_US_VOL_U_KNOTS: tuple[tuple[float, float], ...] = (
    (0.0, 0.05),
    (30.0, 0.18),
    (60.0, 0.29),
    (120.0, 0.44),
    (195.0, 0.58),
    (270.0, 0.72),
    (330.0, 0.84),
    (390.0, 1.00),
)
_CN_VOL_U_KNOTS: tuple[tuple[float, float], ...] = (
    (0.0, 0.05),
    (15.0, 0.16),
    (30.0, 0.25),
    (60.0, 0.38),
    (120.0, 0.56),
    (180.0, 0.74),
    (210.0, 0.85),
    (240.0, 1.00),
)


def is_market_live_intraday(market: str, now_utc: datetime | None = None) -> dict[str, Any]:
    """Return whether US or CN cash equity market is currently inside an unclosed regular session (holiday & weekend aware)."""
    mkt = market.upper()
    cur_utc = now_utc if now_utc is not None else datetime.now(ZoneInfo("UTC"))
    if cur_utc.tzinfo is None:
        cur_utc = cur_utc.replace(tzinfo=ZoneInfo("UTC"))
    if mkt == "CN":
        now_sh = cur_utc.astimezone(ZoneInfo("Asia/Shanghai"))
        d_sh = now_sh.date()
        wd = now_sh.weekday()
        hol = get_cn_holiday_name(d_sh)
        if hol is not None:
            return {
                "is_intraday": False,
                "session": "CN_HOLIDAY",
                "label_cn": f"A股休市({hol})",
                "trade_date": get_last_cn_trading_day(d_sh).isoformat(),
                "is_holiday": True,
                "holiday_name": hol,
                "is_weekend": False,
            }
        if wd >= 5:
            return {
                "is_intraday": False,
                "session": "CN_WEEKEND",
                "label_cn": "A股周末休市",
                "trade_date": get_last_cn_trading_day(d_sh).isoformat(),
                "is_holiday": False,
                "holiday_name": None,
                "is_weekend": True,
            }
        mins = now_sh.hour * 60 + now_sh.minute
        if 9 * 60 + 25 <= mins < 11 * 60 + 32:
            return {"is_intraday": True, "session": "CN_AM", "label_cn": "A股早盘交易中(未收盘)", "trade_date": d_sh.isoformat(), "is_holiday": False, "holiday_name": None, "is_weekend": False}
        if 11 * 60 + 32 <= mins < 13 * 60:
            return {"is_intraday": True, "session": "CN_LUNCH", "label_cn": "A股午间休市(未收盘)", "trade_date": d_sh.isoformat(), "is_holiday": False, "holiday_name": None, "is_weekend": False}
        if 13 * 60 <= mins < 15 * 60 + 2:
            return {"is_intraday": True, "session": "CN_PM", "label_cn": "A股午盘交易中(未收盘)", "trade_date": d_sh.isoformat(), "is_holiday": False, "holiday_name": None, "is_weekend": False}
        lbl = "A股盘前未开盘" if mins < 9 * 60 + 25 else "A股已收盘"
        td_str = get_last_cn_trading_day(d_sh - timedelta(days=1)).isoformat() if mins < 9 * 60 + 25 else d_sh.isoformat()
        return {"is_intraday": False, "session": "CN_CLOSED", "label_cn": lbl, "trade_date": td_str, "is_holiday": False, "holiday_name": None, "is_weekend": False}

    now_et = cur_utc.astimezone(ZoneInfo("America/New_York"))
    d_et = now_et.date()
    wd = now_et.weekday()
    us_hol = _dl_us_holiday_name(d_et)
    if us_hol is not None:
        return {
            "is_intraday": False,
            "session": "US_HOLIDAY",
            "label_cn": f"美股休市({us_hol})",
            "trade_date": _dl_last_us_trading_day(d_et).isoformat(),
            "is_holiday": True,
            "holiday_name": us_hol,
            "is_weekend": False,
        }
    if wd >= 5:
        return {
            "is_intraday": False,
            "session": "US_WEEKEND",
            "label_cn": "美股周末休市",
            "trade_date": _dl_last_us_trading_day(d_et).isoformat(),
            "is_holiday": False,
            "holiday_name": None,
            "is_weekend": True,
        }
    mins = now_et.hour * 60 + now_et.minute
    close_mins = _dl_us_close_minutes(d_et)
    if mins < 9 * 60 + 30:
        return {
            "is_intraday": False,
            "session": "US_PREOPEN",
            "label_cn": "美股盘前未开盘",
            "trade_date": _dl_last_us_trading_day(d_et - timedelta(days=1)).isoformat(),
            "is_holiday": False,
            "holiday_name": None,
            "is_weekend": False,
        }
    if 9 * 60 + 30 <= mins < close_mins + 2:
        lbl = "美股半日市交易中(未收盘)" if close_mins == 13 * 60 else "美股常规盘交易中(未收盘)"
        return {"is_intraday": True, "session": "US_REGULAR", "label_cn": lbl, "trade_date": d_et.isoformat(), "is_holiday": False, "holiday_name": None, "is_weekend": False}
    return {"is_intraday": False, "session": "US_CLOSED", "label_cn": "美股常规盘已收盘", "trade_date": d_et.isoformat(), "is_holiday": False, "holiday_name": None, "is_weekend": False}


def _merge_incremental(base_df: pd.DataFrame, inc_df: pd.DataFrame, market: str) -> pd.DataFrame:
    if base_df is None or base_df.empty:
        return inc_df
    if inc_df is None or inc_df.empty:
        return base_df

    from zoneinfo import ZoneInfo

    # Align adjustment scale cleanly ONLY on completed historical overlap (NEVER an unclosed today bar!)
    tz = "America/New_York" if market == "US" else "Asia/Shanghai"
    today_mkt = datetime.now(ZoneInfo(tz)).strftime("%Y-%m-%d")
    if "date_str" not in base_df.columns:
        base_df = base_df.copy()
        base_df["date_str"] = pd.to_datetime(base_df["timestamp"], utc=True).dt.tz_convert(tz).dt.strftime("%Y-%m-%d")
    if "date_str" not in inc_df.columns:
        inc_df = inc_df.copy()
        inc_df["date_str"] = pd.to_datetime(inc_df["timestamp"], utc=True).dt.tz_convert(tz).dt.strftime("%Y-%m-%d")

    overlap = set(base_df["date_str"]).intersection(set(inc_df["date_str"]))
    # Strictly exclude today's live intraday bar so intraday price ticks are NEVER treated as stock splits!
    closed_overlap = sorted(d for d in overlap if d < today_mkt)
    adj_base = base_df.copy()
    if closed_overlap and (len(closed_overlap) >= 2 or len(inc_df) >= 2):
        common_d = closed_overlap[-1]
        b_c = float(base_df.loc[base_df["date_str"] == common_d, "close"].iloc[-1])
        i_c = float(inc_df.loc[inc_df["date_str"] == common_d, "close"].iloc[-1])
        if b_c > 0 and i_c > 0 and abs(i_c / b_c - 1.0) > 1e-4:
            scale = i_c / b_c
            scale_ok = 0.25 <= scale <= 4.0
            if scale_ok and len(closed_overlap) >= 2:
                prev_d = closed_overlap[-2]
                b_p = float(base_df.loc[base_df["date_str"] == prev_d, "close"].iloc[-1])
                i_p = float(inc_df.loc[inc_df["date_str"] == prev_d, "close"].iloc[-1])
                if b_p > 0 and i_p > 0:
                    prev_scale = i_p / b_p
                    # Genuine split/dividend qfq shift moves all prior closed bars by a consistent ratio
                    if abs(scale / prev_scale - 1.0) > 0.015:
                        scale_ok = False
            if scale_ok:
                for col in ("open", "high", "low", "close"):
                    adj_base[col] = adj_base[col] * scale

    keep_cols = ["timestamp", "open", "high", "low", "close", "raw_close", "volume", "amount", "date_str"]
    n_left, n_right = len(adj_base), len(inc_df)
    col_arrays: dict[str, Any] = {}
    for c in keep_cols:
        is_str_col = c in ("timestamp", "date_str")
        na_val: Any = None if is_str_col else np.nan
        na_dt: Any = object if is_str_col else float
        s1 = adj_base[c] if (c in adj_base.columns and not adj_base[c].isna().all()) else None
        s2 = inc_df[c] if (c in inc_df.columns and not inc_df[c].isna().all()) else None
        if s1 is not None and s2 is not None:
            col_arrays[c] = np.concatenate([s1.to_numpy(), s2.to_numpy()])
        elif s1 is not None:
            pad = np.full(n_right, na_val, dtype=object if is_str_col else s1.dtype)
            col_arrays[c] = np.concatenate([s1.to_numpy(), pad])
        elif s2 is not None:
            pad = np.full(n_left, na_val, dtype=object if is_str_col else s2.dtype)
            col_arrays[c] = np.concatenate([pad, s2.to_numpy()])
        else:
            col_arrays[c] = np.full(n_left + n_right, na_val, dtype=na_dt)
    merged = pd.DataFrame(col_arrays, columns=keep_cols)
    merged = merged.drop_duplicates("date_str", keep="last").sort_values("date_str").reset_index(drop=True)
    return merged


def _project_us_intraday_volume(std: pd.DataFrame, now_et_override: datetime | None = None) -> pd.DataFrame:
    """Project partial regular-session volume to full-day equivalent using an empirical U-shaped curve (holiday & early-close aware)."""
    if std.empty:
        return std

    now_et = now_et_override or datetime.now(ZoneInfo("America/New_York"))
    d_et = now_et.date()
    today_et = d_et.isoformat()
    if std["date_str"].iloc[-1] == today_et and _dl_is_us_trading_day(d_et):
        close_mins = _dl_us_close_minutes(d_et)
        session_len = float(close_mins - (9 * 60 + 30))  # 210m on early-close, 390m regular
        mins_open = (now_et.hour * 60 + now_et.minute) - (9 * 60 + 30)
        if 5 <= mins_open < (session_len - 5):
            scaled_elapsed = float(mins_open) * (390.0 / session_len)
            frac = max(_u_curve_fraction(scaled_elapsed, _US_VOL_U_KNOTS), 0.12)
            last_i = std.index[-1]
            std["volume"] = std["volume"].astype(float)
            std["amount"] = std["amount"].astype(float)
            std.loc[last_i, "volume"] = float(std.loc[last_i, "volume"]) / frac
            std.loc[last_i, "amount"] = float(std.loc[last_i, "amount"]) / frac
    return std


def fetch_us_v8_chart_one(symbol: str, period: str = "1mo", timeout: float = 6.0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Crumb-free direct Yahoo Finance v8 Chart HTTP fetcher (immune to yfinance 401 Invalid Crumb)."""
    import requests

    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0"}
    valid_ranges = {"5d": "5d", "10d": "1mo", "1mo": "1mo", "2mo": "3mo", "3mo": "3mo", "6mo": "6mo", "1y": "1y", "2y": "2y", "5y": "5y"}
    rng = valid_ranges.get(period, "3mo")

    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            r = requests.get(
                f"https://{host}/v8/finance/chart/{symbol}",
                params={"interval": "1d", "range": rng, "events": "div,splits"},
                headers=hdr,
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            res_list = (r.json().get("chart") or {}).get("result") or []
            if not res_list:
                continue
            res = res_list[0]
            meta = res.get("meta") or {}
            ts_arr = res.get("timestamp") or []
            q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
            adj_arr = ((res.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")
            if not ts_arr or not q.get("close"):
                continue

            closes = pd.to_numeric(pd.Series(q.get("close")), errors="coerce")
            opens = pd.to_numeric(pd.Series(q.get("open")), errors="coerce")
            highs = pd.to_numeric(pd.Series(q.get("high")), errors="coerce")
            lows = pd.to_numeric(pd.Series(q.get("low")), errors="coerce")
            vols = pd.to_numeric(pd.Series(q.get("volume")), errors="coerce").fillna(0.0)
            if adj_arr and len(adj_arr) == len(ts_arr):
                adj_c = pd.to_numeric(pd.Series(adj_arr), errors="coerce").fillna(closes)
            else:
                adj_c = closes
            adj_ratio = (adj_c / closes).replace([np.inf, -np.inf], 1.0).fillna(1.0)
            df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(ts_arr, unit="s", utc=True),
                    "open": opens * adj_ratio,
                    "high": highs * adj_ratio,
                    "low": lows * adj_ratio,
                    "close": adj_c,
                    "raw_close": closes,
                    "volume": vols,
                    "amount": closes * vols,
                }
            ).dropna(subset=["open", "high", "low", "close"])
            if df.empty:
                continue
            std = standardize_ohlcv(df, market="US", timeframe="1d", symbol=symbol)
            std["timestamp"] = pd.to_datetime(std["timestamp"], utc=True)
            std["date_str"] = std["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
            std = std.drop_duplicates("date_str", keep="last").reset_index(drop=True)
            std = _project_us_intraday_volume(std)
            return std, meta
        except Exception:
            continue
    return pd.DataFrame(), {}


_YF_DOWNLOAD_LOCK = threading.Lock()
_YF_DOWNLOAD_BREAKER_UNTIL: float = 0.0
_YF_DOWNLOAD_COOLDOWN_SEC: float = 300.0


def reset_us_yf_download_breaker() -> None:
    """Reset module-level yf.download 401/empty circuit breaker (intended for tests)."""
    global _YF_DOWNLOAD_BREAKER_UNTIL
    with _YF_DOWNLOAD_LOCK:
        _YF_DOWNLOAD_BREAKER_UNTIL = 0.0


def is_us_yf_download_breaker_open() -> bool:
    """True while yfinance download/history endpoints are in 401/empty cooldown."""
    with _YF_DOWNLOAD_LOCK:
        return _YF_DOWNLOAD_BREAKER_UNTIL > time.monotonic()


def fetch_us_live_batch(symbols: list[str], period: str = "1mo") -> dict[str, pd.DataFrame]:
    """Fast batch download for US symbols using yfinance with 401 circuit breaker + unbounded crumb-free v8 recovery."""
    global _YF_DOWNLOAD_BREAKER_UNTIL
    if not symbols:
        return {}

    out: dict[str, pd.DataFrame] = {}
    now_m = time.monotonic()
    with _YF_DOWNLOAD_LOCK:
        breaker_open = _YF_DOWNLOAD_BREAKER_UNTIL > now_m

    raw = None
    yf_failed = False
    if not breaker_open:
        try:
            import yfinance as yf

            raw = yf.download(
                tickers=symbols,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                yf_failed = True
        except Exception:
            raw = None
            yf_failed = True

    if raw is not None and not raw.empty:
        multi = isinstance(raw.columns, pd.MultiIndex)
        for sym in symbols:
            try:
                sub = raw[sym].dropna(how="all") if multi else raw.dropna(how="all")
                if sub is None or sub.empty:
                    continue
                sub = sub.reset_index()
                ts_col = "Date" if "Date" in sub.columns else "Datetime"
                close_col = "Adj Close" if "Adj Close" in sub.columns and sub["Adj Close"].notna().any() else "Close"
                adj_ratio = (sub[close_col] / sub["Close"]).replace([np.inf, -np.inf], 1.0).fillna(1.0)
                df = pd.DataFrame(
                    {
                        "timestamp": sub[ts_col],
                        "open": sub["Open"] * adj_ratio,
                        "high": sub["High"] * adj_ratio,
                        "low": sub["Low"] * adj_ratio,
                        "close": sub[close_col],
                        "raw_close": sub["Close"],
                        "volume": sub["Volume"],
                        "amount": sub["Close"] * sub["Volume"],
                    }
                )
                std = standardize_ohlcv(df, market="US", timeframe="1d", symbol=sym)
                std["timestamp"] = pd.to_datetime(std["timestamp"], utc=True)
                std["date_str"] = std["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
                std = _project_us_intraday_volume(std)
                if not std.empty:
                    out[sym] = std
            except Exception:
                continue

    if not breaker_open and (yf_failed or len(out) == 0):
        with _YF_DOWNLOAD_LOCK:
            _YF_DOWNLOAD_BREAKER_UNTIL = time.monotonic() + _YF_DOWNLOAD_COOLDOWN_SEC

    # Unbounded crumb-free v8 HTTP recovery for ALL missing symbols (fixes 401 Invalid Crumb & >24 batch drop)
    missing = [s for s in symbols if s not in out]
    if missing:
        if len(missing) == 1:
            try:
                df_v8, _ = fetch_us_v8_chart_one(missing[0], period=period)
                if not df_v8.empty:
                    out[missing[0]] = df_v8
            except Exception:
                pass
        else:
            with ThreadPoolExecutor(max_workers=min(8, len(missing))) as pool:
                futs = {pool.submit(fetch_us_v8_chart_one, s, period): s for s in missing}
                for fut in as_completed(futs):
                    s = futs[fut]
                    try:
                        df_v8, _ = fut.result(timeout=12.0)
                        if not df_v8.empty:
                            out[s] = df_v8
                    except Exception:
                        pass
    return out


def _cn_session_fraction(ts_raw: str) -> float:
    """Return expected cumulative volume fraction along A-share intraday U-curve for partial-volume projection."""
    if len(ts_raw) < 12:
        return 1.0
    try:
        from zoneinfo import ZoneInfo

        now_sh = datetime.now(ZoneInfo("Asia/Shanghai"))
        q_date = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}"
        if q_date != now_sh.strftime("%Y-%m-%d") or now_sh.weekday() >= 5:
            return 1.0
        hh = int(ts_raw[8:10])
        mm = int(ts_raw[10:12])
        cur = hh * 60 + mm
        if cur < 9 * 60 + 35:
            return 1.0
        if cur <= 11 * 60 + 30:
            elapsed = cur - (9 * 60 + 30)
        elif cur < 13 * 60:
            elapsed = 120
        elif cur < 14 * 60 + 58:
            elapsed = 120 + (cur - 13 * 60)
        else:
            return 1.0
        return max(_u_curve_fraction(float(elapsed), _CN_VOL_U_KNOTS), 0.16)
    except Exception:
        return 1.0


def fetch_cn_spot_batch(symbols: list[str], chunk_size: int = 80, max_workers: int = 4) -> dict[str, dict[str, Any]]:
    """Fast concurrent batch real-time CN stock/ETF Level-1 quotes via Tencent (qt.gtimg.cn)."""
    if not symbols:
        return {}
    import requests

    tx_to_sym = {_cn_tx_code(s): s for s in symbols}
    tx_codes = list(tx_to_sym.keys())
    chunks = [tx_codes[i : i + chunk_size] for i in range(0, len(tx_codes), chunk_size)]

    def _fetch_chunk(chunk: list[str]) -> dict[str, dict[str, Any]]:
        chunk_out: dict[str, dict[str, Any]] = {}
        url = f"http://qt.gtimg.cn/q={','.join(chunk)}"
        resp = None
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=6.0, headers={"User-Agent": "Mozilla/5.0 QuantResearchDesk/1.0"})
                if r.status_code == 200 and "~" in r.text:
                    resp = r
                    break
            except Exception:
                pass
            if attempt < 2:
                import time as _time

                _time.sleep(0.25 * (attempt + 1))
        if resp is None:
            return chunk_out
        try:
            resp.encoding = "gbk"
            for line in resp.text.splitlines():
                if "=" not in line or "~" not in line:
                    continue
                lhs, rhs = line.split("=", 1)
                tx_c = lhs.strip().replace("v_", "")
                sym = tx_to_sym.get(tx_c)
                if not sym:
                    continue
                parts = rhs.strip().strip('";').split("~")
                if len(parts) < 38:
                    continue
                try:
                    name = parts[1].strip()
                    close_px = float(parts[3] or 0.0)
                    prev_c = float(parts[4] or 0.0)
                    open_px = float(parts[5] or 0.0)
                    ts_raw = parts[30].strip()
                    high_px = float(parts[33] or 0.0)
                    low_px = float(parts[34] or 0.0)
                    raw_vol = float(parts[36] or 0.0)
                    amt_wan = float(parts[37] or 0.0)
                except (TypeError, ValueError):
                    continue
                if close_px <= 0 or open_px <= 0 or high_px <= 0 or low_px <= 0 or raw_vol <= 0 or len(ts_raw) < 8 or not ts_raw[:8].isdigit():
                    continue
                q_date = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}"
                amt_cny = amt_wan * 10000.0
                if amt_cny > 0:
                    implied_shares = amt_cny / close_px
                    vol_shares = (
                        raw_vol * 100.0
                        if abs(raw_vol * 100.0 / implied_shares - 1.0) < abs(raw_vol / implied_shares - 1.0)
                        else raw_vol
                    )
                else:
                    vol_shares = raw_vol if sym.startswith("688") else raw_vol * 100.0
                    amt_cny = close_px * vol_shares

                frac = _cn_session_fraction(ts_raw)
                if frac < 1.0:
                    vol_shares = vol_shares / frac
                    amt_cny = amt_cny / frac

                def _pf(idx: int) -> float | None:
                    if idx >= len(parts):
                        return None
                    v = _safe_float(parts[idx])
                    return v if (v is not None and v > 0) else None

                chunk_out[sym] = {
                    "name": name,
                    "date_str": q_date,
                    "open": open_px,
                    "high": max(high_px, open_px, close_px),
                    "low": min(low_px, open_px, close_px),
                    "close": close_px,
                    "prev_close": prev_c,
                    "volume": vol_shares,
                    "amount": amt_cny,
                    "turnover_pct": _pf(38),
                    "pe_ttm": _pf(39),
                    "float_cap_yi": _pf(44),
                    "total_cap_yi": _pf(45),
                    "pb": _pf(46),
                    "pe_dyn": _pf(52),
                    "pe_static": _pf(53),
                    "week52_high": _pf(67),
                    "week52_low": _pf(68),
                }
        except Exception:
            pass
        return chunk_out

    out: dict[str, dict[str, Any]] = {}
    if len(chunks) <= 1:
        for ch in chunks:
            out.update(_fetch_chunk(ch))
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(chunks))) as pool:
            for res in pool.map(_fetch_chunk, chunks):
                out.update(res)

    # Single fast retry pass for any dropped symbols before falling back to slow hist API
    missing_tx = [tx for tx, sym in tx_to_sym.items() if sym not in out]
    if missing_tx and len(missing_tx) <= 160:
        for i in range(0, len(missing_tx), 60):
            out.update(_fetch_chunk(missing_tx[i : i + 60]))
    return out


def _overlay_cn_spot_bar(base_df: pd.DataFrame, spot: dict[str, Any], symbol: str) -> pd.DataFrame:
    """Append or replace today's live CN daily bar cleanly WITHOUT intraday rescaling corruption."""
    q_date = spot["date_str"]
    before = pd.DataFrame()
    if base_df is not None and not base_df.empty:
        adj_base = base_df.copy()
        if "date_str" not in adj_base.columns:
            adj_base["date_str"] = (
                pd.to_datetime(adj_base["timestamp"], utc=True)
                .dt.tz_convert("Asia/Shanghai")
                .dt.strftime("%Y-%m-%d")
            )
        # Drop any earlier intraday bar for q_date BEFORE aligning against prev_close
        before = adj_base[adj_base["date_str"] < q_date].copy()
        if not before.empty and spot.get("prev_close", 0.0) > 0:
            last_before_d = str(before["date_str"].iloc[-1])
            prev_hist = float(before["close"].iloc[-1])
            if (
                prev_hist > 0
                and not _has_missing_weekdays(last_before_d, q_date)
                and abs(spot["prev_close"] / prev_hist - 1.0) > 2e-3
            ):
                scale = spot["prev_close"] / prev_hist
                if 0.5 <= scale <= 2.0:
                    for col in ("open", "high", "low", "close"):
                        before[col] = before[col] * scale

    raw_spot = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp(q_date)],
            "open": [spot["open"]],
            "high": [spot["high"]],
            "low": [spot["low"]],
            "close": [spot["close"]],
            "raw_close": [spot["close"]],
            "volume": [spot["volume"]],
            "amount": [spot["amount"]],
        }
    )
    std_spot = standardize_ohlcv(raw_spot, market="CN", timeframe="1d", symbol=symbol)
    std_spot["timestamp"] = pd.to_datetime(std_spot["timestamp"], utc=True)
    std_spot["date_str"] = q_date
    if before.empty:
        return std_spot
    keep_cols = ["timestamp", "open", "high", "low", "close", "raw_close", "volume", "amount", "date_str"]
    for c in keep_cols:
        if c not in before.columns:
            before[c] = np.nan
        if c not in std_spot.columns:
            std_spot[c] = np.nan
    merged = pd.concat([before[keep_cols], std_spot[keep_cols]], ignore_index=True)
    return merged.drop_duplicates("date_str", keep="last").sort_values("date_str").reset_index(drop=True)


def fetch_cn_live_one(symbol: str, days: int = 45) -> pd.DataFrame:
    """Fetch recent CN daily bars via Tencent (no Eastmoney rate limit)."""
    import akshare as ak

    tx_sym = _cn_tx_code(symbol)
    now_sh = datetime.now(ZoneInfo("Asia/Shanghai"))
    start_str = (now_sh - timedelta(days=days)).strftime("%Y%m%d")
    end_str = (now_sh + timedelta(days=2)).strftime("%Y%m%d")
    try:
        raw = ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=start_str, end_date=end_str, adjust="qfq")
        if raw is None or raw.empty:
            return pd.DataFrame()
        vol = pd.to_numeric(raw["volume"], errors="coerce")
        amt = pd.to_numeric(raw["amount"], errors="coerce") if "amount" in raw.columns else pd.Series(np.nan, index=raw.index)
        close = pd.to_numeric(raw["close"], errors="coerce")
        # Verify share vs lot (100-share) unit via implied shares = amount / close
        valid_ratio = (amt.notna() & (amt > 0) & (close > 0) & (vol > 0))
        if valid_ratio.any():
            implied = (amt[valid_ratio] / close[valid_ratio]) / vol[valid_ratio]
            med_ratio = float(implied.median())
            if 50.0 <= med_ratio <= 200.0:
                vol = vol * 100.0
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(raw["date"]),
                "open": pd.to_numeric(raw["open"], errors="coerce"),
                "high": pd.to_numeric(raw["high"], errors="coerce"),
                "low": pd.to_numeric(raw["low"], errors="coerce"),
                "close": close,
                "raw_close": close,
                "volume": vol,
                "amount": np.where(amt.notna() & (amt > 0), amt, close * vol),
            }
        )
        std = standardize_ohlcv(df, market="CN", timeframe="1d", symbol=symbol)
        std["timestamp"] = pd.to_datetime(std["timestamp"], utc=True)
        std["date_str"] = std["timestamp"].dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
        return std
    except Exception:
        return pd.DataFrame()


def fetch_single_stock_live(
    raw_ticker: str,
    lookback_days: int = 420,
) -> tuple[str, str, pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    """Fetch full daily + optional 1h bars and metadata for ANY US or CN symbol."""
    market, sym = normalize_ticker(raw_ticker)
    meta_map = (
        get_us_universe_meta(include_watchlist=True)
        if market == "US"
        else get_cn_universe_meta(include_delisted=True, include_watchlist=True)
    )
    meta = dict(meta_map.get(sym, {"symbol": sym, "name": sym, "market": market, "asset_class": "equity", "cluster": f"{market}_OTHER"}))

    base_df = pd.DataFrame()
    if "csv_path" in meta and Path(meta["csv_path"]).exists():
        base_df = _read_local_ohlcv(Path(meta["csv_path"]), market, sym)

    live_source = "LOCAL_CACHE"
    df_1h: pd.DataFrame | None = None

    if market == "US":
        import yfinance as yf

        try:
            tk = yf.Ticker(sym)
            period = "2mo" if len(base_df) >= 220 else "2y"
            inc_map = fetch_us_live_batch([sym], period=period)
            if sym in inc_map and not inc_map[sym].empty:
                df_1d = _merge_incremental(base_df, inc_map[sym], market="US") if not base_df.empty else inc_map[sym]
                live_source = "LIVE_YFINANCE"
            else:
                df_1d = base_df

            # Optional 1h multi-timeframe context (skip when yfinance crumb circuit breaker is open!)
            if not is_us_yf_download_breaker_open():
                try:
                    h1 = tk.history(period="1mo", interval="60m", auto_adjust=False)
                    if h1 is not None and not h1.empty:
                        h1 = h1.reset_index()
                        ts_c = "Datetime" if "Datetime" in h1.columns else "Date"
                        df_1h = pd.DataFrame(
                            {
                                "timestamp": pd.to_datetime(h1[ts_c], utc=True),
                                "open": h1["Open"].astype(float),
                                "high": h1["High"].astype(float),
                                "low": h1["Low"].astype(float),
                                "close": h1["Close"].astype(float),
                                "volume": h1["Volume"].astype(float),
                            }
                        ).dropna(subset=["close"])
                except Exception:
                    df_1h = None

            # Enrich name/asset_class for ad-hoc tickers via crumb-free v8 meta (avoids redundant tk.info 401s)
            if meta.get("name") == sym:
                try:
                    _, v8_meta = fetch_us_v8_chart_one(sym, period="5d")
                    if v8_meta:
                        meta["name"] = v8_meta.get("shortName") or v8_meta.get("longName") or sym
                        itype = str(v8_meta.get("instrumentType") or "").upper()
                        if itype == "ETF":
                            meta["asset_class"] = "etf"
                except Exception:
                    pass
        except Exception:
            df_1d = base_df
    else:
        # CN via Tencent daily + real-time spot overlay
        spot_map = fetch_cn_spot_batch([sym])
        sp = spot_map.get(sym)
        if sp:
            if meta.get("name") == sym and sp.get("name"):
                meta["name"] = sp["name"]
            meta["cn_spot_valuation"] = {
                "pe_ttm": sp.get("pe_ttm"),
                "pe_dyn": sp.get("pe_dyn"),
                "pb": sp.get("pb"),
                "total_cap_yi": sp.get("total_cap_yi"),
                "float_cap_yi": sp.get("float_cap_yi"),
                "turnover_pct": sp.get("turnover_pct"),
                "week52_high": sp.get("week52_high"),
                "week52_low": sp.get("week52_low"),
            }

        need_hist = True
        if not base_df.empty and len(base_df) >= 60 and sp:
            last_d = str(base_df["date_str"].iloc[-1])
            last_rc = float(base_df["raw_close"].iloc[-1])
            prev_c = float(sp.get("prev_close") or 0.0)
            if last_d == sp["date_str"] and len(base_df) >= 2:
                prev_d = str(base_df["date_str"].iloc[-2])
                prev_rc = float(base_df["raw_close"].iloc[-2])
                if (
                    not _has_missing_weekdays(prev_d, last_d)
                    and prev_c > 0
                    and abs(prev_rc - prev_c) / prev_c < 1.5e-3
                ):
                    need_hist = False
            elif (
                last_d < sp["date_str"]
                and not _has_missing_weekdays(last_d, sp["date_str"])
                and prev_c > 0
                and abs(last_rc - prev_c) / prev_c < 1.5e-3
            ):
                need_hist = False

        if need_hist:
            days = 45 if len(base_df) >= 60 else max(lookback_days, 540)
            inc = fetch_cn_live_one(sym, days=days)
            if not inc.empty:
                df_1d = _merge_incremental(base_df, inc, market="CN") if not base_df.empty else inc
                live_source = "LIVE_TENCENT"
            else:
                df_1d = base_df
        else:
            df_1d = base_df

        if sp and not df_1d.empty:
            df_1d = _overlay_cn_spot_bar(df_1d, sp, sym)
            live_source = "LIVE_TENCENT_SPOT"

    meta["data_source"] = live_source
    return market, sym, df_1d, df_1h, meta


def _live_cache_path(market: str, symbol: str) -> Path:
    # Versioned v2 subdir bypasses any pre-fix v1 hot-cache CSVs affected by legacy intraday rescaling
    return LIVE_CACHE_DIR / "v2" / market.lower() / "1d" / f"{symbol}.csv"


def _read_live_cache(market: str, symbol: str) -> pd.DataFrame:
    p = _live_cache_path(market, symbol)
    if not p.exists():
        return pd.DataFrame()
    try:
        return _read_local_ohlcv(p, market, symbol)
    except Exception:
        return pd.DataFrame()


def _write_live_cache(market: str, symbol: str, df: pd.DataFrame, keep_rows: int = 80) -> None:
    """Persist lightweight incremental CLOSED daily tail into data/live_cache/ (never touches data/raw/)."""
    if df is None or df.empty:
        return
    try:
        # Exclude unclosed intraday bar so live_cache/v2 only stores finalized daily closes
        write_df = df
        if "date_str" in df.columns:
            sess = is_market_live_intraday(market)
            if sess.get("is_intraday") and sess.get("trade_date"):
                td = str(sess["trade_date"])[:10]
                write_df = df[df["date_str"].astype(str).str[:10] < td]
        if write_df.empty:
            return
        p = _live_cache_path(market, symbol)
        p.parent.mkdir(parents=True, exist_ok=True)
        cols = [c for c in ("timestamp", "open", "high", "low", "close", "raw_close", "volume", "amount") if c in write_df.columns]
        tail = write_df.tail(keep_rows)[cols]
        import tempfile

        fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as tmpf:
                tail.to_csv(tmpf, index=False)
                tmpf.flush()
                os.fsync(tmpf.fileno())
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, p)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception:
        pass


def load_market_universe(
    market: str,
    live: bool = True,
    max_workers: int = 12,
    extra_tickers: list[str] | None = None,
    include_delisted: bool = False,
    include_watchlist: bool = False,
    progress_cb: Any = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load entire US or CN universe, optionally refreshing live incremental bars with non-destructive hot cache."""
    def _emit(stage: str, done: int = 0, total: int = 0) -> None:
        if callable(progress_cb):
            try:
                progress_cb(stage, done, total)
            except Exception:
                pass

    meta_map = (
        get_us_universe_meta(include_watchlist=include_watchlist)
        if market == "US"
        else get_cn_universe_meta(include_delisted=include_delisted, include_watchlist=include_watchlist)
    )
    if extra_tickers:
        for raw_t in extra_tickers:
            m, s = normalize_ticker(raw_t)
            if m == market:
                if s in meta_map:
                    meta_map[s]["is_watchlist"] = True
                else:
                    meta_map[s] = {
                        "symbol": s,
                        "name": s,
                        "market": market,
                        "asset_class": "equity",
                        "cluster": f"{market}_WATCHLIST",
                        "is_watchlist": True,
                    }

    total_syms = len(meta_map)
    _emit("loading_cache", 0, total_syms)

    def _load_one_local(sym_info: tuple[str, dict[str, Any]]) -> tuple[str, pd.DataFrame]:
        sym, info = sym_info
        df = pd.DataFrame()
        p = info.get("csv_path")
        if p and Path(p).exists():
            try:
                df = _read_local_ohlcv(Path(p), market, sym)
            except Exception:
                df = pd.DataFrame()
        hot = _read_live_cache(market, sym)
        if not hot.empty:
            df = _merge_incremental(df, hot, market=market) if not df.empty else hot
        return sym, df

    frames: dict[str, pd.DataFrame] = {}
    items_list = list(meta_map.items())
    if len(items_list) > 80:
        with ThreadPoolExecutor(max_workers=min(8, max_workers)) as pool:
            for sym, df in pool.map(_load_one_local, items_list):
                if not df.empty:
                    frames[sym] = df
    else:
        for pair in items_list:
            sym, df = _load_one_local(pair)
            if not df.empty:
                frames[sym] = df
    _emit("loading_cache", len(frames), total_syms)

    live_updated = 0
    live_failed = 0

    if live:
        syms = list(meta_map.keys())
        _emit("fetching_live", 0, len(syms))
        if market == "US":
            # Separate symbols missing local history (need 2y) from cached symbols (fast 1mo incremental)
            uncached_syms = [s for s in syms if s not in frames or len(frames[s]) < 60]
            cached_syms = [s for s in syms if s not in set(uncached_syms)]

            jobs: list[tuple[list[str], str]] = []
            for i in range(0, len(uncached_syms), 40):
                jobs.append((uncached_syms[i : i + 40], "2y"))
            for i in range(0, len(cached_syms), 80):
                jobs.append((cached_syms[i : i + 80], "1mo"))

            missed_syms: list[tuple[str, str]] = []
            done_cnt = 0

            def _run_us_chunk(job: tuple[list[str], str]) -> tuple[list[str], str, dict[str, pd.DataFrame]]:
                chunk, period = job
                return chunk, period, fetch_us_live_batch(chunk, period=period)

            with ThreadPoolExecutor(max_workers=min(3, max(1, len(jobs)))) as pool:
                futs = [pool.submit(_run_us_chunk, job) for job in jobs]
                for fut in as_completed(futs):
                    chunk, period, inc_map = fut.result()
                    for s in chunk:
                        if s in inc_map and not inc_map[s].empty:
                            merged = _merge_incremental(frames.get(s, pd.DataFrame()), inc_map[s], market="US")
                            frames[s] = merged
                            _write_live_cache("US", s, merged)
                            live_updated += 1
                        else:
                            missed_syms.append((s, period))
                    done_cnt += len(chunk)
                    _emit("fetching_live", min(done_cnt, len(syms)), len(syms))

            # Fast single retry for transient Yahoo misses
            if missed_syms:
                retry_by_period: dict[str, list[str]] = {}
                for s, per in missed_syms:
                    retry_by_period.setdefault(per, []).append(s)
                for per, r_syms in retry_by_period.items():
                    if len(r_syms) <= 35:
                        inc_retry = fetch_us_live_batch(r_syms, period=per)
                    else:
                        inc_retry = {}
                        for j in range(0, len(r_syms), 35):
                            inc_retry.update(fetch_us_live_batch(r_syms[j : j + 35], period=per))
                    still_bad: list[str] = []
                    for s in r_syms:
                        if s in inc_retry and not inc_retry[s].empty:
                            merged = _merge_incremental(frames.get(s, pd.DataFrame()), inc_retry[s], market="US")
                            frames[s] = merged
                            _write_live_cache("US", s, merged)
                            live_updated += 1
                        else:
                            still_bad.append(s)
                    live_failed += len(still_bad)
        else:
            spot_map = fetch_cn_spot_batch(syms, chunk_size=80, max_workers=4)
            need_hist_syms: list[str] = []
            for s in syms:
                sp = spot_map.get(s)
                if sp:
                    if meta_map[s].get("name") == s and sp.get("name"):
                        meta_map[s]["name"] = sp["name"]
                    meta_map[s]["cn_spot_valuation"] = {
                        "pe_ttm": sp.get("pe_ttm"),
                        "pe_dyn": sp.get("pe_dyn"),
                        "pb": sp.get("pb"),
                        "total_cap_yi": sp.get("total_cap_yi"),
                        "float_cap_yi": sp.get("float_cap_yi"),
                        "turnover_pct": sp.get("turnover_pct"),
                        "week52_high": sp.get("week52_high"),
                        "week52_low": sp.get("week52_low"),
                    }
                if s in frames and len(frames[s]) >= 60 and sp:
                    last_d = str(frames[s]["date_str"].iloc[-1])
                    last_rc = float(frames[s]["raw_close"].iloc[-1])
                    prev_c = float(sp.get("prev_close") or 0.0)
                    can_skip_hist = False
                    if last_d == sp["date_str"] and len(frames[s]) >= 2:
                        prev_d = str(frames[s]["date_str"].iloc[-2])
                        prev_rc = float(frames[s]["raw_close"].iloc[-2])
                        if (
                            not _has_missing_weekdays(prev_d, last_d)
                            and prev_c > 0
                            and abs(prev_rc - prev_c) / prev_c < 1.5e-3
                        ):
                            can_skip_hist = True
                    elif (
                        last_d < sp["date_str"]
                        and not _has_missing_weekdays(last_d, sp["date_str"])
                        and prev_c > 0
                        and abs(last_rc - prev_c) / prev_c < 1.5e-3
                    ):
                        can_skip_hist = True
                    if can_skip_hist:
                        merged = _overlay_cn_spot_bar(frames[s], sp, s)
                        frames[s] = merged
                        _write_live_cache("CN", s, merged)
                        live_updated += 1
                        continue
                need_hist_syms.append(s)
            _emit("fetching_live", live_updated, len(syms))

            if need_hist_syms:
                def _fetch_one(s: str) -> tuple[str, pd.DataFrame]:
                    days = 35 if s in frames and len(frames[s]) >= 60 else 540
                    return s, fetch_cn_live_one(s, days=days)

                with ThreadPoolExecutor(max_workers=max(max_workers, 16)) as pool:
                    futs = [pool.submit(_fetch_one, s) for s in need_hist_syms]
                    for idx_h, fut in enumerate(as_completed(futs), 1):
                        s, inc = fut.result()
                        sp = spot_map.get(s)
                        if not inc.empty:
                            merged = _merge_incremental(frames.get(s, pd.DataFrame()), inc, market="CN")
                            if sp:
                                merged = _overlay_cn_spot_bar(merged, sp, s)
                            frames[s] = merged
                            _write_live_cache("CN", s, merged)
                            live_updated += 1
                        elif sp and s in frames and not frames[s].empty:
                            last_d = str(frames[s]["date_str"].iloc[-1])
                            if not _has_missing_weekdays(last_d, sp["date_str"]):
                                merged = _overlay_cn_spot_bar(frames[s], sp, s)
                                frames[s] = merged
                                _write_live_cache("CN", s, merged)
                                live_updated += 1
                            else:
                                live_failed += 1
                        else:
                            live_failed += 1
                        if idx_h % 40 == 0 or idx_h == len(need_hist_syms):
                            _emit("fetching_live", min(live_updated + live_failed, len(syms)), len(syms))

    latest_dates = [df["date_str"].iloc[-1] for df in frames.values() if not df.empty and "date_str" in df.columns]
    latest_date = max(latest_dates) if latest_dates else "DATA_PENDING"

    coverage = {
        "market": market,
        "total_universe": len(meta_map),
        "loaded_symbols": len(frames),
        "live_mode": live,
        "live_updated": live_updated,
        "live_failed": live_failed,
        "latest_date": latest_date,
    }
    return frames, meta_map, coverage


def resolve_cn_style_benchmark(symbol: str, cluster: str = "") -> str:
    """Map a CN symbol/cluster to its peer style benchmark ETF (fallback 510300.SH)."""
    s = str(symbol or "").upper()
    cl = str(cluster or "").upper()
    if s.startswith(("688", "689")):
        return "588000.SH"
    if s.startswith(("300", "301")):
        return "159915.SZ"
    if cl in {"CN_DIV", "CN_BANK", "CN_UTIL", "CN_COAL", "CN_INS", "CN_TRANS"}:
        return "510880.SH"
    if cl in {"CN_SEMI", "CN_CHIP_EQ", "CN_TECH", "CN_AI", "CN_SOFT", "CN_COMM", "CN_ROBOT"}:
        return "510500.SH"
    return "510300.SH"


def load_macro_snapshot(market: str, frames: dict[str, pd.DataFrame], live: bool = True) -> dict[str, Any]:
    """Load latest VIX / VIX3M / HYG-IEF macro info for US, or native liquidity/style/safe-haven regime for CN."""
    info: dict[str, Any] = {}
    if market == "US":
        # Local macro CSV baseline
        macro_p = ROOT_DIR / "data" / "factors" / "us_macro_1d.csv"
        if macro_p.exists():
            mdf = pd.read_csv(macro_p).dropna(subset=["vix"])
            if not mdf.empty:
                info["vix"] = float(mdf["vix"].iloc[-1])
                if "vix3m" in mdf.columns and np.isfinite(mdf["vix3m"].iloc[-1]) and float(mdf["vix3m"].iloc[-1]) > 0:
                    info["vix_vix3m"] = float(mdf["vix"].iloc[-1]) / float(mdf["vix3m"].iloc[-1])
                if "tnx" in mdf.columns and np.isfinite(mdf["tnx"].iloc[-1]):
                    info["tnx"] = float(mdf["tnx"].iloc[-1])
        if live:
            macro_syms = ["^VIX", "^VIX3M", "^TNX"]
            inc = fetch_us_live_batch(macro_syms, period="10d")
            # Fallback crumb-free v8 chart fetch if Yahoo batch dropped an index (^TNX / ^VIX3M)
            for ms in macro_syms:
                if ms not in inc or inc[ms].empty:
                    df_v8, _ = fetch_us_v8_chart_one(ms, period="10d")
                    if not df_v8.empty:
                        inc[ms] = df_v8
            if "^VIX" in inc and not inc["^VIX"].empty:
                info["vix"] = float(inc["^VIX"]["close"].iloc[-1])
            if "^VIX" in inc and "^VIX3M" in inc and not inc["^VIX3M"].empty:
                v3 = float(inc["^VIX3M"]["close"].iloc[-1])
                if v3 > 0:
                    info["vix_vix3m"] = float(inc["^VIX"]["close"].iloc[-1]) / v3
            if "^TNX" in inc and not inc["^TNX"].empty:
                info["tnx"] = float(inc["^TNX"]["close"].iloc[-1])

        if "HYG" in frames and "IEF" in frames:
            hyg = frames["HYG"].set_index("date_str")["close"]
            ief = frames["IEF"].set_index("date_str")["close"]
            ratio = (hyg / ief).dropna()
            if len(ratio) >= 50:
                info["hyg_ief_above_ma50"] = bool(ratio.iloc[-1] >= ratio.rolling(50).mean().iloc[-1])
        return info

    # CN Native Macro Snapshot: Same-Cohort Liquidity Ratio + 6-Style Index Matrix + Safe-Haven Ratio
    from desk.indicators import compute_bbi as _compute_bbi

    eq_tails: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    date_counts: dict[str, int] = {}
    for sym, df in frames.items():
        if df is None or len(df) < 25 or "date_str" not in df.columns or "amount" not in df.columns:
            continue
        code = str(sym).split(".")[0]
        if len(code) != 6 or code.startswith(("51", "56", "58", "15", "16", "50")):
            continue
        tail = df.tail(30)
        d_arr = tail["date_str"].astype(str).str[:10].to_numpy()
        a_arr = pd.to_numeric(tail["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        eq_tails[sym] = (d_arr, a_arr)
        for d_s, av in zip(d_arr, a_arr):
            if av > 0:
                date_counts[d_s] = date_counts.get(d_s, 0) + 1

    if eq_tails and date_counts:
        # Anchor reference date to benchmark 510300.SH if present & well-covered, else latest date with >=60% peak coverage
        peak_cov = max(date_counts.values())
        min_cov = max(5, int(peak_cov * 0.60))
        bench_latest = (
            str(frames["510300.SH"]["date_str"].iloc[-1])[:10]
            if ("510300.SH" in frames and frames["510300.SH"] is not None and not frames["510300.SH"].empty)
            else None
        )
        valid_dates = sorted(d for d, cnt in date_counts.items() if cnt >= min_cov)
        ref_date = bench_latest if (bench_latest and date_counts.get(bench_latest, 0) >= min_cov) else (valid_dates[-1] if valid_dates else None)
        if ref_date:
            # Restrict BOTH numerator and 20d denominator strictly to the exact same symbol cohort active on ref_date
            amt_by_date: dict[str, float] = {}
            for d_arr, a_arr in eq_tails.values():
                if ref_date not in d_arr:
                    continue
                for d_s, av in zip(d_arr, a_arr):
                    if d_s <= ref_date and av > 0:
                        amt_by_date[d_s] = amt_by_date.get(d_s, 0.0) + float(av)
            if len(amt_by_date) >= 12 and ref_date in amt_by_date:
                amt_s = pd.Series(amt_by_date).sort_index()
                ma20_amt = float(amt_s.tail(20).mean())
                latest_amt = float(amt_s.loc[ref_date])
                if ma20_amt > 0:
                    info["cn_amt_ratio"] = round(latest_amt / ma20_amt, 3)
                    info["cn_universe_amt_yi"] = round(latest_amt / 1e8, 1)

    style_specs = (
        ("510300.SH", "沪深300", "large_core"),
        ("510500.SH", "中证500", "mid_growth"),
        ("512100.SH", "中证1000", "small_growth"),
        ("159915.SZ", "创业板", "chinext"),
        ("588000.SH", "科创50", "star50"),
        ("510880.SH", "红利", "dividend"),
    )
    style_scores: dict[str, dict[str, Any]] = {}
    eq_above_bbi = 0
    eq_above_ma20 = 0
    eq_style_total = 0
    for sym, label, key in style_specs:
        df = frames.get(sym)
        if df is None or len(df) < 30:
            continue
        c = pd.to_numeric(df["close"], errors="coerce").dropna()
        if len(c) < 25:
            continue
        px = float(c.iloc[-1])
        bbi_v = float(_compute_bbi(c).iloc[-1])
        ma20_v = float(c.rolling(20).mean().iloc[-1])
        r1 = float(c.pct_change(1).iloc[-1]) * 100.0 if len(c) >= 2 else 0.0
        r5 = float(c.pct_change(5).iloc[-1]) * 100.0 if len(c) >= 6 else 0.0
        r20 = float(c.pct_change(20).iloc[-1]) * 100.0 if len(c) >= 21 else 0.0
        above_bbi = bool(np.isfinite(bbi_v) and px >= bbi_v)
        above_ma20 = bool(np.isfinite(ma20_v) and px >= ma20_v)
        style_scores[key] = {
            "symbol": sym,
            "label": label,
            "ret_1d_pct": round(r1, 2),
            "ret_5d_pct": round(r5, 2),
            "ret_20d_pct": round(r20, 2),
            "above_bbi": above_bbi,
            "above_ma20": above_ma20,
        }
        if key != "dividend":
            eq_style_total += 1
            if above_bbi:
                eq_above_bbi += 1
            if above_ma20:
                eq_above_ma20 += 1

    if style_scores:
        info["cn_style_scores"] = style_scores
        info["cn_style_above_bbi_count"] = eq_above_bbi
        info["cn_style_above_ma20_count"] = eq_above_ma20
        info["cn_style_total"] = eq_style_total
        # Determine dominant style by blended 5d (60%) + 20d (40%) momentum
        ranked = sorted(
            style_scores.items(),
            key=lambda kv: 0.6 * float(kv[1]["ret_5d_pct"]) + 0.4 * float(kv[1]["ret_20d_pct"]),
            reverse=True,
        )
        top_k, top_v = ranked[0]
        if eq_above_bbi == 0:
            dom = "防守避险(债/金/现金)"
        elif top_k == "dividend":
            dom = "红利高股息占优"
        elif top_k in {"chinext", "star50"}:
            dom = f"双创硬科技占优({top_v['label']} 5D {top_v['ret_5d_pct']:+.1f}%)"
        elif top_k in {"small_growth", "mid_growth"}:
            dom = f"中小盘成长占优({top_v['label']} 5D {top_v['ret_5d_pct']:+.1f}%)"
        else:
            dom = f"大盘核心占优({top_v['label']} 5D {top_v['ret_5d_pct']:+.1f}%)"
        info["cn_dominant_style"] = dom

    # Safe-haven Bond + Gold vs CSI300 relative check
    bond_df = frames.get("511010.SH")
    gold_df = frames.get("518880.SH")
    csi_df = frames.get("510300.SH")
    if bond_df is not None and gold_df is not None and csi_df is not None and min(len(bond_df), len(gold_df), len(csi_df)) >= 25:
        b_r20 = float(pd.to_numeric(bond_df["close"], errors="coerce").pct_change(20).iloc[-1])
        g_r20 = float(pd.to_numeric(gold_df["close"], errors="coerce").pct_change(20).iloc[-1])
        c_r20 = float(pd.to_numeric(csi_df["close"], errors="coerce").pct_change(20).iloc[-1])
        if np.isfinite(b_r20) and np.isfinite(g_r20) and np.isfinite(c_r20):
            info["cn_bond_gold_risk_off"] = bool((b_r20 > c_r20 + 0.015) and (g_r20 > c_r20 + 0.015) and c_r20 < 0.0)
    return info


class FundamentalsStore:
    """Fast point-in-time (PIT) lookup for causal fundamentals & earnings surprises (US SEC/YF + CN Sina)."""

    def __init__(self) -> None:
        self.us_sec: dict[str, list[dict[str, Any]]] = {}
        self.us_eps: dict[str, list[dict[str, Any]]] = {}
        self.cn_sina: dict[str, list[dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        fdir = ROOT_DIR / "data" / "factors" / "fundamentals"

        def _concat_csvs(paths: list[Path]) -> pd.DataFrame:
            dfs = [pd.read_csv(p) for p in paths if p.exists()]
            return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

        sec_df = _concat_csvs(
            [
                fdir / "us_sec_pit_quarterly.csv",
                fdir / "us_wide_sec_pit_quarterly.csv",
                fdir / "us_extra_sec_pit_quarterly.csv",
                fdir / "watchlist_us_sec_pit_quarterly.csv",
            ]
        )
        if not sec_df.empty:
            sec_df["effective_date"] = sec_df["effective_date"].astype(str).str[:10]
            if "period_end" in sec_df.columns:
                sec_df["period_end"] = sec_df["period_end"].astype(str).str[:10]
            sec_df = (
                sec_df.sort_values(["symbol", "effective_date", "period_end"], kind="mergesort")
                .drop_duplicates(["symbol", "effective_date", "period_end"], keep="last")
            )
            for sym, grp in sec_df.groupby("symbol"):
                self.us_sec[str(sym)] = grp.to_dict("records")

        eps_df = _concat_csvs(
            [
                fdir / "us_yf_earnings_surprises.csv",
                fdir / "us_wide_yf_earnings_surprises.csv",
                fdir / "us_extra_yf_earnings_surprises.csv",
                fdir / "watchlist_us_yf_earnings_surprises.csv",
            ]
        )
        if not eps_df.empty:
            eps_df["effective_date"] = eps_df["effective_date"].astype(str).str[:10]
            if "earnings_date" in eps_df.columns:
                eps_df["earnings_date"] = eps_df["earnings_date"].astype(str).str[:10]
                dedup_cols = ["symbol", "earnings_date", "effective_date"]
            else:
                dedup_cols = ["symbol", "effective_date"]
            # Preserve every historical revision version (distinct effective_date) so as-of queries
            # strictly truncate by effective_date <= as_of_date BEFORE picking the latest visible revision.
            eps_df = (
                eps_df.sort_values(["symbol", "effective_date"], kind="mergesort")
                .drop_duplicates(dedup_cols, keep="last")
            )
            for sym, grp in eps_df.groupby("symbol"):
                self.us_eps[str(sym)] = grp.to_dict("records")

        cn_df = _concat_csvs(
            [
                fdir / "cn_sina_pit_quarterly_wide160.csv",
                fdir / "cn_sina_pit_quarterly_tech_exp.csv",
                fdir / "cn_sina_pit_quarterly_wide800.csv",
                fdir / "cn_sina_pit_quarterly_extra.csv",
                fdir / "watchlist_cn_sina_pit_quarterly.csv",
            ]
        )
        if not cn_df.empty:
            has_actual_col = any(c in cn_df.columns for c in ("actual_filing_date", "announcement_date"))
            if "actual_filing_date" in cn_df.columns:
                act_s = cn_df["actual_filing_date"].astype(str).str[:10]
                valid_act = act_s.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
                cn_df["effective_date"] = np.where(valid_act, act_s, cn_df["effective_date"].astype(str).str[:10])
                cn_df["filing_date_source"] = np.where(valid_act, "ACTUAL_FILING", "STATUTORY_PROXY")
                cn_df["filing_date_verified"] = valid_act.astype(bool)
            elif "announcement_date" in cn_df.columns:
                act_s = cn_df["announcement_date"].astype(str).str[:10]
                valid_act = act_s.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
                cn_df["effective_date"] = np.where(valid_act, act_s, cn_df["effective_date"].astype(str).str[:10])
                cn_df["filing_date_source"] = np.where(valid_act, "ACTUAL_FILING", "STATUTORY_PROXY")
                cn_df["filing_date_verified"] = valid_act.astype(bool)
            else:
                cn_df["effective_date"] = cn_df["effective_date"].astype(str).str[:10]
                if "filing_date_source" not in cn_df.columns:
                    cn_df["filing_date_source"] = "STATUTORY_PROXY"
                if "filing_date_verified" not in cn_df.columns:
                    cn_df["filing_date_verified"] = False
            if "report_date" in cn_df.columns:
                cn_df["report_date"] = cn_df["report_date"].astype(str).str[:10]
            cn_df = (
                cn_df.sort_values(["symbol", "effective_date", "report_date"], kind="mergesort")
                .drop_duplicates(["symbol", "effective_date", "report_date"], keep="last")
            )
            for sym, grp in cn_df.groupby("symbol"):
                recs = grp.to_dict("records")
                # Precompute strictly causal TTM ROE (winsorized [-40, 45]), YoY ROE delta, and Rev/NI acceleration
                # using ONLY reports <= current row index (zero lookahead!)
                roe_by_ym: dict[tuple[int, int], float] = {}
                prev_rev_yoy: float | None = None
                prev_ni_yoy: float | None = None
                for rec in recs:
                    rdate = str(rec.get("report_date") or "")[:10]
                    roe_v = _safe_float(rec.get("roe_pct"))
                    rev_v = _safe_float(rec.get("rev_yoy_pct"))
                    ni_v = _safe_float(rec.get("ni_yoy_pct"))
                    ttm_roe: float | None = None
                    yoy_roe_d: float | None = None
                    if roe_v is not None and len(rdate) >= 7 and rdate[:4].isdigit() and rdate[5:7].isdigit():
                        yr = int(rdate[:4])
                        mo = int(rdate[5:7])
                        prev_same = roe_by_ym.get((yr - 1, mo))
                        prev_fy = roe_by_ym.get((yr - 1, 12))
                        if prev_same is not None:
                            yoy_roe_d = round(float(np.clip(roe_v - prev_same, -40.0, 40.0)), 2)
                        if mo == 12:
                            ttm_roe = roe_v
                        elif prev_fy is not None and prev_same is not None:
                            ttm_roe = roe_v + prev_fy - prev_same
                        elif mo in (3, 6, 9):
                            ttm_roe = roe_v * (12.0 / float(mo))
                        else:
                            ttm_roe = roe_v
                        ttm_roe = round(float(np.clip(ttm_roe, -40.0, 45.0)), 2)
                        roe_by_ym[(yr, mo)] = roe_v
                    elif roe_v is not None:
                        ttm_roe = round(float(np.clip(roe_v, -40.0, 45.0)), 2)

                    rev_acc = (
                        round(float(np.clip(rev_v - prev_rev_yoy, -100.0, 100.0)), 2)
                        if (rev_v is not None and prev_rev_yoy is not None)
                        else None
                    )
                    ni_acc = (
                        round(float(np.clip(ni_v - prev_ni_yoy, -200.0, 200.0)), 2)
                        if (ni_v is not None and prev_ni_yoy is not None)
                        else None
                    )
                    rec["ttm_roe_pct"] = ttm_roe
                    rec["yoy_roe_delta"] = yoy_roe_d
                    rec["rev_accel"] = rev_acc
                    rec["ni_accel"] = ni_acc
                    if rev_v is not None:
                        prev_rev_yoy = rev_v
                    if ni_v is not None:
                        prev_ni_yoy = ni_v
                self.cn_sina[str(sym)] = recs

    def get_snapshot(self, market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any]:
        """Return latest strictly causal PIT fundamental snapshot with effective_date <= as_of_date."""
        cutoff = str(as_of_date).strip()[:10] if as_of_date else None
        if market == "US":
            raw_sec = self.us_sec.get(symbol, [])
            if isinstance(raw_sec, dict):
                sec_rows = [raw_sec] if raw_sec else []
            else:
                sec_rows = list(raw_sec)
            eps_rows = list(self.us_eps.get(symbol, []))
            if cutoff:
                sec_rows = [
                    r for r in sec_rows
                    if str(r.get("effective_date") or "").strip()[:10]
                    and str(r.get("effective_date")).strip()[:10] <= cutoff
                ]
                eps_rows = [
                    r for r in eps_rows
                    if str(r.get("effective_date") or "").strip()[:10]
                    and str(r.get("effective_date")).strip()[:10] <= cutoff
                ]
            # Collapse multiple revisions for the same earnings_date ONLY AFTER as-of truncation,
            # preserving each distinct earnings event ordered by earnings_date/effective_date.
            if eps_rows:
                eps_rows.sort(
                    key=lambda r: (
                        str(r.get("effective_date") or "").strip()[:10],
                        str(r.get("earnings_date") or "").strip()[:10],
                    )
                )
                by_ev: dict[str, dict[str, Any]] = {}
                for er in eps_rows:
                    ev_k = str(er.get("earnings_date") or er.get("effective_date") or "").strip()[:10]
                    by_ev[ev_k] = er
                eps_rows = sorted(
                    by_ev.values(),
                    key=lambda r: (
                        str(r.get("earnings_date") or r.get("effective_date") or "").strip()[:10],
                        str(r.get("effective_date") or "").strip()[:10],
                    ),
                )
            sec = sec_rows[-1] if sec_rows else {}
            latest_eps = eps_rows[-1] if eps_rows else {}
            prev_eps = eps_rows[-2] if len(eps_rows) >= 2 else {}
            consec_beat = bool(
                latest_eps
                and prev_eps
                and pd.notna(latest_eps.get("surprise_pct"))
                and pd.notna(prev_eps.get("surprise_pct"))
                and float(latest_eps["surprise_pct"]) > 0
                and float(prev_eps["surprise_pct"]) > 0
            )
            if not sec and not latest_eps:
                return {
                    "available": False,
                    "as_of_date": cutoff,
                    "roe": None,
                    "gross_prof": None,
                    "fcf_to_assets": None,
                    "rev_yoy": None,
                    "accruals": None,
                    "sec_effective_date": None,
                    "sec_filed_date": None,
                    "sec_period_end": None,
                    "last_earnings_date": None,
                    "last_surprise_pct": None,
                    "consec_eps_beat": False,
                }
            return {
                "available": True,
                "as_of_date": cutoff,
                "roe": _safe_float(sec.get("roe")),
                "gross_prof": _safe_float(sec.get("gross_prof")),
                "op_prof": _safe_float(sec.get("op_prof")),
                "fcf_to_assets": _safe_float(sec.get("fcf_to_assets")),
                "rev_yoy": _safe_float(sec.get("rev_q_yoy_pct")),
                "accruals": _safe_float(sec.get("accruals")),
                "eps_yoy_diff": _safe_float(sec.get("eps_q_yoy_diff")),
                "sec_effective_date": str(sec.get("effective_date"))[:10] if sec.get("effective_date") else None,
                "sec_filed_date": str(sec.get("filed_date"))[:10] if sec.get("filed_date") else None,
                "sec_period_end": str(sec.get("period_end"))[:10] if sec.get("period_end") else None,
                "last_earnings_date": str(latest_eps.get("effective_date"))[:10] if latest_eps.get("effective_date") else None,
                "last_surprise_pct": _safe_float(latest_eps.get("surprise_pct")),
                "reported_eps": _safe_float(latest_eps.get("reported_eps")),
                "eps_estimate": _safe_float(latest_eps.get("eps_estimate")),
                "consec_eps_beat": consec_beat,
            }

        rows = list(self.cn_sina.get(symbol, []))
        if cutoff:
            rows = [
                r for r in rows
                if str(r.get("effective_date") or "").strip()[:10]
                and str(r.get("effective_date")).strip()[:10] <= cutoff
            ]
        if not rows:
            return {"available": False, "as_of_date": cutoff}
        last = rows[-1]
        roe_now = _safe_float(last.get("roe_pct"))
        ttm_roe = _safe_float(last.get("ttm_roe_pct"))
        yoy_roe_d = _safe_float(last.get("yoy_roe_delta"))
        rev_acc = _safe_float(last.get("rev_accel"))
        ni_acc = _safe_float(last.get("ni_accel"))
        return {
            "available": True,
            "as_of_date": cutoff,
            "roe_pct": roe_now,
            "ttm_roe_pct": ttm_roe if ttm_roe is not None else roe_now,
            "yoy_roe_delta": yoy_roe_d,
            "roe_delta": yoy_roe_d,
            "rev_accel": rev_acc,
            "ni_accel": ni_acc,
            "gross_margin_pct": _safe_float(last.get("gross_margin_pct")),
            "net_margin_pct": _safe_float(last.get("net_margin_pct")),
            "cfo_to_ni_pct": _safe_float(last.get("cfo_to_ni_pct")),
            "cfo_to_assets_pct": _safe_float(last.get("cfo_to_assets_pct")),
            "roa_pct": _safe_float(last.get("roa_pct")),
            "rev_yoy_pct": _safe_float(last.get("rev_yoy_pct")),
            "ni_yoy_pct": _safe_float(last.get("ni_yoy_pct")),
            "debt_to_assets_pct": _safe_float(last.get("debt_to_assets_pct")),
            "last_report_date": str(last.get("effective_date"))[:10] if last.get("effective_date") else None,
            "report_period_end": str(last.get("report_date"))[:10] if last.get("report_date") else None,
            "filing_date_source": str(last.get("filing_date_source") or "STATUTORY_PROXY"),
            "filing_date_verified": bool(last.get("filing_date_verified", False)),
        }


def _safe_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None
