"""US Realtime Engine 2.0: In-Memory Universe Cache, L1 2-Minute Live Pulse & L2 10-Minute Fast Radar.

Mirrors `cn_realtime_engine.py` for the ~660 US equity/ETF universe:
- Keeps all ~660 US daily OHLCV frames warm in RAM (~12MB) with precomputed rolling sums
  so full-universe BBI / MA50 breadth & regime score recompute in < 5ms from Sina US batch spots.
- L1 Live Pulse (~1.5-2.5s, auto every 2 min during US regular/pre-market hours):
  refreshes live ~660 spots via Sina US batch quotes + co-located Trading Desk live.json
  (CME futures, VIX, 10Y, Asia/EU chips) + real-time breadth/climate score + US session rotation.
- L2 Fast Intraday Opportunity Radar (~8-15s, auto every 10 min, 0 DeepSeek calls):
  two-stage funnel (fast pre-screen across ~660 symbols -> full 6-playbook + 5-pillar
  conviction + valuation/extended-session checks on top ~90 finalists in parallel).
"""

from __future__ import annotations

import copy
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

APP_ROOT = Path(__file__).resolve().parents[1]
TZ_CN = timezone(timedelta(hours=8))
TZ_ET = ZoneInfo("America/New_York")


def _ensure_paths() -> None:
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))
    env_p = os.environ.get("QUANT_DESK_ROOT", "").strip()
    if env_p:
        qroot = Path(env_p).resolve()
    else:
        bundled = APP_ROOT / "quant-research-desk"
        qroot = bundled if (bundled / "advisor").is_dir() else (APP_ROOT.parent / "quant-research-desk")
    if str(qroot) not in sys.path:
        sys.path.insert(0, str(qroot))


_ensure_paths()

from advisor.advanced_signals import assess_market_regime  # noqa: E402
from backend.strategy_pods import build_sector_rrg_map_from_frames  # noqa: E402
from advisor.data_loader import (  # noqa: E402
    LIVE_CACHE_DIR,
    US_CLUSTER_FALLBACK_ETF,
    US_CLUSTER_TO_ETF,
    _has_missing_weekdays,
    _merge_incremental,
    _read_live_cache,
    _read_local_ohlcv,
    get_us_universe_meta,
    load_macro_snapshot,
)
from backend.extended_session import (  # noqa: E402
    _to_sina_symbol,
    classify_us_session,
    fetch_us_futures_overnight,
    get_last_us_trading_day,
    is_cme_futures_open,
    is_us_trading_day,
)
from backend.session_rotation import fetch_us_session_rotation  # noqa: E402
from backend.trading_desk_bridge import load_trading_desk_live_quotes  # noqa: E402

REGIME_SHORT_CN: dict[str, str] = {
    "RISK_ON": "顺风进攻",
    "OFFENSE": "顺风进攻",
    "SELECTIVE": "震荡精选",
    "DEFENSIVE": "逆风防守",
}

US_PULSE_INTERVAL_SEC = 120.0
US_PULSE_TTL_SEC = 90.0
US_RADAR_INTERVAL_SEC = 600.0
US_CACHE_TAIL_BARS = 265

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

_MONTH_MAP: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_SINA_ET_DATE_RE = re.compile(r"^([A-Za-z]{3})\s+(\d{1,2})\b")

# US regular session (09:30 - 16:00 ET = 390 min) empirical U-shaped cumulative volume share knots
_US_VOL_U_KNOTS: list[tuple[float, float]] = [
    (0.0, 0.00),
    (15.0, 0.095),
    (30.0, 0.165),
    (60.0, 0.270),
    (120.0, 0.420),
    (180.0, 0.535),
    (240.0, 0.640),
    (300.0, 0.755),
    (360.0, 0.895),
    (390.0, 1.000),
]


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s or s in {"--", "N/A", "nan", "NaN"}:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _us_elapsed_regular_minutes(now_et: datetime) -> float:
    """Return elapsed regular-session minutes scaled to 390m U-curve (supports 13:00 ET early-close half-days)."""
    if not is_us_trading_day(now_et.date()):
        return 0.0
    cur_m = now_et.hour * 60 + now_et.minute + now_et.second / 60.0
    open_m = 9 * 60 + 30
    close_m = 16 * 60
    try:
        from backend.extended_session import EARLY_CLOSE_DATES

        if now_et.date() in EARLY_CLOSE_DATES:
            close_m = 13 * 60
    except Exception:
        pass
    session_len = max(60.0, float(close_m - open_m))
    if cur_m < open_m:
        return 0.0
    if cur_m >= close_m:
        return 390.0
    return (cur_m - open_m) * (390.0 / session_len)


def _us_expected_volume_share(elapsed_min: float) -> float:
    """Interpolate expected cumulative regular-session volume fraction along US U-curve."""
    if elapsed_min <= 0.0:
        return 0.0
    if elapsed_min >= 390.0:
        return 1.0
    for i in range(1, len(_US_VOL_U_KNOTS)):
        x0, y0 = _US_VOL_U_KNOTS[i - 1]
        x1, y1 = _US_VOL_U_KNOTS[i]
        if elapsed_min <= x1:
            t = (elapsed_min - x0) / max(1e-6, x1 - x0)
            return y0 + t * (y1 - y0)
    return 1.0


def _parse_sina_reg_date(reg_ts_raw: str, raw_year: str, fallback_date: date) -> str:
    """Parse Sina US regular timestamp like 'Dec 04 04:00PM EST' into 'YYYY-MM-DD'."""
    m = _SINA_ET_DATE_RE.match(str(reg_ts_raw or "").strip())
    if not m:
        return fallback_date.isoformat()
    mon = _MONTH_MAP.get(m.group(1).upper())
    day = int(m.group(2))
    if not mon:
        return fallback_date.isoformat()
    try:
        yr = int(raw_year) if raw_year and raw_year.isdigit() else fallback_date.year
    except ValueError:
        yr = fallback_date.year
    # Guard year rollover (e.g. Dec 31 timestamp read on Jan 2)
    if mon == 12 and fallback_date.month == 1 and yr == fallback_date.year:
        yr -= 1
    try:
        return date(yr, mon, day).isoformat()
    except ValueError:
        return fallback_date.isoformat()


def _fetch_sina_us_spot_chunk(
    symbols: list[str],
    *,
    now_utc: datetime,
    is_regular_now: bool,
    timeout: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """Fetch a chunk of up to ~90 US regular + extended quotes from Sina in one HTTP call."""
    code_to_orig: dict[str, str] = {}
    sina_codes: list[str] = []
    for sym in symbols:
        up = str(sym or "").strip().upper()
        if not up or up.startswith("^") or "=" in up:
            continue
        sc = _to_sina_symbol(up)
        if sc and sc not in code_to_orig:
            code_to_orig[sc] = up
            sina_codes.append(sc)
    if not sina_codes:
        return {}

    try:
        r = requests.get(
            f"https://hq.sinajs.cn/list={','.join(sina_codes)}",
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200 or '"' not in r.text:
            return {}
        r.encoding = "gbk"
        raw_text = r.text
    except Exception:
        return {}

    now_et = now_utc.astimezone(TZ_ET)
    today_et_str = now_et.date().isoformat()
    last_td = get_last_us_trading_day(now_et.date())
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
        if len(parts) < 27:
            continue

        px = _safe_float(parts[1])
        if px is None or px <= 0:
            continue
        chg_pct = _safe_float(parts[2])
        open_px = _safe_float(parts[5]) or px
        high_px = _safe_float(parts[6]) or px
        low_px = _safe_float(parts[7]) or px
        w52_hi = _safe_float(parts[8])
        w52_lo = _safe_float(parts[9])
        vol = _safe_float(parts[10]) or 0.0
        avg_vol10 = _safe_float(parts[11])
        mkt_cap = _safe_float(parts[12])
        pe_ttm = _safe_float(parts[14])
        ext_px = _safe_float(parts[21])
        ext_pct = _safe_float(parts[22])
        ext_ts = parts[24].strip() if len(parts) > 24 else ""
        reg_ts = parts[25].strip() if len(parts) > 25 else ""
        prev_close = _safe_float(parts[26]) or 0.0
        ext_vol = _safe_float(parts[27]) if len(parts) > 27 else None
        raw_year = parts[29].strip() if len(parts) > 29 else ""
        amt = _safe_float(parts[30]) if len(parts) > 30 else None

        # Regular session date: if currently inside regular hours and quote timestamp is today's CN time
        if is_regular_now:
            reg_date_str = today_et_str
        else:
            reg_date_str = _parse_sina_reg_date(reg_ts, raw_year, last_td)

        if chg_pct is None and prev_close > 0:
            chg_pct = (px / prev_close - 1.0) * 100.0
        if amt is None or amt <= 0:
            amt = px * vol

        out[orig_sym] = {
            "symbol": orig_sym,
            "name": parts[0].strip() or orig_sym,
            "date_str": reg_date_str,
            "price": round(px, 4),
            "close": round(px, 4),
            "open": round(open_px, 4),
            "high": round(max(high_px, px, open_px), 4),
            "low": round(min(low_px, px, open_px), 4),
            "prev_close": round(prev_close, 4) if prev_close > 0 else None,
            "chg_pct": round(chg_pct, 2) if chg_pct is not None else None,
            "volume": float(vol),
            "amount": float(amt),
            "avg_vol10": avg_vol10,
            "mkt_cap": mkt_cap,
            "pe_ttm": pe_ttm,
            "week52_high": w52_hi,
            "week52_low": w52_lo,
            "ext_price": round(ext_px, 4) if (ext_px and ext_px > 0 and (ext_vol is None or ext_vol > 0)) else None,
            "ext_chg_pct": round(ext_pct, 2) if ext_pct is not None else None,
            "ext_ts": ext_ts,
            "source": "SINA_US_BATCH",
        }
    return out


_TENCENT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://gu.qq.com/",
}


def _to_tencent_us_code(symbol: str) -> str:
    up = str(symbol or "").strip().upper()
    if not up or up.startswith("^") or "=" in up:
        return ""
    return f"us{up.replace('-', '.')}"


def _parse_tencent_us_payload(
    raw_text: str,
    code_to_orig: dict[str, str],
    *,
    now_utc: datetime,
    is_regular_now: bool,
) -> dict[str, dict[str, Any]]:
    """Parse qt.gtimg.cn US batch response lines into normalized spot records."""
    now_et = now_utc.astimezone(TZ_ET)
    today_et_str = now_et.date().isoformat()
    last_td_str = get_last_us_trading_day(now_et.date()).isoformat()
    out: dict[str, dict[str, Any]] = {}

    for line in raw_text.splitlines():
        if '="' not in line or "v_" not in line:
            continue
        lhs, rhs = line.split('="', 1)
        code = lhs.split("v_", 1)[-1].strip()
        orig_sym = code_to_orig.get(code) or code_to_orig.get(code.upper())
        if not orig_sym:
            continue
        body = rhs.rsplit('"', 1)[0].strip()
        if not body:
            continue
        parts = body.split("~")
        if len(parts) < 38:
            continue

        px = _safe_float(parts[3])
        if px is None or px <= 0:
            continue
        prev_close = _safe_float(parts[4]) or 0.0
        open_px = _safe_float(parts[5]) or px
        vol = _safe_float(parts[6]) or 0.0
        ts_raw = parts[30].strip() if len(parts) > 30 else ""
        chg_pct = _safe_float(parts[32])
        high_px = _safe_float(parts[33]) or px
        low_px = _safe_float(parts[34]) or px
        amt = _safe_float(parts[37])
        pe_ttm = _safe_float(parts[39]) if len(parts) > 39 else None
        mkt_cap_yi = _safe_float(parts[45]) if len(parts) > 45 else None
        w52_hi = _safe_float(parts[48]) if len(parts) > 48 else None
        w52_lo = _safe_float(parts[49]) if len(parts) > 49 else None

        if is_regular_now:
            reg_date_str = today_et_str
        elif len(ts_raw) >= 10 and ts_raw[4:5] == "-" and ts_raw[7:8] == "-":
            reg_date_str = ts_raw[:10]
        else:
            reg_date_str = last_td_str

        if chg_pct is None and prev_close > 0:
            chg_pct = (px / prev_close - 1.0) * 100.0
        if amt is None or amt <= 0:
            amt = px * vol

        out[orig_sym] = {
            "symbol": orig_sym,
            "name": parts[1].strip() or orig_sym,
            "date_str": reg_date_str,
            "price": round(px, 4),
            "close": round(px, 4),
            "open": round(open_px, 4),
            "high": round(max(high_px, px, open_px), 4),
            "low": round(min(low_px, px, open_px), 4),
            "prev_close": round(prev_close, 4) if prev_close > 0 else None,
            "chg_pct": round(chg_pct, 2) if chg_pct is not None else None,
            "volume": float(vol),
            "amount": float(amt),
            "avg_vol10": None,
            "mkt_cap": (mkt_cap_yi * 1e8) if (mkt_cap_yi and mkt_cap_yi > 0) else None,
            "pe_ttm": pe_ttm,
            "week52_high": w52_hi,
            "week52_low": w52_lo,
            "ext_price": None,
            "ext_chg_pct": None,
            "ext_ts": "",
            "source": "TENCENT_US_BATCH",
        }
    return out


def _fetch_tencent_us_spot_chunk(
    symbols: list[str],
    *,
    now_utc: datetime,
    is_regular_now: bool,
    timeout: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """Fetch up to ~80 US live quotes from Tencent qt.gtimg.cn (~0.5s globally, reliable from overseas VPS)."""
    code_to_orig: dict[str, str] = {}
    q_codes: list[str] = []
    for sym in symbols:
        up = str(sym or "").strip().upper()
        tc = _to_tencent_us_code(up)
        if tc and tc not in code_to_orig:
            code_to_orig[tc] = up
            code_to_orig[tc.upper()] = up
            q_codes.append(tc)
    if not q_codes:
        return {}
    try:
        r = requests.get(
            f"https://qt.gtimg.cn/q={','.join(q_codes)}",
            headers=_TENCENT_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200 or '="' not in r.text:
            return {}
        r.encoding = "gbk"
        raw_text = r.text
    except Exception:
        return {}
    return _parse_tencent_us_payload(raw_text, code_to_orig, now_utc=now_utc, is_regular_now=is_regular_now)


def fetch_us_spot_batch(
    symbols: list[str],
    *,
    chunk_size: int = 80,
    max_workers: int = 6,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch live US quotes for ~660 symbols in ~1.0-2.0s via Tencent US batch (with Sina fallback)."""
    if not symbols:
        return {}
    cur_utc = now_utc or datetime.now(timezone.utc)
    sess = classify_us_session(cur_utc.astimezone(TZ_ET))
    is_reg = sess.get("session") == "REGULAR"

    dedup: list[str] = []
    seen: set[str] = set()
    for s in symbols:
        up = str(s or "").strip().upper()
        if up and up not in seen and not up.startswith("^") and "=" not in up:
            seen.add(up)
            dedup.append(up)
    if not dedup:
        return {}

    chunks = [dedup[i : i + chunk_size] for i in range(0, len(dedup), chunk_size)]
    out: dict[str, dict[str, Any]] = {}
    if len(chunks) == 1:
        out = _fetch_tencent_us_spot_chunk(chunks[0], now_utc=cur_utc, is_regular_now=is_reg)
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(chunks)), thread_name_prefix="us_tc_spot") as pool:
            futs = [pool.submit(_fetch_tencent_us_spot_chunk, ch, now_utc=cur_utc, is_regular_now=is_reg) for ch in chunks]
            for fut in as_completed(futs):
                try:
                    res = fut.result(timeout=7.0)
                    if res:
                        out.update(res)
                except Exception:
                    continue

    # Fallback to Sina US batch only if Tencent returned < 50% coverage (avoids overseas Sina timeout penalty)
    if len(out) < max(1, int(len(dedup) * 0.50)):
        missing = [s for s in dedup if s not in out]
        s_chunks = [missing[i : i + 85] for i in range(0, len(missing), 85)]
        if len(s_chunks) == 1:
            out.update(_fetch_sina_us_spot_chunk(s_chunks[0], now_utc=cur_utc, is_regular_now=is_reg, timeout=4.0))
        elif s_chunks:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(s_chunks)), thread_name_prefix="us_sina_spot") as pool:
                futs = [pool.submit(_fetch_sina_us_spot_chunk, ch, now_utc=cur_utc, is_regular_now=is_reg, timeout=4.0) for ch in s_chunks]
                for fut in as_completed(futs):
                    try:
                        res = fut.result(timeout=5.5)
                        if res:
                            out.update(res)
                    except Exception:
                        continue
    return out


def _overlay_us_spot_bar(
    df: pd.DataFrame,
    spot: dict[str, Any],
    symbol: str,
    *,
    now_et: datetime | None = None,
) -> pd.DataFrame:
    """Overlay a live US regular-session bar onto a daily OHLCV frame with adjusted-price ratio & volume projection."""
    if df is None or df.empty or not spot:
        return df
    raw_px = float(spot.get("close") or spot.get("price") or 0.0)
    sp_date = str(spot.get("date_str") or "")[:10]
    if raw_px <= 0 or not sp_date:
        return df

    out = df.copy()
    last_d = str(out["date_str"].iloc[-1])[:10] if "date_str" in out.columns else ""
    if last_d and sp_date < last_d:
        return out

    # Preserve adjusted close continuity if CSV uses split/dividend adjusted closes
    last_close = float(out["close"].iloc[-1])
    last_raw = float(out["raw_close"].iloc[-1]) if "raw_close" in out.columns else last_close
    adj_ratio = (last_close / last_raw) if (last_raw > 0 and math.isfinite(last_raw)) else 1.0

    open_raw = float(spot.get("open") or raw_px)
    high_raw = max(float(spot.get("high") or raw_px), raw_px, open_raw)
    low_raw = min(float(spot.get("low") or raw_px), raw_px, open_raw)
    vol = float(spot.get("volume") or 0.0)

    # Project intraday partial volume (and amount) during US regular trading hours so vol_ratio20 isn't artificially depressed
    cur_et = now_et or datetime.now(TZ_ET)
    vol_scale = 1.0
    if sp_date == cur_et.date().isoformat() and vol > 0:
        elapsed = _us_elapsed_regular_minutes(cur_et)
        if 5.0 <= elapsed < 385.0:
            share = max(0.10, _us_expected_volume_share(elapsed))
            vol_scale = 1.0 / share
            vol = vol * vol_scale

    adj_close = raw_px * adj_ratio
    adj_open = open_raw * adj_ratio
    adj_high = high_raw * adj_ratio
    adj_low = low_raw * adj_ratio
    raw_amt = float(spot.get("amount") or 0.0)
    amt = (raw_amt * vol_scale) if raw_amt > 0 else (raw_px * vol)

    if last_d == sp_date:
        idx = out.index[-1]
        out.at[idx, "open"] = adj_open
        out.at[idx, "high"] = max(float(out.at[idx, "high"]), adj_high)
        out.at[idx, "low"] = min(float(out.at[idx, "low"]), adj_low)
        out.at[idx, "close"] = adj_close
        if "raw_close" in out.columns:
            out.at[idx, "raw_close"] = raw_px
        if vol > 0:
            out.at[idx, "volume"] = max(float(out.at[idx, "volume"]), vol)
        if "amount" in out.columns and amt > 0:
            out.at[idx, "amount"] = max(float(out.at[idx, "amount"]), amt)
    else:
        if last_d and _has_missing_weekdays(last_d, sp_date):
            return out
        new_row: dict[str, Any] = {
            "date_str": sp_date,
            "open": adj_open,
            "high": adj_high,
            "low": adj_low,
            "close": adj_close,
            "volume": vol,
        }
        if "raw_close" in out.columns:
            new_row["raw_close"] = raw_px
        if "amount" in out.columns:
            new_row["amount"] = amt
        if "timestamp" in out.columns:
            try:
                ts_dt = datetime.strptime(sp_date, "%Y-%m-%d").replace(hour=16, tzinfo=TZ_ET).astimezone(timezone.utc)
                new_row["timestamp"] = pd.Timestamp(ts_dt)
            except Exception:
                new_row["timestamp"] = out["timestamp"].iloc[-1]
        for col in out.columns:
            if col not in new_row:
                new_row[col] = np.nan
        out = pd.concat([out, pd.DataFrame([new_row])], ignore_index=True)
    return out


class USUniverseWarmCache:
    """Thread-safe in-memory store for ~660 US daily frames + instant BBI/MA50 breadth stats."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._warm_inflight = False
        self.frames: dict[str, pd.DataFrame] = {}
        self.meta_map: dict[str, dict[str, Any]] = {}
        self.base_stats: dict[str, dict[str, float | str]] = {}
        self.rrg_by_etf: dict[str, dict[str, Any]] = {}
        self.rrg_ts: float = 0.0
        self.loaded_trade_day: str = ""
        self.warmed_at: float = 0.0
        self.last_spot_map: dict[str, dict[str, Any]] = {}
        self.last_spot_ts: float = 0.0

    def is_warm(self, today_str: str | None = None) -> bool:
        with self._lock:
            if (not self.frames and not self.base_stats) or not self.meta_map:
                return False
            if today_str and self.loaded_trade_day != today_str:
                return False
            return (time.monotonic() - self.warmed_at) < 14400.0

    @staticmethod
    def _load_symbol_frame_from_disk(sym: str, info: dict[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame()
        p = info.get("csv_path")
        if p and Path(p).exists():
            try:
                df = _read_local_ohlcv(Path(p), "US", sym)
            except Exception:
                df = pd.DataFrame()
        hot = _read_live_cache("US", sym)
        if not hot.empty:
            df = _merge_incremental(df, hot, market="US") if not df.empty else hot
        if not df.empty and len(df) > US_CACHE_TAIL_BARS:
            df = df.tail(US_CACHE_TAIL_BARS).reset_index(drop=True)
        return df

    @staticmethod
    def _has_disk_backing(sym: str, info: dict[str, Any]) -> bool:
        p = info.get("csv_path")
        if p and Path(p).exists():
            return True
        return (LIVE_CACHE_DIR / "US" / f"{sym}.csv").is_file()

    @staticmethod
    def _is_pinned_frame_symbol(sym: str, info: dict[str, Any]) -> bool:
        if str(info.get("asset_class") or "").lower() == "etf":
            return True
        if sym in {"SPY", "QQQ", "IWM", "DIA", "TLT", "GLD"}:
            return True
        return sym in set(US_CLUSTER_TO_ETF.values()) or sym in set(US_CLUSTER_FALLBACK_ETF.values())

    def hydrate_missing_disk_frames(self) -> int:
        """Reload disk-backed US equity frames evicted during idle compaction prior to full rebalance."""
        with self._lock:
            missing_pairs = [
                (sym, dict(info))
                for sym, info in self.meta_map.items()
                if sym not in self.frames and isinstance(info, dict) and self._has_disk_backing(sym, info)
            ]
            today_td = self.loaded_trade_day
        if not missing_pairs:
            with self._lock:
                return len(self.frames)

        loaded_map: dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="us_rehyd") as pool:
            for sym, df in pool.map(lambda pair: (pair[0], self._load_symbol_frame_from_disk(pair[0], pair[1])), missing_pairs):
                if not df.empty:
                    loaded_map[sym] = df
        with self._lock:
            for sym, df in loaded_map.items():
                if sym in self.meta_map and sym not in self.frames:
                    self.frames[sym] = df
                    if sym not in self.base_stats:
                        st = self._compute_symbol_base_stats(df, spot_date=today_td or None)
                        if st is not None:
                            self.base_stats[sym] = st
            return len(self.frames)

    @staticmethod
    def _compute_symbol_base_stats(df: pd.DataFrame, spot_date: str | None = None) -> dict[str, float | str] | None:
        """Precompute trailing sums excluding today's unclosed bar for <5ms live BBI/MA50."""
        if df is None or len(df) < 55 or "close" not in df.columns:
            return None
        d_col = df["date_str"].astype(str).str[:10] if "date_str" in df.columns else None
        last_d = str(d_col.iloc[-1]) if d_col is not None and len(d_col) else ""
        base_df = df.iloc[:-1] if (spot_date and last_d == spot_date and len(df) >= 56) else df
        closes = pd.to_numeric(base_df["close"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(closes) < 50:
            return None
        vols = (
            pd.to_numeric(base_df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "volume" in base_df.columns
            else np.zeros(len(closes), dtype=float)
        )
        highs = (
            pd.to_numeric(base_df["high"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "high" in base_df.columns
            else closes
        )
        prev_close = float(closes[-1])
        if not (math.isfinite(prev_close) and prev_close > 0):
            return None
        raw_c_last = float(base_df["raw_close"].iloc[-1]) if "raw_close" in base_df.columns else prev_close
        adj_ratio = (prev_close / raw_c_last) if (raw_c_last > 0 and math.isfinite(raw_c_last)) else 1.0
        vol20 = float(np.mean(vols[-20:])) if len(vols) >= 20 else float(np.mean(vols))
        high20 = float(np.max(highs[-20:])) if len(highs) >= 20 else float(np.max(highs))
        high60 = float(np.max(highs[-60:])) if len(highs) >= 60 else float(np.max(highs))
        c5 = float(closes[-5]) if len(closes) >= 5 else prev_close
        return {
            "last_base_date": str(base_df["date_str"].iloc[-1])[:10] if "date_str" in base_df.columns else "",
            "prev_close": prev_close,
            "adj_ratio": adj_ratio,
            "sum2": float(np.sum(closes[-2:])),
            "sum5": float(np.sum(closes[-5:])),
            "sum11": float(np.sum(closes[-11:])),
            "sum23": float(np.sum(closes[-23:])),
            "sum49": float(np.sum(closes[-49:])),
            "ma20": float(np.mean(closes[-20:])),
            "vol20": vol20,
            "high20": high20,
            "high60": high60,
            "c5": c5,
        }

    def ensure_warm(self, *, force: bool = False) -> dict[str, Any]:
        """Load all US local + hot-cache OHLCV frames into memory once (~8s) without blocking HTTP requests."""
        now_et = datetime.now(TZ_ET)
        today_td = get_last_us_trading_day(now_et.date()).isoformat()
        if not force and self.is_warm(today_td):
            with self._lock:
                return {
                    "loaded": len(self.frames),
                    "total": len(self.meta_map),
                    "trade_day": self.loaded_trade_day,
                    "from_cache": True,
                }

        with self._lock:
            if self._warm_inflight and not force:
                return {
                    "loaded": len(self.frames),
                    "total": len(self.meta_map),
                    "trade_day": self.loaded_trade_day,
                    "from_cache": False,
                    "warming": True,
                }
            self._warm_inflight = True

        try:
            t0 = time.monotonic()
            meta_map = get_us_universe_meta(include_watchlist=True)

            def _load_one(pair: tuple[str, dict[str, Any]]) -> tuple[str, pd.DataFrame]:
                sym, info = pair
                df = pd.DataFrame()
                p = info.get("csv_path")
                if p and Path(p).exists():
                    try:
                        df = _read_local_ohlcv(Path(p), "US", sym)
                    except Exception:
                        df = pd.DataFrame()
                hot = _read_live_cache("US", sym)
                if not hot.empty:
                    df = _merge_incremental(df, hot, market="US") if not df.empty else hot
                if not df.empty and len(df) > US_CACHE_TAIL_BARS:
                    df = df.tail(US_CACHE_TAIL_BARS).reset_index(drop=True)
                return sym, df

            frames: dict[str, pd.DataFrame] = {}
            items = list(meta_map.items())
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="us_warm") as pool:
                for idx_w, (sym, df) in enumerate(pool.map(_load_one, items), 1):
                    if not df.empty:
                        frames[sym] = df
                    if idx_w % 40 == 0:
                        time.sleep(0.005)

            stats: dict[str, dict[str, float | str]] = {}
            for sym, df in frames.items():
                st = self._compute_symbol_base_stats(df, spot_date=today_td)
                if st is not None:
                    stats[sym] = st

            elapsed = round(time.monotonic() - t0, 2)
            with self._lock:
                self.frames = frames
                self.meta_map = meta_map
                self.base_stats = stats
                self.loaded_trade_day = today_td
                self.warmed_at = time.monotonic()
            return {
                "loaded": len(frames),
                "total": len(meta_map),
                "trade_day": today_td,
                "from_cache": False,
                "elapsed_sec": elapsed,
            }
        finally:
            with self._lock:
                self._warm_inflight = False

    def get_spot_map_snapshot(self) -> dict[str, dict[str, Any]]:
        """Thread-safe shallow snapshot of cached spot map."""
        with self._lock:
            return dict(self.last_spot_map)

    def fetch_fresh_spots(
        self,
        *,
        max_age_sec: float = 45.0,
        force: bool = False,
        now_utc: datetime | None = None,
        allow_network: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Fetch live Sina US quotes for all ~660 symbols (~1.5s) with anti-stampede cache."""
        if not allow_network:
            return self.get_spot_map_snapshot()
        self.ensure_warm()
        now_m = time.monotonic()
        with self._lock:
            if not force and self.last_spot_map and (now_m - self.last_spot_ts) < max_age_sec:
                return dict(self.last_spot_map)
            syms = list(self.meta_map.keys())
        spot_map = fetch_us_spot_batch(syms, chunk_size=85, max_workers=6, now_utc=now_utc)
        if spot_map:
            with self._lock:
                self.last_spot_map = dict(spot_map)
                self.last_spot_ts = time.monotonic()
        return spot_map

    def compute_live_breadth(
        self,
        spot_map: dict[str, dict[str, Any]],
        bench_sym: str = "SPY",
        *,
        use_ext_when_closed: bool = False,
    ) -> tuple[float, float, int]:
        """Compute exact real-time BBI and MA50 breadth across all ~660 US symbols in <5ms."""
        with self._lock:
            stats_snap = dict(self.base_stats)
        above_bbi = 0
        above_ma50 = 0
        total = 0
        for sym, st in stats_snap.items():
            if sym == bench_sym:
                continue
            sp = spot_map.get(sym)
            sp_px = 0.0
            if sp:
                if use_ext_when_closed and sp.get("ext_price"):
                    sp_px = float(sp.get("ext_price") or 0.0)
                if sp_px <= 0:
                    sp_px = float(sp.get("close") or sp.get("price") or 0.0)
            if sp_px > 0:
                px = sp_px * float(st["adj_ratio"])
            else:
                px = float(st["prev_close"])
            if not (math.isfinite(px) and px > 0):
                continue
            ma3 = (float(st["sum2"]) + px) / 3.0
            ma6 = (float(st["sum5"]) + px) / 6.0
            ma12 = (float(st["sum11"]) + px) / 12.0
            ma24 = (float(st["sum23"]) + px) / 24.0
            bbi = (ma3 + ma6 + ma12 + ma24) / 4.0
            ma50 = (float(st["sum49"]) + px) / 50.0
            total += 1
            if px >= bbi:
                above_bbi += 1
            if px >= ma50:
                above_ma50 += 1
        if total == 0:
            return 0.5, 0.5, 0
        return above_bbi / total, above_ma50 / total, total

    def get_overlaid_frame(
        self,
        sym: str,
        spot_map: dict[str, dict[str, Any]] | None = None,
        *,
        now_et: datetime | None = None,
    ) -> pd.DataFrame | None:
        """Return US daily frame with live regular-session bar overlaid (on-demand disk fallback when idle-compacted)."""
        with self._lock:
            df = self.frames.get(sym)
            meta_info = dict(self.meta_map.get(sym) or {}) if df is None and sym in self.meta_map else None
            fallback_sp = self.last_spot_map.get(sym) if spot_map is None else None
        if (df is None or df.empty) and meta_info:
            df = self._load_symbol_frame_from_disk(sym, meta_info)
        if df is None or df.empty:
            return None
        sp = spot_map.get(sym) if spot_map is not None else fallback_sp
        if sp:
            try:
                return _overlay_us_spot_bar(df, sp, sym, now_et=now_et)
            except Exception:
                return df
        return df

    def get_rrg_map(self, spot_map: dict[str, dict[str, Any]], *, max_age_sec: float = 300.0) -> dict[str, dict[str, Any]]:
        """Compute or return cached RRG quadrants for all US proxy ETFs (<0.05s)."""
        now_m = time.monotonic()
        with self._lock:
            if self.rrg_by_etf and (now_m - self.rrg_ts) < max_age_sec:
                return dict(self.rrg_by_etf)
        bench_df = self.get_overlaid_frame("SPY", spot_map)
        if bench_df is None or bench_df.empty:
            return {}
        all_proxy_etfs = sorted(set(US_CLUSTER_TO_ETF.values()) | set(US_CLUSTER_FALLBACK_ETF.values()))
        overlaid_etf_frames: dict[str, pd.DataFrame] = {"SPY": bench_df}
        for etf_sym in all_proxy_etfs:
            if etf_sym == "SPY":
                continue
            ef = self.get_overlaid_frame(etf_sym, spot_map)
            if ef is not None and not ef.empty:
                overlaid_etf_frames[etf_sym] = ef
        rrg_map = build_sector_rrg_map_from_frames(overlaid_etf_frames, all_proxy_etfs, "SPY")
        with self._lock:
            self.rrg_by_etf = dict(rrg_map)
            self.rrg_ts = time.monotonic()
        return rrg_map

    def trim_transient_buffers(self, *, drop_spots: bool = False, compact_equity_frames: bool = False) -> int:
        """Trim excess OHLCV tail rows (>265 bars), stale spot maps, and optionally idle disk-backed equity DataFrames."""
        evicted = 0
        with self._lock:
            today_td = self.loaded_trade_day or None
            for sym_k, df_k in list(self.frames.items()):
                if not isinstance(df_k, pd.DataFrame) or df_k.empty:
                    continue
                if len(df_k) > US_CACHE_TAIL_BARS:
                    df_k = df_k.tail(US_CACHE_TAIL_BARS).reset_index(drop=True)
                    self.frames[sym_k] = df_k
                if sym_k not in self.base_stats:
                    st_k = self._compute_symbol_base_stats(df_k, spot_date=today_td)
                    if st_k is not None:
                        self.base_stats[sym_k] = st_k
                if compact_equity_frames:
                    info_k = self.meta_map.get(sym_k) or {}
                    if not self._is_pinned_frame_symbol(sym_k, info_k) and self._has_disk_backing(sym_k, info_k):
                        self.frames.pop(sym_k, None)
                        evicted += 1
            if drop_spots or (self.last_spot_map and (time.monotonic() - self.last_spot_ts) > 120.0):
                self.last_spot_map.clear()
        return evicted


_US_CACHE = USUniverseWarmCache()
_US_PULSE_LOCK = threading.RLock()
_US_LIVE_PULSE_MEM: tuple[float, dict[str, Any]] | None = None


def get_us_universe_cache() -> USUniverseWarmCache:
    return _US_CACHE


def get_cached_us_live_pulse(*, max_age_sec: float = 300.0) -> dict[str, Any] | None:
    with _US_PULSE_LOCK:
        if _US_LIVE_PULSE_MEM and (time.monotonic() - _US_LIVE_PULSE_MEM[0]) <= max_age_sec:
            return copy.deepcopy(_US_LIVE_PULSE_MEM[1])
    return None


def _build_us_macro_tape(
    cur_utc: datetime,
    td_live: dict[str, Any],
    cme_futures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble compact futures, volatility, rates & Asia/EU semiconductor chip telemetry for the US 4-cell cockpit."""
    qmap = td_live.get("quotes") if (td_live.get("fresh") and isinstance(td_live.get("quotes"), dict)) else {}
    cme_open = is_cme_futures_open(cur_utc)
    futures_out: list[dict[str, Any]] = []
    for sym, lbl in (("NQ=F", "纳指期指"), ("ES=F", "标普期指")):
        q = qmap.get(sym)
        if isinstance(q, dict) and q.get("chg") is not None:
            futures_out.append(
                {
                    "symbol": sym,
                    "label": lbl,
                    "price": q.get("px") or q.get("price"),
                    "chg_pct": round(float(q["chg"]), 2),
                    "source": "TRADING_DESK_LIVE",
                }
            )
    if not futures_out and cme_futures:
        for f in cme_futures:
            if f.get("status") == "OK" and f.get("chg_pct") is not None:
                futures_out.append(
                    {
                        "symbol": str(f.get("symbol") or ""),
                        "label": str(f.get("label") or ""),
                        "price": f.get("price"),
                        "chg_pct": round(float(f["chg_pct"]), 2),
                        "source": "CME_DIRECT",
                    }
                )

    overseas_out: list[dict[str, Any]] = []
    for sym, lbl in (("2330.TW", "台积电台股"), ("000660.KS", "SK海力士"), ("ASML.AS", "阿斯麦")):
        q = qmap.get(sym)
        if isinstance(q, dict) and q.get("chg") is not None:
            overseas_out.append(
                {
                    "symbol": sym,
                    "label": lbl,
                    "price": q.get("px") or q.get("price"),
                    "chg_pct": round(float(q["chg"]), 2),
                }
            )

    vix_q = qmap.get("^VIX") or qmap.get("VIX")
    tnx_q = qmap.get("^TNX") or qmap.get("TNX")
    return {
        "cme_open": bool(cme_open),
        "futures": futures_out[:2],
        "overseas": overseas_out[:3],
        "vix": round(float(vix_q.get("px") or vix_q.get("price")), 2) if isinstance(vix_q, dict) and (vix_q.get("px") or vix_q.get("price")) else None,
        "vix_chg_pct": round(float(vix_q["chg"]), 2) if isinstance(vix_q, dict) and vix_q.get("chg") is not None else None,
        "tnx": round(float(tnx_q.get("px") or tnx_q.get("price")), 2) if isinstance(tnx_q, dict) and (tnx_q.get("px") or tnx_q.get("price")) else None,
        "from_trading_desk": bool(qmap),
    }


def build_us_tape_reasoning(
    *,
    regime: dict[str, Any] | None = None,
    macro_tape: dict[str, Any] | None = None,
    session_rotation: dict[str, Any] | None = None,
    quant_strategy_summary: dict[str, Any] | None = None,
    portfolio_allocation: dict[str, Any] | None = None,
    is_intraday: bool = False,
    updated_label: str = "",
) -> dict[str, Any]:
    """Zero-LLM native US causal tape reasoning fallback (mirrors CN 3-part card using pure US signals).

    Used cleanly when Trading Desk's '一句话读盘' is unavailable/expired, without inventing any A-share-only metrics.
    """
    reg = regime if isinstance(regime, dict) else {}
    det = reg.get("details") if isinstance(reg.get("details"), dict) else {}
    mt = macro_tape if isinstance(macro_tape, dict) else {}
    rot = session_rotation if isinstance(session_rotation, dict) else {}
    qs = quant_strategy_summary if isinstance(quant_strategy_summary, dict) else {}
    pa = portfolio_allocation if isinstance(portfolio_allocation, dict) else {}

    reg_code = str(reg.get("regime") or "SELECTIVE").upper()
    reg_score = _safe_float(reg.get("score"))
    bbi_pct = _safe_float(det.get("breadth_above_bbi_pct"))
    ma50_pct = _safe_float(det.get("breadth_above_ma50_pct"))
    vix_slope = _safe_float(qs.get("vix_vix3m"))
    vix_val = _safe_float(mt.get("vix"))
    tnx_val = _safe_float(mt.get("tnx"))
    vol_scalar = _safe_float(qs.get("vol_target_scalar"))

    futs = [f for f in (mt.get("futures") or []) if isinstance(f, dict) and _safe_float(f.get("chg_pct")) is not None]
    # Strictly match by contract symbol (never substitute ES/other futures as NQ by list index)
    nq = next((f for f in futs if str(f.get("symbol") or "").upper() == "NQ=F"), None)
    es = next((f for f in futs if str(f.get("symbol") or "").upper() == "ES=F"), None)
    nq_chg = _safe_float(nq.get("chg_pct")) if nq else None
    es_chg = _safe_float(es.get("chg_pct")) if es else None
    ov_list = [o for o in (mt.get("overseas") or []) if isinstance(o, dict) and _safe_float(o.get("chg_pct")) is not None]

    is_def = reg_code == "DEFENSIVE"
    is_off = reg_code in {"RISK_ON", "OFFENSE"}
    is_stress = bool(
        (vix_slope is not None and vix_slope >= 1.05)
        or (nq_chg is not None and nq_chg <= -1.2)
        or (nq_chg is None and es_chg is not None and es_chg <= -1.0)
    )
    is_tailwind = bool(
        is_off
        and not is_stress
        and (nq_chg is None or nq_chg >= 0.0)
        and (es_chg is None or es_chg >= -0.3)
    )

    if is_def and is_stress:
        stance_badge, stance_tone = "宏观承压 · 防守控仓", "terra"
    elif is_def:
        stance_badge, stance_tone = "逆风防守 · 轻仓避险", "terra"
    elif is_stress:
        stance_badge, stance_tone = "期指波动 · 谨防追高", "ochre"
    elif is_tailwind:
        stance_badge, stance_tone = "趋势顺风 · 顺势主攻", "sage"
    else:
        stance_badge, stance_tone = "震荡分化 · 精选右侧", "ochre"

    # 1) Headline: concise US macro + breadth / futures tension
    head_bits: list[str] = []
    if nq_chg is not None:
        es_bit = f"、标普期指 {es_chg:+.2f}%" if es_chg is not None else ""
        head_bits.append(f"纳指期指 {nq_chg:+.2f}%{es_bit}")
    elif es_chg is not None:
        head_bits.append(f"标普期指 {es_chg:+.2f}%")
    if bbi_pct is not None:
        head_bits.append(f"全池 BBI 广度 {bbi_pct:.1f}%")
    if vix_slope is not None:
        vix_desc = "期限倒挂升温" if vix_slope >= 1.0 else "期限结构平稳"
        head_bits.append(f"VIX 斜率 {vix_slope:.2f}（{vix_desc}）")
    elif vix_val is not None:
        head_bits.append(f"VIX {vix_val:.1f}")
    if head_bits:
        tail = "防御与必需底仓优先" if is_def else ("聚焦高景气主线右侧" if is_off else "控仓精选龙头回踩")
        headline = "，".join(head_bits[:3]) + f"，{tail}。"
    else:
        sc_bit = f"（气候 {int(round(reg_score))}分）" if reg_score is not None else ""
        headline = f"美股处于{REGIME_SHORT_CN.get(reg_code, reg_code)}{sc_bit}，按宏观预算严控总仓与止损纪律。"

    # 2) Reasoning: 2 concise lines (cross-market/rotation + portfolio posture)
    lines: list[str] = []
    ctx_parts: list[str] = []
    if rot.get("active") and (rot.get("themes") or []):
        t0 = rot["themes"][0]
        ctx_parts.append(f"{rot.get('session_label') or '盘面'}领涨「{t0.get('name')}」({float(t0.get('change') or 0):+.1f}%)")
    if ov_list:
        ov_str = "、".join(
            f"{str(o.get('label') or o.get('symbol')).replace('台积电台股', '台积电').replace('SK海力士', '海力士')} {float(o['chg_pct']):+.1f}%"
            for o in ov_list[:2]
        )
        ctx_parts.append(f"亚欧芯片映射 {ov_str}")
    if tnx_val is not None:
        ctx_parts.append(f"10Y 美债 {tnx_val:.2f}%")
    if ctx_parts:
        lines.append("跨市场与轮动：" + "；".join(ctx_parts) + "。")

    exec_pct = _safe_float(pa.get("executable_pct") if pa.get("executable_pct") is not None else pa.get("allocated_pct"))
    cap_pct = _safe_float(pa.get("target_allocated_pct") if pa.get("target_allocated_pct") is not None else pa.get("target_portfolio_pct"))
    pm_b = str(pa.get("pm_brief") or "").strip()
    if pm_b:
        lines.append(f"组合执行：{pm_b}")
    elif exec_pct is not None and cap_pct is not None:
        vol_bit = f"（波动降仓 {int(round(vol_scalar * 100))}%）" if (vol_scalar is not None and vol_scalar < 0.99) else ""
        lines.append(f"组合执行：当前可执行仓位 {exec_pct:.1f}% / 策略上限 {cap_pct:.0f}%{vol_bit}，严守理想买区与防守止损位。")

    # 3) Next gate: actionable US triggers
    gates: list[str] = []
    if is_def or is_stress:
        if vix_slope is not None and vix_slope >= 1.0:
            gates.append("VIX/VIX3M 回落至 <1.00")
        if bbi_pct is not None and bbi_pct < 55:
            gates.append("美股 BBI 广度企稳回升至 >55%")
        if tnx_val is not None and tnx_val >= 4.5:
            gates.append("10Y 美债收益率止升回落")
        if not gates:
            gates.append("纳指/标普期指止跌企稳且主线板块放量领涨")
        next_gate = "进攻重启条件：" + "；".join(f"{'①②③'[i]} {g}" for i, g in enumerate(gates[:3])) + "。"
    else:
        gates.append("VIX/VIX3M 突破 ≥1.05 或期指急挫")
        gates.append("美股 BBI 广度跌破 50%")
        if ma50_pct is not None:
            gates.append("核心领涨板块 RRG 转弱跌破防守位")
        next_gate = "防守警戒线：" + "；".join(f"{'①②③'[i]} {g}" for i, g in enumerate(gates[:3])) + "。"

    return {
        "available": True,
        "mode": "US_LIVE_CAUSAL" if is_intraday else "US_BENCHMARK_CAUSAL",
        "source_label": "美股盘面推演 · 实时联动" if is_intraday else "美股盘面推演",
        "stance_badge": stance_badge,
        "stance_tone": stance_tone,
        "headline": headline,
        "reasoning": "\n".join(lines),
        "next_gate": next_gate,
        "updated_label": updated_label,
    }


def refresh_us_live_pulse(
    *,
    force: bool = False,
    now_utc: datetime | None = None,
    block_for_warm: bool = False,
    allow_network: bool = True,
) -> dict[str, Any]:
    """L1 Fast US Market Pulse (~1.5-2.5s): live breadth/regime + futures/overseas tape + session rotation."""
    global _US_LIVE_PULSE_MEM
    if not allow_network:
        return get_cached_us_live_pulse() or {}

    now_m = time.monotonic()
    with _US_PULSE_LOCK:
        if not force and _US_LIVE_PULSE_MEM and (now_m - _US_LIVE_PULSE_MEM[0]) < US_PULSE_TTL_SEC:
            return copy.deepcopy(_US_LIVE_PULSE_MEM[1])
        if force and _US_LIVE_PULSE_MEM and (now_m - _US_LIVE_PULSE_MEM[0]) < 6.0:
            return copy.deepcopy(_US_LIVE_PULSE_MEM[1])

    t0 = time.monotonic()
    cur_utc = now_utc or datetime.now(timezone.utc)
    now_cn = cur_utc.astimezone(TZ_CN)
    now_et = cur_utc.astimezone(TZ_ET)
    us_sess = classify_us_session(now_et)
    sess_code = str(us_sess["session"])
    is_active_intraday = sess_code in {"PRE_MARKET", "REGULAR", "AFTER_HOURS", "NIGHT_SESSION", "OVERNIGHT"}

    today_td = get_last_us_trading_day(now_et.date()).isoformat()
    cache_ready = _US_CACHE.is_warm(today_td)
    if cache_ready:
        warm_info = _US_CACHE.ensure_warm(force=False)
    elif block_for_warm:
        warm_info = _US_CACHE.ensure_warm(force=False)
        cache_ready = True
    else:
        warm_info = {"loaded": 0, "warming": True}
        threading.Thread(
            target=lambda: _US_CACHE.ensure_warm(force=False),
            name="USLazyWarmup",
            daemon=True,
        ).start()

    spot_map: dict[str, dict[str, Any]] = {}
    session_rot: dict[str, Any] | None = None
    cme_futures: list[dict[str, Any]] | None = None
    td_live = load_trading_desk_live_quotes(now_utc=cur_utc)

    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="us_l1_pulse")
    try:
        f_spot = (
            pool.submit(_US_CACHE.fetch_fresh_spots, max_age_sec=15.0 if force else 45.0, force=force, now_utc=cur_utc)
            if cache_ready
            else None
        )
        f_rot = pool.submit(fetch_us_session_rotation, force=force)
        f_cme = pool.submit(fetch_us_futures_overnight, force=False) if not td_live.get("fresh") else None

        if f_spot is not None:
            try:
                spot_map = f_spot.result(timeout=6.5) or {}
            except Exception:
                spot_map = {}
        try:
            session_rot = f_rot.result(timeout=6.5)
        except Exception:
            session_rot = None
        if f_cme is not None:
            try:
                cme_futures = f_cme.result(timeout=5.0)
            except Exception:
                cme_futures = None
    finally:
        pool.shutdown(wait=False, cancel_futures=False)

    b_bbi, b_ma50, breadth_n = (
        _US_CACHE.compute_live_breadth(spot_map, bench_sym="SPY", use_ext_when_closed=(sess_code == "PRE_MARKET"))
        if (cache_ready and spot_map)
        else (0.5, 0.5, 0)
    )
    bench_df = _US_CACHE.get_overlaid_frame("SPY", spot_map, now_et=now_et) if cache_ready else None

    macro_frames: dict[str, pd.DataFrame] = {}
    for k_sym in ("SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "SMH"):
        fdf = _US_CACHE.get_overlaid_frame(k_sym, spot_map, now_et=now_et)
        if fdf is not None and not fdf.empty:
            macro_frames[k_sym] = fdf

    try:
        macro_info = load_macro_snapshot("US", macro_frames, live=False)
    except Exception:
        macro_info = {}

    regime_live: dict[str, Any] = {}
    if bench_df is not None and len(bench_df) >= 60:
        try:
            regime_live = assess_market_regime("US", bench_df, b_bbi, b_ma50, macro_info=macro_info)
            regime_live["short_cn"] = REGIME_SHORT_CN.get(str(regime_live.get("regime") or ""), str(regime_live.get("regime") or ""))
        except Exception:
            regime_live = {}

    macro_tape = _build_us_macro_tape(cur_utc, td_live, cme_futures)
    us_tape_reasoning = build_us_tape_reasoning(
        regime=regime_live if regime_live else None,
        macro_tape=macro_tape,
        session_rotation=session_rot if (isinstance(session_rot, dict) and session_rot.get("active")) else None,
        is_intraday=bool(sess_code == "REGULAR"),
        updated_label=f"实时 {now_cn.strftime('%H:%M')}",
    )
    elapsed_sec = round(time.monotonic() - t0, 2)
    pulse = {
        "ok": True,
        "market": "US",
        "updated_at": now_cn.strftime("%Y-%m-%d %H:%M:%S UTC+8"),
        "updated_hhmmss": now_cn.strftime("%H:%M:%S"),
        "updated_et": now_et.strftime("%m-%d %H:%M ET"),
        "updated_epoch": round(time.time(), 1),
        "elapsed_sec": elapsed_sec,
        "session": sess_code,
        "session_label": str(us_sess.get("label_cn") or sess_code),
        "is_intraday": bool(sess_code == "REGULAR"),
        "is_active_session": bool(is_active_intraday),
        "is_23h_active": bool(us_sess.get("is_23h_active")),
        "is_closed": bool(us_sess.get("is_closed")),
        "breadth_count": breadth_n,
        "spot_count": len(spot_map),
        "universe_loaded": warm_info.get("loaded", 0),
        "pulse_interval_sec": int(US_PULSE_INTERVAL_SEC),
        "radar_interval_sec": int(US_RADAR_INTERVAL_SEC),
        "regime": regime_live if regime_live else None,
        "macro_tape": macro_tape,
        "session_rotation": session_rot if (isinstance(session_rot, dict) and session_rot.get("active")) else None,
        "us_tape_reasoning": us_tape_reasoning,
    }

    with _US_PULSE_LOCK:
        _US_LIVE_PULSE_MEM = (time.monotonic(), copy.deepcopy(pulse))
    return pulse


def select_fast_us_radar_candidates(
    spot_map: dict[str, dict[str, Any]],
    *,
    exclude_symbols: set[str] | None = None,
    must_include: set[str] | None = None,
    session_rotation: dict[str, Any] | None = None,
    max_candidates: int = 90,
    now_et: datetime | None = None,
) -> list[str]:
    """Stage-A fast pre-filter across all ~660 US symbols (<0.15s) to feed Stage-B institutional eval."""
    excl = {s.upper() for s in (exclude_symbols or set())}
    must = {s.upper() for s in (must_include or set())}
    cur_et = now_et or datetime.now(TZ_ET)
    elapsed_min = _us_elapsed_regular_minutes(cur_et)
    vol_share = max(0.10, _us_expected_volume_share(elapsed_min)) if 5.0 <= elapsed_min < 385.0 else 1.0

    rot_syms: set[str] = set()
    if isinstance(session_rotation, dict) and session_rotation.get("active"):
        for th in (session_rotation.get("themes") or [])[:5]:
            for mem in (th.get("members") or [])[:4]:
                ms = str(mem.get("sym") or "").upper()
                if ms:
                    rot_syms.add(ms)

    bench_sp = spot_map.get("SPY") or {}
    bench_c = float(bench_sp.get("close") or bench_sp.get("price") or 0.0)
    bench_pc = float(bench_sp.get("prev_close") or 0.0)
    bench_chg = (
        float(bench_sp["chg_pct"])
        if bench_sp.get("chg_pct") is not None
        else ((bench_c / bench_pc - 1.0) * 100.0 if (bench_c > 0 and bench_pc > 0) else 0.0)
    )

    with _US_CACHE._lock:
        meta_map = dict(_US_CACHE.meta_map)
        stats_map = dict(_US_CACHE.base_stats)

    scored: list[tuple[float, str]] = []
    for sym, st in stats_map.items():
        if sym == "SPY" or sym in excl:
            continue
        meta = meta_map.get(sym, {})
        if meta.get("leveraged", False):
            continue
        sp = spot_map.get(sym)
        raw_px = float(sp.get("close") or sp.get("price") or 0.0) if sp else 0.0
        if not sp or raw_px <= 0:
            continue
        sp_pc = float(sp.get("prev_close") or 0.0)
        chg = (
            float(sp["chg_pct"])
            if sp.get("chg_pct") is not None
            else ((raw_px / sp_pc - 1.0) * 100.0 if sp_pc > 0 else 0.0)
        )
        vol = float(sp.get("volume") or 0.0)
        amt = float(sp.get("amount") or (raw_px * vol))
        is_etf = str(meta.get("asset_class") or "equity").lower() == "etf"

        if vol <= 0:
            continue
        if chg <= -3.5:
            continue
        chase_cap = 4.2 if is_etf else 8.5
        if chg >= chase_cap:
            continue
        # Liquidity guard for equities (projected full-day dollar volume >= $15M)
        if not is_etf and amt > 0 and (amt / vol_share) < 1.5e7:
            continue

        px = raw_px * float(st["adj_ratio"])
        ma3 = (float(st["sum2"]) + px) / 3.0
        ma6 = (float(st["sum5"]) + px) / 6.0
        ma12 = (float(st["sum11"]) + px) / 12.0
        ma24 = (float(st["sum23"]) + px) / 24.0
        bbi = (ma3 + ma6 + ma12 + ma24) / 4.0
        ma50 = (float(st["sum49"]) + px) / 50.0
        ma20 = float(st["ma20"])
        vol20 = max(1.0, float(st["vol20"]))
        proj_vol_ratio = (vol / vol_share) / vol20
        rel_str = chg - bench_chg

        fast_score = 0.0
        if px >= bbi:
            fast_score += 22.0
        else:
            if px < bbi * 0.96:
                continue
        if px >= ma50:
            fast_score += 12.0
        if px >= ma20:
            fast_score += 8.0
        if 0.4 <= chg <= 5.0:
            fast_score += 14.0 + min(10.0, rel_str * 3.0)
        elif rel_str > 0.5:
            fast_score += 8.0 + min(8.0, rel_str * 2.5)
        if 1.15 <= proj_vol_ratio <= 4.0:
            fast_score += min(16.0, (proj_vol_ratio - 1.0) * 8.0)
        elif proj_vol_ratio > 4.0:
            fast_score += 6.0
        high20 = float(st["high20"])
        if high20 > 0 and px >= high20 * 0.985:
            fast_score += 10.0
        if sym in rot_syms:
            fast_score += 12.0
        c5 = float(st["c5"])
        if c5 > 0 and (px / c5 - 1.0) * 100.0 >= 18.0:
            continue
        if is_etf:
            fast_score -= 3.0

        scored.append((fast_score, sym))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [sym for _, sym in scored[:max_candidates]]
    seen = set(selected)
    for extra in list(must) + list(rot_syms):
        if extra and extra not in seen and extra not in excl and extra in stats_map:
            selected.append(extra)
            seen.add(extra)
    return selected[: max_candidates + 20]
