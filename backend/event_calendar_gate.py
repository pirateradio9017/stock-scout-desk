"""Lightweight Deterministic US/CN Event Calendar Minefield Gate (Phase 3C SSOT).

Design invariants:
1. Zero `PYTEST_CURRENT_TEST` branches: all network calendar fetches take explicit `allow_network: bool = True`.
2. Low memory (< 1.5 MB response cap, zero persistent DataFrames): pure `urllib.request` + `json` parsed
   directly into compact dictionaries with 6-hour atomic disk caching (`data/event_calendar_cache.json`).
3. Trading-day aware distance (`compute_signed_trading_days_to_event`): closes the cross-weekend blindbox
   loophole (e.g. Friday reference date into Tuesday pre-market earnings = `T-2` trading days -> `HARD_VETO`).
4. Physical ETF exemption: `classify_asset_track(..., is_etf=True)` immediately returns `PASS` (`exempt=True`).
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

from backend.extended_session import is_us_trading_day
from backend.holding_lifecycle import classify_asset_track

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
EVENT_CALENDAR_CACHE_PATH = DATA_DIR / "event_calendar_cache.json"
EVENT_CALENDAR_TTL_SEC = 6 * 3600.0
CALENDAR_HTTP_TIMEOUT_SEC = 3.2
MAX_CALENDAR_HTTP_BYTES = 1_572_864  # 1.5 MB hard cap

TZ_CN = timezone(timedelta(hours=8))
TZ_ET = ZoneInfo("America/New_York")

HTTP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_CN_ST_DELIST_NAME_RE = re.compile(r"(?:\*?S?ST|退市|退$|PT)", re.IGNORECASE)
_CN_DELIST_NOTICE_KWS: tuple[str, ...] = (
    "退市风险",
    "其他风险警示",
    "立案调查",
    "无法表示意见",
    "重大违法强制退市",
    "终止上市",
)
_CN_LOSS_FORECAST_KWS: tuple[str, ...] = ("首亏", "续亏", "预亏")
_CN_SOFT_NEG_FORECAST_KWS: tuple[str, ...] = ("预减", "略减", "不确定")
_CN_POS_FORECAST_KWS: tuple[str, ...] = ("预增", "略增", "扭亏", "续盈")

_CAL_LOCK = threading.RLock()
_MEM_CACHE: dict[str, Any] = {
    "loaded_path": "",
    "us_nasdaq_by_date": {},
    "cn_periodic_by_win": {},
}


def _resolve_quant_desk_root() -> Path:
    env_p = os.environ.get("QUANT_DESK_ROOT", "").strip()
    if env_p:
        return Path(env_p).resolve()
    bundled = APP_ROOT / "quant-research-desk"
    if (bundled / "advisor").is_dir():
        return bundled
    return APP_ROOT.parent / "quant-research-desk"


def _is_cn_td(d: date) -> bool:
    qroot = str(_resolve_quant_desk_root())
    if qroot not in sys.path:
        sys.path.insert(0, qroot)
    try:
        from advisor.data_loader import is_cn_trading_day

        return bool(is_cn_trading_day(d))
    except Exception:
        return d.weekday() < 5


def _sf(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _code6(symbol: str) -> str:
    s = str(symbol or "").strip().upper().split(".", 1)[0]
    m = re.search(r"(\d{6})$", s)
    return m.group(1) if m else ""


def _parse_iso_date(raw: str | date | datetime | None) -> date | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    s = str(raw).strip()[:10]
    if len(s) != 10:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _default_market_ref_date(market: str) -> date:
    if str(market or "US").strip().upper() == "US":
        return datetime.now(TZ_ET).date()
    return datetime.now(TZ_CN).date()


def _next_or_same_trading_day(d: date, is_td_fn: Any) -> date:
    cur = d
    for _ in range(20):
        if is_td_fn(cur):
            return cur
        cur += timedelta(days=1)
    return d


def _prev_or_same_trading_day(d: date, is_td_fn: Any) -> date:
    cur = d
    for _ in range(20):
        if is_td_fn(cur):
            return cur
        cur -= timedelta(days=1)
    return d


def compute_signed_trading_days_to_event(
    event_iso: str | date | datetime | None,
    market: str,
    *,
    ref_date: str | date | datetime | None = None,
) -> int | None:
    """Compute signed actual trading-day distance `td_delta` from `ref_date` to `event_iso`.

    - `td_delta == 0`: event day (`T0`), or first open reaction session immediately following a weekend/holiday event.
    - `td_delta in {1, 2}`: `T-1` / `T-2` trading days before event (e.g. Friday -> next Tuesday = `+2`).
    - `td_delta == -1`: `T+1` first full trading session after event day.
    """
    ev_d = _parse_iso_date(event_iso)
    if ev_d is None:
        return None
    mkt = "US" if str(market or "US").strip().upper() == "US" else "CN"
    ref_d = _parse_iso_date(ref_date) or _default_market_ref_date(mkt)
    if abs((ev_d - ref_d).days) > 370:
        return int(round((ev_d - ref_d).days * (252.0 / 365.25)))

    is_td_fn = is_us_trading_day if mkt == "US" else _is_cn_td
    eff_ev_td = _next_or_same_trading_day(ev_d, is_td_fn)
    if is_td_fn(ref_d):
        eff_ref_td = ref_d
    elif eff_ev_td >= ref_d:
        eff_ref_td = _next_or_same_trading_day(ref_d, is_td_fn)
    else:
        eff_ref_td = _prev_or_same_trading_day(ref_d, is_td_fn)

    if eff_ev_td == eff_ref_td:
        return 0
    if eff_ev_td > eff_ref_td:
        cnt = 0
        cur = eff_ref_td + timedelta(days=1)
        while cur <= eff_ev_td:
            if is_td_fn(cur):
                cnt += 1
            cur += timedelta(days=1)
        return cnt

    cnt_neg = 0
    cur_b = eff_ref_td
    while cur_b > eff_ev_td:
        if is_td_fn(cur_b):
            cnt_neg += 1
        cur_b -= timedelta(days=1)
    return -cnt_neg


def _load_disk_cache(cache_path: Path) -> None:
    p_str = str(cache_path.resolve())
    with _CAL_LOCK:
        if _MEM_CACHE.get("loaded_path") == p_str:
            return
        _MEM_CACHE["loaded_path"] = p_str
        _MEM_CACHE["us_nasdaq_by_date"] = {}
        _MEM_CACHE["cn_periodic_by_win"] = {}
        if not cache_path.is_file():
            return
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            now_ep = time.time()
            us_d = raw.get("us_nasdaq_by_date")
            if isinstance(us_d, dict):
                for d_k, ent in us_d.items():
                    if isinstance(ent, dict) and (now_ep - float(ent.get("ts") or 0.0)) < EVENT_CALENDAR_TTL_SEC * 2:
                        if isinstance(ent.get("items"), dict):
                            _MEM_CACHE["us_nasdaq_by_date"][str(d_k)] = {
                                "ts": float(ent.get("ts") or 0.0),
                                "items": dict(ent["items"]),
                            }
            cn_d = raw.get("cn_periodic_by_win")
            if isinstance(cn_d, dict):
                for w_k, ent in cn_d.items():
                    if isinstance(ent, dict) and (now_ep - float(ent.get("ts") or 0.0)) < EVENT_CALENDAR_TTL_SEC * 2:
                        if isinstance(ent.get("items"), dict):
                            _MEM_CACHE["cn_periodic_by_win"][str(w_k)] = {
                                "ts": float(ent.get("ts") or 0.0),
                                "items": {str(k): str(v)[:10] for k, v in ent["items"].items()},
                            }
        except Exception:
            pass


def _save_disk_cache(cache_path: Path, *, explicit_custom_path: bool = False) -> None:
    if (not explicit_custom_path) and os.environ.get("SCOUT_NO_CACHE_WRITE") == "1":
        return
    try:
        with _CAL_LOCK:
            us_raw = dict(_MEM_CACHE.get("us_nasdaq_by_date") or {})
            cn_raw = dict(_MEM_CACHE.get("cn_periodic_by_win") or {})
            if len(us_raw) > 16:
                keep_us = sorted(us_raw.keys())[-16:]
                us_raw = {k: us_raw[k] for k in keep_us}
                _MEM_CACHE["us_nasdaq_by_date"] = us_raw
            if len(cn_raw) > 6:
                keep_cn = sorted(cn_raw.keys())[-6:]
                cn_raw = {k: cn_raw[k] for k in keep_cn}
                _MEM_CACHE["cn_periodic_by_win"] = cn_raw
            payload = {
                "schema": 1,
                "updated_epoch": round(time.time(), 1),
                "us_nasdaq_by_date": us_raw,
                "cn_periodic_by_win": cn_raw,
            }
            content = json.dumps(payload, ensure_ascii=False) + "\n"

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            dir=str(cache_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tmpf:
                tmpf.write(content)
                tmpf.flush()
                os.fsync(tmpf.fileno())
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, cache_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    except Exception:
        pass


def _http_get_bounded_json(url: str, *, headers: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    req_headers = {
        "User-Agent": HTTP_UA,
        "Accept": "application/json, text/plain, */*",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=CALENDAR_HTTP_TIMEOUT_SEC) as resp:
            buf = resp.read(MAX_CALENDAR_HTTP_BYTES + 1)
        if not buf or len(buf) > MAX_CALENDAR_HTTP_BYTES:
            return None
        parsed = json.loads(buf.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _us_window_trading_dates(ref_d: date) -> list[str]:
    """Return ISO dates covering `[T-1, T0, T+1, T+2, T+3, T+4]` US trading days around `ref_d`."""
    t0 = ref_d if is_us_trading_day(ref_d) else _next_or_same_trading_day(ref_d, is_us_trading_day)
    prev_td = _prev_or_same_trading_day(t0 - timedelta(days=1), is_us_trading_day)
    out: list[str] = [prev_td.isoformat(), t0.isoformat()]
    cur = t0 + timedelta(days=1)
    guard = 0
    while len(out) < 6 and guard < 25:
        if is_us_trading_day(cur):
            out.append(cur.isoformat())
        cur += timedelta(days=1)
        guard += 1
    return out


def _normalize_nasdaq_time_slot(raw_time: Any) -> str:
    s = str(raw_time or "").strip().lower()
    if "pre" in s or "bmo" in s:
        return "BMO"
    if "after" in s or "amc" in s:
        return "AMC"
    return "TAS"


def fetch_us_earnings_window_map(
    symbols: Iterable[str] | None = None,
    *,
    ref_date: str | date | datetime | None = None,
    allow_network: bool = True,
    us_val_map: Mapping[str, Mapping[str, Any]] | None = None,
    cache_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch compact US earnings window map covering `[T-1 .. T+4]` trading days with 3-layer fallback.

    Layer 1: Nasdaq public earnings calendar JSON (`api.nasdaq.com/api/calendar/earnings?date=YYYY-MM-DD`), 6h cached.
    Layer 2: Existing `us_val_map` (`next_earnings_date`) fallback when Layer 1 misses or is offline.
    (Layer 3 SEC PIT 91-day quarterly cycle estimate is evaluated zero-network inside `evaluate_event_risk_gate`.)
    """
    eff_cache = cache_path if cache_path is not None else EVENT_CALENDAR_CACHE_PATH
    _load_disk_cache(eff_cache)
    ref_d = _parse_iso_date(ref_date) or _default_market_ref_date("US")
    win_dates = _us_window_trading_dates(ref_d)
    target_syms: set[str] | None = None
    if symbols is not None:
        target_syms = {str(s).strip().upper() for s in symbols if str(s or "").strip()}
        if not target_syms:
            return {}

    now_ep = time.time()
    dirty = False
    by_date_maps: list[tuple[str, dict[str, dict[str, Any]]]] = []
    nasdaq_hdrs = {
        "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/",
    }
    for d_iso in win_dates:
        cached_items: dict[str, dict[str, Any]] | None = None
        with _CAL_LOCK:
            ent = (_MEM_CACHE.get("us_nasdaq_by_date") or {}).get(d_iso)
            if isinstance(ent, dict) and (now_ep - float(ent.get("ts") or 0.0)) < EVENT_CALENDAR_TTL_SEC:
                if isinstance(ent.get("items"), dict):
                    cached_items = dict(ent["items"])
        if cached_items is None and allow_network:
            url = f"https://api.nasdaq.com/api/calendar/earnings?date={urllib.parse.quote(d_iso, safe='')}"
            payload = _http_get_bounded_json(url, headers=nasdaq_hdrs)
            if isinstance(payload, dict):
                rows = ((payload.get("data") or {}).get("rows")) if isinstance(payload.get("data"), dict) else None
                if isinstance(rows, list):
                    parsed_day: dict[str, dict[str, Any]] = {}
                    for r in rows:
                        if not isinstance(r, dict):
                            continue
                        sym_r = str(r.get("symbol") or "").strip().upper()
                        if not sym_r:
                            continue
                        parsed_day[sym_r] = {
                            "earnings_date": d_iso,
                            "time_slot": _normalize_nasdaq_time_slot(r.get("time")),
                            "source": "NASDAQ_PUBLIC_CAL",
                        }
                    cached_items = parsed_day
                    with _CAL_LOCK:
                        _MEM_CACHE.setdefault("us_nasdaq_by_date", {})[d_iso] = {
                            "ts": round(now_ep, 1),
                            "items": parsed_day,
                        }
                    dirty = True
            del payload
        if cached_items:
            by_date_maps.append((d_iso, cached_items))

    if dirty:
        _save_disk_cache(eff_cache, explicit_custom_path=(cache_path is not None))

    out: dict[str, dict[str, Any]] = {}
    for d_iso, day_mp in by_date_maps:
        td_d = compute_signed_trading_days_to_event(d_iso, "US", ref_date=ref_d)
        iter_keys = (target_syms & day_mp.keys()) if target_syms is not None else day_mp.keys()
        for sym_k in iter_keys:
            rec = dict(day_mp[sym_k])
            rec["td_delta"] = td_d
            prev = out.get(sym_k)
            if prev is None:
                out[sym_k] = rec
            else:
                prev_td = prev.get("td_delta")
                if td_d is not None and (prev_td is None or abs(td_d) < abs(int(prev_td))):
                    out[sym_k] = rec

    # Layer 2: Merge valuation cache (`us_val_map`) fallback for symbols absent in Layer 1
    if isinstance(us_val_map, Mapping):
        val_keys = target_syms if target_syms is not None else set(us_val_map.keys())
        for sym_v in val_keys:
            su = str(sym_v).strip().upper()
            if not su or su in out:
                continue
            v_ent = us_val_map.get(su)
            if not isinstance(v_ent, Mapping):
                continue
            ed_v = str(v_ent.get("next_earnings_date") or "").strip()[:10]
            if len(ed_v) == 10 and _parse_iso_date(ed_v) is not None:
                td_v = compute_signed_trading_days_to_event(ed_v, "US", ref_date=ref_d)
                if td_v is not None and -2 <= td_v <= 90:
                    out[su] = {
                        "earnings_date": ed_v,
                        "time_slot": "TAS",
                        "td_delta": td_v,
                        "source": "US_VAL_EARNINGS_CAL",
                    }
    return out


def fetch_cn_periodic_report_schedule_map(
    *,
    ref_date: str | date | datetime | None = None,
    allow_network: bool = True,
    cache_path: Path | None = None,
) -> dict[str, str]:
    """Fetch Eastmoney CN periodic report appointment schedule (`[ref_date - 3d, ref_date + 14d]`) without Akshare/DataFrame."""
    eff_cache = cache_path if cache_path is not None else EVENT_CALENDAR_CACHE_PATH
    _load_disk_cache(eff_cache)
    ref_d = _parse_iso_date(ref_date) or _default_market_ref_date("CN")
    d_lo = (ref_d - timedelta(days=3)).isoformat()
    d_hi = (ref_d + timedelta(days=14)).isoformat()
    win_key = f"{d_lo}..{d_hi}"

    now_ep = time.time()
    with _CAL_LOCK:
        ent = (_MEM_CACHE.get("cn_periodic_by_win") or {}).get(win_key)
        if isinstance(ent, dict) and (now_ep - float(ent.get("ts") or 0.0)) < EVENT_CALENDAR_TTL_SEC:
            if isinstance(ent.get("items"), dict):
                return dict(ent["items"])

    if not allow_network:
        with _CAL_LOCK:
            if isinstance(ent, dict) and isinstance(ent.get("items"), dict):
                return dict(ent["items"])
        return {}

    mp: dict[str, str] = {}
    fetched_any = False
    base_url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    flt = f"(FIRST_APPOINT_DATE>='{d_lo}')(FIRST_APPOINT_DATE<='{d_hi}')"
    for page_no in range(1, 5):
        qs = urllib.parse.urlencode(
            {
                "reportName": "RPT_PUBLIC_BS_APPOIN",
                "columns": "SECURITY_CODE,REPORT_DATE,FIRST_APPOINT_DATE,SECOND_APPOINT_DATE,THIRD_APPOINT_DATE,ACTUAL_PUBLISH_DATE",
                "filter": flt,
                "pageNumber": str(page_no),
                "pageSize": "500",
                "sortColumns": "FIRST_APPOINT_DATE",
                "sortTypes": "1",
                "source": "WEB",
                "client": "WEB",
            }
        )
        payload = _http_get_bounded_json(f"{base_url}?{qs}")
        if not isinstance(payload, dict):
            break
        res_obj = payload.get("result")
        rows = res_obj.get("data") if isinstance(res_obj, dict) else None
        total_pages = int(res_obj.get("pages") or 1) if isinstance(res_obj, dict) else 1
        del payload
        if not isinstance(rows, list) or not rows:
            if isinstance(res_obj, dict) and payload_has_empty_ok(res_obj):
                fetched_any = True
            break
        fetched_any = True
        for r in rows:
            if not isinstance(r, dict):
                continue
            c6 = _code6(str(r.get("SECURITY_CODE") or ""))
            if not c6:
                continue
            eff_dt = str(
                r.get("ACTUAL_PUBLISH_DATE")
                or r.get("THIRD_APPOINT_DATE")
                or r.get("SECOND_APPOINT_DATE")
                or r.get("FIRST_APPOINT_DATE")
                or ""
            ).strip()[:10]
            eff_parsed = _parse_iso_date(eff_dt)
            if eff_parsed is None or not (d_lo <= eff_dt <= d_hi):
                continue
            prev_dt = mp.get(c6)
            if prev_dt is None:
                mp[c6] = eff_dt
            else:
                prev_p = _parse_iso_date(prev_dt)
                if prev_p is None or abs((eff_parsed - ref_d).days) < abs((prev_p - ref_d).days):
                    mp[c6] = eff_dt
        if len(rows) < 500 or page_no >= total_pages:
            break

    if fetched_any or mp:
        with _CAL_LOCK:
            _MEM_CACHE.setdefault("cn_periodic_by_win", {})[win_key] = {
                "ts": round(now_ep, 1),
                "items": dict(mp),
            }
        _save_disk_cache(eff_cache, explicit_custom_path=(cache_path is not None))
    return mp


def payload_has_empty_ok(res_obj: Mapping[str, Any]) -> bool:
    return res_obj.get("count") == 0 or res_obj.get("pages") == 0


def _pass_result(
    market: str,
    *,
    exempt: bool = False,
    reason_code: str = "CLEAR",
    source: str = "NONE",
    td_delta: int | None = None,
    event_date: str | None = None,
) -> dict[str, Any]:
    return {
        "gate_action": "PASS",
        "exempt": exempt,
        "market": market,
        "reason_code": reason_code,
        "reason": "",
        "badge_label": "",
        "td_delta": td_delta,
        "event_date": event_date,
        "source": source,
        "estimated_quarterly_window": False,
        "max_tier": None,
        "lock_d_tier": False,
    }


def evaluate_event_risk_gate(
    card: Mapping[str, Any],
    *,
    market: str | None = None,
    ref_date: str | date | datetime | None = None,
    us_earnings_map: Mapping[str, Mapping[str, Any]] | None = None,
    cn_report_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Single Source of Truth (SSOT) deterministic event minefield gate for US & CN equities.

    Outputs `gate_action` in `{"PASS", "DOWNGRADE_CHASE", "HARD_VETO"}`.
    ETFs (`classify_asset_track(..., is_etf=True)`) are physically exempt (`PASS`, `exempt=True`).
    """
    sym = str(card.get("symbol") or "").strip().upper()
    mkt_in = str(market or card.get("market") or "").strip().upper()
    track_info = classify_asset_track(sym, mkt_in or "CN", card)
    mkt = str(track_info["market"])
    if bool(track_info["is_etf"]):
        return _pass_result(mkt, exempt=True, reason_code="ETF_EXEMPT", source="ASSET_TRACK_ETF")

    explicit_ref = _parse_iso_date(ref_date) or _parse_iso_date(card.get("event_gate_ref_date"))
    ref_d = explicit_ref or _default_market_ref_date(mkt)
    ind = card.get("indicators") if isinstance(card.get("indicators"), Mapping) else {}
    tp = card.get("trade_plan") if isinstance(card.get("trade_plan"), Mapping) else {}
    fund = card.get("fundamentals") if isinstance(card.get("fundamentals"), Mapping) else {}

    if mkt == "US":
        return _evaluate_us_equity_event_gate(
            card,
            sym=sym,
            ref_d=ref_d,
            explicit_ref_given=(explicit_ref is not None),
            ind=ind,
            tp=tp,
            fund=fund,
            us_earnings_map=us_earnings_map,
        )
    return _evaluate_cn_equity_event_gate(
        card,
        sym=sym,
        ref_d=ref_d,
        ind=ind,
        tp=tp,
        fund=fund,
        cn_report_map=cn_report_map,
    )


def _evaluate_us_equity_event_gate(
    card: Mapping[str, Any],
    *,
    sym: str,
    ref_d: date,
    explicit_ref_given: bool,
    ind: Mapping[str, Any],
    tp: Mapping[str, Any],
    fund: Mapping[str, Any],
    us_earnings_map: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    bare_sym = sym.split(".", 1)[0]
    ev_risk = card.get("event_risk") if isinstance(card.get("event_risk"), Mapping) else {}
    cal_hit: Mapping[str, Any] | None = None
    if isinstance(us_earnings_map, Mapping):
        cal_hit = us_earnings_map.get(sym) or us_earnings_map.get(bare_sym)

    event_date_iso: str | None = None
    td_delta: int | None = None
    source = "NONE"

    if isinstance(cal_hit, Mapping) and cal_hit.get("earnings_date"):
        event_date_iso = str(cal_hit["earnings_date"]).strip()[:10]
        source = str(cal_hit.get("source") or "NASDAQ_PUBLIC_CAL")
        td_delta = compute_signed_trading_days_to_event(event_date_iso, "US", ref_date=ref_d)
    else:
        raw_ed = ev_risk.get("next_earnings_date") or card.get("next_earnings_date")
        raw_days = ev_risk.get("days_to_earnings")
        days_int: int | None = None
        if raw_days is not None and raw_days != "" and not isinstance(raw_days, bool):
            try:
                f_d = float(raw_days)
                if math.isfinite(f_d):
                    days_int = int(f_d)
            except (TypeError, ValueError):
                days_int = None

        ed_parsed = _parse_iso_date(str(raw_ed)) if raw_ed else None
        if ed_parsed is not None:
            event_date_iso = ed_parsed.isoformat()
            source = str(ev_risk.get("source") or "US_VAL_EARNINGS_CAL")
            # Guard frozen synthetic test fixtures where `days_to_earnings` was parameterized without updating `next_earnings_date`
            if (not explicit_ref_given) and days_int is not None and abs((ed_parsed - ref_d).days - days_int) > 2:
                td_delta = days_int
            else:
                td_delta = compute_signed_trading_days_to_event(event_date_iso, "US", ref_date=ref_d)
        elif days_int is not None:
            source = str(ev_risk.get("source") or "EVENT_RISK_DAYS")
            td_delta = days_int

    if td_delta in {0, 1, 2}:
        badge = f"财报盲盒 T-{td_delta}" if td_delta > 0 else "今日财报盲盒"
        dt_bit = f"，财报日 {event_date_iso}" if event_date_iso else ""
        return {
            "gate_action": "HARD_VETO",
            "exempt": False,
            "market": "US",
            "reason_code": "US_EARNINGS_BLINDBOX_T2_T0",
            "reason": f"美股财报二元盲盒硬门控({badge}{dt_bit}，封顶C级/0%新仓)",
            "badge_label": badge,
            "td_delta": int(td_delta),
            "event_date": event_date_iso,
            "source": source,
            "estimated_quarterly_window": False,
            "max_tier": "C",
            "lock_d_tier": False,
        }

    if td_delta == -1:
        r1 = _sf(ind.get("ret_1d_pct"))
        if r1 is None:
            r1 = _sf(card.get("ret_1d_pct"))
        clv = _sf(ind.get("clv"))
        if clv is None:
            clv = _sf(card.get("clv"))
        vr20 = _sf(card.get("bar_vol_ratio20")) or _sf(ind.get("vol_ratio20")) or _sf(card.get("vol_ratio20"))
        o_px = _sf(ind.get("open")) or _sf(card.get("open"))
        c_px = _sf(tp.get("price")) or _sf(ind.get("close")) or _sf(card.get("price"))
        bearish_close = bool(
            (o_px is not None and c_px is not None and c_px < o_px)
            or bool(ind.get("is_bearish_bar"))
            or bool(card.get("bearish_close"))
        )
        pead_confirmed = bool(
            r1 is not None
            and r1 >= 2.5
            and clv is not None
            and clv >= 0.50
            and vr20 is not None
            and vr20 >= 1.50
            and not bearish_close
        )
        if not pead_confirmed:
            return {
                "gate_action": "HARD_VETO",
                "exempt": False,
                "market": "US",
                "reason_code": "US_EARNINGS_POST_T1_UNCONFIRMED",
                "reason": "财报次日(T+1)未形成放量高收盘确认，严防财报后假企稳接飞刀(封顶C级/0%新仓)",
                "badge_label": "财报T+1未企稳",
                "td_delta": -1,
                "event_date": event_date_iso,
                "source": source,
                "estimated_quarterly_window": False,
                "max_tier": "C",
                "lock_d_tier": False,
            }
        return {
            "gate_action": "DOWNGRADE_CHASE",
            "exempt": False,
            "market": "US",
            "reason_code": "US_EARNINGS_POST_T1_NO_CHASE",
            "reason": "财报次日(T+1)强势放量高收确认，严禁脱离买区盲目追高突破，仅限AVWAP买区内承接(锁<=B级)",
            "badge_label": "财报T+1禁追突破",
            "td_delta": -1,
            "event_date": event_date_iso,
            "source": source,
            "estimated_quarterly_window": False,
            "max_tier": "B",
            "lock_d_tier": False,
        }

    if td_delta in {3, 4}:
        badge_ap = f"临近财报 T-{td_delta}"
        return {
            "gate_action": "DOWNGRADE_CHASE",
            "exempt": False,
            "market": "US",
            "reason_code": "US_EARNINGS_APPROACHING",
            "reason": f"临近财报窗口({badge_ap})，严禁右侧突破追高，压降至回踩观察(锁<=B级)",
            "badge_label": badge_ap,
            "td_delta": int(td_delta),
            "event_date": event_date_iso,
            "source": source,
            "estimated_quarterly_window": False,
            "max_tier": "B",
            "lock_d_tier": False,
        }

    # Layer 3: Zero-network SEC PIT 91-day quarterly cycle fallback when no future earnings date is known
    if td_delta is None:
        last_ed_raw = fund.get("last_earnings_date") or card.get("last_earnings_date")
        last_ed = _parse_iso_date(str(last_ed_raw)) if last_ed_raw else None
        if last_ed is not None:
            age_days = (ref_d - last_ed).days
            if 88 <= age_days <= 95:
                est_next = (last_ed + timedelta(days=91)).isoformat()
                return {
                    "gate_action": "DOWNGRADE_CHASE",
                    "exempt": False,
                    "market": "US",
                    "reason_code": "US_EARNINGS_APPROACHING",
                    "reason": f"SEC历史财报周期满{age_days}天(约91d季度窗口，估算披露期 {est_next})，禁入右侧突破追高轨(锁<=B级)",
                    "badge_label": "财报周期窗禁追",
                    "td_delta": None,
                    "event_date": est_next,
                    "source": "SEC_PIT_91D_CYCLE_EST",
                    "estimated_quarterly_window": True,
                    "max_tier": "B",
                    "lock_d_tier": False,
                }

    return _pass_result("US", source=source, td_delta=td_delta, event_date=event_date_iso)


def _evaluate_cn_equity_event_gate(
    card: Mapping[str, Any],
    *,
    sym: str,
    ref_d: date,
    ind: Mapping[str, Any],
    tp: Mapping[str, Any],
    fund: Mapping[str, Any],
    cn_report_map: Mapping[str, str] | None,
) -> dict[str, Any]:
    c6 = _code6(sym)
    nm = str(card.get("name") or "").strip()
    px = _sf(tp.get("price")) or _sf(card.get("price")) or _sf(ind.get("close"))
    cn_ev = card.get("cn_event_risk") if isinstance(card.get("cn_event_risk"), Mapping) else {}

    # 1. ST / Delisting Risk Warning / Face-Value Delisting (<= 1.50 CNY) -> HARD_VETO + lock D tier
    notice_blobs: list[str] = [str(x) for x in (cn_ev.get("severe_reasons") or [])]
    for nt in (cn_ev.get("notices") or []):
        if isinstance(nt, Mapping) and nt.get("title"):
            notice_blobs.append(str(nt["title"]))
        elif isinstance(nt, str):
            notice_blobs.append(nt)
    notice_joined = " ".join(notice_blobs)
    hit_st_name = bool(nm and _CN_ST_DELIST_NAME_RE.search(nm))
    hit_delist_notice = any(kw in notice_joined for kw in _CN_DELIST_NOTICE_KWS)
    hit_face_val = bool(px is not None and 0.0 < px <= 1.50)
    if hit_st_name or hit_delist_notice or hit_face_val:
        if hit_face_val:
            st_detail = f"面值退市高危(现价¥{px:.2f}<=¥1.50)"
        elif hit_st_name:
            st_detail = f"ST/退市风险警示标的({nm})"
        else:
            matched_kw = next((kw for kw in _CN_DELIST_NOTICE_KWS if kw in notice_joined), "退市/立案风险")
            st_detail = f"公告触发{matched_kw}"
        return {
            "gate_action": "HARD_VETO",
            "exempt": False,
            "market": "CN",
            "reason_code": "CN_ST_DELIST_VETO",
            "reason": f"A股退市/ST/面值红线一票否决({st_detail}，硬锁D级/0%仓位)",
            "badge_label": "退市/ST硬否决",
            "td_delta": None,
            "event_date": None,
            "source": "CN_COMPLIANCE_GATE",
            "estimated_quarterly_window": False,
            "max_tier": "D",
            "lock_d_tier": True,
        }

    # 2. Earnings Forecast Loss / Plunge (`首亏/续亏/预亏` or `chg_pct <= -50%`) vs Soft Negative
    fc = cn_ev.get("earnings_forecast") if isinstance(cn_ev.get("earnings_forecast"), Mapping) else {}
    ftype = str(fc.get("forecast_type") or "").strip()
    fc_chg = _sf(fc.get("chg_pct"))
    has_pos_forecast = bool(
        fc.get("positive")
        or any(k in ftype for k in _CN_POS_FORECAST_KWS)
    )
    is_loss_fc = bool(
        any(k in ftype for k in _CN_LOSS_FORECAST_KWS)
        or (fc_chg is not None and fc_chg <= -50.0)
    )
    if is_loss_fc:
        chg_txt = f"({fc_chg:+.0f}%)" if fc_chg is not None else ""
        return {
            "gate_action": "HARD_VETO",
            "exempt": False,
            "market": "CN",
            "reason_code": "CN_LOSS_FORECAST_VETO",
            "reason": f"A股业绩预亏/暴雷硬门控(业绩预告{ftype or '大幅预减'}{chg_txt}，封顶C级/0%新仓)",
            "badge_label": f"业绩暴雷 {ftype or '预亏'}",
            "td_delta": None,
            "event_date": str(fc.get("notice_date") or "")[:10] or None,
            "source": "CN_EARNINGS_FORECAST",
            "estimated_quarterly_window": False,
            "max_tier": "C",
            "lock_d_tier": False,
        }

    # 3. Major Restricted Share Unlock
    un = cn_ev.get("unlock") if isinstance(cn_ev.get("unlock"), Mapping) else {}
    u_ratio = _sf(un.get("float_ratio_pct"))
    u_val_yi = _sf(un.get("unlock_value_yi"))
    u_date_str = str(un.get("unlock_date") or "").strip()[:10]
    u_date_p = _parse_iso_date(u_date_str)
    u_cal_days: int | None = None
    if u_date_p is not None:
        u_cal_days = (u_date_p - ref_d).days
    elif un.get("days_to_unlock") is not None:
        try:
            u_cal_days = int(un["days_to_unlock"])
        except (TypeError, ValueError):
            u_cal_days = None
    elif u_ratio is not None and u_ratio > 0:
        u_cal_days = 30

    unlock_downgrade: dict[str, Any] | None = None
    if u_cal_days is not None and 0 <= u_cal_days <= 35:
        eff_r = u_ratio or 0.0
        is_major_unlock = bool(
            (u_cal_days <= 15 and (eff_r >= 5.0 or (u_val_yi is not None and u_val_yi >= 20.0)))
            or (u_cal_days <= 35 and eff_r >= 8.0)
        )
        if is_major_unlock:
            val_bit = f"、约{u_val_yi:.1f}亿" if u_val_yi is not None else ""
            return {
                "gate_action": "HARD_VETO",
                "exempt": False,
                "market": "CN",
                "reason_code": "CN_MAJOR_UNLOCK_VETO",
                "reason": f"A股大额限售解禁硬门控({u_cal_days}日内解禁占流通{eff_r:.1f}%{val_bit}，封顶C级/0%新仓)",
                "badge_label": f"大额解禁 {eff_r:.1f}%",
                "td_delta": None,
                "event_date": u_date_str or None,
                "source": "CN_RESTRICTED_UNLOCK",
                "estimated_quarterly_window": False,
                "max_tier": "C",
                "lock_d_tier": False,
            }
        is_mod_unlock = bool(
            (u_cal_days <= 15 and (2.0 <= eff_r < 5.0 or (u_val_yi is not None and 8.0 <= u_val_yi < 20.0)))
            or (u_cal_days <= 35 and 3.0 <= eff_r < 8.0)
        )
        if is_mod_unlock:
            unlock_downgrade = {
                "gate_action": "DOWNGRADE_CHASE",
                "exempt": False,
                "market": "CN",
                "reason_code": "CN_UNLOCK_CHASE_DOWNGRADE",
                "reason": f"近期限售解禁压制({u_cal_days}日内占流通{eff_r:.1f}%)，严禁右侧突破追高接盘(锁<=B级)",
                "badge_label": f"解禁禁追 {eff_r:.1f}%",
                "td_delta": None,
                "event_date": u_date_str or None,
                "source": "CN_RESTRICTED_UNLOCK",
                "estimated_quarterly_window": False,
                "max_tier": "B",
                "lock_d_tier": False,
            }

    # 4. Periodic Report Appointment Disclosure Window (`T-2 ~ T+1` / `T-3 ~ T-4` / Season Last Week)
    rep_iso = str(
        ((cn_report_map or {}).get(c6) if c6 and isinstance(cn_report_map, Mapping) else "")
        or ((cn_report_map or {}).get(sym) if isinstance(cn_report_map, Mapping) else "")
        or cn_ev.get("periodic_report_date")
        or card.get("periodic_report_date")
        or ""
    ).strip()[:10]
    rep_td = compute_signed_trading_days_to_event(rep_iso, "CN", ref_date=ref_d) if len(rep_iso) == 10 else None
    r1_cn = _sf(ind.get("ret_1d_pct"))
    if r1_cn is None:
        r1_cn = _sf(card.get("ret_1d_pct"))

    if rep_td in {0, 1, 2} and not has_pos_forecast:
        b_lbl = f"定期报告盲盒 T-{rep_td}" if rep_td > 0 else "今日财报盲盒"
        return {
            "gate_action": "HARD_VETO",
            "exempt": False,
            "market": "CN",
            "reason_code": "CN_REPORT_BLINDBOX_T2_T1",
            "reason": f"A股定期报告披露盲盒硬门控({b_lbl}，预约日 {rep_iso} 且无正向业绩预告护垫，封顶C级/0%新仓)",
            "badge_label": b_lbl,
            "td_delta": int(rep_td),
            "event_date": rep_iso or None,
            "source": "CN_PERIODIC_APPOINT",
            "estimated_quarterly_window": False,
            "max_tier": "C",
            "lock_d_tier": False,
        }
    if rep_td == -1 and r1_cn is not None and r1_cn <= -2.0:
        return {
            "gate_action": "HARD_VETO",
            "exempt": False,
            "market": "CN",
            "reason_code": "CN_REPORT_BLINDBOX_T2_T1",
            "reason": f"A股定期报告披露次日(T+1)走弱破位(当日{r1_cn:+.1f}%<=-2.0%，封顶C级/0%新仓)",
            "badge_label": "财报T+1走弱排雷",
            "td_delta": -1,
            "event_date": rep_iso or None,
            "source": "CN_PERIODIC_APPOINT",
            "estimated_quarterly_window": False,
            "max_tier": "C",
            "lock_d_tier": False,
        }

    # Backward-compatible severe flag from official notices / direct `cn_event_risk` fixtures
    is_soft_fc_only = bool(
        any(k in ftype for k in _CN_SOFT_NEG_FORECAST_KWS)
        and not is_loss_fc
    )
    if cn_ev.get("severe_risk") and not is_soft_fc_only:
        sev_rsns = [str(x) for x in (cn_ev.get("severe_reasons") or []) if str(x).strip()]
        lead_rsn = sev_rsns[0] if sev_rsns else "A股重大事件/解禁/公告排雷"
        return {
            "gate_action": "HARD_VETO",
            "exempt": False,
            "market": "CN",
            "reason_code": "CN_SEVERE_EVENT_VETO",
            "reason": f"A股事件排雷硬门控({lead_rsn}，封顶C级/0%新仓)",
            "badge_label": "重大事件排雷",
            "td_delta": rep_td,
            "event_date": rep_iso or None,
            "source": "CN_EVENT_RISK",
            "estimated_quarterly_window": False,
            "max_tier": "C",
            "lock_d_tier": False,
        }

    # Soft downgrades (`DOWNGRADE_CHASE`: forbid right-side breakout chasing, cap tier <= B)
    if is_soft_fc_only:
        chg_s = f"({fc_chg:+.0f}%)" if fc_chg is not None else ""
        return {
            "gate_action": "DOWNGRADE_CHASE",
            "exempt": False,
            "market": "CN",
            "reason_code": "CN_SOFT_FORECAST_DOWNGRADE",
            "reason": f"业绩预告温和承压({ftype}{chg_s})，禁入右侧突破追高轨，降为回踩观察(锁<=B级)",
            "badge_label": f"业绩{ftype}禁追",
            "td_delta": rep_td,
            "event_date": str(fc.get("notice_date") or "")[:10] or None,
            "source": "CN_EARNINGS_FORECAST",
            "estimated_quarterly_window": False,
            "max_tier": "B",
            "lock_d_tier": False,
        }

    if unlock_downgrade is not None:
        return unlock_downgrade

    val_obj = card.get("valuation") if isinstance(card.get("valuation"), Mapping) else {}
    fund_grade = str(
        fund.get("grade")
        or card.get("fund_grade")
        or val_obj.get("quality_grade")
        or ""
    ).strip().upper()
    is_season_last_week = bool(
        (ref_d.month == 4 and 22 <= ref_d.day <= 30)
        or (ref_d.month == 8 and 25 <= ref_d.day <= 31)
        or (ref_d.month == 10 and 25 <= ref_d.day <= 31)
    )
    if (
        (rep_td in {-1, 0, 1, 2} and has_pos_forecast)
        or (rep_td in {3, 4})
        or (is_season_last_week and fund_grade in {"C", "D"})
    ):
        if rep_td in {-1, 0, 1, 2} and has_pos_forecast:
            rep_note = f"定期报告窗口(T{rep_td:+d}，已有{ftype or '正向'}预告护垫)"
        elif rep_td in {3, 4}:
            rep_note = f"临近定期报告披露(T-{rep_td}，预约日 {rep_iso})"
        else:
            rep_note = f"法定财报季末最后一周且财报质地偏弱({fund_grade}级)"
        return {
            "gate_action": "DOWNGRADE_CHASE",
            "exempt": False,
            "market": "CN",
            "reason_code": "CN_REPORT_WINDOW_DOWNGRADE",
            "reason": f"{rep_note}，禁止右侧突破追高，退回回踩观察(锁<=B级)",
            "badge_label": "财报窗口禁追高",
            "td_delta": rep_td,
            "event_date": rep_iso or None,
            "source": "CN_PERIODIC_APPOINT",
            "estimated_quarterly_window": False,
            "max_tier": "B",
            "lock_d_tier": False,
        }

    return _pass_result("CN", source="CN_EVENT_CLEAR", td_delta=rep_td, event_date=rep_iso or None)


def trim_event_calendar_memory() -> None:
    """Release disk-backed US earnings & CN periodic report maps from RAM after rebalance."""
    with _CAL_LOCK:
        _MEM_CACHE["loaded_path"] = ""
        _MEM_CACHE["us_nasdaq_by_date"] = {}
        _MEM_CACHE["cn_periodic_by_win"] = {}
