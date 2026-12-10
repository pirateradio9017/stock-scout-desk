"""Zero-Cost Read-Only Bridge to Co-Located 《美股交易台》 (Stock Trading Desk).

When deployed on the same VPS (`/opt/stock-trading-desk/data`) or local desktop
(`E:\\Antigravity资料库\\股市投研\\automation\\data`), Stock Scout Desk can read
Trading Desk's already-synthesized `state.json`, `live.json`, and `news.json`
with ZERO extra DeepSeek API calls and sub-millisecond disk reads.

Design guarantees:
- Strictly READ-ONLY: never creates, modifies, or locks any Trading Desk file.
- Strict freshness gating: stale files are clearly flagged (`fresh=False`) and never
  masqueraded as live current intelligence.
- Total fault isolation: missing directories, partial writes, or schema drift gracefully
  return `available=False` so Scout Desk falls back to its own zero-LLM live pulse engine.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

TZ_CN = timezone(timedelta(hours=8))
TZ_ET = ZoneInfo("America/New_York")

_BRIDGE_LOCK = threading.RLock()
_FILE_CACHE: dict[str, tuple[float, float, dict[str, Any]]] = {}  # path -> (checked_mono, mtime, parsed)
_CHECK_TTL_SEC = 20.0

DEFAULT_STATE_MAX_AGE_MIN = 240.0  # 4 hours (live fresh window)
DEFAULT_STATE_USABLE_MAX_AGE_MIN = 4320.0  # 72 hours (covers weekends/holidays for latest valid brief)
DEFAULT_LIVE_MAX_AGE_MIN = 35.0
DEFAULT_NEWS_MAX_AGE_MIN = 180.0
_REMOTE_CACHE_TTL_SEC = 120.0
_REMOTE_STATE_CACHE: dict[str, tuple[float, dict[str, Any] | None]] = {}

_CN_TS_RE = re.compile(r"^(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?")

_PAREN_SESSION_ENUM_RE = re.compile(
    r"[（(]\s*(?:HOLIDAY_LOCK|INTRADAY_LOCK|POST_CLOSE_SETTLE|REBALANCE_WINDOW|PRE_MARKET|NIGHT_SESSION|OFF_HOURS|AFTER_HOURS|INTRADAY|HOLIDAY)\s*[）)]"
)

_BARE_SESSION_ENUM_SPECS: tuple[tuple[re.Pattern[str], str, tuple[str, ...]], ...] = (
    (re.compile(r"(?<![A-Za-z0-9_])NIGHT_SESSION(?![A-Za-z0-9_])", re.IGNORECASE), "夜盘", ("夜盘",)),
    (re.compile(r"(?<![A-Za-z0-9_])PRE_MARKET(?![A-Za-z0-9_])", re.IGNORECASE), "盘前", ("盘前",)),
    (re.compile(r"(?<![A-Za-z0-9_])AFTER_HOURS(?![A-Za-z0-9_])", re.IGNORECASE), "盘后", ("盘后",)),
    (re.compile(r"(?<![A-Za-z0-9_])OFF_HOURS(?![A-Za-z0-9_])", re.IGNORECASE), "闭市", ("闭市", "休市")),
    (re.compile(r"(?<![A-Za-z0-9_])INTRADAY(?![A-Za-z0-9_])"), "盘中", ("盘中",)),
    (re.compile(r"(?<![A-Za-z0-9_])HOLIDAY(?![A-Za-z0-9_])"), "休市", ("休市", "节假日")),
    (re.compile(r"(?<![A-Za-z0-9_])HOLIDAY_LOCK(?![A-Za-z0-9_])", re.IGNORECASE), "休市锁定", ("休市锁定",)),
    (re.compile(r"(?<![A-Za-z0-9_])INTRADAY_LOCK(?![A-Za-z0-9_])", re.IGNORECASE), "盘中锁定", ("盘中锁定",)),
    (re.compile(r"(?<![A-Za-z0-9_])POST_CLOSE_SETTLE(?![A-Za-z0-9_])", re.IGNORECASE), "盘后结算", ("盘后结算",)),
    (re.compile(r"(?<![A-Za-z0-9_])REBALANCE_WINDOW(?![A-Za-z0-9_])", re.IGNORECASE), "盘后调仓窗口", ("调仓窗口",)),
)


def _sanitize_bridge_text(raw: Any) -> str:
    """Translate any leaked Trading Desk session/window enums in prose to concise Chinese."""
    text = str(raw or "")
    if not text:
        return ""
    s = _PAREN_SESSION_ENUM_RE.sub("", text)
    for pattern, cn, dup_prefixes in _BARE_SESSION_ENUM_SPECS:
        def _repl(match: re.Match[str], _cn: str = cn, _dups: tuple[str, ...] = dup_prefixes) -> str:
            before = match.string[max(0, match.start() - 8) : match.start()].rstrip()
            if any(before.endswith(p) for p in _dups):
                return ""
            return _cn

        s = pattern.sub(_repl, s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def resolve_trading_desk_data_dir() -> Path | None:
    """Locate co-located Trading Desk data directory without ever throwing."""
    candidates: list[Path] = []
    env_dir = os.environ.get("TRADING_DESK_DATA_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    # Default VPS co-located path & local Windows research repo path
    candidates.extend(
        [
            Path("/opt/stock-trading-desk/data"),
            Path(r"E:\Antigravity资料库\股市投研\automation\data"),
        ]
    )
    for p in candidates:
        try:
            if p.is_dir() and ((p / "state.json").is_file() or (p / "live.json").is_file()):
                return p
        except OSError:
            continue
    return None


def _read_json_cached(path: Path) -> tuple[dict[str, Any] | None, float | None]:
    """Read JSON file with mtime-aware caching; returns (obj, file_mtime_epoch)."""
    key = str(path)
    now_m = time.monotonic()
    try:
        st = path.stat()
        mtime = float(st.st_mtime)
    except OSError:
        return None, None

    with _BRIDGE_LOCK:
        hit = _FILE_CACHE.get(key)
        if hit and (now_m - hit[0]) < _CHECK_TTL_SEC and abs(hit[1] - mtime) < 1e-6:
            return hit[2], mtime

    try:
        raw = path.read_text(encoding="utf-8")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None, mtime
    except Exception:
        return None, mtime

    with _BRIDGE_LOCK:
        _FILE_CACHE[key] = (now_m, mtime, obj)
    return obj, mtime


def parse_timestamp_utc(raw: Any) -> datetime | None:
    """Parse ISO UTC or 'YYYY-MM-DD HH:MM(:SS) UTC+8' timestamps into aware UTC datetime."""
    if isinstance(raw, (int, float)) and raw > 1_000_000_000:
        try:
            return datetime.fromtimestamp(float(raw), tz=timezone.utc)
        except (ValueError, OSError):
            return None
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if "UTC+8" in s or "+08:00" in s:
        m = _CN_TS_RE.match(s)
        if m:
            try:
                dt_cn = datetime(
                    int(m.group(1)),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                    int(m.group(5)),
                    int(m.group(6) or 0),
                    tzinfo=TZ_CN,
                )
                return dt_cn.astimezone(timezone.utc)
            except ValueError:
                pass
    try:
        norm = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ_CN)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass
    m = _CN_TS_RE.match(s)
    if m:
        try:
            dt_cn = datetime(
                int(m.group(1)),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
                int(m.group(6) or 0),
                tzinfo=TZ_CN,
            )
            return dt_cn.astimezone(timezone.utc)
        except ValueError:
            return None
    return None


def format_news_recency_tag(
    pub_val: Any,
    now_utc: datetime | None = None,
) -> tuple[str, float | None, bool]:
    """Return (recency_tag_cn, age_min, is_breaking_6h) matching Trading Desk Now-First convention."""
    dt_pub = parse_timestamp_utc(pub_val)
    if dt_pub is None:
        return "[时间待核]", None, False
    cur = now_utc or datetime.now(timezone.utc)
    age_min = (cur.astimezone(timezone.utc) - dt_pub).total_seconds() / 60.0
    if age_min < -10.0:
        return "[时间待核]", None, False
    age_min = max(0.0, age_min)
    if age_min <= 90.0:
        return f"[刚刚 {max(1, int(round(age_min)))}分钟前 · 本时段突发]", round(age_min, 1), True
    age_hr = age_min / 60.0
    if age_hr <= 6.0:
        return f"[{age_hr:.1f}小时前 · 今日实时增量]", round(age_min, 1), True
    if age_hr <= 16.0:
        return f"[{int(round(age_hr))}小时前 · 隔夜背景]", round(age_min, 1), False
    return "[超过16小时 · 旧闻仅作背景]", round(age_min, 1), False


def _fetch_remote_state_cached(url: str, timeout: float = 3.5) -> dict[str, Any] | None:
    """Optional read-only HTTP fallback for Trading Desk state.json with 120s TTL cache."""
    clean_url = str(url or "").strip()
    if not clean_url or not clean_url.startswith(("http://", "https://")):
        return None
    now_m = time.monotonic()
    with _BRIDGE_LOCK:
        hit = _REMOTE_STATE_CACHE.get(clean_url)
        if hit and (now_m - hit[0]) < _REMOTE_CACHE_TTL_SEC:
            return hit[1]
    obj: dict[str, Any] | None = None
    try:
        import urllib.request

        headers = {"User-Agent": "StockScoutDesk/2.0", "Accept": "application/json"}
        tok = os.environ.get("TRADING_DESK_STATE_TOKEN", "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(clean_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            if getattr(resp, "status", 200) == 200:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(parsed, dict) and isinstance(parsed.get("meta"), dict):
                    obj = parsed
    except Exception:
        obj = None
    with _BRIDGE_LOCK:
        _REMOTE_STATE_CACHE[clean_url] = (now_m, obj)
    return obj


DEFAULT_CLOCK_SKEW_TOL_SEC = 60.0


def _classify_et_brief_session(dt_utc: datetime) -> str:
    dt_et = dt_utc.astimezone(TZ_ET)
    try:
        from backend.extended_session import classify_us_session

        sess_info = classify_us_session(dt_et)
        sc = str(sess_info.get("session") or "").upper()
        if sess_info.get("is_holiday") or sc == "HOLIDAY":
            return "HOLIDAY"
        if sc in {"CLOSED_WEEKEND", "PRE_MARKET", "REGULAR", "AFTER_HOURS", "NIGHT_SESSION", "OVERNIGHT", "DAILY_PAUSE"}:
            return "NIGHT_SESSION" if sc in {"OVERNIGHT", "DAILY_PAUSE"} else sc
    except Exception:
        pass
    if dt_et.weekday() >= 5:
        return "CLOSED_WEEKEND"
    mins = dt_et.hour * 60 + dt_et.minute
    if 4 * 60 <= mins < 9 * 60 + 30:
        return "PRE_MARKET"
    if 9 * 60 + 30 <= mins < 16 * 60:
        return "REGULAR"
    if 16 * 60 <= mins < 20 * 60:
        return "AFTER_HOURS"
    return "NIGHT_SESSION"


def _extract_state_synced_dt(obj: dict[str, Any]) -> datetime | None:
    """Extract explicit upstream event timestamp only (never fabricate from file mtime)."""
    synced_dt = parse_timestamp_utc(obj.get("serverSyncedAt"))
    if synced_dt is None:
        meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
        synced_dt = parse_timestamp_utc(meta.get("synced_at") or meta.get("generated_at"))
    return synced_dt


def _evaluate_watch_gates(
    gates: Any,
    live_quotes: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Check structured watch_gates against fresh non-stale live quotes."""
    if not isinstance(gates, list) or not live_quotes:
        return []
    breached: list[dict[str, Any]] = []
    for g in gates:
        if not isinstance(g, dict):
            continue
        sym = str(g.get("symbol") or "").strip().upper()
        op = str(g.get("op") or "hold_above").strip().lower()
        try:
            lvl = float(g.get("level"))
        except (TypeError, ValueError):
            continue
        q = live_quotes.get(sym)
        if not isinstance(q, dict) or q.get("stale") is True:
            continue
        try:
            px = float(q.get("price"))
        except (TypeError, ValueError):
            continue
        if op in {"hold_above", "gte", ">="} and px < lvl:
            breached.append({"symbol": sym, "op": op, "level": lvl, "live_price": px})
        elif op in {"break_above", "gt", ">"} and px > lvl:
            breached.append({"symbol": sym, "op": op, "level": lvl, "live_price": px})
        elif op in {"hold_below", "lte", "<="} and px > lvl:
            breached.append({"symbol": sym, "op": op, "level": lvl, "live_price": px})
    return breached


def load_trading_desk_brief(
    *,
    now_utc: datetime | None = None,
    max_age_min: float | None = None,
    usable_max_age_min: float | None = None,
    data_dir: Path | None = None,
    state_url: str | None = None,
) -> dict[str, Any]:
    """Read Trading Desk's latest DeepSeek-synthesized US Now-First brief at zero extra API cost.

    Returns both `fresh` (<= 4h live window) and `usable` (<= 72h weekend/off-hours carry-over)
    so the US Scout Desk can always display Trading Desk's latest '一句话读盘' (`plain_guide`)
    with honest freshness labeling instead of silently vanishing off-hours.
    """
    if os.environ.get("SCOUT_BRIDGE_DISABLED") == "1" and data_dir is None and state_url is None:
        return {"available": False, "fresh": False, "usable": False, "freshness_tier": "UNAVAILABLE"}

    cur = now_utc or datetime.now(timezone.utc)
    limit_min = (
        float(max_age_min)
        if max_age_min is not None
        else float(os.environ.get("TRADING_DESK_STATE_MAX_AGE_MIN", str(DEFAULT_STATE_MAX_AGE_MIN)) or DEFAULT_STATE_MAX_AGE_MIN)
    )
    usable_limit_min = (
        float(usable_max_age_min)
        if usable_max_age_min is not None
        else float(
            os.environ.get("TRADING_DESK_STATE_USABLE_MAX_AGE_MIN", str(DEFAULT_STATE_USABLE_MAX_AGE_MIN))
            or DEFAULT_STATE_USABLE_MAX_AGE_MIN
        )
    )
    usable_limit_min = max(limit_min, usable_limit_min)

    root = data_dir if data_dir is not None else resolve_trading_desk_data_dir()
    obj: dict[str, Any] | None = None
    mtime: float | None = None
    source_kind = "disk"
    synced_dt: datetime | None = None

    if root is not None:
        obj, mtime = _read_json_cached(root / "state.json")
        if obj:
            synced_dt = _extract_state_synced_dt(obj)

    # Optional read-only HTTP fallback if local disk file is absent or stale beyond fresh limit
    eff_url = (state_url if state_url is not None else os.environ.get("TRADING_DESK_STATE_URL", "")).strip()
    local_age_min = (
        (cur.astimezone(timezone.utc) - synced_dt).total_seconds() / 60.0
        if synced_dt is not None
        else None
    )
    if eff_url and (obj is None or local_age_min is None or local_age_min > limit_min or local_age_min < -(DEFAULT_CLOCK_SKEW_TOL_SEC / 60.0)):
        remote_obj = _fetch_remote_state_cached(eff_url)
        if remote_obj:
            remote_dt = _extract_state_synced_dt(remote_obj)
            if remote_dt is not None and (synced_dt is None or remote_dt > synced_dt):
                obj = remote_obj
                synced_dt = remote_dt
                source_kind = "remote"

    file_mtime_utc = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat() if mtime is not None else None
    if not obj or synced_dt is None:
        return {
            "available": False,
            "fresh": False,
            "usable": False,
            "freshness_tier": "MISSING_EVENT_TS" if obj else "UNAVAILABLE",
            "file_mtime_utc": file_mtime_utc,
        }

    cur_utc = cur.astimezone(timezone.utc)
    raw_age_sec = (cur_utc - synced_dt).total_seconds()
    clock_skew_sec = round(-raw_age_sec, 1) if raw_age_sec < 0 else 0.0
    if raw_age_sec < -DEFAULT_CLOCK_SKEW_TOL_SEC:
        return {
            "available": True,
            "fresh": False,
            "usable": False,
            "freshness_tier": "FUTURE_TIMESTAMP_INVALID",
            "age_min": round(raw_age_sec / 60.0, 1),
            "clock_skew_sec": clock_skew_sec,
            "event_ts_utc": synced_dt.isoformat(),
            "file_mtime_utc": file_mtime_utc,
            "stale_reasons": ["FUTURE_EVENT_TIMESTAMP"],
        }

    age_min = max(0.0, raw_age_sec / 60.0)
    is_fresh = age_min <= limit_min
    is_usable = age_min <= usable_limit_min
    freshness_tier = "LIVE" if is_fresh else ("RECENT" if is_usable else "STALE")

    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    macro_reg = obj.get("macro_regime_signals") if isinstance(obj.get("macro_regime_signals"), dict) else None
    live_info = load_trading_desk_live_quotes(now_utc=cur, data_dir=root) if root is not None else {"fresh": False}

    brief_session = str(meta.get("brief_session") or _classify_et_brief_session(synced_dt)).upper()
    live_session = str(
        (live_info.get("market_session") if live_info.get("fresh") else "") or _classify_et_brief_session(cur_utc)
    ).upper()
    stale_reasons: list[str] = []
    breached_gates: list[dict[str, Any]] = []

    # Session transition guard: a PRE_MARKET brief MUST NOT remain LIVE once NYSE REGULAR/INTRADAY opens (09:30 ET)
    if brief_session == "PRE_MARKET" and live_session in {"REGULAR", "INTRADAY"}:
        is_fresh = False
        freshness_tier = "SESSION_STALE"
        stale_reasons.append("PREMARKET_BRIEF_IN_REGULAR_SESSION")

    # Structured watch_gates breach guard against fresh live quotes
    if live_info.get("fresh") and isinstance(live_info.get("quotes"), dict):
        breached_gates = _evaluate_watch_gates(meta.get("watch_gates"), live_info["quotes"])
        if breached_gates:
            is_fresh = False
            freshness_tier = "GATE_BREACHED"
            stale_reasons.append(f"WATCH_GATE_BREACHED({','.join(b['symbol'] for b in breached_gates)})")

    src_label = (
        "同机交易台共享研判（0额外DS消耗）"
        if source_kind == "disk"
        else "云端交易台只读共享（0额外DS消耗）"
    )
    return {
        "available": True,
        "fresh": is_fresh,
        "usable": is_usable,
        "freshness_tier": freshness_tier,
        "age_min": round(age_min, 1),
        "clock_skew_sec": clock_skew_sec,
        "event_ts_utc": synced_dt.isoformat(),
        "file_mtime_utc": file_mtime_utc,
        "brief_session": brief_session,
        "live_session": live_session,
        "stale_reasons": stale_reasons,
        "breached_gates": breached_gates,
        "evidence_group": "TRADING_DESK_SHARED_BRIEF",
        "source_batch_id": str((obj.get("build_meta") or {}).get("data_batch_id") or (obj.get("evolution") or {}).get("publish_batch_id") or ""),
        "synced_at_cn": synced_dt.astimezone(TZ_CN).strftime("%m-%d %H:%M UTC+8"),
        "updated_at": str(meta.get("updated_at") or meta.get("updated_at_short") or ""),
        "updated_at_short": str(meta.get("updated_at_short") or ""),
        "badge": _sanitize_bridge_text(meta.get("badge")),
        "headline": _sanitize_bridge_text(meta.get("headline")),
        "plain_guide": _sanitize_bridge_text(meta.get("plain_guide")),
        "regime": _sanitize_bridge_text(meta.get("regime")),
        "stance": _sanitize_bridge_text(meta.get("stance")),
        "next_gate": _sanitize_bridge_text(meta.get("next_gate")) if is_fresh else "",
        "raw_next_gate": _sanitize_bridge_text(meta.get("next_gate")),
        "market_brief": _sanitize_bridge_text(meta.get("market_brief")),
        "vix_note": _sanitize_bridge_text(meta.get("vix_note")),
        "tnx_note": _sanitize_bridge_text(meta.get("tnx_note")),
        "btc_note": _sanitize_bridge_text(meta.get("btc_note")),
        "overseas_watch": _sanitize_bridge_text(obj.get("overseas_watch")),
        "market_session": live_info.get("market_session") if live_info.get("fresh") else "",
        "macro_regime_signals": macro_reg if is_fresh else None,
        "source_kind": source_kind,
        "source_label": src_label,
    }


def load_trading_desk_live_quotes(
    *,
    now_utc: datetime | None = None,
    max_age_min: float = DEFAULT_LIVE_MAX_AGE_MIN,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Read Trading Desk's latest live.json quotes (includes 23H night session, futures & Asia/EU chips)."""
    if os.environ.get("SCOUT_BRIDGE_DISABLED") == "1" and data_dir is None:
        return {"available": False, "fresh": False, "quotes": {}}

    root = data_dir if data_dir is not None else resolve_trading_desk_data_dir()
    if root is None:
        return {"available": False, "fresh": False, "quotes": {}}

    live_path = root / "live.json"
    obj, mtime = _read_json_cached(live_path)
    if not obj:
        return {"available": False, "fresh": False, "quotes": {}}

    cur = now_utc or datetime.now(timezone.utc)
    file_mtime_utc = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat() if mtime is not None else None
    upd_dt = parse_timestamp_utc(obj.get("updatedAt"))
    if upd_dt is None:
        return {
            "available": False,
            "fresh": False,
            "freshness_tier": "MISSING_EVENT_TS",
            "file_mtime_utc": file_mtime_utc,
            "quotes": {},
        }

    raw_age_sec = (cur.astimezone(timezone.utc) - upd_dt).total_seconds()
    clock_skew_sec = round(-raw_age_sec, 1) if raw_age_sec < 0 else 0.0
    if raw_age_sec < -DEFAULT_CLOCK_SKEW_TOL_SEC:
        return {
            "available": True,
            "fresh": False,
            "freshness_tier": "FUTURE_TIMESTAMP_INVALID",
            "age_min": round(raw_age_sec / 60.0, 1),
            "clock_skew_sec": clock_skew_sec,
            "updated_at": str(obj.get("updatedAt") or ""),
            "file_mtime_utc": file_mtime_utc,
            "quotes": {},
        }

    age_min = max(0.0, raw_age_sec / 60.0)
    is_fresh = age_min <= max_age_min
    q_map: dict[str, dict[str, Any]] = {}
    for row in obj.get("quotes") or []:
        if isinstance(row, dict) and row.get("sym"):
            q_map[str(row["sym"]).upper()] = row
    return {
        "available": True,
        "fresh": is_fresh,
        "freshness_tier": "LIVE" if is_fresh else "STALE",
        "age_min": round(age_min, 1),
        "clock_skew_sec": clock_skew_sec,
        "updated_at": str(obj.get("updatedAt") or ""),
        "updated_at_et": str(obj.get("updatedAtEt") or ""),
        "file_mtime_utc": file_mtime_utc,
        "market_session": str(obj.get("marketSession") or ""),
        "quotes": q_map,
    }


def load_trading_desk_breaking_news(
    *,
    max_age_hours: float = 8.0,
    limit: int = 12,
    now_utc: datetime | None = None,
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return recent breaking news headlines from co-located Trading Desk news.json (zero API cost)."""
    if os.environ.get("SCOUT_BRIDGE_DISABLED") == "1" and data_dir is None:
        return []

    root = data_dir if data_dir is not None else resolve_trading_desk_data_dir()
    if root is None:
        return []

    news_path = root / "news.json"
    obj, _mtime = _read_json_cached(news_path)
    if not obj:
        return []

    cur = now_utc or datetime.now(timezone.utc)
    out: list[dict[str, Any]] = []
    for item in obj.get("items") or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        pub_raw = item.get("pubDate") or item.get("published_at") or ""
        rec_tag, age_min, _ = format_news_recency_tag(pub_raw, now_utc=cur)
        if age_min is not None and age_min > max_age_hours * 60.0:
            continue
        out.append(
            {
                "title": title,
                "summary": str(item.get("summary") or "").strip()[:140],
                "tag": str(item.get("tag") or "市场快讯"),
                "source": str(item.get("source") or "交易台电报"),
                "pub_date": str(pub_raw),
                "link": str(item.get("link") or ""),
                "age_min": age_min,
                "recency_tag": rec_tag,
            }
        )
    out.sort(key=lambda x: (x["age_min"] is None, x["age_min"] if x["age_min"] is not None else 99999.0))
    return out[:limit]


DEFAULT_CROSS_DESK_LOCK_PATH = Path("/run/stock-vps-lock/heavy-scan.lock")
DEFAULT_SCOUT_US_BRIDGE_PATH = Path("/opt/stock-scout-desk/data/scout_us_bridge.json")
_US_BRIDGE_SYM_RE = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_BRIDGE_BLOCKED_ACTIONS = frozenset({"AVOID_EXIT", "NO_BUY", "HOLD_TRIM"})
_BRIDGE_BLOCKED_EXT_CODES = frozenset(
    {"EXT_GAP_BELOW_STOP", "EXT_TRADING_HALTED", "EXT_CLOCK_SKEW_QUARANTINE"}
)


def _resolve_cross_desk_lock_path(lock_file: str | Path | None = None) -> Path:
    if lock_file is not None:
        return Path(lock_file)
    env_p = os.environ.get("STOCK_VPS_HEAVY_SCAN_LOCK", "").strip()
    return Path(env_p) if env_p else DEFAULT_CROSS_DESK_LOCK_PATH


def _open_cross_desk_lock_fd(lpath: Path) -> int:
    """Open shared cross-service lock without touching process-global umask (safe under fs.protected_regular=2)."""
    lpath.parent.mkdir(parents=True, exist_ok=True)
    try:
        return os.open(str(lpath), os.O_RDWR)
    except FileNotFoundError:
        fd = os.open(str(lpath), os.O_CREAT | os.O_RDWR, 0o660)
        try:
            os.chmod(lpath, 0o660)
        except OSError:
            pass
        return fd
    except PermissionError:
        return os.open(str(lpath), os.O_RDONLY)


@contextmanager
def cross_desk_heavy_scan_lock(
    lock_file: str | Path | None = None,
    *,
    timeout_sec: float = 45.0,
    poll_interval_sec: float = 0.25,
) -> Iterator[bool]:
    """Best-effort cross-desk heavy-scan stagger lock shared with stock-trading-desk via /run/stock-vps-lock."""
    if os.name == "nt":
        yield True
        return
    lpath = _resolve_cross_desk_lock_path(lock_file)
    fd: int | None = None
    acquired = False
    try:
        import fcntl  # type: ignore[import-not-found]

        fd = _open_cross_desk_lock_fd(lpath)
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    logger.warning("Cross-desk heavy scan lock %s busy after %.1fs; proceeding", lpath, timeout_sec)
                    break
                time.sleep(poll_interval_sec)
    except Exception as exc:
        logger.warning("Cross-desk heavy scan lock %s unavailable (%s); proceeding", lpath, exc)
    try:
        yield acquired
    finally:
        if fd is not None:
            if acquired:
                try:
                    import fcntl  # type: ignore[import-not-found]

                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass


def _compact_valuation_tag(raw: Any, max_len: int = 48) -> str:
    """Compact valuation tag on '/' clause boundaries so it never chops mid-word."""
    text = str(raw or "").strip()
    if not text or len(text) <= max_len:
        return text
    if "(" in text and text.endswith(")"):
        head, _, inner_raw = text.partition("(")
        head = head.strip()
        parts = [p.strip() for p in inner_raw[:-1].split("/") if p.strip()]
        kept: list[str] = []
        for part in parts:
            cand = f"{head} ({' / '.join([*kept, part])})"
            if len(cand) <= max_len:
                kept.append(part)
            else:
                break
        if kept:
            return f"{head} ({' / '.join(kept)})"
        return head[:max_len]
    cut = text[:max_len]
    for sep in (" / ", " · ", "，", " "):
        idx = cut.rfind(sep)
        if idx >= max_len // 2:
            return cut[:idx].rstrip(" /·，")
    return cut.rstrip(" /·，+-(")


def export_scout_us_bridge(
    snapshot: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    max_picks: int = 5,
) -> Path | None:
    """Atomically publish top vetted US Scout picks (max 5) for read-only Trading Desk ingestion.

    Strictly filters out avoid/veto/stop-breached names, writes via unique temp file + os.replace,
    and chmods 0o644 so co-located `stockdesk` can read without touching Scout Desk internals.
    """
    if not isinstance(snapshot, dict) or str(snapshot.get("market") or "").upper() != "US":
        return None

    env_out = os.environ.get("SCOUT_US_BRIDGE_OUT_PATH", "").strip()
    if out_path is not None:
        target = Path(out_path)
    elif env_out:
        target = Path(env_out)
    else:
        local_data = Path(__file__).resolve().parent.parent / "data" / "scout_us_bridge.json"
        target = DEFAULT_SCOUT_US_BRIDGE_PATH if DEFAULT_SCOUT_US_BRIDGE_PATH.parent.is_dir() else local_data

    cap = max(1, min(8, int(max_picks)))
    pool: list[dict[str, Any]] = []
    for key in ("top_picks", "tech_top_picks", "bottom_ignition_picks"):
        arr = snapshot.get(key)
        if isinstance(arr, list):
            for it in arr:
                if isinstance(it, dict):
                    pool.append(it)

    qualified: list[tuple[tuple[float, float], dict[str, Any]]] = []
    seen_syms: set[str] = set()
    for it in pool:
        sym = str(it.get("symbol") or "").strip().upper()
        if not sym or sym in seen_syms or not _US_BRIDGE_SYM_RE.fullmatch(sym):
            continue
        act = str(it.get("action") or "").strip().upper()
        cat = str(it.get("category") or "").strip().lower()
        tier = str(it.get("conviction_tier") or "").strip().upper()
        veto = it.get("veto") if isinstance(it.get("veto"), dict) else {}
        eg = it.get("extended_guard") if isinstance(it.get("extended_guard"), dict) else {}
        eg_code = str(eg.get("code") or "").strip().upper()
        if act in _BRIDGE_BLOCKED_ACTIONS or cat == "avoid" or tier not in {"A", "B"}:
            continue
        if veto.get("ice_veto") or veto.get("hard_veto"):
            continue
        if eg_code in _BRIDGE_BLOCKED_EXT_CODES:
            continue
        seen_syms.add(sym)
        conv_sc = float(it.get("conviction_score") or 0.0)
        fus_sc = float(it.get("fusion_score") or 0.0)
        role_raw = str(it.get("category_label") or it.get("action_short") or "筛选台右侧精选").strip()
        role_lbl = f"筛选台·{role_raw}" if not role_raw.startswith("筛选台") else role_raw
        thesis = str(
            it.get("catalyst_note")
            or it.get("buyer_catalyst")
            or it.get("short_call")
            or it.get("action_plan")
            or it.get("summary")
            or ""
        ).strip()[:140]
        val_tag = _compact_valuation_tag(it.get("valuation_tag"), max_len=48)
        qualified.append(
            (
                (conv_sc, fus_sc),
                {
                    "symbol": sym,
                    "role_label": role_lbl[:28],
                    "catalyst_thesis": thesis,
                    "valuation_tag": val_tag,
                    "conviction_tier": tier,
                    "conviction_score": round(conv_sc, 1),
                },
            )
        )

    qualified.sort(key=lambda pair: pair[0], reverse=True)
    picks_out = [row for _, row in qualified[:cap]]
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "stock-scout-desk",
        "market_date": str(snapshot.get("date") or "")[:10],
        "picks": picks_out,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
        try:
            os.chmod(target, 0o644)
        except OSError:
            pass
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target
