"""Thread-safe yfinance `.info` wrapper with 401/Invalid-Crumb circuit breaker.

On cloud VPS IPs, Yahoo Finance's `quoteSummary` endpoint (backing `yf.Ticker(sym).info`)
frequently returns `HTTP 401 Invalid Crumb` or `User is unable to access this feature`.
Because `yfinance` swallows the HTTP error internally, logs it to stderr, and returns `{}`,
unbounded per-symbol calls repeatedly stall on 401s and flood systemd journals.

This helper:
1. Configures yfinance's tz cache into a writable temp directory (safe under ProtectHome).
2. Detects Yahoo 401 / Invalid Crumb / unauthorized responses via both exceptions and
   scoped `yfinance` log inspection.
3. Trips a process-wide cooldown (default 15 minutes) so subsequent calls fail fast
   with zero extra Yahoo quoteSummary requests while preserving normal local behavior.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from typing import Any

DEFAULT_CRUMB_COOLDOWN_SEC = 900.0
_CRUMB_ERROR_MARKERS = (
    "invalid crumb",
    "http error 401",
    "unauthorized",
    "unable to access this feature",
    "too many requests",
    "429",
)

_LOCK = threading.Lock()
_CACHE_CONFIGURED = False
_COOLDOWN_UNTIL_MONO = 0.0
_TRIP_COUNT = 0
_LAST_REASON = ""


class _InflightCall:
    __slots__ = ("event", "result")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: dict[str, Any] = {}


_INFLIGHT: dict[str, _InflightCall] = {}


class _CrumbErrorCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.matched_reason: str | None = None

    def emit(self, record: logging.LogRecord) -> None:
        if self.matched_reason is not None:
            return
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        lower = msg.lower()
        for marker in _CRUMB_ERROR_MARKERS:
            if marker in lower:
                self.matched_reason = msg[:160]
                return


def _ensure_yf_cache_dir(yf_mod: Any) -> None:
    global _CACHE_CONFIGURED
    if _CACHE_CONFIGURED:
        return
    try:
        cache_dir = os.path.join(tempfile.gettempdir(), "py-yfinance-scout")
        os.makedirs(cache_dir, exist_ok=True)
        if hasattr(yf_mod, "set_tz_cache_location"):
            yf_mod.set_tz_cache_location(cache_dir)
        _CACHE_CONFIGURED = True
    except Exception:
        pass


def _is_crumb_error_text(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in _CRUMB_ERROR_MARKERS)


def reset_yf_info_guard() -> None:
    """Reset circuit breaker state (intended for unit tests)."""
    global _COOLDOWN_UNTIL_MONO, _TRIP_COUNT, _LAST_REASON
    with _LOCK:
        _COOLDOWN_UNTIL_MONO = 0.0
        _TRIP_COUNT = 0
        _LAST_REASON = ""
        _INFLIGHT.clear()


def get_yf_info_guard_status(*, now_mono: float | None = None) -> dict[str, Any]:
    now = time.monotonic() if now_mono is None else float(now_mono)
    with _LOCK:
        rem = max(0.0, _COOLDOWN_UNTIL_MONO - now)
        return {
            "tripped": rem > 0.0,
            "remaining_sec": round(rem, 1),
            "trip_count": _TRIP_COUNT,
            "last_reason": _LAST_REASON,
        }


def _trip_breaker(reason: str, *, cooldown_sec: float, now_mono: float) -> None:
    global _COOLDOWN_UNTIL_MONO, _TRIP_COUNT, _LAST_REASON
    with _LOCK:
        was_active = _COOLDOWN_UNTIL_MONO > now_mono
        _COOLDOWN_UNTIL_MONO = max(_COOLDOWN_UNTIL_MONO, now_mono + max(1.0, float(cooldown_sec)))
        _TRIP_COUNT += 1
        _LAST_REASON = reason[:160]
    if not was_active:
        print(
            f"[ScoutDesk] yfinance `.info` circuit breaker tripped ({int(cooldown_sec)}s cooldown): {reason[:120]}",
            flush=True,
        )


def safe_yf_ticker_info(
    symbol: str,
    *,
    cooldown_sec: float = DEFAULT_CRUMB_COOLDOWN_SEC,
) -> dict[str, Any]:
    """Fetch `yf.Ticker(symbol).info` safely with automatic 401/Invalid-Crumb cooldown and single-flight dedup."""
    sym_key = str(symbol or "").strip().upper()
    now = time.monotonic()
    leader = False
    flight: _InflightCall | None = None
    with _LOCK:
        if _COOLDOWN_UNTIL_MONO > now:
            return {}
        existing = _INFLIGHT.get(sym_key)
        if existing is not None:
            flight = existing
        else:
            flight = _InflightCall()
            _INFLIGHT[sym_key] = flight
            leader = True

    if not leader:
        flight.event.wait(timeout=15.0)
        return dict(flight.result)

    info: dict[str, Any] = {}
    try:
        try:
            import yfinance as yf
        except Exception:
            return {}

        _ensure_yf_cache_dir(yf)
        yf_logger = logging.getLogger("yfinance")
        capture = _CrumbErrorCapture()
        yf_logger.addHandler(capture)
        try:
            raw = yf.Ticker(symbol).info
            info = raw if isinstance(raw, dict) else {}
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if _is_crumb_error_text(msg) or capture.matched_reason:
                _trip_breaker(capture.matched_reason or msg, cooldown_sec=cooldown_sec, now_mono=time.monotonic())
            info = {}
            return {}
        finally:
            try:
                yf_logger.removeHandler(capture)
            except Exception:
                pass

        if capture.matched_reason:
            _trip_breaker(capture.matched_reason, cooldown_sec=cooldown_sec, now_mono=time.monotonic())
            # Treat crumb-rejected partial/placeholder dicts as unusable
            if len(info) <= 2:
                info = {}
                return {}

        return dict(info)
    finally:
        flight.result = dict(info) if isinstance(info, dict) else {}
        flight.event.set()
        with _LOCK:
            if _INFLIGHT.get(sym_key) is flight:
                _INFLIGHT.pop(sym_key, None)
