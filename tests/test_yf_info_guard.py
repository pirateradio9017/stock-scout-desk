"""Unit tests for backend/yf_info_guard.py (Yahoo 401 Invalid Crumb circuit breaker)."""

from __future__ import annotations

import logging
import sys
import types

import pytest

from backend import yf_info_guard


def _install_fake_yfinance(monkeypatch: pytest.MonkeyPatch, ticker_factory):
    mod = types.ModuleType("yfinance")
    mod.Ticker = ticker_factory  # type: ignore[attr-defined]
    mod.set_tz_cache_location = lambda _path: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "yfinance", mod)


def test_yf_info_guard_passes_through_healthy_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    yf_info_guard.reset_yf_info_guard()
    calls: list[str] = []

    class _FakeTicker:
        def __init__(self, sym: str) -> None:
            calls.append(sym)
            self.info = {"forwardPE": 28.5, "trailingPE": 34.0, "marketCap": 1_000_000_000}

    _install_fake_yfinance(monkeypatch, _FakeTicker)
    info = yf_info_guard.safe_yf_ticker_info("NVDA")
    assert info["forwardPE"] == 28.5
    assert calls == ["NVDA"]
    assert yf_info_guard.get_yf_info_guard_status()["tripped"] is False


def test_yf_info_guard_trips_on_logged_401_invalid_crumb_and_short_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    yf_info_guard.reset_yf_info_guard()
    calls: list[str] = []

    class _FakeTicker401:
        def __init__(self, sym: str) -> None:
            calls.append(sym)

        @property
        def info(self) -> dict:
            logging.getLogger("yfinance").error(
                'HTTP Error 401: {"finance":{"result":null,"error":{"code":"Unauthorized","description":"Invalid Crumb"}}}'
            )
            return {}

    _install_fake_yfinance(monkeypatch, _FakeTicker401)
    first = yf_info_guard.safe_yf_ticker_info("AVGO", cooldown_sec=600.0)
    assert first == {}
    assert calls == ["AVGO"]
    status = yf_info_guard.get_yf_info_guard_status()
    assert status["tripped"] is True
    assert status["trip_count"] == 1
    assert "Invalid Crumb" in status["last_reason"]

    # Subsequent calls during cooldown must NOT invoke yfinance at all
    second = yf_info_guard.safe_yf_ticker_info("MSFT", cooldown_sec=600.0)
    assert second == {}
    assert calls == ["AVGO"]
    yf_info_guard.reset_yf_info_guard()


def test_yf_info_guard_trips_on_exception_and_recovers_after_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    yf_info_guard.reset_yf_info_guard()
    now = [1000.0]
    monkeypatch.setattr(yf_info_guard.time, "monotonic", lambda: now[0])

    mode = ["fail"]
    calls: list[str] = []

    class _FakeTickerSwitch:
        def __init__(self, sym: str) -> None:
            calls.append(sym)

        @property
        def info(self) -> dict:
            if mode[0] == "fail":
                raise RuntimeError("HTTP Error 401: Unauthorized")
            return {"forwardPE": 21.0, "trailingPE": 25.0, "marketCap": 500_000_000}

    _install_fake_yfinance(monkeypatch, _FakeTickerSwitch)
    assert yf_info_guard.safe_yf_ticker_info("AMD", cooldown_sec=60.0) == {}
    assert calls == ["AMD"]

    # Still within 60s cooldown -> skipped
    now[0] = 1030.0
    assert yf_info_guard.safe_yf_ticker_info("AMD", cooldown_sec=60.0) == {}
    assert calls == ["AMD"]

    # After cooldown -> retries and succeeds cleanly
    now[0] = 1061.0
    mode[0] = "ok"
    recovered = yf_info_guard.safe_yf_ticker_info("AMD", cooldown_sec=60.0)
    assert recovered["forwardPE"] == 21.0
    assert calls == ["AMD", "AMD"]
    yf_info_guard.reset_yf_info_guard()


def test_yf_info_guard_single_flight_dedups_concurrent_same_symbol(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    yf_info_guard.reset_yf_info_guard()
    calls: list[str] = []
    entered = threading.Event()
    release = threading.Event()

    class _SlowTicker:
        def __init__(self, sym: str) -> None:
            calls.append(sym)

        @property
        def info(self) -> dict:
            entered.set()
            release.wait(timeout=2.0)
            return {"forwardPE": 31.2, "trailingPE": 40.0}

    _install_fake_yfinance(monkeypatch, _SlowTicker)

    results: list[dict] = []

    def _worker() -> None:
        results.append(yf_info_guard.safe_yf_ticker_info("SPOT"))

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    assert entered.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert calls == ["SPOT"], f"Expected single-flight 1 call, got {calls}"
    assert len(results) == 2
    assert results[0]["forwardPE"] == 31.2 and results[1]["forwardPE"] == 31.2
    assert results[0] is not results[1]
    yf_info_guard.reset_yf_info_guard()
