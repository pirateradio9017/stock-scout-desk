"""Deterministic Contract, Non-Repainting & End-to-End SPA Wiring Tests for `backend.strategy_pods`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.strategy_pods import (
    ExitContract,
    PodSignal,
    SymbolMeta,
    adapt_to_scout_ssot_payload,
    compute_sector_rrg_snapshot,
    eval_cn_etf_squeeze_flow,
    eval_cn_leader_first_yin,
    eval_cn_lock_left_peak,
    eval_us_connors_mr,
    eval_us_pead_avwap,
    eval_us_vcp_pivot,
    evaluate_and_attach_pod_contract,
    evaluate_symbol_pods,
    extract_ohlcv_arrays,
    route_orthogonal_pods,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_df(o: np.ndarray, h: np.ndarray, low_arr: np.ndarray, c: np.ndarray, v: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"open": o, "high": h, "low": low_arr, "close": c, "volume": v})


def _build_us_pead_fixture() -> pd.DataFrame:
    n = 90
    c = np.linspace(95.0, 100.0, n)
    o = c - 0.3
    h = c + 0.6
    low_arr = c - 0.6
    v = np.full(n, 1_000_000.0)

    t0 = n - 6
    prev_c = c[t0 - 1]
    o[t0] = prev_c * 1.055
    c[t0] = prev_c * 1.095
    low_arr[t0] = prev_c * 1.045
    h[t0] = prev_c * 1.100
    v[t0] = 4_200_000.0

    flag_closes = [109.2, 108.9, 108.6, 108.4, 108.7]
    for idx, fc in enumerate(flag_closes, start=t0 + 1):
        c[idx] = fc
        o[idx] = fc - 0.15
        h[idx] = fc + 0.35
        low_arr[idx] = fc - 0.35
        v[idx] = 1_100_000.0
    return _make_df(o, h, low_arr, c, v)


def _build_us_vcp_fixture() -> pd.DataFrame:
    n = 240
    base_trend = np.linspace(50.0, 100.0, 180)
    w1 = 100.0 - 9.0 * (1.0 - np.cos(np.linspace(0, 2 * np.pi, 20)))
    w2 = 100.0 - 4.5 * (1.0 - np.cos(np.linspace(0, 2 * np.pi, 20)))
    w3 = 100.0 - 2.0 * (1.0 - np.cos(np.linspace(0, 2 * np.pi, 20)))
    c = np.concatenate([base_trend, w1, w2, w3])
    o = c - 0.2
    h = c + 0.4
    low_arr = c - 0.4
    v = np.full(n, 800_000.0)

    for i in range(n - 11, n - 1):
        if i % 2 == 0:
            c[i] = 98.8
            c[i - 1] = 99.1
            v[i] = 650_000.0
        else:
            c[i] = 99.2
            v[i] = 600_000.0
        o[i] = c[i]
        h[i] = c[i] + 0.3
        low_arr[i] = c[i] - 0.3

    o[-1] = 98.9
    low_arr[-1] = 98.7
    c[-1] = 100.2
    h[-1] = 100.4
    v[-1] = 1_350_000.0
    return _make_df(o, h, low_arr, c, v)


def _build_cn_first_yin_fixture() -> pd.DataFrame:
    n = 80
    c = np.linspace(45.0, 50.0, n)
    o = c - 0.2
    h = c + 0.4
    low_arr = c - 0.4
    v = np.full(n, 2_000_000.0)

    t0 = n - 2
    prev_c = c[t0 - 1]
    o[t0] = prev_c * 1.01
    c[t0] = prev_c * 1.085
    low_arr[t0] = prev_c * 1.005
    h[t0] = prev_c * 1.092
    v[t0] = 5_200_000.0

    o[-1] = prev_c * 1.080
    h[-1] = prev_c * 1.086
    low_arr[-1] = prev_c * 1.048
    c[-1] = prev_c * 1.062
    v[-1] = 2_700_000.0
    return _make_df(o, h, low_arr, c, v)


def test_us_pead_avwap_fires_and_rejects_utad() -> None:
    df = _build_us_pead_fixture()
    meta = SymbolMeta(symbol="NVDA", market="US", sector="TECH", rs_pct_rank=92.0, has_recent_catalyst=True)
    sig = eval_us_pead_avwap(*extract_ohlcv_arrays(df), meta)
    assert sig is not None
    assert sig.pod_id == "US_PEAD_AVWAP"
    assert sig.exit_contract.stop_price < sig.buy_zone_low

    df_utad = df.copy()
    df_utad.loc[len(df_utad) - 1, ["open", "high", "low", "close", "volume"]] = [110.5, 115.0, 108.3, 108.5, 5_000_000.0]
    assert eval_us_pead_avwap(*extract_ohlcv_arrays(df_utad), meta) is None


def test_us_vcp_pivot_fires_and_checks_down_volume() -> None:
    df = _build_us_vcp_fixture()
    meta = SymbolMeta(symbol="CRDO", market="US", sector="TECH", rs_pct_rank=90.0)
    sig = eval_us_vcp_pivot(*extract_ohlcv_arrays(df), meta)
    assert sig is not None
    assert sig.pod_id == "US_VCP_PIVOT"
    assert sig.in_buy_zone is True

    df_weak = df.copy()
    df_weak.loc[len(df) - 5, "close"] = 98.0
    df_weak.loc[len(df) - 6, "close"] = 99.5
    df_weak.loc[len(df) - 5, "volume"] = 2_000_000.0
    assert eval_us_vcp_pivot(*extract_ohlcv_arrays(df_weak), meta) is None


def test_us_connors_mr_enforces_ma200_uptrend_gate() -> None:
    n = 220
    c = np.linspace(100.0, 150.0, n)
    c[-4:] = [146.0, 142.0, 138.5, 135.5]
    df = _make_df(c + 0.8, c + 1.3, c - 0.4, c, np.full(n, 5_000_000.0))

    etf_meta = SymbolMeta(symbol="QQQ", market="US", sector="BROAD_ETF", is_etf=True, liquidity_pct_rank=99.0)
    sig = eval_us_connors_mr(*extract_ohlcv_arrays(df), etf_meta)
    assert sig is not None
    assert sig.exit_contract.max_hold_days == 7

    c_down = np.linspace(150.0, 90.0, n)
    c_down[-4:] = [88.0, 85.0, 82.0, 79.0]
    df_down = _make_df(c_down + 0.5, c_down + 1.0, c_down - 0.5, c_down, np.full(n, 5_000_000.0))
    stock_meta = SymbolMeta(symbol="WEAK", market="US", sector="RETAIL", is_etf=False, liquidity_pct_rank=95.0)
    assert eval_us_connors_mr(*extract_ohlcv_arrays(df_down), stock_meta) is None


def test_cn_leader_first_yin_and_crowding_circuit_breaker() -> None:
    df = _build_cn_first_yin_fixture()
    meta = SymbolMeta(
        symbol="603019.SH",
        market="CN",
        sector="AI_COMPUTE",
        rs_pct_rank=91.0,
        liquidity_pct_rank=96.0,
        sector_rrg_quadrant="IMPROVING_CROSS",
        sector_turnover_pct_rank=76.0,
    )
    sig = eval_cn_leader_first_yin(*extract_ohlcv_arrays(df), meta)
    assert sig is not None
    assert sig.tactical_tag == "主线中军首阴"

    crowded_meta = SymbolMeta(**{**meta.__dict__, "sector_turnover_pct_rank": 95.5})
    assert eval_cn_leader_first_yin(*extract_ohlcv_arrays(df), crowded_meta) is None


def test_cn_etf_squeeze_flow_overseas_obv_fallback_and_iopv_guard() -> None:
    n = 140
    t = np.arange(n, dtype=np.float64)
    c = 2.00 + 0.14 * np.sin(t * 0.35)
    for idx in range(n - 22, n - 1):
        step = 0.004 if idx % 2 == 0 else -0.0025
        c[idx] = 2.00 + (idx - (n - 22)) * 0.0005 + step
    o = c - 0.002
    h = c + 0.006
    low_arr = c - 0.006
    v = np.full(n, 10_000_000.0)
    for idx in range(n - 18, n - 1):
        v[idx] = 14_000_000.0 if c[idx] > c[idx - 1] else 7_000_000.0
    c[-1], o[-1], h[-1], low_arr[-1], v[-1] = 2.035, 2.008, 2.038, 2.005, 18_500_000.0
    df = _make_df(o, h, low_arr, c, v)

    meta_fb = SymbolMeta(symbol="512480.SH", market="CN", sector="SEMICON", is_etf=True, rs_pct_rank=80.0, iopv_premium_pct=0.25)
    sig = eval_cn_etf_squeeze_flow(*extract_ohlcv_arrays(df), meta_fb)
    assert sig is not None
    assert sig.diagnostics["flow_mode"] == "OBV_ACCUMULATION_FALLBACK"

    meta_prem = SymbolMeta(**{**meta_fb.__dict__, "iopv_premium_pct": 2.4})
    assert eval_cn_etf_squeeze_flow(*extract_ohlcv_arrays(df), meta_prem) is None


def test_cn_lock_left_peak_fires_on_shrunk_volume_reclaim() -> None:
    n = 120
    c = np.full(n, 20.0)
    c[:56] = np.linspace(19.0, 24.6, 56)
    c[56:85] = np.linspace(24.0, 21.0, 29)
    c[85:] = np.linspace(21.2, 25.1, 35)
    o, h, low_arr = c - 0.15, c + 0.25, c - 0.25
    h[55] = 25.0
    v = np.full(n, 2_200_000.0)
    v[53:58] = 6_000_000.0
    for idx in range(n - 5, n):
        low_arr[idx], h[idx], o[idx], v[idx] = c[idx] - 0.45, c[idx] + 0.08, c[idx] - 0.25, 3_300_000.0

    df = _make_df(o, h, low_arr, c, v)
    meta = SymbolMeta(symbol="002371.SZ", market="CN", sector="SEMICON", rs_pct_rank=88.0)
    sig = eval_cn_lock_left_peak(*extract_ohlcv_arrays(df), meta)
    assert sig is not None
    assert sig.tactical_tag == "缩量锁仓过左峰"


@pytest.mark.parametrize("builder_fn,meta", [
    (_build_us_pead_fixture, SymbolMeta(symbol="NVDA", market="US", sector="TECH", rs_pct_rank=92.0)),
    (_build_us_vcp_fixture, SymbolMeta(symbol="CRDO", market="US", sector="TECH", rs_pct_rank=90.0)),
    (_build_cn_first_yin_fixture, SymbolMeta(
        symbol="603019.SH", market="CN", sector="AI_COMPUTE", rs_pct_rank=91.0, liquidity_pct_rank=96.0
    )),
])
def test_strict_causal_prefix_invariance_zero_repainting(builder_fn, meta: SymbolMeta) -> None:
    df_t = builder_fn()
    sigs_at_t = evaluate_symbol_pods(df_t, meta)
    assert len(sigs_at_t) >= 1

    crash_rows = pd.DataFrame({
        "open": np.linspace(90.0, 50.0, 8),
        "high": np.linspace(91.0, 51.0, 8),
        "low": np.linspace(82.0, 44.0, 8),
        "close": np.linspace(83.0, 45.0, 8),
        "volume": np.full(8, 25_000_000.0),
    })
    df_with_future = pd.concat([df_t, crash_rows], ignore_index=True)
    assert sigs_at_t == evaluate_symbol_pods(df_with_future.iloc[: len(df_t)], meta)


def test_sector_rrg_identifies_leading_vs_lagging() -> None:
    n = 70
    bench = np.linspace(100.0, 108.0, n)
    snap = compute_sector_rrg_snapshot(
        {"SEMICON": np.linspace(100.0, 128.0, n), "COAL": np.linspace(100.0, 92.0, n)},
        bench,
    )
    assert snap["SEMICON"][0] in ("LEADING", "IMPROVING_CROSS")
    assert snap["COAL"][0] == "LAGGING"


def test_production_ssot_hook_normalizes_unit_ranks_and_spa_renders_contracts() -> None:
    """Proves unit [0..1] ranks from `regime_router` / `universe_pool` wire into `strategy_pod` & SPA UI."""
    df_cn = _build_cn_first_yin_fixture()
    ev_item = {
        "symbol": "603019.SH",
        "asset_class": "equity",
        "cluster": "CN_AI",
        "full_universe_rs_pct_rank": 0.91,  # [0..1] production scale!
        "liquidity_pct_rank": 0.95,         # [0..1] production scale!
        "rrg": {"quadrant": "LEADING", "rs_ratio": 102.4, "rs_momentum": 101.2},
        "sector_crowding_pct": 74.0,
    }
    merged = evaluate_and_attach_pod_contract(ev_item, df_cn, market="CN")
    assert merged is not None
    sp = ev_item["strategy_pod"]
    assert sp["pod_id"] == "CN_LEADER_FIRST_YIN"
    assert sp["tactical_tag"] == "主线中军首阴"
    assert sp["exit_contract"]["max_hold_days"] == 12
    assert ev_item["quant_signals"]["pod_id"] == "CN_LEADER_FIRST_YIN"

    # Verify frontend SPA contains tactical pill, exit contract box, single-stock banner, and strategy filter hooks
    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    for required_token in (
        "pod-tactical-pill",
        "pod-contract-box",
        "single-pod-bar",
        "专属退场契约",
        'key: "pod_hit"',
        "x.strategy_pod",
    ):
        assert required_token in html, f"Missing frontend rendering token: {required_token}"


def test_router_enforces_sector_cap_across_etf_and_stocks_and_merges_resonance() -> None:
    def _sig(sym: str, sec: str, pid: str, tag: str, trk: str, sc: float, etf: bool = False) -> PodSignal:
        return PodSignal(
            symbol=sym, market="CN", sector=sec, is_etf=etf, pod_id=pid, pod_ids=(pid,),
            tactical_tag=tag, track=trk, pod_score=sc, last_close=50.0,  # type: ignore[arg-type]
            buy_zone_low=49.0, buy_zone_high=51.0, chase_allowed=False,
            exit_contract=ExitContract(47.5, "stop", "target", 15), diagnostics={},
        )

    signals = [
        _sig("512480.SH", "SEMICON", "CN_ETF_SQUEEZE_FLOW", "ETF潜伏挤压", "ETF_CORE", 91.0, etf=True),
        _sig("688981.SH", "SEMICON", "CN_LEADER_FIRST_YIN", "主线中军首阴", "OFFENSIVE", 89.0),
        _sig("002371.SZ", "SEMICON", "CN_LEADER_FIRST_YIN", "主线中军首阴", "OFFENSIVE", 86.0),
        _sig("002371.SZ", "SEMICON", "CN_LOCK_LEFT_PEAK", "缩量锁仓过左峰", "OFFENSIVE", 84.0),
        _sig("688012.SH", "SEMICON", "CN_LOCK_LEFT_PEAK", "缩量锁仓过左峰", "OFFENSIVE", 88.0),
        _sig("300308.SZ", "AI_COMPUTE", "CN_LEADER_FIRST_YIN", "主线中军首阴", "OFFENSIVE", 97.0),
        _sig("510300.SH", "BROAD_ETF", "CN_ETF_SQUEEZE_FLOW", "ETF潜伏挤压", "ETF_CORE", 82.0, etf=True),
    ]
    metas = {"300308.SZ": SymbolMeta(symbol="300308.SZ", market="CN", sector="AI_COMPUTE", has_major_unlock_or_veto=True)}
    report = route_orthogonal_pods(signals, metas, market="CN", regime="RISK_ON", max_seats=10, max_per_sector=3)

    assert "300308.SZ" in report.vetoed_symbols
    assert report.selected_seats[0].symbol == "002371.SZ"
    assert report.selected_seats[0].pod_score == 94.0
    assert len([s for s in report.selected_seats if s.sector == "SEMICON"]) == 3
    payload = adapt_to_scout_ssot_payload(report)
    assert payload["allocated_seat_count"] == 4
