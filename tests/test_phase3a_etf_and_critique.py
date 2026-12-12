"""Phase 3A Contract & E2E Tests: Physical Equity/ETF Split, Real T+0 Rules, Overhead Supply Veto & Counterfactual Gate."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend import holding_lifecycle as hl
from backend import picks_engine as pe
from backend.conviction_engine import build_valuation_tag_and_score, compute_five_pillar_conviction
from backend.holding_lifecycle import classify_asset_track
from backend.regime_router import MarketRegimeDetector, route_dual_track_portfolio
from backend.self_critique_gate import (
    apply_self_critique_gate,
    compute_overhead_supply_metrics,
    compute_overhead_supply_ratio,
    enforce_card_consistency,
)
from backend.strategy_pods import (
    ExitContract,
    PodSignal,
    SymbolMeta,
    eval_etf_momentum,
    evaluate_symbol_pods,
    extract_ohlcv_arrays,
    route_orthogonal_pods,
)


def _cn_utc(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, 0, tzinfo=hl.TZ_CN).astimezone(timezone.utc)


def _make_uptrend_etf_df(
    *,
    seed: int = 101,
    n: int = 130,
    start_px: float = 100.0,
    drift: float = 0.0022,
    sigma: float = 0.007,
    overheat_tail: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=n)]
    rets = rng.normal(drift, sigma, size=n)
    rets[-15:] = np.abs(rng.normal(drift * 1.15, sigma * 0.45, size=15))
    if overheat_tail:
        rets[-4:] = [0.028, 0.032, 0.035, 0.040]
    close = start_px * np.exp(np.cumsum(rets))
    open_p = close * np.exp(rng.normal(0.0, sigma * 0.2, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(sigma * 0.35, sigma * 0.12, size=n)))
    low = np.minimum(open_p, close) * np.maximum(0.95, 1.0 - np.abs(rng.normal(sigma * 0.35, sigma * 0.12, size=n)))
    vol = np.full(n, 3_500_000.0) * np.exp(rng.normal(0.0, 0.15, size=n))
    vol[-1] = float(np.mean(vol[-21:-1])) * 1.35
    return pd.DataFrame(
        {
            "date_str": dates,
            "open": np.round(open_p, 4),
            "high": np.round(high, 4),
            "low": np.round(low, 4),
            "close": np.round(close, 4),
            "raw_close": np.round(close, 4),
            "volume": np.round(vol, 1),
            "amount": np.round(close * vol, 2),
        }
    )


def _make_tianyue_overhead_df(*, seed: int = 303, liberate_volume: bool = False) -> pd.DataFrame:
    """Noisy OHLCV modeling '天岳先进' trap: heavy volume piled at [close*1.05, close*1.15], then shrunken-vol bounce."""
    rng = np.random.default_rng(seed)
    n = 110
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=n)]
    close = np.empty(n, dtype=np.float64)
    vol = np.empty(n, dtype=np.float64)

    # Phase 1 (bars 0..49): climb to 60..66
    close[:50] = 56.0 + np.cumsum(rng.normal(0.18, 0.45, size=50))
    vol[:50] = 1_200_000.0 * np.exp(rng.normal(0.0, 0.15, size=50))

    # Phase 2 (bars 50..79): 30 bars churning heavily around 64..69 ([now+6%, now+15%]) on huge 4.5x volume
    close[50:80] = 66.5 + rng.normal(0.0, 1.1, size=30)
    close[50:80] = np.clip(close[50:80], 63.8, 69.5)
    vol[50:80] = 5_600_000.0 * np.exp(rng.normal(0.0, 0.12, size=30))

    # Phase 3 (bars 80..109): selloff to ~55 then weak low-volume bounce back to 60.0
    bounce_base = np.concatenate([
        np.linspace(63.0, 55.2, 12),
        np.linspace(55.5, 60.0, 18),
    ])
    close[80:] = bounce_base + rng.normal(0.0, 0.25, size=30)
    close[-1] = 60.0
    vol[80:] = 1_100_000.0 * np.exp(rng.normal(0.0, 0.10, size=30))
    if liberate_volume:
        vol[-5:] = 2_400_000.0 * np.exp(rng.normal(0.0, 0.08, size=5))
    else:
        vol[-5:] = 780_000.0 * np.exp(rng.normal(0.0, 0.08, size=5))

    open_p = close * np.exp(rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.008, 0.003, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.008, 0.003, size=n)))
    return pd.DataFrame(
        {
            "date_str": dates,
            "open": np.round(open_p, 4),
            "high": np.round(high, 4),
            "low": np.round(low, 4),
            "close": np.round(close, 4),
            "raw_close": np.round(close, 4),
            "volume": np.round(vol, 1),
            "amount": np.round(close * vol, 2),
        }
    )


# ---------------------------------------------------------------------------
# 1. A-Share ETF & Real T+0 / T+1 Settlement Precision (SSOT with holding_lifecycle)
# ---------------------------------------------------------------------------


def test_cn_etf_and_t0_settlement_accuracy(tmp_path: Path) -> None:
    """Verify exact CN ETF & T+0 rules: 513050/518880 are T+0; 510300/588000/159915 are T+1 ETFs; 688234 is equity."""
    hl.reset_holding_lifecycle_memory()

    # Cross-border QDII (513050) & Gold (518880) & Bond (511010) & SZSE QDII/Gold (159941/159934): is_etf=True, T+0=True
    for sym in ("513050", "513050.SH", "518880", "518880.SH", "511010.SH", "159941.SZ", "159934.SZ"):
        info = classify_asset_track(sym, "CN")
        assert info["is_etf"] is True, f"{sym} must be recognized as ETF"
        assert info["is_intraday_t0"] is True, f"{sym} must be recognized as T+0 ETF"
        assert info["etf_settlement_label"] == "T+0回转"

    # Ordinary A-share domestic stock ETFs (510300 / 588000 / 159915 / 512480 / 515070 / 562500): is_etf=True, T+0=False (T+1!)
    for sym in ("510300", "510300.SH", "588000", "588000.SH", "159915", "159915.SZ", "512480.SH", "515070.SH", "562500.SH"):
        info = classify_asset_track(sym, "CN")
        assert info["is_etf"] is True, f"{sym} must be recognized as ETF"
        assert info["is_intraday_t0"] is False, f"{sym} is a domestic stock ETF and MUST NOT be mislabeled T+0!"
        assert info["etf_settlement_label"] == "行业/宽基ETF"

    # Ordinary STAR equity 688234 (天岳先进): is_etf=False, T+0=False
    for sym in ("688234", "688234.SH", "600519.SH", "300750.SZ"):
        info = classify_asset_track(sym, "CN")
        assert info["is_etf"] is False, f"{sym} is an equity, not an ETF"
        assert info["is_intraday_t0"] is False

    # SSOT parity with holding_lifecycle: same-day 510300.SH IS T+1 locked, while 513050.SH is T+0 unlocked
    dec_300 = hl.evaluate_holding_lifecycle_state(
        market="CN",
        symbol="510300.SH",
        scope="INTRADAY_PRIOR",
        current_price=3.92,
        stop_loss=3.98,
        asset_class="etf",
        conviction_tier="D",
        conviction_score=40,
        trade_date="2026-12-12",
        now_utc=_cn_utc(2026, 12, 12, 14, 10),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert dec_300.t1_locked is True

    dec_kweb_cn = hl.evaluate_holding_lifecycle_state(
        market="CN",
        symbol="513050.SH",
        scope="INTRADAY_PRIOR",
        current_price=1.22,
        stop_loss=1.28,
        asset_class="etf",
        conviction_tier="D",
        conviction_score=40,
        trade_date="2026-12-12",
        now_utc=_cn_utc(2026, 12, 12, 14, 10),
        is_intraday_live=True,
        state_dir=tmp_path,
    )
    assert dec_kweb_cn.t1_locked is False


# ---------------------------------------------------------------------------
# 2. US ETF Physical Split, Exclusive 3D Scoring & 10-Seat Cap <= 2
# ---------------------------------------------------------------------------


def test_us_etf_physical_split_scoring_and_seat_cap() -> None:
    """Verify QQQ/SMH/TLT take exclusive ETF track (exempt from PE/loss/overhang penalties) and cap <=2 seats out of 10."""
    for sym in ("QQQ", "SMH", "TLT", "SPY", "IBIT", "KWEB", "FXI", "ARKK"):
        tr = classify_asset_track(sym, "US")
        assert tr["is_etf"] is True
        assert tr["is_intraday_t0"] is True
        assert tr["etf_settlement_label"] == "T+0回转"

    # Unknown ticker with explicit meta quoteType == "ETF" is also recognized
    custom_etf = classify_asset_track("XYZQ", "US", {"quoteType": "ETF"})
    assert custom_etf["is_etf"] is True
    assert custom_etf["is_intraday_t0"] is True

    # 3D etf_momentum scoring + overheat penalty (> 2.8*ATR above MA20) + MA20/ATR ExitContract
    df_bench = _make_uptrend_etf_df(seed=10, drift=0.0008, sigma=0.006)
    df_healthy = _make_uptrend_etf_df(seed=20, drift=0.0024, sigma=0.007, overheat_tail=False)
    df_overheat = _make_uptrend_etf_df(seed=20, drift=0.0024, sigma=0.007, overheat_tail=True)

    meta_smh = SymbolMeta(symbol="SMH", market="US", sector="US_SEMI", is_etf=True, rs_pct_rank=90.0, liquidity_pct_rank=96.0)
    sig_ok = eval_etf_momentum(*extract_ohlcv_arrays(df_healthy), meta_smh, benchmark_close=df_bench["close"].to_numpy())
    sig_hot = eval_etf_momentum(*extract_ohlcv_arrays(df_overheat), meta_smh, benchmark_close=df_bench["close"].to_numpy())
    assert sig_ok is not None and sig_hot is not None
    assert sig_ok.pod_id == "etf_momentum"
    assert "T+0回转" in sig_ok.tactical_tag
    assert 1.8 <= float(sig_ok.diagnostics["atr_stop_mult"]) <= 2.2
    assert "MA20" in sig_ok.exit_contract.stop_rule
    assert sig_hot.diagnostics["overheated"] is True
    assert sig_hot.pod_score < sig_ok.pod_score, "Overheated ETF (>2.8*ATR above MA20) must be penalized"
    assert sig_hot.chase_allowed is False

    # Physical split in evaluate_symbol_pods: ETFs NEVER trigger single-stock equity pods (VCP/PEAD)
    sigs_qqq = evaluate_symbol_pods(df_healthy, SymbolMeta(symbol="QQQ", market="US", sector="US_TECH", rs_pct_rank=88.0, liquidity_pct_rank=99.0), benchmark_df=df_bench)
    assert any(s.pod_id == "etf_momentum" for s in sigs_qqq)
    assert not any(s.pod_id in {"US_PEAD_AVWAP", "US_VCP_PIVOT"} for s in sigs_qqq)

    # Conviction & valuation exemption: QQQ / SMH / TLT unaffected by missing PE, extreme PE, negative ROE or heavy overhead_supply_pct
    for etf_sym in ("QQQ", "SMH", "TLT"):
        base_item: dict[str, Any] = {
            "symbol": etf_sym,
            "name": f"{etf_sym} ETF",
            "market": "US",
            "asset_class": "equity",  # deliberately mislabeled to verify SSOT override!
            "cluster": "US_SEMI" if etf_sym == "SMH" else ("US_BOND" if etf_sym == "TLT" else "US_TECH"),
            "action": "BUY_NOW",
            "indicators": {
                "above_bbi": True,
                "bbi_slope_up": True,
                "macd_dif": 1.2,
                "macd_dea": 0.9,
                "macd_hist": 0.3,
                "resid_ir60": 1.1,
                "vol_ratio20": 1.2,
                "ret_60d_pct": 12.0,
                "dist_high252_pct": -2.0,
            },
            "trade_plan": {"price": 200.0, "ideal_buy_low": 196.0, "ideal_buy_high": 202.0, "stop_loss": 190.0, "target_1": 212.0, "target_2": 225.0},
            "volume_profile": {"overhead_supply_pct": 0.72},
            "stage": {"code": "STAGE_1_BASE"},
            "fundamentals": {"grade": "D", "score": 72.0, "metrics": {"roe_pct": -15.0, "deducted_net_profit": -500.0}},
            "rrg": {"quadrant": "LEADING"},
            "smc": {"structure": "BULL_BOS"},
            "strategy_pod": {"pod_id": "etf_momentum", "pod_score": sig_ok.pod_score},
            "veto": {"ice_veto": False, "blacklist_veto": False},
        }
        val_clean: dict[str, Any] = {"forward_pe": None, "trailing_pe": None, "quality_grade": None}
        val_toxic: dict[str, Any] = {
            "forward_pe": 260.0,
            "trailing_pe": 300.0,
            "pe_discount_pct": -250.0,
            "roe_pct": -25.0,
            "deducted_net_profit": -999.0,
            "quality_grade": "D",
        }
        sc_clean, tier_clean, _, pil_clean = compute_five_pillar_conviction(
            "US", base_item, category="leader", valuation=val_clean, net_rr=2.1, macro_budget_pct=90, mainline_score=75
        )
        sc_toxic, tier_toxic, _, pil_toxic = compute_five_pillar_conviction(
            "US", base_item, category="leader", valuation=val_toxic, net_rr=2.1, macro_budget_pct=90, mainline_score=75
        )
        assert sc_clean == sc_toxic, f"{etf_sym} must be immune to equity PE/ROE/loss penalties"
        assert pil_clean["valuation_quality"] == pil_toxic["valuation_quality"]
        assert pil_clean["rr_structure"] == pil_toxic["rr_structure"]
        assert tier_clean in {"A", "B"} and tier_clean == tier_toxic
        vtag, _ = build_valuation_tag_and_score("US", base_item, val_toxic, "leader")
        assert "T+0回转" in vtag

    # 10-Seat Cap Guardrail in route_orthogonal_pods: 10 equities + 5 ETFs -> ETFs strictly <= 2
    def _mk_pod(sym: str, sec: str, is_etf: bool, sc: float) -> PodSignal:
        return PodSignal(
            symbol=sym,
            market="US",
            sector=sec,
            is_etf=is_etf,
            pod_id="etf_momentum" if is_etf else "US_VCP_PIVOT",
            pod_ids=("etf_momentum",) if is_etf else ("US_VCP_PIVOT",),
            tactical_tag="ETF动量轮动·T+0回转" if is_etf else "VCP口袋支点",
            track="ETF_CORE" if is_etf else "OFFENSIVE",
            pod_score=sc,
            last_close=100.0,
            buy_zone_low=98.0,
            buy_zone_high=102.0,
            chase_allowed=False,
            exit_contract=ExitContract(94.0, "MA20/2ATR", "MA20", 30),
            diagnostics={},
        )

    etf_sigs = [
        _mk_pod("QQQ", "BROAD_ETF", True, 99.0),
        _mk_pod("SMH", "US_SEMI", True, 98.0),
        _mk_pod("TLT", "US_BOND", True, 97.0),
        _mk_pod("SPY", "BROAD_ETF", True, 96.0),
        _mk_pod("XLK", "US_TECH", True, 95.0),
    ]
    eq_clusters = ("US_SEMI", "US_CLOUD", "US_FIN", "US_IND", "US_HEALTH", "US_ENERGY", "US_CONS", "US_COMM", "US_TECH", "US_STAPLE")
    eq_sigs = [_mk_pod(f"EQ{i:02d}", eq_clusters[i], False, 88.0 - i * 0.5) for i in range(10)]

    rep_full = route_orthogonal_pods(etf_sigs + eq_sigs, {}, market="US", regime="RISK_ON", max_seats=10)
    assert len(rep_full.selected_seats) == 10
    assert sum(1 for s in rep_full.selected_seats if s.is_etf) <= 2

    # Backfill allowed ONLY when qualified equities are insufficient (<8 equities)
    rep_sparse = route_orthogonal_pods(etf_sigs + eq_sigs[:4], {}, market="US", regime="RISK_ON", max_seats=10)
    assert len(rep_sparse.selected_seats) == 9
    assert sum(1 for s in rep_sparse.selected_seats if not s.is_etf) == 4
    assert sum(1 for s in rep_sparse.selected_seats if s.is_etf) == 5

    # 10-Seat Cap Guardrail in route_dual_track_portfolio: 10 US equities + 5 US ETFs -> ETFs <= 2
    risk_on_us = MarketRegimeDetector.detect(
        "US",
        index_metrics=[
            {"symbol": "SPY", "label": "标普500", "price": 560.0, "ema20": 545.0, "ema60": 530.0, "ret_5d_pct": 2.4},
            {"symbol": "QQQ", "label": "纳指100", "price": 490.0, "ema20": 475.0, "ema60": 460.0, "ret_5d_pct": 2.8},
        ],
        pct_above_ema20=0.72,
        new_high_ratio=0.78,
        vix=14.5,
    )

    def _mk_dt_cand(sym: str, cl: str, is_etf: bool, conv: int, rs_rk: float) -> dict[str, Any]:
        return {
            "symbol": sym,
            "name": sym,
            "market": "US",
            "asset_class": "etf" if is_etf else "equity",
            "cluster": cl,
            "category": "leader",
            "conviction_tier": "A",
            "conviction_score": conv,
            "full_universe_rs_pct_rank": rs_rk,
            "avg_dollar_vol_20d_m": 1500.0,
            "liquidity_pct_rank": 0.92,
            "track_a_liquidity_ok": True,
            "stage": {"code": "STAGE_2_UPTREND"},
            "indicators": {
                "close": 100.0,
                "ema10": 98.0,
                "ema20": 96.0,
                "dist_high252_pct": -3.0,
                "ret_60d_pct": 24.0,
                "ret_20d_pct": 8.0,
                "resid_ir60": 1.3,
                "above_bbi": True,
                "rs_new_high_60": True,
            },
            "trade_plan": {"price": 100.0, "atr14": 2.0, "stop_loss": 94.0, "target_2": 115.0},
            "volume_profile": {"overhead_supply_pct": 0.10},
            "valuation": {"roe_pct": 20.0, "forward_pe": 25.0},
            "veto": {"ice_veto": False, "blacklist_veto": False},
        }

    dt_pool = [
        _mk_dt_cand("QQQ", "US_INDEX", True, 95, 0.99),
        _mk_dt_cand("SMH", "US_SEMI", True, 94, 0.98),
        _mk_dt_cand("TLT", "US_BOND", True, 93, 0.97),
        _mk_dt_cand("SPY", "US_INDEX", True, 92, 0.96),
        _mk_dt_cand("XLK", "US_TECH", True, 91, 0.95),
    ] + [
        _mk_dt_cand(f"USTK{i:02d}", eq_clusters[i], False, 85 - i, 0.90 - i * 0.01)
        for i in range(10)
    ]
    routed_us, meta_us = route_dual_track_portfolio(dt_pool, market="US", regime_result=risk_on_us, max_picks=10)
    assert len(routed_us) == 10
    etf_in_top10 = [x["symbol"] for x in routed_us if classify_asset_track(x["symbol"], "US", x)["is_etf"]]
    assert len(etf_in_top10) <= 2, f"Expected <=2 ETFs in 10 US seats, got {etf_in_top10}"
    assert meta_us["etf_seat_count"] <= 2


# ---------------------------------------------------------------------------
# 3. 天岳先进式 Overhead Supply Veto & Broad ETF Exemption
# ---------------------------------------------------------------------------


def test_tianyue_overhead_supply_veto_and_etf_exemption() -> None:
    """Heavy trapped volume in [close*1.05, close*1.15] + shrunken bounce yields OSR >= 0.85, vetoes leader/breakout, exempts ETF."""
    df_trapped = _make_tianyue_overhead_df(seed=303, liberate_volume=False)
    osr_eq = compute_overhead_supply_ratio(df_trapped, is_etf=False)
    m_eq = compute_overhead_supply_metrics(df_trapped, is_etf=False)
    assert osr_eq >= 0.85, f"Expected OSR >= 0.85 on heavy overhead trap, got {osr_eq}"
    assert m_eq["vol_thrust"] < 1.35
    assert m_eq["overhead_veto"] is True

    # Identical chart on broad ETF is strictly exempt
    assert compute_overhead_supply_ratio(df_trapped, is_etf=True) == 0.0
    assert compute_overhead_supply_metrics(df_trapped, is_etf=True)["overhead_veto"] is False

    # Short history (< 30 bars) safely degrades to 0.0 without throwing
    assert compute_overhead_supply_ratio(df_trapped.tail(20), is_etf=False) == 0.0

    # Leader/breakout equity card is vetoed by apply_self_critique_gate
    tianyue_card: dict[str, Any] = {
        "symbol": "688234.SH",
        "name": "天岳先进",
        "market": "CN",
        "asset_class": "equity",
        "category": "leader",
        "category_label": "右侧主升",
        "action": "BUY_BREAKOUT",
        "signal_track": "RIGHT_SIDE_LEADER",
        "signal_track_label": "主线进攻突破轨",
        "catalyst_note": "突破主升，上方无阻力加速领跑。",
        "trade_plan": {"price": 60.0, "stop_loss": 54.0, "stop_pct_from_now": 10.0},
        "indicators": {"resid_ir60": 0.65, "pos60_pct": 48.0},
        "strategy_pod": {
            "pod_id": "CN_LOCK_LEFT_PEAK",
            "pod_ids": ["CN_LOCK_LEFT_PEAK"],
            "tactical_tag": "缩量锁仓过左峰",
            "track": "OFFENSIVE",
            "pod_score": 85.0,
        },
        "quant_signals": {"pod_id": "CN_LOCK_LEFT_PEAK"},
        "core_resistance_notes": [],
        "reasoning": {"why_now": "突破主升，上方无阻力", "core_resistance_notes": []},
    }
    audited_eq = apply_self_critique_gate(tianyue_card, ohlcv_df=df_trapped, market="CN")
    assert audited_eq["osr"] >= 0.85
    assert audited_eq["critique_passed"] is False
    assert audited_eq["veto_reason"] == "overhead_supply_heavy"
    assert audited_eq["strategy_pod"] is None
    assert "上方筹码密集压制" in audited_eq["core_resistance_notes"]
    assert "突破主升" not in audited_eq["catalyst_note"]
    assert "上方无阻力" not in audited_eq["catalyst_note"]

    # Narrow-stop left-side pivot reversal bounce is kept with mandatory overhead warning & scrubbed breakout copy
    bounce_card: dict[str, Any] = {
        "symbol": "688234.SH",
        "name": "天岳先进",
        "market": "CN",
        "asset_class": "equity",
        "category": "dip",
        "category_label": "错杀回撤",
        "action": "BUY_NOW",
        "signal_track": "PULLBACK_DIP",
        "catalyst_note": "支点反弹，上方无阻力可看突破主升。",
        "trade_plan": {"price": 60.0, "stop_loss": 57.6, "stop_pct_from_now": 4.0},
        "indicators": {"resid_ir60": 0.25, "liquidity_sweep_bull": True, "pos60_pct": 35.0},
        "core_resistance_notes": [],
        "reasoning": {"why_now": "上方无阻力", "core_resistance_notes": []},
    }
    audited_bounce = apply_self_critique_gate(bounce_card, ohlcv_df=df_trapped, market="CN")
    assert audited_bounce["critique_passed"] is True
    assert "上方筹码密集压制" in audited_bounce["core_resistance_notes"]
    assert "上方筹码密集压制" in audited_bounce["risk_note"]
    assert "突破主升" not in audited_bounce["catalyst_note"]
    assert "上方无阻力" not in audited_bounce["catalyst_note"]

    # Same trapped chart on broad ETF (510300.SH) is exempt
    etf_card = {
        **tianyue_card,
        "symbol": "510300.SH",
        "name": "沪深300ETF",
        "asset_class": "etf",
        "strategy_pod": {"pod_id": "etf_momentum", "pod_ids": ["etf_momentum"], "tactical_tag": "ETF动量轮动·行业/宽基ETF", "track": "ETF_CORE"},
    }
    audited_etf = apply_self_critique_gate(etf_card, ohlcv_df=df_trapped, market="CN")
    assert audited_etf["osr"] == 0.0
    assert audited_etf["critique_passed"] is True
    assert audited_etf["veto_reason"] == ""

    # Volume-liberation surge (vol_thrust >= 1.35) clears overhead veto
    df_lib = _make_tianyue_overhead_df(seed=303, liberate_volume=True)
    m_lib = compute_overhead_supply_metrics(df_lib, is_etf=False)
    assert m_lib["vol_thrust"] >= 1.35
    assert m_lib["overhead_veto"] is False


# ---------------------------------------------------------------------------
# 4. Counterfactual Card Consistency Rules 1, 2, 3
# ---------------------------------------------------------------------------


def test_counterfactual_card_consistency_rules_1_2_3() -> None:
    """Verify negative resid_ir60 forbids leader, high price_pos_60d forbids 底部启动, valuation risk forbids 安全边际."""
    # Rule 1a: resid_ir60 < 0 without pivot reversal -> vetoed from leader
    card_r1_veto = {
        "symbol": "300001.SZ",
        "market": "CN",
        "asset_class": "equity",
        "category": "leader",
        "category_label": "领涨龙头",
        "signal_track": "RIGHT_SIDE_LEADER",
        "tactical_tag": "领涨龙头主升",
        "catalyst_note": "领涨龙头主升通道加速。",
        "indicators": {"resid_ir60": -0.45, "pos60_pct": 52.0},
        "strategy_pod": {"pod_id": "CN_LEADER_FIRST_YIN", "track": "OFFENSIVE", "tactical_tag": "主线中军首阴"},
    }
    res_r1_v = enforce_card_consistency(card_r1_veto)
    assert res_r1_v["critique_passed"] is False
    assert res_r1_v["veto_reason"] == "neg_resid_ir_in_leader"
    assert res_r1_v["category"] != "leader"
    assert res_r1_v["signal_track"] != "RIGHT_SIDE_LEADER"
    assert "领涨龙头" not in res_r1_v["category_label"]
    assert "主升" not in res_r1_v["catalyst_note"]

    # Rule 1b: resid_ir60 < 0 WITH pivot reversal -> re-aligned to reversal/pullback tag
    card_r1_rev = {
        **card_r1_veto,
        "indicators": {"resid_ir60": -0.35, "liquidity_sweep_bull": True, "pos60_pct": 30.0},
    }
    res_r1_rev = enforce_card_consistency(card_r1_rev)
    assert res_r1_rev["critique_passed"] is True
    assert res_r1_rev["category"] == "dip"
    assert "反转" in res_r1_rev["category_label"] or "回踩" in res_r1_rev["category_label"]
    assert "领涨龙头" not in res_r1_rev["catalyst_note"]

    # Rule 2: price_pos_60d = 0.85 (> 0.70) forbids 底部启动 / 低位潜伏 / 底部吸筹
    card_r2 = {
        "symbol": "601138.SH",
        "market": "CN",
        "asset_class": "equity",
        "category": "ignition",
        "category_label": "底部启动",
        "tactical_tag": "低位潜伏·底部吸筹",
        "catalyst_note": "底部启动放量点火，适合低位潜伏。",
        "indicators": {"resid_ir60": 0.9, "pos60_pct": 85.0},
        "reasoning": {"why_now": "底部吸筹后底部启动", "short_why": "低位潜伏机会"},
    }
    res_r2 = enforce_card_consistency(card_r2)
    assert res_r2["category"] != "ignition"
    for forbidden in ("底部启动", "低位潜伏", "底部吸筹"):
        assert forbidden not in res_r2["category_label"]
        assert forbidden not in res_r2["tactical_tag"]
        assert forbidden not in res_r2["catalyst_note"]
        assert forbidden not in res_r2["reasoning"]["why_now"]
    assert any("rule2_high_pos_aligned" in a for a in res_r2["critique_adjustments"])

    # Rule 3: high-valuation / loss-making risk forbids 高安全边际 / 低估价值底
    card_r3 = {
        "symbol": "688041.SH",
        "market": "CN",
        "asset_class": "equity",
        "category": "leader",
        "category_label": "右侧主升",
        "valuation_tag": "高估值波动观察 (110.0x 动态PE) · 低估价值底",
        "catalyst_note": "具备高安全边际与低估价值底支撑。",
        "valuation": {"forward_pe": 110.0, "pe_discount_pct": -65.0, "roe_pct": -4.2},
        "indicators": {"resid_ir60": 0.95, "pos60_pct": 62.0},
        "reasoning": {"why_now": "高安全边际配置良机"},
    }
    res_r3 = enforce_card_consistency(card_r3)
    for forbidden in ("高安全边际", "低估价值底", "低估安全垫"):
        assert forbidden not in res_r3["valuation_tag"]
        assert forbidden not in res_r3["catalyst_note"]
        assert forbidden not in res_r3["reasoning"]["why_now"]
    assert "技术博弈·严守止损纪律" in res_r3["catalyst_note"]
    assert "rule3_valuation_risk_aligned_tech_discipline" in res_r3["critique_adjustments"]


# ---------------------------------------------------------------------------
# 5. True Entrypoint E2E: run_daily_picks("CN") Wires Phase 3A End-to-End
# ---------------------------------------------------------------------------


def test_e2e_run_daily_picks_phase3a_etf_split_and_osr_veto(monkeypatch, tmp_path: Path) -> None:
    """True entrypoint E2E proving run_daily_picks enforces OSR veto, counterfactual consistency & ETF settlement badges."""
    import scripts.scan_picks as scan_picks_mod

    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "PICKS_DIR", tmp_path / "daily_picks")
    monkeypatch.setattr(pe, "SCHEDULE_CONFIG_PATH", tmp_path / "schedule_config.json")
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    monkeypatch.setenv("SCOUT_NO_LEDGER_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_BRIDGE_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_CACHE_WRITE", "1")

    rng = np.random.default_rng(20261212)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-11-03", periods=160)]

    def _mk_stoch_df(start_px: float, d1: float, d2: float, sigma: float, avg_turn: float) -> pd.DataFrame:
        n = len(dates)
        rets = np.concatenate([
            rng.normal(d1, sigma, size=100),
            rng.normal(d2, sigma * 0.8, size=55),
            np.clip(rng.normal(0.002, sigma * 0.35, size=5), -0.01, 0.015),
        ])
        close = start_px * np.exp(np.cumsum(rets))
        open_p = close * np.exp(rng.normal(0.0, sigma * 0.2, size=n))
        high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(sigma * 0.35, sigma * 0.1, size=n)))
        low = np.minimum(open_p, close) * np.maximum(0.94, 1.0 - np.abs(rng.normal(sigma * 0.35, sigma * 0.1, size=n)))
        amt = avg_turn * np.exp(rng.normal(0.0, 0.15, size=n))
        vol = np.maximum(1000.0, amt / np.maximum(close, 0.01))
        return pd.DataFrame(
            {
                "date_str": dates,
                "open": np.round(open_p, 4),
                "high": np.round(high, 4),
                "low": np.round(low, 4),
                "close": np.round(close, 4),
                "raw_close": np.round(close, 4),
                "volume": np.round(vol, 1),
                "amount": np.round(amt, 2),
            }
        )

    frames: dict[str, pd.DataFrame] = {}
    meta: dict[str, dict[str, Any]] = {}

    for sym, nm, cl, px0 in (
        ("510300.SH", "沪深300ETF", "CN_INDEX", 4.0),
        ("159915.SZ", "创业板ETF", "CN_CHINEXT", 2.4),
        ("588000.SH", "科创50ETF", "CN_STAR", 1.05),
        ("513050.SH", "中概互联ETF", "CN_AI", 1.35),
        ("518880.SH", "黄金ETF", "CN_GOLD", 6.1),
    ):
        frames[sym] = _mk_stoch_df(px0, 0.0006, 0.0020, 0.007, 3.5e9)
        meta[sym] = {"symbol": sym, "name": nm, "market": "CN", "asset_class": "etf", "cluster": cl, "leveraged": False}

    # Trapped heavy-overhead equity 688234.SH aligned to same trailing dates
    df_trap = _make_tianyue_overhead_df(seed=303, liberate_volume=False)
    df_trap["date_str"] = dates[-len(df_trap):]
    frames["688234.SH"] = df_trap
    meta["688234.SH"] = {
        "symbol": "688234.SH",
        "name": "天岳先进",
        "market": "CN",
        "asset_class": "equity",
        "cluster": "CN_SEMI",
        "leveraged": False,
        "market_cap_yi": 280.0,
        "avg_amount_20d_yi": 18.0,
        "cn_spot_valuation": {"pe_ttm": 95.0, "pe_dyn": 88.0, "pb": 5.2, "total_cap_yi": 280.0},
    }

    # Clean leaders across distinct clusters
    for sym, nm, cl, px0 in (
        ("601138.SH", "工业富联", "CN_TECH", 28.0),
        ("002371.SZ", "北方华创", "CN_CHIP_EQ", 56.0),
        ("600036.SH", "招商银行", "CN_BANK", 36.0),
        ("000333.SZ", "美的集团", "CN_CONS", 64.0),
        ("601899.SH", "紫金矿业", "CN_METAL", 22.0),
        ("300308.SZ", "中际旭创", "CN_AI", 48.0),
        ("300750.SZ", "宁德时代", "CN_NEW_ENERGY", 72.0),
        ("688041.SH", "海光信息", "CN_SEMI", 38.0),
    ):
        frames[sym] = _mk_stoch_df(px0, 0.0012, 0.0040, 0.010, 4.5e9)
        meta[sym] = {
            "symbol": sym,
            "name": nm,
            "market": "CN",
            "asset_class": "equity",
            "cluster": cl,
            "leveraged": False,
            "market_cap_yi": 2200.0,
            "avg_amount_20d_yi": 45.0,
            "cn_spot_valuation": {"pe_ttm": 22.0, "pe_dyn": 20.0, "pb": 3.0, "total_cap_yi": 2200.0},
        }

    class _StubFund:
        def get_snapshot(self, market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any]:
            if classify_asset_track(symbol, market)["is_etf"]:
                return {"available": False}
            return {
                "available": True,
                "source": "PHASE3A_E2E",
                "ttm_roe_pct": 18.0,
                "roe_pct": 18.0,
                "gross_prof": 0.34,
                "cfo_to_ni_pct": 1.2,
                "rev_yoy_pct": 25.0,
                "ni_yoy_pct": 28.0,
                "net_margin_pct": 16.0,
            }

    cov = {
        "market": "CN",
        "total_universe": len(meta),
        "loaded_symbols": len(frames),
        "live_mode": False,
        "live_updated": 0,
        "live_failed": 0,
        "latest_date": dates[-1],
    }
    monkeypatch.setattr(scan_picks_mod, "load_market_universe", lambda market, **kw: (frames, meta, cov))
    monkeypatch.setattr(pe, "_get_live_fund_and_cal", lambda: (_StubFund(), {}))
    monkeypatch.setattr(pe, "load_cached_national_team_overview", lambda **kw: {})
    with scan_picks_mod._EVAL_CACHE_LOCK:
        scan_picks_mod._EVAL_CACHE_BY_MKT["CN"].clear()

    snap = pe.run_daily_picks("CN", top_n=10, live=False, apply_hysteresis=False)
    top_syms = [x["symbol"] for x in snap["top_picks"]]
    assert "688234.SH" not in top_syms, "Heavy-overhead trapped stock 688234.SH must be excluded from top_picks"
    assert len(snap["top_picks"]) >= 1
    for card in snap["top_picks"]:
        assert card.get("critique_passed") is True
        assert isinstance(card.get("osr"), (int, float))
        assert isinstance(card.get("critique_adjustments"), list)

    etf_board = snap.get("etf_top_picks") or []
    assert len(etf_board) > 0
    for e_card in etf_board:
        tr = classify_asset_track(e_card["symbol"], "CN", e_card)
        assert e_card["is_etf"] is True
        assert e_card["is_intraday_t0"] == tr["is_intraday_t0"]
        assert e_card["etf_settlement_label"] == tr["etf_settlement_label"]
        assert e_card["osr"] == 0.0
    assert snap.get("schema_version") == "phase3c"
    assert snap.get("legacy_schema_needs_rebalance") is False


def test_legacy_snapshot_penetration_and_hysteresis_etf_seat_cap(tmp_path, monkeypatch):
    """Verify legacy pre-Phase3A snapshots auto-upgrade on read and hysteresis lock enforces <=2 ETF seats."""
    import json
    import backend.picks_engine as pe

    monkeypatch.setattr(pe, "PICKS_DIR", tmp_path)
    monkeypatch.setattr(pe, "_trigger_picks_bg_refresh_async", lambda *a, **kw: None)
    monkeypatch.setattr(pe, "_read_local_ohlcv", lambda mkt, sym: None)

    legacy_snap = {
        "market": "CN",
        "date": "2026-12-11",
        "generated_at": "2026-12-11 20:11:53 UTC+8",
        "top_picks": [
            {"symbol": "510880.SH", "name": "红利ETF", "conviction_tier": "A", "conviction_score": 82, "category": "hedge", "action": "BUY_NOW", "net_reward_risk": 1.6, "trade_plan": {"price": 3.2, "stop_loss": 3.05, "ideal_buy_low": 3.15, "ideal_buy_high": 3.22, "target_1": 3.4, "target_2": 3.55}},
            {"symbol": "563020.SH", "name": "红利低波ETF", "conviction_tier": "A", "conviction_score": 80, "category": "hedge", "action": "BUY_NOW", "net_reward_risk": 1.5, "trade_plan": {"price": 1.1, "stop_loss": 1.05, "ideal_buy_low": 1.08, "ideal_buy_high": 1.11, "target_1": 1.18, "target_2": 1.22}},
            {"symbol": "511260.SH", "name": "十年国债ETF", "conviction_tier": "B", "conviction_score": 78, "category": "hedge", "action": "BUY_NOW", "net_reward_risk": 1.4, "trade_plan": {"price": 132.0, "stop_loss": 130.5, "ideal_buy_low": 131.5, "ideal_buy_high": 132.2, "target_1": 134.0, "target_2": 135.0}},
            {"symbol": "513050.SH", "name": "中概互联ETF", "conviction_tier": "B", "conviction_score": 76, "category": "leader", "action": "BUY_NOW", "net_reward_risk": 1.4, "trade_plan": {"price": 1.25, "stop_loss": 1.18, "ideal_buy_low": 1.22, "ideal_buy_high": 1.26, "target_1": 1.35, "target_2": 1.42}},
            {"symbol": "601658.SH", "name": "邮储银行", "conviction_tier": "B", "conviction_score": 77, "category": "hedge", "action": "BUY_NOW", "net_reward_risk": 1.5, "trade_plan": {"price": 5.2, "stop_loss": 4.95, "ideal_buy_low": 5.1, "ideal_buy_high": 5.25, "target_1": 5.6, "target_2": 5.8}},
        ],
        "etf_top_picks": [
            {"symbol": "513050.SH", "name": "中概互联ETF", "conviction_tier": "B", "conviction_score": 76, "category": "leader", "action": "BUY_NOW", "net_reward_risk": 1.4, "trade_plan": {"price": 1.25, "stop_loss": 1.18, "ideal_buy_low": 1.22, "ideal_buy_high": 1.26, "target_1": 1.35, "target_2": 1.42}},
            {"symbol": "510880.SH", "name": "红利ETF", "conviction_tier": "A", "conviction_score": 82, "category": "hedge", "action": "BUY_NOW", "net_reward_risk": 1.6, "trade_plan": {"price": 3.2, "stop_loss": 3.05, "ideal_buy_low": 3.15, "ideal_buy_high": 3.22, "target_1": 3.4, "target_2": 3.55}},
        ],
    }
    (tmp_path / "latest_CN.json").write_text(json.dumps(legacy_snap, ensure_ascii=False), encoding="utf-8")

    payload = pe.get_picks_payload("CN")
    up_snap = payload["snapshot"]
    assert up_snap["schema_version"] == "phase3a_upgraded"
    assert up_snap["legacy_schema_needs_rebalance"] is True
    by_sym = {x["symbol"]: x for x in up_snap["top_picks"]}
    assert by_sym["510880.SH"]["is_etf"] is True and by_sym["510880.SH"]["is_intraday_t0"] is False
    assert by_sym["510880.SH"]["etf_settlement_label"] == "行业/宽基ETF"
    assert by_sym["513050.SH"]["is_etf"] is True and by_sym["513050.SH"]["is_intraday_t0"] is True
    assert by_sym["513050.SH"]["etf_settlement_label"] == "T+0回转"
    assert by_sym["601658.SH"]["is_etf"] is False
    assert "osr" in by_sym["601658.SH"] and "critique_passed" in by_sym["601658.SH"]

    # Hysteresis lock must cap retained ETFs at <=2 when qualified equity challengers exist, and evict critique_passed=False
    enriched_map = {x["symbol"]: dict(x) for x in up_snap["top_picks"]}
    enriched_map["601658.SH"]["critique_passed"] = False
    enriched_map["601658.SH"]["veto_reason"] = "overhead_supply_heavy"
    eq_challengers = [
        {"symbol": f"60090{i}.SH", "name": f"Equity{i}", "is_etf": False, "asset_class": "equity", "conviction_tier": "A", "conviction_score": 81 - i, "category": "leader", "action": "BUY_NOW", "critique_passed": True, "osr": 0.12, "net_reward_risk": 1.7, "trade_plan": {"price": 10.0, "stop_loss": 9.3}}
        for i in range(1, 5)
    ]
    for eq in eq_challengers:
        enriched_map[eq["symbol"]] = dict(eq)

    final_picks, stab = pe._apply_anchor_hysteresis_lock(
        legacy_snap,
        enriched_map,
        eq_challengers,
        market="CN",
        max_picks=6,
    )
    etf_cnt = sum(1 for x in final_picks if x.get("is_etf"))
    assert len(final_picks) == 6
    assert etf_cnt <= 2, f"Hysteresis lock must cap ETFs at <=2 when equities exist, got {etf_cnt}"
    assert "601658.SH" not in [x["symbol"] for x in final_picks], "critique_passed=False incumbent must be evicted"
