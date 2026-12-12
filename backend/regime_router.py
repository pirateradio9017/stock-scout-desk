"""Market Regime Adaptive Router & Orthogonal Dual-Track Scoring Engine.

Eliminates the structural flaw of judging right-side trend leaders with a left-side pullback ruler:
  1. `MarketRegimeDetector`: Evaluates core broad indices (CN: 沪深300/创业板指/科创50; US: SPY/QQQ)
     EMA20/EMA60 stack + 5D returns + pool breadth (% above EMA20) + limit-up/down & new-high ratio
     -> outputs canonical 3-state regime: `RISK_ON` | `NEUTRAL` | `RISK_OFF`.
  2. Dual-Track Orthogonal Scoring:
     - Track A `RIGHT_SIDE_LEADER` (主线进攻突破轨):
         Hard gates: dist_52w_high >= -20%, ret_60d > 0, overhang_90d < 30%, RS top 25%, high
         liquidity/visibility met. Exempts conventional positive MA extension penalties in RISK_ON
         below chase redline (`EMA10 + 2.5*ATR_eod`), and uses dynamic trend targets (`2.5*ATR`/`4.0*ATR`)
         when overhead resistance is clear.
     - Track B `PULLBACK_DIP` (好票回踩潜伏轨):
         Pullbacks to EMA20/BBI/AVWAP sweet spot or confirmed bottom-volume reversals. If `ROE < 0`
         or `overhang_90d >= 50%`, strictly tagged `困境反转观察 / 轻仓试探` and barred from primary slots.
  3. Dynamic Seat Quota Router:
     - `RISK_ON`:  70% Track A / 30% Track B
     - `NEUTRAL`:  40% Track A / 60% Track B
     - `RISK_OFF`: 0~10% Track A / 90%+ high-safety Track B or explicit cash defense.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from backend.decision_plan import classify_cn_board_regime
from backend.event_calendar_gate import evaluate_event_risk_gate
from backend.holding_lifecycle import classify_asset_track

RegimeState = Literal["RISK_ON", "NEUTRAL", "RISK_OFF"]
TrackCode = Literal["RIGHT_SIDE_LEADER", "PULLBACK_DIP", "DEFENSIVE_HEDGE", "TURNAROUND_WATCH", "AVOID"]

TRACK_LABELS_CN: dict[TrackCode, str] = {
    "RIGHT_SIDE_LEADER": "主线进攻突破轨",
    "PULLBACK_DIP": "好票回踩潜伏轨",
    "DEFENSIVE_HEDGE": "防守避险底仓轨",
    "TURNAROUND_WATCH": "困境反转观察 / 轻仓试探",
    "AVOID": "风控回避",
}

REGIME_QUOTAS: dict[RegimeState, dict[str, Any]] = {
    "RISK_ON": {
        "track_a_ratio": 0.70,
        "track_b_ratio": 0.30,
        "allow_chase_exemption": True,
        "cash_defense_recommended": False,
        "legacy_regime": "RISK_ON",
        "label_cn": "强趋势进攻 (RISK_ON)",
    },
    "NEUTRAL": {
        "track_a_ratio": 0.40,
        "track_b_ratio": 0.60,
        "allow_chase_exemption": False,
        "cash_defense_recommended": False,
        "legacy_regime": "SELECTIVE",
        "label_cn": "结构震荡精选 (NEUTRAL)",
    },
    "RISK_OFF": {
        "track_a_ratio": 0.05,
        "track_b_ratio": 0.95,
        "allow_chase_exemption": False,
        "cash_defense_recommended": True,
        "legacy_regime": "DEFENSIVE",
        "label_cn": "防守避险收缩 (RISK_OFF)",
    },
}

CN_REGIME_INDEX_SYMS: tuple[tuple[str, str], ...] = (
    ("510300.SH", "沪深300"),
    ("159915.SZ", "创业板指"),
    ("588000.SH", "科创50"),
)

US_REGIME_INDEX_SYMS: tuple[tuple[str, str], ...] = (
    ("SPY", "标普500"),
    ("QQQ", "纳指100"),
)


def _sf(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _ema_last(series: pd.Series, span: int) -> float | None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < max(5, span // 2):
        return None
    val = float(s.ewm(span=span, adjust=False).mean().iloc[-1])
    return val if math.isfinite(val) else None


def _extract_index_snapshot(df: pd.DataFrame | None, label: str, symbol: str) -> dict[str, Any] | None:
    if df is None or len(df) < 25 or "close" not in df.columns:
        return None
    c = pd.to_numeric(df["close"], errors="coerce").dropna()
    if len(c) < 25:
        return None
    px = float(c.iloc[-1])
    ema20 = _ema_last(c, 20)
    ema60 = _ema_last(c, 60)
    ret5 = ((px / float(c.iloc[-6])) - 1.0) * 100.0 if len(c) >= 6 and float(c.iloc[-6]) > 0 else 0.0
    if ema20 is not None and ema60 is not None:
        if px > ema20 and ema20 > ema60:
            align = "BULL_STACK"
        elif px < ema20 and ema20 < ema60:
            align = "BEAR_STACK"
        elif px > ema20:
            align = "RECOVERY"
        else:
            align = "MIXED_WEAK"
    elif ema20 is not None:
        align = "RECOVERY" if px > ema20 else "MIXED_WEAK"
    else:
        align = "NEUTRAL"
    return {
        "symbol": symbol,
        "label": label,
        "price": round(px, 3),
        "ema20": round(ema20, 3) if ema20 is not None else None,
        "ema60": round(ema60, 3) if ema60 is not None else None,
        "ret_5d_pct": round(ret5, 2),
        "ma_alignment": align,
    }


def compute_pool_ema20_breadth_and_highs(
    frames: dict[str, pd.DataFrame],
    exclude_syms: set[str] | None = None,
) -> dict[str, Any]:
    """Compute % of active pool above EMA20 plus 52-week near-high vs near-low ratio."""
    excl = exclude_syms or set()
    above_ema20 = 0
    total = 0
    near_new_high = 0
    near_new_low = 0
    for sym, df in frames.items():
        if sym in excl or df is None or len(df) < 25 or "close" not in df.columns:
            continue
        c = pd.to_numeric(df["close"], errors="coerce").dropna()
        if len(c) < 25:
            continue
        px = float(c.iloc[-1])
        ema20 = _ema_last(c, 20)
        if ema20 is None or not math.isfinite(px):
            continue
        total += 1
        if px >= ema20:
            above_ema20 += 1
        win = c.tail(min(len(c), 252))
        hi = float(win.max())
        lo = float(win.min())
        if hi > 0 and px >= hi * 0.95:
            near_new_high += 1
        if lo > 0 and px <= lo * 1.05:
            near_new_low += 1
    breadth = (above_ema20 / float(total)) if total > 0 else 0.5
    hl_total = near_new_high + near_new_low
    nh_ratio = (near_new_high / float(hl_total)) if hl_total > 0 else 0.5
    return {
        "total_checked": total,
        "above_ema20_count": above_ema20,
        "pct_above_ema20": round(breadth, 4),
        "new_high_count": near_new_high,
        "new_low_count": near_new_low,
        "new_high_ratio": round(nh_ratio, 4),
    }


class MarketRegimeDetector:
    """Three-state market temperature detector (`RISK_ON` | `NEUTRAL` | `RISK_OFF`)."""

    @staticmethod
    def detect(
        market: str,
        *,
        index_frames: dict[str, pd.DataFrame] | None = None,
        index_metrics: list[dict[str, Any]] | None = None,
        pct_above_ema20: float | None = None,
        zt_count: int | None = None,
        dt_count: int | None = None,
        new_high_ratio: float | None = None,
        cn_amt_ratio: float | None = None,
        vix: float | None = None,
    ) -> dict[str, Any]:
        mkt = market.upper()
        snaps: list[dict[str, Any]] = []

        if index_metrics:
            for m in index_metrics:
                px = _sf(m.get("price"))
                e20 = _sf(m.get("ema20"))
                e60 = _sf(m.get("ema60"))
                r5 = _sf(m.get("ret_5d_pct")) or 0.0
                align = str(m.get("ma_alignment") or "")
                if not align and px is not None and e20 is not None and e60 is not None:
                    if px > e20 and e20 > e60:
                        align = "BULL_STACK"
                    elif px < e20 and e20 < e60:
                        align = "BEAR_STACK"
                    elif px > e20:
                        align = "RECOVERY"
                    else:
                        align = "MIXED_WEAK"
                snaps.append(
                    {
                        "symbol": str(m.get("symbol") or ""),
                        "label": str(m.get("label") or m.get("symbol") or ""),
                        "price": px,
                        "ema20": e20,
                        "ema60": e60,
                        "ret_5d_pct": round(r5, 2),
                        "ma_alignment": align or "NEUTRAL",
                    }
                )
        elif index_frames:
            specs = CN_REGIME_INDEX_SYMS if mkt == "CN" else US_REGIME_INDEX_SYMS
            for sym, lbl in specs:
                s = _extract_index_snapshot(index_frames.get(sym), lbl, sym)
                if s is not None:
                    snaps.append(s)

        score = 50.0
        reasons: list[str] = []

        # 1. Core Broad Index MA Alignment (Price vs EMA20 vs EMA60) + 5D Momentum
        if snaps:
            bull_n = sum(1 for s in snaps if s["ma_alignment"] == "BULL_STACK")
            bear_n = sum(1 for s in snaps if s["ma_alignment"] == "BEAR_STACK")
            rec_n = sum(1 for s in snaps if s["ma_alignment"] == "RECOVERY")
            weak_n = sum(1 for s in snaps if s["ma_alignment"] == "MIXED_WEAK")
            avg_r5 = float(np.mean([float(s.get("ret_5d_pct") or 0.0) for s in snaps]))

            align_pts = (bull_n * 14.0 + rec_n * 5.0 - weak_n * 6.0 - bear_n * 16.0) / float(len(snaps))
            score += align_pts * 1.5

            if avg_r5 >= 2.2:
                score += 10.0
                reasons.append(f"宽基5日强势领涨({avg_r5:+.1f}%)")
            elif avg_r5 >= 0.6:
                score += 5.0
            elif avg_r5 <= -2.5:
                score -= 12.0
                reasons.append(f"宽基5日明显走弱({avg_r5:+.1f}%)")
            elif avg_r5 <= -1.0:
                score -= 6.0

            if bull_n == len(snaps):
                reasons.append(f"核心宽基全部多头排列({bull_n}/{len(snaps)}站上EMA20>EMA60)")
            elif bear_n >= max(1, (len(snaps) + 1) // 2):
                reasons.append(f"核心宽基呈空头排列({bear_n}/{len(snaps)}跌破EMA20<EMA60)")
        else:
            avg_r5 = 0.0

        # 2. Pool Breadth (% above EMA20)
        b_ema20 = _sf(pct_above_ema20)
        if b_ema20 is not None:
            if b_ema20 > 1.0:
                b_ema20 = b_ema20 / 100.0
            if b_ema20 >= 0.62:
                score += 14.0
                reasons.append(f"市场宽度强劲({b_ema20:.0%}站上EMA20)")
            elif b_ema20 >= 0.50:
                score += 6.0
            elif b_ema20 <= 0.30:
                score -= 16.0
                reasons.append(f"市场宽度冰点(仅{b_ema20:.0%}站上EMA20)")
            elif b_ema20 <= 0.40:
                score -= 8.0
                reasons.append(f"市场宽度偏弱({b_ema20:.0%}站上EMA20)")

        # 3. Limit-Up/Down Sentiment & 52W New-High/New-Low Ratio
        if zt_count is not None or dt_count is not None:
            zt = int(zt_count or 0)
            dt = int(dt_count or 0)
            if zt >= 60 and dt <= 10:
                score += 8.0
                reasons.append(f"赚钱效应活跃(涨停{zt}/跌停{dt})")
            elif dt >= 25 or (dt >= 12 and dt >= zt):
                score -= 14.0
                reasons.append(f"亏钱效应扩散(涨停{zt}/跌停{dt})")

        nh_r = _sf(new_high_ratio)
        if nh_r is not None:
            if nh_r > 1.0:
                nh_r = nh_r / 100.0
            if nh_r >= 0.68:
                score += 8.0
                reasons.append(f"新高比占优({nh_r:.0%})")
            elif nh_r <= 0.25:
                score -= 10.0
                reasons.append(f"新低扩散(新高比仅{nh_r:.0%})")

        # 4. Liquidity (CN) & Volatility Stress (US)
        ar = _sf(cn_amt_ratio)
        if mkt == "CN" and ar is not None:
            if ar >= 1.10:
                score += 6.0
            elif ar < 0.85:
                score -= 12.0
                reasons.append(f"两市显著缩量({ar:.2f}x均额)")
        vx = _sf(vix)
        if mkt == "US" and vx is not None:
            if vx >= 28.0:
                score -= 14.0
                reasons.append(f"VIX恐慌高位({vx:.1f})")
            elif vx <= 16.0:
                score += 5.0

        score = round(max(0.0, min(100.0, score)), 1)
        if score >= 65.0:
            state: RegimeState = "RISK_ON"
        elif score >= 42.0:
            state = "NEUTRAL"
        else:
            state = "RISK_OFF"

        quota = dict(REGIME_QUOTAS[state])
        return {
            "market": mkt,
            "regime_state": state,
            "legacy_regime": quota["legacy_regime"],
            "score": score,
            "label_cn": quota["label_cn"],
            "track_a_ratio": quota["track_a_ratio"],
            "track_b_ratio": quota["track_b_ratio"],
            "allow_chase_exemption": quota["allow_chase_exemption"],
            "cash_defense_recommended": quota["cash_defense_recommended"],
            "summary": "；".join(reasons[:4]) if reasons else quota["label_cn"],
            "diagnostics": {
                "indices": snaps,
                "avg_index_ret_5d_pct": round(avg_r5, 2),
                "pct_above_ema20": round(b_ema20, 4) if b_ema20 is not None else None,
                "zt_count": zt_count,
                "dt_count": dt_count,
                "new_high_ratio": round(nh_r, 4) if nh_r is not None else None,
                "cn_amt_ratio": ar,
                "vix": vx,
            },
        }


def compute_cross_section_rs_ranks(candidates: list[dict[str, Any]]) -> dict[str, float]:
    """Compute cross-sectional Relative Strength percentile rank (0..1) across a candidate batch."""
    scored: list[tuple[str, float]] = []
    for it in candidates:
        sym = str(it.get("symbol") or "").upper()
        if not sym:
            continue
        ind = it.get("indicators") or {}
        r60 = _sf(ind.get("ret_60d_pct"))
        r20 = _sf(ind.get("ret_20d_pct"))
        rs_ex = _sf(ind.get("rs_excess60_pct"))
        ir60 = _sf(ind.get("resid_ir60"))
        # Weighted RS composite: 60D RS excess / return + 20D momentum + residual IR
        comp = 0.0
        has_any = False
        if rs_ex is not None:
            comp += rs_ex * 0.50
            has_any = True
        elif r60 is not None:
            comp += r60 * 0.45
            has_any = True
        if r20 is not None:
            comp += r20 * 0.35
            has_any = True
        if ir60 is not None:
            comp += ir60 * 10.0
            has_any = True
        if has_any:
            scored.append((sym, comp))
    if not scored:
        out = {}
    else:
        vals = np.array(sorted(v for _, v in scored), dtype=float)
        n = len(vals)
        out = {}
        for sym, comp in scored:
            pos = int(np.searchsorted(vals, comp, side="right"))
            out[sym] = round(max(0.0, min(1.0, pos / float(n))), 4)
    # Preserve pre-computed full-universe RS percentile ranks so elite shortlists (50~70 names) never self-cannibalize
    for it in candidates:
        sym = str(it.get("symbol") or "").upper()
        full_rk = _sf(it.get("full_universe_rs_pct_rank"))
        if sym and full_rk is not None:
            out[sym] = round(max(0.0, min(1.0, full_rk)), 4)
    return out


def evaluate_dual_track_profile(
    item: dict[str, Any],
    *,
    market: str,
    regime_state: RegimeState = "NEUTRAL",
    rs_pct_rank: float | None = None,
    visibility_meta: dict[str, Any] | None = None,
    pool_size: int | None = None,
) -> dict[str, Any]:
    """Orthogonally classify and score a candidate for Track A (`RIGHT_SIDE_LEADER`) vs Track B (`PULLBACK_DIP`)."""
    mkt = market.upper()
    ind = item.get("indicators") or {}
    tp = item.get("trade_plan") or {}
    vp = item.get("volume_profile") or {}
    veto = item.get("veto") or {}
    val = item.get("valuation") or item.get("setup_valuation") or {}
    fund_m = (item.get("fundamentals") or {}).get("metrics") or {}
    stage_code = str((item.get("stage") or {}).get("code") or "STAGE_1_BASE")
    cat = str(item.get("category") or "watch")
    sym_u = str(item.get("symbol") or "").strip().upper()
    track_info = classify_asset_track(sym_u, mkt, item)
    is_etf_f = bool(track_info["is_etf"])
    asset_class = str(track_info["asset_class"])
    board_info = classify_cn_board_regime(sym_u, mkt, asset_class)
    chase_atr_mult = float(board_info["chase_atr_mult"])

    vm = visibility_meta or item.get("visibility") or {}
    price = _sf(tp.get("price")) or _sf(ind.get("close")) or 0.0
    atr_eod = _sf(tp.get("atr14_eod")) or _sf(tp.get("atr14")) or (price * 0.025 if price > 0 else 1.0)
    ema10 = _sf(ind.get("ema10_eod")) or _sf(ind.get("ema10")) or _sf(ind.get("bbi")) or _sf(ind.get("ema20"))
    ema20 = _sf(ind.get("ema20_eod")) or _sf(ind.get("ema20"))

    dist_52w = _sf(ind.get("dist_high252_pct"))
    if dist_52w is None:
        dd = _sf(val.get("drawdown_52w_pct"))
        if dd is not None:
            dist_52w = -abs(dd)
    ret_60d = _sf(ind.get("ret_60d_pct"))
    ret_20d = _sf(ind.get("ret_20d_pct"))
    ret_5d = _sf(ind.get("ret_5d_pct"))
    ov_raw = _sf(item.get("overhead_supply_pct"))
    if ov_raw is None:
        vp_ov = _sf(vp.get("overhead_supply_pct"))
        if vp_ov is not None:
            ov_raw = vp_ov * 100.0 if vp_ov <= 1.0 else vp_ov
    overhang_pct = 0.0 if is_etf_f else (ov_raw if ov_raw is not None else 35.0)

    roe_pct = _sf(val.get("roe_pct"))
    if roe_pct is None:
        roe_pct = _sf(fund_m.get("roe_pct"))
    pe = _sf(val.get("forward_pe")) or _sf(val.get("trailing_pe"))
    disc = _sf(val.get("pe_discount_pct"))

    # Effective RS rank (full-universe batches >=40 strictly enforce cross-section top 25%;
    # small curated slices <40 or single-stock evaluation floor elite absolute RS to prevent leader self-cannibalization)
    eff_rs_rank = _sf(rs_pct_rank)
    if eff_rs_rank is None:
        eff_rs_rank = _sf(item.get("full_universe_rs_pct_rank"))
    if eff_rs_rank is None:
        eff_rs_rank = _sf(item.get("rs_pct_rank"))
    ir60 = _sf(ind.get("resid_ir60"))
    rs_ex = _sf(ind.get("rs_excess60_pct"))
    abs_rs_floor = 0.45
    if bool(ind.get("rs_new_high_60")) or (ir60 is not None and ir60 >= 1.2 and (ret_60d or 0.0) >= 18.0) or (rs_ex is not None and rs_ex >= 12.0):
        abs_rs_floor = 0.84
    elif (ir60 is not None and ir60 >= 0.85 and (ret_60d or 0.0) >= 15.0) or (rs_ex is not None and rs_ex >= 8.0):
        abs_rs_floor = 0.77
    elif ret_60d is not None and ret_60d >= 18.0:
        abs_rs_floor = 0.76
    if eff_rs_rank is None:
        eff_rs_rank = abs_rs_floor
    elif pool_size is not None and pool_size < 40 and abs_rs_floor >= 0.75:
        eff_rs_rank = max(eff_rs_rank, abs_rs_floor)

    # Liquidity / visibility readiness for Track A
    liq_rank = _sf(vm.get("liquidity_pct_rank"))
    if liq_rank is None:
        liq_rank = _sf(item.get("liquidity_pct_rank"))
    avg_amt_yi = _sf(vm.get("avg_amount_20d_yi")) or _sf(item.get("avg_amount_20d_yi"))
    avg_dv_m = _sf(vm.get("avg_dollar_vol_20d_m")) or _sf(item.get("avg_dollar_vol_20d_m"))
    vis_tier = str(vm.get("visibility_tier") or item.get("visibility_tier") or "MID_LIQ")
    vis_boost = float(_sf(vm.get("visibility_boost")) or _sf(item.get("visibility_boost")) or 0.0)

    if vm.get("track_a_liquidity_ok") is not None:
        track_a_liq_ok = bool(vm["track_a_liquidity_ok"])
    elif item.get("track_a_liquidity_ok") is not None:
        track_a_liq_ok = bool(item["track_a_liquidity_ok"])
    elif asset_class == "etf":
        track_a_liq_ok = True
    elif mkt == "CN":
        cap_yi_v = _sf(vm.get("market_cap_yi")) or _sf(item.get("market_cap_yi")) or _sf((item.get("cn_spot_valuation") or {}).get("total_cap_yi"))
        min_cap_req = float(board_info["dyn_min_cap_yi"] or 150.0)
        min_amt_req = float(board_info["dyn_min_amt_yi"] or 8.0)
        cap_ok_fb = (
            (cap_yi_v is not None and cap_yi_v >= min_cap_req)
            if board_info["is_bse"]
            else (cap_yi_v is None or cap_yi_v >= min_cap_req)
        )
        if avg_amt_yi is not None:
            if board_info["is_star"] or board_info["is_bse"]:
                track_a_liq_ok = cap_ok_fb and (avg_amt_yi >= max(10.0, min_amt_req))
            else:
                track_a_liq_ok = cap_ok_fb and ((avg_amt_yi >= 10.0) or (avg_amt_yi >= min_amt_req and (liq_rank or 0.0) >= 0.85))
        elif liq_rank is not None:
            track_a_liq_ok = cap_ok_fb and (not board_info["is_bse"]) and (liq_rank >= 0.85)
        else:
            track_a_liq_ok = cap_ok_fb and (not board_info["is_bse"]) and (vis_tier not in {"COLD_ILLIQUID", "ST_EXCLUDED"})
    else:
        if avg_dv_m is not None:
            track_a_liq_ok = (avg_dv_m >= 250.0) or (avg_dv_m >= 150.0 and (liq_rank or 0.0) >= 0.85)
        elif liq_rank is not None:
            track_a_liq_ok = liq_rank >= 0.85
        else:
            track_a_liq_ok = vis_tier not in {"COLD_ILLIQUID", "ST_EXCLUDED"}

    ev_gate = (
        item["event_gate"]
        if isinstance(item.get("event_gate"), dict) and item["event_gate"].get("gate_action")
        else evaluate_event_risk_gate(item, market=mkt)
    )
    ev_gate_action = str(ev_gate.get("gate_action") or "PASS").upper()

    hard_veto = bool(
        veto.get("blacklist_veto")
        or veto.get("ice_veto")
        or cat == "avoid"
        or ((not is_etf_f) and ev_gate_action == "HARD_VETO")
    )
    osr_val = _sf(item.get("osr"))
    vol_r20 = _sf(ind.get("vol_ratio20")) or _sf(item.get("vol_ratio20")) or 1.0
    sp_pre = item.get("strategy_pod") if isinstance(item.get("strategy_pod"), dict) else {}
    sp_pre_pids = set(sp_pre.get("pod_ids") or ([sp_pre.get("pod_id")] if sp_pre.get("pod_id") else []))
    is_pure_mean_rev_pod = bool(
        (not is_etf_f)
        and bool(sp_pre_pids)
        and sp_pre_pids.issubset({"CN_FREEZE_SURVIVOR", "US_CONNORS_MR"})
    )

    # ---- Track A: RIGHT_SIDE_LEADER Hard Eligibility Gates ----
    block_reasons: list[str] = []
    if hard_veto:
        block_reasons.append(str(ev_gate.get("reason") or "触发硬风控否决/回避") if ev_gate_action == "HARD_VETO" else "触发硬风控否决/回避")
    if (not is_etf_f) and ev_gate_action == "DOWNGRADE_CHASE":
        block_reasons.append(str(ev_gate.get("reason") or "临近财报/事件窗口，严禁右侧突破追高"))
    if cat == "hedge":
        block_reasons.append("属防守避险对冲资产")
    if is_pure_mean_rev_pod:
        block_reasons.append("命中均值回归/冰点活口战术，归入回踩潜伏轨")
    if stage_code == "STAGE_4_DOWNTREND":
        block_reasons.append("处于四阶段下跌通道")
    if dist_52w is None or dist_52w < -20.0:
        d_txt = f"{dist_52w:+.1f}%" if dist_52w is not None else "未知"
        block_reasons.append(f"距52周高点过深({d_txt} < -20%)")
    if ret_60d is None or ret_60d <= 0.0:
        r_txt = f"{ret_60d:+.1f}%" if ret_60d is not None else "未知"
        block_reasons.append(f"60日涨幅未转正({r_txt} <= 0%)")
    if (not is_etf_f) and overhang_pct >= 30.0:
        block_reasons.append(f"上方90日套牢筹码过重({overhang_pct:.0f}% >= 30%)")
    if (not is_etf_f) and bool(item.get("overhead_supply_veto")):
        block_reasons.append("上方筹码密集压制(OSR>=0.85且缩量，否决右侧突破)")
    if (not is_etf_f) and osr_val is not None and osr_val >= 0.60 and vol_r20 < 1.80:
        block_reasons.append(f"上方套牢密集(OSR={osr_val:.2f}>=0.60)且未见>=1.8x倍量突破({vol_r20:.2f}x)")
    if (not is_etf_f) and ir60 is not None and ir60 < 0.0:
        block_reasons.append(f"60日独立残差IR为负({ir60:+.2f}<0，禁标领涨龙头)")
    if eff_rs_rank < 0.75:
        block_reasons.append(f"相对强度RS排名未进前25%({eff_rs_rank*100:.0f}%分位)")
    if not track_a_liq_ok or vis_tier in {"COLD_ILLIQUID", "ST_EXCLUDED"}:
        block_reasons.append("成交额/辨识度未达主线进攻门槛")

    track_a_eligible = len(block_reasons) == 0

    # Board-adaptive parabolic chase redline: MAIN_10 = EMA10 + 2.2*ATR_eod; GEM_STAR_20 = EMA10 + 2.6*ATR_eod
    chase_redline = (
        round(ema10 + chase_atr_mult * atr_eod, 3)
        if (ema10 is not None and atr_eod > 0)
        else (round(ema20 + (chase_atr_mult + 0.5) * atr_eod, 3) if (ema20 is not None and atr_eod > 0) else round(price * 1.12, 3))
    )
    exceeds_chase_redline = bool(price > 0 and chase_redline > 0 and price > chase_redline)
    # In RISK_ON + Track A, exempt conventional positive MA extension penalties below chase_redline
    chase_exemption_active = bool(
        regime_state == "RISK_ON"
        and track_a_eligible
        and not exceeds_chase_redline
    )

    # ---- Track A Score (0..100) ----
    ta_score = 0.0
    if track_a_eligible:
        ta_score = 48.0
        # Closer to 52w high => stronger leadership
        ta_score += max(0.0, (20.0 + float(dist_52w or -20.0)) * 0.65)  # up to +13
        # RS rank (0.75..1.00)
        ta_score += max(0.0, (eff_rs_rank - 0.75) / 0.25) * 14.0
        # Clean overhead (<30%)
        ta_score += max(0.0, (30.0 - overhang_pct) / 30.0) * 10.0
        # Liquidity visibility boost (high-turnover leaders win over obscure tickers)
        ta_score += min(10.0, max(-4.0, (liq_rank or 0.75) * 8.0 + vis_boost * 0.5))
        if stage_code == "STAGE_2_UPTREND":
            ta_score += 5.0
        if bool(ind.get("rs_new_high_60")):
            ta_score += 4.0
        if bool(ind.get("above_bbi", True)):
            ta_score += 3.0
        if int(item.get("mainline_score") or 55) >= 68:
            ta_score += 3.0
        if exceeds_chase_redline:
            ta_score -= 14.0
        sp_ta = item.get("strategy_pod") if isinstance(item.get("strategy_pod"), dict) else {}
        if sp_ta.get("pod_id") and not is_etf_f:
            if str(sp_ta.get("track") or "").upper() == "OFFENSIVE":
                ta_score += 8.0 if bool(sp_ta.get("in_buy_zone", True)) else 4.5
        crowd_ta = _sf(item.get("sector_crowding_pct"))
        qs_ta = item.get("quant_signals") if isinstance(item.get("quant_signals"), dict) else {}
        high_ivol_ta = bool(
            item.get("crowded_high_ivol_penalized")
            or item.get("high_ivol_top_decile")
            or qs_ta.get("high_ivol_top_decile")
        )
        if not is_etf_f and crowd_ta is not None and crowd_ta >= 95.0 and high_ivol_ta:
            ta_score -= 18.0
        if not is_etf_f:
            if osr_val is not None and osr_val >= 0.60:
                ta_score -= (12.0 if osr_val >= 0.85 else (10.0 if osr_val >= 0.78 else 8.0))
            if roe_pct is not None and roe_pct <= 0.0:
                ta_score -= 10.0
            elif pe is not None and pe > 150.0:
                ta_score -= 8.0
        elif _sf(item.get("etf_momentum_score")) is not None:
            ta_score = 0.55 * ta_score + 0.45 * float(item["etf_momentum_score"])
        ta_score = round(max(0.0, min(100.0, ta_score)), 2)

    # ---- Track B: PULLBACK_DIP Eligibility & Turnaround Guard (ETFs exempt from equity ROE/overhang traps) ----
    sp_cur = item.get("strategy_pod") if isinstance(item.get("strategy_pod"), dict) else {}
    sp_pids = set(sp_cur.get("pod_ids") or ([sp_cur.get("pod_id")] if sp_cur.get("pod_id") else []))
    freeze_survivor_pod = bool(
        (not is_etf_f)
        and (
            "CN_FREEZE_SURVIVOR" in sp_pids
            or "US_CONNORS_MR" in sp_pids
            or item.get("freeze_survivor_active")
        )
    )
    us_risk_off_tactical_pod = bool(
        (not is_etf_f)
        and mkt == "US"
        and bool(sp_pids & {"US_CONNORS_MR", "US_PEAD_AVWAP"})
    )
    cn_tactical_pullback_pod = bool(
        (not is_etf_f)
        and mkt == "CN"
        and bool(sp_pids & {"CN_FREEZE_SURVIVOR", "CN_LEADER_FIRST_YIN"})
    )
    has_clean_tactical_pod = bool(
        (not is_etf_f)
        and (freeze_survivor_pod or us_risk_off_tactical_pod or cn_tactical_pullback_pod)
        and not bool(item.get("overhead_supply_veto"))
        and (osr_val is None or osr_val < 0.85)
        and item.get("critique_passed") is not False
        and stage_code != "STAGE_4_DOWNTREND"
    )
    turnaround_watch_only = bool(
        (not is_etf_f)
        and (
            (roe_pct is not None and roe_pct < 0.0)
            or (not has_clean_tactical_pod and osr_val is not None and osr_val >= 0.60 and overhang_pct >= 50.0)
            or (not has_clean_tactical_pod and overhang_pct >= 50.0)
        )
    )
    in_uptrend_pullback = bool(
        not hard_veto
        and stage_code != "STAGE_4_DOWNTREND"
        and (
            bool(ind.get("above_bbi"))
            or bool(ind.get("liquidity_sweep_bull"))
            or bool(item.get("bottom_vol_ignition"))
            or freeze_survivor_pod
            or us_risk_off_tactical_pod
            or cn_tactical_pullback_pod
            or (ema20 is not None and price >= ema20 * 0.96)
        )
    )
    track_b_eligible = bool(
        not hard_veto
        and cat != "hedge"
        and in_uptrend_pullback
        and vis_tier != "ST_EXCLUDED"
    )

    tb_score = 0.0
    osr_tb_penalized = False
    if track_b_eligible:
        conv_sc = float(item.get("conviction_score") or item.get("fusion_score") or 55.0)
        tb_score = conv_sc * 0.72
        if bool((item.get("quant_signals") or {}).get("avwap_sweet_spot")):
            tb_score += 8.0
        if freeze_survivor_pod:
            tb_score += 9.5
        elif sp_cur.get("pod_id") and not is_etf_f:
            tb_score += 7.5 if bool(sp_cur.get("in_buy_zone", True)) else 4.0
        osr_tb = _sf(item.get("osr"))
        if not is_etf_f and osr_tb is not None and osr_tb >= 0.60:
            tb_score -= (12.0 if osr_tb >= 0.85 else (10.0 if osr_tb >= 0.78 else 8.0))
            osr_tb_penalized = True
        if ema20 is not None and price > 0:
            dev20 = abs(price / ema20 - 1.0)
            if dev20 <= 0.03:
                tb_score += 6.0
        if disc is not None and disc >= 12.0 and (pe is None or pe <= 45.0):
            tb_score += 6.0
        tb_score += max(-8.0, min(6.0, vis_boost))
        if turnaround_watch_only:
            tb_score = min(tb_score, 52.0)
        tb_score = round(max(0.0, min(100.0, tb_score)), 2)

    # ---- Assigned Primary Track ----
    if hard_veto:
        assigned: TrackCode = "AVOID"
    elif cat == "hedge":
        assigned = "DEFENSIVE_HEDGE"
    elif track_a_eligible and (regime_state == "RISK_ON" or ta_score >= tb_score - 3.0):
        assigned = "RIGHT_SIDE_LEADER"
    elif turnaround_watch_only:
        assigned = "TURNAROUND_WATCH"
    elif track_b_eligible:
        assigned = "PULLBACK_DIP"
    else:
        assigned = "TURNAROUND_WATCH" if turnaround_watch_only else "PULLBACK_DIP"

    return {
        "assigned_track": assigned,
        "assigned_track_label": TRACK_LABELS_CN[assigned],
        "track_a_eligible": track_a_eligible,
        "track_a_score": ta_score,
        "track_a_block_reasons": block_reasons,
        "track_b_eligible": track_b_eligible,
        "track_b_score": tb_score,
        "turnaround_watch_only": turnaround_watch_only,
        "turnaround_note": "困境反转观察 / 轻仓试探（不得占用主推席位）" if turnaround_watch_only else "",
        "chase_redline": chase_redline,
        "chase_atr_mult": chase_atr_mult,
        "board_regime": board_info["board_regime"],
        "sub_board": board_info["sub_board"],
        "limit_pct": board_info["limit_pct"],
        "exceeds_chase_redline": exceeds_chase_redline,
        "chase_exemption_active": chase_exemption_active,
        "rs_pct_rank": round(eff_rs_rank, 4),
        "liquidity_pct_rank": round(liq_rank, 4) if liq_rank is not None else None,
        "visibility_tier": vis_tier,
        "visibility_boost": vis_boost,
        "is_etf": is_etf_f,
        "is_intraday_t0": bool(track_info["is_intraday_t0"]),
        "etf_settlement_label": str(track_info["etf_settlement_label"]),
        "freeze_survivor_pod": freeze_survivor_pod,
        "us_risk_off_tactical_pod": us_risk_off_tactical_pod,
        "osr_tb_penalized": osr_tb_penalized if track_b_eligible else False,
        "blue_sky_momentum_mode": bool(track_a_eligible and overhang_pct < 20.0),
    }


def route_dual_track_portfolio(
    candidates: list[dict[str, Any]],
    *,
    market: str,
    regime_result: dict[str, Any],
    max_picks: int = 10,
    max_etf_seats: int = 2,
    pod_quotas: Mapping[str, Mapping[str, Any]] | None = None,
    upstream_pod_funnel: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Route top portfolio seats strictly by Market Regime quotas (`RISK_ON` 70/30, `NEUTRAL` 40/60, `RISK_OFF` 0~10/90+)
    with default ETF seat guardrail (`max_etf_seats=2`) and Bayesian Tactical Pod Dynamic Quota Pass (CN + US)."""
    mkt = market.upper()
    state: RegimeState = str(regime_result.get("regime_state") or "NEUTRAL").upper()  # type: ignore[assignment]
    if state not in REGIME_QUOTAS:
        state = "NEUTRAL"

    etf_pod_ids = {"etf_momentum", "CN_ETF_SQUEEZE_FLOW"}

    def _cand_pod_ids(cand: Mapping[str, Any]) -> list[str]:
        sp_c = cand.get("strategy_pod") if isinstance(cand.get("strategy_pod"), Mapping) else {}
        out_p: list[str] = []
        p_main = str(sp_c.get("pod_id") or cand.get("pod_id") or "").strip()
        if p_main and p_main not in etf_pod_ids:
            out_p.append(p_main)
        for p_sub in (sp_c.get("pod_ids") or ()):
            ps = str(p_sub or "").strip()
            if ps and ps not in etf_pod_ids and ps not in out_p:
                out_p.append(ps)
        return out_p

    def _cand_primary_pod_id(cand: Mapping[str, Any]) -> str:
        pids = _cand_pod_ids(cand)
        return pids[0] if pids else ""

    def _resolve_pod_quota(pid: str) -> dict[str, Any]:
        if not pid:
            return {
                "quota_action": "NONE",
                "min_seats": 0,
                "max_seats": max_picks,
                "a_tier_82_exception_seats": 0,
                "score_tilt": 0.0,
                "settled_count": 0,
            }
        raw_q = pod_quotas.get(pid) if isinstance(pod_quotas, Mapping) else None
        if not isinstance(raw_q, Mapping):
            return {
                "quota_action": "PRIOR_NEUTRAL",
                "min_seats": 1,
                "max_seats": 2,
                "a_tier_82_exception_seats": 0,
                "score_tilt": 0.0,
                "settled_count": 0,
            }
        qa = str(raw_q.get("quota_action") or "PRIOR_NEUTRAL").strip().upper()
        default_min = 2 if qa == "EXPANDED" else (0 if qa in {"SHRUNK", "COOLDOWN_0"} else 1)
        default_max = 3 if qa == "EXPANDED" else (1 if qa == "SHRUNK" else (0 if qa == "COOLDOWN_0" else 2))
        ls = int(raw_q.get("loss_streak") or 0)
        default_exc = 1 if (qa == "COOLDOWN_0" and ls == 4) else 0
        return {
            "quota_action": qa,
            "min_seats": max(0, int(raw_q.get("min_seats", default_min))),
            "max_seats": max(0, int(raw_q.get("max_seats", default_max))),
            "a_tier_82_exception_seats": max(0, int(raw_q.get("a_tier_82_exception_seats", default_exc))),
            "score_tilt": float(raw_q.get("score_tilt", 0.0) or 0.0),
            "settled_count": int(raw_q.get("settled_count", 0) or 0),
            "posterior_win_rate": raw_q.get("posterior_win_rate"),
            "posterior_pf": raw_q.get("posterior_pf"),
            "win_streak": int(raw_q.get("win_streak", 0) or 0),
            "loss_streak": ls,
        }

    rs_ranks = compute_cross_section_rs_ranks(candidates)
    pool_sz = len(candidates)
    annotated: list[dict[str, Any]] = []
    for raw in candidates:
        sym = str(raw.get("symbol") or "").upper()
        full_rs = _sf(raw.get("full_universe_rs_pct_rank"))
        pre_rs = _sf(raw.get("rs_pct_rank"))
        eff_rank_in = (
            full_rs
            if full_rs is not None
            else (pre_rs if (pool_sz < 40 and pre_rs is not None) else rs_ranks.get(sym))
        )
        ev_g = (
            raw["event_gate"]
            if isinstance(raw.get("event_gate"), dict) and raw["event_gate"].get("gate_action")
            else evaluate_event_risk_gate(raw, market=mkt)
        )
        cp = dict(raw)
        cp["event_gate"] = ev_g
        prof = dict(
            evaluate_dual_track_profile(
                cp,
                market=mkt,
                regime_state=state,
                rs_pct_rank=eff_rank_in,
                pool_size=pool_sz,
            )
        )
        prim_pid = _cand_primary_pod_id(cp)
        if prim_pid and not prof.get("is_etf"):
            tilt = float(_resolve_pod_quota(prim_pid)["score_tilt"])
            if abs(tilt) > 1e-6:
                if prof.get("track_a_eligible"):
                    prof["track_a_score"] = round(max(0.0, min(100.0, float(prof["track_a_score"]) + tilt)), 2)
                if prof.get("track_b_eligible"):
                    prof["track_b_score"] = round(max(0.0, min(100.0, float(prof["track_b_score"]) + tilt)), 2)
        cp["dual_track"] = prof
        cp["signal_track"] = prof["assigned_track"]
        cp["signal_track_label"] = prof["assigned_track_label"]
        annotated.append(cp)

    # Seat quota computation
    if state == "RISK_ON":
        target_a = int(round(max_picks * 0.70))
        target_b = max_picks - target_a
    elif state == "NEUTRAL":
        target_a = int(round(max_picks * 0.40))
        target_b = max_picks - target_a
    else:  # RISK_OFF: 0~10% Track A strictly
        target_a = 1 if max_picks >= 10 else 0
        target_b = max_picks - target_a

    def _is_primary_disqualified(x: dict[str, Any]) -> bool:
        dt = x["dual_track"]
        if x.get("category") == "avoid" or x.get("conviction_tier") == "D":
            return True
        if x.get("critique_passed") is False:
            return True
        if (x.get("event_gate") or {}).get("gate_action") == "HARD_VETO":
            return True
        if dt.get("visibility_tier") in {"COLD_ILLIQUID", "ST_EXCLUDED"}:
            return True
        if dt.get("turnaround_watch_only"):
            return True
        return False

    def _extract_exec_shares(x: dict[str, Any]) -> int | None:
        dp = x.get("decision_plan")
        if isinstance(dp, dict) and dp.get("exec_shares") is not None:
            return int(dp["exec_shares"])
        if x.get("exec_shares") is not None:
            return int(x["exec_shares"])
        sz = x.get("sizing")
        if isinstance(sz, dict) and sz.get("exec_shares") is not None:
            return int(sz["exec_shares"])
        return None

    def _extract_raw_total_score(x: dict[str, Any]) -> float:
        if x.get("raw_total_score") is not None:
            return float(x["raw_total_score"])
        pil = x.get("pillars")
        if isinstance(pil, dict) and pil.get("raw_total_score") is not None:
            return float(pil["raw_total_score"])
        dp = x.get("decision_plan")
        if isinstance(dp, dict) and dp.get("raw_total_score") is not None:
            return float(dp["raw_total_score"])
        return float(x.get("conviction_score") or 0.0)

    def _is_unexecutable(x: dict[str, Any], sizing_enabled: bool) -> int:
        if not sizing_enabled:
            return 0
        sh = _extract_exec_shares(x)
        return 1 if (sh is not None and sh <= 0) else 0

    track_a_pool = [
        x for x in annotated
        if x["dual_track"]["track_a_eligible"]
        and not _is_primary_disqualified(x)
        and not x["dual_track"]["exceeds_chase_redline"]
        and x.get("conviction_tier") in {"A", "B", None}
    ]
    sizing_enabled_a = any((_extract_exec_shares(x) or 0) > 0 for x in track_a_pool)
    track_a_pool.sort(
        key=lambda x: (
            _is_unexecutable(x, sizing_enabled_a),
            bool(x.get("crowded_high_ivol_penalized")),
            -{"A": 4, "B": 3, "C": 2, "D": 1}.get(str(x.get("conviction_tier") or "B"), 2),
            -float(x["dual_track"]["track_a_score"]),
            -float(x.get("conviction_score") or 0.0),
            -_extract_raw_total_score(x),
            -float(x["dual_track"].get("rs_pct_rank") or 0.0),
            -float(x["dual_track"].get("liquidity_pct_rank") or 0.0),
            str(x.get("symbol") or ""),
        )
    )

    track_b_pool = [
        x for x in annotated
        if (x["dual_track"]["track_b_eligible"] or x["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE")
        and not _is_primary_disqualified(x)
        and x.get("conviction_tier") in {"A", "B", None}
    ]
    sizing_enabled_b = any((_extract_exec_shares(x) or 0) > 0 for x in track_b_pool)
    if state == "RISK_OFF":
        # In RISK_OFF prioritize: 1) defensive hedges, 2) high-liquidity resilient survivors (`CN_FREEZE_SURVIVOR` / `US_CONNORS_MR`), 3) high-safety dips
        track_b_pool.sort(
            key=lambda x: (
                x["dual_track"]["assigned_track"] != "DEFENSIVE_HEDGE",
                not bool(x["dual_track"].get("freeze_survivor_pod")),
                _is_unexecutable(x, sizing_enabled_b),
                -float(x.get("conviction_score") or 0.0),
                -_extract_raw_total_score(x),
                -float(x["dual_track"]["track_b_score"]),
                -float(x["dual_track"].get("rs_pct_rank") or 0.0),
                str(x.get("symbol") or ""),
            )
        )
    else:
        track_b_pool.sort(
            key=lambda x: (
                x["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE",
                _is_unexecutable(x, sizing_enabled_b),
                -float(x["dual_track"]["track_b_score"]),
                -float(x.get("conviction_score") or 0.0),
                -_extract_raw_total_score(x),
                -float(x["dual_track"].get("rs_pct_rank") or 0.0),
                str(x.get("symbol") or ""),
            )
        )

    selected: list[dict[str, Any]] = []
    picked_syms: set[str] = set()
    cluster_cnt: dict[str, int] = {}
    pod_picked_cnt: dict[str, int] = {}
    eff_etf_cap = max(0, int(max_etf_seats))
    etf_picked_cnt = 0

    def _is_cand_etf(cand: dict[str, Any]) -> bool:
        dt_i = cand.get("dual_track") if isinstance(cand.get("dual_track"), dict) else {}
        if dt_i.get("is_etf") is not None:
            return bool(dt_i["is_etf"])
        return bool(classify_asset_track(str(cand.get("symbol") or ""), mkt, cand)["is_etf"])

    def _effective_pod_max_seats(cand: Mapping[str, Any], pid: str) -> int:
        if not pid:
            return max_picks
        pq = _resolve_pod_quota(pid)
        p_max = int(pq["max_seats"])
        if pq["quota_action"] == "COOLDOWN_0" and p_max == 0:
            if (
                int(pq.get("a_tier_82_exception_seats") or 0) >= 1
                and str(cand.get("conviction_tier") or "").upper() == "A"
                and float(cand.get("conviction_score") or 0.0) >= 82.0
            ):
                return 1
        return p_max

    def _try_pick(
        cand: dict[str, Any],
        force_track: TrackCode,
        max_per_cluster: int = 3,
        *,
        allow_etf_overflow: bool = False,
    ) -> bool:
        nonlocal etf_picked_cnt
        sym = str(cand.get("symbol") or "").upper()
        if not sym or sym in picked_syms or len(selected) >= max_picks:
            return False
        is_etf_c = _is_cand_etf(cand)
        if is_etf_c and (not allow_etf_overflow) and etf_picked_cnt >= eff_etf_cap:
            return False
        pod_id_c = "" if is_etf_c else _cand_primary_pod_id(cand)
        if pod_id_c and pod_picked_cnt.get(pod_id_c, 0) >= _effective_pod_max_seats(cand, pod_id_c):
            return False
        cl = str(cand.get("cluster") or "")
        if cl and cluster_cnt.get(cl, 0) >= max_per_cluster:
            return False
        cp = dict(cand)
        cp["signal_track"] = force_track
        cp["signal_track_label"] = TRACK_LABELS_CN[force_track]
        cp["cn_track"] = "DEFENSE" if force_track == "DEFENSIVE_HEDGE" else "OFFENSE"
        cp["cn_track_label"] = TRACK_LABELS_CN[force_track]
        selected.append(cp)
        picked_syms.add(sym)
        if is_etf_c:
            etf_picked_cnt += 1
        elif pod_id_c:
            pod_picked_cnt[pod_id_c] = pod_picked_cnt.get(pod_id_c, 0) + 1
        if cl:
            cluster_cnt[cl] = cluster_cnt.get(cl, 0) + 1
        return True

    sizing_enabled_any = sizing_enabled_a or sizing_enabled_b

    def _build_qualified_tactical_pod_pool(
        source_pool: list[dict[str, Any]],
        allowed_pods: set[str],
        *,
        sizing_on: bool,
        score_field: str = "track_b_score",
    ) -> list[dict[str, Any]]:
        out_p: list[dict[str, Any]] = []
        for x in source_pool:
            sym_x = str(x.get("symbol") or "").upper()
            if not sym_x or sym_x in picked_syms:
                continue
            if _is_cand_etf(x) or _is_primary_disqualified(x):
                continue
            if x.get("conviction_tier") not in {"A", "B", None}:
                continue
            osr_x = _sf(x.get("osr"))
            if score_field == "track_a_score":
                if osr_x is not None and osr_x >= 0.60:
                    continue
            else:
                if bool(x.get("overhead_supply_veto")) or x.get("critique_passed") is False:
                    continue
                if osr_x is not None and osr_x >= 0.85:
                    continue
            if (x.get("event_gate") or {}).get("gate_action") == "HARD_VETO":
                continue
            if _is_unexecutable(x, sizing_on) != 0:
                continue
            pids_x = set(_cand_pod_ids(x))
            if not (pids_x & allowed_pods):
                continue
            prim_x = _cand_primary_pod_id(x)
            pq_x = _resolve_pod_quota(prim_x)
            if pq_x["quota_action"] == "COOLDOWN_0":
                continue
            if prim_x and pod_picked_cnt.get(prim_x, 0) >= _effective_pod_max_seats(x, prim_x):
                continue
            out_p.append(x)

        out_p.sort(
            key=lambda x: (
                bool((_sf(x.get("osr")) or 0.0) >= 0.60),
                _resolve_pod_quota(_cand_primary_pod_id(x))["quota_action"] != "EXPANDED",
                -float(x["dual_track"].get(score_field) or 0.0),
                -float(x.get("conviction_score") or 0.0),
                -float((x.get("strategy_pod") or {}).get("pod_score") or 0.0),
                -_extract_raw_total_score(x),
                str(x.get("symbol") or ""),
            )
        )
        return out_p

    def _compute_elastic_pod_floor(
        qual_pool: list[dict[str, Any]],
        *,
        base_floor: int,
        expanded_cap: int,
        slot_cap: int,
    ) -> int:
        if max_picks < 6 or not qual_pool or slot_cap <= 0:
            return 0
        active_pids = {_cand_primary_pod_id(x) for x in qual_pool if _cand_primary_pod_id(x)}
        if not active_pids:
            return 0
        rem_cap = 0
        actions: set[str] = set()
        for pid in active_pids:
            pq = _resolve_pod_quota(pid)
            actions.add(str(pq["quota_action"]))
            rem_cap += max(0, int(pq["max_seats"]) - pod_picked_cnt.get(pid, 0))
        if rem_cap <= 0:
            return 0
        if "EXPANDED" in actions:
            desired = expanded_cap
        elif actions <= {"SHRUNK"}:
            desired = min(1, rem_cap)
        else:
            desired = base_floor
        return max(0, min(desired, slot_cap, rem_cap, len(qual_pool)))

    computed_pod_floor = 0
    a_filled = 0
    b_filled = 0
    regime_allowed_pods: set[str] = set()
    qual_pod_syms: set[str] = set()

    if state == "RISK_ON":
        ro_pods = (
            {"CN_LEADER_FIRST_YIN", "CN_LOCK_LEFT_PEAK", "CN_20CM_HTF", "CN_FREEZE_SURVIVOR"}
            if mkt == "CN"
            else {"US_PEAD_AVWAP", "US_VCP_PIVOT", "US_CONNORS_MR"}
        )
        regime_allowed_pods = set(ro_pods)
        qual_a_pods = _build_qualified_tactical_pod_pool(
            track_a_pool,
            ro_pods,
            sizing_on=sizing_enabled_a,
            score_field="track_a_score",
        )
        qual_b_pods = _build_qualified_tactical_pod_pool(
            track_b_pool,
            ro_pods,
            sizing_on=sizing_enabled_b,
            score_field="track_b_score",
        )
        qual_pod_syms = {
            str(x.get("symbol") or "").upper()
            for x in (qual_a_pods + qual_b_pods)
            if x.get("symbol")
        }
        computed_pod_floor = _compute_elastic_pod_floor(
            qual_a_pods + [x for x in qual_b_pods if x["symbol"] not in {y["symbol"] for y in qual_a_pods}],
            base_floor=2,
            expanded_cap=min(5, max_picks // 2),
            slot_cap=max_picks,
        )
        pod_a_reserve = min(target_a, computed_pod_floor, len(qual_a_pods))
        non_pod_a_cap = max(0, target_a - pod_a_reserve)
        non_pod_a_used = 0
        for cand in track_a_pool:
            if a_filled >= target_a:
                break
            is_q_pod = cand in qual_a_pods
            if (not is_q_pod) and non_pod_a_used >= non_pod_a_cap:
                continue
            if _try_pick(cand, "RIGHT_SIDE_LEADER"):
                a_filled += 1
                if not is_q_pod:
                    non_pod_a_used += 1
        for cand in qual_a_pods:
            if a_filled >= target_a:
                break
            if _try_pick(cand, "RIGHT_SIDE_LEADER"):
                a_filled += 1
        for cand in track_a_pool:
            if a_filled >= target_a:
                break
            if _try_pick(cand, "RIGHT_SIDE_LEADER"):
                a_filled += 1

        rem_pod_floor_b = max(0, computed_pod_floor - sum(pod_picked_cnt.values()))
        qual_b_rem = _build_qualified_tactical_pod_pool(
            track_b_pool,
            ro_pods,
            sizing_on=sizing_enabled_b,
            score_field="track_b_score",
        )
        pod_b_target = min(target_b, rem_pod_floor_b, len(qual_b_rem))
        pod_b_done = 0
        for cand in qual_b_rem:
            if pod_b_done >= pod_b_target or b_filled >= target_b:
                break
            if _try_pick(cand, "PULLBACK_DIP"):
                b_filled += 1
                pod_b_done += 1
        for cand in track_b_pool:
            if b_filled >= target_b:
                break
            tr: TrackCode = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
            if _try_pick(cand, tr):
                b_filled += 1
        for cand in track_a_pool:
            if len(selected) >= max_picks:
                break
            if _try_pick(cand, "RIGHT_SIDE_LEADER"):
                a_filled += 1
        for cand in track_b_pool:
            if len(selected) >= max_picks:
                break
            tr = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
            if _try_pick(cand, tr):
                b_filled += 1
        if len(selected) < max_picks:
            for cand in track_a_pool:
                if len(selected) >= max_picks:
                    break
                if _try_pick(cand, "RIGHT_SIDE_LEADER", allow_etf_overflow=True):
                    a_filled += 1
            for cand in track_b_pool:
                if len(selected) >= max_picks:
                    break
                tr = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
                if _try_pick(cand, tr, allow_etf_overflow=True):
                    b_filled += 1
    elif state == "NEUTRAL":
        for cand in track_a_pool:
            if a_filled >= target_a:
                break
            if _try_pick(cand, "RIGHT_SIDE_LEADER"):
                a_filled += 1

        # Elastic Tactical Pod Quota Pass on Track B (60%): reserve 0~3 seats for clean tactical pullback/freeze pods
        # so 6 static low-PE mega-cap white horses cannot monopolize 100% of Track B seats when pods are healthy.
        neu_b_pods = (
            {"CN_FREEZE_SURVIVOR", "CN_LEADER_FIRST_YIN", "CN_LOCK_LEFT_PEAK"}
            if mkt == "CN"
            else {"US_CONNORS_MR", "US_PEAD_AVWAP"}
        )
        regime_allowed_pods = set(neu_b_pods)
        pre_picked_pod_syms = {
            str(x.get("symbol") or "").upper()
            for x in selected
            if not _is_cand_etf(x) and bool(set(_cand_pod_ids(x)) & neu_b_pods)
        }
        tb_pod_pool = _build_qualified_tactical_pod_pool(
            track_b_pool,
            neu_b_pods,
            sizing_on=sizing_enabled_b,
            score_field="track_b_score",
        )
        qual_pod_syms = pre_picked_pod_syms | {
            str(x.get("symbol") or "").upper() for x in tb_pod_pool if x.get("symbol")
        }
        computed_pod_floor = _compute_elastic_pod_floor(
            tb_pod_pool,
            base_floor=2,
            expanded_cap=min(3, target_b),
            slot_cap=target_b,
        )
        pod_b_filled = 0
        for cand in tb_pod_pool:
            if pod_b_filled >= computed_pod_floor or b_filled >= target_b or len(selected) >= max_picks:
                break
            if _try_pick(cand, "PULLBACK_DIP"):
                pod_b_filled += 1
                b_filled += 1

        for cand in track_b_pool:
            if b_filled >= target_b:
                break
            tr = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
            if _try_pick(cand, tr):
                b_filled += 1
        for cand in track_b_pool:
            if len(selected) >= max_picks:
                break
            tr = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
            if _try_pick(cand, tr):
                b_filled += 1
        for cand in track_a_pool:
            if len(selected) >= max_picks:
                break
            if _try_pick(cand, "RIGHT_SIDE_LEADER"):
                a_filled += 1
        if len(selected) < max_picks:
            for cand in track_b_pool:
                if len(selected) >= max_picks:
                    break
                tr = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
                if _try_pick(cand, tr, allow_etf_overflow=True):
                    b_filled += 1
            for cand in track_a_pool:
                if len(selected) >= max_picks:
                    break
                if _try_pick(cand, "RIGHT_SIDE_LEADER", allow_etf_overflow=True):
                    a_filled += 1
    else:  # RISK_OFF: Unified CN + US Elastic Tactical Pod Quota Pass
        roff_pods = (
            {"CN_FREEZE_SURVIVOR", "CN_LEADER_FIRST_YIN"}
            if mkt == "CN"
            else {"US_CONNORS_MR", "US_PEAD_AVWAP"}
        )
        regime_allowed_pods = set(roff_pods)
        roff_pod_pool = _build_qualified_tactical_pod_pool(
            annotated,
            roff_pods,
            sizing_on=sizing_enabled_any,
            score_field="track_b_score",
        )
        qual_pod_syms = {str(x.get("symbol") or "").upper() for x in roff_pod_pool if x.get("symbol")}
        computed_pod_floor = _compute_elastic_pod_floor(
            roff_pod_pool,
            base_floor=2,
            expanded_cap=min(4, target_b),
            slot_cap=min(4, target_b),
        )
        hedge_first_cap = max(0, min(eff_etf_cap, 2, max_picks - computed_pod_floor))
        for cand in track_b_pool:
            if b_filled >= target_b or etf_picked_cnt >= hedge_first_cap:
                break
            if cand["dual_track"]["assigned_track"] != "DEFENSIVE_HEDGE":
                continue
            if _try_pick(cand, "DEFENSIVE_HEDGE"):
                b_filled += 1

        pod_filled = 0
        for cand in roff_pod_pool:
            if pod_filled >= computed_pod_floor or len(selected) >= max_picks:
                break
            pids_c = set(_cand_pod_ids(cand))
            use_leader_trk = bool(
                (
                    ("US_PEAD_AVWAP" in pids_c and "US_CONNORS_MR" not in pids_c)
                    or ("CN_LEADER_FIRST_YIN" in pids_c and "CN_FREEZE_SURVIVOR" not in pids_c)
                )
                and cand["dual_track"]["track_a_eligible"]
                and not cand["dual_track"]["exceeds_chase_redline"]
            )
            tr_pod: TrackCode = "RIGHT_SIDE_LEADER" if use_leader_trk else "PULLBACK_DIP"
            if _try_pick(cand, tr_pod):
                pod_filled += 1
                if tr_pod == "RIGHT_SIDE_LEADER":
                    a_filled += 1
                else:
                    b_filled += 1

        for cand in track_b_pool:
            if b_filled >= target_b or len(selected) >= max_picks:
                break
            tr = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
            if _try_pick(cand, tr):
                b_filled += 1
        for cand in track_a_pool:
            if a_filled >= target_a or len(selected) >= max_picks:
                break
            if float(cand["dual_track"]["track_a_score"]) >= 80.0 and _try_pick(cand, "RIGHT_SIDE_LEADER"):
                a_filled += 1
        if len(selected) < max_picks:
            for cand in track_b_pool:
                if len(selected) >= max_picks:
                    break
                tr = "DEFENSIVE_HEDGE" if cand["dual_track"]["assigned_track"] == "DEFENSIVE_HEDGE" else "PULLBACK_DIP"
                if _try_pick(cand, tr, allow_etf_overflow=True):
                    b_filled += 1

    # Watchlist bucket for turnaround / heavy-overhang stocks (strictly separated from primary seats)
    turnaround_watch = [x for x in annotated if x["dual_track"]["turnaround_watch_only"]]

    a_cnt = sum(1 for x in selected if x.get("signal_track") == "RIGHT_SIDE_LEADER")
    b_cnt = sum(1 for x in selected if x.get("signal_track") == "PULLBACK_DIP")
    h_cnt = sum(1 for x in selected if x.get("signal_track") == "DEFENSIVE_HEDGE")
    board_counts: dict[str, int] = {}
    for x in selected[:max_picks]:
        sb = str((x.get("dual_track") or {}).get("sub_board") or classify_cn_board_regime(str(x.get("symbol") or ""), mkt, str(x.get("asset_class") or "equity"))["sub_board"])
        board_counts[sb] = board_counts.get(sb, 0) + 1

    tracked_quota_pids: list[str] = []
    if isinstance(pod_quotas, Mapping):
        for k_p in pod_quotas:
            ks = str(k_p).strip()
            if ks and ks not in tracked_quota_pids:
                tracked_quota_pids.append(ks)
    for x in annotated:
        p_x = _cand_primary_pod_id(x)
        if p_x and p_x not in tracked_quota_pids:
            tracked_quota_pids.append(p_x)
    quotas_summary = {pid: _resolve_pod_quota(pid) for pid in tracked_quota_pids}

    clean_pod_equities = [
        x for x in annotated if not _is_cand_etf(x) and bool(_cand_pod_ids(x))
    ]
    clean_pod_cnt = len(clean_pod_equities)
    up_f = upstream_pod_funnel if isinstance(upstream_pod_funnel, Mapping) else {}
    enriched_pod_cnt = int(up_f.get("enriched_pod_equities", clean_pod_cnt))
    funnel_drops: dict[str, int] = {
        str(k): int(v)
        for k, v in (up_f.get("drop_reasons") or {}).items()
        if int(v or 0) > 0
    }
    for x in clean_pod_equities:
        sym_f = str(x.get("symbol") or "").upper()
        if sym_f in qual_pod_syms:
            continue
        pids_f = set(_cand_pod_ids(x))
        prim_f = _cand_primary_pod_id(x)
        dt_f = x["dual_track"]
        osr_f = _sf(x.get("osr"))
        if not (pids_f & regime_allowed_pods):
            d_rsn = "pod_not_in_regime_whitelist"
        elif x.get("category") == "avoid" or x.get("conviction_tier") == "D":
            d_rsn = "avoid_or_d_tier"
        elif x.get("critique_passed") is False:
            d_rsn = "self_critique_veto"
        elif (x.get("event_gate") or {}).get("gate_action") == "HARD_VETO":
            d_rsn = "event_hard_veto"
        elif bool(x.get("overhead_supply_veto")) or (osr_f is not None and osr_f >= 0.85):
            d_rsn = "overhead_supply_veto_ge_085"
        elif x.get("conviction_tier") not in {"A", "B", None}:
            d_rsn = "tier_below_b"
        elif dt_f.get("turnaround_watch_only"):
            d_rsn = "turnaround_watch_only"
        elif dt_f.get("visibility_tier") in {"COLD_ILLIQUID", "ST_EXCLUDED"}:
            d_rsn = "illiquid_or_st"
        elif _resolve_pod_quota(prim_f)["quota_action"] == "COOLDOWN_0":
            d_rsn = "pod_cooldown_0"
        elif _is_unexecutable(x, sizing_enabled_any) != 0:
            d_rsn = "zero_exec_shares"
        elif state == "NEUTRAL" and not dt_f.get("track_b_eligible"):
            d_rsn = "track_b_ineligible"
        elif state == "RISK_ON" and not (
            (dt_f.get("track_a_eligible") and not dt_f.get("exceeds_chase_redline") and (osr_f is None or osr_f < 0.60))
            or dt_f.get("track_b_eligible")
        ):
            d_rsn = "track_ineligible_or_osr"
        else:
            d_rsn = "pod_max_seats_or_other"
        funnel_drops[d_rsn] = funnel_drops.get(d_rsn, 0) + 1

    pod_funnel_audit = {
        "enriched_pod_equities": enriched_pod_cnt,
        "clean_pool_pod_equities": clean_pod_cnt,
        "qualified_pod_pool": len(qual_pod_syms),
        "drop_reasons": funnel_drops,
    }

    meta = {
        "regime_state": state,
        "target_track_a_slots": target_a,
        "target_track_b_slots": target_b,
        "actual_track_a_count": a_cnt,
        "actual_track_b_count": b_cnt,
        "actual_hedge_count": h_cnt,
        "etf_seat_count": etf_picked_cnt,
        "max_etf_seats": eff_etf_cap,
        "board_counts": board_counts,
        "turnaround_excluded_count": len(turnaround_watch),
        "pod_quota_routing": {
            "market": mkt,
            "regime_state": state,
            "pod_floor_target": computed_pod_floor,
            "pod_seats_filled": sum(pod_picked_cnt.values()),
            "picked_by_pod": dict(pod_picked_cnt),
            "pod_funnel_audit": pod_funnel_audit,
            "quotas": quotas_summary,
        },
        "cash_defense_recommended": bool(state == "RISK_OFF" and (a_cnt + b_cnt) <= 1),
        "cash_defense_message": (
            "市场处于 RISK_OFF 防守避险状态，严格收缩追高进攻仓位，优先保留现金或仅配置高安全边际红利/国债/黄金对冲。"
            if state == "RISK_OFF"
            else ""
        ),
    }
    return selected[:max_picks], meta
