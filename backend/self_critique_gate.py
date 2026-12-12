"""Deterministic Overhead Supply Veto & Counterfactual Card Consistency Gate (Phase 3A).

Pure, zero-network, zero-PYTEST_CURRENT_TEST production gate executed before candidates
enter `top_picks` 10 seats (and mirrored identically in single-stock `analyze_stock`):
  1. Overhead Supply Ratio (`compute_overhead_supply_ratio`):
     - Equities only (`is_etf=True` immediately exempts and returns `0.0`).
     - Decays historical volume above current close `[close * 1.03, close * 1.18]` by
       `w_i = 0.985 ** age_in_bars` and normalizes by `20 * ma20_vol * recent_weight_mean`.
     - When `osr >= 0.85` and `vol_thrust = ma5_vol / ma20_vol < 1.35`, vetoes all right-side
       leader/breakout pods (`veto_reason="overhead_supply_heavy"`), ejecting non-reversal
       candidates from `top_picks` and stamping `"上方筹码密集压制"` on narrow-stop bounces.
  2. Counterfactual Card Polarity Self-Consistency (`enforce_card_consistency`):
     - Rule 1: `resid_ir60 < 0` (or negative medium-term relative momentum) forbids `leader`
       seats and "领涨龙头/主升" tags (re-aligns pivot reversals or vetoes).
     - Rule 2: `price_pos_60d > 0.70` or `close / ma20 - 1 > 0.12` forbids "底部启动 /
       低位潜伏 / 底部吸筹" copy, re-aligning to "趋势中继" or "高位博弈".
     - Rule 3: High-valuation / loss-making risk flags forbid "高安全边际 / 低估价值底"
       copy, converging to "技术博弈·严守止损纪律".
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from backend.holding_lifecycle import classify_asset_track

OSR_MIN_BARS = 30
OSR_DEFAULT_WINDOW = 120
OSR_DECAY_BASE = 0.985
OSR_BAND_LOW_MULT = 1.03
OSR_BAND_HIGH_MULT = 1.18
OSR_VETO_THRESHOLD = 0.85
OSR_VOL_THRUST_LIBERATION = 1.35
HIGH_POS_60D_THRESHOLD = 0.70
HIGH_MA20_EXT_THRESHOLD = 0.12

LEADER_BREAKOUT_POD_IDS: frozenset[str] = frozenset({
    "US_PEAD_AVWAP",
    "US_VCP_PIVOT",
    "CN_LEADER_FIRST_YIN",
    "CN_LOCK_LEFT_PEAK",
    "CN_20CM_HTF",
})
REVERSAL_POD_IDS: frozenset[str] = frozenset({"US_CONNORS_MR", "CN_FREEZE_SURVIVOR"})

_OVERHEAD_BREAKOUT_RE = re.compile(
    r"突破主升|右侧主升|主升突破|上方无阻力|无明显阻力|阻力真空|蓝天行情"
)
_LEADER_LABEL_RE = re.compile(
    r"领涨龙头|右侧主升|主线进攻突破轨|主升突破|主升通道|主升浪|强势领涨|领涨|领跑"
)
_BOTTOM_IGNITION_RE = re.compile(
    r"低位出现机构放量点火|底部放量点火|低位放量点火|底部启动|低位潜伏|底部吸筹|底部点火"
)
_VALUATION_SAFE_RE = re.compile(
    r"高安全边际|深度低估安全垫|低估安全垫|低估价值底|低估价值|安全边际高|安全边际充足|价值洼地|估值低估|估值便宜"
)
_VALUATION_RISK_TEXT_RE = re.compile(
    r"高估值|估值偏高|估值过热|亏损|扣非净利为负|ROE<=0|未稳态盈利|同业溢价|极度溢价|财报质量D|估值风险"
)


def _sf(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _extract_hlcv_arrays(
    df_or_high: pd.DataFrame | Mapping[str, Any] | np.ndarray | Sequence[float] | None,
    low: np.ndarray | Sequence[float] | None = None,
    close: np.ndarray | Sequence[float] | None = None,
    volume: np.ndarray | Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    empty = np.empty(0, dtype=np.float64)
    if df_or_high is None:
        return empty, empty, empty, empty
    if isinstance(df_or_high, pd.DataFrame):
        if df_or_high.empty:
            return empty, empty, empty, empty
        col_map = {str(c).lower(): c for c in df_or_high.columns}
        c_key = col_map.get("close") or col_map.get("raw_close")
        if "high" not in col_map or "low" not in col_map or c_key is None or "volume" not in col_map:
            return empty, empty, empty, empty
        h = pd.to_numeric(df_or_high[col_map["high"]], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        low_arr = pd.to_numeric(df_or_high[col_map["low"]], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        c = pd.to_numeric(df_or_high[c_key], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        v = pd.to_numeric(df_or_high[col_map["volume"]], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    elif isinstance(df_or_high, Mapping):
        if not all(k in df_or_high for k in ("high", "low", "close", "volume")):
            return empty, empty, empty, empty
        h = np.asarray(df_or_high["high"], dtype=np.float64)
        low_arr = np.asarray(df_or_high["low"], dtype=np.float64)
        c = np.asarray(df_or_high["close"], dtype=np.float64)
        v = np.asarray(df_or_high["volume"], dtype=np.float64)
    else:
        if low is None or close is None or volume is None:
            return empty, empty, empty, empty
        h = np.asarray(df_or_high, dtype=np.float64)
        low_arr = np.asarray(low, dtype=np.float64)
        c = np.asarray(close, dtype=np.float64)
        v = np.asarray(volume, dtype=np.float64)

    n = min(len(h), len(low_arr), len(c), len(v))
    if n <= 0:
        return empty, empty, empty, empty
    h, low_arr, c, v = h[-n:], low_arr[-n:], c[-n:], v[-n:]
    valid = np.isfinite(h) & np.isfinite(low_arr) & np.isfinite(c) & np.isfinite(v) & (c > 0.0)
    if not np.all(valid):
        h, low_arr, c, v = h[valid], low_arr[valid], c[valid], v[valid]
    return h, low_arr, c, v


def compute_overhead_supply_metrics(
    df_or_high: pd.DataFrame | Mapping[str, Any] | np.ndarray | Sequence[float] | None,
    low: np.ndarray | Sequence[float] | None = None,
    close: np.ndarray | Sequence[float] | None = None,
    volume: np.ndarray | Sequence[float] | None = None,
    *,
    is_etf: bool = False,
    window: int = OSR_DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Compute time-decayed Overhead Supply Ratio (`osr`) and 5d/20d volume thrust (`vol_thrust`).

    - ETFs (`is_etf=True`) are strictly exempt (`osr=0.0`, `overhead_veto=False`).
    - Fewer than 30 bars safely degrade to `osr=0.0` without raising.
    """
    if is_etf:
        return {
            "osr": 0.0,
            "vol_thrust": 1.0,
            "trapped_vol": 0.0,
            "digest_cap": 0.0,
            "ma5_vol": 0.0,
            "ma20_vol": 0.0,
            "bars_used": 0,
            "overhead_veto": False,
            "exempt": True,
        }

    h, low_arr, c, v = _extract_hlcv_arrays(df_or_high, low, close, volume)
    if len(c) < OSR_MIN_BARS:
        return {
            "osr": 0.0,
            "vol_thrust": 1.0,
            "trapped_vol": 0.0,
            "digest_cap": 0.0,
            "ma5_vol": 0.0,
            "ma20_vol": 0.0,
            "bars_used": int(len(c)),
            "overhead_veto": False,
            "exempt": False,
        }

    eff_win = max(40, min(120, int(window)))
    m = min(len(c), eff_win)
    h_w = h[-m:]
    l_w = low_arr[-m:]
    c_w = c[-m:]
    v_w = np.maximum(v[-m:], 0.0)

    close_now = float(c_w[-1])
    if close_now <= 0.0:
        return {
            "osr": 0.0,
            "vol_thrust": 1.0,
            "trapped_vol": 0.0,
            "digest_cap": 0.0,
            "ma5_vol": 0.0,
            "ma20_vol": 0.0,
            "bars_used": m,
            "overhead_veto": False,
            "exempt": False,
        }

    tp = (h_w + l_w + c_w) / 3.0
    ages = np.arange(m - 1, -1, -1, dtype=np.float64)
    weights = np.power(OSR_DECAY_BASE, ages)

    lo_band = close_now * OSR_BAND_LOW_MULT
    hi_band = close_now * OSR_BAND_HIGH_MULT
    in_overhead = (tp >= lo_band) & (tp <= hi_band)
    trapped_vol = float(np.sum(v_w[in_overhead] * weights[in_overhead]))

    ma20_vol = float(np.mean(v_w[-20:]))
    ma5_vol = float(np.mean(v_w[-5:]))
    recent_weight_mean = float(np.mean(weights[-20:]))
    digest_cap = max(20.0 * ma20_vol * recent_weight_mean, 1e-9)

    osr = trapped_vol / digest_cap
    vol_thrust = ma5_vol / max(ma20_vol, 1e-9)
    overhead_veto = bool(osr >= OSR_VETO_THRESHOLD and vol_thrust < OSR_VOL_THRUST_LIBERATION)

    return {
        "osr": round(float(osr), 4),
        "vol_thrust": round(float(vol_thrust), 4),
        "trapped_vol": round(trapped_vol, 2),
        "digest_cap": round(digest_cap, 2),
        "ma5_vol": round(ma5_vol, 2),
        "ma20_vol": round(ma20_vol, 2),
        "bars_used": m,
        "overhead_veto": overhead_veto,
        "exempt": False,
    }


def compute_overhead_supply_ratio(
    df_or_high: pd.DataFrame | Mapping[str, Any] | np.ndarray | Sequence[float] | None,
    low: np.ndarray | Sequence[float] | None = None,
    close: np.ndarray | Sequence[float] | None = None,
    volume: np.ndarray | Sequence[float] | None = None,
    *,
    is_etf: bool = False,
    window: int = OSR_DEFAULT_WINDOW,
) -> float:
    """Return time-decayed Overhead Supply Ratio (`osr`) for equities; `0.0` for ETFs or <30 bars."""
    return float(
        compute_overhead_supply_metrics(
            df_or_high,
            low,
            close,
            volume,
            is_etf=is_etf,
            window=window,
        )["osr"]
    )


def _rewrite_card_texts(
    card: dict[str, Any],
    pattern: re.Pattern[str],
    replacement: str,
    *,
    fields: tuple[str, ...],
) -> bool:
    changed = False
    for key in fields:
        val = card.get(key)
        if isinstance(val, str) and val and pattern.search(val):
            card[key] = pattern.sub(replacement, val)
            changed = True

    reasoning = card.get("reasoning")
    if isinstance(reasoning, dict):
        r_copy = dict(reasoning)
        r_changed = False
        for rk in ("short_why", "one_liner", "why_now", "execution"):
            rv = r_copy.get(rk)
            if isinstance(rv, str) and rv and pattern.search(rv):
                r_copy[rk] = pattern.sub(replacement, rv)
                r_changed = True
        if r_changed:
            card["reasoning"] = r_copy
            changed = True

    sp = card.get("strategy_pod")
    if isinstance(sp, dict):
        tt = sp.get("tactical_tag")
        if isinstance(tt, str) and tt and pattern.search(tt):
            sp_copy = dict(sp)
            sp_copy["tactical_tag"] = pattern.sub(replacement, tt)
            card["strategy_pod"] = sp_copy
            changed = True
            qs = card.get("quant_signals")
            if isinstance(qs, dict):
                qs_copy = dict(qs)
                qs_copy["tactical_tag"] = sp_copy["tactical_tag"]
                card["quant_signals"] = qs_copy

    for list_k in ("triggered_labels", "short_playbooks"):
        arr = card.get(list_k)
        if isinstance(arr, list) and arr:
            new_arr = [
                pattern.sub(replacement, str(x)) if isinstance(x, str) else x
                for x in arr
            ]
            if new_arr != arr:
                card[list_k] = new_arr
                changed = True
    return changed


def _append_resistance_note(card: dict[str, Any], note: str) -> None:
    if not note:
        return
    notes = list(card.get("core_resistance_notes") or [])
    if note not in notes:
        notes.insert(0, note)
    card["core_resistance_notes"] = notes

    rn = str(card.get("risk_note") or "").strip()
    if note not in rn:
        card["risk_note"] = f"{note}；{rn}" if rn else note

    reasoning = card.get("reasoning")
    if isinstance(reasoning, dict):
        r_cp = dict(reasoning)
        r_notes = list(r_cp.get("core_resistance_notes") or [])
        if note not in r_notes:
            r_notes.insert(0, note)
        r_cp["core_resistance_notes"] = r_notes
        card["reasoning"] = r_cp

    dp = card.get("decision_plan")
    if isinstance(dp, dict):
        dp_cp = dict(dp)
        dp_notes = list(dp_cp.get("core_resistance_notes") or [])
        if note not in dp_notes:
            dp_notes.insert(0, note)
        dp_cp["core_resistance_notes"] = dp_notes
        card["decision_plan"] = dp_cp


def _append_quant_badge(card: dict[str, Any], *, key: str, label: str, tone: str, tip: str) -> None:
    badges = list(card.get("quant_badges") or [])
    if not any(isinstance(b, dict) and b.get("key") == key for b in badges):
        badges.append({"key": key, "label": label, "tone": tone, "tip": tip})
        card["quant_badges"] = badges


def _strip_leader_breakout_pod(card: dict[str, Any]) -> bool:
    sp = card.get("strategy_pod")
    if not isinstance(sp, dict):
        return False
    pid = str(sp.get("pod_id") or "")
    pids = [str(p) for p in (sp.get("pod_ids") or ([pid] if pid else []))]
    trk = str(sp.get("track") or "").upper()
    if pid in LEADER_BREAKOUT_POD_IDS or any(p in LEADER_BREAKOUT_POD_IDS for p in pids) or trk == "OFFENSIVE":
        card["strategy_pod"] = None
        qs = card.get("quant_signals")
        if isinstance(qs, dict):
            qs_cp = dict(qs)
            for k in ("pod_id", "pod_ids", "tactical_tag", "pod_in_buy_zone"):
                qs_cp.pop(k, None)
            card["quant_signals"] = qs_cp
        return True
    return False


def _has_narrow_reversal_contract(card: Mapping[str, Any]) -> bool:
    if bool(card.get("has_narrow_reversal_contract")):
        return True
    cat = str(card.get("category") or "").lower()
    trk = str(card.get("signal_track") or "").upper()
    act = str(card.get("action") or "").upper()
    sp = card.get("strategy_pod") if isinstance(card.get("strategy_pod"), Mapping) else {}
    pid = str(sp.get("pod_id") or "")
    if cat == "leader" or trk == "RIGHT_SIDE_LEADER" or act == "BUY_BREAKOUT" or pid in LEADER_BREAKOUT_POD_IDS:
        return False

    ind = card.get("indicators") if isinstance(card.get("indicators"), Mapping) else {}
    is_rev_setup = bool(
        pid in REVERSAL_POD_IDS
        or cat in {"dip", "ignition"}
        or trk == "PULLBACK_DIP"
        or ind.get("liquidity_sweep_bull")
        or card.get("bottom_vol_ignition")
    )
    if not is_rev_setup:
        return False

    tp = card.get("trade_plan") if isinstance(card.get("trade_plan"), Mapping) else {}
    stop_pct = _sf(tp.get("stop_pct_from_now"))
    if stop_pct is None:
        px = _sf(tp.get("price")) or _sf(card.get("price"))
        sl = _sf(tp.get("stop_loss")) or _sf(card.get("stop_loss"))
        if px and sl and px > sl > 0:
            stop_pct = ((px - sl) / px) * 100.0
    if stop_pct is None and isinstance(sp.get("exit_contract"), Mapping):
        ec_sl = _sf(sp["exit_contract"].get("stop_price"))
        ec_px = _sf(sp.get("last_close")) or _sf(tp.get("price"))
        if ec_px and ec_sl and ec_px > ec_sl > 0:
            stop_pct = ((ec_px - ec_sl) / ec_px) * 100.0
    return bool(stop_pct is not None and 0.0 < stop_pct <= 5.5)


def _detect_valuation_or_loss_risk(card: Mapping[str, Any]) -> bool:
    for b_key in ("valuation_risk", "high_valuation_warning", "loss_risk", "is_loss_making"):
        if bool(card.get(b_key)):
            return True

    val = card.get("valuation") or card.get("setup_valuation") or {}
    if isinstance(val, Mapping):
        pe = _sf(val.get("forward_pe")) or _sf(val.get("trailing_pe")) or _sf(val.get("pe"))
        disc = _sf(val.get("pe_discount_pct"))
        peer_prem = _sf(val.get("peer_premium_pct"))
        roe = _sf(val.get("roe_pct"))
        ded_np = _sf(val.get("deducted_net_profit"))
        net_m = _sf(val.get("net_margin_pct"))
        q_grade = str(val.get("quality_grade") or "").upper()
        if (
            (pe is not None and pe >= 60.0)
            or (disc is not None and disc <= -15.0)
            or (peer_prem is not None and peer_prem >= 50.0)
            or (roe is not None and roe <= 0.0)
            or (ded_np is not None and ded_np < 0.0)
            or (net_m is not None and net_m < 0.0)
            or q_grade == "D"
        ):
            return True

    fund = card.get("fundamentals")
    if isinstance(fund, Mapping):
        if str(fund.get("grade") or "").upper() == "D":
            return True
        fm = fund.get("metrics")
        if isinstance(fm, Mapping):
            roe_f = _sf(fm.get("roe_pct"))
            ded_f = _sf(fm.get("deducted_net_profit"))
            nm_f = _sf(fm.get("net_margin_pct"))
            if (roe_f is not None and roe_f <= 0.0) or (ded_f is not None and ded_f < 0.0) or (nm_f is not None and nm_f < 0.0):
                return True

    risk_blobs: list[str] = []
    for rk in ("valuation_tag", "risk_note"):
        if isinstance(card.get(rk), str):
            risk_blobs.append(str(card[rk]))
    for lk in ("hard_gate_reasons", "core_resistance_notes"):
        arr = card.get(lk)
        if isinstance(arr, list):
            risk_blobs.extend(str(x) for x in arr)
    pil = card.get("pillars")
    if isinstance(pil, Mapping) and isinstance(pil.get("hard_cap_notes"), list):
        risk_blobs.extend(str(x) for x in pil["hard_cap_notes"])
    return any(_VALUATION_RISK_TEXT_RE.search(b) for b in risk_blobs if b)


def enforce_card_consistency(
    card: Mapping[str, Any],
    *,
    ohlcv_df: pd.DataFrame | Mapping[str, Any] | None = None,
    market: str | None = None,
    osr: float | None = None,
    vol_thrust: float | None = None,
) -> dict[str, Any]:
    """Enforce overhead supply veto and 3 counterfactual card-polarity consistency rules.

    Backward-compatible: preserves all existing card keys while attaching structured audit
    fields (`critique_passed`, `osr`, `osr_vol_thrust`, `critique_adjustments`, `veto_reason`).
    """
    out: dict[str, Any] = dict(card)
    sym = str(out.get("symbol") or "").strip().upper()
    eff_mkt = str(market or out.get("market") or "").strip().upper()
    track_info = classify_asset_track(sym, eff_mkt, out)
    is_etf = bool(track_info["is_etf"])

    if is_etf:
        osr_val = 0.0
        vol_thrust_val = 1.0
        overhead_veto = False
    elif osr is not None:
        osr_val = round(max(0.0, float(osr)), 4)
        vol_thrust_val = round(float(vol_thrust) if vol_thrust is not None else float(_sf(out.get("osr_vol_thrust")) or 1.0), 4)
        overhead_veto = bool(osr_val >= OSR_VETO_THRESHOLD and vol_thrust_val < OSR_VOL_THRUST_LIBERATION)
    elif ohlcv_df is not None:
        m_osr = compute_overhead_supply_metrics(ohlcv_df, is_etf=False)
        osr_val = float(m_osr["osr"])
        vol_thrust_val = float(m_osr["vol_thrust"])
        overhead_veto = bool(m_osr["overhead_veto"])
    else:
        osr_val = round(max(0.0, float(_sf(out.get("osr")) or 0.0)), 4)
        vol_thrust_val = round(float(_sf(out.get("osr_vol_thrust")) or 1.0), 4)
        overhead_veto = bool(osr_val >= OSR_VETO_THRESHOLD and vol_thrust_val < OSR_VOL_THRUST_LIBERATION)

    critique_passed = True
    veto_reason = str(out.get("veto_reason") or "")
    adjustments: list[str] = list(out.get("critique_adjustments") or [])

    ind = out.get("indicators") if isinstance(out.get("indicators"), Mapping) else {}
    tp = out.get("trade_plan") if isinstance(out.get("trade_plan"), Mapping) else {}

    # ------------------------------------------------------------------
    # Gate 0: Overhead Supply Ratio Veto (equities only; ETFs exempt)
    # ------------------------------------------------------------------
    if (not is_etf) and overhead_veto:
        narrow_rev_ok = _has_narrow_reversal_contract(out)
        _strip_leader_breakout_pod(out)
        _append_resistance_note(out, "上方筹码密集压制")
        _append_quant_badge(
            out,
            key="overhead_osr",
            label="上方筹码压制",
            tone="ochre",
            tip=f"上方套牢盘压制比 OSR={osr_val:.2f}(>=0.85) 且量能解放比 {vol_thrust_val:.2f}x(<1.35x)",
        )
        _rewrite_card_texts(
            out,
            _OVERHEAD_BREAKOUT_RE,
            "箱体支点反弹（上方筹码密集压制）" if narrow_rev_ok else "上方筹码密集压制·暂观察",
            fields=("category_label", "tactical_tag", "catalyst_note", "action_plan", "why_now", "signal_track_label", "cn_track_label"),
        )
        if str(out.get("action") or "").upper() == "BUY_BREAKOUT":
            out["action"] = "WAIT_PULLBACK"
        if narrow_rev_ok:
            out["signal_track"] = "PULLBACK_DIP"
            out["signal_track_label"] = "支点反弹·上方筹码密集压制"
            adjustments.append(f"overhead_supply_bounce_guard(osr={osr_val:.2f},thrust={vol_thrust_val:.2f})")
        else:
            critique_passed = False
            veto_reason = "overhead_supply_heavy"
            if str(out.get("category") or "").lower() == "leader":
                out["category"] = "watch"
                out["category_label"] = "观察等待"
            if str(out.get("signal_track") or "").upper() == "RIGHT_SIDE_LEADER":
                out["signal_track"] = "TURNAROUND_WATCH"
                out["signal_track_label"] = "上方筹码密集压制·否决突破"
            if isinstance(out.get("dual_track"), dict):
                dt_cp = dict(out["dual_track"])
                dt_cp["track_a_eligible"] = False
                dt_cp["assigned_track"] = out.get("signal_track") or "TURNAROUND_WATCH"
                dt_cp["assigned_track_label"] = out.get("signal_track_label") or "上方筹码密集压制·否决突破"
                out["dual_track"] = dt_cp
            adjustments.append(f"overhead_supply_veto(osr={osr_val:.2f},thrust={vol_thrust_val:.2f})")

    # ------------------------------------------------------------------
    # Rule 1: Negative Residual Momentum Forbids `leader` / "领涨龙头/主升"
    # ------------------------------------------------------------------
    resid_ir60 = _sf(out.get("resid_ir60"))
    if resid_ir60 is None:
        resid_ir60 = _sf(ind.get("resid_ir60"))
    rs_ex60 = _sf(out.get("rs_excess60_pct"))
    if rs_ex60 is None:
        rs_ex60 = _sf(ind.get("rs_excess60_pct"))
    neg_resid_mom = bool(
        (resid_ir60 is not None and resid_ir60 < 0.0)
        or (resid_ir60 is None and rs_ex60 is not None and rs_ex60 < 0.0)
    )

    if (not is_etf) and neg_resid_mom:
        sp_cur = out.get("strategy_pod") if isinstance(out.get("strategy_pod"), Mapping) else {}
        leader_claim_blobs = [
            str(out.get("category_label") or ""),
            str(out.get("tactical_tag") or ""),
            str(out.get("catalyst_note") or ""),
            str(out.get("why_now") or ""),
            str(sp_cur.get("tactical_tag") or ""),
            str(((out.get("reasoning") or {}).get("short_why") or "") if isinstance(out.get("reasoning"), Mapping) else ""),
            str(((out.get("reasoning") or {}).get("why_now") or "") if isinstance(out.get("reasoning"), Mapping) else ""),
        ]
        claims_leader = bool(
            str(out.get("category") or "").lower() == "leader"
            or str(out.get("signal_track") or "").upper() == "RIGHT_SIDE_LEADER"
            or any(_LEADER_LABEL_RE.search(b) for b in leader_claim_blobs if b)
        )
        if claims_leader:
            has_pivot_rev = bool(
                str(sp_cur.get("pod_id") or "") in REVERSAL_POD_IDS
                or ind.get("liquidity_sweep_bull")
                or out.get("bottom_vol_ignition")
                or out.get("has_pivot_reversal")
                or str(out.get("category") or "").lower() in {"dip", "ignition"}
            )
            _strip_leader_breakout_pod(out)
            if has_pivot_rev:
                out["category"] = "dip"
                out["category_label"] = "反转/回踩修复"
                out["signal_track"] = "PULLBACK_DIP"
                out["signal_track_label"] = "好票回踩潜伏轨"
                out["tactical_tag"] = "反转/回踩战术"
                _rewrite_card_texts(
                    out,
                    _LEADER_LABEL_RE,
                    "反转回踩",
                    fields=("category_label", "tactical_tag", "catalyst_note", "action_plan", "why_now", "signal_track_label", "cn_track_label"),
                )
                adjustments.append(f"rule1_neg_resid_aligned_reversal(ir60={resid_ir60})")
            else:
                critique_passed = False
                if not veto_reason:
                    veto_reason = "neg_resid_ir_in_leader"
                out["category"] = "watch"
                out["category_label"] = "观察等待"
                if str(out.get("signal_track") or "").upper() == "RIGHT_SIDE_LEADER":
                    out["signal_track"] = "PULLBACK_DIP"
                    out["signal_track_label"] = "弱势观察·禁标领涨"
                if isinstance(out.get("dual_track"), dict):
                    dt_r1 = dict(out["dual_track"])
                    dt_r1["track_a_eligible"] = False
                    dt_r1["assigned_track"] = out.get("signal_track") or "PULLBACK_DIP"
                    out["dual_track"] = dt_r1
                _rewrite_card_texts(
                    out,
                    _LEADER_LABEL_RE,
                    "震荡修复观察",
                    fields=("category_label", "tactical_tag", "catalyst_note", "action_plan", "why_now", "signal_track_label", "cn_track_label"),
                )
                adjustments.append(f"rule1_neg_resid_vetoed_leader(ir60={resid_ir60})")

    # ------------------------------------------------------------------
    # Rule 2: High Position Forbids "底部启动 / 低位潜伏 / 底部吸筹"
    # ------------------------------------------------------------------
    raw_pos60 = _sf(out.get("price_pos_60d"))
    if raw_pos60 is None:
        raw_pos60 = _sf(ind.get("price_pos_60d"))
    if raw_pos60 is None:
        raw_pos60 = _sf(ind.get("pos60_pct"))
    price_pos_60d = (raw_pos60 / 100.0) if (raw_pos60 is not None and raw_pos60 > 1.0) else raw_pos60

    ma20_ext = _sf(out.get("ma20_ext"))
    if ma20_ext is None:
        ma20_ext = _sf(ind.get("ma20_ext"))
    if ma20_ext is None:
        px_c = _sf(tp.get("price")) or _sf(out.get("price")) or _sf(ind.get("close"))
        ma20_c = _sf(out.get("ma20")) or _sf(ind.get("ma20")) or _sf(ind.get("ema20"))
        if px_c is not None and ma20_c is not None and ma20_c > 0:
            ma20_ext = px_c / ma20_c - 1.0
        elif ohlcv_df is not None:
            _, _, c_arr, _ = _extract_hlcv_arrays(ohlcv_df)
            if len(c_arr) >= 20:
                m20 = float(np.mean(c_arr[-20:]))
                if m20 > 0:
                    ma20_ext = float(c_arr[-1]) / m20 - 1.0

    is_high_pos = bool(
        (price_pos_60d is not None and price_pos_60d > HIGH_POS_60D_THRESHOLD)
        or (ma20_ext is not None and ma20_ext > HIGH_MA20_EXT_THRESHOLD)
    )
    if is_high_pos:
        high_repl = (
            "高位博弈"
            if (
                (ma20_ext is not None and ma20_ext > HIGH_MA20_EXT_THRESHOLD)
                or (price_pos_60d is not None and price_pos_60d > 0.85)
            )
            else "趋势中继"
        )
        scrubbed_r2 = _rewrite_card_texts(
            out,
            _BOTTOM_IGNITION_RE,
            high_repl,
            fields=("category_label", "tactical_tag", "catalyst_note", "action_plan", "valuation_tag", "why_now", "risk_note"),
        )
        if str(out.get("category") or "").lower() == "ignition":
            out["category"] = "watch" if (neg_resid_mom or not critique_passed) else "leader"
            out["category_label"] = high_repl
            scrubbed_r2 = True
        if scrubbed_r2:
            adjustments.append(f"rule2_high_pos_aligned({high_repl})")

    # ------------------------------------------------------------------
    # Rule 3: High Valuation / Loss Risk Forbids "高安全边际 / 低估价值底"
    # ------------------------------------------------------------------
    if (not is_etf) and _detect_valuation_or_loss_risk(out):
        scrubbed_r3 = _rewrite_card_texts(
            out,
            _VALUATION_SAFE_RE,
            "技术博弈·严守止损纪律",
            fields=("valuation_tag", "catalyst_note", "action_plan", "why_now", "risk_note", "tactical_tag", "category_label"),
        )
        if scrubbed_r3:
            _append_resistance_note(out, "技术博弈·严守止损纪律")
            adjustments.append("rule3_valuation_risk_aligned_tech_discipline")

    out["critique_passed"] = bool(critique_passed)
    out["osr"] = round(float(osr_val), 4)
    out["osr_vol_thrust"] = round(float(vol_thrust_val), 4)
    out["overhead_supply_veto"] = bool((not is_etf) and overhead_veto)
    out["critique_adjustments"] = list(dict.fromkeys(adjustments))
    out["veto_reason"] = veto_reason
    return out


def _compute_vol_thrust(
    df_or_high: pd.DataFrame | Mapping[str, Any] | np.ndarray | Sequence[float] | None,
    low: np.ndarray | Sequence[float] | None = None,
    close: np.ndarray | Sequence[float] | None = None,
    volume: np.ndarray | Sequence[float] | None = None,
) -> float:
    _, _, c, v = _extract_hlcv_arrays(df_or_high, low, close, volume)
    if len(c) < 20:
        return 1.0
    v_pos = np.maximum(v, 0.0)
    ma20 = float(np.mean(v_pos[-20:]))
    ma5 = float(np.mean(v_pos[-5:]))
    return round(ma5 / max(ma20, 1e-9), 4)


def apply_self_critique_gate(
    card: Mapping[str, Any],
    *,
    ohlcv_df: pd.DataFrame | Mapping[str, Any] | None = None,
    market: str | None = None,
) -> dict[str, Any]:
    """Unified production entrypoint computing OSR from OHLCV and enforcing card consistency."""
    sym = str(card.get("symbol") or "").strip().upper()
    eff_mkt = str(market or card.get("market") or "").strip().upper()
    is_etf = bool(classify_asset_track(sym, eff_mkt, card)["is_etf"])
    if ohlcv_df is not None and not is_etf:
        osr_val = compute_overhead_supply_ratio(ohlcv_df, is_etf=False)
        vol_thrust_val = _compute_vol_thrust(ohlcv_df)
        return enforce_card_consistency(
            card,
            ohlcv_df=ohlcv_df,
            market=eff_mkt,
            osr=osr_val,
            vol_thrust=vol_thrust_val,
        )
    return enforce_card_consistency(card, ohlcv_df=ohlcv_df, market=eff_mkt)
