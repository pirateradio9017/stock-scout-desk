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

from backend.decision_plan import (
    resolve_action_consistent_conviction_label,
    resolve_sizing_aware_action_labels,
)
from backend.event_calendar_gate import evaluate_event_risk_gate
from backend.holding_lifecycle import classify_asset_track

OSR_MIN_BARS = 30
OSR_DEFAULT_WINDOW = 120
OSR_DECAY_BASE = 0.985
OSR_BAND_LOW_MULT = 1.03
OSR_BAND_HIGH_MULT = 1.18
OSR_VETO_THRESHOLD = 0.85
OSR_VOL_THRUST_LIBERATION = 1.35
HIGH_POS_60D_THRESHOLD = 0.65
LEADER_HIGH_POS_60D_THRESHOLD = 0.70
HIGH_MA20_EXT_THRESHOLD = 0.12
NEAR_52W_HIGH_THRESHOLD = -0.15
LEADER_NEAR_52W_HIGH_THRESHOLD = -0.10
PULLBACK_HIGH_OSR_THRESHOLD = 0.60
HIGH_OSR_BREAKOUT_VOL_MULT = 1.80
EXTREME_CROWDING_PCT_THRESHOLD = 95.0

LEADER_BREAKOUT_POD_IDS: frozenset[str] = frozenset({
    "US_PEAD_AVWAP",
    "US_VCP_PIVOT",
    "CN_LEADER_FIRST_YIN",
    "CN_LOCK_LEFT_PEAK",
    "CN_20CM_HTF",
})
REVERSAL_POD_IDS: frozenset[str] = frozenset({"US_CONNORS_MR", "CN_FREEZE_SURVIVOR"})
TRADITIONAL_VALUE_CLUSTERS: frozenset[str] = frozenset({
    "CN_ENERGY",
    "CN_OIL",
    "CN_UTIL",
    "CN_BANK",
    "CN_DIV",
    "CN_INS",
    "CN_INFRA",
    "CN_TRANS",
    "CN_REAL",
    "CN_ENV",
    "CN_TELECOM",
    "US_ENERGY",
    "US_UTIL",
    "US_STAPLE",
    "US_TELECOM",
    "US_REIT",
})
_TRADITIONAL_VALUE_NAME_RE = re.compile(
    r"神华|煤业|煤炭|焦煤|电力|水电|核电|广核|华能|大唐|国电|电投|银行|高速|港口|水务|燃气|石油|石化|海油|电信|移动|联通"
)

_OVERHEAD_BREAKOUT_RE = re.compile(
    r"突破主升|右侧主升|主升突破|上方无阻力|无明显阻力|阻力真空|蓝天行情"
)
_LEADER_LABEL_RE = re.compile(
    r"领涨龙头|右侧主升|主线进攻突破轨|主升突破|主升通道|主升浪|强势领涨|领涨|领跑"
)
_BOTTOM_IGNITION_RE = re.compile(
    r"低位出现机构放量点火|底部放量点火|低位放量点火|底部启动|底部潜伏|低位潜伏|底部吸筹|底部点火|低位启动"
)
_LEADER_FORBIDDEN_PULLBACK_TACTICS: frozenset[str] = frozenset({
    "错杀回撤",
    "底部启动",
    "底部潜伏",
    "低位潜伏",
    "底部吸筹",
    "强势回踩",
    "回踩低吸",
    "反转/回踩修复",
    "反转/回踩战术",
    "反转回踩",
    "观察等待",
})
_PULLBACK_FORBIDDEN_LEADER_TACTICS: frozenset[str] = frozenset({
    "右侧主升",
    "领涨龙头",
    "主升突破",
    "高位博弈",
})
_GROWTH_PREMIUM_RE = re.compile(r"高景气成长溢价")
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
        sp_copy = dict(sp)
        sp_changed = False
        for sk in ("tactical_tag", "pod_label"):
            tt = sp_copy.get(sk)
            if isinstance(tt, str) and tt and pattern.search(tt):
                sp_copy[sk] = pattern.sub(replacement, tt)
                sp_changed = True
        if sp_changed:
            card["strategy_pod"] = sp_copy
            changed = True
            qs = card.get("quant_signals")
            if isinstance(qs, dict):
                qs_copy = dict(qs)
                qs_copy["tactical_tag"] = sp_copy.get("tactical_tag")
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


def _has_compact_tactical_pod_stop(card: Mapping[str, Any]) -> bool:
    """True when an active tactical pullback/reversal Pod carries a bounded protective stop (`<= 12.5%`)."""
    sp = card.get("strategy_pod") if isinstance(card.get("strategy_pod"), Mapping) else {}
    tp = card.get("trade_plan") if isinstance(card.get("trade_plan"), Mapping) else {}
    stop_pct = _sf(tp.get("stop_pct_from_now"))
    if stop_pct is None:
        px = _sf(tp.get("price")) or _sf(card.get("price")) or _sf(sp.get("last_close"))
        sl = _sf(tp.get("stop_loss")) or _sf(card.get("stop_loss"))
        if px and sl and px > sl > 0:
            stop_pct = ((px - sl) / px) * 100.0
    if stop_pct is None and isinstance(sp.get("exit_contract"), Mapping):
        ec_sl = _sf(sp["exit_contract"].get("stop_price"))
        ec_px = _sf(sp.get("last_close")) or _sf(tp.get("price"))
        if ec_px and ec_sl and ec_px > ec_sl > 0:
            stop_pct = ((ec_px - ec_sl) / ec_px) * 100.0
    return bool(stop_pct is not None and 0.0 < stop_pct <= 12.5)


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


def _resolve_pct_from_52w_high(
    card: Mapping[str, Any],
    ind: Mapping[str, Any],
    tp: Mapping[str, Any],
    ohlcv_df: pd.DataFrame | Mapping[str, Any] | None = None,
) -> float | None:
    """Resolve signed fractional distance from 52-week high (e.g. -0.048 for 4.8% below 52w high)."""
    for src in (card, ind):
        raw_frac = _sf(src.get("pct_from_52w_high"))
        if raw_frac is not None:
            return (raw_frac / 100.0) if (raw_frac < -1.0 or raw_frac > 1.0) else raw_frac

    dist_252 = _sf(ind.get("dist_high252_pct"))
    if dist_252 is None:
        dist_252 = _sf(card.get("dist_high252_pct"))
    if dist_252 is not None:
        return dist_252 / 100.0

    for dd_src in (card, card.get("valuation"), card.get("setup_valuation")):
        if isinstance(dd_src, Mapping) and dd_src.get("drawdown_52w_pct") is not None:
            dd_v = _sf(dd_src.get("drawdown_52w_pct"))
            # Guard against 0.0 default when dist_high252_pct was absent unless high_52w confirms it
            if dd_v is not None and abs(dd_v) > 0.0:
                return -abs(dd_v) / 100.0

    px = _sf(tp.get("price")) or _sf(card.get("price")) or _sf(ind.get("close"))
    hi52 = _sf(card.get("high_52w")) or _sf(ind.get("high_52w"))
    if px is not None and hi52 is not None and px > 0 and hi52 > 0:
        return (px / hi52) - 1.0

    if ohlcv_df is not None:
        h_arr, _, c_arr, _ = _extract_hlcv_arrays(ohlcv_df)
        if len(c_arr) >= 60 and len(h_arr) >= 60:
            hi_w = float(np.max(h_arr[-min(len(h_arr), 252) :]))
            if hi_w > 0:
                return (float(c_arr[-1]) / hi_w) - 1.0
    return None


def _is_traditional_value_sector(card: Mapping[str, Any]) -> bool:
    cl = str(card.get("cluster") or card.get("sector") or "").strip().upper()
    if cl in TRADITIONAL_VALUE_CLUSTERS:
        return True
    nm = str(card.get("name") or "").strip()
    return bool(nm and _TRADITIONAL_VALUE_NAME_RE.search(nm))


def _is_high_ivol_flagged(card: Mapping[str, Any]) -> bool:
    if bool(card.get("high_ivol_top_decile")):
        return True
    qs = card.get("quant_signals")
    if isinstance(qs, Mapping) and bool(qs.get("high_ivol_top_decile")):
        return True
    badges = card.get("quant_badges")
    if isinstance(badges, list):
        for b in badges:
            if isinstance(b, Mapping) and (
                str(b.get("key") or "") == "ivol" and "高IVOL" in str(b.get("label") or "")
            ):
                return True
            if isinstance(b, str) and "高IVOL" in b:
                return True
    return False


def _resolve_bar_vol_ratio20(
    card: Mapping[str, Any],
    ind: Mapping[str, Any],
    ohlcv_df: pd.DataFrame | Mapping[str, Any] | None = None,
) -> float:
    vr_frozen = _sf(card.get("bar_vol_ratio20"))
    if vr_frozen is not None and vr_frozen > 0.0:
        return round(vr_frozen, 4)
    for src in (ind, card):
        vr = _sf(src.get("vol_ratio20"))
        if vr is not None and vr > 0.0:
            return round(vr, 4)
    sp = card.get("strategy_pod")
    if isinstance(sp, Mapping) and isinstance(sp.get("diagnostics"), Mapping):
        vr_sp = _sf(sp["diagnostics"].get("vol_ratio20"))
        if vr_sp is not None and vr_sp > 0.0:
            return round(vr_sp, 4)
    if ohlcv_df is not None:
        _, _, _, v_arr = _extract_hlcv_arrays(ohlcv_df)
        if len(v_arr) >= 21:
            v_pos = np.maximum(v_arr, 0.0)
            v_ma20 = float(np.mean(v_pos[-21:-1]))
            if v_ma20 > 1e-9:
                return round(float(v_pos[-1]) / v_ma20, 4)
    return 1.0


def _canonical_adjustment_family(tag: str) -> str:
    prefix = str(tag or "").strip().split("(", 1)[0].strip()
    if prefix in {"overhead_supply_veto", "overhead_supply_bounce_guard"}:
        return "overhead_supply"
    if prefix in {"high_osr_leader_downgraded", "high_osr_right_side_veto"}:
        return "high_osr_gate"
    if prefix in {"pullback_high_osr_penalty", "high_osr_penalty"}:
        return "high_osr_penalty"
    if prefix in {"rule1_neg_resid_aligned_reversal", "rule1_neg_resid_vetoed_leader"}:
        return "rule1_neg_resid"
    if prefix == "rule2_high_pos_aligned":
        return "rule2_high_pos_aligned"
    if prefix == "rule3_valuation_risk_aligned_tech_discipline":
        return "rule3_valuation_risk"
    if prefix == "rule3_value_sector_pe_premium_aligned":
        return "rule3_value_sector"
    if prefix == "crowded_high_ivol_leader_penalty":
        return "crowded_high_ivol"
    if prefix == "track_tactic_aligned":
        return "track_tactic_aligned"
    if prefix.startswith("event_risk_"):
        return "event_risk_gate"
    return prefix


def _extract_adjustment_paren_arg(tag: str) -> str:
    s = str(tag or "").strip()
    if "(" in s and s.endswith(")"):
        return s.split("(", 1)[1][:-1].strip()
    return ""


def _upsert_critique_adjustment(adjustments: list[str], tag: str) -> None:
    """In-place family-level idempotent updater preventing duplicate/drifting sibling tags across multi-pass runs."""
    clean_tag = str(tag or "").strip()
    if not clean_tag:
        return
    fam = _canonical_adjustment_family(clean_tag)
    replaced = False
    idx = 0
    while idx < len(adjustments):
        cur_fam = _canonical_adjustment_family(adjustments[idx])
        if cur_fam == fam:
            if not replaced:
                adjustments[idx] = clean_tag
                replaced = True
                idx += 1
            else:
                adjustments.pop(idx)
        else:
            idx += 1
    if not replaced:
        adjustments.append(clean_tag)


def _finalize_critique_adjustments(adjustments: list[str], *, final_track: str) -> list[str]:
    """Normalize family uniqueness, purge cross-track stale tags, and deduplicate identical label alignments."""
    deduped: list[str] = []
    for raw in adjustments:
        s = str(raw or "").strip()
        if s:
            _upsert_critique_adjustment(deduped, s)

    trk = str(final_track or "").strip().upper()
    cleaned: list[str] = []
    for item_tag in deduped:
        fam = _canonical_adjustment_family(item_tag)
        if fam in {"rule2_high_pos_aligned", "track_tactic_aligned"}:
            lbl = _extract_adjustment_paren_arg(item_tag)
            if trk == "RIGHT_SIDE_LEADER" and lbl in _LEADER_FORBIDDEN_PULLBACK_TACTICS:
                continue
            if trk == "PULLBACK_DIP" and (
                lbl in _PULLBACK_FORBIDDEN_LEADER_TACTICS or bool(lbl and _LEADER_LABEL_RE.search(lbl))
            ):
                continue
        cleaned.append(item_tag)

    r2_lbl = next(
        (_extract_adjustment_paren_arg(x) for x in cleaned if _canonical_adjustment_family(x) == "rule2_high_pos_aligned"),
        "",
    )
    tt_lbl = next(
        (_extract_adjustment_paren_arg(x) for x in cleaned if _canonical_adjustment_family(x) == "track_tactic_aligned"),
        "",
    )
    if r2_lbl and tt_lbl and r2_lbl == tt_lbl:
        cleaned = [x for x in cleaned if _canonical_adjustment_family(x) != "track_tactic_aligned"]
    return cleaned


def _sync_card_conviction_labels(card: dict[str, Any]) -> None:
    tier = str(card.get("conviction_tier") or "").strip().upper()
    if not tier:
        return
    act_raw = str(card.get("action_state") or card.get("action") or "NO_BUY").strip().upper()
    if act_raw == "BUY_BREAKOUT":
        act_st = "BREAKOUT_ACTION"
    elif act_raw == "BUY_NOW":
        act_st = "IN_BUY_ZONE"
    else:
        act_st = act_raw
    trk = str(card.get("signal_track") or "").strip().upper()
    dp_in = card.get("decision_plan") if isinstance(card.get("decision_plan"), Mapping) else {}
    sz_in = card.get("sizing") if isinstance(card.get("sizing"), Mapping) else {}
    exec_sh_raw = card.get("exec_shares") if card.get("exec_shares") is not None else dp_in.get("exec_shares")
    if exec_sh_raw is not None:
        camp_pct = float(
            card.get("campaign_max_pct")
            if card.get("campaign_max_pct") is not None
            else (dp_in.get("campaign_max_pct") or card.get("position_pct") or 0.0)
        )
        _, lbl = resolve_sizing_aware_action_labels(
            action_state=act_st,
            conviction_tier=tier,
            symbol=str(card.get("symbol") or ""),
            market=str(card.get("market") or "CN"),
            asset_class=str(card.get("asset_class") or "equity"),
            exec_shares=int(exec_sh_raw),
            campaign_max_pct=camp_pct,
            zero_share_reason_code=sz_in.get("zero_share_reason_code"),
            sizing_binding_constraint=str(dp_in.get("sizing_binding_constraint") or sz_in.get("sizing_binding_constraint") or ""),
            signal_track=trk,
        )
    else:
        lbl = resolve_action_consistent_conviction_label(tier, act_st, signal_track=trk)
    card["conviction_label"] = lbl
    card["conviction_cn"] = lbl
    card["conviction"] = "HIGH" if tier == "A" else ("VETOED" if tier == "D" else ("MEDIUM" if tier == "B" else "LOW"))
    dp = card.get("decision_plan")
    if isinstance(dp, dict):
        dp_cp = dict(dp)
        dp_cp["conviction_tier"] = tier
        if card.get("conviction_score") is not None:
            dp_cp["conviction_score"] = int(card["conviction_score"])
        dp_cp["conviction_label"] = lbl
        if trk:
            dp_cp["signal_track"] = trk
        if card.get("signal_track_label"):
            dp_cp["signal_track_label"] = card["signal_track_label"]
        card["decision_plan"] = dp_cp


def _apply_conviction_deduction_and_tier_cap(
    card: dict[str, Any],
    *,
    deduct_pts: int,
    max_tier: str = "B",
    min_score: int = 35,
) -> None:
    cur_sc = _sf(card.get("conviction_score"))
    if cur_sc is not None:
        new_sc = max(min_score, int(round(cur_sc)) - int(deduct_pts))
        card["conviction_score"] = new_sc
    else:
        new_sc = None

    raw_tot = _sf(card.get("raw_total_score"))
    if raw_tot is not None:
        eff_raw_min = min_score if int(round(raw_tot)) >= min_score else 35
        card["raw_total_score"] = max(eff_raw_min, int(round(raw_tot)) - int(deduct_pts))

    tier_rank = {"A": 4, "B": 3, "C": 2, "D": 1}
    cur_tier = str(card.get("conviction_tier") or "").strip().upper()
    if cur_tier in tier_rank:
        eff_tier = cur_tier
        if tier_rank[eff_tier] > tier_rank.get(max_tier, 3):
            eff_tier = max_tier
        if new_sc is not None and new_sc < 62 and eff_tier in {"A", "B"}:
            eff_tier = "C"
        card["conviction_tier"] = eff_tier

    rk_sc = _sf(card.get("rank_score"))
    if rk_sc is not None:
        card["rank_score"] = round(max(10.0, rk_sc - float(deduct_pts)), 2)

    _sync_card_conviction_labels(card)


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
    adjustments: list[str] = []
    for _init_adj in (out.get("critique_adjustments") or []):
        _upsert_critique_adjustment(adjustments, str(_init_adj))
    prior_families: set[str] = {_canonical_adjustment_family(a) for a in adjustments}

    ind = out.get("indicators") if isinstance(out.get("indicators"), Mapping) else {}
    tp = out.get("trade_plan") if isinstance(out.get("trade_plan"), Mapping) else {}
    bar_vol_r20 = _resolve_bar_vol_ratio20(out, ind, ohlcv_df=ohlcv_df)
    out["bar_vol_ratio20"] = round(float(bar_vol_r20), 4)

    # ------------------------------------------------------------------
    # Gate -1 (Phase 3C SSOT): Deterministic Event Calendar Minefield Gate
    # ------------------------------------------------------------------
    ev_gate = (
        dict(out["event_gate"])
        if isinstance(out.get("event_gate"), Mapping) and out["event_gate"].get("gate_action")
        else evaluate_event_risk_gate(out, market=eff_mkt)
    )
    out["event_gate"] = ev_gate
    ev_action = str(ev_gate.get("gate_action") or "PASS").upper()
    ev_code = str(ev_gate.get("reason_code") or "").strip()
    ev_badge = str(ev_gate.get("badge_label") or "事件窗口排雷").strip()
    ev_reason_txt = str(ev_gate.get("reason") or "").strip()

    if (not is_etf) and ev_action == "HARD_VETO":
        critique_passed = False
        veto_reason = (ev_code or "event_risk_hard_veto").lower()
        _strip_leader_breakout_pod(out)
        if ev_reason_txt:
            _append_resistance_note(out, ev_reason_txt)
        _append_quant_badge(
            out,
            key="event_risk_gate",
            label=ev_badge,
            tone="terra",
            tip=ev_reason_txt or f"触发事件日历硬排雷({ev_code})",
        )
        if bool(ev_gate.get("lock_d_tier")):
            out["category"] = "avoid"
            out["category_label"] = "风险警示"
            out["action"] = "AVOID_EXIT"
            if "action_short" in out:
                out["action_short"] = "风控回避"
            out["signal_track"] = "AVOID"
            out["signal_track_label"] = "风控回避"
            if "event_risk_gate" not in prior_families and not out.get("event_hard_veto_capped"):
                _apply_conviction_deduction_and_tier_cap(out, deduct_pts=35, max_tier="D", min_score=15)
                out["event_hard_veto_capped"] = True
            else:
                _apply_conviction_deduction_and_tier_cap(out, deduct_pts=0, max_tier="D", min_score=15)
        else:
            if str(out.get("action") or "").upper() in {"BUY_NOW", "BUY_BREAKOUT"}:
                out["action"] = "NO_BUY" if eff_mkt == "CN" else "WAIT_PULLBACK"
            if str(out.get("category") or "").lower() == "leader":
                out["category"] = "watch"
                out["category_label"] = "观察等待"
            if str(out.get("signal_track") or "").upper() == "RIGHT_SIDE_LEADER":
                out["signal_track"] = "TURNAROUND_WATCH"
                out["signal_track_label"] = "事件盲盒·暂缓新仓"
            if "event_risk_gate" not in prior_families and not out.get("event_hard_veto_capped"):
                _apply_conviction_deduction_and_tier_cap(out, deduct_pts=16, max_tier="C", min_score=25)
                out["event_hard_veto_capped"] = True
            else:
                _apply_conviction_deduction_and_tier_cap(out, deduct_pts=0, max_tier="C", min_score=25)
        if isinstance(out.get("dual_track"), dict):
            dt_ev = dict(out["dual_track"])
            dt_ev["track_a_eligible"] = False
            dt_ev["track_b_eligible"] = False
            dt_ev["assigned_track"] = out.get("signal_track") or "AVOID"
            dt_ev["assigned_track_label"] = out.get("signal_track_label") or "风控回避"
            out["dual_track"] = dt_ev
        _upsert_critique_adjustment(adjustments, f"event_risk_hard_veto({ev_code or 'EVENT_VETO'})")
    elif (not is_etf) and ev_action == "DOWNGRADE_CHASE":
        sp_ev = out.get("strategy_pod")
        if (
            ev_code == "US_EARNINGS_POST_T1_NO_CHASE"
            and isinstance(sp_ev, dict)
            and str(sp_ev.get("pod_id") or "") == "US_PEAD_AVWAP"
            and bool(sp_ev.get("in_buy_zone"))
        ):
            sp_ev_cp = dict(sp_ev)
            sp_ev_cp["chase_allowed"] = False
            out["strategy_pod"] = sp_ev_cp
        else:
            _strip_leader_breakout_pod(out)
        if str(out.get("action") or "").upper() == "BUY_BREAKOUT":
            out["action"] = "WAIT_PULLBACK"
            if "action_short" in out:
                out["action_short"] = "等回踩"
        if str(out.get("signal_track") or "").upper() == "RIGHT_SIDE_LEADER" or str(out.get("category") or "").lower() == "leader":
            out["signal_track"] = "PULLBACK_DIP"
            out["signal_track_label"] = "好票回踩潜伏轨"
            if "cn_track_label" in out:
                out["cn_track_label"] = "好票回踩潜伏轨"
            out["category"] = "dip"
            out["category_label"] = "回踩低吸"
        _rewrite_card_texts(
            out,
            _OVERHEAD_BREAKOUT_RE,
            "事件窗口禁追高·回踩观察",
            fields=("category_label", "tactical_tag", "catalyst_note", "action_plan", "why_now", "signal_track_label", "cn_track_label"),
        )
        ev_deduct = 8 if ev_gate.get("td_delta") in {-1, 0, 1, 2} else 6
        already_ev_pen = bool(out.get("event_downgrade_tier_capped") or ("event_risk_gate" in prior_families))
        if not already_ev_pen:
            _apply_conviction_deduction_and_tier_cap(out, deduct_pts=ev_deduct, max_tier="B")
            out["event_downgrade_tier_capped"] = True
        else:
            _apply_conviction_deduction_and_tier_cap(out, deduct_pts=0, max_tier="B")
        if isinstance(out.get("dual_track"), dict):
            dt_evd = dict(out["dual_track"])
            dt_evd["track_a_eligible"] = False
            dt_evd["assigned_track"] = "PULLBACK_DIP"
            dt_evd["assigned_track_label"] = "好票回踩潜伏轨"
            if not already_ev_pen and _sf(dt_evd.get("track_a_score")) is not None:
                dt_evd["track_a_score"] = round(max(0.0, float(dt_evd["track_a_score"]) - float(ev_deduct)), 2)
            out["dual_track"] = dt_evd
        if ev_reason_txt:
            _append_resistance_note(out, ev_reason_txt)
        _append_quant_badge(
            out,
            key="event_risk_gate",
            label=ev_badge,
            tone="ochre",
            tip=ev_reason_txt or f"临近事件窗口禁入右侧追高({ev_code})",
        )
        _upsert_critique_adjustment(adjustments, f"event_risk_chase_downgraded({ev_code or 'EVENT_WINDOW'})")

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
            _upsert_critique_adjustment(adjustments, f"overhead_supply_bounce_guard(osr={osr_val:.2f},thrust={vol_thrust_val:.2f})")
        else:
            critique_passed = False
            if not veto_reason:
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
            _upsert_critique_adjustment(adjustments, f"overhead_supply_veto(osr={osr_val:.2f},thrust={vol_thrust_val:.2f})")

    # ------------------------------------------------------------------
    # Gate 0B: Right-Side High OSR (>=0.60) Without >=1.8x Volume Breakout
    #          Blocks Pod escape (e.g. 000100.SZ osr=0.74 + CN_FREEZE_SURVIVOR in RIGHT_SIDE_LEADER)
    # ------------------------------------------------------------------
    if (
        not is_etf
        and critique_passed
        and osr_val >= PULLBACK_HIGH_OSR_THRESHOLD
        and bar_vol_r20 < HIGH_OSR_BREAKOUT_VOL_MULT
    ):
        trk_g0b = str(out.get("signal_track") or "").strip().upper()
        cat_g0b = str(out.get("category") or "").strip().lower()
        act_g0b = str(out.get("action") or "").strip().upper()
        if trk_g0b == "RIGHT_SIDE_LEADER" or cat_g0b == "leader" or act_g0b == "BUY_BREAKOUT":
            _strip_leader_breakout_pod(out)
            sp_g0b = out.get("strategy_pod") if isinstance(out.get("strategy_pod"), Mapping) else {}
            dt_g0b = out.get("dual_track") if isinstance(out.get("dual_track"), Mapping) else {}
            has_pb_or_rev_basis = bool(
                str(sp_g0b.get("pod_id") or "") in REVERSAL_POD_IDS
                or dt_g0b.get("track_b_eligible")
                or ind.get("above_bbi")
                or ind.get("liquidity_sweep_bull")
                or out.get("bottom_vol_ignition")
                or cat_g0b == "dip"
            )
            if act_g0b == "BUY_BREAKOUT":
                out["action"] = "WAIT_PULLBACK"
                if "action_short" in out:
                    out["action_short"] = "好票等回踩"
            if has_pb_or_rev_basis:
                out["signal_track"] = "PULLBACK_DIP"
                out["signal_track_label"] = "好票回踩潜伏轨"
                if "cn_track_label" in out:
                    out["cn_track_label"] = "好票回踩潜伏轨"
                out["category"] = "dip"
                out["category_label"] = "反转/回踩修复" if str(sp_g0b.get("pod_id") or "") in REVERSAL_POD_IDS else "强势回踩"
                if isinstance(out.get("dual_track"), dict):
                    dt_d = dict(out["dual_track"])
                    dt_d["track_a_eligible"] = False
                    dt_d["assigned_track"] = "PULLBACK_DIP"
                    dt_d["assigned_track_label"] = "好票回踩潜伏轨"
                    out["dual_track"] = dt_d
                _rewrite_card_texts(
                    out,
                    _LEADER_LABEL_RE,
                    "回踩修复观察",
                    fields=("category_label", "tactical_tag", "catalyst_note", "action_plan", "why_now", "signal_track_label", "cn_track_label"),
                )
                _rewrite_card_texts(
                    out,
                    _OVERHEAD_BREAKOUT_RE,
                    "上方套牢密集·回踩观察",
                    fields=("category_label", "tactical_tag", "catalyst_note", "action_plan", "why_now", "signal_track_label", "cn_track_label"),
                )
                _sync_card_conviction_labels(out)
                _upsert_critique_adjustment(adjustments, f"high_osr_leader_downgraded(osr={osr_val:.2f},vol={bar_vol_r20:.2f})")
            else:
                critique_passed = False
                if not veto_reason:
                    veto_reason = "high_osr_right_side_veto"
                out["category"] = "watch"
                out["category_label"] = "观察等待"
                out["signal_track"] = "TURNAROUND_WATCH"
                out["signal_track_label"] = "高套牢无量·否决突破"
                if isinstance(out.get("dual_track"), dict):
                    dt_v = dict(out["dual_track"])
                    dt_v["track_a_eligible"] = False
                    dt_v["assigned_track"] = "TURNAROUND_WATCH"
                    dt_v["assigned_track_label"] = "高套牢无量·否决突破"
                    out["dual_track"] = dt_v
                _upsert_critique_adjustment(adjustments, f"high_osr_right_side_veto(osr={osr_val:.2f},vol={bar_vol_r20:.2f})")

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
                _upsert_critique_adjustment(adjustments, f"rule1_neg_resid_aligned_reversal(ir60={resid_ir60})")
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
                _upsert_critique_adjustment(adjustments, f"rule1_neg_resid_vetoed_leader(ir60={resid_ir60})")

    # ------------------------------------------------------------------
    # Rule 2 (Dead-Angle A): Near 52W High (<15% drawdown) OR High 60D Position (>0.65)
    # Forbids "底部启动 / 底部潜伏 / 低位潜伏 / 底部吸筹" across ALL tracks
    # ------------------------------------------------------------------
    raw_pos60 = _sf(out.get("price_pos_60d"))
    if raw_pos60 is None:
        raw_pos60 = _sf(ind.get("price_pos_60d"))
    if raw_pos60 is None:
        raw_pos60 = _sf(ind.get("pos60_pct"))
    price_pos_60d = (raw_pos60 / 100.0) if (raw_pos60 is not None and raw_pos60 > 1.0) else raw_pos60

    pct_from_52w_high = _resolve_pct_from_52w_high(out, ind, tp, ohlcv_df=ohlcv_df)
    near_52w_high = bool(pct_from_52w_high is not None and pct_from_52w_high > NEAR_52W_HIGH_THRESHOLD)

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
        near_52w_high
        or (price_pos_60d is not None and price_pos_60d > HIGH_POS_60D_THRESHOLD)
        or (ma20_ext is not None and ma20_ext > HIGH_MA20_EXT_THRESHOLD)
    )
    is_leader_high_pos = bool(
        (price_pos_60d is not None and price_pos_60d > LEADER_HIGH_POS_60D_THRESHOLD)
        or (pct_from_52w_high is not None and pct_from_52w_high > LEADER_NEAR_52W_HIGH_THRESHOLD)
        or (ma20_ext is not None and ma20_ext > HIGH_MA20_EXT_THRESHOLD)
    )
    sig_trk_now = str(out.get("signal_track") or "").strip().upper()
    entry_cat_low = str(out.get("category") or "").strip().lower()
    entry_lbls = {
        str(out.get("category_label") or "").strip(),
        str(out.get("tactic") or "").strip(),
        str(out.get("tactical_tag") or "").strip(),
    }
    had_pullback_tag_on_leader = bool(
        sig_trk_now == "RIGHT_SIDE_LEADER"
        and (
            entry_cat_low in {"dip", "ignition", "watch"}
            or bool(entry_lbls & _LEADER_FORBIDDEN_PULLBACK_TACTICS)
            or any(_BOTTOM_IGNITION_RE.search(x) for x in entry_lbls if x)
        )
    )
    is_pullback_track = bool(
        sig_trk_now == "PULLBACK_DIP"
        or (sig_trk_now != "RIGHT_SIDE_LEADER" and entry_cat_low == "dip")
    )
    if is_high_pos:
        if is_pullback_track:
            high_repl = "强势回踩" if near_52w_high else "趋势中继"
        else:
            high_repl = (
                "高位博弈"
                if (
                    is_leader_high_pos
                    or near_52w_high
                    or (ma20_ext is not None and ma20_ext > HIGH_MA20_EXT_THRESHOLD)
                    or (price_pos_60d is not None and price_pos_60d > 0.80)
                )
                else "趋势中继"
            )
        scrubbed_r2 = _rewrite_card_texts(
            out,
            _BOTTOM_IGNITION_RE,
            high_repl,
            fields=("category_label", "tactic", "tactical_tag", "pod_label", "catalyst_note", "action_plan", "valuation_tag", "why_now", "risk_note"),
        )
        if bool(out.get("bottom_vol_ignition")):
            out["bottom_vol_ignition"] = False
            scrubbed_r2 = True
        if str(out.get("category") or "").lower() == "ignition":
            out["category"] = "dip" if is_pullback_track else ("watch" if (neg_resid_mom or not critique_passed) else "leader")
            out["category_label"] = high_repl
            scrubbed_r2 = True

        # High-position non-ETF equities in RIGHT_SIDE_LEADER without a specific breakout Pod MUST calibrate to 高位博弈
        sp_r2 = out.get("strategy_pod") if isinstance(out.get("strategy_pod"), Mapping) else None
        has_breakout_pod_r2 = bool(sp_r2 and str(sp_r2.get("pod_id") or "") in LEADER_BREAKOUT_POD_IDS)
        if (
            not is_etf
            and critique_passed
            and not neg_resid_mom
            and sig_trk_now == "RIGHT_SIDE_LEADER"
            and is_leader_high_pos
            and not has_breakout_pod_r2
        ):
            if (
                str(out.get("category_label") or "").strip() != "高位博弈"
                or str(out.get("tactic") or "").strip() != "高位博弈"
                or str(out.get("tactical_tag") or "").strip() != "高位博弈"
            ):
                out["category"] = "leader"
                out["category_label"] = "高位博弈"
                out["tactic"] = "高位博弈"
                out["tactical_tag"] = "高位博弈"
                high_repl = "高位博弈"
                scrubbed_r2 = True
        if scrubbed_r2:
            _upsert_critique_adjustment(adjustments, f"rule2_high_pos_aligned({high_repl})")

    # ------------------------------------------------------------------
    # Rule 3: High Valuation / Loss Risk Forbids "高安全边际 / 低估价值底"
    #         + Traditional Value Sector Forbids "高景气成长溢价"
    # ------------------------------------------------------------------
    if (not is_etf) and _detect_valuation_or_loss_risk(out):
        scrubbed_r3 = _rewrite_card_texts(
            out,
            _VALUATION_SAFE_RE,
            "技术博弈·严守止损纪律",
            fields=("valuation_tag", "catalyst_note", "action_plan", "why_now", "risk_note", "tactic", "tactical_tag", "category_label"),
        )
        if scrubbed_r3:
            _append_resistance_note(out, "技术博弈·严守止损纪律")
            _upsert_critique_adjustment(adjustments, "rule3_valuation_risk_aligned_tech_discipline")

    if (not is_etf) and _is_traditional_value_sector(out):
        val_obj = out.get("valuation") or out.get("setup_valuation") or {}
        disc_v = _sf(val_obj.get("pe_discount_pct")) if isinstance(val_obj, Mapping) else None
        val_repl = (
            "估值高于同业中枢"
            if ((disc_v is not None and disc_v < 0.0) or "溢价" in str(out.get("valuation_tag") or ""))
            else "周期盈利修复·估值中性"
        )
        scrubbed_val_sec = _rewrite_card_texts(
            out,
            _GROWTH_PREMIUM_RE,
            val_repl,
            fields=("valuation_tag", "catalyst_note", "action_plan", "why_now", "risk_note"),
        )
        if scrubbed_val_sec:
            _upsert_critique_adjustment(adjustments, f"rule3_value_sector_pe_premium_aligned({val_repl})")

    # ------------------------------------------------------------------
    # Dead-Angle B: >=95% Extreme Sector Crowding + High IVOL in RIGHT_SIDE_LEADER
    # ------------------------------------------------------------------
    crowd_pct = _sf(out.get("sector_crowding_pct"))
    high_ivol = _is_high_ivol_flagged(out)
    sig_trk_cur = str(out.get("signal_track") or "").strip().upper()
    in_right_leader = bool(
        sig_trk_cur == "RIGHT_SIDE_LEADER"
        or str(out.get("category") or "").strip().lower() == "leader"
    )
    already_crowd_pen = bool(out.get("crowded_high_ivol_penalized") or ("crowded_high_ivol" in prior_families))
    if (
        not is_etf
        and crowd_pct is not None
        and crowd_pct >= EXTREME_CROWDING_PCT_THRESHOLD
        and high_ivol
        and in_right_leader
    ):
        if not already_crowd_pen:
            _apply_conviction_deduction_and_tier_cap(out, deduct_pts=10, max_tier="B")
            out["crowded_high_ivol_penalized"] = True
            if isinstance(out.get("dual_track"), dict):
                dt_cr = dict(out["dual_track"])
                if _sf(dt_cr.get("track_a_score")) is not None:
                    dt_cr["track_a_score"] = round(max(0.0, float(dt_cr["track_a_score"]) - 18.0), 2)
                out["dual_track"] = dt_cr
        else:
            _apply_conviction_deduction_and_tier_cap(out, deduct_pts=0, max_tier="B")
        if str(out.get("action") or "").upper() == "BUY_BREAKOUT":
            out["action"] = "WAIT_PULLBACK"
            if "action_short" in out:
                out["action_short"] = "等回踩"
        _append_resistance_note(
            out,
            f"板块拥挤度达 {crowd_pct:.0f}% 分位且叠加高IVOL警戒(前10%)，严禁右侧追高，已扣分压降顺位",
        )
        _upsert_critique_adjustment(adjustments, f"crowded_high_ivol_leader_penalty(crowd={crowd_pct:.0f}%,deduct=10)")

    # ------------------------------------------------------------------
    # Dead-Angle C (All-Track Hard Rule): Unconditional High OSR (>=0.60)
    #   - Deducts 8~12 pts and hard-locks tier <= B across ALL tracks & ALL Pods
    # ------------------------------------------------------------------
    already_osr_pen = bool(out.get("high_osr_tier_capped") or ("high_osr_penalty" in prior_families))
    if (
        not is_etf
        and osr_val >= PULLBACK_HIGH_OSR_THRESHOLD
        and critique_passed
    ):
        osr_deduct = 12 if osr_val >= 0.85 else (10 if osr_val >= 0.78 else 8)
        sp_osr = out.get("strategy_pod") if isinstance(out.get("strategy_pod"), Mapping) else {}
        pids_osr = set(sp_osr.get("pod_ids") or ([sp_osr.get("pod_id")] if sp_osr.get("pod_id") else []))
        trk_osr = str(out.get("signal_track") or "").strip().upper()
        pre_sc_osr = _sf(out.get("conviction_score"))
        pre_tier_osr = str(out.get("conviction_tier") or "").strip().upper()
        protect_b_pod_floor = bool(
            not overhead_veto
            and osr_val < OSR_VETO_THRESHOLD
            and bool(pids_osr & (set(REVERSAL_POD_IDS) | {"CN_LEADER_FIRST_YIN"}))
            and _has_compact_tactical_pod_stop(out)
            and (trk_osr != "RIGHT_SIDE_LEADER" or bool(pids_osr & set(REVERSAL_POD_IDS)))
            and pre_sc_osr is not None
            and pre_sc_osr >= 62.0
            and pre_tier_osr in {"A", "B", ""}
        )
        min_score_for_clean_pod = 62 if protect_b_pod_floor else 35
        if not already_osr_pen:
            _apply_conviction_deduction_and_tier_cap(
                out,
                deduct_pts=osr_deduct,
                max_tier="B",
                min_score=min_score_for_clean_pod,
            )
            out["high_osr_tier_capped"] = True
            if isinstance(out.get("dual_track"), dict):
                dt_osr = dict(out["dual_track"])
                if _sf(dt_osr.get("track_a_score")) is not None:
                    dt_osr["track_a_score"] = round(max(0.0, float(dt_osr["track_a_score"]) - float(osr_deduct)), 2)
                if _sf(dt_osr.get("track_b_score")) is not None and not dt_osr.get("osr_tb_penalized"):
                    dt_osr["track_b_score"] = round(max(0.0, float(dt_osr["track_b_score"]) - float(osr_deduct)), 2)
                    dt_osr["osr_tb_penalized"] = True
                out["dual_track"] = dt_osr
        else:
            _apply_conviction_deduction_and_tier_cap(out, deduct_pts=0, max_tier="B", min_score=min_score_for_clean_pod)
        _append_resistance_note(
            out,
            f"上方密集套牢区（OSR {osr_val:.2f}），仅限快进快出博反抽（评级硬锁B级上限）",
        )
        _append_quant_badge(
            out,
            key="overhead_osr_pb",
            label=f"密集套牢 OSR {osr_val:.2f}",
            tone="ochre",
            tip=f"上方密集套牢区（OSR {osr_val:.2f} >= 0.60），无条件扣减 {osr_deduct} 分并硬锁 <=B 级上限",
        )
        _upsert_critique_adjustment(adjustments, f"pullback_high_osr_penalty(osr={osr_val:.2f},deduct={osr_deduct})")

    # ------------------------------------------------------------------
    # Bidirectional Track-Tactic Alignment & Phase 3B Pod Label Passthrough
    #   - Active Strategy Pod -> expose `pod_id` / `pod_label` / `tactic` / `tactical_tag`
    #   - `RIGHT_SIDE_LEADER` -> NEVER display `错杀回撤 / 底部启动 / 强势回踩` (preserve `高位博弈` from Rule 2!)
    #   - `PULLBACK_DIP` -> NEVER display contradictory `右侧主升 / 高位博弈`
    # ------------------------------------------------------------------
    final_trk = str(out.get("signal_track") or "").strip().upper()
    sp_final = out.get("strategy_pod") if isinstance(out.get("strategy_pod"), Mapping) else None
    if (
        not is_etf
        and sp_final
        and str(sp_final.get("pod_id") or "") in REVERSAL_POD_IDS
        and final_trk == "RIGHT_SIDE_LEADER"
    ):
        # Mean-reversion / freeze-survivor pods belong on PULLBACK_DIP, never masquerading as RIGHT_SIDE_LEADER
        out["signal_track"] = "PULLBACK_DIP"
        out["signal_track_label"] = "好票回踩潜伏轨"
        if "cn_track_label" in out:
            out["cn_track_label"] = "好票回踩潜伏轨"
        final_trk = "PULLBACK_DIP"
        if isinstance(out.get("dual_track"), dict):
            dt_mr = dict(out["dual_track"])
            dt_mr["track_a_eligible"] = False
            dt_mr["assigned_track"] = "PULLBACK_DIP"
            dt_mr["assigned_track_label"] = "好票回踩潜伏轨"
            out["dual_track"] = dt_mr
        _sync_card_conviction_labels(out)

    if sp_final and sp_final.get("pod_id"):
        pod_id_s = str(sp_final.get("pod_id") or "").strip()
        pod_lbl = str(sp_final.get("tactical_tag") or sp_final.get("pod_label") or "").strip()
        out["pod_id"] = pod_id_s
        if pod_lbl:
            sp_mut = dict(sp_final)
            sp_mut["pod_label"] = pod_lbl
            out["strategy_pod"] = sp_mut
            out["pod_label"] = pod_lbl
            out["tactical_tag"] = pod_lbl
            out["tactic"] = pod_lbl
    else:
        out["pod_id"] = ""
        out["pod_label"] = ""
        if not is_etf and critique_passed and final_trk == "RIGHT_SIDE_LEADER":
            leader_target_lbl = "高位博弈" if is_leader_high_pos else "右侧主升"
            cur_cat_f = str(out.get("category") or "").strip().lower()
            cur_cl_f = str(out.get("category_label") or "").strip()
            cur_t_f = str(out.get("tactic") or "").strip()
            cur_tt_f = str(out.get("tactical_tag") or "").strip()
            misaligned_now = bool(
                had_pullback_tag_on_leader
                or cur_cat_f in {"dip", "ignition", "watch"}
                or cur_cl_f in _LEADER_FORBIDDEN_PULLBACK_TACTICS
                or cur_t_f in _LEADER_FORBIDDEN_PULLBACK_TACTICS
                or cur_tt_f in _LEADER_FORBIDDEN_PULLBACK_TACTICS
            )
            out["category"] = "leader"
            out["category_label"] = leader_target_lbl
            out["tactic"] = leader_target_lbl
            out["tactical_tag"] = leader_target_lbl
            if misaligned_now:
                _upsert_critique_adjustment(adjustments, f"track_tactic_aligned({leader_target_lbl})")
        elif not is_etf and critique_passed and final_trk == "PULLBACK_DIP":
            pb_lbl = "强势回踩" if is_high_pos else "回踩低吸"
            cur_cat_p = str(out.get("category") or "").strip().lower()
            cur_cl_p = str(out.get("category_label") or "").strip()
            pb_aligned = False
            if (
                cur_cat_p == "leader"
                or cur_cl_p in _PULLBACK_FORBIDDEN_LEADER_TACTICS
                or bool(cur_cl_p and _LEADER_LABEL_RE.search(cur_cl_p))
            ):
                out["category"] = "dip"
                out["category_label"] = pb_lbl
                pb_aligned = True
            for tk_k in ("tactic", "tactical_tag"):
                cur_tv = str(out.get(tk_k) or "").strip()
                if (
                    not cur_tv
                    or cur_tv in _PULLBACK_FORBIDDEN_LEADER_TACTICS
                    or bool(_LEADER_LABEL_RE.search(cur_tv))
                ):
                    out[tk_k] = str(out.get("category_label") or pb_lbl)
                    if cur_tv:
                        pb_aligned = True
            if pb_aligned:
                _upsert_critique_adjustment(adjustments, f"track_tactic_aligned({out.get('category_label') or pb_lbl})")
        else:
            base_lbl = str(out.get("tactical_tag") or out.get("tactic") or out.get("category_label") or "").strip()
            if base_lbl:
                out.setdefault("tactic", base_lbl)
                out.setdefault("tactical_tag", base_lbl)

    if str(out.get("signal_track") or "").strip().upper() == "PULLBACK_DIP" and "右侧试错观察" in str(out.get("conviction_label") or ""):
        _sync_card_conviction_labels(out)
    if pct_from_52w_high is not None:
        out["pct_from_52w_high"] = round(float(pct_from_52w_high), 4)
    if ma20_ext is not None:
        out["ma20_ext"] = round(float(ma20_ext), 4)
    out["critique_passed"] = bool(critique_passed)
    out["osr"] = round(float(osr_val), 4)
    out["osr_vol_thrust"] = round(float(vol_thrust_val), 4)
    out["overhead_supply_veto"] = bool((not is_etf) and overhead_veto)
    out["critique_adjustments"] = _finalize_critique_adjustments(
        adjustments,
        final_track=str(out.get("signal_track") or ""),
    )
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
