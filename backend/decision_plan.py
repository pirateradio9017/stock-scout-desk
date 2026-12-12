"""Backend Single Source of Truth (`DecisionPlan`) for Stock Scout Desk.

Eliminates all 6 card/detail data & reasoning contradictions permanently:
  1. Buy Zone decoupled from `current_price` (never clamps `buy_zone_high = min(upper, current_price)`).
     Action state & labels are uniquely determined by geometry (`current_price` vs `[buy_zone_low, buy_zone_high]`):
       - `current_price > buy_zone_high * 1.01` -> `WAIT_PULLBACK` ("好票等回踩"), STRICTLY FORBIDDING
         "真金白银击球" or any immediate-buy badge.
       - `buy_zone_low <= current_price <= buy_zone_high * 1.01` -> `IN_BUY_ZONE` ("已入买区·分批击球").
       - Track A breakout above pivot below chase redline -> `BREAKOUT_ACTION` ("右侧突破击球").
  2. Static daily structural Stop-Loss anchored strictly to confirmed prior EOD bar (`prev_eod_EMA50`,
     `swing_low_10d`, `AVWAP - 1.5*ATR_eod`, `EMA20 - 1.2*ATR_eod`). Intraday price drops NEVER push
     stop_loss downward; `stop_loss_anchor_label` strictly reflects the exact winning formula anchor.
  3. Resistance-Aware Net R:R (`net_rr_market`, `net_rr_pullback`, `effective_rr`) after bilateral friction:
       - `overhang_90d >= 50%` => `effective_rr = 0.7 * net_rr_t1 + 0.3 * net_rr_t2`.
       - `net_rr_t1 < 0.8` => Pillar 5 (`rr_structure`) capped at <= 10/20.
  4. Five-Pillar Hard Caps (Valuation Quality <= 8/20 if ROE<=0 or neg recurring profit; <= 9/20 if
     PE>150x or peer premium >200%; Trend Alpha <= 15/25 if ret_60d<0 or dist_52w<-40% or Stage1+overhang>=50%).
  5. Unified position sizing (`campaign_max_pct`, `tranche_exec_pct`, `exec_shares`) with exact exchange lot rounder
     `round_ashare_shares(symbol, raw_shares)`:
       - Main / ChiNext / CN ETF: floor to 100-share multiples (<100 -> 0).
       - STAR (688*/689* equities): <200 -> 0; >=200 -> 1-share increment above 200 (real SSE STAR rule!).
       - BSE (8*/4*/920*/.BJ equities): <100 -> 0; >=100 -> 1-share increment above 100 (real BSE rule!).
       - US: floor to >=1 integer share.
  6. Time-aware intraday copy (`尾盘` ONLY allowed 14:30~15:00 CN / last 30m US; otherwise "盘中偏离日内均价(VWAP)")
     + strict field separation ("上方近90日套牢筹码偏重" in `core_resistance_notes`, NEVER in `invalidation_rule`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd

from backend.holding_lifecycle import classify_asset_track

TZ_CN = timezone(timedelta(hours=8))
TZ_ET = ZoneInfo("America/New_York")

ActionState = Literal[
    "BREAKOUT_ACTION",
    "IN_BUY_ZONE",
    "BELOW_BUY_ZONE_ABOVE_STOP",
    "WAIT_PULLBACK",
    "BELOW_BUY_ZONE_WATCH",
    "STOP_BREACHED",
    "NO_BUY",
    "AVOID_EXIT",
]

BuyZoneStatus = Literal[
    "ABOVE_BUY_ZONE",
    "IN_BUY_ZONE",
    "BELOW_BUY_ZONE_ABOVE_STOP",
    "BELOW_STOP",
    "UNKNOWN",
]

ACTION_STATE_LABELS_CN: dict[ActionState, str] = {
    "BREAKOUT_ACTION": "右侧突破击球",
    "IN_BUY_ZONE": "已入买区·分批击球",
    "BELOW_BUY_ZONE_ABOVE_STOP": "买区下沿 · 贴止损博弈",
    "WAIT_PULLBACK": "好票等回踩",
    "BELOW_BUY_ZONE_WATCH": "跌破买区·守止损观察",
    "STOP_BREACHED": "已破止损 · 放弃击球",
    "NO_BUY": "观察等待",
    "AVOID_EXIT": "风控回避·禁手",
}

US_ROUNDTRIP_COST_BPS = 20.0
CN_ROUNDTRIP_COST_BPS = 25.0

# Board-tiered CN dynamic liquidity & 10cm vs 20cm volatility elasticity constants (SSOT)
CN_MAIN_GEM_MIN_CAP_YI = 150.0
CN_MAIN_GEM_MIN_AMT_20D_YI = 8.0
CN_STAR_MIN_CAP_YI = 200.0
CN_STAR_MIN_AMT_20D_YI = 10.0


def classify_cn_board_regime(
    symbol: str,
    market: str = "CN",
    asset_class: str = "equity",
) -> dict[str, Any]:
    """Canonical board elasticity & liquidity-tier classifier (`MAIN_10` vs `GEM_STAR_20` vs `BSE_30` / ETF / US).

    Single Source of Truth shared by `universe_pool`, `regime_router`, `decision_plan`, `playbooks`,
    and `conviction_engine`:
      - `MAIN_10` (沪深主板 60*/00*, ±10%):
          * Dynamic pool: Market Cap >= 150亿 RMB & 20D Avg Turnover >= 8亿 RMB
          * Track A chase redline: `EMA10 + 2.2 * ATR_eod`
          * Structural stop-loss width band: `[3.5%, 9.0%]`
      - `GEM_STAR_20` (创业板 300*/301* & 科创板 688*/689*, ±20%):
          * Dynamic pool: ChiNext `>= 150亿 & >= 8亿`; STAR `>= 200亿 & >= 10亿`
          * Track A chase redline: `EMA10 + 2.6 * ATR_eod`
          * Structural stop-loss width band: `[4.5%, 12.5%]`
    """
    mkt = str(market or "CN").strip().upper()
    sym_u = str(symbol or "").strip().upper()
    ac = str(asset_class or "equity").strip().lower()
    track_info = classify_asset_track(sym_u, mkt, {"asset_class": ac})

    if mkt != "CN":
        is_etf_u = bool(track_info["is_etf"])
        return {
            "board_regime": "US_ETF" if is_etf_u else "US",
            "sub_board": "US_ETF" if is_etf_u else "US_EQUITY",
            "label_cn": "美股ETF" if is_etf_u else "美股",
            "limit_pct": None,
            "chase_atr_mult": 2.5,
            "stop_min_pct": None,
            "stop_max_pct": None,
            "dyn_min_cap_yi": None,
            "dyn_min_amt_yi": None,
            "min_order_qty": 1,
            "is_main": False,
            "is_chinext": False,
            "is_star": False,
            "is_bse": False,
            "is_etf": is_etf_u,
            "is_intraday_t0": bool(track_info["is_intraday_t0"]),
            "etf_settlement_label": str(track_info["etf_settlement_label"]),
        }

    is_etf_cn = bool(track_info["is_etf"])
    if is_etf_cn:
        lim = 20 if str(track_info["bare_symbol"]).startswith(("588", "589", "159915", "159949")) else 10
        return {
            "board_regime": "CN_ETF",
            "sub_board": "CN_ETF",
            "label_cn": "A股ETF",
            "limit_pct": lim,
            "chase_atr_mult": 2.5,
            "stop_min_pct": None,
            "stop_max_pct": None,
            "dyn_min_cap_yi": None,
            "dyn_min_amt_yi": None,
            "min_order_qty": 100,
            "is_main": False,
            "is_chinext": False,
            "is_star": False,
            "is_bse": False,
            "is_etf": True,
            "is_intraday_t0": bool(track_info["is_intraday_t0"]),
            "etf_settlement_label": str(track_info["etf_settlement_label"]),
        }

    if sym_u.startswith(("688", "689")):
        return {
            "board_regime": "GEM_STAR_20",
            "sub_board": "STAR_20",
            "label_cn": "科创板(20cm)",
            "limit_pct": 20,
            "chase_atr_mult": 2.6,
            "stop_min_pct": 0.045,
            "stop_max_pct": 0.125,
            "dyn_min_cap_yi": CN_STAR_MIN_CAP_YI,
            "dyn_min_amt_yi": CN_STAR_MIN_AMT_20D_YI,
            "min_order_qty": 200,
            "is_main": False,
            "is_chinext": False,
            "is_star": True,
            "is_bse": False,
            "is_etf": False,
        }

    if sym_u.startswith(("300", "301")):
        return {
            "board_regime": "GEM_STAR_20",
            "sub_board": "CHINEXT_20",
            "label_cn": "创业板(20cm)",
            "limit_pct": 20,
            "chase_atr_mult": 2.6,
            "stop_min_pct": 0.045,
            "stop_max_pct": 0.125,
            "dyn_min_cap_yi": CN_MAIN_GEM_MIN_CAP_YI,
            "dyn_min_amt_yi": CN_MAIN_GEM_MIN_AMT_20D_YI,
            "min_order_qty": 100,
            "is_main": False,
            "is_chinext": True,
            "is_star": False,
            "is_bse": False,
            "is_etf": False,
        }

    if sym_u.endswith(".BJ") or sym_u.startswith(("8", "4", "920")):
        return {
            "board_regime": "BSE_30",
            "sub_board": "BSE_30",
            "label_cn": "北交所(30cm)",
            "limit_pct": 30,
            "chase_atr_mult": 2.6,
            "stop_min_pct": 0.050,
            "stop_max_pct": 0.140,
            "dyn_min_cap_yi": CN_MAIN_GEM_MIN_CAP_YI,
            "dyn_min_amt_yi": CN_MAIN_GEM_MIN_AMT_20D_YI,
            "min_order_qty": 100,
            "is_main": False,
            "is_chinext": False,
            "is_star": False,
            "is_bse": True,
            "is_etf": False,
        }

    # Default CN equity: Shanghai / Shenzhen Main Board (60*/00*, ±10%)
    return {
        "board_regime": "MAIN_10",
        "sub_board": "MAIN_10",
        "label_cn": "沪深主板(10cm)",
        "limit_pct": 10,
        "chase_atr_mult": 2.2,
        "stop_min_pct": 0.035,
        "stop_max_pct": 0.090,
        "dyn_min_cap_yi": CN_MAIN_GEM_MIN_CAP_YI,
        "dyn_min_amt_yi": CN_MAIN_GEM_MIN_AMT_20D_YI,
        "min_order_qty": 100,
        "is_main": True,
        "is_chinext": False,
        "is_star": False,
        "is_bse": False,
        "is_etf": False,
    }


def _sf(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def classify_buy_zone_status(
    price: Any,
    buy_zone_low: Any,
    buy_zone_high: Any,
    stop_loss: Any,
) -> dict[str, str]:
    """Classify `price` into 4 strictly mutually exclusive geometric buy-zone intervals.

    Intervals (with safe degradation when `buy_zone_low`, `buy_zone_high`, or `stop_loss` is missing):
      1. `ABOVE_BUY_ZONE`            (`price > buy_zone_high`)
      2. `IN_BUY_ZONE`               (`buy_zone_low <= price <= buy_zone_high`, and `price > stop_loss` when present)
      3. `BELOW_BUY_ZONE_ABOVE_STOP` (`stop_loss < price < buy_zone_low`)
      4. `BELOW_STOP`                (`price <= stop_loss`)
    """
    eps = 1e-9
    px_raw = _sf(price)
    lo_raw = _sf(buy_zone_low)
    hi_raw = _sf(buy_zone_high)
    sl_raw = _sf(stop_loss)

    px = px_raw if (px_raw is not None and px_raw > 0.0) else None
    lo = lo_raw if (lo_raw is not None and lo_raw > 0.0) else None
    hi = hi_raw if (hi_raw is not None and hi_raw > 0.0) else None
    if lo is not None and hi is not None and hi < lo:
        hi = lo
    sl = sl_raw if (sl_raw is not None and sl_raw > 0.0) else None

    if px is None:
        return {
            "zone_status": "UNKNOWN",
            "zone_label": "观察等待",
            "pod_suffix": "",
        }
    if sl is not None and px <= sl + eps:
        return {
            "zone_status": "BELOW_STOP",
            "zone_label": "已破止损 · 放弃击球",
            "pod_suffix": "",
        }
    if hi is not None and px > hi + eps:
        return {
            "zone_status": "ABOVE_BUY_ZONE",
            "zone_label": "好票等回踩",
            "pod_suffix": "",
        }
    if lo is not None and hi is not None and (lo - eps) <= px <= (hi + eps):
        return {
            "zone_status": "IN_BUY_ZONE",
            "zone_label": "已入买区·分批击球",
            "pod_suffix": " · 击球区",
        }
    if lo is not None and px < lo - eps:
        if sl is not None:
            return {
                "zone_status": "BELOW_BUY_ZONE_ABOVE_STOP",
                "zone_label": "买区下沿 · 贴止损博弈",
                "pod_suffix": " · 下沿博弈",
            }
        return {
            "zone_status": "UNKNOWN",
            "zone_label": "跌破买区 · 观望",
            "pod_suffix": "",
        }
    return {
        "zone_status": "UNKNOWN",
        "zone_label": "观察等待",
        "pod_suffix": "",
    }


# ---------------------------------------------------------------------------
# 1. Exact Lot Rounder (`round_ashare_shares` & `round_market_shares`)
# ---------------------------------------------------------------------------


def round_ashare_shares(symbol: str, raw_shares: float, *, asset_class: str = "equity") -> int:
    """Real China A-share exchange order-quantity rounder.

    Exchange rules:
      - Shanghai/Shenzhen Main (60*/00*), ChiNext (300*/301*), CN ETFs (51*/15*/56*/58*/16*):
          <100 -> 0; >=100 -> floor to 100-share multiples.
      - SSE STAR Board (688*/689* equities):
          <200 -> 0; >=200 -> 1-share increment above 200 (`floor(raw_shares)`).
      - BSE (8*/4*/920*/.BJ equities):
          <100 -> 0; >=100 -> 1-share increment above 100 (`floor(raw_shares)`).
    """
    r = _sf(raw_shares)
    if r is None or r <= 0.0:
        return 0
    sym_u = str(symbol or "").strip().upper()
    ac = str(asset_class or "equity").strip().lower()
    is_etf = ac == "etf" or sym_u.startswith(("51", "15", "56", "58", "16"))
    if is_etf:
        if r + 1e-9 < 100.0:
            return 0
        return int(math.floor((r + 1e-9) / 100.0)) * 100
    if sym_u.startswith(("688", "689")):
        if r + 1e-9 < 200.0:
            return 0
        return int(math.floor(r + 1e-9))
    if sym_u.endswith(".BJ") or sym_u.startswith(("8", "4", "920")):
        if r + 1e-9 < 100.0:
            return 0
        return int(math.floor(r + 1e-9))
    if r + 1e-9 < 100.0:
        return 0
    return int(math.floor((r + 1e-9) / 100.0)) * 100


def round_market_shares(market: str, symbol: str, raw_shares: float, *, asset_class: str = "equity") -> int:
    mkt = str(market or "US").strip().upper()
    if mkt == "CN":
        return round_ashare_shares(symbol, raw_shares, asset_class=asset_class)
    r = _sf(raw_shares)
    if r is None or r + 1e-9 < 1.0:
        return 0
    return int(math.floor(r + 1e-9))


# ---------------------------------------------------------------------------
# 2. Intraday Time-Aware Copy Guard (Strict "尾盘" Window)
# ---------------------------------------------------------------------------


def is_tail_session_window(market: str, now_dt: datetime | None = None) -> bool:
    """Return True ONLY during CN 14:30~15:00 (UTC+8) or US last 30 minutes before close (15:30~16:00 ET)."""
    mkt = str(market or "CN").strip().upper()
    cur = now_dt if now_dt is not None else datetime.now(TZ_CN if mkt == "CN" else TZ_ET)
    if mkt == "CN":
        loc = cur.astimezone(TZ_CN) if cur.tzinfo is not None else cur.replace(tzinfo=TZ_CN)
        mins = loc.hour * 60 + loc.minute
        return (14 * 60 + 30) <= mins <= (15 * 60)
    loc_et = cur.astimezone(TZ_ET) if cur.tzinfo is not None else cur.replace(tzinfo=TZ_ET)
    mins_et = loc_et.hour * 60 + loc_et.minute
    # Standard US regular close 16:00 ET -> tail window 15:30~16:00 ET
    return (15 * 60 + 30) <= mins_et <= (16 * 60)


def format_intraday_vwap_phrase(market: str, now_dt: datetime | None = None) -> str:
    """Return time-accurate phrase distinguishing tail session from mid-session VWAP deviation."""
    if is_tail_session_window(market, now_dt):
        return "尾盘偏离日内均价(VWAP)"
    return "盘中偏离日内均价(VWAP)"


def sanitize_intraday_tail_copy(text: str, market: str, now_dt: datetime | None = None) -> str:
    """Ensure '尾盘' NEVER appears in copy outside CN 14:30~15:00 / US closing 30m."""
    if not text or is_tail_session_window(market, now_dt):
        return text
    s = str(text)
    replacements = (
        ("尾盘14:30后偏离VWAP急拉偷袭门控(封顶C级观察，严禁尾盘追高)", "盘中偏离日内均价(VWAP)急拉门控(封顶C级观察，严禁盘中追高)"),
        ("尾盘14:30后偏离VWAP急拉偷袭", "盘中偏离日内均价(VWAP)急拉"),
        ("尾盘偷袭警惕", "盘中偏离日内均价(VWAP)警惕"),
        ("尾盘偏离VWAP急拉偷袭警戒", "盘中偏离日内均价(VWAP)急拉警戒"),
        ("尾盘偏离VWAP", "盘中偏离日内均价(VWAP)"),
        ("尾盘急拉警惕", "盘中偏离日内均价(VWAP)警惕"),
        ("冲高回落/尾盘警戒", "盘中冲高回落/VWAP偏离警戒"),
        ("冲高回落或尾盘急拉警戒", "盘中冲高回落或偏离日内均价(VWAP)警戒"),
        ("严禁尾盘追高", "严禁盘中追高"),
        ("尾盘/本批继续入选", "本批继续入选"),
        ("尾盘定稿", "盘中跟踪"),
        ("尾盘", "盘中偏离日内均价(VWAP)"),
    )
    for old, new in replacements:
        if old in s:
            s = s.replace(old, new)
    return s


# ---------------------------------------------------------------------------
# 3. Conviction Label Harmonizer (Zero Label Contradictions)
# ---------------------------------------------------------------------------


def resolve_action_consistent_conviction_label(tier: str, action_state: str, *, signal_track: str = "") -> str:
    """Ensure WAIT_PULLBACK / NO_BUY / AVOID_EXIT NEVER co-render '真金白银击球' and align PULLBACK_DIP copy."""
    t = str(tier or "C").upper()
    st = str(action_state or "NO_BUY").upper()
    trk = str(signal_track or "").upper()
    is_pb_track = trk == "PULLBACK_DIP"
    if t == "D" or st in {"AVOID_EXIT", "STOP_BREACHED"}:
        return "D级 · 风控否决回避"
    if t == "C":
        return "C级 · 等待确认信号"
    if st == "WAIT_PULLBACK":
        return "A级 · 优质标的等回踩" if t == "A" else "B级 · 跟踪等待回踩"
    if st in {"NO_BUY", "BELOW_BUY_ZONE_WATCH"}:
        return "A级 · 高质标的待确认" if t == "A" else ("B级 · 回踩企稳观察" if is_pb_track else "B级 · 右侧试错观察")
    if st == "BELOW_BUY_ZONE_ABOVE_STOP":
        return "A级 · 下沿贴止损博弈" if t == "A" else "B级 · 下沿贴止损观察"
    if st == "BREAKOUT_ACTION":
        return "A级 · 右侧突破击球" if t == "A" else "B级 · 右侧突破试错"
    # IN_BUY_ZONE / BUY_NOW
    return "A级 · 真金白银击球" if t == "A" else ("B级 · 回踩买区试仓" if is_pb_track else "B级 · 右侧试错观察")


def resolve_sizing_aware_action_labels(
    *,
    action_state: str,
    conviction_tier: str,
    symbol: str,
    market: str = "CN",
    asset_class: str = "equity",
    exec_shares: int | None = None,
    campaign_max_pct: float = 0.0,
    zero_share_reason_code: str | None = None,
    sizing_binding_constraint: str = "",
    signal_track: str = "",
) -> tuple[str, str]:
    """Harmonize `action_state_label` & `conviction_label` with executable lot sizing (SSOT).

    Eliminates copy contradictions on A-share min-lot boundaries:
      - `IN_BUY_ZONE` with `exec_shares == 0` due to min-lot risk/cost budget constraint:
          -> `已入买区·一手超预算` / `{tier}级 · 一手超预算(0股)` (never says `分批击球` or `真金白银击球`!).
      - `IN_BUY_ZONE` with `exec_shares > 0` in the indivisible single-tranche band
        (Main/ChiNext/ETF `== 100`, STAR `< 300`, BSE `< 200`):
          -> `已入买区·单手试仓` / `{tier}级 · 单手试仓击球` (A) or `B级 · 单手试仓观察` (B).
      - `BREAKOUT_ACTION` with `exec_shares == 0` due to min-lot budget constraint:
          -> `右侧突破·一手超预算` / `{tier}级 · 一手超预算(0股)`.
    """
    st = str(action_state or "NO_BUY").upper()
    t = str(conviction_tier or "C").upper()
    mkt = str(market or "CN").upper()
    base_act_lbl = ACTION_STATE_LABELS_CN.get(st, st)  # type: ignore[arg-type]
    base_conv_lbl = resolve_action_consistent_conviction_label(t, st, signal_track=signal_track)

    if exec_shares is None or st not in {"IN_BUY_ZONE", "BELOW_BUY_ZONE_ABOVE_STOP", "BREAKOUT_ACTION"}:
        return base_act_lbl, base_conv_lbl

    sh = int(exec_shares)
    z_code = str(zero_share_reason_code or "").upper()
    bind = str(sizing_binding_constraint or "").upper()
    over_budget_zero = bool(
        sh == 0
        and float(campaign_max_pct or 0.0) > 0.0
        and (
            bind == "MIN_LOT_OVER_BUDGET"
            or z_code in {
                "RISK_BUDGET_INSUFFICIENT",
                "BOTH_TARGET_AND_RISK_INSUFFICIENT",
                "TARGET_NOTIONAL_INSUFFICIENT",
                "MAX_CAP_INSUFFICIENT",
                "LOT_ROUNDING_ZERO",
            }
        )
    )
    if over_budget_zero:
        act_lbl = (
            "已入买区·一手超预算"
            if st == "IN_BUY_ZONE"
            else ("买区下沿·一手超预算" if st == "BELOW_BUY_ZONE_ABOVE_STOP" else "右侧突破·一手超预算")
        )
        conv_lbl = f"{t}级 · 一手超预算(0股)" if t in {"A", "B"} else base_conv_lbl
        return act_lbl, conv_lbl

    if mkt == "CN" and sh > 0 and st == "IN_BUY_ZONE":
        bi = classify_cn_board_regime(symbol, mkt, asset_class)
        is_single_lot = bool(
            (bi["is_star"] and sh < 300)
            or (bi["is_bse"] and sh < 200)
            or ((not bi["is_star"]) and (not bi["is_bse"]) and sh == 100)
        )
        if is_single_lot:
            conv_lbl = "A级 · 单手试仓击球" if t == "A" else ("B级 · 单手试仓观察" if t == "B" else base_conv_lbl)
            return "已入买区·单手试仓", conv_lbl

    return base_act_lbl, base_conv_lbl


# ---------------------------------------------------------------------------
# 4. Static Confirmed-EOD Structural Anchor Extraction (Buy Zone + Stop Loss)
# ---------------------------------------------------------------------------


def extract_confirmed_eod_anchors(
    feat_df: pd.DataFrame,
    *,
    avwaps: dict[str, Any] | None = None,
    vol_profile: dict[str, Any] | None = None,
    smc: dict[str, Any] | None = None,
    is_intraday_bar: bool = False,
) -> dict[str, Any]:
    """Extract strictly static EOD anchors from the confirmed closed bar (prev_eod when intraday).

    Guarantees that when live intraday `current_price` fluctuates (e.g. 83.34 -> 82.78),
    `buy_zone_low`, `buy_zone_high`, and `stop_loss_price` remain 100% invariant!
    """
    n = len(feat_df)
    # When today's bar is an unclosed live intraday overlay, anchor strictly to iloc[-2] (confirmed prev EOD)
    eod_idx = -2 if (is_intraday_bar and n >= 2) else -1
    eod_row = feat_df.iloc[eod_idx]
    eod_df = feat_df.iloc[: n - 1] if (is_intraday_bar and n >= 2) else feat_df

    def _rf(col: str, default: float | None = None) -> float | None:
        if col not in eod_row.index:
            return default
        v = _sf(eod_row[col])
        return v if v is not None else default

    eod_close = _rf("close", 0.0) or 0.0
    atr_eod = _rf("atr14")
    if atr_eod is None or atr_eod <= 0:
        atr_eod = max(eod_close * 0.025, 0.01)

    c_series = pd.to_numeric(eod_df["close"], errors="coerce").dropna()
    l_series = pd.to_numeric(eod_df["low"], errors="coerce").dropna() if "low" in eod_df.columns else c_series
    h_series = pd.to_numeric(eod_df["high"], errors="coerce").dropna() if "high" in eod_df.columns else c_series

    ema5_eod = float(c_series.ewm(span=5, adjust=False).mean().iloc[-1]) if len(c_series) >= 5 else eod_close
    ema10_eod = float(c_series.ewm(span=10, adjust=False).mean().iloc[-1]) if len(c_series) >= 10 else eod_close
    ema20_eod = _rf("ema20")
    if ema20_eod is None and len(c_series) >= 15:
        ema20_eod = float(c_series.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50_eod = _rf("ema50")
    if ema50_eod is None and len(c_series) >= 35:
        ema50_eod = float(c_series.ewm(span=50, adjust=False).mean().iloc[-1])
    bbi_eod = _rf("bbi", eod_close)
    swing_low_10d = float(l_series.tail(10).min()) if len(l_series) >= 5 else (eod_close - 2.0 * atr_eod)
    pivot20_eod = _rf("pivot20")
    if pivot20_eod is None and len(h_series) >= 15:
        pivot20_eod = float(h_series.tail(20).max())

    av = avwaps or {}
    vp = vol_profile or {}
    sm = smc or {}

    return {
        "eod_close": eod_close,
        "atr_eod": atr_eod,
        "ema5_eod": ema5_eod,
        "ema10_eod": ema10_eod,
        "ema20_eod": ema20_eod,
        "ema50_eod": ema50_eod,
        "bbi_eod": bbi_eod,
        "swing_low_10d": swing_low_10d,
        "pivot20_eod": pivot20_eod,
        "avwap_low60": _sf(av.get("avwap_low60")),
        "avwap_event": _sf(av.get("avwap_event")),
        "poc": _sf(vp.get("poc")),
        "val": _sf(vp.get("val")),
        "support_hvn": _sf(vp.get("support_hvn")),
        "last_swing_low": _sf(sm.get("last_swing_low")),
    }


def compute_static_buy_zone_and_stop(
    market: str,
    eod_anchors: dict[str, Any],
    *,
    symbol: str = "",
    track: str = "PULLBACK_DIP",
    asset_class: str = "equity",
    current_price: float | None = None,
) -> dict[str, Any]:
    """Compute strictly EOD-static buy zone & structural stop loss (NEVER clamped by intraday price!)."""
    mkt = market.upper()
    eod_close = float(eod_anchors.get("eod_close") or current_price or 10.0)
    atr_eod = max(float(eod_anchors.get("atr_eod") or eod_close * 0.025), 0.01)
    nd = 2 if (mkt == "US" or eod_close >= 10.0) else 3
    board_info = classify_cn_board_regime(symbol, mkt, asset_class)
    chase_atr_mult = float(board_info["chase_atr_mult"])
    stop_min_pct = board_info.get("stop_min_pct")
    stop_max_pct = board_info.get("stop_max_pct")

    ema5 = _sf(eod_anchors.get("ema5_eod"))
    ema10 = _sf(eod_anchors.get("ema10_eod"))
    ema20 = _sf(eod_anchors.get("ema20_eod"))
    ema50 = _sf(eod_anchors.get("ema50_eod"))
    bbi = _sf(eod_anchors.get("bbi_eod"))
    av60 = _sf(eod_anchors.get("avwap_low60"))
    av_ev = _sf(eod_anchors.get("avwap_event"))
    poc = _sf(eod_anchors.get("poc"))
    val = _sf(eod_anchors.get("val"))
    hvn = _sf(eod_anchors.get("support_hvn"))
    sw10 = _sf(eod_anchors.get("swing_low_10d"))
    piv20 = _sf(eod_anchors.get("pivot20_eod")) or (eod_close * 1.02)

    is_track_a = str(track or "").upper() == "RIGHT_SIDE_LEADER"

    # ---- 1. Buy Zone strictly anchored to EOD structural levels (ZERO clamping by current_price!) ----
    if is_track_a:
        # Track A: Breakout Pivot or EMA5/EMA10 strong-trend support band
        e10 = ema10 if (ema10 and ema10 > 0) else (ema20 or eod_close * 0.98)
        e5 = ema5 if (ema5 and ema5 > 0) else max(e10, eod_close * 0.995)
        chase_redline = e10 + chase_atr_mult * atr_eod
        buy_low = max(0.01, e10 - 0.25 * atr_eod)
        buy_high = min(chase_redline * 0.99, max(e5 + 0.30 * atr_eod, piv20 * 1.01))
        if buy_high <= buy_low:
            buy_high = buy_low + 0.45 * atr_eod
        buy_anchor_label = "EMA5/EMA10强势承接带" if eod_close < piv20 else "突破枢轴/EMA10强势带"
        sup1_val = e10
        sup1_label = "日线EMA10"
    else:
        # Track B: Structural pullback anchor strictly below or near confirmed EOD close
        sup_cands: list[tuple[str, float]] = []
        for lbl, v in (
            ("日线EMA20", ema20),
            ("日线BBI", bbi),
            ("60日低点AVWAP", av60),
            ("财报日AVWAP", av_ev),
            ("90日筹码峰POC", poc),
            ("筹码下沿VAL", val),
            ("下方密集成交HVN", hvn),
            ("日线EMA50", ema50),
        ):
            if v is not None and 0.0 < v <= eod_close * 1.005:
                sup_cands.append((lbl, float(v)))
        sup_cands.sort(key=lambda x: x[1], reverse=True)
        near = [x for x in sup_cands if eod_close - 2.6 * atr_eod <= x[1] <= eod_close * 0.998]
        if near:
            sup1_label, sup1_val = near[0]
        elif sup_cands:
            sup1_label, sup1_val = sup_cands[0]
        else:
            sup1_label, sup1_val = "日线ATR结构支撑", max(0.01, eod_close - 1.2 * atr_eod)

        # Decoupled from current_price: pure structural band around EOD support!
        buy_low = max(0.01, sup1_val - 0.20 * atr_eod)
        buy_high = sup1_val + 0.35 * atr_eod
        buy_anchor_label = f"{sup1_label}结构买区"
        chase_redline = (ema10 + chase_atr_mult * atr_eod) if ema10 else (buy_high + 1.5 * atr_eod)

    buy_mid = 0.5 * (buy_low + buy_high)
    breakout_pivot = max(piv20 * 1.002, buy_high * 1.005)

    # ---- 2. Static Daily Structural Stop-Loss + Honest Formula Anchor Label ----
    # Candidate EOD structural stops (strictly evaluated from confirmed EOD series)
    av_ref = av_ev or av60
    stop_cands: list[tuple[str, float]] = []
    if ema50 is not None and ema50 > 0:
        stop_cands.append(("日线EMA50", ema50))
    if sw10 is not None and sw10 > 0:
        stop_cands.append(("10日波谷", sw10))
    if av_ref is not None and av_ref > 0:
        av_st = max(0.01, av_ref - 1.5 * atr_eod)
        stop_cands.append(("AVWAP-1.5ATR", av_st))
    if is_track_a and ema20 is not None and ema20 > 0:
        stop_cands.append(("日线EMA20-1.0ATR", max(0.01, ema20 - 1.0 * atr_eod)))

    # Acceptable static risk envelope relative to static buy_mid (NEVER relative to intraday price!)
    if stop_min_pct is not None and stop_max_pct is not None:
        # 10cm (MAIN_10: [3.5%, 9.0%]) vs 20cm (GEM_STAR_20: [4.5%, 12.5%]) adaptive structural stop band
        # Enforce >= 1.35 * ATR_eod anti-whipsaw noise floor (clamped inside board band) so low-vol blue chips
        # retain narrow stops while high-beta Main-Board tech leaders avoid 3.5%-floor whipsaws & over-sizing.
        scale = float(10 ** nd)
        pct_floor = max(0.01, math.ceil(buy_mid * (1.0 - float(stop_max_pct)) * scale) / scale)
        pct_ceil = max(pct_floor, math.floor(buy_mid * (1.0 - float(stop_min_pct)) * scale) / scale)
        atr_ref = min(buy_mid, eod_close) if eod_close > 0 else buy_mid
        atr_ceil = max(0.01, math.floor((atr_ref - 1.35 * atr_eod) * scale) / scale)
        buy_low_ceil = math.floor((buy_low * 0.992) * scale) / scale
        max_stop_ceil = max(pct_floor, min(pct_ceil, atr_ceil, buy_low_ceil))
        # Cap excessive ATR distance (<= 2.8*ATR_eod) so low-vol blue chips never grab a 4.5xATR distant stop
        atr_floor = max(0.01, math.ceil((buy_mid - 2.8 * atr_eod) * scale) / scale)
        min_stop_floor = max(pct_floor, min(max_stop_ceil, atr_floor))
        in_band = [(lbl, v) for lbl, v in stop_cands if min_stop_floor <= v <= max_stop_ceil]
        if in_band:
            in_band.sort(key=lambda x: x[1], reverse=True)
            stop_anchor_label, stop_val = in_band[0]
        else:
            raw_fb = max(0.01, sup1_val - 0.85 * atr_eod)
            if raw_fb < min_stop_floor:
                stop_val = min_stop_floor
                stop_anchor_label = f"{sup1_label}·{board_info['label_cn']}买区止损上限({float(stop_max_pct)*100:.1f}%)"
            elif raw_fb > max_stop_ceil:
                stop_val = max_stop_ceil
                if atr_ceil <= pct_ceil + 1e-9 and atr_ceil <= buy_low_ceil + 1e-9 and max_stop_ceil > pct_floor + 1e-9:
                    stop_anchor_label = f"{sup1_label}·1.35ATR防洗盘"
                elif max_stop_ceil <= pct_floor + 1e-9:
                    stop_anchor_label = f"{sup1_label}·{board_info['label_cn']}买区止损上限({float(stop_max_pct)*100:.1f}%)"
                else:
                    stop_anchor_label = f"{sup1_label}·{board_info['label_cn']}买区最小缓冲({float(stop_min_pct)*100:.1f}%)"
            else:
                stop_val = raw_fb
                stop_anchor_label = f"{sup1_label}-0.85ATR"
        stop_val_r = min(pct_ceil, max(pct_floor, round(stop_val, nd)))
    else:
        is_low_vol_etf = str(asset_class or "equity").lower() == "etf" and eod_close > 0 and (atr_eod / eod_close) < 0.004
        min_stop_floor = max(0.01, buy_mid - 2.8 * atr_eod)
        max_stop_ceil = buy_mid - (0.6 * atr_eod if is_low_vol_etf else 1.1 * atr_eod)
        max_stop_ceil = min(max_stop_ceil, buy_low * (0.992 if is_low_vol_etf else 0.985))

        in_band = [
            (lbl, v) for lbl, v in stop_cands
            if min_stop_floor <= v <= max_stop_ceil
        ]
        if in_band:
            # Pick highest valid structural stop inside risk envelope (tightest honest structure)
            in_band.sort(key=lambda x: x[1], reverse=True)
            stop_anchor_label, stop_val = in_band[0]
        else:
            # Fallback: pick closest structural anchor below max_stop_ceil if within 3.5*ATR, else static ATR structural stop
            below_ceil = [(lbl, v) for lbl, v in stop_cands if max(0.01, buy_mid - 3.5 * atr_eod) <= v <= max_stop_ceil]
            if below_ceil:
                below_ceil.sort(key=lambda x: x[1], reverse=True)
                stop_anchor_label, stop_val = below_ceil[0]
            else:
                stop_val = max(0.01, min(max_stop_ceil, sup1_val - 0.85 * atr_eod))
                stop_anchor_label = f"{sup1_label}-0.85ATR"
        stop_val_r = round(stop_val, nd)

    stop_width_pct = round(max(0.0, (buy_mid - stop_val_r) / buy_mid * 100.0), 2) if buy_mid > 0 else 0.0
    return {
        "eod_close": round(eod_close, nd),
        "atr_eod": round(atr_eod, nd),
        "board_regime": board_info["board_regime"],
        "sub_board": board_info["sub_board"],
        "limit_pct": board_info["limit_pct"],
        "chase_atr_mult": chase_atr_mult,
        "stop_band_pct": (
            [round(float(stop_min_pct) * 100.0, 1), round(float(stop_max_pct) * 100.0, 1)]
            if (stop_min_pct is not None and stop_max_pct is not None)
            else None
        ),
        "stop_width_pct": stop_width_pct,
        "support_1": round(sup1_val, nd),
        "support_1_label": sup1_label,
        "buy_zone_low": round(buy_low, nd),
        "buy_zone_high": round(buy_high, nd),
        "buy_zone_mid": round(buy_mid, nd),
        "buy_zone_anchor_label": buy_anchor_label,
        "breakout_pivot": round(breakout_pivot, nd),
        "chase_redline": round(chase_redline, nd),
        "stop_loss_price": stop_val_r,
        "stop_loss_anchor_label": stop_anchor_label,
    }


# ---------------------------------------------------------------------------
# 5. Resistance-Aware Net R:R & Effective Scoring R:R
# ---------------------------------------------------------------------------


def compute_resistance_aware_rr(
    market: str,
    *,
    current_price: float,
    buy_zone_mid: float,
    stop_loss: float,
    target_1: float,
    target_2: float,
    overhang_90d_pct: float = 0.0,
    shares: int | None = None,
    is_etf: bool = False,
) -> dict[str, Any]:
    """Compute bilateral-cost-adjusted market & pullback Net R:R + overhang-weighted effective R:R."""
    from backend.conviction_engine import compute_net_reward_risk_detail

    nd = 2 if (str(market or "US").upper() == "US" or float(current_price or 0.0) >= 10.0) else 3
    px_r = round(float(current_price), nd)
    b_mid_r = round(float(buy_zone_mid), nd)
    sl_r = round(float(stop_loss), nd)
    t1_r = round(float(target_1), nd)
    t2_r = round(float(target_2), nd)

    det_mkt_t1 = compute_net_reward_risk_detail(market, px_r, sl_r, t1_r, shares=shares, is_etf=is_etf)
    det_mkt_t2 = compute_net_reward_risk_detail(market, px_r, sl_r, t2_r, shares=shares, is_etf=is_etf)
    det_pb_t1 = compute_net_reward_risk_detail(market, b_mid_r, sl_r, t1_r, shares=shares, is_etf=is_etf)
    det_pb_t2 = compute_net_reward_risk_detail(market, b_mid_r, sl_r, t2_r, shares=shares, is_etf=is_etf)

    rr_mkt_t1 = det_mkt_t1["net_rr"]
    rr_mkt_t2 = det_mkt_t2["net_rr"]
    rr_pb_t1 = det_pb_t1["net_rr"]
    rr_pb_t2 = det_pb_t2["net_rr"]

    # Effective scoring R:R: heavy overhang (>=50%) MUST weight T1 heavily (70% T1 + 30% T2)!
    eff_rr: float | None
    if rr_mkt_t2 is None:
        eff_rr = None
    elif overhang_90d_pct >= 50.0:
        t1_v = rr_mkt_t1 if rr_mkt_t1 is not None else 0.0
        eff_rr = round(0.7 * max(0.0, float(t1_v)) + 0.3 * max(0.0, float(rr_mkt_t2)), 2)
    else:
        eff_rr = rr_mkt_t2

    p5_capped_by_t1 = bool(rr_mkt_t1 is not None and float(rr_mkt_t1) < 0.8)
    return {
        "net_rr_market_t1": rr_mkt_t1,
        "net_rr_market": rr_mkt_t2,
        "net_rr_pullback_t1": rr_pb_t1,
        "net_rr_pullback": rr_pb_t2,
        "effective_rr": eff_rr,
        "est_cost_bps": float(det_mkt_t2["est_cost_bps"]),
        "roundtrip_cost": det_mkt_t2["roundtrip_cost"],
        "missing_reason": det_mkt_t2["missing_reason"],
        "p5_capped_by_t1": p5_capped_by_t1,
        "overhang_weighted": bool(overhang_90d_pct >= 50.0),
    }


# ---------------------------------------------------------------------------
# 6. Five-Pillar Hard Caps (Anti-Washout of High-PE/Neg-ROE & Deep-Drawdown Traps)
# ---------------------------------------------------------------------------


def apply_five_pillar_hard_caps(
    pillars: dict[str, Any],
    *,
    roe_pct: float | None = None,
    deducted_net_profit: float | None = None,
    net_margin_pct: float | None = None,
    pe: float | None = None,
    peer_premium_pct: float | None = None,
    ret_60d_pct: float | None = None,
    dist_52w_high_pct: float | None = None,
    stage_code: str = "",
    overhang_90d_pct: float = 0.0,
    net_rr_t1: float | None = None,
    asset_class: str = "equity",
) -> tuple[dict[str, Any], list[str]]:
    """Enforce deterministic non-overridable hard caps on Pillars 2, 4 & 5."""
    out = dict(pillars)
    cap_notes: list[str] = []
    is_eq = str(asset_class or "equity").lower() != "etf"

    # Pillar 4: Valuation Quality (0..20) Hard Caps
    if is_eq:
        p4 = int(out.get("valuation_quality") or 0)
        neg_profit_or_roe = bool(
            (roe_pct is not None and roe_pct <= 0.0)
            or (deducted_net_profit is not None and deducted_net_profit < 0.0)
            or (net_margin_pct is not None and net_margin_pct < 0.0)
        )
        extreme_val = bool(
            (pe is not None and pe > 150.0)
            or (peer_premium_pct is not None and peer_premium_pct > 200.0)
        )
        if neg_profit_or_roe and p4 > 8:
            p4 = 8
            cap_notes.append("ROE<=0或扣非净利为负，估值质量封顶8/20")
        elif neg_profit_or_roe:
            p4 = min(p4, 8)
            cap_notes.append("ROE<=0或扣非净利为负(估值封顶8/20)")
        if extreme_val and p4 > 9:
            p4 = 9
            cap_notes.append("PE>150x或同业溢价>200%，估值质量封顶9/20")
        elif extreme_val:
            p4 = min(p4, 9)
        out["valuation_quality"] = p4

    # Pillar 2: Trend Alpha (0..25) Hard Cap (ETFs exempt from single-stock trapped-chip cap)
    p2 = int(out.get("trend_alpha") or 0)
    weak_trend_cap = bool(
        (ret_60d_pct is not None and ret_60d_pct < 0.0)
        or (dist_52w_high_pct is not None and dist_52w_high_pct < -40.0)
        or (is_eq and str(stage_code or "") == "STAGE_1_BASE" and overhang_90d_pct >= 50.0)
    )
    if weak_trend_cap:
        if p2 > 15:
            p2 = 15
        cap_notes.append("60日下跌/距52周高点<-40%/重套牢筑底，趋势Alpha封顶15/25")
        out["trend_alpha"] = p2

    # Pillar 5: Resistance-Aware Net R:R (0..20) Hard Cap
    p5 = int(out.get("rr_structure") or 0)
    if net_rr_t1 is not None and net_rr_t1 < 0.8:
        if p5 > 10:
            p5 = 10
        cap_notes.append(f"至T1阻力净赔率仅{net_rr_t1:.2f}:1(<0.8)，净赔率维度封顶10/20")
        out["rr_structure"] = p5

    out["hard_cap_notes"] = cap_notes
    return out, cap_notes


# ---------------------------------------------------------------------------
# 7. Canonical Backend SSOT `DecisionPlan`
# ---------------------------------------------------------------------------


@dataclass
class DecisionPlan:
    symbol: str
    market: str
    current_price: float
    is_intraday: bool
    signal_track: str
    signal_track_label: str
    action_state: ActionState
    action_state_label: str
    legacy_action: str
    conviction_score: int
    conviction_tier: str
    conviction_label: str
    buy_zone_low: float
    buy_zone_high: float
    buy_zone_mid: float
    buy_zone_anchor_label: str
    breakout_pivot: float
    chase_redline: float
    stop_loss_price: float
    stop_loss_anchor_label: str
    stop_pct_from_now: float
    target_1: float
    target_1_label: str
    target_2: float
    target_2_label: str
    net_rr_market: float | None
    net_rr_market_t1: float | None
    net_rr_pullback: float | None
    net_rr_pullback_t1: float | None
    effective_rr: float | None
    est_cost_bps: float
    campaign_max_pct: float
    tranche_exec_pct: float
    exec_shares: int
    exec_notional: float
    exec_risk_amount: float
    invalidation_rule: str
    core_resistance_notes: list[str] = field(default_factory=list)
    pillars: dict[str, Any] = field(default_factory=dict)
    time_window_label: str = ""
    board_regime: str = "MAIN_10"
    sub_board: str = "MAIN_10"
    limit_pct: int | None = None
    stop_width_pct: float = 0.0
    risk_budget_pct: float = 0.5
    risk_parity_raw_shares: float = 0.0
    sizing_binding_constraint: str = ""
    min_lot_risk_pct: float = 0.0
    raw_total_score: int = 0
    zone_status: str = "UNKNOWN"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_decision_plan(
    *,
    symbol: str,
    market: str,
    current_price: float,
    buy_zone_low: float,
    buy_zone_high: float,
    buy_zone_anchor_label: str,
    breakout_pivot: float,
    chase_redline: float,
    stop_loss_price: float,
    stop_loss_anchor_label: str,
    target_1: float,
    target_1_label: str,
    target_2: float,
    target_2_label: str,
    conviction_score: int,
    conviction_tier: str,
    signal_track: str = "PULLBACK_DIP",
    signal_track_label: str = "好票回踩潜伏轨",
    overhang_90d_pct: float = 0.0,
    campaign_max_pct: float = 0.0,
    equity: float = 1_000_000.0,
    base_risk_pct: float = 0.5,
    regime_mult: float = 1.0,
    atr_ratio: float | None = None,
    asset_class: str = "equity",
    leveraged: bool = False,
    hard_veto: bool = False,
    gated_wait: bool = False,
    force_wait_pullback: bool = False,
    breakout_vol_ok: bool = False,
    is_intraday: bool = False,
    extra_resistance_notes: list[str] | None = None,
    pillars: dict[str, Any] | None = None,
    now_dt: datetime | None = None,
    sizing_override: dict[str, Any] | None = None,
) -> DecisionPlan:
    """Construct the canonical SSOT `DecisionPlan` shared 100% identically by List & Detail APIs."""
    from backend.conviction_engine import compute_aligned_account_sizing

    mkt = str(market or "CN").upper()
    cur = "$" if mkt == "US" else "¥"
    px = max(float(current_price or 0.0), 0.01)
    nd = 2 if (mkt == "US" or px >= 10.0) else 3
    fmt_p = lambda v: f"{cur}{float(v):.{nd}f}"

    b_lo = round(float(buy_zone_low), nd)
    b_hi = round(max(float(buy_zone_high), b_lo), nd)
    b_mid = round(0.5 * (b_lo + b_hi), nd)
    sl_px = round(float(stop_loss_price), nd)
    t1_px = round(float(target_1), nd)
    t2_px = round(max(float(target_2), t1_px), nd)
    piv_px = round(float(breakout_pivot), nd)
    redline_px = round(float(chase_redline), nd)

    # 1. Pure Geometric Action State Resolution (4 strictly mutually exclusive buy-zone intervals;
    #    legacy_act & sizing_entry remain 100% invariant for zero scoring / sizing / R:R drift)
    stop_breached = sl_px > 0 and px <= sl_px + 1e-9
    is_track_a = str(signal_track).upper() == "RIGHT_SIDE_LEADER"
    bz_info = classify_buy_zone_status(px, b_lo, b_hi, sl_px)
    zone_status = bz_info["zone_status"]

    if hard_veto or str(conviction_tier).upper() == "D" or stop_breached:
        legacy_act = "AVOID_EXIT"
    elif force_wait_pullback and not gated_wait and str(conviction_tier).upper() in {"A", "B"}:
        legacy_act = "WAIT_PULLBACK"
    elif is_track_a and breakout_vol_ok and px >= piv_px * 0.998 and px <= redline_px and not gated_wait:
        legacy_act = "BUY_BREAKOUT"
    elif b_hi > 0 and px > b_hi * 1.01:
        legacy_act = "WAIT_PULLBACK"
    elif b_lo > 0 and b_hi > 0 and b_lo <= px <= b_hi * 1.01:
        if gated_wait:
            legacy_act = "NO_BUY"
        elif str(conviction_tier).upper() in {"A", "B"}:
            legacy_act = "BUY_NOW"
        else:
            legacy_act = "NO_BUY"
    else:
        if gated_wait or str(conviction_tier).upper() not in {"A", "B"}:
            legacy_act = "NO_BUY"
        else:
            legacy_act = "BUY_NOW"

    if stop_breached:
        act_state: ActionState = "STOP_BREACHED"
    elif hard_veto or str(conviction_tier).upper() == "D":
        act_state = "AVOID_EXIT"
    elif force_wait_pullback and not gated_wait and str(conviction_tier).upper() in {"A", "B"}:
        act_state = "WAIT_PULLBACK"
    elif is_track_a and breakout_vol_ok and px >= piv_px * 0.998 and px <= redline_px and not gated_wait:
        act_state = "BREAKOUT_ACTION"
    elif zone_status == "ABOVE_BUY_ZONE":
        act_state = "WAIT_PULLBACK"
    elif zone_status == "IN_BUY_ZONE":
        if gated_wait or str(conviction_tier).upper() not in {"A", "B"}:
            act_state = "NO_BUY"
        else:
            act_state = "IN_BUY_ZONE"
    elif zone_status == "BELOW_BUY_ZONE_ABOVE_STOP":
        if gated_wait or str(conviction_tier).upper() not in {"A", "B"}:
            act_state = "BELOW_BUY_ZONE_WATCH"
        else:
            act_state = "BELOW_BUY_ZONE_ABOVE_STOP"
    else:
        act_state = "NO_BUY"

    # Consistent conviction label (NEVER "真金白银击球" when WAIT_PULLBACK or outside buy zone!)
    conv_label = resolve_action_consistent_conviction_label(conviction_tier, act_state, signal_track=signal_track)

    # 2. Unified Campaign Max % vs First-Tranche Executable % & Rounded Shares
    eff_campaign_pct = 0.0 if legacy_act in {"AVOID_EXIT", "NO_BUY"} else max(0.0, float(campaign_max_pct or 0.0))
    # First-tranche execution sizing: driven by legacy_act so sizing & R:R stay 100% drift-free
    if legacy_act == "BUY_BREAKOUT":
        sizing_entry = max(px, piv_px)
        entry_basis = "breakout_trigger"
    elif legacy_act == "WAIT_PULLBACK":
        sizing_entry = b_mid
        entry_basis = "pullback_mid"
    else:
        sizing_entry = px
        entry_basis = "reference_price"

    if isinstance(sizing_override, dict):
        sizing = sizing_override
        eff_campaign_pct = float(sizing.get("campaign_max_pct", eff_campaign_pct) or 0.0)
    else:
        sizing = compute_aligned_account_sizing(
            mkt,
            px,
            sl_px,
            equity,
            base_risk_pct,
            position_pct=eff_campaign_pct,
            position_label=f"{ACTION_STATE_LABELS_CN[act_state]} ({eff_campaign_pct:.0f}%)" if eff_campaign_pct > 0 else f"{ACTION_STATE_LABELS_CN[act_state]} (0%)",
            atr_ratio=atr_ratio,
            regime_mult=regime_mult,
            leveraged=leveraged,
            symbol=symbol,
            asset_class=asset_class,
            entry_price=sizing_entry,
            entry_basis=entry_basis,
        )
    exec_shares = int(sizing.get("exec_shares", sizing.get("shares", 0)) or 0)
    exec_notional = float(sizing.get("notional") or 0.0)
    tranche_exec_pct = round(float(sizing.get("tranche_exec_pct", sizing.get("account_notional_pct", 0.0)) or 0.0), 1)
    exec_risk = float(sizing.get("actual_risk") or 0.0)
    min_lot_risk_pct = float(
        sizing.get("min_lot_risk_pct")
        if sizing.get("min_lot_risk_pct") is not None
        else (
            round((float(sizing.get("one_lot_risk") or 0.0) / float(equity)) * 100.0, 2)
            if float(equity or 0.0) > 0
            else 0.0
        )
    )
    act_state_lbl, conv_label = resolve_sizing_aware_action_labels(
        action_state=act_state,
        conviction_tier=conviction_tier,
        symbol=symbol,
        market=mkt,
        asset_class=asset_class,
        exec_shares=exec_shares,
        campaign_max_pct=eff_campaign_pct,
        zero_share_reason_code=sizing.get("zero_share_reason_code"),
        sizing_binding_constraint=str(sizing.get("sizing_binding_constraint") or ""),
        signal_track=signal_track,
    )
    raw_total_sc = int((pillars or {}).get("raw_total_score") if (pillars and pillars.get("raw_total_score") is not None) else conviction_score)

    # 3. Resistance-Aware Bilateral-Cost Net R:R
    rr_info = compute_resistance_aware_rr(
        mkt,
        current_price=px,
        buy_zone_mid=b_mid,
        stop_loss=sl_px,
        target_1=t1_px,
        target_2=t2_px,
        overhang_90d_pct=overhang_90d_pct,
        shares=exec_shares if exec_shares > 0 else None,
        is_etf=(str(asset_class or "equity").lower() == "etf"),
    )

    # 4. Strict Risk-Field Separation
    # Sole quantitative executable invalidation rule (NEVER mix overhead supply here!)
    anchor_clean = str(stop_loss_anchor_label or "日线结构止损").strip()
    if mkt == "CN":
        invalidation_rule = f"日线收盘有效跌破止损位 {fmt_p(sl_px)} ({anchor_clean}) 则无条件止损离场"
    else:
        invalidation_rule = f"日线收盘有效跌破止损位 {fmt_p(sl_px)} ({anchor_clean}) 则无条件止损离场（STP LMT / GTC）"

    is_etf_dp = bool(classify_asset_track(symbol, mkt, {"asset_class": asset_class})["is_etf"])
    resistance_notes: list[str] = []
    if (not is_etf_dp) and overhang_90d_pct >= 45.0:
        resistance_notes.append(f"上方近90日套牢筹码偏重({overhang_90d_pct:.0f}%)")
    for note in (extra_resistance_notes or []):
        clean_n = sanitize_intraday_tail_copy(str(note or "").strip(), mkt, now_dt=now_dt)
        if clean_n and clean_n not in resistance_notes and "无条件止损" not in clean_n:
            resistance_notes.append(clean_n)

    stop_pct_now = round(max(0.0, (px - sl_px) / px * 100.0), 2) if px > 0 else 0.0
    tw_label = format_intraday_vwap_phrase(mkt, now_dt=now_dt)
    board_info = classify_cn_board_regime(symbol, mkt, asset_class)
    stop_width_entry = float(
        sizing.get("stop_width_pct")
        if sizing.get("stop_width_pct") is not None
        else (round(max(0.0, (sizing_entry - sl_px) / sizing_entry * 100.0), 2) if sizing_entry > 0 else stop_pct_now)
    )
    risk_budget_pct_v = float(sizing.get("risk_budget_pct", sizing.get("effective_risk_pct", base_risk_pct)) or 0.0)
    rp_raw_sh = float(sizing.get("risk_parity_raw_shares", 0.0) or 0.0)
    bind_c = str(sizing.get("sizing_binding_constraint") or "")

    return DecisionPlan(
        symbol=str(symbol).upper(),
        market=mkt,
        current_price=round(px, nd),
        is_intraday=bool(is_intraday),
        signal_track=str(signal_track),
        signal_track_label=str(signal_track_label),
        action_state=act_state,
        action_state_label=act_state_lbl,
        legacy_action=legacy_act,
        conviction_score=int(conviction_score),
        conviction_tier=str(conviction_tier),
        conviction_label=sanitize_intraday_tail_copy(conv_label, mkt, now_dt=now_dt),
        buy_zone_low=b_lo,
        buy_zone_high=b_hi,
        buy_zone_mid=b_mid,
        buy_zone_anchor_label=str(buy_zone_anchor_label),
        breakout_pivot=piv_px,
        chase_redline=redline_px,
        stop_loss_price=sl_px,
        stop_loss_anchor_label=anchor_clean,
        stop_pct_from_now=stop_pct_now,
        target_1=t1_px,
        target_1_label=str(target_1_label),
        target_2=t2_px,
        target_2_label=str(target_2_label),
        net_rr_market=rr_info["net_rr_market"],
        net_rr_market_t1=rr_info["net_rr_market_t1"],
        net_rr_pullback=rr_info["net_rr_pullback"],
        net_rr_pullback_t1=rr_info["net_rr_pullback_t1"],
        effective_rr=rr_info["effective_rr"],
        est_cost_bps=float(rr_info["est_cost_bps"]),
        campaign_max_pct=round(eff_campaign_pct, 1),
        tranche_exec_pct=tranche_exec_pct,
        exec_shares=exec_shares,
        exec_notional=round(exec_notional, 2),
        exec_risk_amount=round(exec_risk, 2),
        invalidation_rule=sanitize_intraday_tail_copy(invalidation_rule, mkt, now_dt=now_dt),
        core_resistance_notes=resistance_notes,
        pillars=dict(pillars or {}),
        time_window_label=tw_label,
        board_regime=str(board_info["board_regime"]),
        sub_board=str(board_info["sub_board"]),
        limit_pct=board_info["limit_pct"],
        stop_width_pct=stop_width_entry,
        risk_budget_pct=round(risk_budget_pct_v, 3),
        risk_parity_raw_shares=round(rp_raw_sh, 2),
        sizing_binding_constraint=bind_c,
        min_lot_risk_pct=round(min_lot_risk_pct, 2),
        raw_total_score=raw_total_sc,
        zone_status=zone_status,
    )
