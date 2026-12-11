"""Zero-dependency HTTP server for Stock Scout Desk (default port 8799).

Supports both zero-friction local desktop use and hardened VPS + Cloudflare Worker
deployment (`SCOUT_ORIGIN_SECRET` origin guard + `SCOUT_PASSCODE` HMAC cookie lock).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import signal
import sys
import threading
import time
import traceback
import urllib.parse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Ensure stdout/stderr are valid file-like streams when launched headless via pythonw.exe
if sys.stdout is None or sys.stderr is None:
    _log_dir = APP_ROOT / "data"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_fh = open(_log_dir / "server.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    if sys.stdout is None:
        sys.stdout = _log_fh
    if sys.stderr is None:
        sys.stderr = _log_fh

from backend.engine import (  # noqa: E402
    analyze_stock,
    get_llm_status,
    get_macro_strip,
    get_watchlist_with_cache,
    mutate_watchlist,
    prewarm_watchlist_async,
    run_ai_deep_reasoning,
    sanitize_json,
    search_symbols,
    translate_stock_news,
)
from backend.extended_session import (  # noqa: E402
    classify_us_session,
    fetch_us_extended_quotes_batch,
)
from backend.session_rotation import fetch_cn_session_rotation, fetch_us_session_rotation  # noqa: E402
from backend.cn_market_intel import fetch_cn_market_weather  # noqa: E402
from backend.cn_realtime_engine import get_cn_universe_cache, refresh_cn_live_pulse  # noqa: E402
from backend.us_realtime_engine import get_us_universe_cache, refresh_us_live_pulse  # noqa: E402
from backend.cn_national_team import fetch_cn_national_team_overview  # noqa: E402
from backend.pick_ledger import bootstrap_ledger_from_snapshots, settle_pick_ledger  # noqa: E402

# ---------------------------------------------------------------------------
# Buy-Zone Geometric SSOT & Post-Close EOD Settlement Harmonizer
# ---------------------------------------------------------------------------
from datetime import datetime  # noqa: E402
from backend.conviction_engine import (  # noqa: E402
    is_cn_event_severe_gated,
    is_cn_tail_spike_gated,
    is_imminent_earnings_gate,
    is_multi_day_chase_gated,
    is_overheat_gated,
    is_sharp_drop_gated,
    is_single_day_chase_gated,
    is_supply_fade_gated,
)
from backend.decision_plan import (  # noqa: E402
    TZ_CN as _SSOT_TZ_CN,
    TZ_ET as _SSOT_TZ_ET,
    is_tail_session_window,
    resolve_sizing_aware_action_labels,
    sanitize_intraday_tail_copy,
)

_SSOT_LIST_KEYS: tuple[str, ...] = (
    "top_picks",
    "tech_top_picks",
    "etf_top_picks",
    "bottom_ignition_picks",
    "pullback_watch",
    "tech_pullback_watch",
    "etf_pullback_watch",
    "watchlist_snapshot",
)
_CN_EOD_SETTLE_LOCK = threading.Lock()


def _rewrite_in_zone_pullback_copy(text: str, buy_low: float, buy_high: float, cur: str, nd: int) -> str:
    if not text or "回踩" not in text:
        return text
    s = str(text)
    z_en = f"{cur}{buy_low:.{nd}f}–{cur}{buy_high:.{nd}f}"
    z_em = f"{cur}{buy_low:.{nd}f}—{cur}{buy_high:.{nd}f}"
    s = s.replace(f"回踩 {z_en} 赔率占优", f"现价落入买区 {z_en} 赔率占优")
    s = s.replace(f"回踩 {z_em} 赔率占优", f"现价落入买区 {z_en} 赔率占优")
    return s.replace("分批低吸", "内分批承接").replace("回踩 ", "买区 ").replace("回踩", "买区")


def harmonize_stock_response(payload: dict[str, Any], *, now_dt: datetime | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict) or not payload.get("ok"):
        return payload
    d, r, sz = payload.get("diagnosis"), payload.get("reasoning"), payload.get("sizing")
    if not isinstance(d, dict) or not isinstance(r, dict):
        return payload
    tp = d.get("trade_plan") if isinstance(d.get("trade_plan"), dict) else {}
    mkt = str(d.get("market") or "CN").upper()
    cur = "$" if mkt == "US" else "¥"
    px = float(tp.get("price") or 0.0)
    nd = 2 if (mkt == "US" or px >= 10.0) else 3
    b_lo, b_hi, sl = float(tp.get("ideal_buy_low") or 0.0), float(tp.get("ideal_buy_high") or 0.0), float(tp.get("stop_loss") or 0.0)
    tier = str(d.get("conviction_tier") or "C").upper()
    cat = str(d.get("category") or "")
    veto = d.get("veto") if isinstance(d.get("veto"), dict) else {}
    net_rr = d.get("net_reward_risk")
    ext_sess = payload.get("extended_session") if isinstance(payload.get("extended_session"), dict) else {}
    ext_q = ext_sess.get("quote") if isinstance(ext_sess.get("quote"), dict) else {}
    ext_g = ext_sess.get("guard") if isinstance(ext_sess.get("guard"), dict) else {}
    eff_ext_g = ext_g if ext_q.get("is_live_extended_now") else {}
    sz_dict = sz if isinstance(sz, dict) else {}

    cn_ev_sev, _ = is_cn_event_severe_gated(d)
    gated = bool(
        veto.get("ice_veto")
        or veto.get("blacklist_veto")
        or (not bool((d.get("dual_track") or {}).get("chase_exemption_active")) and is_overheat_gated(d, eff_ext_g))
        or is_supply_fade_gated(d)
        or is_sharp_drop_gated(d)
        or is_single_day_chase_gated(d, mkt)
        or is_multi_day_chase_gated(d, mkt)
        or cn_ev_sev
        or is_cn_tail_spike_gated(d)
        or is_imminent_earnings_gate(d.get("event_risk"), max_days=2)
        or (eff_ext_g.get("active") and eff_ext_g.get("action_override"))
        or not bool(sz_dict.get("order_plan_valid", True))
    )
    in_buy_zone = bool(
        not gated
        and tier in {"A", "B"}
        and cat in {"dip", "leader", "ignition", "hedge"}
        and b_lo > 0
        and b_hi > 0
        and sl > 0
        and px > sl
        and b_lo * 0.998 <= px <= b_hi * 1.002
        and (net_rr is None or float(net_rr) >= 1.05)
    )
    cur_now = now_dt if now_dt is not None else datetime.now(_SSOT_TZ_CN if mkt == "CN" else _SSOT_TZ_ET)
    exec_sh = int(sz_dict.get("exec_shares", sz_dict.get("shares", d.get("exec_shares", 0))) or 0)
    camp_pct = float(sz_dict.get("campaign_max_pct", d.get("campaign_max_pct", d.get("position_pct", 0.0))) or 0.0)

    if in_buy_zone and str(d.get("action") or "") in {"WAIT_PULLBACK", "NO_BUY", "BUY_NOW"}:
        from backend.engine import ACTION_LABELS, build_cio_reasoning

        act_lbl, conv_lbl = resolve_sizing_aware_action_labels(
            action_state="IN_BUY_ZONE",
            conviction_tier=tier,
            symbol=str(d.get("symbol") or ""),
            market=mkt,
            asset_class=str(d.get("asset_class") or "equity"),
            exec_shares=exec_sh,
            campaign_max_pct=camp_pct,
            zero_share_reason_code=sz_dict.get("zero_share_reason_code"),
            sizing_binding_constraint=str(sz_dict.get("sizing_binding_constraint") or ""),
        )
        conv_lbl = sanitize_intraday_tail_copy(conv_lbl, mkt, now_dt=cur_now)
        was_wait = str(d.get("action") or "") != "BUY_NOW"
        d["action"] = "BUY_NOW"
        d["action_label"] = ACTION_LABELS.get("BUY_NOW", "BUY_NOW")
        d["action_state"] = "IN_BUY_ZONE"
        d["action_state_label"] = act_lbl
        d["conviction_label"] = conv_lbl
        d["conviction_cn"] = conv_lbl
        if isinstance(d.get("decision_plan"), dict):
            d["decision_plan"]["action_state"] = "IN_BUY_ZONE"
            d["decision_plan"]["action_state_label"] = act_lbl
            d["decision_plan"]["legacy_action"] = "BUY_NOW"
            d["decision_plan"]["conviction_label"] = conv_lbl

        pos_lbl = str(d.get("position_label") or sz_dict.get("position_label") or "")
        if camp_pct > 0 and pos_lbl.startswith("回踩"):
            new_pos = pos_lbl.replace("回踩分批", "买区分批", 1).replace("回踩观察", "买区试仓", 1)
            new_tone = "sage" if exec_sh > 0 else "ochre"
            d["position_label"] = new_pos
            d["position_tone"] = new_tone
            sz_dict["position_label"] = new_pos
            sz_dict["position_tone"] = new_tone

        if isinstance(d.get("catalyst_note"), str):
            d["catalyst_note"] = sanitize_intraday_tail_copy(
                _rewrite_in_zone_pullback_copy(d["catalyst_note"], b_lo, b_hi, cur, nd), mkt, now_dt=cur_now
            )
        if isinstance(d.get("entry_zone"), str) and "等回踩" in d["entry_zone"]:
            d["entry_zone"] = f"分批承接 {cur}{b_lo:.{nd}f}–{cur}{b_hi:.{nd}f}"
        if isinstance(d.get("action_plan"), str) and "等回踩" in d["action_plan"]:
            d["action_plan"] = d["action_plan"].replace("忌追高 · 等回踩", "分批承接")

        if was_wait or "好票等回踩" in str(r.get("action_short") or "") or "不在优势区" in str(r.get("key_conflict") or ""):
            rebuilt_r = build_cio_reasoning(
                d,
                payload.get("profile") if isinstance(payload.get("profile"), dict) else {},
                payload.get("news") if isinstance(payload.get("news"), dict) else {"items": []},
                payload.get("extra_metrics") if isinstance(payload.get("extra_metrics"), dict) else {},
                sz_dict,
                ext_quote=ext_q,
                ext_guard=ext_g,
                news_signal=r.get("news_signal") if isinstance(r.get("news_signal"), dict) else None,
                now_dt=cur_now,
            )
            r.update(rebuilt_r)

        r["action_short"] = act_lbl
        r["conviction_cn"] = conv_lbl
        if exec_sh == 0 and camp_pct > 0:
            r["short_call"] = (
                f"现价位于买区 {cur}{b_lo:.{nd}f}~{cur}{b_hi:.{nd}f}，但最小申报一手止损额超当前账户风险预算，"
                f"小账户观望不强开，破 {cur}{sl:.{nd}f} 止损"
            )
    elif d.get("action_state") in {"IN_BUY_ZONE", "BREAKOUT_ACTION"} and d.get("action_state_label"):
        r["action_short"] = str(d["action_state_label"])
        if d.get("conviction_label"):
            d["conviction_cn"] = str(d["conviction_label"])
            r["conviction_cn"] = str(d["conviction_label"])
    return payload


def harmonize_picks_response(payload: dict[str, Any], *, now_dt: datetime | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("snapshot"), dict):
        return payload
    snapshot = payload["snapshot"]
    mkt = str(snapshot.get("market") or payload.get("market") or "CN").upper()
    cur = "$" if mkt == "US" else "¥"
    cur_now = now_dt if now_dt is not None else datetime.now(_SSOT_TZ_CN if mkt == "CN" else _SSOT_TZ_ET)
    outside_tail = not is_tail_session_window(mkt, cur_now)

    for list_key in _SSOT_LIST_KEYS:
        arr = snapshot.get(list_key)
        if not isinstance(arr, list):
            continue
        for it in arr:
            if not isinstance(it, dict):
                continue
            tp = it.get("trade_plan") if isinstance(it.get("trade_plan"), dict) else {}
            px = float(tp.get("price") or 0.0)
            nd = 2 if (mkt == "US" or px >= 10.0) else 3
            b_lo, b_hi, sl = float(tp.get("ideal_buy_low") or 0.0), float(tp.get("ideal_buy_high") or 0.0), float(tp.get("stop_loss") or 0.0)
            tier = str(it.get("conviction_tier") or "C").upper()
            cat = str(it.get("category") or "")
            live_st = str(it.get("live_status") or "")
            veto_obj = it.get("veto") if isinstance(it.get("veto"), dict) else {}
            net_rr = it.get("net_reward_risk")
            sz = it.get("sizing") if isinstance(it.get("sizing"), dict) else {}
            exec_sh = int(it.get("exec_shares") if it.get("exec_shares") is not None else (sz.get("exec_shares", sz.get("shares", 0)) or 0))
            camp_pct = float(it.get("campaign_max_pct") if it.get("campaign_max_pct") is not None else (it.get("target_position_pct", it.get("position_pct", 0.0)) or 0.0))
            cn_ev_sev, _ = is_cn_event_severe_gated(it)
            gated = bool(
                it.get("veto_ice")
                or veto_obj.get("ice_veto")
                or veto_obj.get("blacklist_veto")
                or (not bool((it.get("dual_track") or {}).get("chase_exemption_active")) and bool(veto_obj.get("overheat_brake")))
                or veto_obj.get("supply_fade_warn")
                or it.get("chase_locked_in_place")
                or live_st in {"OUT_OF_BUY_ZONE", "DOWNGRADED", "INVALIDATED"}
                or is_single_day_chase_gated(it, mkt)
                or is_multi_day_chase_gated(it, mkt)
                or is_sharp_drop_gated(it)
                or cn_ev_sev
                or is_cn_tail_spike_gated(it)
            )
            if (
                not gated
                and tier in {"A", "B"}
                and cat in {"dip", "leader", "ignition", "hedge"}
                and b_lo > 0
                and b_hi > 0
                and (sl <= 0 or px > sl)
                and b_lo * 0.998 <= px <= b_hi * 1.002
                and (net_rr is None or float(net_rr) >= 1.05)
                and str(it.get("action") or "") in {"WAIT_PULLBACK", "BUY_NOW"}
            ):
                act_lbl, conv_lbl = resolve_sizing_aware_action_labels(
                    action_state="IN_BUY_ZONE",
                    conviction_tier=tier,
                    symbol=str(it.get("symbol") or ""),
                    market=mkt,
                    asset_class=str(it.get("asset_class") or "equity"),
                    exec_shares=exec_sh,
                    campaign_max_pct=camp_pct,
                    zero_share_reason_code=sz.get("zero_share_reason_code"),
                    sizing_binding_constraint=str(sz.get("sizing_binding_constraint") or ""),
                )
                conv_lbl = sanitize_intraday_tail_copy(conv_lbl, mkt, now_dt=cur_now)
                it["action"] = "BUY_NOW"
                it["regular_action"] = "BUY_NOW"
                it["action_state"] = "IN_BUY_ZONE"
                it["action_state_label"] = act_lbl
                it["action_short"] = act_lbl
                it["conviction_label"] = conv_lbl
                it["conviction_cn"] = conv_lbl
                if isinstance(it.get("decision_plan"), dict):
                    it["decision_plan"]["action_state"] = "IN_BUY_ZONE"
                    it["decision_plan"]["action_state_label"] = act_lbl
                    it["decision_plan"]["legacy_action"] = "BUY_NOW"
                    it["decision_plan"]["conviction_label"] = conv_lbl
                pos_lbl = str(it.get("position_label") or "")
                if camp_pct > 0 and pos_lbl.startswith("回踩分批"):
                    new_pos = pos_lbl.replace("回踩分批", "买区分批", 1)
                    it["position_label"] = new_pos
                    it["position_tone"] = "sage" if exec_sh > 0 else "ochre"
                    if isinstance(sz, dict):
                        sz["position_label"] = new_pos
                        sz["position_tone"] = it["position_tone"]
                if isinstance(it.get("catalyst_note"), str):
                    it["catalyst_note"] = _rewrite_in_zone_pullback_copy(it["catalyst_note"], b_lo, b_hi, cur, nd)
                rg = it.get("reasoning")
                if isinstance(rg, dict) and isinstance(rg.get("short_why"), str):
                    rg["short_why"] = _rewrite_in_zone_pullback_copy(rg["short_why"], b_lo, b_hi, cur, nd)
            elif str(it.get("action_state") or "") in {"IN_BUY_ZONE", "BREAKOUT_ACTION"} and it.get("action_state_label"):
                it["action_short"] = str(it["action_state_label"])

            if outside_tail:
                if isinstance(it.get("catalyst_note"), str):
                    it["catalyst_note"] = sanitize_intraday_tail_copy(it["catalyst_note"], mkt, now_dt=cur_now)
                rg = it.get("reasoning")
                if isinstance(rg, dict):
                    for rk in ("short_why", "why_now", "one_liner", "execution"):
                        if isinstance(rg.get(rk), str):
                            rg[rk] = sanitize_intraday_tail_copy(rg[rk], mkt, now_dt=cur_now)
    return payload


def settle_cn_post_close_snapshot_if_needed() -> bool:
    from backend.engine import is_market_live_intraday
    from backend.picks_engine import _LIVE_INTEGRITY_CACHE, _PICKS_LOCK

    if not _CN_EOD_SETTLE_LOCK.acquire(blocking=False):
        return False
    try:
        if is_market_live_intraday("CN").get("is_intraday"):
            return False
        now_cn = datetime.now(_SSOT_TZ_CN)
        latest_p = APP_ROOT / "data" / "daily_picks" / "latest_CN.json"
        if not latest_p.is_file():
            return False
        snap = json.loads(latest_p.read_text(encoding="utf-8"))
        if not isinstance(snap, dict) or snap.get("cn_post_close_settled"):
            return False
        snap_d = str(snap.get("date") or "")[:10]
        gen_hhmm = str(snap.get("generated_at") or "")[11:16]
        has_intra = any(bool((x.get("trade_plan") or {}).get("is_intraday_anchored")) for x in (snap.get("top_picks") or []) if isinstance(x, dict))
        if not ((snap_d == now_cn.strftime("%Y-%m-%d") and now_cn.hour >= 15 and gen_hhmm < "15:00") or has_intra):
            return False

        syms: list[str] = []
        for lk in ("top_picks", "tech_top_picks", "etf_top_picks", "bottom_ignition_picks", "pullback_watch"):
            for it in (snap.get(lk) or []):
                if isinstance(it, dict) and it.get("symbol"):
                    s_u = str(it["symbol"]).upper()
                    if s_u not in syms:
                        syms.append(s_u)
        eod_map: dict[str, dict[str, Any]] = {}
        for s_u in syms[:24]:
            try:
                res = harmonize_stock_response(analyze_stock(s_u, force_refresh=False, now_dt=now_cn), now_dt=now_cn)
                if res.get("ok") and isinstance(res.get("diagnosis"), dict):
                    eod_map[s_u] = res
            except Exception:
                continue
        if not eod_map:
            return False

        for lk in _SSOT_LIST_KEYS:
            for it in (snap.get(lk) or []):
                if not isinstance(it, dict) or not it.get("symbol"):
                    continue
                hit = eod_map.get(str(it["symbol"]).upper())
                if not hit:
                    continue
                d_eod = hit["diagnosis"]
                tp_eod = d_eod.get("trade_plan") or {}
                if str(d_eod.get("as_of_date") or snap_d)[:10] != snap_d:
                    continue
                if isinstance(it.get("trade_plan"), dict) and tp_eod:
                    for k_tp in ("price", "eod_close", "atr14", "atr14_eod", "is_intraday_anchored", "ideal_buy_low", "ideal_buy_high", "buy_zone_anchor_label", "breakout_trigger", "chase_limit", "chase_redline", "stop_loss", "stop_loss_anchor_label", "stop_pct_from_now", "target_1", "target_2", "net_rr_market", "net_rr_pullback", "effective_rr"):
                        if k_tp in tp_eod:
                            it["trade_plan"][k_tp] = tp_eod[k_tp]
                if d_eod.get("invalidation_rule"):
                    it["invalidation_rule"] = d_eod["invalidation_rule"]
                    if isinstance(it.get("reasoning"), dict):
                        it["reasoning"]["invalidation_rule"] = d_eod["invalidation_rule"]
                        it["reasoning"]["risk_guard"] = d_eod["invalidation_rule"]
                        it["reasoning"]["base_risk_guard"] = d_eod["invalidation_rule"]
                if isinstance(d_eod.get("decision_plan"), dict):
                    it["decision_plan"] = dict(d_eod["decision_plan"])

        harmonize_picks_response({"market": "CN", "snapshot": snap}, now_dt=now_cn)
        snap["cn_post_close_settled"] = True
        tmp_p = latest_p.parent / ".latest_CN.eod_settle.tmp"
        tmp_p.write_text(json.dumps(sanitize_json(snap), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_p, latest_p)
        with _PICKS_LOCK:
            _LIVE_INTEGRITY_CACHE.pop("CN", None)
        return True
    except Exception:
        return False
    finally:
        _CN_EOD_SETTLE_LOCK.release()

from backend.picks_engine import (  # noqa: E402
    DailyPicksScheduler,
    compute_next_run_times,
    get_picks_payload,
    get_picks_run_status,
    load_schedule_config,
    run_daily_picks,
    run_intraday_radar_scan,
    save_schedule_config,
    start_daily_picks_async,
)

# ---------------------------------------------------------------------------
# SSOT Production Pipeline Wiring (3-Wire End-to-End Closure):
#   1. Additive Live Dynamic Universe Expansion (CN Eastmoney+Sina / US Nasdaq)
#   2. Pre-Shortlist MarketRegimeDetector + Full-Universe RS + Dual-Track Rank Fix
#   3. Production Orthogonal Dual-Track Portfolio Router (CN & US) + 10-Seat Sizing
# ---------------------------------------------------------------------------
import re as _re  # noqa: E402
from concurrent.futures import ThreadPoolExecutor as _WPool, as_completed as _was_completed  # noqa: E402

import pandas as _pd  # noqa: E402
import requests as _requests  # noqa: E402

from backend import conviction_engine as _ce_mod  # noqa: E402
from backend import picks_engine as _pe_mod  # noqa: E402
from backend import regime_router as _rr_mod  # noqa: E402
from backend.decision_plan import classify_cn_board_regime as _classify_board  # noqa: E402
from backend.universe_pool import compute_liquidity_visibility_metrics as _compute_vis_metrics  # noqa: E402

_DYN_UNIV_LOCK = threading.RLock()
_DYN_UNIV_MEM: dict[str, tuple[str, float, dict[str, Any]]] = {}
_LAST_REGIME_ROUTER_BY_MKT: dict[str, dict[str, Any]] = {}
_HYDRATE_LOCKS: dict[str, threading.RLock] = {
    "CN": threading.RLock(),
    "US": threading.RLock(),
}
_DEFENSIVE_HEDGE_ETFS: frozenset[str] = frozenset({
    "510880.SH", "512890.SH", "515080.SH", "515180.SH", "518880.SH", "517520.SH",
    "511010.SH", "511260.SH", "511090.SH", "511360.SH",
    "GLD", "IAU", "TLT", "IEF", "SHY", "SGOV", "BIL",
})
_US_TICKER_CLEAN_RE = _re.compile(r"^[A-Z]{1,5}$")
_CN_ST_NAME_RE = _re.compile(r"(?:\*?ST|退市|退$|PT|S\*?ST)", _re.IGNORECASE)
_US_EXCLUDE_NAME_TOKENS: tuple[str, ...] = (
    "warrant",
    "preferred",
    " right",
    "rights",
    " units",
    " unit ",
    "depositary shares representing a ",
    "notes due",
    "debenture",
)
_NASDAQ_SECTOR_TO_CLUSTER: dict[str, str] = {
    "technology": "US_TECH",
    "health care": "US_HEALTH",
    "finance": "US_FIN",
    "energy": "US_ENERGY",
    "consumer discretionary": "US_CONS",
    "consumer staples": "US_STAPLE",
    "industrials": "US_IND",
    "utilities": "US_UTIL",
    "telecommunications": "US_COMM",
    "basic materials": "US_MAT",
    "real estate": "US_REIT",
}
_DISCOVERY_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}


def _parse_num_clean(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).replace("$", "").replace(",", "").replace("%", "").strip()
    if not s or s in {"--", "N/A", "nan", "NaN"}:
        return 0.0
    try:
        f = float(s)
        return f if f == f else 0.0
    except (TypeError, ValueError):
        return 0.0


def _expansion_cache_file(mkt_u: str) -> Path:
    return APP_ROOT / "data" / f"dynamic_universe_expansion_{mkt_u}.json"


def _market_day_stamp(mkt_u: str) -> str:
    tz = _SSOT_TZ_CN if mkt_u == "CN" else _SSOT_TZ_ET
    return datetime.now(tz).strftime("%Y-%m-%d")


def _fetch_cn_sina_top_turnover_rows(
    *,
    max_pages: int = 10,
    min_turnover_yi: float = 5.8,
) -> list[dict[str, Any]]:
    """Overseas-VPS-resilient A-share top-turnover snapshot via Sina Market_Center."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    sess = _requests.Session()
    sess.headers.update(_DISCOVERY_HEADERS)
    try:
        for pg in range(1, max_pages + 1):
            arr: Any = None
            try:
                resp = sess.get(
                    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData",
                    params={
                        "page": pg,
                        "num": 100,
                        "sort": "amount",
                        "asc": 0,
                        "node": "hs_a",
                        "symbol": "",
                        "_s_r_a": "page",
                    },
                    timeout=(3.0, 4.5),
                )
                if resp.status_code == 200:
                    arr = resp.json()
            except Exception:
                break
            if not isinstance(arr, list) or not arr:
                break
            last_amt_yi = 0.0
            for row in arr:
                if not isinstance(row, dict):
                    continue
                raw_sym = str(row.get("symbol") or "").strip().lower()
                code = str(row.get("code") or "").strip()
                name = str(row.get("name") or "").strip()
                if not code or not name or _CN_ST_NAME_RE.search(name):
                    continue
                sym = ""
                if raw_sym.startswith("sh"):
                    sym = f"{code}.SH"
                elif raw_sym.startswith("sz"):
                    sym = f"{code}.SZ"
                if not sym or sym in seen:
                    continue
                px = _parse_num_clean(row.get("trade"))
                amt_yi = _parse_num_clean(row.get("amount")) / 1e8
                cap_yi = _parse_num_clean(row.get("mktcap")) / 1e4
                fcap_yi = _parse_num_clean(row.get("nmc")) / 1e4
                last_amt_yi = amt_yi
                if px <= 0 or amt_yi <= 0:
                    continue
                seen.add(sym)
                out.append(
                    {
                        "symbol": sym,
                        "name": name,
                        "price": round(px, 3),
                        "turnover_yi": round(amt_yi, 3),
                        "total_cap_yi": round(cap_yi, 2) if cap_yi > 0 else None,
                        "float_cap_yi": round(fcap_yi, 2) if fcap_yi > 0 else None,
                        "pe_dyn": _parse_num_clean(row.get("per")) or None,
                        "pb": _parse_num_clean(row.get("pb")) or None,
                        "turnover_rate_pct": _parse_num_clean(row.get("turnoverratio")) or None,
                        "source": "SINA_HS_A_SNAPSHOT",
                    }
                )
            if last_amt_yi < min_turnover_yi:
                break
    finally:
        sess.close()
    return out


def _fetch_us_nasdaq_liquid_rows(
    *,
    min_price: float = 15.0,
    min_cap_b: float = 5.0,
    min_dollar_vol_m: float = 150.0,
) -> list[dict[str, Any]]:
    """Single-request US full-market liquid equity discovery via Nasdaq Screener JSON."""
    out: list[dict[str, Any]] = []
    try:
        resp = _requests.get(
            "https://api.nasdaq.com/api/screener/stocks",
            params={"tableonly": "true", "limit": "6500", "download": "true"},
            headers=_DISCOVERY_HEADERS,
            timeout=(3.5, 7.5),
        )
        if resp.status_code != 200:
            return []
        payload = resp.json()
        rows = ((payload.get("data") or {}).get("rows")) if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return []
        for r in rows:
            if not isinstance(r, dict):
                continue
            sym = str(r.get("symbol") or "").strip().upper()
            if not sym or not _US_TICKER_CLEAN_RE.match(sym):
                continue
            name = str(r.get("name") or sym).strip()
            low_nm = name.lower()
            if any(tok in low_nm for tok in _US_EXCLUDE_NAME_TOKENS):
                continue
            px = _parse_num_clean(r.get("lastsale"))
            cap_b = _parse_num_clean(r.get("marketCap")) / 1e9
            vol = _parse_num_clean(r.get("volume"))
            dvol_m = (px * vol) / 1e6
            if px >= min_price and cap_b >= min_cap_b and dvol_m >= min_dollar_vol_m:
                sec = str(r.get("sector") or "").strip().lower()
                raw_cl = _NASDAQ_SECTOR_TO_CLUSTER.get(sec, "US_OTHER")
                out.append(
                    {
                        "symbol": sym,
                        "name": name,
                        "price": round(px, 2),
                        "market_cap_b": round(cap_b, 2),
                        "avg_dollar_vol_20d_m": round(dvol_m, 1),
                        "cluster": raw_cl,
                        "source": "NASDAQ_SCREENER_SNAPSHOT",
                    }
                )
        out.sort(key=lambda x: float(x.get("avg_dollar_vol_20d_m") or 0.0), reverse=True)
    except Exception:
        return []
    return out


def discover_additive_dynamic_universe(
    market: str,
    base_meta: dict[str, dict[str, Any]],
    *,
    allow_network: bool = True,
    force: bool = False,
    max_additions: int | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Discover high-liquidity CN/US leaders missing from static manifests (100% additive union)."""
    mkt_u = str(market or "CN").strip().upper()
    day_key = _market_day_stamp(mkt_u)
    base_keys = {str(k).upper() for k in base_meta.keys()}
    cap_add = int(max_additions if max_additions is not None else (220 if mkt_u == "CN" else 200))
    cache_p = _expansion_cache_file(mkt_u)
    cached_payload: dict[str, Any] | None = None

    if not force:
        with _DYN_UNIV_LOCK:
            mem_hit = _DYN_UNIV_MEM.get(mkt_u)
            if mem_hit and mem_hit[0] == day_key and (time.monotonic() - mem_hit[1]) < 14400.0:
                cached_payload = mem_hit[2]
        if cached_payload is None and cache_p.is_file():
            try:
                disk_obj = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(disk_obj, dict) and disk_obj.get("trade_date") == day_key and isinstance(disk_obj.get("items"), list):
                    cached_payload = disk_obj
                    with _DYN_UNIV_LOCK:
                        _DYN_UNIV_MEM[mkt_u] = (day_key, time.monotonic(), disk_obj)
            except Exception:
                cached_payload = None

    raw_items: list[dict[str, Any]] = []
    short_syms: set[str] = set()
    if cached_payload is not None:
        raw_items = [x for x in (cached_payload.get("items") or []) if isinstance(x, dict)]
        short_syms = {str(s).upper() for s in (cached_payload.get("short_history_syms") or []) if s}
    elif allow_network:
        if mkt_u == "CN":
            em_rows: list[dict[str, Any]] = []
            try:
                from backend.eastmoney_cn import fetch_cn_em_liquidity_snapshot

                em_rows = fetch_cn_em_liquidity_snapshot(
                    top_n=800,
                    min_cap_yi=120.0,
                    min_turnover_yi=6.0,
                    force=force,
                    allow_network=True,
                )
            except Exception:
                em_rows = []
            merged_cn: dict[str, dict[str, Any]] = {str(r["symbol"]).upper(): r for r in em_rows if r.get("symbol")}
            if len(merged_cn) < 60:
                for sr in _fetch_cn_sina_top_turnover_rows(max_pages=10, min_turnover_yi=5.8):
                    su = str(sr.get("symbol") or "").upper()
                    if su and su not in merged_cn:
                        merged_cn[su] = sr
            cn_cands: list[dict[str, Any]] = []
            for su, row in merged_cn.items():
                nm = str(row.get("name") or su).strip()
                if _CN_ST_NAME_RE.search(nm):
                    continue
                b_info = _classify_board(su, "CN", "equity")
                if b_info["sub_board"] == "BSE_30":
                    continue
                min_cap = 150.0 if b_info["sub_board"] == "STAR_20" else 120.0
                min_amt = 8.0 if b_info["sub_board"] == "STAR_20" else 6.0
                cap_v = float(row.get("total_cap_yi") or 0.0)
                amt_v = float(row.get("turnover_yi") or 0.0)
                if cap_v >= min_cap and amt_v >= min_amt:
                    cn_cands.append({**row, "symbol": su, "name": nm})
            cn_cands.sort(key=lambda x: float(x.get("turnover_yi") or 0.0), reverse=True)
            raw_items = cn_cands
        else:
            raw_items = _fetch_us_nasdaq_liquid_rows(
                min_price=15.0,
                min_cap_b=5.0,
                min_dollar_vol_m=150.0,
            )

        if not raw_items and cache_p.is_file():
            try:
                fb_obj = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(fb_obj, dict) and isinstance(fb_obj.get("items"), list):
                    raw_items = [x for x in fb_obj["items"] if isinstance(x, dict)]
                    short_syms = {str(s).upper() for s in (fb_obj.get("short_history_syms") or []) if s}
            except Exception:
                raw_items = []
        elif raw_items:
            save_obj = {
                "market": mkt_u,
                "trade_date": day_key,
                "updated_at": datetime.now(_SSOT_TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
                "items": raw_items,
                "short_history_syms": sorted(short_syms),
            }
            with _DYN_UNIV_LOCK:
                _DYN_UNIV_MEM[mkt_u] = (day_key, time.monotonic(), save_obj)
            if os.environ.get("SCOUT_NO_CACHE_WRITE") != "1":
                try:
                    cache_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_c = cache_p.with_suffix(".tmp")
                    tmp_c.write_text(json.dumps(save_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmp_c, cache_p)
                except Exception:
                    pass

    added: dict[str, dict[str, Any]] = {}
    for row in raw_items:
        su = str(row.get("symbol") or "").strip().upper()
        if not su or su in base_keys or su in short_syms or su in added:
            continue
        nm = str(row.get("name") or su).strip()
        if mkt_u == "CN":
            cl_norm = _pe_mod.normalize_symbol_cluster("CN", su, "CN_OTHER", name=nm)
            added[su] = {
                "symbol": su,
                "name": nm,
                "market": "CN",
                "asset_class": "equity",
                "cluster": cl_norm,
                "is_delisted": False,
                "discovered_dynamic": True,
                "pool_tier": "DYNAMIC",
                "avg_amount_20d_yi": row.get("turnover_yi"),
                "market_cap_yi": row.get("total_cap_yi"),
                "cn_spot_valuation": {
                    "pe_dyn": row.get("pe_dyn"),
                    "pb": row.get("pb"),
                    "total_cap_yi": row.get("total_cap_yi"),
                    "float_cap_yi": row.get("float_cap_yi"),
                    "turnover_pct": row.get("turnover_rate_pct"),
                },
            }
        else:
            raw_cl = str(row.get("cluster") or "US_OTHER")
            cl_norm = _pe_mod.normalize_symbol_cluster("US", su, raw_cl, name=nm)
            added[su] = {
                "symbol": su,
                "name": nm,
                "market": "US",
                "asset_class": "equity",
                "cluster": cl_norm,
                "leveraged": False,
                "is_otc": False,
                "is_delisted": False,
                "discovered_dynamic": True,
                "pool_tier": "DYNAMIC",
                "price": row.get("price"),
                "market_cap_b": row.get("market_cap_b"),
                "avg_dollar_vol_20d_m": row.get("avg_dollar_vol_20d_m"),
            }
        if len(added) >= cap_add:
            break
    return added, short_syms


def _record_short_history_symbols(mkt_u: str, new_short_syms: set[str]) -> None:
    if not new_short_syms:
        return
    day_key = _market_day_stamp(mkt_u)
    cache_p = _expansion_cache_file(mkt_u)
    with _DYN_UNIV_LOCK:
        mem_hit = _DYN_UNIV_MEM.get(mkt_u)
        if mem_hit and mem_hit[0] == day_key:
            payload = dict(mem_hit[2])
            merged_s = sorted(set(payload.get("short_history_syms") or []) | {s.upper() for s in new_short_syms})
            payload["short_history_syms"] = merged_s
            _DYN_UNIV_MEM[mkt_u] = (day_key, time.monotonic(), payload)
            if os.environ.get("SCOUT_NO_CACHE_WRITE") != "1":
                try:
                    cache_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_c = cache_p.with_suffix(".tmp")
                    tmp_c.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmp_c, cache_p)
                except Exception:
                    pass


def expand_warm_universe_cache(
    market: str,
    *,
    allow_network: bool = True,
    hydrate_missing_frames: bool = True,
    on_progress: Any = None,
) -> int:
    """Merge live additive dynamic leaders into warm UniverseCache safely under 780MB RAM."""
    mkt_u = str(market or "CN").strip().upper()
    cache = get_us_universe_cache() if mkt_u == "US" else get_cn_universe_cache()
    cache.ensure_warm(force=False)
    with cache._lock:
        base_len = len(cache.meta_map)
    # Only expand full production universes (>=400 static base symbols); leave synthetic unit-test micro-caches untouched
    if base_len < 400:
        return base_len

    h_lock = _HYDRATE_LOCKS.get(mkt_u) or _DYN_UNIV_LOCK
    with h_lock:
        with cache._lock:
            snap_meta = dict(cache.meta_map)
        added_meta, short_known = discover_additive_dynamic_universe(
            mkt_u, snap_meta, allow_network=allow_network, force=False
        )
        if short_known:
            with cache._lock:
                for sk in short_known:
                    if cache.meta_map.get(sk, {}).get("discovered_dynamic"):
                        cache.meta_map.pop(sk, None)
                        cache.frames.pop(sk, None)
                        if hasattr(cache, "base_stats"):
                            cache.base_stats.pop(sk, None)
        if not added_meta:
            with cache._lock:
                return len(cache.meta_map)

        missing_net_syms: list[str] = []
        disk_loaded: dict[str, Any] = {}
        for dsym in list(added_meta.keys()):
            with cache._lock:
                existing_df = cache.frames.get(dsym)
            if existing_df is not None and len(existing_df) >= 60:
                continue
            hot_df = _pe_mod._read_live_cache(mkt_u, dsym)
            if hot_df is not None and not hot_df.empty:
                if len(hot_df) >= 60:
                    disk_loaded[dsym] = hot_df.tail(320).reset_index(drop=True)
                else:
                    added_meta.pop(dsym, None)
                continue
            missing_net_syms.append(dsym)

        with cache._lock:
            for dsym, df_d in disk_loaded.items():
                cache.frames[dsym] = df_d
                st_d = cache._compute_symbol_base_stats(df_d)
                if st_d is not None and hasattr(cache, "base_stats"):
                    cache.base_stats[dsym] = st_d
            for dsym, dinfo in added_meta.items():
                if dsym not in missing_net_syms or not hydrate_missing_frames:
                    if dsym in cache.frames and len(cache.frames[dsym]) >= 60:
                        cache.meta_map[dsym] = dinfo

        if hydrate_missing_frames and allow_network and missing_net_syms:
            est_tot = base_len + len(disk_loaded) + len(missing_net_syms)
            if callable(on_progress):
                on_progress("loading_cache", base_len + len(disk_loaded), est_tot)
            fetched_ok: dict[str, Any] = {}
            newly_short: set[str] = set()
            disk_to_save: list[tuple[str, Any]] = []

            if mkt_u == "US":
                us_chunks: list[list[str]] = [
                    missing_net_syms[i : i + 25] for i in range(0, len(missing_net_syms), 25)
                ]

                def _dl_us_chunk(chk: list[str]) -> tuple[list[str], dict[str, Any]]:
                    return chk, _pe_mod.fetch_us_live_batch(chk, period="1y")

                done_cnt = 0
                with _WPool(max_workers=min(2, max(1, len(us_chunks))), thread_name_prefix="us_dyn_hyd") as pool:
                    for fut in _was_completed([pool.submit(_dl_us_chunk, c) for c in us_chunks]):
                        chk_s, got_map = fut.result()
                        for s_u in chk_s:
                            df_g = (got_map or {}).get(s_u)
                            if df_g is not None and len(df_g) >= 60:
                                trimmed = df_g.tail(320).reset_index(drop=True)
                                fetched_ok[s_u] = trimmed
                                disk_to_save.append((s_u, trimmed))
                            elif df_g is not None and 0 < len(df_g) < 60:
                                newly_short.add(s_u)
                        done_cnt += len(chk_s)
                        if callable(on_progress):
                            on_progress("loading_cache", min(est_tot, base_len + len(disk_loaded) + done_cnt), est_tot)
            else:
                def _dl_cn_one(sym_c: str) -> tuple[str, Any]:
                    return sym_c, _pe_mod.fetch_cn_live_one(sym_c, days=300)

                done_cnt_cn = 0
                with _WPool(max_workers=8, thread_name_prefix="cn_dyn_hyd") as pool:
                    for fut in _was_completed([pool.submit(_dl_cn_one, s) for s in missing_net_syms]):
                        s_c, df_c = fut.result()
                        if df_c is not None and len(df_c) >= 60:
                            trimmed_c = df_c.tail(320).reset_index(drop=True)
                            fetched_ok[s_c] = trimmed_c
                            disk_to_save.append((s_c, trimmed_c))
                        elif df_c is not None and 0 < len(df_c) < 60:
                            newly_short.add(s_c)
                        done_cnt_cn += 1
                        if callable(on_progress) and (done_cnt_cn % 16 == 0 or done_cnt_cn == len(missing_net_syms)):
                            on_progress("loading_cache", min(est_tot, base_len + len(disk_loaded) + done_cnt_cn), est_tot)

            if newly_short:
                _record_short_history_symbols(mkt_u, newly_short)
            if disk_to_save:
                _pe_mod._persist_live_cache_async(mkt_u, disk_to_save)

            with cache._lock:
                for dsym, df_f in fetched_ok.items():
                    if dsym in added_meta:
                        cache.frames[dsym] = df_f
                        cache.meta_map[dsym] = added_meta[dsym]
                        st_f = cache._compute_symbol_base_stats(df_f)
                        if st_f is not None and hasattr(cache, "base_stats"):
                            cache.base_stats[dsym] = st_f

        with cache._lock:
            return len(cache.meta_map)


def _resolve_production_regime_router(
    mkt_u: str,
    regime_info: dict[str, Any],
    macro_budget_pct: int,
) -> dict[str, Any]:
    det = regime_info.get("details") if isinstance(regime_info.get("details"), dict) else {}
    freeze = bool(mkt_u == "CN" and det.get("cn_sentiment_freeze"))
    existing = regime_info.get("regime_router")
    if isinstance(existing, dict) and existing.get("regime_state") in {"RISK_ON", "NEUTRAL", "RISK_OFF"}:
        if freeze and existing.get("regime_state") != "RISK_OFF":
            return {
                **existing,
                "regime_state": "RISK_OFF",
                "track_a_ratio": 0.0,
                "track_b_ratio": 1.0,
                "allow_chase_exemption": False,
            }
        return existing

    reg_raw = str(regime_info.get("regime") or "").upper()
    if freeze or reg_raw == "DEFENSIVE" or macro_budget_pct <= 45:
        state = "RISK_OFF"
    elif reg_raw in {"RISK_ON", "OFFENSE"} and macro_budget_pct >= 72:
        state = "RISK_ON"
    else:
        state = "NEUTRAL"
    q = _rr_mod.REGIME_QUOTAS[state]
    return {
        "market": mkt_u,
        "regime_state": state,
        "track_a_ratio": q["track_a_ratio"],
        "track_b_ratio": q["track_b_ratio"],
        "allow_chase_exemption": q["allow_chase_exemption"],
    }


def _select_production_avoids(
    mkt_u: str,
    enriched_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if mkt_u == "CN":
        avoids = [
            x for x in enriched_pool
            if (x.get("category") == "avoid" or x.get("conviction_tier") == "D" or is_cn_event_severe_gated(x)[0])
            and not x.get("leveraged", False)
            and x.get("asset_class") == "equity"
        ]
        avoids.sort(
            key=lambda x: (
                not x.get("is_watchlist", False),
                not is_cn_event_severe_gated(x)[0],
                not x.get("veto_ice", False),
                -abs(float((x.get("indicators") or {}).get("ret_5d_pct") or 0.0)),
            )
        )
    else:
        avoids = [
            x for x in enriched_pool
            if (x.get("category") == "avoid" or x.get("conviction_tier") == "D")
            and not x.get("leveraged", False)
            and x.get("asset_class") == "equity"
        ]
        avoids.sort(
            key=lambda x: (
                not x.get("is_watchlist", False),
                -abs(float((x.get("extended_quote") or {}).get("chg_pct") or 0.0)),
                not x.get("veto_ice", False),
                -abs(float((x.get("indicators") or {}).get("ret_5d_pct") or 0.0)),
            )
        )
    return avoids[:2]


def _route_production_dual_track_portfolio(
    enriched_pool: list[dict[str, Any]],
    *,
    market: str,
    regime_info: dict[str, Any],
    max_picks: int,
    macro_budget_pct: int,
    latest_market_date: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Production Orthogonal Dual-Track Portfolio Router for both CN & US."""
    mkt_u = str(market or "CN").strip().upper()
    det = regime_info.get("details") if isinstance(regime_info.get("details"), dict) else {}
    track_mode = str(det.get("cn_track_mode") or "BALANCED_SELECTIVE")
    sentiment_freeze = bool(mkt_u == "CN" and det.get("cn_sentiment_freeze"))
    amt_ratio = det.get("cn_amt_ratio")
    liq_shrink = bool(mkt_u == "CN" and amt_ratio is not None and float(amt_ratio) < 0.90)
    req_date = str(latest_market_date or "")[:10]

    def _is_fresh(x: dict[str, Any]) -> bool:
        if not req_date or len(req_date) != 10:
            return True
        ad = str(x.get("as_of_date") or "")[:10]
        return bool(ad and ad >= req_date)

    reg_res = _resolve_production_regime_router(mkt_u, regime_info, macro_budget_pct)
    reg_state = str(reg_res.get("regime_state") or "NEUTRAL").upper()

    clean_pool: list[dict[str, Any]] = []
    for cand in enriched_pool:
        if not _is_fresh(cand):
            continue
        if cand.get("category") == "avoid" or cand.get("conviction_tier") == "D":
            continue
        if cand.get("leveraged", False) or (cand.get("veto") or {}).get("blacklist_veto") or cand.get("veto_ice"):
            continue
        sym_cu = str(cand.get("symbol") or "").upper()
        # Keep non-hedge broad/sector ETFs on their dedicated ETF board (`etf_top_picks`), reserving main `top_picks` for equities + defensive hedges
        if str(cand.get("asset_class") or "equity").lower() == "etf":
            is_def_etf = bool(
                cand.get("category") == "hedge"
                or cand.get("signal_track") == "DEFENSIVE_HEDGE"
                or sym_cu in _DEFENSIVE_HEDGE_ETFS
            )
            if not is_def_etf:
                continue
        if is_sharp_drop_gated(cand) or is_supply_fade_gated(cand):
            continue
        if mkt_u == "CN" and (is_cn_event_severe_gated(cand)[0] or is_cn_tail_spike_gated(cand)):
            continue
        if is_imminent_earnings_gate(cand.get("event_risk"), max_days=2):
            continue
        dt_c = cand.get("dual_track") if isinstance(cand.get("dual_track"), dict) else {}
        chase_exempt = bool(reg_state == "RISK_ON" and dt_c.get("chase_exemption_active") and not dt_c.get("exceeds_chase_redline"))
        if not chase_exempt and (is_single_day_chase_gated(cand, mkt_u) or is_multi_day_chase_gated(cand, mkt_u)):
            continue
        if sentiment_freeze:
            is_def = bool(cand.get("category") == "hedge" or sym_cu in _DEFENSIVE_HEDGE_ETFS)
            if not is_def:
                continue
        clean_pool.append(cand)

    routed_picks, router_meta = _rr_mod.route_dual_track_portfolio(
        clean_pool,
        market=mkt_u,
        regime_result=reg_res,
        max_picks=max_picks,
    )

    synced_picks: list[dict[str, Any]] = []
    for it in routed_picks:
        cp = dict(it)
        if isinstance(cp.get("decision_plan"), dict):
            dp_cp = dict(cp["decision_plan"])
            dp_cp["signal_track"] = cp.get("signal_track")
            dp_cp["signal_track_label"] = cp.get("signal_track_label")
            cp["decision_plan"] = dp_cp
        synced_picks.append(cp)

    off_cnt = sum(1 for x in synced_picks if x.get("cn_track") == "OFFENSE")
    def_cnt = sum(1 for x in synced_picks if x.get("cn_track") == "DEFENSE")
    eff_track_mode = (
        "DEFENSIVE_SHELTER"
        if (sentiment_freeze or reg_state == "RISK_OFF")
        else ("OFFENSE_MAINLINE" if reg_state == "RISK_ON" else track_mode)
    )
    dual_meta = {
        **router_meta,
        "track_mode": eff_track_mode,
        "sentiment_freeze": sentiment_freeze,
        "liquidity_shrink": liq_shrink,
        "offense_count": off_cnt,
        "defense_count": def_cnt,
        "sparse_empty_offense": off_cnt == 0,
    }
    avoids = _select_production_avoids(mkt_u, enriched_pool)
    return synced_picks[:max_picks], avoids, dual_meta


_WIRING_INSTALLED = False


def install_ssot_pipeline_wiring() -> None:
    """Idempotently wire dynamic universe expansion, pre-shortlist dual-track ranking & orthogonal router."""
    global _WIRING_INSTALLED
    if _WIRING_INSTALLED:
        return
    _WIRING_INSTALLED = True

    orig_load_univ_fast = _pe_mod._load_universe_fast_for_rebalance
    orig_run_cn_radar_v2 = _pe_mod._run_cn_fast_radar_v2
    orig_scan_single_mkt = _pe_mod.scan_single_market
    orig_enrich_pick = _pe_mod._enrich_pick_item
    orig_rs_ranks = _rr_mod.compute_cross_section_rs_ranks
    orig_alloc_positions = _pe_mod.allocate_portfolio_positions

    def _wired_compute_cross_section_rs_ranks(candidates: list[dict[str, Any]]) -> dict[str, float]:
        base_ranks = orig_rs_ranks(candidates)
        for raw in candidates:
            sym = str(raw.get("symbol") or "").upper()
            full_rk = raw.get("full_universe_rs_pct_rank")
            if sym and full_rk is not None:
                try:
                    base_ranks[sym] = float(full_rk)
                except (TypeError, ValueError):
                    pass
        return base_ranks

    def _wired_load_universe_fast_for_rebalance(
        mkt: str,
        *,
        live: bool,
        on_progress: Any,
    ) -> tuple[dict[str, _pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]] | None:
        if not live:
            return None
        mkt_u = str(mkt or "CN").upper()
        expanded_tot = expand_warm_universe_cache(
            mkt_u,
            allow_network=True,
            hydrate_missing_frames=True,
            on_progress=on_progress,
        )

        def _wrapped_progress(stage: str, done: int, total: int) -> None:
            if callable(on_progress):
                eff_tot = max(int(total or 0), int(expanded_tot or 0))
                on_progress(stage, done, eff_tot)

        res = orig_load_univ_fast(mkt, live=live, on_progress=_wrapped_progress)
        if res is not None and isinstance(res[2], dict):
            res[2]["dynamic_universe_expanded"] = True
        return res

    def _wired_run_cn_fast_radar_v2(**kwargs: Any) -> dict[str, Any] | None:
        orig_prog = kwargs.get("on_progress")
        if kwargs.get("live"):
            expand_warm_universe_cache("CN", allow_network=True, hydrate_missing_frames=False)
        cache_cn = get_cn_universe_cache()
        with cache_cn._lock:
            dyn_tot = max(1025, len(cache_cn.meta_map))
        if callable(orig_prog):
            def _radar_prog(st: str, dn: int, tt: int) -> None:
                orig_prog(st, dn, dyn_tot if tt == 1025 else tt)
            kwargs["on_progress"] = _radar_prog
        return orig_run_cn_radar_v2(**kwargs)

    def _wired_scan_single_market(market: str, **scan_kwargs: Any) -> dict[str, Any]:
        raw = orig_scan_single_mkt(market, **scan_kwargs)
        if not isinstance(raw, dict):
            return raw
        ctx = raw.get("_context")
        if not isinstance(ctx, dict):
            return raw
        all_evaluated = ctx.get("evaluated")
        frames = ctx.get("frames")
        if not isinstance(all_evaluated, list) or not all_evaluated:
            return raw

        mkt_u = str(market or "CN").strip().upper()
        frames_d = frames if isinstance(frames, dict) else {}
        reg_d = raw.get("regime") if isinstance(raw.get("regime"), dict) else {}
        reg_det = reg_d.get("details") if isinstance(reg_d.get("details"), dict) else {}
        sent_d = reg_det.get("cn_sentiment") if isinstance(reg_det.get("cn_sentiment"), dict) else {}

        try:
            pool_breadth = _rr_mod.compute_pool_ema20_breadth_and_highs(
                frames_d, exclude_syms={"510300.SH", "SPY"}
            )
            router_res = _rr_mod.MarketRegimeDetector.detect(
                mkt_u,
                index_frames=frames_d,
                pct_above_ema20=pool_breadth.get("pct_above_ema20"),
                zt_count=sent_d.get("zt_count") if sent_d.get("available") else None,
                dt_count=sent_d.get("dt_count") if sent_d.get("available") else None,
                new_high_ratio=pool_breadth.get("new_high_ratio"),
                cn_amt_ratio=reg_det.get("cn_amt_ratio"),
                vix=reg_det.get("vix"),
            )
            if mkt_u == "CN" and reg_det.get("cn_sentiment_freeze"):
                router_res = {
                    **router_res,
                    "regime_state": "RISK_OFF",
                    "track_a_ratio": 0.0,
                    "track_b_ratio": 1.0,
                    "allow_chase_exemption": False,
                }
            if isinstance(raw.get("regime"), dict):
                raw["regime"]["regime_router"] = router_res
                raw["regime"]["regime_state"] = router_res["regime_state"]
            _LAST_REGIME_ROUTER_BY_MKT[mkt_u] = dict(router_res)

            vis_map_all = _compute_vis_metrics(mkt_u, all_evaluated, frames=frames_d)
            rs_ranks_all = orig_rs_ranks(all_evaluated)
            pool_sz = len(all_evaluated)
            reg_state_now = str(router_res.get("regime_state") or "NEUTRAL").upper()

            track_a_cands: list[dict[str, Any]] = []
            track_b_cands: list[dict[str, Any]] = []
            for ev in all_evaluated:
                su = str(ev.get("symbol") or "").upper()
                ev["cluster"] = _pe_mod.normalize_symbol_cluster(
                    mkt_u, su, str(ev.get("cluster") or ""), name=str(ev.get("name") or "")
                )
                vm = vis_map_all.get(su)
                if vm:
                    ev["visibility"] = vm
                    ev["visibility_tier"] = vm.get("visibility_tier")
                    ev["visibility_boost"] = vm.get("visibility_boost")
                    ev["liquidity_pct_rank"] = vm.get("liquidity_pct_rank")
                    ev["track_a_liquidity_ok"] = vm.get("track_a_liquidity_ok")
                    ev["avg_amount_20d_yi"] = vm.get("avg_amount_20d_yi")
                    ev["avg_dollar_vol_20d_m"] = vm.get("avg_dollar_vol_20d_m")
                rk_val = rs_ranks_all.get(su)
                if rk_val is not None:
                    ev["rs_pct_rank"] = rk_val
                    if pool_sz >= 40:
                        ev["full_universe_rs_pct_rank"] = rk_val

                dt_pre = _rr_mod.evaluate_dual_track_profile(
                    ev,
                    market=mkt_u,
                    regime_state=reg_state_now,  # type: ignore[arg-type]
                    rs_pct_rank=rk_val,
                    pool_size=pool_sz,
                )
                ev["dual_track"] = dt_pre
                ev["signal_track"] = dt_pre["assigned_track"]
                ev["signal_track_label"] = dt_pre["assigned_track_label"]
                ev["rank_score"] = _pe_mod.compute_pick_rank_score(ev)

                veto_e = ev.get("veto") if isinstance(ev.get("veto"), dict) else {}
                is_eq = str(ev.get("asset_class") or "equity").lower() == "equity"
                if is_eq and not ev.get("leveraged", False) and not veto_e.get("blacklist_veto") and not veto_e.get("ice_veto"):
                    if dt_pre.get("track_a_eligible") and not dt_pre.get("exceeds_chase_redline") and not dt_pre.get("turnaround_watch_only"):
                        track_a_cands.append(ev)
                    elif dt_pre.get("track_b_eligible") and not dt_pre.get("turnaround_watch_only"):
                        track_b_cands.append(ev)

            track_a_cands.sort(
                key=lambda x: (
                    float((x.get("dual_track") or {}).get("track_a_score") or 0.0),
                    float(x.get("rank_score") or 0.0),
                ),
                reverse=True,
            )
            track_b_cands.sort(
                key=lambda x: (
                    float((x.get("dual_track") or {}).get("track_b_score") or 0.0),
                    float(x.get("rank_score") or 0.0),
                ),
                reverse=True,
            )
            existing_tp = list(raw.get("top_picks") or [])
            seen_tp: set[str] = set()
            merged_tp: list[dict[str, Any]] = []
            cl_a_cnt: dict[str, int] = {}
            for cand_a in track_a_cands:
                s_a = str(cand_a.get("symbol") or "").upper()
                cl_a = str(cand_a.get("cluster") or "")
                if not s_a or s_a in seen_tp or (cl_a and cl_a_cnt.get(cl_a, 0) >= 4):
                    continue
                merged_tp.append(cand_a)
                seen_tp.add(s_a)
                if cl_a:
                    cl_a_cnt[cl_a] = cl_a_cnt.get(cl_a, 0) + 1
                if len(merged_tp) >= 16:
                    break
            for old_p in existing_tp:
                s_o = str(old_p.get("symbol") or "").upper()
                if s_o and s_o not in seen_tp:
                    merged_tp.append(old_p)
                    seen_tp.add(s_o)
            raw["top_picks"] = merged_tp

            existing_pb = list(raw.get("pullback_watch") or [])
            seen_pb: set[str] = set()
            merged_pb: list[dict[str, Any]] = []
            for cand_b in track_b_cands[:14] + existing_pb:
                s_b = str(cand_b.get("symbol") or "").upper()
                if s_b and s_b not in seen_pb:
                    merged_pb.append(cand_b)
                    seen_pb.add(s_b)
            raw["pullback_watch"] = merged_pb
        except Exception:
            pass
        return raw

    def _wired_enrich_pick_item(item: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_enrich_pick(item, *args, **kwargs)
        if isinstance(out, dict) and isinstance(item, dict):
            if item.get("rs_pct_rank") is not None:
                out["rs_pct_rank"] = item["rs_pct_rank"]
            if item.get("full_universe_rs_pct_rank") is not None:
                out["full_universe_rs_pct_rank"] = item["full_universe_rs_pct_rank"]
            if item.get("track_a_liquidity_ok") is not None:
                out["track_a_liquidity_ok"] = item["track_a_liquidity_ok"]
        return out

    def _wired_select_cn_dual_track(
        enriched_pool: list[dict[str, Any]],
        *,
        regime_info: dict[str, Any],
        max_picks: int,
        macro_budget_pct: int,
        latest_market_date: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        return _route_production_dual_track_portfolio(
            enriched_pool,
            market="CN",
            regime_info=regime_info,
            max_picks=max_picks,
            macro_budget_pct=macro_budget_pct,
            latest_market_date=latest_market_date,
        )

    def _wired_select_us_dual_track(
        enriched_pool: list[dict[str, Any]],
        *,
        max_picks: int,
        macro_budget_pct: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        cached_us_router = _LAST_REGIME_ROUTER_BY_MKT.get("US")
        has_live_tags = any("full_universe_rs_pct_rank" in x or "dual_track" in x for x in enriched_pool)
        reg_stub: dict[str, Any] = {}
        if has_live_tags and isinstance(cached_us_router, dict):
            reg_stub = {
                "regime": "RISK_ON" if cached_us_router.get("regime_state") == "RISK_ON" else ("DEFENSIVE" if cached_us_router.get("regime_state") == "RISK_OFF" else "SELECTIVE"),
                "regime_router": cached_us_router,
            }
        else:
            reg_state_us = "RISK_ON" if macro_budget_pct >= 72 else ("RISK_OFF" if macro_budget_pct <= 45 else "NEUTRAL")
            reg_stub = {"regime": "RISK_ON" if reg_state_us == "RISK_ON" else ("DEFENSIVE" if reg_state_us == "RISK_OFF" else "SELECTIVE")}
        picks_us, avoids_us, _ = _route_production_dual_track_portfolio(
            enriched_pool,
            market="US",
            regime_info=reg_stub,
            max_picks=max_picks,
            macro_budget_pct=macro_budget_pct,
            latest_market_date=None,
        )
        return picks_us, avoids_us

    def _wired_allocate_portfolio_positions(
        items: list[dict[str, Any]],
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        mkt_alloc = str(kwargs.get("market") or "CN").upper()
        req_max_pos = kwargs.get("max_active_positions", 7)
        if isinstance(req_max_pos, int) and req_max_pos == 7 and len(items) > 7:
            kwargs["max_active_positions"] = min(10, len(items))

        saved_flags: dict[int, tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}
        staged_items: list[dict[str, Any]] = []
        for idx_i, it in enumerate(items):
            dt_i = it.get("dual_track") if isinstance(it.get("dual_track"), dict) else {}
            eg_i = it.get("extended_guard") if isinstance(it.get("extended_guard"), dict) else {}
            exempt_ok = bool(
                dt_i.get("chase_exemption_active")
                and not dt_i.get("exceeds_chase_redline")
                and eg_i.get("code") != "EXT_GAP_CHASE_GUARD"
                and not is_single_day_chase_gated(it, mkt_alloc)
                and not is_multi_day_chase_gated(it, mkt_alloc)
            )
            if exempt_ok and is_overheat_gated(it, eg_i):
                orig_v = dict(it["veto"]) if isinstance(it.get("veto"), dict) else None
                orig_ind = dict(it["indicators"]) if isinstance(it.get("indicators"), dict) else None
                saved_flags[idx_i] = (orig_v, orig_ind)
                cp_i = dict(it)
                if orig_v is not None:
                    cp_i["veto"] = {**orig_v, "overheat_brake": False}
                if orig_ind is not None:
                    cp_i["indicators"] = {**orig_ind, "fly_overheat": False, "fly_cmf_div": False}
                staged_items.append(cp_i)
            else:
                staged_items.append(it)

        alloc_items, meta_out = orig_alloc_positions(staged_items, **kwargs)
        if saved_flags:
            for idx_i, (orig_v, orig_ind) in saved_flags.items():
                if idx_i < len(alloc_items):
                    if orig_v is not None:
                        alloc_items[idx_i]["veto"] = orig_v
                    if orig_ind is not None:
                        alloc_items[idx_i]["indicators"] = orig_ind
        return alloc_items, meta_out

    _rr_mod.compute_cross_section_rs_ranks = _wired_compute_cross_section_rs_ranks
    _pe_mod._load_universe_fast_for_rebalance = _wired_load_universe_fast_for_rebalance
    _pe_mod._run_cn_fast_radar_v2 = _wired_run_cn_fast_radar_v2
    _pe_mod.scan_single_market = _wired_scan_single_market
    _pe_mod._enrich_pick_item = _wired_enrich_pick_item
    _pe_mod._select_cn_dual_track_portfolio = _wired_select_cn_dual_track
    _pe_mod._select_multi_archetype_portfolio = _wired_select_us_dual_track
    _pe_mod.allocate_portfolio_positions = _wired_allocate_portfolio_positions
    _ce_mod.allocate_portfolio_positions = _wired_allocate_portfolio_positions


install_ssot_pipeline_wiring()

FRONTEND_HTML = APP_ROOT / "frontend" / "index.html"
SESSION_COOKIE_NAME = "scout_session"
SESSION_TTL_SEC = 30 * 24 * 3600  # 30 days

_HEALTH_FP_LOCK = threading.Lock()
_SPA_SHA_CACHE: tuple[float, str] = (0.0, "")
_BUILD_SHA_CACHE: str | None = None


def _compute_build_sha() -> str:
    """Return 12-char release commit SHA from .release_commit (or deterministic core backend hash fallback)."""
    global _BUILD_SHA_CACHE
    with _HEALTH_FP_LOCK:
        if _BUILD_SHA_CACHE:
            return _BUILD_SHA_CACHE
    rel_file = APP_ROOT / ".release_commit"
    sha = ""
    try:
        if rel_file.is_file():
            raw = rel_file.read_text(encoding="utf-8").strip().splitlines()
            if raw and raw[0].strip():
                sha = raw[0].strip()[:12]
    except Exception:
        sha = ""
    if not sha:
        h = hashlib.sha256()
        for rel in ("backend/server.py", "backend/picks_engine.py", "backend/engine.py", "backend/conviction_engine.py"):
            p = APP_ROOT / rel
            if p.is_file():
                try:
                    h.update(p.read_bytes())
                except Exception:
                    pass
        sha = h.hexdigest()[:12]
    with _HEALTH_FP_LOCK:
        _BUILD_SHA_CACHE = sha
    return sha


def _compute_spa_sha256() -> str:
    """Return first 16 hex chars of SHA-256 of frontend/index.html (cached by mtime)."""
    global _SPA_SHA_CACHE
    try:
        st = FRONTEND_HTML.stat()
        mtime = float(st.st_mtime)
    except OSError:
        return ""
    with _HEALTH_FP_LOCK:
        if _SPA_SHA_CACHE[0] == mtime and _SPA_SHA_CACHE[1]:
            return _SPA_SHA_CACHE[1]
    try:
        digest = hashlib.sha256(FRONTEND_HTML.read_bytes()).hexdigest()[:16]
    except OSError:
        return ""
    with _HEALTH_FP_LOCK:
        _SPA_SHA_CACHE = (mtime, digest)
    return digest

_RATE_LOCK = threading.Lock()
_LOGIN_FAILS: dict[str, list[float]] = {}
_AI_CALLS: dict[str, list[float]] = {}
_AI_GLOBAL_CALLS: dict[str, list[float]] = {}
_NEWS_TRANS_CALLS: dict[str, list[float]] = {}
_NEWS_GLOBAL_CALLS: dict[str, list[float]] = {}
_REBALANCE_CALLS: dict[str, list[float]] = {}
_REBALANCE_GLOBAL_CALLS: dict[str, list[float]] = {}
_RADAR_CALLS: dict[str, list[float]] = {}
_RADAR_GLOBAL_CALLS: dict[str, list[float]] = {}


def _env_int_pos(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


MAX_REQUEST_BODY_BYTES = 2_000_000


def _deploy_mode() -> str:
    mode = os.environ.get("SCOUT_DEPLOY_MODE", "local").strip().lower()
    return "cloud" if mode == "cloud" else "local"


def _trusted_proxies() -> set[str]:
    raw = os.environ.get("SCOUT_TRUSTED_PROXIES", "127.0.0.1,::1").strip()
    return {p.strip() for p in raw.split(",") if p.strip()}


def _origin_secret() -> str:
    return os.environ.get("SCOUT_ORIGIN_SECRET", "").strip()


def _passcode() -> str:
    return os.environ.get("SCOUT_PASSCODE", "").strip()


def _readonly_passcode() -> str:
    return os.environ.get("SCOUT_READONLY_PASSCODE", "").strip()


def validate_deploy_config(host: str = "127.0.0.1") -> None:
    """Fail-closed startup guard: cloud mode REQUIRES both SCOUT_ORIGIN_SECRET and SCOUT_PASSCODE."""
    mode = _deploy_mode()
    if mode == "cloud":
        missing: list[str] = []
        if not _origin_secret():
            missing.append("SCOUT_ORIGIN_SECRET")
        if not _passcode():
            missing.append("SCOUT_PASSCODE")
        if missing:
            raise RuntimeError(
                f"CLOUD_DEPLOY_MISCONFIGURED: SCOUT_DEPLOY_MODE=cloud 缺少必需安全密钥 ({', '.join(missing)})，拒绝启动。"
            )


def _session_signing_key() -> bytes:
    explicit = os.environ.get("SCOUT_SESSION_SECRET", "").strip()
    if explicit:
        return explicit.encode("utf-8")
    seed = f"scout-session-v1:{_passcode()}:{_readonly_passcode()}:{_origin_secret()}".encode("utf-8")
    return hashlib.sha256(seed).digest()


def _make_session_token(ttl_sec: int = SESSION_TTL_SEC, *, role: str = "full") -> str:
    exp = int(time.time()) + ttl_sec
    norm_role = "readonly" if role == "readonly" else "full"
    payload = f"{exp}.{norm_role}"
    sig = hmac.new(_session_signing_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_session_token_role(token: str) -> str | None:
    if not token or "." not in token:
        return None
    parts = token.strip().split(".")
    if len(parts) == 2:
        exp_str, sig = parts
        if not exp_str.isdigit() or int(exp_str) < int(time.time()):
            return None
        expected = hmac.new(_session_signing_key(), exp_str.encode("ascii"), hashlib.sha256).hexdigest()
        return "full" if hmac.compare_digest(sig, expected) else None
    if len(parts) == 3:
        exp_str, role, sig = parts
        if role not in {"full", "readonly"} or not exp_str.isdigit() or int(exp_str) < int(time.time()):
            return None
        payload = f"{exp_str}.{role}"
        expected = hmac.new(_session_signing_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
        return role if hmac.compare_digest(sig, expected) else None
    return None


def _verify_session_token(token: str) -> bool:
    return _verify_session_token_role(token) is not None


def _check_sliding_rate(bucket: dict[str, list[float]], key: str, limit: int, window_sec: float, record: bool) -> bool:
    now = time.monotonic()
    with _RATE_LOCK:
        stamps = [t for t in bucket.get(key, []) if (now - t) < window_sec]
        if len(stamps) >= limit:
            bucket[key] = stamps
            return False
        if record:
            stamps.append(now)
        if stamps:
            bucket[key] = stamps
        else:
            bucket.pop(key, None)
        return True


class ScoutRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console compact & clean
        sys.stderr.write(f"[ScoutDesk] {self.address_string()} {format % args}\n")

    def _client_ip(self) -> str:
        peer = self.client_address[0] if self.client_address else "unknown"
        # Only trust forwarding headers when direct TCP peer is a configured trusted reverse proxy (e.g. local Caddy)
        if peer in _trusted_proxies():
            cf_ip = (self.headers.get("CF-Connecting-IP") or "").strip()
            if cf_ip:
                return cf_ip
            xff = (self.headers.get("X-Forwarded-For") or "").strip()
            if xff:
                return xff.split(",")[0].strip()
        return peer

    def _is_direct_loopback(self) -> bool:
        peer = self.client_address[0] if self.client_address else ""
        if peer not in {"127.0.0.1", "::1"}:
            return False
        # Requests proxied via Caddy / Cloudflare include forwarding headers and are NOT direct local hits
        if self.headers.get("X-Forwarded-For") or self.headers.get("CF-Connecting-IP"):
            return False
        return True

    def _is_https_request(self) -> bool:
        xfp = (self.headers.get("X-Forwarded-Proto") or "").strip().lower()
        return xfp == "https"

    def _check_origin_guard(self, path: str) -> bool:
        secret = _origin_secret()
        if not secret:
            if _deploy_mode() == "cloud":
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "Cloud origin secret not configured"})
                return False
            return True
        if self._is_direct_loopback():
            return True
        provided = (self.headers.get("X-Scout-Origin-Secret") or "").strip()
        if provided and hmac.compare_digest(provided, secret):
            return True
        self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden origin"})
        return False

    def _session_role(self) -> str | None:
        expected = _passcode()
        ro_expected = _readonly_passcode()
        if not expected and not ro_expected:
            if _deploy_mode() == "cloud":
                return None
            return "full"
        hdr_code = (self.headers.get("X-Scout-Passcode") or "").strip()
        if hdr_code:
            if expected and hmac.compare_digest(hdr_code, expected):
                return "full"
            if ro_expected and hmac.compare_digest(hdr_code, ro_expected):
                return "readonly"
        cookie_hdr = self.headers.get("Cookie") or ""
        if cookie_hdr:
            jar = SimpleCookie()
            try:
                jar.load(cookie_hdr)
                morsel = jar.get(SESSION_COOKIE_NAME)
                if morsel:
                    role = _verify_session_token_role(morsel.value)
                    if role:
                        return role
            except Exception:
                pass
        return None

    def _is_authenticated(self) -> bool:
        return self._session_role() is not None

    def _require_auth(self) -> bool:
        if self._is_authenticated():
            return True
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {"ok": False, "auth_required": True, "error": "请先输入访问口令解锁筛选台"},
        )
        return False

    def _require_full_access(self, action_label: str) -> bool:
        role = self._session_role()
        if role is None:
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "auth_required": True, "error": "请先输入访问口令解锁筛选台"},
            )
            return False
        if role == "readonly":
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"ok": False, "readonly": True, "error": f"当前为只读访客模式，不支持{action_label}（零 API 消耗保护）"},
            )
            return False
        return True

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: list[tuple[str, str]] | None = None,
        head_only: bool = False,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            if content_type.startswith("text/html"):
                self.send_header("X-Frame-Options", "SAMEORIGIN")
            if extra_headers:
                for k, v in extra_headers:
                    self.send_header(k, v)
            self.end_headers()
            if body and not head_only:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: list[tuple[str, str]] | None = None,
        head_only: bool = False,
    ) -> None:
        clean = sanitize_json(payload)
        raw = json.dumps(clean, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            "application/json; charset=utf-8",
            extra_headers=extra_headers,
            head_only=head_only,
        )

    def _read_json_body(self) -> tuple[dict[str, Any] | None, bool]:
        """Read JSON body with strict 2MB ceiling. Returns (body_dict, too_large)."""
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except (TypeError, ValueError):
            return {}, False
        if length > MAX_REQUEST_BODY_BYTES:
            return None, True
        if length <= 0:
            return {}, False
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
            return (obj if isinstance(obj, dict) else {}), False
        except Exception:
            return {}, False

    def setup(self) -> None:
        super().setup()
        try:
            self.request.settimeout(60.0)
        except Exception:
            pass

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_bytes(HTTPStatus.NO_CONTENT, b"", "text/plain; charset=utf-8")

    def do_HEAD(self) -> None:  # noqa: N802
        try:
            self._handle_get(head_only=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
                head_only=True,
            )

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._handle_get(head_only=False)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
            )

    def _handle_get(self, *, head_only: bool) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        if not self._check_origin_guard(path):
            return

        if path in {"/", "/index.html"}:
            if not FRONTEND_HTML.exists():
                self._send_bytes(HTTPStatus.NOT_FOUND, b"index.html missing", "text/plain; charset=utf-8", head_only=head_only)
                return
            html = FRONTEND_HTML.read_bytes()
            self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8", head_only=head_only)
            return

        if path == "/favicon.ico":
            self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon", head_only=head_only)
            return

        if path == "/api/health":
            llm = get_llm_status()
            build_sha = _compute_build_sha()
            spa_sha256 = _compute_spa_sha256()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "stock-scout-desk",
                    "mode": "PAPER_RESEARCH_ONLY",
                    "auth_required": bool(_passcode()),
                    "origin_protected": bool(_origin_secret()),
                    "llm_provider": llm["active_provider"],
                    "llm_model": llm["active_model"],
                    "build_sha": build_sha,
                    "spa_sha256": spa_sha256,
                },
                head_only=head_only,
            )
            return

        if path == "/api/auth/status":
            llm = get_llm_status()
            role = self._session_role()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "locked": bool(_passcode() or _readonly_passcode()),
                    "authenticated": role is not None,
                    "role": role or "anonymous",
                    "llm_provider": llm["active_provider"],
                    "llm_model": llm["active_model"],
                },
                head_only=head_only,
            )
            return

        if not self._require_auth():
            return
        can_force_refresh = self._session_role() != "readonly"

        if path == "/api/macro":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(HTTPStatus.OK, get_macro_strip(force=force), head_only=head_only)
            return

        if path == "/api/rotation":
            mkt = qs.get("market", ["US"])[0].strip().upper()
            if mkt not in {"US", "CN"}:
                mkt = "US"
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            if mkt == "US":
                rot = fetch_us_session_rotation(force=force)
            else:
                rot = fetch_cn_session_rotation(force=force)
                if not rot or not rot.get("active"):
                    snap = (get_picks_payload(market="CN").get("snapshot") or {})
                    rot = snap.get("session_rotation") or rot
            self._send_json(HTTPStatus.OK, {"ok": True, "market": mkt, "rotation": rot}, head_only=head_only)
            return

        if path == "/api/extended":
            raw_syms = qs.get("symbols", [""])[0]
            syms = [s.strip().upper() for s in raw_syms.split(",") if s.strip()][:50]
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            quotes = fetch_us_extended_quotes_batch(syms, force=force, allow_fallback=len(syms) <= 6) if syms else {}
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "session": classify_us_session(), "quotes": quotes},
                head_only=head_only,
            )
            return

        if path == "/api/watchlist":
            self._send_json(HTTPStatus.OK, get_watchlist_with_cache(), head_only=head_only)
            return

        if path == "/api/search":
            q = qs.get("q", [""])[0]
            self._send_json(HTTPStatus.OK, {"query": q, "results": search_symbols(q)}, head_only=head_only)
            return

        if path == "/api/picks":
            mkt = qs.get("market", ["US"])[0].upper()
            date_str = qs.get("date", [""])[0].strip() or None
            refresh_ext = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                harmonize_picks_response(get_picks_payload(market=mkt, date_str=date_str, refresh_ext=refresh_ext)),
                head_only=head_only,
            )
            return

        if path == "/api/picks/status":
            mkt = qs.get("market", [""])[0].strip().upper() or None
            prog = get_picks_run_status()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "running": {k: bool(v.get("running")) for k, v in prog.items()},
                    "progress": prog.get(mkt) if mkt in {"US", "CN"} else prog,
                },
                head_only=head_only,
            )
            return

        if path == "/api/picks/schedule":
            cfg = load_schedule_config()
            self._send_json(HTTPStatus.OK, {"ok": True, "schedule": cfg, "next_runs": compute_next_run_times(cfg)}, head_only=head_only)
            return

        if path == "/api/picks/ledger":
            mkt = qs.get("market", ["CN"])[0].strip().upper()
            if mkt not in {"US", "CN"}:
                mkt = "CN"
            only_alloc = qs.get("allocated", ["0"])[0] == "1"
            sel_mode = qs.get("mode", ["first"])[0].strip().lower()
            if sel_mode not in {"first", "latest", "all"}:
                sel_mode = "first"
            if qs.get("bootstrap", ["0"])[0] == "1":
                if not self._require_full_access("初始化台账回补"):
                    return
                bootstrap_ledger_from_snapshots(mkt)
            self._send_json(
                HTTPStatus.OK,
                settle_pick_ledger(market=mkt, only_allocated=only_alloc, selection_mode=sel_mode),
                head_only=head_only,
            )
            return

        if path == "/api/cn/weather":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "weather": fetch_cn_market_weather(force=force)},
                head_only=head_only,
            )
            return

        if path == "/api/cn/pulse":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                refresh_cn_live_pulse(force=force),
                head_only=head_only,
            )
            return

        if path == "/api/us/pulse":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                refresh_us_live_pulse(force=force),
                head_only=head_only,
            )
            return

        if path == "/api/cn/national_team":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "national_team": fetch_cn_national_team_overview(force=force)},
                head_only=head_only,
            )
            return

        if path.startswith("/api/stock/"):
            raw_ticker = urllib.parse.unquote(path[len("/api/stock/") :]).strip()
            if not raw_ticker:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "缺少标的代码"}, head_only=head_only)
                return
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            try:
                res = harmonize_stock_response(analyze_stock(raw_ticker, force_refresh=force))
                code = HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND
                self._send_json(code, res, head_only=head_only)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"分析失败: {exc}"}, head_only=head_only)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"}, head_only=head_only)

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
            )

    def _handle_post(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/")
        if not self._check_origin_guard(path):
            return

        # Enforce authentication BEFORE reading body on protected routes
        if path not in {"/api/auth/login", "/api/auth/logout"}:
            if not self._require_auth():
                return

        body_opt, too_large = self._read_json_body()
        if too_large:
            self.close_connection = True
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": f"请求体超过 {MAX_REQUEST_BODY_BYTES // (1024 * 1024)}MB 上限"},
                extra_headers=[("Connection", "close")],
            )
            return
        body = body_opt or {}

        if path == "/api/auth/login":
            expected = _passcode()
            ro_expected = _readonly_passcode()
            if not expected and not ro_expected:
                if _deploy_mode() == "cloud":
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "Cloud passcode not configured"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "locked": False, "authenticated": True, "role": "full"})
                return
            ip = self._client_ip()
            if not _check_sliding_rate(_LOGIN_FAILS, ip, limit=10, window_sec=300.0, record=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "尝试次数过多，请 5 分钟后再试"})
                return
            supplied = str(body.get("passcode") or "").strip()
            matched_role: str | None = None
            if supplied and expected and hmac.compare_digest(supplied, expected):
                matched_role = "full"
            elif supplied and ro_expected and hmac.compare_digest(supplied, ro_expected):
                matched_role = "readonly"
            if matched_role is None:
                _check_sliding_rate(_LOGIN_FAILS, ip, limit=10, window_sec=300.0, record=True)
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "访问口令错误"})
                return
            with _RATE_LOCK:
                _LOGIN_FAILS.pop(ip, None)
            tok = _make_session_token(role=matched_role)
            cookie = f"{SESSION_COOKIE_NAME}={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age={SESSION_TTL_SEC}"
            if self._is_https_request():
                cookie += "; Secure"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "locked": True, "authenticated": True, "role": matched_role},
                extra_headers=[("Set-Cookie", cookie)],
            )
            return

        if path == "/api/auth/logout":
            cookie = f"{SESSION_COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
            if self._is_https_request():
                cookie += "; Secure"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "authenticated": False},
                extra_headers=[("Set-Cookie", cookie)],
            )
            return

        if path == "/api/watchlist":
            if not self._require_full_access("修改自选股列表"):
                return
            sym = str(body.get("symbol") or "").strip()
            res = mutate_watchlist("add", sym, extra_meta=body)
            self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
            return

        if path == "/api/news/translate":
            if not self._require_full_access("调用 AI 快讯精译"):
                return
            sym = str(body.get("symbol") or "").strip()
            if not sym:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "缺少标的代码"})
                return
            ip = self._client_ip()
            news_lim = _env_int_pos("SCOUT_NEWS_RATE_LIMIT", 15)
            news_win = float(_env_int_pos("SCOUT_NEWS_RATE_WINDOW_SEC", 1800, minimum=60))
            news_glob = _env_int_pos("SCOUT_NEWS_GLOBAL_HOURLY_LIMIT", 60)
            if not _check_sliding_rate(_NEWS_TRANS_CALLS, ip, limit=news_lim, window_sec=news_win, record=True) or not _check_sliding_rate(_NEWS_GLOBAL_CALLS, "global", limit=news_glob, window_sec=3600.0, record=True):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "快讯翻译请求过于频繁，请稍后再试"})
                return
            mkt = str(body.get("market") or "").strip().upper()
            nm = str(body.get("name") or "").strip()
            raw_items = body.get("items") if isinstance(body.get("items"), list) else None
            # Honor SCOUT_NEWS_USE_LLM=0 cost guardrail at HTTP layer (disallow client force_llm bypass)
            env_news_llm = os.environ.get("SCOUT_NEWS_USE_LLM", "").strip().lower()
            allow_force_llm = env_news_llm not in {"0", "false", "no", "off"}
            force_llm = bool(body.get("force_llm", False)) and allow_force_llm
            try:
                tr_res = translate_stock_news(sym, market=mkt, name=nm, items=raw_items, force_llm=force_llm)
                self._send_json(HTTPStatus.OK, tr_res)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"快讯翻译失败: {exc}"})
            return

        if path == "/api/ai_reason":
            if not self._require_full_access("调用 AI 深度交叉研判"):
                return
            sym = str(body.get("symbol") or "").strip()
            if not sym:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "缺少标的代码"})
                return
            ip = self._client_ip()
            ai_lim = _env_int_pos("SCOUT_AI_RATE_LIMIT", 6)
            ai_win = float(_env_int_pos("SCOUT_AI_RATE_WINDOW_SEC", 3600, minimum=60))
            ai_glob = _env_int_pos("SCOUT_AI_GLOBAL_HOURLY_LIMIT", 30)
            if not _check_sliding_rate(_AI_CALLS, ip, limit=ai_lim, window_sec=ai_win, record=True) or not _check_sliding_rate(_AI_GLOBAL_CALLS, "global", limit=ai_glob, window_sec=3600.0, record=True):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": f"AI 推演已达节流上限（单 IP 每小时最多 {ai_lim} 次），请优先参考上方量化 CIO 推理"})
                return
            stock_data = analyze_stock(sym, force_refresh=False)
            if not stock_data.get("ok"):
                self._send_json(HTTPStatus.NOT_FOUND, stock_data)
                return
            force = bool(body.get("force", False))
            mode = str(body.get("mode") or "auto").strip().lower()
            ai_res = run_ai_deep_reasoning(stock_data, force=force, mode=mode)
            self._send_json(HTTPStatus.OK, ai_res)
            return

        if path == "/api/picks/run":
            mkt = str(body.get("market") or "US").upper()
            if mkt not in {"US", "CN", "ALL"}:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "market 仅支持 US / CN / ALL"})
                return
            run_async = bool(body.get("async", False))
            raw_mode = str(body.get("mode") or "rebalance").strip().lower()
            mode = "radar" if raw_mode == "radar" else "rebalance"
            action_desc = "触发全市场异动雷达扫描" if mode == "radar" else "重算今日官方基准"
            if not self._require_full_access(action_desc):
                return
            ip = self._client_ip()
            if mode == "rebalance":
                rebal_lim = _env_int_pos("SCOUT_REBALANCE_RATE_LIMIT", 2)
                rebal_glob = _env_int_pos("SCOUT_REBALANCE_GLOBAL_HOURLY_LIMIT", 4)
                if not _check_sliding_rate(_REBALANCE_CALLS, ip, limit=rebal_lim, window_sec=1800.0, record=True) or not _check_sliding_rate(_REBALANCE_GLOBAL_CALLS, "global", limit=rebal_glob, window_sec=3600.0, record=True):
                    self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "官方基准重算触发过于频繁，请使用零消耗的「异动雷达」扫描"})
                    return
            else:
                radar_lim = _env_int_pos("SCOUT_RADAR_RATE_LIMIT", 4)
                radar_glob = _env_int_pos("SCOUT_RADAR_GLOBAL_HOURLY_LIMIT", 20)
                if not _check_sliding_rate(_RADAR_CALLS, ip, limit=radar_lim, window_sec=600.0, record=True) or not _check_sliding_rate(_RADAR_GLOBAL_CALLS, "global", limit=radar_glob, window_sec=3600.0, record=True):
                    self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "异动雷达触发过于频繁，请稍后再试"})
                    return
            trigger_lbl = "manual_radar" if mode == "radar" else "manual_rebalance"
            try:
                if run_async:
                    res = start_daily_picks_async(mkt, live=True, trigger=trigger_lbl, mode=mode)
                    self._send_json(HTTPStatus.ACCEPTED, res)
                elif mode == "radar":
                    if mkt == "ALL":
                        us_r = run_intraday_radar_scan("US", live=True, trigger=trigger_lbl)
                        cn_r = run_intraday_radar_scan("CN", live=True, trigger=trigger_lbl)
                        self._send_json(HTTPStatus.OK, {"ok": True, "mode": "radar", "US": us_r, "CN": cn_r})
                    else:
                        run_intraday_radar_scan(mkt, live=True, trigger=trigger_lbl)
                        self._send_json(HTTPStatus.OK, get_picks_payload(market=mkt))
                elif mkt == "ALL":
                    us_s = run_daily_picks("US", live=True, trigger=trigger_lbl)
                    cn_s = run_daily_picks("CN", live=True, trigger=trigger_lbl)
                    self._send_json(HTTPStatus.OK, {"ok": True, "US": us_s, "CN": cn_s})
                else:
                    run_daily_picks(mkt, live=True, trigger=trigger_lbl)
                    self._send_json(HTTPStatus.OK, get_picks_payload(market=mkt))
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"推票扫描失败: {exc}"})
            return

        if path == "/api/picks/schedule":
            if not self._require_full_access("修改定时计划配置"):
                return
            try:
                cfg = save_schedule_config(body)
                self._send_json(HTTPStatus.OK, {"ok": True, "schedule": cfg, "next_runs": compute_next_run_times(cfg)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"定时配置保存失败: {exc}"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/")
            if not self._check_origin_guard(path):
                return
            if not self._require_full_access("删除自选股"):
                return
            if path.startswith("/api/watchlist/"):
                raw_ticker = urllib.parse.unquote(path[len("/api/watchlist/") :]).strip()
                res = mutate_watchlist("remove", raw_ticker)
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
            )


class ScoutHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def create_server(host: str = "127.0.0.1", port: int = 8799) -> ThreadingHTTPServer:
    validate_deploy_config(host)
    return ScoutHTTPServer((host, port), ScoutRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock Scout Desk local/VPS web terminal")
    parser.add_argument("--host", default=os.environ.get("SCOUT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SCOUT_PORT", "8799")))
    parser.add_argument("--no-scheduler", action="store_true", default=False)
    args = parser.parse_args()

    srv = create_server(args.host, args.port)
    scheduler = DailyPicksScheduler(poll_sec=20.0)
    if not args.no_scheduler:
        scheduler.start()
    # Staggered startup warmups to avoid concurrent RAM/GIL spikes on 1.6 GiB VPS
    _wl_timer = threading.Timer(8.0, lambda: prewarm_watchlist_async(force=False))
    _wl_timer.daemon = True
    _wl_timer.name = "WatchlistStartupWarmup"
    _wl_timer.start()
    def _warm_cn_and_settle() -> None:
        get_cn_universe_cache().ensure_warm(force=False)
        expand_warm_universe_cache("CN", allow_network=True, hydrate_missing_frames=True)
        settle_cn_post_close_snapshot_if_needed()

    def _warm_us_and_expand() -> None:
        get_us_universe_cache().ensure_warm(force=False)
        expand_warm_universe_cache("US", allow_network=True, hydrate_missing_frames=True)

    _warm_timer = threading.Timer(18.0, _warm_cn_and_settle)
    _warm_timer.daemon = True
    _warm_timer.name = "CNStartupWarmup"
    _warm_timer.start()
    _us_warm_timer = threading.Timer(38.0, _warm_us_and_expand)
    _us_warm_timer.daemon = True
    _us_warm_timer.name = "USStartupWarmup"
    _us_warm_timer.start()

    def _on_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except Exception:
                pass

    llm = get_llm_status()
    print(
        f"Stock Scout Desk running at http://{args.host}:{args.port} "
        f"(Paper/Research Only | llm={llm['active_provider']}:{llm['active_model']} | auth={'ON' if _passcode() else 'OFF'})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        scheduler.stop()
        srv.server_close()


if __name__ == "__main__":
    main()