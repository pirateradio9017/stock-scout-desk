"""Stateful Position Lifecycle & Anti-Whipsaw Exit State Machine (SSOT for CN & US Holding Tracking).

Eliminates intraday stop-loss flip-flopping ("刚开盘喊止损走人，过一会又改口继续拿") caused by:
1. Four divergent `if/else` status trees across snapshot build, live integrity refresh, backfill, and same-screen sync.
2. Evaluating EOD-only candle vetoes (`ice_veto` / `veto_broken_bounce` on unprojected early-morning volume,
   `cur_tier == 'D'`, `net_rr < 1.0`, `sharp_drop`) as hard intraday stop-out triggers on unbroken stops.
3. Stateless tick-by-tick threshold checks with zero opening-noise buffer, zero hysteresis deadband, and zero exit latch.

Core Deterministic Guarantees:
- Strict Entry-vs-Exit Decoupling: When `current_price > stop_loss`, new-entry filters (`tier == 'D'`, `net_rr < 1.0`,
  intraday unclosed `ice_veto` / `sharp_drop` / `imminent_2d`) NEVER emit `EXIT_STOP_OR_VETO`; only actual confirmed
  stop-loss breaches or hard compliance/black-swan vetoes (`blacklist_veto`, `ext_gap_below_stop`, `cn_event_severe`) exit.
- Two-Tier Stop + Opening Whip-Saw Filter (US 09:30–09:50 ET / CN 09:30–09:45 CST):
    * Catastrophic Hard Stop (`stop_loss * (1 - max(1.0%, 0.45 * ATR%))`, 0.6% for ETFs): 0-delay immediate exit + latch.
    * Marginal Stop Probe (`catastrophic_stop < price <= stop_loss`): inside the opening window (or `<0.15%` single-tick
      intraday micro-pierce), first sample emits amber `STOP_BREACH_PENDING` (`刺破止损·待确认`); second consecutive
      pulse (>=20s apart) confirms `EXIT_STOP_OR_VETO` and latches for the session.
- Intraday One-Way Exit Latch: Once `CONFIRMED_EXIT` triggers on `trade_date`, the exit state is locked for the rest of
  that trading day (never gaslighting back to "hold" on a later bounce; explicitly notes bounce vs locked exit price).
- Schmitt-Trigger Score Hysteresis: 8-point deadband (`<56` downgrade vs `>=64` upgrade) between `HOLD_HEALTHY` and `HOLD_WATCH`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
TZ_CN = timezone(timedelta(hours=8))
TZ_ET = ZoneInfo("America/New_York")

US_OPENING_GRACE_MINUTES = 20  # 09:30:00 - 09:49:59 ET
CN_OPENING_GRACE_MINUTES = 15  # 09:30:00 - 09:44:59 CST
MIN_PROBE_CONFIRM_INTERVAL_SEC = 20.0
HYSTERESIS_DOWNGRADE_SCORE = 56.0
HYSTERESIS_UPGRADE_SCORE = 64.0

_LIFECYCLE_LOCK = threading.RLock()
_LIFECYCLE_MEM: dict[str, dict[str, dict[str, Any]]] = {}
_LIFECYCLE_LOADED_DIRS: set[str] = set()


@dataclass(slots=True, frozen=True)
class HoldingLifecycleDecision:
    status: str
    status_cn: str
    note: str
    catastrophic_stop: float | None
    latched_exit: bool
    probe_count: int
    in_opening_grace: bool


def _sf(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _state_file_path(market: str, state_dir: Path | None = None) -> Path:
    base = state_dir if state_dir is not None else DATA_DIR
    return base / f"holding_lifecycle_state_{market.upper()}.json"


def _bucket_id(market: str, state_dir: Path | None = None) -> str:
    base = (state_dir if state_dir is not None else DATA_DIR).resolve()
    return f"{base.as_posix()}::{market.upper()}"


def _entry_key(trade_date: str, scope: str, symbol: str, stop_loss: float) -> str:
    stop_tok = f"{round(max(0.0, stop_loss), 3):.3f}"
    return f"{trade_date[:10]}|{scope.upper()}|{symbol.upper()}|{stop_tok}"


def reset_holding_lifecycle_memory() -> None:
    """Clear in-memory lifecycle cache (used by deterministic test fixtures)."""
    with _LIFECYCLE_LOCK:
        _LIFECYCLE_MEM.clear()
        _LIFECYCLE_LOADED_DIRS.clear()


def _ensure_bucket_loaded(market: str, state_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    mkt = market.upper()
    bid = _bucket_id(mkt, state_dir)
    with _LIFECYCLE_LOCK:
        if bid not in _LIFECYCLE_LOADED_DIRS:
            _LIFECYCLE_LOADED_DIRS.add(bid)
            bucket: dict[str, dict[str, Any]] = {}
            can_read_disk = (state_dir is not None) or (os.environ.get("SCOUT_NO_CACHE_WRITE") != "1")
            fp = _state_file_path(mkt, state_dir)
            if can_read_disk and fp.is_file():
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                        for k, v in raw["entries"].items():
                            if isinstance(v, dict):
                                bucket[str(k)] = dict(v)
                except Exception:
                    bucket = {}
            _LIFECYCLE_MEM[bid] = bucket
        return _LIFECYCLE_MEM.setdefault(bid, {})


def _persist_bucket(market: str, trade_date: str, state_dir: Path | None = None) -> None:
    if state_dir is None and os.environ.get("SCOUT_NO_CACHE_WRITE") == "1":
        return
    mkt = market.upper()
    bid = _bucket_id(mkt, state_dir)
    fp = _state_file_path(mkt, state_dir)
    with _LIFECYCLE_LOCK:
        raw_bucket = dict(_LIFECYCLE_MEM.get(bid) or {})
        # Prune entries older than recent 5 dates so state file stays < 16 KB
        all_dates = sorted({k.split("|", 1)[0] for k in raw_bucket.keys() if "|" in k})
        keep_dates = set(all_dates[-5:])
        if trade_date:
            keep_dates.add(trade_date[:10])
        pruned = {k: v for k, v in raw_bucket.items() if k.split("|", 1)[0] in keep_dates}
        _LIFECYCLE_MEM[bid] = pruned
        payload = {"schema": 1, "market": mkt, "updated_date": trade_date[:10], "entries": pruned}
    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        tmp = fp.with_name(f".{fp.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, fp)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    except Exception:
        pass


def is_in_opening_grace_window(market: str, now_utc: datetime | None) -> bool:
    """True during the high-noise opening stop-sweep window (US 09:30–09:50 ET, CN 09:30–09:45 CST)."""
    if now_utc is None:
        return False
    dt_utc = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    mkt = str(market or "US").upper()
    if mkt == "US":
        loc = dt_utc.astimezone(TZ_ET)
        if loc.weekday() >= 5:
            return False
        mins = loc.hour * 60 + loc.minute
        return (9 * 60 + 30) <= mins < (9 * 60 + 30 + US_OPENING_GRACE_MINUTES)
    loc_cn = dt_utc.astimezone(TZ_CN)
    if loc_cn.weekday() >= 5:
        return False
    mins_cn = loc_cn.hour * 60 + loc_cn.minute
    return (9 * 60 + 30) <= mins_cn < (9 * 60 + 30 + CN_OPENING_GRACE_MINUTES)


def _format_local_hhmm(market: str, now_utc: datetime | None) -> str:
    dt_utc = (
        (now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc))
        if now_utc is not None
        else datetime.now(timezone.utc)
    )
    if str(market or "US").upper() == "US":
        return dt_utc.astimezone(TZ_ET).strftime("%H:%M ET")
    return dt_utc.astimezone(TZ_CN).strftime("%H:%M")


def compute_catastrophic_stop_price(
    stop_loss: float,
    *,
    asset_class: str = "equity",
    atr_pct: float | None = None,
) -> float:
    """Compute catastrophic instant-exit line below `stop_loss` (`max(1.0%, 0.45 * ATR%)` equity; `0.6%` ETF)."""
    if stop_loss <= 0 or not math.isfinite(stop_loss):
        return 0.0
    is_etf = str(asset_class or "equity").lower() == "etf"
    if is_etf:
        buf = 0.006
        if atr_pct is not None and atr_pct > 0:
            buf = max(0.005, min(0.015, 0.45 * float(atr_pct)))
    else:
        buf = 0.012
        if atr_pct is not None and atr_pct > 0:
            buf = max(0.010, min(0.025, 0.45 * float(atr_pct)))
    return round(stop_loss * (1.0 - buf), 4)


def evaluate_holding_lifecycle_state(
    *,
    market: str,
    symbol: str,
    scope: str = "INCUMBENT",
    current_price: float,
    stop_loss: float,
    new_stop_loss: float | None = None,
    asset_class: str = "equity",
    atr_pct: float | None = None,
    conviction_tier: str | None = None,
    conviction_score: int | float | None = None,
    net_rr: float | None = None,
    blacklist_veto: bool = False,
    ext_gap_below_stop: bool = False,
    cn_event_severe: bool = False,
    cn_event_reason: str = "",
    chase_hot: bool = False,
    fade_or_tail: bool = False,
    is_tail_window: bool = False,
    ice_veto: bool = False,
    sharp_drop: bool = False,
    imminent_earnings_2d: bool = False,
    retained_in_current: bool = False,
    rr_or_plan_only_cap: bool = False,
    rr_or_plan_reason: str = "",
    reason_hint: str = "",
    prior_status: str | None = None,
    trade_date: str = "",
    now_utc: datetime | None = None,
    is_intraday_live: bool = False,
    persist_state: bool = True,
    state_dir: Path | None = None,
) -> HoldingLifecycleDecision:
    """Single Source of Truth (SSOT) state machine for prior-day & earlier-session holding tracking."""
    mkt = str(market or "US").strip().upper()
    sym = str(symbol or "").strip().upper()
    sc = str(scope or "INCUMBENT").strip().upper()
    cur_sym = "$" if mkt == "US" else "¥"
    px = _sf(current_price, 0.0)
    sl = _sf(stop_loss, 0.0)
    cat_stop = compute_catastrophic_stop_price(sl, asset_class=asset_class, atr_pct=atr_pct) if sl > 0 else None
    tier_u = str(conviction_tier or "").strip().upper()
    score_txt = f"{int(round(float(conviction_score)))}分" if conviction_score is not None else "--"
    tier_badge = f"{tier_u}级 {score_txt}".strip() if tier_u else score_txt
    in_open_grace = is_in_opening_grace_window(mkt, now_utc) if (is_intraday_live and now_utc is not None) else False
    eval_epoch = (
        (now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)).timestamp()
        if now_utc is not None
        else time.time()
    )
    hhmm_lbl = _format_local_hhmm(mkt, now_utc)
    stop_lbl_noun = "早盘止损" if sc == "INTRADAY_PRIOR" else "原止损位"
    exit_cn = "触发止损/风控退出" if sc == "INTRADAY_PRIOR" else "触发风控/止损离场"

    use_store = bool(persist_state and trade_date and sym)
    ekey = _entry_key(trade_date, sc, sym, sl) if use_store else ""
    mem_entry: dict[str, Any] = {}
    if use_store:
        with _LIFECYCLE_LOCK:
            bucket = _ensure_bucket_loaded(mkt, state_dir)
            mem_entry = dict(bucket.get(ekey) or {})

    # 1. Intraday One-Way Exit Latch: never reverse a confirmed exit on the same trading day
    if mem_entry.get("latched_exit"):
        lat_hhmm = str(mem_entry.get("latched_hhmm") or hhmm_lbl)
        trig_px = _sf(mem_entry.get("trigger_price"), px)
        lat_kind = str(mem_entry.get("latch_kind") or "STOP")
        lat_rsn = str(mem_entry.get("latch_reason") or "")
        if lat_kind == "STOP" and sl > 0 and px > sl:
            note_lat = (
                f"已于 {lat_hhmm} 确认跌破{stop_lbl_noun} {cur_sym}{sl:.2f}（触发价 {cur_sym}{trig_px:.2f}）锁定离场；"
                f"现反抽至 {cur_sym}{px:.2f} 按纪律当日不反悔追回"
            )
        elif lat_kind == "STOP" and sl > 0 and px > 0:
            note_lat = f"现价 {cur_sym}{px:.2f} 跌破{stop_lbl_noun} {cur_sym}{sl:.2f}（已于 {lat_hhmm} 确认锁定），按纪律止损离场"
        else:
            note_lat = lat_rsn or "触发硬风控排雷，当日已锁定离场"
        if use_store and px > 0:
            with _LIFECYCLE_LOCK:
                b_lat = _ensure_bucket_loaded(mkt, state_dir)
                if ekey in b_lat:
                    b_lat[ekey] = {
                        **b_lat[ekey],
                        "last_price": round(px, 4),
                        "last_note": note_lat,
                        "updated_epoch": round(eval_epoch, 3),
                    }
            _persist_bucket(mkt, trade_date, state_dir)
        return HoldingLifecycleDecision(
            status="EXIT_STOP_OR_VETO",
            status_cn=exit_cn,
            note=note_lat,
            catastrophic_stop=cat_stop,
            latched_exit=True,
            probe_count=int(mem_entry.get("probe_count") or 2),
            in_opening_grace=in_open_grace,
        )

    def _save_state(
        st_code: str,
        st_cn_val: str,
        note_val: str,
        *,
        latch: bool = False,
        latch_kind: str = "STOP",
        latch_reason: str = "",
        probes: int = 0,
        probe_epoch: float = 0.0,
    ) -> None:
        if not use_store:
            return
        upd = {
            "symbol": sym,
            "scope": sc,
            "trade_date": trade_date[:10],
            "stop_loss": round(sl, 4),
            "last_status": st_code,
            "last_status_cn": st_cn_val,
            "last_note": note_val,
            "last_price": round(px, 4) if px > 0 else None,
            "latched_exit": bool(latch),
            "latch_kind": latch_kind if latch else "",
            "latch_reason": latch_reason if latch else "",
            "latched_hhmm": hhmm_lbl if latch else str(mem_entry.get("latched_hhmm") or ""),
            "trigger_price": round(px, 4) if (latch and px > 0) else mem_entry.get("trigger_price"),
            "probe_count": int(probes),
            "last_probe_epoch": round(probe_epoch, 3) if probe_epoch > 0 else 0.0,
            "updated_epoch": round(eval_epoch, 3),
        }
        with _LIFECYCLE_LOCK:
            b_ref = _ensure_bucket_loaded(mkt, state_dir)
            b_ref[ekey] = upd
        _persist_bucket(mkt, trade_date, state_dir)

    # 2. Genuine Non-Price Hard Risk Vetoes (compliance blacklist / overnight stop gap / severe exchange filing)
    hard_event_reason = ""
    if ext_gap_below_stop:
        hard_event_reason = "扩展盘/夜盘跳空跌破原止损位，按纪律离场"
    elif blacklist_veto:
        hard_event_reason = reason_hint or "触发合规黑名单/退市风控否决，按纪律离场"
    elif mkt == "CN" and cn_event_severe:
        hard_event_reason = f"A股重度事件排雷({cn_event_reason or reason_hint or '公告高危风险'})，按纪律离场"

    if hard_event_reason:
        _save_state("EXIT_STOP_OR_VETO", exit_cn, hard_event_reason, latch=True, latch_kind="EVENT", latch_reason=hard_event_reason, probes=2)
        return HoldingLifecycleDecision(
            status="EXIT_STOP_OR_VETO",
            status_cn=exit_cn,
            note=hard_event_reason,
            catastrophic_stop=cat_stop,
            latched_exit=True,
            probe_count=2,
            in_opening_grace=in_open_grace,
        )

    # 3. Two-Tier Stop-Loss Evaluation (Catastrophic Instant Exit vs Opening Whip-Saw Confirmation Buffer)
    if sl > 0 and px > 0 and px <= sl:
        breach_pct = (sl - px) / sl
        is_catastrophic = bool(cat_stop is not None and px <= cat_stop)
        prev_probes = int(mem_entry.get("probe_count") or 0)
        prev_probe_ep = _sf(mem_entry.get("last_probe_epoch"), 0.0)
        if prev_probes <= 0 or (eval_epoch - prev_probe_ep) >= MIN_PROBE_CONFIRM_INTERVAL_SEC:
            cur_probes = prev_probes + 1
            eff_probe_ep = eval_epoch
        else:
            cur_probes = prev_probes
            eff_probe_ep = prev_probe_ep

        needs_second_confirm = bool(
            not is_catastrophic
            and cur_probes < 2
            and (
                in_open_grace
                or (is_intraday_live and now_utc is not None and breach_pct < 0.0015)
            )
        )
        if needs_second_confirm:
            pending_cn = "刺破止损·待确认"
            if in_open_grace and cat_stop is not None:
                win_m = US_OPENING_GRACE_MINUTES if mkt == "US" else CN_OPENING_GRACE_MINUTES
                pending_note = (
                    f"开盘{win_m}分防扫损窗内现价 {cur_sym}{px:.2f} 轻微刺破{stop_lbl_noun} {cur_sym}{sl:.2f}"
                    f"（未破灾难线 {cur_sym}{cat_stop:.2f}），待下次脉冲确认防开盘假摔"
                )
            else:
                pending_note = (
                    f"盘中现价 {cur_sym}{px:.2f} 微刺{stop_lbl_noun} {cur_sym}{sl:.2f}"
                    f"（偏离 {breach_pct * 100.0:.2f}%），待下次脉冲采样确认防单笔毛刺"
                )
            _save_state(
                "STOP_BREACH_PENDING",
                pending_cn,
                pending_note,
                latch=False,
                probes=cur_probes,
                probe_epoch=eff_probe_ep,
            )
            return HoldingLifecycleDecision(
                status="STOP_BREACH_PENDING",
                status_cn=pending_cn,
                note=pending_note,
                catastrophic_stop=cat_stop,
                latched_exit=False,
                probe_count=cur_probes,
                in_opening_grace=in_open_grace,
            )

        stop_note = f"现价 {cur_sym}{px:.2f} 跌破{stop_lbl_noun} {cur_sym}{sl:.2f}，按纪律止损离场"
        _save_state(
            "EXIT_STOP_OR_VETO",
            exit_cn,
            stop_note,
            latch=True,
            latch_kind="STOP",
            latch_reason=stop_note,
            probes=max(2, cur_probes),
            probe_epoch=eff_probe_ep,
        )
        return HoldingLifecycleDecision(
            status="EXIT_STOP_OR_VETO",
            status_cn=exit_cn,
            note=stop_note,
            catastrophic_stop=cat_stop,
            latched_exit=True,
            probe_count=max(2, cur_probes),
            in_opening_grace=in_open_grace,
        )

    # 4. Price is ABOVE stop_loss (any prior unconfirmed opening pierce recovered cleanly -> reset probe_count=0)
    if sc == "INTRADAY_PRIOR" and retained_in_current:
        ret_cn = "本批续选保留"
        ret_note = f"本批继续入选核心推票（实时 {tier_badge}），原止损参考 {cur_sym}{sl:.2f}"
        _save_state("RETAINED", ret_cn, ret_note, probes=0)
        return HoldingLifecycleDecision(
            status="RETAINED",
            status_cn=ret_cn,
            note=ret_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
        )

    if chase_hot:
        rsn_ch = reason_hint or "急涨/过热防追高门控"
        if sc == "INTRADAY_PRIOR":
            ch_code = "HOLD_OUT_OF_ZONE"
            ch_cn = "已涨超买区·勿新追"
            ch_note = f"因{rsn_ch}未续选新开仓（结构未破，实时 {tier_badge}）；已买者守原止损 {cur_sym}{sl:.2f}"
        else:
            ch_code = "HOLD_TRIM"
            ch_cn = "冲高分批止盈(勿新追)"
            ch_note = f"已持仓可沿移动止损持有/分批兑现（新开仓因{rsn_ch}勿追高 · 实时 {tier_badge}）"
        _save_state(ch_code, ch_cn, ch_note, probes=0)
        return HoldingLifecycleDecision(
            status=ch_code,
            status_cn=ch_cn,
            note=ch_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
        )

    if fade_or_tail:
        rsn_fd = reason_hint or "放量冲高回落警戒"
        if sc == "INTRADAY_PRIOR":
            fd_code = "HOLD_WATCH"
            fd_cn = "冲高回落/尾盘警戒" if is_tail_window else "盘中冲高回落/VWAP警戒"
            fd_note = f"{rsn_fd}，未续选新开仓；已买者守原止损 {cur_sym}{sl:.2f} 观察承接"
        elif not ice_veto and tier_u != "D":
            fd_code = "HOLD_TRIM"
            fd_cn = "冲高分批止盈(勿新追)"
            fd_note = f"已持仓可沿移动止损持有/分批兑现（新开仓因{rsn_fd}勿追高 · 实时 {tier_badge}）"
        else:
            fd_code = "HOLD_WATCH"
            fd_cn = "转弱观察(守止损)"
            fd_note = f"盘中冲高回落转弱（实时 {tier_badge}），未破原止损 {cur_sym}{sl:.2f} 暂观察不加仓"
        _save_state(fd_code, fd_cn, fd_note, probes=0)
        return HoldingLifecycleDecision(
            status=fd_code,
            status_cn=fd_cn,
            note=fd_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
        )

    # 5. Schmitt-Trigger Hysteresis (`56` downgrade vs `64` upgrade) between HOLD_HEALTHY and HOLD_WATCH
    has_soft_caution = bool(ice_veto or sharp_drop or imminent_earnings_2d)
    prev_st = str(mem_entry.get("last_status") or prior_status or "").upper()
    if conviction_score is not None:
        score_val = float(conviction_score)
    else:
        score_val = 78.0 if tier_u == "A" else (66.0 if tier_u == "B" else (52.0 if tier_u == "C" else 40.0))

    rr_ok = (net_rr is None) or (float(net_rr) >= 1.0) or (sc == "INTRADAY_PRIOR")
    if has_soft_caution:
        is_healthy = False
    elif prev_st == "HOLD_HEALTHY":
        is_healthy = bool(score_val >= HYSTERESIS_DOWNGRADE_SCORE and tier_u != "D")
    elif prev_st == "HOLD_WATCH":
        is_healthy = bool(tier_u in {"A", "B"} and score_val >= HYSTERESIS_UPGRADE_SCORE and rr_ok)
    else:
        is_healthy = bool(tier_u in {"A", "B"} and rr_ok)

    if is_healthy:
        ref_def_sl = _sf(new_stop_loss, sl) if (_sf(new_stop_loss, 0.0) > 0) else sl
        if sc == "INTRADAY_PRIOR":
            ok_cn = "结构健康·轮换让位"
            ok_note = f"未触发风控（实时 {tier_badge}），因本批组合名额/赔率排序轮换未续选；已买者守原止损 {cur_sym}{sl:.2f}"
        else:
            ok_cn = "继续持有/跟踪"
            ok_note = (
                f"结构健康（实时 {tier_badge}），防守参考 {cur_sym}{ref_def_sl:.2f}"
                if ref_def_sl > 0
                else f"结构健康（实时 {tier_badge}）"
            )
        _save_state("HOLD_HEALTHY", ok_cn, ok_note, probes=0)
        return HoldingLifecycleDecision(
            status="HOLD_HEALTHY",
            status_cn=ok_cn,
            note=ok_note,
            catastrophic_stop=cat_stop,
            latched_exit=False,
            probe_count=0,
            in_opening_grace=in_open_grace,
        )

    # 6. Stable HOLD_WATCH (NEVER false-stops an unbroken stop_loss on entry-only filters or unclosed candle noise)
    if sc == "INTRADAY_PRIOR":
        if rr_or_plan_only_cap:
            w_cn = "新买赔率偏紧·守原止损"
            rr_txt = rr_or_plan_reason or "新买赔率偏紧"
            w_note = f"结构未破，仅新开仓{rr_txt}未续选（实时 {tier_badge}）；已买者守原止损 {cur_sym}{sl:.2f} 暂不加仓"
        else:
            w_cn = "动能转弱·守止损"
            caut = reason_hint or "动能转弱降级观察"
            w_note = f"{caut}（实时 {tier_badge}）；未破早盘止损 {cur_sym}{sl:.2f} 暂观察不加仓"
    else:
        w_cn = "转弱观察(守止损)"
        if imminent_earnings_2d:
            caut_inc = "临近财报窗口(<=2天)"
        elif sharp_drop:
            caut_inc = "盘中波动偏大/回撤承压"
        elif ice_veto:
            caut_inc = reason_hint or "盘中量价承压(待收盘确认)"
        elif tier_u in {"A", "B"} and not rr_ok:
            caut_inc = "新开仓扣费盈亏比偏紧"
        else:
            caut_inc = reason_hint or "动能转弱"
        sl_clause = f"未破原止损 {cur_sym}{sl:.2f} 守止损观察、不加仓" if sl > 0 else "暂观察不加仓"
        w_note = f"{caut_inc}（实时 {tier_badge}），{sl_clause}"

    _save_state("HOLD_WATCH", w_cn, w_note, probes=0)
    return HoldingLifecycleDecision(
        status="HOLD_WATCH",
        status_cn=w_cn,
        note=w_note,
        catastrophic_stop=cat_stop,
        latched_exit=False,
        probe_count=0,
        in_opening_grace=in_open_grace,
    )


def overlay_persisted_lifecycle_on_snapshot(
    snapshot: dict[str, Any] | None,
    market: str,
    *,
    state_dir: Path | None = None,
) -> None:
    """Fast (<0.2ms, zero network) read-path sync ensuring cold/disk snapshot reads NEVER revert a latched or live state."""
    if not isinstance(snapshot, dict):
        return
    mkt = str(market or snapshot.get("market") or "US").strip().upper()
    trade_date = str(snapshot.get("date") or "")[:10]
    if not trade_date:
        return
    cur_sym = "$" if mkt == "US" else "¥"

    with _LIFECYCLE_LOCK:
        bucket = dict(_ensure_bucket_loaded(mkt, state_dir))
    if not bucket:
        return

    for list_key, sc, stop_field, px_ref_field, chg_field in (
        ("incumbent_tracking", "INCUMBENT", "prev_stop", "prev_price", "chg_since_prev_pct"),
        ("intraday_prior_picks", "INTRADAY_PRIOR", "prior_stop", "prior_price", "chg_since_prior_pct"),
    ):
        rows = snapshot.get(list_key)
        if not isinstance(rows, list) or not rows:
            continue
        for row in rows:
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            sym = str(row["symbol"]).upper()
            sl = _sf(row.get(stop_field), 0.0)
            ekey = _entry_key(trade_date, sc, sym, sl)
            ent = bucket.get(ekey)
            if not isinstance(ent, dict):
                continue
            saved_px = _sf(ent.get("last_price"), 0.0)
            cur_px = _sf(row.get("current_price"), 0.0)
            eff_px = cur_px if (row.get("live_synced_at") and cur_px > 0) else (saved_px if saved_px > 0 else cur_px)
            if eff_px > 0:
                row["current_price"] = round(eff_px, 3)
                ref_p = _sf(row.get(px_ref_field), 0.0)
                if ref_p > 0:
                    row[chg_field] = round((eff_px / ref_p - 1.0) * 100.0, 2)

            if ent.get("latched_exit"):
                exit_cn = "触发止损/风控退出" if sc == "INTRADAY_PRIOR" else "触发风控/止损离场"
                row["status"] = "EXIT_STOP_OR_VETO"
                row["status_cn"] = exit_cn
                row["latched_exit"] = True
                lat_hhmm = str(ent.get("latched_hhmm") or "")
                trig_px = _sf(ent.get("trigger_price"), eff_px)
                if str(ent.get("latch_kind") or "STOP") == "STOP" and sl > 0 and eff_px > sl:
                    noun = "早盘止损" if sc == "INTRADAY_PRIOR" else "原止损位"
                    row["note"] = (
                        f"已于 {lat_hhmm} 确认跌破{noun} {cur_sym}{sl:.2f}（触发价 {cur_sym}{trig_px:.2f}）锁定离场；"
                        f"现反抽至 {cur_sym}{eff_px:.2f} 按纪律当日不反悔追回"
                    )
                else:
                    row["note"] = str(ent.get("last_note") or row.get("note") or "")
            elif not row.get("live_synced_at") and ent.get("last_status"):
                row["status"] = str(ent["last_status"])
                row["status_cn"] = str(ent.get("last_status_cn") or row.get("status_cn") or ent["last_status"])
                if ent.get("last_note"):
                    row["note"] = str(ent["last_note"])
