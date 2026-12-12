"""Automated Daily Pick Tracking Ledger & T+1/T+3/T+5/T+10/T+20 Realized Performance Attribution.

Closes the feedback loop on every official `run_daily_picks` snapshot:
1. Appends deduplicated pick records (by market + date + symbol) to `data/pick_ledger.jsonl`.
2. Settles real next-open (Bar N+1 open) -> T+1 / T+3 / T+5 / T+10 / T+20 net returns after
   realistic round-trip costs (US 20 bps, CN 25 bps), plus MFE, MAE, stop-hit & T1-hit rates.
3. Breaks down attribution by regime, CN dual-track mode (OFFENSE vs DEFENSE), category & tier.
"""

from __future__ import annotations

import copy
import ctypes
import gc
import json
import math
import os
import re
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from backend.holding_lifecycle import classify_asset_track

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
LEDGER_PATH = DATA_DIR / "pick_ledger.jsonl"
PICKS_DIR = DATA_DIR / "daily_picks"
TZ_CN = timezone(timedelta(hours=8))

_LEDGER_LOCK = threading.RLock()
_SETTLE_CACHE: dict[tuple[Any, ...], tuple[float, int, int, str, dict[str, Any]]] = {}
_SETTLE_CACHE_TTL_SEC = 300.0
_SETTLE_DISK_CACHE_SCHEMA = 3

POD_LABELS_CN: dict[str, str] = {
    "CN_FREEZE_SURVIVOR": "冰点缩量活口",
    "CN_LEADER_FIRST_YIN": "主线龙头首阴反包",
    "CN_LOCK_LEFT_PEAK": "缩量锁筹过左峰",
    "CN_20CM_HTF": "20cm强势揉搓突破",
    "CN_ETF_SQUEEZE_FLOW": "ETF波动压缩突破",
    "US_PEAD_AVWAP": "财报超预期AVWAP",
    "US_VCP_PIVOT": "VCP波动收缩突破",
    "US_CONNORS_MR": "极度超卖均值回归",
    "etf_momentum": "宽基/行业ETF动量",
}

CANONICAL_TACTICAL_PODS: dict[str, tuple[str, ...]] = {
    "CN": ("CN_FREEZE_SURVIVOR", "CN_LEADER_FIRST_YIN", "CN_LOCK_LEFT_PEAK", "CN_20CM_HTF"),
    "US": ("US_PEAD_AVWAP", "US_VCP_PIVOT", "US_CONNORS_MR"),
}


def _normalize_regime_state(raw_regime: Any) -> str:
    s = str(raw_regime or "").strip().upper()
    if s == "RISK_ON":
        return "RISK_ON"
    if s in {"RISK_OFF", "DEFENSIVE", "FREEZE"}:
        return "RISK_OFF"
    return "NEUTRAL"


def _disk_settle_cache_path(ledger_path: Path = LEDGER_PATH) -> Path:
    return ledger_path.parent / f".{ledger_path.name}.settle_cache.json"


def _tail_settled_benchmark_bar_sig(csv_path: Path, exclude_intraday_td: str) -> str:
    """O(1) (<0.08ms) tail seek reading the latest closed benchmark bar date+close without loading DataFrame."""
    try:
        if not csv_path.is_file():
            return ""
        with csv_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            fsize = fh.tell()
            if fsize <= 0:
                return ""
            fh.seek(max(0, fsize - 512), os.SEEK_SET)
            tail_txt = fh.read().decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in tail_txt.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if ln[:4].isdigit() and len(ln) >= 10:
                parts = ln.split(",")
                dt_s = parts[0].strip()[:10]
                if exclude_intraday_td and dt_s >= exclude_intraday_td:
                    continue
                c_tok = parts[4].strip() if len(parts) > 4 else ""
                return f"{dt_s}:{c_tok}"
        return ""
    except OSError:
        return ""


def _compute_settled_trading_day_fingerprint(market: str) -> str:
    """Compute sub-millisecond settled trading-day + benchmark EOD bar fingerprint for disk cache validity."""
    mkt = str(market or "CN").strip().upper()
    qroot = _resolve_quant_desk_root()
    if str(qroot) not in sys.path:
        sys.path.insert(0, str(qroot))
    cal_closed_td = ""
    intraday_td = ""
    try:
        from advisor.data_loader import is_cn_trading_day, is_market_live_intraday
        from backend.extended_session import is_us_trading_day
        from zoneinfo import ZoneInfo

        sess = is_market_live_intraday(mkt)
        if sess.get("is_intraday") and sess.get("trade_date"):
            intraday_td = str(sess["trade_date"])[:10]

        now_utc = datetime.now(timezone.utc)
        if mkt == "CN":
            loc_dt = now_utc.astimezone(TZ_CN)
            is_td_fn = is_cn_trading_day
            is_closed_today = is_td_fn(loc_dt.date()) and (loc_dt.hour, loc_dt.minute) >= (15, 5) and not intraday_td
        else:
            loc_dt = now_utc.astimezone(ZoneInfo("America/New_York"))
            is_td_fn = is_us_trading_day
            is_closed_today = is_td_fn(loc_dt.date()) and (loc_dt.hour, loc_dt.minute) >= (16, 5) and not intraday_td

        cur_d = loc_dt.date() if is_closed_today else (loc_dt.date() - timedelta(days=1))
        for _ in range(15):
            if is_td_fn(cur_d):
                cal_closed_td = cur_d.isoformat()
                break
            cur_d -= timedelta(days=1)
    except Exception:
        cal_closed_td = datetime.now(TZ_CN).strftime("%Y-%m-%d")

    bench_sym = "510300.SH" if mkt == "CN" else "SPY"
    hot_bench = DATA_DIR / "live_cache" / mkt / f"{bench_sym}.csv"
    raw_dir = "cn" if mkt == "CN" else "us"
    raw_bench = qroot / "data" / "raw" / raw_dir / f"{bench_sym}.csv"
    hot_sig = _tail_settled_benchmark_bar_sig(hot_bench, intraday_td)
    raw_sig = _tail_settled_benchmark_bar_sig(raw_bench, intraday_td)
    best_bar_sig = max(hot_sig, raw_sig)
    return f"{mkt}|cal:{cal_closed_td}|intra:{intraday_td}|bar:{best_bar_sig}"


def _load_disk_settle_cache(
    ledger_path: Path,
    subkey: str,
    file_sig: tuple[int, int],
    trade_day_fp: str,
) -> dict[str, Any] | None:
    cache_p = _disk_settle_cache_path(ledger_path)
    if not cache_p.is_file():
        return None
    try:
        payload = json.loads(cache_p.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != _SETTLE_DISK_CACHE_SCHEMA:
            return None
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            return None
        ent = entries.get(subkey)
        if not isinstance(ent, dict):
            return None
        if (
            int(ent.get("mtime_ns") or -1) == file_sig[0]
            and int(ent.get("size") or -1) == file_sig[1]
            and str(ent.get("trade_day_fp") or "") == trade_day_fp
            and isinstance(ent.get("result"), dict)
        ):
            return copy.deepcopy(ent["result"])
    except Exception:
        return None
    return None


def _save_disk_settle_cache(
    ledger_path: Path,
    subkey: str,
    file_sig: tuple[int, int],
    trade_day_fp: str,
    result: dict[str, Any],
) -> None:
    try:
        if os.environ.get("SCOUT_NO_CACHE_WRITE") == "1" and ledger_path.resolve() == LEDGER_PATH.resolve():
            return
    except OSError:
        pass
    cache_p = _disk_settle_cache_path(ledger_path)
    try:
        import tempfile

        existing_entries: dict[str, Any] = {}
        if cache_p.is_file():
            try:
                old_obj = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(old_obj, dict) and old_obj.get("schema") == _SETTLE_DISK_CACHE_SCHEMA and isinstance(old_obj.get("entries"), dict):
                    existing_entries = dict(old_obj["entries"])
            except Exception:
                existing_entries = {}
        if len(existing_entries) >= 16 and subkey not in existing_entries:
            first_k = next(iter(existing_entries))
            existing_entries.pop(first_k, None)
        existing_entries[subkey] = {
            "mtime_ns": file_sig[0],
            "size": file_sig[1],
            "trade_day_fp": trade_day_fp,
            "saved_epoch": round(time.time(), 3),
            "result": result,
        }
        out_obj = {"schema": _SETTLE_DISK_CACHE_SCHEMA, "entries": existing_entries}
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_p.name}.", suffix=".tmp", dir=str(cache_p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                tmpf.write(json.dumps(out_obj, ensure_ascii=False))
                tmpf.flush()
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, cache_p)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    except Exception:
        pass


def _resolve_quant_desk_root() -> Path:
    env_p = os.environ.get("QUANT_DESK_ROOT", "").strip()
    if env_p:
        return Path(env_p).resolve()
    bundled = APP_ROOT / "quant-research-desk"
    if (bundled / "advisor").is_dir():
        return bundled
    return APP_ROOT.parent / "quant-research-desk"


def _sf(v: Any) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class PickLedgerCorruptedError(ValueError):
    """Raised when pick_ledger.jsonl contains malformed lines instead of silently dropping them on rewrite."""


def _read_ledger_rows(path: Path = LEDGER_PATH, *, strict: bool = False) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    bad_lines: list[tuple[int, str]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and obj.get("symbol") and obj.get("date"):
                rows.append(obj)
            else:
                bad_lines.append((lineno, s[:120]))
        except Exception:
            bad_lines.append((lineno, s[:120]))
    if bad_lines and strict:
        quarantine = path.with_suffix(path.suffix + ".corrupted.bak")
        try:
            quarantine.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass
        raise PickLedgerCorruptedError(
            f"Pick ledger {path} has {len(bad_lines)} malformed line(s) (first at line {bad_lines[0][0]}); refusing silent overwrite."
        )
    return rows


def _write_ledger_rows(rows: list[dict[str, Any]], path: Path = LEDGER_PATH) -> None:
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    content = "\n".join(lines) + ("\n" if lines else "")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
            tmpf.write(content)
            tmpf.flush()
            os.fsync(tmpf.fileno())
        try:
            os.chmod(tmp_name, 0o644)
        except OSError:
            pass
        os.replace(tmp_name, path)
        _SETTLE_CACHE.clear()
        try:
            dc_p = _disk_settle_cache_path(path)
            if dc_p.exists():
                dc_p.unlink()
        except OSError:
            pass
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _compute_causal_min_signal_date(market: str, gen_at: str) -> str:
    """Return the latest ACTUAL trading day whose open is ALREADY PAST at `gen_at`.

    - Never clamps `signal_bar_date` onto a weekend or statutory holiday.
    - Guarantees strictly causal next-open settlement (`dts > signal_bar_date`):
      * Sunday 2026-12-06 14:00 CN with stale Thursday 12-03 data -> boundary is Friday 2026-12-04 -> fills Monday 12-07 open (NEVER Friday 12-04!).
      * Monday 2026-12-07 08:30 CN (pre-open) with stale Thursday 12-03 data -> boundary is Friday 2026-12-04 -> fills Monday 12-07 open.
      * Monday 2026-12-07 10:00 CN (after 09:25 open) -> boundary is Monday 2026-12-07 -> fills Tuesday 12-08 open.
    """
    mkt = str(market or "").upper()
    if not gen_at:
        return ""
    try:
        from advisor.data_loader import is_cn_trading_day
        from backend.extended_session import is_us_trading_day
        from zoneinfo import ZoneInfo

        raw = str(gen_at).strip()
        if raw.endswith(" UTC+8"):
            gen_dt_cn = datetime.strptime(raw.replace(" UTC+8", "").strip()[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CN)
        else:
            iso = raw.replace("Z", "+00:00")
            parsed_dt = datetime.fromisoformat(iso)
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=TZ_CN)
            gen_dt_cn = parsed_dt.astimezone(TZ_CN)

        if mkt == "CN":
            local_dt = gen_dt_cn
            is_td_fn = is_cn_trading_day
            after_open = (local_dt.hour, local_dt.minute) >= (9, 25)
        else:
            local_dt = gen_dt_cn.astimezone(ZoneInfo("America/New_York"))
            is_td_fn = is_us_trading_day
            after_open = (local_dt.hour, local_dt.minute) >= (9, 30)

        d = local_dt.date()
        if is_td_fn(d) and after_open:
            return d.isoformat()
        # Walk backward to the most recent actual trading day whose open has already occurred
        cur = d - timedelta(days=1)
        for _ in range(15):
            if is_td_fn(cur):
                return cur.isoformat()
            cur -= timedelta(days=1)
        return cur.isoformat()
    except Exception:
        return ""


def _cn_limit_threshold(symbol: str, asset_class: str = "equity") -> float:
    sym_u = str(symbol or "").strip().upper()
    if str(asset_class or "").lower() == "etf" or sym_u.startswith(("51", "15", "56", "58")):
        return 0.197 if sym_u.startswith(("588", "589", "159915", "159949")) else 0.098
    if sym_u.startswith(("300", "301", "688", "689")):
        return 0.197
    if sym_u.endswith(".BJ") or sym_u.startswith(("8", "4", "920")):
        return 0.295
    return 0.098


def _is_cn_close_limit_down_locked(wdf: pd.DataFrame, idx: int, symbol: str, asset_class: str = "equity") -> bool:
    """Check whether CN bar at `idx` cannot be exited at close due to suspension or limit-down lock."""
    if idx < 0 or idx >= len(wdf):
        return True
    row = wdf.iloc[idx]
    if bool(row.get("is_suspended", False)):
        return True
    vol = _sf(row.get("volume")) if "volume" in wdf.columns else 1.0
    if vol is not None and vol <= 0.0:
        return True
    if idx == 0:
        return False
    prev_c = _sf(wdf["close"].iloc[idx - 1])
    c_px = _sf(row.get("close"))
    o_px = _sf(row.get("open"))
    h_px = _sf(row.get("high"))
    l_px = _sf(row.get("low"))
    if prev_c is None or prev_c <= 0 or c_px is None or c_px <= 0:
        return False
    lim_dn = _cn_limit_threshold(symbol, asset_class)
    ret = (c_px / prev_c) - 1.0
    if ret <= -lim_dn:
        # Locked at limit-down if one-price board or bar high never traded above limit-down
        if (o_px is not None and h_px is not None and l_px is not None and abs(o_px - h_px) < 1e-6 and abs(h_px - l_px) < 1e-6 and abs(l_px - c_px) < 1e-6):
            return True
        if h_px is not None and h_px <= prev_c * (1.0 - lim_dn):
            return True
    return False


def record_daily_picks_to_ledger(
    snapshot: dict[str, Any],
    *,
    ledger_path: Path = LEDGER_PATH,
) -> int:
    """Append official top_picks into `pick_ledger.jsonl` with immutable run_id versioning & strict causal boundary."""
    if not isinstance(snapshot, dict):
        return 0
    mkt = str(snapshot.get("market") or "").upper()
    snap_date = str(snapshot.get("date") or "")[:10]
    if mkt not in {"US", "CN"} or not snap_date:
        return 0
    picks = snapshot.get("top_picks") or []
    if not isinstance(picks, list) or not picks:
        return 0

    reg = snapshot.get("regime") or {}
    reg_code = str(reg.get("regime") or "SELECTIVE")
    reg_router = reg.get("regime_router") if isinstance(reg.get("regime_router"), dict) else {}
    reg_state_norm = _normalize_regime_state(
        reg.get("regime_state") or reg_router.get("regime_state") or reg_code
    )
    reg_det = reg.get("details") or {}
    cn_track_mode = reg_det.get("cn_track_mode")
    raw_gen_at = str(snapshot.get("generated_at") or "").strip()
    if raw_gen_at:
        gen_at = raw_gen_at
        causal_min_bar_date = _compute_causal_min_signal_date(mkt, gen_at) or snap_date
    else:
        today_cn = datetime.now(TZ_CN).strftime("%Y-%m-%d")
        gen_at = datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8") if snap_date == today_cn else f"{snap_date} 16:00:00 UTC+8"
        causal_min_bar_date = snap_date

    run_id = str(
        snapshot.get("run_id")
        or snapshot.get("artifact_file")
        or f"{mkt}_{snap_date}_{gen_at.replace(' ', '_').replace(':', '')}"
    )

    new_entries: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for p in picks:
        if not isinstance(p, dict) or not p.get("symbol"):
            continue
        sym = str(p["symbol"]).upper()
        tp = p.get("trade_plan") or {}
        ind = p.get("indicators") or {}
        sz = p.get("sizing") or {}
        sp = p.get("strategy_pod") if isinstance(p.get("strategy_pod"), dict) else {}
        pod_id = str(sp.get("pod_id") or p.get("pod_id") or "").strip()
        raw_pids = sp.get("pod_ids") or ([pod_id] if pod_id else [])
        pod_ids = [str(x).strip() for x in raw_pids if str(x).strip()]
        ec_raw = sp.get("exit_contract") if isinstance(sp.get("exit_contract"), dict) else {}
        default_hold = 4 if pod_id in {"CN_FREEZE_SURVIVOR", "US_CONNORS_MR"} else 7
        raw_hold = ec_raw.get("time_stop_days") if ec_raw.get("time_stop_days") is not None else ec_raw.get("max_hold_days")
        try:
            hold_days = max(1, min(20, int(raw_hold) if raw_hold is not None else default_hold))
        except (TypeError, ValueError):
            hold_days = default_hold
        ec_stop = _sf(ec_raw.get("stop_price"))
        if ec_stop is None:
            ec_stop = _sf(tp.get("stop_loss"))
        ec_target = _sf(ec_raw.get("target_price"))
        if ec_target is None:
            ec_target = _sf(tp.get("target_1")) if _sf(tp.get("target_1")) is not None else _sf(tp.get("target_2"))
        trail_ema_val: int | None = None
        if ec_raw.get("trail_ema") is not None:
            try:
                trail_ema_val = int(ec_raw["trail_ema"])
            except (TypeError, ValueError):
                trail_ema_val = None
        if trail_ema_val is None:
            rule_blob = f"{ec_raw.get('stop_rule', '')} {ec_raw.get('target_rule', '')}"
            m_ema = re.search(r"EMA\s*(\d+)", rule_blob, re.IGNORECASE)
            if m_ema:
                trail_ema_val = int(m_ema.group(1))
        exit_contract = {
            "time_stop_days": hold_days,
            "stop_price": ec_stop,
            "target_price": ec_target,
            "trail_ema": trail_ema_val,
        }
        pos_pct = float(p.get("target_position_pct", p.get("position_pct", 0.0)) or 0.0)
        as_of_d = str(p.get("as_of_date") or snap_date)[:10]
        eff_sig_date = max(as_of_d, causal_min_bar_date) if causal_min_bar_date else as_of_d
        rec = {
            "run_id": run_id,
            "published_at": gen_at,
            "market": mkt,
            "date": snap_date,
            "orig_as_of_date": as_of_d,
            "data_as_of_date": as_of_d,
            "signal_bar_date": eff_sig_date,
            "generated_at": gen_at,
            "symbol": sym,
            "name": str(p.get("name") or sym),
            "asset_class": str(p.get("asset_class") or "equity"),
            "cluster": str(p.get("cluster") or ""),
            "mainline": str(p.get("mainline") or ""),
            "cn_track": str(p.get("cn_track") or ("DEFENSE" if p.get("category") == "hedge" else "OFFENSE")),
            "cn_track_mode": cn_track_mode,
            "signal_track": str(p.get("signal_track") or ""),
            "pod_id": pod_id,
            "pod_ids": pod_ids,
            "osr": _sf(p.get("osr")),
            "regime": reg_code,
            "regime_state": reg_state_norm,
            "regime_score": _sf(reg.get("score")),
            "category": str(p.get("category") or "watch"),
            "conviction_tier": str(p.get("conviction_tier") or "C"),
            "conviction_score": int(p.get("conviction_score") or 0),
            "entry_ref_price": _sf(tp.get("price")),
            "stop_loss": _sf(tp.get("stop_loss")),
            "target_1": _sf(tp.get("target_1")),
            "target_2": _sf(tp.get("target_2")),
            "exit_contract": exit_contract,
            "net_rr": _sf(p.get("net_reward_risk")),
            "target_position_pct": round(pos_pct, 1),
            "executable_shares": int(sz.get("shares") or 0),
            "sector_crowding_pct": _sf(p.get("sector_crowding_pct")),
            "vol_heat_20_120": _sf(ind.get("vol_heat_20_120")),
            "playbooks": list(p.get("short_playbooks") or []),
            "supersedes_run_id": None,
        }
        new_entries[(mkt, snap_date, sym, run_id)] = rec

    if not new_entries:
        return 0

    with _LEDGER_LOCK:
        existing = _read_ledger_rows(ledger_path, strict=True)
        by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        latest_run_by_sym_day: dict[tuple[str, str, str], str] = {}
        for r in existing:
            r_mkt = str(r.get("market") or "").upper()
            r_dt = str(r.get("date") or "")[:10]
            r_sym = str(r.get("symbol") or "").upper()
            r_run = str(r.get("run_id") or r.get("generated_at") or f"{r_mkt}_{r_dt}")
            by_key[(r_mkt, r_dt, r_sym, r_run)] = r
            latest_run_by_sym_day[(r_mkt, r_dt, r_sym)] = r_run

        for k, rec in new_entries.items():
            prev_run = latest_run_by_sym_day.get((k[0], k[1], k[2]))
            if prev_run and prev_run != k[3]:
                rec["supersedes_run_id"] = prev_run
            by_key[k] = rec

        ordered = sorted(
            by_key.values(),
            key=lambda x: (
                str(x.get("date") or ""),
                str(x.get("market") or ""),
                str(x.get("symbol") or ""),
                str(x.get("published_at") or x.get("generated_at") or ""),
            ),
        )
        _write_ledger_rows(ordered, ledger_path)
    return len(new_entries)


def bootstrap_ledger_from_snapshots(
    market: str | None = None,
    *,
    picks_dir: Path = PICKS_DIR,
    ledger_path: Path = LEDGER_PATH,
) -> int:
    """Backfill ledger once from existing `data/daily_picks/{MKT}_YYYY-MM-DD.json` snapshots."""
    if not picks_dir.is_dir():
        return 0
    added = 0
    mkts = [market.upper()] if market and market.upper() in {"US", "CN"} else ["CN", "US"]
    for m in mkts:
        for p in sorted(picks_dir.glob(f"{m}_????-??-??.json")):
            try:
                snap = json.loads(p.read_text(encoding="utf-8"))
                added += record_daily_picks_to_ledger(snap, ledger_path=ledger_path)
            except Exception:
                continue
    return added


def _load_symbol_frame(
    market: str,
    symbol: str,
    frames: dict[str, pd.DataFrame] | None = None,
    *,
    meta_map: dict[str, Any] | None = None,
    live_sess: dict[str, Any] | None = None,
) -> pd.DataFrame | None:
    if frames and symbol in frames:
        return frames[symbol]
    qroot = _resolve_quant_desk_root()
    if str(qroot) not in sys.path:
        sys.path.insert(0, str(qroot))
    try:
        from advisor.data_loader import (
            _merge_incremental,
            _read_live_cache,
            _read_local_ohlcv,
            get_cn_universe_meta,
            get_us_universe_meta,
            is_market_live_intraday,
        )

        meta = (
            meta_map
            if meta_map is not None
            else (
                get_cn_universe_meta(include_delisted=True, include_watchlist=True)
                if market == "CN"
                else get_us_universe_meta(include_watchlist=True)
            )
        )
        info = meta.get(symbol) or {}
        df = pd.DataFrame()
        csv_p = info.get("csv_path")
        if csv_p and Path(csv_p).exists():
            df = _read_local_ohlcv(Path(csv_p), market, symbol)
        hot = _read_live_cache(market, symbol)
        if not hot.empty:
            df = _merge_incremental(df, hot, market=market) if not df.empty else hot
        # Never settle pick ledger close returns using an unclosed intraday bar
        if not df.empty and "date_str" in df.columns:
            try:
                sess = live_sess if live_sess is not None else is_market_live_intraday(market)
                if sess.get("is_intraday") and sess.get("trade_date"):
                    td = str(sess["trade_date"])[:10]
                    df = df[df["date_str"].astype(str).str[:10] < td].reset_index(drop=True)
            except Exception:
                pass
        return df if not df.empty else None
    except Exception:
        return None


def _summarize_group(settled: list[dict[str, Any]]) -> dict[str, Any]:
    def _stat(key: str, excess_key: str | None = None) -> dict[str, Any]:
        vals = [float(x[key]) for x in settled if x.get(key) is not None and math.isfinite(float(x[key]))]
        ex_vals = (
            [float(x[excess_key]) for x in settled if x.get(excess_key) is not None and math.isfinite(float(x[excess_key]))]
            if excess_key
            else []
        )
        if not vals:
            return {
                "count": 0,
                "win_rate_pct": None,
                "mean_pct": None,
                "median_pct": None,
                "profit_factor": None,
                "pf_status": "EMPTY",
                "mean_excess_pct": None,
            }
        arr = np.asarray(vals, dtype=float)
        pos = float(arr[arr > 0].sum())
        neg = float(abs(arr[arr < 0].sum()))
        if pos <= 1e-9 and neg <= 1e-9:
            pf: float | None = None
            pf_status = "ALL_ZERO"
        elif neg <= 1e-9:
            pf = None
            pf_status = "NO_LOSSES"
        else:
            pf = round(pos / neg, 2)
            pf_status = "FINITE"
        return {
            "count": int(len(arr)),
            "win_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1),
            "mean_pct": round(float(np.mean(arr)), 2),
            "median_pct": round(float(np.median(arr)), 2),
            "profit_factor": pf,
            "pf_status": pf_status,
            "mean_excess_pct": round(float(np.mean(ex_vals)), 2) if ex_vals else None,
        }

    stop_vals = [bool(x["stop_hit"]) for x in settled if x.get("stop_hit") is not None]
    t1_vals = [bool(x["t1_hit"]) for x in settled if x.get("t1_hit") is not None]
    return {
        "total_picks": len(settled),
        "t1": _stat("ret_1d_pct", "excess_ret_1d_pct"),
        "t3": _stat("ret_3d_pct", "excess_ret_3d_pct"),
        "t5": _stat("ret_5d_pct", "excess_ret_5d_pct"),
        "t10": _stat("ret_10d_pct", "excess_ret_10d_pct"),
        "t20": _stat("ret_20d_pct", "excess_ret_20d_pct"),
        "stop_hit_rate_pct": round(float(np.mean(stop_vals) * 100.0), 1) if stop_vals else None,
        "t1_hit_rate_pct": round(float(np.mean(t1_vals) * 100.0), 1) if t1_vals else None,
    }


def _compute_row_roundtrip_cost_pct(
    market: str,
    entry_px: float,
    exit_px: float,
    *,
    shares: int = 0,
    is_etf: bool = False,
) -> tuple[float, float]:
    """Compute exact round-trip cost (% of entry notional, total currency cost) matching desk.backtester._calc_side_cost."""
    qroot = str(_resolve_quant_desk_root())
    if qroot not in sys.path:
        sys.path.insert(0, qroot)
    from desk.backtester import _calc_side_cost

    mkt_t = "US" if market.upper() == "US" else "CN"
    if shares and shares > 0:
        entry_notional = float(shares) * entry_px
        exit_notional = float(shares) * exit_px
    else:
        # Standard reference lot when executable_shares == 0: 100 shares (min ¥1,000) for CN, $1,000 for US
        ref_qty = max(100.0, math.ceil(1000.0 / max(entry_px, 0.01) / 100.0) * 100.0) if mkt_t == "CN" else (1000.0 / max(entry_px, 0.01))
        entry_notional = ref_qty * entry_px
        exit_notional = ref_qty * exit_px
    c_buy = _calc_side_cost(mkt_t, entry_notional, is_sell=False, is_etf=is_etf)  # type: ignore[arg-type]
    c_sell = _calc_side_cost(mkt_t, exit_notional, is_sell=True, is_etf=is_etf)  # type: ignore[arg-type]
    total_c = c_buy + c_sell
    pct = (total_c / entry_notional) * 100.0 if entry_notional > 0 else 0.0
    return pct, total_c


def _walk_forward_cn_time_or_lock_exit(
    *,
    wdf: pd.DataFrame,
    start_abs_i: int,
    ei: int,
    ep: float,
    symbol: str,
    asset_class: str,
    shares: int,
    is_etf: bool,
    stop_s: float | None,
) -> tuple[float | None, str, int]:
    cur_scan = start_abs_i + 1
    fill_i: int | None = None
    while cur_scan < len(wdf):
        if not _is_cn_close_limit_down_locked(wdf, cur_scan, symbol, asset_class):
            fill_i = cur_scan
            break
        cur_scan += 1
    if fill_i is None:
        return None, "LOCKED_LIMIT_DOWN", max(0, len(wdf) - 1 - ei)
    fill_bar = wdf.iloc[fill_i]
    if stop_s is not None:
        o_fill = _sf(fill_bar.get("open")) or _sf(fill_bar.get("close"))
        l_fill = _sf(fill_bar.get("low"))
        if o_fill and l_fill is not None and l_fill <= stop_s:
            px_out = min(o_fill, stop_s)
            cost_pct, _ = _compute_row_roundtrip_cost_pct("CN", ep, px_out, shares=shares, is_etf=is_etf)
            return round((px_out / ep - 1.0) * 100.0 - cost_pct, 2), "STOP_HIT", fill_i - ei
    c_fill = _sf(fill_bar.get("close"))
    if c_fill and c_fill > 0:
        cost_pct, _ = _compute_row_roundtrip_cost_pct("CN", ep, c_fill, shares=shares, is_etf=is_etf)
        return round((c_fill / ep - 1.0) * 100.0 - cost_pct, 2), "TIME_STOP", fill_i - ei
    return None, "LOCKED_LIMIT_DOWN", fill_i - ei


def _settle_row_exit_contract(
    *,
    market: str,
    symbol: str,
    asset_class: str,
    row_in: dict[str, Any],
    wdf: pd.DataFrame,
    ei: int,
    ep: float,
    qfq_scale: float,
    shares: int,
    is_etf: bool,
) -> tuple[float | None, str, int]:
    """Causally settle `ExitContract` respecting A-share T+1 lock, gap-down open slippage & limit-down board locks."""
    mkt = market.upper()
    pod_id = str(row_in.get("pod_id") or "").strip()
    ec = row_in.get("exit_contract") if isinstance(row_in.get("exit_contract"), dict) else {}
    default_h = 4 if pod_id in {"CN_FREEZE_SURVIVOR", "US_CONNORS_MR"} else 7
    raw_h = ec.get("time_stop_days") if ec.get("time_stop_days") is not None else ec.get("max_hold_days")
    try:
        hold_cap = max(1, min(20, int(raw_h) if raw_h is not None else default_h))
    except (TypeError, ValueError):
        hold_cap = default_h

    raw_stop = _sf(ec.get("stop_price"))
    if raw_stop is None:
        raw_stop = _sf(row_in.get("stop_loss"))
    raw_target = _sf(ec.get("target_price"))
    if raw_target is None:
        raw_target = _sf(row_in.get("target_1")) if _sf(row_in.get("target_1")) is not None else _sf(row_in.get("target_2"))

    stop_s = (raw_stop * qfq_scale) if (raw_stop is not None and raw_stop > 0) else None
    target_s = (raw_target * qfq_scale) if (raw_target is not None and raw_target > 0) else None

    track_info = classify_asset_track(symbol, mkt, {"asset_class": asset_class})
    is_t0_sellable = bool(mkt == "US" or track_info["is_intraday_t0"])
    min_exit_k = 0 if is_t0_sellable else 1

    total_bars_from_entry = len(wdf) - ei
    max_k_available = total_bars_from_entry - 1
    if max_k_available < min_exit_k:
        return None, "OPEN_TRACKING", max(0, max_k_available)

    lim_dn = _cn_limit_threshold(symbol, asset_class) if mkt == "CN" else 0.0

    for k in range(min_exit_k, min(max_k_available, hold_cap) + 1):
        abs_i = ei + k
        bar_k = wdf.iloc[abs_i]
        if mkt == "CN":
            if bool(bar_k.get("is_suspended", False)):
                if k == hold_cap:
                    return _walk_forward_cn_time_or_lock_exit(
                        wdf=wdf,
                        start_abs_i=abs_i,
                        ei=ei,
                        ep=ep,
                        symbol=symbol,
                        asset_class=asset_class,
                        shares=shares,
                        is_etf=is_etf,
                        stop_s=stop_s,
                    )
                continue
            vol_k = _sf(bar_k.get("volume")) if "volume" in wdf.columns else 1.0
            if vol_k is not None and vol_k <= 0.0:
                if k == hold_cap:
                    return _walk_forward_cn_time_or_lock_exit(
                        wdf=wdf,
                        start_abs_i=abs_i,
                        ei=ei,
                        ep=ep,
                        symbol=symbol,
                        asset_class=asset_class,
                        shares=shares,
                        is_etf=is_etf,
                        stop_s=stop_s,
                    )
                continue
            if abs_i > 0:
                prev_c_k = _sf(wdf["close"].iloc[abs_i - 1])
                h_check = _sf(bar_k.get("high"))
                if prev_c_k and prev_c_k > 0 and h_check is not None and h_check <= prev_c_k * (1.0 - lim_dn):
                    if k == hold_cap or k == max_k_available:
                        return _walk_forward_cn_time_or_lock_exit(
                            wdf=wdf,
                            start_abs_i=abs_i,
                            ei=ei,
                            ep=ep,
                            symbol=symbol,
                            asset_class=asset_class,
                            shares=shares,
                            is_etf=is_etf,
                            stop_s=stop_s,
                        )
                    continue

        open_k = ep if k == 0 else (_sf(bar_k.get("open")) or _sf(bar_k.get("close")) or ep)
        low_k = _sf(bar_k.get("low"))
        high_k = _sf(bar_k.get("high"))

        if stop_s is not None and low_k is not None and low_k <= stop_s:
            fill_px = min(open_k, stop_s)
            cost_pct, _ = _compute_row_roundtrip_cost_pct(mkt, ep, fill_px, shares=shares, is_etf=is_etf)
            return round((fill_px / ep - 1.0) * 100.0 - cost_pct, 2), "STOP_HIT", k

        if target_s is not None and high_k is not None and high_k >= target_s:
            fill_px = max(open_k, target_s)
            cost_pct, _ = _compute_row_roundtrip_cost_pct(mkt, ep, fill_px, shares=shares, is_etf=is_etf)
            return round((fill_px / ep - 1.0) * 100.0 - cost_pct, 2), "TARGET_HIT", k

        if k == hold_cap:
            if mkt == "CN" and _is_cn_close_limit_down_locked(wdf, abs_i, symbol, asset_class):
                return _walk_forward_cn_time_or_lock_exit(
                    wdf=wdf,
                    start_abs_i=abs_i,
                    ei=ei,
                    ep=ep,
                    symbol=symbol,
                    asset_class=asset_class,
                    shares=shares,
                    is_etf=is_etf,
                    stop_s=None,
                )
            close_k = _sf(bar_k.get("close"))
            if close_k and close_k > 0:
                cost_pct, _ = _compute_row_roundtrip_cost_pct(mkt, ep, close_k, shares=shares, is_etf=is_etf)
                return round((close_k / ep - 1.0) * 100.0 - cost_pct, 2), "TIME_STOP", hold_cap
            return None, "OPEN_TRACKING", hold_cap

    return None, "OPEN_TRACKING", max(0, max_k_available)


def _resolve_settled_pod_return(row: Mapping[str, Any]) -> float | None:
    c_ret = _sf(row.get("contract_ret_pct"))
    c_rsn = str(row.get("contract_exit_reason") or "").upper()
    if c_ret is not None and c_rsn in {"STOP_HIT", "TARGET_HIT", "TIME_STOP"}:
        return c_ret
    r5 = _sf(row.get("ret_5d_pct"))
    if r5 is not None:
        return r5
    r3 = _sf(row.get("ret_3d_pct"))
    if r3 is not None:
        return r3
    return None


def _horizon_win_pf(rows: list[dict[str, Any]], key: str, *, require_closed_contract: bool = False) -> dict[str, Any]:
    vals: list[float] = []
    for r in rows:
        if require_closed_contract and str(r.get("contract_exit_reason") or "").upper() not in {"STOP_HIT", "TARGET_HIT", "TIME_STOP"}:
            continue
        v = _sf(r.get(key))
        if v is not None:
            vals.append(v)
    if not vals:
        return {"count": 0, "win_rate_pct": None, "mean_pct": None, "profit_factor": None}
    arr = np.asarray(vals, dtype=float)
    pos = float(arr[arr > 0].sum())
    neg = float(abs(arr[arr < 0].sum()))
    pf = round(pos / neg, 2) if neg > 1e-9 else (None if pos <= 1e-9 else 9.99)
    return {
        "count": int(len(arr)),
        "win_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1),
        "mean_pct": round(float(np.mean(arr)), 2),
        "profit_factor": pf,
    }


def _compute_bayesian_quota_metrics(
    in_samples: list[float],
    cross_samples: list[float] | None = None,
) -> dict[str, Any]:
    """Compute Beta(4.16, 3.84) + PF(5.0/4.0) posterior attribution, streaks & dynamic seat quota."""
    alpha0 = 4.16  # N0 = 8.0, p0 = 0.52
    beta0 = 3.84
    g0 = 5.0       # PF0 = 1.25
    l0 = 4.0

    n_in = len(in_samples)
    w_in = sum(1.0 for x in in_samples if x > 0.0)
    g_in = sum(x for x in in_samples if x > 0.0)
    l_in = sum(abs(x) for x in in_samples if x < 0.0)

    if n_in < 8 and cross_samples:
        n_cr = float(len(cross_samples))
        w_cr = sum(1.0 for x in cross_samples if x > 0.0)
        g_cr = sum(x for x in cross_samples if x > 0.0)
        l_cr = sum(abs(x) for x in cross_samples if x < 0.0)
        w_eff = w_in + 0.35 * w_cr
        n_eff = float(n_in) + 0.35 * n_cr
        g_eff = g_in + 0.35 * g_cr
        l_eff = l_in + 0.35 * l_cr
    else:
        w_eff = w_in
        n_eff = float(n_in)
        g_eff = g_in
        l_eff = l_in

    p_post = (alpha0 + w_eff) / (alpha0 + beta0 + n_eff)
    pf_post = (g0 + g_eff) / max(1e-9, l0 + l_eff)

    win_streak = 0
    loss_streak = 0
    for ret_v in reversed(in_samples):
        if ret_v > 0.0:
            if loss_streak > 0:
                break
            win_streak += 1
        elif ret_v < 0.0:
            if win_streak > 0:
                break
            loss_streak += 1
        else:
            break

    if n_in < 3:
        quota_action = "PRIOR_NEUTRAL"
        min_seats = 1
        max_seats = 2
        a_tier_82_exception_seats = 0
        score_tilt = 0.0
    elif loss_streak >= 4 or (n_in >= 5 and p_post < 0.38 and pf_post < 0.85):
        quota_action = "COOLDOWN_0"
        min_seats = 0
        max_seats = 0
        a_tier_82_exception_seats = 1 if loss_streak == 4 else 0
        score_tilt = -6.0
    elif loss_streak == 3 or (n_in >= 4 and (p_post < 0.44 or pf_post < 0.95)):
        quota_action = "SHRUNK"
        min_seats = 0
        max_seats = 1
        a_tier_82_exception_seats = 0
        score_tilt = -3.5
    elif win_streak >= 3 or (n_in >= 5 and p_post >= 0.58 and pf_post >= 1.45):
        quota_action = "EXPANDED"
        min_seats = 2
        max_seats = 3
        a_tier_82_exception_seats = 0
        score_tilt = 4.0
    else:
        quota_action = "BASELINE_ACTIVE"
        min_seats = 1
        max_seats = 2
        a_tier_82_exception_seats = 0
        score_tilt = 0.0

    raw_wr = round((w_in / float(n_in)) * 100.0, 1) if n_in > 0 else None
    return {
        "settled_count": n_in,
        "effective_sample_n": round(n_eff, 2),
        "raw_win_rate_pct": raw_wr,
        "posterior_win_rate": round(p_post, 4),
        "posterior_win_rate_pct": round(p_post * 100.0, 1),
        "posterior_pf": round(pf_post, 2),
        "win_streak": win_streak,
        "loss_streak": loss_streak,
        "quota_action": quota_action,
        "min_seats": min_seats,
        "max_seats": max_seats,
        "a_tier_82_exception_seats": a_tier_82_exception_seats,
        "score_tilt": score_tilt,
    }


def compute_pod_rolling_attribution(
    settled_rows: Iterable[dict[str, Any]],
    *,
    market: str = "CN",
    rolling_window: int = 30,
) -> dict[str, Any]:
    """Compute per-Pod & per-(Pod, RegimeState) rolling Bayesian attribution & seat quotas."""
    mkt = "US" if str(market or "CN").strip().upper() == "US" else "CN"
    win = max(5, int(rolling_window))
    mkt_rows = [
        r for r in settled_rows
        if isinstance(r, dict) and str(r.get("market") or mkt).strip().upper() == mkt
    ]
    mkt_rows.sort(
        key=lambda x: (
            str(x.get("entry_date") or x.get("date") or ""),
            str(x.get("symbol") or ""),
            str(x.get("published_at") or x.get("generated_at") or ""),
        )
    )

    rows_by_pod: dict[str, list[dict[str, Any]]] = {}
    for r in mkt_rows:
        pid = str(r.get("pod_id") or "").strip()
        if not pid and isinstance(r.get("pod_ids"), list) and r["pod_ids"]:
            pid = str(r["pod_ids"][0] or "").strip()
        if not pid:
            continue
        rows_by_pod.setdefault(pid, []).append(r)

    ordered_pids: list[str] = list(CANONICAL_TACTICAL_PODS[mkt])
    for obs_p in rows_by_pod:
        if obs_p not in ordered_pids:
            ordered_pids.append(obs_p)

    by_pod: dict[str, dict[str, Any]] = {}
    by_pod_regime: dict[str, dict[str, dict[str, Any]]] = {}

    for pid in ordered_pids:
        p_rows = rows_by_pod.get(pid, [])
        p_settled_pairs: list[tuple[str, float, dict[str, Any]]] = []
        for r in p_rows:
            reg_s = _normalize_regime_state(r.get("regime_state") or r.get("regime"))
            ret_v = _resolve_settled_pod_return(r)
            if ret_v is not None:
                p_settled_pairs.append((reg_s, ret_v, r))

        recent_all_pairs = p_settled_pairs[-win:]
        recent_all_rets = [rv for _, rv, _ in recent_all_pairs]
        recent_all_rows = [rw for _, _, rw in recent_all_pairs]
        overall_m = _compute_bayesian_quota_metrics(recent_all_rets, cross_samples=None)
        if p_rows or overall_m["settled_count"] > 0 or pid in CANONICAL_TACTICAL_PODS[mkt]:
            by_pod[pid] = {
                "pod_id": pid,
                "pod_label": POD_LABELS_CN.get(pid, pid),
                "total_records": len(p_rows),
                **overall_m,
                "t3": _horizon_win_pf(recent_all_rows or p_rows[-win:], "ret_3d_pct"),
                "t5": _horizon_win_pf(recent_all_rows or p_rows[-win:], "ret_5d_pct"),
                "contract": _horizon_win_pf(
                    recent_all_rows or p_rows[-win:],
                    "contract_ret_pct",
                    require_closed_contract=True,
                ),
            }

        reg_map: dict[str, dict[str, Any]] = {}
        for reg_target in ("RISK_ON", "NEUTRAL", "RISK_OFF"):
            in_reg_rets = [rv for rg, rv, _ in p_settled_pairs if rg == reg_target][-win:]
            cross_reg_rets = [rv for rg, rv, _ in p_settled_pairs if rg != reg_target][-win:]
            reg_m = _compute_bayesian_quota_metrics(in_reg_rets, cross_samples=cross_reg_rets)
            reg_map[reg_target] = {
                "pod_id": pid,
                "pod_label": POD_LABELS_CN.get(pid, pid),
                "regime_state": reg_target,
                **reg_m,
            }
        by_pod_regime[pid] = reg_map

    return {
        "market": mkt,
        "rolling_window": win,
        "by_pod": by_pod,
        "by_pod_regime": by_pod_regime,
    }


def get_pod_dynamic_quotas(
    market: str,
    regime_state: str,
    *,
    ledger_path: Path = LEDGER_PATH,
    frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fast (<2ms disk-fingerprint cached) lookup of dynamic tactical Pod seat quotas for `(market, regime_state)`."""
    mkt = "US" if str(market or "CN").strip().upper() == "US" else "CN"
    reg_norm = _normalize_regime_state(regime_state)
    settled = settle_pick_ledger(mkt, frames=frames, ledger_path=ledger_path)
    by_pod_reg = settled.get("by_pod_regime")
    if not isinstance(by_pod_reg, dict) or not by_pod_reg:
        by_pod_reg = compute_pod_rolling_attribution([], market=mkt)["by_pod_regime"]

    quotas: dict[str, dict[str, Any]] = {}
    for pid, reg_dict in by_pod_reg.items():
        if isinstance(reg_dict, dict) and isinstance(reg_dict.get(reg_norm), dict):
            quotas[str(pid)] = dict(reg_dict[reg_norm])
    for c_pid in CANONICAL_TACTICAL_PODS[mkt]:
        if c_pid not in quotas:
            base_m = _compute_bayesian_quota_metrics([])
            quotas[c_pid] = {
                "pod_id": c_pid,
                "pod_label": POD_LABELS_CN.get(c_pid, c_pid),
                "regime_state": reg_norm,
                **base_m,
            }
    return quotas


def settle_pick_ledger(
    market: str = "CN",
    *,
    frames: dict[str, pd.DataFrame] | None = None,
    ledger_path: Path = LEDGER_PATH,
    only_allocated: bool = False,
    selection_mode: str = "first",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Settle realized T+1/T+3/T+5/T+10/T+20 net returns & attribution (default: first executable call per day/symbol)."""
    mkt = market.upper()
    cache_key: tuple[Any, ...] | None = None
    disk_subkey = f"{mkt}|{int(bool(only_allocated))}|{selection_mode}|{run_id or ''}"
    file_sig: tuple[int, int] | None = None
    trade_day_fp = ""
    if frames is None:
        try:
            if ledger_path.is_file() and os.access(ledger_path, os.R_OK):
                st = ledger_path.stat()
                file_sig = (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            file_sig = None
        if file_sig is not None:
            trade_day_fp = _compute_settled_trading_day_fingerprint(mkt)
            cache_key = (mkt, str(ledger_path.resolve()), bool(only_allocated), str(selection_mode), str(run_id or ""))
            now_m = time.monotonic()
            with _LEDGER_LOCK:
                hit = _SETTLE_CACHE.get(cache_key)
                if (
                    hit
                    and hit[1] == file_sig[0]
                    and hit[2] == file_sig[1]
                    and hit[3] == trade_day_fp
                    and (now_m - hit[0]) < _SETTLE_CACHE_TTL_SEC
                ):
                    return copy.deepcopy(hit[4])
                disk_hit = _load_disk_settle_cache(ledger_path, disk_subkey, file_sig, trade_day_fp)
                if disk_hit is not None:
                    _SETTLE_CACHE[cache_key] = (now_m, file_sig[0], file_sig[1], trade_day_fp, copy.deepcopy(disk_hit))
                    return disk_hit
    try:
        with _LEDGER_LOCK:
            raw_rows = [r for r in _read_ledger_rows(ledger_path) if str(r.get("market") or "").upper() == mkt]
    except PermissionError as exc:
        return {
            "ok": False,
            "market": mkt,
            "error": f"台账文件权限不足，无法读取 {ledger_path.name}: {exc}",
            "selection_mode": selection_mode,
            "total_raw_rows": 0,
            "total_records": 0,
            "unique_signal_dates": 0,
            "unique_symbol_days": 0,
            "censored_count": 0,
            "summary": _summarize_group([]),
            "by_regime": {},
            "by_track": {},
            "by_category": {},
            "by_pod": {},
            "by_pod_regime": {},
            "recent_records": [],
        }
    total_raw_rows = len(raw_rows)
    rows = list(raw_rows)
    if run_id:
        rows = [r for r in rows if str(r.get("run_id") or "") == str(run_id)]
    elif selection_mode in {"first", "latest"}:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in rows:
            gk = (str(r.get("date") or "")[:10], str(r.get("symbol") or "").upper())
            grouped.setdefault(gk, []).append(r)
        picked: list[dict[str, Any]] = []
        for grp in grouped.values():
            grp.sort(key=lambda x: str(x.get("published_at") or x.get("generated_at") or ""))
            chosen = dict(grp[0] if selection_mode == "first" else grp[-1])
            if selection_mode == "first" and len(grp) > 1 and not str(chosen.get("pod_id") or "").strip():
                for newer in reversed(grp[1:]):
                    n_pid = str(newer.get("pod_id") or "").strip()
                    if n_pid:
                        chosen["pod_id"] = n_pid
                        if newer.get("pod_ids"):
                            chosen["pod_ids"] = list(newer["pod_ids"])
                        if not chosen.get("signal_track") and newer.get("signal_track"):
                            chosen["signal_track"] = newer["signal_track"]
                        if chosen.get("osr") is None and newer.get("osr") is not None:
                            chosen["osr"] = newer["osr"]
                        if not isinstance(chosen.get("exit_contract"), dict) and isinstance(newer.get("exit_contract"), dict):
                            chosen["exit_contract"] = dict(newer["exit_contract"])
                        break
            picked.append(chosen)
        rows = picked
    if only_allocated:
        rows = [r for r in rows if float(r.get("target_position_pct") or 0.0) > 0.0]

    cost_rt_pct = 0.25 if mkt == "CN" else 0.20
    frame_cache: dict[str, pd.DataFrame | None] = {}
    hoisted_meta: dict[str, Any] | None = None
    hoisted_sess: dict[str, Any] | None = None
    if frames is None:
        qroot = _resolve_quant_desk_root()
        if str(qroot) not in sys.path:
            sys.path.insert(0, str(qroot))
        try:
            from advisor.data_loader import (
                get_cn_universe_meta,
                get_us_universe_meta,
                is_market_live_intraday,
            )

            hoisted_meta = (
                get_cn_universe_meta(include_delisted=True, include_watchlist=True)
                if mkt == "CN"
                else get_us_universe_meta(include_watchlist=True)
            )
            hoisted_sess = is_market_live_intraday(mkt)
        except Exception:
            hoisted_meta = None
            hoisted_sess = None
    bench_sym = "510300.SH" if mkt == "CN" else "SPY"
    bench_df = (
        frames.get(bench_sym)
        if (frames is not None and bench_sym in frames)
        else (_load_symbol_frame(mkt, bench_sym, frames=frames, meta_map=hoisted_meta, live_sess=hoisted_sess) if frames is None else None)
    )
    bench_open_map: dict[str, float] = {}
    bench_close_map: dict[str, float] = {}
    if bench_df is not None and not bench_df.empty and "date_str" in bench_df.columns:
        bdf = bench_df.drop_duplicates("date_str", keep="last")
        for _, brow in bdf.iterrows():
            bd = str(brow["date_str"])[:10]
            bo = _sf(brow.get("open"))
            bc = _sf(brow.get("close"))
            if bo and bo > 0:
                bench_open_map[bd] = bo
            if bc and bc > 0:
                bench_close_map[bd] = bc

    settled_rows: list[dict[str, Any]] = []

    for r in rows:
        sym = str(r["symbol"]).upper()
        ac = str(r.get("asset_class") or "equity")
        if sym not in frame_cache:
            frame_cache[sym] = _load_symbol_frame(mkt, sym, frames=frames, meta_map=hoisted_meta, live_sess=hoisted_sess)
        df = frame_cache[sym]
        stored_sig_date = str(r.get("signal_bar_date") or r.get("date") or "")[:10]
        gen_floor = _compute_causal_min_signal_date(mkt, str(r.get("generated_at") or ""))
        data_as_of = str(r.get("data_as_of_date") or r.get("orig_as_of_date") or stored_sig_date)[:10]
        sig_date = max(stored_sig_date, data_as_of, gen_floor) if gen_floor else max(stored_sig_date, data_as_of)

        rec_out = dict(r)
        rec_out["signal_bar_date"] = sig_date
        rec_out["pod_id"] = str(r.get("pod_id") or "").strip()
        rec_out["regime_state"] = _normalize_regime_state(r.get("regime_state") or r.get("regime"))
        rec_out.update(
            {
                "entry_date": None,
                "entry_open": None,
                "latest_date": None,
                "latest_close": None,
                "bars_elapsed": 0,
                "ret_1d_pct": None,
                "ret_3d_pct": None,
                "ret_5d_pct": None,
                "ret_10d_pct": None,
                "ret_20d_pct": None,
                "mtm_ret_1d_pct": None,
                "mtm_ret_3d_pct": None,
                "mtm_ret_5d_pct": None,
                "mtm_ret_10d_pct": None,
                "mtm_ret_20d_pct": None,
                "realizable_ret_1d_pct": None,
                "realizable_ret_3d_pct": None,
                "realizable_ret_5d_pct": None,
                "realizable_ret_10d_pct": None,
                "realizable_ret_20d_pct": None,
                "exit_status_1d": None,
                "exit_status_20d": None,
                "exit_status": "PENDING_ENTRY",
                "excess_ret_1d_pct": None,
                "excess_ret_3d_pct": None,
                "excess_ret_5d_pct": None,
                "excess_ret_10d_pct": None,
                "excess_ret_20d_pct": None,
                "ret_latest_pct": None,
                "mfe_pct": None,
                "mae_pct": None,
                "stop_hit": None,
                "t1_hit": None,
                "intraday_order_unknown": False,
                "contract_ret_pct": None,
                "contract_exit_reason": "PENDING_ENTRY",
                "contract_hold_days": None,
                "status": "PENDING_ENTRY",
            }
        )
        if df is not None and not df.empty and "date_str" in df.columns:
            wdf = df.drop_duplicates("date_str", keep="last").sort_values("date_str").reset_index(drop=True)
            dts = wdf["date_str"].astype(str).str[:10].to_numpy()
            # Strictly causal next trading bar strictly after max(data_as_of, generated_at boundary)
            after = np.where(dts > sig_date)[0]
            if len(after) > 0:
                ei = int(after[0])
                ep = _sf(wdf["open"].iloc[ei])
                ev_vol = _sf(wdf["volume"].iloc[ei]) if "volume" in wdf.columns else 1.0
                prev_c = _sf(wdf["close"].iloc[ei - 1]) if ei > 0 else None
                lim_up = _cn_limit_threshold(sym, ac)
                # Strictly anti-lookahead open check: NEVER uses future intraday low/high/close!
                cn_unfillable = (
                    mkt == "CN"
                    and (
                        bool(wdf.iloc[ei].get("is_suspended", False))
                        or (ev_vol is not None and ev_vol <= 0.0)
                        or (
                            ep is not None
                            and prev_c is not None
                            and prev_c > 0
                            and (ep / prev_c - 1.0) >= lim_up
                        )
                    )
                )
                if cn_unfillable:
                    rec_out["status"] = "UNFILLABLE_ENTRY"
                    rec_out["exit_status"] = "UNFILLABLE_ENTRY"
                    rec_out["contract_exit_reason"] = "UNFILLABLE_ENTRY"
                elif ep and ep > 0:
                    entry_dt_str = str(dts[ei])
                    rec_out["entry_date"] = entry_dt_str
                    rec_out["entry_open"] = round(ep, 3)
                    rem = wdf.iloc[ei:]
                    bars = len(rem)
                    rec_out["bars_elapsed"] = bars
                    rec_out["latest_date"] = str(dts[-1])
                    lc = _sf(rem["close"].iloc[-1])
                    is_etf_r = str(ac or "equity").lower() == "etf"
                    sh_r = int(r.get("executable_shares") or 0)
                    row_cost_pct_flat, _ = _compute_row_roundtrip_cost_pct(mkt, ep, ep, shares=sh_r, is_etf=is_etf_r)
                    rec_out["effective_cost_bps"] = round(row_cost_pct_flat * 100.0, 2)
                    if lc and lc > 0:
                        rec_out["latest_close"] = round(lc, 3)
                        c_latest_pct, _ = _compute_row_roundtrip_cost_pct(mkt, ep, lc, shares=sh_r, is_etf=is_etf_r)
                        rec_out["ret_latest_pct"] = round((lc / ep - 1.0) * 100.0 - c_latest_pct, 2)
                    rec_out["status"] = "SETTLED_20D" if bars >= 21 else "TRACKING"
                    rec_out["exit_status"] = "TRACKING"

                    b_entry_open = bench_open_map.get(entry_dt_str)
                    any_locked_end = False
                    for h, key in ((1, "ret_1d_pct"), (3, "ret_3d_pct"), (5, "ret_5d_pct"), (10, "ret_10d_pct"), (20, "ret_20d_pct")):
                        if bars > h:
                            target_abs_i = ei + h
                            cx = _sf(wdf["close"].iloc[target_abs_i])
                            c_h_pct = _compute_row_roundtrip_cost_pct(mkt, ep, cx, shares=sh_r, is_etf=is_etf_r)[0] if (cx and cx > 0) else row_cost_pct_flat
                            mtm_r = round((cx / ep - 1.0) * 100.0 - c_h_pct, 2) if (cx and cx > 0) else None
                            rec_out[f"mtm_{key}"] = mtm_r
                            if mkt == "CN" and _is_cn_close_limit_down_locked(wdf, target_abs_i, sym, ac):
                                # Walk forward to next fillable bar; if locked to sample end, mark censored
                                fill_i = None
                                cur_scan = target_abs_i + 1
                                while cur_scan < len(wdf):
                                    if not _is_cn_close_limit_down_locked(wdf, cur_scan, sym, ac):
                                        fill_i = cur_scan
                                        break
                                    cur_scan += 1
                                if fill_i is None:
                                    rec_out[f"realizable_{key}"] = None
                                    rec_out[key] = None
                                    if h in (1, 20):
                                        rec_out[f"exit_status_{h}d"] = "LOCKED_LIMIT_DOWN"
                                    any_locked_end = True
                                else:
                                    fx = _sf(wdf["close"].iloc[fill_i])
                                    c_f_pct = _compute_row_roundtrip_cost_pct(mkt, ep, fx, shares=sh_r, is_etf=is_etf_r)[0] if (fx and fx > 0) else row_cost_pct_flat
                                    real_r = round((fx / ep - 1.0) * 100.0 - c_f_pct, 2) if (fx and fx > 0) else None
                                    rec_out[f"realizable_{key}"] = real_r
                                    rec_out[key] = real_r
                                    if h in (1, 20):
                                        rec_out[f"exit_status_{h}d"] = "DELAYED_FILL"
                                    ex_dt = str(dts[fill_i])
                                    b_exit_c = bench_close_map.get(ex_dt)
                                    if real_r is not None and b_entry_open and b_exit_c:
                                        rec_out[f"excess_{key}"] = round(real_r - (b_exit_c / b_entry_open - 1.0) * 100.0, 2)
                            else:
                                rec_out[f"realizable_{key}"] = mtm_r
                                rec_out[key] = mtm_r
                                if h in (1, 20):
                                    rec_out[f"exit_status_{h}d"] = "FILLED"
                                ex_dt = str(dts[target_abs_i])
                                b_exit_c = bench_close_map.get(ex_dt)
                                if mtm_r is not None and b_entry_open and b_exit_c:
                                    rec_out[f"excess_{key}"] = round(mtm_r - (b_exit_c / b_entry_open - 1.0) * 100.0, 2)

                    if any_locked_end:
                        rec_out["exit_status"] = "LOCKED_LIMIT_DOWN"
                    elif bars >= 21:
                        rec_out["exit_status"] = rec_out.get("exit_status_20d") or "FILLED"

                    win20 = rem.iloc[: min(bars, 21)]
                    hi_max = _sf(pd.to_numeric(win20["high"], errors="coerce").max())
                    lo_min = _sf(pd.to_numeric(win20["low"], errors="coerce").min())
                    if hi_max and hi_max > 0:
                        rec_out["mfe_pct"] = round((hi_max / ep - 1.0) * 100.0, 2)
                    if lo_min and lo_min > 0:
                        rec_out["mae_pct"] = round((lo_min / ep - 1.0) * 100.0, 2)
                    qfq_scale = 1.0
                    ref_px = _sf(r.get("entry_ref_price"))
                    ref_bar_date = str(r.get("orig_as_of_date") or sig_date)[:10]
                    sig_matches = np.where(dts == ref_bar_date)[0]
                    if len(sig_matches) == 0 and ref_bar_date != sig_date:
                        sig_matches = np.where(dts == sig_date)[0]
                    if len(sig_matches) > 0 and ref_px and ref_px > 0:
                        sig_qfq_c = _sf(wdf["close"].iloc[int(sig_matches[-1])])
                        if sig_qfq_c and sig_qfq_c > 0:
                            qfq_scale = sig_qfq_c / ref_px
                    sl = _sf(r.get("stop_loss"))
                    t1 = _sf(r.get("target_1"))
                    if sl and sl > 0 and lo_min is not None:
                        rec_out["stop_hit"] = bool(lo_min <= sl * qfq_scale)
                    if t1 and t1 > 0 and hi_max is not None:
                        rec_out["t1_hit"] = bool(hi_max >= t1 * qfq_scale)
                    if sl and sl > 0 and t1 and t1 > 0:
                        sl_s = sl * qfq_scale
                        t1_s = t1 * qfq_scale
                        for _, wrow in win20.iterrows():
                            wh = _sf(wrow.get("high"))
                            wl = _sf(wrow.get("low"))
                            if wh is not None and wl is not None and wl <= sl_s and wh >= t1_s:
                                rec_out["intraday_order_unknown"] = True
                                break
                    c_ret_v, c_rsn_v, c_hold_v = _settle_row_exit_contract(
                        market=mkt,
                        symbol=sym,
                        asset_class=ac,
                        row_in=r,
                        wdf=wdf,
                        ei=ei,
                        ep=ep,
                        qfq_scale=qfq_scale,
                        shares=sh_r,
                        is_etf=is_etf_r,
                    )
                    rec_out["contract_ret_pct"] = c_ret_v
                    rec_out["contract_exit_reason"] = c_rsn_v
                    rec_out["contract_hold_days"] = c_hold_v
        settled_rows.append(rec_out)

    pod_attribution = compute_pod_rolling_attribution(settled_rows, market=mkt, rolling_window=30)
    settled_rows.sort(key=lambda x: (str(x.get("date") or ""), int(x.get("conviction_score") or 0)), reverse=True)

    by_regime: dict[str, list[dict[str, Any]]] = {}
    by_track: dict[str, list[dict[str, Any]]] = {}
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in settled_rows:
        by_regime.setdefault(str(row.get("regime") or "UNKNOWN"), []).append(row)
        by_track.setdefault(str(row.get("cn_track") or "OFFENSE"), []).append(row)
        by_category.setdefault(str(row.get("category") or "watch"), []).append(row)

    uniq_dates = sorted({str(r.get("date") or "")[:10] for r in settled_rows if r.get("date")})
    uniq_sym_days = {(str(r.get("date") or "")[:10], str(r.get("symbol") or "").upper()) for r in settled_rows}
    censored_count = sum(1 for r in settled_rows if r.get("exit_status") in {"LOCKED_LIMIT_DOWN", "UNFILLABLE_ENTRY", "PENDING_ENTRY"})

    result = {
        "ok": True,
        "market": mkt,
        "selection_mode": selection_mode,
        "cost_model": "backtester_exact_side_cost",
        "cost_model_rt_bps": int(round(cost_rt_pct * 100)),
        "total_raw_rows": total_raw_rows,
        "total_records": len(settled_rows),
        "unique_signal_dates": len(uniq_dates),
        "unique_symbol_days": len(uniq_sym_days),
        "censored_count": censored_count,
        "summary": _summarize_group(settled_rows),
        "by_regime": {k: _summarize_group(v) for k, v in by_regime.items()},
        "by_track": {k: _summarize_group(v) for k, v in by_track.items()},
        "by_category": {k: _summarize_group(v) for k, v in by_category.items()},
        "by_pod": pod_attribution["by_pod"],
        "by_pod_regime": pod_attribution["by_pod_regime"],
        "recent_records": settled_rows[:40],
    }
    if cache_key is not None and file_sig is not None:
        with _LEDGER_LOCK:
            if len(_SETTLE_CACHE) > 6:
                _SETTLE_CACHE.clear()
            _SETTLE_CACHE[cache_key] = (time.monotonic(), file_sig[0], file_sig[1], trade_day_fp, copy.deepcopy(result))
            _save_disk_settle_cache(ledger_path, disk_subkey, file_sig, trade_day_fp, result)
    if frames is None and (frame_cache or bench_df is not None or hoisted_meta is not None):
        frame_cache.clear()
        bench_df = None
        hoisted_meta = None
        gc.collect()
        if sys.platform.startswith("linux"):
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
    return result


def trim_pick_ledger_memory() -> None:
    """Clear in-memory pick ledger settlement cache (disk `.settle_cache.json` remains intact)."""
    with _LEDGER_LOCK:
        _SETTLE_CACHE.clear()
