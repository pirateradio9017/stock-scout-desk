"""Headless CLI runner for scheduled Daily Picks (invokable via Windows Task Scheduler).

Usage:
  python scripts/run_scheduled_picks.py --market CN
  python scripts/run_scheduled_picks.py --market US
  python scripts/run_scheduled_picks.py --market ALL
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

APP_ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Import picks_engine BEFORE advisor.* so QUANT_DESK_ROOT is injected into sys.path cleanly
from backend.picks_engine import (  # noqa: E402
    is_scheduled_slot_succeeded,
    normalize_scheduled_trigger,
    record_scheduled_slot_result,
    run_daily_picks,
)
from advisor.data_loader import is_cn_trading_day  # noqa: E402
from backend.extended_session import is_us_trading_day  # noqa: E402

TZ_CN = ZoneInfo("Asia/Shanghai")
TZ_ET = ZoneInfo("America/New_York")


def _is_market_open_for_scheduled_run(market: str, now_utc: datetime) -> tuple[bool, str]:
    mkt = market.upper()
    if mkt == "CN":
        d_cn = now_utc.astimezone(TZ_CN).date()
        if not is_cn_trading_day(d_cn):
            return False, f"A股非交易日({d_cn.isoformat()})"
        return True, d_cn.isoformat()
    d_et = now_utc.astimezone(TZ_ET).date()
    if not is_us_trading_day(d_et):
        return False, f"美股非交易日({d_et.isoformat()} ET)"
    return True, d_et.isoformat()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Headless Daily Picks runner for Stock Scout Desk")
    parser.add_argument("--market", choices=["US", "CN", "ALL"], default="ALL")
    parser.add_argument("--trigger", default="task_scheduler")
    parser.add_argument("--slot", default="", help="Optional HH:MM slot synced into scheduler_state.json")
    parser.add_argument("--force", action="store_true", help="Bypass weekend/holiday and idempotency guards")
    args = parser.parse_args(argv)

    now_utc = datetime.now(timezone.utc)
    now_cn = now_utc.astimezone(TZ_CN)
    today_cn_str = now_cn.strftime("%Y-%m-%d")
    norm_trigger, slot_hhmm = normalize_scheduled_trigger(args.trigger, args.slot or None)
    markets = ["US", "CN"] if args.market == "ALL" else [args.market]
    had_error = False

    for mkt in markets:
        if not args.force:
            ok_day, reason = _is_market_open_for_scheduled_run(mkt, now_utc)
            if not ok_day:
                print(
                    f"[{now_cn.strftime('%Y-%m-%d %H:%M:%S UTC+8')}] "
                    f"{mkt} skipped ({reason}); pass --force to override.",
                    flush=True,
                )
                continue
            if slot_hhmm and is_scheduled_slot_succeeded(mkt, slot_hhmm, date_str=today_cn_str, now_cn=now_cn):
                print(
                    f"[{now_cn.strftime('%Y-%m-%d %H:%M:%S UTC+8')}] "
                    f"{mkt}:{today_cn_str}:{slot_hhmm} already succeeded; skipped (pass --force to rerun).",
                    flush=True,
                )
                continue

        start_iso = datetime.now(TZ_CN).isoformat(timespec="seconds")
        if slot_hhmm:
            record_scheduled_slot_result(
                mkt,
                slot_hhmm,
                status="running",
                date_str=today_cn_str,
                started_at=start_iso,
                now_cn=now_cn,
            )
        try:
            snap = run_daily_picks(mkt, live=True, trigger=norm_trigger)
            if slot_hhmm:
                record_scheduled_slot_result(
                    mkt,
                    slot_hhmm,
                    status="succeeded",
                    date_str=today_cn_str,
                    artifact=snap.get("artifact_file") or f"{mkt}_{snap.get('date', today_cn_str)}.json",
                    generated_at=snap.get("generated_at"),
                    started_at=start_iso,
                    now_cn=datetime.now(TZ_CN),
                )
            syms = [x["symbol"] for x in snap.get("top_picks", [])]
            print(
                f"[{snap['generated_at']}] {mkt} done | trigger={norm_trigger} | regime={snap['regime']['regime']} | "
                f"actionable={snap['actionable_total']} | top={','.join(syms) or 'NONE'}",
                flush=True,
            )
        except Exception as exc:
            had_error = True
            if slot_hhmm:
                record_scheduled_slot_result(
                    mkt,
                    slot_hhmm,
                    status="failed",
                    date_str=today_cn_str,
                    last_error=str(exc),
                    started_at=start_iso,
                    now_cn=datetime.now(TZ_CN),
                )
            print(f"[{datetime.now(TZ_CN).strftime('%Y-%m-%d %H:%M:%S UTC+8')}] {mkt} FAILED: {exc}", file=sys.stderr, flush=True)
    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
