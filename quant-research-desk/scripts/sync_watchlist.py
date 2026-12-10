"""Sync OHLCV cache and supplemental PIT fundamentals for `advisor/watchlist.json`.

Strictly isolated from `data/raw/` and core backtest CSVs:
- OHLCV daily bars -> `data/watchlist_cache/{us|cn}/1d/{symbol}.csv`
- US SEC PIT financials -> `data/factors/fundamentals/watchlist_us_sec_pit_quarterly.csv`
- US yfinance EPS surprises -> `data/factors/fundamentals/watchlist_us_yf_earnings_surprises.csv`
- CN Sina PIT financials -> `data/factors/fundamentals/watchlist_cn_sina_pit_quarterly.csv`

Usage:
  .venv/Scripts/python.exe scripts/sync_watchlist.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from advisor.data_loader import fetch_cn_live_one, fetch_us_live_batch, normalize_ticker  # noqa: E402
from scripts.fetch_fundamentals_pit import (  # noqa: E402
    fetch_cn_sina_pit,
    fetch_us_sec_pit,
    fetch_us_yf_earnings,
)

WATCHLIST_PATH = ROOT_DIR / "advisor" / "watchlist.json"
WATCHLIST_CACHE_DIR = ROOT_DIR / "data" / "watchlist_cache"
FUND_DIR = ROOT_DIR / "data" / "factors" / "fundamentals"


def load_watchlist_config(path: Path = WATCHLIST_PATH) -> dict[str, list[dict[str, Any]]]:
    if not path.exists():
        return {"US": [], "CN": []}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[dict[str, Any]]] = {"US": [], "CN": []}
    for mkt in ("US", "CN"):
        for item in raw.get(mkt, []):
            _, sym = normalize_ticker(str(item.get("symbol", "")))
            if not sym:
                continue
            out[mkt].append(
                {
                    "symbol": sym,
                    "name": str(item.get("name") or sym),
                    "asset_class": str(item.get("asset_class") or "equity"),
                    "cluster": str(item.get("cluster") or f"{mkt}_OTHER"),
                    "leveraged": bool(item.get("leveraged", False)),
                    "tags": list(item.get("tags") or []),
                }
            )
    return out


def sync_watchlist(config_path: Path = WATCHLIST_PATH) -> dict[str, Any]:
    cfg = load_watchlist_config(config_path)
    summary: dict[str, Any] = {"us_ohlcv": {}, "cn_ohlcv": {}, "us_sec": {}, "us_eps": {}, "cn_sina": {}}

    # 1. US OHLCV cache (2y daily)
    us_items = cfg["US"]
    if us_items:
        us_syms = [x["symbol"] for x in us_items]
        frames = fetch_us_live_batch(us_syms, period="2y")
        out_dir = WATCHLIST_CACHE_DIR / "us" / "1d"
        out_dir.mkdir(parents=True, exist_ok=True)
        for sym in us_syms:
            df = frames.get(sym)
            if df is not None and not df.empty:
                df.to_csv(out_dir / f"{sym}.csv", index=False)
                summary["us_ohlcv"][sym] = {"rows": len(df), "latest": str(df["date_str"].iloc[-1])}
            else:
                summary["us_ohlcv"][sym] = {"rows": 0, "error": "FETCH_FAILED"}

        # 2. US equities PIT fundamentals (SEC EDGAR + yfinance EPS surprises)
        us_equities = [x["symbol"] for x in us_items if x["asset_class"] != "etf"]
        if us_equities:
            FUND_DIR.mkdir(parents=True, exist_ok=True)
            sec_df, sec_meta = fetch_us_sec_pit(us_equities)
            if not sec_df.empty:
                sec_df.to_csv(FUND_DIR / "watchlist_us_sec_pit_quarterly.csv", index=False)
            summary["us_sec"] = sec_meta

            eps_df, eps_meta = fetch_us_yf_earnings(us_equities)
            if not eps_df.empty:
                eps_df.to_csv(FUND_DIR / "watchlist_us_yf_earnings_surprises.csv", index=False)
            summary["us_eps"] = eps_meta

    # 3. CN OHLCV cache & Sina PIT fundamentals (if CN entries exist)
    cn_items = cfg["CN"]
    if cn_items:
        out_dir = WATCHLIST_CACHE_DIR / "cn" / "1d"
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in cn_items:
            sym = item["symbol"]
            df = fetch_cn_live_one(sym, days=540)
            if df is not None and not df.empty:
                df.to_csv(out_dir / f"{sym}.csv", index=False)
                summary["cn_ohlcv"][sym] = {"rows": len(df), "latest": str(df["date_str"].iloc[-1])}
            else:
                summary["cn_ohlcv"][sym] = {"rows": 0, "error": "FETCH_FAILED"}

        cn_equities = [x["symbol"] for x in cn_items if x["asset_class"] != "etf"]
        if cn_equities:
            FUND_DIR.mkdir(parents=True, exist_ok=True)
            cn_df, cn_meta = fetch_cn_sina_pit(cn_equities)
            if not cn_df.empty:
                cn_df.to_csv(FUND_DIR / "watchlist_cn_sina_pit_quarterly.csv", index=False)
            summary["cn_sina"] = cn_meta

    return summary


def main() -> int:
    res = sync_watchlist()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
