"""Fetch additional global ETFs (DBC, FXI, EWJ) and daily USD/CNY FX rate (CNY=X) for Route 1 Batch 19.

Strictly non-destructive: saves ONLY under data/factors/us_long_22y/ (never touches data/raw/).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.data_engineer import build_clean_dataset  # noqa: E402
from desk.models import UniverseSymbol, now_utc8_iso  # noqa: E402
from scripts.fetch_us_long_22y import END_DATE_EXCL, OUT_1D_DIR, OUT_DIR, fetch_us_etf_range  # noqa: E402

EXTRA_ETFS: list[UniverseSymbol] = [
    UniverseSymbol("US", "DBC", "Invesco DB Commodity Index Tracking Fund", "etf", correlation_cluster="US_COMMOD"),
    UniverseSymbol("US", "FXI", "iShares China Large-Cap ETF", "etf", correlation_cluster="US_INTL_CN"),
    UniverseSymbol("US", "EWJ", "iShares MSCI Japan ETF", "etf", correlation_cluster="US_INTL_JP"),
]


def fetch_usdcny_fx(start: str = "2013-12-01", end: str = END_DATE_EXCL) -> pd.DataFrame:
    raw = yf.Ticker("CNY=X").history(start=start, end=end, interval="1d", auto_adjust=False)
    if raw is None or raw.empty:
        raise RuntimeError("Failed to fetch USD/CNY FX rate (CNY=X)")
    s = raw["Close"].copy()
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    # Filter obvious single-tick yfinance glitches outside plausible CNY/USD range [5.5, 8.5]
    s = s.where(s.between(5.5, 8.5)).ffill().bfill()
    out = pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "usdcny": s.to_numpy(dtype=float)})
    return out


def main() -> int:
    OUT_1D_DIR.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    for item in EXTRA_ETFS:
        df = fetch_us_etf_range(item.symbol, start="2004-11-18", end=END_DATE_EXCL)
        if not df.empty:
            frames[item.symbol] = df

    accepted, meta = build_clean_dataset(
        EXTRA_ETFS, frames, market="US", timeframe="1d", source="yfinance_global_20y_extras", feed_stale=(len(frames) == 0)
    )
    for sym, df in accepted.items():
        df.to_csv(OUT_1D_DIR / f"{sym}.csv", index=False, encoding="utf-8")

    fx_df = fetch_usdcny_fx()
    fx_df.to_csv(OUT_DIR / "usdcny_fx_1d.csv", index=False, encoding="utf-8")

    summary = {
        "updated_at_utc8": now_utc8_iso(),
        "extra_etfs": {
            sym: {"rows": len(df), "start": str(df["timestamp"].min())[:10], "end": str(df["timestamp"].max())[:10]}
            for sym, df in sorted(accepted.items())
        },
        "gaps": len(meta.gap_flags),
        "usdcny_rows": len(fx_df),
        "usdcny_start": str(fx_df["date"].iloc[0]),
        "usdcny_end": str(fx_df["date"].iloc[-1]),
        "usdcny_min": round(float(fx_df["usdcny"].min()), 4),
        "usdcny_max": round(float(fx_df["usdcny"].max()), 4),
    }
    (OUT_DIR / "global_extras_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
