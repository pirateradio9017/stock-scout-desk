"""Fetch 22-year (2004-11-18 .. 2026-11-27) US Pure Liquid ETF + Macro (^IRX/^TNX/^VIX) Dataset.

Strictly non-destructive:
- Writes ONLY under data/factors/us_long_22y/ (never touches data/raw/).
- Zero single-stock survivorship bias: all 22 symbols are institutional liquid US ETFs listed on or before 2004-11-18.
- Aligns end date strictly to 2026-11-27 to stay consistent with existing desk snapshots.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.data_engineer import build_clean_dataset, standardize_ohlcv  # noqa: E402
from desk.models import UniverseSymbol, now_utc8_iso  # noqa: E402

OUT_DIR = ROOT_DIR / "data" / "factors" / "us_long_22y"
OUT_1D_DIR = OUT_DIR / "1d"

START_DATE = "2004-11-18"  # GLD inception date; all other 21 ETFs pre-date 2004-11-18
END_DATE_EXCL = "2026-11-28"  # yfinance end is exclusive -> last bar <= 2026-11-27

US_22Y_ETF_UNIVERSE: list[UniverseSymbol] = [
    # Broad US Equities (4)
    UniverseSymbol("US", "SPY", "SPDR S&P 500 ETF", "etf", correlation_cluster="US_BROAD"),
    UniverseSymbol("US", "QQQ", "Invesco QQQ Trust", "etf", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "DIA", "SPDR Dow Jones ETF", "etf", correlation_cluster="US_BROAD"),
    UniverseSymbol("US", "IWM", "iShares Russell 2000 ETF", "etf", correlation_cluster="US_SMALL"),
    # Defensive / Low-Beta US Sectors (3)
    UniverseSymbol("US", "XLP", "Consumer Staples Select SPDR", "etf", correlation_cluster="US_DEF"),
    UniverseSymbol("US", "XLU", "Utilities Select SPDR", "etf", correlation_cluster="US_DEF"),
    UniverseSymbol("US", "XLV", "Health Care Select SPDR", "etf", correlation_cluster="US_DEF"),
    # Cyclical & Growth Sectors (7)
    UniverseSymbol("US", "XLK", "Technology Select SPDR", "etf", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "XLF", "Financial Select SPDR", "etf", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "XLE", "Energy Select SPDR", "etf", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "XLI", "Industrial Select SPDR", "etf", correlation_cluster="US_IND"),
    UniverseSymbol("US", "XLY", "Consumer Discretionary SPDR", "etf", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "XLB", "Materials Select SPDR", "etf", correlation_cluster="US_MAT"),
    UniverseSymbol("US", "IYR", "iShares U.S. Real Estate ETF", "etf", correlation_cluster="US_REIT"),
    # International Equities (2)
    UniverseSymbol("US", "EFA", "iShares MSCI EAFE ETF", "etf", correlation_cluster="US_INTL"),
    UniverseSymbol("US", "EEM", "iShares MSCI Emerging Markets ETF", "etf", correlation_cluster="US_INTL"),
    # Sovereign, TIPS & IG Bonds (5)
    UniverseSymbol("US", "IEF", "iShares 7-10 Year Treasury Bond ETF", "etf", correlation_cluster="US_RATES"),
    UniverseSymbol("US", "TLT", "iShares 20+ Year Treasury Bond ETF", "etf", correlation_cluster="US_RATES"),
    UniverseSymbol("US", "SHY", "iShares 1-3 Year Treasury Bond ETF", "etf", correlation_cluster="US_CASH_BOND"),
    UniverseSymbol("US", "TIP", "iShares TIPS Bond ETF", "etf", correlation_cluster="US_TIPS"),
    UniverseSymbol("US", "LQD", "iShares iBoxx $ Inv Grade Corp Bond ETF", "etf", correlation_cluster="US_CREDIT"),
    # Monetary Hard Asset (1)
    UniverseSymbol("US", "GLD", "SPDR Gold Shares", "etf", correlation_cluster="US_GOLD"),
]


def fetch_us_etf_range(symbol: str, start: str = START_DATE, end: str = END_DATE_EXCL) -> pd.DataFrame:
    tk = yf.Ticker(symbol)
    raw = tk.history(start=start, end=end, interval="1d", auto_adjust=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    raw = raw.reset_index()
    ts_col = "Datetime" if "Datetime" in raw.columns else "Date"
    close_col = "Adj Close" if "Adj Close" in raw.columns else "Close"
    adj_ratio = (raw[close_col] / raw["Close"]).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    df = pd.DataFrame(
        {
            "timestamp": raw[ts_col],
            "open": raw["Open"] * adj_ratio,
            "high": raw["High"] * adj_ratio,
            "low": raw["Low"] * adj_ratio,
            "close": raw[close_col],
            "raw_close": raw["Close"],
            "volume": raw["Volume"],
            "amount": raw["Close"] * raw["Volume"],
        }
    )
    return standardize_ohlcv(df, market="US", timeframe="1d", symbol=symbol)


def fetch_us_macro_22y(start: str = "2004-01-01", end: str = END_DATE_EXCL) -> pd.DataFrame:
    """Fetch 22y+ daily ^VIX, ^TNX, ^IRX via yfinance (starts 2004-01-01 so rolling MAs warm up before 2004-11)."""
    tickers = {"vix": "^VIX", "tnx": "^TNX", "irx": "^IRX"}
    series_map: dict[str, pd.Series] = {}
    for col, sym in tickers.items():
        raw = yf.Ticker(sym).history(start=start, end=end, interval="1d", auto_adjust=False)
        if raw is None or raw.empty:
            raise RuntimeError(f"Failed to fetch macro ticker {sym}")
        s = raw["Close"].copy()
        idx = pd.to_datetime(s.index)
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        s.index = idx.normalize()
        series_map[col] = s[~s.index.duplicated(keep="last")]
    macro = pd.DataFrame(series_map).sort_index()
    macro.index.name = "date"
    macro = macro.reset_index()
    macro["date"] = macro["date"].dt.strftime("%Y-%m-%d")
    return macro


def main() -> int:
    OUT_1D_DIR.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    failed: dict[str, str] = {}

    print(f"Fetching {len(US_22Y_ETF_UNIVERSE)} US pure ETFs ({START_DATE} .. {END_DATE_EXCL})...", flush=True)
    for item in US_22Y_ETF_UNIVERSE:
        try:
            df = fetch_us_etf_range(item.symbol)
            if df.empty:
                failed[item.symbol] = "EMPTY"
            else:
                frames[item.symbol] = df
        except Exception as exc:
            failed[item.symbol] = f"{type(exc).__name__}:{str(exc)[:80]}"

    accepted, meta = build_clean_dataset(
        US_22Y_ETF_UNIVERSE,
        frames,
        market="US",
        timeframe="1d",
        source="yfinance_us_22y_pure_etf",
        feed_stale=(len(frames) == 0),
    )

    for sym, df in accepted.items():
        df.to_csv(OUT_1D_DIR / f"{sym}.csv", index=False, encoding="utf-8")

    macro_df = fetch_us_macro_22y()
    macro_df.to_csv(OUT_DIR / "us_macro_22y.csv", index=False, encoding="utf-8")

    summary = {
        "updated_at_utc8": now_utc8_iso(),
        "window": {"start_date": START_DATE, "end_date_excl": END_DATE_EXCL},
        "requested": len(US_22Y_ETF_UNIVERSE),
        "accepted": len(accepted),
        "failed": failed,
        "excluded_reasons": meta.excluded_reasons,
        "gap_flags_count": len(meta.gap_flags),
        "missing_rate": meta.missing_rate,
        "coverage_start": meta.coverage_start,
        "coverage_end": meta.coverage_end,
        "min_rows": min((len(v) for v in accepted.values()), default=0),
        "max_rows": max((len(v) for v in accepted.values()), default=0),
        "macro_rows": len(macro_df),
        "macro_start": str(macro_df["date"].iloc[0]),
        "macro_end": str(macro_df["date"].iloc[-1]),
        "symbols": {
            sym: {
                "rows": len(df),
                "start": str(df["timestamp"].min())[:10],
                "end": str(df["timestamp"].max())[:10],
                "raw_min": round(float(df["raw_close"].min()), 2),
                "raw_max": round(float(df["raw_close"].max()), 2),
                "raw_last": round(float(df["raw_close"].iloc[-1]), 2),
            }
            for sym, df in sorted(accepted.items())
        },
    }
    (OUT_DIR / "us_long_22y_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[DONE] US 22Y Pure ETF Dataset ready: accepted={summary['accepted']}/{summary['requested']}, "
        f"rows={summary['min_rows']}..{summary['max_rows']}, gaps={summary['gap_flags_count']}, "
        f"macro={summary['macro_rows']} rows ({summary['macro_start']}..{summary['macro_end']}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
