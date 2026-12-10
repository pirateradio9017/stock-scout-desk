"""Fetch non-Eastmoney Batch 10 datasets strictly into data/factors/batch10/ (zero touch on data/raw/).

Includes:
- CN Sovereign Bond ETFs via Sina: 511010.SH (国债ETF), 511260.SH (十年国债ETF)
- CSI300 Historical PE/Valuation via Legu: csi300_pe_lg.csv (for China Equity Risk Premium ERP = 1/PE - CN10Y)
- US Smart-Beta Factor ETFs via yfinance (15y): SCHD, USMV, VIG, SPLV, QUAL, MTUM
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pandas as pd

socket.setdefaulttimeout(15.0)

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.data_engineer import fetch_us_yfinance, standardize_ohlcv  # noqa: E402
from desk.models import now_utc8_iso  # noqa: E402

B10_DIR = ROOT_DIR / "data" / "factors" / "batch10"
US_FACTOR_DIR = B10_DIR / "us_factor_etfs"
CN_BOND_DIR = B10_DIR / "cn_bond_etfs"

US_FACTOR_ETFS = [
    ("SCHD", "US_DIV"),
    ("VIG", "US_DIV"),
    ("USMV", "US_LOWVOL"),
    ("SPLV", "US_LOWVOL"),
    ("QUAL", "US_QUAL"),
    ("MTUM", "US_MOM"),
]


def fetch_cn_sina_bond_etfs() -> dict:
    import akshare as ak

    CN_BOND_DIR.mkdir(parents=True, exist_ok=True)
    res = {}
    for sym, sina_code in [("511010.SH", "sh511010"), ("511260.SH", "sh511260")]:
        raw = ak.fund_etf_hist_sina(symbol=sina_code)
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(raw["date"]),
                "open": pd.to_numeric(raw["open"], errors="coerce"),
                "high": pd.to_numeric(raw["high"], errors="coerce"),
                "low": pd.to_numeric(raw["low"], errors="coerce"),
                "close": pd.to_numeric(raw["close"], errors="coerce"),
                "raw_close": pd.to_numeric(raw["close"], errors="coerce"),
                "volume": pd.to_numeric(raw["volume"], errors="coerce"),
                "amount": pd.to_numeric(raw["amount"], errors="coerce"),
            }
        )
        df = df[(df["timestamp"] >= pd.Timestamp("2014-01-01")) & (df["timestamp"] <= pd.Timestamp("2026-11-27"))]
        std = standardize_ohlcv(df, market="CN", timeframe="1d", symbol=sym)
        out_path = CN_BOND_DIR / f"{sym}.csv"
        std.to_csv(out_path, index=False, encoding="utf-8")
        res[sym] = {
            "rows": len(std),
            "start": str(std["timestamp"].min())[:10] if not std.empty else None,
            "end": str(std["timestamp"].max())[:10] if not std.empty else None,
            "path": str(out_path),
        }
    return res


def fetch_csi300_pe() -> dict:
    import akshare as ak

    pe = ak.stock_index_pe_lg(symbol="沪深300")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(pe["日期"]).dt.normalize(),
            "csi300_pe_ttm": pd.to_numeric(pe["滚动市盈率"], errors="coerce"),
            "csi300_pe_med": pd.to_numeric(pe["滚动市盈率中位数"], errors="coerce"),
            "csi300_pe_eq": pd.to_numeric(pe["等权滚动市盈率"], errors="coerce"),
        }
    ).dropna(subset=["date", "csi300_pe_ttm"])
    out = out.sort_values("date").drop_duplicates("date", keep="last")
    out = out[out["date"] <= pd.Timestamp("2026-11-27")]
    out_path = B10_DIR / "csi300_pe_lg.csv"
    out.to_csv(out_path, index=False, encoding="utf-8")
    return {
        "rows": len(out),
        "start": str(out["date"].min().date()),
        "end": str(out["date"].max().date()),
        "path": str(out_path),
    }


def fetch_us_factor_etfs() -> dict:
    US_FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    res = {}
    for sym, cluster in US_FACTOR_ETFS:
        df, stale, src = fetch_us_yfinance(sym, timeframe="1d", period="15y")
        if not stale and not df.empty:
            # Align strictly <= 2026-11-27 to match frozen US 1d snapshot
            ts_ny = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
            df = df[ts_ny <= pd.Timestamp("2026-11-27 23:59:59")].reset_index(drop=True)
            out_path = US_FACTOR_DIR / f"{sym}.csv"
            df.to_csv(out_path, index=False, encoding="utf-8")
            res[sym] = {"rows": len(df), "cluster": cluster, "start": str(df["timestamp"].min())[:10], "end": str(df["timestamp"].max())[:10]}
        else:
            res[sym] = {"rows": 0, "stale": True, "source": src}
    return res


def main() -> int:
    B10_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "fetched_at_utc8": now_utc8_iso(),
        "cn_bond_etfs_sina": fetch_cn_sina_bond_etfs(),
        "csi300_pe_lg": fetch_csi300_pe(),
        "us_factor_etfs": fetch_us_factor_etfs(),
    }
    (B10_DIR / "batch10_factors_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
