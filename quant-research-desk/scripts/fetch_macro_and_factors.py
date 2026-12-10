"""Fetch and persist non-OHLCV macro, implied-volatility, sovereign-yield, margin, and CN turnover factors.

Writes strictly under data/factors/ without touching existing data/raw/us/1d or data/raw/cn/1d snapshots.
"""

from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

import pandas as pd

socket.setdefaulttimeout(15.0)

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.data_engineer import _cn_bare_code, _with_retry, fetch_cn_akshare  # noqa: E402
from desk.models import now_utc8_iso  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE  # noqa: E402

FACTORS_DIR = ROOT_DIR / "data" / "factors"
CN_TURNOVER_DIR = FACTORS_DIR / "cn_turnover"


def fetch_us_macro() -> dict:
    out_path = FACTORS_DIR / "us_macro_1d.csv"
    if out_path.exists() and out_path.stat().st_size > 1000:
        df = pd.read_csv(out_path)
        return {"rows": len(df), "start": str(df["date"].iloc[0]), "end": str(df["date"].iloc[-1]), "cached": True, "path": str(out_path)}

    import yfinance as yf

    tickers = {"vix": "^VIX", "vix3m": "^VIX3M", "tnx": "^TNX", "irx": "^IRX"}
    series = {}
    for col, sym in tickers.items():
        hist = yf.Ticker(sym).history(period="15y", interval="1d", auto_adjust=False)
        if hist is None or hist.empty:
            continue
        s = hist["Close"].copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        s = s[~s.index.duplicated(keep="last")]
        series[col] = s

    df = pd.DataFrame(series).sort_index()
    # Keep strictly <= 2026-11-27 to align cleanly with frozen US 1d snapshot
    df = df.loc[df.index <= pd.Timestamp("2026-11-27")]
    df.index.name = "date"
    out_path = FACTORS_DIR / "us_macro_1d.csv"
    df.reset_index().to_csv(out_path, index=False, encoding="utf-8")
    return {
        "rows": len(df),
        "start": str(df.index.min().date()) if not df.empty else None,
        "end": str(df.index.max().date()) if not df.empty else None,
        "missing_counts": {k: int(df[k].isna().sum()) for k in df.columns},
        "path": str(out_path),
    }


def fetch_cn_macro_and_margin() -> dict:
    import akshare as ak

    bond_path = FACTORS_DIR / "cn_bond_us_yield_1d.csv"
    if bond_path.exists() and bond_path.stat().st_size > 1000:
        bond = pd.read_csv(bond_path)
    else:
        bond = _with_retry(lambda: ak.bond_zh_us_yield_em(start_date="20140101"))
        bond = bond.rename(
            columns={
                "日期": "date",
                "中国国债收益率2年": "cn_2y",
                "中国国债收益率5年": "cn_5y",
                "中国国债收益率10年": "cn_10y",
                "中国国债收益率30年": "cn_30y",
                "中国国债收益率10年-2年": "cn_10y_2y",
                "美国国债收益率2年": "us_2y",
                "美国国债收益率5年": "us_5y",
                "美国国债收益率10年": "us_10y",
                "美国国债收益率30年": "us_30y",
                "美国国债收益率10年-2年": "us_10y_2y",
            }
        )
        bond["date"] = pd.to_datetime(bond["date"]).dt.normalize()
        bond = bond.sort_values("date").drop_duplicates("date", keep="last")
        bond = bond[bond["date"] <= pd.Timestamp("2026-11-27")]
        keep_cols = ["date", "cn_2y", "cn_5y", "cn_10y", "cn_30y", "cn_10y_2y", "us_2y", "us_5y", "us_10y", "us_30y", "us_10y_2y"]
        bond = bond[[c for c in keep_cols if c in bond.columns]]
        bond.to_csv(bond_path, index=False, encoding="utf-8")

    margin_path = FACTORS_DIR / "cn_margin_1d.csv"
    if margin_path.exists() and margin_path.stat().st_size > 1000:
        margin = pd.read_csv(margin_path)
    else:
        margin = _with_retry(lambda: ak.stock_margin_account_info())
        margin = margin.rename(
            columns={
                "日期": "date",
                "融资余额": "margin_balance",
                "融券余额": "short_balance",
                "融资买入额": "margin_buy",
                "融券卖出额": "short_sell",
            }
        )
        margin["date"] = pd.to_datetime(margin["date"]).dt.normalize()
        margin = margin.sort_values("date").drop_duplicates("date", keep="last")
        margin = margin[(margin["date"] >= pd.Timestamp("2014-01-01")) & (margin["date"] <= pd.Timestamp("2026-11-27"))]
        margin_cols = ["date", "margin_balance", "short_balance", "margin_buy", "short_sell"]
        margin = margin[[c for c in margin_cols if c in margin.columns]]
        margin.to_csv(margin_path, index=False, encoding="utf-8")

    # 3. China Treasury Bond ETF 511010.SH (for defensive cross-asset allocation)
    bond_etf_path = FACTORS_DIR / "cn_bond_etf_511010.csv"
    if bond_etf_path.exists() and bond_etf_path.stat().st_size > 1000:
        df_bond_etf = pd.read_csv(bond_etf_path)
        stale, src = False, "cached:511010.SH"
    else:
        df_bond_etf, stale, src = fetch_cn_akshare(
            "511010.SH", timeframe="1d", start_date="20140101", end_date="20261127", asset_class="etf"
        )
        if not stale and not df_bond_etf.empty:
            df_bond_etf.to_csv(bond_etf_path, index=False, encoding="utf-8")

    return {
        "cn_bond_us_yield": {
            "rows": len(bond),
            "start": str(bond["date"].iloc[0])[:10],
            "end": str(bond["date"].iloc[-1])[:10],
            "causality_lag_days_required": 1,
            "path": str(bond_path),
        },
        "cn_margin": {
            "rows": len(margin),
            "start": str(margin["date"].iloc[0])[:10],
            "end": str(margin["date"].iloc[-1])[:10],
            "causality_lag_days_required": 1,
            "path": str(margin_path),
        },
        "cn_bond_etf_511010": {
            "rows": len(df_bond_etf),
            "stale": stale,
            "source": src,
            "path": str(bond_etf_path),
        },
    }


def fetch_cn_equity_turnover() -> dict:
    """Fetch true float-adjusted turnover_rate (%) from Eastmoney for all 65 CN equities (44 active + 21 delisted)."""
    import akshare as ak

    CN_TURNOVER_DIR.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    failed = {}
    equities = [item for item in CN_LONG_UNIVERSE if item.asset_class == "equity"]
    for idx, item in enumerate(equities, 1):
        out_p = CN_TURNOVER_DIR / f"{item.symbol}.csv"
        if out_p.exists() and out_p.stat().st_size > 200:
            ok_count += 1
            continue
        code = _cn_bare_code(item.symbol)
        try:
            raw = _with_retry(
                lambda c=code: ak.stock_zh_a_hist_em(
                    symbol=c, period="daily", start_date="20140101", end_date="20261127", adjust=""
                ),
                retries=1,
            )
            if raw is None or raw.empty or "换手率" not in raw.columns:
                failed[item.symbol] = "empty_or_no_turnover_col"
                continue
            out_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(raw["日期"]).dt.normalize(),
                    "turnover_rate": pd.to_numeric(raw["换手率"], errors="coerce"),
                }
            ).dropna(subset=["date"])
            out_df = out_df.sort_values("date").drop_duplicates("date", keep="last")
            out_df.to_csv(out_p, index=False, encoding="utf-8")
            ok_count += 1
            if idx % 10 == 0:
                print(f"[turnover] fetched {ok_count}/{len(equities)}", flush=True)
            time.sleep(0.15)
        except Exception as exc:
            failed[item.symbol] = str(exc)

    return {
        "requested_equities": len(equities),
        "fetched_ok": ok_count,
        "failed": failed,
        "dir": str(CN_TURNOVER_DIR),
    }


def main() -> int:
    FACTORS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "fetched_at_utc8": now_utc8_iso(),
        "us_macro": fetch_us_macro(),
        "cn_macro": fetch_cn_macro_and_margin(),
        "cn_turnover": fetch_cn_equity_turnover(),
    }
    meta_path = FACTORS_DIR / "factors_metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
