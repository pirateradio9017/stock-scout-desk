"""Build wide balanced US large-cap expansion universe (S&P 500 + Nasdaq-100 ex-CN-ADR/Crypto + 15 Core ETFs).

Strictly non-destructive:
- Never touches `data/raw/` or baseline PIT fundamental CSVs.
- Stores 5y 1d OHLCV CSVs under `data/factors/us_wide_expansion/1d/` and manifest under
  `data/factors/us_wide_expansion/universe_manifest.json`.
- Stores supplemental SEC EDGAR XBRL PIT quarterly fundamentals under
  `data/factors/fundamentals/us_wide_sec_pit_quarterly.csv` (>= 2020 filings) and
  yfinance EPS surprises under `data/factors/fundamentals/us_wide_yf_earnings_surprises.csv`.
- Also backfills missing local 1d CSVs for custom US watchlist tickers into `data/watchlist_cache/us/1d/`.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from advisor.data_loader import WATCHLIST_CACHE_DIR, load_watchlist_meta  # noqa: E402
from desk.data_engineer import standardize_ohlcv  # noqa: E402
from desk.models import UniverseSymbol, now_utc8_iso  # noqa: E402
from scripts.fetch_fundamentals_pit import (  # noqa: E402
    FLOW_TAGS,
    INSTANT_TAGS,
    SEC_HEADERS,
    _extract_tag_records,
)
from scripts.fetch_long_universe import US_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import check_blacklist  # noqa: E402

EXP_DIR = ROOT_DIR / "data" / "factors" / "us_wide_expansion"
EXP_1D_DIR = EXP_DIR / "1d"
FUND_DIR = ROOT_DIR / "data" / "factors" / "fundamentals"
SEC_OUT_PATH = FUND_DIR / "us_wide_sec_pit_quarterly.csv"
EPS_OUT_PATH = FUND_DIR / "us_wide_yf_earnings_surprises.csv"

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
}

# Dual-class secondary tickers (keep primary voting/liquid class GOOGL, FOXA, NWSA)
DUAL_CLASS_EXCLUSIONS: set[str] = {"GOOG", "FOX", "NWS"}

# Exclude China ADRs & Crypto-proxy equities per user balanced blue-chip mandate + hard Crypto ban
EXCLUDED_ADR_AND_CRYPTO: set[str] = {
    # China ADRs
    "PDD", "BABA", "JD", "BIDU", "NTES", "TCOM", "LI", "XPEV", "NIO",
    "BILI", "FUTU", "BEKE", "TME", "ZTO", "YUMC", "VIPS", "HTHT", "QFIN",
    # Crypto-linked proxies
    "MSTR", "COIN", "MARA", "RIOT", "CLSK", "HUT", "WULF", "CIFR", "BITF",
}

# Curated cluster mapping for Nasdaq-100 constituents outside S&P 500
NDX_EXTRA_CLUSTERS: dict[str, str] = {
    "ALAB": "US_SEMI",
    "ARM": "US_SEMI",
    "ASML": "US_SEMI",
    "ALNY": "US_HEALTH",
    "CCEP": "US_STAPLE",
    "CRWV": "US_TECH",
    "FER": "US_IND",
    "MELI": "US_CONS",
    "NBIS": "US_TECH",
    "RKLB": "US_IND",
    "SHOP": "US_TECH",
    "SPCX": "US_IND",
    "TRI": "US_IND",
}

# 15 core high-liquidity broad/sector/defensive US ETFs (incl. P6 defensive symbols)
CORE_EXTRA_ETFS: list[UniverseSymbol] = [
    UniverseSymbol("US", "RSP", "Invesco S&P 500 Equal Weight ETF", "etf", correlation_cluster="US_BROAD"),
    UniverseSymbol("US", "IGV", "iShares Expanded Tech-Software ETF", "etf", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "CIBR", "First Trust NASDAQ Cybersecurity ETF", "etf", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "GDX", "VanEck Gold Miners ETF", "etf", correlation_cluster="US_COMMOD"),
    UniverseSymbol("US", "COPX", "Global X Copper Miners ETF", "etf", correlation_cluster="US_MAT"),
    UniverseSymbol("US", "URA", "Global X Uranium ETF", "etf", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "XOP", "SPDR S&P Oil & Gas Exploration ETF", "etf", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "ITB", "iShares U.S. Home Construction ETF", "etf", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "XHB", "SPDR S&P Homebuilders ETF", "etf", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "KBE", "SPDR S&P Bank ETF", "etf", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "SCHD", "Schwab U.S. Dividend Equity ETF", "etf", correlation_cluster="US_STAPLE"),
    UniverseSymbol("US", "USMV", "iShares MSCI USA Min Vol Factor ETF", "etf", correlation_cluster="US_BROAD"),
    UniverseSymbol("US", "SPLV", "Invesco S&P 500 Low Volatility ETF", "etf", correlation_cluster="US_BROAD"),
    UniverseSymbol("US", "SHY", "iShares 1-3 Year Treasury Bond ETF", "etf", correlation_cluster="US_RATES"),
    UniverseSymbol("US", "TIP", "iShares TIPS Bond ETF", "etf", correlation_cluster="US_RATES"),
]


def _gics_to_cluster(sector: str, sub_industry: str) -> str:
    sec = (sector or "").strip()
    sub = (sub_industry or "").strip().lower()
    if sec == "Information Technology":
        if "semiconductor" in sub:
            return "US_SEMI"
        return "US_TECH"
    if sec == "Communication Services":
        return "US_COMM"
    if sec == "Financials":
        return "US_FIN"
    if sec == "Health Care":
        return "US_HEALTH"
    if sec == "Industrials":
        return "US_IND"
    if sec == "Consumer Discretionary":
        if "automobile" in sub:
            return "US_AUTO"
        return "US_CONS"
    if sec == "Consumer Staples":
        return "US_STAPLE"
    if sec == "Energy":
        return "US_ENERGY"
    if sec == "Utilities":
        return "US_UTIL"
    if sec == "Materials":
        return "US_MAT"
    if sec == "Real Estate":
        return "US_REIT"
    return "US_OTHER"


def fetch_authoritative_us_candidates() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch official S&P 500 + Nasdaq-100 constituents and build filtered net-new candidate list."""
    existing_core = {x.symbol for x in US_LONG_UNIVERSE}

    # 1. S&P 500 via Wikipedia
    r_sp = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers=HTTP_HEADERS,
        timeout=20,
    )
    r_sp.raise_for_status()
    sp_df = pd.read_html(io.StringIO(r_sp.text))[0]
    sp_df["yf_sym"] = sp_df["Symbol"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)

    # 2. Nasdaq-100 via official Nasdaq API
    r_ndx = requests.get(
        "https://api.nasdaq.com/api/quote/list-type/nasdaq100",
        headers={**HTTP_HEADERS, "Accept": "application/json"},
        timeout=20,
    )
    r_ndx.raise_for_status()
    ndx_rows = r_ndx.json()["data"]["data"]["rows"]

    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    skipped_policy: dict[str, str] = {}

    for _, row in sp_df.iterrows():
        sym = str(row["yf_sym"]).strip()
        if not sym or sym in existing_core or sym in seen:
            continue
        if sym in DUAL_CLASS_EXCLUSIONS:
            skipped_policy[sym] = "DUAL_CLASS_DUP"
            continue
        if sym in EXCLUDED_ADR_AND_CRYPTO:
            skipped_policy[sym] = "EXCLUDED_ADR_OR_CRYPTO"
            continue
        sec = str(row.get("GICS Sector", "")).strip()
        sub = str(row.get("GICS Sub-Industry", "")).strip()
        name = str(row.get("Security", sym)).strip()
        seen.add(sym)
        candidates.append(
            {
                "symbol": sym,
                "name": name,
                "asset_class": "equity",
                "correlation_cluster": _gics_to_cluster(sec, sub),
                "gics_sector": sec,
                "gics_sub_industry": sub,
                "tier": "sp500",
            }
        )

    for row in ndx_rows:
        sym = str(row.get("symbol", "")).strip().upper().replace(".", "-")
        if not sym or sym in existing_core or sym in seen:
            continue
        if sym in DUAL_CLASS_EXCLUSIONS:
            skipped_policy[sym] = "DUAL_CLASS_DUP"
            continue
        if sym in EXCLUDED_ADR_AND_CRYPTO:
            skipped_policy[sym] = "EXCLUDED_ADR_OR_CRYPTO"
            continue
        raw_nm = str(row.get("companyName", sym)).strip()
        clean_nm = (
            raw_nm.replace(" Common Stock", "")
            .replace(" Class A", "")
            .replace(" Ordinary Shares", "")
            .replace(" American Depositary Shares", "")
            .strip()
        )
        seen.add(sym)
        candidates.append(
            {
                "symbol": sym,
                "name": clean_nm or sym,
                "asset_class": "equity",
                "correlation_cluster": NDX_EXTRA_CLUSTERS.get(sym, "US_TECH"),
                "gics_sector": "",
                "gics_sub_industry": "",
                "tier": "ndx100_extra",
            }
        )

    for etf in CORE_EXTRA_ETFS:
        if etf.symbol in existing_core or etf.symbol in seen:
            continue
        seen.add(etf.symbol)
        candidates.append(
            {
                "symbol": etf.symbol,
                "name": etf.name,
                "asset_class": "etf",
                "correlation_cluster": etf.correlation_cluster,
                "gics_sector": "ETF",
                "gics_sub_industry": "ETF",
                "tier": "core_etf",
            }
        )

    stats = {
        "sp500_total": len(sp_df),
        "ndx100_total": len(ndx_rows),
        "existing_core": len(existing_core),
        "candidates_net_new": len(candidates),
        "skipped_policy": skipped_policy,
    }
    return candidates, stats


def _extract_yf_frame(sub: pd.DataFrame, sym: str) -> pd.DataFrame:
    if sub is None or sub.empty:
        return pd.DataFrame()
    sub = sub.dropna(how="all").reset_index()
    if sub.empty:
        return pd.DataFrame()
    ts_col = "Date" if "Date" in sub.columns else ("Datetime" if "Datetime" in sub.columns else sub.columns[0])
    close_col = "Adj Close" if "Adj Close" in sub.columns and sub["Adj Close"].notna().any() else "Close"
    close_s = pd.to_numeric(sub["Close"], errors="coerce")
    adj_c = pd.to_numeric(sub[close_col], errors="coerce")
    adj_ratio = (adj_c / close_s).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    df = pd.DataFrame(
        {
            "timestamp": sub[ts_col],
            "open": pd.to_numeric(sub["Open"], errors="coerce") * adj_ratio,
            "high": pd.to_numeric(sub["High"], errors="coerce") * adj_ratio,
            "low": pd.to_numeric(sub["Low"], errors="coerce") * adj_ratio,
            "close": adj_c,
            "raw_close": close_s,
            "volume": pd.to_numeric(sub["Volume"], errors="coerce"),
            "amount": close_s * pd.to_numeric(sub["Volume"], errors="coerce"),
        }
    )
    return standardize_ohlcv(df, market="US", timeframe="1d", symbol=sym)


def download_us_5y_batch(symbols: list[str], chunk_size: int = 60, period: str = "5y") -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    out: dict[str, pd.DataFrame] = {}
    failed: dict[str, str] = {}

    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i : i + chunk_size]
        try:
            raw = yf.download(
                tickers=chunk,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
            multi = isinstance(raw.columns, pd.MultiIndex)
            for sym in chunk:
                try:
                    sub = raw[sym] if multi else raw
                    std = _extract_yf_frame(sub, sym)
                    if not std.empty:
                        out[sym] = std
                except Exception:
                    continue
        except Exception as exc:
            print(f"[US_WIDE] chunk {i}..{i+len(chunk)} error: {exc}", flush=True)
        print(f"[US_WIDE] 1d batch {min(i + chunk_size, len(symbols))}/{len(symbols)} (ok={len(out)})", flush=True)

    # Single-symbol retry for any missing symbols
    missing = [s for s in symbols if s not in out]
    if missing:
        print(f"[US_WIDE] Retrying {len(missing)} missing symbols individually...", flush=True)
        for sym in missing:
            try:
                hist = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=False)
                std = _extract_yf_frame(hist, sym)
                if not std.empty:
                    out[sym] = std
                else:
                    failed[sym] = "EMPTY_YF_HISTORY"
            except Exception as exc:
                failed[sym] = f"YF_ERR:{type(exc).__name__}:{str(exc)[:80]}"
            time.sleep(0.15)
    return out, failed


def _compute_recent_pit_series(symbol: str, cf_json: dict[str, Any], min_filed: str = "2023-01-01") -> list[dict[str, Any]]:
    """Fast causal PIT series computing only recent filings (>= min_filed, ~10x faster than 2010..2026)."""
    facts = cf_json.get("facts", {})
    min_hist = pd.Timestamp(min_filed) - pd.Timedelta(days=560)
    flow_recs: dict[str, pd.DataFrame] = {}
    for k, cands in FLOW_TAGS.items():
        u_pref = ("USD/shares",) if k == "eps_diluted" else ("USD",)
        recs = _extract_tag_records(facts, cands, u_pref)
        if recs:
            df = pd.DataFrame(recs)
            df["filed_dt"] = pd.to_datetime(df["filed"])
            df["end_dt"] = pd.to_datetime(df["end"])
            df = df[df["end_dt"] >= min_hist]
            if not df.empty:
                df["start_dt"] = pd.to_datetime(df["start"], errors="coerce")
                df["dur"] = (df["end_dt"] - df["start_dt"]).dt.days
                flow_recs[k] = df
            else:
                flow_recs[k] = pd.DataFrame()
        else:
            flow_recs[k] = pd.DataFrame()

    inst_recs: dict[str, pd.DataFrame] = {}
    for k, cands in INSTANT_TAGS.items():
        u_pref = ("shares",) if k == "shares" else ("USD",)
        recs = _extract_tag_records(facts, cands, u_pref)
        if recs:
            df = pd.DataFrame(recs)
            df["filed_dt"] = pd.to_datetime(df["filed"])
            df["end_dt"] = pd.to_datetime(df["end"])
            df = df[df["end_dt"] >= min_hist]
            inst_recs[k] = df if not df.empty else pd.DataFrame()
        else:
            inst_recs[k] = pd.DataFrame()

    anchor_frames = [d for d in [inst_recs.get("assets"), flow_recs.get("net_income")] if d is not None and not d.empty]
    if not anchor_frames:
        return []
    anchor = pd.concat([d[["filed_dt", "end_dt", "form"]] for d in anchor_frames], ignore_index=True)
    anchor = anchor[anchor["filed_dt"] >= pd.Timestamp(min_filed)]
    if anchor.empty:
        return []
    filing_events = (
        anchor.sort_values(["filed_dt", "end_dt"])
        .groupby("filed_dt", as_index=False)
        .agg({"end_dt": "max", "form": "last"})
        .sort_values("filed_dt")
        .tail(12)
    )

    def _latest_instant(df: pd.DataFrame, asof: pd.Timestamp) -> tuple[float, float]:
        if df.empty:
            return np.nan, np.nan
        sub = df[df["filed_dt"] <= asof]
        if sub.empty:
            return np.nan, np.nan
        sub = sub.sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False])
        dedup = sub.drop_duplicates("end_dt", keep="first").sort_values("end_dt")
        latest_val = float(dedup.iloc[-1]["val"])
        latest_end = dedup.iloc[-1]["end_dt"]
        yr_ago = dedup[(latest_end - dedup["end_dt"]).dt.days.between(300, 430)]
        prev_val = float(yr_ago.iloc[-1]["val"]) if not yr_ago.empty else np.nan
        return latest_val, prev_val

    def _latest_ttm_and_q(df: pd.DataFrame, asof: pd.Timestamp) -> tuple[float, float, float]:
        if df.empty:
            return np.nan, np.nan, np.nan
        sub = df[df["filed_dt"] <= asof]
        if sub.empty:
            return np.nan, np.nan, np.nan
        ann = sub[sub["dur"].between(330, 400)].sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False]).drop_duplicates("end_dt", keep="first").sort_values("end_dt")
        qtr = sub[sub["dur"].between(60, 120)].sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False]).drop_duplicates("end_dt", keep="first").sort_values("end_dt")
        ytd = sub[sub["dur"].between(150, 300)].sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False]).drop_duplicates("end_dt", keep="first").sort_values("end_dt")

        latest_q = float(qtr.iloc[-1]["val"]) if not qtr.empty else np.nan
        yoy_q = np.nan
        if not qtr.empty:
            q_end = qtr.iloc[-1]["end_dt"]
            q_prev = qtr[(q_end - qtr["end_dt"]).dt.days.between(330, 400)]
            if not q_prev.empty:
                yoy_q = float(q_prev.iloc[-1]["val"])

        latest_ann_end = ann.iloc[-1]["end_dt"] if not ann.empty else pd.Timestamp("1900-01-01")
        latest_q_end = qtr.iloc[-1]["end_dt"] if not qtr.empty else pd.Timestamp("1900-01-01")
        latest_ytd_end = ytd.iloc[-1]["end_dt"] if not ytd.empty else pd.Timestamp("1900-01-01")

        ttm = np.nan
        if not ann.empty and latest_ann_end >= latest_q_end and latest_ann_end >= latest_ytd_end:
            ttm = float(ann.iloc[-1]["val"])
        else:
            if len(qtr) >= 4:
                last4 = qtr.iloc[-4:]
                span = (last4.iloc[-1]["end_dt"] - last4.iloc[0]["end_dt"]).days
                if 230 <= span <= 320:
                    ttm = float(last4["val"].sum())
            if np.isnan(ttm) and not ann.empty and not ytd.empty and latest_ytd_end > latest_ann_end:
                ytd_cur = ytd.iloc[-1]
                ytd_prev = ytd[
                    (ytd_cur["end_dt"] - ytd["end_dt"]).dt.days.between(330, 400)
                    & ((ytd["dur"] - ytd_cur["dur"]).abs() <= 20)
                ]
                if not ytd_prev.empty:
                    ttm = float(ann.iloc[-1]["val"]) + float(ytd_cur["val"]) - float(ytd_prev.iloc[-1]["val"])
            if np.isnan(ttm) and not ann.empty and (asof - latest_ann_end).days <= 500:
                ttm = float(ann.iloc[-1]["val"])
        return ttm, latest_q, yoy_q

    rows: list[dict[str, Any]] = []
    for _, ev in filing_events.iterrows():
        asof = ev["filed_dt"]
        assets, assets_prev = _latest_instant(inst_recs["assets"], asof)
        equity, _ = _latest_instant(inst_recs["equity"], asof)
        liabilities, _ = _latest_instant(inst_recs["liabilities"], asof)
        shares, shares_prev = _latest_instant(inst_recs["shares"], asof)
        rev_ttm, rev_q, rev_q_yoy = _latest_ttm_and_q(flow_recs["revenue"], asof)
        gp_ttm, _, _ = _latest_ttm_and_q(flow_recs["gross_profit"], asof)
        op_ttm, _, _ = _latest_ttm_and_q(flow_recs["operating_income"], asof)
        ni_ttm, _, _ = _latest_ttm_and_q(flow_recs["net_income"], asof)
        cfo_ttm, _, _ = _latest_ttm_and_q(flow_recs["cfo"], asof)
        capex_ttm, _, _ = _latest_ttm_and_q(flow_recs["capex"], asof)
        eps_ttm, eps_q, eps_q_yoy = _latest_ttm_and_q(flow_recs["eps_diluted"], asof)

        fcf_ttm = (cfo_ttm - abs(capex_ttm)) if (np.isfinite(cfo_ttm) and np.isfinite(capex_ttm)) else cfo_ttm
        gross_prof = (gp_ttm / assets) if (np.isfinite(gp_ttm) and np.isfinite(assets) and assets > 0) else np.nan
        op_prof = (op_ttm / assets) if (np.isfinite(op_ttm) and np.isfinite(assets) and assets > 0) else np.nan
        roa = (ni_ttm / assets) if (np.isfinite(ni_ttm) and np.isfinite(assets) and assets > 0) else np.nan
        roe = (ni_ttm / equity) if (np.isfinite(ni_ttm) and np.isfinite(equity) and equity > 0) else np.nan
        fcf_to_assets = (fcf_ttm / assets) if (np.isfinite(fcf_ttm) and np.isfinite(assets) and assets > 0) else np.nan
        accruals = ((ni_ttm - cfo_ttm) / assets) if (np.isfinite(ni_ttm) and np.isfinite(cfo_ttm) and np.isfinite(assets) and assets > 0) else np.nan
        asset_growth = ((assets / assets_prev) - 1.0) if (np.isfinite(assets) and np.isfinite(assets_prev) and assets_prev > 0) else np.nan
        share_change = ((shares / shares_prev) - 1.0) if (np.isfinite(shares) and np.isfinite(shares_prev) and shares_prev > 0) else np.nan
        rev_yoy_pct = ((rev_q / rev_q_yoy) - 1.0) if (np.isfinite(rev_q) and np.isfinite(rev_q_yoy) and rev_q_yoy > 0) else np.nan
        eps_yoy_diff = (eps_q - eps_q_yoy) if (np.isfinite(eps_q) and np.isfinite(eps_q_yoy)) else np.nan

        rows.append(
            {
                "symbol": symbol,
                "filed_date": asof.strftime("%Y-%m-%d"),
                "effective_date": (asof + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "period_end": ev["end_dt"].strftime("%Y-%m-%d"),
                "form": ev["form"],
                "assets": assets,
                "equity": equity,
                "liabilities": liabilities,
                "shares": shares,
                "rev_ttm": rev_ttm,
                "gp_ttm": gp_ttm,
                "op_ttm": op_ttm,
                "ni_ttm": ni_ttm,
                "cfo_ttm": cfo_ttm,
                "capex_ttm": capex_ttm,
                "fcf_ttm": fcf_ttm,
                "eps_ttm": eps_ttm,
                "eps_q": eps_q,
                "eps_q_yoy_diff": eps_yoy_diff,
                "rev_q_yoy_pct": rev_yoy_pct,
                "gross_prof": gross_prof,
                "op_prof": op_prof,
                "roa": roa,
                "roe": roe,
                "fcf_to_assets": fcf_to_assets,
                "accruals": accruals,
                "asset_growth": asset_growth,
                "share_change_yoy": share_change,
            }
        )
    return rows


def fetch_sec_pit_supplemental(symbols: list[str], force: bool = False) -> tuple[int, dict[str, str]]:
    """Fetch SEC EDGAR XBRL PIT quarterly rows (>= 2023) for net-new US equities using pooled HTTP session."""
    existing_df = pd.read_csv(SEC_OUT_PATH) if (SEC_OUT_PATH.exists() and not force) else pd.DataFrame()
    base_sec = FUND_DIR / "us_sec_pit_quarterly.csv"
    base_syms = set(pd.read_csv(base_sec, usecols=["symbol"])["symbol"].unique()) if base_sec.exists() else set()
    done_syms = (set(existing_df["symbol"].unique()) if not existing_df.empty else set()) | base_syms

    todo = [s for s in symbols if s not in done_syms]
    if not todo:
        covered = int(existing_df["symbol"].nunique()) if not existing_df.empty else 0
        return covered, {}

    print(f"[US_WIDE] Fetching SEC EDGAR PIT for {len(todo)} equities (already covered={len(symbols)-len(todo)})...", flush=True)
    sess = requests.Session()
    sess.headers.update(SEC_HEADERS)
    r = sess.get("https://www.sec.gov/files/company_tickers.json", timeout=20)
    r.raise_for_status()
    td = r.json()
    ticker_to_cik: dict[str, int] = {}
    for v in td.values():
        tk = str(v["ticker"]).upper()
        ticker_to_cik[tk] = int(v["cik_str"])
        ticker_to_cik[tk.replace("-", ".")] = int(v["cik_str"])
        ticker_to_cik[tk.replace(".", "-")] = int(v["cik_str"])

    new_rows: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    ok_cnt = 0

    def _flush() -> None:
        nonlocal existing_df, new_rows
        if not new_rows:
            return
        part = pd.DataFrame(new_rows)
        merged = pd.concat([existing_df, part], ignore_index=True) if not existing_df.empty else part
        if not merged.empty:
            merged = (
                merged.sort_values(["symbol", "filed_date", "period_end"])
                .drop_duplicates(["symbol", "filed_date", "period_end"], keep="last")
                .reset_index(drop=True)
            )
            merged.to_csv(SEC_OUT_PATH, index=False, encoding="utf-8")
            existing_df = merged
        new_rows = []

    for idx, sym in enumerate(todo, 1):
        cik = ticker_to_cik.get(sym.upper()) or ticker_to_cik.get(sym.upper().replace("-", "."))
        if cik is None:
            failed[sym] = "CIK_NOT_FOUND"
            continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        try:
            resp = sess.get(url, timeout=15)
            if resp.status_code != 200:
                failed[sym] = f"HTTP_{resp.status_code}"
            else:
                recent = _compute_recent_pit_series(sym, resp.json(), min_filed="2023-01-01")
                if recent:
                    new_rows.extend(recent)
                    ok_cnt += 1
                else:
                    failed[sym] = "NO_RECENT_FILINGS"
        except Exception as exc:
            failed[sym] = f"{type(exc).__name__}:{str(exc)[:80]}"
        time.sleep(0.11)
        if idx % 25 == 0 or idx == len(todo):
            _flush()
            print(f"[US_WIDE] SEC PIT {idx}/{len(todo)} (ok={ok_cnt}, fail={len(failed)})", flush=True)

    _flush()
    covered = int(existing_df["symbol"].nunique()) if not existing_df.empty else 0
    return covered, failed


def fetch_yf_eps_supplemental(symbols: list[str], workers: int = 6, force: bool = False) -> tuple[int, dict[str, str]]:
    """Fetch recent 12 quarters of yfinance EPS surprises for net-new US equities."""
    existing_df = pd.read_csv(EPS_OUT_PATH) if (EPS_OUT_PATH.exists() and not force) else pd.DataFrame()
    base_eps = FUND_DIR / "us_yf_earnings_surprises.csv"
    base_syms = set(pd.read_csv(base_eps, usecols=["symbol"])["symbol"].unique()) if base_eps.exists() else set()
    done_syms = (set(existing_df["symbol"].unique()) if not existing_df.empty else set()) | base_syms

    todo = [s for s in symbols if s not in done_syms]
    if not todo:
        covered = int(existing_df["symbol"].nunique()) if not existing_df.empty else 0
        return covered, {}

    print(f"[US_WIDE] Fetching yfinance EPS surprises for {len(todo)} equities (workers={workers})...", flush=True)

    def _one(sym: str) -> tuple[str, list[dict[str, Any]], str]:
        try:
            ed = yf.Ticker(sym).get_earnings_dates(limit=12)
            if ed is None or ed.empty:
                return sym, [], "EMPTY"
            sub = ed.reset_index()
            dt_col = sub.columns[0]
            rows: list[dict[str, Any]] = []
            for _, row in sub.iterrows():
                rep = pd.to_numeric(row.get("Reported EPS"), errors="coerce")
                est = pd.to_numeric(row.get("EPS Estimate"), errors="coerce")
                surp = pd.to_numeric(row.get("Surprise(%)"), errors="coerce")
                if pd.isna(rep) and pd.isna(surp):
                    continue
                ts = pd.Timestamp(row[dt_col])
                if ts.tzinfo is None:
                    ts = ts.tz_localize("America/New_York")
                else:
                    ts = ts.tz_convert("America/New_York")
                ann_date = ts.normalize().tz_localize(None)
                eff_date = ann_date + pd.Timedelta(days=1)
                rows.append(
                    {
                        "symbol": sym,
                        "earnings_ts_et": ts.isoformat(),
                        "earnings_date": ann_date.strftime("%Y-%m-%d"),
                        "effective_date": eff_date.strftime("%Y-%m-%d"),
                        "eps_estimate": float(est) if pd.notna(est) else np.nan,
                        "reported_eps": float(rep) if pd.notna(rep) else np.nan,
                        "surprise_pct": float(surp) if pd.notna(surp) else np.nan,
                    }
                )
            return sym, rows, ("ok" if rows else "NO_REPORTED")
        except Exception as exc:
            return sym, [], f"{type(exc).__name__}:{str(exc)[:80]}"

    all_rows: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    ok_cnt = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, s) for s in todo]
        for fut in as_completed(futs):
            sym, rows, st = fut.result()
            done += 1
            if rows:
                all_rows.extend(rows)
                ok_cnt += 1
            else:
                failed[sym] = st
            if done % 60 == 0 or done == len(todo):
                print(f"[US_WIDE] YF EPS {done}/{len(todo)} (ok={ok_cnt}, fail={len(failed)})", flush=True)

    if all_rows:
        part = pd.DataFrame(all_rows)
        merged = pd.concat([existing_df, part], ignore_index=True) if not existing_df.empty else part
        merged = (
            merged.sort_values(["symbol", "earnings_date"])
            .drop_duplicates(["symbol", "earnings_date"], keep="last")
            .reset_index(drop=True)
        )
        merged.to_csv(EPS_OUT_PATH, index=False, encoding="utf-8")
        existing_df = merged

    covered = int(existing_df["symbol"].nunique()) if not existing_df.empty else 0
    return covered, failed


def backfill_watchlist_us_cache() -> list[str]:
    """Ensure every US watchlist symbol has a local 1d CSV in data/watchlist_cache/us/1d/."""
    wl = load_watchlist_meta("US")
    wl_dir = WATCHLIST_CACHE_DIR / "us" / "1d"
    wl_dir.mkdir(parents=True, exist_ok=True)
    missing = [s for s in wl if not (wl_dir / f"{s}.csv").exists()]
    if not missing:
        return []
    frames, _ = download_us_5y_batch(missing, chunk_size=20, period="5y")
    saved: list[str] = []
    for s, df in frames.items():
        if not df.empty:
            df.to_csv(wl_dir / f"{s}.csv", index=False, encoding="utf-8")
            saved.append(s)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch US S&P500+NDX100 balanced wide expansion")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-sec", action="store_true")
    parser.add_argument("--skip-eps", action="store_true")
    args = parser.parse_args()

    EXP_1D_DIR.mkdir(parents=True, exist_ok=True)
    FUND_DIR.mkdir(parents=True, exist_ok=True)

    candidates, cand_stats = fetch_authoritative_us_candidates()
    print(f"[US_WIDE] Candidates: {json.dumps(cand_stats, ensure_ascii=False)}", flush=True)

    # 1. Load already-cached CSVs or download 5y 1d bars
    frames: dict[str, pd.DataFrame] = {}
    to_fetch: list[str] = []
    for item in candidates:
        sym = item["symbol"]
        cp = EXP_1D_DIR / f"{sym}.csv"
        if cp.exists() and not args.force:
            try:
                df = standardize_ohlcv(pd.read_csv(cp), market="US", timeframe="1d", symbol=sym)
                if not df.empty:
                    frames[sym] = df
                    continue
            except Exception:
                pass
        to_fetch.append(sym)

    yf_failed: dict[str, str] = {}
    if to_fetch:
        fetched, yf_failed = download_us_5y_batch(to_fetch, chunk_size=60, period="5y")
        for sym, df in fetched.items():
            frames[sym] = df
            df.to_csv(EXP_1D_DIR / f"{sym}.csv", index=False, encoding="utf-8")

    # 2. Eligibility & Blacklist Gate (price >= $5, 20d avg dollar volume >= $5M, >= 60 bars)
    accepted: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {}
    for item in candidates:
        sym = item["symbol"]
        df = frames.get(sym)
        if df is None or df.empty:
            excluded[sym] = [yf_failed.get(sym, "EMPTY_1D")]
            continue
        if len(df) < 60:
            excluded[sym] = [f"INSUFFICIENT_HISTORY({len(df)}<60)"]
            bad_p = EXP_1D_DIR / f"{sym}.csv"
            if bad_p.exists():
                bad_p.unlink()
            continue
        px = float(df["raw_close"].iloc[-1])
        amt20 = float(df.tail(20)["amount"].mean()) if "amount" in df.columns else 0.0
        reasons = check_blacklist(
            {
                "market": "US",
                "symbol": sym,
                "name": item["name"],
                "asset_class": item["asset_class"],
                "entry_price": px,
                "avg_dollar_volume_20d": amt20,
                "is_otc": False,
            }
        )
        if reasons:
            excluded[sym] = reasons
            bad_p = EXP_1D_DIR / f"{sym}.csv"
            if bad_p.exists():
                bad_p.unlink()
            continue
        item_out = {
            **item,
            "is_delisted": False,
            "delisted_date": None,
            "bars_cached": len(df),
            "csv_relpath": f"data/factors/us_wide_expansion/1d/{sym}.csv",
        }
        accepted.append(item_out)

    # Save manifest early so data_loader can read it even before fundamentals finish
    (EXP_DIR / "universe_manifest.json").write_text(
        json.dumps(accepted, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Backfill missing watchlist CSV cache (NBIS, AEHR, CRDO)
    wl_backfilled = backfill_watchlist_us_cache()
    if wl_backfilled:
        print(f"[US_WIDE] Backfilled watchlist cache CSVs: {wl_backfilled}", flush=True)

    # 4. Fetch SEC PIT + yfinance EPS surprises for accepted equities
    eq_syms = [x["symbol"] for x in accepted if x["asset_class"] != "etf"]
    sec_cov, sec_fail = (0, {}) if args.skip_sec else fetch_sec_pit_supplemental(eq_syms, force=args.force)
    eps_cov, eps_fail = (0, {}) if args.skip_eps else fetch_yf_eps_supplemental(eq_syms, workers=6, force=args.force)

    meta = {
        "updated_at_utc8": now_utc8_iso(),
        "source_stats": cand_stats,
        "accepted_new": len(accepted),
        "accepted_equities": sum(1 for x in accepted if x["asset_class"] != "etf"),
        "accepted_etfs": sum(1 for x in accepted if x["asset_class"] == "etf"),
        "excluded_count": len(excluded),
        "excluded": excluded,
        "watchlist_backfilled": wl_backfilled,
        "sec_pit_covered_new": sec_cov,
        "sec_pit_failed_count": len(sec_fail),
        "sec_pit_failed_sample": dict(list(sec_fail.items())[:20]),
        "yf_eps_covered_new": eps_cov,
        "yf_eps_failed_count": len(eps_fail),
    }
    (EXP_DIR / "us_wide_expansion_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
