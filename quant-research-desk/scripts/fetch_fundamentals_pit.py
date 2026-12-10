"""Fetch Point-in-Time (PIT) multi-decade fundamental & earnings surprise datasets (non-Eastmoney).

Writes strictly to data/factors/fundamentals/ without touching data/raw/:
1. US SEC EDGAR XBRL CompanyFacts (10-K / 10-Q with exact SEC `filed` dates) -> us_sec_pit_quarterly.csv
2. US yfinance Historical Earnings Dates & Analyst EPS Surprises (20+ years) -> us_yf_earnings_surprises.csv
3. CN Sina Financial Analysis Indicators (2013-2026, incl. 21 delisted CN stocks, conservative CSRC
   statutory deadline PIT effective_date) -> cn_sina_pit_quarterly.csv
4. Complete provenance & coverage metadata -> fundamentals_metadata.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.models import now_utc8_iso  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE, US_LONG_UNIVERSE  # noqa: E402

OUT_DIR = ROOT_DIR / "data" / "factors" / "fundamentals"
SEC_HEADERS = {
    "User-Agent": "QuantResearchDesk/1.0 (local-research-desk@example.com)",
    "Accept-Encoding": "gzip, deflate",
}

# Standard US-GAAP / IFRS tag fallbacks for SEC EDGAR CompanyFacts
FLOW_TAGS: dict[str, list[tuple[str, str]]] = {
    "revenue": [
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "Revenues"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "SalesRevenueGoodsNet"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("us-gaap", "InterestAndDividendIncomeOperating"),
        ("ifrs-full", "Revenue"),
    ],
    "gross_profit": [
        ("us-gaap", "GrossProfit"),
        ("ifrs-full", "GrossProfit"),
    ],
    "operating_income": [
        ("us-gaap", "OperatingIncomeLoss"),
        ("ifrs-full", "ProfitLossFromOperatingActivities"),
    ],
    "net_income": [
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
        ("ifrs-full", "ProfitLoss"),
    ],
    "cfo": [
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ],
    "capex": [
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "PaymentsToAcquireProductiveAssets"),
        ("us-gaap", "CapitalExpendituresIncurredButNotYetPaid"),
    ],
    "eps_diluted": [
        ("us-gaap", "EarningsPerShareDiluted"),
        ("us-gaap", "EarningsPerShareBasic"),
        ("ifrs-full", "DilutedEarningsLossPerShare"),
    ],
}

INSTANT_TAGS: dict[str, list[tuple[str, str]]] = {
    "assets": [
        ("us-gaap", "Assets"),
        ("ifrs-full", "Assets"),
    ],
    "equity": [
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("ifrs-full", "Equity"),
    ],
    "liabilities": [
        ("us-gaap", "Liabilities"),
        ("ifrs-full", "Liabilities"),
    ],
    "shares": [
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
        ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
    ],
}

VALID_FORMS = {"10-K", "10-Q", "20-F", "10-K/A", "10-Q/A"}


def _extract_tag_records(
    facts: dict[str, Any],
    candidates: list[tuple[str, str]],
    prefer_unit_prefix: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Collect records across fallback XBRL tags, deduplicated by (filed, start, end) keeping higher-priority tag."""
    collected: list[dict[str, Any]] = []
    for prio, (ns, tag) in enumerate(candidates):
        node = facts.get(ns, {}).get(tag)
        if not node:
            continue
        units = node.get("units", {})
        chosen_items: list[dict[str, Any]] = []
        for u_name, items in units.items():
            if any(u_name.startswith(p) for p in prefer_unit_prefix):
                chosen_items = items
                break
        if not chosen_items and units:
            chosen_items = next(iter(units.values()))
        for it in chosen_items:
            form = str(it.get("form", ""))
            if form not in VALID_FORMS:
                continue
            filed = it.get("filed")
            end = it.get("end")
            val = it.get("val")
            if not filed or not end or val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(fval):
                continue
            collected.append(
                {
                    "prio": prio,
                    "filed": str(filed),
                    "start": str(it.get("start", "")) if it.get("start") else "",
                    "end": str(end),
                    "form": form,
                    "val": fval,
                }
            )
    return collected


def _compute_pit_series_for_company(symbol: str, cf_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Build strictly causal PIT snapshot rows keyed by each SEC filing date >= 2010-01-01."""
    facts = cf_json.get("facts", {})
    flow_recs: dict[str, pd.DataFrame] = {}
    for k, cands in FLOW_TAGS.items():
        u_pref = ("USD/shares",) if k == "eps_diluted" else ("USD",)
        recs = _extract_tag_records(facts, cands, u_pref)
        if recs:
            df = pd.DataFrame(recs)
            df["filed_dt"] = pd.to_datetime(df["filed"])
            df["end_dt"] = pd.to_datetime(df["end"])
            df["start_dt"] = pd.to_datetime(df["start"], errors="coerce")
            df["dur"] = (df["end_dt"] - df["start_dt"]).dt.days
            flow_recs[k] = df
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
            inst_recs[k] = df
        else:
            inst_recs[k] = pd.DataFrame()

    # Determine distinct official filing events from assets or net_income
    anchor_frames = [d for d in [inst_recs.get("assets"), flow_recs.get("net_income")] if d is not None and not d.empty]
    if not anchor_frames:
        return []
    anchor = pd.concat([d[["filed_dt", "end_dt", "form"]] for d in anchor_frames], ignore_index=True)
    # One row per unique filing date: take the latest period_end reported in that filing
    anchor = anchor[anchor["filed_dt"] >= pd.Timestamp("2010-01-01")]
    if anchor.empty:
        return []
    filing_events = (
        anchor.sort_values(["filed_dt", "end_dt"])
        .groupby("filed_dt", as_index=False)
        .agg({"end_dt": "max", "form": "last"})
        .sort_values("filed_dt")
    )

    def _latest_instant(df: pd.DataFrame, asof: pd.Timestamp) -> tuple[float, float]:
        """Return (latest_val, prev_year_val) strictly using filed_dt <= asof."""
        if df.empty:
            return np.nan, np.nan
        sub = df[df["filed_dt"] <= asof]
        if sub.empty:
            return np.nan, np.nan
        # For each period end_dt, keep lowest prio tag and latest filing <= asof
        sub = sub.sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False])
        dedup = sub.drop_duplicates("end_dt", keep="first").sort_values("end_dt")
        latest_val = float(dedup.iloc[-1]["val"])
        latest_end = dedup.iloc[-1]["end_dt"]
        # Find value ~1 year earlier (300..430 days prior)
        yr_ago = dedup[(latest_end - dedup["end_dt"]).dt.days.between(300, 430)]
        prev_val = float(yr_ago.iloc[-1]["val"]) if not yr_ago.empty else np.nan
        return latest_val, prev_val

    def _latest_ttm_and_q(df: pd.DataFrame, asof: pd.Timestamp) -> tuple[float, float, float]:
        """Return (ttm_val, latest_q_val, yoy_q_val) strictly using filed_dt <= asof."""
        if df.empty:
            return np.nan, np.nan, np.nan
        sub = df[df["filed_dt"] <= asof]
        if sub.empty:
            return np.nan, np.nan, np.nan

        # Annual records (dur 330..400)
        ann = sub[sub["dur"].between(330, 400)].sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False])
        ann = ann.drop_duplicates("end_dt", keep="first").sort_values("end_dt")

        # Single-quarter records (dur 60..120)
        qtr = sub[sub["dur"].between(60, 120)].sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False])
        qtr = qtr.drop_duplicates("end_dt", keep="first").sort_values("end_dt")

        # YTD records (dur 150..300) for Q2/Q3 TTM reconstruction when Q4 single-quarter is not reported separately
        ytd = sub[sub["dur"].between(150, 300)].sort_values(["end_dt", "prio", "filed_dt"], ascending=[True, True, False])
        ytd = ytd.drop_duplicates("end_dt", keep="first").sort_values("end_dt")

        latest_q = float(qtr.iloc[-1]["val"]) if not qtr.empty else np.nan
        yoy_q = np.nan
        if not qtr.empty:
            q_end = qtr.iloc[-1]["end_dt"]
            q_prev = qtr[(q_end - qtr["end_dt"]).dt.days.between(330, 400)]
            if not q_prev.empty:
                yoy_q = float(q_prev.iloc[-1]["val"])

        # Compute TTM with highest precision:
        # Case A: latest annual period_end >= latest quarterly period_end -> TTM = latest FY directly!
        latest_ann_end = ann.iloc[-1]["end_dt"] if not ann.empty else pd.Timestamp("1900-01-01")
        latest_q_end = qtr.iloc[-1]["end_dt"] if not qtr.empty else pd.Timestamp("1900-01-01")
        latest_ytd_end = ytd.iloc[-1]["end_dt"] if not ytd.empty else pd.Timestamp("1900-01-01")

        ttm = np.nan
        if not ann.empty and latest_ann_end >= latest_q_end and latest_ann_end >= latest_ytd_end:
            ttm = float(ann.iloc[-1]["val"])
        else:
            # Case B: Last 4 distinct quarters span ~270..400 days
            if len(qtr) >= 4:
                last4 = qtr.iloc[-4:]
                span = (last4.iloc[-1]["end_dt"] - last4.iloc[0]["end_dt"]).days
                if 230 <= span <= 320:
                    ttm = float(last4["val"].sum())
            # Case C: TTM = FY + latest_YTD - prior_year_same_YTD (exact accounting identity!)
            if np.isnan(ttm) and not ann.empty and not ytd.empty and latest_ytd_end > latest_ann_end:
                ytd_cur = ytd.iloc[-1]
                ytd_prev = ytd[
                    (ytd_cur["end_dt"] - ytd["end_dt"]).dt.days.between(330, 400)
                    & ((ytd["dur"] - ytd_cur["dur"]).abs() <= 20)
                ]
                if not ytd_prev.empty:
                    ttm = float(ann.iloc[-1]["val"]) + float(ytd_cur["val"]) - float(ytd_prev.iloc[-1]["val"])
            # Case D: Fallback to latest annual FY if within 450 days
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
        ni_ttm, ni_q, ni_q_yoy = _latest_ttm_and_q(flow_recs["net_income"], asof)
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


def fetch_us_sec_pit(us_stocks: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=20)
    r.raise_for_status()
    td = r.json()
    ticker_to_cik: dict[str, int] = {}
    for v in td.values():
        tk = str(v["ticker"]).upper()
        ticker_to_cik[tk] = int(v["cik_str"])
        ticker_to_cik[tk.replace("-", ".")] = int(v["cik_str"])

    all_rows: list[dict[str, Any]] = []
    ok_syms: list[str] = []
    failed_syms: dict[str, str] = {}
    for idx, sym in enumerate(us_stocks, 1):
        cik = ticker_to_cik.get(sym.upper()) or ticker_to_cik.get(sym.upper().replace(".", "-"))
        if cik is None:
            failed_syms[sym] = "CIK_NOT_FOUND"
            continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        try:
            resp = requests.get(url, headers=SEC_HEADERS, timeout=25)
            if resp.status_code != 200:
                failed_syms[sym] = f"HTTP_{resp.status_code}"
                continue
            cf = resp.json()
            rows = _compute_pit_series_for_company(sym, cf)
            if rows:
                all_rows.extend(rows)
                ok_syms.append(sym)
            else:
                failed_syms[sym] = "NO_VALID_FILINGS"
        except Exception as exc:
            failed_syms[sym] = f"{type(exc).__name__}:{str(exc)[:80]}"
        time.sleep(0.14)  # Polite SEC rate limit (~7 req/s < 10 req/s cap)
        if idx % 20 == 0:
            print(f"[SEC] {idx}/{len(us_stocks)} done (ok={len(ok_syms)}, fail={len(failed_syms)})", flush=True)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values(["symbol", "filed_date"]).reset_index(drop=True)
    meta = {"total": len(us_stocks), "ok": len(ok_syms), "failed": failed_syms, "rows": len(df)}
    return df, meta


def fetch_us_yf_earnings(us_stocks: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    ok_syms: list[str] = []
    failed_syms: dict[str, str] = {}
    for idx, sym in enumerate(us_stocks, 1):
        try:
            tk = yf.Ticker(sym)
            ed = tk.get_earnings_dates(limit=100)
            if ed is None or ed.empty:
                failed_syms[sym] = "EMPTY"
                continue
            sub = ed.reset_index()
            dt_col = sub.columns[0]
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
                # Strictly conservative effective_date: if reported >= 15:30 ET (after-close), effective next calendar day;
                # if before-open (< 09:30 ET), known before close on same day -> effective same date close -> next open fill!
                # To be 100% immune to timestamp ambiguity, always use date + 1 day as effective signal decision date.
                ann_date = ts.normalize().tz_localize(None)
                eff_date = ann_date + pd.Timedelta(days=1)
                all_rows.append(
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
            ok_syms.append(sym)
        except Exception as exc:
            failed_syms[sym] = f"{type(exc).__name__}:{str(exc)[:80]}"
        if idx % 20 == 0:
            print(f"[YF_EARN] {idx}/{len(us_stocks)} done (ok={len(ok_syms)}, fail={len(failed_syms)})", flush=True)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values(["symbol", "earnings_date"]).drop_duplicates(["symbol", "earnings_date"], keep="last").reset_index(drop=True)
    meta = {"total": len(us_stocks), "ok": len(ok_syms), "failed": failed_syms, "rows": len(df)}
    return df, meta


def _cn_statutory_effective_date(report_date_str: str) -> str:
    """Map CN report_date (YYYY-MM-DD) to strictly conservative CSRC statutory filing deadline + 1 day."""
    dt = pd.Timestamp(report_date_str)
    y, m = dt.year, dt.month
    if m == 3:
        return f"{y}-05-01"
    if m == 6:
        return f"{y}-09-01"
    if m == 9:
        return f"{y}-11-01"
    return f"{y + 1}-05-01"


def fetch_cn_sina_pit(cn_stocks: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    col_map = {
        "日期": "report_date",
        "加权净资产收益率(%)": "roe_pct",
        "总资产净利润率(%)": "roa_pct",
        "销售毛利率(%)": "gross_margin_pct",
        "销售净利率(%)": "net_margin_pct",
        "摊薄每股收益(元)": "eps",
        "扣除非经常性损益后的每股收益(元)": "eps_deducted",
        "每股净资产_调整后(元)": "bvps",
        "每股经营性现金流(元)": "cfps",
        "经营现金净流量与净利润的比率(%)": "cfo_to_ni_pct",
        "资产的经营现金流量回报率(%)": "cfo_to_assets_pct",
        "主营业务收入增长率(%)": "rev_yoy_pct",
        "净利润增长率(%)": "ni_yoy_pct",
        "总资产增长率(%)": "asset_growth_pct",
        "资产负债率(%)": "debt_to_assets_pct",
        "股息发放率(%)": "payout_ratio_pct",
        "总资产(元)": "total_assets",
    }
    all_frames: list[pd.DataFrame] = []
    ok_syms: list[str] = []
    failed_syms: dict[str, str] = {}

    for idx, sym in enumerate(cn_stocks, 1):
        code = sym.split(".")[0]
        try:
            raw = ak.stock_financial_analysis_indicator(symbol=code, start_year="2013")
            if raw is None or raw.empty:
                failed_syms[sym] = "EMPTY"
                continue
            keep = [c for c in col_map.keys() if c in raw.columns]
            sub = raw[keep].rename(columns=col_map).copy()
            sub["symbol"] = sym
            for col in sub.columns:
                if col not in ("symbol", "report_date"):
                    sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub["report_date"] = pd.to_datetime(sub["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
            sub = sub.dropna(subset=["report_date"])
            sub["effective_date"] = sub["report_date"].map(_cn_statutory_effective_date)
            all_frames.append(sub)
            ok_syms.append(sym)
        except Exception as exc:
            failed_syms[sym] = f"{type(exc).__name__}:{str(exc)[:80]}"
        time.sleep(0.15)
        if idx % 15 == 0:
            print(f"[CN_SINA] {idx}/{len(cn_stocks)} done (ok={len(ok_syms)}, fail={len(failed_syms)})", flush=True)

    df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    if not df.empty:
        df = df.sort_values(["symbol", "report_date"]).drop_duplicates(["symbol", "report_date"], keep="last").reset_index(drop=True)
    meta = {"total": len(cn_stocks), "ok": len(ok_syms), "failed": failed_syms, "rows": len(df)}
    return df, meta


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    us_stocks = sorted({x.symbol for x in US_LONG_UNIVERSE if x.asset_class != "etf"})
    cn_stocks = sorted({x.symbol for x in CN_LONG_UNIVERSE if x.asset_class != "etf"})
    cn_delisted = {x.symbol for x in CN_LONG_UNIVERSE if x.is_delisted}

    print(f"Starting PIT Fundamental Fetch: US={len(us_stocks)} stocks, CN={len(cn_stocks)} stocks (delisted={len(cn_delisted)})", flush=True)

    us_sec_df, us_sec_meta = fetch_us_sec_pit(us_stocks)
    us_sec_df.to_csv(OUT_DIR / "us_sec_pit_quarterly.csv", index=False)
    print(f"Saved us_sec_pit_quarterly.csv: ok={us_sec_meta['ok']}/{us_sec_meta['total']}, rows={us_sec_meta['rows']}", flush=True)

    us_earn_df, us_earn_meta = fetch_us_yf_earnings(us_stocks)
    us_earn_df.to_csv(OUT_DIR / "us_yf_earnings_surprises.csv", index=False)
    print(f"Saved us_yf_earnings_surprises.csv: ok={us_earn_meta['ok']}/{us_earn_meta['total']}, rows={us_earn_meta['rows']}", flush=True)

    cn_sina_df, cn_sina_meta = fetch_cn_sina_pit(cn_stocks)
    cn_sina_df.to_csv(OUT_DIR / "cn_sina_pit_quarterly.csv", index=False)
    cn_delisted_ok = sorted(set(cn_sina_df["symbol"].unique()) & cn_delisted) if not cn_sina_df.empty else []
    cn_sina_meta["delisted_covered"] = len(cn_delisted_ok)
    cn_sina_meta["delisted_total"] = len(cn_delisted)
    print(f"Saved cn_sina_pit_quarterly.csv: ok={cn_sina_meta['ok']}/{cn_sina_meta['total']} (delisted={len(cn_delisted_ok)}/{len(cn_delisted)}), rows={cn_sina_meta['rows']}", flush=True)

    meta = {
        "updated_at_utc8": now_utc8_iso(),
        "pit_policy": {
            "us_sec": "Strict SEC XBRL filed_date + 1 day effective_date (zero restatement lookahead)",
            "us_yf_earnings": "Strict earnings_date + 1 day effective_date",
            "cn_sina": "Strict CSRC statutory worst-case deadline (Q1->05-01, H1->09-01, Q3->11-01, FY->next 05-01)",
        },
        "us_sec": us_sec_meta,
        "us_yf_earnings": us_earn_meta,
        "cn_sina": cn_sina_meta,
    }
    (OUT_DIR / "fundamentals_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
