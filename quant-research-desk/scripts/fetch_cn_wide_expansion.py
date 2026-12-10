"""Build wide A-share expansion universe (CSI 300 + CSI 500 active equities + 11 Sector ETFs).

Strictly non-destructive:
- Never touches `data/raw/`, `data/factors/cn_wide_160/`, `data/factors/cn_tech_expansion/`,
  or baseline PIT fundamental CSVs.
- Fetches official CSI 300 (000300) + CSI 500 (000905) constituents from CSIndex and maps
  every stock to its exact Shenwan 2021 industry cluster via `ak.stock_industry_clf_hist_sw()`.
- Stores 5y geometric-qfq 1d CSVs via Tencent (non-Eastmoney) under
  `data/factors/cn_wide_expansion/1d/` and manifest under
  `data/factors/cn_wide_expansion/universe_manifest.json`.
- Stores supplemental Sina PIT quarterly fundamentals (>= 2022) under
  `data/factors/fundamentals/cn_sina_pit_quarterly_wide800.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Unverified HTTPS request")

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.data_engineer import (  # noqa: E402
    _build_geometric_qfq_frame,
    _cn_tx_symbol,
    _with_retry,
    standardize_ohlcv,
)
from desk.models import UniverseSymbol, now_utc8_iso  # noqa: E402
from scripts.fetch_cn_tech_expansion import CN_TECH_EXPANSION  # noqa: E402
from scripts.fetch_cn_wide_universe import CN_WIDE_EXPANSION, SINA_COL_MAP  # noqa: E402
from scripts.fetch_fundamentals_pit import _cn_statutory_effective_date  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import check_blacklist  # noqa: E402

EXP_DIR = ROOT_DIR / "data" / "factors" / "cn_wide_expansion"
EXP_1D_DIR = EXP_DIR / "1d"
FUND_DIR = ROOT_DIR / "data" / "factors" / "fundamentals"
PIT_OUT_PATH = FUND_DIR / "cn_sina_pit_quarterly_wide800.csv"

START_DATE = "20210101"
END_DATE = "20261202"

# 11 core CN sector ETFs to sharpen RRG sector rotation & defensive coverage
CORE_CN_EXTRA_ETFS: list[UniverseSymbol] = [
    UniverseSymbol("CN", "512400.SH", "有色金属ETF", "etf", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "515030.SH", "新能源车ETF", "etf", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "516160.SH", "新能源ETF", "etf", correlation_cluster="CN_BATT"),
    UniverseSymbol("CN", "562500.SH", "机器人ETF", "etf", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "512170.SH", "医疗ETF", "etf", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "159819.SZ", "人工智能ETF", "etf", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "159928.SZ", "消费ETF", "etf", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "515220.SH", "煤炭ETF", "etf", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "512200.SH", "房地产ETF", "etf", correlation_cluster="CN_REAL"),
    UniverseSymbol("CN", "512980.SH", "传媒ETF", "etf", correlation_cluster="CN_MEDIA"),
    UniverseSymbol("CN", "159611.SZ", "电力ETF", "etf", correlation_cluster="CN_UTIL"),
]


def _sw_code_to_cluster(sw_code: str) -> str:
    """Map Shenwan 2021 6-digit industry code to canonical CN_* correlation cluster."""
    c = str(sw_code or "").strip()
    if len(c) < 2:
        return "CN_OTHER"
    p4 = c[:4]
    p2 = c[:2]

    # Exact 4-digit sub-industry overrides verified against existing universe
    if p4 == "2701":
        return "CN_SEMI"
    if p4 == "4901":
        return "CN_BROKER"
    if p4 == "4902":
        return "CN_INS"
    if p4 == "4903":
        return "CN_FIN"
    if p4 in {"6305", "6306"}:
        return "CN_SOLAR"
    if p4 in {"6307", "2406"}:
        return "CN_BATT"
    if p4 == "6308":
        return "CN_UTIL"
    if p4 == "2404":
        return "CN_GOLD"

    p2_map: dict[str, str] = {
        "11": "CN_CONS",     # 农林牧渔
        "22": "CN_MAT",      # 基础化工
        "23": "CN_MAT",      # 钢铁
        "24": "CN_RES",      # 有色金属
        "27": "CN_TECH",     # 电子(非半导体)
        "28": "CN_AUTO",     # 汽车
        "33": "CN_CONS",     # 家用电器
        "34": "CN_CONS",     # 食品饮料
        "35": "CN_CONS",     # 纺织服饰
        "36": "CN_CONS",     # 轻工制造
        "37": "CN_PHARMA",   # 医药生物
        "41": "CN_UTIL",     # 公用事业
        "42": "CN_TRANS",    # 交通运输
        "43": "CN_REAL",     # 房地产
        "45": "CN_CONS",     # 商贸零售
        "46": "CN_CONS",     # 社会服务
        "48": "CN_BANK",     # 银行
        "49": "CN_FIN",      # 非银金融
        "51": "CN_IND",      # 综合
        "61": "CN_MAT",      # 建筑材料
        "62": "CN_IND",      # 建筑装饰
        "63": "CN_IND",      # 电力设备(其余自动化/电机/电源)
        "64": "CN_IND",      # 机械设备
        "65": "CN_DEFENSE",  # 国防军工
        "71": "CN_TECH",     # 计算机
        "72": "CN_MEDIA",    # 传媒(独立于硬科技CN_COMM)
        "73": "CN_COMM",     # 通信
        "74": "CN_ENERGY",   # 煤炭
        "75": "CN_ENERGY",   # 石油石化
        "76": "CN_UTIL",     # 环保
        "77": "CN_CONS",     # 美容护理
    }
    return p2_map.get(p2, "CN_OTHER")


def _to_cn_sym(code: str) -> str:
    c = str(code).strip().zfill(6)
    return f"{c}.SH" if c.startswith(("6", "5", "9")) else f"{c}.SZ"


def fetch_authoritative_cn_candidates() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch official CSI 300 + CSI 500 constituents + Shenwan industry codes and dedup."""
    existing_syms = (
        {x.symbol for x in CN_LONG_UNIVERSE}
        | {x.symbol for x in CN_WIDE_EXPANSION}
        | {x.symbol for x in CN_TECH_EXPANSION}
        | {"511010.SH", "511260.SH"}
    )

    csi300 = ak.index_stock_cons_csindex(symbol="000300")
    csi500 = ak.index_stock_cons_csindex(symbol="000905")

    sw_hist = ak.stock_industry_clf_hist_sw()
    sw_hist = sw_hist.sort_values(["symbol", "start_date", "update_time"]).drop_duplicates("symbol", keep="last")
    sw_map = dict(zip(sw_hist["symbol"].astype(str).str.zfill(6), sw_hist["industry_code"].astype(str)))

    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []

    for tier, df in (("csi300", csi300), ("csi500", csi500)):
        for _, row in df.iterrows():
            code6 = str(row["成分券代码"]).strip().zfill(6)
            sym = _to_cn_sym(code6)
            name = str(row["成分券名称"]).strip()
            if sym in existing_syms or sym in seen:
                continue
            if "ST" in name.upper() or "退" in name:
                continue
            sw_code = sw_map.get(code6, "")
            seen.add(sym)
            candidates.append(
                {
                    "symbol": sym,
                    "name": name,
                    "asset_class": "equity",
                    "correlation_cluster": _sw_code_to_cluster(sw_code),
                    "sw_industry_code": sw_code,
                    "tier": tier,
                }
            )

    for etf in CORE_CN_EXTRA_ETFS:
        if etf.symbol in existing_syms or etf.symbol in seen:
            continue
        seen.add(etf.symbol)
        candidates.append(
            {
                "symbol": etf.symbol,
                "name": etf.name,
                "asset_class": "etf",
                "correlation_cluster": etf.correlation_cluster,
                "sw_industry_code": "",
                "tier": "sector_etf",
            }
        )

    stats = {
        "csi300_total": len(csi300),
        "csi500_total": len(csi500),
        "existing_syms": len(existing_syms),
        "candidates_net_new": len(candidates),
        "etfs_added": sum(1 for x in candidates if x["asset_class"] == "etf"),
    }
    return candidates, stats


def fetch_tx_1d_5y(symbol: str, asset_class: str = "equity") -> tuple[pd.DataFrame, str]:
    """Fetch 5y CN stock or ETF 1d bars via Tencent (non-Eastmoney)."""
    tx_sym = _cn_tx_symbol(symbol)
    if asset_class == "etf":
        qfq_tx = _with_retry(
            lambda: ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=START_DATE, end_date=END_DATE, adjust="qfq"),
            retries=3,
            delay_sec=0.8,
        )
        if qfq_tx is None or qfq_tx.empty:
            return pd.DataFrame(), f"tx_etf_empty:{symbol}"
        qfq_tx = qfq_tx.copy()
        close = pd.to_numeric(qfq_tx["close"], errors="coerce")
        vol = pd.to_numeric(qfq_tx["volume"], errors="coerce")
        amt = pd.to_numeric(qfq_tx["amount"], errors="coerce") if "amount" in qfq_tx.columns else (close * vol)
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(qfq_tx["date"]),
                "open": pd.to_numeric(qfq_tx["open"], errors="coerce"),
                "high": pd.to_numeric(qfq_tx["high"], errors="coerce"),
                "low": pd.to_numeric(qfq_tx["low"], errors="coerce"),
                "close": close,
                "raw_close": close,
                "volume": vol,
                "amount": np.where(amt.notna() & (amt > 0), amt, close * vol),
            }
        )
        return standardize_ohlcv(df, market="CN", timeframe="1d", symbol=symbol), f"tx_etf_qfq:{symbol}"

    hfq_tx = _with_retry(
        lambda: ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=START_DATE, end_date=END_DATE, adjust="hfq"),
        retries=3,
        delay_sec=0.8,
    )
    raw_tx = _with_retry(
        lambda: ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=START_DATE, end_date=END_DATE, adjust=""),
        retries=3,
        delay_sec=0.8,
    )
    if hfq_tx is None or hfq_tx.empty or raw_tx is None or raw_tx.empty:
        return pd.DataFrame(), f"tx_empty:{symbol}"

    hfq_tx = hfq_tx.copy()
    raw_tx = raw_tx.copy()
    hfq_tx["date"] = pd.to_datetime(hfq_tx["date"]).dt.strftime("%Y-%m-%d")
    raw_tx["date"] = pd.to_datetime(raw_tx["date"]).dt.strftime("%Y-%m-%d")
    merged = (
        pd.merge(
            hfq_tx.drop_duplicates("date"),
            raw_tx[["date", "close"]].drop_duplicates("date").rename(columns={"close": "_raw_close"}),
            on="date",
            how="inner",
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    if merged.empty:
        return pd.DataFrame(), f"tx_merge_empty:{symbol}"

    raw_aligned = pd.DataFrame({"close": merged["_raw_close"]})
    df = _build_geometric_qfq_frame(
        merged, raw_aligned, "date", "open", "high", "low", "close", "volume", "amount", 1.0
    )
    return standardize_ohlcv(df, market="CN", timeframe="1d", symbol=symbol), f"tx_geo:{symbol}"


def fetch_single_sina_pit_recent(symbol: str, start_year: str = "2022") -> tuple[pd.DataFrame, str]:
    code = symbol.split(".")[0]
    raw = _with_retry(
        lambda: ak.stock_financial_analysis_indicator(symbol=code, start_year=start_year),
        retries=2,
        delay_sec=0.8,
    )
    if raw is None or raw.empty:
        return pd.DataFrame(), f"sina_empty:{symbol}"
    keep = [c for c in SINA_COL_MAP.keys() if c in raw.columns]
    sub = raw[keep].rename(columns=SINA_COL_MAP).copy()
    sub["symbol"] = symbol
    for col in sub.columns:
        if col not in ("symbol", "report_date"):
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub["report_date"] = pd.to_datetime(sub["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    sub = sub.dropna(subset=["report_date"])
    sub["effective_date"] = sub["report_date"].map(_cn_statutory_effective_date)
    return sub, "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch CN CSI300+CSI500 wide expansion")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sina-workers", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-pit", action="store_true")
    args = parser.parse_args()

    EXP_1D_DIR.mkdir(parents=True, exist_ok=True)
    FUND_DIR.mkdir(parents=True, exist_ok=True)

    candidates, cand_stats = fetch_authoritative_cn_candidates()
    print(f"[CN_WIDE] Candidates: {json.dumps(cand_stats, ensure_ascii=False)}", flush=True)

    # 1. Load cached 1d CSVs or fetch via Tencent
    frames: dict[str, pd.DataFrame] = {}
    tx_failed: dict[str, str] = {}
    to_fetch: list[dict[str, Any]] = []

    for item in candidates:
        sym = item["symbol"]
        cp = EXP_1D_DIR / f"{sym}.csv"
        if cp.exists() and not args.force:
            try:
                df = standardize_ohlcv(pd.read_csv(cp), market="CN", timeframe="1d", symbol=sym)
                if not df.empty:
                    frames[sym] = df
                    continue
            except Exception:
                pass
        to_fetch.append(item)

    if to_fetch:
        print(f"[CN_WIDE] Fetching 5y 1d history for {len(to_fetch)} symbols (workers={args.workers})...", flush=True)

        def _tx_worker(it: dict[str, Any]) -> tuple[str, pd.DataFrame, str]:
            try:
                df, src = fetch_tx_1d_5y(it["symbol"], it["asset_class"])
                return it["symbol"], df, src
            except Exception as exc:
                return it["symbol"], pd.DataFrame(), f"ERR:{type(exc).__name__}:{str(exc)[:100]}"

        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_tx_worker, it) for it in to_fetch]
            for fut in as_completed(futs):
                sym, df, src = fut.result()
                done += 1
                if df is not None and not df.empty:
                    frames[sym] = df
                    df.to_csv(EXP_1D_DIR / f"{sym}.csv", index=False, encoding="utf-8")
                else:
                    tx_failed[sym] = src
                if done % 60 == 0 or done == len(to_fetch):
                    print(f"[CN_WIDE] 1d progress {done}/{len(to_fetch)} (ok={len(frames)}, fail={len(tx_failed)})", flush=True)

    # 2. Eligibility & Blacklist Gate (non-ST, >= ¥2, >= ¥30M 20d turnover, >= 60 bars)
    accepted: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {}
    for item in candidates:
        sym = item["symbol"]
        df = frames.get(sym)
        if df is None or df.empty:
            excluded[sym] = [tx_failed.get(sym, "EMPTY_1D")]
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
                "market": "CN",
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
        accepted.append(
            {
                **item,
                "is_delisted": False,
                "delisted_date": None,
                "bars_cached": len(df),
                "csv_relpath": f"data/factors/cn_wide_expansion/1d/{sym}.csv",
            }
        )

    # Persist manifest early
    (EXP_DIR / "universe_manifest.json").write_text(
        json.dumps(accepted, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. Fetch Sina PIT quarterly fundamentals (>= 2022) with checkpoint flush
    pit_covered = 0
    pit_rows = 0
    pit_failed: dict[str, str] = {}
    if not args.skip_pit:
        existing_pit = pd.read_csv(PIT_OUT_PATH) if (PIT_OUT_PATH.exists() and not args.force) else pd.DataFrame()
        cached_syms = set(existing_pit["symbol"].unique()) if not existing_pit.empty else set()
        eq_needed = [x["symbol"] for x in accepted if x["asset_class"] != "etf" and x["symbol"] not in cached_syms]

        new_parts: list[pd.DataFrame] = []

        def _flush_pit() -> None:
            nonlocal existing_pit, new_parts
            if not new_parts:
                return
            parts = ([existing_pit] if not existing_pit.empty else []) + new_parts
            merged = (
                pd.concat(parts, ignore_index=True)
                .sort_values(["symbol", "report_date"])
                .drop_duplicates(["symbol", "report_date"], keep="last")
                .reset_index(drop=True)
            )
            merged.to_csv(PIT_OUT_PATH, index=False, encoding="utf-8")
            existing_pit = merged
            new_parts = []

        if eq_needed:
            print(f"[CN_WIDE] Fetching Sina PIT fundamentals for {len(eq_needed)} equities (workers={args.sina_workers})...", flush=True)

            def _sina_worker(sym: str) -> tuple[str, pd.DataFrame, str]:
                try:
                    time.sleep(0.05)
                    df, st = fetch_single_sina_pit_recent(sym, start_year="2022")
                    return sym, df, st
                except Exception as exc:
                    return sym, pd.DataFrame(), f"ERR:{type(exc).__name__}:{str(exc)[:100]}"

            done = 0
            ok_cnt = 0
            with ThreadPoolExecutor(max_workers=args.sina_workers) as pool:
                futs = [pool.submit(_sina_worker, s) for s in eq_needed]
                for fut in as_completed(futs):
                    sym, df, st = fut.result()
                    done += 1
                    if df is not None and not df.empty:
                        new_parts.append(df)
                        ok_cnt += 1
                    else:
                        pit_failed[sym] = st
                    if done % 60 == 0 or done == len(eq_needed):
                        _flush_pit()
                        print(f"[CN_WIDE] Sina PIT {done}/{len(eq_needed)} (ok={ok_cnt}, fail={len(pit_failed)})", flush=True)
            _flush_pit()

        if not existing_pit.empty:
            pit_covered = int(existing_pit["symbol"].nunique())
            pit_rows = len(existing_pit)

    meta = {
        "updated_at_utc8": now_utc8_iso(),
        "source_stats": cand_stats,
        "accepted_new": len(accepted),
        "accepted_equities": sum(1 for x in accepted if x["asset_class"] != "etf"),
        "accepted_etfs": sum(1 for x in accepted if x["asset_class"] == "etf"),
        "excluded_count": len(excluded),
        "excluded_sample": dict(list(excluded.items())[:25]),
        "tx_failed_count": len(tx_failed),
        "pit_equities_covered": pit_covered,
        "pit_rows": pit_rows,
        "pit_failed_count": len(pit_failed),
        "pit_failed_sample": dict(list(pit_failed.items())[:20]),
    }
    (EXP_DIR / "cn_wide_expansion_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
