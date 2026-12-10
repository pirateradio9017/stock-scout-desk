"""Build dedicated CN Hard-Tech & Screenshot Hardware Expansion Universe (120 symbols).

Strictly non-destructive:
- Never touches `data/raw/`, `data/factors/cn_wide_160/`, or baseline PIT CSVs.
- Stores 1d geometric-qfq + raw_close CSVs under `data/factors/cn_tech_expansion/1d/`
  and manifest under `data/factors/cn_tech_expansion/universe_manifest.json`.
- Stores supplemental Sina PIT quarterly fundamentals under
  `data/factors/fundamentals/cn_sina_pit_quarterly_tech_exp.csv`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd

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
from scripts.fetch_cn_wide_universe import CN_WIDE_EXPANSION, fetch_single_sina_pit  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE  # noqa: E402
from scripts.risk_gate import check_blacklist  # noqa: E402

TECH_EXP_DIR = ROOT_DIR / "data" / "factors" / "cn_tech_expansion"
TECH_EXP_1D_DIR = TECH_EXP_DIR / "1d"
FUND_DIR = ROOT_DIR / "data" / "factors" / "fundamentals"
TECH_PIT_PATH = FUND_DIR / "cn_sina_pit_quarterly_tech_exp.csv"

START_DATE = "20200101"
END_DATE = "20261202"

# 1. All 84 net-new A-share hardware/tech equities from user's 7 screenshots (#1..#93)
# (Excluding HK1888 & HK0148 which are HK stocks, and 7 A-shares already in baseline/wide160:
#  600176.SH, 600183.SH, 002281.SZ, 601138.SH, 603986.SH, 002185.SZ, 600584.SH)
SCREENSHOT_TECH_ITEMS: list[UniverseSymbol] = [
    # Rows 1-15
    UniverseSymbol("CN", "605488.SH", "福莱新材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "605058.SH", "澳弘电子", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "603773.SH", "沃格光电", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300395.SZ", "菲利华", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "600641.SH", "先导基电", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300489.SZ", "光智科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002815.SZ", "崇达技术", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "603002.SH", "宏昌电子", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600601.SH", "方正科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301251.SZ", "威尔高", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600206.SH", "有研新材", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603186.SH", "华正新材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002436.SZ", "兴森科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300179.SZ", "四方达", "equity", correlation_cluster="CN_SEMI"),
    # Rows 16-30
    UniverseSymbol("CN", "301021.SZ", "英诺激光", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "600172.SH", "黄河旋风", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002636.SZ", "金安国纪", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301377.SZ", "鼎泰高科", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "603256.SH", "宏和科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301526.SZ", "国际复材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "603228.SH", "景旺电子", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "601869.SH", "长飞光纤", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "300548.SZ", "长芯博创", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "600487.SH", "亨通光电", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "603083.SH", "剑桥科技", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "002384.SZ", "东山精密", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300757.SZ", "罗博特科", "equity", correlation_cluster="CN_SEMI"),
    # Rows 31-45
    UniverseSymbol("CN", "000636.SZ", "风华高科", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300408.SZ", "三环集团", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300975.SZ", "商络电子", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301486.SZ", "致尚科技", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "002585.SZ", "双星新材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600330.SH", "天通股份", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "000021.SZ", "深科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603270.SH", "金帝股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002536.SZ", "飞龙股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300936.SZ", "中英科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002886.SZ", "沃特股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301591.SZ", "肯特股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301511.SZ", "德福科技", "equity", correlation_cluster="CN_TECH"),
    # Rows 46-60
    UniverseSymbol("CN", "601208.SH", "东材科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "605589.SH", "圣泉集团", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "688519.SH", "南亚新材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "688300.SH", "联瑞新材", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603124.SH", "江南新材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "688020.SH", "方邦股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "688603.SH", "天承科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300620.SZ", "光库科技", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "002297.SZ", "博云新材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "000657.SZ", "中钨高新", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002837.SZ", "英维克", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002600.SZ", "领益智造", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002463.SZ", "沪电股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "603296.SH", "华勤技术", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301389.SZ", "隆扬电子", "equity", correlation_cluster="CN_TECH"),
    # Rows 61-75
    UniverseSymbol("CN", "301319.SZ", "唯特偶", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300684.SZ", "中石科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300570.SZ", "太辰光", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "002138.SZ", "顺络电子", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300726.SZ", "宏达电子", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002916.SZ", "深南电路", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600110.SH", "诺德股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "301217.SZ", "铜冠铜箔", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "603078.SH", "江化微", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300263.SZ", "隆华科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "601958.SH", "金钼股份", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "002428.SZ", "云南锗业", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300346.SZ", "南大光电", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603650.SH", "彤程新材", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603690.SH", "至纯科技", "equity", correlation_cluster="CN_SEMI"),
    # Rows 76-93
    UniverseSymbol("CN", "301176.SZ", "逸豪新材", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600667.SH", "太极实业", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688825.SH", "长鑫科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "001232.SZ", "嘉立创", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "688498.SH", "源杰科技", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "300476.SZ", "胜宏科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300054.SZ", "鼎龙股份", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300666.SZ", "江丰电子", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002080.SZ", "中材科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300285.SZ", "国瓷材料", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300394.SZ", "天孚通信", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "300308.SZ", "中际旭创", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "300502.SZ", "新易盛", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "002579.SZ", "中京电子", "equity", correlation_cluster="CN_TECH"),
]

# 2. Option 1 Core Hard-Tech Leaders (AI Compute / ASIC / Storage / Semi Equip / Edge SoC / ETFs)
CORE_TECH_ITEMS: list[UniverseSymbol] = [
    # Hard-tech ETFs (incl. 515880.SH as RRG sector proxy for CN_COMM)
    UniverseSymbol("CN", "588000.SH", "科创50ETF", "etf", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "588200.SH", "科创芯片ETF", "etf", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "515880.SH", "通信ETF", "etf", correlation_cluster="CN_COMM"),
    # Domestic AI Compute / ASIC / Servers / AIDC
    UniverseSymbol("CN", "688256.SH", "寒武纪", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688041.SH", "海光信息", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603019.SH", "中科曙光", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "688702.SH", "盛科通信", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "000938.SZ", "紫光股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300442.SZ", "润泽科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "603881.SH", "数据港", "equity", correlation_cluster="CN_TECH"),
    # High-Speed Copper / Optical Interconnect
    UniverseSymbol("CN", "002130.SZ", "沃尔核材", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "300563.SZ", "神宇股份", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "000988.SZ", "华工科技", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "688205.SH", "德科立", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "688195.SH", "腾景科技", "equity", correlation_cluster="CN_COMM"),
    # Memory / Advanced Packaging / Semi Equipment & Materials
    UniverseSymbol("CN", "301308.SZ", "江波龙", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688525.SH", "佰维存储", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "001309.SZ", "德明利", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688123.SH", "聚辰股份", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688766.SH", "普冉股份", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002156.SZ", "通富微电", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688072.SH", "拓荆科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688120.SH", "华海清科", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "300604.SZ", "长川科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688082.SH", "盛美上海", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688037.SH", "芯源微", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002409.SZ", "雅克科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688019.SH", "安集科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688521.SH", "芯原股份", "equity", correlation_cluster="CN_SEMI"),
    # Edge AI SoC / Software / Smart EV & Robotics
    UniverseSymbol("CN", "603893.SH", "瑞芯微", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688608.SH", "恒玄科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688099.SH", "晶晨股份", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688036.SH", "传音控股", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "688111.SH", "金山办公", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "601689.SH", "拓普集团", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "601127.SH", "赛力斯", "equity", correlation_cluster="CN_AUTO"),
]

CN_TECH_EXPANSION: list[UniverseSymbol] = SCREENSHOT_TECH_ITEMS + CORE_TECH_ITEMS


def fetch_tx_1d_any(symbol: str, asset_class: str = "equity") -> tuple[pd.DataFrame, str]:
    """Fetch CN stock or ETF 1d bars via Tencent (stock_zh_a_hist_tx), geometric-qfq for stocks."""
    tx_sym = _cn_tx_symbol(symbol)
    if asset_class == "etf":
        qfq_tx = _with_retry(
            lambda: ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=START_DATE, end_date=END_DATE, adjust="qfq"),
            retries=3,
            delay_sec=1.0,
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
        delay_sec=1.0,
    )
    raw_tx = _with_retry(
        lambda: ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=START_DATE, end_date=END_DATE, adjust=""),
        retries=3,
        delay_sec=1.0,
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    existing_syms = {x.symbol for x in CN_LONG_UNIVERSE} | {x.symbol for x in CN_WIDE_EXPANSION}
    seen: set[str] = set()
    dedup_items: list[UniverseSymbol] = []
    for it in CN_TECH_EXPANSION:
        if it.symbol in existing_syms or it.symbol in seen:
            continue
        seen.add(it.symbol)
        dedup_items.append(it)

    TECH_EXP_1D_DIR.mkdir(parents=True, exist_ok=True)
    FUND_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"[TECH_EXP] Target new CN symbols: {len(dedup_items)} "
        f"(screenshot={len(SCREENSHOT_TECH_ITEMS)}, core={len(CORE_TECH_ITEMS)})",
        flush=True,
    )

    frames: dict[str, pd.DataFrame] = {}
    tx_failed: dict[str, str] = {}
    to_fetch: list[UniverseSymbol] = []

    for it in dedup_items:
        cp = TECH_EXP_1D_DIR / f"{it.symbol}.csv"
        if cp.exists() and not args.force:
            df = standardize_ohlcv(pd.read_csv(cp), market="CN", timeframe="1d", symbol=it.symbol)
            if not df.empty:
                frames[it.symbol] = df
                continue
        to_fetch.append(it)

    if to_fetch:
        print(f"[TECH_EXP] Downloading 1d history for {len(to_fetch)} symbols (workers={args.workers})...", flush=True)

        def _worker(it: UniverseSymbol) -> tuple[str, pd.DataFrame, str]:
            try:
                df, src = fetch_tx_1d_any(it.symbol, it.asset_class)
                return it.symbol, df, src
            except Exception as exc:
                return it.symbol, pd.DataFrame(), f"ERR:{type(exc).__name__}:{str(exc)[:100]}"

        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_worker, it) for it in to_fetch]
            for fut in as_completed(futs):
                sym, df, src = fut.result()
                done += 1
                if df is not None and not df.empty:
                    frames[sym] = df
                    df.to_csv(TECH_EXP_1D_DIR / f"{sym}.csv", index=False, encoding="utf-8")
                else:
                    tx_failed[sym] = src
                if done % 25 == 0 or done == len(to_fetch):
                    print(f"[TECH_EXP] 1d progress {done}/{len(to_fetch)} (ok={len(frames)}, fail={len(tx_failed)})", flush=True)

    # Eligibility check (blacklist: non-ST, >= ¥2 for equities, >= ¥30M 20d turnover)
    accepted_items: list[UniverseSymbol] = []
    excluded: dict[str, list[str]] = {}
    bar_counts: dict[str, int] = {}

    for it in dedup_items:
        df = frames.get(it.symbol)
        if df is None or df.empty:
            excluded[it.symbol] = [tx_failed.get(it.symbol, "EMPTY_1D")]
            continue
        px = float(df["raw_close"].iloc[-1])
        amt20 = float(df.tail(20)["amount"].mean()) if "amount" in df.columns else 0.0
        reasons = check_blacklist(
            {
                "market": "CN",
                "symbol": it.symbol,
                "name": it.name,
                "asset_class": it.asset_class,
                "entry_price": px,
                "avg_dollar_volume_20d": amt20,
                "is_otc": False,
            }
        )
        if reasons:
            excluded[it.symbol] = reasons
            bad_p = TECH_EXP_1D_DIR / f"{it.symbol}.csv"
            if bad_p.exists():
                bad_p.unlink()
            continue
        accepted_items.append(it)
        bar_counts[it.symbol] = len(df)

    # Fetch Sina PIT quarterly fundamentals for all accepted equities (non-blocking if a brand-new IPO lacks Sina rows)
    existing_pit = pd.read_csv(TECH_PIT_PATH) if (TECH_PIT_PATH.exists() and not args.force) else pd.DataFrame()
    cached_pit_syms = set(existing_pit["symbol"].unique()) if not existing_pit.empty else set()
    eq_needed = [it.symbol for it in accepted_items if it.asset_class != "etf" and it.symbol not in cached_pit_syms]

    new_pit_dfs: list[pd.DataFrame] = []
    pit_failed: dict[str, str] = {}
    if eq_needed:
        print(f"[TECH_EXP] Fetching Sina PIT fundamentals for {len(eq_needed)} equities...", flush=True)

        def _sina_worker(sym: str) -> tuple[str, pd.DataFrame, str]:
            try:
                time.sleep(0.05)
                df, st = fetch_single_sina_pit(sym)
                return sym, df, st
            except Exception as exc:
                return sym, pd.DataFrame(), f"ERR:{type(exc).__name__}:{str(exc)[:100]}"

        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_sina_worker, s) for s in eq_needed]
            for fut in as_completed(futs):
                sym, df, st = fut.result()
                done += 1
                if df is not None and not df.empty:
                    new_pit_dfs.append(df)
                else:
                    pit_failed[sym] = st
                if done % 25 == 0 or done == len(eq_needed):
                    print(f"[TECH_EXP] Sina PIT {done}/{len(eq_needed)} (ok={len(new_pit_dfs)}, empty/fail={len(pit_failed)})", flush=True)

    pit_parts = ([existing_pit] if not existing_pit.empty else []) + new_pit_dfs
    if pit_parts:
        combined_pit = (
            pd.concat(pit_parts, ignore_index=True)
            .sort_values(["symbol", "report_date"])
            .drop_duplicates(["symbol", "report_date"], keep="last")
            .reset_index(drop=True)
        )
        combined_pit.to_csv(TECH_PIT_PATH, index=False, encoding="utf-8")
        pit_covered = int(combined_pit["symbol"].nunique())
        pit_rows = len(combined_pit)
    else:
        pit_covered = 0
        pit_rows = 0

    screenshot_set = {x.symbol for x in SCREENSHOT_TECH_ITEMS}
    manifest = [
        {
            "symbol": it.symbol,
            "name": it.name,
            "asset_class": it.asset_class,
            "correlation_cluster": it.correlation_cluster,
            "is_delisted": False,
            "delisted_date": None,
            "tier": "screenshot_hardware" if it.symbol in screenshot_set else "hard_tech_core",
            "bars_cached": bar_counts.get(it.symbol, 0),
            "csv_relpath": f"data/factors/cn_tech_expansion/1d/{it.symbol}.csv",
        }
        for it in accepted_items
    ]
    (TECH_EXP_DIR / "universe_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    meta = {
        "updated_at_utc8": now_utc8_iso(),
        "requested_new": len(dedup_items),
        "accepted_new": len(accepted_items),
        "excluded": excluded,
        "tx_failed": tx_failed,
        "short_history_lt60": {k: v for k, v in bar_counts.items() if v < 60},
        "pit_equities_covered": pit_covered,
        "pit_rows": pit_rows,
        "pit_empty_or_failed": pit_failed,
    }
    (TECH_EXP_DIR / "cn_tech_expansion_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
