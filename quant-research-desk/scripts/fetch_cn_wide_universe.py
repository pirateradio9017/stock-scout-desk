"""Build expanded 160+ CN A-share non-Eastmoney universe (incl. 22 non-ST delisted stocks) + Sina PIT fundamentals.

Strictly non-destructive:
- Never touches data/raw/cn/1d/, data/metadata/cn_1d_latest.json, or data/factors/fundamentals/cn_sina_pit_quarterly.csv.
- Fetches ONLY newly added equities via Tencent daily history (stock_zh_a_hist_tx, geometric qfq from hfq + date-merged raw_close)
  over the exact baseline window 2014-01-01 .. 2026-11-27 to preserve identical chronological split boundaries.
- Fetches Sina quarterly financial analysis indicators (stock_financial_analysis_indicator, start_year="2013") with
  strictly conservative CSRC statutory deadline PIT effective_date, merges with the baseline 65-stock PIT CSV, and saves
  to data/factors/fundamentals/cn_sina_pit_quarterly_wide160.csv.
- Persists newly fetched daily CSVs, combined universe manifest, and data quality metadata under data/factors/cn_wide_160/.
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
    build_clean_dataset,
    standardize_ohlcv,
)
from desk.models import UniverseSymbol, now_utc8_iso  # noqa: E402
from scripts.fetch_fundamentals_pit import _cn_statutory_effective_date  # noqa: E402
from scripts.fetch_long_universe import CN_LONG_UNIVERSE  # noqa: E402

WIDE_DIR = ROOT_DIR / "data" / "factors" / "cn_wide_160"
WIDE_1D_DIR = WIDE_DIR / "1d"
FUND_DIR = ROOT_DIR / "data" / "factors" / "fundamentals"

START_DATE = "20140101"
END_DATE = "20261127"  # Match baseline data/metadata/cn_1d_latest.json coverage_end exactly

# 124 newly added CSI 300 / CSI 500 liquid cross-sector equities (incl. 1 additional absorbed delisted stock)
# Deliberately includes traditional value, cyclical, airline, real-estate & defensive blue-chips to prevent winner cherry-picking.
CN_WIDE_EXPANSION: list[UniverseSymbol] = [
    # Banks (+7)
    UniverseSymbol("CN", "601166.SH", "兴业银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "601328.SH", "交通银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "601939.SH", "建设银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "600000.SH", "浦发银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "002142.SZ", "宁波银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "600016.SH", "民生银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "601009.SH", "南京银行", "equity", correlation_cluster="CN_BANK"),
    # Insurance (+2)
    UniverseSymbol("CN", "601336.SH", "新华保险", "equity", correlation_cluster="CN_INS"),
    UniverseSymbol("CN", "601319.SH", "中国人保", "equity", correlation_cluster="CN_INS"),
    # Brokers (+7, incl. 1 non-ST absorbed delisted stock)
    UniverseSymbol("CN", "601211.SH", "国泰海通", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "601688.SH", "华泰证券", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "600999.SH", "招商证券", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "000776.SZ", "广发证券", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "000166.SZ", "申万宏源", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "601788.SH", "光大证券", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "601059.SH", "信达证券", "equity", is_delisted=True, delisted_date="2026-10-19", correlation_cluster="CN_BROKER"),
    # Diversified Financials (+3)
    UniverseSymbol("CN", "300033.SZ", "同花顺", "equity", correlation_cluster="CN_FIN"),
    UniverseSymbol("CN", "600061.SH", "国投资本", "equity", correlation_cluster="CN_FIN"),
    UniverseSymbol("CN", "000617.SZ", "中油资本", "equity", correlation_cluster="CN_FIN"),
    # Semiconductors (+7)
    UniverseSymbol("CN", "600584.SH", "长电科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "600460.SH", "士兰微", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002049.SZ", "紫光国微", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002185.SZ", "华天科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688981.SH", "中芯国际", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "688012.SH", "中微公司", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603501.SH", "豪威集团", "equity", correlation_cluster="CN_SEMI"),
    # Electronics, Hardware & Software (+8)
    UniverseSymbol("CN", "000100.SZ", "TCL科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002241.SZ", "歌尔股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "000977.SZ", "浪潮信息", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600570.SH", "恒生电子", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600588.SH", "用友网络", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002236.SZ", "大华股份", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600183.SH", "生益科技", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002008.SZ", "大族激光", "equity", correlation_cluster="CN_TECH"),
    # Telecom, Optical & Media (+7)
    UniverseSymbol("CN", "000063.SZ", "中兴通讯", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "600050.SH", "中国联通", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "600522.SH", "中天科技", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "002281.SZ", "光迅科技", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "600941.SH", "中国移动", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "601728.SH", "中国电信", "equity", correlation_cluster="CN_COMM"),
    UniverseSymbol("CN", "002027.SZ", "分众传媒", "equity", correlation_cluster="CN_COMM"),
    # Industrials, Machinery & Construction (+7)
    UniverseSymbol("CN", "000338.SZ", "潍柴动力", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "601766.SH", "中国中车", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "000425.SZ", "徐工机械", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "000157.SZ", "中联重科", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "601390.SH", "中国中铁", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "601800.SH", "中国交建", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "600089.SH", "特变电工", "equity", correlation_cluster="CN_IND"),
    # Transportation, Shipping, Rail, Airlines & Express (+8)
    UniverseSymbol("CN", "601919.SH", "中远海控", "equity", correlation_cluster="CN_TRANS"),
    UniverseSymbol("CN", "601006.SH", "大秦铁路", "equity", correlation_cluster="CN_TRANS"),
    UniverseSymbol("CN", "601872.SH", "招商轮船", "equity", correlation_cluster="CN_TRANS"),
    UniverseSymbol("CN", "600018.SH", "上港集团", "equity", correlation_cluster="CN_TRANS"),
    UniverseSymbol("CN", "600009.SH", "上海机场", "equity", correlation_cluster="CN_TRANS"),
    UniverseSymbol("CN", "601111.SH", "中国国航", "equity", correlation_cluster="CN_TRANS"),
    UniverseSymbol("CN", "600029.SH", "南方航空", "equity", correlation_cluster="CN_TRANS"),
    UniverseSymbol("CN", "002352.SZ", "顺丰控股", "equity", correlation_cluster="CN_TRANS"),
    # Battery & Lithium (+5)
    UniverseSymbol("CN", "300014.SZ", "亿纬锂能", "equity", correlation_cluster="CN_BATT"),
    UniverseSymbol("CN", "002460.SZ", "赣锋锂业", "equity", correlation_cluster="CN_BATT"),
    UniverseSymbol("CN", "002466.SZ", "天齐锂业", "equity", correlation_cluster="CN_BATT"),
    UniverseSymbol("CN", "002074.SZ", "国轩高科", "equity", correlation_cluster="CN_BATT"),
    UniverseSymbol("CN", "002709.SZ", "天赐材料", "equity", correlation_cluster="CN_BATT"),
    # Auto & Auto Parts (+6)
    UniverseSymbol("CN", "600660.SH", "福耀玻璃", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "000625.SZ", "长安汽车", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "601633.SH", "长城汽车", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "601238.SH", "广汽集团", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "600741.SH", "华域汽车", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "600066.SH", "宇通客车", "equity", correlation_cluster="CN_AUTO"),
    # Metals & Mining (+7)
    UniverseSymbol("CN", "603993.SH", "洛阳钼业", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "600111.SH", "北方稀土", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "601600.SH", "中国铝业", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "600489.SH", "中金黄金", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "600547.SH", "山东黄金", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "000630.SZ", "铜陵有色", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "600362.SH", "江西铜业", "equity", correlation_cluster="CN_RES"),
    # Utilities & Power (+6)
    UniverseSymbol("CN", "600795.SH", "国电电力", "equity", correlation_cluster="CN_UTIL"),
    UniverseSymbol("CN", "600886.SH", "国投电力", "equity", correlation_cluster="CN_UTIL"),
    UniverseSymbol("CN", "600011.SH", "华能国际", "equity", correlation_cluster="CN_UTIL"),
    UniverseSymbol("CN", "600027.SH", "华电国际", "equity", correlation_cluster="CN_UTIL"),
    UniverseSymbol("CN", "600674.SH", "川投能源", "equity", correlation_cluster="CN_UTIL"),
    UniverseSymbol("CN", "601985.SH", "中国核电", "equity", correlation_cluster="CN_UTIL"),
    # Coal & Oil/Gas Energy (+5)
    UniverseSymbol("CN", "601225.SH", "陕西煤业", "equity", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "601898.SH", "中煤能源", "equity", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "600188.SH", "兖矿能源", "equity", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "600256.SH", "广汇能源", "equity", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "600938.SH", "中国海油", "equity", correlation_cluster="CN_ENERGY"),
    # Pharma & Healthcare (+9)
    UniverseSymbol("CN", "000538.SZ", "云南白药", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "600196.SH", "复星医药", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "000963.SZ", "华东医药", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "002422.SZ", "科伦药业", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "300015.SZ", "爱尔眼科", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "601607.SH", "上海医药", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "600085.SH", "同仁堂", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "000999.SZ", "华润三九", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "603259.SH", "药明康德", "equity", correlation_cluster="CN_PHARMA"),
    # Consumer, Food, Beverage & Agriculture (+8)
    UniverseSymbol("CN", "000568.SZ", "泸州老窖", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "600809.SH", "山西汾酒", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "603288.SH", "海天味业", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "000895.SZ", "双汇发展", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "600600.SH", "青岛啤酒", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "002304.SZ", "洋河股份", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "002714.SZ", "牧原股份", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "002311.SZ", "海大集团", "equity", correlation_cluster="CN_CONS"),
    # Solar, Wind & Clean Power Equipment (+4)
    UniverseSymbol("CN", "002202.SZ", "金风科技", "equity", correlation_cluster="CN_SOLAR"),
    UniverseSymbol("CN", "300316.SZ", "晶盛机电", "equity", correlation_cluster="CN_SOLAR"),
    UniverseSymbol("CN", "600875.SH", "东方电气", "equity", correlation_cluster="CN_SOLAR"),
    UniverseSymbol("CN", "002050.SZ", "三花智控", "equity", correlation_cluster="CN_SOLAR"),
    # Real Estate (+4, incl. stressed CSI 500 developers)
    UniverseSymbol("CN", "001979.SZ", "招商蛇口", "equity", correlation_cluster="CN_REAL"),
    UniverseSymbol("CN", "600383.SH", "金地集团", "equity", correlation_cluster="CN_REAL"),
    UniverseSymbol("CN", "601155.SH", "新城控股", "equity", correlation_cluster="CN_REAL"),
    UniverseSymbol("CN", "000069.SZ", "华侨城A", "equity", correlation_cluster="CN_REAL"),
    # Basic Materials, Steel, Cement & Chemicals (+8)
    UniverseSymbol("CN", "600019.SH", "宝钢股份", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "600585.SH", "海螺水泥", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "600176.SH", "中国巨石", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "600426.SH", "华鲁恒升", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "600160.SH", "巨化股份", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "002001.SZ", "新和成", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "600010.SH", "包钢股份", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "000792.SZ", "盐湖股份", "equity", correlation_cluster="CN_MAT"),
    # Defense & Aerospace (+6)
    UniverseSymbol("CN", "600150.SH", "中国船舶", "equity", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "600760.SH", "中航沈飞", "equity", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "600893.SH", "航发动力", "equity", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "002179.SZ", "中航光电", "equity", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "000768.SZ", "中航西飞", "equity", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "600118.SH", "中国卫星", "equity", correlation_cluster="CN_DEFENSE"),
]

SINA_COL_MAP = {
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


def fetch_cn_tx_1d(symbol: str, start_date: str = START_DATE, end_date: str = END_DATE) -> tuple[pd.DataFrame, str]:
    """Fetch strictly non-Eastmoney CN 1d geometric-qfq + raw_close bars via Tencent (stock_zh_a_hist_tx)."""
    tx_sym = _cn_tx_symbol(symbol)
    hfq_tx = _with_retry(
        lambda: ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=start_date, end_date=end_date, adjust="hfq"),
        retries=2,
        delay_sec=1.0,
    )
    raw_tx = _with_retry(
        lambda: ak.stock_zh_a_hist_tx(symbol=tx_sym, start_date=start_date, end_date=end_date, adjust=""),
        retries=2,
        delay_sec=1.0,
    )
    if hfq_tx is None or hfq_tx.empty or raw_tx is None or raw_tx.empty:
        return pd.DataFrame(), f"tx_empty:{symbol}"

    hfq_tx = hfq_tx.copy()
    raw_tx = raw_tx.copy()
    hfq_tx["date"] = pd.to_datetime(hfq_tx["date"]).dt.strftime("%Y-%m-%d")
    raw_tx["date"] = pd.to_datetime(raw_tx["date"]).dt.strftime("%Y-%m-%d")
    merged = pd.merge(
        hfq_tx.drop_duplicates("date"),
        raw_tx[["date", "close"]].drop_duplicates("date").rename(columns={"close": "_raw_close"}),
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)
    if merged.empty:
        return pd.DataFrame(), f"tx_merge_empty:{symbol}"

    raw_aligned = pd.DataFrame({"close": merged["_raw_close"]})
    df = _build_geometric_qfq_frame(
        merged, raw_aligned, "date", "open", "high", "low", "close", "volume", "amount", 1.0
    )
    std = standardize_ohlcv(df, market="CN", timeframe="1d", symbol=symbol)
    return std, f"akshare_tx_geo:{symbol}:1d"


def fetch_single_sina_pit(symbol: str) -> tuple[pd.DataFrame, str]:
    code = symbol.split(".")[0]
    raw = _with_retry(
        lambda: ak.stock_financial_analysis_indicator(symbol=code, start_year="2013"),
        retries=2,
        delay_sec=1.0,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers for Tencent/Sina fetch")
    parser.add_argument("--force", action="store_true", help="Re-fetch even if cached CSV already exists")
    args = parser.parse_args()

    base_equities = [x for x in CN_LONG_UNIVERSE if x.asset_class != "etf"]
    base_syms = {x.symbol for x in base_equities}
    exp_syms = [x.symbol for x in CN_WIDE_EXPANSION]
    assert len(exp_syms) == len(set(exp_syms)), "Duplicate symbols in CN_WIDE_EXPANSION!"
    overlap = base_syms & set(exp_syms)
    assert not overlap, f"Overlap with CN_LONG_UNIVERSE: {overlap}"

    WIDE_1D_DIR.mkdir(parents=True, exist_ok=True)
    FUND_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting CN Wide Non-Eastmoney Fetch: base={len(base_equities)} + expansion={len(CN_WIDE_EXPANSION)} "
        f"(target={len(base_equities) + len(CN_WIDE_EXPANSION)}, window={START_DATE}..{END_DATE})",
        flush=True,
    )

    # 1. Fetch daily bars via Tencent (with local cache resume)
    exp_frames: dict[str, pd.DataFrame] = {}
    tx_sources: dict[str, str] = {}
    tx_failed: dict[str, str] = {}

    to_fetch: list[UniverseSymbol] = []
    for item in CN_WIDE_EXPANSION:
        cache_p = WIDE_1D_DIR / f"{item.symbol}.csv"
        if cache_p.exists() and not args.force:
            df = standardize_ohlcv(pd.read_csv(cache_p), market="CN", timeframe="1d", symbol=item.symbol)
            exp_frames[item.symbol] = df
            tx_sources[item.symbol] = f"cache_tx_geo:{item.symbol}:1d"
        else:
            to_fetch.append(item)

    if to_fetch:
        print(f"[TX_1D] Fetching {len(to_fetch)} equities (cached={len(exp_frames)}, workers={args.workers})...", flush=True)

        def _tx_worker(item: UniverseSymbol) -> tuple[str, pd.DataFrame, str]:
            try:
                df, src = fetch_cn_tx_1d(item.symbol)
                return item.symbol, df, src
            except Exception as exc:
                return item.symbol, pd.DataFrame(), f"ERROR:{type(exc).__name__}:{str(exc)[:100]}"

        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_tx_worker, it) for it in to_fetch]
            for fut in as_completed(futs):
                sym, df, src = fut.result()
                done += 1
                if df is not None and not df.empty:
                    exp_frames[sym] = df
                    tx_sources[sym] = src
                    df.to_csv(WIDE_1D_DIR / f"{sym}.csv", index=False, encoding="utf-8")
                else:
                    tx_failed[sym] = src
                if done % 20 == 0 or done == len(to_fetch):
                    print(f"[TX_1D] {done}/{len(to_fetch)} done (ok={len(exp_frames)}, fail={len(tx_failed)})", flush=True)

    # 2. Run strict Data Engineer eligibility & gap audit on expansion symbols
    exp_accepted, exp_meta = build_clean_dataset(
        CN_WIDE_EXPANSION,
        exp_frames,
        market="CN",
        timeframe="1d",
        source="akshare_tx_geo_non_eastmoney",
        feed_stale=(len(exp_frames) == 0),
    )
    # Remove any rejected cached CSVs from WIDE_1D_DIR so directory stays clean
    for sym in list(exp_frames.keys()):
        if sym not in exp_accepted:
            bad_p = WIDE_1D_DIR / f"{sym}.csv"
            if bad_p.exists():
                bad_p.unlink()

    print(
        f"[TX_1D] Clean audit: accepted={len(exp_accepted)}/{len(CN_WIDE_EXPANSION)}, "
        f"excluded={exp_meta.excluded_blacklist_count}, gaps={len(exp_meta.gap_flags)}",
        flush=True,
    )
    if exp_meta.excluded_reasons:
        print("[TX_1D] Excluded reasons:", json.dumps(exp_meta.excluded_reasons, ensure_ascii=False), flush=True)

    # 3. Fetch Sina PIT quarterly fundamentals for all accepted expansion equities
    base_pit_path = FUND_DIR / "cn_sina_pit_quarterly.csv"
    wide_pit_path = FUND_DIR / "cn_sina_pit_quarterly_wide160.csv"
    base_pit_df = pd.read_csv(base_pit_path)
    existing_wide_pit = pd.read_csv(wide_pit_path) if (wide_pit_path.exists() and not args.force) else pd.DataFrame()
    already_pit_syms = set(base_pit_df["symbol"].unique()) | (
        set(existing_wide_pit["symbol"].unique()) if not existing_wide_pit.empty else set()
    )

    pit_needed = sorted(sym for sym in exp_accepted.keys() if sym not in already_pit_syms)
    new_pit_frames: list[pd.DataFrame] = []
    pit_failed: dict[str, str] = {}

    if pit_needed:
        print(f"[CN_SINA] Fetching PIT quarterly financials for {len(pit_needed)} equities...", flush=True)

        def _sina_worker(sym: str) -> tuple[str, pd.DataFrame, str]:
            try:
                time.sleep(0.08)
                df, st = fetch_single_sina_pit(sym)
                return sym, df, st
            except Exception as exc:
                return sym, pd.DataFrame(), f"ERROR:{type(exc).__name__}:{str(exc)[:100]}"

        done = 0
        with ThreadPoolExecutor(max_workers=min(args.workers, 3)) as ex:
            futs = [ex.submit(_sina_worker, s) for s in pit_needed]
            for fut in as_completed(futs):
                sym, df, st = fut.result()
                done += 1
                if df is not None and not df.empty:
                    new_pit_frames.append(df)
                else:
                    pit_failed[sym] = st
                if done % 20 == 0 or done == len(pit_needed):
                    print(f"[CN_SINA] {done}/{len(pit_needed)} done (ok={len(new_pit_frames)}, fail={len(pit_failed)})", flush=True)

    pit_parts = [base_pit_df]
    if not existing_wide_pit.empty:
        pit_parts.append(existing_wide_pit)
    pit_parts.extend(new_pit_frames)
    combined_pit = (
        pd.concat(pit_parts, ignore_index=True)
        .sort_values(["symbol", "report_date"])
        .drop_duplicates(["symbol", "report_date"], keep="last")
        .reset_index(drop=True)
    )

    # Only keep symbols in combined universe that have BOTH clean 1d bars AND Sina PIT coverage
    pit_syms = set(combined_pit["symbol"].unique())
    final_exp_items = [it for it in CN_WIDE_EXPANSION if it.symbol in exp_accepted and it.symbol in pit_syms]
    missing_pit = sorted(set(exp_accepted.keys()) - pit_syms)

    combined_universe = base_equities + final_exp_items
    combined_syms = {x.symbol for x in combined_universe}
    combined_pit = combined_pit[combined_pit["symbol"].isin(combined_syms)].reset_index(drop=True)
    combined_pit.to_csv(wide_pit_path, index=False, encoding="utf-8")

    # Build combined manifest (baseline 65 point to data/raw/cn/1d; expansion point to data/factors/cn_wide_160/1d)
    manifest: list[dict[str, Any]] = []
    for item in base_equities:
        manifest.append(
            {
                "symbol": item.symbol,
                "name": item.name,
                "asset_class": item.asset_class,
                "correlation_cluster": item.correlation_cluster,
                "is_delisted": item.is_delisted,
                "delisted_date": item.delisted_date,
                "tier": "baseline_65",
                "csv_relpath": f"data/raw/cn/1d/{item.symbol}.csv",
            }
        )
    for item in final_exp_items:
        manifest.append(
            {
                "symbol": item.symbol,
                "name": item.name,
                "asset_class": item.asset_class,
                "correlation_cluster": item.correlation_cluster,
                "is_delisted": item.is_delisted,
                "delisted_date": item.delisted_date,
                "tier": "wide_expansion",
                "csv_relpath": f"data/factors/cn_wide_160/1d/{item.symbol}.csv",
            }
        )

    (WIDE_DIR / "universe_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cluster_dist: dict[str, int] = {}
    for row in manifest:
        c = row["correlation_cluster"]
        cluster_dist[c] = cluster_dist.get(c, 0) + 1

    meta_out = {
        "updated_at_utc8": now_utc8_iso(),
        "data_sources": {
            "baseline_65_1d": "data/raw/cn/1d/ (untouched)",
            "expansion_1d": "akshare.stock_zh_a_hist_tx (Tencent geometric-qfq + date-merged raw_close, zero Eastmoney)",
            "pit_fundamentals": "akshare.stock_financial_analysis_indicator (Sina, CSRC statutory deadline PIT)",
        },
        "window": {"start_date": START_DATE, "end_date": END_DATE},
        "total_equities": len(manifest),
        "baseline_equities": len(base_equities),
        "expansion_equities_added": len(final_exp_items),
        "delisted_total": sum(1 for x in manifest if x["is_delisted"]),
        "cluster_count": len(cluster_dist),
        "cluster_distribution": dict(sorted(cluster_dist.items(), key=lambda kv: (-kv[1], kv[0]))),
        "tx_failed": tx_failed,
        "excluded_blacklist_count": exp_meta.excluded_blacklist_count,
        "excluded_reasons": exp_meta.excluded_reasons,
        "gap_flags_count": len(exp_meta.gap_flags),
        "gap_flags_sample": exp_meta.gap_flags[:20],
        "missing_rate_expansion": exp_meta.missing_rate,
        "pit_rows_total": len(combined_pit),
        "pit_symbols_covered": int(combined_pit["symbol"].nunique()),
        "pit_missing_symbols": missing_pit,
        "pit_failed": pit_failed,
    }
    (WIDE_DIR / "cn_wide_160_meta.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"\n[DONE] Wide CN Universe ready: total={meta_out['total_equities']} equities "
        f"(delisted={meta_out['delisted_total']}, clusters={meta_out['cluster_count']}), "
        f"PIT coverage={meta_out['pit_symbols_covered']}/{meta_out['total_equities']} ({meta_out['pit_rows_total']} rows).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
