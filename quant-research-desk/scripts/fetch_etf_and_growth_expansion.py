"""Non-destructive US & CN ETF + High-Liquidity Growth Equity Expansion Script.

Strictly preserves `data/raw/` and existing wide/tech manifests:
- US additions -> `data/factors/us_extra_expansion/1d/` + `universe_manifest.json`
  (High-liquidity growth/AI/defense/nuclear/fintech equities + broad/sector/thematic/global/tactical ETFs)
  Strictly excludes China ADRs, Crypto proxies, dual-class duplicates, and `IONQ` (reserved for ad-hoc test).
- CN additions -> `data/factors/cn_extra_expansion/1d/` + `universe_manifest.json`
  (48 core broad/sector/cross-border/HK/bond ETFs + Top 100 most-liquid CSI1000 & STAR100 equities)
  Plus supplemental Sina PIT quarterly fundamentals -> `data/factors/fundamentals/cn_sina_pit_quarterly_extra.csv`.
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

from advisor.data_loader import (  # noqa: E402
    fetch_cn_spot_batch,
    fetch_us_live_batch,
    get_cn_universe_meta,
    get_us_universe_meta,
)
from desk.data_engineer import (  # noqa: E402
    _build_geometric_qfq_frame,
    _cn_tx_symbol,
    _with_retry,
    standardize_ohlcv,
)
from desk.models import now_utc8_iso  # noqa: E402
from scripts.fetch_cn_wide_expansion import (  # noqa: E402
    _sw_code_to_cluster,
    _to_cn_sym,
    fetch_single_sina_pit_recent,
    fetch_tx_1d_5y,
)
from scripts.risk_gate import check_blacklist  # noqa: E402

US_EXP_DIR = ROOT_DIR / "data" / "factors" / "us_extra_expansion"
US_EXP_1D = US_EXP_DIR / "1d"
CN_EXP_DIR = ROOT_DIR / "data" / "factors" / "cn_extra_expansion"
CN_EXP_1D = CN_EXP_DIR / "1d"
FUND_DIR = ROOT_DIR / "data" / "factors" / "fundamentals"
CN_EXTRA_PIT_PATH = FUND_DIR / "cn_sina_pit_quarterly_extra.csv"

START_DATE = "20210101"
END_DATE = "20261202"

# Guarded exclusions: China ADRs, Crypto proxies, dual-class dups, and IONQ (adhoc unit test fixture)
US_EXCLUDED: set[str] = {
    "PDD", "BABA", "JD", "BIDU", "NTES", "TCOM", "LI", "XPEV", "NIO",
    "BILI", "FUTU", "BEKE", "TME", "ZTO", "YUMC", "VIPS", "HTHT", "QFIN",
    "MSTR", "COIN", "MARA", "RIOT", "CLSK", "HUT", "WULF", "CIFR", "BITF",
    "GOOG", "FOX", "NWS", "IONQ",
}

# Curated high-liquidity US growth / AI infra / cyber / defense / nuclear / fintech equities
US_GROWTH_EQUITIES: list[tuple[str, str, str]] = [
    # AI optical / semi / datacenter infra / power
    ("CLS", "Celestica Inc", "US_TECH"),
    ("LITE", "Lumentum Holdings", "US_SEMI"),
    ("FN", "Fabrinet", "US_SEMI"),
    ("MOD", "Modine Manufacturing", "US_IND"),
    ("TSEM", "Tower Semiconductor", "US_SEMI"),
    ("RMBS", "Rambus Inc", "US_SEMI"),
    ("ONTO", "Onto Innovation", "US_SEMI"),
    ("CAMT", "Camtek Ltd", "US_SEMI"),
    ("LSCC", "Lattice Semiconductor", "US_SEMI"),
    ("MTSI", "MACOM Technology", "US_SEMI"),
    ("CIEN", "Ciena Corp", "US_TECH"),
    ("ASTS", "AST SpaceMobile", "US_COMM"),
    ("OKLO", "Oklo Inc", "US_NUCLEAR"),
    ("CCJ", "Cameco Corp", "US_NUCLEAR"),
    ("BWXT", "BWX Technologies", "US_DEFENSE"),
    ("TLN", "Talen Energy", "US_UTIL"),
    # Cloud / Cyber / AI Software
    ("NET", "Cloudflare Inc", "US_CYBER"),
    ("SNOW", "Snowflake Inc", "US_CLOUD"),
    ("MDB", "MongoDB Inc", "US_CLOUD"),
    ("ZS", "Zscaler Inc", "US_CYBER"),
    ("S", "SentinelOne Inc", "US_CYBER"),
    ("CYBR", "CyberArk Software", "US_CYBER"),
    ("OKTA", "Okta Inc", "US_CYBER"),
    ("RBRK", "Rubrik Inc", "US_CYBER"),
    ("DT", "Dynatrace Inc", "US_CLOUD"),
    ("IOT", "Samsara Inc", "US_CLOUD"),
    ("ESTC", "Elastic N.V.", "US_CLOUD"),
    ("CFLT", "Confluent Inc", "US_CLOUD"),
    ("DOCU", "DocuSign Inc", "US_CLOUD"),
    ("TWLO", "Twilio Inc", "US_CLOUD"),
    ("HUBS", "HubSpot Inc", "US_CLOUD"),
    ("TEAM", "Atlassian Corp", "US_CLOUD"),
    ("ZM", "Zoom Communications", "US_CLOUD"),
    ("TOST", "Toast Inc", "US_TECH"),
    # Defense / Aerospace / Robotics
    ("KTOS", "Kratos Defense & Security", "US_DEFENSE"),
    ("AVAV", "AeroVironment Inc", "US_DEFENSE"),
    ("DRS", "Leonardo DRS", "US_DEFENSE"),
    ("HEI", "HEICO Corp", "US_DEFENSE"),
    ("CW", "Curtiss-Wright Corp", "US_DEFENSE"),
    ("SYM", "Symbotic Inc", "US_ROBOT"),
    # Internet / Fintech / Growth Consumer
    ("RDDT", "Reddit Inc", "US_COMM"),
    ("DUOL", "Duolingo Inc", "US_TECH"),
    ("SPOT", "Spotify Technology", "US_COMM"),
    ("SOFI", "SoFi Technologies", "US_FIN"),
    ("AFRM", "Affirm Holdings", "US_FIN"),
    ("NU", "Nu Holdings", "US_FIN"),
    ("SE", "Sea Limited", "US_COMM"),
    ("CAVA", "CAVA Group", "US_CONS"),
    ("BROS", "Dutch Bros Inc", "US_CONS"),
    ("WING", "Wingstop Inc", "US_CONS"),
    ("ONON", "On Holding", "US_CONS"),
    ("CELH", "Celsius Holdings", "US_STAPLE"),
    ("HIMS", "Hims & Hers Health", "US_HEALTH"),
    ("DKNG", "DraftKings Inc", "US_CONS"),
    ("RBLX", "Roblox Corp", "US_COMM"),
    # Biotech / Pharma / MedTech
    ("NVO", "Novo Nordisk ADR", "US_HEALTH"),
    ("AZN", "AstraZeneca ADR", "US_HEALTH"),
    ("EXAS", "Exact Sciences", "US_BIOTECH"),
    ("INSM", "Insmed Inc", "US_BIOTECH"),
    ("HALO", "Halozyme Therapeutics", "US_BIOTECH"),
]

# Curated US ETF Expansion (Broad / Factor / Sector / Thematic / Global / Commodity / Bond / Tactical Leveraged)
US_EXTRA_ETFS: list[tuple[str, str, str, bool]] = [
    # Broad & Factor
    ("VOO", "Vanguard S&P 500 ETF", "US_BROAD", False),
    ("VTI", "Vanguard Total Stock Market ETF", "US_BROAD", False),
    ("QQQM", "Invesco NASDAQ 100 ETF", "US_TECH", False),
    ("MDY", "SPDR S&P MidCap 400 ETF", "US_BROAD", False),
    ("IJR", "iShares Core S&P Small-Cap ETF", "US_SMALL", False),
    ("IWF", "iShares Russell 1000 Growth ETF", "US_TECH", False),
    ("IWD", "iShares Russell 1000 Value ETF", "US_BROAD", False),
    ("MTUM", "iShares MSCI USA Momentum Factor ETF", "US_BROAD", False),
    ("QUAL", "iShares MSCI USA Quality Factor ETF", "US_BROAD", False),
    ("VIG", "Vanguard Dividend Appreciation ETF", "US_STAPLE", False),
    ("VYM", "Vanguard High Dividend Yield ETF", "US_STAPLE", False),
    ("MOAT", "VanEck Morningstar Wide Moat ETF", "US_BROAD", False),
    # Sector & Thematic (completing GICS XLC + AI/Cyber/Grid/Infra/Nuclear/Biotech/Defense)
    ("XLC", "Communication Services Select Sector SPDR", "US_COMM", False),
    ("XSD", "SPDR S&P Semiconductor Equal Weight ETF", "US_SEMI", False),
    ("BOTZ", "Global X Robotics & AI ETF", "US_ROBOT", False),
    ("AIQ", "Global X Artificial Intelligence & Tech ETF", "US_TECH", False),
    ("HACK", "Amplify Cybersecurity ETF", "US_CYBER", False),
    ("SKYY", "First Trust Cloud Computing ETF", "US_CLOUD", False),
    ("ARKK", "ARK Innovation ETF", "US_TECH", False),
    ("QTUM", "Defiance Quantum ETF", "US_TECH", False),
    ("PAVE", "Global X U.S. Infrastructure Dev ETF", "US_INFRA", False),
    ("GRID", "First Trust NASDAQ Clean Edge Smart Grid ETF", "US_INFRA", False),
    ("NLR", "VanEck Uranium and Nuclear ETF", "US_NUCLEAR", False),
    ("XAR", "SPDR S&P Aerospace & Defense ETF", "US_DEFENSE", False),
    ("IBB", "iShares Biotechnology ETF", "US_BIOTECH", False),
    ("IHI", "iShares U.S. Medical Devices ETF", "US_HEALTH", False),
    ("XRT", "SPDR S&P Retail ETF", "US_CONS", False),
    ("XME", "SPDR S&P Metals & Mining ETF", "US_MAT", False),
    ("JETS", "U.S. Global Jets ETF", "US_IND", False),
    ("TAN", "Invesco Solar ETF", "US_ENERGY", False),
    ("LIT", "Global X Lithium & Battery Tech ETF", "US_MAT", False),
    # International & Commodities
    ("EWJ", "iShares MSCI Japan ETF", "US_INTL", False),
    ("EWY", "iShares MSCI South Korea ETF", "US_INTL", False),
    ("EWT", "iShares MSCI Taiwan ETF", "US_INTL", False),
    ("INDA", "iShares MSCI India ETF", "US_INTL", False),
    ("VGK", "Vanguard FTSE Europe ETF", "US_INTL", False),
    ("EWZ", "iShares MSCI Brazil ETF", "US_INTL", False),
    ("USO", "United States Oil Fund", "US_ENERGY", False),
    ("DBC", "Invesco DB Commodity Index ETF", "US_COMMOD", False),
    ("GDXJ", "VanEck Junior Gold Miners ETF", "US_GOLD", False),
    ("SIL", "Global X Silver Miners ETF", "US_COMMOD", False),
    ("CPER", "United States Copper Index Fund", "US_MAT", False),
    # Fixed Income / Cash Defense
    ("SGOV", "iShares 0-3 Month Treasury Bond ETF", "US_RATES", False),
    ("BIL", "SPDR Bloomberg 1-3 Month T-Bill ETF", "US_RATES", False),
    ("AGG", "iShares Core U.S. Aggregate Bond ETF", "US_RATES", False),
    ("LQD", "iShares iBoxx Investment Grade Corp Bond ETF", "US_CREDIT", False),
    # Tactical Leveraged / Hedge ETFs (strictly flagged leveraged=True)
    ("TQQQ", "ProShares UltraPro QQQ 3X", "US_TECH", True),
    ("SQQQ", "ProShares UltraPro Short QQQ -3X", "US_TECH", True),
    ("QLD", "ProShares Ultra QQQ 2X", "US_TECH", True),
    ("SSO", "ProShares Ultra S&P 500 2X", "US_BROAD", True),
    ("SOXS", "Direxion Daily Semiconductor Bear -3X", "US_SEMI", True),
    ("TNA", "Direxion Daily Small Cap Bull 3X", "US_SMALL", True),
    ("TMF", "Direxion Daily 20+ Yr Treasury Bull 3X", "US_RATES", True),
    ("NVDL", "GraniteShares 2x Long NVDA Daily ETF", "US_SEMI", True),
]

# Curated CN ETF Expansion (Broad / Dividend / Hard-Tech / Sector / Cross-Border QDII / HK / Bonds)
CN_EXTRA_ETFS: list[tuple[str, str, str]] = [
    # Broad & Dividend
    ("159338.SZ", "中证A500ETF", "CN_BROAD"),
    ("512050.SH", "A500ETF基金", "CN_BROAD"),
    ("588080.SH", "科创板50ETF", "CN_SEMI"),
    ("588800.SH", "科创100ETF", "CN_TECH"),
    ("159949.SZ", "创业板50ETF", "CN_GROWTH"),
    ("563300.SH", "中证2000ETF", "CN_SMALL"),
    ("510180.SH", "上证180ETF", "CN_BROAD"),
    ("512890.SH", "红利低波ETF", "CN_DIV"),
    ("515080.SH", "中证红利ETF", "CN_DIV"),
    ("515180.SH", "红利ETF易方达", "CN_DIV"),
    ("563020.SH", "红利低波100ETF", "CN_DIV"),
    # Hard-Tech & Industry Sectors
    ("561980.SH", "半导体设备ETF", "CN_CHIP_EQ"),
    ("159516.SZ", "半导体设备ETF国泰", "CN_CHIP_EQ"),
    ("159995.SZ", "芯片ETF", "CN_SEMI"),
    ("515050.SH", "5G通信ETF", "CN_COMM"),
    ("515230.SH", "软件ETF", "CN_SOFT"),
    ("159852.SZ", "软件ETF嘉实", "CN_SOFT"),
    ("516510.SH", "云计算ETF", "CN_AI"),
    ("159732.SZ", "消费电子ETF", "CN_TECH"),
    ("515260.SH", "电子ETF", "CN_TECH"),
    ("159770.SZ", "机器人ETF天弘", "CN_ROBOT"),
    ("516520.SH", "智能驾驶ETF", "CN_AUTO"),
    ("159869.SZ", "游戏ETF", "CN_MEDIA"),
    ("516010.SH", "游戏ETF国泰", "CN_MEDIA"),
    ("159755.SZ", "电池ETF", "CN_BATT"),
    ("516780.SH", "稀土ETF", "CN_RES"),
    ("516020.SH", "化工ETF", "CN_MAT"),
    ("515210.SH", "钢铁ETF", "CN_MAT"),
    ("516950.SH", "基建ETF", "CN_IND"),
    ("512670.SH", "国防ETF", "CN_DEFENSE"),
    ("512710.SH", "军工龙头ETF", "CN_DEFENSE"),
    ("159992.SZ", "创新药ETF", "CN_INNOV_PHARMA"),
    ("512290.SH", "生物医药ETF", "CN_PHARMA"),
    ("515170.SH", "食品饮料ETF", "CN_CONS"),
    ("561360.SH", "石油ETF", "CN_OIL"),
    ("517520.SH", "黄金股ETF", "CN_GOLD"),
    ("512070.SH", "证券保险ETF", "CN_FIN"),
    # Cross-border QDII & HK Connect ETFs (tradable directly on A-share account)
    ("513100.SH", "纳指ETF", "CN_CROSSBORDER"),
    ("159941.SZ", "纳指ETF广发", "CN_CROSSBORDER"),
    ("513500.SH", "标普500ETF", "CN_CROSSBORDER"),
    ("513180.SH", "恒生科技指数ETF", "CN_HK"),
    ("513330.SH", "恒生互联网ETF", "CN_HK"),
    ("513050.SH", "中概互联ETF", "CN_HK"),
    ("513120.SH", "港股创新药ETF", "CN_HK"),
    ("513060.SH", "恒生医疗ETF", "CN_HK"),
    ("513630.SH", "港股红利指数ETF", "CN_HK"),
    ("513520.SH", "日经ETF", "CN_CROSSBORDER"),
    # Bond Defense
    ("511090.SH", "30年国债ETF", "CN_BOND"),
    ("511360.SH", "短融ETF", "CN_BOND"),
]


def _save_ohlcv_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ("timestamp", "close_time", "open", "high", "low", "close", "raw_close", "volume", "amount", "symbol", "is_suspended", "gap_flag") if c in df.columns]
    df[cols].to_csv(out_path, index=False, encoding="utf-8")


def build_us_extra_expansion() -> dict[str, Any]:
    existing = set(get_us_universe_meta(include_watchlist=False, include_wide_expansion=True).keys())
    # Re-read existing extra manifest so re-runs are idempotent
    existing_extra_rows: dict[str, dict[str, Any]] = {}
    manifest_p = US_EXP_DIR / "universe_manifest.json"
    if manifest_p.exists():
        for r in json.loads(manifest_p.read_text(encoding="utf-8")):
            existing_extra_rows[r["symbol"]] = r
        existing -= set(existing_extra_rows.keys())

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sym, nm, cl in US_GROWTH_EQUITIES:
        if sym in existing or sym in US_EXCLUDED or sym in seen:
            continue
        seen.add(sym)
        candidates.append({"symbol": sym, "name": nm, "asset_class": "equity", "correlation_cluster": cl, "leveraged": False, "tier": "us_growth_extra"})
    for sym, nm, cl, lev in US_EXTRA_ETFS:
        if sym in existing or sym in US_EXCLUDED or sym in seen:
            continue
        seen.add(sym)
        candidates.append({"symbol": sym, "name": nm, "asset_class": "etf", "correlation_cluster": cl, "leveraged": lev, "tier": "us_etf_extra"})

    print(f"[US Extra] Net-new candidates: {len(candidates)} (equities={sum(1 for x in candidates if x['asset_class']=='equity')}, etfs={sum(1 for x in candidates if x['asset_class']=='etf')})", flush=True)
    US_EXP_1D.mkdir(parents=True, exist_ok=True)

    # Batch download 5y history in chunks of 35
    to_dl = [c["symbol"] for c in candidates if not (US_EXP_1D / f"{c['symbol']}.csv").exists()]
    frames: dict[str, pd.DataFrame] = {}
    for i in range(0, len(to_dl), 35):
        chunk = to_dl[i : i + 35]
        print(f"  [US Extra] Fetching chunk {i // 35 + 1}/{(len(to_dl) + 34) // 35} ({len(chunk)} syms)...", flush=True)
        got = fetch_us_live_batch(chunk, period="5y")
        frames.update(got)

    manifest_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for c in candidates:
        sym = c["symbol"]
        csv_p = US_EXP_1D / f"{sym}.csv"
        df = frames.get(sym)
        if df is None or df.empty:
            if csv_p.exists():
                df = pd.read_csv(csv_p)
            else:
                skipped.append({"symbol": sym, "reason": "NO_DATA"})
                continue
        if len(df) < 60:
            skipped.append({"symbol": sym, "reason": f"TOO_SHORT({len(df)})"})
            continue

        px = float(df["raw_close"].iloc[-1])
        amt20 = float(df["amount"].tail(20).mean()) if "amount" in df.columns else 0.0
        bl = check_blacklist({
            "market": "US",
            "symbol": sym,
            "name": c["name"],
            "asset_class": c["asset_class"],
            "entry_price": px,
            "avg_dollar_volume_20d": amt20,
            "is_otc": False,
        })
        if bl:
            skipped.append({"symbol": sym, "reason": "; ".join(bl)})
            continue

        if sym in frames:
            _save_ohlcv_csv(df, csv_p)
        manifest_rows.append(
            {
                "symbol": sym,
                "name": c["name"],
                "asset_class": c["asset_class"],
                "correlation_cluster": c["correlation_cluster"],
                "leveraged": c["leveraged"],
                "tier": c["tier"],
                "is_delisted": False,
                "delisted_date": None,
                "bars_cached": int(len(df)),
                "csv_relpath": f"data/factors/us_extra_expansion/1d/{sym}.csv",
            }
        )

    manifest_rows.sort(key=lambda x: (x["asset_class"] != "etf", x["symbol"]))
    US_EXP_DIR.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "updated_at": now_utc8_iso(),
        "total_added": len(manifest_rows),
        "equities_added": sum(1 for x in manifest_rows if x["asset_class"] == "equity"),
        "etfs_added": sum(1 for x in manifest_rows if x["asset_class"] == "etf"),
        "leveraged_etfs_added": sum(1 for x in manifest_rows if x.get("leveraged")),
        "skipped_count": len(skipped),
        "skipped": skipped,
    }
    (US_EXP_DIR / "meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _fetch_cn_tx_5y(symbol: str, asset_class: str) -> pd.DataFrame:
    df, _ = fetch_tx_1d_5y(symbol, asset_class=asset_class)
    return df


def build_cn_extra_expansion(top_liquid_equities: int = 100, skip_pit: bool = False) -> dict[str, Any]:
    existing = set(get_cn_universe_meta(include_delisted=True, include_watchlist=False, include_tech_expansion=True, include_wide_expansion=True).keys())
    manifest_p = CN_EXP_DIR / "universe_manifest.json"
    if manifest_p.exists():
        old_syms = {r["symbol"] for r in json.loads(manifest_p.read_text(encoding="utf-8"))}
        existing -= old_syms

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. All 48 curated CN ETFs (broad, hard-tech, sector, cross-border QDII, HK, bonds)
    for sym, nm, cl in CN_EXTRA_ETFS:
        if sym in existing or sym in seen:
            continue
        seen.add(sym)
        candidates.append({"symbol": sym, "name": nm, "asset_class": "etf", "correlation_cluster": cl, "tier": "cn_etf_extra"})

    # 2. Official CSI 1000 (000852) + STAR 100 (000698) -> pick Top N highest-liquidity leaders via Tencent Spot
    raw_eq_pool: dict[str, dict[str, Any]] = {}
    for idx_code, tier_name in (("000698", "star100"), ("000852", "csi1000")):
        try:
            df_c = ak.index_stock_cons_csindex(symbol=idx_code)
            for _, row in df_c.iterrows():
                code6 = str(row["成分券代码"]).strip().zfill(6)
                sym = _to_cn_sym(code6)
                nm = str(row["成分券名称"]).strip()
                if sym in existing or sym in seen or sym in raw_eq_pool:
                    continue
                if "ST" in nm.upper() or "退" in nm:
                    continue
                raw_eq_pool[sym] = {"symbol": sym, "code6": code6, "name": nm, "tier": tier_name}
        except Exception as exc:
            print(f"  [CN Extra] Warning: failed index {idx_code}: {exc}", flush=True)

    sw_map: dict[str, str] = {}
    try:
        sw_hist = ak.stock_industry_clf_hist_sw()
        sw_hist = sw_hist.sort_values(["symbol", "start_date", "update_time"]).drop_duplicates("symbol", keep="last")
        sw_map = dict(zip(sw_hist["symbol"].astype(str).str.zfill(6), sw_hist["industry_code"].astype(str)))
    except Exception:
        pass

    if raw_eq_pool:
        print(f"[CN Extra] Screening liquidity across {len(raw_eq_pool)} CSI1000+STAR100 net-new equities via Tencent Spot...", flush=True)
        spot_map = fetch_cn_spot_batch(list(raw_eq_pool.keys()), chunk_size=80, max_workers=6)
        ranked: list[tuple[float, dict[str, Any]]] = []
        for sym, info in raw_eq_pool.items():
            sp = spot_map.get(sym)
            if not sp:
                continue
            amt = float(sp.get("amount") or 0.0)
            px = float(sp.get("close") or 0.0)
            if px < 3.0 or amt < 80_000_000.0:
                continue
            ranked.append((amt, info))
        ranked.sort(key=lambda x: x[0], reverse=True)
        chosen = [x[1] for x in ranked[:top_liquid_equities]]
        for info in chosen:
            sym = info["symbol"]
            seen.add(sym)
            sw_code = sw_map.get(info["code6"], "")
            candidates.append(
                {
                    "symbol": sym,
                    "name": info["name"],
                    "asset_class": "equity",
                    "correlation_cluster": _sw_code_to_cluster(sw_code),
                    "sw_industry_code": sw_code,
                    "tier": info["tier"],
                }
            )

    print(
        f"[CN Extra] Net-new candidates: {len(candidates)} "
        f"(etfs={sum(1 for x in candidates if x['asset_class']=='etf')}, equities={sum(1 for x in candidates if x['asset_class']=='equity')})",
        flush=True,
    )
    CN_EXP_1D.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    def _work_one(c: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame | None, str]:
        sym = c["symbol"]
        csv_p = CN_EXP_1D / f"{sym}.csv"
        if csv_p.exists():
            try:
                df = pd.read_csv(csv_p)
                if len(df) >= 60:
                    return c, df, "CACHED"
            except Exception:
                pass
        df = _fetch_cn_tx_5y(sym, c["asset_class"])
        if df is None or df.empty:
            return c, None, "EMPTY"
        return c, df, "FETCHED"

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_work_one, c) for c in candidates]
        done_i = 0
        for fut in as_completed(futs):
            done_i += 1
            c, df, tag = fut.result()
            sym = c["symbol"]
            if df is None or len(df) < 60:
                skipped.append({"symbol": sym, "reason": f"{tag}({0 if df is None else len(df)})"})
                continue
            px = float(df["raw_close"].iloc[-1])
            amt20 = float(df["amount"].tail(20).mean()) if "amount" in df.columns else 0.0
            bl = check_blacklist({
                "market": "CN",
                "symbol": sym,
                "name": c["name"],
                "asset_class": c["asset_class"],
                "entry_price": px,
                "avg_dollar_volume_20d": amt20,
                "is_otc": False,
            })
            if bl:
                skipped.append({"symbol": sym, "reason": "; ".join(bl)})
                continue
            if tag == "FETCHED":
                _save_ohlcv_csv(df, CN_EXP_1D / f"{sym}.csv")
            manifest_rows.append(
                {
                    "symbol": sym,
                    "name": c["name"],
                    "asset_class": c["asset_class"],
                    "correlation_cluster": c["correlation_cluster"],
                    "sw_industry_code": c.get("sw_industry_code", ""),
                    "tier": c["tier"],
                    "is_delisted": False,
                    "delisted_date": None,
                    "bars_cached": int(len(df)),
                    "csv_relpath": f"data/factors/cn_extra_expansion/1d/{sym}.csv",
                }
            )
            if done_i % 30 == 0 or done_i == len(candidates):
                print(f"  [CN Extra] Progress: {done_i}/{len(candidates)} (accepted={len(manifest_rows)}, skipped={len(skipped)})", flush=True)

    manifest_rows.sort(key=lambda x: (x["asset_class"] != "etf", x["symbol"]))
    CN_EXP_DIR.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Fetch supplemental Sina PIT quarterly fundamentals for newly added CN equities
    pit_rows_cnt = 0
    if not skip_pit:
        eq_syms = [r["symbol"] for r in manifest_rows if r["asset_class"] == "equity"]
        if eq_syms:
            print(f"[CN Extra] Fetching Sina PIT quarterly fundamentals for {len(eq_syms)} new CN equities...", flush=True)
            all_pit: list[pd.DataFrame] = []
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(fetch_single_sina_pit_recent, s, "2023") for s in eq_syms]
                for fut in as_completed(futs):
                    try:
                        df_p, _ = fut.result()
                        if isinstance(df_p, pd.DataFrame) and not df_p.empty:
                            all_pit.append(df_p)
                    except Exception:
                        pass
            if all_pit:
                merged_pit = pd.concat(all_pit, ignore_index=True)
                FUND_DIR.mkdir(parents=True, exist_ok=True)
                merged_pit.to_csv(CN_EXTRA_PIT_PATH, index=False, encoding="utf-8")
                pit_rows_cnt = len(merged_pit)

    summary = {
        "updated_at": now_utc8_iso(),
        "total_added": len(manifest_rows),
        "etfs_added": sum(1 for x in manifest_rows if x["asset_class"] == "etf"),
        "equities_added": sum(1 for x in manifest_rows if x["asset_class"] == "equity"),
        "pit_rows_saved": pit_rows_cnt,
        "skipped_count": len(skipped),
        "skipped": skipped[:25],
    }
    (CN_EXP_DIR / "meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Expand US & CN ETF + growth equity pools non-destructively.")
    parser.add_argument("--market", choices=["US", "CN", "ALL"], default="ALL")
    parser.add_argument("--cn-equities", type=int, default=100)
    parser.add_argument("--skip-pit", action="store_true", default=False)
    args = parser.parse_args()

    out: dict[str, Any] = {}
    t0 = time.monotonic()
    if args.market in {"US", "ALL"}:
        out["US"] = build_us_extra_expansion()
    if args.market in {"CN", "ALL"}:
        out["CN"] = build_cn_extra_expansion(top_liquid_equities=args.cn_equities, skip_pit=args.skip_pit)
    out["elapsed_sec"] = round(time.monotonic() - t0, 1)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
