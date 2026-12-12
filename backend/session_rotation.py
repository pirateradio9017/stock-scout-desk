"""Real-time 19-Theme US Session Rotation & 14-Theme CN Rotation Engine for Stock Scout Desk.

Ported and deeply adapted from 《美股交易台》 (`8b1223f` + `abee96c`):
- Exact 19 high-liquidity US thematic baskets (70 unique tickers + SPY benchmark)
- SPY-anchored 10-minute sliding-window print alignment (`min_required=2`; never lets 1 thin stock impersonate a theme)
- CNBC NLS/CTA batch primary (`PRE_MARKET` / `REGULAR` / `AFTER_HOURS`), surgical Nasdaq fallback for near-complete
  themes, and timestamp-verified Robinhood 24/5 fallback during `OVERNIGHT` / sparse `AFTER_HOURS`
- Stub-tick guards: CNBC `"UNCH" -> 0.0%`, extended-hours `[0.15x, 3.5x]` regular-close bounds, and `±250%` cap
- Three-tier anti-noise signal classification (`leader` / `strong` / `laggard` / `headwind` / `quiet`)
- 14-theme CN daily rotation built zero-latency from wide-universe scan snapshots
"""

from __future__ import annotations

import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Any

import requests

from backend.eastmoney_cn import (
    fetch_cn_em_boards,
    fetch_cn_em_index_quote,
    fetch_cn_sina_boards,
    fetch_cn_tencent_index_quote,
    load_cn_rotation_disk_cache,
    save_cn_rotation_disk_cache,
)
from backend.extended_session import (
    CNBC_NIGHT_MKT_TYPES,
    TZ_CN,
    TZ_ET,
    _fetch_yahoo_v7_overnight_batch,
    classify_us_session,
    fetch_us_extended_quotes_batch,
    get_us_trade_date,
)

CNBC_BATCH_URL = "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
MAX_EXTENDED_ABS_CHG_PCT = 250.0
MAX_ALIGNMENT_SPREAD = timedelta(minutes=10)
MAX_PRINT_AGE = timedelta(minutes=20)
ROTATION_TTL_SEC = 55.0

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

_ROT_LOCK = threading.RLock()
_US_ROT_CACHE: tuple[float, dict[str, Any]] | None = None
_CN_ROT_CACHE: tuple[float, dict[str, Any]] | None = None

# Exact 19 themes aligned with 《美股交易台》 src/config.py (ROTATION_THEMES)
US_ROTATION_THEMES: dict[str, tuple[str, ...]] = {
    "量子计算与加密安全": ("IONQ", "RGTI", "QBTS", "QUBT", "ARQQ"),
    "网络安全与零信任": ("CRWD", "PANW", "NET", "FTNT", "ZS", "S"),
    "晶圆制造与半导体设备": ("TSM", "ASML"),
    "光模块与高速互联": ("COHR", "LITE"),
    "芯片设计与计算": ("AMD", "NVDA", "AVGO"),
    "存储与数据中心硬件": ("MU", "WDC", "STX"),
    "云算力基础设施": ("NBIS", "CRWV", "IREN"),
    "企业软件与AI应用": ("PLTR", "SNOW", "CRM", "NOW", "DDOG"),
    "大型科技平台": ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"),
    "核电与先进核能": ("CEG", "OKLO", "SMR", "CCJ"),
    "公用事业与发电": ("XLU", "VST", "GEV", "VRT"),
    "商业航天与国防军工": ("LMT", "RTX", "RKLB", "ASTS", "KTOS"),
    "黄金与贵金属矿企": ("GLD", "GDX", "NEM"),
    "工业金属与战略矿产": ("FCX", "MP"),
    "生物医药与创新药": ("LLY", "MRNA", "XBI", "IBB"),
    "银行与资本市场": ("XLF", "JPM", "BAC", "MS"),
    "能源与油气生产": ("XLE", "XOM", "CVX", "OXY"),
    "住宅建筑与开发": ("ITB", "XHB", "DHI", "LEN"),
    "数字资产相关股票": ("COIN", "MSTR"),
}

US_THEME_META: dict[str, dict[str, Any]] = {
    "量子计算与加密安全": {"mainline": "M2", "cluster": "US_CYBER", "high_vol_theme": True},
    "网络安全与零信任": {"mainline": "M2", "cluster": "US_CYBER", "high_vol_theme": False},
    "晶圆制造与半导体设备": {"mainline": "M1", "cluster": "US_SEMI", "high_vol_theme": False},
    "光模块与高速互联": {"mainline": "M1", "cluster": "US_SEMI", "high_vol_theme": False},
    "芯片设计与计算": {"mainline": "M1", "cluster": "US_SEMI", "high_vol_theme": False},
    "存储与数据中心硬件": {"mainline": "M1", "cluster": "US_SEMI", "high_vol_theme": False},
    "云算力基础设施": {"mainline": "M3", "cluster": "US_CLOUD", "high_vol_theme": False},
    "企业软件与AI应用": {"mainline": "M2", "cluster": "US_CLOUD", "high_vol_theme": False},
    "大型科技平台": {"mainline": "M2", "cluster": "US_TECH", "high_vol_theme": False},
    "核电与先进核能": {"mainline": "M3", "cluster": "US_NUCLEAR", "high_vol_theme": False},
    "公用事业与发电": {"mainline": "M3", "cluster": "US_UTIL", "high_vol_theme": False},
    "商业航天与国防军工": {"mainline": "M4", "cluster": "US_DEFENSE", "high_vol_theme": False},
    "黄金与贵金属矿企": {"mainline": "M5", "cluster": "US_GOLD", "high_vol_theme": False},
    "工业金属与战略矿产": {"mainline": "M5", "cluster": "US_MAT", "high_vol_theme": False},
    "生物医药与创新药": {"mainline": "M6", "cluster": "US_BIOTECH", "high_vol_theme": False},
    "银行与资本市场": {"mainline": "M7", "cluster": "US_FIN", "high_vol_theme": False},
    "能源与油气生产": {"mainline": "M5", "cluster": "US_ENERGY", "high_vol_theme": False},
    "住宅建筑与开发": {"mainline": "M7", "cluster": "US_CONS", "high_vol_theme": False},
    "数字资产相关股票": {"mainline": "M7", "cluster": "US_FIN", "high_vol_theme": False},
}

HIGH_VOL_SPECULATIVE_SYMBOLS: frozenset[str] = frozenset({"IONQ", "RGTI", "QBTS", "QUBT", "ARQQ"})

_US_THEME_ETF_SYMS: frozenset[str] = frozenset({"XLU", "GLD", "GDX", "XBI", "IBB", "XLF", "XLE", "ITB", "XHB"})

_US_SYMBOL_CN_NAMES: dict[str, str] = {
    "IONQ": "IonQ量子",
    "RGTI": "Rigetti量子",
    "QBTS": "D-Wave量子",
    "QUBT": "Quantum Computing",
    "ARQQ": "Arqit量子安全",
    "CRWD": "CrowdStrike",
    "PANW": "派拓网络",
    "NET": "Cloudflare",
    "FTNT": "飞塔信息",
    "ZS": "Zscaler",
    "S": "SentinelOne",
    "TSM": "台积电",
    "ASML": "阿斯麦",
    "COHR": "相干光通信",
    "LITE": "Lumentum光模块",
    "AMD": "超威半导体",
    "NVDA": "英伟达",
    "AVGO": "博通",
    "MU": "美光科技",
    "WDC": "西部数据",
    "STX": "希捷科技",
    "NBIS": "Nebius新云",
    "CRWV": "CoreWeave算力",
    "IREN": "IREN算力电力",
    "PLTR": "Palantir",
    "SNOW": "Snowflake",
    "CRM": "赛富时",
    "NOW": "ServiceNow",
    "DDOG": "Datadog",
    "AAPL": "苹果",
    "MSFT": "微软",
    "AMZN": "亚马逊",
    "GOOGL": "谷歌",
    "META": "Meta",
    "TSLA": "特斯拉",
    "CEG": "星座能源",
    "OKLO": "Oklo核电",
    "SMR": "NuScale核电",
    "CCJ": "Cameco铀业",
    "XLU": "公用事业 ETF",
    "VST": "Vistra电力",
    "GEV": "GE Vernova",
    "VRT": "Vertiv液冷电力",
    "LMT": "洛克希德马丁",
    "RTX": "雷神技术",
    "RKLB": "Rocket Lab",
    "ASTS": "AST太空移动",
    "KTOS": "Kratos防务",
    "GLD": "黄金 ETF",
    "GDX": "金矿商 ETF",
    "NEM": "纽蒙特矿业",
    "FCX": "自由港铜金",
    "MP": "MP稀土材料",
    "LLY": "礼来制药",
    "MRNA": "Moderna",
    "XBI": "生物科技 ETF",
    "IBB": "纳指生科 ETF",
    "XLF": "金融 ETF",
    "JPM": "摩根大通",
    "BAC": "美国银行",
    "MS": "摩根士丹利",
    "XLE": "能源 ETF",
    "XOM": "埃克森美孚",
    "CVX": "雪佛龙",
    "OXY": "西方石油",
    "ITB": "房屋建筑 ETF",
    "XHB": "住宅建筑 ETF",
    "DHI": "霍顿房屋",
    "LEN": "莱纳建筑",
    "COIN": "Coinbase",
    "MSTR": "Strategy",
}

_US_SYMBOL_CLUSTER_OVERRIDES: dict[str, str] = {
    "AAPL": "US_TECH",
    "MSFT": "US_CLOUD",
    "AMZN": "US_CLOUD",
    "GOOGL": "US_COMM",
    "META": "US_COMM",
    "TSLA": "US_AUTO",
    "IREN": "US_NUCLEAR",
    "VST": "US_NUCLEAR",
    "GEV": "US_NUCLEAR",
    "XLU": "US_UTIL",
    "LLY": "US_HEALTH",
}


def _build_thematic_symbol_meta() -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for theme_name, syms in US_ROTATION_THEMES.items():
        tinfo = US_THEME_META[theme_name]
        for sym in syms:
            meta[sym] = {
                "symbol": sym,
                "name": _US_SYMBOL_CN_NAMES.get(sym, sym),
                "market": "US",
                "asset_class": "etf" if sym in _US_THEME_ETF_SYMS else "equity",
                "cluster": _US_SYMBOL_CLUSTER_OVERRIDES.get(sym, tinfo["cluster"]),
                "mainline": tinfo["mainline"],
                "theme": theme_name,
                "high_vol_speculative": sym in HIGH_VOL_SPECULATIVE_SYMBOLS,
            }
    return meta


THEMATIC_SYMBOL_META: dict[str, dict[str, Any]] = _build_thematic_symbol_meta()
US_SYMBOL_TO_THEME: dict[str, str] = {sym: info["theme"] for sym, info in THEMATIC_SYMBOL_META.items()}

# 14 core CN themes mapped to Scout Desk CN M1-M8 mainlines
CN_ROTATION_THEMES: dict[str, tuple[str, ...]] = {
    "光模块与算力通信": ("300308.SZ", "300502.SZ", "300394.SZ", "002281.SZ", "600522.SH"),
    "AI芯片与先进封装": ("688256.SH", "688041.SH", "688981.SH", "600584.SH", "002156.SZ"),
    "半导体设备与材料": ("002371.SZ", "688012.SH", "688072.SH", "688120.SH"),
    "国产算力服务器": ("601138.SH", "000977.SZ", "603019.SH", "000063.SZ"),
    "AI应用与基础软件": ("688111.SH", "002230.SZ", "300033.SZ", "600570.SH"),
    "人形机器人与灵巧手": ("601689.SH", "002050.SZ", "688017.SH", "300124.SZ"),
    "智能驾驶与整车龙头": ("002594.SZ", "601127.SH", "601633.SH", "000625.SZ"),
    "商业航天与国防军工": ("600893.SH", "600760.SH", "000768.SZ", "600150.SH"),
    "锂电储能与逆变器": ("300750.SZ", "300274.SZ", "600438.SH", "300014.SZ"),
    "电力电网与核电绿电": ("600900.SH", "601985.SH", "600406.SH", "601877.SH"),
    "黄金与战略有色资源": ("601899.SH", "600547.SH", "603993.SH", "601600.SH", "600111.SH"),
    "创新药与CXO出海": ("600276.SH", "603259.SH", "300760.SZ", "688235.SH"),
    "券商金融科技弹性": ("600030.SH", "300059.SZ", "601688.SH", "601211.SH"),
    "银行高股息与红利压舱": ("600036.SH", "601398.SH", "601088.SH", "600941.SH"),
}

CN_THEME_META: dict[str, dict[str, Any]] = {
    "光模块与算力通信": {"mainline": "M2", "high_vol_theme": False},
    "AI芯片与先进封装": {"mainline": "M1", "high_vol_theme": False},
    "半导体设备与材料": {"mainline": "M1", "high_vol_theme": False},
    "国产算力服务器": {"mainline": "M1", "high_vol_theme": False},
    "AI应用与基础软件": {"mainline": "M2", "high_vol_theme": False},
    "人形机器人与灵巧手": {"mainline": "M3", "high_vol_theme": False},
    "智能驾驶与整车龙头": {"mainline": "M3", "high_vol_theme": False},
    "商业航天与国防军工": {"mainline": "M3", "high_vol_theme": False},
    "锂电储能与逆变器": {"mainline": "M4", "high_vol_theme": False},
    "电力电网与核电绿电": {"mainline": "M4", "high_vol_theme": False},
    "黄金与战略有色资源": {"mainline": "M5", "high_vol_theme": False},
    "创新药与CXO出海": {"mainline": "M6", "high_vol_theme": False},
    "券商金融科技弹性": {"mainline": "M7", "high_vol_theme": False},
    "银行高股息与红利压舱": {"mainline": "M7", "high_vol_theme": False},
}

CN_SYMBOL_TO_THEME: dict[str, str] = {
    sym: theme_name
    for theme_name, syms in CN_ROTATION_THEMES.items()
    for sym in syms
}

SESSION_STAGE_CN: dict[str, str] = {
    "PRE_MARKET": "盘前",
    "REGULAR": "盘中",
    "INTRADAY": "盘中",
    "AFTER_HOURS": "盘后",
    "NIGHT_SESSION": "23H夜盘",
    "OVERNIGHT": "夜盘",
    "DAILY_PAUSE": "日结暂停",
    "HOLIDAY": "休市",
    "CLOSED_WEEKEND": "休市",
    "CN_DAILY": "当日",
    "CN_LIVE": "东财实时",
    "CN_CLOSE": "东财收盘",
    "CN_SINA": "全市场板块",
}


def _format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_ts(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or "T" not in raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    elif len(text) >= 5 and text[-5] in "+-" and text[-4:].isdigit():
        text = text[:-2] + ":" + text[-2:]
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


def _parse_pct_change(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    cleaned = str(raw).replace("%", "").replace(",", "").strip()
    if not cleaned:
        return None
    if cleaned.upper() == "UNCH":
        return 0.0
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _clean_pos_price(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    cleaned = str(raw).replace("$", "").replace(",", "").strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if (math.isfinite(val) and val > 0) else None


def _normalize_session_code(session: str) -> str:
    s = str(session or "").strip().upper()
    if s == "INTRADAY":
        return "REGULAR"
    return s


def _stamp_session_code(stamp: datetime) -> str:
    return classify_us_session(stamp.astimezone(TZ_ET))["session"]


MIN_REF_PRICE_RATIO = 0.15
MAX_REF_PRICE_RATIO = 3.5


def _validate_print_against_ref(
    price: float | None,
    change: float | None,
    ref_close: float | None = None,
) -> bool:
    """Unified sanity check across CNBC, Nasdaq, and Robinhood prints."""
    if price is None or change is None:
        return False
    if not (math.isfinite(price) and price > 0.0 and math.isfinite(change)):
        return False
    if abs(change) > MAX_EXTENDED_ABS_CHG_PCT:
        return False
    # Check implied price ratio from reported pct change even when ref_close is missing
    implied_ratio = 1.0 + (change / 100.0)
    if implied_ratio < MIN_REF_PRICE_RATIO or implied_ratio > MAX_REF_PRICE_RATIO:
        return False
    if ref_close is not None and math.isfinite(ref_close) and ref_close > 0.0:
        ratio = price / ref_close
        if ratio < MIN_REF_PRICE_RATIO or ratio > MAX_REF_PRICE_RATIO:
            return False
    return True


def _extract_nasdaq_ref_close(data: dict[str, Any], price: float | None, change: float | None) -> float | None:
    """Best-effort reference close extraction from Nasdaq quote payload."""
    sec = data.get("secondaryData") if isinstance(data.get("secondaryData"), dict) else {}
    prim = data.get("primaryData") if isinstance(data.get("primaryData"), dict) else {}
    for cand in (
        sec.get("lastSalePrice"),
        prim.get("previousClose"),
        data.get("previousClose"),
        sec.get("previousClose"),
    ):
        px = _clean_pos_price(cand)
        if px is not None:
            return px
    net_chg_raw = prim.get("netChange")
    if price is not None and net_chg_raw is not None:
        try:
            net_v = float(str(net_chg_raw).replace("$", "").replace(",", "").replace("+", "").strip())
            if math.isfinite(net_v):
                inferred = price - net_v
                if inferred > 0:
                    return inferred
        except (TypeError, ValueError):
            pass
    return None


def parse_cnbc_print(item: Any, now_utc: datetime, session: str) -> dict[str, Any] | None:
    """Parse a single CNBC batch quote entry with unified ref-price and freshness validation."""
    if not isinstance(item, dict):
        return None
    sym = str(item.get("symbol") or "").strip().upper()
    if not sym:
        return None
    norm_sess = _normalize_session_code(session)
    reg_px = _clean_pos_price(item.get("last"))
    prev_close_px = _clean_pos_price(item.get("previous_day_closing"))
    ref_px: float | None = None

    if norm_sess in {"NIGHT_SESSION", "OVERNIGHT"}:
        ext = item.get("ExtendedMktQuote")
        if not isinstance(ext, dict):
            return None
        ext_type = str(ext.get("type") or item.get("curmktstatus") or "").strip().upper()
        if ext_type not in CNBC_NIGHT_MKT_TYPES:
            return None
        price = _clean_pos_price(ext.get("last"))
        change = _parse_pct_change(ext.get("change_pct"))
        stamp = _parse_iso_ts(ext.get("last_time"))
        ref_px = reg_px or prev_close_px
        if price is not None and ref_px is not None and change is None:
            change = ((price / ref_px) - 1.0) * 100.0
    elif norm_sess in {"PRE_MARKET", "AFTER_HOURS"}:
        ext = item.get("ExtendedMktQuote")
        if not isinstance(ext, dict):
            return None
        ext_type = str(ext.get("type") or item.get("curmktstatus") or "").strip().upper()
        if norm_sess == "PRE_MARKET" and ext_type != "PRE_MKT":
            return None
        if norm_sess == "AFTER_HOURS" and ext_type not in {"POST_MKT", "AFTER_HOURS"}:
            return None
        price = _clean_pos_price(ext.get("last"))
        change = _parse_pct_change(ext.get("change_pct"))
        stamp = _parse_iso_ts(ext.get("last_time"))
        ref_px = reg_px or prev_close_px
    elif norm_sess == "REGULAR":
        if str(item.get("curmktstatus") or "").strip().upper() != "REG_MKT":
            return None
        price = reg_px
        change = _parse_pct_change(item.get("change_pct"))
        stamp = _parse_iso_ts(item.get("last_time"))
        ref_px = prev_close_px
        if stamp is None and item.get("last_time_msec"):
            try:
                ms = float(item["last_time_msec"])
                if math.isfinite(ms) and ms > 1_000_000_000_000:
                    stamp = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
            except (TypeError, ValueError):
                stamp = None
    else:
        return None

    if stamp is None or not _validate_print_against_ref(price, change, ref_px):
        return None

    stamp_et = stamp.astimezone(TZ_ET)
    now_et = now_utc.astimezone(TZ_ET)
    same_trade_date = (
        get_us_trade_date(stamp) == get_us_trade_date(now_utc)
        if norm_sess in {"NIGHT_SESSION", "OVERNIGHT"}
        else stamp_et.date() == now_et.date()
    )
    stamp_sess = _stamp_session_code(stamp)
    sess_ok = (
        stamp_sess in {"NIGHT_SESSION", "OVERNIGHT"}
        if norm_sess in {"NIGHT_SESSION", "OVERNIGHT"}
        else stamp_sess == norm_sess
    )
    if (
        not same_trade_date
        or not sess_ok
        or not (-timedelta(seconds=30) <= (now_utc - stamp.astimezone(timezone.utc)) <= MAX_PRINT_AGE)
    ):
        return None

    assert price is not None and change is not None
    px_digits = 4 if price < 10 else 2
    return {
        "sym": sym,
        "name": _US_SYMBOL_CN_NAMES.get(sym, sym),
        "change": round(change, 2),
        "price": round(price, px_digits),
        "trade_utc": _format_utc_iso(stamp),
    }


def parse_nasdaq_print(
    sym: str,
    data: Any,
    now_utc: datetime,
    session: str,
    *,
    ref_close: float | None = None,
) -> dict[str, Any] | None:
    """Parse a Nasdaq per-symbol quote response with unified reference-price & change sanity checks."""
    if not isinstance(data, dict):
        return None
    norm_sess = _normalize_session_code(session)
    allowed = {"pre-market"} if norm_sess == "PRE_MARKET" else ({"open", "market open"} if norm_sess == "REGULAR" else set())
    if not allowed or str(data.get("marketStatus") or "").strip().lower() not in allowed:
        return None
    trade = data.get("primaryData") or {}
    try:
        stamp = datetime.strptime(str(trade["lastTradeTimestamp"]), "%b %d, %Y %I:%M %p ET").replace(tzinfo=TZ_ET)
        change = _parse_pct_change(trade.get("percentageChange"))
        price = _clean_pos_price(trade.get("lastSalePrice"))
    except (TypeError, KeyError, ValueError, AttributeError):
        return None
    eff_ref = _clean_pos_price(ref_close) or _extract_nasdaq_ref_close(data, price, change)
    if not _validate_print_against_ref(price, change, eff_ref):
        return None
    if (
        stamp.date() != now_utc.astimezone(TZ_ET).date()
        or _stamp_session_code(stamp) != norm_sess
        or not (-timedelta(seconds=30) <= (now_utc - stamp.astimezone(timezone.utc)) <= MAX_PRINT_AGE)
    ):
        return None
    assert price is not None and change is not None
    sym_u = sym.strip().upper()
    px_digits = 4 if price < 10 else 2
    return {
        "sym": sym_u,
        "name": _US_SYMBOL_CN_NAMES.get(sym_u, sym_u),
        "change": round(change, 2),
        "price": round(price, px_digits),
        "trade_utc": _format_utc_iso(stamp),
    }


def select_aligned_members(
    base: dict[str, Any] | None,
    candidates: list[dict[str, Any] | None],
    *,
    min_required: int = 2,
    max_spread: timedelta = MAX_ALIGNMENT_SPREAD,
) -> list[dict[str, Any]]:
    """Select largest subset of theme prints within `max_spread` of `base` (SPY) and each other."""
    if not base or not base.get("trade_utc"):
        return []
    t_base = _parse_iso_ts(base["trade_utc"])
    if t_base is None:
        return []

    near: list[tuple[dict[str, Any], datetime]] = []
    for p in candidates:
        if not p or not p.get("trade_utc"):
            continue
        t = _parse_iso_ts(p["trade_utc"])
        if t is not None and abs(t - t_base) <= max_spread:
            near.append((p, t))
    if len(near) < min_required:
        return []

    starts = {t_base - max_spread}
    for _, t in near:
        starts.add(max(t_base - max_spread, min(t_base, t)))

    best_subset: list[tuple[dict[str, Any], datetime]] = []
    best_span_sec = float("inf")
    for left in sorted(starts):
        right = left + max_spread
        subset = [(p, t) for p, t in near if left <= t <= right]
        if len(subset) < min_required:
            continue
        all_ts = [t_base, *(t for _, t in subset)]
        span_sec = (max(all_ts) - min(all_ts)).total_seconds()
        if len(subset) > len(best_subset) or (len(subset) == len(best_subset) and span_sec < best_span_sec):
            best_subset = subset
            best_span_sec = span_sec

    return [p for p, _ in best_subset]


def classify_theme_signal_tier(
    member_count: int,
    change: float,
    excess: float,
    outperformers: int,
) -> str:
    """Three-tier anti-noise classification matching Trading Desk red lines."""
    if member_count < 2:
        return "quiet"
    if excess >= 2.0 and change >= 1.5 and outperformers * 3 >= member_count * 2:
        return "leader"
    if excess >= 1.5 and outperformers * 3 >= member_count * 2:
        return "strong"
    if excess <= -2.5 and change <= -2.0 and outperformers == 0:
        return "laggard"
    if excess <= -1.8 and outperformers == 0:
        return "headwind"
    return "quiet"


def _empty_rotation(market: str, session: str, now_utc: datetime, source: str = "NONE") -> dict[str, Any]:
    norm_sess = _normalize_session_code(session)
    universe = len(US_ROTATION_THEMES) if market.upper() == "US" else len(CN_ROTATION_THEMES)
    return {
        "active": False,
        "market": market.upper(),
        "session": norm_sess,
        "session_label": SESSION_STAGE_CN.get(norm_sess, norm_sess),
        "source": source,
        "sampled_utc": _format_utc_iso(now_utc),
        "sampled_cn": now_utc.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
        "universe": universe,
        "benchmark": None,
        "themes": [],
        "pulse_leaders": [],
        "pulse_laggards": [],
        "pulse_visible": False,
    }


def _robust_theme_change(changes: list[float]) -> float:
    """Guard theme equal-weight return against a single buyout/earnings outlier (>=15pp from median)."""
    if not changes:
        return 0.0
    if len(changes) >= 3:
        ordered = sorted(changes)
        med = ordered[len(ordered) // 2] if len(ordered) % 2 == 1 else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2.0
        deviations = [abs(x - med) for x in changes]
        max_dev = max(deviations)
        if max_dev >= 15.0:
            drop_idx = deviations.index(max_dev)
            trimmed = [x for i, x in enumerate(changes) if i != drop_idx]
            if trimmed:
                return round(float(mean(trimmed)), 2) or 0.0
    return round(float(mean(changes)), 2) or 0.0


def compare_session_prints(
    prints: dict[str, dict[str, Any]],
    now_utc: datetime,
    session: str,
    *,
    source_label: str = "CNBC",
) -> dict[str, Any]:
    """Aggregate timestamp-aligned US theme rotation relative to SPY with strict noise gating."""
    norm_sess = _normalize_session_code(session)
    base = prints.get("SPY")
    if not base:
        return _empty_rotation("US", norm_sess, now_utc, source=source_label)

    base_chg = float(base["change"])
    rows: list[dict[str, Any]] = []
    for name, symbols in US_ROTATION_THEMES.items():
        min_req = min(2, len(symbols))
        candidates = [prints.get(s) for s in symbols]
        members = select_aligned_members(base, candidates, min_required=min_req)
        if len(members) < min_req:
            continue
        chg = _robust_theme_change([float(p["change"]) for p in members])
        excess = round(chg - base_chg, 2) or 0.0
        outperformers = sum(1 for p in members if float(p["change"]) > base_chg)
        ordered = sorted(
            members,
            key=lambda p: (float(p["change"]) if chg >= 0 else -float(p["change"]), p["sym"]),
            reverse=True,
        )
        tmeta = US_THEME_META[name]
        tier = classify_theme_signal_tier(len(ordered), chg, excess, outperformers)
        rows.append(
            {
                "name": name,
                "mainline_id": tmeta["mainline"],
                "high_vol_theme": bool(tmeta["high_vol_theme"]),
                "change": chg,
                "excess": excess,
                "outperformers": outperformers,
                "member_count": len(ordered),
                "total_symbols": len(symbols),
                "signal_tier": tier,
                "members": ordered,
            }
        )

    rows.sort(key=lambda r: (-r["excess"], r["name"]))
    pulse_leaders = [r for r in rows if r["signal_tier"] == "leader"][:3]
    laggards_all = [r for r in rows if r["signal_tier"] == "laggard"]
    pulse_laggards = laggards_all[-1:] if laggards_all else []

    return {
        "active": len(rows) >= 2,
        "market": "US",
        "session": norm_sess,
        "session_label": SESSION_STAGE_CN.get(norm_sess, norm_sess),
        "source": source_label,
        "sampled_utc": _format_utc_iso(now_utc),
        "sampled_cn": now_utc.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
        "universe": len(US_ROTATION_THEMES),
        "benchmark": dict(base),
        "themes": rows,
        "pulse_leaders": pulse_leaders,
        "pulse_laggards": pulse_laggards,
        "pulse_visible": bool(pulse_leaders or pulse_laggards),
    }


def select_fallback_symbols(
    prints: dict[str, dict[str, Any]],
    rotation: dict[str, Any] | None,
) -> list[str]:
    """Prioritize SPY and missing symbols from themes 1 print short (or sparse overall coverage)."""
    resolved_names = {t["name"] for t in ((rotation or {}).get("themes") or [])}
    urgent: list[str] = []
    secondary: list[str] = []
    if "SPY" not in prints:
        urgent.append("SPY")
    for name, symbols in US_ROTATION_THEMES.items():
        if name in resolved_names:
            continue
        have = [s for s in symbols if s in prints]
        missing = [s for s in symbols if s not in prints]
        if len(have) >= 1:
            urgent.extend(missing)
        else:
            secondary.extend(missing)

    ordered = list(dict.fromkeys(urgent))
    if not rotation or len(rotation.get("themes") or []) < 6:
        ordered = list(dict.fromkeys([*ordered, *secondary]))
    return ordered[:14]


def _fetch_cnbc_chunk_sync(
    symbols: list[str],
    now_utc: datetime,
    session: str,
    ref_close_out: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    params = {
        "symbols": "|".join(symbols),
        "requestMethod": "itv",
        "noform": "1",
        "partnerId": "2",
        "fund": "1",
        "exthrs": "1",
        "output": "json",
        "events": "1",
    }
    raw: Any = None
    for attempt in range(2):
        try:
            resp = requests.get(CNBC_BATCH_URL, params=params, headers=_HTTP_HEADERS, timeout=8.5)
            resp.raise_for_status()
            raw = (resp.json().get("FormattedQuoteResult") or {}).get("FormattedQuote")
            if raw:
                break
        except Exception:
            if attempt == 0:
                time.sleep(0.35)
    items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        if isinstance(item, dict) and ref_close_out is not None:
            s_u = str(item.get("symbol") or "").strip().upper()
            r_px = _clean_pos_price(item.get("last")) or _clean_pos_price(item.get("previous_day_closing"))
            if s_u and r_px is not None:
                ref_close_out[s_u] = r_px
        p = parse_cnbc_print(item, now_utc, session)
        if p is not None:
            out[p["sym"]] = p
    return out


def _fetch_cnbc_batch_sync(
    symbols: list[str],
    now_utc: datetime,
    session: str,
    ref_close_out: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch CNBC batch quotes in 2 resilient chunks (~36 symbols each) with retry."""
    if len(symbols) <= 40:
        return _fetch_cnbc_chunk_sync(symbols, now_utc, session, ref_close_out=ref_close_out)
    mid = (len(symbols) + 1) // 2
    chunks = [symbols[:mid], symbols[mid:]]
    out: dict[str, dict[str, Any]] = {}
    chunk_refs: list[dict[str, float]] = [{}, {}]
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rot_cnbc") as pool:
        futs = [
            pool.submit(_fetch_cnbc_chunk_sync, ch, now_utc, session, chunk_refs[i] if ref_close_out is not None else None)
            for i, ch in enumerate(chunks)
        ]
        for fut in as_completed(futs):
            try:
                out.update(fut.result(timeout=18.0))
            except Exception:
                pass
    if ref_close_out is not None:
        for cr in chunk_refs:
            ref_close_out.update(cr)
    return out


def _fetch_nasdaq_one(
    sym: str,
    now_utc: datetime,
    session: str,
    *,
    ref_close: float | None = None,
) -> dict[str, Any] | None:
    asset = "etf" if (sym == "SPY" or sym in _US_THEME_ETF_SYMS) else "stocks"
    try:
        resp = requests.get(
            f"https://api.nasdaq.com/api/quote/{sym}/info",
            params={"assetclass": asset},
            headers=_HTTP_HEADERS,
            timeout=4.5,
        )
        if resp.status_code != 200:
            return None
        return parse_nasdaq_print(sym, resp.json().get("data"), now_utc, session, ref_close=ref_close)
    except Exception:
        return None


def _build_robinhood_session_prints(
    symbols: list[str],
    now_utc: datetime,
    *,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Convert fresh Robinhood 24/5 extended quotes into timestamped prints for OVERNIGHT / sparse AFTER_HOURS."""
    q_map = fetch_us_extended_quotes_batch(symbols, force=force, allow_fallback=False)
    out: dict[str, dict[str, Any]] = {}
    for sym, q in q_map.items():
        if not q or not q.get("available"):
            continue
        age_sec = q.get("age_sec")
        price = _clean_pos_price(q.get("price"))
        ref_close = _clean_pos_price(q.get("ref_close"))
        chg_pct = _parse_pct_change(q.get("chg_pct"))
        if age_sec is None or float(age_sec) < -30.0 or float(age_sec) > 1200.0:
            continue
        if not _validate_print_against_ref(price, chg_pct, ref_close):
            continue
        assert price is not None and chg_pct is not None
        stamp = now_utc - timedelta(seconds=max(0.0, float(age_sec)))
        px_digits = 4 if price < 10 else 2
        out[sym] = {
            "sym": sym,
            "name": _US_SYMBOL_CN_NAMES.get(sym, sym),
            "change": round(chg_pct, 2),
            "price": round(price, px_digits),
            "trade_utc": _format_utc_iso(stamp),
        }
    return out


def _build_yahoo_night_session_prints(
    symbols: list[str],
    now_utc: datetime,
) -> dict[str, dict[str, Any]]:
    """Fetch 23/5 Night Session prints via Yahoo v7 spark (`overnightMarketPrice` / `fulldayPrice`)."""
    q_map = _fetch_yahoo_v7_overnight_batch(symbols, now_utc=now_utc)
    out: dict[str, dict[str, Any]] = {}
    for sym, q in q_map.items():
        if not q or not q.get("available"):
            continue
        price = _clean_pos_price(q.get("price"))
        ref_close = _clean_pos_price(q.get("ref_close"))
        chg_pct = _parse_pct_change(q.get("chg_pct"))
        if not _validate_print_against_ref(price, chg_pct, ref_close):
            continue
        assert price is not None and chg_pct is not None
        age_sec = max(0.0, float(q.get("age_sec") or 0.0))
        stamp = now_utc - timedelta(seconds=age_sec)
        px_digits = 4 if price < 10 else 2
        out[sym] = {
            "sym": sym,
            "name": _US_SYMBOL_CN_NAMES.get(sym, sym),
            "change": round(chg_pct, 2),
            "price": round(price, px_digits),
            "trade_utc": _format_utc_iso(stamp),
        }
    return out


def fetch_us_session_rotation(
    *,
    force: bool = False,
    allow_in_pytest: bool = False,
) -> dict[str, Any]:
    """Fetch live 19-theme US session rotation with 55s cache, sliding alignment, and zero-noise gating."""
    global _US_ROT_CACHE
    now_utc = datetime.now(timezone.utc)
    sess_meta = classify_us_session(now_utc.astimezone(TZ_ET))
    session = sess_meta["session"]

    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return _empty_rotation("US", session, now_utc, source="TEST_BYPASS")

    if session in {"CLOSED_WEEKEND", "HOLIDAY", "DAILY_PAUSE"}:
        return _empty_rotation("US", session, now_utc, source=session)

    now_mono = time.monotonic()
    with _ROT_LOCK:
        if _US_ROT_CACHE and not force and (now_mono - _US_ROT_CACHE[0]) < ROTATION_TTL_SEC:
            return dict(_US_ROT_CACHE[1])

    batch_symbols = sorted({"SPY"}.union(*US_ROTATION_THEMES.values()))
    rotation: dict[str, Any]

    if session in {"PRE_MARKET", "REGULAR", "AFTER_HOURS"}:
        ref_close_map: dict[str, float] = {}
        prints = _fetch_cnbc_batch_sync(batch_symbols, now_utc, session, ref_close_out=ref_close_map)
        rotation = compare_session_prints(prints, now_utc, session, source_label="CNBC")

        # Surgical Nasdaq fallback for near-complete themes during PRE_MARKET / REGULAR
        if session in {"PRE_MARKET", "REGULAR"}:
            missing = select_fallback_symbols(prints, rotation)
            if missing:
                with ThreadPoolExecutor(max_workers=min(6, len(missing)), thread_name_prefix="rot_nq") as pool:
                    futs = {
                        pool.submit(_fetch_nasdaq_one, s, now_utc, session, ref_close=ref_close_map.get(s)): s
                        for s in missing
                    }
                    for fut in as_completed(futs):
                        try:
                            p = fut.result(timeout=5.0)
                            if p is not None:
                                prints[p["sym"]] = p
                        except Exception:
                            pass
                rotation = compare_session_prints(
                    prints,
                    datetime.now(timezone.utc),
                    session,
                    source_label="CNBC+NASDAQ",
                )

        # Fallback to Robinhood 24/5 during sparse AFTER_HOURS if CNBC has <2 themes
        if session == "AFTER_HOURS" and not rotation.get("active"):
            rh_prints = _build_robinhood_session_prints(batch_symbols, now_utc, force=force)
            if rh_prints:
                rotation = compare_session_prints(rh_prints, now_utc, session, source_label="ROBINHOOD_24_5")
    else:
        # NIGHT_SESSION (23/5) or OVERNIGHT (24/5): fuse Yahoo v7 23H + Robinhood 24/5 + CNBC NIGHT_MKT
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="rot_night") as pool:
            f_yh = pool.submit(_build_yahoo_night_session_prints, batch_symbols, now_utc)
            f_rh = pool.submit(_build_robinhood_session_prints, batch_symbols, now_utc, force=force)
            f_cnbc = pool.submit(_fetch_cnbc_batch_sync, batch_symbols, now_utc, session)
            yh_prints = f_yh.result()
            rh_prints = f_rh.result()
            cnbc_prints = f_cnbc.result()
        merged_prints = {**yh_prints, **rh_prints, **cnbc_prints}
        src_parts = [
            lbl for lbl, dct in (("CNBC", cnbc_prints), ("RH24/5", rh_prints), ("YAHOO_23H", yh_prints)) if dct
        ]
        src_lbl = "+".join(src_parts) if src_parts else "NIGHT_23H"
        rotation = compare_session_prints(merged_prints, now_utc, session, source_label=src_lbl)

    with _ROT_LOCK:
        _US_ROT_CACHE = (time.monotonic(), dict(rotation))
    return rotation


def compute_cn_theme_rotation(
    evaluated: list[dict[str, Any]],
    bench_ret_1d: float | None,
    *,
    bench_price: float | None = None,
    bench_trade_date: str | None = None,
) -> dict[str, Any]:
    """Compute 14-theme CN daily rotation relative to CSI 300 (510300.SH), separating sample time vs trade date."""
    now_utc = datetime.now(timezone.utc)
    if bench_ret_1d is None or not math.isfinite(float(bench_ret_1d)):
        return _empty_rotation("CN", "CN_DAILY", now_utc, source="UNIVERSE_SCAN")

    norm_bench_date = str(bench_trade_date).strip()[:10] if bench_trade_date else None
    if not norm_bench_date:
        # Infer latest trading date across evaluated universe when caller omits bench_trade_date
        dates_seen = [str(x.get("as_of_date") or "").strip()[:10] for x in evaluated if x.get("as_of_date")]
        dates_seen = [d for d in dates_seen if len(d) == 10]
        norm_bench_date = max(dates_seen) if dates_seen else None

    base_chg = round(float(bench_ret_1d), 2)
    by_sym = {str(x.get("symbol") or "").upper(): x for x in evaluated}
    rows: list[dict[str, Any]] = []
    total_valid_members = 0
    total_stale_members = 0

    for name, symbols in CN_ROTATION_THEMES.items():
        members: list[dict[str, Any]] = []
        stale_members: list[dict[str, Any]] = []
        for s in symbols:
            it = by_sym.get(s)
            if not it:
                continue
            ind = it.get("indicators") or {}
            tp = it.get("trade_plan") or {}
            chg_v = _parse_pct_change(ind.get("ret_1d_pct"))
            px_v = _clean_pos_price(tp.get("price"))
            if chg_v is None or px_v is None:
                continue
            m_date_raw = str(it.get("as_of_date") or "").strip()[:10]
            m_trade_date = m_date_raw if len(m_date_raw) == 10 else None
            # M11: Validate member trading date matches benchmark trading date (exclude stale prior-day bars)
            if norm_bench_date and m_trade_date and m_trade_date != norm_bench_date:
                stale_members.append({"sym": s, "name": str(it.get("name") or s), "trade_date": m_trade_date})
                total_stale_members += 1
                continue
            members.append(
                {
                    "sym": s,
                    "name": str(it.get("name") or s),
                    "change": round(chg_v, 2),
                    "price": round(px_v, 3 if px_v < 10 else 2),
                    "trade_date": m_trade_date or norm_bench_date,
                    "trade_utc": None,  # Daily fallback has no tick timestamp; keep empty instead of scan time
                }
            )
            total_valid_members += 1
        if len(members) < 2:
            continue
        chg = round(float(mean(m["change"] for m in members)), 2) or 0.0
        excess = round(chg - base_chg, 2) or 0.0
        outperformers = sum(1 for m in members if m["change"] > base_chg)
        ordered = sorted(
            members,
            key=lambda m: (m["change"] if chg >= 0 else -m["change"], m["sym"]),
            reverse=True,
        )
        tmeta = CN_THEME_META[name]
        tier = classify_theme_signal_tier(len(ordered), chg, excess, outperformers)
        rows.append(
            {
                "name": name,
                "mainline_id": tmeta["mainline"],
                "high_vol_theme": bool(tmeta["high_vol_theme"]),
                "change": chg,
                "excess": excess,
                "outperformers": outperformers,
                "member_count": len(ordered),
                "stale_member_count": len(stale_members),
                "total_symbols": len(symbols),
                "trade_date": norm_bench_date,
                "signal_tier": tier,
                "members": ordered,
                "stale_members": stale_members,
            }
        )

    rows.sort(key=lambda r: (-r["excess"], r["name"]))
    pulse_leaders = [r for r in rows if r["signal_tier"] == "leader"][:3]
    laggards_all = [r for r in rows if r["signal_tier"] == "laggard"]
    pulse_laggards = laggards_all[-1:] if laggards_all else []

    return {
        "active": len(rows) >= 2,
        "market": "CN",
        "session": "CN_DAILY",
        "session_label": "当日",
        "source": "UNIVERSE_SCAN",
        "sampled_utc": _format_utc_iso(now_utc),
        "sampled_cn": now_utc.astimezone(TZ_CN).strftime("%m-%d %H:%M:%S"),
        "market_trade_date": norm_bench_date,
        "valid_member_coverage": total_valid_members,
        "stale_member_excluded": total_stale_members,
        "universe": len(CN_ROTATION_THEMES),
        "benchmark": {
            "sym": "510300.SH",
            "name": "沪深300ETF",
            "change": base_chg,
            "price": round(float(bench_price), 3) if bench_price and bench_price > 0 else None,
            "trade_date": norm_bench_date,
            "trade_utc": None,  # Daily fallback has no tick timestamp
        },
        "themes": rows,
        "pulse_leaders": pulse_leaders,
        "pulse_laggards": pulse_laggards,
        "pulse_visible": bool(pulse_leaders or pulse_laggards),
    }


def _classify_cn_em_board_tier(
    change: float,
    excess: float,
    up_count: int | None,
    down_count: int | None,
    net_inflow: float | None,
) -> str:
    """Anti-noise signal tier for Eastmoney live CN boards (requires breadth & capital resonance)."""
    if up_count is None or down_count is None:
        # Sina fallback has no real constituent breadth/inflow: use stricter price-only classification, never fabricate 100% breadth
        if excess >= 2.2 and change >= 2.0:
            return "strong"
        if excess <= -2.5 and change <= -2.0:
            return "laggard"
        if excess <= -1.8:
            return "headwind"
        return "quiet"
    total = up_count + down_count
    up_ratio = (up_count / total) if total > 0 else 0.5
    inflow_v = float(net_inflow) if net_inflow is not None else 0.0
    if total >= 3 and excess >= 2.0 and change >= 1.5 and up_ratio >= 0.60 and inflow_v > 0:
        return "leader"
    if total >= 3 and excess >= 1.5 and up_ratio >= 0.55:
        return "strong"
    if total >= 3 and excess <= -2.5 and change <= -2.0 and up_ratio <= 0.25:
        return "laggard"
    if total >= 3 and excess <= -1.8 and up_ratio <= 0.35:
        return "headwind"
    return "quiet"


def _is_cn_trading_hours(now_cn: datetime) -> bool:
    from advisor.data_loader import is_cn_trading_day

    if not is_cn_trading_day(now_cn.date()):
        return False
    hm = now_cn.hour * 60 + now_cn.minute
    return ((9 * 60 + 25) <= hm <= (11 * 60 + 32)) or ((13 * 60) <= hm <= (15 * 60 + 5))


def _cn_rotation_session_label(now_cn: datetime, sess_code: str, source_tag: str) -> str:
    if source_tag != "EASTMONEY":
        return SESSION_STAGE_CN.get("CN_SINA", "全市场板块")
    if sess_code == "CN_LIVE":
        return SESSION_STAGE_CN.get("CN_LIVE", "东财实时")
    from advisor.data_loader import get_cn_holiday_name

    d = now_cn.date()
    hol = get_cn_holiday_name(d)
    if hol:
        return f"节假日休市({hol})"
    if d.weekday() >= 5:
        return "周末休市"
    hm = now_cn.hour * 60 + now_cn.minute
    if (11 * 60 + 32) < hm < (13 * 60):
        return "午间休市"
    return SESSION_STAGE_CN.get("CN_CLOSE", "东财收盘")


def fetch_cn_session_rotation(
    *,
    force: bool = False,
    allow_in_pytest: bool = False,
    industry_n: int = 16,
    concept_n: int = 16,
) -> dict[str, Any]:
    """Fetch live CN industry + concept board rotation from Eastmoney with 55s cache & fallback safety."""
    global _CN_ROT_CACHE
    now_utc = datetime.now(timezone.utc)
    now_cn = now_utc.astimezone(TZ_CN)
    sess_code = "CN_LIVE" if _is_cn_trading_hours(now_cn) else "CN_CLOSE"

    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return _empty_rotation("CN", sess_code, now_utc, source="TEST_BYPASS")

    now_mono = time.monotonic()
    ttl = 180.0 if _is_cn_trading_hours(now_cn) else 1800.0
    with _ROT_LOCK:
        if _CN_ROT_CACHE and not force and (now_mono - _CN_ROT_CACHE[0]) < ttl:
            return dict(_CN_ROT_CACHE[1])

    # Sequential Eastmoney calls (gentle gap inside eastmoney_cn prevents IP disconnects)
    bench = fetch_cn_em_index_quote("1.000300", force=force, allow_in_pytest=allow_in_pytest)
    ind_boards = fetch_cn_em_boards("industry", industry_n, descending=True, force=force, allow_in_pytest=allow_in_pytest) or []
    con_boards = fetch_cn_em_boards("concept", concept_n, descending=True, force=force, allow_in_pytest=allow_in_pytest) or []
    ind_laggards = (
        fetch_cn_em_boards("industry", max(8, industry_n // 2), descending=False, force=force, allow_in_pytest=allow_in_pytest) or []
        if (ind_boards or con_boards)
        else []
    )

    combined_raw = ind_boards + con_boards + ind_laggards
    source_tag = "EASTMONEY"
    if len(combined_raw) < 2:
        # Fallback 1: same-day persisted Eastmoney snapshot (preserves main capital-flow data)
        disk_rot = load_cn_rotation_disk_cache() if not allow_in_pytest else None
        if disk_rot:
            with _ROT_LOCK:
                _CN_ROT_CACHE = (time.monotonic(), dict(disk_rot))
            return dict(disk_rot)
        # Fallback 2: zero-rate-limit Sina full-market industry boards + Tencent CSI 300 anchor
        sina_boards = fetch_cn_sina_boards(top_n=24, allow_in_pytest=allow_in_pytest)
        if len(sina_boards) >= 2:
            combined_raw = sina_boards
            source_tag = "SINA_BOARDS"
            if not bench:
                bench = fetch_cn_tencent_index_quote(allow_in_pytest=allow_in_pytest)
        else:
            return _empty_rotation("CN", sess_code, now_utc, source="EASTMONEY_UNAVAILABLE")

    if not bench:
        bench = fetch_cn_tencent_index_quote(allow_in_pytest=allow_in_pytest)

    from advisor.data_loader import get_last_cn_trading_day

    eff_trade_utc = (
        _format_utc_iso(now_utc)
        if _is_cn_trading_hours(now_cn)
        else _format_utc_iso(
            datetime.combine(get_last_cn_trading_day(now_cn.date()), datetime.min.time(), tzinfo=TZ_CN)
            .replace(hour=15, minute=0)
            .astimezone(timezone.utc)
        )
    )
    base_chg = float(bench["change"]) if (bench and bench.get("change") is not None) else 0.0
    bench_obj = bench or {
        "sym": "510300.SH",
        "name": "沪深300",
        "change": base_chg,
        "price": None,
        "trade_utc": eff_trade_utc,
    }

    # Deduplicate overlapping board names & Shenwan II/III siblings (e.g. 白酒Ⅱ vs 白酒Ⅲ)
    dedup: dict[str, dict[str, Any]] = {}
    for b in combined_raw:
        raw_name = str(b.get("name") or "").strip()
        if not raw_name:
            continue
        key = raw_name.rstrip("ⅠⅡⅢ").strip() or raw_name
        prev = dedup.get(key)
        if prev is None or (b.get("kind") == "industry" and prev.get("kind") != "industry") or (
            b.get("kind") == prev.get("kind")
            and (
                (len(raw_name) < len(str(prev.get("name") or "")) and abs(float(b.get("change") or 0.0) - float(prev.get("change") or 0.0)) < 0.05)
                or float(b.get("net_inflow") or 0.0) > float(prev.get("net_inflow") or 0.0)
            )
        ):
            dedup[key] = b

    rows: list[dict[str, Any]] = []
    for b in dedup.values():
        chg = round(float(b["change"]), 2)
        excess = round(chg - base_chg, 2)
        up_raw = b.get("up_count")
        down_raw = b.get("down_count")
        up_cnt = int(up_raw) if up_raw is not None else None
        down_cnt = int(down_raw) if down_raw is not None else None
        tot_cnt = (
            max(1, up_cnt + down_cnt)
            if (up_cnt is not None and down_cnt is not None)
            else max(1, int(b.get("constituent_count") or 1))
        )
        inflow_raw = b.get("net_inflow")
        inflow = float(inflow_raw) if inflow_raw is not None else None
        inflow_yi = round(inflow / 1e8, 2) if inflow is not None else None
        tier = _classify_cn_em_board_tier(
            chg,
            excess,
            up_cnt,
            down_cnt,
            inflow,
        )

        members: list[dict[str, Any]] = []
        if b.get("leader_symbol"):
            members.append(
                {
                    "sym": b["leader_symbol"],
                    "name": b.get("leader_name") or b["leader_symbol"],
                    "change": round(float(b["leader_change"]), 2) if b.get("leader_change") is not None else chg,
                    "price": b.get("leader_price"),
                    "trade_utc": eff_trade_utc,
                }
            )
        rows.append(
            {
                "name": b["name"],
                "bk_code": b["bk_code"],
                "kind": b["kind"],
                "kind_cn": b.get("kind_cn", "板块"),
                "mainline_id": b.get("mainline_id", ""),
                "high_vol_theme": False,
                "change": chg,
                "excess": excess,
                "net_inflow": round(inflow, 2) if inflow is not None else None,
                "net_inflow_yi": inflow_yi,
                "up_count": up_cnt,
                "down_count": down_cnt,
                "outperformers": up_cnt,
                "member_count": tot_cnt,
                "total_symbols": tot_cnt,
                "signal_tier": tier,
                "members": members,
            }
        )

    rows.sort(key=lambda r: (-r["excess"], -(r["net_inflow"] or 0.0), r["name"]))
    if len(rows) > 24:
        # Preserve both top leaders (18) and weakest laggards (6) so headwind mainlines are never silently dropped
        top_part = rows[:18]
        seen_names = {r["name"] for r in top_part}
        tail_part = [r for r in rows[-8:] if r["name"] not in seen_names][-6:]
        rows = top_part + tail_part
    pulse_leaders = [r for r in rows if r["signal_tier"] == "leader"][:3]
    if not pulse_leaders:
        pulse_leaders = [r for r in rows if r["signal_tier"] == "strong" and (r["net_inflow"] is None or r["net_inflow"] > 0)][:3]
    laggards_all = [r for r in rows if r["signal_tier"] == "laggard"]
    pulse_laggards = laggards_all[-2:] if laggards_all else []

    eff_sess = sess_code if source_tag == "EASTMONEY" else "CN_SINA"
    rotation = {
        "active": len(rows) >= 2,
        "market": "CN",
        "session": eff_sess,
        "session_label": _cn_rotation_session_label(now_cn, sess_code, source_tag),
        "source": source_tag,
        "sampled_utc": _format_utc_iso(now_utc),
        "sampled_cn": now_cn.strftime("%m-%d %H:%M:%S"),
        "universe": len(rows),
        "benchmark": bench_obj,
        "themes": rows,
        "pulse_leaders": pulse_leaders,
        "pulse_laggards": pulse_laggards,
        "pulse_visible": bool(pulse_leaders or pulse_laggards),
    }

    if source_tag == "EASTMONEY" and not allow_in_pytest:
        save_cn_rotation_disk_cache(rotation)
    with _ROT_LOCK:
        _CN_ROT_CACHE = (time.monotonic(), dict(rotation))
    return rotation


def lookup_symbol_theme_context(
    market: str,
    symbol: str,
    rotation: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Resolve a symbol's thematic basket & live rotation peers (US 19 / CN 14 or Eastmoney live boards)."""
    mkt = market.upper()
    sym_u = symbol.strip().upper()
    sym_to_theme = US_SYMBOL_TO_THEME if mkt == "US" else CN_SYMBOL_TO_THEME
    theme_meta_map = US_THEME_META if mkt == "US" else CN_THEME_META
    theme_syms_map = US_ROTATION_THEMES if mkt == "US" else CN_ROTATION_THEMES

    # Dynamic match for Eastmoney live CN boards (covers newly injected board leaders)
    if mkt == "CN" and rotation and rotation.get("active") and rotation.get("source") == "EASTMONEY":
        for t in rotation.get("themes") or []:
            members = t.get("members") or []
            if any(str(m.get("sym") or "").upper() == sym_u for m in members):
                live_peers = [m for m in members if str(m.get("sym") or "").upper() != sym_u][:4]
                return {
                    "theme_name": str(t.get("name") or ""),
                    "bk_code": str(t.get("bk_code") or ""),
                    "mainline_id": str(t.get("mainline_id") or ""),
                    "high_vol_theme": False,
                    "high_vol_speculative": False,
                    "active": True,
                    "session": rotation.get("session", ""),
                    "session_label": rotation.get("session_label", "东财实时"),
                    "theme_change": t.get("change"),
                    "theme_excess": t.get("excess"),
                    "net_inflow_yi": t.get("net_inflow_yi"),
                    "outperformers": int(t.get("outperformers") or 0),
                    "member_count": int(t.get("member_count") or 0),
                    "total_symbols": int(t.get("total_symbols") or 0),
                    "signal_tier": str(t.get("signal_tier") or "quiet"),
                    "peers": live_peers,
                }

    theme_name = sym_to_theme.get(sym_u)
    if not theme_name:
        return None
    tmeta = theme_meta_map[theme_name]
    all_syms = theme_syms_map[theme_name]

    base_ctx: dict[str, Any] = {
        "theme_name": theme_name,
        "mainline_id": tmeta["mainline"],
        "high_vol_theme": bool(tmeta["high_vol_theme"]),
        "high_vol_speculative": sym_u in HIGH_VOL_SPECULATIVE_SYMBOLS,
        "active": False,
        "session": (rotation or {}).get("session", ""),
        "session_label": (rotation or {}).get("session_label", ""),
        "theme_change": None,
        "theme_excess": None,
        "outperformers": 0,
        "member_count": 0,
        "total_symbols": len(all_syms),
        "signal_tier": "quiet",
        "peers": [
            {"sym": s, "name": _US_SYMBOL_CN_NAMES.get(s, s), "change": None, "price": None}
            for s in all_syms
            if s != sym_u
        ][:4],
    }

    if not rotation or not rotation.get("active"):
        return base_ctx

    matched = next((t for t in (rotation.get("themes") or []) if t.get("name") == theme_name), None)
    if not matched:
        return base_ctx

    live_peers = [m for m in (matched.get("members") or []) if str(m.get("sym") or "").upper() != sym_u][:4]
    base_ctx.update(
        {
            "active": True,
            "session": rotation.get("session", ""),
            "session_label": rotation.get("session_label", ""),
            "theme_change": matched.get("change"),
            "theme_excess": matched.get("excess"),
            "outperformers": int(matched.get("outperformers") or 0),
            "member_count": int(matched.get("member_count") or 0),
            "signal_tier": str(matched.get("signal_tier") or "quiet"),
            "peers": live_peers or base_ctx["peers"],
        }
    )
    return base_ctx


def extract_breakout_leaders(rotation: dict[str, Any] | None, limit: int = 2) -> list[dict[str, Any]]:
    """Extract top noise-gated breakout leader tickers for the top macro ribbon (max 2)."""
    if not rotation or not rotation.get("active"):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    stage = str(rotation.get("session_label") or "盘前")
    for theme in (rotation.get("pulse_leaders") or [])[:limit]:
        members = theme.get("members") or []
        if not members:
            continue
        lead = members[0]
        sym = str(lead.get("sym") or "").upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        out.append(
            {
                "symbol": sym,
                "name": lead.get("name") or _US_SYMBOL_CN_NAMES.get(sym, sym),
                "price": lead.get("price"),
                "chg_pct": lead.get("change"),
                "theme": theme.get("name", ""),
                "theme_excess": theme.get("excess"),
                "stage": stage,
            }
        )
    return out[:limit]


def trim_session_rotation_memory() -> None:
    """Release short-TTL US/CN session rotation snapshot dicts from RAM after rebalance."""
    global _US_ROT_CACHE, _CN_ROT_CACHE
    with _ROT_LOCK:
        _US_ROT_CACHE = None
        _CN_ROT_CACHE = None
