"""Core Research & Diagnostics Engine for Stock Scout Desk.

Reuses `quant-research-desk` causal 6-playbook engine, SEC/Sina PIT fundamentals,
and persistent `advisor/watchlist.json` without ever touching `data/raw/` or placing orders.
Adds:
- 90-bar OHLCV + BBI/EMA/MACD/CMF + 36-bin Volume Profile series for interactive canvas charting
- Capital flow & ownership intelligence (CMF, U/D vol, VR, AVWAP deviations, US institutional/short/insider data)
- Real-time multi-source stock news (yfinance + RSS / CN fallback) with deterministic catalyst tagging
- Structured CIO 3-Question Reasoning (EDGE / PRICED-IN / EXECUTION + Red-Team Pre-Mortem + A/B Playbooks)
- Deterministic position sizing reference ($500,000 US / ¥1,000,000 CN paper discipline)
- Optional Gemini REST API narrative enhancement when GEMINI_API_KEY is configured
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import html
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

TZ_ET = ZoneInfo("America/New_York")

import numpy as np
import pandas as pd
import requests

APP_ROOT = Path(__file__).resolve().parents[1]


def _resolve_quant_desk_root() -> Path:
    env_p = os.environ.get("QUANT_DESK_ROOT", "").strip()
    if env_p:
        return Path(env_p).resolve()
    bundled = APP_ROOT / "quant-research-desk"
    if (bundled / "advisor").is_dir():
        return bundled
    return APP_ROOT.parent / "quant-research-desk"


QUANT_DESK_ROOT = _resolve_quant_desk_root()
if str(QUANT_DESK_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANT_DESK_ROOT))

from advisor.advanced_signals import (  # noqa: E402
    assess_market_regime,
    build_symbol_feature_frame,
)
from advisor.data_loader import (  # noqa: E402
    CN_CLUSTER_FALLBACK_ETF,
    CN_CLUSTER_TO_ETF,
    US_CLUSTER_FALLBACK_ETF,
    US_CLUSTER_TO_ETF,
    WATCHLIST_PATH,
    FundamentalsStore,
    fetch_single_stock_live,
    fetch_us_live_batch,
    get_cn_universe_meta,
    get_us_universe_meta,
    is_market_live_intraday,
    load_macro_snapshot,
    load_watchlist_meta,
    normalize_ticker,
    resolve_cn_style_benchmark,
)
from advisor.playbooks import (  # noqa: E402
    ACTION_LABELS,
    PLAYBOOK_LABELS,
    evaluate_stock_fusion,
    load_calibration_weights,
)
from backend.cn_l0_snapshot import get_cached_cn_l0_thermometer  # noqa: E402
from backend.event_calendar_gate import (  # noqa: E402
    evaluate_event_risk_gate,
    fetch_cn_periodic_report_schedule_map,
    fetch_us_earnings_window_map,
)
from backend.holding_lifecycle import classify_asset_track  # noqa: E402
from backend.self_critique_gate import (  # noqa: E402
    apply_self_critique_gate,
    compute_overhead_supply_metrics,
)
from backend.strategy_pods import (  # noqa: E402
    compute_sector_rrg_snapshot,
    evaluate_and_attach_pod_contract,
    reconcile_pod_exit_with_trade_plan,
)
from backend.universe_pool import compute_liquidity_visibility_metrics  # noqa: E402
from backend.conviction_engine import (  # noqa: E402
    CATEGORY_LABELS,
    build_buyer_catalyst_and_plan,
    build_setup_valuation,
    build_valuation_tag_and_score,
    classify_setup_category,
    compute_five_pillar_conviction,
    compute_macro_risk_budget,
    compute_single_stock_position_guide,
    fetch_us_equity_valuation_one,
    is_cn_event_severe_gated,
    is_cn_tail_spike_gated,
    is_headline_relevant,
    is_imminent_earnings_gate,
    is_multi_day_chase_gated,
    is_overheat_gated,
    is_sharp_drop_gated,
    is_single_day_chase_gated,
    is_supply_fade_gated,
    is_tactical_pullback_reclaim_wait,
    load_cn_cluster_pe_cache,
    reconcile_action_with_conviction,
    resolve_symbol_mainline,
)
from backend.taxonomy import (  # noqa: E402
    EXTRA_CLUSTER_TO_ETF,
    normalize_symbol_cluster,
)
from backend.cn_market_intel import (  # noqa: E402
    fetch_cn_event_risk_batch,
    load_cached_cn_weather,
)
from backend.decision_plan import (  # noqa: E402
    build_decision_plan,
    compute_resistance_aware_rr,
    resolve_action_consistent_conviction_label,
    sanitize_intraday_tail_copy,
)
from backend.regime_router import evaluate_dual_track_profile  # noqa: E402
from backend.cn_national_team import (  # noqa: E402
    NT_ETF_BY_SYMBOL,
    fetch_cn_stock_national_team_holders,
    load_cached_national_team_overview,
)
from backend.extended_session import (  # noqa: E402
    classify_us_session,
    evaluate_extended_guard,
    fetch_overseas_chip_snapshot,
    fetch_us_extended_quote,
    fetch_us_extended_quotes_batch,
    fetch_us_futures_overnight,
)
from backend.session_rotation import (  # noqa: E402
    HIGH_VOL_SPECULATIVE_SYMBOLS,
    THEMATIC_SYMBOL_META,
    extract_breakout_leaders,
    fetch_us_session_rotation,
    lookup_symbol_theme_context,
)
from backend.trading_desk_bridge import (  # noqa: E402
    format_news_recency_tag,
    load_trading_desk_brief,
    load_trading_desk_live_quotes,
)

ACTION_SHORT_CN: dict[str, str] = {
    "BUY_NOW": "可分批买",
    "BUY_BREAKOUT": "等突破买",
    "WAIT_PULLBACK": "好票等回踩",
    "HOLD_TRIM": "逢高减仓",
    "NO_BUY": "观望不买",
    "AVOID_EXIT": "坚决回避",
}

REGIME_SHORT_CN: dict[str, str] = {
    "RISK_ON": "顺风进攻",
    "SELECTIVE": "震荡精选",
    "DEFENSIVE": "逆风防守",
}

RRG_SHORT_CN: dict[str, str] = {
    "LEADING": "领涨",
    "IMPROVING_CROSS": "改善转强",
    "IMPROVING": "改善",
    "WEAKENING": "转弱",
    "LAGGING": "落后",
    "NEUTRAL": "中性",
}


def compute_rrg_quadrant(sec_close: pd.Series, bench_close: pd.Series) -> dict[str, Any]:
    """Compute date-aligned sector RRG quadrant via `strategy_pods.compute_sector_rrg_snapshot`."""
    s_ser = pd.to_numeric(sec_close, errors="coerce").dropna()
    b_ser = pd.to_numeric(bench_close, errors="coerce").dropna()
    s_ser = s_ser[~s_ser.index.duplicated(keep="last")]
    b_ser = b_ser[~b_ser.index.duplicated(keep="last")]
    s_al, b_al = s_ser.align(b_ser, join="inner")
    snap = compute_sector_rrg_snapshot(
        {"SECTOR": s_al.to_numpy(dtype=np.float64, copy=False)},
        b_al.to_numpy(dtype=np.float64, copy=False),
    )
    if "SECTOR" in snap:
        p_quad, r_rat, r_mom = snap["SECTOR"]
        return {
            "quadrant": "IMPROVING" if p_quad == "IMPROVING_CROSS" else p_quad,
            "pod_quadrant": p_quad,
            "rs_ratio": r_rat,
            "rs_momentum": r_mom,
        }
    return {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}

SMC_SHORT_CN: dict[str, str] = {
    "BULL_HH_HL": "多头抬升(HH/HL)",
    "BEAR_LH_LL": "空头压低(LH/LL)",
    "BULL_BOS": "多头突破(BOS)",
    "BEAR_BOS": "空头跌破(BOS)",
    "BULL_CHOCH": "多头反转(CHoCH)",
    "BEAR_CHOCH": "空头转弱(CHoCH)",
    "RANGE_CONSOLIDATION": "箱体震荡",
    "RANGE": "箱体震荡",
    "INSUFFICIENT_DATA": "样本不足",
    "NEUTRAL": "结构中性",
}

PLAYBOOK_SHORT_CN: dict[str, str] = {
    "P1_VCP_BREAKOUT": "VCP缩量突破",
    "P2_RESIDUAL_PULLBACK": "强势股回踩",
    "P3_PEAD_QUALITY": "财报超预期",
    "P4_LIQUIDITY_SWEEP": "破底翻回收",
    "P5_RRG_IGNITION": "板块轮动放量",
    "P6_DEFENSIVE_SHELTER": "避险防守",
    "US_PEAD_AVWAP": "跳空AVWAP回踩",
    "US_VCP_PIVOT": "VCP口袋支点",
    "US_CONNORS_MR": "RSI2恐慌反抽",
    "CN_LEADER_FIRST_YIN": "主线中军首阴",
    "CN_FREEZE_SURVIVOR": "冰点逆势活口",
    "CN_LOCK_LEFT_PEAK": "缩量锁仓过左峰",
    "CN_20CM_HTF": "20cm强势揉搓",
    "CN_ETF_SQUEEZE_FLOW": "ETF潜伏挤压",
    "etf_momentum": "ETF动量轮动",
}

_POD_TO_PLAYBOOK_SLOT: dict[str, str] = {
    "US_VCP_PIVOT": "P1_VCP_BREAKOUT",
    "CN_LOCK_LEFT_PEAK": "P1_VCP_BREAKOUT",
    "CN_20CM_HTF": "P1_VCP_BREAKOUT",
    "CN_LEADER_FIRST_YIN": "P2_RESIDUAL_PULLBACK",
    "US_PEAD_AVWAP": "P3_PEAD_QUALITY",
    "US_CONNORS_MR": "P4_LIQUIDITY_SWEEP",
    "CN_FREEZE_SURVIVOR": "P4_LIQUIDITY_SWEEP",
    "CN_ETF_SQUEEZE_FLOW": "P5_RRG_IGNITION",
    "etf_momentum": "P5_RRG_IGNITION",
}

FUND_GRADE_CN: dict[str, str] = {
    "A": "A级",
    "B": "B级",
    "C": "C级",
    "D": "D级",
    "ETF": "ETF质地",
    "LEV_ETF": "杠杆ETF",
    "DATA_PENDING": "财报待补",
}

FUND_SOURCE_CN: dict[str, str] = {
    "PIT_SEC": "SEC财报",
    "LIVE_YF": "实时财报",
    "PIT_SINA": "新浪财报",
    "ETF_FLOW": "ETF质地",
    "PENDING": "待补",
}


def format_fund_grade_cn(fund: dict[str, Any] | None) -> str:
    if not isinstance(fund, dict):
        return "财报待补"
    if fund.get("grade_cn"):
        return str(fund["grade_cn"])
    g = str(fund.get("grade") or "").strip()
    if not g or g == "-":
        return "财报待补"
    return FUND_GRADE_CN.get(g, f"{g}级")


def clean_fund_notes(notes: list[str] | None) -> list[str]:
    out: list[str] = []
    for n in notes or []:
        s = str(n or "").replace("(DATA_PENDING)", "").replace("（DATA_PENDING）", "").replace("DATA_PENDING", "数据暂缺").strip()
        if s:
            out.append(s)
    return out


def summarize_insider_trades(trades: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Classify recent Form 4 filings into actionable open-market buys vs cluster sells (ignoring grants)."""
    buys, sells = 0, 0
    buy_val, sell_val = 0.0, 0.0
    for tx in (trades or [])[:8]:
        txt = str(tx.get("text") or "").lower()
        val = float(tx.get("value") or 0.0)
        if any(k in txt for k in ("grant", "award", "conversion", "exercise", "gift", "tax", "withhold")):
            continue
        if any(k in txt for k in ("purchase", "buy", "买入", "增持")):
            buys += 1
            buy_val += max(0.0, val)
        elif any(k in txt for k in ("sale", "sell", "sold", "卖出", "减持")):
            sells += 1
            sell_val += max(0.0, val)

    if buys >= 1 and buy_val >= sell_val:
        sig = "NET_BUY"
        summary = f"近期公开 Form 4 出现 {buys} 笔高管/内部人真金白银买入（约 ${buy_val/1e6:.2f}M）" if buy_val >= 1e5 else f"近期公开 Form 4 出现 {buys} 笔内部人增持记录"
    elif sells >= 3 and buys == 0 and sell_val >= 5e5:
        sig = "HEAVY_SELL"
        summary = f"近期公开 Form 4 出现 {sells} 笔内部人集中减持（合计约 ${sell_val/1e6:.1f}M），需警惕高位兑现"
    elif sells >= 1 and buys == 0:
        sig = "MILD_SELL"
        summary = f"近期存在 {sells} 笔常规内部人减持披露（未见高管公开增持）"
    else:
        sig = "NEUTRAL"
        summary = ""
    return {
        "buys": buys,
        "sells": sells,
        "buy_val": round(buy_val, 0),
        "sell_val": round(sell_val, 0),
        "signal": sig,
        "summary": summary,
    }

TZ_CN = timezone(timedelta(hours=8))

# In-memory TTL caches protected by a re-entrant lock
_CACHE_LOCK = threading.RLock()
_STOCK_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_MACRO_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_MACRO_SNAP_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_BENCH_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_PROFILE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_NEWS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_AI_REASON_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_AI_DISK_LOCK = threading.RLock()
_AI_REASON_SEMAPHORE = threading.BoundedSemaphore(4)
_AI_INFLIGHT: dict[str, tuple[threading.Event, dict[str, Any] | None]] = {}
AI_REASON_PROMPT_VERSION = "AI_REASON_V4_20261206"
AI_REASON_TOTAL_BUDGET_SEC = 85.0  # Strictly < 105s Worker timeout so origin never burns orphan quota after edge abort
AI_REASON_PRICE_INVALIDATE_PCT = 0.02  # 2.00% actual relative price move invalidates cached diagnosis
_NEWS_ZH_CACHE: dict[str, dict[str, str]] = {}
_NEWS_ZH_CACHE_LOADED = False
_INFLIGHT: dict[str, threading.Event] = {}
_DISK_CACHE_LOADED = False
_PREWARM_ACTIVE = False
_FUND_STORE: FundamentalsStore | None = None
_FUND_SNAP_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
FUND_SNAP_TTL_SEC = 1800.0
_CALIBRATION: dict[str, Any] | None = None
_IO_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="scout_io")
_SUB_IO_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="scout_sub_io")

DISK_WATCHLIST_CACHE_PATH = APP_ROOT / "data" / "watchlist_stock_cache.json"
DISK_NEWS_ZH_CACHE_PATH = APP_ROOT / "data" / "news_zh_cache.json"
DISK_AI_REASON_CACHE_PATH = APP_ROOT / "data" / "ai_reason_cache.json"
_AI_REASON_DISK_LOADED = False
NEWS_SCHEMA_VERSION = 2
CIO_SCHEMA_VERSION = 2

STOCK_TTL_SEC = 300.0
STOCK_STALE_TTL_SEC = 1800.0
STOCK_INTRADAY_TTL_SEC = 45.0
STOCK_INTRADAY_STALE_TTL_SEC = 120.0
MACRO_TTL_SEC = 180.0
MACRO_SNAP_TTL_SEC = 300.0
BENCH_TTL_SEC = 600.0
PROFILE_TTL_SEC = 1800.0
NEWS_TTL_SEC = 300.0
AI_REASON_TTL_SEC = max(300.0, float(os.environ.get("SCOUT_AI_REASON_TTL_SEC", "7200") or "7200"))  # 2h persistent cache (invalidates immediately on >=2% move or fresh news)

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_DEEPSEEK_REASON_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_FLASH_MODEL = "deepseek-flash"
DEFAULT_GEMINI_REASON_MODEL = "gemini-3.5-flash-lite"

SECTOR_TO_US_CLUSTER: dict[str, str] = {
    "Technology": "US_TECH",
    "Communication Services": "US_COMM",
    "Financial Services": "US_FIN",
    "Energy": "US_ENERGY",
    "Healthcare": "US_HEALTH",
    "Industrials": "US_IND",
    "Consumer Cyclical": "US_CONS",
    "Consumer Defensive": "US_STAPLE",
    "Utilities": "US_UTIL",
    "Basic Materials": "US_MAT",
    "Real Estate": "US_REIT",
}

NEWS_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "财报业绩",
        (
            "earnings", "quarter", "q1", "q2", "q3", "q4", "revenue", "arr",
            "free cash flow", "eps", "guidance", "beat", "miss",
            "财报", "业绩", "季报", "年报", "营收", "净利", "现金流", "业绩会", "指引",
        ),
    ),
    (
        "并购资本",
        (
            "acquire", "acquisition", "merger", "buyout", "takeover", "offering",
            "buyback", "repurchase", "split", "dividend", "insider", "form 4", "stake",
            "并购", "收购", "增持", "减持", "回购", "分红", "套现", "持股变动",
        ),
    ),
    (
        "大行评级",
        (
            "upgraded", "upgrades", "downgraded", "downgrades", "price target",
            "overweight", "underweight", "outperform", "reiterate", "initiates",
            "analyst", "ubs", "morgan stanley", "goldman", "jpmorgan", "barclays",
            "评级", "目标价", "研报", "上调目标价", "下调目标价", "上调评级", "下调评级",
        ),
    ),
    (
        "监管风险",
        (
            "sec", "antitrust", "lawsuit", "probe", "investigation", "tariff",
            "ban", "sanction", "recall", "warning", "downturn",
            "short position", "short positions", "short seller", "bet against",
            "调查", "诉讼", "监管", "处罚", "风险", "做空", "听证", "关税", "禁令", "裁决",
        ),
    ),
    (
        "产品催化",
        (
            "ai", "launch", "unveil", "unveiling", "contract", "partnership",
            "deal", "order", "backlog", "chip", "inference", "data center",
            "fda", "approval", "innovation", "security upgrade",
            "post-quantum", "pqc", "quantum", "zero trust", "hbm", "dram", "nand",
            "smr", "uranium", "nuclear", "orbital", "satellite",
            "订单", "合作", "发布", "算力", "中标", "升级", "推理", "新品",
            "后量子", "量子计算", "零信任", "存储芯片", "核电", "铀矿", "商业航天", "卫星",
        ),
    ),
]


def _compile_kw_regex(keywords: tuple[str, ...]) -> re.Pattern[str]:
    parts: list[str] = []
    for kw in keywords:
        esc = re.escape(kw)
        if kw.isascii():
            parts.append(rf"(?<![a-z0-9]){esc}(?![a-z0-9])")
        else:
            parts.append(esc)
    return re.compile("|".join(parts), re.IGNORECASE)


_COMPILED_NEWS_TAG_RULES: list[tuple[str, re.Pattern[str]]] = [
    (label, _compile_kw_regex(kws)) for label, kws in NEWS_CATEGORY_RULES
]
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_LONG_EN_RUN_RE = re.compile(r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,}){4,}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_EM_PREFIX_RE = re.compile(
    r"^[，,；;、\s]*(?:纳斯达克|纽交所|美交所|上交所|深交所|港交所|北交所)[：:]\s*[A-Za-z0-9.\-]+[）\)]\s*"
)
_EM_NOISE_RE = re.compile(r"(个股掘金|概念热股|证券之星|涨停[：:].*概念)", re.IGNORECASE)
_GENERIC_NAME_STOPWORDS = frozenset(
    {
        "inc", "corp", "corporation", "co", "company", "holdings", "holding",
        "group", "ltd", "limited", "plc", "nv", "sa", "ag", "class", "common",
        "stock", "shares", "etf", "fund", "trust", "proshares", "direxion",
        "ishares", "vanguard", "spdr", "daily", "bull", "bear", "3x", "2x",
        "technologies", "technology", "systems", "solutions", "international",
    }
)


def _load_dotenv_if_present() -> None:
    env_p = APP_ROOT / ".env"
    if not env_p.exists():
        return
    try:
        for raw_line in env_p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


_load_dotenv_if_present()


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas types and replace NaN/Inf with None for strict JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def _trim_linux_heap() -> None:
    """Run cyclic GC and return idle glibc malloc arenas to the OS on Linux."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _get_fund_store(force_reload: bool = False) -> FundamentalsStore:
    global _FUND_STORE
    with _CACHE_LOCK:
        if _FUND_STORE is None or force_reload:
            _FUND_STORE = FundamentalsStore()
        return _FUND_STORE


_DEFAULT_GET_FUND_STORE = _get_fund_store


def _get_symbol_fund_snapshot(
    market: str,
    sym: str,
    as_of_date: str | None = None,
    *,
    force_reload: bool = False,
) -> dict[str, Any]:
    """Fetch a single symbol's PIT fundamentals snapshot without pinning 25MB FundamentalsStore in RAM."""
    if _get_fund_store is not _DEFAULT_GET_FUND_STORE:
        return dict(_get_fund_store().get_snapshot(market, sym, as_of_date=as_of_date))
    with _CACHE_LOCK:
        resident_store = _FUND_STORE
    if resident_store is not None and not force_reload:
        return dict(resident_store.get_snapshot(market, sym, as_of_date=as_of_date))

    cache_k = f"{str(market).upper()}:{str(sym).upper()}:{str(as_of_date or '')[:10]}"
    now_m = time.monotonic()
    if not force_reload:
        with _CACHE_LOCK:
            hit = _FUND_SNAP_CACHE.get(cache_k)
            if hit and (now_m - hit[0]) < FUND_SNAP_TTL_SEC:
                return dict(hit[1])

    temp_store = FundamentalsStore()
    try:
        snap = dict(temp_store.get_snapshot(market, sym, as_of_date=as_of_date))
    finally:
        del temp_store
    with _CACHE_LOCK:
        if len(_FUND_SNAP_CACHE) >= 96 and cache_k not in _FUND_SNAP_CACHE:
            for old_k in list(_FUND_SNAP_CACHE.keys())[:-95]:
                _FUND_SNAP_CACHE.pop(old_k, None)
        _FUND_SNAP_CACHE[cache_k] = (time.monotonic(), dict(snap))
    _trim_linux_heap()
    return snap


def _get_calibration() -> dict[str, Any]:
    global _CALIBRATION
    with _CACHE_LOCK:
        if _CALIBRATION is None:
            _CALIBRATION = load_calibration_weights()
        return _CALIBRATION


def _get_cached_series(symbol: str, force: bool = False) -> pd.DataFrame:
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _BENCH_CACHE.get(symbol)
        if hit and not force and (now - hit[0]) < BENCH_TTL_SEC:
            return hit[1]
    _, _, df, _, _ = fetch_single_stock_live(symbol)
    if df is not None and not df.empty:
        with _CACHE_LOCK:
            if len(_BENCH_CACHE) >= 6 and symbol not in _BENCH_CACHE:
                for old_k in list(_BENCH_CACHE.keys())[:-5]:
                    _BENCH_CACHE.pop(old_k, None)
            _BENCH_CACHE[symbol] = (time.monotonic(), df)
        return df
    return pd.DataFrame()


def _get_cached_macro_snapshot(market: str, force: bool = False) -> dict[str, Any]:
    if market != "US":
        return {}
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _MACRO_SNAP_CACHE.get(market)
        if hit and not force and (now - hit[0]) < MACRO_SNAP_TTL_SEC:
            return hit[1]
    snap = load_macro_snapshot(market, {}, live=True)
    if isinstance(snap, dict):
        with _CACHE_LOCK:
            _MACRO_SNAP_CACHE[market] = (time.monotonic(), snap)
        return snap
    return {}


def _get_cached_profile(market: str, sym: str, asset_class: str, force: bool = False) -> dict[str, Any]:
    key = f"{market}:{sym}"
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _PROFILE_CACHE.get(key)
        if hit and not force and (now - hit[0]) < PROFILE_TTL_SEC:
            return hit[1]
    prof = fetch_market_profile_and_ownership(market, sym, asset_class)
    with _CACHE_LOCK:
        if len(_PROFILE_CACHE) >= 16 and key not in _PROFILE_CACHE:
            for old_k in list(_PROFILE_CACHE.keys())[:-15]:
                _PROFILE_CACHE.pop(old_k, None)
        _PROFILE_CACHE[key] = (time.monotonic(), prof)
    return prof


def _get_cached_news(market: str, sym: str, name: str, force: bool = False) -> dict[str, Any]:
    key = f"{market}:{sym}"
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _NEWS_CACHE.get(key)
        if hit and not force and (now - hit[0]) < NEWS_TTL_SEC:
            return hit[1]
    news = fetch_stock_news(market, sym, name)
    with _CACHE_LOCK:
        if len(_NEWS_CACHE) >= 16 and key not in _NEWS_CACHE:
            for old_k in list(_NEWS_CACHE.keys())[:-15]:
                _NEWS_CACHE.pop(old_k, None)
        _NEWS_CACHE[key] = (time.monotonic(), news)
    return news


def trim_engine_transient_caches(*, drop_fund_store: bool = False) -> None:
    """Bound single-stock/news/profile/benchmark caches (and optionally PIT FundamentalsStore) after rebalance runs."""
    global _FUND_STORE
    with _CACHE_LOCK:
        if drop_fund_store:
            _FUND_STORE = None
        for bucket, cap in (
            (_STOCK_CACHE, 6),
            (_NEWS_CACHE, 12),
            (_PROFILE_CACHE, 12),
            (_BENCH_CACHE, 4),
            (_AI_REASON_CACHE, 12),
            (_FUND_SNAP_CACHE, 48),
            (_NEWS_ZH_CACHE, 80),
        ):
            if len(bucket) > cap:
                for old_k in list(bucket.keys())[:-cap]:
                    bucket.pop(old_k, None)
    if drop_fund_store:
        _trim_linux_heap()


def _load_disk_watchlist_cache() -> None:
    global _DISK_CACHE_LOADED
    with _CACHE_LOCK:
        if _DISK_CACHE_LOADED:
            return
        _DISK_CACHE_LOADED = True
        if not DISK_WATCHLIST_CACHE_PATH.exists():
            return
        try:
            raw = json.loads(DISK_WATCHLIST_CACHE_PATH.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            # Seed slightly stale so first click is instant (<1ms) while triggering quiet refresh
            stale_ts = time.monotonic() - (STOCK_TTL_SEC + 5.0)
            for k, payload in raw.items():
                if not (isinstance(payload, dict) and payload.get("ok") and k not in _STOCK_CACHE):
                    continue
                news_block = payload.get("news") if isinstance(payload.get("news"), dict) else {}
                reason_block = payload.get("reasoning") if isinstance(payload.get("reasoning"), dict) else {}
                diag_block = payload.get("diagnosis") if isinstance(payload.get("diagnosis"), dict) else {}
                if (
                    news_block.get("schema_version") != NEWS_SCHEMA_VERSION
                    or reason_block.get("mode") != "DETERMINISTIC_CIO_V3"
                    or reason_block.get("cio_schema") != CIO_SCHEMA_VERSION
                    or "conviction_tier" not in diag_block
                    or "theme_rotation" not in diag_block
                ):
                    continue
                _STOCK_CACHE[k] = (stale_ts, payload)
        except Exception:
            pass


def _save_disk_watchlist_cache_entry(cache_key: str, payload: dict[str, Any]) -> None:
    try:
        with _CACHE_LOCK:
            cur: dict[str, Any] = {}
            if DISK_WATCHLIST_CACHE_PATH.exists():
                try:
                    loaded = json.loads(DISK_WATCHLIST_CACHE_PATH.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        cur = loaded
                except Exception:
                    cur = {}
            cur[cache_key] = payload
            # Keep bounded to 25 most recent entries
            if len(cur) > 25:
                for old_k in list(cur.keys())[:-25]:
                    cur.pop(old_k, None)
            import tempfile

            DISK_WATCHLIST_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            content = json.dumps(cur, ensure_ascii=False, allow_nan=False)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{DISK_WATCHLIST_CACHE_PATH.name}.", suffix=".tmp", dir=str(DISK_WATCHLIST_CACHE_PATH.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                    tmpf.write(content)
                    tmpf.flush()
                    os.fsync(tmpf.fileno())
                try:
                    os.chmod(tmp_name, 0o644)
                except OSError:
                    pass
                os.replace(tmp_name, DISK_WATCHLIST_CACHE_PATH)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
    except Exception:
        pass


def _safe_float(v: Any, nd: int | None = None) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, nd) if nd is not None else f


def _read_latest_mainline_score(market: str, ml_id: str) -> dict[str, Any] | None:
    p = APP_ROOT / "data" / "daily_picks" / f"latest_{market.upper()}.json"
    if p.exists():
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
            for ml in snap.get("mainlines") or []:
                if ml.get("id") == ml_id:
                    return ml
        except Exception:
            pass
    return None


def _read_latest_session_rotation(market: str) -> dict[str, Any] | None:
    p = APP_ROOT / "data" / "daily_picks" / f"latest_{market.upper()}.json"
    if p.exists():
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
            rot = snap.get("session_rotation")
            if isinstance(rot, dict):
                return rot
        except Exception:
            pass
    return None


def _read_latest_market_context(market: str) -> tuple[float, float, str, bool | None]:
    """Reuse real measured breadth & credit trend from latest daily picks snapshot so single-stock & picks regime match."""
    p = APP_ROOT / "data" / "daily_picks" / f"latest_{market.upper()}.json"
    if p.exists():
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
            reg = snap.get("regime") or {}
            det = reg.get("details") or {}
            b_bbi = _safe_float(det.get("breadth_above_bbi_pct"))
            b_ma50 = _safe_float(det.get("breadth_above_ma50_pct"))
            hyg_ok = det.get("hyg_ief_above_ma50")
            if hyg_ok is None and any("高收益信用利差走弱" in str(n) for n in (reg.get("notes") or [])):
                hyg_ok = False
            if b_bbi is not None and b_ma50 is not None:
                return round(b_bbi / 100.0, 4), round(b_ma50 / 100.0, 4), str(snap.get("date") or "SNAPSHOT"), hyg_ok
        except Exception:
            pass
    return 0.50, 0.50, "FALLBACK_50PCT", None


def get_macro_strip(force: bool = False) -> dict[str, Any]:
    """Fetch compact cross-asset water temperature strip (ES/NQ 24h futures + SPY/QQQ/SMH/RSP/VIX/TNX/Gold)."""
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _MACRO_CACHE.get("strip")
        if hit and not force and (now - hit[0]) < MACRO_TTL_SEC:
            return hit[1]

    syms = ["SPY", "QQQ", "SMH", "RSP", "^VIX", "^VIX3M", "^TNX", "GC=F"]
    labels = {
        "SPY": "标普500",
        "QQQ": "纳指100",
        "SMH": "半导体",
        "RSP": "等权标普",
        "^VIX": "恐慌VIX",
        "^TNX": "10Y美债",
        "GC=F": "黄金期货",
    }
    fut_futures = _SUB_IO_POOL.submit(fetch_us_futures_overnight, force)
    fut_rot = _SUB_IO_POOL.submit(fetch_us_session_rotation, force=force)
    frames = fetch_us_live_batch(syms, period="1mo")
    us_futures = fut_futures.result()
    try:
        us_rotation = fut_rot.result(timeout=8.0)
    except Exception:
        us_rotation = None
    breakout_leaders = extract_breakout_leaders(us_rotation, limit=2)
    us_session = classify_us_session()

    # Zero-cost co-located Trading Desk intelligence reuse (0 extra DeepSeek calls)
    td_brief = load_trading_desk_brief()
    td_live = load_trading_desk_live_quotes()
    overseas_chips: list[dict[str, Any]] = []
    if td_live.get("fresh") and isinstance(td_live.get("quotes"), dict):
        for o_sym, o_lbl in (("2330.TW", "台积电台股"), ("000660.KS", "SK海力士"), ("005930.KS", "三星电子"), ("ASML.AS", "阿斯麦欧股")):
            q_o = td_live["quotes"].get(o_sym)
            if isinstance(q_o, dict) and q_o.get("price") is not None and q_o.get("chg") is not None:
                overseas_chips.append(
                    {
                        "symbol": o_sym,
                        "label": o_lbl,
                        "price": q_o.get("price"),
                        "chg_pct": q_o.get("chg"),
                        "status": "OK",
                    }
                )
    if not overseas_chips and not os.environ.get("PYTEST_CURRENT_TEST") and us_session.get("session") in {"NIGHT_SESSION", "OVERNIGHT", "PRE_MARKET", "DAILY_PAUSE"}:
        try:
            overseas_chips = fetch_overseas_chip_snapshot(force=force)
        except Exception:
            overseas_chips = []

    items: list[dict[str, Any]] = []
    # Surface 24h ES/NQ futures first when US is outside regular session (23H night / overnight / pre / post / pause)
    if us_session.get("is_extended") or us_session.get("is_daily_pause"):
        for f_it in us_futures:
            if f_it.get("status") == "OK":
                items.append(f_it)

    vix_val = None
    vix3m_val = None
    for s in ["SPY", "QQQ", "SMH", "RSP", "^VIX", "^TNX", "GC=F"]:
        df = frames.get(s)
        if df is not None and len(df) >= 2:
            c = float(df["close"].iloc[-1])
            prev = float(df["close"].iloc[-2])
            chg = ((c / prev) - 1.0) * 100.0 if prev > 0 else 0.0
            if s == "^VIX":
                vix_val = c
            items.append(
                {
                    "symbol": s,
                    "label": labels[s],
                    "price": round(c, 2),
                    "chg_pct": round(chg, 2),
                    "status": "OK",
                }
            )
        else:
            items.append({"symbol": s, "label": labels[s], "price": None, "chg_pct": None, "status": "DATA_PENDING"})

    if not (us_session.get("is_extended") or us_session.get("is_daily_pause")):
        for f_it in us_futures:
            if f_it.get("status") == "OK":
                items.append(f_it)

    if "^VIX3M" in frames and not frames["^VIX3M"].empty:
        vix3m_val = float(frames["^VIX3M"]["close"].iloc[-1])
    vix_ratio = round(vix_val / vix3m_val, 3) if (vix_val and vix3m_val and vix3m_val > 0) else None

    spy_df = _get_cached_series("SPY", force=force)
    b_bbi, b_ma50, b_src, hyg_ok = _read_latest_market_context("US")
    macro_info = {
        "vix": vix_val,
        "vix_vix3m": vix_ratio,
        "hyg_ief_above_ma50": hyg_ok,
    }
    regime_us = assess_market_regime("US", spy_df, b_bbi, b_ma50, macro_info=macro_info)
    regime_us["breadth_source"] = b_src

    payload = sanitize_json(
        {
            "updated_at": datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M UTC+8"),
            "us_session": us_session,
            "us_futures": us_futures,
            "overseas_chips": overseas_chips,
            "trading_desk_brief": td_brief if td_brief.get("available") else None,
            "items": items,
            "breakout_leaders": breakout_leaders,
            "session_rotation": us_rotation,
            "vix_term_ratio": vix_ratio,
            "us_regime": regime_us,
        }
    )
    with _CACHE_LOCK:
        _MACRO_CACHE["strip"] = (now, payload)
    return payload


def _classify_news_tag(title: str, summary: str = "") -> str:
    t = (title or "").strip()
    s = (summary or "").strip()
    for label, pattern in _COMPILED_NEWS_TAG_RULES:
        if pattern.search(t):
            return label
    if s:
        for label, pattern in _COMPILED_NEWS_TAG_RULES:
            if pattern.search(s):
                return label
    return "市场快讯"


def _strip_html_text(raw: str) -> str:
    if not raw:
        return ""
    txt = html.unescape(str(raw))
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = _EM_PREFIX_RE.sub("", txt).strip()
    txt = re.sub(r"^[，,；;、。:\s]+", "", txt).strip()
    return txt


def _trim_zh_text(text: str, max_len: int = 115) -> str:
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    for sep in ("。", "；", "！", "？"):
        pos = cut.rfind(sep)
        if pos >= max_len // 2:
            return cut[: pos + 1]
    return cut[: max_len - 1].rstrip("，,、；;：: ") + "…"


def _is_predominantly_chinese(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    cjk = len(_CJK_RE.findall(s))
    asc = len(_ASCII_ALPHA_RE.findall(s))
    if cjk >= 2 and asc == 0:
        return True
    if cjk < 4:
        return False
    if _LONG_EN_RUN_RE.search(s):
        return False
    return True


def _parse_ts_epoch(raw_ts: Any, assume_cn_tz: bool = False) -> float:
    if raw_ts is None:
        return 0.0
    if isinstance(raw_ts, (int, float)):
        v = float(raw_ts)
        return v if math.isfinite(v) and v > 0 else 0.0
    s = str(raw_ts).strip()
    if not s:
        return 0.0
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ_CN if assume_cn_tz else timezone.utc)
        return dt.timestamp()
    except Exception:
        pass
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s[: len(fmt)], fmt).replace(tzinfo=TZ_CN if assume_cn_tz else timezone.utc)
            return dt.timestamp()
        except Exception:
            continue
    return 0.0


def _format_ts_cn(raw_ts: Any, assume_cn_tz: bool = False) -> str:
    ep = _parse_ts_epoch(raw_ts, assume_cn_tz=assume_cn_tz)
    if ep > 0:
        try:
            return datetime.fromtimestamp(ep, tz=TZ_CN).strftime("%m-%d %H:%M")
        except Exception:
            pass
    s = str(raw_ts or "").strip()
    return s[:16] if s else ""


def _load_news_zh_cache() -> None:
    global _NEWS_ZH_CACHE_LOADED
    with _CACHE_LOCK:
        if _NEWS_ZH_CACHE_LOADED:
            return
        _NEWS_ZH_CACHE_LOADED = True
        if not DISK_NEWS_ZH_CACHE_PATH.exists():
            return
        try:
            raw = json.loads(DISK_NEWS_ZH_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict) and v.get("title_zh") and v.get("summary_zh"):
                        _NEWS_ZH_CACHE[str(k)] = {
                            "title_zh": str(v["title_zh"]),
                            "summary_zh": str(v["summary_zh"]),
                            "mode": str(v.get("mode") or "zh_cached"),
                        }
        except Exception:
            pass


def _save_news_zh_cache() -> None:
    try:
        with _CACHE_LOCK:
            if len(_NEWS_ZH_CACHE) > 1200:
                for old_k in list(_NEWS_ZH_CACHE.keys())[:-1200]:
                    _NEWS_ZH_CACHE.pop(old_k, None)
            snapshot = dict(_NEWS_ZH_CACHE)
        import tempfile

        DISK_NEWS_ZH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{DISK_NEWS_ZH_CACHE_PATH.name}.", suffix=".tmp", dir=str(DISK_NEWS_ZH_CACHE_PATH.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                tmpf.write(content)
                tmpf.flush()
                os.fsync(tmpf.fileno())
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, DISK_NEWS_ZH_CACHE_PATH)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception:
        pass


def _news_cache_key(title: str, summary: str) -> str:
    raw = f"v2|{title.strip()}||{summary.strip()[:360]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    s = (raw_text or "").strip()
    if not s:
        return []
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for key in ("items", "data", "results", "translations"):
                val = obj.get(key)
                if isinstance(val, list):
                    return [x for x in val if isinstance(x, dict)]
    except Exception:
        pass
    m = re.search(r"\[.*\]", s, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            pass
    return []


def _deepseek_api_url() -> str:
    base = os.environ.get("DEEPSEEK_BASE_URL", "").strip().rstrip("/")
    if not base:
        return DEEPSEEK_API_URL
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def get_llm_status() -> dict[str, Any]:
    """Return active LLM configuration metadata (never exposes keys)."""
    provider = os.environ.get("SCOUT_LLM_PROVIDER", "auto").strip().lower() or "auto"
    has_ds = bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())
    has_gm = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    reason_model = (
        os.environ.get("DEEPSEEK_REASON_MODEL", "").strip()
        or os.environ.get("DEEPSEEK_MODEL", "").strip()
        or DEFAULT_DEEPSEEK_REASON_MODEL
    )
    news_model = os.environ.get("DEEPSEEK_NEWS_MODEL", "").strip() or DEFAULT_DEEPSEEK_FLASH_MODEL
    if has_gm and provider in {"gemini_first", "gemini"}:
        active_provider = "gemini"
        active_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_REASON_MODEL
    elif has_ds and provider in {"auto", "deepseek", "gemini_first"}:
        active_provider = "deepseek"
        active_model = reason_model
    elif has_gm and provider == "auto":
        active_provider = "gemini"
        active_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_REASON_MODEL
    else:
        active_provider = "none"
        active_model = ""
    return {
        "provider_setting": provider,
        "active_provider": active_provider,
        "active_model": active_model,
        "news_model": (
            (os.environ.get("GEMINI_NEWS_MODEL", "").strip() or DEFAULT_GEMINI_REASON_MODEL)
            if active_provider == "gemini"
            else (news_model if active_provider == "deepseek" else "")
        ),
        "deepseek_configured": has_ds,
        "gemini_configured": has_gm,
    }


def _deepseek_translate_news_batch(
    pending: list[dict[str, Any]],
    sym: str,
    name: str,
) -> dict[int, tuple[str, str]]:
    """Translate & summarize a batch of non-Chinese news items via DeepSeek REST API."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key or not pending:
        return {}

    payload_rows = [
        {
            "id": row["idx"],
            "title": row["raw_title"],
            "summary": row["raw_summary"][:360],
        }
        for row in pending
    ]
    prompt = (
        f"你是资深美股/A股财经编译编辑，当前标的为 {sym}（{name}）。\n"
        "请把下方 JSON 数组中的每条外文快讯严格翻译并提炼为简体中文，只返回严格 JSON 对象 "
        '{"items": [{"id": 0, "title_zh": "...", "summary_zh": "..."}]}，数量与 id 必须与输入一一对应：\n'
        "1. title_zh：自然、专业、简洁的简体中文财经快讯标题（12-48字），可保留股票代码、常见英文公司/人名及金融专词（如 CrowdStrike、Nvidia、ARR、EPS、Form 4、ETF）。\n"
        "2. summary_zh：忠实于原 summary 的 1-2 句简体中文简述（30-95字），点明核心事件、数据或市场影响；若原 summary 为空或与标题明显无关（如栏目广告导语），则严格仅依据原 title 客观简述。\n"
        "3. 严禁编造原文未提供的任何价格、涨幅、日期、机构观点或事实。\n\n"
        f"输入数据：\n{json.dumps(payload_rows, ensure_ascii=False)}"
    )

    model = os.environ.get("DEEPSEEK_NEWS_MODEL", "").strip() or DEFAULT_DEEPSEEK_FLASH_MODEL
    req_body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是精准的美股/A股财经翻译编辑，严格只输出合法 JSON 对象。"},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
        "max_tokens": 4096,
        "stream": False,
    }
    if "flash" in model.lower():
        req_body["thinking"] = {"type": "disabled"}
    try:
        resp = requests.post(
            _deepseek_api_url(),
            headers={"Authorization": f"Bearer {api_key}"},
            json=req_body,
            timeout=25.0,
        )
        if resp.status_code != 200:
            return {}
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return {}
        raw_text = str((choices[0].get("message") or {}).get("content") or "").strip()
        rows = _extract_json_array(raw_text)
        if not rows:
            return {}
        out: dict[int, tuple[str, str]] = {}
        for r in rows:
            try:
                rid = int(r.get("id"))
            except (TypeError, ValueError):
                continue
            t_zh = _strip_html_text(str(r.get("title_zh") or ""))
            s_zh = _strip_html_text(str(r.get("summary_zh") or ""))
            if t_zh and _is_predominantly_chinese(t_zh):
                if not s_zh or not _is_predominantly_chinese(s_zh):
                    s_zh = f"快讯要点：{t_zh}"
                out[rid] = (_trim_zh_text(t_zh, 88), _trim_zh_text(s_zh, 115))
        return out
    except Exception:
        return {}


def _gemini_translate_news_batch(
    pending: list[dict[str, Any]],
    sym: str,
    name: str,
) -> dict[int, tuple[str, str]]:
    """Translate & summarize a batch of non-Chinese news items in a single fast Gemini REST call."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not pending:
        return {}

    payload_rows = [
        {
            "id": row["idx"],
            "title": row["raw_title"],
            "summary": row["raw_summary"][:360],
        }
        for row in pending
    ]
    prompt = (
        f"你是资深美股/A股财经编译编辑，当前标的为 {sym}（{name}）。\n"
        "请把下方 JSON 数组中的每条外文快讯严格翻译并提炼为简体中文，返回严格 JSON 数组，"
        "每项包含 id、title_zh、summary_zh 三个字段，数量与 id 必须与输入一一对应：\n"
        "1. title_zh：自然、专业、简洁的简体中文财经快讯标题（12-48字），可保留股票代码、常见英文公司/人名及金融专词（如 CrowdStrike、Nvidia、ARR、EPS、Form 4、ETF）。\n"
        "2. summary_zh：忠实于原 summary 的 1-2 句简体中文简述（30-95字），点明核心事件、数据或市场影响；若原 summary 为空或与标题明显无关（如栏目广告导语），则严格仅依据原 title 客观简述。\n"
        "3. 严禁编造原文未提供的任何价格、涨幅、日期、机构观点或事实。\n\n"
        f"输入数据：\n{json.dumps(payload_rows, ensure_ascii=False)}"
    )

    env_model = os.environ.get("GEMINI_NEWS_MODEL", "").strip() or os.environ.get("GEMINI_MODEL", "").strip()
    candidate_models: list[str] = []
    for m in (env_model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"):
        if m and m not in candidate_models:
            candidate_models.append(m)

    for model in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        gen_cfg: dict[str, Any] = {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        }
        if model.startswith("gemini-3") and "lite" not in model:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
        try:
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                timeout=12.0,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            raw_text = "\n".join(
                p.get("text", "").strip()
                for p in parts
                if isinstance(p, dict) and not p.get("thought") and p.get("text", "").strip()
            ).strip()
            rows = _extract_json_array(raw_text)
            if not rows:
                continue
            out: dict[int, tuple[str, str]] = {}
            for r in rows:
                try:
                    rid = int(r.get("id"))
                except (TypeError, ValueError):
                    continue
                t_zh = _strip_html_text(str(r.get("title_zh") or ""))
                s_zh = _strip_html_text(str(r.get("summary_zh") or ""))
                if t_zh and _is_predominantly_chinese(t_zh):
                    if not s_zh or not _is_predominantly_chinese(s_zh):
                        s_zh = f"快讯要点：{t_zh}"
                    out[rid] = (_trim_zh_text(t_zh, 88), _trim_zh_text(s_zh, 115))
            if out:
                return out
        except Exception:
            continue
    return {}


def _gtx_translate_zh(text: str, timeout: float = 6.0) -> str:
    """Zero-key fallback translator via Google Translate public endpoint."""
    src = (text or "").strip()
    if not src:
        return ""
    if _is_predominantly_chinese(src):
        return src
    for attempt in range(2):
        try:
            resp = requests.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": "auto", "tl": "zh-CN", "dt": "t", "q": src[:450]},
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0 StockScoutDesk/1.0"},
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and data and isinstance(data[0], list):
                    joined = "".join(str(seg[0]) for seg in data[0] if isinstance(seg, list) and seg and seg[0])
                    cleaned = _strip_html_text(joined)
                    if cleaned:
                        return cleaned
        except Exception:
            pass
        if attempt == 0:
            time.sleep(0.35)
    return ""


def _localize_news_items_zh(
    items: list[dict[str, Any]],
    sym: str,
    name: str,
    *,
    allow_llm: bool | None = None,
    cache_only: bool = False,
) -> list[dict[str, Any]]:
    """Localize stock news titles/summaries to Chinese with persistent disk caching.

    Lazy Cost Discipline:
      - When `cache_only=True` (default during routine stock analysis & daily picks scans):
        NEVER calls LLM or external translators. Keeps native Chinese wires and serves any
        already-cached translations from `news_zh_cache.json` at 0 cost / 0ms; uncached
        foreign items remain in English with `lang_mode='raw_deferred'` and
        `needs_translation=True`.
      - When `cache_only=False` (triggered on-demand when the user clicks the '快讯与财报' tab
        with `allow_llm=True`): translates all uncached items in ONE batched DeepSeek-Flash
        call (Gemini / Google GTX fallback) and persists results to `news_zh_cache.json`.
    """
    if not items:
        return []
    _load_news_zh_cache()

    use_llm_news = (
        bool(allow_llm)
        if allow_llm is not None
        else os.environ.get("SCOUT_NEWS_USE_LLM", "0").strip().lower() in {"1", "true", "yes", "on"}
    )

    pending: list[dict[str, Any]] = []
    cache_dirty = False

    for idx, it in enumerate(items):
        raw_title = _strip_html_text(str(it.get("original_title") or it.get("title") or ""))
        raw_summary = _strip_html_text(str(it.get("original_summary") or it.get("summary") or ""))
        pub = str(it.get("publisher") or "快讯")

        title_zh_ok = _is_predominantly_chinese(raw_title)
        summary_zh_ok = (
            _is_predominantly_chinese(raw_summary)
            and len(raw_summary) >= 12
            and raw_summary != raw_title
        )

        if title_zh_ok and summary_zh_ok:
            it["title"] = _trim_zh_text(raw_title, 88)
            it["summary"] = _trim_zh_text(raw_summary, 118)
            it["original_title"] = ""
            it["original_summary"] = ""
            it["translated"] = False
            it["needs_translation"] = False
            it["lang_mode"] = "zh_native"
            continue

        if title_zh_ok and (
            not raw_summary
            or raw_summary == raw_title
            or (_is_predominantly_chinese(raw_summary) and len(raw_summary) < 12)
        ):
            it["title"] = _trim_zh_text(raw_title, 88)
            it["summary"] = _trim_zh_text(f"快讯要点：{raw_title}（来源：{pub}，点击标题查看原文）。", 118)
            it["original_title"] = ""
            it["original_summary"] = ""
            it["translated"] = False
            it["needs_translation"] = False
            it["lang_mode"] = "zh_native"
            continue

        ck = _news_cache_key(raw_title, raw_summary)
        with _CACHE_LOCK:
            cached = _NEWS_ZH_CACHE.get(ck)
        if cached and _is_predominantly_chinese(cached.get("title_zh", "")) and cached.get("summary_zh"):
            it["title"] = _trim_zh_text(cached["title_zh"], 88)
            it["summary"] = _trim_zh_text(cached["summary_zh"], 118)
            it["original_title"] = "" if title_zh_ok else raw_title
            it["original_summary"] = "" if summary_zh_ok else raw_summary[:360]
            it["translated"] = not title_zh_ok or not summary_zh_ok
            it["needs_translation"] = False
            it["lang_mode"] = cached.get("mode") or "zh_cached"
            continue

        if cache_only:
            it["title"] = _trim_zh_text(raw_title, 128)
            it["summary"] = _trim_zh_text(raw_summary, 220) if raw_summary and raw_summary != raw_title else ""
            it["original_title"] = "" if title_zh_ok else raw_title
            it["original_summary"] = "" if summary_zh_ok else raw_summary[:360]
            it["translated"] = False
            it["needs_translation"] = True
            it["lang_mode"] = "raw_deferred"
            continue

        pending.append(
            {
                "idx": idx,
                "cache_key": ck,
                "raw_title": raw_title,
                "raw_summary": raw_summary,
                "title_zh_ok": title_zh_ok,
                "summary_zh_ok": summary_zh_ok,
                "publisher": pub,
            }
        )

    if pending:
        provider = os.environ.get("SCOUT_LLM_PROVIDER", "auto").strip().lower() or "auto"
        still_pending: list[dict[str, Any]] = list(pending)

        # Tier 1 (On-demand click with allow_llm=True, or opt-in SCOUT_NEWS_USE_LLM=1):
        # Single batched Gemini Flash-Lite / DeepSeek-Flash (thinking disabled) translation call.
        def _apply_news_batch(provider_tag: str, mapping: dict[int, tuple[str, str]], rows_in: list[dict[str, Any]]) -> list[dict[str, Any]]:
            nonlocal cache_dirty
            rem: list[dict[str, Any]] = []
            for row in rows_in:
                idx = row["idx"]
                if idx in mapping:
                    t_zh, s_zh = mapping[idx]
                    it = items[idx]
                    it["title"] = t_zh
                    it["summary"] = s_zh
                    it["original_title"] = "" if row["title_zh_ok"] else row["raw_title"]
                    it["original_summary"] = "" if row["summary_zh_ok"] else row["raw_summary"][:360]
                    it["translated"] = True
                    it["needs_translation"] = False
                    it["lang_mode"] = provider_tag
                    with _CACHE_LOCK:
                        _NEWS_ZH_CACHE[row["cache_key"]] = {
                            "title_zh": t_zh,
                            "summary_zh": s_zh,
                            "mode": provider_tag,
                        }
                    cache_dirty = True
                else:
                    rem.append(row)
            return rem

        if use_llm_news and still_pending:
            order = ("gemini", "deepseek") if provider == "gemini_first" else ("deepseek", "gemini")
            for p_name in order:
                if not still_pending:
                    break
                if p_name == "deepseek" and provider in {"auto", "deepseek", "gemini_first"} and os.environ.get("DEEPSEEK_API_KEY", "").strip():
                    ds_map = _deepseek_translate_news_batch(still_pending, sym=sym, name=name)
                    still_pending = _apply_news_batch("zh_deepseek", ds_map, still_pending)
                elif p_name == "gemini" and provider in {"auto", "gemini", "gemini_first"} and os.environ.get("GEMINI_API_KEY", "").strip():
                    gem_map = _gemini_translate_news_batch(still_pending, sym=sym, name=name)
                    still_pending = _apply_news_batch("zh_gemini", gem_map, still_pending)

        # Fallback zero-cost translator (Google Translate GTX) with persistent disk cache
        if still_pending:
            def _translate_one_gtx(row: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
                t_zh = row["raw_title"] if row["title_zh_ok"] else _gtx_translate_zh(row["raw_title"])
                s_zh = ""
                if row["raw_summary"]:
                    s_zh = (
                        row["raw_summary"]
                        if _is_predominantly_chinese(row["raw_summary"])
                        else _gtx_translate_zh(row["raw_summary"][:360])
                    )
                return row, t_zh, s_zh

            with ThreadPoolExecutor(max_workers=min(5, len(still_pending)), thread_name_prefix="news_gtx") as pool:
                for row, t_zh, s_zh in pool.map(_translate_one_gtx, still_pending):
                    idx = row["idx"]
                    it = items[idx]
                    final_t = _trim_zh_text(t_zh, 88) if t_zh else _trim_zh_text(row["raw_title"], 128)
                    if s_zh and _is_predominantly_chinese(s_zh) and s_zh != final_t:
                        final_s = _trim_zh_text(s_zh, 118)
                    elif _is_predominantly_chinese(final_t):
                        final_s = _trim_zh_text(f"快讯要点：{final_t}（来源：{row['publisher']}）。", 118)
                    else:
                        final_s = _trim_zh_text(row["raw_summary"] or row["raw_title"], 220)

                    zh_ok = _is_predominantly_chinese(final_t)
                    it["title"] = final_t
                    it["summary"] = final_s
                    it["original_title"] = "" if row["title_zh_ok"] else row["raw_title"]
                    it["original_summary"] = "" if row["summary_zh_ok"] else row["raw_summary"][:360]
                    it["translated"] = bool(zh_ok and not row["title_zh_ok"])
                    it["needs_translation"] = not zh_ok
                    it["lang_mode"] = "zh_gtx" if zh_ok else "raw_fallback"
                    if zh_ok:
                        with _CACHE_LOCK:
                            _NEWS_ZH_CACHE[row["cache_key"]] = {
                                "title_zh": final_t,
                                "summary_zh": final_s,
                                "mode": "zh_gtx",
                            }
                        cache_dirty = True

    if cache_dirty:
        _save_news_zh_cache()

    # Final pass: guarantee clean summary, accurate word-boundary tag, and Now-First recency metadata
    now_utc = datetime.now(timezone.utc)
    for it in items:
        if not it.get("summary") and it.get("lang_mode") != "raw_deferred":
            it["summary"] = _trim_zh_text(
                f"快讯要点：{it.get('title', '')}（来源：{it.get('publisher') or '快讯'}）。",
                118,
            )
        it.setdefault("needs_translation", it.get("lang_mode") in {"raw_deferred", "raw_fallback"})
        it.setdefault("original_summary", "")
        combined_title = f"{it.get('title', '')} {it.get('original_title', '')}".strip()
        it["tag"] = _classify_news_tag(combined_title, str(it.get("summary") or ""))
        raw_ts_ep = it.pop("_ts", None)
        if raw_ts_ep and float(raw_ts_ep) > 1_000_000_000:
            it["published_ts"] = round(float(raw_ts_ep), 1)
            rec_tag, age_min, is_brk = format_news_recency_tag(float(raw_ts_ep), now_utc=now_utc)
            it["recency_tag"] = rec_tag
            it["age_min"] = age_min
            it["is_breaking"] = is_brk
        else:
            it.setdefault("published_ts", None)
            it.setdefault("recency_tag", "")
            it.setdefault("age_min", None)
            it.setdefault("is_breaking", False)
    return items


def _is_relevant_us_em_news(sym: str, name: str, title: str, summary: str) -> bool:
    """Filter Eastmoney US-stock Chinese articles to avoid short-ticker false collisions (e.g. BE vs BESI)."""
    if not title or _EM_NOISE_RE.search(title):
        return False
    combined = f"{title} {summary}"
    sym_up = sym.upper()

    name_tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z]{3,}", name or "")
        if tok.lower() not in _GENERIC_NAME_STOPWORDS
    ]
    cjk_name_tokens = [tok for tok in re.findall(r"[\u4e00-\u9fff]{2,}", name or "") if tok not in {"美股", "科技", "集团", "股份"}]
    low = combined.lower()

    if sym_up == "BE" and ("be半导体" in low or "besi" in low):
        if not any(tok in low for tok in ("bloom", "be.us", "（be）", "(be)")):
            return False

    if len(sym_up) <= 2:
        explicit_sym = re.search(
            rf"(?:[\(（]\s*{re.escape(sym_up)}(?:\.[A-Z]+)?\s*[\)）]|\b{re.escape(sym_up)}\.(?:US|N|O)\b|\b{re.escape(sym_up)}[涨跌收报])",
            combined,
            re.IGNORECASE,
        )
        name_hit = any(re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", low) for tok in name_tokens) or any(
            tok in combined for tok in cjk_name_tokens
        )
        return bool(explicit_sym or name_hit)

    sym_hit = bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(sym_up)}(?![A-Za-z0-9])", combined, re.IGNORECASE))
    name_hit = any(re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", low) for tok in name_tokens) or any(
        tok in combined for tok in cjk_name_tokens
    )
    return sym_hit or name_hit


def _fetch_eastmoney_news(market: str, sym: str, name: str, limit: int = 10) -> list[dict[str, Any]]:
    code = sym.split(".")[0] if market == "CN" else sym
    items: list[dict[str, Any]] = []
    now_ep = time.time()
    max_age_sec = 30 * 86400 if market == "US" else 90 * 86400
    try:
        import akshare as ak

        df_n = ak.stock_news_em(symbol=code)
        if df_n is None or df_n.empty:
            return []
        for _, row in df_n.head(max(limit * 2, 12)).iterrows():
            title = _strip_html_text(str(row.get("新闻标题") or ""))
            if not title:
                continue
            summary = _strip_html_text(str(row.get("新闻内容") or ""))
            if market == "US" and not _is_relevant_us_em_news(sym, name, title, summary):
                continue
            raw_pub = str(row.get("发布时间") or "").strip()
            ep = _parse_ts_epoch(raw_pub, assume_cn_tz=True)
            if ep > 0 and (now_ep - ep) > max_age_sec:
                continue
            items.append(
                {
                    "title": title,
                    "publisher": str(row.get("文章来源") or "东方财富").strip() or "东方财富",
                    "published_at": _format_ts_cn(raw_pub, assume_cn_tz=True),
                    "link": str(row.get("新闻链接") or "").strip(),
                    "tag": _classify_news_tag(title, summary),
                    "summary": summary[:260],
                    "_ts": ep,
                }
            )
            if len(items) >= limit:
                break
    except Exception:
        return []
    return items


def _fetch_google_news_rss(query: str, lang: str = "en") -> list[dict[str, Any]]:
    if lang == "zh":
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
    else:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
    items: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            url,
            timeout=3.0,
            headers={"User-Agent": "Mozilla/5.0 StockScoutDesk/1.0"},
        )
        if resp.status_code != 200 or not resp.text:
            return []
        root = ET.fromstring(resp.text)
        for el in root.findall(".//item")[:8]:
            raw_title = _strip_html_text(el.findtext("title") or "")
            link = (el.findtext("link") or "").strip()
            pub = (el.findtext("pubDate") or "").strip()
            src_el = el.find("source")
            publisher = (src_el.text or "Google News").strip() if src_el is not None else "Google News"
            title = raw_title
            if publisher and title.endswith(f" - {publisher}"):
                title = title[: -(len(publisher) + 3)].strip()
            raw_desc = _strip_html_text(el.findtext("description") or "")
            if raw_desc and publisher and raw_desc.endswith(publisher):
                raw_desc = raw_desc[: -len(publisher)].strip()
            # Discard description if it is just an identical copy of the title
            if raw_desc and re.sub(r"\W+", "", raw_desc.lower()) == re.sub(r"\W+", "", title.lower()):
                raw_desc = ""
            if title:
                items.append(
                    {
                        "title": title,
                        "publisher": publisher,
                        "published_at": _format_ts_cn(pub),
                        "link": link,
                        "tag": _classify_news_tag(title, raw_desc),
                        "summary": raw_desc[:260],
                        "_ts": _parse_ts_epoch(pub),
                    }
                )
    except Exception:
        return []
    return items


def _fetch_yf_us_news(sym: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    try:
        from backend.yf_info_guard import get_yf_info_guard_status

        if get_yf_info_guard_status().get("tripped"):
            return []
        import yfinance as yf

        raw_news = yf.Ticker(sym).news or []
        for it in raw_news[:10]:
            content = it.get("content") if isinstance(it, dict) and isinstance(it.get("content"), dict) else it
            if not isinstance(content, dict):
                continue
            title = _strip_html_text(str(content.get("title") or ""))
            if not title:
                continue
            provider = content.get("provider")
            publisher = (
                str(provider.get("displayName") or "")
                if isinstance(provider, dict)
                else str(content.get("publisher") or "Yahoo Finance")
            )
            canonical = content.get("canonicalUrl")
            click_url = content.get("clickThroughUrl")
            link = ""
            if isinstance(canonical, dict) and canonical.get("url"):
                link = str(canonical["url"])
            elif isinstance(click_url, dict) and click_url.get("url"):
                link = str(click_url["url"])
            else:
                link = str(content.get("link") or "")
            pub_ts = content.get("pubDate") or content.get("providerPublishTime")
            summary = _strip_html_text(str(content.get("summary") or content.get("description") or ""))
            items.append(
                {
                    "title": title,
                    "publisher": publisher or "Yahoo Finance",
                    "published_at": _format_ts_cn(pub_ts),
                    "link": link,
                    "tag": _classify_news_tag(title, summary),
                    "summary": summary[:380],
                    "_ts": _parse_ts_epoch(pub_ts),
                }
            )
    except Exception:
        return []
    return items


def fetch_stock_news(market: str, sym: str, name: str, *, cache_only: bool = True) -> dict[str, Any]:
    """Fetch real-time stock news across native Chinese & global sources.

    Defaults to `cache_only=True` so routine stock analysis and daily scans burn ZERO
    translation quota: native Chinese news and disk-cached translations return in Chinese
    immediately, while uncached foreign items stay in English until the user opens the
    '快讯与财报' tab and triggers `translate_stock_news`.
    """
    collected: list[dict[str, Any]] = []
    sources_used: list[str] = []

    if market == "US":
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="news_us") as pool:
            fut_yf = pool.submit(_fetch_yf_us_news, sym)
            fut_em = pool.submit(_fetch_eastmoney_news, "US", sym, name, 5)
            yf_items = fut_yf.result()
            em_items = fut_em.result()

        if yf_items:
            sources_used.append("Yahoo Finance")
            collected.extend(yf_items)
        if em_items:
            sources_used.append("东方财富快讯")
            # Keep fresher native Chinese wires when Yahoo already supplies abundant breaking news
            if len(yf_items) >= 6:
                now_ep = time.time()
                fresh_em = [x for x in em_items if x.get("_ts", 0) <= 0 or (now_ep - x["_ts"]) <= 14 * 86400]
                collected.extend(fresh_em[:4] if fresh_em else em_items[:2])
            else:
                collected.extend(em_items)

        if len(collected) < 5:
            rss_zh = _fetch_google_news_rss(f"{sym} {name} 美股".strip(), lang="zh")
            if rss_zh:
                sources_used.append("Google News 中文")
                collected.extend(rss_zh)
        if len(collected) < 5:
            rss_en = _fetch_google_news_rss(f"{sym} stock", lang="en")
            if rss_en:
                sources_used.append("Google News")
                collected.extend(rss_en)
    else:
        code = sym.split(".")[0]
        em_items = _fetch_eastmoney_news("CN", sym, name, 10)
        if em_items:
            sources_used.append("东方财富快讯")
            collected.extend(em_items)

        if len(collected) < 4:
            rss_items = _fetch_google_news_rss(f"{code} {name} 股票", lang="zh")
            if rss_items:
                sources_used.append("Google News 中文")
                collected.extend(rss_items)

    # Sort newest first and deduplicate by normalized title
    collected.sort(key=lambda x: (float(x.get("_ts") or 0.0), len(x.get("summary") or "")), reverse=True)
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in collected:
        key = re.sub(r"\W+", "", item["title"].lower())[:60]
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)

    localized = _localize_news_items_zh(deduped[:10], sym=sym, name=name, cache_only=cache_only)
    translated_cnt = sum(1 for x in localized if x.get("translated"))
    native_zh_cnt = sum(1 for x in localized if not x.get("translated") and _is_predominantly_chinese(x.get("title", "")))
    pending_cnt = sum(1 for x in localized if x.get("needs_translation"))

    return {
        "schema_version": NEWS_SCHEMA_VERSION,
        "status": "OK" if localized else "DATA_PENDING",
        "sources": sources_used,
        "translated_count": translated_cnt,
        "native_zh_count": native_zh_cnt,
        "pending_translate_count": pending_cnt,
        "items": localized,
    }


def translate_stock_news(
    raw_ticker: str,
    *,
    market: str = "",
    name: str = "",
    items: list[dict[str, Any]] | None = None,
    force_llm: bool = False,
) -> dict[str, Any]:
    """On-demand batched Chinese translation triggered when user opens the '快讯与财报' tab.

    Respects `SCOUT_NEWS_USE_LLM=0` (uses free Google GTX + persistent `news_zh_cache.json`
    with 0 LLM spend unless `force_llm=True` or `SCOUT_NEWS_USE_LLM` is unset/enabled).
    """
    mkt_in = (market or "").strip().upper()
    resolved_mkt, resolved_sym = normalize_ticker(raw_ticker)
    eff_mkt = mkt_in if mkt_in in {"US", "CN"} else resolved_mkt
    sym = resolved_sym
    known = _lookup_known_meta(eff_mkt, sym)
    eff_name = (name or "").strip() or str(known.get("name") or sym)
    cache_key = f"{eff_mkt}:{sym}"

    sources_used: list[str] = []
    src_items: list[dict[str, Any]] = []
    client_supplied_items = isinstance(items, list) and bool(items)
    if client_supplied_items:
        src_items = [dict(x) for x in items[:10] if isinstance(x, dict)]
        with _CACHE_LOCK:
            cached_news = _NEWS_CACHE.get(cache_key)
            if cached_news and isinstance(cached_news[1], dict):
                sources_used = list(cached_news[1].get("sources") or [])
    else:
        pack = _get_cached_news(eff_mkt, sym, eff_name, force=False)
        sources_used = list((pack or {}).get("sources") or [])
        src_items = [dict(x) for x in ((pack or {}).get("items") or [])[:10] if isinstance(x, dict)]

    if not src_items:
        return sanitize_json(
            {
                "ok": True,
                "symbol": sym,
                "market": eff_mkt,
                "sources": sources_used,
                "translated_count": 0,
                "native_zh_count": 0,
                "pending_translate_count": 0,
                "engine": "none",
                "items": [],
            }
        )

    # Restore original timestamps for recency pass if present
    for it in src_items:
        if it.get("published_ts") and "_ts" not in it:
            it["_ts"] = it["published_ts"]

    env_news_llm_raw = os.environ.get("SCOUT_NEWS_USE_LLM", "").strip().lower()
    eff_allow_llm = True if force_llm else (env_news_llm_raw not in {"0", "false", "no", "off"})
    localized = _localize_news_items_zh(
        src_items,
        sym=sym,
        name=eff_name,
        allow_llm=eff_allow_llm,
        cache_only=False,
    )
    translated_cnt = sum(1 for x in localized if x.get("translated"))
    native_zh_cnt = sum(1 for x in localized if not x.get("translated") and _is_predominantly_chinese(x.get("title", "")))
    pending_cnt = sum(1 for x in localized if x.get("needs_translation"))

    modes = {str(x.get("lang_mode") or "") for x in localized}
    if "zh_deepseek" in modes:
        engine_used = os.environ.get("DEEPSEEK_NEWS_MODEL", "").strip() or DEFAULT_DEEPSEEK_FLASH_MODEL
    elif "zh_gemini" in modes:
        engine_used = "gemini"
    elif "zh_gtx" in modes:
        engine_used = "gtx"
    elif "zh_cached" in modes:
        engine_used = "cache"
    elif pending_cnt == 0:
        engine_used = "native"
    else:
        engine_used = "fallback"

    updated_news = {
        "schema_version": NEWS_SCHEMA_VERSION,
        "status": "OK" if localized else "DATA_PENDING",
        "sources": sources_used,
        "translated_count": translated_cnt,
        "native_zh_count": native_zh_cnt,
        "pending_translate_count": pending_cnt,
        "items": localized,
    }

    # Sync in-memory caches ONLY for server-sourced news (never let arbitrary client `items` poison global caches)
    if not client_supplied_items:
        wl_payload_to_save: dict[str, Any] | None = None
        with _CACHE_LOCK:
            _NEWS_CACHE[cache_key] = (time.monotonic(), updated_news)
            stock_hit = _STOCK_CACHE.get(cache_key)
            if stock_hit and isinstance(stock_hit[1], dict):
                stock_copy = dict(stock_hit[1])
                stock_copy["news"] = updated_news
                _STOCK_CACHE[cache_key] = (stock_hit[0], stock_copy)
                if (stock_copy.get("diagnosis") or {}).get("is_watchlist"):
                    wl_payload_to_save = stock_copy
        if wl_payload_to_save is not None:
            _save_disk_watchlist_cache_entry(cache_key, wl_payload_to_save)

    return sanitize_json(
        {
            "ok": True,
            "symbol": sym,
            "market": eff_mkt,
            "engine": engine_used,
            **updated_news,
        }
    )


def fetch_market_profile_and_ownership(market: str, sym: str, asset_class: str) -> dict[str, Any]:
    """Fetch valuation, live fallback fundamentals, earnings calendar, analyst targets & insider trades."""
    base: dict[str, Any] = {
        "status": "DATA_PENDING",
        "sector": None,
        "industry": None,
        "market_cap": None,
        "trailing_pe": None,
        "forward_pe": None,
        "peg_ratio": None,
        "price_to_sales": None,
        "ev_to_ebitda": None,
        "week52_high": None,
        "week52_low": None,
        "held_institutions_pct": None,
        "held_insiders_pct": None,
        "short_pct_float": None,
        "short_ratio": None,
        "analyst_target_mean": None,
        "analyst_target_low": None,
        "analyst_target_high": None,
        "analyst_recommendation": None,
        "analyst_count": None,
        "next_earnings_date": None,
        "days_to_earnings": None,
        "live_fundamentals": {},
        "insider_trades": [],
    }
    if market != "US":
        return base

    today_et = datetime.now(TZ_ET).date()

    try:
        from backend.yf_info_guard import safe_yf_ticker_info

        info = safe_yf_ticker_info(sym) or {}
        if info:
            base["status"] = "OK"
            base["sector"] = info.get("sector")
            base["industry"] = info.get("industry")
            mcap = _safe_float(info.get("marketCap"), 0)
            base["market_cap"] = mcap
            base["trailing_pe"] = _safe_float(info.get("trailingPE"), 2)
            base["forward_pe"] = _safe_float(info.get("forwardPE"), 2)
            base["peg_ratio"] = _safe_float(info.get("pegRatio") or info.get("trailingPegRatio"), 2)
            base["price_to_sales"] = _safe_float(info.get("priceToSalesTrailing12Months"), 2)
            base["ev_to_ebitda"] = _safe_float(info.get("enterpriseToEbitda"), 2)
            base["week52_high"] = _safe_float(info.get("fiftyTwoWeekHigh"), 2)
            base["week52_low"] = _safe_float(info.get("fiftyTwoWeekLow"), 2)

            hi = _safe_float(info.get("heldPercentInstitutions"))
            base["held_institutions_pct"] = round(hi * 100.0, 1) if hi is not None else None
            hin = _safe_float(info.get("heldPercentInsiders"))
            base["held_insiders_pct"] = round(hin * 100.0, 1) if hin is not None else None
            spf = _safe_float(info.get("shortPercentOfFloat"))
            base["short_pct_float"] = round(spf * 100.0, 2) if spf is not None else None
            base["short_ratio"] = _safe_float(info.get("shortRatio"), 2)

            base["analyst_target_mean"] = _safe_float(info.get("targetMeanPrice"), 2)
            base["analyst_target_low"] = _safe_float(info.get("targetLowPrice"), 2)
            base["analyst_target_high"] = _safe_float(info.get("targetHighPrice"), 2)
            base["analyst_recommendation"] = info.get("recommendationKey")
            cnt = info.get("numberOfAnalystOpinions")
            base["analyst_count"] = int(cnt) if isinstance(cnt, (int, float)) and math.isfinite(cnt) else None

            # Extract upcoming earnings timestamp directly from info (zero extra HTTP call, evaluated in US ET)
            for ts_key in ("earningsTimestampStart", "earningsTimestamp", "earningsTimestampEnd"):
                raw_ts = info.get(ts_key)
                if isinstance(raw_ts, (int, float)) and raw_ts > 1_500_000_000:
                    try:
                        ed_date = datetime.fromtimestamp(float(raw_ts), tz=TZ_ET).date()
                        delta = (ed_date - today_et).days
                        if 0 <= delta <= 120:
                            base["next_earnings_date"] = ed_date.isoformat()
                            base["days_to_earnings"] = int(delta)
                            break
                    except Exception:
                        pass

            # Extract real-time fallback fundamentals (fixes DATA_PENDING for ad-hoc US equities like AEHR)
            if asset_class != "etf":
                fcf_raw = _safe_float(info.get("freeCashflow"), 0)
                ocf_raw = _safe_float(info.get("operatingCashflow"), 0)
                fcf_y = round(fcf_raw / mcap, 4) if (fcf_raw is not None and mcap and mcap > 0) else None
                live_f: dict[str, Any] = {
                    "roe": _safe_float(info.get("returnOnEquity"), 4),
                    "gross_margin": _safe_float(info.get("grossMargins"), 4),
                    "operating_margin": _safe_float(info.get("operatingMargins"), 4),
                    "profit_margin": _safe_float(info.get("profitMargins"), 4),
                    "rev_yoy": _safe_float(info.get("revenueGrowth"), 4),
                    "earnings_growth": _safe_float(info.get("earningsGrowth"), 4),
                    "free_cashflow": fcf_raw,
                    "operating_cashflow": ocf_raw,
                    "fcf_yield": fcf_y,
                    "total_cash": _safe_float(info.get("totalCash"), 0),
                    "total_debt": _safe_float(info.get("totalDebt"), 0),
                    "debt_to_equity": _safe_float(info.get("debtToEquity"), 2),
                }
                if any(live_f.get(k) is not None for k in ("roe", "gross_margin", "operating_margin", "rev_yoy", "fcf_yield")):
                    live_f["available"] = True
                    live_f["source"] = "LIVE_YF"
                base["live_fundamentals"] = live_f

        # Recent insider trades + fallback earnings surprise/calendar (equities only; guarded by yf_info_guard circuit breaker)
        if asset_class != "etf":
            from backend.yf_info_guard import get_yf_info_guard_status

            tk = None
            if not get_yf_info_guard_status().get("tripped"):
                try:
                    import yfinance as yf

                    tk = yf.Ticker(sym)
                except Exception:
                    tk = None
            if tk is not None:
                try:
                    itx = tk.insider_transactions
                    if itx is not None and not itx.empty:
                        tx_rows: list[dict[str, Any]] = []
                        for _, r in itx.head(6).iterrows():
                            dt_raw = r.get("Start Date")
                            dt_s = str(dt_raw)[:10] if dt_raw is not None else ""
                            tx_rows.append(
                                {
                                    "date": dt_s,
                                    "insider": str(r.get("Insider") or "")[:28],
                                    "position": str(r.get("Position") or "")[:24],
                                    "text": str(r.get("Text") or r.get("Transaction") or "")[:44],
                                    "shares": _safe_float(r.get("Shares"), 0),
                                    "value": _safe_float(r.get("Value"), 0),
                                }
                            )
                        base["insider_trades"] = tx_rows
                except Exception:
                    pass

                # Lightweight earnings_dates lookup for recent EPS surprise & upcoming earnings date
                try:
                    edf = tk.get_earnings_dates(limit=6)
                    if edf is not None and not edf.empty:
                        past_surps: list[tuple[str, float]] = []
                        future_dates: list[tuple[int, str]] = []
                        for dt_idx, erow in edf.iterrows():
                            try:
                                d_obj = pd.Timestamp(dt_idx).date()
                            except Exception:
                                continue
                            delta = (d_obj - today_et).days
                            sp_val = _safe_float(erow.get("Surprise(%)"), 2)
                            if delta >= 0 and delta <= 120:
                                future_dates.append((delta, d_obj.isoformat()))
                            elif delta < 0 and sp_val is not None:
                                past_surps.append((d_obj.isoformat(), sp_val))
                        if future_dates and base.get("next_earnings_date") is None:
                            future_dates.sort(key=lambda x: x[0])
                            base["days_to_earnings"] = int(future_dates[0][0])
                            base["next_earnings_date"] = future_dates[0][1]
                        if past_surps:
                            past_surps.sort(key=lambda x: x[0])
                            lf = dict(base.get("live_fundamentals") or {})
                            lf["last_earnings_date"] = past_surps[-1][0]
                            lf["last_surprise_pct"] = past_surps[-1][1]
                            if len(past_surps) >= 2 and past_surps[-1][1] > 0 and past_surps[-2][1] > 0:
                                lf["consec_eps_beat"] = True
                            lf["available"] = True
                            lf.setdefault("source", "LIVE_YF")
                            base["live_fundamentals"] = lf
                except Exception:
                    pass
    except Exception:
        pass

    return base


def _compute_chart_payload(df_1d: pd.DataFrame, bench_df: pd.DataFrame | None, lookback: int = 90) -> dict[str, Any]:
    """Compute last `lookback` daily bars + indicators + 36-bin OHLCV volume profile for interactive canvas."""
    bench_series = None
    if bench_df is not None and not bench_df.empty and "date_str" in df_1d.columns and "date_str" in bench_df.columns:
        bmap = bench_df.set_index("date_str")["close"]
        bench_series = df_1d["date_str"].map(bmap)

    feat = build_symbol_feature_frame(df_1d, bench_close=bench_series)
    feat["date_str"] = df_1d["date_str"].values
    feat["vol_ma20"] = feat["volume"].rolling(20, min_periods=10).mean()

    sub = feat.tail(min(lookback, len(feat)))
    bars: list[dict[str, Any]] = []
    for _, r in sub.iterrows():
        bars.append(
            {
                "d": str(r["date_str"]),
                "o": _safe_float(r["open"], 4),
                "h": _safe_float(r["high"], 4),
                "l": _safe_float(r["low"], 4),
                "c": _safe_float(r["close"], 4),
                "v": _safe_float(r["volume"], 0),
                "vma": _safe_float(r["vol_ma20"], 0),
                "vr20": _safe_float(r["vol_ratio20"], 2),
                "bbi": _safe_float(r["bbi"], 4),
                "ema20": _safe_float(r["ema20"], 4),
                "ema50": _safe_float(r["ema50"], 4),
                "dif": _safe_float(r["macd_dif"], 4),
                "dea": _safe_float(r["macd_dea"], 4),
                "hist": _safe_float(r["macd_hist"], 4),
                "cmf": _safe_float(r["cmf20"], 4),
            }
        )

    # 36-bin OHLCV volume profile matching advisor.advanced_signals.compute_volume_profile
    vp_bins: list[dict[str, Any]] = []
    lo = float(sub["low"].min())
    hi = float(sub["high"].max())
    bins = 32
    if math.isfinite(lo) and math.isfinite(hi) and hi > lo:
        edges = np.linspace(lo, hi, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        hist = np.zeros(bins, dtype=float)
        for b_lo, b_hi, b_vol in zip(
            sub["low"].to_numpy(dtype=float),
            sub["high"].to_numpy(dtype=float),
            sub["volume"].to_numpy(dtype=float),
        ):
            if not math.isfinite(b_vol) or b_vol <= 0:
                continue
            mask = (edges[1:] >= b_lo) & (edges[:-1] <= b_hi)
            cnt = int(mask.sum())
            if cnt > 0:
                hist[mask] += b_vol / cnt
        max_h = float(hist.max()) if hist.max() > 0 else 1.0
        for p, hv in zip(centers, hist):
            vp_bins.append({"price": round(float(p), 4), "ratio": round(float(hv / max_h), 4)})

    # Extra capital flow summaries
    last_row = feat.iloc[-1]
    cmf_now = _safe_float(last_row.get("cmf20"), 3)
    cmf_prev5 = _safe_float(feat["cmf20"].iloc[-6], 3) if len(feat) >= 6 else None
    amt_ma20 = _safe_float(last_row.get("amount_ma20"), 0)
    dist_days_10 = int(_safe_float(last_row.get("dist_days_10"), 0) or 0)
    pos60 = _safe_float(last_row.get("pos60"), 3)
    ret_60d_pct = _safe_float(last_row.get("ret_60d") * 100.0 if pd.notna(last_row.get("ret_60d")) else None, 2)

    return {
        "bars": bars,
        "vp_bins": vp_bins,
        "extra_metrics": {
            "cmf_delta5": round(cmf_now - cmf_prev5, 3) if (cmf_now is not None and cmf_prev5 is not None) else None,
            "amount_ma20": amt_ma20,
            "dist_days_10": dist_days_10,
            "pos60_pct": round(pos60 * 100.0, 1) if pos60 is not None else None,
            "ret_60d_pct": ret_60d_pct,
        },
    }


def _load_runtime_equity(market: str) -> float:
    """Read configured paper account equity from schedule_config.json (pytest uses deterministic defaults)."""
    default_eq = 500_000.0 if market == "US" else 1_000_000.0
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return default_eq
    cfg_path = APP_ROOT / "data" / "schedule_config.json"
    if cfg_path.is_file():
        try:
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                key = "us_equity" if market == "US" else "cn_equity"
                val = saved.get(key)
                if val is not None:
                    return max(1000.0, float(val))
        except Exception:
            pass
    return default_eq


def _compute_sizing_reference(
    market: str,
    price: float,
    stop_loss: float,
    atr_ratio: float | None = None,
    regime_mult: float = 1.0,
    leveraged: bool = False,
    *,
    position_pct: float | None = None,
    position_label: str = "",
    position_tone: str = "slate",
    equity: float | None = None,
    symbol: str = "",
    asset_class: str = "equity",
    entry_price: float | None = None,
    entry_basis: str = "reference_price",
    plan_violations: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministic paper risk sizing reference ($500,000 US / ¥1,000,000 CN, 0.5% default risk).

    Applies volatility scaling (atr_ratio > 1.5), market regime multiplier, leveraged ETF cap,
    and real A-share exchange order-quantity rounding (STAR >=200 & +1 share; BSE >=100 & +1 share; Main/ChiNext/ETF 100-share multiples).
    """
    from backend.conviction_engine import _resolve_cn_order_lot_rules
    from backend.decision_plan import round_market_shares

    eff_equity = float(equity) if (equity is not None and float(equity) > 0) else (500_000.0 if market.upper() == "US" else 1_000_000.0)
    mkt = market.upper()
    cur = "$" if mkt == "US" else "¥"
    base_risk_pct = 0.005
    eff_risk_pct = base_risk_pct * max(0.2, min(1.0, float(regime_mult)))
    if atr_ratio and atr_ratio > 1.5:
        eff_risk_pct = eff_risk_pct / float(atr_ratio)
    risk_budget = eff_equity * eff_risk_pct
    max_notional_pct = 0.15 if leveraged else 0.35
    if position_pct is not None:
        max_notional_pct = 0.0 if position_pct <= 0 else min(max_notional_pct, float(position_pct) / 100.0)
    max_notional = eff_equity * max_notional_pct
    px = max(float(entry_price if (entry_price is not None and float(entry_price) > 0) else price), 0.01)
    stop_dist = max(px - float(stop_loss), 0.01)
    min_order_qty, qty_step, board_code = _resolve_cn_order_lot_rules(mkt, symbol=symbol, asset_class=asset_class)
    raw_shares = min(risk_budget / stop_dist, max_notional / px) if max_notional > 0 else 0.0
    shares = round_market_shares(mkt, symbol, raw_shares, asset_class=asset_class) if raw_shares > 0 else 0
    notional = shares * px
    actual_risk = shares * stop_dist
    acct_pct = round(notional / eff_equity * 100.0, 1) if eff_equity > 0 else 0.0
    camp_pct = round(float(position_pct), 1) if position_pct is not None else acct_pct
    adj_tags: list[str] = []
    if position_label:
        adj_tags.append(position_label)
    if regime_mult < 0.99:
        adj_tags.append(f"气候系数{regime_mult:.1f}x")
    if atr_ratio and atr_ratio > 1.5:
        adj_tags.append(f"波动降仓ATR比{atr_ratio:.2f}")
    if leveraged:
        adj_tags.append("杠杆ETF上限15%")
    adj_str = f"（{' / '.join(adj_tags)}）" if adj_tags else ""
    if board_code == "STAR":
        lot_desc = f"科创板最小申报({min_order_qty}股起、超{min_order_qty}股按1股递增)"
    elif board_code == "BSE":
        lot_desc = f"北交所最小申报({min_order_qty}股起、超{min_order_qty}股按1股递增)"
    else:
        lot_desc = f"手({min_order_qty}股)" if min_order_qty > 1 else "股"
    one_lot_risk = min_order_qty * stop_dist
    min_lot_risk_pct = round((one_lot_risk / eff_equity) * 100.0, 2) if eff_equity > 0 else 0.0
    if position_pct is not None and position_pct <= 0:
        note = f"交易台仓位纪律：{position_label or '0% 观察/规避'}，当前不分配实盘股票风险预算。"
    else:
        note = (
            f"按 {cur}{eff_equity:,.0f} 参考账户、单笔 {eff_risk_pct*100:.2f}% 风险预算（{cur}{risk_budget:.1f}）{adj_str}测算："
            + (
                f"上限约 {shares} 股（市值 {cur}{notional:,.0f}，账户实占 {acct_pct:.1f}%，触发止损约亏 {cur}{actual_risk:.1f}）。"
                if shares > 0
                else f"单{lot_desc}止损风险已超过 {cur}{risk_budget:.1f} 预算线，小账户不宜强开。"
            )
        )
    return {
        "default_equity": eff_equity,
        "currency": cur,
        "board": board_code,
        "lot_size": min_order_qty,
        "min_order_qty": min_order_qty,
        "qty_step": qty_step,
        "base_risk_pct": round(base_risk_pct * 100.0, 2),
        "effective_risk_pct": round(eff_risk_pct * 100.0, 3),
        "regime_mult": round(float(regime_mult), 2),
        "atr_ratio": round(float(atr_ratio), 2) if atr_ratio else None,
        "risk_budget": round(risk_budget, 2),
        "one_lot_risk": round(one_lot_risk, 2),
        "min_lot_risk_pct": min_lot_risk_pct,
        "portfolio_position_pct": camp_pct,
        "campaign_max_pct": camp_pct,
        "tranche_exec_pct": acct_pct,
        "exec_shares": shares,
        "position_label": position_label,
        "position_tone": position_tone,
        "shares": shares,
        "suggested_shares": shares,
        "notional": round(notional, 2),
        "notional_pct": camp_pct if (position_pct is not None and position_pct > 0) else acct_pct,
        "account_notional_pct": acct_pct,
        "actual_risk": round(actual_risk, 2),
        "note": note,
        "summary": note,
    }


def _read_snapshot_pick_ssot(market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any] | None:
    """Lookup matching symbol in today's official latest_{MKT}.json snapshot for list/detail SSOT parity."""
    if not as_of_date:
        return None
    snap_p = APP_ROOT / "data" / "daily_picks" / f"latest_{market.upper()}.json"
    if not snap_p.is_file():
        return None
    try:
        snap = json.loads(snap_p.read_text(encoding="utf-8"))
        if not isinstance(snap, dict):
            return None
        sym_u = str(symbol or "").upper()
        for key in ("top_picks", "pullback_watch", "tech_top_picks", "etf_top_picks", "bottom_ignition_picks", "risk_warnings"):
            for it in (snap.get(key) or []):
                if isinstance(it, dict) and str(it.get("symbol") or "").upper() == sym_u:
                    snap_d = str(it.get("as_of_date") or snap.get("date") or "")[:10]
                    if snap_d and snap_d == str(as_of_date)[:10]:
                        return it
    except Exception:
        return None
    return None


def _read_snapshot_regime_state(market: str, as_of_date: str | None = None) -> str | None:
    """Read official `MarketRegimeDetector` 3-state regime (`RISK_ON` | `NEUTRAL` | `RISK_OFF`) from today's snapshot."""
    snap_p = APP_ROOT / "data" / "daily_picks" / f"latest_{market.upper()}.json"
    if not snap_p.is_file():
        return None
    try:
        snap = json.loads(snap_p.read_text(encoding="utf-8"))
        if not isinstance(snap, dict):
            return None
        snap_d = str(snap.get("date") or "")[:10]
        if as_of_date and snap_d and snap_d != str(as_of_date)[:10]:
            return None
        reg = snap.get("regime") if isinstance(snap.get("regime"), dict) else {}
        rr = reg.get("regime_router") if isinstance(reg.get("regime_router"), dict) else {}
        st = str(rr.get("regime_state") or reg.get("regime_state") or "").strip().upper()
        if st in {"RISK_ON", "NEUTRAL", "RISK_OFF"}:
            return st
    except Exception:
        return None
    return None


def _build_pod_playbook_reasons(sp: dict[str, Any], market: str) -> list[str]:
    cur = "$" if str(market).upper() == "US" else "¥"
    nd = 2 if (str(market).upper() == "US" or float(sp.get("last_close") or 0.0) >= 10.0) else 3
    reasons: list[str] = []
    b_lo = _safe_float(sp.get("buy_zone_low"))
    b_hi = _safe_float(sp.get("buy_zone_high"))
    if b_lo is not None and b_hi is not None:
        bz_state = "现价处于战术击球区" if sp.get("in_buy_zone") else "建议等待回踩战术买区"
        reasons.append(f"战术买区 {cur}{b_lo:.{nd}f}~{cur}{b_hi:.{nd}f}（{bz_state}）")
    diag_d = sp.get("diagnostics") if isinstance(sp.get("diagnostics"), dict) else {}
    metric_bits: list[str] = []
    if diag_d.get("rsi2") is not None:
        metric_bits.append(f"RSI(2)={diag_d['rsi2']}")
    if diag_d.get("atr_stretch") is not None:
        metric_bits.append(f"偏离EMA20 {diag_d['atr_stretch']}xATR")
    if diag_d.get("gap_vol_mult") is not None:
        metric_bits.append(f"催化倍量 {diag_d['gap_vol_mult']}x")
    if diag_d.get("avwap") is not None:
        metric_bits.append(f"锚定AVWAP {cur}{float(diag_d['avwap']):.{nd}f}")
    if diag_d.get("atr5_to_atr20") is not None:
        metric_bits.append(f"VCP波动收缩 {diag_d['atr5_to_atr20']}")
    if diag_d.get("yin_vol_vs_launch") is not None:
        metric_bits.append(f"分歧缩量比 {diag_d['yin_vol_vs_launch']}x")
    if diag_d.get("avg_amp_20d_pct") is not None:
        metric_bits.append(f"20日均振幅 {diag_d['avg_amp_20d_pct']}%")
    if diag_d.get("rel_excess_5d_pct") is not None and float(diag_d.get("rel_excess_5d_pct") or 0.0) != 0.0:
        metric_bits.append(f"5日相对超额 {float(diag_d['rel_excess_5d_pct']):+.1f}%")
    if diag_d.get("dim1_dual_momentum") is not None:
        metric_bits.append(f"双动量共振 {diag_d['dim1_dual_momentum']}分")
    if metric_bits:
        reasons.append("量化依据：" + " · ".join(metric_bits[:3]))
    ec = sp.get("exit_contract") if isinstance(sp.get("exit_contract"), dict) else {}
    ec_stop = _safe_float(ec.get("stop_price"))
    ec_rule = str(ec.get("stop_rule") or "").strip()
    if ec_stop is not None:
        reasons.append(f"退场契约：止损 {cur}{ec_stop:.{nd}f}" + (f"（{ec_rule}）" if ec_rule else ""))
    return reasons or ["满足 Phase 3B 正交战术触发条件"]


def _integrate_strategy_pod_into_playbooks(diag: dict[str, Any]) -> None:
    """Wire active Phase 3B `strategy_pod` into `diag['playbooks']`, `triggered_playbooks` & `triggered_labels`.

    Eliminates single-stock diagnosis schizophrenia where top header renders an active 90-pt Strategy Pod
    while middle badge shows '命中 0/6 打法' and bottom Tech lens says '当前六大打法均未触发'.
    """
    sp = diag.get("strategy_pod")
    pbs_raw = diag.get("playbooks")
    if not isinstance(pbs_raw, list):
        return
    if not isinstance(sp, dict) or not sp.get("pod_id"):
        diag["triggered_playbook_count"] = sum(1 for p in pbs_raw if isinstance(p, dict) and p.get("triggered"))
        return

    mkt = str(diag.get("market") or "CN").upper()
    pod_id_main = str(sp.get("pod_id") or "").strip()
    pod_ids = [str(p).strip() for p in (sp.get("pod_ids") or [pod_id_main]) if str(p).strip()]
    if not pod_ids:
        pod_ids = [pod_id_main]
    pod_tag = str(sp.get("tactical_tag") or sp.get("pod_label") or PLAYBOOK_SHORT_CN.get(pod_id_main, pod_id_main)).strip()
    pod_score = int(round(float(sp.get("pod_score") or 80.0)))
    pod_reasons = _build_pod_playbook_reasons(sp, mkt)

    pbs = [dict(p) if isinstance(p, dict) else p for p in pbs_raw]
    is_def_hedge = diag.get("category") == "hedge" or diag.get("signal_track") == "DEFENSIVE_HEDGE"

    used_slots: set[int] = set()
    for pid in pod_ids:
        target_slot_id = (
            "P6_DEFENSIVE_SHELTER"
            if (pid == "etf_momentum" and is_def_hedge)
            else _POD_TO_PLAYBOOK_SLOT.get(pid, "P4_LIQUIDITY_SWEEP")
        )
        slot_idx: int | None = None
        for idx, p_obj in enumerate(pbs):
            if isinstance(p_obj, dict) and p_obj.get("id") == target_slot_id and idx not in used_slots:
                slot_idx = idx
                break
        if slot_idx is None:
            for idx, p_obj in enumerate(pbs):
                if isinstance(p_obj, dict) and not p_obj.get("triggered") and idx not in used_slots:
                    slot_idx = idx
                    break
        if slot_idx is None:
            continue
        used_slots.add(slot_idx)
        slot = dict(pbs[slot_idx])
        was_trig = bool(slot.get("triggered"))
        orig_lbl = str(slot.get("label") or PLAYBOOK_LABELS.get(str(slot.get("id") or ""), "")).replace("P1·", "").replace("P2·", "").replace("P3·", "").replace("P4·", "").replace("P5·", "").replace("P6·", "")
        slot["triggered"] = True
        slot["is_strategy_pod"] = True
        slot["pod_id"] = pid
        slot["score"] = max(int(round(float(slot.get("score") or 0))), pod_score)
        slot["label"] = f"{orig_lbl} + 正交战术·{pod_tag}" if (was_trig and orig_lbl and pod_tag not in orig_lbl) else f"正交战术·{pod_tag}"
        old_reasons = [str(r) for r in (slot.get("reasons") or []) if str(r).strip()]
        slot["reasons"] = pod_reasons + [r for r in old_reasons if r not in pod_reasons] if was_trig else pod_reasons
        pbs[slot_idx] = slot

    diag["playbooks"] = pbs
    trig_pbs: list[str] = list(diag.get("triggered_playbooks") or [])
    trig_lbls: list[str] = list(diag.get("triggered_labels") or [])
    for pid in pod_ids:
        if pid not in trig_pbs:
            trig_pbs.insert(0, pid)
    pod_full_lbl = f"正交战术·{pod_tag}"
    if pod_full_lbl not in trig_lbls and pod_tag not in trig_lbls:
        trig_lbls.insert(0, pod_full_lbl)
    diag["triggered_playbooks"] = trig_pbs
    diag["triggered_labels"] = trig_lbls
    diag["triggered_playbook_count"] = sum(1 for p in pbs if isinstance(p, dict) and p.get("triggered"))


def _analyze_news_catalysts(
    news_pack: dict[str, Any],
    ret_1d_pct: float,
    vol_ratio20: float,
    clv: float,
) -> dict[str, Any]:
    """Deduplicate substantive news events by topic and detect Sell-the-News (利好不涨) divergence."""
    items = news_pack.get("items") or []
    if not items:
        return {"unique_events": 0, "positive_catalysts": 0, "risk_events": 0, "sell_the_news_alert": False, "summary": ""}

    # Cluster near-duplicate headlines by tag + leading keyword fingerprint
    seen_clusters: set[str] = set()
    unique_items: list[dict[str, Any]] = []
    for it in items:
        tag = str(it.get("tag") or "市场快讯")
        toks = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{3,}", str(it.get("title") or "").lower())
        fp = f"{tag}:{'_'.join(toks[:3])}"
        if fp not in seen_clusters:
            seen_clusters.add(fp)
            unique_items.append(it)

    pos_tags = {"财报业绩", "大行评级", "产品催化", "并购资本"}
    pos_cnt = sum(1 for x in unique_items[:6] if x.get("tag") in pos_tags)
    risk_cnt = sum(1 for x in unique_items[:6] if x.get("tag") == "监管风险")

    # Sell-the-news / 利好不涨: positive catalyst headline present, yet stock drops on heavy volume or rejects hard
    sell_the_news = bool(
        pos_cnt >= 1
        and (
            (ret_1d_pct <= -2.0 and vol_ratio20 >= 1.30)
            or (vol_ratio20 >= 1.55 and clv <= -0.35 and ret_1d_pct < 0.8)
        )
    )
    summary = ""
    if sell_the_news:
        summary = "疑似利好兑现/利好不涨：近期存在业绩/评级/产品类催化消息，但盘面放量走弱或冲高回落，须严防借利好出货"
    elif risk_cnt >= 1:
        summary = f"近期待关注 {risk_cnt} 条监管/做空/风险类独立事件，须结合止损位评估折价是否充分"
    elif pos_cnt >= 1:
        summary = f"去重后识别 {pos_cnt} 条业绩/评级/产品催化事件（总计 {len(unique_items)} 条独立主题）"

    return {
        "unique_events": len(unique_items),
        "positive_catalysts": pos_cnt,
        "risk_events": risk_cnt,
        "sell_the_news_alert": sell_the_news,
        "summary": summary,
    }


def build_cio_reasoning(
    diag: dict[str, Any],
    profile: dict[str, Any],
    news: dict[str, Any],
    extra: dict[str, Any],
    sizing: dict[str, Any],
    *,
    ext_quote: dict[str, Any] | None = None,
    ext_guard: dict[str, Any] | None = None,
    news_signal: dict[str, Any] | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Build structured, strictly grounded CIO V3 reasoning (Stage + 6-Axis Alignment + Conflict + Street Alpha + Red-Team)."""
    sym = diag["symbol"]
    cur = "$" if diag["market"] == "US" else "¥"
    act = diag["action"]
    score = diag.get("conviction_score") if diag.get("conviction_score") is not None else diag["fusion_score"]
    conv_cn = diag.get("conviction_cn") or "观察"
    sb = diag.get("score_breakdown") or {}
    cal_edge = diag.get("calibrated_edge")
    stage = diag.get("stage") or {"code": "STAGE_1_BASE", "label_cn": "一阶段·筑底修复", "short_cn": "一阶段筑底", "tone": "neutral", "note": ""}
    ev_risk = diag.get("event_risk") or {}
    mtf_1h = diag.get("mtf_1h")
    tp = diag["trade_plan"]
    ind = diag["indicators"]
    veto = diag["veto"]
    fund = diag["fundamentals"]
    smc = diag["smc"]
    vp = diag["volume_profile"]
    av = diag["avwaps"]
    rrg = diag["rrg"]
    reg = diag["regime"]
    trig = diag["triggered_labels"]
    ext_q = ext_quote or {}
    ext_g = ext_guard or {}
    nsig = news_signal or {}
    insider_sig = summarize_insider_trades(profile.get("insider_trades"))

    fund_grade_cn = format_fund_grade_cn(fund)
    fund_src_cn = FUND_SOURCE_CN.get(str(fund.get("source") or ""), "")
    fund_clean_notes = clean_fund_notes(fund.get("notes"))
    fund_desc = "；".join(fund_clean_notes) or "中性"
    ov_pct = round((vp.get("overhead_supply_pct") or 0.0) * 100.0)
    rs_nh = bool(ind.get("rs_new_high_60"))
    down_res = ind.get("down_mkt_resilience_pct")

    # 0. 6-Axis Signal Alignment Matrix (strictly grounded)
    al_stage = {
        "axis": "大周期",
        "status": stage.get("tone", "neutral"),
        "label": stage.get("short_cn", "一阶段筑底"),
    }
    if veto.get("ice_veto"):
        al_flow = {"axis": "量价", "status": "bad", "label": "否决触发"}
    elif veto.get("supply_fade_warn"):
        al_flow = {"axis": "量价", "status": "warn", "label": "冲高回落警戒"}
    elif (ind.get("cmf20") or 0) >= 0.04 and (ind.get("ud_vol_ratio50") or 1.0) >= 1.10:
        al_flow = {"axis": "量价", "status": "good", "label": "资金流入"}
    elif (ind.get("cmf20") or 0) <= -0.05:
        al_flow = {"axis": "量价", "status": "warn", "label": "资金偏弱"}
    else:
        al_flow = {"axis": "量价", "status": "neutral", "label": "量价平衡"}

    if rs_nh or ((ind.get("resid_ir60") or 0) >= 1.0 and rrg.get("quadrant") in {"LEADING", "IMPROVING"}):
        al_rs = {"axis": "强弱", "status": "good", "label": "RS新高" if rs_nh else "板块领涨"}
    elif rrg.get("quadrant") in {"LAGGING", "WEAKENING"} and (ind.get("resid_ir60") or 0) < 0:
        al_rs = {"axis": "强弱", "status": "warn", "label": "相对落后"}
    else:
        al_rs = {"axis": "强弱", "status": "neutral", "label": f"板块{RRG_SHORT_CN.get(rrg.get('quadrant', 'NEUTRAL'), '中性')}"}

    if ev_risk.get("imminent_earnings"):
        al_fund = {"axis": "基本面", "status": "warn", "label": f"财报{ev_risk.get('days_to_earnings')}天"}
    elif fund.get("grade") in {"A", "B", "ETF"}:
        al_fund = {"axis": "基本面", "status": "good", "label": fund_grade_cn}
    elif fund.get("grade") == "D":
        al_fund = {"axis": "基本面", "status": "bad", "label": "D级偏弱"}
    else:
        al_fund = {"axis": "基本面", "status": "neutral", "label": fund_grade_cn}

    if mtf_1h:
        if mtf_1h.get("aligned"):
            al_1h = {"axis": "1H节奏", "status": "good", "label": "1H共振"}
        elif mtf_1h.get("weak"):
            al_1h = {"axis": "1H节奏", "status": "warn", "label": "1H偏弱"}
        else:
            al_1h = {"axis": "1H节奏", "status": "neutral", "label": "1H震荡"}
    else:
        al_1h = {"axis": "1H节奏", "status": "neutral", "label": "仅日线"}

    if ext_g.get("code") == "EXT_GAP_BELOW_STOP":
        al_chip = {"axis": "筹码位置", "status": "bad", "label": "扩展盘破止损"}
    elif ov_pct >= 65 or veto.get("overheat_brake"):
        al_chip = {"axis": "筹码位置", "status": "warn", "label": f"套牢{ov_pct}%" if ov_pct >= 65 else "短线过热"}
    elif tp["rr_now"] >= 2.0 and ov_pct <= 35:
        al_chip = {"axis": "筹码位置", "status": "good", "label": f"套牢{ov_pct}%·优"}
    else:
        al_chip = {"axis": "筹码位置", "status": "neutral", "label": f"套牢{ov_pct}%"}

    alignment = [al_stage, al_flow, al_rs, al_fund, al_1h, al_chip]
    bull_cnt = sum(1 for a in alignment if a["status"] == "good")
    warn_cnt = sum(1 for a in alignment if a["status"] in {"warn", "bad"})

    # Key Thesis Conflict / Decisive Tension (3-second CIO takeaway)
    if veto.get("ice_veto"):
        key_conflict = f"触发量价否决红线（{veto['ice_reasons'][0]}），表面走势与资金派发背离，严禁逆势接盘。"
    elif veto.get("supply_fade_warn"):
        fade_r = (veto.get("supply_fade_reasons") or ["放量冲高回落警戒"])[0]
        key_conflict = f"触发{fade_r}，上影抛压尚未消化，暂维持 0% 观察等待收盘确认承接。"
    elif ext_g.get("code") == "EXT_GAP_BELOW_STOP":
        key_conflict = f"{ext_q.get('session_label', '扩展盘')}跳空跌破硬止损 {cur}{tp['stop_loss']}，常规盘开盘承接确认前暂停一切买单。"
    elif ev_risk.get("imminent_earnings"):
        key_conflict = f"技术结构与财报二元窗口冲突（预计 {ev_risk.get('next_earnings_date')} 发报，仅剩 {ev_risk.get('days_to_earnings')} 天），落地前只宜轻仓试错或等靴子落地。"
    elif nsig.get("sell_the_news_alert"):
        key_conflict = "消息面存在业绩/产品催化，但盘面放量走弱（疑似利好兑现/借利好出货），严防追高吃面。"
    elif stage["code"] == "STAGE_4_DOWNTREND" and (ind.get("ret_1d_pct", 0) >= 2.5 or diag.get("bottom_vol_ignition")):
        key_conflict = f"短线放量反抽 vs {stage['short_cn']}均线压制与上方 {ov_pct}% 套牢盘，反抽易遭解套盘反压。"
    elif ov_pct >= 65 and (ind.get("ret_1d_pct", 0) >= 2.5 or (sb.get("trend") or 0) >= 52):
        key_conflict = f"短线买盘试图转强 vs 上方 {ov_pct}% 重度套牢筹码，未经持续放量消化或回踩蓄势前难走流畅主升。"
    elif veto.get("overheat_brake") or act == "WAIT_PULLBACK":
        key_conflict = f"趋势与动量占优 vs 现价位置偏贵/短期乖离偏大，当前买点不在优势区，耐心挂单等回踩 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']}。"
    elif mtf_1h and mtf_1h.get("weak") and act in {"BUY_NOW", "BUY_BREAKOUT"}:
        key_conflict = "日线已达击球标准 vs 1H 短周期仍处 1H-BBI 下方休整，宜挂限价单分批等 1H 企稳拐头。"
    elif act in {"BUY_NOW", "BUY_BREAKOUT"} and bull_cnt >= 4:
        key_conflict = f"多维顺风共振（{bull_cnt}/6 维度看多 · {stage['short_cn']} · {fund_grade_cn}），核心胜负手在于按回踩区控成本并严守 {cur}{tp['stop_loss']} 止损。"
    else:
        key_conflict = f"处于{stage['short_cn']}（{bull_cnt}/6 顺风 · {warn_cnt}/6 警戒），套牢盘 {ov_pct}% 且未形成高赔率打法共振，继续观察等右侧转强。"

    # 1. Headline
    if act == "BUY_NOW":
        headline = f"{sym} 处于{stage['short_cn']}并进入高赔率击球区（{score} 分 · {conv_cn}），触发「{' + '.join(trig)}」，允许按回踩区间分批试错并严守止损。"
    elif act == "BUY_BREAKOUT":
        headline = f"{sym} 处于{stage['short_cn']}蓄势临界点（{score} 分 · {conv_cn}），等待放量有效站稳 {cur}{tp['breakout_trigger']} 右侧确认再介入。"
    elif act == "WAIT_PULLBACK":
        headline = f"{sym} 逻辑偏强（{score} 分 · {stage['short_cn']} · {conv_cn}），但当前位置/套牢盘或扩展盘性价比不足，严格挂单等回踩 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']}。"
    elif act == "HOLD_TRIM":
        headline = f"{sym} 短线过热或乖离偏大（{score} 分），已有持仓以逢高减仓与移动止损保护为主，绝不新开仓追高。"
    elif act == "AVOID_EXIT":
        headline = f"{sym} 触发最高级别回避信号（{score} 分 · {stage['short_cn']}），量价或结构处于空头派发态，严禁接飞刀，持仓按失效位果断防守。"
    else:
        headline = f"{sym} 处于{stage['short_cn']}，暂未形成高赔率多维共振（{score} 分），当前以观望等待为主，不急于在模糊区间出手。"

    # 2. EDGE (Stage, Logic, Fundamentals/ETF Flow, Relative Strength, Valuation Gap, Insiders, Catalysts)
    edge_parts: list[str] = [f"大周期阶段：{stage['label_cn']}（{stage.get('note', '')}）。"]
    if trig:
        edge_parts.append(f"多打法共振命中：{'、'.join(trig)}。")
    else:
        edge_parts.append("六大机构打法目前均未触发高赔率买点共振。")
    if diag.get("bottom_vol_ignition"):
        edge_parts.append("★ 触发底部强势放量启动信号（低位放量重回 BBI 且 MACD 修复）。")

    src_tag = f"·{fund_src_cn}" if fund_src_cn and fund_src_cn != "待补" else ""
    edge_parts.append(
        f"{'ETF 资金与趋势质地' if diag.get('asset_class') == 'etf' else '基本面评估'} {fund_grade_cn}（{fund['score']} 分{src_tag}）：{fund_desc}。"
    )

    if cal_edge and cal_edge.get("win_rate_20d_pct") is not None:
        v_status = str(cal_edge.get("verification_status") or "UNVERIFIED").upper()
        v_lbl = cal_edge.get("verification_label") or ("已独立审定通过" if v_status == "VERIFIED" else "未验证")
        rule_ver = cal_edge.get("rule_version") or "未标版本"
        alpha_bit = (
            f"，均超额 {float(cal_edge['mean_alpha_20d_pct']):+.2f}%"
            if cal_edge.get("mean_alpha_20d_pct") is not None
            else ""
        )
        edge_parts.append(
            f"历史事件校准（{cal_edge['playbook']} · 规则 {rule_ver} · {cal_edge.get('trades', '-')} 笔样本 · 独立审定：{v_lbl}）："
            f"20日胜率 {cal_edge['win_rate_20d_pct']}%，均净收益 {cal_edge['mean_net_20d_pct']:+.2f}%{alpha_bit}，"
            f"盈亏因子(总盈利/总亏损) PF={cal_edge['profit_factor_20d']}。"
        )

    ir_txt = f"剥离大盘残差 IR {ind['resid_ir60']}" if ind.get("resid_ir60") is not None else "残差 IR 暂缺"
    rs_extras: list[str] = []
    if rs_nh:
        rs_extras.append("RS相对强度创60日新高")
    if down_res is not None and down_res >= 0.4:
        rs_extras.append(f"大盘跌日平均超额 {down_res:+.2f}%（机构抗跌护盘）")
    elif down_res is not None and down_res <= -0.8:
        rs_extras.append(f"大盘跌日平均跑输 {down_res:+.2f}%（弱市弹性差）")
    rs_ext_str = f"；{'，'.join(rs_extras)}" if rs_extras else ""
    rrg_cn = RRG_SHORT_CN.get(str(rrg.get("quadrant") or "NEUTRAL"), str(rrg.get("quadrant") or "中性"))
    smc_raw = str(smc.get("structure") or "NEUTRAL")
    smc_cn = SMC_SHORT_CN.get(smc_raw, smc_raw)
    sweep_bit = "+Spring扫损" if smc.get("liquidity_sweep_bull") else ""
    edge_parts.append(
        f"相对强弱：{ir_txt}，60 日超额收益 {ind['rs_excess60_pct']:+.1f}%，所属板块处于 RRG {rrg_cn}象限，日线 SMC 结构为{smc_cn}{sweep_bit}{rs_ext_str}。"
    )
    if sb:
        edge_parts.append(
            f"五维拆解：趋势 {sb.get('trend', '-')} / 量价资金 {sb.get('volume_flow', '-')} / 质地 {sb.get('quality', '-')} / 板块强弱 {sb.get('sector_rs', '-')} / 位置赔率 {sb.get('risk_reward', '-')}。"
        )
    if diag.get("mainline_title") and diag.get("category_label"):
        edge_parts.insert(
            0,
            f"主线与生态位：所属「{diag['mainline_title']}」· {diag['category_label']}，五维信任评级 {diag.get('conviction_label', '')}（{diag.get('conviction_score', '-')} 分），建议角色 {diag.get('position_label', '-')}。",
        )
    if diag.get("valuation_tag"):
        edge_parts.append(f"估值安全垫定性：{diag['valuation_tag']}。")
    t_rot = diag.get("theme_rotation") or {}
    if t_rot.get("active") and t_rot.get("theme_change") is not None and t_rot.get("theme_excess") is not None:
        peer_txt = "、".join(
            f"{p['sym']}({float(p['change']):+.1f}%)"
            for p in (t_rot.get("peers") or [])[:3]
            if p.get("change") is not None
        )
        peer_bit = f"；同链核心：{peer_txt}" if peer_txt else ""
        edge_parts.append(
            f"实时主题轮动：所属「{t_rot['theme_name']}」{t_rot.get('session_label') or '当场'}等权 "
            f"{float(t_rot['theme_change']):+.2f}%（超额 {float(t_rot['theme_excess']):+.2f}pp，"
            f"{t_rot.get('outperformers', 0)}/{t_rot.get('member_count', 0)} 跑赢{peer_bit}）。"
        )
    t_pe, f_pe = profile.get("trailing_pe"), profile.get("forward_pe")
    if t_pe and f_pe and t_pe > 0 and f_pe > 0:
        if f_pe <= t_pe * 0.82:
            edge_parts.append(f"估值预期差：静态 PE {t_pe:.1f}x → 预期 PE {f_pe:.1f}x，市场计入未来 12 个月盈利显著提速。")
        elif f_pe >= t_pe * 1.25:
            edge_parts.append(f"估值预期差：预期 PE {f_pe:.1f}x 高于静态 PE {t_pe:.1f}x，一致预期隐含盈利增速放缓。")
    if profile.get("analyst_target_mean") and tp["price"]:
        upside = (profile["analyst_target_mean"] / tp["price"] - 1.0) * 100.0
        rng_txt = ""
        if profile.get("analyst_target_low") and profile.get("analyst_target_high"):
            rng_txt = f"，分歧区间 {cur}{profile['analyst_target_low']}~{cur}{profile['analyst_target_high']}"
        edge_parts.append(
            f"华尔街一致预期目标均值 {cur}{profile['analyst_target_mean']}（相对现价 {upside:+.1f}%，覆盖 {profile.get('analyst_count') or '-'} 家机构{rng_txt}）。"
        )
    if insider_sig["signal"] == "NET_BUY" and insider_sig["summary"]:
        edge_parts.append(f"内部人信号：{insider_sig['summary']}。")
    if news.get("items"):
        top_n = news["items"][0]
        edge_parts.append(f"最新消息面焦点 [{top_n['tag']}]：{top_n['title']}（{top_n['publisher']}）。")
    if nsig.get("summary"):
        edge_parts.append(nsig["summary"] + "。")

    # 3. PRICED-IN (Valuation / Stretch / Overhead Chips / Cost Basis / Anti-Trend Bias / Extended Gap / Earnings Window)
    priced_parts: list[str] = []
    d252_txt = f"，距52周高点 {ind['dist_high252_pct']:+.1f}%" if ind.get("dist_high252_pct") is not None else ""
    priced_parts.append(
        f"近期涨幅：今日 {ind['ret_1d_pct']:+.2f}% / 5日 {ind['ret_5d_pct']:+.2f}% / 20日 {ind['ret_20d_pct']:+.2f}%；近 60 日位置分位 {extra.get('pos60_pct', '-')}%{d252_txt}，当日收位强度 CLV={ind.get('clv', 0):+.2f}。"
    )
    if ind.get("ret_5d_pct", 0) >= 12.0 or ind.get("ret_1d_pct", 0) >= 5.0:
        priced_parts.append("反趋势偏见提示：短期股价急涨不等于基本面逻辑同步强化，切忌用涨幅自我强化看多而压缩赔率。")
    if ev_risk.get("next_earnings_date") and ev_risk.get("days_to_earnings") is not None:
        priced_parts.append(
            f"财报日历：预计下一次财报日 {ev_risk['next_earnings_date']}（距今 {ev_risk['days_to_earnings']} 天{'，已进入高波动二元博弈窗口' if ev_risk.get('imminent_earnings') else ''}）。"
        )
    if ext_q.get("available"):
        sp_txt = f"，盘口点差 {ext_q['spread_bps']} bps" if ext_q.get("spread_bps") is not None else ""
        priced_parts.append(
            f"{ext_q.get('session_label', '扩展盘')}实时价 {cur}{ext_q['price']:.2f}（较常规收盘 {ext_q['chg_pct']:+.2f}%{sp_txt}，源：{ext_q.get('venue_label', ext_q.get('source'))}）。"
        )
    poc_val = vp.get("poc")
    if poc_val is not None:
        poc_f = float(poc_val)
        poc_txt = f"{cur}{poc_f:.{3 if poc_f < 10 else 2}f}"
    else:
        poc_txt = "--"
    priced_parts.append(
        f"筹码结构（90日 OHLCV 近似）：POC {poc_txt}，当前上方套牢筹码约 {ov_pct}%（{'抛压极重，反弹易遇解套盘' if ov_pct >= 60 else ('存在一定阻力消化区' if ov_pct >= 40 else '上方套牢盘较轻')}）。"
    )
    av_ev = av.get("avwap_event")
    if av_ev:
        dev_ev = (tp["price"] / av_ev - 1.0) * 100.0
        priced_parts.append(
            f"财报日机构成本线 AVWAP 为 {cur}{av_ev:.2f}（锚定 {av.get('event_anchor_date')}），现价偏离 {dev_ev:+.1f}%（{'机构处于浮盈护盘态' if dev_ev >= 0 else '仍被财报日成本线压制'}）。"
        )
    if veto["overheat_brake"]:
        priced_parts.append(f"放飞线温度警报：{'；'.join(veto['overheat_reasons'])}，已明显透支短线涨幅。")
    else:
        priced_parts.append(f"放飞线温度正常（Z35={ind['zscore35']:+.2f}，CMF20={ind['cmf20']:+.3f}）。")

    # 4. EXECUTION (Actionable Plan, 1H Resonance, Extended Guard, R:R, Regime & Sizing)
    exec_parts: list[str] = []
    reg_cn = REGIME_SHORT_CN.get(str(reg.get("regime") or ""), str(reg.get("regime") or ""))
    exec_parts.append(
        f"当前大盘体制为 {reg_cn}（{reg['score']} 分，有效仓位系数 {diag.get('regime_sizing_mult', 1.0):.1f}x），日均波动 ATR={cur}{tp['atr14']}（{tp['atr_pct']}%，短/长ATR比 {ind.get('atr_ratio', '-')}）。"
    )
    if mtf_1h:
        exec_parts.append(f"多周期节奏：{mtf_1h['summary']}（1H现价 {cur}{mtf_1h['close']} vs 1H-BBI {cur}{mtf_1h['bbi_1h']}）。")
    if ext_g.get("active") and ext_g.get("summary"):
        exec_parts.append(ext_g["summary"])
    if act in {"BUY_NOW", "BUY_BREAKOUT", "WAIT_PULLBACK"}:
        if ind["ret_1d_pct"] >= 5.0:
            exec_parts.append(
                f"注意今日盘中已大涨 {ind['ret_1d_pct']:+.2f}%，即便引擎评分达标，实操也优先挂限价条件单等回踩 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']}（依托 {tp['support_1_label']}）分批低吸，拒绝市价追高。"
            )
        else:
            exec_parts.append(
                f"优选挂单区 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']}（依托 {tp['support_1_label']}），右侧突破位 {cur}{tp['breakout_trigger']}，超过 {cur}{tp['chase_limit']} 严禁追买。"
            )
        stop_order_hint = "（IBKR 建议 STP LMT + GTC，常规盘止损不下移）" if diag["market"] == "US" else "（收盘跌破止损位次日果断防守，绝不摊平）"
        exec_parts.append(
            f"硬止损固定在 {cur}{tp['stop_loss']}（距现价 -{tp['stop_pct_from_now']}%）{stop_order_hint}；第一减仓 T1={cur}{tp['target_1']}，主目标 T2={cur}{tp['target_2']}，现价/回踩盈亏比 {tp['rr_now']}:1 / {tp['rr_ideal']}:1。"
        )
    else:
        exec_parts.append(
            f"当前不给新开仓建议；若已有底仓，以 {cur}{tp['stop_loss']} 作为最后防守底线，向上反抽先观察 {tp['resist_1_label']}({cur}{tp['resist_1']}) 承接力。"
        )
    if sizing.get("note"):
        exec_parts.append(sizing["note"])

    # 5. Red-Team Pre-Mortem (Weakest Links & Invalidation)
    red_items = list(diag.get("all_warnings") or [])
    if diag.get("high_vol_speculative") and not any("冲高回落" in x for x in red_items):
        red_items.insert(0, "高波动事件题材（统一评分封顶 84 分、仓位上限 <=6% 卫星级）：缺乏稳健现金流保护，严防盘前情绪过热与常规盘开盘冲高回落")
    if nsig.get("sell_the_news_alert") and not any("利好不涨" in x for x in red_items):
        red_items.insert(0, nsig["summary"])
    if insider_sig["signal"] == "HEAVY_SELL" and insider_sig["summary"]:
        red_items.append(insider_sig["summary"])
    if ind["ret_1d_pct"] >= 6.0 and not any("大涨" in x or "追高" in x for x in red_items):
        red_items.append(f"单日已拉升 {ind['ret_1d_pct']:+.2f}%，短线获利盘回吐概率高，盘中追高极易吃面")
    if extra.get("dist_days_10", 0) >= 3 and not any("放量阴线" in x for x in red_items):
        red_items.append(f"近 10 日出现 {extra['dist_days_10']} 根放量阴线，存在主力派发隐患")
    if profile.get("short_pct_float") and profile["short_pct_float"] >= 10.0:
        red_items.append(f"流通盘做空比例较高（{profile['short_pct_float']}%），多空博弈剧烈、易发双向急震")

    # Concise 3-second glanceable bullets (zero raw English tokens!)
    short_pbs = [PLAYBOOK_SHORT_CN.get(pid, pid) for pid in diag.get("triggered_playbooks", [])]
    vs_post_val = _safe_float(ext_q.get("vs_post_chg_pct"))
    vs_post_bit = (
        f"，较昨盘后{('拉升' if vs_post_val > 0 else '倒跌')}{abs(vs_post_val):.1f}%"
        if (vs_post_val is not None and abs(vs_post_val) >= 1.8 and ext_q.get("session") in {"NIGHT_SESSION", "OVERNIGHT"})
        else ""
    )
    ext_tag = (
        f" · {ext_q.get('session_label', '扩展盘')} {cur}{ext_q['price']:.2f} ({ext_q['chg_pct']:+.1f}%{vs_post_bit})"
        if ext_q.get("available") and abs(float(ext_q.get("chg_pct") or 0.0)) >= 0.3
        else ""
    )
    fresh_news = [it for it in ((news or {}).get("items") or []) if it.get("is_breaking")]
    fresh_news_tip = ""
    if fresh_news:
        fn0 = fresh_news[0]
        rec_short = str(fn0.get("recency_tag") or "").replace(" · 本时段突发", "").replace(" · 今日实时增量", "").strip("[]")
        fresh_news_tip = f"（{rec_short or '最新'}快讯：{str(fn0.get('title') or '')[:32]}）"
    if ext_g.get("code") == "EXT_GAP_BELOW_STOP":
        short_call = f"{ext_q.get('session_label', '扩展盘')}已跌破止损 {cur}{tp['stop_loss']}（现报 {cur}{ext_q['price']:.2f}, {ext_q['chg_pct']:+.1f}%{vs_post_bit}），暂停一切买单，等常规盘确认支撑{fresh_news_tip}"
    elif ext_g.get("code") == "EXT_GAP_CHASE_GUARD":
        chase_lim = tp.get("chase_limit")
        over_chase = bool(chase_lim and float(ext_q.get("price") or 0) > float(chase_lim))
        if over_chase:
            chase_note = f"超追高线 {cur}{chase_lim}"
        elif chase_lim:
            chase_note = f"大幅高开防追高（追高线 {cur}{chase_lim}）"
        else:
            chase_note = "大幅高开防追高"
        short_call = f"{ext_q.get('session_label', '扩展盘')}跳空至 {cur}{ext_q['price']:.2f}（{ext_q['chg_pct']:+.1f}%）{chase_note}，严禁开盘市价追高，等回踩买区"
    elif act == "BUY_NOW":
        hit_lbl = "+".join(short_pbs) or ("错杀回撤估值安全垫" if diag.get("category") == "dip" else "五维买方共振")
        short_call = (
            f"命中{hit_lbl}；今日已涨 {ind['ret_1d_pct']:+.1f}%，挂单回踩 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']} 分批低吸{ext_tag}"
            if ind["ret_1d_pct"] >= 4.5
            else f"命中{hit_lbl}（{conv_cn} · {diag.get('position_label') or stage['short_cn']}），可在 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']} 分批建仓，破 {cur}{tp['stop_loss']} 止损{ext_tag}"
        )
    elif act == "BUY_BREAKOUT":
        short_call = f"{stage['short_cn']}蓄势临近突破口，放量站稳 {cur}{tp['breakout_trigger']} 右侧确认跟进，破 {cur}{tp['stop_loss']} 止损{ext_tag}"
    elif act == "WAIT_PULLBACK":
        short_call = f"{stage['short_cn']}逻辑偏强但现价性价比偏紧，挂单等回踩 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']}，超 {cur}{tp['chase_limit']} 不追{ext_tag}"
    elif act == "AVOID_EXIT":
        short_call = f"{stage['short_cn']}空头或派发形态确立，坚决回避不接飞刀；持仓破 {cur}{tp['stop_loss']} 无条件离场{ext_tag}"
    else:
        short_call = f"{stage['short_cn']} · 暂无高赔率买点共振，上方套牢盘 {ov_pct}%，保持观望等待右侧转强{ext_tag}"

    fund_short = " · ".join(fund_clean_notes[:2]) or "中性"
    av_short = f"财报AVWAP {cur}{av_ev:.1f}" if av_ev else f"60日低AVWAP {cur}{av.get('avwap_low60') or '-'}"
    lead_badges: list[str] = []
    if diag.get("bottom_vol_ignition"):
        lead_badges.append("★底部放量")
    if rs_nh:
        lead_badges.append("RS60日新高")
    if short_pbs:
        lead_badges.append("命中 " + " + ".join(short_pbs))
    lead_prefix = (" · ".join(lead_badges) + " · ") if lead_badges else ""
    fund_bullet_txt = (
        f"{fund_grade_cn}（{fund_short}）"
        if fund.get("grade") in {"DATA_PENDING", "ETF", "LEV_ETF"}
        else f"基本面 {fund_grade_cn}（{fund_short}）"
    )

    # Strict Risk-Field Separation (Phase 4.6):
    # - `invalidation_rule` / 红队底线 / 失效底线 MUST ONLY carry the sole quantitative stop-loss exit condition.
    # - Overhead supply ("上方近90日套牢筹码偏重") & non-stop warnings live in `core_resistance_notes`.
    stop_anchor_lbl = str(tp.get("stop_loss_anchor_label") or tp.get("support_1_label") or "日线结构止损")
    invalidation_rule = str(
        diag.get("invalidation_rule")
        or f"日线收盘有效跌破止损位 {cur}{tp['stop_loss']} ({stop_anchor_lbl}) 则无条件止损离场"
    )
    core_resistance_notes: list[str] = list(diag.get("core_resistance_notes") or [])
    if ov_pct >= 45 and not any("套牢筹码" in x for x in core_resistance_notes):
        core_resistance_notes.insert(0, f"上方近90日套牢筹码偏重({ov_pct}%)")
    for w_item in red_items:
        if w_item and w_item not in core_resistance_notes and "无条件止损" not in w_item:
            core_resistance_notes.append(w_item)

    glance_bullets = [
        {
            "tag": "核心驱动",
            "tone": "good" if trig else "neutral",
            "text": f"{lead_prefix}{fund_bullet_txt}",
        },
        {
            "tag": "筹码位置",
            "tone": "warn" if ov_pct >= 55 else "good",
            "text": f"上方套牢 {ov_pct}% · 60日分位 {extra.get('pos60_pct', '-')}% · {av_short}",
        },
        {
            "tag": "资金强弱",
            "tone": "good" if (ind.get("cmf20") or 0) >= 0 else "neutral",
            "text": f"残差IR {ind.get('resid_ir60', '-')} · RRG{RRG_SHORT_CN.get(rrg['quadrant'], rrg['quadrant'])} · 量比 {ind['vol_ratio20']}x · CMF {ind['cmf20']:+.2f} · 有效仓位 {diag.get('regime_sizing_mult', 1.0):.1f}x",
        },
        {
            "tag": "红队底线",
            "tone": "bad",
            "text": invalidation_rule,
        },
    ]

    def _st(s: str) -> str:
        return sanitize_intraday_tail_copy(s, diag["market"], now_dt=now_dt) if now_dt is not None else s

    llm = get_llm_status()
    return {
        "mode": "DETERMINISTIC_CIO_V3",
        "cio_schema": CIO_SCHEMA_VERSION,
        "conviction": diag.get("conviction", "LOW"),
        "conviction_cn": _st(conv_cn),
        "stage": stage,
        "alignment": alignment,
        "alignment_summary": {"bull": bull_cnt, "warn": warn_cnt, "total": len(alignment)},
        "key_conflict": _st(key_conflict),
        "invalidation_rule": _st(invalidation_rule),
        "core_resistance_notes": [_st(x) for x in core_resistance_notes[:6]],
        "insider_signal": insider_sig,
        "score_breakdown": sb,
        "news_signal": nsig,
        "ai_available": llm["active_provider"] != "none",
        "ai_provider": llm["active_provider"],
        "ai_model": llm["active_model"],
        "action_short": ACTION_SHORT_CN.get(act, act),
        "regime_short": REGIME_SHORT_CN.get(reg["regime"], reg["regime"]),
        "short_call": _st(short_call),
        "glance_bullets": [{**b, "text": _st(str(b.get("text") or ""))} for b in glance_bullets],
        "headline": _st(headline),
        "edge": _st(" ".join(edge_parts)),
        "priced_in": _st(" ".join(priced_parts)),
        "execution": _st(" ".join(exec_parts)),
        "red_team": [_st(x) for x in red_items[:6]],
        "path_a": _st(diag["path_a"]),
        "path_b": _st(diag["path_b"]),
    }


def _refresh_stock_bg(raw_ticker: str) -> None:
    try:
        analyze_stock(raw_ticker, force_refresh=True)
    except Exception:
        pass


def prewarm_watchlist_async(force: bool = False) -> None:
    """Warm macro benchmarks and all persistent watchlist tickers in background threads."""
    global _PREWARM_ACTIVE
    _load_disk_watchlist_cache()
    with _CACHE_LOCK:
        if _PREWARM_ACTIVE:
            return
        _PREWARM_ACTIVE = True

    def _worker() -> None:
        global _PREWARM_ACTIVE
        try:
            wl_us = list(load_watchlist_meta("US").values())
            wl_cn = list(load_watchlist_meta("CN").values())
            all_wl = wl_us + wl_cn
            if not all_wl:
                return
            now = time.monotonic()
            to_warm: list[str] = []
            with _CACHE_LOCK:
                for info in all_wl:
                    key = f"{info['market']}:{info['symbol']}"
                    hit = _STOCK_CACHE.get(key)
                    if force or not hit or (now - hit[0]) >= STOCK_TTL_SEC:
                        to_warm.append(info["symbol"])
            if not to_warm:
                return
            # Prime shared macro & SPY benchmark once first
            futs = [
                _IO_POOL.submit(_get_cached_series, "SPY", False),
                _IO_POOL.submit(_get_cached_macro_snapshot, "US", False),
            ]
            for f in futs:
                try:
                    f.result(timeout=10.0)
                except Exception:
                    pass
            # Warm watchlist symbols concurrently (up to 4 at once)
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix="scout_warm") as pool:
                warm_futs = [pool.submit(analyze_stock, s, True) for s in to_warm]
                for wf in warm_futs:
                    try:
                        wf.result(timeout=25.0)
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            with _CACHE_LOCK:
                _PREWARM_ACTIVE = False

    threading.Thread(target=_worker, name="ScoutWatchlistPrewarmer", daemon=True).start()


def _lookup_known_meta(market: str, sym: str) -> dict[str, Any]:
    sym_u = sym.strip().upper()
    try:
        if market == "US":
            info = get_us_universe_meta(include_watchlist=True).get(sym_u)
        else:
            info = get_cn_universe_meta(include_delisted=False, include_watchlist=True).get(sym_u)
        if isinstance(info, dict):
            return info
    except Exception:
        pass
    if market == "US" and sym_u in THEMATIC_SYMBOL_META:
        return dict(THEMATIC_SYMBOL_META[sym_u])
    return {}


def analyze_stock(
    raw_ticker: str,
    force_refresh: bool = False,
    *,
    now_dt: datetime | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Run complete single-stock telemetry, 6-playbook diagnosis, flow, news, chart & CIO reasoning."""
    _load_disk_watchlist_cache()
    raw_clean = str(raw_ticker or "").strip()
    if not raw_clean or len(raw_clean) > 16 or not re.match(r"^[A-Za-z0-9.\-^=]+$", raw_clean):
        return {
            "ok": False,
            "symbol": raw_clean.upper(),
            "error": f"标的代码「{raw_clean}」格式无效，请输入标准美股代码（如 NVDA / BRK-B）或 6 位 A 股代码（如 600519）。",
        }
    market, sym = normalize_ticker(raw_clean)
    cache_key = f"{market}:{sym}"
    now = time.monotonic()
    sess_live = is_market_live_intraday(market)
    us_sess_now = classify_us_session() if market == "US" else None
    is_active_session = bool(sess_live["is_intraday"] or (us_sess_now and us_sess_now.get("is_extended")))
    eff_ttl = STOCK_INTRADAY_TTL_SEC if is_active_session else STOCK_TTL_SEC
    eff_stale_ttl = STOCK_INTRADAY_STALE_TTL_SEC if is_active_session else STOCK_STALE_TTL_SEC

    wait_ev: threading.Event | None = None
    with _CACHE_LOCK:
        hit = _STOCK_CACHE.get(cache_key)
        if hit and not force_refresh:
            # Never serve stale cross-session US cached payloads (e.g. NIGHT_SESSION cache during PRE_MARKET/REGULAR)
            session_mismatch = False
            if market == "US" and us_sess_now and isinstance(hit[1], dict):
                cached_ext = hit[1].get("extended_quote") if isinstance(hit[1].get("extended_quote"), dict) else {}
                cached_sess = str(cached_ext.get("current_market_session") or "").upper()
                cur_us_sess = str(us_sess_now.get("session") or "").upper()
                if cur_us_sess and cached_sess and cached_sess != cur_us_sess:
                    session_mismatch = True
                elif us_sess_now.get("is_extended") and not cached_sess:
                    session_mismatch = True
            age = now - hit[0]
            if not session_mismatch and age < eff_ttl:
                return hit[1]
            if not session_mismatch and age < eff_stale_ttl:
                # Stale-while-revalidate: return cached immediately & refresh silently in background
                if cache_key not in _INFLIGHT:
                    threading.Thread(
                        target=_refresh_stock_bg,
                        args=(sym,),
                        name=f"scout_swr_{sym}",
                        daemon=True,
                    ).start()
                return hit[1]
        if cache_key in _INFLIGHT and not force_refresh:
            wait_ev = _INFLIGHT[cache_key]
        else:
            ev = threading.Event()
            _INFLIGHT[cache_key] = ev

    if wait_ev is not None:
        wait_ev.wait(timeout=20.0)
        with _CACHE_LOCK:
            hit = _STOCK_CACHE.get(cache_key)
            if hit:
                return hit[1]
        return analyze_stock(raw_ticker, force_refresh=True)

    try:
        known = _lookup_known_meta(market, sym)
        known_asset = str(known.get("asset_class") or "equity")
        known_name = str(known.get("name") or sym)
        known_cluster = normalize_symbol_cluster(
            market,
            sym,
            str(known.get("cluster") or f"{market}_OTHER"),
            name=known_name,
        )
        bench_sym = "SPY" if market == "US" else "510300.SH"
        etf_map = {
            **(US_CLUSTER_TO_ETF if market == "US" else CN_CLUSTER_TO_ETF),
            **EXTRA_CLUSTER_TO_ETF.get(market, {}),
        }
        fallback_etf_map = US_CLUSTER_FALLBACK_ETF if market == "US" else CN_CLUSTER_FALLBACK_ETF
        known_etf_proxy = etf_map.get(known_cluster) or fallback_etf_map.get(known_cluster)

        # Fire all independent network & cold-disk legs in parallel (no serial front/tail stalls!)
        fut_cal = _IO_POOL.submit(_get_calibration)
        fut_live = _IO_POOL.submit(fetch_single_stock_live, sym)
        fut_prof = _IO_POOL.submit(_get_cached_profile, market, sym, known_asset, force_refresh)
        fut_bench = _IO_POOL.submit(_get_cached_series, bench_sym, False)
        fut_macro = _IO_POOL.submit(_get_cached_macro_snapshot, market, False)
        fut_news = _IO_POOL.submit(_get_cached_news, market, sym, known_name, force_refresh)
        fut_ext = _IO_POOL.submit(fetch_us_extended_quote, sym, None, force=force_refresh) if market == "US" else None
        fut_rot = _IO_POOL.submit(fetch_us_session_rotation, force=False) if market == "US" else None
        fut_us_val = (
            _IO_POOL.submit(fetch_us_equity_valuation_one, sym, force=force_refresh)
            if (market == "US" and known_asset == "equity" and not os.environ.get("PYTEST_CURRENT_TEST"))
            else None
        )
        fut_sec = (
            _IO_POOL.submit(_get_cached_series, known_etf_proxy, False)
            if (known_etf_proxy and known_etf_proxy != bench_sym)
            else None
        )

        market, sym, df_1d, df_1h, meta = fut_live.result()
        if df_1d is None or len(df_1d) < 60:
            return sanitize_json(
                {
                    "ok": False,
                    "symbol": sym,
                    "market": market,
                    "error": f"未能获取到足够的 {sym} 历史行情（需至少 60 个交易日），请核对代码是否正确。",
                }
            )

        profile = dict(fut_prof.result())
        # Fill CN valuation fields directly from Tencent live spot (zero extra HTTP latency!)
        if market == "CN" and isinstance(meta.get("cn_spot_valuation"), dict):
            cv = meta["cn_spot_valuation"]
            tcap = _safe_float(cv.get("total_cap_yi"))
            if tcap:
                profile["market_cap"] = round(tcap * 1e8, 0)
            profile["trailing_pe"] = _safe_float(cv.get("pe_ttm"), 2)
            profile["forward_pe"] = _safe_float(cv.get("pe_dyn"), 2)
            profile["price_to_book"] = _safe_float(cv.get("pb"), 2)
            profile["turnover_pct"] = _safe_float(cv.get("turnover_pct"), 2)
            profile["week52_high"] = _safe_float(cv.get("week52_high"), 3)
            profile["week52_low"] = _safe_float(cv.get("week52_low"), 3)
            profile["sector"] = meta.get("cluster")
            if profile["market_cap"] or profile["trailing_pe"] or profile["week52_high"]:
                profile["status"] = "OK"

        bench_df = fut_bench.result()
        macro_info = fut_macro.result()
        news_pack = fut_news.result()
        ext_quote = fut_ext.result() if fut_ext is not None else {"available": False, "market": market}

        cluster = meta.get("cluster", f"{market}_OTHER")
        if market == "US" and cluster == "US_OTHER" and known.get("cluster") and known.get("cluster") != "US_OTHER":
            cluster = str(known["cluster"])
        if market == "US" and cluster == "US_OTHER" and profile.get("sector"):
            cluster = SECTOR_TO_US_CLUSTER.get(str(profile["sector"]), "US_OTHER")
        if market == "US" and (not meta.get("name") or str(meta.get("name")).upper() == sym) and known.get("name"):
            meta["name"] = known["name"]
        cluster = normalize_symbol_cluster(
            market,
            sym,
            cluster,
            name=str(meta.get("name") or known_name),
            sector=str(profile.get("sector") or ""),
            industry=str(profile.get("industry") or ""),
        )
        meta["cluster"] = cluster

        etf_proxy = etf_map.get(cluster) or fallback_etf_map.get(cluster)
        rrg = {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL", "proxy_etf": etf_proxy or bench_sym}
        if etf_proxy and etf_proxy != bench_sym and bench_df is not None and not bench_df.empty:
            if fut_sec is not None and etf_proxy == known_etf_proxy:
                sec_df = fut_sec.result()
            else:
                sec_df = _get_cached_series(etf_proxy, force=False)
            if (sec_df is None or sec_df.empty) and cluster in fallback_etf_map:
                fb_etf = fallback_etf_map[cluster]
                sec_df = _get_cached_series(fb_etf, force=False)
                if sec_df is not None and not sec_df.empty:
                    etf_proxy = fb_etf
            if sec_df is not None and not sec_df.empty:
                rrg_calc = compute_rrg_quadrant(
                    sec_df.set_index("date_str")["close"],
                    bench_df.set_index("date_str")["close"],
                )
                rrg = {**rrg_calc, "proxy_etf": etf_proxy}

        b_bbi, b_ma50, b_src, hyg_ok = _read_latest_market_context(market)
        if market == "US" and hyg_ok is not None and "hyg_ief_above_ma50" not in macro_info:
            macro_info = {**macro_info, "hyg_ief_above_ma50": hyg_ok}

        allow_net_single = bool(allow_network and not os.environ.get("PYTEST_CURRENT_TEST"))
        cn_crowd_pct_single: float | None = None
        cn_ev_single: dict[str, Any] | None = None
        cn_report_map_single: dict[str, str] = {}
        eval_bench_df = bench_df
        if market == "CN":
            # Inherit cached CN native weather & sector crowding from latest CN scan/cache for single-source parity
            merged_cn_macro = dict(macro_info or {})
            try:
                latest_cn_p = APP_ROOT / "data" / "daily_picks" / "latest_CN.json"
                if latest_cn_p.is_file():
                    raw_cn_s = json.loads(latest_cn_p.read_text(encoding="utf-8"))
                    snap_d_s = str(raw_cn_s.get("date") or "")[:10]
                    snap_fresh = False
                    if snap_d_s:
                        try:
                            age_days = (datetime.now(TZ_CN).date() - datetime.strptime(snap_d_s, "%Y-%m-%d").date()).days
                            snap_fresh = age_days <= 12
                        except ValueError:
                            snap_fresh = False
                    if snap_fresh:
                        reg_det_s = ((raw_cn_s.get("regime") or {}).get("details") or {})
                        for mk in (
                            "cn_amt_ratio",
                            "cn_total_turnover_yi",
                            "cn_dominant_style",
                            "cn_style_above_bbi_count",
                            "cn_style_above_ma20_count",
                            "cn_style_total",
                            "cn_style_scores",
                            "cn_sentiment",
                            "cn_bond_gold_risk_off",
                        ):
                            if mk not in merged_cn_macro and reg_det_s.get(mk) is not None:
                                merged_cn_macro[mk] = reg_det_s[mk]
                        cm = raw_cn_s.get("cn_sector_crowding") or {}
                        if isinstance(cm, dict) and isinstance(cm.get(cluster), dict):
                            cn_crowd_pct_single = _safe_float(cm[cluster].get("crowding_pct"))
            except Exception:
                pass
            cached_w = load_cached_cn_weather()
            if cached_w.get("available"):
                if cached_w.get("cn_total_turnover_yi") is not None:
                    merged_cn_macro["cn_total_turnover_yi"] = cached_w["cn_total_turnover_yi"]
                if cached_w.get("cn_sentiment"):
                    merged_cn_macro["cn_sentiment"] = cached_w["cn_sentiment"]
            l0_cached = get_cached_cn_l0_thermometer() if os.environ.get("SCOUT_NO_CACHE_WRITE") != "1" else None
            if isinstance(l0_cached, dict) and l0_cached.get("available"):
                base_s_single = dict(merged_cn_macro.get("cn_sentiment") or {}) if isinstance(merged_cn_macro.get("cn_sentiment"), dict) else {}
                merged_s_single = {
                    **base_s_single,
                    **{k: v for k, v in l0_cached.items() if k != "sector_crowding_map" and v is not None},
                }
                if base_s_single.get("prev_zt_avg_chg_pct") is not None:
                    merged_s_single["prev_zt_avg_chg_pct"] = base_s_single["prev_zt_avg_chg_pct"]
                merged_cn_macro["cn_sentiment"] = merged_s_single
                merged_cn_macro["cn_sentiment_crowded"] = bool(merged_s_single.get("sentiment_crowded"))
                l0_cm = l0_cached.get("sector_crowding_map")
                if cn_crowd_pct_single is None and isinstance(l0_cm, dict) and isinstance(l0_cm.get(cluster), dict):
                    cn_crowd_pct_single = _safe_float(l0_cm[cluster].get("crowding_pct"))
            macro_info = merged_cn_macro
            if meta.get("asset_class", "equity") == "equity":
                sb_sym = resolve_cn_style_benchmark(sym, cluster)
                if sb_sym != bench_sym:
                    sb_df = _get_cached_series(sb_sym, force=False)
                    if sb_df is not None and len(sb_df) >= 60:
                        eval_bench_df = sb_df
                if allow_net_single:
                    try:
                        ev_b = fetch_cn_event_risk_batch([sym], include_notices_and_vwap=True, max_workers=2)
                        cn_ev_single = ev_b.get(sym.upper())
                    except Exception:
                        cn_ev_single = None
                cn_report_map_single = fetch_cn_periodic_report_schedule_map(
                    ref_date=now_dt,
                    allow_network=allow_net_single,
                )

        regime_info = assess_market_regime(market, bench_df, b_bbi, b_ma50, macro_info=macro_info)
        regime_info["breadth_source"] = b_src
        signal_as_of_date = str(df_1d["date_str"].iloc[-1])[:10] if ("date_str" in df_1d.columns and len(df_1d) > 0) else None
        is_intraday_live_bar = bool(sess_live["is_intraday"] and signal_as_of_date == sess_live["trade_date"])
        regime_info["is_intraday_bar"] = is_intraday_live_bar
        calibration = fut_cal.result()
        fund = _get_symbol_fund_snapshot(market, sym, as_of_date=signal_as_of_date)
        # Merge real-time yfinance fallback fundamentals & fresher earnings date for US equities
        if market == "US" and meta.get("asset_class", "equity") != "etf":
            live_f = profile.get("live_fundamentals") or {}
            if not fund.get("available") and live_f.get("available"):
                fund = dict(live_f)
            elif fund.get("available") and live_f:
                fund.setdefault("source", "PIT_SEC")
                for k in ("gross_margin", "operating_margin", "fcf_yield", "total_cash", "total_debt"):
                    if fund.get(k) is None and live_f.get(k) is not None:
                        fund[k] = live_f[k]
                # Use fresher earnings date & surprise if live feed is newer than static PIT table
                live_ed = live_f.get("last_earnings_date")
                pit_ed = fund.get("last_earnings_date")
                if live_ed and (not pit_ed or str(live_ed) > str(pit_ed)):
                    fund["last_earnings_date"] = live_ed
                    if live_f.get("last_surprise_pct") is not None:
                        fund["last_surprise_pct"] = live_f["last_surprise_pct"]
                    if live_f.get("consec_eps_beat"):
                        fund["consec_eps_beat"] = True

        event_calendar = {
            "next_earnings_date": profile.get("next_earnings_date"),
            "days_to_earnings": profile.get("days_to_earnings"),
        }

        diag = evaluate_stock_fusion(
            market=market,
            symbol=sym,
            name=meta.get("name", sym),
            asset_class=meta.get("asset_class", "equity"),
            cluster=cluster,
            df_1d=df_1d,
            bench_df=eval_bench_df,
            rrg=rrg,
            fund=fund,
            regime_info=regime_info,
            df_1h=df_1h,
            calibration=calibration,
            leveraged=bool(meta.get("leveraged", False)),
            event_calendar=event_calendar,
        )
        diag["data_source"] = meta.get("data_source", "LOCAL")
        diag["regime"] = regime_info
        diag["is_watchlist"] = bool(meta.get("is_watchlist", False))
        if market == "CN":
            if cn_crowd_pct_single is not None:
                diag["sector_crowding_pct"] = cn_crowd_pct_single
                if cn_crowd_pct_single >= 85.0:
                    cw = f"所属板块成交拥挤度达 {cn_crowd_pct_single:.0f}% 分位(警惕轮动见顶)"
                    diag["all_warnings"] = [cw] + list(diag.get("all_warnings") or [])
                    diag["weakest_link"] = diag["all_warnings"][0]
            if cn_ev_single:
                diag["cn_event_risk"] = cn_ev_single
                ev_warns = list(cn_ev_single.get("severe_reasons") or []) + list(cn_ev_single.get("warn_reasons") or [])
                if ev_warns:
                    diag["all_warnings"] = ev_warns + list(diag.get("all_warnings") or [])
                    diag["weakest_link"] = diag["all_warnings"][0]
            if allow_net_single:
                if meta.get("asset_class", "equity") == "equity":
                    try:
                        nt_h = fetch_cn_stock_national_team_holders(sym, force=False)
                        if nt_h.get("available"):
                            diag["cn_national_team_holders"] = nt_h
                    except Exception:
                        pass
                elif sym.upper() in NT_ETF_BY_SYMBOL:
                    try:
                        nt_ov = load_cached_national_team_overview()
                        if nt_ov.get("available"):
                            etf_hit = next(
                                (r for r in (nt_ov.get("etf_table") or []) if str(r.get("symbol") or "").upper() == sym.upper()),
                                None,
                            )
                            if etf_hit:
                                diag["cn_national_team_etf"] = {
                                    **etf_hit,
                                    "etf_latest_date": nt_ov.get("etf_latest_date"),
                                    "regime_label_cn": (nt_ov.get("market_env") or {}).get("regime_label_cn"),
                                }
                    except Exception:
                        pass

        # Attach human-readable playbook labels
        for p in diag["playbooks"]:
            p["label"] = PLAYBOOK_LABELS.get(p["id"], p["id"])

        # Re-anchor US extended-hours / overnight quote to canonical daily close & run Execution Guard
        px = float(diag["trade_plan"]["price"])
        if market == "US" and ext_quote.get("available") and px > 0:
            ext_px = float(ext_quote["price"])
            ext_quote["ref_close"] = round(px, 4)
            ext_quote["chg"] = round(ext_px - px, 4)
            ext_quote["chg_pct"] = round((ext_px / px - 1.0) * 100.0, 2)
        ext_guard = (
            evaluate_extended_guard(
                ext_quote,
                diag["trade_plan"],
                diag["action"],
                leveraged=bool(meta.get("leveraged", False)),
            )
            if market == "US"
            else {"active": False, "code": "CN_REGULAR_ONLY", "severity": "neutral", "label": "", "action_override": None, "summary": "", "warnings": []}
        )
        if ext_guard.get("active") and ext_quote.get("is_live_extended_now"):
            if ext_guard.get("action_override") and ext_guard["action_override"] != diag["action"]:
                diag["regular_action"] = diag["action"]
                diag["action"] = ext_guard["action_override"]
                diag["action_label"] = ACTION_LABELS.get(diag["action"], diag["action"])
            if ext_guard.get("warnings"):
                diag["all_warnings"] = list(ext_guard["warnings"]) + list(diag.get("all_warnings") or [])
                diag["weakest_link"] = diag["all_warnings"][0]

        chart_pack = _compute_chart_payload(df_1d, bench_df, lookback=90)

        # Compute AVWAP percentage deviations for Capital Flow panel
        av = diag["avwaps"]
        avwap_devs = {}
        for k in ("avwap_low60", "avwap_high60", "avwap_event"):
            v = av.get(k)
            avwap_devs[k] = round((px / float(v) - 1.0) * 100.0, 2) if (v and float(v) > 0 and px) else None

        # Fused Trading-Desk Mainline, Valuation Cushion, Five-Pillar Conviction & Position Role
        us_hist_val = fut_us_val.result() if fut_us_val is not None else None
        if us_hist_val and us_hist_val.get("forward_pe") and not profile.get("forward_pe"):
            profile["forward_pe"] = us_hist_val["forward_pe"]
        if us_hist_val and us_hist_val.get("reference_forward_pe"):
            profile["reference_forward_pe"] = us_hist_val["reference_forward_pe"]
            profile["forward_pe_discount_pct"] = us_hist_val.get("forward_pe_discount_pct")

        ml_id, ml_full_title = resolve_symbol_mainline(
            market,
            sym,
            cluster,
            name=str(meta.get("name") or known_name),
            sector=str(profile.get("sector") or ""),
            industry=str(profile.get("industry") or ""),
        )
        ml_snap = _read_latest_mainline_score(market, ml_id) or {"id": ml_id, "title": ml_full_title.split(" ", 1)[-1], "score": 60}
        ml_score = int(ml_snap.get("score") or 60)
        live_rot = fut_rot.result() if fut_rot is not None else _read_latest_session_rotation("CN")
        theme_ctx = lookup_symbol_theme_context(market, sym, live_rot)

        cn_cluster_pe_map = load_cn_cluster_pe_cache() if market == "CN" else {}
        setup_val = build_setup_valuation(
            market,
            diag,
            us_val=us_hist_val,
            cn_spot_val=meta.get("cn_spot_valuation"),
            cn_cluster_pe=cn_cluster_pe_map.get(cluster) if market == "CN" else None,
            profile=profile,
        )
        effective_ext_guard = ext_guard if ext_quote.get("is_live_extended_now") else {
            "active": False,
            "code": "NOT_LIVE_EXTENDED",
            "severity": "neutral",
            "label": "",
            "action_override": None,
            "summary": "",
            "warnings": [],
        }
        track_single = classify_asset_track(sym, market, meta)
        is_etf_flag = bool(track_single["is_etf"])
        meta["asset_class"] = track_single["asset_class"]
        diag["asset_class"] = track_single["asset_class"]
        diag["asset_track"] = track_single["asset_track"]
        diag["is_etf"] = is_etf_flag
        diag["is_intraday_t0"] = bool(track_single["is_intraday_t0"])
        diag["etf_settlement_label"] = str(track_single["etf_settlement_label"])
        if market == "CN" and isinstance(meta.get("cn_spot_valuation"), dict):
            diag["cn_spot_valuation"] = meta["cn_spot_valuation"]

        # 1. Populate liquidity/visibility metrics + today's snapshot cross-sectional ranks BEFORE pod & dual-track!
        vis_single_map = compute_liquidity_visibility_metrics(market, [diag], frames={sym: df_1d})
        vm_s = vis_single_map.get(sym.upper())
        if isinstance(vm_s, dict):
            diag["visibility"] = vm_s
            diag["visibility_tier"] = vm_s.get("visibility_tier")
            diag["visibility_boost"] = vm_s.get("visibility_boost")
            diag["liquidity_pct_rank"] = vm_s.get("liquidity_pct_rank")
            diag["track_a_liquidity_ok"] = vm_s.get("track_a_liquidity_ok")
            diag["avg_amount_20d_yi"] = vm_s.get("avg_amount_20d_yi")
            diag["avg_dollar_vol_20d_m"] = vm_s.get("avg_dollar_vol_20d_m")

        snap_ssot_for_pod = _read_snapshot_pick_ssot(market, sym, as_of_date=signal_as_of_date)
        if isinstance(snap_ssot_for_pod, dict):
            for _rk in (
                "full_universe_rs_pct_rank",
                "rs_pct_rank",
                "liquidity_pct_rank",
                "track_a_liquidity_ok",
                "visibility",
                "visibility_tier",
                "visibility_boost",
                "avg_amount_20d_yi",
                "avg_dollar_vol_20d_m",
            ):
                if snap_ssot_for_pod.get(_rk) is not None:
                    diag[_rk] = snap_ssot_for_pod[_rk]

        # 2. Compute OSR metrics BEFORE pod & dual-track so high-OSR rules match `picks_engine.py` 1-to-1!
        osr_single = compute_overhead_supply_metrics(df_1d, is_etf=is_etf_flag)
        diag["osr"] = osr_single["osr"]
        diag["osr_vol_thrust"] = osr_single["vol_thrust"]
        diag["overhead_supply_veto"] = bool(osr_single["overhead_veto"])

        macro_budget_pct, _, macro_budget_lbl = compute_macro_risk_budget(regime_info)
        snap_reg_state = _read_snapshot_regime_state(market, as_of_date=signal_as_of_date)
        reg_state_single = (
            snap_reg_state
            if snap_reg_state in {"RISK_ON", "NEUTRAL", "RISK_OFF"}
            else (
                "RISK_ON"
                if str(regime_info.get("regime") or "").upper() == "RISK_ON"
                else ("RISK_OFF" if str(regime_info.get("regime") or "").upper() == "DEFENSIVE" else "NEUTRAL")
            )
        )
        reg_det_single = regime_info.get("details") if isinstance(regime_info.get("details"), dict) else {}
        sent_single_obj = reg_det_single.get("cn_sentiment") if isinstance(reg_det_single.get("cn_sentiment"), dict) else {}
        single_sentiment_crowded = bool(
            market == "CN"
            and (
                reg_det_single.get("cn_sentiment_crowded")
                or macro_info.get("cn_sentiment_crowded")
                or sent_single_obj.get("sentiment_crowded")
            )
        )
        if single_sentiment_crowded:
            reg_det_single["cn_sentiment_crowded"] = True
        single_sentiment_freeze = bool(
            market == "CN"
            and (
                reg_det_single.get("cn_sentiment_freeze")
                or sent_single_obj.get("sentiment_freeze")
                or str(sent_single_obj.get("sentiment_level") or "").upper() == "FREEZE"
            )
        )
        if single_sentiment_freeze:
            reg_state_single = "RISK_OFF"
        single_sentiment_lvl = str(
            sent_single_obj.get("sentiment_level")
            or ("FREEZE" if single_sentiment_freeze else ("OVERHEAT" if single_sentiment_crowded else "NEUTRAL"))
        ).upper()

        diag["valuation"] = setup_val
        us_earn_map_single: dict[str, dict[str, Any]] = {}
        if market == "US" and not is_etf_flag:
            us_earn_map_single = fetch_us_earnings_window_map(
                [sym],
                ref_date=now_dt,
                allow_network=allow_net_single,
                us_val_map=({sym.upper(): us_hist_val} if isinstance(us_hist_val, dict) else None),
            )
            cal_hit_s = us_earn_map_single.get(sym.upper())
            if isinstance(cal_hit_s, dict) and cal_hit_s.get("earnings_date"):
                ev_s_cur = dict(diag.get("event_risk") or {})
                td_s = cal_hit_s.get("td_delta")
                ev_s_cur.update(
                    {
                        "next_earnings_date": str(cal_hit_s["earnings_date"])[:10],
                        "td_to_earnings": td_s,
                        "imminent_earnings": bool(td_s is not None and 0 <= int(td_s) <= 4),
                        "source": str(cal_hit_s.get("source") or "NASDAQ_PUBLIC_CAL"),
                    }
                )
                if ev_s_cur.get("days_to_earnings") is None and td_s is not None:
                    ev_s_cur["days_to_earnings"] = int(td_s)
                diag["event_risk"] = ev_s_cur
        diag["event_gate"] = evaluate_event_risk_gate(
            diag,
            market=market,
            ref_date=now_dt,
            us_earnings_map=us_earn_map_single,
            cn_report_map=cn_report_map_single,
        )
        pod_hit_single = evaluate_and_attach_pod_contract(
            diag,
            df_1d,
            market=market,
            sentiment_crowded=single_sentiment_crowded,
            benchmark_df=bench_df,
            regime_state=reg_state_single,
            sentiment_level=single_sentiment_lvl,
            sentiment_freeze=single_sentiment_freeze,
        )
        if pod_hit_single is not None and diag.get("overhead_supply_veto") and pod_hit_single.track == "OFFENSIVE":
            diag.pop("strategy_pod", None)
            qs_rm = diag.get("quant_signals")
            if isinstance(qs_rm, dict):
                for _pk_rm in ("pod_id", "pod_ids", "tactical_tag", "pod_in_buy_zone"):
                    qs_rm.pop(_pk_rm, None)
            pod_hit_single = None
        if (
            diag.get("strategy_pod") is None
            and not diag.get("overhead_supply_veto")
            and isinstance(snap_ssot_for_pod, dict)
            and isinstance(snap_ssot_for_pod.get("strategy_pod"), dict)
        ):
            diag["strategy_pod"] = json.loads(json.dumps(snap_ssot_for_pod["strategy_pod"]))
        if isinstance(diag.get("strategy_pod"), dict):
            pids_s = set(diag["strategy_pod"].get("pod_ids") or ([diag["strategy_pod"].get("pod_id")] if diag["strategy_pod"].get("pod_id") else []))
            if pids_s & {"CN_FREEZE_SURVIVOR", "US_CONNORS_MR"}:
                diag["freeze_survivor_active"] = True

        # 3. Align EOD static structural anchors (`stop_loss`, `ideal_buy_low~high`) with today's official snapshot
        #    so List card & Detail modal never drift by 1 cent (`26.86` vs `26.87`) due to frame-tail length differences!
        if isinstance(snap_ssot_for_pod, dict) and isinstance(snap_ssot_for_pod.get("trade_plan"), dict):
            snap_tp = snap_ssot_for_pod["trade_plan"]
            for _tp_k in (
                "ideal_buy_low",
                "ideal_buy_high",
                "buy_zone_anchor_label",
                "stop_loss",
                "stop_loss_anchor_label",
                "structural_stop_loss",
                "structural_stop_anchor_label",
                "stop_width_pct",
                "target_1",
                "target_1_label",
                "target_2",
                "target_2_label",
                "breakout_trigger",
                "chase_redline",
                "chase_limit",
            ):
                if snap_tp.get(_tp_k) is not None:
                    diag["trade_plan"][_tp_k] = snap_tp[_tp_k]
            sl_sync = _safe_float(diag["trade_plan"].get("stop_loss"))
            if sl_sync is not None and px > 0:
                diag["trade_plan"]["stop_pct_from_now"] = round(max(0.0, (px - sl_sync) / px * 100.0), 2)

        reconcile_pod_exit_with_trade_plan(diag, market)

        category, _ = classify_setup_category(diag, setup_val, ext_quote=ext_quote, ext_guard=effective_ext_guard)
        from backend.conviction_engine import compute_net_reward_risk_detail

        tp_d = diag["trade_plan"]
        ov_pct_d = 0.0 if is_etf_flag else round(float((diag.get("volume_profile") or {}).get("overhead_supply_pct") or 0.0) * 100.0, 1)
        buy_mid_d = 0.5 * (float(tp_d.get("ideal_buy_low") or px) + float(tp_d.get("ideal_buy_high") or px))
        rr_pack = compute_resistance_aware_rr(
            market,
            current_price=px,
            buy_zone_mid=buy_mid_d,
            stop_loss=float(tp_d.get("stop_loss") or 0.0),
            target_1=float(tp_d.get("target_1") or 0.0),
            target_2=float(tp_d.get("target_2") or 0.0),
            overhang_90d_pct=ov_pct_d,
            is_etf=is_etf_flag,
        )
        net_rr = rr_pack["effective_rr"] if rr_pack["effective_rr"] is not None else rr_pack["net_rr_market"]
        diag["net_rr_pullback"] = rr_pack["net_rr_pullback"]
        cost_bps = float(rr_pack["est_cost_bps"])
        rr_missing_reason = rr_pack["missing_reason"]

        dual_track_single = evaluate_dual_track_profile(
            {**diag, "valuation": setup_val, "category": category, "mainline_score": ml_score},
            market=market,
            regime_state=reg_state_single,  # type: ignore[arg-type]
            rs_pct_rank=diag.get("full_universe_rs_pct_rank") or diag.get("rs_pct_rank"),
        )
        if isinstance(snap_ssot_for_pod, dict):
            snap_trk = str(snap_ssot_for_pod.get("signal_track") or "").strip().upper()
            snap_trk_lbl = str(snap_ssot_for_pod.get("signal_track_label") or "").strip()
            if snap_trk in {"RIGHT_SIDE_LEADER", "PULLBACK_DIP", "DEFENSIVE_HEDGE", "TURNAROUND_WATCH"}:
                if not (snap_trk == "RIGHT_SIDE_LEADER" and not dual_track_single.get("track_a_eligible")):
                    dual_track_single = {
                        **dual_track_single,
                        "assigned_track": snap_trk,
                        "assigned_track_label": snap_trk_lbl or dual_track_single["assigned_track_label"],
                    }
        diag["dual_track"] = dual_track_single
        diag["signal_track"] = dual_track_single["assigned_track"]
        diag["signal_track_label"] = dual_track_single["assigned_track_label"]
        conv_score, conv_tier, conv_label, pillars = compute_five_pillar_conviction(
            market,
            diag,
            category=category,
            valuation=setup_val,
            net_rr=net_rr,
            macro_budget_pct=macro_budget_pct,
            mainline_score=ml_score,
            ext_guard=effective_ext_guard,
            theme_ctx=theme_ctx,
            rr_missing_reason=rr_missing_reason,
            signal_track=dual_track_single["assigned_track"],
            regime_state=reg_state_single,
            now_dt=now_dt,
        )
        val_tag, val_score = build_valuation_tag_and_score(market, diag, setup_val, category, ext_quote=ext_quote)
        # Reconcile action BEFORE computing position guide so WAIT_PULLBACK / AVOID_EXIT overrides apply to sizing
        overheat_flag = is_overheat_gated(diag, effective_ext_guard)
        supply_fade_flag = is_supply_fade_gated(diag)
        sharp_drop_flag = is_sharp_drop_gated(diag)
        single_day_chase_flag = is_single_day_chase_gated(diag, market)
        multi_day_chase_flag = is_multi_day_chase_gated(diag, market)
        tactical_pb_wait_single = bool(
            single_day_chase_flag
            and not multi_day_chase_flag
            and is_tactical_pullback_reclaim_wait(diag, market, net_rr=net_rr)
        )
        cn_ev_severe_flag, _ = is_cn_event_severe_gated(diag)
        cn_tail_spike_flag = is_cn_tail_spike_gated(diag)
        ev_g_s = diag.get("event_gate") if isinstance(diag.get("event_gate"), dict) else {}
        imminent_2d = bool(
            (market == "US" and ev_g_s.get("gate_action") == "HARD_VETO")
            or is_imminent_earnings_gate(diag.get("event_risk"), max_days=2)
        )
        if ev_g_s.get("gate_action") == "HARD_VETO" and ev_g_s.get("lock_d_tier"):
            category = "avoid"
            conv_tier = "D"
            conv_score = min(int(conv_score), 35)
        diag["action"] = reconcile_action_with_conviction(
            diag["action"],
            conv_tier=conv_tier,
            category=category,
            price=px,
            ideal_buy_high=float(diag["trade_plan"]["ideal_buy_high"]),
            veto=diag.get("veto"),
            overheat=overheat_flag,
            supply_fade=supply_fade_flag,
            imminent_2d=imminent_2d,
            sharp_drop=sharp_drop_flag,
            single_day_chase=single_day_chase_flag,
            multi_day_chase=multi_day_chase_flag,
            tail_spike=cn_tail_spike_flag,
            cn_ev_severe=cn_ev_severe_flag,
            net_rr=net_rr,
            pos_pct=None,
            tactical_pullback_wait=tactical_pb_wait_single,
        )
        pos_pct, pos_label, pos_tone = compute_single_stock_position_guide(
            market,
            diag,
            category=category,
            conviction_tier=conv_tier,
            conviction_score=conv_score,
            valuation_score=val_score,
            net_rr=net_rr,
            macro_budget_pct=macro_budget_pct,
        )
        # Final pass with resolved pos_pct (ensures pos_pct==0 never leaves action=BUY_NOW)
        # Inherit portfolio campaign_max_pct from today's official snapshot when available (List/Detail SSOT parity!)
        snap_ssot = _read_snapshot_pick_ssot(market, sym, as_of_date=signal_as_of_date)
        if snap_ssot is not None and snap_ssot.get("campaign_max_pct") is not None:
            pos_pct = float(snap_ssot["campaign_max_pct"])
            if snap_ssot.get("position_label"):
                pos_label = str(snap_ssot["position_label"])
            if snap_ssot.get("position_tone"):
                pos_tone = str(snap_ssot["position_tone"])
        diag["action"] = reconcile_action_with_conviction(
            diag["action"],
            conv_tier=conv_tier,
            category=category,
            price=px,
            ideal_buy_high=float(diag["trade_plan"]["ideal_buy_high"]),
            veto=diag.get("veto"),
            overheat=overheat_flag,
            supply_fade=supply_fade_flag,
            imminent_2d=imminent_2d,
            sharp_drop=sharp_drop_flag,
            single_day_chase=single_day_chase_flag,
            multi_day_chase=multi_day_chase_flag,
            tail_spike=cn_tail_spike_flag,
            cn_ev_severe=cn_ev_severe_flag,
            net_rr=net_rr,
            pos_pct=pos_pct,
            tactical_pullback_wait=tactical_pb_wait_single,
        )
        diag["action_label"] = ACTION_LABELS.get(diag["action"], diag["action"])
        # Harmonize conviction_label against final action (never co-render WAIT_PULLBACK + 真金白银击球!)
        act_for_lbl = "BREAKOUT_ACTION" if diag["action"] == "BUY_BREAKOUT" else ("IN_BUY_ZONE" if diag["action"] == "BUY_NOW" else diag["action"])
        conv_label = resolve_action_consistent_conviction_label(
            conv_tier,
            act_for_lbl,
            signal_track=str(dual_track_single["assigned_track"]),
        )
        # Reconcile extended_guard against finalized action/category/tier so AVOID_EXIT/NO_BUY/D-tier never display EXT_IN_BUY_ZONE
        if market == "US" and ext_quote and ext_quote.get("available"):
            ext_guard = evaluate_extended_guard(
                ext_quote,
                diag["trade_plan"],
                diag["action"],
                leveraged=bool(meta.get("leveraged", False)),
                category=category,
                conviction_tier=conv_tier,
            )
            diag["extended_guard"] = ext_guard
            if ext_quote.get("is_live_extended_now"):
                effective_ext_guard = ext_guard
        # Filter strictly relevant headlines so unrelated market flash news never pollutes buyer thesis
        top_headline = ""
        nm_for_news = str(meta.get("name") or sym)
        for cand_n in (news_pack.get("items") or [])[:6]:
            t_n = str(cand_n.get("title") or "")
            s_n = str(cand_n.get("summary") or "")
            if t_n and is_headline_relevant(sym, nm_for_news, t_n, s_n):
                top_headline = f"[{cand_n.get('tag', '快讯')}] {t_n}"
                break
        catalyst_note, entry_zone, action_plan = build_buyer_catalyst_and_plan(
            market,
            diag,
            category=category,
            tier=conv_tier,
            mainline_info=ml_snap,
            valuation=setup_val,
            valuation_tag=val_tag,
            net_rr=net_rr,
            ext_quote=ext_quote,
            top_news_title=top_headline,
            theme_ctx=theme_ctx,
            rr_missing_reason=rr_missing_reason,
            now_dt=now_dt,
        )

        diag["market_session"] = sess_live
        diag["is_intraday_bar"] = bool(sess_live["is_intraday"] and signal_as_of_date == sess_live["trade_date"])
        diag["mainline"] = ml_id
        diag["mainline_title"] = ml_full_title
        diag["mainline_score"] = ml_score
        diag["theme_rotation"] = theme_ctx
        diag["high_vol_speculative"] = bool(sym in HIGH_VOL_SPECULATIVE_SYMBOLS)
        diag["category"] = category
        diag["category_label"] = CATEGORY_LABELS[category]
        diag["conviction_score"] = conv_score
        diag["conviction_tier"] = conv_tier
        diag["conviction_label"] = conv_label
        diag["conviction_cn"] = conv_label
        diag["conviction"] = "HIGH" if conv_tier == "A" else ("VETOED" if conv_tier == "D" else ("MEDIUM" if conv_tier == "B" else "LOW"))
        diag["pillars"] = pillars
        diag["setup_valuation"] = setup_val
        diag["valuation_tag"] = val_tag
        diag["valuation_score"] = val_score
        diag["net_reward_risk"] = net_rr
        diag["est_cost_bps"] = cost_bps
        diag["rr_missing_reason"] = rr_missing_reason
        diag["macro_budget_pct"] = macro_budget_pct
        diag["macro_budget_label"] = macro_budget_lbl
        diag["position_pct"] = pos_pct
        diag["position_label"] = pos_label
        diag["position_tone"] = pos_tone
        diag["catalyst_note"] = catalyst_note
        diag["entry_zone"] = entry_zone
        diag["action_plan"] = action_plan

        from backend.conviction_engine import resolve_order_plan_entry

        plan_info = resolve_order_plan_entry(diag)
        plan_entry_px = plan_info.get("planned_entry")
        plan_entry_kind = str(plan_info.get("entry_basis") or "reference_price")
        plan_ok = bool(plan_info.get("valid", True))
        plan_violations = list(plan_info.get("violations") or [])
        eff_sizing_px = float(plan_entry_px) if (plan_entry_px and float(plan_entry_px) > 0) else px
        if not plan_ok and str(diag.get("action") or "").upper() in {"BUY_NOW", "BUY_BREAKOUT"}:
            diag["action"] = "WAIT_PULLBACK"
            diag["action_label"] = ACTION_LABELS.get(diag["action"], diag["action"])
            pos_pct = 0
            pos_label = "挂单结构待修正 (0%)"
            pos_tone = "slate"
            diag["position_pct"] = pos_pct
            diag["position_label"] = pos_label
            diag["position_tone"] = pos_tone

        from backend.conviction_engine import compute_aligned_account_sizing

        sizing = compute_aligned_account_sizing(
            market,
            px,
            float(diag["trade_plan"]["stop_loss"]),
            _load_runtime_equity(market),
            0.5,
            position_pct=float(pos_pct or 0.0),
            position_label=pos_label,
            atr_ratio=diag["indicators"].get("atr_ratio"),
            regime_mult=float(diag.get("regime_sizing_mult", 1.0)),
            leveraged=bool(meta.get("leveraged", False)),
            symbol=sym,
            asset_class=str(meta.get("asset_class") or "equity"),
            entry_price=eff_sizing_px,
            entry_basis=plan_entry_kind,
            plan_violations=list(plan_violations),
        )
        sizing["position_tone"] = pos_tone
        sizing["base_risk_pct"] = 0.5
        sizing["planned_entry"] = round(eff_sizing_px, 3)
        sizing["entry_kind"] = plan_entry_kind
        sizing["order_plan_valid"] = bool(plan_ok)
        sizing["order_plan_violations"] = list(plan_violations)
        if not plan_ok:
            sizing["shares"] = 0
            sizing["suggested_shares"] = 0
            sizing["exec_shares"] = 0
            sizing["notional"] = 0.0
            sizing["actual_risk"] = 0.0
        # Build canonical Backend SSOT DecisionPlan (100% shared schema with /api/picks list cards!)
        tp_ssot = diag["trade_plan"]
        dp_obj = build_decision_plan(
            symbol=sym,
            market=market,
            current_price=px,
            buy_zone_low=float(tp_ssot["ideal_buy_low"]),
            buy_zone_high=float(tp_ssot["ideal_buy_high"]),
            buy_zone_anchor_label=str(tp_ssot.get("buy_zone_anchor_label") or tp_ssot.get("support_1_label") or "日线结构买区"),
            breakout_pivot=float(tp_ssot.get("breakout_trigger") or px),
            chase_redline=float(tp_ssot.get("chase_redline") or tp_ssot.get("chase_limit") or px * 1.08),
            stop_loss_price=float(tp_ssot["stop_loss"]),
            stop_loss_anchor_label=str(tp_ssot.get("stop_loss_anchor_label") or "日线结构止损"),
            target_1=float(tp_ssot["target_1"]),
            target_1_label=str(tp_ssot.get("target_1_label") or "T1"),
            target_2=float(tp_ssot["target_2"]),
            target_2_label=str(tp_ssot.get("target_2_label") or "T2"),
            conviction_score=int(conv_score),
            conviction_tier=str(conv_tier),
            signal_track=str(dual_track_single["assigned_track"]),
            signal_track_label=str(dual_track_single["assigned_track_label"]),
            overhang_90d_pct=ov_pct_d,
            campaign_max_pct=float(pos_pct or 0.0),
            equity=_load_runtime_equity(market),
            base_risk_pct=0.5,
            regime_mult=float(diag.get("regime_sizing_mult", 1.0)),
            atr_ratio=diag["indicators"].get("atr_ratio"),
            asset_class=str(meta.get("asset_class") or "equity"),
            leveraged=bool(meta.get("leveraged", False)),
            hard_veto=bool((diag.get("veto") or {}).get("blacklist_veto") or (diag.get("veto") or {}).get("ice_veto") or category == "avoid"),
            gated_wait=bool(
                overheat_flag
                or supply_fade_flag
                or sharp_drop_flag
                or (single_day_chase_flag and not tactical_pb_wait_single)
                or multi_day_chase_flag
                or cn_ev_severe_flag
                or cn_tail_spike_flag
                or imminent_2d
            ),
            force_wait_pullback=tactical_pb_wait_single,
            breakout_vol_ok=bool(diag["action"] == "BUY_BREAKOUT"),
            is_intraday=is_intraday_live_bar,
            extra_resistance_notes=list(diag.get("core_resistance_notes") or []),
            pillars=pillars,
            now_dt=now_dt,
            sizing_override=sizing,
        )
        dp_dict = dp_obj.to_dict()
        diag["decision_plan"] = dp_dict
        diag["zone_status"] = dp_dict.get("zone_status", "UNKNOWN")
        diag["action_state"] = dp_dict["action_state"]
        diag["action_state_label"] = dp_dict["action_state_label"]
        diag["conviction_label"] = dp_dict["conviction_label"]
        diag["raw_total_score"] = int(dp_dict.get("raw_total_score", conv_score))
        diag["min_lot_risk_pct"] = float(dp_dict.get("min_lot_risk_pct", sizing.get("min_lot_risk_pct", 0.0)))
        diag["net_rr_market"] = dp_dict["net_rr_market"]
        diag["net_rr_market_t1"] = dp_dict["net_rr_market_t1"]
        diag["net_rr_pullback"] = dp_dict["net_rr_pullback"]
        diag["effective_rr"] = dp_dict["effective_rr"]
        diag["campaign_max_pct"] = float(sizing.get("campaign_max_pct", pos_pct or 0.0))
        diag["tranche_exec_pct"] = float(sizing.get("tranche_exec_pct", sizing.get("account_notional_pct", 0.0)))
        diag["exec_shares"] = int(sizing.get("exec_shares", sizing.get("shares", 0)))
        diag["invalidation_rule"] = dp_dict["invalidation_rule"]
        diag["core_resistance_notes"] = dp_dict["core_resistance_notes"]
        diag = apply_self_critique_gate(diag, ohlcv_df=df_1d, market=market)
        if isinstance(snap_ssot_for_pod, dict):
            snap_px = _safe_float((snap_ssot_for_pod.get("trade_plan") or {}).get("price"))
            same_px_band = bool(snap_px and px > 0 and abs(px / snap_px - 1.0) < 0.02)
            stale_osr_uncapped = bool(
                (diag.get("high_osr_tier_capped") and not snap_ssot_for_pod.get("high_osr_tier_capped"))
                or (diag.get("event_downgrade_tier_capped") and not snap_ssot_for_pod.get("event_downgrade_tier_capped"))
            )
            if (
                same_px_band
                and not stale_osr_uncapped
                and snap_ssot_for_pod.get("conviction_score") is not None
                and diag.get("critique_passed") is not False
            ):
                diag["conviction_score"] = int(snap_ssot_for_pod["conviction_score"])
                if snap_ssot_for_pod.get("conviction_tier"):
                    snap_t = str(snap_ssot_for_pod["conviction_tier"]).upper()
                    if diag.get("high_osr_tier_capped") and snap_t == "A":
                        snap_t = "B"
                    diag["conviction_tier"] = snap_t
                if isinstance(diag.get("decision_plan"), dict):
                    dp_sync = dict(diag["decision_plan"])
                    dp_sync["conviction_score"] = diag["conviction_score"]
                    dp_sync["conviction_tier"] = diag["conviction_tier"]
                    dp_sync["signal_track"] = diag.get("signal_track")
                    dp_sync["signal_track_label"] = diag.get("signal_track_label")
                    act_st_s = str(dp_sync.get("action_state") or "NO_BUY")
                    dp_sync["conviction_label"] = resolve_action_consistent_conviction_label(
                        str(diag["conviction_tier"]),
                        act_st_s,
                        signal_track=str(diag.get("signal_track") or ""),
                    )
                    diag["conviction_label"] = dp_sync["conviction_label"]
                    diag["conviction_cn"] = dp_sync["conviction_label"]
                    diag["decision_plan"] = dp_sync
        _integrate_strategy_pod_into_playbooks(diag)
        tp_ssot = diag["trade_plan"]
        tp_ssot["net_rr_market"] = dp_dict["net_rr_market"]
        tp_ssot["net_rr_pullback"] = dp_dict["net_rr_pullback"]
        tp_ssot["effective_rr"] = dp_dict["effective_rr"]
        # M09: Recompute exact round-trip friction & net R:R using planned entry, executable shares & ETF/stock distinction
        if int(sizing.get("shares") or 0) > 0:
            rr_exact = compute_net_reward_risk_detail(
                market,
                eff_sizing_px,
                diag["trade_plan"].get("stop_loss"),
                diag["trade_plan"].get("target_2"),
                shares=int(sizing["shares"]),
                is_etf=is_etf_flag,
            )
            diag["net_reward_risk"] = rr_exact["net_rr"]
            diag["est_cost_bps"] = rr_exact["est_cost_bps"]
            diag["est_roundtrip_cost"] = rr_exact["roundtrip_cost"]
            sizing["est_cost_bps"] = rr_exact["est_cost_bps"]
            sizing["est_roundtrip_cost"] = rr_exact["roundtrip_cost"]
        news_signal = _analyze_news_catalysts(
            news_pack,
            ret_1d_pct=float(diag["indicators"].get("ret_1d_pct") or 0.0),
            vol_ratio20=float(diag["indicators"].get("vol_ratio20") or 1.0),
            clv=float(diag["indicators"].get("clv") or 0.0),
        )
        reasoning = build_cio_reasoning(
            diag,
            profile,
            news_pack,
            chart_pack["extra_metrics"],
            sizing,
            ext_quote=ext_quote,
            ext_guard=ext_guard,
            news_signal=news_signal,
            now_dt=now_dt,
        )

        # Capital flow unified bundle
        ind = diag["indicators"]
        extra = chart_pack["extra_metrics"]
        capital_flow = {
            "cmf20": ind["cmf20"],
            "cmf_delta5": extra["cmf_delta5"],
            "ud_vol_ratio50": ind["ud_vol_ratio50"],
            "vr26": ind["vr"],
            "vol_ratio20": ind["vol_ratio20"],
            "amount_ma20": extra["amount_ma20"],
            "dist_days_10": extra["dist_days_10"],
            "overhead_supply_pct": round((diag["volume_profile"].get("overhead_supply_pct") or 0.0) * 100.0, 1),
            "avwap_devs": avwap_devs,
            "held_institutions_pct": profile.get("held_institutions_pct"),
            "held_insiders_pct": profile.get("held_insiders_pct"),
            "short_pct_float": profile.get("short_pct_float"),
            "short_ratio": profile.get("short_ratio"),
            "insider_trades": profile.get("insider_trades") or [],
        }

        payload = sanitize_json(
            {
                "ok": True,
                "generated_at": datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
                "diagnosis": diag,
                "extended_session": {
                    "quote": ext_quote,
                    "guard": ext_guard,
                },
                "profile": profile,
                "capital_flow": capital_flow,
                "news": news_pack,
                "chart": {
                    "bars": chart_pack["bars"],
                    "vp_bins": chart_pack["vp_bins"],
                },
                "extra_metrics": extra,
                "sizing": sizing,
                "reasoning": reasoning,
            }
        )

        with _CACHE_LOCK:
            if len(_STOCK_CACHE) >= 8 and cache_key not in _STOCK_CACHE:
                for old_k in list(_STOCK_CACHE.keys())[:-7]:
                    _STOCK_CACHE.pop(old_k, None)
            _STOCK_CACHE[cache_key] = (time.monotonic(), payload)
        if diag["is_watchlist"]:
            _IO_POOL.submit(_save_disk_watchlist_cache_entry, cache_key, payload)
        return payload
    finally:
        with _CACHE_LOCK:
            ev_done = _INFLIGHT.pop(cache_key, None)
            if ev_done is not None:
                ev_done.set()
        _trim_linux_heap()


def _call_deepseek_reason(
    api_key: str,
    model: str,
    prompt: str,
    timeout_sec: float,
    *,
    deep_thinking: bool = False,
) -> str:
    is_pro = "pro" in model.lower() or "reasoner" in model.lower()
    is_flash = "flash" in model.lower()
    req_json: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是资深美股/A股买方投资总监（只研不交易），严格基于输入实测数据用简体中文输出结论先行、克制务实的深度研判，绝不编造数字。",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.25,
        "max_tokens": 6144 if is_pro else 4096,
        "stream": False,
    }
    if is_pro:
        req_json["reasoning_effort"] = os.environ.get("DEEPSEEK_REASONING_EFFORT", "low").strip() or "low"
    elif is_flash:
        flash_think = os.environ.get("DEEPSEEK_FLASH_THINKING", "disabled").strip().lower()
        if not deep_thinking and flash_think in {"0", "false", "no", "off", "disabled"}:
            req_json["thinking"] = {"type": "disabled"}
    resp = requests.post(
        _deepseek_api_url(),
        headers={"Authorization": f"Bearer {api_key}"},
        json=req_json,
        timeout=timeout_sec,
    )
    if resp.status_code != 200:
        try:
            err_msg = resp.json().get("error", {}).get("message", "") or resp.text.strip()
        except Exception:
            err_msg = resp.text.strip()
        raise RuntimeError(f"HTTP {resp.status_code}: {err_msg[:160]}")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("空 choices 响应")
    msg = choices[0].get("message") or {}
    text = str(msg.get("content") or "").strip()
    if not text:
        raise RuntimeError(f"空 content 响应 (finish_reason={choices[0].get('finish_reason')})")
    return text


def _load_ai_reason_disk_cache() -> None:
    global _AI_REASON_DISK_LOADED
    if _AI_REASON_DISK_LOADED or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    with _CACHE_LOCK:
        if _AI_REASON_DISK_LOADED:
            return
        _AI_REASON_DISK_LOADED = True
        if not DISK_AI_REASON_CACHE_PATH.exists():
            return
        try:
            raw = json.loads(DISK_AI_REASON_CACHE_PATH.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            now_ep = time.time()
            now_m = time.monotonic()
            for k, entry in raw.items():
                if not isinstance(entry, dict):
                    continue
                saved_ep = float(entry.get("saved_epoch") or 0.0)
                age_sec = now_ep - saved_ep
                payload = entry.get("result")
                if 0.0 <= age_sec < AI_REASON_TTL_SEC and isinstance(payload, dict) and payload.get("ok"):
                    _AI_REASON_CACHE.setdefault(str(k), (now_m - age_sec, payload))
        except Exception:
            pass


def _save_ai_reason_disk_cache(
    cache_key: str,
    res_obj: dict[str, Any],
    *,
    allow_in_pytest: bool = False,
) -> None:
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return
    with _AI_DISK_LOCK:
        try:
            DISK_AI_REASON_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            existing: dict[str, Any] = {}
            if DISK_AI_REASON_CACHE_PATH.exists():
                try:
                    loaded = json.loads(DISK_AI_REASON_CACHE_PATH.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except Exception:
                    existing = {}
            now_ep = time.time()
            existing[cache_key] = {"saved_epoch": round(now_ep, 1), "result": res_obj}
            fresh_items = [
                (k, v)
                for k, v in existing.items()
                if isinstance(v, dict) and (now_ep - float(v.get("saved_epoch") or 0.0)) < AI_REASON_TTL_SEC * 2
            ]
            fresh_items.sort(key=lambda kv: float(kv[1].get("saved_epoch") or 0.0), reverse=True)
            trimmed = dict(fresh_items[:60])
            payload_txt = json.dumps(sanitize_json(trimmed), ensure_ascii=False, indent=2)
            # Atomic write via same-directory temp file + os.replace to prevent torn JSON or lost updates
            tmp_path = DISK_AI_REASON_CACHE_PATH.with_name(
                f"{DISK_AI_REASON_CACHE_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(payload_txt, encoding="utf-8")
            os.replace(tmp_path, DISK_AI_REASON_CACHE_PATH)
        except Exception:
            pass


def _validate_ai_reasoning_text(text: str, diag: dict[str, Any], stock_payload: dict[str, Any]) -> tuple[str, list[str]]:
    """Shared structural & valuation consistency check for BOTH DeepSeek and Gemini single-stock reasoning."""
    issues: list[str] = []
    txt = str(text or "").strip()
    if not txt:
        return "", ["empty_text"]
    try:
        from backend.conviction_engine import validate_llm_text_against_valuation

        raw_val = diag.get("setup_valuation") or diag.get("valuation") or {}
        if isinstance(raw_val, dict) and raw_val:
            val_obj = dict(raw_val)
            if val_obj.get("pe_discount_pct") is None and val_obj.get("forward_pe_discount_pct") is not None:
                val_obj["pe_discount_pct"] = val_obj.get("forward_pe_discount_pct")
        else:
            prof = stock_payload.get("profile") or {}
            f_metrics = (diag.get("fundamentals") or {}).get("metrics") or {}
            val_obj = {
                "pe_discount_pct": (
                    diag.get("pe_discount_pct")
                    if diag.get("pe_discount_pct") is not None
                    else prof.get("forward_pe_discount_pct")
                ),
                "rev_yoy_pct": f_metrics.get("rev_yoy_pct"),
                "ni_yoy_pct": f_metrics.get("ni_yoy_pct"),
                "roe_pct": f_metrics.get("roe_pct"),
            }
        val_ok, val_issues = validate_llm_text_against_valuation(txt, val_obj)
        if not val_ok:
            issues.extend(val_issues)
    except Exception:
        pass

    veto = diag.get("veto") or {}
    if (veto.get("blacklist_veto") or veto.get("ice_veto")) and re.search(r"直接重仓买入|立即满仓|积极追买", txt):
        issues.append("硬否决标的文案存在激进买进指令矛盾")

    if issues:
        # Prepend deterministic factual guardrail banner so contradictory LLM claims never mislead
        guard_prefix = (
            "【系统事实核验提示】以下AI文本存在数值或方向偏差（"
            + "；".join(issues[:2])
            + "），请严格以上方确定性量化估值、硬门控及交易计划为准。\n\n"
        )
        return guard_prefix + txt, issues
    return txt, issues


def run_ai_deep_reasoning(
    stock_payload: dict[str, Any],
    *,
    force: bool = False,
    mode: str = "auto",
) -> dict[str, Any]:
    """DeepSeek-first (deepseek-v4-pro -> deepseek-flash) + Gemini fallback Now-First synthesis with verified cache & unified budget."""
    provider = os.environ.get("SCOUT_LLM_PROVIDER", "auto").strip().lower() or "auto"
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    gm_key = os.environ.get("GEMINI_API_KEY", "").strip()

    use_ds = bool(ds_key) and provider in {"auto", "deepseek", "gemini_first"}
    use_gm = bool(gm_key) and provider in {"auto", "gemini", "gemini_first"}

    if not use_ds and not use_gm:
        return {
            "ok": False,
            "error": "未检测到 DEEPSEEK_API_KEY 或 GEMINI_API_KEY。请在环境变量或 stock-scout-desk/.env 中配置后重试（当前已展示完整的量化 CIO 三问推理）。",
        }

    _load_ai_reason_disk_cache()

    diag = stock_payload["diagnosis"]
    tp = diag["trade_plan"]
    ind = diag["indicators"]
    cf = stock_payload["capital_flow"]
    ext_sess = stock_payload.get("extended_session") or {}
    ext_q = ext_sess.get("quote") or {}
    ext_g = ext_sess.get("guard") or {}
    r_det = stock_payload.get("reasoning") or {}
    norm_mode = (mode or "auto").strip().lower()

    # Compute session & market clock BEFORE cache lookup so session transitions & risk-code changes invalidate cache!
    now_utc = datetime.now(timezone.utc)
    now_cn_dt = now_utc.astimezone(TZ_CN)
    wd_cn = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[now_cn_dt.weekday()]
    mkt_code = str(diag.get("market") or "US").upper()
    us_sess_now = classify_us_session(now_utc.astimezone(TZ_ET)) if mkt_code == "US" else None
    cn_sess_now = is_market_live_intraday("CN", now_utc=now_utc) if mkt_code == "CN" else None
    is_closed_now = bool(
        (us_sess_now and us_sess_now.get("is_closed"))
        or (cn_sess_now and (cn_sess_now.get("is_weekend") or cn_sess_now.get("is_holiday")))
    )
    live_sess_code = (
        str((us_sess_now or {}).get("session") or "")
        if mkt_code == "US"
        else ("CLOSED" if is_closed_now else str((cn_sess_now or {}).get("session") or ("INTRADAY" if (cn_sess_now or {}).get("is_intraday") else "AFTER_CLOSE")))
    )

    live_px_ref = float(ext_q["price"]) if (ext_q.get("available") and ext_q.get("price")) else float(tp.get("price") or 0.0)
    top_news_raw = "|".join(str(n.get("title") or "")[:40] for n in (stock_payload.get("news", {}).get("items") or [])[:2])
    news_hash = hashlib.md5(top_news_raw.encode("utf-8")).hexdigest()[:8] if top_news_raw else "none"
    veto_obj = diag.get("veto") or {}
    risk_sig = (
        f"{diag.get('action','')}:{diag.get('conviction_tier','')}:{ext_g.get('code','')}"
        f":{int(bool(veto_obj.get('ice_veto')))}:{int(bool(veto_obj.get('blacklist_veto')))}"
        f":{round(float(tp.get('stop_loss') or 0.0), 2)}:{round(float(tp.get('target_2') or 0.0), 2)}"
    )
    ext_tag_key = f"{ext_q.get('session', '')}:{int(round(float(ext_q['chg_pct']) / 2.0)) if ext_q.get('available') and ext_q.get('chg_pct') is not None else 'na'}"
    # Cache key binds session, risk/plan version, and news; price drift (>= 2.00% relative move) is checked against saved ref_price!
    cache_key = f"{AI_REASON_PROMPT_VERSION}:{mkt_code}:{diag['symbol']}:{diag.get('as_of_date', '')}:{norm_mode}:{live_sess_code}:{ext_tag_key}:{risk_sig}:{news_hash}"

    def _cache_price_valid(entry_payload: dict[str, Any], cur_px: float) -> bool:
        cached_px = entry_payload.get("ref_price")
        if cached_px is None:
            return False
        try:
            cpx = float(cached_px)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(cpx) and cpx > 0 and math.isfinite(cur_px) and cur_px > 0):
            return False
        return abs(cur_px - cpx) / cpx < AI_REASON_PRICE_INVALIDATE_PCT

    if not force:
        now_m = time.monotonic()
        with _CACHE_LOCK:
            hit = _AI_REASON_CACHE.get(cache_key)
            if hit and (now_m - hit[0]) < AI_REASON_TTL_SEC and _cache_price_valid(hit[1], live_px_ref):
                return {**hit[1], "cached": True}

    # Single-flight deduplication: concurrent callers with identical cache_key share one upstream LLM call
    inflight_key = f"{cache_key}:{round(live_px_ref, 2)}"
    is_owner = False
    ev: threading.Event | None = None
    with _CACHE_LOCK:
        existing_flight = _AI_INFLIGHT.get(inflight_key)
        if existing_flight is not None and not force:
            ev = existing_flight[0]
        else:
            ev = threading.Event()
            _AI_INFLIGHT[inflight_key] = (ev, None)
            is_owner = True

    if not is_owner and ev is not None:
        ev.wait(timeout=AI_REASON_TOTAL_BUDGET_SEC)
        with _CACHE_LOCK:
            done_rec = _AI_INFLIGHT.get(inflight_key)
            if done_rec and done_rec[1] is not None:
                return {**done_rec[1], "cached": True, "deduplicated": True}
            hit = _AI_REASON_CACHE.get(cache_key)
            if hit and _cache_price_valid(hit[1], live_px_ref):
                return {**hit[1], "cached": True, "deduplicated": True}

    td_brief = load_trading_desk_brief(now_utc=now_utc) if mkt_code == "US" else {"available": False}
    news_titles = []
    for n in (stock_payload.get("news", {}).get("items") or [])[:6]:
        rec = str(n.get("recency_tag") or "")
        if not rec and n.get("published_ts"):
            rec, _, _ = format_news_recency_tag(n["published_ts"], now_utc=now_utc)
        rec_prefix = f"{rec} " if rec else ""
        news_titles.append(
            f"{rec_prefix}[外部未核实快讯/{n.get('tag', '快讯')}] {n.get('title', '')} ({n.get('published_at', '')})"
            + (f" — {str(n.get('summary') or '')[:70]}" if n.get("summary") else "")
        )

    prof_snap = stock_payload.get("profile") or {}
    brief = {
        "now_cn": f"{now_cn_dt.strftime('%Y-%m-%d %H:%M UTC+8')} ({wd_cn})",
        "is_market_closed_day": is_closed_now,
        "us_session_now": us_sess_now,
        "cn_session_now": cn_sess_now,
        "trading_desk_now_context": (
            {
                "badge": td_brief.get("badge"),
                "plain_guide": td_brief.get("plain_guide"),
                "next_gate": td_brief.get("next_gate"),
            }
            if td_brief.get("fresh")
            else None
        ),
        "symbol": diag["symbol"],
        "name": diag["name"],
        "market": mkt_code,
        "asset_class": diag.get("asset_class", "equity"),
        "leveraged": bool(diag.get("leveraged", False)),
        "as_of_date": diag["as_of_date"],
        "regime": diag["regime"],
        "stage": diag.get("stage"),
        "event_risk": diag.get("event_risk"),
        "action": diag["action"],
        "regular_action": diag.get("regular_action"),
        "mainline": diag.get("mainline_title"),
        "theme_rotation": diag.get("theme_rotation"),
        "high_vol_speculative": bool(diag.get("high_vol_speculative", False)),
        "category": diag.get("category_label"),
        "conviction_tier": diag.get("conviction_tier"),
        "conviction_score": diag.get("conviction_score"),
        "conviction_label": diag.get("conviction_label"),
        "pillars": diag.get("pillars"),
        "position_label": diag.get("position_label"),
        "position_pct": diag.get("position_pct"),
        "valuation_tag": diag.get("valuation_tag"),
        "net_reward_risk": diag.get("net_reward_risk"),
        "conviction": diag.get("conviction_cn") or diag.get("conviction"),
        "fusion_score": diag["fusion_score"],
        "score_breakdown": diag.get("score_breakdown"),
        "alignment": r_det.get("alignment"),
        "key_conflict": r_det.get("key_conflict"),
        "calibrated_edge": diag.get("calibrated_edge"),
        "bottom_vol_ignition": bool(diag.get("bottom_vol_ignition", False)),
        "triggered_playbooks": diag["triggered_labels"],
        "trade_plan": tp,
        "sizing": stock_payload.get("sizing"),
        "mtf_1h": diag.get("mtf_1h"),
        "extended_session": {"quote": ext_q, "guard": ext_g} if ext_q.get("available") else None,
        "indicators": ind,
        "veto": diag["veto"],
        "smc": diag["smc"],
        "avwaps": diag["avwaps"],
        "volume_profile": diag["volume_profile"],
        "fundamentals": diag["fundamentals"],
        "valuation": {
            "market_cap": prof_snap.get("market_cap"),
            "trailing_pe": prof_snap.get("trailing_pe"),
            "forward_pe": prof_snap.get("forward_pe"),
            "peg_ratio": prof_snap.get("peg_ratio"),
            "price_to_sales": prof_snap.get("price_to_sales"),
            "ev_to_ebitda": prof_snap.get("ev_to_ebitda"),
            "analyst_target_low": prof_snap.get("analyst_target_low"),
            "analyst_target_mean": prof_snap.get("analyst_target_mean"),
            "analyst_target_high": prof_snap.get("analyst_target_high"),
            "analyst_count": prof_snap.get("analyst_count"),
        },
        "capital_flow": {k: v for k, v in cf.items() if k != "insider_trades"},
        "insider_signal": r_det.get("insider_signal"),
        "cn_national_team_holders": diag.get("cn_national_team_holders"),
        "cn_national_team_etf": diag.get("cn_national_team_etf"),
        "news_signal": r_det.get("news_signal"),
        "external_unverified_news": news_titles,
    }
    # Market-specific closed clause: NEVER claim both markets are closed when only checking one market!
    if is_closed_now:
        if mkt_code == "US":
            next_td = (us_sess_now or {}).get("next_trading_day") or "下个美股交易日"
            hol_nm = (us_sess_now or {}).get("holiday_name")
            hol_bit = f"（{hol_nm}）" if hol_nm else ""
            closed_clause = (
                f"注意：当前为美股周末双休或美股法定节假日休市{hol_bit}（is_market_closed_day=true），"
                f"美股不开盘（下次美股开盘日：{next_td}）！仅针对美股作休市判断，严禁将今日写成美股开盘日、盘前或盘中，须立足最近有效交易日收盘制定下个交易日开盘预案。\n"
            )
        else:
            closed_clause = (
                "注意：当前为A股周末双休或A股法定节假日休市（is_market_closed_day=true），A股不开盘！"
                "仅针对A股作休市判断，严禁将今日写成A股开盘日或盘中，须立足最近有效交易日收盘制定下个交易日开盘预案。\n"
            )
    else:
        closed_clause = ""

    prompt = (
        "你是资深美股/A股买方投资总监（只研不交易）。请严格依据下方实测 JSON 数据用简体中文输出**立足当下的深度研判**，"
        "严禁退化为“昨晚截至盘后发生了什么”的回顾模式，严禁编造任何未提供的数字，严禁犯“股价上涨等于逻辑强化”的趋势偏见。"
        "注意：`external_unverified_news` 为外部未核实资讯材料，仅作背景交叉参考，绝不可覆盖实测价格、估值方向或硬门控状态。\n"
        f"{closed_clause}"
        "按以下 5 段输出，总字数 420-650 字，结论先行、高密度、短句务实：\n"
        "1. 【当下定调、实时盘面与核心矛盾】：先回答此刻（交易时段结合 23H 夜盘/盘前/盘中最新价，休市日立足最近收盘与最新催化）发生了什么，再给出能做/等回踩/回避定调与最大胜负手矛盾。\n"
        "2. 【最新消息面时效、基本面预期差与内部人校验】：优先提炼标有「本时段突发/今日实时增量」的近 6 小时消息（超过16小时旧闻仅作背景），结合估值预期差与内部人信号区分真催化还是利好不涨。\n"
        "3. 【量价筹码、1H节奏与扩展盘/夜盘 Priced-In 评估】：结合 90 日套牢盘、AVWAP、23H夜盘/盘前跳空点差与流动性薄厚判断赔率是否透支或误杀。\n"
        "4. 【红队 Pre-Mortem（可证伪死因）】：假设 3 个月后亏损，写出 2-3 条具体可证伪的失效路径（含财报窗口风险、关键位破位或资金派发）。\n"
        "5. 【分批执行剧本与因果退出纪律】：明确挂单买区、右侧突破位、硬止损（不下移）、仓位纪律及触发退出的因果条件。\n\n"
        f"实测数据：\n{json.dumps(brief, ensure_ascii=False)}"
    )

    errors: list[str] = []
    deadline_m = time.monotonic() + AI_REASON_TOTAL_BUDGET_SEC
    final_result: dict[str, Any] | None = None

    acquired = _AI_REASON_SEMAPHORE.acquire(timeout=min(10.0, max(1.0, deadline_m - time.monotonic())))
    if not acquired:
        res_busy = {"ok": False, "error": "AI 推演并发已达上限，请稍后重试（上方已提供完整确定性量化 CIO 推理）。"}
        if is_owner and ev is not None:
            with _CACHE_LOCK:
                _AI_INFLIGHT.pop(inflight_key, None)
            ev.set()
        return res_busy

    try:
        def _try_deepseek() -> dict[str, Any] | None:
            nonlocal final_result
            if not use_ds:
                return None
            env_ds_model = (
                os.environ.get("DEEPSEEK_REASON_MODEL", "").strip()
                or os.environ.get("DEEPSEEK_MODEL", "").strip()
            )
            ds_candidates: list[tuple[str, float]] = []
            if norm_mode == "flash":
                ds_candidates.append((DEFAULT_DEEPSEEK_FLASH_MODEL, 35.0))
            else:
                primary = env_ds_model or DEFAULT_DEEPSEEK_REASON_MODEL
                # Keep primary + fallback sum strictly within unified 85s deadline (< 105s Worker timeout)
                ds_candidates.append((primary, 55.0 if "pro" in primary else 35.0))
                if primary != DEFAULT_DEEPSEEK_FLASH_MODEL:
                    ds_candidates.append((DEFAULT_DEEPSEEK_FLASH_MODEL, 25.0))

            for model, t_sec in ds_candidates:
                remaining = deadline_m - time.monotonic()
                if remaining < 5.0:
                    errors.append(f"{model} -> total_budget_exhausted")
                    break
                eff_timeout = max(5.0, min(t_sec, remaining))
                try:
                    raw_text = _call_deepseek_reason(ds_key, model, prompt, timeout_sec=eff_timeout)
                    checked_text, val_issues = _validate_ai_reasoning_text(raw_text, diag, stock_payload)
                    res_obj = {
                        "ok": True,
                        "provider": "deepseek",
                        "model": model,
                        "cached": False,
                        "ref_price": round(live_px_ref, 4),
                        "session_code": live_sess_code,
                        "fact_check_issues": val_issues,
                        "text": checked_text,
                        "generated_at": datetime.now(TZ_CN).strftime("%H:%M:%S"),
                    }
                    with _CACHE_LOCK:
                        if len(_AI_REASON_CACHE) > 80:
                            for old_k in list(_AI_REASON_CACHE.keys())[:-60]:
                                _AI_REASON_CACHE.pop(old_k, None)
                        _AI_REASON_CACHE[cache_key] = (time.monotonic(), res_obj)
                    _save_ai_reason_disk_cache(cache_key, res_obj)
                    final_result = res_obj
                    return res_obj
                except Exception as exc:
                    errors.append(f"{model} -> {exc}")
            return None

        def _try_gemini() -> dict[str, Any] | None:
            nonlocal final_result
            if not use_gm:
                return None
            env_model = os.environ.get("GEMINI_MODEL", "").strip()
            candidate_models: list[str] = []
            for m in (env_model, DEFAULT_GEMINI_REASON_MODEL, "gemini-3.1-flash-lite", "gemini-3.8-flash"):
                if m and m not in candidate_models:
                    candidate_models.append(m)

            for model in candidate_models:
                remaining = deadline_m - time.monotonic()
                if remaining < 5.0:
                    errors.append(f"{model} -> total_budget_exhausted")
                    break
                eff_timeout = max(5.0, min(25.0, remaining))
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gm_key}"
                gen_cfg: dict[str, Any] = {"temperature": 0.25, "maxOutputTokens": 2048}
                if model.startswith("gemini-3") and "lite" not in model:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
                try:
                    resp = requests.post(
                        url,
                        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                        timeout=eff_timeout,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                        raw_text = "\n".join(
                            p.get("text", "").strip()
                            for p in parts
                            if isinstance(p, dict) and not p.get("thought") and p.get("text", "").strip()
                        ).strip()
                        if raw_text:
                            checked_text, val_issues = _validate_ai_reasoning_text(raw_text, diag, stock_payload)
                            res_obj = {
                                "ok": True,
                                "provider": "gemini",
                                "model": model,
                                "cached": False,
                                "ref_price": round(live_px_ref, 4),
                                "session_code": live_sess_code,
                                "fact_check_issues": val_issues,
                                "text": checked_text,
                                "generated_at": datetime.now(TZ_CN).strftime("%H:%M:%S"),
                            }
                            with _CACHE_LOCK:
                                _AI_REASON_CACHE[cache_key] = (time.monotonic(), res_obj)
                            _save_ai_reason_disk_cache(cache_key, res_obj)
                            final_result = res_obj
                            return res_obj
                        errors.append(f"{model}: 空响应")
                        continue
                    try:
                        err_msg = resp.json().get("error", {}).get("message", "") or resp.text.strip()
                    except Exception:
                        err_msg = resp.text.strip()
                    errors.append(f"{model} -> HTTP {resp.status_code}: {err_msg[:140]}")
                except Exception as exc:
                    errors.append(f"{model} -> {exc}")
            return None

        provider_runners = (_try_gemini, _try_deepseek) if provider == "gemini_first" else (_try_deepseek, _try_gemini)
        for runner in provider_runners:
            res_hit = runner()
            if res_hit is not None:
                return res_hit

        summary_err = "；".join(errors) if errors else "UNKNOWN"
        final_result = {"ok": False, "error": f"AI 推演请求失败（{summary_err}），请参考上方已核实的量化 CIO 推理。"}
        return final_result
    finally:
        _AI_REASON_SEMAPHORE.release()
        if is_owner and ev is not None:
            with _CACHE_LOCK:
                if final_result is not None and final_result.get("ok"):
                    _AI_INFLIGHT[inflight_key] = (ev, final_result)
                else:
                    _AI_INFLIGHT.pop(inflight_key, None)
            ev.set()
            with _CACHE_LOCK:
                _AI_INFLIGHT.pop(inflight_key, None)


def run_gemini_deep_reasoning(stock_payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Backward-compatible alias for DeepSeek-first / Gemini-fallback deep reasoning."""
    return run_ai_deep_reasoning(stock_payload, **kwargs)


def search_symbols(query: str, limit: int = 12) -> list[dict[str, Any]]:
    """Fast local search across Watchlist + expanded US (SP500+NDX100) + CN (CSI300+500+HardTech) universes, plus direct ad-hoc fallback."""
    q = (query or "").strip()
    q_up = q.upper()
    has_local_raw = (QUANT_DESK_ROOT / "data" / "raw" / "us" / "1d").is_dir()
    us_meta = get_us_universe_meta(include_watchlist=True, require_csv=has_local_raw)
    cn_meta = get_cn_universe_meta(include_delisted=False, include_watchlist=True, require_csv=has_local_raw)

    pool: list[dict[str, Any]] = []
    seen_pool: set[str] = set()
    for meta_map in (us_meta, cn_meta):
        for sym, info in meta_map.items():
            seen_pool.add(sym.upper())
            t_extra = THEMATIC_SYMBOL_META.get(sym.upper()) if info.get("market", "US") == "US" else None
            pool.append(
                {
                    "symbol": sym,
                    "name": info.get("name", sym),
                    "market": info.get("market", "US"),
                    "asset_class": info.get("asset_class", "equity"),
                    "cluster": info.get("cluster", ""),
                    "theme": t_extra.get("theme", "") if t_extra else "",
                    "is_watchlist": bool(info.get("is_watchlist", False)),
                    "leveraged": bool(info.get("leveraged", False)),
                }
            )
    for sym, tinfo in THEMATIC_SYMBOL_META.items():
        if sym.upper() in seen_pool:
            continue
        pool.append(
            {
                "symbol": sym,
                "name": f"{tinfo['name']} · {tinfo['theme']}",
                "market": "US",
                "asset_class": tinfo.get("asset_class", "equity"),
                "cluster": tinfo.get("cluster", "US_TECH"),
                "theme": tinfo.get("theme", ""),
                "is_watchlist": False,
                "leveraged": False,
                "adhoc": True,
            }
        )

    if not q:
        wl = [x for x in pool if x["is_watchlist"]]
        return wl[:limit]

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in pool:
        sym_up = item["symbol"].upper()
        bare = sym_up.split(".")[0]
        nm_up = str(item["name"]).upper()
        th_up = str(item.get("theme") or "").upper()
        score = 0
        if sym_up == q_up or bare == q_up:
            score = 100
        elif sym_up.startswith(q_up) or bare.startswith(q_up):
            score = 80
        elif q_up in sym_up or q_up in nm_up:
            score = 50
        elif th_up and q_up in th_up:
            score = 45
        if score > 0:
            if item["is_watchlist"]:
                score += 10
            scored.append((score, item))

    scored.sort(key=lambda x: (-x[0], x[1]["symbol"]))
    out = [x[1] for x in scored[:limit]]

    # Always offer direct live lookup option if exact symbol not in local list
    norm_mkt, norm_sym = normalize_ticker(q)
    if norm_sym and not any(x["symbol"].upper() == norm_sym for x in out):
        if re.match(r"^[A-Z0-9.\-^=]{1,12}$", norm_sym):
            tmeta = THEMATIC_SYMBOL_META.get(norm_sym) if norm_mkt == "US" else None
            out.insert(
                0,
                {
                    "symbol": norm_sym,
                    "name": f"{tmeta['name']} · {tmeta['theme']}（实时检索）" if tmeta else f"直接实时检索 {norm_sym}",
                    "market": norm_mkt,
                    "asset_class": tmeta.get("asset_class", "equity") if tmeta else "equity",
                    "cluster": tmeta.get("cluster", f"{norm_mkt}_OTHER") if tmeta else f"{norm_mkt}_OTHER",
                    "is_watchlist": False,
                    "leveraged": False,
                    "adhoc": True,
                },
            )
    return out[:limit]


def get_watchlist_with_cache() -> dict[str, Any]:
    """Return persistent watchlist from quant-research-desk/advisor/watchlist.json + any cached summary."""
    _load_disk_watchlist_cache()
    wl_us = list(load_watchlist_meta("US").values())
    wl_cn = list(load_watchlist_meta("CN").values())
    us_wl_syms = [info["symbol"] for info in wl_us]
    ext_map = (
        fetch_us_extended_quotes_batch(us_wl_syms, force=False, allow_fallback=False)
        if (us_wl_syms and not os.environ.get("PYTEST_CURRENT_TEST"))
        else {}
    )
    items = []
    needs_warm = False
    now = time.monotonic()
    with _CACHE_LOCK:
        for info in wl_us + wl_cn:
            key = f"{info['market']}:{info['symbol']}"
            cached = _STOCK_CACHE.get(key)
            if not cached or (now - cached[0]) >= STOCK_TTL_SEC:
                needs_warm = True
            snap = None
            if cached:
                d = cached[1]["diagnosis"]
                snap = {
                    "price": d["trade_plan"]["price"],
                    "ret_1d_pct": d["indicators"]["ret_1d_pct"],
                    "action": d["action"],
                    "fusion_score": d["fusion_score"],
                }
            eq = ext_map.get(info["symbol"]) if info["market"] == "US" else None
            if eq and eq.get("available"):
                if snap is None:
                    snap = {}
                snap["ext_price"] = eq.get("price")
                snap["ext_chg_pct"] = eq.get("chg_pct")
                snap["ext_session"] = eq.get("session_label")
            items.append(
                {
                    "symbol": info["symbol"],
                    "name": info["name"],
                    "market": info["market"],
                    "asset_class": info["asset_class"],
                    "cluster": info["cluster"],
                    "leveraged": bool(info.get("leveraged", False)),
                    "tags": info.get("tags", []),
                    "cached": snap,
                }
            )
    if needs_warm and not os.environ.get("PYTEST_CURRENT_TEST"):
        prewarm_watchlist_async(force=False)
    return sanitize_json({"items": items, "path": str(WATCHLIST_PATH)})


def mutate_watchlist(action: str, raw_ticker: str, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add or remove a symbol from `quant-research-desk/advisor/watchlist.json`."""
    mkt, sym = normalize_ticker(raw_ticker)
    if not sym:
        return {"ok": False, "error": "代码不能为空"}

    with _CACHE_LOCK:
        if WATCHLIST_PATH.exists():
            data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        else:
            data = {"description": "自定义自选池", "US": [], "CN": []}

        arr = list(data.get(mkt, []))
        if action == "remove":
            new_arr = [x for x in arr if normalize_ticker(str(x.get("symbol", "")))[1] != sym]
            data[mkt] = new_arr
        elif action == "add":
            if not any(normalize_ticker(str(x.get("symbol", "")))[1] == sym for x in arr):
                em = extra_meta or {}
                entry = {
                    "symbol": sym,
                    "name": str(em.get("name") or sym),
                    "asset_class": str(em.get("asset_class") or "equity"),
                    "cluster": str(em.get("cluster") or f"{mkt}_OTHER"),
                    "leveraged": bool(em.get("leveraged", False)),
                    "tags": ["自选池"],
                }
                arr.append(entry)
                data[mkt] = arr
        else:
            return {"ok": False, "error": f"不支持的操作: {action}"}

        import tempfile

        WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        wl_content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{WATCHLIST_PATH.name}.", suffix=".tmp", dir=str(WATCHLIST_PATH.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                tmpf.write(wl_content)
                tmpf.flush()
                os.fsync(tmpf.fileno())
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, WATCHLIST_PATH)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        # Invalidate single stock cache entry so is_watchlist badge updates immediately
        _STOCK_CACHE.pop(f"{mkt}:{sym}", None)

    return {"ok": True, "symbol": sym, "market": mkt, "watchlist": get_watchlist_with_cache()}
