"""Daily Picks Engine, Trading-Desk Portfolio Allocator & Beijing Time (UTC+8) Scheduler.

Fuses `quant-research-desk` wide-universe scanning (663 US + 1,025 CN symbols) with
《美股交易台》's institutional selection, 5-pillar Real-Money Conviction (0-100, A/B/C/D gates),
historical Forward P/E & sector valuation cushions, multi-archetype setup diversity
(右侧主升 / 错杀回撤 / 底部启动 / 防御对冲 / 0%风控排雷), pairwise 20D correlation guard,
top-down integer portfolio allocation (`position_pct`), and DeepSeek PM causal reasoning.
"""

from __future__ import annotations

import copy
import ctypes
import gc
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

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
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(QUANT_DESK_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANT_DESK_ROOT))

from advisor.data_loader import (  # noqa: E402
    CN_CLUSTER_FALLBACK_ETF,
    CN_CLUSTER_TO_ETF,
    US_CLUSTER_FALLBACK_ETF,
    US_CLUSTER_TO_ETF,
    FundamentalsStore,
    _has_missing_weekdays,
    _merge_incremental,
    _overlay_cn_spot_bar,
    _read_live_cache,
    _read_local_ohlcv,
    _write_live_cache,
    fetch_cn_live_one,
    fetch_cn_spot_batch,
    fetch_single_stock_live,
    fetch_us_live_batch,
    get_cn_universe_meta,
    get_last_cn_trading_day,
    get_next_cn_trading_day,
    get_us_universe_meta,
    is_cn_trading_day,
    is_market_live_intraday,
    load_watchlist_meta,
    resolve_cn_style_benchmark,
)
from advisor.playbooks import (  # noqa: E402
    ACTION_LABELS,
    evaluate_stock_fusion,
    load_calibration_weights,
)
from backend.cn_l0_snapshot import (  # noqa: E402
    fetch_cn_l0_snapshot_and_thermometer,
    get_cached_cn_l0_thermometer,
    trim_cn_l0_memory_cache,
)
from backend.holding_lifecycle import (  # noqa: E402
    classify_asset_track,
    evaluate_holding_lifecycle_state,
    evaluate_main_board_intraday_breaker,
    is_cn_spot_limit_down_locked,
    normalize_intraday_bar_volume_for_eval,
    overlay_persisted_lifecycle_on_snapshot,
    trim_holding_lifecycle_memory,
)
from backend.event_calendar_gate import (  # noqa: E402
    evaluate_event_risk_gate,
    fetch_cn_periodic_report_schedule_map,
    fetch_us_earnings_window_map,
    trim_event_calendar_memory,
)
from backend.self_critique_gate import (  # noqa: E402
    apply_self_critique_gate,
    compute_overhead_supply_metrics,
)
from backend.strategy_pods import (  # noqa: E402
    adapt_to_scout_ssot_payload,
    build_sector_rrg_map_from_frames,
    build_symbol_meta_from_eval_item,
    evaluate_and_attach_pod_contract,
    reconcile_pod_exit_with_trade_plan,
    route_orthogonal_pods,
)
from backend.conviction_engine import (  # noqa: E402
    CATEGORY_LABELS,
    allocate_portfolio_positions,
    apply_session_rotation_to_mainlines,
    build_buyer_catalyst_and_plan,
    build_setup_valuation,
    build_valuation_tag_and_score,
    classify_setup_category,
    compute_aligned_account_sizing,
    compute_cn_cluster_median_pe,
    compute_five_pillar_conviction,
    compute_macro_risk_budget,
    compute_market_mainlines,
    compute_net_reward_risk_detail,
    enforce_hard_risk_gates,
    fetch_us_valuations_batch,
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
    resolve_us_event_risk_from_val,
    save_cn_cluster_pe_cache,
    synthesize_portfolio_with_llm,
    trim_conviction_memory_caches,
)
from backend.taxonomy import (  # noqa: E402
    is_pure_hard_tech_equity,
    normalize_symbol_cluster,
)
from backend.cn_market_intel import (  # noqa: E402
    compute_cn_turnover_delta,
    fetch_cn_event_risk_batch,
    fetch_cn_market_weather,
    trim_cn_market_intel_memory,
)
from backend.decision_plan import (  # noqa: E402
    build_decision_plan,
    classify_buy_zone_status,
    compute_resistance_aware_rr,
    is_tail_session_window,
    resolve_action_consistent_conviction_label,
    resolve_sizing_aware_action_labels,
    sanitize_intraday_tail_copy,
)
from backend.regime_router import (  # noqa: E402
    REGIME_QUOTAS,
    MarketRegimeDetector,
    compute_cross_section_rs_ranks,
    compute_pool_ema20_breadth_and_highs,
    evaluate_dual_track_profile,
    route_dual_track_portfolio,
)
from backend.universe_pool import (  # noqa: E402
    compute_liquidity_visibility_metrics,
    expand_warm_universe_cache,
    get_cn_l1_pool_audit_snapshot,
    trim_universe_pool_memory,
)
from backend.cn_realtime_engine import (  # noqa: E402
    CN_PULSE_INTERVAL_SEC,
    CN_RADAR_INTERVAL_SEC,
    build_cn_tape_reasoning,
    get_cached_cn_live_pulse,
    get_cn_universe_cache,
    refresh_cn_live_pulse,
    select_fast_cn_radar_candidates,
)
from backend.us_realtime_engine import (  # noqa: E402
    US_PULSE_INTERVAL_SEC,
    US_RADAR_INTERVAL_SEC,
    _overlay_us_spot_bar,
    build_us_tape_reasoning,
    fetch_us_spot_batch,
    get_cached_us_live_pulse,
    get_us_universe_cache,
    refresh_us_live_pulse,
    select_fast_us_radar_candidates,
)
from backend.cn_national_team import (  # noqa: E402
    build_compact_national_team_summary,
    fetch_cn_national_team_overview,
    fetch_cn_stock_national_team_holders_batch,
    load_cached_national_team_overview,
    trim_cn_national_team_memory,
)
from backend.pick_ledger import (  # noqa: E402
    get_pod_dynamic_quotas,
    record_daily_picks_to_ledger,
    trim_pick_ledger_memory,
)
from backend.engine import (  # noqa: E402
    ACTION_SHORT_CN,
    PLAYBOOK_SHORT_CN,
    REGIME_SHORT_CN,
    RRG_SHORT_CN,
    SMC_SHORT_CN,
    _NEWS_CACHE,
    _get_cached_news,
    clean_fund_notes,
    format_fund_grade_cn,
    sanitize_json,
    trim_engine_transient_caches,
)
from backend.extended_session import (  # noqa: E402
    TZ_ET,
    classify_us_session,
    evaluate_extended_guard,
    fetch_us_extended_quotes_batch,
    fetch_us_futures_overnight,
    get_us_trade_date,
    is_us_trading_day,
    trim_extended_session_memory,
)
from backend.trading_desk_bridge import (  # noqa: E402
    format_news_recency_tag,
    load_trading_desk_breaking_news,
    load_trading_desk_brief,
    load_trading_desk_live_quotes,
)
from backend.eastmoney_cn import (  # noqa: E402
    fetch_cn_em_board_leaders,
    fetch_cn_em_capital_flow,
    trim_em_memory_cache,
)
from backend.session_rotation import (  # noqa: E402
    HIGH_VOL_SPECULATIVE_SYMBOLS,
    THEMATIC_SYMBOL_META,
    compute_cn_theme_rotation,
    fetch_cn_session_rotation,
    fetch_us_session_rotation,
    lookup_symbol_theme_context,
    trim_session_rotation_memory,
)
from scripts.scan_picks import clear_scan_eval_cache, compute_pick_rank_score, scan_single_market  # noqa: E402

ETF_SHORT_CN: dict[str, str] = {
    "SPY": "SPY 标普",
    "VOO": "VOO 标普",
    "VTI": "VTI 全美",
    "RSP": "RSP 等权标普",
    "QQQ": "QQQ 纳指",
    "QQQM": "QQQM 纳指",
    "IWM": "IWM 小盘",
    "MDY": "MDY 中盘",
    "IJR": "IJR 小盘600",
    "DIA": "DIA 道指",
    "IWF": "IWF 成长",
    "IWD": "IWD 价值",
    "MTUM": "MTUM 动量",
    "QUAL": "QUAL 质量",
    "VIG": "VIG 红利成长",
    "VYM": "VYM 高股息",
    "MOAT": "MOAT 护城河",
    "SMH": "SMH 半导体",
    "SOXX": "SOXX 半导体",
    "XSD": "XSD 等权芯片",
    "XLK": "XLK 科技",
    "XLC": "XLC 通信服务",
    "IGV": "IGV 软件",
    "CIBR": "CIBR 网安",
    "HACK": "HACK 网安",
    "SKYY": "SKYY 云计算",
    "BOTZ": "BOTZ 机器人AI",
    "AIQ": "AIQ 人工智能",
    "ARKK": "ARKK 创新科技",
    "QTUM": "QTUM 量子AI",
    "XLF": "XLF 金融",
    "KBE": "KBE 银行",
    "KRE": "KRE 区域银行",
    "XLE": "XLE 能源",
    "XOP": "XOP 油气",
    "USO": "USO 原油",
    "URA": "URA 核能铀矿",
    "NLR": "NLR 核能",
    "TAN": "TAN 光伏",
    "XLV": "XLV 医疗",
    "XBI": "XBI 生物科技",
    "IBB": "IBB 纳指生科",
    "IHI": "IHI 医疗器械",
    "XLI": "XLI 工业",
    "ITA": "ITA 军工航天",
    "XAR": "XAR 航天防务",
    "PAVE": "PAVE 美国基建",
    "GRID": "GRID 智能电网",
    "JETS": "JETS 航空",
    "XLY": "XLY 可选消费",
    "XRT": "XRT 零售",
    "ITB": "ITB 住宅建筑",
    "XHB": "XHB 房屋建筑",
    "XLP": "XLP 必选消费",
    "SCHD": "SCHD 红利",
    "XLU": "XLU 公用事业",
    "XLB": "XLB 材料",
    "COPX": "COPX 铜矿",
    "CPER": "CPER 铜",
    "XME": "XME 采矿",
    "LIT": "LIT 锂电",
    "IYR": "IYR 地产",
    "TLT": "TLT 长债",
    "IEF": "IEF 中债",
    "SHY": "SHY 短债",
    "SGOV": "SGOV 现金短债",
    "BIL": "BIL 短债",
    "AGG": "AGG 综合债",
    "LQD": "LQD 投资级债",
    "TIP": "TIP 通胀债",
    "GLD": "GLD 黄金",
    "SLV": "SLV 白银",
    "GDX": "GDX 金矿",
    "GDXJ": "GDXJ 中小金矿",
    "SIL": "SIL 银矿",
    "DBC": "DBC 大宗商品",
    "USMV": "USMV 低波",
    "SPLV": "SPLV 标普低波",
    "EFA": "EFA 发达市场",
    "EEM": "EEM 新兴市场",
    "EWJ": "EWJ 日本",
    "EWY": "EWY 韩国",
    "EWT": "EWT 台湾",
    "INDA": "INDA 印度",
    "VGK": "VGK 欧洲",
    "EWZ": "EWZ 巴西",
    "HYG": "HYG 高收益债",
    "510300.SH": "沪深300ETF",
    "510050.SH": "上证50ETF",
    "510180.SH": "上证180ETF",
    "159338.SZ": "中证A500ETF",
    "512050.SH": "A500ETF",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "563300.SH": "中证2000",
    "159915.SZ": "创业板",
    "159949.SZ": "创业板50",
    "588000.SH": "科创50",
    "588080.SH": "科创板50",
    "588800.SH": "科创100",
    "588200.SH": "科创芯片",
    "512480.SH": "半导体ETF",
    "512760.SH": "芯片ETF",
    "159995.SZ": "芯片ETF(深)",
    "561980.SH": "半导体设备",
    "159516.SZ": "半导体设备(深)",
    "515000.SH": "科技ETF",
    "159819.SZ": "人工智能ETF",
    "515230.SH": "软件ETF",
    "159852.SZ": "软件ETF(深)",
    "516510.SH": "云计算ETF",
    "159732.SZ": "消费电子ETF",
    "515260.SH": "电子ETF",
    "515880.SH": "通信ETF",
    "515050.SH": "5G通信ETF",
    "512980.SH": "传媒ETF",
    "159869.SZ": "游戏ETF",
    "516010.SH": "游戏ETF(沪)",
    "512010.SH": "医药ETF",
    "512170.SH": "医疗ETF",
    "159992.SZ": "创新药ETF",
    "512290.SH": "生物医药ETF",
    "512800.SH": "银行ETF",
    "512660.SH": "军工ETF",
    "512670.SH": "国防ETF",
    "512710.SH": "军工龙头ETF",
    "515790.SH": "光伏ETF",
    "516160.SH": "新能源ETF",
    "159755.SZ": "电池ETF",
    "515030.SH": "新能源车ETF",
    "562500.SH": "机器人ETF",
    "159770.SZ": "机器人ETF(深)",
    "512690.SH": "酒ETF",
    "515170.SH": "食品饮料ETF",
    "159928.SZ": "消费ETF",
    "512880.SH": "证券ETF",
    "512070.SH": "证券保险ETF",
    "518880.SH": "黄金ETF",
    "517520.SH": "黄金股ETF",
    "512400.SH": "有色金属ETF",
    "516780.SH": "稀土ETF",
    "516020.SH": "化工ETF",
    "515210.SH": "钢铁ETF",
    "515220.SH": "煤炭ETF",
    "561360.SH": "石油ETF",
    "159611.SZ": "电力ETF",
    "512200.SH": "房地产ETF",
    "510880.SH": "红利ETF",
    "512890.SH": "红利低波ETF",
    "515080.SH": "中证红利ETF",
    "515180.SH": "红利易方达",
    "563020.SH": "红利低波100",
    "513100.SH": "纳指ETF(QDII)",
    "159941.SZ": "纳指广发(QDII)",
    "513500.SH": "标普500(QDII)",
    "513180.SH": "恒生科技ETF",
    "513330.SH": "恒生互联网",
    "513050.SH": "中概互联ETF",
    "513120.SH": "港股创新药",
    "513060.SH": "恒生医疗ETF",
    "513630.SH": "港股红利ETF",
    "513520.SH": "日经ETF",
    "511010.SH": "国债ETF",
    "511260.SH": "十年国债ETF",
    "511090.SH": "30年国债ETF",
    "511360.SH": "短融ETF",
}

TZ_CN = timezone(timedelta(hours=8))
DATA_DIR = APP_ROOT / "data"
PICKS_DIR = DATA_DIR / "daily_picks"
SCHEDULE_CONFIG_PATH = DATA_DIR / "schedule_config.json"
SCHEDULER_STATE_PATH = DATA_DIR / "scheduler_state.json"

DEFAULT_SCHEDULE_CONFIG: dict[str, Any] = {
    "enabled": True,
    "timezone": "UTC+8",
    "weekdays_only": True,
    "cn_times": ["10:15", "14:45"],
    "us_times": ["22:00", "23:15"],
    "top_n": 10,
    "us_equity": 500_000.0,
    "cn_equity": 1_000_000.0,
    "risk_pct": 0.5,
}

_PICKS_LOCK = threading.RLock()
_MARKET_EXEC_LOCKS: dict[str, threading.RLock] = {
    "US": threading.RLock(),
    "CN": threading.RLock(),
}
_RUN_IN_PROGRESS: dict[str, bool] = {"US": False, "CN": False}
_LIVE_INTEGRITY_TTL_SEC = 30.0
_LIVE_INTEGRITY_CACHE: dict[str, tuple[float, str, dict[str, Any]]] = {}
_META_MAP_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}
_LIVE_FUND_STORE: FundamentalsStore | None = None
_LIVE_CALIBRATION: dict[str, Any] | None = None


def release_rebalance_memory(market: str | None = None) -> dict[str, Any]:
    """Release transient rebalance dicts/DataFrames, compact idle equity frames, run GC, and trim glibc arenas."""
    global _LIVE_FUND_STORE
    mkt_arg = (market or "ALL").strip().upper()
    with _PICKS_LOCK:
        _LIVE_FUND_STORE = None
        if mkt_arg in {"US", "CN"}:
            _META_MAP_CACHE.pop(mkt_arg, None)
            _LIVE_INTEGRITY_CACHE.pop(mkt_arg, None)
        else:
            _META_MAP_CACHE.clear()
            _LIVE_INTEGRITY_CACHE.clear()
    for trim_fn in (
        lambda: clear_scan_eval_cache(mkt_arg if mkt_arg in {"US", "CN"} else None),
        trim_cn_l0_memory_cache,
        trim_universe_pool_memory,
        trim_cn_market_intel_memory,
        trim_em_memory_cache,
        lambda: trim_engine_transient_caches(drop_fund_store=True),
        trim_conviction_memory_caches,
        trim_pick_ledger_memory,
        trim_event_calendar_memory,
        trim_extended_session_memory,
        trim_cn_national_team_memory,
        trim_session_rotation_memory,
        trim_holding_lifecycle_memory,
    ):
        try:
            trim_fn()
        except Exception:
            pass
    evicted_frames = 0
    for tm in ("US", "CN"):
        try:
            cache_obj = get_us_universe_cache() if tm == "US" else get_cn_universe_cache()
            evicted_frames += int(
                cache_obj.trim_transient_buffers(drop_spots=(tm == mkt_arg or mkt_arg == "ALL"), compact_equity_frames=True)
                or 0
            )
        except Exception:
            pass
    collected = gc.collect() + gc.collect()
    trimmed = False
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            trimmed = bool(libc.malloc_trim(0))
        except Exception:
            trimmed = False
    return {
        "market": mkt_arg,
        "evicted_equity_frames": int(evicted_frames),
        "gc_collected": int(collected),
        "malloc_trimmed": bool(trimmed),
    }


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via same-directory temp file + os.replace to prevent torn JSON reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _slot_sort_key(slot_key: str) -> tuple[str, str, str]:
    """Chronological sort key for 'MKT:YYYY-MM-DD:HH:MM' so pruning never drops CN slots before US."""
    parts = str(slot_key or "").split(":", 2)
    if len(parts) == 3:
        return (parts[1], parts[2], parts[0])
    return ("", "", str(slot_key or ""))
_STAGE_LABELS_CN: dict[str, str] = {
    "queued": "准备扫描",
    "loading_cache": "读取本地缓存",
    "fetching_live": "拉取实时行情",
    "computing_regime": "测算大盘气候与RRG",
    "evaluating": "六大打法量化粗筛",
    "valuing_and_news": "核验估值折价与盘面催化",
    "pm_synthesizing": "买方首席合议与组合配仓",
    "saving": "写入推票快照",
    "done": "扫描完成",
    "error": "扫描失败",
}
_RUN_PROGRESS: dict[str, dict[str, Any]] = {
    "US": {"running": False, "stage": "idle", "stage_label": "空闲", "done": 0, "total": 0, "elapsed_sec": 0.0, "error": ""},
    "CN": {"running": False, "stage": "idle", "stage_label": "空闲", "done": 0, "total": 0, "elapsed_sec": 0.0, "error": ""},
}


def _set_progress(
    market: str,
    stage: str,
    done: int = 0,
    total: int = 0,
    *,
    running: bool | None = None,
    started_at: float | None = None,
    error: str = "",
    mode: str | None = None,
) -> None:
    with _PICKS_LOCK:
        cur = _RUN_PROGRESS.setdefault(market, {})
        if running is not None:
            cur["running"] = running
        if started_at is not None:
            cur["started_mono"] = started_at
        if mode is not None:
            cur["mode"] = mode
        t0 = float(cur.get("started_mono") or time.monotonic())
        cur["stage"] = stage
        cur["stage_label"] = _STAGE_LABELS_CN.get(stage, stage)
        cur["done"] = int(done)
        cur["total"] = int(total)
        cur["elapsed_sec"] = round(max(0.0, time.monotonic() - t0), 1)
        cur["error"] = error
        cur["updated_at"] = datetime.now(TZ_CN).strftime("%H:%M:%S")


def get_picks_run_status(market: str | None = None) -> dict[str, Any]:
    with _PICKS_LOCK:
        def _clean_item(mkt: str) -> dict[str, Any]:
            st = dict(_RUN_PROGRESS.get(mkt, {}))
            t0 = st.pop("started_mono", None)
            if st.get("running") and t0 is not None:
                st["elapsed_sec"] = round(max(0.0, time.monotonic() - float(t0)), 1)
            return st

        if market and market.upper() in {"US", "CN"}:
            return _clean_item(market.upper())
        return {"US": _clean_item("US"), "CN": _clean_item("CN")}


_RRG_BRACKET_RE = re.compile(r"RRG\s*\[(LEADING|IMPROVING_CROSS|IMPROVING|WEAKENING|LAGGING|NEUTRAL)\](\s*象限)?")
_RAW_SMC_ENUM_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in SMC_SHORT_CN.keys() if "_" in k) + r")\b"
)
_RAW_REGIME_ENUM_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in REGIME_SHORT_CN.keys()) + r")\b"
)


def _clean_text(s: str) -> str:
    txt = (s or "").replace("\u51b0\u795e", "")
    if not txt:
        return ""
    txt = _RRG_BRACKET_RE.sub(
        lambda m: f"RRG {RRG_SHORT_CN.get(m.group(1), m.group(1))}{'象限' if m.group(2) else ''}",
        txt,
    )
    txt = _RAW_SMC_ENUM_RE.sub(lambda m: SMC_SHORT_CN.get(m.group(1), m.group(1)), txt)
    txt = _RAW_REGIME_ENUM_RE.sub(lambda m: REGIME_SHORT_CN.get(m.group(1), m.group(1)), txt)
    return txt


def _parse_hhmm_list(raw: Any, fallback: list[str], *, strict: bool = False) -> list[str]:
    if isinstance(raw, str):
        parts = [x.strip() for x in re.split(r"[,，;\s]+", raw) if x.strip()]
    elif isinstance(raw, list):
        parts = [str(x).strip() for x in raw if str(x).strip()]
    else:
        return list(fallback)
    valid: list[str] = []
    invalid: list[str] = []
    for p in parts:
        m = re.match(r"^(\d{1,2}):(\d{2})$", p)
        if not m:
            invalid.append(p)
            continue
        hh, mm = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            fmt = f"{hh:02d}:{mm:02d}"
            if fmt not in valid:
                valid.append(fmt)
        else:
            invalid.append(p)
    if strict and parts and (invalid or not valid):
        raise ValueError(f"时间格式无效({', '.join(invalid or parts)})，请使用 24 小时制 HH:MM，例如 14:50 或 22:00, 23:15")
    return sorted(valid) if valid else list(fallback)


def load_schedule_config() -> dict[str, Any]:
    cfg = dict(DEFAULT_SCHEDULE_CONFIG)
    if SCHEDULE_CONFIG_PATH.exists():
        try:
            saved = json.loads(SCHEDULE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    cfg["cn_times"] = _parse_hhmm_list(cfg.get("cn_times"), DEFAULT_SCHEDULE_CONFIG["cn_times"])
    cfg["us_times"] = _parse_hhmm_list(cfg.get("us_times"), DEFAULT_SCHEDULE_CONFIG["us_times"])
    cfg["enabled"] = bool(cfg.get("enabled", True))
    cfg["weekdays_only"] = bool(cfg.get("weekdays_only", True))
    cfg["top_n"] = max(1, min(12, int(cfg.get("top_n", 10) or 10)))
    cfg["us_equity"] = max(1000.0, float(cfg.get("us_equity", 500_000.0) or 500_000.0))
    cfg["cn_equity"] = max(1000.0, float(cfg.get("cn_equity", 1_000_000.0) or 1_000_000.0))
    cfg["risk_pct"] = max(0.1, min(5.0, float(cfg.get("risk_pct", 0.5) or 0.5)))
    return cfg


def save_schedule_config(patch: dict[str, Any]) -> dict[str, Any]:
    with _PICKS_LOCK:
        cfg = load_schedule_config()
        if "enabled" in patch:
            cfg["enabled"] = bool(patch["enabled"])
        if "weekdays_only" in patch:
            cfg["weekdays_only"] = bool(patch["weekdays_only"])
        if "cn_times" in patch:
            cfg["cn_times"] = _parse_hhmm_list(patch["cn_times"], cfg["cn_times"], strict=True)
        if "us_times" in patch:
            cfg["us_times"] = _parse_hhmm_list(patch["us_times"], cfg["us_times"], strict=True)
        if "top_n" in patch:
            cfg["top_n"] = max(1, min(12, int(patch["top_n"])))
        if "us_equity" in patch:
            cfg["us_equity"] = max(1000.0, float(patch["us_equity"]))
        if "cn_equity" in patch:
            cfg["cn_equity"] = max(1000.0, float(patch["cn_equity"]))
        if "risk_pct" in patch:
            cfg["risk_pct"] = max(0.1, min(5.0, float(patch["risk_pct"])))

        _atomic_write_text(SCHEDULE_CONFIG_PATH, json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
        _LIVE_INTEGRITY_CACHE.clear()
        return cfg


def _resolve_market_trade_date(market: str, now_utc: datetime | None = None) -> str:
    """Resolve the canonical exchange trading date (never a weekend/holiday, never cross-midnight Beijing skew)."""
    cur_utc = now_utc or datetime.now(timezone.utc)
    if cur_utc.tzinfo is None:
        cur_utc = cur_utc.replace(tzinfo=timezone.utc)
    mkt = market.upper()
    if mkt == "US":
        from backend.extended_session import get_last_us_trading_day

        us_sess = classify_us_session(cur_utc.astimezone(TZ_ET))
        if us_sess.get("session") == "NIGHT_SESSION":
            return str(us_sess.get("trade_date") or get_us_trade_date(cur_utc).isoformat())
        return get_last_us_trading_day(cur_utc.astimezone(TZ_ET).date()).isoformat()
    return get_last_cn_trading_day(cur_utc.astimezone(TZ_CN).date()).isoformat()


def compute_next_run_times(cfg: dict[str, Any], now_cn: datetime | None = None) -> dict[str, str]:
    """Compute next upcoming Beijing-time scheduled trigger for CN and US (holiday & weekend aware)."""
    now = now_cn or datetime.now(TZ_CN)
    out: dict[str, str] = {}
    if not cfg.get("enabled", True):
        return {"CN": "已暂停自动推票", "US": "已暂停自动推票"}

    weekdays_only = bool(cfg.get("weekdays_only", True))
    for mkt, key in (("CN", "cn_times"), ("US", "us_times")):
        slots = cfg.get(key) or []
        best: datetime | None = None
        for day_offset in range(0, 20):
            cand_day = now.date() + timedelta(days=day_offset)
            if mkt == "CN":
                if weekdays_only and not is_cn_trading_day(cand_day):
                    continue
            for hhmm in slots:
                hh, mm = map(int, hhmm.split(":"))
                cand_dt = datetime(cand_day.year, cand_day.month, cand_day.day, hh, mm, tzinfo=TZ_CN)
                if cand_dt <= now:
                    continue
                if mkt == "US" and weekdays_only:
                    cand_et_day = cand_dt.astimezone(TZ_ET).date()
                    if not is_us_trading_day(cand_et_day):
                        continue
                if best is None or cand_dt < best:
                    best = cand_dt
            if best is not None:
                break
        out[mkt] = best.strftime("%Y-%m-%d %H:%M UTC+8") if best else "未配置时段"
    return out


def _is_headline_relevant(sym: str, name: str, title: str, summary: str = "") -> bool:
    return is_headline_relevant(sym, name, title, summary)


def _fetch_fast_headlines_batch(
    market: str,
    items: list[dict[str, Any]],
    max_workers: int = 6,
    *,
    allow_network: bool = True,
) -> dict[str, str]:
    """Fetch 1 fresh, strictly relevant localized headline per finalist candidate."""
    if not items or not allow_network:
        return {}
    out: dict[str, str] = {}

    def _one(it: dict[str, Any]) -> tuple[str, str]:
        sym = it["symbol"]
        nm = it.get("name", sym)
        try:
            pack = _get_cached_news(market, sym, nm, force=False)
            arr = (pack or {}).get("items") or []
            for cand in arr[:6]:
                t = str(cand.get("title") or "")
                s = str(cand.get("summary") or "")
                if t and _is_headline_relevant(sym, nm, t, s):
                    rec = str(cand.get("recency_tag") or "")
                    rec_bit = f"{rec} " if rec else ""
                    return sym, f"{rec_bit}[{cand.get('tag', '快讯')}] {t}"
        except Exception:
            pass
        return sym, ""

    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        futs = [pool.submit(_one, it) for it in items[:14]]
        for fut in as_completed(futs):
            try:
                sym, title = fut.result(timeout=4.5)
                if title:
                    out[sym] = title
            except Exception:
                pass
    return out


def _build_quant_signals_and_badges(
    item: dict[str, Any],
    *,
    market: str,
    category: str,
    prev_signals: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Assemble Wave 1-4 quant strategy signals & concise UI badges without mutating raw scores."""
    tp = item.get("trade_plan") or {}
    fund = item.get("fundamentals") or {}
    f_metrics = fund.get("metrics") or {}
    gpa_q = f_metrics.get("gpa_quality") or {}
    pead_sc = fund.get("pead_sue_car") or {}

    qs: dict[str, Any] = {}
    if isinstance(prev_signals, dict):
        qs.update(prev_signals)
    if isinstance(item.get("quant_signals"), dict):
        qs.update(item["quant_signals"])
    pod_meta = item.get("strategy_pod") if isinstance(item.get("strategy_pod"), dict) else None
    if pod_meta and pod_meta.get("pod_id"):
        qs["pod_id"] = pod_meta.get("pod_id")
        qs["pod_ids"] = list(pod_meta.get("pod_ids") or [pod_meta["pod_id"]])
        qs["tactical_tag"] = pod_meta.get("tactical_tag")
        qs["pod_in_buy_zone"] = bool(pod_meta.get("in_buy_zone"))

    if qs.get("z_avwap_low60") is None and tp.get("z_avwap_low60") is not None:
        qs["z_avwap_low60"] = tp.get("z_avwap_low60")
    if "avwap_sweet_spot" not in qs and "avwap_sweet_spot" in tp:
        qs["avwap_sweet_spot"] = bool(tp.get("avwap_sweet_spot"))
    if "avwap_overheat" not in qs and "avwap_overheat" in tp:
        qs["avwap_overheat"] = bool(tp.get("avwap_overheat"))
    if qs.get("chandelier_ratchet") is None and tp.get("chandelier_ratchet") is not None:
        qs["chandelier_ratchet"] = tp.get("chandelier_ratchet")
    if qs.get("supertrend_stop") is None and tp.get("supertrend_stop") is not None:
        qs["supertrend_stop"] = tp.get("supertrend_stop")
    if qs.get("adx14") is None and tp.get("adx14") is not None:
        qs["adx14"] = tp.get("adx14")
    if not qs.get("gpa_tier") and gpa_q.get("tier"):
        qs["gpa_tier"] = gpa_q.get("tier")
        qs["gpa_metric"] = gpa_q.get("metric_used")
        qs["gpa_value"] = gpa_q.get("gpa_value")
    if "pead_sue_car_pass" not in qs and pead_sc:
        qs["pead_sue_car_pass"] = bool(pead_sc.get("pead_sue_car_pass"))
        qs["pead_car_pct"] = pead_sc.get("car_m1_p1_pct")
        qs["pead_sue_price"] = pead_sc.get("sue_price")

    badges: list[dict[str, str]] = []
    mkt_u = str(market).upper()
    track_info = classify_asset_track(str(item.get("symbol") or ""), mkt_u, item)
    is_etf = bool(track_info["is_etf"])
    if is_etf:
        is_t0_etf = bool(track_info["is_intraday_t0"])
        settle_lbl = str(track_info["etf_settlement_label"] or ("T+0回转" if is_t0_etf else "行业/宽基ETF"))
        badges.append({
            "key": "etf_settlement",
            "label": f"ETF·{settle_lbl}" if is_t0_etf else settle_lbl,
            "tone": "sage" if is_t0_etf else "slate",
            "tip": (
                "具备真实日内 T+0 回转交收属性（美股ETF或A股跨境QDII/债券/黄金商品ETF）"
                if is_t0_etf
                else "A股股票型ETF（按交易所真实规则为 T+1 交收，免除单票估值/财报与套牢盘惩罚）"
            ),
        })

    if qs.get("donchian_break55"):
        badges.append({
            "key": "donchian",
            "label": "Donchian 55D突破" if mkt_u == "US" else "55D通道突破(参考)",
            "tone": "sage" if mkt_u == "US" else "slate",
            "tip": "#24 滞后55日唐奇安通道突破（Wave 3 美股OOS t=4.10验证通过）",
        })
    elif qs.get("donchian_break20"):
        badges.append({
            "key": "donchian",
            "label": "Donchian 20D突破" if mkt_u == "US" else "20D通道突破(参考)",
            "tone": "sage" if mkt_u == "US" else "slate",
            "tip": "#24 滞后20日唐奇安通道突破（Wave 3 美股OOS t=4.10验证通过）",
        })

    z_val = qs.get("z_avwap_low60")
    if qs.get("avwap_sweet_spot"):
        z_txt = f" ({float(z_val):+.2f}σ)" if z_val is not None else ""
        badges.append({
            "key": "z_avwap",
            "label": f"AVWAP甜区{z_txt}",
            "tone": "sage",
            "tip": "#37 现价处于60日低点AVWAP上方0~1.2σ机构成本击球甜区",
        })
    elif qs.get("avwap_overheat"):
        z_txt = f" ({float(z_val):+.1f}σ)" if z_val is not None else ""
        badges.append({
            "key": "z_avwap",
            "label": f"AVWAP偏热{z_txt}",
            "tone": "ochre",
            "tip": "#37 现价偏离AVWAP>=2.2σ，防追高回落",
        })

    gpa_tier = str(qs.get("gpa_tier") or "")
    pead_ok = bool(qs.get("pead_sue_car_pass"))
    if pead_ok and gpa_tier == "HIGH":
        badges.append({
            "key": "pead_gpa",
            "label": "PEAD×GP/A双优",
            "tone": "sage",
            "tip": "#40 价格标准化SUE+CAR[-1,+1]共振叠加 #42 GP/A高质量（Wave 4 OOS PF=2.48）",
        })
    elif pead_ok:
        car_v = qs.get("pead_car_pct")
        badges.append({
            "key": "pead_gpa",
            "label": f"PEAD SUE+CAR{f' {float(car_v):+.1f}%' if car_v is not None else ''}",
            "tone": "sage",
            "tip": "#40 价格标准化SUE达标且财报窗口CAR[-1,+1]为正",
        })
    elif gpa_tier == "HIGH":
        badges.append({
            "key": "pead_gpa",
            "label": "GP/A高毛利",
            "tone": "sage",
            "tip": f"#42 毛盈利质量因子优质（{qs.get('gpa_metric') or 'GP/A'}）",
        })
    elif gpa_tier == "LOW" and not is_etf:
        badges.append({
            "key": "pead_gpa",
            "label": "GP/A偏薄",
            "tone": "ochre",
            "tip": "#42 盈利质量处于较低分位，已降权处理",
        })

    if qs.get("high_ivol_top_decile") and category != "hedge":
        badges.append({
            "key": "ivol",
            "label": "高IVOL警戒(前10%)",
            "tone": "ochre",
            "tip": "#44 60日残差特质波动率处于全市场最高10%，已做进攻排序降权",
        })
    elif category == "hedge" and (
        qs.get("defensive_low_vol")
        or (qs.get("low_vol_defensive_rank") is not None and float(qs["low_vol_defensive_rank"]) >= 0.70)
    ):
        badges.append({
            "key": "ivol",
            "label": "低波防御优选",
            "tone": "sage",
            "tip": "#44 252D低波/60D低IVOL防御因子优选（Wave 4 CN防守Sharpe 1.15）",
        })

    if is_etf and category != "hedge":
        if qs.get("tsmom_bull"):
            badges.append({
                "key": "tsmom",
                "label": "TSMOM顺风",
                "tone": "sage",
                "tip": f"#29 1M/3M/12M复合TSMOM为正（{qs.get('tsmom_composite_pct')}%）",
            })
        elif qs.get("tsmom_bear_gate"):
            badges.append({
                "key": "tsmom",
                "label": "TSMOM熊市门控",
                "tone": "terra",
                "tip": f"#29 1M/3M/12M复合TSMOM为负（{qs.get('tsmom_composite_pct')}%），已触发防御降权",
            })

    sp_badge = item.get("strategy_pod") if isinstance(item.get("strategy_pod"), dict) else None
    if not is_etf and sp_badge and sp_badge.get("pod_id"):
        sp_tag = str(sp_badge.get("tactical_tag") or sp_badge.get("pod_label") or sp_badge.get("pod_id")).strip()
        badges.append({
            "key": "strategy_pod",
            "label": f"Pod·{sp_tag}",
            "tone": "sage",
            "tip": f"Phase 3B 正交战术算子命中：{sp_badge.get('pod_id')}（{sp_tag}）",
        })

    if qs.get("squeeze_on"):
        badges.append({
            "key": "squeeze",
            "label": "BB/KC挤压",
            "tone": "slate",
            "tip": "#28/#31 布林带收缩进肯特纳通道，波动率挤压蓄势",
        })
    elif qs.get("adx_strong_trend") and qs.get("adx14") is not None:
        badges.append({
            "key": "adx",
            "label": f"ADX趋势 {float(qs['adx14']):.0f}",
            "tone": "slate",
            "tip": "#27 ADX(14)>=22 且 +DI>-DI 多头趋势确认",
        })

    return qs, badges


_CANONICAL_POD_KEYS: dict[str, tuple[str, ...]] = {
    "US": ("US_PEAD_AVWAP", "US_VCP_PIVOT", "US_CONNORS_MR", "etf_momentum"),
    "CN": ("CN_LEADER_FIRST_YIN", "CN_FREEZE_SURVIVOR", "CN_20CM_HTF", "CN_LOCK_LEFT_PEAK", "CN_ETF_SQUEEZE_FLOW", "etf_momentum"),
}
_PHASE3B_EQUITY_CORE_PODS: dict[str, tuple[str, ...]] = {
    "US": ("US_PEAD_AVWAP", "US_VCP_PIVOT", "US_CONNORS_MR"),
    "CN": ("CN_LEADER_FIRST_YIN", "CN_FREEZE_SURVIVOR", "CN_20CM_HTF"),
}


def _extract_card_pod_ids(card: Any) -> set[str]:
    if not isinstance(card, dict):
        return set()
    out: set[str] = set()
    sp = card.get("strategy_pod")
    if isinstance(sp, dict):
        pid = str(sp.get("pod_id") or "").strip()
        if pid:
            out.add(pid)
        for p_item in (sp.get("pod_ids") or []):
            ps = str(p_item or "").strip()
            if ps:
                out.add(ps)
    direct_pid = str(card.get("pod_id") or "").strip()
    if direct_pid:
        out.add(direct_pid)
    return out


def _build_pod_hit_counts(
    market: str,
    *,
    orthogonal_pod_routing: dict[str, Any] | None = None,
    top_picks: list[dict[str, Any]] | None = None,
    etf_top_picks: list[dict[str, Any]] | None = None,
    surfaced_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build explicit Phase 3B per-Pod full-universe & final-seat hit telemetry (`pod_hit_counts`)."""
    mkt_u = "US" if str(market).upper() == "US" else "CN"
    tp_list = [x for x in (top_picks or []) if isinstance(x, dict)]
    etf_list = [x for x in (etf_top_picks or []) if isinstance(x, dict)]
    seen_surf: set[str] = set()
    uniq_surf: list[dict[str, Any]] = []
    for it in (surfaced_items or (tp_list + etf_list)):
        if not isinstance(it, dict):
            continue
        s_u = str(it.get("symbol") or "").upper()
        if s_u and s_u not in seen_surf:
            seen_surf.add(s_u)
            uniq_surf.append(it)

    routing_aud = (orthogonal_pod_routing or {}).get("routing_audit")
    raw_trig = routing_aud.get("pod_trigger_counts") if isinstance(routing_aud, dict) else {}
    trig_map: dict[str, int] = (
        {str(k): int(v or 0) for k, v in raw_trig.items() if str(k).strip()}
        if isinstance(raw_trig, dict)
        else {}
    )

    ordered_pods: list[str] = list(_CANONICAL_POD_KEYS[mkt_u])
    for extra_k in trig_map:
        if extra_k not in ordered_pods:
            ordered_pods.append(extra_k)
    for card_c in uniq_surf:
        for c_pid in sorted(_extract_card_pod_ids(card_c)):
            if c_pid not in ordered_pods:
                ordered_pods.append(c_pid)

    by_pod: dict[str, dict[str, int]] = {}
    for pid in ordered_pods:
        tp_hits = sum(1 for c in tp_list if pid in _extract_card_pod_ids(c))
        etf_hits = sum(1 for c in etf_list if pid in _extract_card_pod_ids(c))
        surf_hits = sum(1 for c in uniq_surf if pid in _extract_card_pod_ids(c))
        univ_hits = max(int(trig_map.get(pid, 0)), surf_hits)
        by_pod[pid] = {
            "universe_hits": univ_hits,
            "top_picks_hits": tp_hits,
            "etf_top_picks_hits": etf_hits,
            "surfaced_hits": surf_hits,
        }

    core_pods = _PHASE3B_EQUITY_CORE_PODS[mkt_u]
    regime_gated: dict[str, str] = {}
    if mkt_u == "CN" and isinstance(routing_aud, dict):
        if routing_aud.get("sentiment_freeze"):
            regime_gated["CN_LEADER_FIRST_YIN"] = "SENTIMENT_FREEZE_CIRCUIT_BREAKER"
            regime_gated["CN_20CM_HTF"] = "SENTIMENT_FREEZE_CIRCUIT_BREAKER"
        elif routing_aud.get("sentiment_crowded") or str(routing_aud.get("sentiment_level") or "").upper() == "OVERHEAT":
            regime_gated["CN_LEADER_FIRST_YIN"] = "OVERHEAT_CIRCUIT_BREAKER"
    res_counts: dict[str, Any] = {
        "market": mkt_u,
        "phase3b_core_pods": {pid: by_pod[pid]["universe_hits"] for pid in core_pods if pid in by_pod},
        "total_universe_pod_hits": sum(v["universe_hits"] for v in by_pod.values()),
        "equity_universe_pod_hits": sum(
            v["universe_hits"]
            for k, v in by_pod.items()
            if k not in {"etf_momentum", "CN_ETF_SQUEEZE_FLOW"}
        ),
        "top_picks_pod_hits": sum(1 for c in tp_list if _extract_card_pod_ids(c)),
        "etf_top_picks_pod_hits": sum(1 for c in etf_list if _extract_card_pod_ids(c)),
        "by_pod": by_pod,
    }
    if regime_gated:
        res_counts["regime_gated_pods"] = regime_gated
    return res_counts


def _build_quant_strategy_summary(
    market: str,
    regime_info: dict[str, Any],
    portfolio_meta: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    orthogonal_pod_routing: dict[str, Any] | None = None,
    pod_hit_counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize Wave 1-4 strategy fusion telemetry across surfaced picks."""
    det = (regime_info or {}).get("details") or {}
    sh = (portfolio_meta or {}).get("shadow_hrp") or {}
    cppi = (portfolio_meta or {}).get("cppi_throttle") or {}
    dm_sw = det.get("dm_crash_switch") or {}
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for it in items:
        sym = str(it.get("symbol") or "").upper()
        if sym and sym not in seen:
            seen.add(sym)
            uniq.append(it)

    return {
        "market": str(market).upper(),
        "total_surfaced": len(uniq),
        "pod_hits": sum(1 for x in uniq if isinstance(x.get("strategy_pod"), dict) and x["strategy_pod"].get("pod_id")),
        "donchian_hits": sum(1 for x in uniq if (x.get("quant_signals") or {}).get("donchian_break20") or (x.get("quant_signals") or {}).get("donchian_break55")),
        "avwap_sweet_hits": sum(1 for x in uniq if (x.get("quant_signals") or {}).get("avwap_sweet_spot")),
        "pead_gpa_hits": sum(1 for x in uniq if (x.get("quant_signals") or {}).get("pead_sue_car_pass") or (x.get("quant_signals") or {}).get("gpa_tier") == "HIGH"),
        "high_ivol_flagged": sum(1 for x in uniq if (x.get("quant_signals") or {}).get("high_ivol_top_decile")),
        "low_vol_def_hits": sum(
            1 for x in uniq
            if x.get("category") == "hedge" and (
                (x.get("quant_signals") or {}).get("defensive_low_vol")
                or ((x.get("quant_signals") or {}).get("low_vol_defensive_rank") is not None and float((x.get("quant_signals") or {}).get("low_vol_defensive_rank")) >= 0.70)
            )
        ),
        "tsmom_bull_hits": sum(1 for x in uniq if x.get("asset_class") == "etf" and (x.get("quant_signals") or {}).get("tsmom_bull")),
        "tsmom_bear_gated": sum(1 for x in uniq if x.get("asset_class") == "etf" and (x.get("quant_signals") or {}).get("tsmom_bear_gate")),
        "vix_vix3m": det.get("vix_vix3m"),
        "dm_crash_switch": dm_sw,
        "hrp_mode": sh.get("mode", "shadow"),
        "vol_target_mode": sh.get("vol_target_mode", "shadow"),
        "vol_target_scalar": sh.get("vol_target_scalar"),
        "portfolio_vol_eff_ann": sh.get("portfolio_vol_eff_ann"),
        "cppi_scale": cppi.get("scale", 1.0),
        "sentiment_crowded": bool(
            det.get("cn_sentiment_crowded")
            or (isinstance(det.get("cn_sentiment"), dict) and det["cn_sentiment"].get("sentiment_crowded"))
        ),
        "sentiment_crowded_reason": str(
            (det.get("cn_sentiment") or {}).get("sentiment_crowded_reason") or ""
        ) if isinstance(det.get("cn_sentiment"), dict) else "",
        "orthogonal_pod_seats": int((orthogonal_pod_routing or {}).get("allocated_seat_count") or 0),
        "pod_hit_counts": pod_hit_counts,
    }


def _enrich_pick_item(
    item: dict[str, Any],
    market: str,
    regime: dict[str, Any],
    cfg: dict[str, Any],
    *,
    macro_budget_pct: int = 65,
    mainlines: dict[str, dict[str, Any]] | None = None,
    us_val_map: dict[str, dict[str, Any]] | None = None,
    cn_cluster_pe: dict[str, float] | None = None,
    ext_map: dict[str, dict[str, Any]] | None = None,
    us_session: dict[str, Any] | None = None,
    news_map: dict[str, str] | None = None,
    llm_hints: dict[str, dict[str, Any]] | None = None,
    session_rotation: dict[str, Any] | None = None,
    cn_flow_map: dict[str, dict[str, Any]] | None = None,
    cn_event_map: dict[str, dict[str, Any]] | None = None,
    cn_event_audit_required: bool = False,
    us_earnings_map: dict[str, dict[str, Any]] | None = None,
    cn_report_map: dict[str, str] | None = None,
    now_dt: datetime | None = None,
    ohlcv_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    cur = "$" if market == "US" else "¥"
    if isinstance(item.get("strategy_pod"), dict) and isinstance(item.get("trade_plan"), dict):
        item = {**item, "trade_plan": dict(item["trade_plan"]), "strategy_pod": dict(item["strategy_pod"])}
        reconcile_pod_exit_with_trade_plan(item, market)
    tp = item["trade_plan"]
    ind = item["indicators"]
    fund = item["fundamentals"]
    smc = item["smc"]
    rrg = item["rrg"]
    vp = item["volume_profile"]
    trig_labels = [_clean_text(x) for x in item.get("triggered_labels", [])]

    act = item["action"]
    ext_q: dict[str, Any] | None = None
    ext_g: dict[str, Any] | None = None
    ext_overrode = False
    if market == "US" and ext_map:
        raw_eq = ext_map.get(item["symbol"])
        if raw_eq and raw_eq.get("available"):
            ext_q = dict(raw_eq)
            px = float(tp["price"])
            if px > 0:
                epx = float(ext_q["price"])
                ext_q["ref_close"] = round(px, 4)
                ext_q["chg"] = round(epx - px, 4)
                ext_q["chg_pct"] = round((epx / px - 1.0) * 100.0, 2)
            ext_g = evaluate_extended_guard(ext_q, tp, act, leveraged=bool(item.get("leveraged", False)))
            if us_session and us_session.get("is_extended") and ext_g.get("action_override"):
                act = ext_g["action_override"]
                ext_overrode = True

    norm_cl = normalize_symbol_cluster(
        market,
        item["symbol"],
        item.get("cluster", ""),
        name=str(item.get("name") or ""),
    )
    if norm_cl != item.get("cluster", ""):
        item = {**item, "cluster": norm_cl}
    ml_id, ml_full_title = resolve_symbol_mainline(
        market,
        item["symbol"],
        norm_cl,
        name=str(item.get("name") or ""),
    )
    ml_info = (mainlines or {}).get(ml_id) or {"id": ml_id, "title": ml_full_title.split(" ", 1)[-1], "full_title": ml_full_title, "score": 58}
    ml_score = int(ml_info.get("score") or 58)

    sym_u = item["symbol"].upper()
    cn_ev_risk = (cn_event_map or {}).get(sym_u) if market == "CN" else None
    track_info = classify_asset_track(sym_u, market, item)
    is_etf_flag = bool(track_info["is_etf"])
    is_equity_item = not is_etf_flag
    if item.get("asset_class") != track_info["asset_class"]:
        item = {
            **item,
            "asset_class": track_info["asset_class"],
            "asset_track": track_info["asset_track"],
            "is_etf": is_etf_flag,
            "is_intraday_t0": track_info["is_intraday_t0"],
            "etf_settlement_label": track_info["etf_settlement_label"],
        }
    if market == "CN":
        c6_u = sym_u.split(".", 1)[0]
        rep_dt_cn = (cn_report_map or {}).get(c6_u) or (cn_report_map or {}).get(sym_u)
        if cn_ev_risk is not None:
            eff_cn_ev = dict(cn_ev_risk)
            if rep_dt_cn and not eff_cn_ev.get("periodic_report_date"):
                eff_cn_ev["periodic_report_date"] = rep_dt_cn
                cn_ev_risk = eff_cn_ev
            item = {**item, "cn_event_risk": eff_cn_ev, "cn_event_audit_pending": False}
        else:
            if rep_dt_cn:
                item = {**item, "periodic_report_date": rep_dt_cn}
            if cn_event_audit_required and is_equity_item and not isinstance(item.get("cn_event_risk"), dict):
                # Anti fail-open: live CN equity missing event risk payload cannot be blindly promoted to A-tier
                item = {**item, "cn_event_audit_pending": True}
    elif market == "US" and is_equity_item:
        existing_ev = dict(item.get("event_risk")) if isinstance(item.get("event_risk"), dict) else {}
        cal_ev = (us_earnings_map or {}).get(sym_u)
        if isinstance(cal_ev, dict) and cal_ev.get("earnings_date"):
            td_cal = cal_ev.get("td_delta")
            existing_ev.update(
                {
                    "next_earnings_date": str(cal_ev["earnings_date"])[:10],
                    "td_to_earnings": td_cal,
                    "imminent_earnings": bool(td_cal is not None and 0 <= int(td_cal) <= 4),
                    "source": str(cal_ev.get("source") or "NASDAQ_PUBLIC_CAL"),
                }
            )
            if existing_ev.get("days_to_earnings") is None and td_cal is not None:
                existing_ev["days_to_earnings"] = int(td_cal)
            item = {**item, "event_risk": existing_ev}
        elif existing_ev.get("days_to_earnings") is None:
            inferred_ev = resolve_us_event_risk_from_val((us_val_map or {}).get(sym_u))
            if inferred_ev is not None:
                item = {**item, "event_risk": {**existing_ev, **inferred_ev}}

    ev_gate = evaluate_event_risk_gate(
        item,
        market=market,
        ref_date=now_dt,
        us_earnings_map=us_earnings_map,
        cn_report_map=cn_report_map,
    )
    item = {**item, "event_gate": ev_gate}
    theme_ctx = lookup_symbol_theme_context(market, sym_u, session_rotation)
    is_spec_hv = sym_u in HIGH_VOL_SPECULATIVE_SYMBOLS
    valuation = build_setup_valuation(
        market,
        item,
        us_val=(us_val_map or {}).get(sym_u),
        cn_spot_val=item.get("cn_spot_valuation"),
        cn_cluster_pe=(cn_cluster_pe or {}).get(item.get("cluster", "")),
    )

    category, cat_summary = classify_setup_category(
        item,
        valuation,
        ext_quote=ext_q,
        ext_guard=ext_g,
    )
    px_now = float(tp.get("price") or 0.0)
    buy_mid_now = 0.5 * (float(tp.get("ideal_buy_low") or px_now) + float(tp.get("ideal_buy_high") or px_now))
    ov_pct_val = 0.0 if is_etf_flag else round((vp.get("overhead_supply_pct") or 0.0) * 100.0, 1)
    rr_pack = compute_resistance_aware_rr(
        market,
        current_price=px_now,
        buy_zone_mid=buy_mid_now,
        stop_loss=float(tp.get("stop_loss") or 0.0),
        target_1=float(tp.get("target_1") or 0.0),
        target_2=float(tp.get("target_2") or 0.0),
        overhang_90d_pct=ov_pct_val,
        is_etf=is_etf_flag,
    )
    net_rr = rr_pack["effective_rr"] if rr_pack["effective_rr"] is not None else rr_pack["net_rr_market"]
    cost_bps = float(rr_pack["est_cost_bps"])
    rr_missing_reason = rr_pack["missing_reason"]
    reg_router = (regime.get("regime_router") if isinstance(regime.get("regime_router"), dict) else None) or {}
    reg_state = str(
        reg_router.get("regime_state")
        or ("RISK_ON" if str(regime.get("regime") or "").upper() == "RISK_ON" else ("RISK_OFF" if str(regime.get("regime") or "").upper() == "DEFENSIVE" else "NEUTRAL"))
    ).upper()
    pre_rs_rank = (
        item.get("full_universe_rs_pct_rank")
        if item.get("full_universe_rs_pct_rank") is not None
        else item.get("rs_pct_rank")
    )
    dual_track = evaluate_dual_track_profile(
        {**item, "valuation": valuation, "category": category, "mainline_score": ml_score},
        market=market,
        regime_state=reg_state,  # type: ignore[arg-type]
        rs_pct_rank=pre_rs_rank,
    )
    item = {
        **item,
        "net_rr_pullback": rr_pack["net_rr_pullback"],
        "dual_track": dual_track,
        "signal_track": dual_track["assigned_track"],
        "signal_track_label": dual_track["assigned_track_label"],
    }
    conv_score, conv_tier, conv_label, pillars = compute_five_pillar_conviction(
        market,
        item,
        category=category,
        valuation=valuation,
        net_rr=net_rr,
        macro_budget_pct=macro_budget_pct,
        mainline_score=ml_score,
        ext_guard=ext_g,
        theme_ctx=theme_ctx,
        rr_missing_reason=rr_missing_reason,
        signal_track=dual_track["assigned_track"],
        regime_state=reg_state,
        now_dt=now_dt,
    )

    hint = (llm_hints or {}).get(sym_u) or {}
    hint_alloc = int(hint.get("alloc_pct") or 0)
    hint_role = str(hint.get("role_label") or "").strip()
    hint_val_tag = str(hint.get("valuation_tag") or "").strip()
    hint_thesis = str(hint.get("catalyst_thesis") or "").strip()

    # Single-source conviction invariant: LLM/flow hints NEVER secretly inflate `conviction_score`
    # above the deterministic 5-pillar score used by single-stock diagnosis (`analyze_stock`).
    # LLM still controls PM thesis, explicit avoidance vetoes, and priority weights within qualified A/B picks.
    veto_obj = item.get("veto") or {}
    imminent_2d = bool(
        (market == "US" and ev_gate.get("gate_action") == "HARD_VETO")
        or is_imminent_earnings_gate(item.get("event_risk"), max_days=2)
    )
    overheat_flag = is_overheat_gated(item, ext_g)
    supply_fade_flag = is_supply_fade_gated(item)
    sharp_drop_flag = is_sharp_drop_gated(item)
    single_day_chase_flag = is_single_day_chase_gated(item, market)
    multi_day_chase_flag = is_multi_day_chase_gated(item, market)
    tactical_pb_wait_flag = bool(
        not dual_track.get("chase_exemption_active")
        and single_day_chase_flag
        and not multi_day_chase_flag
        and is_tactical_pullback_reclaim_wait(item, market, net_rr=net_rr)
    )
    cn_ev_severe_flag, cn_ev_severe_msg = is_cn_event_severe_gated(item)
    cn_tail_spike_flag = is_cn_tail_spike_gated(item)
    if ev_gate.get("gate_action") == "HARD_VETO" and ev_gate.get("lock_d_tier"):
        category = "avoid"
        conv_score = min(conv_score, 35)
    if hint_alloc == 0 and any(k in hint_role for k in ("规避", "淘汰", "禁")):
        category = "avoid"
        conv_score = min(conv_score, 35)

    # Optional Eastmoney CN main capital-flow telemetry (badge + outflow warning; never inflates conviction_score)
    em_flow = (cn_flow_map or {}).get(sym_u) if market == "CN" else None
    em_flow_warn = ""
    if isinstance(em_flow, dict):
        nf_yi = em_flow.get("net_inflow_yi")
        mr_pct = em_flow.get("main_ratio_pct")
        if nf_yi is not None and mr_pct is not None and float(nf_yi) <= -1.50 and float(mr_pct) <= -8.0:
            em_flow_warn = f"东财主力净流出 {float(nf_yi):.2f} 亿（净占比 {float(mr_pct):.1f}%），谨防资金兑现"

    # H04 / M01 / M02: Final non-overridable hard risk gate enforcement
    conv_score, conv_tier, conv_label, gate_reasons = enforce_hard_risk_gates(
        item,
        score=conv_score,
        category=category,
        net_rr=net_rr,
        ext_guard=ext_g,
        rr_missing_reason=rr_missing_reason,
        market=market,
        chase_exemption_active=bool(dual_track.get("chase_exemption_active", False)),
        now_dt=now_dt,
    )

    val_tag, val_score = build_valuation_tag_and_score(
        market,
        item,
        valuation,
        category,
        ext_quote=ext_q,
        llm_val_tag=hint_val_tag,
    )
    act = reconcile_action_with_conviction(
        act,
        conv_tier=conv_tier,
        category=category,
        price=float(tp["price"]),
        ideal_buy_high=float(tp["ideal_buy_high"]),
        veto=veto_obj,
        overheat=False if dual_track.get("chase_exemption_active") else overheat_flag,
        supply_fade=supply_fade_flag,
        imminent_2d=imminent_2d,
        sharp_drop=sharp_drop_flag,
        single_day_chase=False if dual_track.get("chase_exemption_active") else single_day_chase_flag,
        multi_day_chase=False if dual_track.get("chase_exemption_active") else multi_day_chase_flag,
        tail_spike=cn_tail_spike_flag,
        cn_ev_severe=cn_ev_severe_flag,
        net_rr=net_rr,
        tactical_pullback_wait=tactical_pb_wait_flag,
    )
    act_for_lbl = "BREAKOUT_ACTION" if act == "BUY_BREAKOUT" else ("IN_BUY_ZONE" if act == "BUY_NOW" else act)
    conv_label = resolve_action_consistent_conviction_label(
        conv_tier,
        act_for_lbl,
        signal_track=str(dual_track["assigned_track"]),
    )

    catalyst_note, entry_zone, action_plan = build_buyer_catalyst_and_plan(
        market,
        {**item, "action": act},
        category=category,
        tier=conv_tier,
        mainline_info=ml_info,
        valuation=valuation,
        valuation_tag=val_tag,
        net_rr=net_rr,
        ext_quote=ext_q,
        top_news_title=(news_map or {}).get(item["symbol"], ""),
        llm_thesis=hint_thesis,
        theme_ctx=theme_ctx,
        rr_missing_reason=rr_missing_reason,
        now_dt=now_dt,
    )

    fund_grade_cn = format_fund_grade_cn(fund)
    fund_clean = clean_fund_notes(fund.get("notes"))
    fund_notes = "、".join(_clean_text(n) for n in fund_clean[:3]) or "基本面中性"
    stage = item.get("stage") or {"code": "STAGE_1_BASE", "short_cn": "一阶段筑底", "tone": "neutral"}

    # Default unallocated items (such as pullback watchlists) strictly carry 0% / 0 shares;
    # only portfolio allocators assign positive position_pct & executable share counts.
    init_pct = 0.0
    if conv_tier == "D" or category == "avoid":
        init_lbl = "0% 规避 / 严禁接刀"
        init_tone = "terra"
    elif cn_ev_severe_flag:
        init_lbl = "事件/解禁排雷观察 (0%)"
        init_tone = "terra"
    elif sharp_drop_flag:
        init_lbl = "急跌防接刀 · 等止跌 (0%)"
        init_tone = "ochre"
    elif supply_fade_flag:
        init_lbl = "冲高回落警戒 · 等确认 (0%)"
        init_tone = "ochre"
    elif cn_tail_spike_flag:
        init_lbl = (
            "盘中偏离日内均价(VWAP)警惕 · 等确认 (0%)"
            if (now_dt is not None and not is_tail_session_window("CN", now_dt))
            else "尾盘急拉警惕 · 等确认 (0%)"
        )
        init_tone = "ochre"
    elif (not dual_track.get("chase_exemption_active")) and (single_day_chase_flag or multi_day_chase_flag or overheat_flag):
        init_lbl = "急涨忌追 · 等回踩 (0%)" if (single_day_chase_flag or multi_day_chase_flag) else "过热忌追 · 等回踩 (0%)"
        init_tone = "ochre"
    elif imminent_2d:
        init_lbl = "财报窗口观察 (0%)"
        init_tone = "slate"
    elif act == "WAIT_PULLBACK":
        init_lbl = "回踩观察 (0%)"
        init_tone = "slate"
    else:
        init_lbl = "观察等待 (0%)"
        init_tone = "slate"
    equity = float(cfg["us_equity"] if market == "US" else cfg["cn_equity"])
    sizing = compute_aligned_account_sizing(
        market,
        float(tp["price"]),
        float(tp["stop_loss"]),
        equity,
        float(cfg["risk_pct"]),
        position_pct=init_pct,
        position_label=init_lbl,
        atr_ratio=ind.get("atr_ratio"),
        regime_mult=float(item.get("regime_sizing_mult", 1.0)),
        leveraged=bool(item.get("leveraged", False)),
        symbol=str(item.get("symbol") or ""),
        asset_class=str(item.get("asset_class") or "equity"),
    )

    ov_pct = 0 if is_etf_flag else round((vp.get("overhead_supply_pct") or 0.0) * 100.0)
    # Phase 4.6 Risk-Field Separation:
    # - `invalidation_rule` / `risk_guard` MUST ONLY output the sole quantitative stop-loss exit condition.
    # - Overhead supply ("上方近90日套牢筹码偏重") and risk notices belong in `core_resistance_notes` (equities only).
    stop_anchor_lbl = str(tp.get("stop_loss_anchor_label") or tp.get("support_1_label") or "日线结构止损")
    invalidation_rule = str(
        item.get("invalidation_rule")
        or f"日线收盘有效跌破止损位 {cur}{tp['stop_loss']} ({stop_anchor_lbl}) 则无条件止损离场"
    )
    core_resistance_notes: list[str] = []
    if (not is_etf_flag) and ov_pct >= 45:
        core_resistance_notes.append(f"上方近90日套牢筹码偏重({ov_pct}%)")
    if rr_missing_reason:
        core_resistance_notes.append(rr_missing_reason)
    if is_spec_hv:
        core_resistance_notes.append("高波事件题材（统一评分封顶84/仓位<=6%），严防开盘冲高回落")
    if em_flow_warn:
        core_resistance_notes.append(em_flow_warn)
    if isinstance(cn_ev_risk, dict):
        for w_ev in (list(cn_ev_risk.get("severe_reasons") or []) + list(cn_ev_risk.get("warn_reasons") or []))[:2]:
            core_resistance_notes.append(str(w_ev))
    crowd_pct_v = item.get("sector_crowding_pct")
    if market == "CN" and crowd_pct_v is not None and float(crowd_pct_v) >= 85.0:
        core_resistance_notes.append(f"所属板块成交拥挤度达 {float(crowd_pct_v):.0f}% 分位(警惕轮动见顶)")

    base_weakest = invalidation_rule
    weakest = f"{ext_g['warnings'][0]}；{base_weakest}" if (ext_g and ext_g.get("warnings")) else base_weakest

    theme_session_badge = ""
    if theme_ctx and theme_ctx.get("active") and theme_ctx.get("theme_excess") is not None and abs(float(theme_ctx["theme_excess"])) >= 1.5:
        t_st = str(theme_ctx.get("session_label") or "盘前")
        t_dir = "共振" if float(theme_ctx["theme_excess"]) > 0 else "逆风"
        theme_session_badge = f"{t_st}{t_dir} · {theme_ctx['theme_name']} {float(theme_ctx['theme_change']):+.1f}%"

    execution = (
        f"{action_plan} 买区 {cur}{tp['ideal_buy_low']}~{tp['ideal_buy_high']}，突破位 {cur}{tp['breakout_trigger']}，"
        f"硬止损 {cur}{tp['stop_loss']} ({stop_anchor_lbl}, -{tp['stop_pct_from_now']}%)，T1={cur}{tp['target_1']} / T2={cur}{tp['target_2']}。"
    )
    short_pbs = [PLAYBOOK_SHORT_CN.get(pid, pid) for pid in item.get("triggered_playbooks", [])]
    quant_signals, quant_badges = _build_quant_signals_and_badges(item, market=market, category=category)
    if quant_signals.get("high_ivol_top_decile") and category != "hedge":
        core_resistance_notes.append("残差波动率处于全市场前10%高波区（易大幅震荡）")

    # Build canonical SSOT DecisionPlan shared 100% with /api/stock/<sym> detail modal
    dp_obj = build_decision_plan(
        symbol=item["symbol"],
        market=market,
        current_price=float(tp["price"]),
        buy_zone_low=float(tp["ideal_buy_low"]),
        buy_zone_high=float(tp["ideal_buy_high"]),
        buy_zone_anchor_label=str(tp.get("buy_zone_anchor_label") or tp.get("support_1_label") or "日线结构买区"),
        breakout_pivot=float(tp.get("breakout_trigger") or tp["price"]),
        chase_redline=float(tp.get("chase_redline") or tp.get("chase_limit") or float(tp["price"]) * 1.08),
        stop_loss_price=float(tp["stop_loss"]),
        stop_loss_anchor_label=stop_anchor_lbl,
        target_1=float(tp["target_1"]),
        target_1_label=str(tp.get("target_1_label") or "T1"),
        target_2=float(tp["target_2"]),
        target_2_label=str(tp.get("target_2_label") or "T2"),
        conviction_score=int(conv_score),
        conviction_tier=str(conv_tier),
        signal_track=str(dual_track["assigned_track"]),
        signal_track_label=str(dual_track["assigned_track_label"]),
        overhang_90d_pct=float(ov_pct),
        campaign_max_pct=float(init_pct),
        equity=equity,
        base_risk_pct=float(cfg["risk_pct"]),
        regime_mult=float(item.get("regime_sizing_mult", 1.0)),
        atr_ratio=ind.get("atr_ratio"),
        asset_class=str(item.get("asset_class") or "equity"),
        leveraged=bool(item.get("leveraged", False)),
        hard_veto=bool(veto_obj.get("blacklist_veto") or veto_obj.get("ice_veto") or category == "avoid"),
        gated_wait=bool(
            (
                not dual_track.get("chase_exemption_active")
                and (overheat_flag or (single_day_chase_flag and not tactical_pb_wait_flag) or multi_day_chase_flag)
            )
            or supply_fade_flag
            or sharp_drop_flag
            or cn_ev_severe_flag
            or cn_tail_spike_flag
            or imminent_2d
        ),
        force_wait_pullback=tactical_pb_wait_flag,
        breakout_vol_ok=bool(act == "BUY_BREAKOUT"),
        is_intraday=bool(tp.get("is_intraday_anchored", False)),
        extra_resistance_notes=core_resistance_notes,
        pillars=pillars,
        now_dt=now_dt,
    )
    dp_dict = dp_obj.to_dict()
    tp = {
        **tp,
        "stop_loss_anchor_label": stop_anchor_lbl,
        "net_rr_market": dp_dict["net_rr_market"],
        "net_rr_pullback": dp_dict["net_rr_pullback"],
        "effective_rr": dp_dict["effective_rr"],
    }
    why_now = (
        f"主线：{ml_full_title}（景气 {ml_score} 分）· {CATEGORY_LABELS[category]}。"
        f"估值与质地：{val_tag}（{fund_notes}）。"
        f"买方逻辑：{catalyst_note}"
    )
    if now_dt is not None:
        why_now = sanitize_intraday_tail_copy(why_now, market, now_dt=now_dt)
        execution = sanitize_intraday_tail_copy(execution, market, now_dt=now_dt)
        weakest = sanitize_intraday_tail_copy(weakest, market, now_dt=now_dt)
        base_weakest = sanitize_intraday_tail_copy(base_weakest, market, now_dt=now_dt)
        conv_label = sanitize_intraday_tail_copy(conv_label, market, now_dt=now_dt)

    sp_item = item.get("strategy_pod") if isinstance(item.get("strategy_pod"), dict) else None
    pod_lbl_item = str((sp_item or {}).get("tactical_tag") or (sp_item or {}).get("pod_label") or "").strip()
    enriched_card = {
        "symbol": item["symbol"],
        "name": item["name"],
        "market": market,
        "asset_class": track_info["asset_class"],
        "asset_track": track_info["asset_track"],
        "is_etf": is_etf_flag,
        "is_intraday_t0": bool(track_info["is_intraday_t0"]),
        "etf_settlement_label": str(track_info["etf_settlement_label"]),
        "cluster": item.get("cluster", ""),
        "mainline": ml_id,
        "mainline_title": ml_full_title,
        "mainline_score": ml_score,
        "theme_rotation": theme_ctx,
        "theme_session_badge": theme_session_badge,
        "capital_flow": em_flow,
        "cn_event_risk": cn_ev_risk,
        "style_benchmark": item.get("style_benchmark"),
        "sector_crowding_pct": item.get("sector_crowding_pct"),
        "sector_turnover_share_pct": item.get("sector_turnover_share_pct"),
        "cn_track": "DEFENSE" if category == "hedge" else "OFFENSE",
        "cn_track_label": "防守底仓轨" if category == "hedge" else dual_track["assigned_track_label"],
        "signal_track": dual_track["assigned_track"],
        "signal_track_label": dual_track["assigned_track_label"],
        "dual_track": dual_track,
        "visibility": item.get("visibility"),
        "visibility_tier": item.get("visibility_tier"),
        "visibility_boost": item.get("visibility_boost"),
        "avg_amount_20d_yi": item.get("avg_amount_20d_yi"),
        "avg_dollar_vol_20d_m": item.get("avg_dollar_vol_20d_m"),
        "liquidity_pct_rank": item.get("liquidity_pct_rank"),
        "rs_pct_rank": item.get("rs_pct_rank"),
        "full_universe_rs_pct_rank": item.get("full_universe_rs_pct_rank"),
        "track_a_liquidity_ok": item.get("track_a_liquidity_ok"),
        "decision_plan": dp_dict,
        "zone_status": dp_dict.get("zone_status", "UNKNOWN"),
        "action_state": dp_dict["action_state"],
        "action_state_label": dp_dict["action_state_label"],
        "invalidation_rule": dp_dict["invalidation_rule"],
        "core_resistance_notes": dp_dict["core_resistance_notes"],
        "high_vol_speculative": is_spec_hv,
        "category": category,
        "category_label": CATEGORY_LABELS[category],
        "pod_id": str((sp_item or {}).get("pod_id") or ""),
        "pod_label": pod_lbl_item,
        "tactical_tag": pod_lbl_item or CATEGORY_LABELS[category],
        "tactic": pod_lbl_item or CATEGORY_LABELS[category],
        "leveraged": bool(item.get("leveraged", False)),
        "is_watchlist": bool(item.get("is_watchlist", False)),
        "as_of_date": item.get("as_of_date", ""),
        "regular_action": item["action"] if ext_overrode else act,
        "action": act,
        "action_short": ACTION_SHORT_CN.get(act, act),
        "action_label": _clean_text(item.get("action_label", "")),
        "fusion_score": item["fusion_score"],
        "rank_score": item.get("rank_score", item["fusion_score"]),
        "conviction": item.get("conviction", "LOW"),
        "conviction_cn": dp_dict["conviction_label"],
        "conviction_score": conv_score,
        "raw_total_score": int(dp_dict.get("raw_total_score", pillars.get("raw_total_score", conv_score))),
        "conviction_tier": conv_tier,
        "conviction_label": dp_dict["conviction_label"],
        "min_lot_risk_pct": float(dp_dict.get("min_lot_risk_pct") or 0.0),
        "pillars": pillars,
        "valuation": valuation,
        "valuation_tag": val_tag,
        "valuation_score": val_score,
        "drawdown_52w_pct": valuation.get("drawdown_52w_pct"),
        "high_52w": ind.get("high_52w"),
        "net_reward_risk": net_rr,
        "net_rr_market": dp_dict["net_rr_market"],
        "net_rr_market_t1": dp_dict["net_rr_market_t1"],
        "net_rr_pullback": dp_dict["net_rr_pullback"],
        "effective_rr": dp_dict["effective_rr"],
        "est_cost_bps": cost_bps,
        "rr_missing_reason": rr_missing_reason,
        "hard_gate_reasons": gate_reasons,
        "event_risk": item.get("event_risk") or {},
        "event_gate": ev_gate,
        "calibrated_edge": item.get("calibrated_edge"),
        "entry_zone": entry_zone,
        "action_plan": action_plan,
        "catalyst_note": catalyst_note,
        "position_pct": init_pct,
        "target_position_pct": init_pct,
        "campaign_max_pct": init_pct,
        "tranche_exec_pct": 0.0,
        "exec_shares": 0,
        "executable_position_pct": 0.0,
        "position_label": init_lbl,
        "position_tone": init_tone,
        "stage": stage,
        "score_breakdown": item.get("score_breakdown", {}),
        "bottom_vol_ignition": bool(item.get("bottom_vol_ignition", False)),
        "rs_new_high_60": bool(ind.get("rs_new_high_60", False)),
        "triggered_labels": trig_labels,
        "short_playbooks": short_pbs,
        "rrg_quadrant": rrg.get("quadrant", "NEUTRAL"),
        "rrg_short": RRG_SHORT_CN.get(rrg.get("quadrant", "NEUTRAL"), "中性"),
        "fund_grade": fund.get("grade", "-"),
        "fund_grade_cn": fund_grade_cn,
        "fund_score": fund.get("score", 50.0),
        "trade_plan": tp,
        "extended_quote": ext_q,
        "extended_guard": ext_g,
        "indicators": {
            "ret_1d_pct": ind.get("ret_1d_pct"),
            "ret_5d_pct": ind.get("ret_5d_pct"),
            "ret_20d_pct": ind.get("ret_20d_pct"),
            "ret_60d_pct": ind.get("ret_60d_pct"),
            "dist_high252_pct": ind.get("dist_high252_pct"),
            "resid_ir60": ind.get("resid_ir60"),
            "clenow_r2": ind.get("clenow_r2"),
            "cmf20": ind.get("cmf20"),
            "vol_ratio20": ind.get("vol_ratio20"),
            "vol_heat_20_120": ind.get("vol_heat_20_120"),
            "pos60_pct": ind.get("pos60_pct"),
            "ud_vol_ratio50": ind.get("ud_vol_ratio50"),
            "atr_ratio": ind.get("atr_ratio"),
            "beta60": ind.get("beta60"),
            "bbi": ind.get("bbi"),
            "ema5": ind.get("ema5"),
            "ema10": ind.get("ema10"),
            "ema20": ind.get("ema20"),
            "ema50": ind.get("ema50"),
            "above_bbi": ind.get("above_bbi"),
            "pocket_pivot": ind.get("pocket_pivot"),
            "vcp_squeeze": ind.get("vcp_squeeze"),
            "liquidity_sweep_bull": ind.get("liquidity_sweep_bull"),
            "fly_overheat": ind.get("fly_overheat"),
            "fly_cmf_div": ind.get("fly_cmf_div"),
        },
        "smc_structure": smc.get("structure", "-"),
        "smc_label": SMC_SHORT_CN.get(str(smc.get("structure") or ""), "-"),
        "overhead_supply_pct": ov_pct,
        "veto": item.get("veto", {}),
        "veto_ice": bool(item.get("veto", {}).get("ice_veto", False)),
        "veto_reasons": [_clean_text(r) for r in item.get("veto", {}).get("ice_reasons", [])],
        "strategy_pod": item.get("strategy_pod") if isinstance(item.get("strategy_pod"), dict) else None,
        "osr": item.get("osr"),
        "osr_vol_thrust": item.get("osr_vol_thrust"),
        "quant_signals": quant_signals,
        "quant_badges": quant_badges,
        "sizing": sizing,
        "reasoning": {
            "short_why": catalyst_note,
            "one_liner": action_plan,
            "why_now": why_now,
            "risk_guard": weakest,
            "base_risk_guard": base_weakest,
            "invalidation_rule": dp_dict["invalidation_rule"],
            "core_resistance_notes": dp_dict["core_resistance_notes"],
            "execution": execution,
        },
    }
    return apply_self_critique_gate(enriched_card, ohlcv_df=ohlcv_df, market=market)


def _setup_sort_key(x: dict[str, Any]) -> tuple[int, int, int, int, float, float, float, float, str]:
    tier_ord = {"A": 4, "B": 3, "C": 2, "D": 1}.get(str(x.get("conviction_tier") or "C"), 2)
    dp = x.get("decision_plan") if isinstance(x.get("decision_plan"), dict) else {}
    sz = x.get("sizing") if isinstance(x.get("sizing"), dict) else {}
    has_sizing = (
        (dp.get("exec_shares") is not None and float(dp.get("campaign_max_pct") or 0.0) > 0.0)
        or (sz.get("exec_shares") is not None and float(sz.get("portfolio_position_pct") or sz.get("campaign_max_pct") or 0.0) > 0.0)
        or (x.get("exec_shares") is not None and float(x.get("campaign_max_pct") or x.get("position_pct") or 0.0) > 0.0)
    )
    exec_sh = int(
        dp.get("exec_shares")
        if dp.get("exec_shares") is not None
        else (sz.get("exec_shares", sz.get("shares", 0)) if sz else (x.get("exec_shares") or 0))
    )
    unexec_pen = 1 if (has_sizing and exec_sh <= 0) else 0
    crowded_pen = 1 if x.get("crowded_high_ivol_penalized") else 0
    c_score = int(x.get("conviction_score") or 0)
    pil = x.get("pillars") if isinstance(x.get("pillars"), dict) else {}
    raw_total = float(x.get("raw_total_score") or pil.get("raw_total_score") or dp.get("raw_total_score") or c_score)
    dt = x.get("dual_track") if isinstance(x.get("dual_track"), dict) else {}
    rs_rank = float(dt.get("rs_pct_rank") or x.get("rs_pct_rank") or 0.0)
    net_rr = float(x.get("net_reward_risk") or 0.0)
    r_score = float(x.get("rank_score") or x.get("fusion_score") or 0.0)
    return (-tier_ord, unexec_pen, crowded_pen, -c_score, -raw_total, -rs_rank, -net_rr, -r_score, x["symbol"])


_DEFENSIVE_HEDGE_ETFS: frozenset[str] = frozenset({
    "510880.SH", "512890.SH", "515080.SH", "515180.SH", "518880.SH", "517520.SH",
    "511010.SH", "511260.SH", "511090.SH", "511360.SH",
    "GLD", "IAU", "TLT", "IEF", "SHY", "SGOV", "BIL",
})


def _resolve_production_regime_router(
    mkt_u: str,
    regime_info: dict[str, Any],
    macro_budget_pct: int,
) -> dict[str, Any]:
    det = regime_info.get("details") if isinstance(regime_info.get("details"), dict) else {}
    freeze = bool(mkt_u == "CN" and det.get("cn_sentiment_freeze"))
    crowded = bool(
        mkt_u == "CN"
        and (
            det.get("cn_sentiment_crowded")
            or (isinstance(det.get("cn_sentiment"), dict) and det["cn_sentiment"].get("sentiment_crowded"))
        )
    )
    existing = regime_info.get("regime_router")
    if isinstance(existing, dict) and existing.get("regime_state") in {"RISK_ON", "NEUTRAL", "RISK_OFF"}:
        if freeze and existing.get("regime_state") != "RISK_OFF":
            return {
                **existing,
                "regime_state": "RISK_OFF",
                "track_a_ratio": 0.0,
                "track_b_ratio": 1.0,
                "allow_chase_exemption": False,
                "sentiment_crowded": crowded,
            }
        if crowded and existing.get("allow_chase_exemption"):
            return {
                **existing,
                "allow_chase_exemption": False,
                "sentiment_crowded": True,
            }
        return existing

    reg_raw = str(regime_info.get("regime") or "").upper()
    if freeze or reg_raw == "DEFENSIVE" or macro_budget_pct <= 45:
        state = "RISK_OFF"
    elif reg_raw in {"RISK_ON", "OFFENSE"} and macro_budget_pct >= 72:
        state = "RISK_ON"
    else:
        state = "NEUTRAL"
    q = REGIME_QUOTAS[state]
    return {
        "market": mkt_u,
        "regime_state": state,
        "track_a_ratio": q["track_a_ratio"],
        "track_b_ratio": q["track_b_ratio"],
        "allow_chase_exemption": False if crowded else q["allow_chase_exemption"],
        "sentiment_crowded": crowded,
    }


def _select_production_avoids(
    mkt_u: str,
    enriched_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if mkt_u == "CN":
        avoids = [
            x for x in enriched_pool
            if (x.get("category") == "avoid" or x.get("conviction_tier") == "D" or is_cn_event_severe_gated(x)[0])
            and not x.get("leveraged", False)
            and x.get("asset_class") == "equity"
        ]
        avoids.sort(
            key=lambda x: (
                not x.get("is_watchlist", False),
                not is_cn_event_severe_gated(x)[0],
                not x.get("veto_ice", False),
                -abs(float((x.get("indicators") or {}).get("ret_5d_pct") or 0.0)),
            )
        )
    else:
        avoids = [
            x for x in enriched_pool
            if (x.get("category") == "avoid" or x.get("conviction_tier") == "D")
            and not x.get("leveraged", False)
            and x.get("asset_class") == "equity"
        ]
        avoids.sort(
            key=lambda x: (
                not x.get("is_watchlist", False),
                -abs(float((x.get("extended_quote") or {}).get("chg_pct") or 0.0)),
                not x.get("veto_ice", False),
                -abs(float((x.get("indicators") or {}).get("ret_5d_pct") or 0.0)),
            )
        )
    return avoids[:2]


def _route_production_dual_track_portfolio(
    enriched_pool: list[dict[str, Any]],
    *,
    market: str,
    regime_info: dict[str, Any],
    max_picks: int,
    macro_budget_pct: int,
    latest_market_date: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Canonical Production Orthogonal Dual-Track Portfolio Router for both CN & US.

    Replaces legacy archetype/CN-only selectors with `route_dual_track_portfolio`:
      - Keeps non-hedge broad/sector ETFs on the dedicated `etf_top_picks` board.
      - Enforces CN `cn_sentiment_freeze` zero-offense protection, bar freshness & hard risk gates.
    """
    mkt_u = str(market or "CN").strip().upper()
    det = regime_info.get("details") if isinstance(regime_info.get("details"), dict) else {}
    track_mode = str(det.get("cn_track_mode") or "BALANCED_SELECTIVE")
    sentiment_freeze = bool(mkt_u == "CN" and det.get("cn_sentiment_freeze"))
    sentiment_crowded = bool(
        mkt_u == "CN"
        and (
            det.get("cn_sentiment_crowded")
            or (isinstance(det.get("cn_sentiment"), dict) and det["cn_sentiment"].get("sentiment_crowded"))
        )
    )
    amt_ratio = det.get("cn_amt_ratio")
    liq_shrink = bool(mkt_u == "CN" and amt_ratio is not None and float(amt_ratio) < 0.90)
    req_date = str(latest_market_date or "")[:10]

    def _is_fresh(x: dict[str, Any]) -> bool:
        if not req_date or len(req_date) != 10:
            return True
        ad = str(x.get("as_of_date") or "")[:10]
        return bool(ad and ad >= req_date)

    reg_res = _resolve_production_regime_router(mkt_u, regime_info, macro_budget_pct)
    reg_state = str(reg_res.get("regime_state") or "NEUTRAL").upper()

    clean_pool: list[dict[str, Any]] = []
    etf_pod_ids_clean = {"etf_momentum", "CN_ETF_SQUEEZE_FLOW"}
    enriched_pod_eq_cnt = 0
    clean_pod_eq_cnt = 0
    pre_clean_pod_drops: dict[str, int] = {}

    def _is_non_etf_pod_cand(c_it: dict[str, Any], is_etf_c: bool) -> bool:
        if is_etf_c:
            return False
        sp_chk = c_it.get("strategy_pod") if isinstance(c_it.get("strategy_pod"), dict) else {}
        p_main = str(sp_chk.get("pod_id") or c_it.get("pod_id") or "").strip()
        if p_main and p_main not in etf_pod_ids_clean:
            return True
        return any(str(p or "").strip() not in ("", *etf_pod_ids_clean) for p in (sp_chk.get("pod_ids") or ()))

    def _rec_pod_drop(is_pod_eq: bool, rsn: str) -> None:
        if is_pod_eq:
            pre_clean_pod_drops[rsn] = pre_clean_pod_drops.get(rsn, 0) + 1

    for cand in enriched_pool:
        sym_cu = str(cand.get("symbol") or "").upper()
        track_c = classify_asset_track(sym_cu, mkt_u, cand)
        is_etf_cand = bool(track_c["is_etf"])
        is_pod_eq = _is_non_etf_pod_cand(cand, is_etf_cand)
        if is_pod_eq:
            enriched_pod_eq_cnt += 1
        if not _is_fresh(cand):
            _rec_pod_drop(is_pod_eq, "stale_as_of_date")
            continue
        if cand.get("category") == "avoid" or cand.get("conviction_tier") == "D":
            _rec_pod_drop(is_pod_eq, "avoid_or_d_tier")
            continue
        if cand.get("critique_passed") is False:
            v_rsn = str(cand.get("veto_reason") or "").strip()
            _rec_pod_drop(is_pod_eq, f"critique_veto:{v_rsn}" if v_rsn else "self_critique_veto")
            continue
        if cand.get("leveraged", False) or (cand.get("veto") or {}).get("blacklist_veto") or cand.get("veto_ice"):
            _rec_pod_drop(is_pod_eq, "leveraged_or_ice_or_blacklist")
            continue
        # Keep non-hedge broad/sector ETFs on dedicated `etf_top_picks` board; main `top_picks` holds equities + defensive hedges
        is_def_etf = bool(
            is_etf_cand
            and (
                cand.get("category") == "hedge"
                or cand.get("signal_track") == "DEFENSIVE_HEDGE"
                or bool(track_c["is_hedge_etf"])
                or sym_cu in _DEFENSIVE_HEDGE_ETFS
            )
        )
        if is_etf_cand and not is_def_etf:
            continue
        # Align router eligibility with allocate_portfolio_positions' min_alloc_rr so 0%-revoked seats never squat Top-N
        min_rr_req = 0.55 if is_def_etf else 1.05
        cand_act = str(cand.get("action") or "").upper()
        cand_rr = (
            cand.get("net_rr_pullback")
            if (cand_act == "WAIT_PULLBACK" and cand.get("net_rr_pullback") is not None)
            else (cand.get("net_rr_market") if cand.get("net_rr_market") is not None else cand.get("net_reward_risk"))
        )
        if cand_rr is not None and float(cand_rr) < min_rr_req:
            _rec_pod_drop(is_pod_eq, "low_net_rr")
            continue
        if is_sharp_drop_gated(cand) or is_supply_fade_gated(cand):
            _rec_pod_drop(is_pod_eq, "sharp_drop_or_supply_fade")
            continue
        cand_ev_g = (
            cand["event_gate"]
            if isinstance(cand.get("event_gate"), dict) and cand["event_gate"].get("gate_action")
            else evaluate_event_risk_gate(cand, market=mkt_u)
        )
        if cand_ev_g.get("gate_action") == "HARD_VETO":
            _rec_pod_drop(is_pod_eq, "event_hard_veto")
            continue
        if mkt_u == "CN" and (is_cn_event_severe_gated(cand)[0] or is_cn_tail_spike_gated(cand)):
            _rec_pod_drop(is_pod_eq, "cn_event_or_tail_spike")
            continue
        if is_imminent_earnings_gate(cand.get("event_risk"), max_days=2):
            _rec_pod_drop(is_pod_eq, "imminent_earnings_2d")
            continue
        dt_c = cand.get("dual_track") if isinstance(cand.get("dual_track"), dict) else {}
        chase_exempt = bool(
            not sentiment_crowded
            and reg_state == "RISK_ON"
            and dt_c.get("chase_exemption_active")
            and not dt_c.get("exceeds_chase_redline")
        )
        single_chase_blocked = (
            is_single_day_chase_gated(cand, mkt_u)
            and not is_tactical_pullback_reclaim_wait(cand, mkt_u)
        )
        if not chase_exempt and (single_chase_blocked or is_multi_day_chase_gated(cand, mkt_u)):
            _rec_pod_drop(is_pod_eq, "chase_gated")
            continue
        if sentiment_crowded and not is_def_etf:
            if cand.get("pod_overheat_frozen"):
                _rec_pod_drop(is_pod_eq, "sentiment_crowded_overheat")
                continue
            sp_c = cand.get("strategy_pod")
            if isinstance(sp_c, dict) and not bool(sp_c.get("in_buy_zone", True)):
                _rec_pod_drop(is_pod_eq, "sentiment_crowded_out_of_zone")
                continue
            tp_c = cand.get("trade_plan") if isinstance(cand.get("trade_plan"), dict) else {}
            cur_px_c = float(tp_c.get("price") or 0.0)
            buy_hi_c = float(tp_c.get("ideal_buy_high") or 0.0)
            if cur_px_c > 0 and buy_hi_c > 0 and cur_px_c > buy_hi_c * 1.005:
                _rec_pod_drop(is_pod_eq, "sentiment_crowded_above_buy_high")
                continue
        if sentiment_freeze:
            is_def = bool(cand.get("category") == "hedge" or sym_cu in _DEFENSIVE_HEDGE_ETFS)
            sp_frz = cand.get("strategy_pod") if isinstance(cand.get("strategy_pod"), dict) else {}
            sp_frz_ids = set(sp_frz.get("pod_ids") or ([sp_frz.get("pod_id")] if sp_frz.get("pod_id") else []))
            is_freeze_survivor = bool(
                not is_etf_cand
                and "CN_FREEZE_SURVIVOR" in sp_frz_ids
                and cand.get("critique_passed") is not False
            )
            if not (is_def or is_freeze_survivor):
                _rec_pod_drop(is_pod_eq, "sentiment_freeze_non_survivor")
                continue
        if is_pod_eq:
            clean_pod_eq_cnt += 1
        clean_pool.append(cand)

    pod_quotas = get_pod_dynamic_quotas(mkt_u, reg_state)
    routed_picks, router_meta = route_dual_track_portfolio(
        clean_pool,
        market=mkt_u,
        regime_result=reg_res,
        max_picks=max_picks,
        max_etf_seats=2,
        pod_quotas=pod_quotas,
        upstream_pod_funnel={
            "enriched_pod_equities": enriched_pod_eq_cnt,
            "clean_pool_pod_equities": clean_pod_eq_cnt,
            "drop_reasons": pre_clean_pod_drops,
        },
    )

    synced_picks: list[dict[str, Any]] = []
    for it in routed_picks:
        cp = apply_self_critique_gate(dict(it), market=mkt_u)
        if isinstance(cp.get("decision_plan"), dict):
            dp_cp = dict(cp["decision_plan"])
            dp_cp["signal_track"] = cp.get("signal_track")
            dp_cp["signal_track_label"] = cp.get("signal_track_label")
            cp["decision_plan"] = dp_cp
        synced_picks.append(cp)

    off_cnt = sum(1 for x in synced_picks if x.get("cn_track") == "OFFENSE")
    def_cnt = sum(1 for x in synced_picks if x.get("cn_track") == "DEFENSE")
    eff_track_mode = (
        "DEFENSIVE_SHELTER"
        if (sentiment_freeze or reg_state == "RISK_OFF")
        else ("OFFENSE_MAINLINE" if reg_state == "RISK_ON" else track_mode)
    )
    dual_meta = {
        **router_meta,
        "track_mode": eff_track_mode,
        "sentiment_freeze": sentiment_freeze,
        "sentiment_crowded": sentiment_crowded,
        "liquidity_shrink": liq_shrink,
        "offense_count": off_cnt,
        "defense_count": def_cnt,
        "sparse_empty_offense": off_cnt == 0,
    }
    avoids = _select_production_avoids(mkt_u, enriched_pool)
    return synced_picks[:max_picks], avoids, dual_meta


def _apply_pre_shortlist_regime_and_dual_track(
    market: str,
    raw: dict[str, Any],
    all_evaluated: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
) -> dict[str, Any] | None:
    """First-class pre-shortlist pipeline stage run BEFORE `compute_pick_rank_score` & `shortlist_map` truncation.

    Executes in strict causal order:
      1. `MarketRegimeDetector.detect` (with CN `cn_sentiment_freeze` -> `RISK_OFF` override)
      2. `compute_liquidity_visibility_metrics` across the full universe
      3. Full-universe `compute_cross_section_rs_ranks` (persisted as `full_universe_rs_pct_rank` when pool >= 40)
      4. `evaluate_dual_track_profile` so right-side leaders receive Track A turnover bonus before `compute_pick_rank_score`
      5. Re-rank & prepend Track A leaders + Track B pullbacks into `raw["top_picks"]` / `raw["pullback_watch"]`
    """
    if not all_evaluated:
        return None
    mkt_u = str(market or "CN").strip().upper()
    frames_d = frames if isinstance(frames, dict) else {}
    reg_d = raw.get("regime") if isinstance(raw.get("regime"), dict) else {}
    reg_det = reg_d.get("details") if isinstance(reg_d.get("details"), dict) else {}
    sent_d = reg_det.get("cn_sentiment") if isinstance(reg_det.get("cn_sentiment"), dict) else {}

    pool_breadth = compute_pool_ema20_breadth_and_highs(frames_d, exclude_syms={"510300.SH", "SPY"})
    router_res = MarketRegimeDetector.detect(
        mkt_u,
        index_frames=frames_d,
        pct_above_ema20=pool_breadth.get("pct_above_ema20"),
        zt_count=sent_d.get("zt_count") if sent_d.get("available") else None,
        dt_count=sent_d.get("dt_count") if sent_d.get("available") else None,
        new_high_ratio=pool_breadth.get("new_high_ratio"),
        cn_amt_ratio=reg_det.get("cn_amt_ratio"),
        vix=reg_det.get("vix"),
    )
    cn_sentiment_crowded = bool(
        mkt_u == "CN"
        and (
            reg_det.get("cn_sentiment_crowded")
            or (isinstance(sent_d, dict) and sent_d.get("sentiment_crowded"))
        )
    )
    if mkt_u == "CN" and reg_det.get("cn_sentiment_freeze"):
        router_res = {
            **router_res,
            "regime_state": "RISK_OFF",
            "track_a_ratio": 0.0,
            "track_b_ratio": 1.0,
            "allow_chase_exemption": False,
            "sentiment_crowded": cn_sentiment_crowded,
        }
    elif cn_sentiment_crowded:
        reg_det["cn_sentiment_crowded"] = True
        router_res = {
            **router_res,
            "allow_chase_exemption": False,
            "sentiment_crowded": True,
        }
    if isinstance(raw.get("regime"), dict):
        raw["regime"]["regime_router"] = router_res
        raw["regime"]["regime_state"] = router_res["regime_state"]

    # Recompute sector ETF RRG quadrants via `compute_sector_rrg_snapshot` (includes `IMPROVING_CROSS`)
    bench_sym_rrg = "SPY" if mkt_u == "US" else "510300.SH"
    proxy_etfs: set[str] = set()
    for ev_r in all_evaluated:
        rrg_ev = ev_r.get("rrg")
        if isinstance(rrg_ev, dict) and rrg_ev.get("proxy_etf"):
            proxy_etfs.add(str(rrg_ev["proxy_etf"]).upper())
        if str(ev_r.get("asset_class") or "").lower() == "etf" and ev_r.get("symbol"):
            proxy_etfs.add(str(ev_r["symbol"]).upper())
    for r_top in (raw.get("rrg_top") or []):
        if isinstance(r_top, dict) and r_top.get("etf"):
            proxy_etfs.add(str(r_top["etf"]).upper())
    pod_rrg_map = build_sector_rrg_map_from_frames(frames_d, proxy_etfs, bench_sym_rrg)
    if pod_rrg_map and isinstance(raw.get("rrg_top"), list):
        updated_rrg_top: list[dict[str, Any]] = []
        for r_top in raw["rrg_top"]:
            if isinstance(r_top, dict):
                etf_k = str(r_top.get("etf") or "").upper()
                if etf_k in pod_rrg_map:
                    updated_rrg_top.append({**r_top, **pod_rrg_map[etf_k]})
                else:
                    updated_rrg_top.append(r_top)
        updated_rrg_top.sort(
            key=lambda x: (
                x.get("quadrant") == "LEADING",
                x.get("pod_quadrant") == "IMPROVING_CROSS",
                x.get("quadrant") == "IMPROVING",
                float(x.get("rs_ratio") or 100.0) + float(x.get("rs_momentum") or 100.0),
            ),
            reverse=True,
        )
        raw["rrg_top"] = updated_rrg_top

    l0_crowd_override = raw.get("_l0_sector_crowding_map") if isinstance(raw.get("_l0_sector_crowding_map"), dict) else {}
    vis_map_all = compute_liquidity_visibility_metrics(mkt_u, all_evaluated, frames=frames_d)
    rs_ranks_all = compute_cross_section_rs_ranks(all_evaluated)
    pool_sz = len(all_evaluated)
    reg_state_now = str(router_res.get("regime_state") or "NEUTRAL").upper()

    track_a_cands: list[dict[str, Any]] = []
    track_b_cands: list[dict[str, Any]] = []
    pod_signals_pool: list[Any] = []
    pod_meta_map: dict[str, Any] = {}
    for ev in all_evaluated:
        su = str(ev.get("symbol") or "").upper()
        rrg_cur = ev.get("rrg") if isinstance(ev.get("rrg"), dict) else {}
        p_etf = str(rrg_cur.get("proxy_etf") or (su if str(ev.get("asset_class") or "").lower() == "etf" else "")).upper()
        if p_etf and p_etf in pod_rrg_map:
            ev["rrg"] = {**rrg_cur, **pod_rrg_map[p_etf], "proxy_etf": p_etf}
        if mkt_u == "CN" and l0_crowd_override:
            cl_ev = str(ev.get("cluster") or "")
            if cl_ev in l0_crowd_override and isinstance(l0_crowd_override[cl_ev], dict):
                l0_cp = l0_crowd_override[cl_ev].get("crowding_pct")
                if l0_cp is not None:
                    ev["sector_crowding_pct"] = float(l0_cp)
                    ev["sector_turnover_share_pct"] = l0_crowd_override[cl_ev].get("turnover_share_pct")
        vm = vis_map_all.get(su)
        if vm:
            ev["visibility"] = vm
            ev["visibility_tier"] = vm.get("visibility_tier")
            ev["visibility_boost"] = vm.get("visibility_boost")
            ev["liquidity_pct_rank"] = vm.get("liquidity_pct_rank")
            ev["track_a_liquidity_ok"] = vm.get("track_a_liquidity_ok")
            ev["avg_amount_20d_yi"] = vm.get("avg_amount_20d_yi")
            ev["avg_dollar_vol_20d_m"] = vm.get("avg_dollar_vol_20d_m")
        rk_val = rs_ranks_all.get(su)
        if rk_val is not None:
            ev["rs_pct_rank"] = rk_val
            if pool_sz >= 40:
                ev["full_universe_rs_pct_rank"] = rk_val

        track_pre = classify_asset_track(su, mkt_u, ev)
        ev["asset_class"] = track_pre["asset_class"]
        ev["asset_track"] = track_pre["asset_track"]
        ev["is_etf"] = bool(track_pre["is_etf"])
        ev["is_intraday_t0"] = bool(track_pre["is_intraday_t0"])
        ev["etf_settlement_label"] = str(track_pre["etf_settlement_label"])

        osr_pre = compute_overhead_supply_metrics(frames_d.get(su), is_etf=bool(track_pre["is_etf"]))
        ev["osr"] = osr_pre["osr"]
        ev["osr_vol_thrust"] = osr_pre["vol_thrust"]
        ev["overhead_supply_veto"] = bool(osr_pre["overhead_veto"])

        cn_sent_level_now = str(sent_d.get("sentiment_level") or ("FREEZE" if reg_det.get("cn_sentiment_freeze") else "NEUTRAL")).upper()
        cn_sent_freeze_now = bool(mkt_u == "CN" and (reg_det.get("cn_sentiment_freeze") or cn_sent_level_now == "FREEZE"))
        pod_hit = evaluate_and_attach_pod_contract(
            ev,
            frames_d.get(su),
            market=mkt_u,
            sentiment_crowded=cn_sentiment_crowded,
            benchmark_df=frames_d.get(bench_sym_rrg),
            regime_state=reg_state_now,
            sentiment_level=cn_sent_level_now,
            sentiment_freeze=cn_sent_freeze_now,
        )
        if pod_hit is not None and ev.get("overhead_supply_veto") and pod_hit.track == "OFFENSIVE":
            ev.pop("strategy_pod", None)
            qs_pre = ev.get("quant_signals")
            if isinstance(qs_pre, dict):
                for _pk_rm in ("pod_id", "pod_ids", "tactical_tag", "pod_in_buy_zone"):
                    qs_pre.pop(_pk_rm, None)
            pod_hit = None
        if pod_hit is not None:
            pod_meta_map[su] = build_symbol_meta_from_eval_item(ev, mkt_u)
            pod_signals_pool.append(pod_hit)
            if any(pid in {"CN_FREEZE_SURVIVOR", "US_CONNORS_MR"} for pid in pod_hit.pod_ids):
                ev["freeze_survivor_active"] = True
            reconcile_pod_exit_with_trade_plan(ev, mkt_u)

        dt_pre = evaluate_dual_track_profile(
            ev,
            market=mkt_u,
            regime_state=reg_state_now,  # type: ignore[arg-type]
            rs_pct_rank=rk_val,
            pool_size=pool_sz,
        )
        if pod_hit is not None and ev.get("freeze_survivor_active") and isinstance(dt_pre, dict) and not dt_pre.get("turnaround_watch_only"):
            dt_pre["track_b_eligible"] = True
            dt_pre["freeze_survivor_pod"] = True
            dt_pre["track_b_score"] = round(min(100.0, max(float(dt_pre.get("track_b_score") or 60.0), 68.0) + 6.5), 2)
            if not dt_pre.get("track_a_eligible"):
                dt_pre["assigned_track"] = "PULLBACK_DIP"
                dt_pre["assigned_track_label"] = "左侧低吸/回踩轨"
        ev["dual_track"] = dt_pre
        ev["signal_track"] = dt_pre["assigned_track"]
        ev["signal_track_label"] = dt_pre["assigned_track_label"]
        ev["rank_score"] = compute_pick_rank_score(ev)
        if pod_hit is not None:
            pod_boost = 5.5 if len(pod_hit.pod_ids) > 1 else 3.5
            ev["rank_score"] = round(min(99.5, float(ev["rank_score"]) + pod_boost), 2)

        veto_e = ev.get("veto") if isinstance(ev.get("veto"), dict) else {}
        is_eq = not bool(track_pre["is_etf"])
        if is_eq and not ev.get("leveraged", False) and not veto_e.get("blacklist_veto") and not veto_e.get("ice_veto"):
            if (
                not ev.get("overhead_supply_veto")
                and dt_pre.get("track_a_eligible")
                and not dt_pre.get("exceeds_chase_redline")
                and not dt_pre.get("turnaround_watch_only")
            ):
                track_a_cands.append(ev)
            elif dt_pre.get("track_b_eligible") and not dt_pre.get("turnaround_watch_only"):
                track_b_cands.append(ev)

    eff_pod_reg = reg_state_now if reg_state_now in {"RISK_ON", "NEUTRAL", "RISK_OFF"} else "NEUTRAL"
    pod_routing_rep = route_orthogonal_pods(
        pod_signals_pool,
        pod_meta_map,
        "US" if mkt_u == "US" else "CN",
        eff_pod_reg,  # type: ignore[arg-type]
        sentiment_crowded=cn_sentiment_crowded,
        max_etf_seats=2,
    )
    raw["orthogonal_pod_routing"] = adapt_to_scout_ssot_payload(pod_routing_rep)

    track_a_cands.sort(
        key=lambda x: (
            float((x.get("dual_track") or {}).get("track_a_score") or 0.0),
            float(x.get("rank_score") or 0.0),
        ),
        reverse=True,
    )
    track_b_cands.sort(
        key=lambda x: (
            float((x.get("dual_track") or {}).get("track_b_score") or 0.0),
            float(x.get("rank_score") or 0.0),
        ),
        reverse=True,
    )
    existing_tp = list(raw.get("top_picks") or [])
    seen_tp: set[str] = set()
    merged_tp: list[dict[str, Any]] = []
    cl_a_cnt: dict[str, int] = {}
    for cand_a in track_a_cands:
        s_a = str(cand_a.get("symbol") or "").upper()
        cl_a = str(cand_a.get("cluster") or "")
        if not s_a or s_a in seen_tp or (cl_a and cl_a_cnt.get(cl_a, 0) >= 4):
            continue
        merged_tp.append(cand_a)
        seen_tp.add(s_a)
        if cl_a:
            cl_a_cnt[cl_a] = cl_a_cnt.get(cl_a, 0) + 1
        if len(merged_tp) >= 16:
            break
    for old_p in existing_tp:
        s_o = str(old_p.get("symbol") or "").upper()
        if s_o and s_o not in seen_tp:
            merged_tp.append(old_p)
            seen_tp.add(s_o)
    raw["top_picks"] = merged_tp

    existing_pb = list(raw.get("pullback_watch") or [])
    seen_pb: set[str] = set()
    merged_pb: list[dict[str, Any]] = []
    for cand_b in track_b_cands[:14] + existing_pb:
        s_b = str(cand_b.get("symbol") or "").upper()
        if s_b and s_b not in seen_pb:
            merged_pb.append(cand_b)
            seen_pb.add(s_b)
    raw["pullback_watch"] = merged_pb
    return router_res


def _build_cn_incumbent_tracking(
    prev_snapshot: dict[str, Any] | None,
    enriched_map: dict[str, dict[str, Any]],
    *,
    trade_date: str = "",
    now_utc: datetime | None = None,
    is_intraday_live: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decouple CN prior-trading-day holding tracking from today's fresh new-buy top_picks."""
    prev_top = [
        x for x in ((prev_snapshot or {}).get("top_picks") or [])
        if isinstance(x, dict) and x.get("symbol")
    ]
    prev_date_str = str((prev_snapshot or {}).get("date") or "")[:10]
    prev_gen_str = str((prev_snapshot or {}).get("generated_at") or "")
    if not prev_top:
        return [], {
            "hysteresis_applied": False,
            "mode": "CN_SEPARATED_TRACKING",
            "prev_date": prev_date_str or None,
            "prev_generated_at": prev_gen_str or None,
            "prev_count": 0,
            "retained_count": 0,
            "retained_symbols": [],
            "risk_evicted_count": 0,
            "risk_evicted": [],
            "voluntary_swaps": 0,
            "max_voluntary_swaps": 0,
            "promoted_symbols": [],
            "summary": "A股采用「今日新开仓 vs 上一交易日持仓跟踪」解耦模式，不以旧持仓挤占今日主线名额。",
        }

    tracking_rows: list[dict[str, Any]] = []
    healthy_syms: list[str] = []
    evicted_rows: list[dict[str, Any]] = []

    for p_it in prev_top:
        sym = str(p_it["symbol"]).upper()
        prev_px = float((p_it.get("trade_plan") or {}).get("price") or 0.0)
        prev_stop = float((p_it.get("trade_plan") or {}).get("stop_loss") or 0.0)
        cand = enriched_map.get(sym)
        is_t1_cn_inc = False
        is_ld_cn_inc = False
        if cand is None:
            status = "DATA_MISSING"
            status_cn = "暂离跟踪池"
            note = "本期未进入短名单"
            cur_px = None
            chg_since = None
            cur_tier = None
            cur_score = None
            evicted_rows.append({"symbol": sym, "name": p_it.get("name") or sym, "reason": note})
        else:
            tp_c_inc = cand.get("trade_plan") or {}
            cur_px = float(tp_c_inc.get("price") or 0.0)
            chg_since = round((cur_px / prev_px - 1.0) * 100.0, 2) if (prev_px > 0 and cur_px > 0) else None
            cur_tier = cand.get("conviction_tier")
            cur_score = cand.get("conviction_score")
            veto_c_inc = cand.get("veto") or {}
            ind_c_inc = cand.get("indicators") or {}
            atr_v_cn = float(ind_c_inc.get("atr14") or 0.0)
            atr_pct_cn = (atr_v_cn / cur_px) if (atr_v_cn > 0 and cur_px > 0) else None
            cn_sev_flag, cn_sev_msg = is_cn_event_severe_gated(cand)
            _, reason_raw_cn = _is_incumbent_still_healthy(cand, p_it, "CN")
            dec_cn = evaluate_holding_lifecycle_state(
                market="CN",
                symbol=sym,
                scope="INCUMBENT",
                current_price=cur_px,
                stop_loss=prev_stop,
                new_stop_loss=float(tp_c_inc.get("stop_loss") or prev_stop),
                prev_close=float(cand.get("prev_close") or 0.0),
                high_price=float(cand.get("high_price") or 0.0),
                asset_class=str(cand.get("asset_class") or p_it.get("asset_class") or "equity"),
                atr_pct=atr_pct_cn,
                conviction_tier=str(cur_tier or ""),
                conviction_score=cur_score,
                net_rr=cand.get("net_reward_risk"),
                blacklist_veto=bool(veto_c_inc.get("blacklist_veto")),
                cn_event_severe=cn_sev_flag,
                cn_event_reason=cn_sev_msg,
                chase_hot=bool(
                    is_single_day_chase_gated(cand, "CN")
                    or is_multi_day_chase_gated(cand, "CN")
                    or is_overheat_gated(cand)
                ),
                fade_or_tail=bool(is_supply_fade_gated(cand) or is_cn_tail_spike_gated(cand)),
                ice_veto=bool(veto_c_inc.get("ice_veto")),
                sharp_drop=is_sharp_drop_gated(cand),
                imminent_earnings_2d=is_imminent_earnings_gate(cand.get("event_risk"), max_days=2),
                reason_hint=_clean_text(reason_raw_cn),
                trade_date=trade_date,
                now_utc=now_utc,
                is_intraday_live=is_intraday_live,
                persist_state=bool(trade_date),
            )
            status = dec_cn.status
            status_cn = dec_cn.status_cn
            note = dec_cn.note
            is_t1_cn_inc = dec_cn.t1_locked
            is_ld_cn_inc = dec_cn.limit_down_locked
            if status in {"HOLD_HEALTHY", "HOLD_TRIM", "HOLD_WATCH", "STOP_BREACH_PENDING"}:
                healthy_syms.append(sym)
            else:
                evicted_rows.append(
                    {
                        "symbol": sym,
                        "name": cand.get("name") or p_it.get("name") or sym,
                        "reason": note,
                        "prev_score": p_it.get("conviction_score"),
                        "new_score": cur_score,
                    }
                )
        tracking_rows.append(
            {
                "symbol": sym,
                "name": (cand or p_it).get("name") or sym,
                "asset_class": (cand or p_it).get("asset_class") or "equity",
                "cluster": (cand or p_it).get("cluster") or "",
                "prev_date": prev_date_str,
                "prev_generated_at": prev_gen_str,
                "prev_price": round(prev_px, 3) if prev_px > 0 else None,
                "prev_stop": round(prev_stop, 3) if prev_stop > 0 else None,
                "current_price": round(cur_px, 3) if cur_px else None,
                "chg_since_prev_pct": chg_since,
                "conviction_tier": cur_tier,
                "conviction_score": cur_score,
                "status": status,
                "status_cn": status_cn,
                "note": note,
                "t1_locked": is_t1_cn_inc,
                "limit_down_locked": is_ld_cn_inc,
            }
        )

    stability = {
        "hysteresis_applied": False,
        "mode": "CN_SEPARATED_TRACKING",
        "prev_date": prev_date_str or None,
        "prev_generated_at": prev_gen_str or None,
        "prev_count": len(prev_top),
        "retained_count": len(healthy_syms),
        "retained_symbols": healthy_syms,
        "risk_evicted_count": len(evicted_rows),
        "risk_evicted": evicted_rows,
        "voluntary_swaps": 0,
        "max_voluntary_swaps": 0,
        "promoted_symbols": [],
        "summary": f"A股上期持仓跟踪（源自 {prev_date_str or '上一交易日'}）：{len(prev_top)} 只中 {len(healthy_syms)} 只健康/止盈观察、{len(evicted_rows)} 只风控退出（独立展示，不挤占今日新开仓精选）。",
    }
    return tracking_rows, stability


def _build_us_incumbent_tracking(
    prev_snapshot: dict[str, Any] | None,
    enriched_map: dict[str, dict[str, Any]],
    *,
    trade_date: str = "",
    now_utc: datetime | None = None,
    is_intraday_live: bool = False,
) -> list[dict[str, Any]]:
    """Build prior-trading-day US holding tracking rows (strictly date < today) for Zone 3."""
    prev_top = [
        x for x in ((prev_snapshot or {}).get("top_picks") or [])
        if isinstance(x, dict) and x.get("symbol")
    ]
    prev_date_str = str((prev_snapshot or {}).get("date") or "")[:10]
    prev_gen_str = str((prev_snapshot or {}).get("generated_at") or "")
    if not prev_top:
        return []

    tracking_rows: list[dict[str, Any]] = []
    for p_it in prev_top:
        sym = str(p_it["symbol"]).upper()
        prev_px = float((p_it.get("trade_plan") or {}).get("price") or 0.0)
        prev_stop = float((p_it.get("trade_plan") or {}).get("stop_loss") or 0.0)
        cand = enriched_map.get(sym)
        if cand is None:
            status = "DATA_MISSING"
            status_cn = "暂离跟踪池"
            note = "本期未进入短名单"
            cur_px = None
            chg_since = None
            cur_tier = None
            cur_score = None
        else:
            tp_u_inc = cand.get("trade_plan") or {}
            cur_px = float(tp_u_inc.get("price") or 0.0)
            chg_since = round((cur_px / prev_px - 1.0) * 100.0, 2) if (prev_px > 0 and cur_px > 0) else None
            cur_tier = cand.get("conviction_tier")
            cur_score = cand.get("conviction_score")
            veto_u_inc = cand.get("veto") or {}
            ext_g_inc = cand.get("extended_guard") or {}
            ind_u_inc = cand.get("indicators") or {}
            atr_v_us = float(ind_u_inc.get("atr14") or 0.0)
            atr_pct_us = (atr_v_us / cur_px) if (atr_v_us > 0 and cur_px > 0) else None
            _, reason_raw_us = _is_incumbent_still_healthy(cand, p_it, "US")
            dec_us = evaluate_holding_lifecycle_state(
                market="US",
                symbol=sym,
                scope="INCUMBENT",
                current_price=cur_px,
                stop_loss=prev_stop,
                new_stop_loss=float(tp_u_inc.get("stop_loss") or prev_stop),
                asset_class=str(cand.get("asset_class") or p_it.get("asset_class") or "equity"),
                atr_pct=atr_pct_us,
                conviction_tier=str(cur_tier or ""),
                conviction_score=cur_score,
                net_rr=cand.get("net_reward_risk"),
                blacklist_veto=bool(veto_u_inc.get("blacklist_veto")),
                ext_gap_below_stop=bool(ext_g_inc.get("code") == "EXT_GAP_BELOW_STOP"),
                chase_hot=bool(
                    is_single_day_chase_gated(cand, "US")
                    or is_multi_day_chase_gated(cand, "US")
                    or is_overheat_gated(cand, ext_g_inc)
                ),
                fade_or_tail=is_supply_fade_gated(cand),
                ice_veto=bool(veto_u_inc.get("ice_veto")),
                sharp_drop=is_sharp_drop_gated(cand),
                imminent_earnings_2d=bool(
                    is_imminent_earnings_gate(cand.get("event_risk"), max_days=2)
                    or ((cand.get("event_gate") or {}).get("reason_code") == "US_EARNINGS_BLINDBOX_T2_T0")
                ),
                reason_hint=_clean_text(reason_raw_us),
                trade_date=trade_date,
                now_utc=now_utc,
                is_intraday_live=is_intraday_live,
                persist_state=bool(trade_date),
            )
            status = dec_us.status
            status_cn = dec_us.status_cn
            note = dec_us.note
        tracking_rows.append(
            {
                "symbol": sym,
                "name": (cand or p_it).get("name") or sym,
                "asset_class": (cand or p_it).get("asset_class") or "equity",
                "cluster": (cand or p_it).get("cluster") or "",
                "prev_date": prev_date_str,
                "prev_generated_at": prev_gen_str,
                "prev_price": round(prev_px, 3) if prev_px > 0 else None,
                "prev_stop": round(prev_stop, 3) if prev_stop > 0 else None,
                "current_price": round(cur_px, 3) if cur_px else None,
                "chg_since_prev_pct": chg_since,
                "conviction_tier": cur_tier,
                "conviction_score": cur_score,
                "status": status,
                "status_cn": status_cn,
                "note": note,
            }
        )
    return tracking_rows


def _inject_us_rotation_breakouts(
    all_evaluated: list[dict[str, Any]],
    frames: dict[str, Any],
    rrg_by_etf: dict[str, dict[str, Any]],
    regime_info: dict[str, Any],
    session_rotation: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Dynamically evaluate missing leaders from noise-verified US 19-theme breakouts without touching quant-research-desk."""
    if not session_rotation or not session_rotation.get("active"):
        return []
    eval_by_sym = {str(x.get("symbol") or "").upper(): x for x in all_evaluated}
    strong_themes = [
        t for t in (session_rotation.get("themes") or [])
        if t.get("signal_tier") in {"leader", "strong"}
    ]
    if not strong_themes:
        return []

    featured_existing: list[dict[str, Any]] = []
    missing_syms: list[str] = []
    for theme in strong_themes[:4]:
        for m in (theme.get("members") or [])[:3]:
            sym = str(m.get("sym") or "").upper()
            if not sym:
                continue
            if sym in eval_by_sym:
                if eval_by_sym[sym].get("asset_class") == "equity":
                    featured_existing.append(eval_by_sym[sym])
            elif sym in THEMATIC_SYMBOL_META and THEMATIC_SYMBOL_META[sym].get("asset_class") == "equity":
                if sym not in missing_syms and len(missing_syms) < 8:
                    missing_syms.append(sym)

    if not missing_syms:
        return featured_existing

    bench_df = frames.get("SPY")
    bench_eval = bench_df.tail(460).reset_index(drop=True) if bench_df is not None and len(bench_df) > 460 else bench_df
    if bench_eval is None or bench_eval.empty:
        return featured_existing

    fund_store, calibration = _get_live_fund_and_cal()
    wl_us_syms = set(load_watchlist_meta("US").keys())

    def _eval_one(sym: str) -> tuple[str, Any, dict[str, Any]] | None:
        try:
            _, norm_sym, df_1d, _, meta = fetch_single_stock_live(sym)
            if df_1d is None or len(df_1d) < 60:
                return None
            tmeta = THEMATIC_SYMBOL_META[sym]
            cluster = tmeta.get("cluster") or meta.get("cluster") or "US_TECH"
            etf_proxy = US_CLUSTER_TO_ETF.get(cluster) or US_CLUSTER_FALLBACK_ETF.get(cluster)
            rrg = rrg_by_etf.get(etf_proxy) or {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}
            df_eval = df_1d.tail(420).reset_index(drop=True) if len(df_1d) > 420 else df_1d
            as_of_d = str(df_eval["date_str"].iloc[-1])[:10] if ("date_str" in df_eval.columns and len(df_eval) > 0) else None
            fund = fund_store.get_snapshot("US", norm_sym, as_of_date=as_of_d)
            res = evaluate_stock_fusion(
                market="US",
                symbol=norm_sym,
                name=tmeta.get("name") or meta.get("name") or norm_sym,
                asset_class=tmeta.get("asset_class", "equity"),
                cluster=cluster,
                df_1d=df_eval,
                bench_df=bench_eval,
                rrg=rrg,
                fund=fund,
                regime_info=regime_info,
                df_1h=None,
                calibration=calibration,
                leveraged=False,
            )
            res["is_watchlist"] = norm_sym in wl_us_syms
            res["rank_score"] = compute_pick_rank_score(res)
            return norm_sym, df_1d, res
        except Exception:
            return None

    added: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(missing_syms)), thread_name_prefix="rot_eval") as pool:
        futs = [pool.submit(_eval_one, s) for s in missing_syms]
        for fut in as_completed(futs):
            try:
                got = fut.result(timeout=12.0)
                if got is not None:
                    sym_k, df_k, res_k = got
                    frames[sym_k] = df_k
                    all_evaluated.append(res_k)
                    added.append(res_k)
            except Exception:
                pass
    return featured_existing + added


def _inject_cn_rotation_breakouts(
    all_evaluated: list[dict[str, Any]],
    frames: dict[str, Any],
    rrg_by_etf: dict[str, dict[str, Any]],
    regime_info: dict[str, Any],
    session_rotation: dict[str, Any] | None,
    cn_crowding_map: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Inject liquid, non-ST, buyable Eastmoney hot-board leaders into CN evaluation without touching data/raw/."""
    if not session_rotation or not session_rotation.get("active"):
        return []
    if session_rotation.get("source") != "EASTMONEY":
        return []

    hot_boards = [
        t for t in (session_rotation.get("themes") or [])
        if t.get("bk_code")
        and t.get("signal_tier") in {"leader", "strong"}
        and float(t.get("net_inflow") or 0.0) > 0
    ][:4]
    if not hot_boards:
        return []

    by_sym = {str(x.get("symbol") or "").upper(): x for x in all_evaluated}
    featured_existing: list[dict[str, Any]] = []
    seen_existing: set[str] = set()
    missing_meta: dict[str, dict[str, Any]] = {}

    # Sequentially fetch top liquid non-limit-up leaders from top 4 hot Eastmoney boards (avoids concurrent IP blocks)
    board_leaders_map: dict[str, list[dict[str, Any]]] = {}
    for b in hot_boards:
        bk = str(b["bk_code"])
        try:
            leaders = fetch_cn_em_board_leaders(bk, 4, min_turnover_cny=3e8, exclude_limit_up=True) or []
        except Exception:
            leaders = []
        board_leaders_map[bk] = leaders

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    today_cn_str = _resolve_market_trade_date("CN")
    for b in hot_boards:
        bk = str(b["bk_code"])
        leaders = board_leaders_map.get(bk) or []
        if leaders:
            # Enrich board members for frontend display & theme context matching
            existing_m = {str(m.get("sym") or "").upper(): m for m in (b.get("members") or []) if m.get("sym")}
            merged_m: list[dict[str, Any]] = list(existing_m.values())
            for ld in leaders:
                lsym = str(ld["sym"]).upper()
                if lsym not in existing_m:
                    merged_m.append(
                        {
                            "sym": lsym,
                            "name": ld.get("name") or lsym,
                            "change": ld.get("change"),
                            "price": ld.get("price"),
                            "net_inflow_yi": ld.get("net_inflow_yi"),
                            "trade_date": today_cn_str,
                            "trade_utc": None,
                            "sampled_utc": now_iso,
                        }
                    )
            b["members"] = merged_m[:5]

        for ld in leaders[:3]:
            sym = str(ld["sym"]).upper()
            if sym in by_sym:
                if sym not in seen_existing:
                    featured_existing.append(by_sym[sym])
                    seen_existing.add(sym)
            elif sym not in missing_meta and len(missing_meta) < 8:
                missing_meta[sym] = {
                    "name": ld.get("name") or sym,
                    "board_name": b.get("name") or "",
                    "mainline_id": b.get("mainline_id") or "",
                }

    if not missing_meta:
        return featured_existing

    bench_df = frames.get("510300.SH")
    bench_eval = bench_df.tail(460).reset_index(drop=True) if bench_df is not None and len(bench_df) > 460 else bench_df
    if bench_eval is None or bench_eval.empty:
        return featured_existing

    fund_store, calibration = _get_live_fund_and_cal()
    wl_cn_syms = set(load_watchlist_meta("CN").keys())

    def _eval_one_cn(sym: str, info: dict[str, Any]) -> tuple[str, Any, dict[str, Any]] | None:
        try:
            from advisor.data_loader import resolve_cn_style_benchmark

            # Uses existing Tencent daily + spot live fetcher (never hits Eastmoney K-line rate limits)
            _, norm_sym, df_1d, _, meta = fetch_single_stock_live(sym)
            if df_1d is None or len(df_1d) < 60:
                return None
            cluster = meta.get("cluster") or "CN_TECH"
            etf_proxy = CN_CLUSTER_TO_ETF.get(cluster) or CN_CLUSTER_FALLBACK_ETF.get(cluster)
            rrg = rrg_by_etf.get(etf_proxy) or {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}
            df_eval = df_1d.tail(420).reset_index(drop=True) if len(df_1d) > 420 else df_1d
            as_of_d = str(df_eval["date_str"].iloc[-1])[:10] if ("date_str" in df_eval.columns and len(df_eval) > 0) else None
            fund = fund_store.get_snapshot("CN", norm_sym, as_of_date=as_of_d)
            sb_sym = resolve_cn_style_benchmark(norm_sym, cluster)
            sb_df = frames.get(sb_sym)
            eff_bench = (
                sb_df.tail(460).reset_index(drop=True)
                if (sb_df is not None and len(sb_df) >= 60)
                else bench_eval
            )
            res = evaluate_stock_fusion(
                market="CN",
                symbol=norm_sym,
                name=info.get("name") or meta.get("name") or norm_sym,
                asset_class="equity",
                cluster=cluster,
                df_1d=df_eval,
                bench_df=eff_bench,
                rrg=rrg,
                fund=fund,
                regime_info=regime_info,
                df_1h=None,
                calibration=calibration,
                leveraged=False,
            )
            res["is_watchlist"] = norm_sym in wl_cn_syms
            res["style_benchmark"] = sb_sym if (sb_df is not None and len(sb_df) >= 60) else "510300.SH"
            c_info = (cn_crowding_map or {}).get(cluster)
            if c_info:
                res["sector_crowding_pct"] = c_info["crowding_pct"]
                res["sector_turnover_share_pct"] = c_info["turnover_share_pct"]
            res["rank_score"] = compute_pick_rank_score(res)
            res["em_injected_board"] = info.get("board_name", "")
            return norm_sym, df_1d, res
        except Exception:
            return None

    added: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(missing_meta)), thread_name_prefix="em_eval") as pool:
        futs = [pool.submit(_eval_one_cn, s, info) for s, info in missing_meta.items()]
        for fut in as_completed(futs):
            try:
                got = fut.result(timeout=14.0)
                if got is not None:
                    sym_k, df_k, res_k = got
                    frames[sym_k] = df_k
                    all_evaluated.append(res_k)
                    added.append(res_k)
            except Exception:
                pass
    return featured_existing + added


def _format_exec_reconciliation_note(portfolio_meta: dict[str, Any]) -> str:
    """Build concise factual reconciliation between strategy target weight and actual executable shares/notional."""
    target_pct = float(portfolio_meta.get("target_allocated_pct", portfolio_meta.get("target_portfolio_pct", 0)) or 0.0)
    exec_pct = float(portfolio_meta.get("executable_pct", portfolio_meta.get("allocated_pct", 0)) or 0.0)
    target_pos = int(portfolio_meta.get("target_active_positions", 0) or 0)
    exec_pos = int(portfolio_meta.get("executable_positions", portfolio_meta.get("active_positions", 0)) or 0)
    exec_notional = float(portfolio_meta.get("executable_notional", 0.0) or 0.0)
    equity = float(portfolio_meta.get("equity_basis", 0.0) or 0.0)
    cur = str(portfolio_meta.get("currency") or "$")
    if target_pct <= 0 and exec_pct <= 0:
        return ""
    if abs(target_pct - exec_pct) >= 1.0 or exec_pos != target_pos:
        return (
            f"策略目标仓位 {target_pct:.0f}%（{target_pos}只）；"
            f"按参考本金 {cur}{equity:,.0f} 与整手/单笔止损预算核算，"
            f"实际可执行 {exec_pos} 只、约 {cur}{exec_notional:,.0f}（占 {exec_pct:.1f}%，现金 {max(0.0, 100.0 - exec_pct):.1f}%）。"
        )
    return ""


def _sanitize_pm_brief_against_facts(
    brief: str,
    portfolio_meta: dict[str, Any],
    top_picks: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Verify PM LLM summary against structured portfolio numbers & ETF/event applicability; strip contradictions."""
    issues: list[str] = []
    txt = str(brief or "").strip()
    if not txt:
        return "", issues

    exec_pct = float(portfolio_meta.get("executable_pct", portfolio_meta.get("allocated_pct", 0.0)) or 0.0)
    target_pct = float(portfolio_meta.get("target_allocated_pct", portfolio_meta.get("target_portfolio_pct", 0.0)) or 0.0)

    # Check any explicit "实际可执行 X%" / "可执行总仓位 X%" / "实占 X%" claim against structured executable_pct
    for m in re.finditer(r"(?:实际可执行|可执行(?:总仓位|仓位)?|实占(?:仓位)?)\s*(?:约|为|达)?\s*([0-9]+(?:\.[0-9]+)?)\s*%", txt):
        mentioned = float(m.group(1))
        if abs(mentioned - exec_pct) > 2.5:
            issues.append(f"摘要可执行仓位矛盾：模型写 {mentioned:.1f}% vs 结构化实占 {exec_pct:.1f}%")

    # Check explicit "目标仓位 X%" / "总仓位 X%" against target_allocated_pct / executable_pct
    for m in re.finditer(r"(?:策略目标仓位|组合目标仓位|目标总仓位)\s*(?:约|为|达)?\s*([0-9]+(?:\.[0-9]+)?)\s*%", txt):
        mentioned = float(m.group(1))
        if abs(mentioned - target_pct) > 3.0 and abs(mentioned - exec_pct) > 3.0:
            issues.append(f"摘要目标仓位矛盾：模型写 {mentioned:.1f}% vs 结构化目标 {target_pct:.1f}%")

    # Check blanket "均无解禁减持/尾盘偷袭" claims when ETFs (N/A) or missing/unknown event objects exist
    if top_picks and re.search(r"(?:均无|全部无|三只均无|标的均无).{0,10}(?:解禁|减持|尾盘偷袭)", txt):
        has_etf_or_unverified = any(
            str(x.get("asset_class") or "equity").lower() == "etf"
            or not isinstance(x.get("cn_event_risk"), dict)
            or (x.get("cn_event_risk") or {}).get("tail_spike_status") == "UNKNOWN"
            for x in top_picks
        )
        if has_etf_or_unverified:
            issues.append("摘要事件状态混淆：入选含ETF(不适用)或事件/尾盘核查缺失标的，不可笼统断言均无异常")

    if issues:
        # Reject contradictory LLM prose and return empty so caller falls back to deterministic grounded summary
        return "", issues
    return txt, issues


def _build_desk_summary(
    market: str,
    raw: dict[str, Any],
    top_picks: list[dict[str, Any]],
    portfolio_meta: dict[str, Any],
    mainlines: dict[str, dict[str, Any]],
    pm_brief: str = "",
    session_rotation: dict[str, Any] | None = None,
) -> str:
    reconcile_note = _format_exec_reconciliation_note(portfolio_meta)
    if pm_brief:
        brief, brief_issues = _sanitize_pm_brief_against_facts(pm_brief, portfolio_meta, top_picks)
        if brief and not brief_issues:
            if reconcile_note and "实际可执行" not in brief:
                brief = f"{brief} {reconcile_note}"
            return brief
    reg = raw["regime"]
    mkt_cn = "美股" if market == "US" else "A 股"
    top_mls = sorted(mainlines.values(), key=lambda x: x["score"], reverse=True)[:2]
    ml_txt = "、".join(f"{m['id']}{m['title']}({m['score']}分)" for m in top_mls)
    target_pct = float(portfolio_meta.get("target_allocated_pct", 0) or 0.0)
    exec_pct = float(portfolio_meta.get("executable_pct", portfolio_meta.get("allocated_pct", 0)) or 0.0)
    cash_pct = float(portfolio_meta.get("executable_cash_reserve_pct", portfolio_meta.get("cash_reserve_pct", 100)) or 100.0)

    div_note = ""
    if session_rotation and session_rotation.get("active") and top_mls:
        themes = session_rotation.get("themes") or []
        if themes and themes[0].get("signal_tier") in {"leader", "strong"}:
            top_t = themes[0]
            stage = str(session_rotation.get("session_label") or "当场")
            if top_t.get("mainline_id") != top_mls[0].get("id"):
                div_note = (
                    f" {stage}实时领涨「{top_t['name']}」({top_t['change']:+.1f}%，超额{top_t['excess']:+.1f}pp)"
                    f"与多日动量首位 {top_mls[0]['id']} 出现口径分化，注意区分短线事件脉冲与中期主线。"
                )

    if not top_picks or (target_pct == 0 and exec_pct == 0):
        reg_cn = REGIME_SHORT_CN.get(str(reg.get("regime") or ""), str(reg.get("regime") or ""))
        return (
            f"{mkt_cn}当前气候为 {reg_cn}（{reg['score']} 分），全池暂无通过五维信任门与扣费净赔率的核心买点，"
            f"建议 0% 进攻仓位、保留 100% 机动现金耐心等待右侧信号。{div_note}"
        ).strip()
    lead_syms = "、".join(f"{x['symbol']}({x['position_label']})" for x in top_picks[:3])
    pos_clause = (
        reconcile_note
        if reconcile_note
        else f"组合策略目标与可执行总仓位均为 {exec_pct:.1f}%（保留 {cash_pct:.1f}% 机动现金），"
    )
    return (
        f"{mkt_cn}实测覆盖 {raw['coverage']['loaded_symbols']} 只，当前强势主线聚焦 {ml_txt}。"
        f"{pos_clause}首选 {lead_syms}；"
        f"严格围绕估值安全垫与机构成本线分批承接，触碰量价否决标的维持 0% 规避。{div_note}"
    ).strip()


def _normalize_watch_only_items(
    items: list[dict[str, Any]],
    market: str,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Ensure watchlist/pullback-watch boards strictly display 0% target & 0 executable shares (M01 / H03)."""
    equity = float(cfg["us_equity"] if market == "US" else cfg["cn_equity"])
    base_risk = float(cfg["risk_pct"])
    out: list[dict[str, Any]] = []
    for it in items:
        upd = dict(it)
        overheat = is_overheat_gated(upd)
        supply_fade = is_supply_fade_gated(upd)
        sharp_drop = is_sharp_drop_gated(upd)
        single_day_chase = is_single_day_chase_gated(upd, market)
        multi_day_chase = is_multi_day_chase_gated(upd, market)
        cn_ev_severe, _ = is_cn_event_severe_gated(upd)
        cn_tail_spike = is_cn_tail_spike_gated(upd)
        imminent_2d = is_imminent_earnings_gate(upd.get("event_risk"), max_days=2)
        if upd.get("conviction_tier") == "D" or upd.get("category") == "avoid":
            lbl = "0% 规避 / 严禁接刀"
            tone = "terra"
        elif cn_ev_severe:
            lbl = "事件/解禁排雷观察 (0%)"
            tone = "terra"
        elif sharp_drop:
            lbl = "急跌防接刀 · 等止跌 (0%)"
            tone = "ochre"
        elif supply_fade:
            lbl = "冲高回落警戒 · 等确认 (0%)"
            tone = "ochre"
        elif cn_tail_spike:
            lbl = "尾盘急拉警惕 · 等确认 (0%)"
            tone = "ochre"
        elif single_day_chase or multi_day_chase or overheat:
            lbl = "急涨忌追 · 等回踩 (0%)" if (single_day_chase or multi_day_chase) else "过热忌追 · 等回踩 (0%)"
            tone = "ochre"
        elif imminent_2d:
            lbl = "财报窗口观察 (0%)"
            tone = "slate"
        else:
            lbl = "回踩观察 (0%)"
            tone = "slate"
        tp = upd["trade_plan"]
        ind = upd.get("indicators") or {}
        sz = compute_aligned_account_sizing(
            market,
            float(tp["price"]),
            float(tp["stop_loss"]),
            equity,
            base_risk,
            position_pct=0.0,
            position_label=lbl,
            atr_ratio=ind.get("atr_ratio"),
            regime_mult=float((upd.get("sizing") or {}).get("regime_mult") or upd.get("regime_sizing_mult") or 1.0),
            leveraged=bool(upd.get("leveraged", False)),
        )
        upd["position_pct"] = 0.0
        upd["target_position_pct"] = 0.0
        upd["executable_position_pct"] = 0.0
        upd["position_label"] = lbl
        upd["position_tone"] = tone
        upd["sizing"] = sz
        out.append(upd)
    return out


def _load_previous_official_snapshot(
    market: str,
    *,
    max_age_days: int = 15,
    before_date: str | None = None,
) -> dict[str, Any] | None:
    """Load the latest official benchmark snapshot (strictly < before_date when specified so today's picks never become 'prior holdings')."""
    mkt = market.upper()
    cutoff_d = str(before_date or "")[:10]

    def _validate_snap(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            snap = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(snap, dict) or str(snap.get("market") or "").upper() != mkt:
                return None
            d_str = str(snap.get("date") or "")[:10]
            if cutoff_d and d_str and d_str >= cutoff_d:
                return None
            if d_str:
                try:
                    snap_d = datetime.strptime(d_str, "%Y-%m-%d").date()
                    if (datetime.now(TZ_CN).date() - snap_d).days > max_age_days:
                        return None
                except ValueError:
                    pass
            return snap
        except Exception:
            return None

    if cutoff_d and PICKS_DIR.exists():
        # Strictly locate the most recent prior trading day's canonical daily file ({mkt}_YYYY-MM-DD.json)
        pat = re.compile(rf"^{re.escape(mkt)}_(\d{{4}}-\d{{2}}-\d{{2}})\.json$")
        dated_files: list[tuple[str, Path]] = []
        for p in PICKS_DIR.iterdir():
            m = pat.match(p.name)
            if m and m.group(1) < cutoff_d:
                dated_files.append((m.group(1), p))
        dated_files.sort(key=lambda pair: pair[0], reverse=True)
        for _d, p in dated_files[:10]:
            snap = _validate_snap(p)
            if snap is not None:
                return snap
        # Fallback to latest_{mkt}.json ONLY if its date is strictly < cutoff_d
        return _validate_snap(PICKS_DIR / f"latest_{mkt}.json")

    return _validate_snap(PICKS_DIR / f"latest_{mkt}.json")


def _load_today_earlier_official_snapshot(
    market: str,
    trade_date: str,
    *,
    before_generated_at: str | None = None,
    exclude_artifact: str | None = None,
) -> dict[str, Any] | None:
    """Load today's earlier official preview snapshot (e.g., CN 10:15 before 14:45, US 22:00 before 23:15)."""
    mkt = market.upper()
    td = str(trade_date or "")[:10]
    if not td or not PICKS_DIR.exists():
        return None
    pat = re.compile(rf"^{re.escape(mkt)}_{re.escape(td)}_(\d{{4}})\.json$")
    candidates: list[tuple[str, Path, dict[str, Any]]] = []
    for p in PICKS_DIR.iterdir():
        if exclude_artifact and p.name == exclude_artifact:
            continue
        m = pat.match(p.name)
        if not m:
            continue
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(snap, dict) or str(snap.get("market") or "").upper() != mkt:
            continue
        if str(snap.get("date") or "")[:10] != td:
            continue
        gen_at = str(snap.get("generated_at") or "")
        if before_generated_at and gen_at and gen_at >= before_generated_at:
            continue
        phase = str(snap.get("official_session_phase") or "")
        trig = str(snap.get("trigger") or "").lower()
        # Prefer formal earlier preview slots (10:15 MORNING_PREVIEW / 22:00 PREMARKET_PREVIEW)
        is_preview = phase in {"MORNING_PREVIEW", "PREMARKET_PREVIEW"} or ("10:15" in trig) or ("22:00" in trig)
        if not is_preview:
            continue
        if not (snap.get("top_picks") or []):
            continue
        candidates.append((gen_at or m.group(1), p, snap))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][2]


def _is_rr_or_plan_only_cap(gate_reasons: list[str] | None) -> bool:
    """Return True when every gate reason is solely a new-entry RR / order-plan invariant cap (not momentum breakdown)."""
    rs = [str(r or "").strip() for r in (gate_reasons or []) if str(r or "").strip()]
    if not rs:
        return False
    rr_plan_tokens = ("扣费净盈亏比不足", "计划不变量冲突", "交易计划价位不变量失效")
    return all(any(tok in r for tok in rr_plan_tokens) for r in rs)


def _extract_rr_plan_reason_snippet(text: str) -> str:
    """Extract concise new-entry RR / plan-cap reason without trailing '(封顶C级)' clutter."""
    s = _clean_text(str(text or "").strip())
    m = re.search(r"(扣费净盈亏比不足\([^)）]+\)|计划不变量冲突:[^；;（(]+|交易计划价位不变量失效\([^)）]+\))", s)
    if m:
        snippet = m.group(1)
        snippet = re.sub(r"[,，]\s*封顶C级", "", snippet)
        return snippet
    return "扣费净盈亏比不足"


def _reconcile_same_screen_tracking(
    snapshot: dict[str, Any],
    market: str,
    *,
    spot_cache: dict[str, Any] | None = None,
) -> None:
    """Guarantee single-source parity across Card 1 (`incumbent_tracking`) and Card 2 (`intraday_prior_picks`).

    1. Hydrates non-live-synced rows from the same `spot_cache` so both cards never display divergent prices.
    2. Re-checks stop-loss breaches whenever a fresher spot price is hydrated.
    3. Eliminates split-brain narratives when the same symbol is structurally healthy (A/B) in prior-day
       holding tracking yet only capped on new-entry RR / breakout-plan invariants in today's unretained list.
    """
    mkt = str(market or snapshot.get("market") or "US").upper()
    cur_sym = "$" if mkt == "US" else "¥"
    inc_list = snapshot.get("incumbent_tracking") if isinstance(snapshot.get("incumbent_tracking"), list) else []
    ip_list = snapshot.get("intraday_prior_picks") if isinstance(snapshot.get("intraday_prior_picks"), list) else []
    if not inc_list and not ip_list:
        return

    # 1. Shared spot-price hydration for rows not already updated by live regular-session integrity sync
    if isinstance(spot_cache, dict) and spot_cache:
        for row in inc_list:
            if not isinstance(row, dict) or not row.get("symbol") or row.get("live_synced_at"):
                continue
            sym_u = str(row["symbol"]).upper()
            sp = spot_cache.get(sym_u)
            sp_px = float((sp or {}).get("price") or (sp or {}).get("close") or 0.0) if isinstance(sp, dict) else 0.0
            sp_prev_c = float((sp or {}).get("prev_close") or 0.0) if isinstance(sp, dict) else 0.0
            sp_hi = float((sp or {}).get("high") or 0.0) if isinstance(sp, dict) else 0.0
            if sp_px > 0.0:
                row["current_price"] = round(sp_px, 3)
                prev_px = float(row.get("prev_price") or 0.0)
                if prev_px > 0.0:
                    row["chg_since_prev_pct"] = round((sp_px / prev_px - 1.0) * 100.0, 2)
                prev_stop = float(row.get("prev_stop") or 0.0)
                ac_inc = str(row.get("asset_class") or "equity")
                is_ld_inc = bool(
                    mkt == "CN"
                    and is_cn_spot_limit_down_locked(sym_u, sp_px, prev_close=sp_prev_c, high_price=sp_hi, asset_class=ac_inc)
                )
                if (
                    ((prev_stop > 0.0 and sp_px <= prev_stop) or is_ld_inc)
                    and row.get("status") not in {"EXIT_STOP_OR_VETO", "STOP_BREACH_PENDING"}
                    and not row.get("latched_exit")
                ):
                    snap_td_r = str(snapshot.get("date") or "")[:10]
                    dec_sp_inc = evaluate_holding_lifecycle_state(
                        market=mkt,
                        symbol=sym_u,
                        scope="INCUMBENT",
                        current_price=sp_px,
                        stop_loss=prev_stop,
                        prev_close=sp_prev_c,
                        high_price=sp_hi,
                        asset_class=ac_inc,
                        conviction_tier=str(row.get("conviction_tier") or ""),
                        conviction_score=row.get("conviction_score"),
                        prior_status=str(row.get("status") or ""),
                        trade_date=snap_td_r,
                        persist_state=False,
                    )
                    row["status"] = dec_sp_inc.status
                    row["status_cn"] = dec_sp_inc.status_cn
                    row["note"] = dec_sp_inc.note
                    row["t1_locked"] = dec_sp_inc.t1_locked
                    row["limit_down_locked"] = dec_sp_inc.limit_down_locked

        for row in ip_list:
            if not isinstance(row, dict) or not row.get("symbol") or row.get("live_synced_at"):
                continue
            sym_u = str(row["symbol"]).upper()
            sp = spot_cache.get(sym_u)
            sp_px = float((sp or {}).get("price") or (sp or {}).get("close") or 0.0) if isinstance(sp, dict) else 0.0
            sp_prev_c = float((sp or {}).get("prev_close") or 0.0) if isinstance(sp, dict) else 0.0
            sp_hi = float((sp or {}).get("high") or 0.0) if isinstance(sp, dict) else 0.0
            if sp_px > 0.0:
                row["current_price"] = round(sp_px, 3)
                prior_px = float(row.get("prior_price") or 0.0)
                if prior_px > 0.0:
                    row["chg_since_prior_pct"] = round((sp_px / prior_px - 1.0) * 100.0, 2)
                prior_stop = float(row.get("prior_stop") or 0.0)
                ac_ip = str(row.get("asset_class") or "equity")
                is_ld_ip = bool(
                    mkt == "CN"
                    and is_cn_spot_limit_down_locked(sym_u, sp_px, prev_close=sp_prev_c, high_price=sp_hi, asset_class=ac_ip)
                )
                if (
                    ((prior_stop > 0.0 and sp_px <= prior_stop) or is_ld_ip)
                    and row.get("status") not in {"EXIT_STOP_OR_VETO", "STOP_BREACH_PENDING"}
                    and not row.get("latched_exit")
                ):
                    snap_td_ip = str(snapshot.get("date") or "")[:10]
                    dec_sp_ip = evaluate_holding_lifecycle_state(
                        market=mkt,
                        symbol=sym_u,
                        scope="INTRADAY_PRIOR",
                        current_price=sp_px,
                        stop_loss=prior_stop,
                        prev_close=sp_prev_c,
                        high_price=sp_hi,
                        asset_class=ac_ip,
                        conviction_tier=str(row.get("conviction_tier") or ""),
                        conviction_score=row.get("conviction_score"),
                        prior_status=str(row.get("status") or ""),
                        trade_date=snap_td_ip,
                        persist_state=False,
                    )
                    row["status"] = dec_sp_ip.status
                    row["status_cn"] = dec_sp_ip.status_cn
                    row["note"] = dec_sp_ip.note
                    row["t1_locked"] = dec_sp_ip.t1_locked
                    row["limit_down_locked"] = dec_sp_ip.limit_down_locked

    # 2. Cross-card reconciliation for symbols visible in BOTH sections simultaneously
    inc_by_sym = {
        str(r["symbol"]).upper(): r
        for r in inc_list
        if isinstance(r, dict) and r.get("symbol")
    }
    for r_ip in ip_list:
        if not isinstance(r_ip, dict) or not r_ip.get("symbol"):
            continue
        sym_u = str(r_ip["symbol"]).upper()
        r_inc = inc_by_sym.get(sym_u)
        if not r_inc:
            continue

        # 2a. Identical current_price across both cards
        inc_px = float(r_inc.get("current_price") or 0.0)
        ip_px = float(r_ip.get("current_price") or 0.0)
        if inc_px > 0.0 and ip_px > 0.0 and abs(inc_px - ip_px) > 1e-6:
            # Prefer whichever row carries a fresher live sync timestamp; otherwise anchor to incumbent_tracking
            if r_ip.get("live_synced_at") and not r_inc.get("live_synced_at"):
                auth_px = ip_px
            else:
                auth_px = inc_px
            r_inc["current_price"] = round(auth_px, 3)
            r_ip["current_price"] = round(auth_px, 3)
            prev_px = float(r_inc.get("prev_price") or 0.0)
            if prev_px > 0.0:
                r_inc["chg_since_prev_pct"] = round((auth_px / prev_px - 1.0) * 100.0, 2)
            prior_px = float(r_ip.get("prior_price") or 0.0)
            if prior_px > 0.0:
                r_ip["chg_since_prior_pct"] = round((auth_px / prior_px - 1.0) * 100.0, 2)

        if r_ip.get("retained_in_current"):
            continue

        inc_st = str(r_inc.get("status") or "")
        ip_st = str(r_ip.get("status") or "")
        ip_note = str(r_ip.get("note") or "")
        inc_note = str(r_inc.get("note") or "")
        prior_stop = float(r_ip.get("prior_stop") or 0.0)
        cur_px_now = float(r_ip.get("current_price") or 0.0)

        # 2b. Prior-day holding is structurally healthy (A/B), while intraday prior card was only capped
        # on new-entry RR / order-plan invariants -> harmonize score & wording so the page never contradicts itself.
        ip_rr_only = bool(
            r_ip.get("rr_or_plan_only_cap")
            or any(tok in ip_note for tok in ("扣费净盈亏比不足", "计划不变量冲突", "交易计划价位不变量失效"))
        )
        if (
            inc_st == "HOLD_HEALTHY"
            and ip_st in {"HOLD_WATCH", "HOLD_HEALTHY"}
            and ip_rr_only
            and not (prior_stop > 0.0 and cur_px_now > 0.0 and cur_px_now <= prior_stop)
        ):
            inc_tier = str(r_inc.get("conviction_tier") or "B")
            inc_score = r_inc.get("conviction_score")
            reason_bit = _extract_rr_plan_reason_snippet(str(r_ip.get("rr_or_plan_reason") or ip_note))
            r_ip["status"] = "HOLD_WATCH"
            r_ip["status_cn"] = "新买赔率偏紧·守原止损"
            r_ip["conviction_tier"] = inc_tier
            if inc_score is not None:
                r_ip["conviction_score"] = inc_score
            r_ip["note"] = (
                f"原有结构仍健康（{inc_tier}级 {inc_score if inc_score is not None else '--'}分），"
                f"仅因新开仓{reason_bit}未续选；已买者守原止损 {cur_sym}{prior_stop:.2f} 暂不加仓"
            )
        # 2c. Non-stop hard risk veto on one card must never sit alongside HOLD_HEALTHY on the other card
        elif (
            inc_st == "EXIT_STOP_OR_VETO"
            and "跌破" not in inc_note
            and ip_st in {"HOLD_HEALTHY", "HOLD_WATCH"}
        ):
            is_t1_rec = bool(mkt == "CN" and not sym_u.startswith(("511", "513", "518", "159934", "159937")))
            r_ip["status"] = "EXIT_STOP_OR_VETO"
            r_ip["status_cn"] = (
                ("T+1锁仓跌停·禁补仓" if "跌停" in inc_note else "T+1锁仓破位·禁补仓")
                if is_t1_rec
                else "触发止损/风控退出"
            )
            r_ip["t1_locked"] = is_t1_rec
            r_ip["conviction_tier"] = r_inc.get("conviction_tier") or r_ip.get("conviction_tier")
            r_ip["conviction_score"] = r_inc.get("conviction_score") if r_inc.get("conviction_score") is not None else r_ip.get("conviction_score")
            r_ip["note"] = inc_note or "触发盘中风控否决，按纪律退出"


def _build_intraday_prior_picks(
    prior_snapshot: dict[str, Any] | None,
    current_top_picks: list[dict[str, Any]],
    enriched_map: dict[str, dict[str, Any]],
    market: str,
) -> list[dict[str, Any]]:
    """Build same-day continuity tracking for earlier official picks (e.g., 10:15 morning picks at 14:45 close)."""
    if not isinstance(prior_snapshot, dict):
        return []
    prior_top = [x for x in (prior_snapshot.get("top_picks") or []) if isinstance(x, dict) and x.get("symbol")]
    if not prior_top:
        return []
    mkt = market.upper()
    cur_sym = "$" if mkt == "US" else "¥"
    cur_top_syms = {
        str(x.get("symbol") or "").upper()
        for x in (current_top_picks or [])
        if isinstance(x, dict) and x.get("symbol")
    }
    prior_phase = str(prior_snapshot.get("official_session_phase") or "")
    prior_gen = str(prior_snapshot.get("generated_at") or "")
    prior_hhmm = prior_gen[11:16] if len(prior_gen) >= 16 else ""
    if mkt == "CN":
        phase_lbl = "10:15 早盘预选" if prior_phase == "MORNING_PREVIEW" else f"{prior_hhmm or '早盘'} 基准"
    else:
        phase_lbl = "22:00 盘前定稿" if prior_phase == "PREMARKET_PREVIEW" else f"{prior_hhmm or '前序'} 基准"

    rows: list[dict[str, Any]] = []
    for p_it in prior_top:
        sym = str(p_it["symbol"]).upper()
        tp_p = p_it.get("trade_plan") or {}
        prior_px = float(tp_p.get("price") or 0.0)
        prior_stop = float(tp_p.get("stop_loss") or 0.0)
        prior_buy_lo = float(tp_p.get("ideal_buy_low") or 0.0)
        prior_buy_hi = float(tp_p.get("ideal_buy_high") or 0.0)
        cand = enriched_map.get(sym)
        retained = sym in cur_top_syms

        cur_px = float((cand.get("trade_plan") or {}).get("price") or 0.0) if isinstance(cand, dict) else prior_px
        chg_pct = round((cur_px / prior_px - 1.0) * 100.0, 2) if (prior_px > 0 and cur_px > 0) else None
        cur_tier = str((cand or {}).get("conviction_tier") or p_it.get("conviction_tier") or "B")
        cur_score = (cand or {}).get("conviction_score") if isinstance(cand, dict) else p_it.get("conviction_score")

        rr_only_cap = False
        rr_only_reason = ""
        t1_flag_ip = bool(mkt == "CN" and not sym.startswith(("511", "513", "518", "159934", "159937")))
        ld_flag_ip = False
        if retained or isinstance(cand, dict):
            veto_c = (cand or {}).get("veto") or {} if isinstance(cand, dict) else {}
            gate_rs = list((cand or {}).get("hard_gate_reasons") or []) if isinstance(cand, dict) else []
            cn_sev_ip, cn_sev_msg_ip = is_cn_event_severe_gated(cand) if (mkt == "CN" and isinstance(cand, dict)) else (False, "")
            chase_hot = bool(
                isinstance(cand, dict)
                and (
                    is_single_day_chase_gated(cand, mkt)
                    or is_multi_day_chase_gated(cand, mkt)
                    or is_overheat_gated(cand)
                )
            )
            fade_or_tail = bool(
                isinstance(cand, dict)
                and (
                    is_supply_fade_gated(cand)
                    or (mkt == "CN" and is_cn_tail_spike_gated(cand))
                )
            )
            ice_flag_ip = bool(veto_c.get("ice_veto"))
            bl_flag_ip = bool(veto_c.get("blacklist_veto"))
            sharp_ip = bool(isinstance(cand, dict) and is_sharp_drop_gated(cand))
            rr_only_cap = bool(
                not retained
                and not (prior_stop > 0 and cur_px > 0 and cur_px <= prior_stop)
                and not bl_flag_ip
                and not cn_sev_ip
                and not ice_flag_ip
                and not sharp_ip
                and not chase_hot
                and not fade_or_tail
                and cur_tier == "C"
                and _is_rr_or_plan_only_cap(gate_rs)
            )
            if rr_only_cap and gate_rs:
                rr_only_reason = _extract_rr_plan_reason_snippet(gate_rs[0])
            raw_hint_ip = (
                (veto_c.get("supply_fade_reasons") or [None])[0]
                or (veto_c.get("ice_reasons") or [None])[0]
                or (gate_rs[0] if gate_rs else "")
            )
            dec_ip = evaluate_holding_lifecycle_state(
                market=mkt,
                symbol=sym,
                scope="INTRADAY_PRIOR",
                current_price=cur_px,
                stop_loss=prior_stop,
                prev_close=float((cand or {}).get("prev_close") or 0.0) if isinstance(cand, dict) else 0.0,
                high_price=float((cand or {}).get("high_price") or 0.0) if isinstance(cand, dict) else 0.0,
                asset_class=str((cand or p_it).get("asset_class") or "equity"),
                conviction_tier=cur_tier,
                conviction_score=cur_score,
                blacklist_veto=bl_flag_ip,
                cn_event_severe=cn_sev_ip,
                cn_event_reason=cn_sev_msg_ip,
                chase_hot=chase_hot,
                fade_or_tail=fade_or_tail,
                is_tail_window=is_tail_session_window(mkt),
                ice_veto=ice_flag_ip,
                sharp_drop=sharp_ip,
                retained_in_current=retained,
                rr_or_plan_only_cap=rr_only_cap,
                rr_or_plan_reason=rr_only_reason,
                reason_hint=_clean_text(str(raw_hint_ip or "")),
                persist_state=False,
            )
            st_code = dec_ip.status
            st_cn = dec_ip.status_cn
            note = dec_ip.note
            t1_flag_ip = dec_ip.t1_locked
            ld_flag_ip = dec_ip.limit_down_locked
        else:
            st_code = "HOLD_WATCH"
            st_cn = "未续选·守原止损"
            note = f"本批未续选，已买者沿早盘止损位 {cur_sym}{prior_stop:.2f} 跟踪（点代码看实时 K 线诊断）"

        rows.append(
            {
                "symbol": sym,
                "name": str(p_it.get("name") or sym),
                "asset_class": str(p_it.get("asset_class") or "equity"),
                "cluster": str(p_it.get("cluster") or ""),
                "prior_phase": prior_phase,
                "prior_phase_label": phase_lbl,
                "prior_generated_at": prior_gen,
                "prior_time": prior_hhmm,
                "prior_price": round(prior_px, 3) if prior_px > 0 else None,
                "prior_stop": round(prior_stop, 3) if prior_stop > 0 else None,
                "prior_buy_low": round(prior_buy_lo, 3) if prior_buy_lo > 0 else None,
                "prior_buy_high": round(prior_buy_hi, 3) if prior_buy_hi > 0 else None,
                "prior_tier": str(p_it.get("conviction_tier") or ""),
                "prior_score": p_it.get("conviction_score"),
                "current_price": round(cur_px, 3) if cur_px > 0 else None,
                "chg_since_prior_pct": chg_pct,
                "conviction_tier": cur_tier,
                "conviction_score": cur_score,
                "retained_in_current": retained,
                "rr_or_plan_only_cap": rr_only_cap,
                "rr_or_plan_reason": rr_only_reason,
                "status": st_code,
                "status_cn": st_cn,
                "note": note,
                "t1_locked": t1_flag_ip,
                "limit_down_locked": ld_flag_ip,
            }
        )
    return rows


def _is_incumbent_still_healthy(
    cand: dict[str, Any],
    prev_item: dict[str, Any],
    market: str,
) -> tuple[bool, str]:
    """Check whether a previous benchmark top pick still passes all real-money survival gates."""
    veto = cand.get("veto") or {}
    ext_g = cand.get("extended_guard") or {}
    tier = str(cand.get("conviction_tier") or "C")
    cat = str(cand.get("category") or "watch")
    act = str(cand.get("action") or "NO_BUY")
    tp = cand.get("trade_plan") or {}
    cur_px = float(tp.get("price") or 0.0)
    prev_stop = float((prev_item.get("trade_plan") or {}).get("stop_loss") or 0.0)

    if prev_stop > 0 and cur_px > 0 and cur_px <= prev_stop:
        return False, f"跌破原止损位({prev_stop:.2f})"
    if ext_g.get("code") == "EXT_GAP_BELOW_STOP":
        return False, "扩展盘/夜盘跌破止损位"
    if veto.get("ice_veto") or veto.get("blacklist_veto") or tier == "D" or cat == "avoid" or act == "AVOID_EXIT":
        reason = (cand.get("veto_reasons") or ["触发量价风控否决"])[0]
        return False, str(reason)
    if is_sharp_drop_gated(cand):
        return False, "当日急跌防接刀门控"
    if is_supply_fade_gated(cand):
        return False, "放量冲高回落警戒"
    if is_single_day_chase_gated(cand, market) or is_multi_day_chase_gated(cand, market) or is_overheat_gated(cand, ext_g):
        return False, "急涨/过热防追高门控"
    if market == "CN":
        cn_sev, cn_sev_msg = is_cn_event_severe_gated(cand)
        if cn_sev:
            return False, f"A股事件排雷({cn_sev_msg})"
        if is_cn_tail_spike_gated(cand):
            return False, "尾盘偏离VWAP急拉偷袭警戒"
    if is_imminent_earnings_gate(cand.get("event_risk"), max_days=2):
        return False, "临近财报窗口(<=2天)"
    if tier not in ("A", "B"):
        return False, f"信念分降级({tier}级 {cand.get('conviction_score', '-')})"
    if cand.get("critique_passed") is False:
        return False, f"反事实自检否决({cand.get('veto_reason') or 'self_critique_veto'})"
    net_rr = cand.get("net_reward_risk")
    if net_rr is None or float(net_rr) < 1.0:
        return False, "扣费净盈亏比不足1.0"
    return True, ""


def _apply_anchor_hysteresis_lock(
    prev_snapshot: dict[str, Any] | None,
    enriched_map: dict[str, dict[str, Any]],
    fresh_selected: list[dict[str, Any]],
    *,
    market: str,
    max_picks: int,
    max_voluntary_swaps: int = 2,
    upgrade_margin: int = 8,
    max_etf_seats: int = 2,
    regime_state: str = "NEUTRAL",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stabilize daily top picks via hysteresis lock: keep healthy incumbents & cap voluntary swaps <= 2."""
    def _is_etf_item(item: dict[str, Any]) -> bool:
        if "is_etf" in item:
            return bool(item.get("is_etf"))
        if str(item.get("asset_class") or "").lower() == "etf":
            return True
        return bool(classify_asset_track(str(item.get("symbol") or ""), market, item).get("is_etf"))

    prev_top = [
        x for x in ((prev_snapshot or {}).get("top_picks") or [])
        if isinstance(x, dict) and x.get("symbol")
    ]
    if not prev_top:
        out_fresh: list[dict[str, Any]] = []
        for it in fresh_selected[:max_picks]:
            cp = dict(it)
            cp["anchor_retained"] = False
            cp["anchor_badge"] = "首期定榜"
            out_fresh.append(cp)
        return out_fresh, {
            "hysteresis_applied": False,
            "prev_generated_at": None,
            "prev_count": 0,
            "retained_count": 0,
            "retained_symbols": [],
            "risk_evicted_count": 0,
            "risk_evicted": [],
            "voluntary_swaps": 0,
            "max_voluntary_swaps": max_voluntary_swaps,
            "promoted_symbols": [x["symbol"] for x in out_fresh],
            "summary": "本期无同周期旧基准，按全市场五维信念完成首期定榜。",
        }

    healthy_incumbents: list[dict[str, Any]] = []
    evicted_risk: list[dict[str, Any]] = []
    prev_syms: set[str] = set()

    for p_it in prev_top:
        sym = str(p_it["symbol"]).upper()
        prev_syms.add(sym)
        cand = enriched_map.get(sym)
        if cand is None:
            evicted_risk.append(
                {
                    "symbol": sym,
                    "name": p_it.get("name") or sym,
                    "reason": "本期行情缺失或退出筛选池",
                    "prev_score": p_it.get("conviction_score"),
                    "new_score": None,
                }
            )
            continue
        ok, reason = _is_incumbent_still_healthy(cand, p_it, market)
        if ok:
            healthy_incumbents.append(dict(cand))
        else:
            evicted_risk.append(
                {
                    "symbol": sym,
                    "name": cand.get("name") or p_it.get("name") or sym,
                    "reason": reason,
                    "prev_score": p_it.get("conviction_score"),
                    "new_score": cand.get("conviction_score"),
                }
            )

    healthy_incumbents.sort(key=_setup_sort_key)
    final_list: list[dict[str, Any]] = []
    deferred_etf_pool: list[tuple[dict[str, Any], bool]] = []
    etf_in_final = 0
    for inc_it in healthy_incumbents:
        if len(final_list) >= max_picks:
            break
        if _is_etf_item(inc_it):
            if etf_in_final >= max_etf_seats:
                deferred_etf_pool.append((inc_it, True))
                continue
            etf_in_final += 1
        final_list.append(inc_it)
    final_syms = {str(x["symbol"]).upper() for x in final_list}

    challengers = [
        dict(x) for x in fresh_selected
        if str(x["symbol"]).upper() not in final_syms
        and x.get("conviction_tier") in ("A", "B")
        and x.get("category") != "avoid"
        and x.get("critique_passed") is not False
    ]
    challengers.sort(key=_setup_sort_key)

    # 1) First fill vacant slots left by risk evictions (respecting max_etf_seats <= 2 first)
    promoted_syms: list[str] = []
    used_challengers: set[str] = set()
    for ch in challengers:
        if len(final_list) >= max_picks:
            break
        csym = str(ch["symbol"]).upper()
        if csym in final_syms:
            continue
        if _is_etf_item(ch):
            if etf_in_final >= max_etf_seats:
                deferred_etf_pool.append((ch, False))
                continue
            etf_in_final += 1
        final_list.append(ch)
        final_syms.add(csym)
        used_challengers.add(csym)
        promoted_syms.append(csym)

    # Backfill deferred ETFs ONLY when qualified equities cannot fill remaining seats
    if len(final_list) < max_picks and deferred_etf_pool:
        for def_it, from_inc in deferred_etf_pool:
            if len(final_list) >= max_picks:
                break
            dsym = str(def_it["symbol"]).upper()
            if dsym in final_syms:
                continue
            final_list.append(def_it)
            final_syms.add(dsym)
            etf_in_final += 1
            if not from_inc:
                used_challengers.add(dsym)
                promoted_syms.append(dsym)

    for def_it, from_inc in deferred_etf_pool:
        dsym = str(def_it["symbol"]).upper()
        if from_inc and dsym not in final_syms:
            evicted_risk.append(
                {
                    "symbol": dsym,
                    "name": def_it.get("name") or dsym,
                    "reason": f"ETF主榜席位限额(<= {max_etf_seats}席)，转入ETF动量轮动独立轨",
                    "prev_score": def_it.get("conviction_score"),
                    "new_score": def_it.get("conviction_score"),
                }
            )

    # 2) Voluntary upgrades: at most `max_voluntary_swaps` healthy incumbents may be replaced, and ONLY if challenger clearly outperforms
    voluntary_swaps: list[dict[str, Any]] = []
    remaining_challengers = [ch for ch in challengers if str(ch["symbol"]).upper() not in used_challengers and str(ch["symbol"]).upper() not in final_syms]
    for ch in remaining_challengers:
        if len(voluntary_swaps) >= max_voluntary_swaps:
            break
        # Find weakest currently-retained incumbent
        inc_in_final = [x for x in final_list if str(x["symbol"]).upper() in prev_syms]
        if not inc_in_final:
            break
        weakest = max(inc_in_final, key=_setup_sort_key)  # highest sort tuple = weakest
        ch_is_etf = _is_etf_item(ch)
        wk_is_etf = _is_etf_item(weakest)
        if ch_is_etf and not wk_is_etf and etf_in_final >= max_etf_seats:
            continue
        ch_sc = int(ch.get("conviction_score") or 0)
        wk_sc = int(weakest.get("conviction_score") or 0)
        ch_tier = str(ch.get("conviction_tier") or "B")
        wk_tier = str(weakest.get("conviction_tier") or "B")
        clear_upgrade = (ch_sc >= wk_sc + upgrade_margin) or (ch_tier == "A" and wk_tier == "B" and ch_sc >= wk_sc + 5)
        if not clear_upgrade:
            continue
        wk_sym = str(weakest["symbol"]).upper()
        ch_sym = str(ch["symbol"]).upper()
        final_list = [x for x in final_list if str(x["symbol"]).upper() != wk_sym]
        final_list.append(ch)
        if wk_is_etf and not ch_is_etf:
            etf_in_final = max(0, etf_in_final - 1)
        elif ch_is_etf and not wk_is_etf:
            etf_in_final += 1
        final_syms.discard(wk_sym)
        final_syms.add(ch_sym)
        promoted_syms.append(ch_sym)
        voluntary_swaps.append(
            {
                "out": wk_sym,
                "out_score": wk_sc,
                "in": ch_sym,
                "in_score": ch_sc,
                "score_delta": ch_sc - wk_sc,
            }
        )

    # 3) US RISK_OFF Orthogonal Tactical Pod Seat Guarantee (1~2 seats for qualified US_CONNORS_MR / US_PEAD_AVWAP):
    # Prevents stale non-pod RIGHT_SIDE_LEADER ('高位博弈') incumbents from locking out 100% of RISK_OFF tactical pods.
    if str(market).upper() == "US" and str(regime_state).upper() == "RISK_OFF":
        def _has_us_risk_off_pod(item_p: dict[str, Any]) -> bool:
            if _is_etf_item(item_p) or item_p.get("critique_passed") is False:
                return False
            osr_p = item_p.get("osr")
            if osr_p is not None and float(osr_p) >= 0.60:
                return False
            sp_p = item_p.get("strategy_pod")
            if not isinstance(sp_p, dict):
                return False
            pids_p = set(sp_p.get("pod_ids") or ([sp_p.get("pod_id")] if sp_p.get("pod_id") else []))
            return bool(pids_p & {"US_CONNORS_MR", "US_PEAD_AVWAP"})

        qual_pod_challengers = [
            ch for ch in challengers
            if str(ch["symbol"]).upper() not in final_syms
            and _has_us_risk_off_pod(ch)
        ]
        cur_pod_cnt = sum(1 for x in final_list if _has_us_risk_off_pod(x))
        target_pod_seats = min(2, max(1, max_picks // 3), cur_pod_cnt + len(qual_pod_challengers))
        for pod_ch in qual_pod_challengers:
            if cur_pod_cnt >= target_pod_seats:
                break
            replaceable = [
                x for x in final_list
                if not _is_etf_item(x) and not _has_us_risk_off_pod(x)
            ]
            if not replaceable:
                break
            # In RISK_OFF, displace RIGHT_SIDE_LEADER / 高位博弈 non-pod incumbents first, then weakest conviction
            victim = max(
                replaceable,
                key=lambda x: (
                    1 if str(x.get("signal_track") or "").upper() == "RIGHT_SIDE_LEADER" else 0,
                    1 if str(x.get("tactical_tag") or "") == "高位博弈" else 0,
                    _setup_sort_key(x),
                ),
            )
            vic_sym = str(victim["symbol"]).upper()
            pch_sym = str(pod_ch["symbol"]).upper()
            final_list = [x for x in final_list if str(x["symbol"]).upper() != vic_sym]
            final_list.append(pod_ch)
            final_syms.discard(vic_sym)
            final_syms.add(pch_sym)
            promoted_syms.append(pch_sym)
            cur_pod_cnt += 1
            voluntary_swaps.append(
                {
                    "out": vic_sym,
                    "out_score": int(victim.get("conviction_score") or 0),
                    "in": pch_sym,
                    "in_score": int(pod_ch.get("conviction_score") or 0),
                    "score_delta": int(pod_ch.get("conviction_score") or 0) - int(victim.get("conviction_score") or 0),
                    "reason": "US_RISK_OFF_TACTICAL_POD_RESERVE",
                }
            )

    final_list.sort(key=_setup_sort_key)
    retained_syms: list[str] = []
    for it in final_list:
        sym_u = str(it["symbol"]).upper()
        is_ret = sym_u in prev_syms
        it["anchor_retained"] = is_ret
        it["anchor_badge"] = "续留核心" if is_ret else "本批新晋"
        if is_ret:
            retained_syms.append(sym_u)

    parts = [f"保留 {len(retained_syms)}/{len(prev_top)} 只健康基准"]
    if evicted_risk:
        parts.append(f"风控移出 {len(evicted_risk)} 只")
    if voluntary_swaps:
        parts.append(f"优胜替换 {len(voluntary_swaps)} 只(上限{max_voluntary_swaps})")
    if promoted_syms:
        parts.append(f"新晋 {len(promoted_syms)} 只")

    stability_meta = {
        "hysteresis_applied": True,
        "prev_generated_at": (prev_snapshot or {}).get("generated_at"),
        "prev_count": len(prev_top),
        "retained_count": len(retained_syms),
        "retained_symbols": retained_syms,
        "risk_evicted_count": len(evicted_risk),
        "risk_evicted": evicted_risk,
        "voluntary_swaps": len(voluntary_swaps),
        "voluntary_swap_details": voluntary_swaps,
        "max_voluntary_swaps": max_voluntary_swaps,
        "promoted_symbols": promoted_syms,
        "summary": "强滞回防抖锁：" + "，".join(parts) + "。",
    }
    return final_list[:max_picks], stability_meta


def _build_llm_live_context(
    market: str,
    us_sess: dict[str, Any] | None,
    session_rotation: dict[str, Any] | None,
) -> dict[str, Any]:
    """Collect zero-LLM live tape context (23H night / futures / overseas chips / co-located Trading Desk brief)."""
    now_utc = datetime.now(timezone.utc)
    now_cn = now_utc.astimezone(TZ_CN)
    wd_cn = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[now_cn.weekday()]
    ctx: dict[str, Any] = {
        "now_cn": f"{now_cn.strftime('%Y-%m-%d %H:%M UTC+8')} ({wd_cn})",
        "weekday_cn": wd_cn,
        "market": market.upper(),
    }
    if market.upper() == "US":
        from backend.extended_session import is_cme_futures_open

        sess = us_sess or classify_us_session(now_utc.astimezone(TZ_ET))
        ctx["session"] = sess.get("session")
        ctx["session_label"] = sess.get("label_cn")
        ctx["trade_date"] = sess.get("trade_date") or get_us_trade_date(now_utc).isoformat()
        ctx["is_23h_active"] = bool(sess.get("is_23h_active"))
        ctx["is_closed"] = bool(sess.get("is_closed"))
        ctx["next_trading_day"] = sess.get("next_trading_day")
        if is_cme_futures_open(now_utc):
            try:
                futs = fetch_us_futures_overnight(force=False)
                ctx["futures"] = [
                    f"{f['label']} {f['chg_pct']:+.2f}%"
                    for f in futs
                    if f.get("status") == "OK" and f.get("chg_pct") is not None
                ]
            except Exception:
                pass
        td_brief = load_trading_desk_brief(now_utc=now_utc)
        if (
            td_brief.get("fresh")
            and td_brief.get("freshness_tier") == "LIVE"
            and not td_brief.get("stale_reasons")
        ):
            ctx["trading_desk_now"] = {
                    "advisory_only": True,
                    "note": "仅作背景参考；如与本台实测广度或个股1D涨跌冲突，严格以本台实测数据为准",
                    "badge": td_brief.get("badge"),
                    "headline": td_brief.get("headline"),
                    "plain_guide": td_brief.get("plain_guide"),
                    "next_gate": td_brief.get("next_gate"),
                }
            if not ctx["is_closed"]:
                td_live = load_trading_desk_live_quotes(now_utc=now_utc)
                if td_live.get("fresh") and isinstance(td_live.get("quotes"), dict):
                    ov_bits = []
                    for sym_o, lbl_o in (("2330.TW", "台积电台股"), ("000660.KS", "SK海力士"), ("005930.KS", "三星电子"), ("ASML.AS", "阿斯麦欧股")):
                        qo = td_live["quotes"].get(sym_o)
                        if isinstance(qo, dict) and qo.get("chg") is not None:
                            ov_bits.append(f"{lbl_o} {float(qo['chg']):+.2f}%")
                    if ov_bits:
                        ctx["overseas_chips"] = ov_bits
    else:
        cn_sess = is_market_live_intraday("CN", now_utc=now_utc)
        ctx["session"] = cn_sess.get("session")
        ctx["session_label"] = cn_sess.get("label_cn")
        ctx["trade_date"] = cn_sess.get("trade_date") or _resolve_market_trade_date("CN", now_utc)
        ctx["is_closed"] = bool(cn_sess.get("is_weekend") or cn_sess.get("is_holiday"))
        ctx["next_trading_day"] = get_next_cn_trading_day(now_cn.date(), strict=not is_cn_trading_day(now_cn.date())).isoformat()
    if session_rotation and session_rotation.get("active"):
        ctx["rotation_session"] = session_rotation.get("session_label")
    return ctx


def _collect_prev_anchor_alerts(
    prev_snapshot: dict[str, Any] | None,
    prelim_map: dict[str, dict[str, Any]],
    market: str,
) -> list[str]:
    """Summarize material live breaches / reversals on previous benchmark incumbents for Now-First PM synthesis."""
    if not prev_snapshot:
        return []
    cur = "$" if market.upper() == "US" else "¥"
    alerts: list[str] = []
    for p_it in (prev_snapshot.get("top_picks") or []):
        if not isinstance(p_it, dict) or not p_it.get("symbol"):
            continue
        sym = str(p_it["symbol"]).upper()
        cand = prelim_map.get(sym)
        if not cand:
            continue
        ok, reason = _is_incumbent_still_healthy(cand, p_it, market)
        eq = cand.get("extended_quote") or {}
        if not ok:
            alerts.append(f"上期基准 {sym}({cand.get('name', sym)}) 触发淘汰/降级：{reason}")
        elif eq.get("available") and eq.get("vs_post_chg_pct") is not None and float(eq["vs_post_chg_pct"]) <= -2.5:
            alerts.append(
                f"上期基准 {sym} {eq.get('session_label', '夜盘')}报 {cur}{float(eq['price']):.2f}，"
                f"相对昨20:00盘后倒跌 {float(eq['vs_post_chg_pct']):+.2f}%"
            )
    return alerts[:8]


def run_daily_picks(
    market: str,
    top_n: int | None = None,
    live: bool = True,
    trigger: str = "manual",
    apply_hysteresis: bool = True,
) -> dict[str, Any]:
    """Run full-universe scan, Trading-Desk 5-pillar conviction + hysteresis lock + Now-First PM synthesis."""
    mkt = market.upper()
    if mkt not in {"US", "CN"}:
        raise ValueError(f"Unsupported market: {market}")

    mkt_lock = _MARKET_EXEC_LOCKS[mkt]
    with mkt_lock:
        cfg = load_schedule_config()
        n = max(6, top_n if top_n is not None else int(cfg["top_n"]))
        today_td = _resolve_market_trade_date(mkt)
        # CN incumbent tracking MUST strictly reference the previous trading day (< today_td), NEVER today's earlier run!
        prev_snapshot = (
            _load_previous_official_snapshot(mkt, before_date=today_td if mkt == "CN" else None)
            if apply_hysteresis
            else None
        )
        prev_day_snapshot = (
            prev_snapshot
            if mkt == "CN"
            else (_load_previous_official_snapshot("US", before_date=today_td) if apply_hysteresis else None)
        )

        t_start = time.monotonic()
        with _PICKS_LOCK:
            _RUN_IN_PROGRESS[mkt] = True
        _set_progress(mkt, "queued", 0, 0, running=True, started_at=t_start, error="", mode="rebalance")

        def _on_progress(stage: str, done: int, total: int) -> None:
            _set_progress(mkt, stage, done, total, running=True, mode="rebalance")

        if live:
            from backend.trading_desk_bridge import cross_desk_heavy_scan_lock

            with cross_desk_heavy_scan_lock(timeout_sec=45.0):
                return _run_daily_picks_locked(
                    mkt=mkt,
                    cfg=cfg,
                    n=n,
                    prev_snapshot=prev_snapshot,
                    prev_day_snapshot=prev_day_snapshot,
                    live=live,
                    trigger=trigger,
                    apply_hysteresis=apply_hysteresis,
                    on_progress=_on_progress,
                )
        return _run_daily_picks_locked(
            mkt=mkt,
            cfg=cfg,
            n=n,
            prev_snapshot=prev_snapshot,
            prev_day_snapshot=prev_day_snapshot,
            live=live,
            trigger=trigger,
            apply_hysteresis=apply_hysteresis,
            on_progress=_on_progress,
        )


def _persist_live_cache_async(market: str, updates: list[tuple[str, pd.DataFrame]]) -> None:
    """Persist refreshed hot-cache CSVs in a background thread so disk I/O never stalls rebalance."""
    if not updates or os.environ.get("SCOUT_NO_CACHE_WRITE") == "1":
        return

    def _writer() -> None:
        try:
            for sym, df in updates:
                try:
                    _write_live_cache(market, sym, df)
                except Exception:
                    pass
        finally:
            updates.clear()
            try:
                mkt_u = (market or "").strip().upper()
                if mkt_u in {"US", "CN"}:
                    cache_obj = get_us_universe_cache() if mkt_u == "US" else get_cn_universe_cache()
                    cache_obj.trim_transient_buffers(drop_spots=False, compact_equity_frames=True)
            except Exception:
                pass
            gc.collect()
            if sys.platform.startswith("linux"):
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass

    threading.Thread(
        target=_writer,
        name=f"ScoutHotCacheFlush-{market}",
        daemon=True,
    ).start()


def _load_universe_fast_for_rebalance(
    mkt: str,
    *,
    live: bool,
    on_progress: Any,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]] | None:
    """Fast warm-RAM universe loader for US & CN official benchmark rebalance.

    Reuses the in-memory universe cache (zero cold CSV disk reads once warm) and overlays
    live batch spots (~1.5-2.5s via Sina US / Tencent CN), fetching historical OHLCV only
    for symbols with multi-day gaps, split discontinuities, missing spots, or <60 bars.
    Returns None on insufficient spot coverage so caller falls back cleanly to load_market_universe().
    """
    if not live:
        return None
    mkt_u = mkt.upper()
    cache = get_us_universe_cache() if mkt_u == "US" else get_cn_universe_cache()
    expanded_tot = expand_warm_universe_cache(
        mkt_u,
        allow_network=True,
        hydrate_missing_frames=True,
        on_progress=on_progress,
    )
    init_tot = max(int(expanded_tot or 0), 663 if mkt_u == "US" else 1025)
    on_progress("loading_cache", 0, init_tot)
    cache.ensure_warm(force=False)
    if hasattr(cache, "hydrate_missing_disk_frames"):
        cache.hydrate_missing_disk_frames()
    with cache._lock:
        frames: dict[str, pd.DataFrame] = dict(cache.frames)
        meta_map: dict[str, dict[str, Any]] = {k: dict(v) for k, v in cache.meta_map.items()}
    if not frames or not meta_map:
        return None

    # Always merge latest watchlist so newly added tickers are never omitted
    wl_meta = load_watchlist_meta(mkt_u)
    for ws, winfo in wl_meta.items():
        if ws in meta_map:
            meta_map[ws]["is_watchlist"] = True
        else:
            meta_map[ws] = dict(winfo)
            meta_map[ws]["is_watchlist"] = True
            p = winfo.get("csv_path")
            df_w = pd.DataFrame()
            if p and Path(p).exists():
                try:
                    df_w = _read_local_ohlcv(Path(p), mkt_u, ws)
                except Exception:
                    df_w = pd.DataFrame()
            hot_w = _read_live_cache(mkt_u, ws)
            if not hot_w.empty:
                df_w = _merge_incremental(df_w, hot_w, market=mkt_u) if not df_w.empty else hot_w
            if not df_w.empty:
                frames[ws] = df_w

    syms = list(meta_map.keys())
    total_syms = len(syms)
    on_progress("loading_cache", len(frames), total_syms)
    on_progress("fetching_live", 0, total_syms)

    live_updated = 0
    live_failed = 0
    disk_updates: list[tuple[str, pd.DataFrame]] = []

    if mkt_u == "US":
        now_utc = datetime.now(timezone.utc)
        now_et = now_utc.astimezone(TZ_ET)
        spot_map = fetch_us_spot_batch(syms, chunk_size=85, max_workers=6, now_utc=now_utc)
        if len(spot_map) < max(20, int(total_syms * 0.50)):
            return None
        with cache._lock:
            cache.last_spot_map = dict(spot_map)
            cache.last_spot_ts = time.monotonic()

        need_hist_syms: list[str] = []
        for s in syms:
            sp = spot_map.get(s)
            df_s = frames.get(s)
            if df_s is not None and len(df_s) >= 60 and sp and sp.get("date_str"):
                last_d = str(df_s["date_str"].iloc[-1])[:10] if "date_str" in df_s.columns else ""
                sp_d = str(sp["date_str"])[:10]
                last_rc = float(df_s["raw_close"].iloc[-1]) if "raw_close" in df_s.columns else float(df_s["close"].iloc[-1])
                prev_c = float(sp.get("prev_close") or 0.0)
                can_overlay = False
                if last_d and sp_d < last_d:
                    # Local hot cache is already newer than Sina spot date; keep as-is
                    live_updated += 1
                    continue
                if last_d == sp_d and len(df_s) >= 2:
                    prev_d = str(df_s["date_str"].iloc[-2])[:10]
                    prev_rc = float(df_s["raw_close"].iloc[-2]) if "raw_close" in df_s.columns else float(df_s["close"].iloc[-2])
                    if (
                        not _has_missing_weekdays(prev_d, last_d)
                        and (prev_c <= 0 or (prev_rc > 0 and abs(prev_rc - prev_c) / prev_c < 0.006))
                    ):
                        can_overlay = True
                elif (
                    last_d
                    and last_d < sp_d
                    and not _has_missing_weekdays(last_d, sp_d)
                    and (prev_c <= 0 or (last_rc > 0 and abs(last_rc - prev_c) / prev_c < 0.006))
                ):
                    can_overlay = True
                if can_overlay:
                    old_px = float(df_s["close"].iloc[-1])
                    merged = _overlay_us_spot_bar(df_s, sp, s, now_et=now_et)
                    frames[s] = merged
                    new_px = float(merged["close"].iloc[-1])
                    if last_d != sp_d or abs(new_px - old_px) > 1e-6:
                        disk_updates.append((s, merged))
                    live_updated += 1
                    continue
            need_hist_syms.append(s)

        on_progress("fetching_live", live_updated, total_syms)

        if need_hist_syms:
            uncached_syms = [s for s in need_hist_syms if s not in frames or len(frames[s]) < 60]
            gap_syms = [s for s in need_hist_syms if s not in set(uncached_syms)]
            jobs: list[tuple[list[str], str]] = []
            for i in range(0, len(uncached_syms), 40):
                jobs.append((uncached_syms[i : i + 40], "2y"))
            for i in range(0, len(gap_syms), 60):
                jobs.append((gap_syms[i : i + 60], "1mo"))

            def _run_us_gap(job: tuple[list[str], str]) -> tuple[list[str], dict[str, pd.DataFrame]]:
                chunk, per = job
                return chunk, fetch_us_live_batch(chunk, period=per)

            with ThreadPoolExecutor(max_workers=min(3, max(1, len(jobs))), thread_name_prefix="us_gap") as pool:
                for fut in as_completed([pool.submit(_run_us_gap, j) for j in jobs]):
                    chunk, inc_map = fut.result()
                    for s in chunk:
                        if s in inc_map and not inc_map[s].empty:
                            merged = _merge_incremental(frames.get(s, pd.DataFrame()), inc_map[s], market="US")
                            sp = spot_map.get(s)
                            if sp:
                                merged = _overlay_us_spot_bar(merged, sp, s, now_et=now_et)
                            frames[s] = merged
                            disk_updates.append((s, merged))
                            live_updated += 1
                        else:
                            live_failed += 1
                    on_progress("fetching_live", min(live_updated + live_failed, total_syms), total_syms)
    else:
        spot_map = fetch_cn_spot_batch(syms, chunk_size=100, max_workers=6)
        if len(spot_map) < max(30, int(total_syms * 0.50)):
            return None
        with cache._lock:
            cache.last_spot_map = dict(spot_map)
            cache.last_spot_ts = time.monotonic()

        need_hist_syms = []
        for s in syms:
            sp = spot_map.get(s)
            if sp:
                if meta_map[s].get("name") == s and sp.get("name"):
                    meta_map[s]["name"] = sp["name"]
                meta_map[s]["cn_spot_valuation"] = {
                    "pe_ttm": sp.get("pe_ttm"),
                    "pe_dyn": sp.get("pe_dyn"),
                    "pb": sp.get("pb"),
                    "total_cap_yi": sp.get("total_cap_yi"),
                    "float_cap_yi": sp.get("float_cap_yi"),
                    "turnover_pct": sp.get("turnover_pct"),
                    "week52_high": sp.get("week52_high"),
                    "week52_low": sp.get("week52_low"),
                }
            df_s = frames.get(s)
            if df_s is not None and len(df_s) >= 60 and sp and sp.get("date_str"):
                last_d = str(df_s["date_str"].iloc[-1])[:10]
                last_rc = float(df_s["raw_close"].iloc[-1])
                prev_c = float(sp.get("prev_close") or 0.0)
                can_skip_hist = False
                if last_d == sp["date_str"] and len(df_s) >= 2:
                    prev_d = str(df_s["date_str"].iloc[-2])[:10]
                    prev_rc = float(df_s["raw_close"].iloc[-2])
                    if (
                        not _has_missing_weekdays(prev_d, last_d)
                        and prev_c > 0
                        and abs(prev_rc - prev_c) / prev_c < 1.5e-3
                    ):
                        can_skip_hist = True
                elif (
                    last_d < sp["date_str"]
                    and not _has_missing_weekdays(last_d, sp["date_str"])
                    and prev_c > 0
                    and abs(last_rc - prev_c) / prev_c < 1.5e-3
                ):
                    can_skip_hist = True
                if can_skip_hist:
                    old_px = float(df_s["close"].iloc[-1])
                    merged = _overlay_cn_spot_bar(df_s, sp, s)
                    frames[s] = merged
                    new_px = float(merged["close"].iloc[-1])
                    if last_d != sp["date_str"] or abs(new_px - old_px) > 1e-6:
                        disk_updates.append((s, merged))
                    live_updated += 1
                    continue
            need_hist_syms.append(s)

        on_progress("fetching_live", live_updated, total_syms)

        if need_hist_syms:
            def _fetch_cn_gap(s: str) -> tuple[str, pd.DataFrame]:
                days = 35 if (s in frames and len(frames[s]) >= 60) else 540
                return s, fetch_cn_live_one(s, days=days)

            with ThreadPoolExecutor(max_workers=16, thread_name_prefix="cn_gap") as pool:
                futs = [pool.submit(_fetch_cn_gap, s) for s in need_hist_syms]
                for idx_h, fut in enumerate(as_completed(futs), 1):
                    s, inc = fut.result()
                    sp = spot_map.get(s)
                    if not inc.empty:
                        merged = _merge_incremental(frames.get(s, pd.DataFrame()), inc, market="CN")
                        if sp:
                            merged = _overlay_cn_spot_bar(merged, sp, s)
                        frames[s] = merged
                        disk_updates.append((s, merged))
                        live_updated += 1
                    elif sp and s in frames and not frames[s].empty:
                        last_d = str(frames[s]["date_str"].iloc[-1])[:10]
                        if not _has_missing_weekdays(last_d, sp["date_str"]):
                            merged = _overlay_cn_spot_bar(frames[s], sp, s)
                            frames[s] = merged
                            disk_updates.append((s, merged))
                            live_updated += 1
                        else:
                            live_failed += 1
                    else:
                        live_failed += 1
                    if idx_h % 40 == 0 or idx_h == len(need_hist_syms):
                        on_progress("fetching_live", min(live_updated + live_failed, total_syms), total_syms)

    # Refresh in-memory warm cache with latest frames and flush changed CSVs asynchronously
    _persist_live_cache_async(mkt_u, list(disk_updates))
    disk_updates.clear()
    tail_lim = 265
    with cache._lock:
        for s_k, df_k in list(frames.items()):
            trimmed_df = df_k.tail(tail_lim).reset_index(drop=True) if len(df_k) > tail_lim else df_k
            cache.frames[s_k] = trimmed_df
            frames[s_k] = trimmed_df
        cache.meta_map.update(meta_map)

    latest_dates = [str(df["date_str"].iloc[-1])[:10] for df in frames.values() if not df.empty and "date_str" in df.columns]
    latest_date = max(latest_dates) if latest_dates else "DATA_PENDING"
    coverage = {
        "market": mkt_u,
        "total_universe": len(meta_map),
        "loaded_symbols": len(frames),
        "live_mode": live,
        "live_updated": live_updated,
        "live_failed": live_failed,
        "latest_date": latest_date,
        "fast_ram_loader": True,
        "dynamic_universe_expanded": True,
        "gap_refetched": len(need_hist_syms),
    }
    return frames, meta_map, coverage


def _run_daily_picks_locked(
    *,
    mkt: str,
    cfg: dict[str, Any],
    n: int,
    prev_snapshot: dict[str, Any] | None,
    prev_day_snapshot: dict[str, Any] | None = None,
    live: bool,
    trigger: str,
    apply_hysteresis: bool,
    on_progress: Any,
) -> dict[str, Any]:
    _on_progress = on_progress
    t_rebal_start = time.monotonic()
    preloaded_univ: tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]] | None = None
    frames: dict[str, pd.DataFrame] = {}
    all_evaluated: list[dict[str, Any]] = []
    meta_map: dict[str, dict[str, Any]] = {}
    shortlist_map: dict[str, dict[str, Any]] = {}
    enriched_map: dict[str, dict[str, Any]] = {}

    try:
        cn_weather: dict[str, Any] = {}
        cn_l0_thermometer: dict[str, Any] = {}
        extra_macro: dict[str, Any] | None = None
        prefetched_rot: dict[str, Any] | None = None

        # Stage 1: Parallelize warm-RAM universe spot load + market weather + L0 full-market thermometer + session rotation
        if live:
            stage1_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"rebal_s1_{mkt.lower()}")
            try:
                f_univ = stage1_pool.submit(_load_universe_fast_for_rebalance, mkt, live=live, on_progress=_on_progress)
                f_weather = stage1_pool.submit(fetch_cn_market_weather, force=True) if mkt == "CN" else None
                f_l0 = (
                    stage1_pool.submit(
                        fetch_cn_l0_snapshot_and_thermometer,
                        force=False,
                        allow_network=True,
                        timeout_sec=8.0,
                    )
                    if mkt == "CN"
                    else None
                )
                f_rot = (
                    stage1_pool.submit(fetch_us_session_rotation, force=True)
                    if mkt == "US"
                    else stage1_pool.submit(fetch_cn_session_rotation, force=True)
                )
                try:
                    preloaded_univ = f_univ.result()
                except Exception:
                    preloaded_univ = None
                if f_weather is not None:
                    try:
                        cn_weather = f_weather.result(timeout=8.0) or {}
                    except Exception:
                        cn_weather = {}
                if f_l0 is not None:
                    try:
                        l0_res = f_l0.result(timeout=8.2)
                        cn_l0_thermometer = dict(l0_res[0]) if isinstance(l0_res, tuple) and isinstance(l0_res[0], dict) else {}
                    except Exception:
                        cn_l0_thermometer = get_cached_cn_l0_thermometer() or {}
                try:
                    prefetched_rot = f_rot.result(timeout=8.0)
                except Exception:
                    prefetched_rot = None
            finally:
                stage1_pool.shutdown(wait=False, cancel_futures=False)

            if mkt == "CN" and cn_l0_thermometer.get("available"):
                base_w_sent = dict(cn_weather.get("cn_sentiment") or {}) if isinstance(cn_weather.get("cn_sentiment"), dict) else {}
                merged_w_sent = {
                    **base_w_sent,
                    **{k: v for k, v in cn_l0_thermometer.items() if k != "sector_crowding_map" and v is not None},
                }
                for _pk in ("prev_zt_avg_chg_pct", "prev_zt_count", "max_board_height"):
                    if base_w_sent.get(_pk) is not None:
                        merged_w_sent[_pk] = base_w_sent[_pk]
                cn_weather = dict(cn_weather)
                cn_weather["available"] = True
                cn_weather["cn_sentiment"] = merged_w_sent
                if cn_weather.get("cn_total_turnover_yi") is None and cn_l0_thermometer.get("total_turnover_yi"):
                    cn_weather["cn_total_turnover_yi"] = cn_l0_thermometer["total_turnover_yi"]

            if mkt == "CN" and cn_weather.get("available"):
                sent_em = cn_weather.get("cn_sentiment") if isinstance(cn_weather.get("cn_sentiment"), dict) else {}
                extra_macro = {
                    "cn_total_turnover_yi": cn_weather.get("cn_total_turnover_yi"),
                    "cn_prev_trade_date": cn_weather.get("cn_prev_trade_date"),
                    "cn_prev_turnover_yi": cn_weather.get("cn_prev_turnover_yi"),
                    "cn_turnover_delta_yi": cn_weather.get("cn_turnover_delta_yi"),
                    "cn_turnover_delta_pct": cn_weather.get("cn_turnover_delta_pct"),
                    "cn_turnover_is_intraday": cn_weather.get("cn_turnover_is_intraday"),
                    "cn_sentiment": cn_weather.get("cn_sentiment"),
                    "cn_sentiment_crowded": bool(sent_em.get("sentiment_crowded")),
                    "cn_margin": cn_weather.get("cn_margin"),
                }

        fund_store_shared, cal_shared = _get_live_fund_and_cal()
        scan_kwargs: dict[str, Any] = {
            "top_n": n,
            "live": live,
            "fund_store": fund_store_shared,
            "calibration": cal_shared,
            "progress_cb": _on_progress,
            "return_context": True,
        }
        if extra_macro:
            scan_kwargs["extra_macro_info"] = extra_macro
        if preloaded_univ is not None:
            scan_kwargs["preloaded_universe"] = preloaded_univ
        raw = scan_single_market(mkt, **scan_kwargs)
        ctx = raw.pop("_context", {})
        all_evaluated: list[dict[str, Any]] = ctx.get("evaluated") or []
        frames = ctx.get("frames") or {}
        meta_map = ctx.get("meta_map") or {}
        rrg_by_etf = ctx.get("rrg_by_etf") or {}
        cn_crowding_map: dict[str, dict[str, float]] = dict(ctx.get("cn_crowding_map") or {})
        if mkt == "CN":
            if cn_l0_thermometer.get("available"):
                l0_cm_raw = cn_l0_thermometer.get("sector_crowding_map")
                if isinstance(l0_cm_raw, dict):
                    for cl_k, cl_v in l0_cm_raw.items():
                        if not isinstance(cl_v, dict):
                            continue
                        prev_cv = cn_crowding_map.get(cl_k)
                        if isinstance(prev_cv, dict) and prev_cv.get("crowding_pct") is not None:
                            cn_crowding_map[cl_k] = {
                                "crowding_pct": round(max(float(prev_cv["crowding_pct"]), float(cl_v.get("crowding_pct") or 0.0)), 1),
                                "turnover_share_pct": float(cl_v.get("turnover_share_pct") or prev_cv.get("turnover_share_pct") or 0.0),
                            }
                        else:
                            cn_crowding_map[cl_k] = dict(cl_v)
                raw["_l0_sector_crowding_map"] = cn_crowding_map
            if isinstance(raw.get("regime"), dict):
                r_det_init = raw["regime"].setdefault("details", {})
                if cn_weather.get("cn_sentiment") and not r_det_init.get("cn_sentiment"):
                    r_det_init["cn_sentiment"] = cn_weather["cn_sentiment"]
                s_init = r_det_init.get("cn_sentiment")
                if isinstance(s_init, dict) and s_init.get("sentiment_crowded"):
                    r_det_init["cn_sentiment_crowded"] = True
        for _ev in all_evaluated:
            _ev["cluster"] = normalize_symbol_cluster(
                mkt,
                str(_ev.get("symbol") or ""),
                str(_ev.get("cluster") or ""),
                name=str(_ev.get("name") or ""),
            )
        for _sym_k, _m_info in meta_map.items():
            if isinstance(_m_info, dict):
                _m_info["cluster"] = normalize_symbol_cluster(
                    mkt,
                    str(_sym_k),
                    str(_m_info.get("cluster") or ""),
                    name=str(_m_info.get("name") or ""),
                )

        # First-class Pre-Shortlist Stage: MarketRegimeDetector -> Liquidity/Visibility -> Full-Universe RS -> Dual-Track -> Rank Score
        try:
            _apply_pre_shortlist_regime_and_dual_track(mkt, raw, all_evaluated, frames)
        except Exception:
            pass

        session_rotation: dict[str, Any] | None = None
        rotation_breakouts: list[dict[str, Any]] = []
        if mkt == "US":
            if live:
                session_rotation = prefetched_rot if prefetched_rot is not None else fetch_us_session_rotation(force=True)
                rotation_breakouts = _inject_us_rotation_breakouts(
                    all_evaluated, frames, rrg_by_etf, raw["regime"], session_rotation
                )
        else:
            if live:
                em_rot = prefetched_rot if prefetched_rot is not None else fetch_cn_session_rotation(force=True)
                if em_rot and em_rot.get("active"):
                    session_rotation = em_rot
                    rotation_breakouts = _inject_cn_rotation_breakouts(
                        all_evaluated, frames, rrg_by_etf, raw["regime"], session_rotation, cn_crowding_map=cn_crowding_map
                    )
            if not session_rotation or not session_rotation.get("active"):
                cn_bench = frames.get("510300.SH")
                cn_ret_1d: float | None = None
                cn_bench_px: float | None = None
                cn_bench_date: str | None = None
                if cn_bench is not None and len(cn_bench) >= 2:
                    c1 = float(cn_bench["close"].iloc[-1])
                    c0 = float(cn_bench["close"].iloc[-2])
                    if "date_str" in cn_bench.columns:
                        cn_bench_date = str(cn_bench["date_str"].iloc[-1])[:10]
                    if c0 > 0:
                        cn_ret_1d = round((c1 / c0 - 1.0) * 100.0, 2)
                        cn_bench_px = c1
                session_rotation = compute_cn_theme_rotation(
                    all_evaluated,
                    cn_ret_1d,
                    bench_price=cn_bench_px,
                    bench_trade_date=cn_bench_date,
                )

        mainlines = compute_market_mainlines(mkt, all_evaluated, rrg_by_etf, session_rotation=session_rotation)
        macro_budget_pct, default_port_pct, macro_budget_label = compute_macro_risk_budget(raw["regime"])
        cn_cluster_pe = compute_cn_cluster_median_pe(meta_map) if mkt == "CN" else {}
        if cn_cluster_pe:
            save_cn_cluster_pe_cache(cn_cluster_pe)

        # Guarantee top 3 non-vetoed leaders from each of the top 5 highest-scoring Mainlines enter shortlist
        top5_ml_ids = [m["id"] for m in sorted(mainlines.values(), key=lambda x: x["score"], reverse=True)[:5]]
        mainline_leaders: list[dict[str, Any]] = []
        for ml_id in top5_ml_ids:
            ml_pool = [
                x for x in all_evaluated
                if x.get("asset_class") == "equity"
                and not x.get("leveraged", False)
                and not (x.get("veto") or {}).get("ice_veto")
                and not (x.get("veto") or {}).get("blacklist_veto")
                and not (x.get("veto") or {}).get("supply_fade_warn")
                and resolve_symbol_mainline(
                    mkt, x["symbol"], x.get("cluster", ""), name=str(x.get("name") or "")
                )[0] == ml_id
            ]
            ml_pool.sort(key=lambda x: (x.get("rank_score", 0), x.get("fusion_score", 0)), reverse=True)
            mainline_leaders.extend(ml_pool[:3])

        # Discover high-quality valuation/pullback ("dip") & high-visibility risk-veto contrast candidates across the full universe
        dip_candidates = [
            x for x in all_evaluated
            if x.get("asset_class") == "equity"
            and not x.get("leveraged", False)
            and not (x.get("veto") or {}).get("ice_veto")
            and not (x.get("veto") or {}).get("blacklist_veto")
            and not (x.get("veto") or {}).get("supply_fade_warn")
            and (x.get("fundamentals") or {}).get("grade") in {"A", "B"}
            and abs(float((x.get("indicators") or {}).get("dist_high252_pct") or 0.0)) >= 14.0
            and (x.get("stage") or {}).get("code") != "STAGE_4_DOWNTREND"
        ]
        dip_candidates.sort(key=lambda x: (x.get("rank_score", 0), x.get("fusion_score", 0)), reverse=True)

        avoid_candidates = [
            x for x in all_evaluated
            if x.get("asset_class") == "equity"
            and not x.get("leveraged", False)
            and (
                (x.get("veto") or {}).get("ice_veto")
                or x.get("action") == "AVOID_EXIT"
            )
        ]
        avoid_candidates.sort(
            key=lambda x: (x.get("is_watchlist", False), abs(float((x.get("indicators") or {}).get("ret_5d_pct") or 0.0))),
            reverse=True,
        )

        # Build deduplicated shortlist for live valuation, extended quotes & headline enrichment
        # Always include prior official benchmark incumbents so hysteresis evaluation is 100% lossless!
        eval_by_sym_all = {str(x.get("symbol") or "").upper(): x for x in all_evaluated}
        prev_inc_syms_seen: set[str] = set()
        prev_incumbent_raw: list[dict[str, Any]] = []
        for snap_src in (prev_snapshot, prev_day_snapshot):
            for p in ((snap_src or {}).get("top_picks") or []):
                if not isinstance(p, dict):
                    continue
                psym = str(p.get("symbol") or "").upper()
                if psym and psym not in prev_inc_syms_seen and psym in eval_by_sym_all:
                    prev_inc_syms_seen.add(psym)
                    prev_incumbent_raw.append(eval_by_sym_all[psym])
        pod_eq_shortlist = [
            x for x in all_evaluated
            if isinstance(x.get("strategy_pod"), dict)
            and not x.get("is_etf", False)
            and x.get("asset_class") != "etf"
            and not x.get("leveraged", False)
            and not (x.get("veto") or {}).get("blacklist_veto")
        ]
        cur_reg_short = str(
            (raw.get("regime") or {}).get("regime_state")
            or (((raw.get("regime") or {}).get("regime_router") or {}).get("regime_state"))
            or (
                "RISK_ON"
                if str((raw.get("regime") or {}).get("regime") or "").upper() == "RISK_ON"
                else ("RISK_OFF" if str((raw.get("regime") or {}).get("regime") or "").upper() == "DEFENSIVE" else "NEUTRAL")
            )
        ).upper()
        pod_eq_shortlist.sort(
            key=lambda x: (
                float(x.get("osr") or 0.0) < 0.60,
                bool(set((x.get("strategy_pod") or {}).get("pod_ids") or []) & {"US_CONNORS_MR", "US_PEAD_AVWAP"})
                if (mkt == "US" and cur_reg_short in {"NEUTRAL", "RISK_OFF"})
                else (
                    bool(set((x.get("strategy_pod") or {}).get("pod_ids") or []) & {"CN_FREEZE_SURVIVOR", "CN_LEADER_FIRST_YIN"})
                    if (mkt == "CN" and cur_reg_short in {"NEUTRAL", "RISK_OFF"})
                    else False
                ),
                float(x.get("rank_score") or 0.0),
            ),
            reverse=True,
        )
        pod_etf_shortlist = [
            x for x in all_evaluated
            if isinstance(x.get("strategy_pod"), dict)
            and (x.get("is_etf", False) or x.get("asset_class") == "etf")
            and not x.get("leveraged", False)
        ]
        pod_etf_shortlist.sort(key=lambda x: float(x.get("rank_score") or 0.0), reverse=True)
        shortlist_map = {}
        for bucket in (
            prev_incumbent_raw,
            pod_eq_shortlist[:16],
            pod_etf_shortlist[:6],
            rotation_breakouts,
            mainline_leaders,
            raw.get("top_picks", []),
            dip_candidates[:12],
            raw.get("tech_top_picks", []),
            raw.get("etf_top_picks", []),
            raw.get("defensive_picks", []),
            raw.get("bottom_ignition_picks", []),
            raw.get("watchlist_snapshot", []),
            avoid_candidates[:4],
            raw.get("pullback_watch", []),
            raw.get("tech_pullback_watch", []),
            raw.get("etf_pullback_watch", []),
        ):
            for it in bucket:
                shortlist_map.setdefault(it["symbol"], it)

        shortlist_items = list(shortlist_map.values())
        latest_mkt_date = str((raw.get("coverage") or {}).get("latest_date") or "")[:10]
        # CN Live Freshness Guard: re-fetch & re-evaluate any stale shortlisted CN candidates so a 3-day-old bar
        # (from a transient batch fetch failure) can NEVER leak into live top_picks!
        if mkt == "CN" and live and latest_mkt_date and len(latest_mkt_date) == 10:
            stale_cands = [
                it for it in shortlist_items
                if str(it.get("as_of_date") or "")[:10] < latest_mkt_date
            ][:16]
            if stale_cands:
                from advisor.data_loader import resolve_cn_style_benchmark

                f_store_fresh, cal_fresh = _get_live_fund_and_cal()
                bench_fb = frames.get("510300.SH")

                def _refresh_stale_cn(old_it: dict[str, Any]) -> tuple[str, Any, dict[str, Any]] | None:
                    s = str(old_it.get("symbol") or "").upper()
                    try:
                        _, norm_s, df_1d, _, meta_f = fetch_single_stock_live(s)
                        if df_1d is None or len(df_1d) < 60:
                            return None
                        df_e = df_1d.tail(420).reset_index(drop=True) if len(df_1d) > 420 else df_1d
                        cl_f = str(old_it.get("cluster") or meta_f.get("cluster") or "CN_OTHER")
                        sb_s = resolve_cn_style_benchmark(norm_s, cl_f) if old_it.get("asset_class") == "equity" else "510300.SH"
                        b_df = frames.get(sb_s) if (sb_s in frames and len(frames[sb_s]) >= 60) else bench_fb
                        b_eval = b_df.tail(460).reset_index(drop=True) if (b_df is not None and len(b_df) > 460) else b_df
                        as_of_f = str(df_e["date_str"].iloc[-1])[:10] if "date_str" in df_e.columns else None
                        fund_f = f_store_fresh.get_snapshot("CN", norm_s, as_of_date=as_of_f)
                        re_eval = evaluate_stock_fusion(
                            market="CN",
                            symbol=norm_s,
                            name=old_it.get("name") or meta_f.get("name") or norm_s,
                            asset_class=old_it.get("asset_class", "equity"),
                            cluster=cl_f,
                            df_1d=df_e,
                            bench_df=b_eval,
                            rrg=old_it.get("rrg") or {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"},
                            fund=fund_f,
                            regime_info=raw["regime"],
                            df_1h=None,
                            calibration=cal_fresh,
                            leveraged=bool(old_it.get("leveraged", False)),
                        )
                        re_eval["is_watchlist"] = bool(old_it.get("is_watchlist", False))
                        if meta_f.get("cn_spot_valuation") or old_it.get("cn_spot_valuation"):
                            re_eval["cn_spot_valuation"] = meta_f.get("cn_spot_valuation") or old_it.get("cn_spot_valuation")
                        re_eval["style_benchmark"] = sb_s
                        if old_it.get("sector_crowding_pct") is not None:
                            re_eval["sector_crowding_pct"] = old_it["sector_crowding_pct"]
                            re_eval["sector_turnover_share_pct"] = old_it.get("sector_turnover_share_pct")
                        for _vk in (
                            "visibility",
                            "visibility_tier",
                            "visibility_boost",
                            "liquidity_pct_rank",
                            "track_a_liquidity_ok",
                            "avg_amount_20d_yi",
                            "rs_pct_rank",
                            "full_universe_rs_pct_rank",
                        ):
                            if old_it.get(_vk) is not None:
                                re_eval[_vk] = old_it[_vk]
                        reg_st_r = str((raw.get("regime") or {}).get("regime_state") or "NEUTRAL").upper()
                        stale_reg_det = (raw.get("regime") or {}).get("details") or {}
                        stale_sent_d = stale_reg_det.get("cn_sentiment") if isinstance(stale_reg_det.get("cn_sentiment"), dict) else {}
                        stale_crowded = bool(stale_reg_det.get("cn_sentiment_crowded"))
                        stale_freeze = bool(stale_reg_det.get("cn_sentiment_freeze"))
                        stale_sent_lvl = str(stale_sent_d.get("sentiment_level") or ("FREEZE" if stale_freeze else "NEUTRAL")).upper()
                        pod_re = evaluate_and_attach_pod_contract(
                            re_eval,
                            df_e,
                            market="CN",
                            sentiment_crowded=stale_crowded,
                            benchmark_df=b_eval,
                            regime_state=reg_st_r,
                            sentiment_level=stale_sent_lvl,
                            sentiment_freeze=stale_freeze,
                        )
                        if pod_re is not None:
                            if any(pid in {"CN_FREEZE_SURVIVOR", "US_CONNORS_MR"} for pid in pod_re.pod_ids):
                                re_eval["freeze_survivor_active"] = True
                            reconcile_pod_exit_with_trade_plan(re_eval, "CN")
                        dt_re = evaluate_dual_track_profile(
                            re_eval,
                            market="CN",
                            regime_state=reg_st_r,  # type: ignore[arg-type]
                            rs_pct_rank=re_eval.get("full_universe_rs_pct_rank") or re_eval.get("rs_pct_rank"),
                            pool_size=len(all_evaluated),
                        )
                        re_eval["dual_track"] = dt_re
                        re_eval["signal_track"] = dt_re["assigned_track"]
                        re_eval["signal_track_label"] = dt_re["assigned_track_label"]
                        re_eval["rank_score"] = compute_pick_rank_score(re_eval)
                        if pod_re is not None:
                            re_eval["rank_score"] = round(min(99.5, float(re_eval["rank_score"]) + (5.5 if len(pod_re.pod_ids) > 1 else 3.5)), 2)
                        return norm_s, df_1d, re_eval
                    except Exception:
                        return None

                with ThreadPoolExecutor(max_workers=min(4, len(stale_cands)), thread_name_prefix="cn_fresh") as pool:
                    for fut in as_completed([pool.submit(_refresh_stale_cn, it) for it in stale_cands]):
                        try:
                            got = fut.result(timeout=12.0)
                            if got is not None:
                                s_k, df_k, res_k = got
                                frames[s_k] = df_k
                                shortlist_map[s_k] = res_k
                        except Exception:
                            pass
                shortlist_items = list(shortlist_map.values())

        _set_progress(mkt, "valuing_and_news", 0, len(shortlist_items), running=True, mode="rebalance")

        us_sess = classify_us_session() if mkt == "US" else None
        ext_map: dict[str, dict[str, Any]] = {}
        us_val_map: dict[str, dict[str, Any]] = {}
        us_earnings_map: dict[str, dict[str, Any]] = {}
        cn_flow_map: dict[str, dict[str, Any]] = {}
        cn_event_map: dict[str, dict[str, Any]] = {}
        cn_report_map: dict[str, str] = {}
        cn_nt_overview: dict[str, Any] = {}
        cn_nt_summary: dict[str, Any] | None = None

        # Pre-build CN National Team context so overview fetch runs in parallel with Pass-1 flow/event fetches
        nt_mkt_ctx: dict[str, Any] | None = None
        if mkt == "CN":
            reg_d = raw["regime"].get("details") or {}
            sent_d = (cn_weather.get("cn_sentiment") if isinstance(cn_weather, dict) else None) or reg_d.get("cn_sentiment") or {}
            nt_mkt_ctx = {
                "regime": raw["regime"].get("regime"),
                "regime_short_cn": REGIME_SHORT_CN.get(raw["regime"].get("regime"), raw["regime"].get("regime")),
                "regime_score": raw["regime"].get("score"),
                "breadth_above_bbi_pct": reg_d.get("breadth_above_bbi_pct"),
                "breadth_above_ma50_pct": reg_d.get("breadth_above_ma50_pct"),
                "turnover_yi": cn_weather.get("cn_total_turnover_yi") or reg_d.get("cn_total_turnover_yi"),
                "amt_ratio": reg_d.get("cn_amt_ratio"),
                "track_mode": reg_d.get("cn_track_mode"),
                "sentiment_level": sent_d.get("sentiment_level") if isinstance(sent_d, dict) else None,
                "sentiment_label_cn": sent_d.get("sentiment_label_cn") if isinstance(sent_d, dict) else None,
                "zt_count": sent_d.get("zt_count") if isinstance(sent_d, dict) else None,
                "dt_count": sent_d.get("dt_count") if isinstance(sent_d, dict) else None,
                "zb_rate_pct": sent_d.get("zb_rate_pct") if isinstance(sent_d, dict) else None,
                "prev_zt_avg_chg_pct": sent_d.get("prev_zt_avg_chg_pct") if isinstance(sent_d, dict) else None,
            }

        if mkt == "US" and live:
            surfaced_syms = list(shortlist_map.keys())
            eq_val_syms = [
                it["symbol"] for it in shortlist_items
                if it.get("asset_class") == "equity"
            ][:52]
            s2_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="us_rebal_s2")
            try:
                f_ext = (
                    s2_pool.submit(fetch_us_extended_quotes_batch, surfaced_syms, force=True, allow_fallback=True)
                    if surfaced_syms
                    else None
                )
                f_val = (
                    s2_pool.submit(fetch_us_valuations_batch, eq_val_syms, max_workers=10, batch_timeout=12.0)
                    if eq_val_syms
                    else None
                )
                f_earn = (
                    s2_pool.submit(fetch_us_earnings_window_map, eq_val_syms, allow_network=True)
                    if eq_val_syms
                    else None
                )
                if f_ext is not None:
                    try:
                        ext_map = f_ext.result(timeout=10.0) or {}
                    except Exception:
                        ext_map = {}
                if f_val is not None:
                    try:
                        us_val_map = f_val.result(timeout=14.0) or {}
                    except Exception:
                        us_val_map = {}
                if f_earn is not None:
                    try:
                        us_earnings_map = f_earn.result(timeout=8.0) or {}
                    except Exception:
                        us_earnings_map = {}
                if eq_val_syms and us_val_map:
                    us_earnings_map = {
                        **fetch_us_earnings_window_map(eq_val_syms, allow_network=False, us_val_map=us_val_map),
                        **us_earnings_map,
                    }
            finally:
                s2_pool.shutdown(wait=False, cancel_futures=False)
        elif mkt == "US":
            eq_val_syms_off = [it["symbol"] for it in shortlist_items if it.get("asset_class") == "equity"][:52]
            us_earnings_map = fetch_us_earnings_window_map(eq_val_syms_off, allow_network=False, us_val_map=us_val_map)
        elif mkt == "CN" and live:
            # Filter equities FIRST (so ETFs don't consume quota); parallelize capital flow + bulk event risk + periodic schedule + NT overview
            cn_eq_syms = [
                it["symbol"] for it in shortlist_items
                if it.get("asset_class") == "equity"
            ][:60]
            s2_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cn_rebal_s2")
            try:
                f_flow = s2_pool.submit(fetch_cn_em_capital_flow, cn_eq_syms[:50], force=False) if cn_eq_syms else None
                f_ev = (
                    s2_pool.submit(fetch_cn_event_risk_batch, cn_eq_syms, include_notices_and_vwap=False)
                    if cn_eq_syms
                    else None
                )
                f_rep = s2_pool.submit(fetch_cn_periodic_report_schedule_map, allow_network=True)
                f_nt = s2_pool.submit(fetch_cn_national_team_overview, force=False, market_context=nt_mkt_ctx)
                if f_flow is not None:
                    try:
                        cn_flow_map = f_flow.result(timeout=8.0) or {}
                    except Exception:
                        cn_flow_map = {}
                if f_ev is not None:
                    try:
                        cn_event_map = f_ev.result(timeout=8.0) or {}
                    except Exception:
                        cn_event_map = {}
                try:
                    cn_report_map = f_rep.result(timeout=6.0) or {}
                except Exception:
                    cn_report_map = {}
                try:
                    cn_nt_overview = f_nt.result(timeout=8.0) or {}
                    cn_nt_summary = build_compact_national_team_summary(cn_nt_overview)
                except Exception:
                    cn_nt_overview = {}
                    cn_nt_summary = None
            finally:
                s2_pool.shutdown(wait=False, cancel_futures=False)
        elif mkt == "CN":
            cn_report_map = fetch_cn_periodic_report_schedule_map(allow_network=False)
            try:
                cn_nt_overview = load_cached_national_team_overview(market_context=nt_mkt_ctx)
                cn_nt_summary = build_compact_national_team_summary(cn_nt_overview)
            except Exception:
                cn_nt_overview = {}
                cn_nt_summary = None

        # Pass 1 deterministic 5-pillar conviction evaluation on shortlist
        prelim_map: dict[str, dict[str, Any]] = {}
        for it in shortlist_items:
            prelim_map[it["symbol"]] = _enrich_pick_item(
                it,
                mkt,
                raw["regime"],
                cfg,
                macro_budget_pct=macro_budget_pct,
                mainlines=mainlines,
                us_val_map=us_val_map,
                cn_cluster_pe=cn_cluster_pe,
                ext_map=ext_map,
                us_session=us_sess,
                session_rotation=session_rotation,
                cn_flow_map=cn_flow_map,
                cn_event_map=cn_event_map,
                us_earnings_map=us_earnings_map,
                cn_report_map=cn_report_map,
                ohlcv_df=frames.get(it["symbol"]),
            )

        cn_dual_meta: dict[str, Any] = {}
        if mkt == "CN":
            prelim_picks, prelim_avoids, cn_dual_meta = _route_production_dual_track_portfolio(
                list(prelim_map.values()),
                market="CN",
                regime_info=raw["regime"],
                max_picks=n,
                macro_budget_pct=macro_budget_pct,
                latest_market_date=latest_mkt_date if live else None,
            )
        else:
            prelim_picks, prelim_avoids, prelim_us_meta = _route_production_dual_track_portfolio(
                list(prelim_map.values()),
                market="US",
                regime_info=raw["regime"],
                max_picks=n,
                macro_budget_pct=macro_budget_pct,
                latest_market_date=None,
            )
            if apply_hysteresis and prev_snapshot is not None:
                prelim_picks, _ = _apply_anchor_hysteresis_lock(
                    prev_snapshot,
                    prelim_map,
                    prelim_picks,
                    market=mkt,
                    max_picks=n,
                    regime_state=str(prelim_us_meta.get("regime_state") or "NEUTRAL"),
                )
        prev_anchor_alerts = _collect_prev_anchor_alerts(prev_snapshot, prelim_map, mkt)

        llm_live_ctx = _build_llm_live_context(mkt, us_sess, session_rotation)
        if mkt == "CN" and cn_weather.get("available"):
            llm_live_ctx["cn_weather"] = {
                "total_turnover_yi": cn_weather.get("cn_total_turnover_yi"),
                "amt_ratio": (raw["regime"].get("details") or {}).get("cn_amt_ratio"),
                "dominant_style": (raw["regime"].get("details") or {}).get("cn_dominant_style"),
                "track_mode": (raw["regime"].get("details") or {}).get("cn_track_mode"),
                "sentiment": cn_weather.get("cn_sentiment"),
            }
        if mkt == "CN" and cn_nt_summary:
            llm_live_ctx["cn_national_team"] = cn_nt_summary

        finalist_syms = [x["symbol"] for x in (prelim_picks + prelim_avoids)]
        news_map: dict[str, str] = {}
        # For CN, run per-stock official notices + 14:30 intraday VWAP tail-spike check in parallel with headlines
        if mkt == "CN" and live:
            cn_deep_syms = list(
                dict.fromkeys(
                    [
                        x["symbol"]
                        for x in (
                            prelim_picks
                            + prelim_avoids
                            + sorted(
                                [v for v in prelim_map.values() if v.get("asset_class") == "equity" and v.get("conviction_tier") in ("A", "B")],
                                key=_setup_sort_key,
                            )[:24]
                        )
                        if x.get("asset_class") == "equity"
                    ]
                )
            )[:40]
            prelim_news_items = [shortlist_map[s] for s in finalist_syms if s in shortlist_map]
            if cn_deep_syms:
                s3_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cn_rebal_s3")
                try:
                    f_deep = s3_pool.submit(
                        fetch_cn_event_risk_batch,
                        cn_deep_syms,
                        include_notices_and_vwap=True,
                        max_workers=10,
                    )
                    f_news = (
                        s3_pool.submit(_fetch_fast_headlines_batch, mkt, prelim_news_items, 8)
                        if prelim_news_items
                        else None
                    )
                    deep_ev = f_deep.result() or {}
                    if f_news is not None:
                        try:
                            news_map = f_news.result(timeout=6.0) or {}
                        except Exception:
                            news_map = {}
                finally:
                    s3_pool.shutdown(wait=False, cancel_futures=False)
                cn_event_map.update(deep_ev)
                # Refresh prelim_picks/avoids with deep event risk before LLM red-team audit
                for d_sym in cn_deep_syms:
                    if d_sym in shortlist_map:
                        prelim_map[d_sym] = _enrich_pick_item(
                            shortlist_map[d_sym],
                            mkt,
                            raw["regime"],
                            cfg,
                            macro_budget_pct=macro_budget_pct,
                            mainlines=mainlines,
                            us_val_map=us_val_map,
                            cn_cluster_pe=cn_cluster_pe,
                            ext_map=ext_map,
                            us_session=us_sess,
                            session_rotation=session_rotation,
                            cn_flow_map=cn_flow_map,
                            cn_event_map=cn_event_map,
                            us_earnings_map=us_earnings_map,
                            cn_report_map=cn_report_map,
                            ohlcv_df=frames.get(d_sym),
                        )
                prelim_picks, prelim_avoids, cn_dual_meta = _route_production_dual_track_portfolio(
                    list(prelim_map.values()),
                    market="CN",
                    regime_info=raw["regime"],
                    max_picks=n,
                    macro_budget_pct=macro_budget_pct,
                    latest_market_date=latest_mkt_date if live else None,
                )
                finalist_syms = [x["symbol"] for x in (prelim_picks + prelim_avoids)]
                missing_news_items = [
                    shortlist_map[s]
                    for s in finalist_syms
                    if s in shortlist_map and s not in news_map
                ]
                if missing_news_items:
                    news_map.update(_fetch_fast_headlines_batch(mkt, missing_news_items, max_workers=6))
            elif prelim_news_items:
                news_map = _fetch_fast_headlines_batch(mkt, prelim_news_items, max_workers=8)
        elif live:
            news_map = _fetch_fast_headlines_batch(mkt, [shortlist_map[s] for s in finalist_syms if s in shortlist_map], max_workers=8)

        # Overlap CN National Team Top-10 shareholder lookup with DeepSeek LLM synthesis (~0s net overhead)
        nt_holders_pool: ThreadPoolExecutor | None = None
        nt_holders_fut: Any = None
        nt_prefetched_syms: list[str] = []
        if mkt == "CN" and live:
            nt_prefetched_syms = list(
                dict.fromkeys(
                    x["symbol"]
                    for x in (
                        prelim_picks
                        + prelim_avoids
                        + sorted(
                            [v for v in prelim_map.values() if v.get("asset_class") == "equity" and v.get("conviction_tier") in ("A", "B")],
                            key=_setup_sort_key,
                        )[:12]
                    )
                    if x.get("asset_class", "equity") == "equity"
                )
            )[:16]
            if nt_prefetched_syms:
                nt_holders_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cn_nt_hold")
                nt_holders_fut = nt_holders_pool.submit(
                    fetch_cn_stock_national_team_holders_batch,
                    nt_prefetched_syms,
                    max_count=16,
                )

        # Optional Pass 2: DeepSeek / Gemini PM-grade Now-First synthesis (deepseek-flash + 3h fingerprint cache)
        llm_res: dict[str, Any] = {}
        if live and prelim_picks:
            _set_progress(mkt, "pm_synthesizing", len(finalist_syms), len(shortlist_items), running=True, mode="rebalance")
            llm_res = synthesize_portfolio_with_llm(
                mkt,
                raw["regime"],
                mainlines,
                prelim_picks + prelim_avoids,
                default_portfolio_pct=default_port_pct,
                news_map=news_map,
                session_rotation=session_rotation,
                live_context=llm_live_ctx,
                prev_anchor_alerts=prev_anchor_alerts,
            )

        llm_hints = llm_res.get("hints") or {}
        llm_meta = dict(llm_res.get("llm_meta") or {})
        if not llm_meta:
            llm_meta = {
                "enhanced": False,
                "provider": "deterministic",
                "model": "",
                "fallback_used": False,
                "fallback_reason": "offline_or_no_prelim_picks" if (not live or not prelim_picks) else "",
                "attempts": [],
                "partial_item_errors": [],
            }
        # Preserve explicit integer 0 from LLM and NEVER exceed non-overridable macro hard ceiling
        raw_llm_port = llm_res.get("portfolio_pct")
        macro_hard_cap_pct = int(default_port_pct) if int(macro_budget_pct) <= 36 else int(macro_budget_pct)
        if raw_llm_port is not None:
            target_port_pct = max(0, min(macro_hard_cap_pct, int(raw_llm_port)))
        else:
            target_port_pct = max(0, min(macro_hard_cap_pct, int(default_port_pct)))
        pm_brief = str(llm_res.get("pm_brief") or "")

        # Re-enrich with headlines + bounded LLM hints (guarded by hard quant vetoes)
        enriched_map: dict[str, dict[str, Any]] = {}
        for sym, raw_it in shortlist_map.items():
            enriched_map[sym] = _enrich_pick_item(
                raw_it,
                mkt,
                raw["regime"],
                cfg,
                macro_budget_pct=macro_budget_pct,
                mainlines=mainlines,
                us_val_map=us_val_map,
                cn_cluster_pe=cn_cluster_pe,
                ext_map=ext_map,
                us_session=us_sess,
                news_map=news_map,
                llm_hints=llm_hints,
                session_rotation=session_rotation,
                cn_flow_map=cn_flow_map,
                cn_event_map=cn_event_map,
                us_earnings_map=us_earnings_map,
                cn_report_map=cn_report_map,
                ohlcv_df=frames.get(sym),
            )

        incumbent_tracking: list[dict[str, Any]] = []
        final_us_meta: dict[str, Any] = {}
        if mkt == "CN":
            selected_picks, risk_warnings, cn_dual_meta = _route_production_dual_track_portfolio(
                list(enriched_map.values()),
                market="CN",
                regime_info=raw["regime"],
                max_picks=n,
                macro_budget_pct=macro_budget_pct,
                latest_market_date=latest_mkt_date if live else None,
            )
            sess_inc_cn = is_market_live_intraday("CN") if live else {"is_intraday": False}
            incumbent_tracking, anchor_stability = _build_cn_incumbent_tracking(
                prev_snapshot if apply_hysteresis else None,
                enriched_map,
                trade_date=(latest_mkt_date or datetime.now(TZ_CN).strftime("%Y-%m-%d")) if live else "",
                now_utc=datetime.now(timezone.utc) if live else None,
                is_intraday_live=bool(live and sess_inc_cn.get("is_intraday")),
            )
            for it in selected_picks:
                it["anchor_retained"] = False
                it["anchor_badge"] = it.get("cn_track_label") or "本批精选"
        else:
            selected_picks_raw, risk_warnings, final_us_meta = _route_production_dual_track_portfolio(
                list(enriched_map.values()),
                market="US",
                regime_info=raw["regime"],
                max_picks=n,
                macro_budget_pct=macro_budget_pct,
                latest_market_date=None,
            )
            selected_picks, anchor_stability = _apply_anchor_hysteresis_lock(
                prev_snapshot if apply_hysteresis else None,
                enriched_map,
                selected_picks_raw,
                market=mkt,
                max_picks=n,
                regime_state=str(final_us_meta.get("regime_state") or "NEUTRAL"),
            )
            us_is_reg_now = bool(live and us_sess and us_sess.get("session") == "REGULAR")
            incumbent_tracking = _build_us_incumbent_tracking(
                prev_day_snapshot if apply_hysteresis else None,
                enriched_map,
                trade_date=(latest_mkt_date or datetime.now(TZ_CN).strftime("%Y-%m-%d")) if live else "",
                now_utc=datetime.now(timezone.utc) if live else None,
                is_intraday_live=us_is_reg_now,
            )
        # Resolve optional dated account drawdown from config (None -> honest DATA_UNAVAILABLE, never fake 0.0)
        acct_dd_raw = cfg.get("account_drawdown_pct")
        if acct_dd_raw is None:
            eq_now = cfg.get("account_equity_current")
            eq_hwm = cfg.get("account_equity_hwm")
            try:
                if eq_now is not None and eq_hwm is not None and float(eq_hwm) > 0:
                    acct_dd_raw = max(0.0, 1.0 - float(eq_now) / float(eq_hwm))
            except (TypeError, ValueError):
                acct_dd_raw = None

        top_picks, portfolio_meta = allocate_portfolio_positions(
            selected_picks,
            market=mkt,
            macro_budget_pct=macro_budget_pct,
            macro_hard_cap_pct=macro_hard_cap_pct,
            target_portfolio_pct=target_port_pct,
            cfg=cfg,
            frames=frames,
            llm_hints=llm_hints,
            max_active_positions=min(10, n),
            account_drawdown_pct=acct_dd_raw,
        )
        portfolio_meta["macro_label"] = macro_budget_label
        portfolio_meta["llm_enhanced"] = bool(llm_meta.get("enhanced"))
        portfolio_meta["llm_provider"] = llm_meta.get("provider") or "deterministic"
        portfolio_meta["llm_model"] = llm_meta.get("model") or ""
        portfolio_meta["llm_fallback_reason"] = llm_meta.get("fallback_reason") or ""
        portfolio_meta["llm_meta"] = llm_meta
        if mkt == "CN" and isinstance(llm_res.get("cn_tape_reasoning"), dict):
            portfolio_meta["llm_tape_reasoning"] = llm_res["cn_tape_reasoning"]

        # Ensure risk_warnings carry explicit 0% terra avoidance tags
        risk_warnings_clean, _ = allocate_portfolio_positions(
            risk_warnings,
            market=mkt,
            macro_budget_pct=macro_budget_pct,
            target_portfolio_pct=0,
            cfg=cfg,
            frames=frames,
            llm_hints=llm_hints,
            max_active_positions=0,
        )

        # Upgrade Dedicated Hard-Tech Board & ETF Board with the exact same 5-Pillar Conviction + Portfolio Allocator
        tech_candidates = [
            enriched_map[it["symbol"]]
            for it in shortlist_items
            if is_pure_hard_tech_equity(mkt, it)
            and it["symbol"] in enriched_map
            and enriched_map[it["symbol"]]["conviction_tier"] != "D"
        ]
        tech_candidates.sort(key=_setup_sort_key)
        tech_top_picks, _ = allocate_portfolio_positions(
            tech_candidates[:n],
            market=mkt,
            macro_budget_pct=macro_budget_pct,
            macro_hard_cap_pct=macro_hard_cap_pct,
            target_portfolio_pct=target_port_pct,
            cfg=cfg,
            frames=frames,
            llm_hints=llm_hints,
            max_active_positions=min(6, n),
            account_drawdown_pct=acct_dd_raw,
        )
        picked_tech_syms = {x["symbol"] for x in tech_top_picks}
        tech_pullback_watch = _normalize_watch_only_items(
            [x for x in tech_candidates if x["symbol"] not in picked_tech_syms][:10],
            mkt,
            cfg,
        )

        etf_candidates = [
            enriched_map[it["symbol"]]
            for it in shortlist_items
            if it.get("asset_class") == "etf"
            and not it.get("leveraged", False)
            and it["symbol"] in enriched_map
            and enriched_map[it["symbol"]]["conviction_tier"] != "D"
        ]
        etf_candidates.sort(key=_setup_sort_key)
        # ETF board MUST obey the same non-overridable macro hard ceiling and preserve explicit 0%
        etf_target_pct = 0 if target_port_pct <= 0 else min(75, macro_hard_cap_pct, max(min(40, macro_hard_cap_pct), target_port_pct))
        etf_top_picks, _ = allocate_portfolio_positions(
            etf_candidates[:n],
            market=mkt,
            macro_budget_pct=macro_budget_pct,
            macro_hard_cap_pct=macro_hard_cap_pct,
            target_portfolio_pct=etf_target_pct,
            cfg=cfg,
            frames=frames,
            max_active_positions=min(6, n),
            account_drawdown_pct=acct_dd_raw,
        )
        picked_etf_syms = {x["symbol"] for x in etf_top_picks}
        etf_pullback_watch = _normalize_watch_only_items(
            [x for x in etf_candidates if x["symbol"] not in picked_etf_syms][:10],
            mkt,
            cfg,
        )

        picked_main_syms = {x["symbol"] for x in top_picks}
        pullback_watch_raw = [
            enriched_map[x["symbol"]]
            for x in raw.get("pullback_watch", [])
            if x["symbol"] in enriched_map and x["symbol"] not in picked_main_syms
        ]
        pullback_watch_raw.sort(key=_setup_sort_key)
        pullback_watch = _normalize_watch_only_items(pullback_watch_raw, mkt, cfg)

        watchlist_snapshot = [enriched_map[x["symbol"]] for x in raw.get("watchlist_snapshot", []) if x["symbol"] in enriched_map]
        watchlist_snapshot.sort(key=_setup_sort_key)

        defensive_picks = [enriched_map[x["symbol"]] for x in raw.get("defensive_picks", []) if x["symbol"] in enriched_map]
        bottom_ignition_picks = [enriched_map[x["symbol"]] for x in raw.get("bottom_ignition_picks", []) if x["symbol"] in enriched_map]
        bottom_ignition_picks.sort(key=_setup_sort_key)

        # Attach official Top-10 floating shareholder National Team badge to CN equity finalists (24h cached, overlapped with LLM)
        if mkt == "CN" and live:
            try:
                nt_holders_map: dict[str, Any] = {}
                if nt_holders_fut is not None:
                    try:
                        nt_holders_map = nt_holders_fut.result(timeout=6.0) or {}
                    except Exception:
                        nt_holders_map = {}
                if nt_holders_pool is not None:
                    nt_holders_pool.shutdown(wait=False, cancel_futures=False)
                nt_holder_syms = list(
                    dict.fromkeys(
                        x["symbol"]
                        for grp in (top_picks, tech_top_picks, pullback_watch[:6], risk_warnings_clean[:4])
                        for x in grp
                        if x.get("asset_class", "equity") == "equity"
                    )
                )
                pref_set = set(nt_prefetched_syms)
                missing_nt = [s for s in nt_holder_syms if s not in pref_set][:8]
                if missing_nt:
                    nt_holders_map.update(fetch_cn_stock_national_team_holders_batch(missing_nt, max_count=8) or {})
                if nt_holders_map:
                    for grp in (top_picks, tech_top_picks, pullback_watch, risk_warnings_clean, bottom_ignition_picks):
                        for x in grp:
                            h_info = nt_holders_map.get(str(x.get("symbol") or "").upper())
                            if h_info:
                                x["national_team_holders"] = h_info
            except Exception:
                pass
        elif nt_holders_pool is not None:
            nt_holders_pool.shutdown(wait=False, cancel_futures=False)

        _set_progress(mkt, "saving", raw["coverage"]["loaded_symbols"], raw["coverage"]["total_universe"], running=True, mode="rebalance")
        now = datetime.now(TZ_CN)
        date_str = _resolve_market_trade_date(mkt, now.astimezone(timezone.utc))
        time_str = now.strftime("%H:%M")
        artifact_file = f"{mkt}_{date_str}_{time_str.replace(':', '')}.json"

        # Classify official session phase for both CN (10:15/14:45) and US (22:00/23:15) so final sessions enjoy hysteresis protection & clear badge
        official_phase = "INTRADAY_MANUAL"
        t_low = str(trigger or "").lower()
        now_hm = now.hour * 100 + now.minute
        if mkt == "CN":
            if "14:45" in t_low or "14:50" in t_low or "1445" in t_low or "1450" in t_low or (1435 <= now_hm <= 1515):
                official_phase = "TAIL_FINAL"
            elif "10:15" in t_low or "1015" in t_low or (955 <= now_hm <= 1135):
                official_phase = "MORNING_PREVIEW"
            elif now_hm > 1515:
                official_phase = "POST_CLOSE"
        else:
            now_et_dt = now.astimezone(TZ_ET)
            et_hm = now_et_dt.hour * 100 + now_et_dt.minute
            if "23:15" in t_low or "2315" in t_low or (1000 <= et_hm <= 1605 and is_us_trading_day(now_et_dt.date())):
                official_phase = "REGULAR_FINAL"
            elif "22:00" in t_low or "2200" in t_low or (400 <= et_hm < 1000 and is_us_trading_day(now_et_dt.date())):
                official_phase = "PREMARKET_PREVIEW"
            elif (et_hm > 1605 or not is_us_trading_day(now_et_dt.date())):
                official_phase = "POST_CLOSE"

        rrg_compact = [
            {**r, "short_name": ETF_SHORT_CN.get(r["etf"], r["etf"])}
            for r in raw.get("rrg_top", [])
        ]
        ranked_mainlines = sorted(mainlines.values(), key=lambda x: x["score"], reverse=True)
        ab_count = sum(1 for x in enriched_map.values() if x.get("conviction_tier") in ("A", "B") and x.get("category") != "avoid")
        surfaced_for_telemetry = top_picks + tech_top_picks + etf_top_picks + pullback_watch
        pod_hit_counts = _build_pod_hit_counts(
            mkt,
            orthogonal_pod_routing=raw.get("orthogonal_pod_routing"),
            top_picks=top_picks,
            etf_top_picks=etf_top_picks,
            surfaced_items=surfaced_for_telemetry,
        )
        active_dual_meta = cn_dual_meta if mkt == "CN" else final_us_meta
        if isinstance(active_dual_meta, dict) and active_dual_meta.get("pod_quota_routing"):
            pod_hit_counts["pod_quota_routing"] = active_dual_meta["pod_quota_routing"]
        quant_strategy_summary = _build_quant_strategy_summary(
            mkt,
            raw["regime"],
            portfolio_meta,
            surfaced_for_telemetry,
            orthogonal_pod_routing=raw.get("orthogonal_pod_routing"),
            pod_hit_counts=pod_hit_counts,
        )

        inc_src_snap = prev_snapshot if mkt == "CN" else prev_day_snapshot
        intraday_prior_picks: list[dict[str, Any]] = []
        if official_phase in {"TAIL_FINAL", "REGULAR_FINAL", "INTRADAY_MANUAL", "POST_CLOSE"}:
            try:
                earlier_today_snap = _load_today_earlier_official_snapshot(
                    mkt,
                    date_str,
                    before_generated_at=now.strftime("%Y-%m-%d %H:%M:%S UTC+8"),
                    exclude_artifact=artifact_file,
                )
                if earlier_today_snap is not None:
                    intraday_prior_picks = _build_intraday_prior_picks(
                        earlier_today_snap,
                        top_picks,
                        enriched_map,
                        mkt,
                    )
            except Exception:
                intraday_prior_picks = []
        if incumbent_tracking and intraday_prior_picks:
            _reconcile_same_screen_tracking(
                {"incumbent_tracking": incumbent_tracking, "intraday_prior_picks": intraday_prior_picks},
                mkt,
            )
        snapshot = sanitize_json(
            {
                "ok": True,
                "engine_version": "TRADING_DESK_FUSION_V4",
                "schema_version": "phase3c",
                "snapshot_role": "OFFICIAL_BENCHMARK",
                "official_session_phase": official_phase,
                "execution_mode": "LIVE" if live else "OFFLINE",
                "data_as_of_date": latest_mkt_date or date_str,
                "market": mkt,
                "date": date_str,
                "generated_at": now.strftime("%Y-%m-%d %H:%M:%S UTC+8"),
                "elapsed_sec": round(time.monotonic() - t_rebal_start, 1),
                "artifact_file": artifact_file,
                "market_session": is_market_live_intraday(mkt),
                "cn_cluster_pe": cn_cluster_pe,
                "cn_sector_crowding": cn_crowding_map if mkt == "CN" else None,
                "cn_weather": cn_weather if (mkt == "CN" and cn_weather.get("available")) else None,
                "cn_l0_thermometer": cn_l0_thermometer if (mkt == "CN" and cn_l0_thermometer.get("available")) else None,
                "l1_pool_audit": get_cn_l1_pool_audit_snapshot() if mkt == "CN" else None,
                "cn_national_team": cn_nt_summary if mkt == "CN" else None,
                "cn_dual_track": cn_dual_meta if mkt == "CN" else None,
                "orthogonal_pod_routing": raw.get("orthogonal_pod_routing"),
                "pod_hit_counts": pod_hit_counts,
                "cn_tape_reasoning": (
                    build_cn_tape_reasoning(
                        regime=raw["regime"],
                        cn_weather=cn_weather if cn_weather.get("available") else None,
                        session_rotation=session_rotation,
                        national_team=cn_nt_overview if cn_nt_overview.get("available") else cn_nt_summary,
                        portfolio_allocation=portfolio_meta,
                        cn_dual_track=cn_dual_meta,
                        risk_warnings=risk_warnings_clean,
                        is_intraday=bool(is_market_live_intraday("CN").get("is_intraday")),
                        updated_label=f"{date_str[5:]} {time_str}基准",
                    )
                    if mkt == "CN"
                    else None
                ),
                "incumbent_tracking": incumbent_tracking,
                "incumbent_source_date": str((inc_src_snap or {}).get("date") or "")[:10] or None,
                "incumbent_source_generated_at": (inc_src_snap or {}).get("generated_at"),
                "intraday_prior_picks": intraday_prior_picks,
                "us_session": us_sess,
                "session_rotation": session_rotation,
                "anchor_stability": anchor_stability,
                "trigger": trigger,
                "coverage": raw["coverage"],
                "regime": {**raw["regime"], "short_cn": REGIME_SHORT_CN.get(raw["regime"]["regime"], raw["regime"]["regime"])},
                "rrg_top": rrg_compact,
                "mainlines": ranked_mainlines,
                "portfolio_allocation": portfolio_meta,
                "quant_strategy_summary": quant_strategy_summary,
                "actionable_total": max(ab_count, len(top_picks)),
                "desk_summary": _build_desk_summary(
                    mkt, raw, top_picks, portfolio_meta, mainlines, pm_brief=pm_brief, session_rotation=session_rotation
                ),
                "sizing_basis": {
                    "equity": cfg["us_equity"] if mkt == "US" else cfg["cn_equity"],
                    "currency": "USD" if mkt == "US" else "CNY",
                    "risk_pct": cfg["risk_pct"],
                },
                "top_picks": top_picks,
                "risk_warnings": risk_warnings_clean,
                "pullback_watch": pullback_watch,
                "defensive_picks": defensive_picks,
                "watchlist_snapshot": watchlist_snapshot,
                "tech_pool_size": raw.get("tech_pool_size", 0),
                "tech_actionable_total": len(tech_candidates),
                "tech_top_picks": tech_top_picks,
                "tech_pullback_watch": tech_pullback_watch,
                "etf_pool_size": raw.get("etf_pool_size", 0),
                "etf_actionable_total": len(etf_candidates),
                "etf_top_picks": etf_top_picks,
                "etf_pullback_watch": etf_pullback_watch,
                "bottom_ignition_picks": bottom_ignition_picks,
                "schema_version": "phase3c",
                "legacy_schema_needs_rebalance": False,
            }
        )

        with _PICKS_LOCK:
            PICKS_DIR.mkdir(parents=True, exist_ok=True)
            body = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False)
            _atomic_write_text(PICKS_DIR / f"{mkt}_{date_str}.json", body)
            _atomic_write_text(PICKS_DIR / f"latest_{mkt}.json", body)
            _atomic_write_text(PICKS_DIR / f"{mkt}_{date_str}_{time_str.replace(':', '')}.json", body)
            _LIVE_INTEGRITY_CACHE.pop(mkt, None)
        if os.environ.get("SCOUT_NO_LEDGER_WRITE") != "1":
            try:
                record_daily_picks_to_ledger(snapshot)
            except Exception:
                pass
        if mkt == "US" and os.environ.get("SCOUT_NO_BRIDGE_WRITE") != "1":
            try:
                from backend.trading_desk_bridge import export_scout_us_bridge

                export_scout_us_bridge(snapshot, out_path=DATA_DIR / "scout_us_bridge.json", max_picks=5)
            except Exception:
                pass
        _set_progress(mkt, "done", raw["coverage"]["loaded_symbols"], raw["coverage"]["total_universe"], running=False, error="", mode="rebalance")
        return snapshot
    except Exception as exc:
        _set_progress(mkt, "error", 0, 0, running=False, error=str(exc), mode="rebalance")
        raise
    finally:
        preloaded_univ = None
        frames.clear()
        all_evaluated.clear()
        meta_map.clear()
        shortlist_map.clear()
        enriched_map.clear()
        release_rebalance_memory(mkt)
        with _PICKS_LOCK:
            _RUN_IN_PROGRESS[mkt] = False


def run_intraday_radar_scan(
    market: str,
    top_n: int | None = None,
    live: bool = True,
    trigger: str = "manual_radar",
) -> dict[str, Any]:
    """Scan full universe for incremental intraday/live strong movers WITHOUT overwriting official benchmark (0 DS calls)."""
    mkt = market.upper()
    if mkt not in {"US", "CN"}:
        raise ValueError(f"Unsupported market: {market}")

    mkt_lock = _MARKET_EXEC_LOCKS[mkt]
    with mkt_lock:
        cfg = load_schedule_config()
        n = max(6, top_n if top_n is not None else int(cfg["top_n"]))
        t_start = time.monotonic()
        with _PICKS_LOCK:
            _RUN_IN_PROGRESS[mkt] = True
        _set_progress(mkt, "queued", 0, 0, running=True, started_at=t_start, error="", mode="radar")

        def _on_progress(stage: str, done: int, total: int) -> None:
            _set_progress(mkt, stage, done, total, running=True, mode="radar")

        if live:
            from backend.trading_desk_bridge import cross_desk_heavy_scan_lock

            with cross_desk_heavy_scan_lock(timeout_sec=12.0):
                return _run_intraday_radar_scan_locked(
                    mkt=mkt,
                    cfg=cfg,
                    n=n,
                    live=live,
                    trigger=trigger,
                    on_progress=_on_progress,
                )
        return _run_intraday_radar_scan_locked(
            mkt=mkt,
            cfg=cfg,
            n=n,
            live=live,
            trigger=trigger,
            on_progress=_on_progress,
        )


def _run_cn_fast_radar_v2(
    *,
    cfg: dict[str, Any],
    official: dict[str, Any] | None,
    official_syms: set[str],
    live: bool,
    trigger: str,
    on_progress: Any,
) -> dict[str, Any] | None:
    """CN 2.0 Fast L2 Opportunity Radar (~8-15s, 0 DeepSeek calls) using in-memory warm universe + 2-stage funnel."""
    t0 = time.monotonic()
    if live:
        expand_warm_universe_cache("CN", allow_network=True, hydrate_missing_frames=False)
    cache = get_cn_universe_cache()
    with cache._lock:
        dyn_init_tot = max(1025, len(cache.meta_map))
    on_progress("fetching_live", 0, dyn_init_tot)
    pulse = refresh_cn_live_pulse(force=live, block_for_warm=True)
    spot_map = cache.get_spot_map_snapshot()
    if not spot_map or not pulse.get("regime"):
        return None

    with cache._lock:
        meta_map = dict(cache.meta_map)
    total_univ = len(meta_map)
    on_progress("fetching_live", len(spot_map), max(1, total_univ))

    regime_info = copy.deepcopy(pulse["regime"])
    cn_weather = copy.deepcopy(pulse.get("cn_weather") or {})
    session_rotation = copy.deepcopy(pulse.get("session_rotation"))
    rrg_by_etf = cache.get_rrg_map(spot_map)
    bench_df = cache.get_overlaid_frame("510300.SH", spot_map)
    if bench_df is None or len(bench_df) < 60:
        return None
    bench_eval = bench_df.tail(260).reset_index(drop=True)

    # Track prior today's radar movers so UI highlights NEW movers vs sustained leaders
    prev_radar = _load_fresh_radar("CN")
    prev_first_seen: dict[str, str] = {}
    prev_radar_syms: set[str] = set()
    now_cn = datetime.now(TZ_CN)
    today_str = now_cn.strftime("%Y-%m-%d")
    if isinstance(prev_radar, dict) and str(prev_radar.get("date") or "")[:10] == today_str:
        for pm in (prev_radar.get("new_movers") or []):
            ps = str(pm.get("symbol") or "").upper()
            if ps:
                prev_radar_syms.add(ps)
                prev_first_seen[ps] = str(pm.get("radar_first_seen") or prev_radar.get("scanned_at") or "")[11:16]

    # Stage A: Fast pre-screen across all ~1,025 symbols (<0.15s)
    cand_syms = select_fast_cn_radar_candidates(
        spot_map,
        exclude_symbols=official_syms,
        must_include=prev_radar_syms,
        session_rotation=session_rotation,
        max_candidates=96,
        now_cn=now_cn,
    )
    if not cand_syms:
        return None

    # Preload style benchmarks once
    style_benches: dict[str, Any] = {"510300.SH": bench_eval}
    for sb in ("510500.SH", "512100.SH", "159915.SZ", "588000.SH", "510880.SH"):
        sdf = cache.get_overlaid_frame(sb, spot_map)
        if sdf is not None and len(sdf) >= 60:
            style_benches[sb] = sdf.tail(260).reset_index(drop=True)

    fund_store, calibration = _get_live_fund_and_cal()
    wl_cn_syms = set(load_watchlist_meta("CN").keys())
    cn_cluster_pe = load_cn_cluster_pe_cache()
    if not cn_cluster_pe:
        cn_cluster_pe = compute_cn_cluster_median_pe(meta_map)
    macro_budget_pct, _, _ = compute_macro_risk_budget(regime_info)

    # Stage B: Parallel full institutional 6-playbook eval on ~96 finalists (~4-6s)
    on_progress("evaluating", 0, len(cand_syms))

    def _eval_one(sym: str) -> dict[str, Any] | None:
        df_s = cache.get_overlaid_frame(sym, spot_map)
        if df_s is None or len(df_s) < 60:
            return None
        m = meta_map.get(sym, {})
        sp = spot_map.get(sym) or {}
        nm = str(sp.get("name") or m.get("name") or sym)
        ac = str(m.get("asset_class") or "equity")
        cl = normalize_symbol_cluster("CN", sym, str(m.get("cluster") or "CN_OTHER"), name=nm)
        etf_proxy = CN_CLUSTER_TO_ETF.get(cl) or CN_CLUSTER_FALLBACK_ETF.get(cl)
        rrg = rrg_by_etf.get(etf_proxy) or {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}
        as_of_d = str(df_s["date_str"].iloc[-1])[:10] if "date_str" in df_s.columns else today_str
        fund = fund_store.get_snapshot("CN", sym, as_of_date=as_of_d)
        sb_sym = resolve_cn_style_benchmark(sym, cl) if ac == "equity" else "510300.SH"
        eff_bench = style_benches.get(sb_sym, bench_eval)
        try:
            res = evaluate_stock_fusion(
                market="CN",
                symbol=sym,
                name=nm,
                asset_class=ac,
                cluster=cl,
                df_1d=df_s,
                bench_df=eff_bench,
                rrg=rrg,
                fund=fund,
                regime_info=regime_info,
                df_1h=None,
                calibration=calibration,
                leveraged=bool(m.get("leveraged", False)),
            )
            res["is_watchlist"] = sym in wl_cn_syms
            res["style_benchmark"] = sb_sym
            res["cn_spot_valuation"] = {
                "pe_ttm": sp.get("pe_ttm"),
                "pe_dyn": sp.get("pe_dyn"),
                "pb": sp.get("pb"),
                "total_cap_yi": sp.get("total_cap_yi"),
                "float_cap_yi": sp.get("float_cap_yi"),
                "turnover_pct": sp.get("turnover_pct"),
                "week52_high": sp.get("week52_high"),
                "week52_low": sp.get("week52_low"),
            }
            res["rank_score"] = compute_pick_rank_score(res)
            radar_det = (regime_info.get("details") or {}) if isinstance(regime_info.get("details"), dict) else {}
            radar_sent = (cn_weather.get("cn_sentiment") if isinstance(cn_weather.get("cn_sentiment"), dict) else None) or (radar_det.get("cn_sentiment") if isinstance(radar_det.get("cn_sentiment"), dict) else {})
            radar_crowded = bool(radar_det.get("cn_sentiment_crowded") or radar_sent.get("sentiment_crowded"))
            radar_freeze = bool(radar_det.get("cn_sentiment_freeze") or radar_sent.get("sentiment_freeze"))
            radar_sent_lvl = str(radar_sent.get("sentiment_level") or ("FREEZE" if radar_freeze else "NEUTRAL")).upper()
            radar_reg_st = str(regime_info.get("regime_state") or ("RISK_OFF" if str(regime_info.get("regime") or "").upper() == "DEFENSIVE" else ("RISK_ON" if str(regime_info.get("regime") or "").upper() == "RISK_ON" else "NEUTRAL"))).upper()
            pod_rd = evaluate_and_attach_pod_contract(
                res,
                df_s,
                market="CN",
                sentiment_crowded=radar_crowded,
                benchmark_df=eff_bench,
                regime_state=radar_reg_st,
                sentiment_level=radar_sent_lvl,
                sentiment_freeze=radar_freeze,
            )
            if pod_rd is not None:
                res["rank_score"] = round(min(99.5, float(res["rank_score"]) + (5.5 if len(pod_rd.pod_ids) > 1 else 3.2)), 2)
            return res
        except Exception:
            return None

    evaluated: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="cn_radar_eval") as pool:
        futs = [pool.submit(_eval_one, s) for s in cand_syms]
        for idx_f, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result(timeout=8.0)
                if r is not None:
                    evaluated.append(r)
            except Exception:
                pass
            if idx_f % 16 == 0 or idx_f == len(cand_syms):
                on_progress("evaluating", idx_f, len(cand_syms))

    if not evaluated:
        return None

    mainlines = compute_market_mainlines("CN", evaluated, rrg_by_etf, session_rotation=session_rotation)
    # Pre-rank and take top 28 non-vetoed finalists for flow + event risk check (~2s)
    shortlist_items = sorted(
        [
            x for x in evaluated
            if not (x.get("veto") or {}).get("ice_veto")
            and not (x.get("veto") or {}).get("blacklist_veto")
            and not (x.get("veto") or {}).get("supply_fade_warn")
        ],
        key=lambda x: (float(x.get("rank_score") or 0.0), float(x.get("fusion_score") or 0.0)),
        reverse=True,
    )[:28]

    on_progress("valuing_and_news", 0, len(shortlist_items))
    cn_flow_map: dict[str, dict[str, Any]] = {}
    cn_event_map: dict[str, dict[str, Any]] = {}
    cn_report_map_rd: dict[str, str] = {}
    cn_eq_syms = [it["symbol"] for it in shortlist_items if it.get("asset_class") == "equity"][:28]
    cn_event_audit_req = bool(live and cn_eq_syms)
    if cn_event_audit_req:
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="cn_radar_ev") as pool:
            f_fl = pool.submit(fetch_cn_em_capital_flow, cn_eq_syms, force=False)
            f_ev = pool.submit(fetch_cn_event_risk_batch, cn_eq_syms, include_notices_and_vwap=True, max_workers=8)
            f_rp = pool.submit(fetch_cn_periodic_report_schedule_map, allow_network=True)
            try:
                cn_flow_map = f_fl.result(timeout=6.0) or {}
            except Exception:
                cn_flow_map = {}
            try:
                cn_event_map = f_ev.result(timeout=10.5) or {}
            except Exception:
                cn_event_map = {}
            try:
                cn_report_map_rd = f_rp.result(timeout=5.0) or {}
            except Exception:
                cn_report_map_rd = {}
    else:
        cn_report_map_rd = fetch_cn_periodic_report_schedule_map(allow_network=False)

    now_hhmm = now_cn.strftime("%H:%M")
    enriched: list[dict[str, Any]] = []
    for it in shortlist_items:
        en = _enrich_pick_item(
            it,
            "CN",
            regime_info,
            cfg,
            macro_budget_pct=macro_budget_pct,
            mainlines=mainlines,
            us_val_map={},
            cn_cluster_pe=cn_cluster_pe,
            ext_map={},
            us_session=None,
            session_rotation=session_rotation,
            cn_flow_map=cn_flow_map,
            cn_event_map=cn_event_map,
            cn_event_audit_required=cn_event_audit_req,
            cn_report_map=cn_report_map_rd,
            ohlcv_df=cache.get_overlaid_frame(it["symbol"], spot_map),
        )
        if (
            en.get("conviction_tier") in ("A", "B")
            and en.get("category") != "avoid"
            and en.get("critique_passed") is not False
            and (en.get("event_gate") or {}).get("gate_action") != "HARD_VETO"
            and not en.get("leveraged", False)
            and not en.get("veto_ice", False)
            and not is_sharp_drop_gated(en)
            and not is_single_day_chase_gated(en, "CN")
            and not is_multi_day_chase_gated(en, "CN")
            and not is_supply_fade_gated(en)
            and not is_overheat_gated(en)
            and not is_cn_tail_spike_gated(en)
            and not is_cn_event_severe_gated(en)[0]
            and not is_imminent_earnings_gate(en.get("event_risk"), max_days=2)
            and en.get("net_reward_risk") is not None
            and float(en["net_reward_risk"]) >= 1.1
        ):
            sym_u = str(en["symbol"]).upper()
            is_new = sym_u not in prev_first_seen
            en["radar_only"] = True
            en["radar_is_new"] = is_new
            en["radar_first_seen"] = now_hhmm if is_new else prev_first_seen[sym_u]
            en["radar_updated_at"] = now_cn.strftime("%H:%M:%S")
            en["position_pct"] = 0.0
            en["position_label"] = f"{'新冒头' if is_new else '持续走强'} · {en['conviction_tier']}级 {en['conviction_score']}分"
            en["position_tone"] = "sage" if en["conviction_tier"] == "A" else "ochre"
            enriched.append(en)

    enriched.sort(key=_setup_sort_key)
    movers = enriched[:6]
    new_syms = {str(x["symbol"]).upper() for x in movers}
    evicted_prev = sorted(prev_radar_syms - new_syms)

    elapsed_sec = round(time.monotonic() - t0, 1)
    sess_info = is_market_live_intraday("CN")
    radar_payload = sanitize_json(
        {
            "ok": True,
            "mode": "radar",
            "engine": "CN_FAST_RADAR_V2",
            "market": "CN",
            "trigger": trigger,
            "scanned_at": now_cn.strftime("%Y-%m-%d %H:%M:%S UTC+8"),
            "date": today_str,
            "elapsed_sec": elapsed_sec,
            "interval_sec": int(CN_RADAR_INTERVAL_SEC),
            "session_label": sess_info["label_cn"],
            "official_anchor_generated_at": (official or {}).get("generated_at"),
            "official_anchor_symbols": sorted(official_syms),
            "coverage": {
                "market": "CN",
                "total_universe": total_univ,
                "loaded_symbols": len(spot_map),
                "deep_evaluated": len(evaluated),
                "live_mode": live,
            },
            "regime_short": REGIME_SHORT_CN.get(str(regime_info.get("regime") or ""), str(regime_info.get("regime") or "")),
            "regime_score": regime_info.get("score"),
            "evicted_from_prev": evicted_prev,
            "llm_calls": 0,
            "new_movers": movers,
        }
    )
    with _PICKS_LOCK:
        PICKS_DIR.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            PICKS_DIR / "radar_CN.json",
            json.dumps(radar_payload, ensure_ascii=False, indent=2, allow_nan=False),
        )
        _LIVE_INTEGRITY_CACHE.pop("CN", None)
    on_progress("done", len(spot_map), max(1, total_univ))
    return radar_payload


def _run_us_fast_radar_v2(
    *,
    cfg: dict[str, Any],
    official: dict[str, Any] | None,
    official_syms: set[str],
    live: bool,
    trigger: str,
    on_progress: Any,
) -> dict[str, Any] | None:
    """US 2.0 Fast L2 Opportunity Radar (~8-15s, 0 DeepSeek calls) using in-memory warm universe + 2-stage funnel."""
    t0 = time.monotonic()
    if live:
        expand_warm_universe_cache("US", allow_network=True, hydrate_missing_frames=False)
    cache = get_us_universe_cache()
    with cache._lock:
        dyn_init_tot = max(663, len(cache.meta_map))
    on_progress("fetching_live", 0, dyn_init_tot)
    pulse = refresh_us_live_pulse(force=live, block_for_warm=True)
    spot_map = cache.get_spot_map_snapshot()
    if not spot_map or not pulse.get("regime"):
        return None

    with cache._lock:
        meta_map = dict(cache.meta_map)
    total_univ = len(meta_map)
    on_progress("fetching_live", len(spot_map), max(1, total_univ))

    regime_info = copy.deepcopy(pulse["regime"])
    session_rotation = copy.deepcopy(pulse.get("session_rotation"))
    rrg_by_etf = cache.get_rrg_map(spot_map)
    now_cn = datetime.now(TZ_CN)
    now_et = now_cn.astimezone(TZ_ET)
    bench_df = cache.get_overlaid_frame("SPY", spot_map, now_et=now_et)
    if bench_df is None or len(bench_df) < 60:
        return None
    bench_eval = bench_df.tail(260).reset_index(drop=True)

    prev_radar = _load_fresh_radar("US")
    prev_first_seen: dict[str, str] = {}
    prev_radar_syms: set[str] = set()
    today_str = now_cn.strftime("%Y-%m-%d")
    if isinstance(prev_radar, dict) and str(prev_radar.get("date") or "")[:10] == today_str:
        for pm in (prev_radar.get("new_movers") or []):
            ps = str(pm.get("symbol") or "").upper()
            if ps:
                prev_radar_syms.add(ps)
                prev_first_seen[ps] = str(pm.get("radar_first_seen") or prev_radar.get("scanned_at") or "")[11:16]

    cand_syms = select_fast_us_radar_candidates(
        spot_map,
        exclude_symbols=official_syms,
        must_include=prev_radar_syms,
        session_rotation=session_rotation,
        max_candidates=90,
        now_et=now_et,
    )
    if not cand_syms:
        return None

    fund_store, calibration = _get_live_fund_and_cal()
    wl_us_syms = set(load_watchlist_meta("US").keys())
    macro_budget_pct, _, _ = compute_macro_risk_budget(regime_info)

    on_progress("evaluating", 0, len(cand_syms))

    def _eval_one(sym: str) -> dict[str, Any] | None:
        df_s = cache.get_overlaid_frame(sym, spot_map, now_et=now_et)
        if df_s is None or len(df_s) < 60:
            return None
        m = meta_map.get(sym, {})
        sp = spot_map.get(sym) or {}
        nm = str(m.get("name") or sp.get("name") or sym)
        ac = str(m.get("asset_class") or "equity")
        cl = normalize_symbol_cluster("US", sym, str(m.get("cluster") or "US_OTHER"), name=nm)
        etf_proxy = US_CLUSTER_TO_ETF.get(cl) or US_CLUSTER_FALLBACK_ETF.get(cl)
        rrg = rrg_by_etf.get(etf_proxy) or {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}
        as_of_d = str(df_s["date_str"].iloc[-1])[:10] if "date_str" in df_s.columns else now_et.date().isoformat()
        fund = fund_store.get_snapshot("US", sym, as_of_date=as_of_d)
        try:
            res = evaluate_stock_fusion(
                market="US",
                symbol=sym,
                name=nm,
                asset_class=ac,
                cluster=cl,
                df_1d=df_s,
                bench_df=bench_eval,
                rrg=rrg,
                fund=fund,
                regime_info=regime_info,
                df_1h=None,
                calibration=calibration,
                leveraged=bool(m.get("leveraged", False)),
            )
            res["is_watchlist"] = sym in wl_us_syms
            res["rank_score"] = compute_pick_rank_score(res)
            us_rd_reg_st = str(regime_info.get("regime_state") or ("RISK_OFF" if str(regime_info.get("regime") or "").upper() == "DEFENSIVE" else ("RISK_ON" if str(regime_info.get("regime") or "").upper() == "RISK_ON" else "NEUTRAL"))).upper()
            pod_us_rd = evaluate_and_attach_pod_contract(
                res,
                df_s,
                market="US",
                benchmark_df=bench_eval,
                regime_state=us_rd_reg_st,
            )
            if pod_us_rd is not None:
                res["rank_score"] = round(min(99.5, float(res["rank_score"]) + (5.5 if len(pod_us_rd.pod_ids) > 1 else 3.2)), 2)
            return res
        except Exception:
            return None

    evaluated: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="us_radar_eval") as pool:
        futs = [pool.submit(_eval_one, s) for s in cand_syms]
        for idx_f, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result(timeout=8.0)
                if r is not None:
                    evaluated.append(r)
            except Exception:
                pass
            if idx_f % 15 == 0 or idx_f == len(cand_syms):
                on_progress("evaluating", idx_f, len(cand_syms))

    if not evaluated:
        return None

    mainlines = compute_market_mainlines("US", evaluated, rrg_by_etf, session_rotation=session_rotation)
    shortlist_items = sorted(
        [
            x for x in evaluated
            if not (x.get("veto") or {}).get("ice_veto")
            and not (x.get("veto") or {}).get("blacklist_veto")
            and not (x.get("veto") or {}).get("supply_fade_warn")
        ],
        key=lambda x: (float(x.get("rank_score") or 0.0), float(x.get("fusion_score") or 0.0)),
        reverse=True,
    )[:26]

    on_progress("valuing_and_news", 0, len(shortlist_items))
    us_sess = classify_us_session(now_et)
    ext_map: dict[str, dict[str, Any]] = {}
    us_val_map: dict[str, dict[str, Any]] = {}
    us_earnings_map_rd: dict[str, dict[str, Any]] = {}
    eq_syms = [it["symbol"] for it in shortlist_items if it.get("asset_class") == "equity"][:26]
    if live and shortlist_items:
        all_short_syms = [it["symbol"] for it in shortlist_items]
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="us_radar_val") as pool:
            f_ext = pool.submit(fetch_us_extended_quotes_batch, all_short_syms, force=True, allow_fallback=False)
            f_val = pool.submit(fetch_us_valuations_batch, eq_syms, max_workers=8, batch_timeout=9.0) if eq_syms else None
            f_ern = pool.submit(fetch_us_earnings_window_map, eq_syms, allow_network=True) if eq_syms else None
            try:
                ext_map = f_ext.result(timeout=6.0) or {}
            except Exception:
                ext_map = {}
            if f_val is not None:
                try:
                    us_val_map = f_val.result(timeout=9.5) or {}
                except Exception:
                    us_val_map = {}
            if f_ern is not None:
                try:
                    us_earnings_map_rd = f_ern.result(timeout=6.0) or {}
                except Exception:
                    us_earnings_map_rd = {}
        if eq_syms and us_val_map:
            us_earnings_map_rd = {
                **fetch_us_earnings_window_map(eq_syms, allow_network=False, us_val_map=us_val_map),
                **us_earnings_map_rd,
            }
    elif eq_syms:
        us_earnings_map_rd = fetch_us_earnings_window_map(eq_syms, allow_network=False, us_val_map=us_val_map)

    now_hhmm = now_cn.strftime("%H:%M")
    enriched: list[dict[str, Any]] = []
    for it in shortlist_items:
        en = _enrich_pick_item(
            it,
            "US",
            regime_info,
            cfg,
            macro_budget_pct=macro_budget_pct,
            mainlines=mainlines,
            us_val_map=us_val_map,
            cn_cluster_pe={},
            ext_map=ext_map,
            us_session=us_sess,
            session_rotation=session_rotation,
            cn_flow_map={},
            cn_event_map={},
            us_earnings_map=us_earnings_map_rd,
            ohlcv_df=cache.get_overlaid_frame(it["symbol"], spot_map, now_et=now_et),
        )
        if (
            en.get("conviction_tier") in ("A", "B")
            and en.get("category") != "avoid"
            and en.get("critique_passed") is not False
            and (en.get("event_gate") or {}).get("gate_action") != "HARD_VETO"
            and not en.get("leveraged", False)
            and not en.get("veto_ice", False)
            and not is_sharp_drop_gated(en)
            and not is_single_day_chase_gated(en, "US")
            and not is_multi_day_chase_gated(en, "US")
            and not is_supply_fade_gated(en)
            and not is_overheat_gated(en)
            and not is_imminent_earnings_gate(en.get("event_risk"), max_days=2)
            and en.get("net_reward_risk") is not None
            and float(en["net_reward_risk"]) >= 1.1
        ):
            sym_u = str(en["symbol"]).upper()
            is_new = sym_u not in prev_first_seen
            en["radar_only"] = True
            en["radar_is_new"] = is_new
            en["radar_first_seen"] = now_hhmm if is_new else prev_first_seen[sym_u]
            en["radar_updated_at"] = now_cn.strftime("%H:%M:%S")
            en["position_pct"] = 0.0
            en["position_label"] = f"{'新冒头' if is_new else '持续走强'} · {en['conviction_tier']}级 {en['conviction_score']}分"
            en["position_tone"] = "sage" if en["conviction_tier"] == "A" else "ochre"
            enriched.append(en)

    enriched.sort(key=_setup_sort_key)
    movers = enriched[:6]
    new_syms = {str(x["symbol"]).upper() for x in movers}
    evicted_prev = sorted(prev_radar_syms - new_syms)

    elapsed_sec = round(time.monotonic() - t0, 1)
    radar_payload = sanitize_json(
        {
            "ok": True,
            "mode": "radar",
            "engine": "US_FAST_RADAR_V2",
            "market": "US",
            "trigger": trigger,
            "scanned_at": now_cn.strftime("%Y-%m-%d %H:%M:%S UTC+8"),
            "date": today_str,
            "elapsed_sec": elapsed_sec,
            "interval_sec": int(US_RADAR_INTERVAL_SEC),
            "session_label": str(us_sess.get("label_cn") or "美股实时"),
            "official_anchor_generated_at": (official or {}).get("generated_at"),
            "official_anchor_symbols": sorted(official_syms),
            "coverage": {
                "market": "US",
                "total_universe": total_univ,
                "loaded_symbols": len(spot_map),
                "deep_evaluated": len(evaluated),
                "live_mode": live,
            },
            "regime_short": REGIME_SHORT_CN.get(str(regime_info.get("regime") or ""), str(regime_info.get("regime") or "")),
            "regime_score": regime_info.get("score"),
            "evicted_from_prev": evicted_prev,
            "llm_calls": 0,
            "new_movers": movers,
        }
    )
    with _PICKS_LOCK:
        PICKS_DIR.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            PICKS_DIR / "radar_US.json",
            json.dumps(radar_payload, ensure_ascii=False, indent=2, allow_nan=False),
        )
        _LIVE_INTEGRITY_CACHE.pop("US", None)
    on_progress("done", len(spot_map), max(1, total_univ))
    return radar_payload


def _run_intraday_radar_scan_locked(
    *,
    mkt: str,
    cfg: dict[str, Any],
    n: int,
    live: bool,
    trigger: str,
    on_progress: Any,
) -> dict[str, Any]:
    _on_progress = on_progress

    try:
        official = _load_previous_official_snapshot(mkt, max_age_days=14)
        official_syms = {
            str(x.get("symbol") or "").upper()
            for x in ((official or {}).get("top_picks") or [])
            if isinstance(x, dict) and x.get("symbol")
        }

        # CN & US 2.0 Fast Radar Paths (~8-15s instead of 130s+ cold scan)
        if live:
            fast_res = (
                _run_cn_fast_radar_v2(
                    cfg=cfg,
                    official=official,
                    official_syms=official_syms,
                    live=live,
                    trigger=trigger,
                    on_progress=_on_progress,
                )
                if mkt == "CN"
                else _run_us_fast_radar_v2(
                    cfg=cfg,
                    official=official,
                    official_syms=official_syms,
                    live=live,
                    trigger=trigger,
                    on_progress=_on_progress,
                )
            )
            if fast_res is not None:
                _set_progress(
                    mkt,
                    "done",
                    int((fast_res.get("coverage") or {}).get("loaded_symbols") or 0),
                    int((fast_res.get("coverage") or {}).get("total_universe") or 0),
                    running=False,
                    error="",
                    mode="radar",
                )
                return fast_res

        cn_weather: dict[str, Any] = {}
        extra_macro: dict[str, Any] | None = None
        if mkt == "CN" and live:
            try:
                cn_weather = fetch_cn_market_weather(force=True)
                if cn_weather.get("available"):
                    extra_macro = {
                        "cn_total_turnover_yi": cn_weather.get("cn_total_turnover_yi"),
                        "cn_prev_trade_date": cn_weather.get("cn_prev_trade_date"),
                        "cn_prev_turnover_yi": cn_weather.get("cn_prev_turnover_yi"),
                        "cn_turnover_delta_yi": cn_weather.get("cn_turnover_delta_yi"),
                        "cn_turnover_delta_pct": cn_weather.get("cn_turnover_delta_pct"),
                        "cn_turnover_is_intraday": cn_weather.get("cn_turnover_is_intraday"),
                        "cn_sentiment": cn_weather.get("cn_sentiment"),
                        "cn_margin": cn_weather.get("cn_margin"),
                    }
            except Exception:
                cn_weather = {}

        scan_kwargs: dict[str, Any] = {
            "top_n": n,
            "live": live,
            "progress_cb": _on_progress,
            "return_context": True,
        }
        if extra_macro:
            scan_kwargs["extra_macro_info"] = extra_macro
        raw = scan_single_market(mkt, **scan_kwargs)
        ctx = raw.pop("_context", {})
        all_evaluated: list[dict[str, Any]] = ctx.get("evaluated") or []
        frames = ctx.get("frames") or {}
        meta_map = ctx.get("meta_map") or {}
        rrg_by_etf = ctx.get("rrg_by_etf") or {}
        cn_crowding_map: dict[str, dict[str, float]] = ctx.get("cn_crowding_map") or {}
        for _ev in all_evaluated:
            _ev["cluster"] = normalize_symbol_cluster(
                mkt,
                str(_ev.get("symbol") or ""),
                str(_ev.get("cluster") or ""),
                name=str(_ev.get("name") or ""),
            )
        for _sym_k, _m_info in meta_map.items():
            if isinstance(_m_info, dict):
                _m_info["cluster"] = normalize_symbol_cluster(
                    mkt,
                    str(_sym_k),
                    str(_m_info.get("cluster") or ""),
                    name=str(_m_info.get("name") or ""),
                )

        # First-class Pre-Shortlist Stage: MarketRegimeDetector -> Liquidity/Visibility -> Full-Universe RS -> Dual-Track -> Rank Score
        try:
            _apply_pre_shortlist_regime_and_dual_track(mkt, raw, all_evaluated, frames)
        except Exception:
            pass

        session_rotation: dict[str, Any] | None = None
        rotation_breakouts: list[dict[str, Any]] = []
        if mkt == "US":
            if live:
                session_rotation = fetch_us_session_rotation(force=True)
                rotation_breakouts = _inject_us_rotation_breakouts(
                    all_evaluated, frames, rrg_by_etf, raw["regime"], session_rotation
                )
        else:
            if live:
                em_rot = fetch_cn_session_rotation(force=True)
                if em_rot and em_rot.get("active"):
                    session_rotation = em_rot
                    rotation_breakouts = _inject_cn_rotation_breakouts(
                        all_evaluated, frames, rrg_by_etf, raw["regime"], session_rotation, cn_crowding_map=cn_crowding_map
                    )

        mainlines = compute_market_mainlines(mkt, all_evaluated, rrg_by_etf, session_rotation=session_rotation)
        macro_budget_pct, _, _ = compute_macro_risk_budget(raw["regime"])
        cn_cluster_pe = compute_cn_cluster_median_pe(meta_map) if mkt == "CN" else {}

        shortlist_map: dict[str, dict[str, Any]] = {}
        for bucket in (
            rotation_breakouts,
            raw.get("top_picks", []),
            raw.get("tech_top_picks", []),
            raw.get("bottom_ignition_picks", []),
            raw.get("pullback_watch", []),
        ):
            for it in bucket:
                sym_u = str(it.get("symbol") or "").upper()
                if sym_u and sym_u not in official_syms:
                    shortlist_map.setdefault(sym_u, it)

        shortlist_items = list(shortlist_map.values())
        _set_progress(mkt, "valuing_and_news", 0, len(shortlist_items), running=True, mode="radar")
        us_sess = classify_us_session() if mkt == "US" else None
        ext_map: dict[str, dict[str, Any]] = {}
        us_val_map: dict[str, dict[str, Any]] = {}
        us_earn_fb: dict[str, dict[str, Any]] = {}
        cn_flow_map: dict[str, dict[str, Any]] = {}
        cn_event_map: dict[str, dict[str, Any]] = {}
        cn_rep_fb: dict[str, str] = {}
        if mkt == "US" and shortlist_items:
            eq_syms = [it["symbol"] for it in shortlist_items[:24] if it.get("asset_class") == "equity"]
            if live:
                ext_map = fetch_us_extended_quotes_batch(list(shortlist_map.keys()), force=True, allow_fallback=True)
                if eq_syms:
                    us_val_map = fetch_us_valuations_batch(eq_syms, max_workers=8)
            if eq_syms:
                us_earn_fb = fetch_us_earnings_window_map(eq_syms, allow_network=live, us_val_map=us_val_map)
        elif mkt == "CN" and shortlist_items:
            cn_syms = [it["symbol"] for it in shortlist_items if it.get("asset_class") == "equity"][:30]
            if live and cn_syms:
                cn_flow_map = fetch_cn_em_capital_flow(cn_syms, force=True)
                cn_event_map = fetch_cn_event_risk_batch(cn_syms, include_notices_and_vwap=True)
            cn_rep_fb = fetch_cn_periodic_report_schedule_map(allow_network=live)

        enriched: list[dict[str, Any]] = []
        for it in shortlist_items:
            en = _enrich_pick_item(
                it,
                mkt,
                raw["regime"],
                cfg,
                macro_budget_pct=macro_budget_pct,
                mainlines=mainlines,
                us_val_map=us_val_map,
                cn_cluster_pe=cn_cluster_pe,
                ext_map=ext_map,
                us_session=us_sess,
                session_rotation=session_rotation,
                cn_flow_map=cn_flow_map,
                cn_event_map=cn_event_map,
                us_earnings_map=us_earn_fb,
                cn_report_map=cn_rep_fb,
                ohlcv_df=frames.get(it["symbol"]),
            )
            if (
                en.get("conviction_tier") in ("A", "B")
                and en.get("category") != "avoid"
                and en.get("critique_passed") is not False
                and (en.get("event_gate") or {}).get("gate_action") != "HARD_VETO"
                and not en.get("leveraged", False)
                and not en.get("veto_ice", False)
                and not is_sharp_drop_gated(en)
                and not is_single_day_chase_gated(en, mkt)
                and not is_multi_day_chase_gated(en, mkt)
                and not is_supply_fade_gated(en)
                and not is_overheat_gated(en)
                and not is_cn_tail_spike_gated(en)
                and not is_cn_event_severe_gated(en)[0]
                and not is_imminent_earnings_gate(en.get("event_risk"), max_days=2)
                and en.get("net_reward_risk") is not None
                and float(en["net_reward_risk"]) >= 1.1
            ):
                en["radar_only"] = True
                en["position_pct"] = 0.0
                en["position_label"] = f"盘中异动观察 · {en['conviction_tier']}级 {en['conviction_score']}分"
                en["position_tone"] = "sage" if en["conviction_tier"] == "A" else "ochre"
                enriched.append(en)

        enriched.sort(key=_setup_sort_key)
        movers = enriched[:6]

        now_cn = datetime.now(TZ_CN)
        sess_info = is_market_live_intraday(mkt)
        radar_payload = sanitize_json(
            {
                "ok": True,
                "mode": "radar",
                "market": mkt,
                "trigger": trigger,
                "scanned_at": now_cn.strftime("%Y-%m-%d %H:%M:%S UTC+8"),
                "date": now_cn.strftime("%Y-%m-%d"),
                "session_label": (us_sess or {}).get("label_cn") if mkt == "US" else sess_info["label_cn"],
                "official_anchor_generated_at": (official or {}).get("generated_at"),
                "official_anchor_symbols": sorted(official_syms),
                "coverage": raw["coverage"],
                "regime_short": REGIME_SHORT_CN.get(raw["regime"]["regime"], raw["regime"]["regime"]),
                "regime_score": raw["regime"]["score"],
                "llm_calls": 0,
                "new_movers": movers,
            }
        )
        with _PICKS_LOCK:
            PICKS_DIR.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                PICKS_DIR / f"radar_{mkt}.json",
                json.dumps(radar_payload, ensure_ascii=False, indent=2, allow_nan=False),
            )
            _LIVE_INTEGRITY_CACHE.pop(mkt, None)
        _set_progress(mkt, "done", raw["coverage"]["loaded_symbols"], raw["coverage"]["total_universe"], running=False, error="", mode="radar")
        return radar_payload
    except Exception as exc:
        _set_progress(mkt, "error", 0, 0, running=False, error=str(exc), mode="radar")
        raise
    finally:
        release_rebalance_memory(mkt)
        with _PICKS_LOCK:
            _RUN_IN_PROGRESS[mkt] = False


def start_daily_picks_async(
    market: str,
    top_n: int | None = None,
    live: bool = True,
    trigger: str = "manual",
    mode: str = "rebalance",
) -> dict[str, Any]:
    """Launch either non-destructive intraday radar ('radar', 0 DS cost) or benchmark rebalance ('rebalance') async."""
    mkt_arg = market.upper()
    norm_mode = "radar" if str(mode or "").strip().lower() == "radar" else "rebalance"
    targets = ["US", "CN"] if mkt_arg == "ALL" else [mkt_arg]
    for m in targets:
        if m not in {"US", "CN"}:
            raise ValueError(f"Unsupported market: {market}")

    launched: list[str] = []
    busy_markets: list[str] = []
    active_modes: dict[str, str] = {}
    with _PICKS_LOCK:
        for m in targets:
            if not _RUN_IN_PROGRESS.get(m, False):
                _RUN_IN_PROGRESS[m] = True
                _set_progress(m, "queued", 0, 0, running=True, started_at=time.monotonic(), error="", mode=norm_mode)
                launched.append(m)
                active_modes[m] = norm_mode
            else:
                busy_markets.append(m)
                active_modes[m] = str((_RUN_PROGRESS.get(m) or {}).get("mode") or "rebalance")

    if launched:
        def _runner() -> None:
            for m in launched:
                try:
                    with _MARKET_EXEC_LOCKS[m]:
                        if norm_mode == "radar":
                            run_intraday_radar_scan(m, top_n=top_n, live=live, trigger=trigger)
                        else:
                            run_daily_picks(m, top_n=top_n, live=live, trigger=trigger)
                except Exception as exc:
                    _set_progress(m, "error", 0, 0, running=False, error=str(exc), mode=norm_mode)
                    sys.stderr.write(f"[ScoutPicks] Async {norm_mode} scan failed for {m}: {exc}\n")
                finally:
                    with _PICKS_LOCK:
                        _RUN_IN_PROGRESS[m] = False

        threading.Thread(target=_runner, name=f"ScoutPicksAsync-{norm_mode}-{'_'.join(launched)}", daemon=True).start()

    primary_active_mode = active_modes.get(targets[0], norm_mode) if targets else norm_mode
    return sanitize_json(
        {
            "ok": True,
            "accepted": True,
            "mode": norm_mode,
            "active_mode": primary_active_mode,
            "already_running": bool(busy_markets and not launched),
            "busy_markets": busy_markets,
            "market": mkt_arg,
            "launched": launched,
            "running": dict(_RUN_IN_PROGRESS),
            "progress": get_picks_run_status(),
        }
    )


def list_history_dates(market: str) -> list[str]:
    mkt = market.upper()
    if not PICKS_DIR.exists():
        return []
    pat = re.compile(rf"^{mkt}_(\d{{4}}-\d{{2}}-\d{{2}})\.json$")
    dates: list[str] = []
    for p in PICKS_DIR.iterdir():
        m = pat.match(p.name)
        if m:
            dates.append(m.group(1))
    return sorted(dates, reverse=True)


_US_SNAPSHOT_PICK_LISTS: tuple[str, ...] = (
    "top_picks",
    "risk_warnings",
    "tech_top_picks",
    "etf_top_picks",
    "pullback_watch",
    "tech_pullback_watch",
    "etf_pullback_watch",
    "bottom_ignition_picks",
    "defensive_picks",
    "watchlist_snapshot",
)


def _extract_base_risk_guard(item: dict[str, Any]) -> str:
    reasoning = item.get("reasoning")
    if not isinstance(reasoning, dict):
        return ""
    if reasoning.get("base_risk_guard"):
        return str(reasoning["base_risk_guard"])
    rg = str(reasoning.get("risk_guard") or "")
    old_g = item.get("extended_guard")
    if isinstance(old_g, dict):
        old_warns = old_g.get("warnings") or []
        if old_warns and rg.startswith(f"{old_warns[0]}；"):
            rg = rg[len(f"{old_warns[0]}；") :]
    reasoning["base_risk_guard"] = rg
    return rg


def refresh_snapshot_extended_quotes(
    snapshot: dict[str, Any],
    *,
    force: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Overlay live US Overnight / Pre-Market / After-Hours quotes & guardrails onto all pick lists."""
    if not isinstance(snapshot, dict) or str(snapshot.get("market") or "").upper() != "US":
        return snapshot

    cur_utc = now_utc or datetime.now(timezone.utc)
    us_sess = classify_us_session(cur_utc.astimezone(TZ_ET))
    snapshot["us_session"] = us_sess

    all_items: list[dict[str, Any]] = []
    syms: list[str] = []
    seen_syms: set[str] = set()
    for list_key in _US_SNAPSHOT_PICK_LISTS:
        arr = snapshot.get(list_key)
        if not isinstance(arr, list):
            continue
        for it in arr:
            if not isinstance(it, dict):
                continue
            all_items.append(it)
            sym = str(it.get("symbol") or "").strip().upper()
            if sym and sym not in seen_syms:
                seen_syms.add(sym)
                syms.append(sym)

    if not all_items:
        return snapshot

    if us_sess["session"] in {"REGULAR", "CLOSED_WEEKEND", "HOLIDAY"}:
        for it in all_items:
            base_act = str(it.get("regular_action") or it.get("action") or "NO_BUY")
            it["regular_action"] = base_act
            it["regular_action_short"] = ACTION_SHORT_CN.get(base_act, base_act)
            it["regular_action_label"] = ACTION_LABELS.get(base_act, base_act)
            base_rg = _extract_base_risk_guard(it)
            it["extended_quote"] = None
            it["extended_quote_status"] = "REGULAR_SESSION"
            it["extended_guard"] = None
            it["action"] = base_act
            it["action_short"] = ACTION_SHORT_CN.get(base_act, base_act)
            it["action_label"] = ACTION_LABELS.get(base_act, base_act)
            if isinstance(it.get("reasoning"), dict):
                it["reasoning"]["risk_guard"] = base_rg
        return snapshot

    ext_map = fetch_us_extended_quotes_batch(syms, force=force, allow_fallback=True, now_utc=cur_utc) if syms else {}
    is_live_ext = bool(us_sess.get("is_extended"))

    for it in all_items:
        sym = str(it.get("symbol") or "").strip().upper()
        tp = it.get("trade_plan") if isinstance(it.get("trade_plan"), dict) else {}
        base_act = str(it.get("regular_action") or it.get("action") or "NO_BUY")
        it["regular_action"] = base_act
        it["regular_action_short"] = ACTION_SHORT_CN.get(base_act, base_act)
        it["regular_action_label"] = ACTION_LABELS.get(base_act, base_act)
        base_rg = _extract_base_risk_guard(it)

        raw_eq = ext_map.get(sym)
        if raw_eq and raw_eq.get("available"):
            ext_q = dict(raw_eq)
            try:
                px = float(tp.get("price") or 0.0)
            except (TypeError, ValueError):
                px = 0.0
            if px > 0:
                epx = float(ext_q["price"])
                ext_q["ref_close"] = round(px, 4)
                ext_q["chg"] = round(epx - px, 4)
                ext_q["chg_pct"] = round((epx / px - 1.0) * 100.0, 2)
            ext_g = evaluate_extended_guard(ext_q, tp, base_act, leveraged=bool(it.get("leveraged", False)))
            it["extended_quote"] = ext_q
            it["extended_quote_status"] = "AVAILABLE"
            it["extended_guard"] = ext_g
            new_act = ext_g["action_override"] if (is_live_ext and ext_g.get("action_override")) else base_act
            it["action"] = new_act
            it["action_short"] = ACTION_SHORT_CN.get(new_act, new_act)
            it["action_label"] = ACTION_LABELS.get(new_act, new_act)
            if isinstance(it.get("reasoning"), dict):
                warns = ext_g.get("warnings") or []
                it["reasoning"]["risk_guard"] = (
                    f"{warns[0]}；{base_rg}" if (warns and base_rg) else (warns[0] if warns else base_rg)
                )
        else:
            it["extended_quote"] = None
            it["extended_quote_status"] = "MISSING" if is_live_ext else "REGULAR_SESSION"
            it["extended_guard"] = None
            it["action"] = base_act
            it["action_short"] = ACTION_SHORT_CN.get(base_act, base_act)
            base_lbl = ACTION_LABELS.get(base_act, base_act)
            it["action_label"] = (
                f"{base_lbl}（缺扩展盘报价·待开盘确认）" if (is_live_ext and base_act in {"BUY_NOW", "BUY_BREAKOUT"}) else base_lbl
            )
            if isinstance(it.get("reasoning"), dict):
                it["reasoning"]["risk_guard"] = base_rg

    return snapshot


def _get_live_meta_map(market: str) -> dict[str, dict[str, Any]]:
    mkt = market.upper()
    now_m = time.monotonic()
    with _PICKS_LOCK:
        hit = _META_MAP_CACHE.get(mkt)
        if hit and (now_m - hit[0]) < 600.0:
            return hit[1]
    mp = (
        get_us_universe_meta(include_watchlist=True)
        if mkt == "US"
        else get_cn_universe_meta(include_delisted=False, include_watchlist=True)
    )
    with _PICKS_LOCK:
        _META_MAP_CACHE[mkt] = (time.monotonic(), mp)
    return mp


def _get_live_fund_and_cal() -> tuple[FundamentalsStore, dict[str, Any]]:
    global _LIVE_FUND_STORE, _LIVE_CALIBRATION
    with _PICKS_LOCK:
        if _LIVE_FUND_STORE is None:
            try:
                from backend.engine import _get_fund_store

                _LIVE_FUND_STORE = _get_fund_store()
            except Exception:
                _LIVE_FUND_STORE = FundamentalsStore()
        if _LIVE_CALIBRATION is None:
            _LIVE_CALIBRATION = load_calibration_weights()
        return _LIVE_FUND_STORE, _LIVE_CALIBRATION


def _load_cached_ohlcv_for_symbol(market: str, sym: str, meta_info: dict[str, Any]) -> Any:
    import pandas as pd

    df = pd.DataFrame()
    csv_p = meta_info.get("csv_path")
    if csv_p and Path(csv_p).exists():
        try:
            df = _read_local_ohlcv(Path(csv_p), market, sym)
        except Exception:
            df = pd.DataFrame()
    hot = _read_live_cache(market, sym)
    if not hot.empty:
        df = _merge_incremental(df, hot, market=market) if not df.empty else hot
    return df


def _recompute_portfolio_allocation_from_top_picks(
    snapshot: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    """Recalculate portfolio_allocation target & executable totals from surviving top_picks after live circuit-breaker."""
    pa = snapshot.get("portfolio_allocation")
    if not isinstance(pa, dict):
        return
    mkt = str(snapshot.get("market") or "US").upper()
    equity = float((cfg["us_equity"] if mkt == "US" else cfg["cn_equity"]) or pa.get("equity_basis") or 0.0)
    cur = "$" if mkt == "US" else "¥"
    top_picks = snapshot.get("top_picks") if isinstance(snapshot.get("top_picks"), list) else []

    target_alloc_pct = 0
    target_active = 0
    target_roles = {"core_offense_pct": 0, "dip_value_pct": 0, "hedge_pct": 0}
    exec_notional = 0.0
    exec_positions = 0
    exec_roles = {"core_offense": 0.0, "dip_value": 0.0, "hedge": 0.0}

    for it in top_picks:
        if not isinstance(it, dict):
            continue
        pct = float(it.get("target_position_pct", it.get("position_pct", 0.0)) or 0.0)
        cat = str(it.get("category") or "leader")
        role_k = "hedge" if cat == "hedge" else ("dip_value" if cat == "dip" else "core_offense")
        if pct > 0:
            target_active += 1
            target_alloc_pct += int(round(pct))
            target_roles[f"{role_k}_pct"] += int(round(pct))
        sz = it.get("sizing") or {}
        shares = int(sz.get("shares") or sz.get("suggested_shares") or 0)
        notional = float(sz.get("notional") or 0.0)
        if shares > 0 and notional > 0:
            exec_positions += 1
            exec_notional += notional
            exec_roles[role_k] += notional

    exec_notional_r = round(exec_notional, 2)
    exec_pct = round((exec_notional / equity) * 100.0, 1) if equity > 0 else 0.0
    exec_cash = round(max(0.0, 100.0 - exec_pct), 1)
    exec_core = round((exec_roles["core_offense"] / equity) * 100.0, 1) if equity > 0 else 0.0
    exec_dip = round((exec_roles["dip_value"] / equity) * 100.0, 1) if equity > 0 else 0.0
    exec_hedge = round((exec_roles["hedge"] / equity) * 100.0, 1) if equity > 0 else 0.0

    pa["equity_basis"] = equity
    pa["currency"] = cur
    pa["target_allocated_pct"] = target_alloc_pct
    pa["target_cash_reserve_pct"] = max(0, 100 - target_alloc_pct)
    pa["target_active_positions"] = target_active
    pa["target_core_offense_pct"] = target_roles["core_offense_pct"]
    pa["target_dip_value_pct"] = target_roles["dip_value_pct"]
    pa["target_hedge_pct"] = target_roles["hedge_pct"]
    pa["executable_notional"] = exec_notional_r
    pa["executable_pct"] = exec_pct
    pa["executable_cash_reserve_pct"] = exec_cash
    pa["executable_positions"] = exec_positions
    pa["unexecutable_positions"] = max(0, target_active - exec_positions)
    pa["executable_core_offense_pct"] = exec_core
    pa["executable_dip_value_pct"] = exec_dip
    pa["executable_hedge_pct"] = exec_hedge
    pa["allocated_pct"] = exec_pct
    pa["cash_reserve_pct"] = exec_cash
    pa["active_positions"] = exec_positions
    pa["core_offense_pct"] = exec_core
    pa["dip_value_pct"] = exec_dip
    pa["hedge_pct"] = exec_hedge
    if isinstance(snapshot.get("sizing_basis"), dict):
        snapshot["sizing_basis"]["equity"] = equity
        snapshot["sizing_basis"]["risk_pct"] = float(cfg.get("risk_pct", 0.5) or 0.5)


def _realign_snapshot_sizing_to_cfg(
    snapshot: dict[str, Any],
    cfg: dict[str, Any],
) -> bool:
    """Recompute sizing & portfolio executable totals when schedule_config equity/risk changes on a cached snapshot."""
    if not isinstance(snapshot, dict):
        return False
    mkt = str(snapshot.get("market") or "US").upper()
    if mkt not in {"US", "CN"}:
        return False
    target_eq = float(cfg["us_equity"] if mkt == "US" else cfg["cn_equity"])
    base_risk = float(cfg.get("risk_pct", 0.5) or 0.5)

    pa = snapshot.get("portfolio_allocation") if isinstance(snapshot.get("portfolio_allocation"), dict) else None
    sb = snapshot.get("sizing_basis") if isinstance(snapshot.get("sizing_basis"), dict) else None
    observed_eqs: list[float] = []
    if pa and pa.get("equity_basis") is not None:
        observed_eqs.append(float(pa["equity_basis"]))
    if sb and sb.get("equity") is not None:
        observed_eqs.append(float(sb["equity"]))
    top_picks = snapshot.get("top_picks") if isinstance(snapshot.get("top_picks"), list) else []
    for it in top_picks[:3]:
        if isinstance(it, dict):
            sz_i = it.get("sizing") or {}
            eq_i = sz_i.get("equity", sz_i.get("default_equity"))
            if eq_i is not None:
                observed_eqs.append(float(eq_i))
    if observed_eqs and all(abs(v - target_eq) < 1.0 for v in observed_eqs):
        return False

    for list_key in _US_SNAPSHOT_PICK_LISTS:
        arr = snapshot.get(list_key)
        if not isinstance(arr, list):
            continue
        is_actionable = list_key in _ACTIONABLE_PICK_BOARDS
        for it in arr:
            if not isinstance(it, dict):
                continue
            tp = it.get("trade_plan")
            if not isinstance(tp, dict) or tp.get("price") is None or tp.get("stop_loss") is None:
                continue
            px = float(tp["price"])
            sl = float(tp["stop_loss"])
            pos_pct = float(it.get("target_position_pct", it.get("position_pct", 0.0)) or 0.0) if is_actionable else 0.0
            pos_lbl = str(it.get("position_label") or ("观察等待 (0%)" if pos_pct <= 0 else f"参考配置 ({pos_pct:.0f}%)"))
            old_sz = it.get("sizing") or {}
            regime_mult = float(old_sz.get("regime_mult") or it.get("regime_sizing_mult") or 1.0)
            atr_ratio = (it.get("indicators") or {}).get("atr_ratio")
            sz = compute_aligned_account_sizing(
                mkt,
                px,
                sl,
                target_eq,
                base_risk,
                position_pct=pos_pct,
                position_label=pos_lbl,
                atr_ratio=atr_ratio,
                regime_mult=regime_mult,
                leveraged=bool(it.get("leveraged", False)),
                symbol=str(it.get("symbol") or ""),
                asset_class=str(it.get("asset_class") or "equity"),
            )
            is_etf_flag = str(it.get("asset_class") or "equity").lower() == "etf"
            if sz["shares"] > 0 and tp.get("target_2") is not None:
                rr_ex = compute_net_reward_risk_detail(
                    mkt, px, sl, tp.get("target_2"), shares=sz["shares"], is_etf=is_etf_flag
                )
                it["net_reward_risk"] = rr_ex["net_rr"]
                it["est_cost_bps"] = rr_ex["est_cost_bps"]
                it["est_roundtrip_cost"] = rr_ex["roundtrip_cost"]
                sz["est_cost_bps"] = rr_ex["est_cost_bps"]
                sz["est_roundtrip_cost"] = rr_ex["roundtrip_cost"]
            it["sizing"] = sz
            it["executable_position_pct"] = float(sz["account_notional_pct"])

    snapshot["sizing_basis"] = {
        "equity": target_eq,
        "currency": "USD" if mkt == "US" else "CNY",
        "risk_pct": base_risk,
    }
    _recompute_portfolio_allocation_from_top_picks(snapshot, cfg)
    if pa and isinstance(snapshot.get("desk_summary"), str):
        cleaned = re.sub(
            r"\s*策略目标仓位\s*\d+%（\d+只）；按参考本金[^。]*实际可执行[^。]*。",
            "",
            snapshot["desk_summary"],
        ).strip()
        reconcile_note = _format_exec_reconciliation_note(pa)
        if reconcile_note and "实际可执行" not in cleaned:
            cleaned = f"{cleaned} {reconcile_note}".strip()
        snapshot["desk_summary"] = cleaned
    return True


_ACTIONABLE_PICK_BOARDS: tuple[str, ...] = (
    "top_picks",
    "tech_top_picks",
    "etf_top_picks",
    "bottom_ignition_picks",
)
_PULLBACK_WATCH_BOARDS: tuple[str, ...] = (
    "pullback_watch",
    "tech_pullback_watch",
    "etf_pullback_watch",
)


def refresh_snapshot_live_integrity(
    snapshot: dict[str, Any],
    *,
    force: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Re-verify surfaced picks against live regular-session quotes & single-source risk gates.

    Prevents stale 'A-grade buy' cards from ever conflicting with live single-stock diagnosis:
    any pick that triggers live Ice-God veto, D-grade avoid, or breaches its original stop-loss
    is immediately invalidated (0% / removed from actionable buy boards) and surfaced as a red alert.
    """
    if not isinstance(snapshot, dict):
        return snapshot
    mkt = str(snapshot.get("market") or "").upper()
    if mkt not in {"US", "CN"}:
        return snapshot

    cur_utc = now_utc or datetime.now(timezone.utc)
    now_cn = cur_utc.astimezone(TZ_CN)
    sess_info = is_market_live_intraday(mkt, now_utc=cur_utc)
    verified_ts = now_cn.strftime("%Y-%m-%d %H:%M:%S UTC+8")

    # For CN outside live regular session (weekend, statutory holiday, pre-open, post-close):
    # Allow one clean post-close settlement sync (15:00-15:25) when today's snapshot was generated before 15:00
    # so closing prices update cleanly without rewriting desk_summary or flipping 14:45 picks.
    snap_date_str = str(snapshot.get("date") or "")[:10]
    snap_gen_hhmm = str(snapshot.get("generated_at") or "")[11:16]
    today_cn_str = now_cn.strftime("%Y-%m-%d")
    now_hm_int = now_cn.hour * 100 + now_cn.minute
    cn_post_close_settle = bool(
        mkt == "CN"
        and not sess_info.get("is_intraday")
        and sess_info.get("session") == "CN_CLOSED"
        and snap_date_str == today_cn_str
        and bool(snap_gen_hhmm and snap_gen_hhmm < "15:00")
        and (1500 <= now_hm_int <= 1525)
    )

    if mkt == "CN" and not sess_info.get("is_intraday") and not cn_post_close_settle:
        snapshot["live_integrity"] = {
            "status": "MARKET_CLOSED_SKIPPED",
            "verified_at": verified_ts,
            "is_intraday": False,
            "session": sess_info["session"],
            "session_label": sess_info["label_cn"],
            "checked_count": 0,
            "invalidated_count": 0,
            "downgraded_count": 0,
            "invalidated_symbols": [],
            "downgraded_symbols": [],
        }
        return snapshot

    # For US outside regular trading hours, preserve daily-bar isolation (handled by refresh_snapshot_extended_quotes)
    if mkt == "US":
        us_sess = classify_us_session(cur_utc.astimezone(TZ_ET))
        if us_sess.get("session") != "REGULAR":
            ext_alerts: list[dict[str, Any]] = []
            seen_ea: set[str] = set()
            for bk in _ACTIONABLE_PICK_BOARDS:
                arr = snapshot.get(bk)
                if not isinstance(arr, list):
                    continue
                for it in arr:
                    if not isinstance(it, dict):
                        continue
                    eg = it.get("extended_guard") or {}
                    sym_u = str(it.get("symbol") or "").upper()
                    if eg.get("code") == "EXT_GAP_BELOW_STOP" and sym_u and sym_u not in seen_ea:
                        seen_ea.add(sym_u)
                        ext_alerts.append(
                            {
                                "symbol": sym_u,
                                "name": it.get("name") or sym_u,
                                "reason": (eg.get("warnings") or ["扩展盘跳空跌破原止损位"])[0],
                                "price": (it.get("extended_quote") or {}).get("price"),
                            }
                        )
            snapshot["live_integrity"] = {
                "status": "EXTENDED_GUARD_ONLY",
                "verified_at": verified_ts,
                "is_intraday": False,
                "session": us_sess.get("session"),
                "session_label": us_sess.get("label_cn") or sess_info["label_cn"],
                "checked_count": 0,
                "invalidated_count": len(ext_alerts),
                "downgraded_count": 0,
                "invalidated_symbols": [x["symbol"] for x in ext_alerts],
                "downgraded_symbols": [],
                "ext_stop_alerts": ext_alerts,
            }
            return snapshot

    snap_gen = str(snapshot.get("generated_at") or "")
    now_mono = time.monotonic()
    if not force:
        with _PICKS_LOCK:
            hit = _LIVE_INTEGRITY_CACHE.get(mkt)
            if hit and hit[1] == snap_gen and (now_mono - hit[0]) < _LIVE_INTEGRITY_TTL_SEC:
                return copy.deepcopy(hit[2])

    # Collect unique surfaced items & symbols (INCLUDING CN incumbent_tracking for Single Source of Truth!)
    item_proto: dict[str, dict[str, Any]] = {}
    for list_key in _US_SNAPSHOT_PICK_LISTS:
        arr = snapshot.get(list_key)
        if not isinstance(arr, list):
            continue
        for it in arr:
            if not isinstance(it, dict):
                continue
            sym_u = str(it.get("symbol") or "").strip().upper()
            if sym_u and sym_u not in item_proto:
                item_proto[sym_u] = it

    if isinstance(snapshot.get("incumbent_tracking"), list):
        for inc_row in snapshot["incumbent_tracking"]:
            if not isinstance(inc_row, dict):
                continue
            sym_u = str(inc_row.get("symbol") or "").strip().upper()
            if sym_u and sym_u not in item_proto:
                item_proto[sym_u] = {
                    "symbol": sym_u,
                    "name": inc_row.get("name") or sym_u,
                    "asset_class": inc_row.get("asset_class") or ("etf" if (mkt == "CN" and sym_u.startswith(("51", "56", "58", "15", "16"))) else "equity"),
                    "cluster": inc_row.get("cluster") or "",
                    "conviction_tier": inc_row.get("conviction_tier") or "B",
                    "trade_plan": {
                        "price": inc_row.get("current_price") or inc_row.get("prev_price") or 0.0,
                        "stop_loss": inc_row.get("prev_stop") or 0.0,
                    },
                }

    if isinstance(snapshot.get("intraday_prior_picks"), list):
        for ip_row in snapshot["intraday_prior_picks"]:
            if not isinstance(ip_row, dict):
                continue
            sym_u = str(ip_row.get("symbol") or "").strip().upper()
            if sym_u and sym_u not in item_proto:
                item_proto[sym_u] = {
                    "symbol": sym_u,
                    "name": ip_row.get("name") or sym_u,
                    "asset_class": ip_row.get("asset_class") or ("etf" if (mkt == "CN" and sym_u.startswith(("51", "56", "58", "15", "16"))) else "equity"),
                    "cluster": ip_row.get("cluster") or "",
                    "conviction_tier": ip_row.get("prior_tier") or ip_row.get("conviction_tier") or "B",
                    "trade_plan": {
                        "price": ip_row.get("current_price") or ip_row.get("prior_price") or 0.0,
                        "stop_loss": ip_row.get("prior_stop") or 0.0,
                    },
                }

    # Detect today's finalized official snapshot (CN 14:45 TAIL_FINAL or US 23:15 REGULAR_FINAL) for anti-flip hysteresis lock
    today_mkt_str = _resolve_market_trade_date(mkt, cur_utc)
    is_cn_tail_locked_snap = bool(
        mkt == "CN"
        and snap_date_str == today_cn_str
        and (
            str(snapshot.get("official_session_phase") or "") == "TAIL_FINAL"
            or (snap_gen_hhmm >= "14:35" and snap_gen_hhmm <= "15:10")
        )
    )
    is_us_final_locked_snap = bool(
        mkt == "US"
        and snap_date_str == today_mkt_str
        and str(snapshot.get("official_session_phase") or "") == "REGULAR_FINAL"
    )
    tail_locked_top_prices: dict[str, float] = {}
    if is_cn_tail_locked_snap or is_us_final_locked_snap:
        for tp_it in (snapshot.get("top_picks") or []):
            if isinstance(tp_it, dict) and tp_it.get("symbol"):
                p0 = float((tp_it.get("trade_plan") or {}).get("price") or 0.0)
                if p0 > 0:
                    tail_locked_top_prices[str(tp_it["symbol"]).upper()] = p0

    if not item_proto:
        snapshot["live_integrity"] = {
            "status": "EMPTY",
            "verified_at": verified_ts,
            "is_intraday": bool(sess_info["is_intraday"]),
            "session": sess_info["session"],
            "session_label": sess_info["label_cn"],
            "checked_count": 0,
            "invalidated_count": 0,
            "downgraded_count": 0,
            "invalidated_symbols": [],
            "downgraded_symbols": [],
        }
        return snapshot

    bench_sym = "510300.SH" if mkt == "CN" else "SPY"
    syms_list = list(item_proto.keys())
    extra_cn_benches = ["510500.SH", "512100.SH", "159915.SZ", "588000.SH", "510880.SH"] if mkt == "CN" else []
    fetch_syms = list(dict.fromkeys([bench_sym] + extra_cn_benches + syms_list))

    spot_map: dict[str, dict[str, Any]] = {}
    us_inc_map: dict[str, Any] = {}
    if mkt == "CN":
        try:
            spot_map = fetch_cn_spot_batch(fetch_syms, chunk_size=80, max_workers=4)
        except Exception:
            spot_map = {}
    else:
        try:
            us_inc_map = fetch_us_live_batch(fetch_syms, period="1mo")
        except Exception:
            us_inc_map = {}

    if (mkt == "CN" and not spot_map) or (mkt == "US" and not us_inc_map):
        snapshot["live_integrity"] = {
            "status": "OFFLINE_SKIPPED",
            "verified_at": verified_ts,
            "is_intraday": bool(sess_info["is_intraday"]),
            "session": sess_info["session"],
            "session_label": sess_info["label_cn"],
            "checked_count": 0,
            "invalidated_count": 0,
            "downgraded_count": 0,
            "invalidated_symbols": [],
            "downgraded_symbols": [],
        }
        return snapshot

    meta_map = _get_live_meta_map(mkt)
    fund_store, calibration = _get_live_fund_and_cal()
    cfg = load_schedule_config()
    cur = "$" if mkt == "US" else "¥"
    regime_info = snapshot.get("regime") or {"regime": "SELECTIVE", "score": 50.0, "details": {}}
    macro_budget_pct, _, _ = compute_macro_risk_budget(regime_info)
    ml_by_id = {
        str(m.get("id") or ""): m
        for m in (snapshot.get("mainlines") or [])
        if isinstance(m, dict) and m.get("id")
    }
    session_rot = snapshot.get("session_rotation")
    cn_cluster_pe = (
        snapshot.get("cn_cluster_pe")
        if isinstance(snapshot.get("cn_cluster_pe"), dict) and snapshot.get("cn_cluster_pe")
        else (load_cn_cluster_pe_cache() if mkt == "CN" else {})
    )

    # Load benchmark dataframe + update with live bar
    bench_meta = meta_map.get(bench_sym, {"symbol": bench_sym})
    bench_df = _load_cached_ohlcv_for_symbol(mkt, bench_sym, bench_meta)
    if mkt == "CN" and bench_sym in spot_map:
        sp_b = spot_map[bench_sym]
        if bench_df.empty or _has_missing_weekdays(str(bench_df["date_str"].iloc[-1]), sp_b["date_str"]):
            inc_b = fetch_cn_live_one(bench_sym, days=45)
            if not inc_b.empty:
                bench_df = _merge_incremental(bench_df, inc_b, market="CN")
                if os.environ.get("SCOUT_NO_CACHE_WRITE") != "1":
                    _write_live_cache("CN", bench_sym, bench_df)
        if not bench_df.empty:
            bench_df = _overlay_cn_spot_bar(bench_df, sp_b, bench_sym)
    elif mkt == "US" and bench_sym in us_inc_map and not us_inc_map[bench_sym].empty:
        bench_df = _merge_incremental(bench_df, us_inc_map[bench_sym], market="US")
    bench_eval = bench_df.tail(460).reset_index(drop=True) if (bench_df is not None and len(bench_df) > 460) else bench_df

    # Load base OHLCV for surfaced symbols & batch-heal any missing CN weekdays concurrently
    base_frames: dict[str, Any] = {}
    cn_need_hist: list[str] = []
    for sym in syms_list:
        if mkt == "CN" and sym not in spot_map:
            continue
        if mkt == "US" and (sym not in us_inc_map or us_inc_map[sym].empty):
            continue
        m_info = meta_map.get(sym, {"symbol": sym})
        df_s = _load_cached_ohlcv_for_symbol(mkt, sym, m_info)
        base_frames[sym] = df_s
        if mkt == "CN":
            sp_s = spot_map[sym]
            prev_c = float(sp_s.get("prev_close") or 0.0)
            need_h = True
            if not df_s.empty and len(df_s) >= 60:
                last_d = str(df_s["date_str"].iloc[-1])
                last_rc = float(df_s["raw_close"].iloc[-1])
                if last_d == sp_s["date_str"] and len(df_s) >= 2:
                    prev_d = str(df_s["date_str"].iloc[-2])
                    prev_rc = float(df_s["raw_close"].iloc[-2])
                    if not _has_missing_weekdays(prev_d, last_d) and prev_c > 0 and abs(prev_rc - prev_c) / prev_c < 1.5e-3:
                        need_h = False
                elif last_d < sp_s["date_str"] and not _has_missing_weekdays(last_d, sp_s["date_str"]) and prev_c > 0 and abs(last_rc - prev_c) / prev_c < 1.5e-3:
                    need_h = False
            if need_h:
                cn_need_hist.append(sym)

    if cn_need_hist:
        def _heal_cn(s: str) -> tuple[str, Any]:
            df_h = fetch_cn_live_one(s, days=45)
            if df_h is None or df_h.empty:
                time.sleep(0.25)
                df_h = fetch_cn_live_one(s, days=45)
            return s, df_h

        with ThreadPoolExecutor(max_workers=min(4, len(cn_need_hist)), thread_name_prefix="live_verify_cn") as pool:
            futs = [pool.submit(_heal_cn, s) for s in cn_need_hist]
            for fut in as_completed(futs):
                try:
                    s_k, inc_df = fut.result(timeout=10.0)
                    if inc_df is not None and not inc_df.empty:
                        merged_s = _merge_incremental(base_frames.get(s_k), inc_df, market="CN")
                        base_frames[s_k] = merged_s
                        if os.environ.get("SCOUT_NO_CACHE_WRITE") != "1":
                            _write_live_cache("CN", s_k, merged_s)
                except Exception:
                    pass

    # Re-evaluate each surfaced symbol using exact single-source quant + 5-pillar conviction pipeline
    from advisor.data_loader import resolve_cn_style_benchmark

    cn_style_bench_cache_li: dict[str, Any] = {}
    if mkt == "CN":
        for sb_s in ("510500.SH", "512100.SH", "159915.SZ", "588000.SH", "510880.SH"):
            if sb_s not in meta_map:
                continue
            try:
                sb_df = _load_cached_ohlcv_for_symbol("CN", sb_s, meta_map[sb_s])
                if sb_df is not None and len(sb_df) >= 60:
                    sp_sb = spot_map.get(sb_s)
                    if sp_sb and not _has_missing_weekdays(str(sb_df["date_str"].iloc[-1]), sp_sb["date_str"]):
                        sb_df = _overlay_cn_spot_bar(sb_df, sp_sb, sb_s)
                    cn_style_bench_cache_li[sb_s] = sb_df.tail(460).reset_index(drop=True) if len(sb_df) > 460 else sb_df
            except Exception:
                continue

    is_intraday_li = bool(sess_info.get("is_intraday")) if mkt == "CN" else True
    live_eval_map: dict[str, dict[str, Any]] = {}
    checked_count = 0
    for sym, proto in item_proto.items():
        if sym not in base_frames:
            continue
        df_s = base_frames[sym]
        cn_spot_val: dict[str, Any] | None = None
        if mkt == "CN":
            sp_s = spot_map.get(sym)
            if not sp_s or df_s is None or len(df_s) < 60:
                continue
            last_d_b = str(df_s["date_str"].iloc[-1])
            if last_d_b < sp_s["date_str"] and _has_missing_weekdays(last_d_b, sp_s["date_str"]):
                continue
            df_s = _overlay_cn_spot_bar(df_s, sp_s, sym)
            cn_spot_val = {
                "pe_ttm": sp_s.get("pe_ttm"),
                "pe_dyn": sp_s.get("pe_dyn"),
                "pb": sp_s.get("pb"),
                "total_cap_yi": sp_s.get("total_cap_yi"),
                "float_cap_yi": sp_s.get("float_cap_yi"),
                "turnover_pct": sp_s.get("turnover_pct"),
                "week52_high": sp_s.get("week52_high"),
                "week52_low": sp_s.get("week52_low"),
            }
        else:
            inc_u = us_inc_map.get(sym)
            if inc_u is None or inc_u.empty or df_s is None or len(df_s) < 60:
                continue
            df_s = _merge_incremental(df_s, inc_u, market="US")

        if df_s is None or len(df_s) < 60:
            continue
        df_eval = df_s.tail(420).reset_index(drop=True) if len(df_s) > 420 else df_s
        sp_meta_li = (spot_map.get(sym) or {}) if mkt == "CN" else {}
        li_prev_close = float(
            sp_meta_li.get("prev_close")
            or (df_eval["close"].iloc[-2] if len(df_eval) >= 2 else 0.0)
            or 0.0
        )
        li_high_px = float(
            sp_meta_li.get("high")
            or (df_eval["high"].iloc[-1] if len(df_eval) >= 1 else 0.0)
            or 0.0
        )
        df_eval_fusion = normalize_intraday_bar_volume_for_eval(
            df_eval,
            market=mkt,
            now_utc=cur_utc,
            is_intraday=is_intraday_li,
        )
        as_of_d = str(df_eval["date_str"].iloc[-1])[:10] if "date_str" in df_eval.columns else ""
        cluster = str(proto.get("cluster") or meta_map.get(sym, {}).get("cluster") or f"{mkt}_OTHER")
        asset_class = str(proto.get("asset_class") or meta_map.get(sym, {}).get("asset_class") or "equity")
        rrg_obj = {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": str(proto.get("rrg_quadrant") or "NEUTRAL")}
        fund_snap = fund_store.get_snapshot(mkt, sym, as_of_date=as_of_d)

        eff_bench_li = bench_eval
        if mkt == "CN" and asset_class == "equity":
            sb_k = str(proto.get("style_benchmark") or resolve_cn_style_benchmark(sym, cluster))
            if sb_k in cn_style_bench_cache_li:
                eff_bench_li = cn_style_bench_cache_li[sb_k]

        try:
            regime_for_li = {**regime_info, "is_intraday_bar": is_intraday_li}
            diag = evaluate_stock_fusion(
                market=mkt,
                symbol=sym,
                name=str(proto.get("name") or sym),
                asset_class=asset_class,
                cluster=cluster,
                df_1d=df_eval_fusion,
                bench_df=eff_bench_li,
                rrg=rrg_obj,
                fund=fund_snap,
                regime_info=regime_for_li,
                df_1h=None,
                calibration=calibration,
                leveraged=bool(proto.get("leveraged", False)),
                event_calendar=proto.get("event_risk") if isinstance(proto.get("event_risk"), dict) else None,
            )
        except Exception:
            continue

        # Preserve CN crowding & event-risk context from snapshot so reload NEVER silently re-promotes gated CN stocks!
        if mkt == "CN":
            for ck in ("sector_crowding_pct", "sector_turnover_share_pct", "style_benchmark", "cn_event_risk"):
                if proto.get(ck) is not None:
                    diag[ck] = copy.deepcopy(proto[ck])

        checked_count += 1
        cluster = normalize_symbol_cluster(mkt, sym, cluster, name=str(proto.get("name") or ""))
        diag["cluster"] = cluster
        ml_id, ml_full_title = resolve_symbol_mainline(
            mkt, sym, cluster, name=str(proto.get("name") or "")
        )
        ml_info = ml_by_id.get(ml_id) or {
            "id": ml_id,
            "title": ml_full_title.split(" ", 1)[-1],
            "full_title": ml_full_title,
            "score": int(proto.get("mainline_score") or 58),
        }
        ml_score = int(ml_info.get("score") or 58)
        theme_ctx = lookup_symbol_theme_context(mkt, sym, session_rot)

        us_val_proxy: dict[str, Any] | None = None
        if mkt == "US":
            pv = proto.get("valuation") or {}
            if isinstance(pv, dict) and (pv.get("forward_pe") or pv.get("trailing_pe")):
                us_val_proxy = {
                    "forward_pe": pv.get("forward_pe"),
                    "trailing_pe": pv.get("trailing_pe"),
                    "reference_forward_pe": pv.get("reference_pe"),
                    "forward_pe_discount_pct": pv.get("pe_discount_pct"),
                    "historical_observations": pv.get("historical_observations", 0),
                    "peg_ratio": pv.get("peg_ratio"),
                    "roe_pct": pv.get("roe_pct"),
                    "rev_yoy_pct": pv.get("rev_yoy_pct"),
                    "fcf_yield_pct": pv.get("fcf_to_assets_pct"),
                }

        valuation = build_setup_valuation(
            mkt,
            diag,
            us_val=us_val_proxy,
            cn_spot_val=cn_spot_val,
            cn_cluster_pe=cn_cluster_pe.get(cluster) if mkt == "CN" else None,
        )
        if isinstance(proto.get("strategy_pod"), dict) and not isinstance(diag.get("strategy_pod"), dict):
            diag["strategy_pod"] = copy.deepcopy(proto["strategy_pod"])
            if proto.get("osr") is not None:
                diag["osr"] = proto.get("osr")
            if proto.get("overhead_supply_veto") is not None:
                diag["overhead_supply_veto"] = proto.get("overhead_supply_veto")
            reconcile_pod_exit_with_trade_plan(diag, mkt)
        category, _ = classify_setup_category(diag, valuation)
        tp = diag["trade_plan"]
        is_etf_flag = asset_class.lower() == "etf"
        ov_pct_li = round(float((diag.get("volume_profile") or {}).get("overhead_supply_pct") or 0.0) * 100.0, 1)
        px_li = float(tp.get("price") or 0.0)
        b_mid_li = 0.5 * (float(tp.get("ideal_buy_low") or px_li) + float(tp.get("ideal_buy_high") or px_li))
        rr_pack_li = compute_resistance_aware_rr(
            mkt,
            current_price=px_li,
            buy_zone_mid=b_mid_li,
            stop_loss=float(tp.get("stop_loss") or 0.0),
            target_1=float(tp.get("target_1") or 0.0),
            target_2=float(tp.get("target_2") or 0.0),
            overhang_90d_pct=ov_pct_li,
            is_etf=is_etf_flag,
        )
        net_rr = rr_pack_li["effective_rr"] if rr_pack_li["effective_rr"] is not None else rr_pack_li["net_rr_market"]
        rr_missing = rr_pack_li["missing_reason"]
        now_li_dt = datetime.now(TZ_CN)
        reg_state_li = (
            "RISK_ON"
            if str(regime_info.get("regime") or "").upper() == "RISK_ON"
            else ("RISK_OFF" if str(regime_info.get("regime") or "").upper() == "DEFENSIVE" else "NEUTRAL")
        )
        sig_track_li = str(proto.get("signal_track") or "PULLBACK_DIP")

        conv_score, conv_tier, conv_label, pillars = compute_five_pillar_conviction(
            mkt,
            diag,
            category=category,
            valuation=valuation,
            net_rr=net_rr,
            macro_budget_pct=macro_budget_pct,
            mainline_score=ml_score,
            theme_ctx=theme_ctx,
            rr_missing_reason=rr_missing,
            signal_track=sig_track_li,
            regime_state=reg_state_li,
            now_dt=now_li_dt,
        )
        veto_obj = copy.deepcopy(diag.get("veto") or {})
        stop_breached = False
        orig_stop = float((proto.get("trade_plan") or {}).get("stop_loss") or 0.0)
        live_px = float(tp["price"])
        if orig_stop > 0 and live_px <= orig_stop and proto.get("conviction_tier") in ("A", "B"):
            stop_breached = True
            breach_msg = f"盘中跌破原推票止损位({cur}{orig_stop:.2f})，结构失效"
            veto_obj["ice_veto"] = True
            veto_obj["ice_reasons"] = [breach_msg] + list(veto_obj.get("ice_reasons") or [])
            diag["veto"] = veto_obj
            category = "avoid"

        conv_score, conv_tier, conv_label, gate_reasons = enforce_hard_risk_gates(
            diag,
            score=conv_score,
            category=category,
            net_rr=net_rr,
            rr_missing_reason=rr_missing,
            market=mkt,
            now_dt=now_li_dt,
        )
        val_tag, val_score = build_valuation_tag_and_score(mkt, diag, valuation, category)
        overheat_flag = is_overheat_gated(diag)
        supply_fade_flag = is_supply_fade_gated(diag)
        sharp_drop_flag = is_sharp_drop_gated(diag)
        single_day_chase_flag = is_single_day_chase_gated(diag, mkt)
        multi_day_chase_flag = is_multi_day_chase_gated(diag, mkt)
        diag["net_rr_pullback"] = rr_pack_li.get("net_rr_pullback")
        tactical_pb_wait_li = bool(
            single_day_chase_flag
            and not multi_day_chase_flag
            and is_tactical_pullback_reclaim_wait(diag, mkt, net_rr=net_rr)
        )
        cn_ev_severe_flag, _ = is_cn_event_severe_gated(diag)
        cn_tail_spike_flag = is_cn_tail_spike_gated(diag)
        imminent_2d = is_imminent_earnings_gate(diag.get("event_risk"), max_days=2)
        act = reconcile_action_with_conviction(
            diag["action"],
            conv_tier=conv_tier,
            category=category,
            price=live_px,
            ideal_buy_high=float(tp["ideal_buy_high"]),
            veto=veto_obj,
            overheat=overheat_flag,
            supply_fade=supply_fade_flag,
            imminent_2d=imminent_2d,
            sharp_drop=sharp_drop_flag,
            single_day_chase=single_day_chase_flag,
            multi_day_chase=multi_day_chase_flag,
            tail_spike=cn_tail_spike_flag,
            cn_ev_severe=cn_ev_severe_flag,
            net_rr=net_rr,
            tactical_pullback_wait=tactical_pb_wait_li,
        )
        diag["action"] = act
        act_lbl_li = "BREAKOUT_ACTION" if act == "BUY_BREAKOUT" else ("IN_BUY_ZONE" if act == "BUY_NOW" else act)
        conv_label = sanitize_intraday_tail_copy(
            resolve_action_consistent_conviction_label(conv_tier, act_lbl_li, signal_track=sig_track_li), mkt, now_dt=now_li_dt
        )
        cat_note, entry_zone, action_plan = build_buyer_catalyst_and_plan(
            mkt,
            diag,
            category=category,
            tier=conv_tier,
            mainline_info=ml_info,
            valuation=valuation,
            valuation_tag=val_tag,
            net_rr=net_rr,
            theme_ctx=theme_ctx,
            rr_missing_reason=rr_missing,
            now_dt=now_li_dt,
        )
        live_eval_map[sym] = {
            "diag": diag,
            "tp": tp,
            "valuation": valuation,
            "val_tag": val_tag,
            "val_score": val_score,
            "category": category,
            "conv_score": conv_score,
            "conv_tier": conv_tier,
            "conv_label": conv_label,
            "pillars": pillars,
            "net_rr": net_rr,
            "rr_pack": rr_pack_li,
            "cost_bps": float(rr_pack_li["est_cost_bps"]),
            "rr_missing": rr_missing,
            "gate_reasons": gate_reasons,
            "veto": veto_obj,
            "overheat": overheat_flag,
            "supply_fade": supply_fade_flag,
            "sharp_drop": sharp_drop_flag,
            "single_day_chase": single_day_chase_flag,
            "tactical_pullback_wait": tactical_pb_wait_li,
            "multi_day_chase": multi_day_chase_flag,
            "cn_ev_severe": cn_ev_severe_flag,
            "cn_tail_spike": cn_tail_spike_flag,
            "imminent_2d": imminent_2d,
            "stop_breached": stop_breached,
            "action": act,
            "cat_note": sanitize_intraday_tail_copy(cat_note, mkt, now_dt=now_li_dt),
            "entry_zone": sanitize_intraday_tail_copy(entry_zone, mkt, now_dt=now_li_dt),
            "action_plan": sanitize_intraday_tail_copy(action_plan, mkt, now_dt=now_li_dt),
            "prev_close": li_prev_close,
            "high_price": li_high_px,
            "as_of_date": as_of_d,
            "now_dt": now_li_dt,
        }

    equity = float(cfg["us_equity"] if mkt == "US" else cfg["cn_equity"])
    base_risk = float(cfg["risk_pct"])
    invalidated_map: dict[str, dict[str, Any]] = {}
    downgraded_map: dict[str, dict[str, Any]] = {}
    chase_locked_map: dict[str, dict[str, Any]] = {}

    def _apply_live_update(it: dict[str, Any], ev: dict[str, Any], *, actionable_board: bool) -> str:
        """Apply live telemetry & return 'KEEP' | 'KEEP_CHASE_LOCKED' | 'INVALIDATED' | 'DOWNGRADED'."""
        diag = ev["diag"]
        tp = ev["tp"]
        ind = diag["indicators"]
        vp = diag["volume_profile"]
        veto_obj = ev["veto"]

        prev_tier = str(it.get("conviction_tier") or "")
        prev_score = it.get("conviction_score")
        prev_px = (it.get("trade_plan") or {}).get("price")
        prev_stop = (it.get("trade_plan") or {}).get("stop_loss")

        it["as_of_date"] = ev["as_of_date"]
        it["trade_plan"] = tp
        it["regular_action"] = ev["action"]
        it["action"] = ev["action"]
        it["action_short"] = ACTION_SHORT_CN.get(ev["action"], ev["action"])
        it["action_label"] = _clean_text(diag.get("action_label", ""))
        it["fusion_score"] = diag["fusion_score"]
        it["conviction_score"] = ev["conv_score"]
        it["conviction_tier"] = ev["conv_tier"]
        it["conviction_label"] = ev["conv_label"]
        it["conviction_cn"] = ev["conv_label"]
        it["conviction"] = "HIGH" if ev["conv_tier"] == "A" else ("VETOED" if ev["conv_tier"] == "D" else ("MEDIUM" if ev["conv_tier"] == "B" else "LOW"))
        it["pillars"] = ev["pillars"]
        it["category"] = ev["category"]
        it["category_label"] = CATEGORY_LABELS[ev["category"]]
        it["valuation"] = ev["valuation"]
        it["valuation_tag"] = ev["val_tag"]
        it["valuation_score"] = ev["val_score"]
        it["drawdown_52w_pct"] = ev["valuation"].get("drawdown_52w_pct")
        it["net_reward_risk"] = ev["net_rr"]
        rr_p_ev = ev.get("rr_pack") or {}
        if rr_p_ev:
            it["net_rr_market"] = rr_p_ev.get("net_rr_market")
            it["net_rr_market_t1"] = rr_p_ev.get("net_rr_market_t1")
            it["net_rr_pullback"] = rr_p_ev.get("net_rr_pullback")
            it["effective_rr"] = rr_p_ev.get("effective_rr")
        it["est_cost_bps"] = ev["cost_bps"]
        it["rr_missing_reason"] = ev["rr_missing"]
        stop_anchor_li = str(tp.get("stop_loss_anchor_label") or tp.get("support_1_label") or "日线结构止损")
        it["invalidation_rule"] = f"日线收盘有效跌破止损位 {cur}{tp['stop_loss']} ({stop_anchor_li}) 则无条件止损离场"
        ov_pct_card = round((vp.get("overhead_supply_pct") or 0.0) * 100.0)
        it["core_resistance_notes"] = (
            [f"上方近90日套牢筹码偏重({ov_pct_card}%)"] if ov_pct_card >= 45 else []
        )
        it["hard_gate_reasons"] = ev["gate_reasons"]
        it["stage"] = diag.get("stage") or it.get("stage")
        it["score_breakdown"] = diag.get("score_breakdown", {})
        it["triggered_labels"] = [_clean_text(x) for x in diag.get("triggered_labels", [])]
        it["short_playbooks"] = [PLAYBOOK_SHORT_CN.get(pid, pid) for pid in diag.get("triggered_playbooks", [])]
        upd_qs, upd_badges = _build_quant_signals_and_badges(
            diag,
            market=mkt,
            category=ev["category"],
            prev_signals=it.get("quant_signals"),
        )
        it["quant_signals"] = upd_qs
        it["quant_badges"] = upd_badges
        it["overhead_supply_pct"] = round((vp.get("overhead_supply_pct") or 0.0) * 100.0)
        it["veto"] = veto_obj
        it["veto_ice"] = bool(veto_obj.get("ice_veto"))
        it["veto_reasons"] = [_clean_text(r) for r in (veto_obj.get("ice_reasons") or [])]
        it["indicators"] = {
            **(it.get("indicators") or {}),
            "ret_1d_pct": ind.get("ret_1d_pct"),
            "ret_5d_pct": ind.get("ret_5d_pct"),
            "ret_20d_pct": ind.get("ret_20d_pct"),
            "resid_ir60": ind.get("resid_ir60"),
            "clenow_r2": ind.get("clenow_r2"),
            "cmf20": ind.get("cmf20"),
            "vol_ratio20": ind.get("vol_ratio20"),
            "vol_heat_20_120": ind.get("vol_heat_20_120"),
            "pos60_pct": ind.get("pos60_pct"),
            "ud_vol_ratio50": ind.get("ud_vol_ratio50"),
            "atr_ratio": ind.get("atr_ratio"),
            "beta60": ind.get("beta60"),
            "bbi": ind.get("bbi"),
            "above_bbi": ind.get("above_bbi"),
            "clv": ind.get("clv"),
            "upper_wick_pct": ind.get("upper_wick_pct"),
            "pullback_from_high_pct": ind.get("pullback_from_high_pct"),
            "supply_fade_warn": ind.get("supply_fade_warn"),
            "pocket_pivot": ind.get("pocket_pivot"),
            "vcp_squeeze": ind.get("vcp_squeeze"),
            "liquidity_sweep_bull": ind.get("liquidity_sweep_bull"),
            "fly_overheat": ind.get("fly_overheat"),
            "fly_cmf_div": ind.get("fly_cmf_div"),
        }
        it["entry_zone"] = ev["entry_zone"]
        it["action_plan"] = ev["action_plan"]
        base_weakest = _clean_text(
            (veto_obj.get("ice_reasons") or [None])[0]
            or (veto_obj.get("supply_fade_reasons") or [None])[0]
            or diag.get("weakest_link")
            or ""
        )

        live_px_mb = float(tp.get("price") or 0.0)
        is_lim_dn_mb = bool(
            mkt == "CN"
            and is_cn_spot_limit_down_locked(
                str(it.get("symbol") or ""),
                live_px_mb,
                prev_close=float(ev.get("prev_close") or 0.0),
                high_price=float(ev.get("high_price") or 0.0),
                asset_class=str(it.get("asset_class") or "equity"),
            )
        )
        is_hard_bad = bool(
            is_lim_dn_mb
            or ev["veto"].get("ice_veto")
            or ev["veto"].get("blacklist_veto")
            or ev["conv_tier"] == "D"
            or ev["category"] == "avoid"
            or ev["action"] == "AVOID_EXIT"
            or ev["stop_breached"]
        )
        raw_hard_reason = (
            f"盘中触及跌停板封死({cur}{live_px_mb:.2f})，流动性熔断"
            if is_lim_dn_mb
            else (
                it["veto_reasons"][0]
                if it["veto_reasons"]
                else (ev["gate_reasons"][0] if ev["gate_reasons"] else "触发盘中风控否决")
            )
        )
        mb_reason_override = ""
        mb_opening_hold = False
        if actionable_board:
            orig_sl_mb = (
                float(it.get("snapshot_prev_stop") or prev_stop or 0.0)
                if (it.get("snapshot_prev_stop") or prev_stop)
                else float(tp.get("stop_loss") or 0.0)
            )
            atr_v_mb = float(ind.get("atr14") or 0.0)
            atr_pct_mb = (atr_v_mb / live_px_mb) if (atr_v_mb > 0 and live_px_mb > 0) else None
            mb_dec = evaluate_main_board_intraday_breaker(
                market=mkt,
                symbol=str(it.get("symbol") or ""),
                trade_date=snap_date_str,
                batch_id=str(snapshot.get("generated_at") or snap_date_str),
                is_hard_bad_now=is_hard_bad,
                current_price=live_px_mb,
                orig_stop=orig_sl_mb,
                asset_class=str(it.get("asset_class") or "equity"),
                atr_pct=atr_pct_mb,
                blacklist_veto=bool(ev["veto"].get("blacklist_veto")),
                cn_event_severe=bool(mkt == "CN" and ev.get("cn_ev_severe")),
                limit_down_locked=is_lim_dn_mb,
                raw_reason=raw_hard_reason,
                now_utc=cur_utc,
                is_intraday_live=is_intraday_li,
                persist_state=bool(snap_date_str),
            )
            if mb_dec.action == "INVALIDATE":
                is_hard_bad = True
                mb_reason_override = mb_dec.reason_override
            elif mb_dec.action == "OPENING_BUFFER_HOLD":
                is_hard_bad = False
                mb_opening_hold = True
                mb_reason_override = mb_dec.reason_override

        if mb_opening_hold:
            it.setdefault(
                "snapshot_orig_target_pct",
                float(it.get("target_position_pct", it.get("position_pct", 0.0)) or 0.0),
            )
            it.setdefault("snapshot_orig_position_label", str(it.get("position_label") or ""))
            it.setdefault("snapshot_orig_position_tone", str(it.get("position_tone") or "sage"))
            lbl_ob = "开盘防抖观察 (0%)"
            rsn_ob = mb_reason_override or raw_hard_reason
            it["position_pct"] = 0.0
            it["target_position_pct"] = 0.0
            it["executable_position_pct"] = 0.0
            it["position_label"] = lbl_ob
            it["position_tone"] = "ochre"
            it["catalyst_note"] = ev["cat_note"]
            it["live_status"] = "OPENING_BUFFER"
            it["live_status_reason"] = rsn_ob
            it["snapshot_prev_tier"] = it.get("snapshot_prev_tier") or prev_tier
            it["snapshot_prev_score"] = it.get("snapshot_prev_score") if it.get("snapshot_prev_score") is not None else prev_score
            it["snapshot_prev_price"] = it.get("snapshot_prev_price") if it.get("snapshot_prev_price") is not None else prev_px
            it["snapshot_prev_stop"] = it.get("snapshot_prev_stop") if it.get("snapshot_prev_stop") is not None else prev_stop
            it["sizing"] = compute_aligned_account_sizing(
                mkt,
                float(tp["price"]),
                float(tp["stop_loss"]),
                equity,
                base_risk,
                position_pct=0.0,
                position_label=lbl_ob,
                atr_ratio=ind.get("atr_ratio"),
                regime_mult=float(diag.get("regime_sizing_mult", 1.0)),
                leveraged=bool(it.get("leveraged", False)),
                symbol=str(it.get("symbol") or ""),
                asset_class=str(it.get("asset_class") or "equity"),
            )
            rg_ob = dict(it.get("reasoning") or {})
            rg_ob["short_why"] = ev["cat_note"]
            rg_ob["one_liner"] = "开盘防扫损观察窗内出现波动，暂锁 0% 待二次脉冲确认，切勿抢开盘冲动单。"
            rg_ob["risk_guard"] = rsn_ob
            rg_ob["base_risk_guard"] = rsn_ob
            it["reasoning"] = rg_ob
            return "KEEP_CHASE_LOCKED"

        is_soft_down = bool(
            not is_hard_bad
            and (
                ev["conv_tier"] == "C"
                or ev["supply_fade"]
                or ev["overheat"]
                or ev.get("sharp_drop")
                or (ev.get("single_day_chase") and not ev.get("tactical_pullback_wait"))
                or ev.get("multi_day_chase")
                or ev.get("cn_ev_severe")
                or ev.get("cn_tail_spike")
                or ev["imminent_2d"]
                or ev["action"] == "NO_BUY"
            )
        )

        if is_hard_bad:
            reason = mb_reason_override or raw_hard_reason
            lbl = "0% 盘中风控熔断 · 严禁跟买" if actionable_board else "0% 规避 / 严禁接刀"
            it["position_pct"] = 0.0
            it["target_position_pct"] = 0.0
            it["executable_position_pct"] = 0.0
            it["position_label"] = lbl
            it["position_tone"] = "terra"
            it["catalyst_note"] = ev["cat_note"]
            it["live_status"] = "INVALIDATED"
            it["live_status_reason"] = reason
            if actionable_board:
                it["snapshot_prev_tier"] = prev_tier
                it["snapshot_prev_score"] = prev_score
                it["snapshot_prev_price"] = prev_px
                it["snapshot_prev_stop"] = prev_stop
            it["sizing"] = compute_aligned_account_sizing(
                mkt,
                float(tp["price"]),
                float(tp["stop_loss"]),
                equity,
                base_risk,
                position_pct=0.0,
                position_label=lbl,
                atr_ratio=ind.get("atr_ratio"),
                regime_mult=float(diag.get("regime_sizing_mult", 1.0)),
                leveraged=bool(it.get("leveraged", False)),
                symbol=str(it.get("symbol") or ""),
                asset_class=str(it.get("asset_class") or "equity"),
            )
            rg = dict(it.get("reasoning") or {})
            rg["short_why"] = ev["cat_note"]
            rg["one_liner"] = ev["action_plan"]
            rg["risk_guard"] = base_weakest or reason
            rg["base_risk_guard"] = rg["risk_guard"]
            it["reasoning"] = rg
            return "INVALIDATED"

        if is_soft_down:
            # Final-session Hysteresis Lock (CN 14:45 TAIL_FINAL / US 23:15 REGULAR_FINAL):
            # do NOT flip an already-approved official top_pick into downgraded over tiny ticks
            # unless stop breached, hard veto, sharp drop, supply fade, or near limit-up!
            sym_u_chk = str(it.get("symbol") or "").upper()
            orig_tail_px = tail_locked_top_prices.get(sym_u_chk)
            live_px_now = float(tp.get("price") or 0.0)
            ret_1d_now = float(ind.get("ret_1d_pct") or 0.0)
            if mkt == "CN":
                is_20cm_chk = sym_u_chk.startswith(("300", "301", "688", "689"))
                limit_cap = 18.8 if is_20cm_chk else 9.4
                up_band = 0.018
            else:
                limit_cap = 9.5
                up_band = 0.020
            if (
                actionable_board
                and orig_tail_px
                and orig_tail_px > 0
                and live_px_now > 0
                and not ev.get("sharp_drop")
                and not ev.get("supply_fade")
                and not ev.get("cn_ev_severe")
                and not ev.get("cn_tail_spike")
                and not ev.get("imminent_2d")
                and ret_1d_now < limit_cap
                and -0.015 <= (live_px_now / orig_tail_px - 1.0) <= up_band
            ):
                is_soft_down = False
                it["tail_locked_protected"] = True

        # Pure chase/overheat lock (healthy stock rose past buy zone / anti-chase cap):
        # NEVER silently vanish an official pick just because it rallied past +5.5%!
        # Keep the card in-place with 0% new-entry allocation so holders keep stop-loss visibility
        # while new buyers are explicitly warned not to chase.
        is_chase_only_down = bool(
            actionable_board
            and is_soft_down
            and (
                ev.get("single_day_chase")
                or ev.get("multi_day_chase")
                or ev.get("overheat")
            )
            and not ev.get("sharp_drop")
            and not ev.get("supply_fade")
            and not ev.get("cn_ev_severe")
            and not ev.get("cn_tail_spike")
            and not ev.get("imminent_2d")
        )
        if is_chase_only_down:
            reason = (
                ev["gate_reasons"][0]
                if ev["gate_reasons"]
                else "涨超单日防追高门控（已脱离买区，勿新追）"
            )
            orig_sl_val = float(prev_stop) if (prev_stop is not None and float(prev_stop) > 0) else float(tp.get("stop_loss") or 0.0)
            lbl = "超买区勿追 (0%)"
            it["position_pct"] = 0.0
            it["target_position_pct"] = 0.0
            it["executable_position_pct"] = 0.0
            it["position_label"] = lbl
            it["position_tone"] = "ochre"
            it["catalyst_note"] = ev["cat_note"]
            it["live_status"] = "OUT_OF_BUY_ZONE"
            it["live_status_reason"] = reason
            it["chase_locked_in_place"] = True
            it["snapshot_prev_tier"] = prev_tier
            it["snapshot_prev_score"] = prev_score
            it["snapshot_prev_price"] = prev_px
            it["snapshot_prev_stop"] = prev_stop
            it["sizing"] = compute_aligned_account_sizing(
                mkt,
                float(tp["price"]),
                float(tp["stop_loss"]),
                equity,
                base_risk,
                position_pct=0.0,
                position_label=lbl,
                atr_ratio=ind.get("atr_ratio"),
                regime_mult=float(diag.get("regime_sizing_mult", 1.0)),
                leveraged=bool(it.get("leveraged", False)),
                symbol=str(it.get("symbol") or ""),
                asset_class=str(it.get("asset_class") or "equity"),
            )
            rg = dict(it.get("reasoning") or {})
            rg["short_why"] = ev["cat_note"]
            rg["one_liner"] = (
                f"现价已脱离买区勿新追；已持仓者沿原止损 {cur}{orig_sl_val:.2f} 跟踪，未买者等回踩 {cur}{tp['ideal_buy_low']}–{cur}{tp['ideal_buy_high']}。"
                if orig_sl_val > 0
                else ev["action_plan"]
            )
            rg["risk_guard"] = f"结构未破，因{reason}锁定 0% 新仓；已买守原止损 {cur}{orig_sl_val:.2f}" if orig_sl_val > 0 else (base_weakest or reason)
            rg["base_risk_guard"] = rg["risk_guard"]
            it["reasoning"] = rg
            return "KEEP_CHASE_LOCKED"

        if is_soft_down:
            if ev["conv_tier"] in ("A", "B") and ev["action"] == "NO_BUY":
                reason = "盘中暂无触发买点信号（观望不买），暂不直接开仓"
            else:
                reason = (
                    (veto_obj.get("supply_fade_reasons") or [None])[0]
                    or (ev["gate_reasons"][0] if ev["gate_reasons"] else "盘中结构转弱降级为C级观察")
                )
            lbl = "0% 盘中降级观察 · 暂勿开仓" if actionable_board else ("冲高回落警戒 · 等确认 (0%)" if ev["supply_fade"] else "观察等待 (0%)")
            it["position_pct"] = 0.0
            it["target_position_pct"] = 0.0
            it["executable_position_pct"] = 0.0
            it["position_label"] = lbl
            it["position_tone"] = "ochre" if (ev["supply_fade"] or ev["overheat"]) else "slate"
            it["catalyst_note"] = ev["cat_note"]
            it["live_status"] = "DOWNGRADED" if actionable_board else "VERIFIED"
            it["live_status_reason"] = reason
            if actionable_board:
                it["snapshot_prev_tier"] = prev_tier
                it["snapshot_prev_score"] = prev_score
                it["snapshot_prev_price"] = prev_px
                it["snapshot_prev_stop"] = prev_stop
            it["sizing"] = compute_aligned_account_sizing(
                mkt,
                float(tp["price"]),
                float(tp["stop_loss"]),
                equity,
                base_risk,
                position_pct=0.0,
                position_label=lbl,
                atr_ratio=ind.get("atr_ratio"),
                regime_mult=float(diag.get("regime_sizing_mult", 1.0)),
                leveraged=bool(it.get("leveraged", False)),
                symbol=str(it.get("symbol") or ""),
                asset_class=str(it.get("asset_class") or "equity"),
            )
            rg = dict(it.get("reasoning") or {})
            rg["short_why"] = ev["cat_note"]
            rg["one_liner"] = ev["action_plan"]
            rg["risk_guard"] = base_weakest or reason
            rg["base_risk_guard"] = rg["risk_guard"]
            it["reasoning"] = rg
            return "DOWNGRADED"

        # Still valid A/B pick: restore original weight if recovering from temporary OPENING_BUFFER, recompute sizing
        if actionable_board and it.get("live_status") == "OPENING_BUFFER" and it.get("snapshot_orig_target_pct"):
            it["target_position_pct"] = float(it["snapshot_orig_target_pct"])
            it["position_pct"] = float(it["snapshot_orig_target_pct"])
            if it.get("snapshot_orig_position_label"):
                it["position_label"] = str(it["snapshot_orig_position_label"])
            if it.get("snapshot_orig_position_tone"):
                it["position_tone"] = str(it["snapshot_orig_position_tone"])
        cur_pct = float(it.get("target_position_pct", it.get("position_pct", 0.0)) or 0.0) if actionable_board else 0.0
        cur_lbl = str(it.get("position_label") or "")
        if cur_pct > 0 and ev["action"] == "WAIT_PULLBACK" and not any(w in cur_lbl for w in ("回踩", "低吸", "分批")):
            cur_lbl = f"回踩分批 ({int(round(cur_pct))}%)"
            it["position_label"] = cur_lbl
            it["position_tone"] = "ochre"
        sz = compute_aligned_account_sizing(
            mkt,
            float(tp["price"]),
            float(tp["stop_loss"]),
            equity,
            base_risk,
            position_pct=cur_pct,
            position_label=cur_lbl or "观察等待 (0%)",
            atr_ratio=ind.get("atr_ratio"),
            regime_mult=float(diag.get("regime_sizing_mult", 1.0)),
            leveraged=bool(it.get("leveraged", False)),
            symbol=str(it.get("symbol") or ""),
            asset_class=str(it.get("asset_class") or "equity"),
        )
        is_etf_flag = str(it.get("asset_class") or "equity").lower() == "etf"
        if sz["shares"] > 0:
            rr_ex = compute_resistance_aware_rr(
                mkt,
                current_price=float(tp.get("price") or 0.0),
                buy_zone_mid=0.5 * (float(tp.get("ideal_buy_low") or tp.get("price") or 0.0) + float(tp.get("ideal_buy_high") or tp.get("price") or 0.0)),
                stop_loss=float(tp.get("stop_loss") or 0.0),
                target_1=float(tp.get("target_1") or 0.0),
                target_2=float(tp.get("target_2") or 0.0),
                overhang_90d_pct=float(it.get("overhead_supply_pct") or 0.0),
                shares=sz["shares"],
                is_etf=is_etf_flag,
            )
            it["net_reward_risk"] = rr_ex["effective_rr"] if rr_ex["effective_rr"] is not None else rr_ex["net_rr_market"]
            it["net_rr_market"] = rr_ex["net_rr_market"]
            it["net_rr_market_t1"] = rr_ex["net_rr_market_t1"]
            it["net_rr_pullback"] = rr_ex["net_rr_pullback"]
            it["effective_rr"] = rr_ex["effective_rr"]
            it["est_cost_bps"] = rr_ex["est_cost_bps"]
            it["est_roundtrip_cost"] = rr_ex["roundtrip_cost"]
            sz["est_cost_bps"] = rr_ex["est_cost_bps"]
            sz["est_roundtrip_cost"] = rr_ex["roundtrip_cost"]
        it["position_pct"] = cur_pct
        it["target_position_pct"] = cur_pct
        it["campaign_max_pct"] = float(sz.get("campaign_max_pct", cur_pct))
        it["tranche_exec_pct"] = float(sz.get("tranche_exec_pct", sz["account_notional_pct"]))
        it["exec_shares"] = int(sz.get("exec_shares", sz["shares"]))
        it["executable_position_pct"] = float(sz["account_notional_pct"])
        it["min_lot_risk_pct"] = float(sz.get("min_lot_risk_pct") or 0.0)
        it["sizing"] = sz
        bz_li = classify_buy_zone_status(
            tp.get("price"),
            tp.get("ideal_buy_low"),
            tp.get("ideal_buy_high"),
            tp.get("stop_loss"),
        )
        zone_st_li = bz_li["zone_status"]
        ev_act_u = str(ev["action"] or "").upper()
        ev_tier_u = str(ev["conv_tier"] or "C").upper()
        if zone_st_li == "BELOW_STOP":
            li_act_state = "STOP_BREACHED"
        elif ev_tier_u == "D" or ev_act_u == "AVOID_EXIT":
            li_act_state = "AVOID_EXIT"
        elif ev_act_u == "BUY_BREAKOUT":
            li_act_state = "BREAKOUT_ACTION"
        elif ev_act_u == "WAIT_PULLBACK":
            li_act_state = "BELOW_BUY_ZONE_ABOVE_STOP" if (zone_st_li == "BELOW_BUY_ZONE_ABOVE_STOP" and ev_tier_u in {"A", "B"}) else "WAIT_PULLBACK"
        elif ev_act_u == "BUY_NOW":
            if zone_st_li == "IN_BUY_ZONE":
                li_act_state = "IN_BUY_ZONE"
            elif zone_st_li == "BELOW_BUY_ZONE_ABOVE_STOP":
                li_act_state = "BELOW_BUY_ZONE_ABOVE_STOP"
            elif zone_st_li == "ABOVE_BUY_ZONE":
                li_act_state = "WAIT_PULLBACK"
            else:
                li_act_state = "NO_BUY"
        else:
            li_act_state = "BELOW_BUY_ZONE_WATCH" if zone_st_li == "BELOW_BUY_ZONE_ABOVE_STOP" else "NO_BUY"
        it["zone_status"] = zone_st_li
        it["action_state"] = li_act_state
        if isinstance(it.get("decision_plan"), dict):
            dp_li = dict(it["decision_plan"])
            li_act_lbl, li_conv_lbl = resolve_sizing_aware_action_labels(
                action_state=li_act_state,
                conviction_tier=str(ev["conv_tier"]),
                symbol=str(it.get("symbol") or ""),
                market=mkt,
                asset_class=str(it.get("asset_class") or "equity"),
                exec_shares=it["exec_shares"],
                campaign_max_pct=it["campaign_max_pct"],
                zero_share_reason_code=sz.get("zero_share_reason_code"),
                sizing_binding_constraint=str(sz.get("sizing_binding_constraint") or ""),
                signal_track=str(it.get("signal_track") or dp_li.get("signal_track") or ""),
            )
            li_conv_lbl = sanitize_intraday_tail_copy(li_conv_lbl, mkt, now_dt=now_li_dt)
            it["action_state_label"] = li_act_lbl
            it["conviction_label"] = li_conv_lbl
            it["conviction_cn"] = li_conv_lbl
            dp_li["zone_status"] = zone_st_li
            dp_li["action_state"] = li_act_state
            dp_li["current_price"] = float(tp.get("price") or dp_li.get("current_price") or 0.0)
            dp_li["buy_zone_low"] = float(tp.get("ideal_buy_low") or dp_li.get("buy_zone_low") or 0.0)
            dp_li["buy_zone_high"] = float(tp.get("ideal_buy_high") or dp_li.get("buy_zone_high") or 0.0)
            dp_li["stop_loss_price"] = float(tp.get("stop_loss") or dp_li.get("stop_loss_price") or 0.0)
            dp_li["stop_loss_anchor_label"] = str(tp.get("stop_loss_anchor_label") or dp_li.get("stop_loss_anchor_label") or "")
            dp_li["action_state_label"] = li_act_lbl
            dp_li["conviction_score"] = ev["conv_score"]
            dp_li["conviction_tier"] = ev["conv_tier"]
            dp_li["conviction_label"] = li_conv_lbl
            dp_li["net_rr_market"] = it.get("net_rr_market")
            dp_li["net_rr_market_t1"] = it.get("net_rr_market_t1")
            dp_li["net_rr_pullback"] = it.get("net_rr_pullback")
            dp_li["effective_rr"] = it.get("effective_rr")
            dp_li["campaign_max_pct"] = it["campaign_max_pct"]
            dp_li["tranche_exec_pct"] = it["tranche_exec_pct"]
            dp_li["exec_shares"] = it["exec_shares"]
            dp_li["min_lot_risk_pct"] = it["min_lot_risk_pct"]
            dp_li["invalidation_rule"] = it["invalidation_rule"]
            dp_li["core_resistance_notes"] = it["core_resistance_notes"]
            it["decision_plan"] = dp_li
        it["live_status"] = "VERIFIED"
        it["live_status_reason"] = ""
        rg = dict(it.get("reasoning") or {})
        rg["one_liner"] = ev["action_plan"]
        if base_weakest:
            rg["risk_guard"] = base_weakest
            rg["base_risk_guard"] = base_weakest
        it["reasoning"] = rg
        return "KEEP"

    # Apply updates across all boards; enforce circuit-breaker eviction on actionable boards
    def _record_board_change(target_map: dict[str, dict[str, Any]], sym_k: str, item_obj: dict[str, Any], board_k: str) -> None:
        if sym_k not in target_map:
            cp = copy.deepcopy(item_obj)
            cp["evicted_from_boards"] = [board_k]
            cp["from_top_picks"] = board_k == "top_picks"
            target_map[sym_k] = cp
        else:
            boards = list(target_map[sym_k].get("evicted_from_boards") or [])
            if board_k not in boards:
                boards.append(board_k)
            target_map[sym_k]["evicted_from_boards"] = boards
            if board_k == "top_picks":
                target_map[sym_k]["from_top_picks"] = True

    for list_key in _US_SNAPSHOT_PICK_LISTS:
        arr = snapshot.get(list_key)
        if not isinstance(arr, list):
            continue
        is_actionable = list_key in _ACTIONABLE_PICK_BOARDS
        is_pullback_watch = list_key in _PULLBACK_WATCH_BOARDS
        kept: list[dict[str, Any]] = []
        for it in arr:
            if not isinstance(it, dict):
                continue
            sym_u = str(it.get("symbol") or "").strip().upper()
            ev = live_eval_map.get(sym_u)
            if ev is None:
                kept.append(it)
                continue
            verdict = _apply_live_update(it, ev, actionable_board=is_actionable)
            if is_actionable and verdict == "INVALIDATED":
                _record_board_change(invalidated_map, sym_u, it, list_key)
            elif is_actionable and verdict == "DOWNGRADED":
                _record_board_change(downgraded_map, sym_u, it, list_key)
            elif is_actionable and verdict == "KEEP_CHASE_LOCKED":
                _record_board_change(chase_locked_map, sym_u, it, list_key)
                kept.append(it)
            elif is_pullback_watch and verdict == "INVALIDATED":
                # Never leave newly D-grade vetoed stocks inside the pullback buy-watch pool
                continue
            else:
                kept.append(it)
        snapshot[list_key] = kept

    # Single Source of Truth: re-sync EVERY incumbent_tracking row (CN & US) via `evaluate_holding_lifecycle_state`
    if isinstance(snapshot.get("incumbent_tracking"), list) and snapshot["incumbent_tracking"]:
        synced_rows: list[dict[str, Any]] = []
        retained_cnt = 0
        evicted_cnt = 0
        for row in snapshot["incumbent_tracking"]:
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            r_upd = dict(row)
            sym_u = str(r_upd["symbol"]).upper()
            ev = live_eval_map.get(sym_u)
            if ev is not None:
                tp_ev = ev["tp"]
                diag_ev = ev["diag"]
                ind_ev = diag_ev.get("indicators") or {}
                live_px = float(tp_ev.get("price") or 0.0)
                prev_px = float(r_upd.get("prev_price") or 0.0)
                prev_stop = float(r_upd.get("prev_stop") or 0.0)
                chg_since = round((live_px / prev_px - 1.0) * 100.0, 2) if (prev_px > 0 and live_px > 0) else r_upd.get("chg_since_prev_pct")
                cur_tier = ev["conv_tier"]
                cur_score = ev["conv_score"]
                veto_ev = ev["veto"]
                atr_v_li = float(ind_ev.get("atr14") or 0.0)
                atr_pct_li = (atr_v_li / live_px) if (atr_v_li > 0 and live_px > 0) else None
                hint_li = (
                    (veto_ev.get("supply_fade_reasons") or [None])[0]
                    or (veto_ev.get("ice_reasons") or [None])[0]
                    or ((ev.get("gate_reasons") or [None])[0])
                    or ""
                )
                dec_li = evaluate_holding_lifecycle_state(
                    market=mkt,
                    symbol=sym_u,
                    scope="INCUMBENT",
                    current_price=live_px,
                    stop_loss=prev_stop,
                    new_stop_loss=float(tp_ev.get("stop_loss") or prev_stop),
                    prev_close=float(ev.get("prev_close") or 0.0),
                    high_price=float(ev.get("high_price") or 0.0),
                    asset_class=str(r_upd.get("asset_class") or diag_ev.get("asset_class") or "equity"),
                    atr_pct=atr_pct_li,
                    conviction_tier=str(cur_tier or ""),
                    conviction_score=cur_score,
                    net_rr=ev.get("net_rr"),
                    blacklist_veto=bool(veto_ev.get("blacklist_veto")),
                    cn_event_severe=bool(mkt == "CN" and ev.get("cn_ev_severe")),
                    chase_hot=bool(
                        ev.get("single_day_chase")
                        or ev.get("multi_day_chase")
                        or ev.get("overheat")
                    ),
                    fade_or_tail=bool(ev.get("supply_fade") or (mkt == "CN" and ev.get("cn_tail_spike"))),
                    is_tail_window=is_tail_session_window(mkt, now_cn),
                    ice_veto=bool(veto_ev.get("ice_veto")),
                    sharp_drop=bool(ev.get("sharp_drop")),
                    imminent_earnings_2d=bool(ev.get("imminent_2d")),
                    reason_hint=_clean_text(str(hint_li)),
                    prior_status=str(r_upd.get("status") or ""),
                    trade_date=snap_date_str,
                    now_utc=cur_utc,
                    is_intraday_live=is_intraday_li,
                    persist_state=bool(snap_date_str),
                )
                r_upd["status"] = dec_li.status
                r_upd["status_cn"] = dec_li.status_cn
                r_upd["note"] = dec_li.note
                r_upd["latched_exit"] = dec_li.latched_exit
                r_upd["t1_locked"] = dec_li.t1_locked
                r_upd["limit_down_locked"] = dec_li.limit_down_locked
                if dec_li.status in {"HOLD_HEALTHY", "HOLD_TRIM", "HOLD_WATCH", "STOP_BREACH_PENDING"}:
                    retained_cnt += 1
                else:
                    evicted_cnt += 1
                r_upd["current_price"] = round(live_px, 3) if live_px > 0 else r_upd.get("current_price")
                r_upd["chg_since_prev_pct"] = chg_since
                r_upd["conviction_tier"] = cur_tier
                r_upd["conviction_score"] = cur_score
                r_upd["live_synced_at"] = verified_ts[11:19]
            else:
                if r_upd.get("status") in {"HOLD_HEALTHY", "HOLD_TRIM", "HOLD_WATCH", "STOP_BREACH_PENDING"}:
                    retained_cnt += 1
                else:
                    evicted_cnt += 1
            synced_rows.append(r_upd)
        snapshot["incumbent_tracking"] = synced_rows
        if mkt == "CN" and isinstance(snapshot.get("anchor_stability"), dict):
            snapshot["anchor_stability"]["retained_count"] = retained_cnt
            snapshot["anchor_stability"]["risk_evicted_count"] = evicted_cnt

    # Re-sync same-day earlier official picks (e.g. CN 10:15 morning picks tracked in 14:45 snapshot) via SSOT FSM
    if isinstance(snapshot.get("intraday_prior_picks"), list) and snapshot["intraday_prior_picks"]:
        cur_top_syms_live = {
            str(x.get("symbol") or "").upper()
            for x in (snapshot.get("top_picks") or [])
            if isinstance(x, dict) and x.get("symbol")
        }
        synced_ip: list[dict[str, Any]] = []
        for row in snapshot["intraday_prior_picks"]:
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            r_ip = dict(row)
            sym_u = str(r_ip["symbol"]).upper()
            ev = live_eval_map.get(sym_u)
            r_ip["retained_in_current"] = sym_u in cur_top_syms_live
            if ev is not None:
                tp_ev = ev["tp"]
                diag_ev_ip = ev["diag"]
                ind_ev_ip = diag_ev_ip.get("indicators") or {}
                live_px = float(tp_ev.get("price") or 0.0)
                prior_px = float(r_ip.get("prior_price") or 0.0)
                prior_stop = float(r_ip.get("prior_stop") or 0.0)
                chg_ip = round((live_px / prior_px - 1.0) * 100.0, 2) if (prior_px > 0 and live_px > 0) else r_ip.get("chg_since_prior_pct")
                cur_tier = ev["conv_tier"]
                cur_score = ev["conv_score"]
                veto_ev = ev["veto"]
                atr_v_ip = float(ind_ev_ip.get("atr14") or 0.0)
                atr_pct_ip = (atr_v_ip / live_px) if (atr_v_ip > 0 and live_px > 0) else None
                chase_hot = bool(
                    ev.get("single_day_chase")
                    or ev.get("multi_day_chase")
                    or ev.get("overheat")
                )
                fade_or_tail = bool(ev.get("supply_fade") or (mkt == "CN" and ev.get("cn_tail_spike")))
                rr_cap_li = bool(
                    not r_ip["retained_in_current"]
                    and not (prior_stop > 0 and live_px > 0 and live_px <= prior_stop)
                    and not veto_ev.get("blacklist_veto")
                    and not veto_ev.get("ice_veto")
                    and not chase_hot
                    and not fade_or_tail
                    and cur_tier == "C"
                    and _is_rr_or_plan_only_cap(ev.get("gate_reasons"))
                )
                rr_sn_li = _extract_rr_plan_reason_snippet((ev.get("gate_reasons") or [""])[0]) if rr_cap_li else ""
                if rr_cap_li:
                    r_ip["rr_or_plan_only_cap"] = True
                    r_ip["rr_or_plan_reason"] = rr_sn_li
                hint_ip_li = (
                    (veto_ev.get("supply_fade_reasons") or [None])[0]
                    or (veto_ev.get("ice_reasons") or [None])[0]
                    or ((ev.get("gate_reasons") or [None])[0])
                    or ""
                )
                dec_ip_li = evaluate_holding_lifecycle_state(
                    market=mkt,
                    symbol=sym_u,
                    scope="INTRADAY_PRIOR",
                    current_price=live_px,
                    stop_loss=prior_stop,
                    prev_close=float(ev.get("prev_close") or 0.0),
                    high_price=float(ev.get("high_price") or 0.0),
                    asset_class=str(r_ip.get("asset_class") or diag_ev_ip.get("asset_class") or "equity"),
                    atr_pct=atr_pct_ip,
                    conviction_tier=str(cur_tier or ""),
                    conviction_score=cur_score,
                    net_rr=ev.get("net_rr"),
                    blacklist_veto=bool(veto_ev.get("blacklist_veto")),
                    cn_event_severe=bool(mkt == "CN" and ev.get("cn_ev_severe")),
                    chase_hot=chase_hot,
                    fade_or_tail=fade_or_tail,
                    is_tail_window=is_tail_session_window(mkt, now_cn),
                    ice_veto=bool(veto_ev.get("ice_veto")),
                    sharp_drop=bool(ev.get("sharp_drop")),
                    imminent_earnings_2d=bool(ev.get("imminent_2d")),
                    retained_in_current=bool(r_ip["retained_in_current"]),
                    rr_or_plan_only_cap=rr_cap_li,
                    rr_or_plan_reason=rr_sn_li,
                    reason_hint=_clean_text(str(hint_ip_li)),
                    prior_status=str(r_ip.get("status") or ""),
                    trade_date=snap_date_str,
                    now_utc=cur_utc,
                    is_intraday_live=is_intraday_li,
                    persist_state=bool(snap_date_str),
                )
                r_ip["status"] = dec_ip_li.status
                r_ip["status_cn"] = dec_ip_li.status_cn
                r_ip["note"] = dec_ip_li.note
                r_ip["latched_exit"] = dec_ip_li.latched_exit
                r_ip["t1_locked"] = dec_ip_li.t1_locked
                r_ip["limit_down_locked"] = dec_ip_li.limit_down_locked
                r_ip["current_price"] = round(live_px, 3) if live_px > 0 else r_ip.get("current_price")
                r_ip["chg_since_prior_pct"] = chg_ip
                r_ip["conviction_tier"] = cur_tier
                r_ip["conviction_score"] = cur_score
                r_ip["live_synced_at"] = verified_ts[11:19]
            synced_ip.append(r_ip)
        snapshot["intraday_prior_picks"] = synced_ip
        _reconcile_same_screen_tracking(snapshot, mkt)

    # Surface invalidated picks in risk_warnings & dedicated live_invalidated_picks; downgraded picks in pullback_watch
    if invalidated_map:
        rw = snapshot.get("risk_warnings") if isinstance(snapshot.get("risk_warnings"), list) else []
        existing_rw = {str(x.get("symbol") or "").upper() for x in rw if isinstance(x, dict)}
        prepended = [copy.deepcopy(v) for k, v in invalidated_map.items() if k not in existing_rw]
        snapshot["risk_warnings"] = prepended + rw
    if downgraded_map:
        pw = snapshot.get("pullback_watch") if isinstance(snapshot.get("pullback_watch"), list) else []
        existing_pw = {str(x.get("symbol") or "").upper() for x in pw if isinstance(x, dict)}
        added_pw = [copy.deepcopy(v) for k, v in downgraded_map.items() if k not in existing_pw]
        snapshot["pullback_watch"] = added_pw + pw

    snapshot["live_invalidated_picks"] = list(invalidated_map.values())
    snapshot["live_downgraded_picks"] = list(downgraded_map.values())
    snapshot["live_chase_locked_picks"] = list(chase_locked_map.values())
    _recompute_portfolio_allocation_from_top_picks(snapshot, cfg)
    if invalidated_map or downgraded_map or chase_locked_map:
        surviving_top = [x for x in (snapshot.get("top_picks") or []) if isinstance(x, dict)]
        active_buy_top = [
            x for x in surviving_top if x.get("live_status") not in {"OUT_OF_BUY_ZONE", "OPENING_BUFFER"}
        ]
        evicted_n = len(invalidated_map) + len(downgraded_map)
        orig_act = int(snapshot.get("actionable_total") or 0)
        if orig_act > 0:
            snapshot["actionable_total"] = max(len(active_buy_top), orig_act - evicted_n - len(chase_locked_map))
        else:
            snapshot["actionable_total"] = len(active_buy_top)
        pa_live = snapshot.get("portfolio_allocation") or {}
        mkt_cn = "美股" if mkt == "US" else "A 股"
        reconcile_note = _format_exec_reconciliation_note(pa_live)
        target_pct = float(pa_live.get("target_allocated_pct", 0) or 0.0)
        exec_pct = float(pa_live.get("executable_pct", pa_live.get("allocated_pct", 0)) or 0.0)
        cash_pct = float(pa_live.get("executable_cash_reserve_pct", pa_live.get("cash_reserve_pct", 100)) or 100.0)
        evict_parts: list[str] = []
        if invalidated_map:
            evict_parts.append(f"风控熔断移出 {len(invalidated_map)} 只")
        if downgraded_map:
            evict_parts.append(f"降级观察 {len(downgraded_map)} 只")
        if chase_locked_map:
            evict_parts.append(f"脱离买区勿新追 {len(chase_locked_map)} 只（原位保留守原止损）")
        evict_clause = "、".join(evict_parts)
        if not active_buy_top or (target_pct <= 0 and exec_pct <= 0):
            snapshot["desk_summary"] = (
                f"{mkt_cn}盘中实时复核（{verified_ts[11:16]}）已{evict_clause}，"
                f"当前核心买单暂无符合风控门槛的新增开仓标的，组合新增总仓位已自动降至 0%（保留 100% 机动现金），"
                f"严禁追高或逆势接刀，耐心等待回踩或右侧重新确认。"
            )
        else:
            lead_syms = "、".join(
                f"{x['symbol']}({x.get('position_label') or '观察'})" for x in active_buy_top[:3]
            )
            pos_clause = (
                reconcile_note
                if reconcile_note
                else f"存活组合策略目标与可执行总仓位均为 {exec_pct:.1f}%（保留 {cash_pct:.1f}% 机动现金），"
            )
            snapshot["desk_summary"] = (
                f"{mkt_cn}盘中实时复核（{verified_ts[11:16]}）已{evict_clause}。"
                f"{pos_clause}当前有效优选 {lead_syms}；"
                f"已脱离买区标的勿新追、被移出标的严禁跟买，严格按最新买区与止损纪律执行。"
            )
    top_inv_syms = [k for k, v in invalidated_map.items() if v.get("from_top_picks")]
    top_dn_syms = [k for k, v in downgraded_map.items() if v.get("from_top_picks")]
    snapshot["live_integrity"] = {
        "status": "VERIFIED",
        "verified_at": verified_ts,
        "is_intraday": bool(sess_info["is_intraday"]),
        "session": sess_info["session"],
        "session_label": sess_info["label_cn"],
        "checked_count": checked_count,
        "invalidated_count": len(invalidated_map),
        "downgraded_count": len(downgraded_map),
        "chase_locked_count": len(chase_locked_map),
        "top_picks_invalidated_count": len(top_inv_syms),
        "top_picks_downgraded_count": len(top_dn_syms),
        "invalidated_symbols": list(invalidated_map.keys()),
        "downgraded_symbols": list(downgraded_map.keys()),
        "chase_locked_symbols": list(chase_locked_map.keys()),
    }

    with _PICKS_LOCK:
        _LIVE_INTEGRITY_CACHE[mkt] = (time.monotonic(), snap_gen, copy.deepcopy(snapshot))
    return snapshot


def _lookup_cached_breaking_headline(
    market: str,
    symbol: str,
    name: str,
    td_news: list[dict[str, Any]],
    now_utc: datetime,
) -> dict[str, Any] | None:
    """Zero-network, zero-LLM lookup of a recent breaking headline (<=12h) for an alerting symbol."""
    sym_u = symbol.upper()
    cache_k = f"{market.upper()}:{sym_u}"
    hit = _NEWS_CACHE.get(cache_k)
    if hit and isinstance(hit[1], dict):
        for it in (hit[1].get("items") or [])[:6]:
            t = str(it.get("title") or "").strip()
            s = str(it.get("summary") or "").strip()
            if not t or not _is_headline_relevant(sym_u, name, t, s):
                continue
            age_m = it.get("age_min")
            if age_m is None and it.get("published_ts"):
                rec, age_m, _ = format_news_recency_tag(it["published_ts"], now_utc=now_utc)
            else:
                rec = str(it.get("recency_tag") or "")
            if age_m is None or float(age_m) <= 720.0:
                return {
                    "title": t[:72],
                    "tag": str(it.get("tag") or "快讯"),
                    "recency_tag": rec or str(it.get("published_at") or ""),
                    "age_min": age_m,
                    "source": str(it.get("publisher") or ""),
                }
    # Cross-check co-located Trading Desk real-time wire (US) at zero cost
    if market.upper() == "US" and td_news:
        for w in td_news:
            t = str(w.get("title") or "")
            s = str(w.get("summary") or "")
            if _is_headline_relevant(sym_u, name, t, s):
                return {
                    "title": t[:72],
                    "tag": str(w.get("tag") or "市场快讯"),
                    "recency_tag": str(w.get("recency_tag") or ""),
                    "age_min": w.get("age_min"),
                    "source": str(w.get("source") or "交易台电报"),
                }
    return None


def _annotate_live_events_and_build_now_pulse(
    market: str,
    snapshot: dict[str, Any] | None,
    *,
    now_utc: datetime | None = None,
    us_futures_override: list[dict[str, Any]] | None = None,
    allow_live_futures: bool = False,
) -> dict[str, Any]:
    """Annotate surfaced picks with live action events (buy-zone / stop-breach / sharp-move + breaking news)
    and synthesize a zero-LLM Now-First live pulse banner for the top of Daily Picks."""
    cur_utc = now_utc or datetime.now(timezone.utc)
    now_cn = cur_utc.astimezone(TZ_CN)
    mkt = market.upper()
    cur_sym = "$" if mkt == "US" else "¥"

    td_brief = load_trading_desk_brief(now_utc=cur_utc) if mkt == "US" else {"available": False, "fresh": False}
    td_live = load_trading_desk_live_quotes(now_utc=cur_utc) if mkt == "US" else {"available": False, "fresh": False, "quotes": {}}
    td_news = load_trading_desk_breaking_news(max_age_hours=8.0, limit=12, now_utc=cur_utc) if mkt == "US" else []

    if mkt == "US":
        us_sess = classify_us_session(cur_utc.astimezone(TZ_ET))
        sess_code = str(us_sess["session"])
        sess_label = str(us_sess["label_cn"])
        is_23h = bool(us_sess.get("is_23h_active"))
        is_pause = bool(us_sess.get("is_daily_pause"))
        is_closed = bool(us_sess.get("is_closed"))
        next_td_str = str(us_sess.get("next_trading_day") or "")
        now_et_str = str(us_sess["now_et"])
    else:
        cn_sess = is_market_live_intraday("CN", now_utc=cur_utc)
        sess_code = str(cn_sess["session"])
        sess_label = str(cn_sess["label_cn"])
        is_23h = False
        is_pause = False
        is_closed = bool(cn_sess.get("is_weekend") or cn_sess.get("is_holiday") or sess_code == "CN_CLOSED")
        next_td_str = get_next_cn_trading_day(now_cn.date(), strict=not is_cn_trading_day(now_cn.date())).isoformat()
        now_et_str = ""

    alerts: list[dict[str, Any]] = []
    seen_alert_syms: set[str] = set()
    buy_zone_hits: list[str] = []
    breach_hits: list[str] = []
    sharp_hits: list[str] = []
    skip_live_alerts = (mkt == "US" and sess_code in {"CLOSED_WEEKEND", "HOLIDAY"}) or (mkt == "CN" and sess_code in {"CN_WEEKEND", "CN_HOLIDAY"})

    if isinstance(snapshot, dict):
        for list_key in ("top_picks", "tech_top_picks", "etf_top_picks", "pullback_watch", "watchlist_snapshot"):
            arr = snapshot.get(list_key)
            if not isinstance(arr, list):
                continue
            for it in arr:
                if not isinstance(it, dict):
                    continue
                if skip_live_alerts:
                    it["live_event"] = None
                    continue
                sym = str(it.get("symbol") or "").upper()
                name = str(it.get("name") or sym)
                tp = it.get("trade_plan") if isinstance(it.get("trade_plan"), dict) else {}
                ind = it.get("indicators") if isinstance(it.get("indicators"), dict) else {}
                eq = it.get("extended_quote") if isinstance(it.get("extended_quote"), dict) else {}
                eg = it.get("extended_guard") if isinstance(it.get("extended_guard"), dict) else {}

                use_ext = bool(mkt == "US" and eq.get("available") and eq.get("price"))
                live_px = float(eq["price"]) if use_ext else float(tp.get("price") or 0.0)
                live_chg = float(eq["chg_pct"]) if (use_ext and eq.get("chg_pct") is not None) else (
                    float(ind["ret_1d_pct"]) if ind.get("ret_1d_pct") is not None else None
                )
                vs_post = float(eq["vs_post_chg_pct"]) if (use_ext and eq.get("vs_post_chg_pct") is not None) else None
                stage_lbl = str(eq.get("session_label") or sess_label) if use_ext else ("盘中" if mkt == "CN" and sess_code not in {"CN_CLOSED", "CN_WEEKEND", "CN_HOLIDAY"} else "最新")

                sl = float(tp.get("stop_loss") or 0.0)
                b_lo = float(tp.get("ideal_buy_low") or 0.0)
                b_hi = float(tp.get("ideal_buy_high") or 0.0)
                brk = float(tp.get("breakout_trigger") or 0.0)
                chase = float(tp.get("chase_limit") or 0.0)
                tier = str(it.get("conviction_tier") or "C")
                act_now = str(it.get("action") or "")
                live_st = str(it.get("live_status") or "")
                is_etf_ev = str(it.get("asset_class") or "equity").lower() == "etf"
                is_lev_ev = bool(it.get("leveraged", False))
                is_cn_20cm_ev = mkt == "CN" and sym.startswith(("300", "301", "688", "689"))
                # Anti-chase caution threshold below hard gate so a +5.3% surging bar NEVER flashes green "In Buy Zone"
                chase_warn_cap = 7.5 if (is_lev_ev or is_cn_20cm_ev) else (3.0 if is_etf_ev else 4.0)
                vetoed = bool(it.get("veto_ice") or tier == "D" or it.get("category") == "avoid")
                in_raw_buy_zone = bool(b_lo > 0 and b_hi > 0 and b_lo <= live_px <= b_hi)
                # Guard against false green buy-zone banner when:
                # 1) already chase-locked / downgraded / non-buy action,
                # 2) single-day surge already >= chase_warn_cap (e.g. +5.3% near +5.5% hard cap), or
                # 3) WAIT_PULLBACK card merely hugging truncated upper buy-zone edge (live_px >= b_hi * 0.996).
                allow_green_buy_zone = bool(
                    not vetoed
                    and in_raw_buy_zone
                    and live_st not in {"OUT_OF_BUY_ZONE", "DOWNGRADED", "INVALIDATED"}
                    and act_now not in {"NO_BUY", "AVOID_EXIT", "HOLD_TRIM"}
                    and (live_chg is None or live_chg < chase_warn_cap)
                    and not (act_now == "WAIT_PULLBACK" and live_px >= b_hi * 0.996)
                )

                ev_obj: dict[str, Any] | None = None
                if (sl > 0 and live_px > 0 and live_px < sl) or eg.get("code") == "EXT_GAP_BELOW_STOP":
                    chg_bit = f" ({live_chg:+.1f}%)" if live_chg is not None else ""
                    ev_obj = {
                        "code": "BREACH_STOP",
                        "tone": "terra",
                        "label": f"⚠ {stage_lbl}破止损",
                        "detail": f"{stage_lbl} {cur_sym}{live_px:.2f}{chg_bit} 已跌破防守位 {cur_sym}{sl:.2f}",
                    }
                elif vs_post is not None and vs_post <= -2.5 and str(eq.get("session") or "") in {"NIGHT_SESSION", "OVERNIGHT"}:
                    ev_obj = {
                        "code": "NIGHT_REVERSAL",
                        "tone": "terra",
                        "label": f"⚡ 夜盘较盘后倒跌 {abs(vs_post):.1f}%",
                        "detail": f"23H夜盘 {cur_sym}{live_px:.2f} 较昨20:00盘后倒跌 {vs_post:+.2f}%，警惕薄量回吐",
                    }
                elif live_chg is not None and live_chg <= -3.0:
                    ev_obj = {
                        "code": "SHARP_DROP",
                        "tone": "terra",
                        "label": f"⚠ {stage_lbl}急跌 {live_chg:+.1f}%",
                        "detail": f"现报 {cur_sym}{live_px:.2f} ({live_chg:+.2f}%)，等止跌确认",
                    }
                elif live_st == "OUT_OF_BUY_ZONE":
                    chg_bit = f" ({live_chg:+.1f}%)" if live_chg is not None else ""
                    orig_sl = float(it.get("snapshot_prev_stop") or sl or 0.0)
                    hold_hint = f"已买守止损 {cur_sym}{orig_sl:.2f} · " if orig_sl > 0 else ""
                    ev_obj = {
                        "code": "OUT_OF_BUY_ZONE",
                        "tone": "ochre",
                        "label": "⚡ 已脱离买区 · 勿新追",
                        "detail": f"{stage_lbl} {cur_sym}{live_px:.2f}{chg_bit} 涨超防追高门控；{hold_hint}未买等回踩 {cur_sym}{b_lo:.2f}~{cur_sym}{b_hi:.2f}",
                    }
                elif (chase > 0 and live_px > chase) or eg.get("code") == "EXT_GAP_CHASE_GUARD":
                    chg_bit = f" ({live_chg:+.1f}%)" if live_chg is not None else ""
                    ev_obj = {
                        "code": "CHASE_OVER",
                        "tone": "ochre",
                        "label": f"⚡ {stage_lbl}超追高线",
                        "detail": f"{stage_lbl} {cur_sym}{live_px:.2f}{chg_bit} 高于追高线 {cur_sym}{chase:.2f}，忌追高",
                    }
                elif allow_green_buy_zone:
                    ev_obj = {
                        "code": "IN_BUY_ZONE",
                        "tone": "sage",
                        "label": "🎯 进入理想买区",
                        "detail": f"{stage_lbl} {cur_sym}{live_px:.2f} 落入买区 {cur_sym}{b_lo:.2f}~{cur_sym}{b_hi:.2f}",
                    }
                elif not vetoed and act_now == "WAIT_PULLBACK" and live_chg is not None and live_chg >= chase_warn_cap and b_lo > 0 and b_hi > 0:
                    ev_obj = {
                        "code": "WAIT_PULLBACK_WARN",
                        "tone": "ochre",
                        "label": f"⏳ 当日已涨 {live_chg:+.1f}% · 等回踩勿追",
                        "detail": f"{stage_lbl} {cur_sym}{live_px:.2f} 接近防追高线，仅回踩 {cur_sym}{b_lo:.2f}~{cur_sym}{b_hi:.2f} 低吸",
                    }
                elif not vetoed and live_st not in {"OUT_OF_BUY_ZONE", "DOWNGRADED", "INVALIDATED"} and act_now not in {"NO_BUY", "AVOID_EXIT", "HOLD_TRIM"} and brk > 0 and live_px >= brk and (chase <= 0 or live_px <= chase) and (live_chg is None or live_chg < chase_warn_cap):
                    ev_obj = {
                        "code": "BREAKOUT_TRY",
                        "tone": "sage",
                        "label": "🚀 试探右侧突破",
                        "detail": f"{stage_lbl} {cur_sym}{live_px:.2f} 站上突破位 {cur_sym}{brk:.2f}",
                    }
                elif live_chg is not None and live_chg >= 3.0:
                    ev_obj = {
                        "code": "SHARP_UP",
                        "tone": "ochre",
                        "label": f"⚡ {stage_lbl}异动 {live_chg:+.1f}%",
                        "detail": f"{stage_lbl}拉升 {live_chg:+.2f}% 至 {cur_sym}{live_px:.2f}",
                    }

                if ev_obj is not None:
                    if ev_obj["code"] in {"BREACH_STOP", "NIGHT_REVERSAL", "SHARP_DROP", "CHASE_OVER", "SHARP_UP"}:
                        bh = _lookup_cached_breaking_headline(mkt, sym, name, td_news, cur_utc)
                        if bh is not None:
                            ev_obj["breaking_headline"] = bh
                    it["live_event"] = ev_obj
                    if list_key == "top_picks" and sym not in seen_alert_syms:
                        seen_alert_syms.add(sym)
                        alerts.append(
                            {
                                "symbol": sym,
                                "name": name,
                                **ev_obj,
                            }
                        )
                        if ev_obj["code"] in {"BREACH_STOP", "NIGHT_REVERSAL"}:
                            breach_hits.append(f"{sym}({ev_obj['label']})")
                        elif ev_obj["code"] == "IN_BUY_ZONE":
                            buy_zone_hits.append(sym)
                        elif ev_obj["code"] in {"SHARP_DROP", "SHARP_UP", "CHASE_OVER"}:
                            sharp_hits.append(f"{sym}({ev_obj['label']})")
                else:
                    it["live_event"] = None

    # Build deterministic live tape line (futures + Asia/EU chips + session rotation)
    tape_bits: list[str] = []
    if mkt == "US":
        from backend.extended_session import is_cme_futures_open

        cme_live = is_cme_futures_open(cur_utc)
        fut_prefix = "" if cme_live else "上日收盘："
        if td_live.get("fresh") and isinstance(td_live.get("quotes"), dict):
            qmap = td_live["quotes"]
            fut_parts = []
            for fsym, flbl in (("NQ=F", "纳指期指"), ("ES=F", "标普期指")):
                fq = qmap.get(fsym)
                if isinstance(fq, dict) and fq.get("chg") is not None:
                    fut_parts.append(f"{flbl} {float(fq['chg']):+.2f}%")
            if fut_parts:
                tape_bits.append(fut_prefix + " / ".join(fut_parts))
            if not skip_live_alerts:
                ov_parts = []
                for osym, olbl in (("2330.TW", "台积电台股"), ("000660.KS", "SK海力士"), ("ASML.AS", "阿斯麦")):
                    oq = qmap.get(osym)
                    if isinstance(oq, dict) and oq.get("chg") is not None:
                        ov_parts.append(f"{olbl} {float(oq['chg']):+.2f}%")
                if ov_parts:
                    tape_bits.append("亚欧映射 " + " · ".join(ov_parts))
        elif cme_live and (us_futures_override is not None or allow_live_futures):
            try:
                futs = us_futures_override if us_futures_override is not None else fetch_us_futures_overnight(force=False)
                fut_parts = [f"{f['label']} {float(f['chg_pct']):+.2f}%" for f in futs if f.get("status") == "OK" and f.get("chg_pct") is not None]
                if fut_parts:
                    tape_bits.append(" / ".join(fut_parts))
            except Exception:
                pass
    rot = (snapshot or {}).get("session_rotation") if isinstance(snapshot, dict) else None
    if not skip_live_alerts and isinstance(rot, dict) and rot.get("active") and (rot.get("themes") or []):
        t0 = rot["themes"][0]
        tape_bits.append(
            f"{rot.get('session_label') or '当场'}领涨「{t0['name']}」{float(t0['change']):+.1f}% (超额{float(t0['excess']):+.1f}pp)"
        )

    # Compose Now-First concise summary (never echoes stale yesterday post-market as current!)
    sum_parts: list[str] = []
    if is_pause:
        sum_parts.append("美股正处于 23/5 日度清算暂停（20:00–21:00 ET），21:00 ET 自动切入 23H 夜盘实时交易")
    if breach_hits:
        sum_parts.append(f"防守告警：{'、'.join(breach_hits[:3])}，暂勿盲目跟买")
    if buy_zone_hits:
        sum_parts.append(f"进入理想买区：{'、'.join(buy_zone_hits[:4])}，可对照挂单纪律评估")
    if sharp_hits:
        sum_parts.append(f"盘面显著异动：{'、'.join(sharp_hits[:3])}")
    if not sum_parts:
        if skip_live_alerts:
            next_bit = f"，下一交易日 {next_td_str}" if next_td_str else ""
            sum_parts.append(f"当前为{sess_label}（非交易日不开盘），页面沿用最近有效交易日基准推票{next_bit}")
        elif mkt == "US" and sess_code in {"NIGHT_SESSION", "OVERNIGHT"}:
            sum_parts.append("23H 夜盘实时跟踪中（流动性偏薄，主榜骨架防抖锁定，盯防守位与 04:00 ET 盘前承接）")
        elif mkt == "US" and sess_code == "PRE_MARKET":
            sum_parts.append("美股盘前实时跟踪中，基准推票均未触发破位警报，关注开盘量能确认")
        elif mkt == "CN" and sess_code in {"CN_AM", "CN_LUNCH", "CN_PM"}:
            sum_parts.append("A 股盘中实时复核中，主榜骨架锁定防洗牌，新发现强票可点「扫描盘中异动」查看")
        else:
            sum_parts.append(f"当前时段 {sess_label}，基准推票池暂无新增破位警报")

    return {
        "market": mkt,
        "session": sess_code,
        "session_label": sess_label,
        "is_23h_active": is_23h,
        "is_daily_pause": is_pause,
        "is_closed": is_closed,
        "next_trading_day": next_td_str,
        "now_cn": now_cn.strftime("%m-%d %H:%M UTC+8"),
        "now_et": now_et_str,
        "tape_line": " | ".join(tape_bits),
        "summary": "；".join(sum_parts) + "。",
        "alerts": alerts[:8],
        "buy_zone_count": len(buy_zone_hits),
        "breach_count": len(breach_hits),
        "trading_desk_shared": (
            {
                "fresh": bool(td_brief.get("fresh")),
                "usable": bool(td_brief.get("usable", td_brief.get("fresh"))),
                "freshness_tier": str(td_brief.get("freshness_tier") or ("LIVE" if td_brief.get("fresh") else "RECENT")),
                "badge": td_brief.get("badge"),
                "headline": td_brief.get("headline"),
                "plain_guide": td_brief.get("plain_guide"),
                "stance": td_brief.get("stance"),
                "regime": td_brief.get("regime"),
                "next_gate": td_brief.get("next_gate"),
                "market_brief": td_brief.get("market_brief"),
                "updated_at": td_brief.get("updated_at"),
                "synced_at_cn": td_brief.get("synced_at_cn"),
                "age_min": td_brief.get("age_min"),
                "source_kind": td_brief.get("source_kind") or "disk",
                "source_label": td_brief.get("source_label"),
            }
            if (
                mkt == "US"
                and (td_brief.get("usable") or td_brief.get("fresh"))
                and (td_brief.get("plain_guide") or td_brief.get("headline"))
            )
            else None
        ),
        "breaking_wires": td_news[:3] if mkt == "US" else [],
    }


def _load_fresh_radar(market: str, now_cn: datetime | None = None) -> dict[str, Any] | None:
    """Load latest non-destructive intraday radar scan if generated within the last 18 hours."""
    mkt = market.upper()
    path = PICKS_DIR / f"radar_{mkt}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        cur = now_cn or datetime.now(TZ_CN)
        raw_ts = str(data.get("scanned_at") or "")
        m = re.match(r"^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})", raw_ts)
        if m:
            dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CN)
            if (cur - dt).total_seconds() > 18 * 3600:
                return None
        return data
    except Exception:
        return None


def _parse_cn_generated_at(raw: str) -> datetime | None:
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[T\s]+(\d{2}:\d{2}:\d{2})", str(raw or "").strip())
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CN)
    except ValueError:
        return None


def normalize_scheduled_trigger(raw_trigger: str, slot_hhmm: str | None = None) -> tuple[str, str | None]:
    """Normalize CLI/WinTask trigger tags (e.g. 'win_task_1450' -> 'schedule:14:50') and extract slot HH:MM."""
    raw = str(raw_trigger or "").strip()
    slot = str(slot_hhmm or "").strip() or None
    if slot:
        m_s = re.match(r"^(\d{1,2}):(\d{2})$", slot)
        slot = f"{int(m_s.group(1)):02d}:{int(m_s.group(2)):02d}" if m_s else None

    if not slot:
        m_colon = re.match(r"^(?:schedule|catchup):(\d{1,2}):(\d{2})$", raw, re.IGNORECASE)
        m_win = re.match(r"^win_task_(\d{2})(\d{2})$", raw, re.IGNORECASE)
        if m_colon:
            slot = f"{int(m_colon.group(1)):02d}:{int(m_colon.group(2)):02d}"
        elif m_win:
            hh, mm = int(m_win.group(1)), int(m_win.group(2))
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                slot = f"{hh:02d}:{mm:02d}"

    low = raw.lower()
    if slot and (low.startswith("win_task_") or low in {"", "task_scheduler", "schedule", "cron"}):
        return f"schedule:{slot}", slot
    return (raw or "task_scheduler"), slot


def _load_scheduler_state() -> dict[str, Any]:
    with _PICKS_LOCK:
        if not SCHEDULER_STATE_PATH.exists():
            return {"fired_slots": [], "slots": {}}
        try:
            data = json.loads(SCHEDULER_STATE_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {"fired_slots": [], "slots": {}}
            fired_list = [str(x) for x in (data.get("fired_slots") or []) if x]
            slots_map = data.get("slots") if isinstance(data.get("slots"), dict) else {}
            clean_slots: dict[str, dict[str, Any]] = {}
            for k, v in slots_map.items():
                if isinstance(v, dict):
                    clean_slots[str(k)] = dict(v)
            for k in fired_list:
                if k not in clean_slots:
                    clean_slots[k] = {
                        "status": "succeeded",
                        "attempts": 1,
                        "artifact": None,
                        "last_error": "",
                    }
            return {"fired_slots": fired_list, "slots": clean_slots}
        except Exception:
            return {"fired_slots": [], "slots": {}}


def _save_scheduler_state(state: dict[str, Any], now: datetime | None = None) -> None:
    with _PICKS_LOCK:
        slots_map = dict(state.get("slots") or {})
        kept_keys = sorted(slots_map.keys(), key=_slot_sort_key)[-80:]
        trimmed_slots = {k: slots_map[k] for k in kept_keys}
        succeeded_slots = sorted(
            (
                k for k, info in trimmed_slots.items()
                if isinstance(info, dict) and info.get("status") == "succeeded"
            ),
            key=_slot_sort_key,
        )[-60:]
        ts_now = (now or datetime.now(TZ_CN)).isoformat(timespec="seconds")
        payload = {
            "fired_slots": succeeded_slots,
            "slots": trimmed_slots,
            "updated_at": ts_now,
        }
        _atomic_write_text(
            SCHEDULER_STATE_PATH,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )


def is_scheduled_slot_succeeded(market: str, slot_hhmm: str, *, date_str: str | None = None, now_cn: datetime | None = None) -> bool:
    """Check whether a market's Beijing-date scheduled slot has already succeeded (idempotency guard)."""
    mkt = market.upper()
    now = now_cn or datetime.now(TZ_CN)
    d_str = date_str or now.strftime("%Y-%m-%d")
    slot_key = f"{mkt}:{d_str}:{slot_hhmm}"
    st = _load_scheduler_state()
    rec = (st.get("slots") or {}).get(slot_key)
    return isinstance(rec, dict) and rec.get("status") == "succeeded"


def record_scheduled_slot_result(
    market: str,
    slot_hhmm: str,
    *,
    status: str,
    date_str: str | None = None,
    artifact: str | None = None,
    generated_at: str | None = None,
    last_error: str = "",
    started_at: str | None = None,
    max_retries: int = 3,
    now_cn: datetime | None = None,
) -> str:
    """Record a scheduled slot execution state into scheduler_state.json (shared by daemon & CLI/WinTask)."""
    mkt = market.upper()
    now = now_cn or datetime.now(TZ_CN)
    d_str = date_str or now.strftime("%Y-%m-%d")
    slot_key = f"{mkt}:{d_str}:{slot_hhmm}"
    now_iso = now.isoformat(timespec="seconds")
    with _PICKS_LOCK:
        state = _load_scheduler_state()
        slots = state["slots"]
        prev = dict(slots.get(slot_key) or {})
        prev_attempts = int(prev.get("attempts") or 0)
        attempts = prev_attempts + 1 if status == "running" else max(1, prev_attempts)
        slots[slot_key] = {
            "status": status,
            "attempts": attempts,
            "max_retries": max_retries,
            "started_at": started_at or prev.get("started_at") or now_iso,
            "finished_at": None if status == "running" else now_iso,
            "last_error": str(last_error or ""),
            "artifact": artifact if artifact is not None else prev.get("artifact"),
            "generated_at": generated_at if generated_at is not None else prev.get("generated_at"),
        }
        _save_scheduler_state(state, now=now)
    return slot_key


def _format_benchmark_trigger_cn(snap_trigger: str) -> str:
    raw = str(snap_trigger or "").strip()
    if not raw:
        return "基准"
    low = raw.lower()
    if low.startswith("schedule:"):
        slot = raw.split(":", 1)[1].strip()
        return f"定时 {slot}" if slot else "定时更新"
    if low.startswith("catchup:"):
        slot = raw.split(":", 1)[1].strip()
        return f"补跑 {slot}" if slot else "自动补跑"
    m_wt = re.match(r"^win_task_(\d{2})(\d{2})$", low)
    if m_wt:
        return f"定时 {m_wt.group(1)}:{m_wt.group(2)}"
    if low == "task_scheduler":
        return "定时任务"
    if low in {"manual", "manual_rebalance", "rebalance", "api_manual"} or "rebalance" in low or "manual" in low:
        return "手动重算"
    if "radar" in low:
        return "盘中异动"
    if any(
        k in low
        for k in ("verify", "audit", "calib", "check", "test", "smoke", "hotfix", "cli", "script", "init", "seed")
    ):
        return "手动校准"
    if re.search(r"[\u4e00-\u9fff]", raw) and not re.search(r"[A-Za-z0-9]_[A-Za-z0-9]", raw):
        return raw
    if re.search(r"[A-Za-z]", raw):
        return "手动校准"
    return raw


def get_schedule_audit_status(
    market: str,
    cfg: dict[str, Any],
    snapshot: dict[str, Any] | None,
    now_cn: datetime | None = None,
) -> dict[str, Any]:
    """Provide honest benchmark freshness & today's scheduled slot execution audit (never masks stale picks)."""
    mkt = market.upper()
    now = now_cn or datetime.now(TZ_CN)
    slots_cfg = sorted(cfg.get("us_times" if mkt == "US" else "cn_times") or [])
    state_slots: dict[str, Any] = _load_scheduler_state().get("slots") or {}
    weekdays_only = bool(cfg.get("weekdays_only", True))

    def _build_day_slots(base_d: Any) -> tuple[list[tuple[datetime, dict[str, Any]]], bool]:
        d_str = base_d.isoformat()
        rows: list[tuple[datetime, dict[str, Any]]] = []
        any_trading = False
        for hhmm in slots_cfg:
            hh, mm = map(int, hhmm.split(":"))
            slot_dt = datetime(base_d.year, base_d.month, base_d.day, hh, mm, tzinfo=TZ_CN)
            slot_trading = (
                (is_us_trading_day(slot_dt.astimezone(TZ_ET).date()) if mkt == "US" else is_cn_trading_day(base_d))
                if weekdays_only
                else True
            )
            if slot_trading:
                any_trading = True
            slot_key = f"{mkt}:{d_str}:{hhmm}"
            rec = state_slots.get(slot_key) if isinstance(state_slots.get(slot_key), dict) else {}
            st = str(rec.get("status") or "")
            if not slot_trading:
                eff_st = "holiday_skip"
            elif st in {"succeeded", "running", "failed"}:
                eff_st = st
            elif now >= slot_dt:
                eff_st = "missed"
            else:
                eff_st = "pending"
            rows.append(
                (
                    slot_dt,
                    {
                        "slot": hhmm,
                        "status": eff_st,
                        "finished_at": rec.get("finished_at"),
                        "artifact": rec.get("artifact"),
                        "last_error": rec.get("last_error") or "",
                    },
                )
            )
        return rows, any_trading

    audit_date = now.date()
    slot_pairs, any_trading_today = _build_day_slots(audit_date)
    # Overnight US session guard (e.g., Sat 01:00 UTC+8 is Fri 12:00 ET regular US session):
    # if today's Beijing-date US slots are all holiday/weekend skips while yesterday evening's US slots were live,
    # surface that active US session's slot audit instead of misleadingly showing 'holiday_skip'.
    if mkt == "US" and weekdays_only and not any_trading_today and now.hour < 8:
        prev_pairs, prev_trading = _build_day_slots(now.date() - timedelta(days=1))
        if prev_trading:
            audit_date = now.date() - timedelta(days=1)
            slot_pairs = prev_pairs
            any_trading_today = True

    today_str = audit_date.isoformat()
    is_trading_today = any_trading_today if slots_cfg else (
        (is_us_trading_day(now.astimezone(TZ_ET).date()) if mkt == "US" else is_cn_trading_day(now.date()))
        if weekdays_only
        else True
    )

    # If a later slot on the same session already succeeded (e.g. catch-up ran 23:15 directly),
    # mark earlier unfired 'missed' slots as 'superseded' so UI doesn't show false missed alarms.
    later_succeeded = False
    for _sdt, item in reversed(slot_pairs):
        if item["status"] == "succeeded":
            later_succeeded = True
        elif item["status"] == "missed" and later_succeeded:
            item["status"] = "superseded"

    today_slots = [item for _, item in slot_pairs]
    snap_gen = str((snapshot or {}).get("generated_at") or "")
    snap_date = str((snapshot or {}).get("date") or snap_gen[:10])
    snap_trigger = str((snapshot or {}).get("trigger") or "")
    trigger_cn = _format_benchmark_trigger_cn(snap_trigger)
    snap_gen_dt = _parse_cn_generated_at(snap_gen)

    # Determine whether the currently displayed benchmark is genuinely up-to-date for today's due slots
    due_pairs = [(sdt, item) for sdt, item in slot_pairs if item["status"] in {"succeeded", "missed", "failed", "running"}]
    latest_due_pair = due_pairs[-1] if due_pairs else None
    is_today_fresh = True
    stale_warning = ""
    if not snapshot:
        is_today_fresh = False
        stale_warning = "暂无推票基准快照，请等待定时生成或点击「重算今日基准」。"
    elif is_trading_today and latest_due_pair is not None:
        latest_due_dt, latest_rec = latest_due_pair
        latest_due_slot = latest_rec["slot"]
        if snap_gen_dt is not None:
            # Allow up to 3 minutes early pre-heated completion (e.g. 14:44:25 counts as fresh for 14:45 slot)
            is_fresh_by_time = snap_gen_dt >= (latest_due_dt - timedelta(minutes=3))
        else:
            snap_hm = snap_gen[11:16] if len(snap_gen) >= 16 else ""
            is_fresh_by_time = (snap_date == today_str) and (not snap_hm or snap_hm >= latest_due_slot)
        if not is_fresh_by_time:
            is_today_fresh = False
            if latest_rec["status"] == "running":
                stale_warning = f"今日 {latest_due_slot} 自动推票正在后台生成中，当前暂展示上期基准（{snap_gen[5:16]}）。"
            elif latest_rec["status"] == "failed":
                stale_warning = f"今日 {latest_due_slot} 自动推票执行失败（将自动重试），当前展示上期基准（{snap_gen[5:16]}）。"
            else:
                stale_warning = f"今日 {latest_due_slot} 自动推票尚未入库（后台将在补跑窗口自动补齐），当前展示上期基准（{snap_gen[5:16]}）。"

    return {
        "market": mkt,
        "today_cn": today_str,
        "is_trading_today": is_trading_today,
        "benchmark_generated_at": snap_gen,
        "benchmark_date": snap_date,
        "benchmark_trigger": snap_trigger,
        "benchmark_trigger_cn": trigger_cn,
        "benchmark_is_today_fresh": is_today_fresh,
        "stale_warning": stale_warning,
        "today_slots": today_slots,
    }


_BG_REFRESH_LOCK = threading.Lock()
_BG_REFRESH_EXEC_LOCK = threading.Lock()
_BG_REFRESH_INFLIGHT: dict[str, bool] = {"US": False, "CN": False}
_BG_REFRESH_LAST_MONO: dict[str, float] = {"US": 0.0, "CN": 0.0}
_BG_REFRESH_COOLDOWN_SEC: float = 90.0


def _apply_us_live_pulse_overlay(
    snapshot: dict[str, Any],
    us_live_pulse: dict[str, Any] | None,
) -> list[dict[str, Any]] | None:
    us_futures_prefetched: list[dict[str, Any]] | None = None
    if isinstance(us_live_pulse, dict) and us_live_pulse.get("ok"):
        if isinstance(us_live_pulse.get("regime"), dict):
            live_reg = copy.deepcopy(us_live_pulse["regime"])
            old_det = (snapshot.get("regime") or {}).get("details") or {}
            new_det = live_reg.setdefault("details", {})
            if "dm_crash_switch" not in new_det and "dm_crash_switch" in old_det:
                new_det["dm_crash_switch"] = old_det["dm_crash_switch"]
            snapshot["regime"] = live_reg
        live_rot = us_live_pulse.get("session_rotation")
        if isinstance(live_rot, dict) and live_rot.get("source") != "TEST_BYPASS" and (live_rot.get("active") or not snapshot.get("session_rotation")):
            snapshot["session_rotation"] = copy.deepcopy(live_rot)
            if isinstance(snapshot.get("mainlines"), list):
                apply_session_rotation_to_mainlines(snapshot["mainlines"], snapshot["session_rotation"], adjust_score=False)
        mt = us_live_pulse.get("macro_tape") if isinstance(us_live_pulse.get("macro_tape"), dict) else {}
        if mt.get("futures"):
            us_futures_prefetched = [
                {**f, "status": "OK"} for f in mt["futures"] if isinstance(f, dict)
            ]
    return us_futures_prefetched


def _apply_cn_live_pulse_overlay(
    snapshot: dict[str, Any],
    cn_live_pulse: dict[str, Any] | None,
) -> None:
    if isinstance(cn_live_pulse, dict) and cn_live_pulse.get("ok"):
        if isinstance(cn_live_pulse.get("cn_weather"), dict):
            snapshot["cn_weather"] = copy.deepcopy(cn_live_pulse["cn_weather"])
        if isinstance(cn_live_pulse.get("regime"), dict):
            live_reg = copy.deepcopy(cn_live_pulse["regime"])
            old_det = (snapshot.get("regime") or {}).get("details") or {}
            new_det = live_reg.setdefault("details", {})
            if "dm_crash_switch" not in new_det and "dm_crash_switch" in old_det:
                new_det["dm_crash_switch"] = old_det["dm_crash_switch"]
            snapshot["regime"] = live_reg
        if isinstance(cn_live_pulse.get("session_rotation"), dict) and cn_live_pulse["session_rotation"].get("active"):
            snapshot["session_rotation"] = copy.deepcopy(cn_live_pulse["session_rotation"])
            if isinstance(snapshot.get("mainlines"), list):
                apply_session_rotation_to_mainlines(snapshot["mainlines"], snapshot["session_rotation"], adjust_score=False)


def _trigger_picks_bg_refresh_async(mkt: str, snapshot: dict[str, Any]) -> None:
    """Kick off a single serialized, warm-only background refresh so default GET /api/picks never blocks or floods GIL/RAM."""
    if os.environ.get("SCOUT_DISABLE_BG_REFRESH") == "1":
        return
    # Never bypass server.py staggered startup warmups with concurrent cold CSV universe loads
    try:
        cache = get_us_universe_cache() if mkt == "US" else get_cn_universe_cache()
        if not cache.is_warm():
            return
    except Exception:
        return
    now_m = time.monotonic()
    with _BG_REFRESH_LOCK:
        if _BG_REFRESH_INFLIGHT.get(mkt):
            return
        if (now_m - _BG_REFRESH_LAST_MONO.get(mkt, 0.0)) < _BG_REFRESH_COOLDOWN_SEC:
            return
        _BG_REFRESH_INFLIGHT[mkt] = True
        _BG_REFRESH_LAST_MONO[mkt] = now_m

    snap_copy = copy.deepcopy(snapshot)

    def _worker() -> None:
        acquired = _BG_REFRESH_EXEC_LOCK.acquire(blocking=False)
        try:
            if not acquired:
                return
            if mkt == "US":
                try:
                    refresh_us_live_pulse(force=False)
                except Exception:
                    pass
                try:
                    refresh_snapshot_extended_quotes(snap_copy, force=False)
                except Exception:
                    pass
            else:
                try:
                    refresh_cn_live_pulse(force=False)
                except Exception:
                    pass
            try:
                refresh_snapshot_live_integrity(snap_copy, force=False)
            except Exception:
                pass
        finally:
            if acquired:
                _BG_REFRESH_EXEC_LOCK.release()
            with _BG_REFRESH_LOCK:
                _BG_REFRESH_INFLIGHT[mkt] = False

    threading.Thread(
        target=_worker,
        name=f"PicksBgRefresh-{mkt}",
        daemon=True,
    ).start()


def _is_legacy_pre_phase3a_snapshot(snapshot: dict[str, Any] | None, market: str = "US") -> bool:
    """Detect snapshots persisted prior to Phase 3A/3B schema (missing asset track / OSR / critique audit fields)."""
    if not isinstance(snapshot, dict):
        return False
    if snapshot.get("schema_version") in {"phase3c", "phase3b", "phase3a"}:
        return False
    for lk in ("top_picks", "etf_top_picks", "pullback_watch"):
        arr = snapshot.get(lk)
        if not isinstance(arr, list) or not arr:
            continue
        for it in arr:
            if not isinstance(it, dict) or not it.get("symbol"):
                continue
            if "is_etf" not in it or "osr" not in it or "critique_passed" not in it:
                return True
    return snapshot.get("schema_version") not in {"phase3c", "phase3b", "phase3a", "phase3a_upgraded"}


def _upgrade_legacy_snapshot_in_place(snapshot: dict[str, Any], market: str) -> bool:
    """ deterministically backfill Phase 3A fields onto legacy cached cards and flag if seat routing needs rebalance."""
    mkt = str(market or snapshot.get("market") or "US").upper()
    list_keys = (
        "top_picks",
        "etf_top_picks",
        "tech_top_picks",
        "pullback_watch",
        "tech_pullback_watch",
        "etf_pullback_watch",
        "watchlist_snapshot",
        "risk_warnings",
        "bottom_ignition_picks",
    )
    ohlcv_memo: dict[str, pd.DataFrame | None] = {}

    def _get_local_df(sym_s: str) -> pd.DataFrame | None:
        if sym_s in ohlcv_memo:
            return ohlcv_memo[sym_s]
        df_res: pd.DataFrame | None = None
        try:
            df_loc = _read_local_ohlcv(mkt, sym_s)
            if isinstance(df_loc, pd.DataFrame) and not df_loc.empty:
                df_res = df_loc
        except Exception:
            df_res = None
        ohlcv_memo[sym_s] = df_res
        return df_res

    for lk in list_keys:
        arr = snapshot.get(lk)
        if not isinstance(arr, list):
            continue
        for it in arr:
            if not isinstance(it, dict) or not it.get("symbol"):
                continue
            sym = str(it.get("symbol") or "").strip().upper()
            track = classify_asset_track(sym, mkt, it)
            is_etf_flag = bool(track["is_etf"])
            it["is_etf"] = is_etf_flag
            it["is_intraday_t0"] = bool(track["is_intraday_t0"])
            it["etf_settlement_label"] = str(track["etf_settlement_label"] or "")
            it["settlement_cycle"] = str(track["settlement_cycle"] or "")
            it["asset_track"] = str(track["asset_track"] or ("ETF" if is_etf_flag else "EQUITY"))
            if is_etf_flag:
                it["asset_class"] = "etf"
            df_ohlcv = None if is_etf_flag else _get_local_df(sym)
            if "critique_passed" not in it or "osr" not in it:
                it.update(apply_self_critique_gate(it, ohlcv_df=df_ohlcv, market=mkt))

    top_arr = [x for x in (snapshot.get("top_picks") or []) if isinstance(x, dict) and x.get("symbol")]
    etf_in_top = sum(1 for x in top_arr if x.get("is_etf"))
    vetoed_in_top = sum(1 for x in top_arr if x.get("critique_passed") is False)
    needs_rebalance = bool(etf_in_top > 2 or vetoed_in_top > 0)
    snapshot["schema_version"] = "phase3a_upgraded"
    snapshot["legacy_schema_needs_rebalance"] = needs_rebalance
    return needs_rebalance


def get_picks_payload(
    market: str = "US",
    date_str: str | None = None,
    *,
    refresh_ext: bool = False,
) -> dict[str, Any]:
    mkt = market.upper()
    if mkt not in {"US", "CN"}:
        mkt = "US"
    cfg = load_schedule_config()
    dates = list_history_dates(mkt)

    target_file = (
        PICKS_DIR / f"{mkt}_{date_str}.json"
        if date_str
        else PICKS_DIR / f"latest_{mkt}.json"
    )
    snapshot = None
    if target_file.exists():
        try:
            snapshot = json.loads(target_file.read_text(encoding="utf-8"))
        except Exception:
            snapshot = None

    cn_live_pulse: dict[str, Any] | None = None
    us_live_pulse: dict[str, Any] | None = None
    us_futures_prefetched: list[dict[str, Any]] | None = None
    if isinstance(snapshot, dict) and _is_legacy_pre_phase3a_snapshot(snapshot, mkt):
        _upgrade_legacy_snapshot_in_place(snapshot, mkt)
        if date_str is None and refresh_ext:
            try:
                with _PICKS_LOCK:
                    _atomic_write_text(
                        PICKS_DIR / f"latest_{mkt}.json",
                        json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False),
                    )
                    _LIVE_INTEGRITY_CACHE.pop(mkt, None)
            except Exception:
                pass
    if date_str is None and isinstance(snapshot, dict):
        if mkt == "US":
            # Backfill prior-trading-day US incumbent_tracking on legacy snapshots (network spot fetch only when refresh_ext=True)
            if not snapshot.get("incumbent_tracking"):
                try:
                    snap_d_s = str(snapshot.get("date") or "")[:10]
                    if snap_d_s:
                        prev_us_d = _load_previous_official_snapshot("US", before_date=snap_d_s)
                        prev_top_us = [
                            x for x in ((prev_us_d or {}).get("top_picks") or [])
                            if isinstance(x, dict) and x.get("symbol")
                        ]
                        if prev_top_us:
                            p_dt_s = str((prev_us_d or {}).get("date") or "")[:10]
                            p_gen_s = str((prev_us_d or {}).get("generated_at") or "")
                            cur_top_map = {
                                str(x["symbol"]).upper(): x
                                for x in (snapshot.get("top_picks") or [])
                                if isinstance(x, dict) and x.get("symbol")
                            }
                            cur_any_map: dict[str, dict[str, Any]] = {}
                            for lk in ("top_picks", "pullback_watch", "watchlist_snapshot", "risk_warnings", "tech_top_picks", "etf_top_picks"):
                                for x in (snapshot.get(lk) or []):
                                    if isinstance(x, dict) and x.get("symbol"):
                                        cur_any_map.setdefault(str(x["symbol"]).upper(), x)
                            evicted_map = {
                                str(e["symbol"]).upper(): str(e.get("reason") or "触发风控移出")
                                for e in ((snapshot.get("anchor_stability") or {}).get("risk_evicted") or [])
                                if isinstance(e, dict) and e.get("symbol")
                            }
                            risk_syms = {
                                str(x["symbol"]).upper()
                                for x in (snapshot.get("risk_warnings") or [])
                                if isinstance(x, dict) and x.get("symbol")
                            }
                            inc_syms = [str(p["symbol"]).upper() for p in prev_top_us]
                            inc_spots = get_us_universe_cache().get_spot_map_snapshot()
                            missing_inc = [s for s in inc_syms if s not in inc_spots]
                            if missing_inc and refresh_ext:
                                try:
                                    from backend.us_realtime_engine import fetch_us_spot_batch

                                    inc_spots.update(fetch_us_spot_batch(missing_inc, chunk_size=30, max_workers=2))
                                except Exception:
                                    pass

                            backfilled_rows: list[dict[str, Any]] = []
                            for p in prev_top_us:
                                sym_u = str(p["symbol"]).upper()
                                prev_px = float((p.get("trade_plan") or {}).get("price") or 0.0)
                                prev_stop = float((p.get("trade_plan") or {}).get("stop_loss") or 0.0)
                                sp = inc_spots.get(sym_u) or {}
                                cur_item = cur_any_map.get(sym_u)
                                cur_px = float(sp.get("close") or sp.get("price") or 0.0)
                                if cur_px <= 0 and cur_item:
                                    cur_px = float((cur_item.get("trade_plan") or {}).get("price") or 0.0)
                                if cur_px <= 0:
                                    cur_px = prev_px
                                chg_s = round((cur_px / prev_px - 1.0) * 100.0, 2) if (prev_px > 0 and cur_px > 0) else None
                                cur_tier = (cur_item or p).get("conviction_tier")
                                cur_score = (cur_item or p).get("conviction_score")

                                new_sl_bf = float(((cur_top_map.get(sym_u) or {}).get("trade_plan") or {}).get("stop_loss") or prev_stop)
                                bl_bf = bool(((cur_item or {}).get("veto") or {}).get("blacklist_veto")) if isinstance(cur_item, dict) else False
                                dec_bf = evaluate_holding_lifecycle_state(
                                    market="US",
                                    symbol=sym_u,
                                    scope="INCUMBENT",
                                    current_price=cur_px,
                                    stop_loss=prev_stop,
                                    new_stop_loss=new_sl_bf,
                                    asset_class=str((cur_item or p).get("asset_class") or "equity"),
                                    conviction_tier=str(cur_tier or ("B" if sym_u in cur_top_map else "C")),
                                    conviction_score=cur_score,
                                    net_rr=1.2 if sym_u in cur_top_map else 0.9,
                                    blacklist_veto=bl_bf,
                                    reason_hint=evicted_map.get(sym_u) or "已轮出今日前排",
                                    trade_date=snap_d_s,
                                    persist_state=False,
                                )
                                st_code = dec_bf.status
                                st_cn = dec_bf.status_cn
                                note_s = dec_bf.note
                                backfilled_rows.append(
                                    {
                                        "symbol": sym_u,
                                        "name": (cur_item or p).get("name") or sym_u,
                                        "asset_class": (cur_item or p).get("asset_class") or "equity",
                                        "cluster": (cur_item or p).get("cluster") or "",
                                        "prev_date": p_dt_s,
                                        "prev_generated_at": p_gen_s,
                                        "prev_price": round(prev_px, 3) if prev_px > 0 else None,
                                        "prev_stop": round(prev_stop, 3) if prev_stop > 0 else None,
                                        "current_price": round(cur_px, 3) if cur_px > 0 else None,
                                        "chg_since_prev_pct": chg_s,
                                        "conviction_tier": cur_tier,
                                        "conviction_score": cur_score,
                                        "status": st_code,
                                        "status_cn": st_cn,
                                        "note": note_s,
                                    }
                                )
                            snapshot["incumbent_tracking"] = backfilled_rows
                            snapshot["incumbent_source_date"] = p_dt_s or None
                            snapshot["incumbent_source_generated_at"] = p_gen_s or None
                except Exception:
                    pass

            if refresh_ext:
                # Explicit ?refresh=1: bounded synchronous US L1 pulse + extended quotes
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="picks_us_live") as pool:
                    fut_pulse = pool.submit(refresh_us_live_pulse, force=True)
                    fut_ext = pool.submit(refresh_snapshot_extended_quotes, snapshot, force=True)
                    try:
                        us_live_pulse = fut_pulse.result(timeout=8.5)
                    except Exception:
                        us_live_pulse = get_cached_us_live_pulse()
                    us_futures_prefetched = _apply_us_live_pulse_overlay(snapshot, us_live_pulse)
                    try:
                        fut_ext.result(timeout=8.5)
                    except Exception:
                        pass
            else:
                # Default GET /api/picks (Contract C-04): fast cache-only read (<300ms), refresh asynchronously!
                us_live_pulse = get_cached_us_live_pulse()
                us_futures_prefetched = _apply_us_live_pulse_overlay(snapshot, us_live_pulse)
        elif mkt == "CN":
            if refresh_ext:
                try:
                    cn_live_pulse = refresh_cn_live_pulse(force=True)
                except Exception:
                    cn_live_pulse = get_cached_cn_live_pulse()
                _apply_cn_live_pulse_overlay(snapshot, cn_live_pulse)
            else:
                # Default GET /api/picks (Contract C-04): fast cache-only read (<300ms), refresh asynchronously!
                cn_live_pulse = get_cached_cn_live_pulse()
                _apply_cn_live_pulse_overlay(snapshot, cn_live_pulse)

        # Backfill same-day earlier official picks (pure local disk read)
        if (
            not snapshot.get("intraday_prior_picks")
            and str(snapshot.get("official_session_phase") or "") in {"TAIL_FINAL", "REGULAR_FINAL", "INTRADAY_MANUAL", "POST_CLOSE"}
        ):
            try:
                snap_td = str(snapshot.get("date") or "")[:10]
                earlier_snap = _load_today_earlier_official_snapshot(
                    mkt,
                    snap_td,
                    before_generated_at=str(snapshot.get("generated_at") or "") or None,
                    exclude_artifact=str(snapshot.get("artifact_file") or "") or None,
                )
                if earlier_snap is not None:
                    cur_any_for_ip: dict[str, dict[str, Any]] = {}
                    for lk in ("top_picks", "pullback_watch", "watchlist_snapshot", "risk_warnings", "tech_top_picks", "etf_top_picks", "bottom_ignition_picks"):
                        for x in (snapshot.get(lk) or []):
                            if isinstance(x, dict) and x.get("symbol"):
                                cur_any_for_ip.setdefault(str(x["symbol"]).upper(), x)
                    built_ip = _build_intraday_prior_picks(
                        earlier_snap,
                        snapshot.get("top_picks") or [],
                        cur_any_for_ip,
                        mkt,
                    )
                    snapshot["intraday_prior_picks"] = built_ip
            except Exception:
                pass

        if refresh_ext:
            try:
                snapshot = refresh_snapshot_live_integrity(snapshot, force=True)
            except Exception:
                pass
        else:
            # Fast read: overlay cached live_integrity snapshot if fresh, and schedule async background refresh
            snap_gen = str(snapshot.get("generated_at") or "")
            with _PICKS_LOCK:
                li_hit = _LIVE_INTEGRITY_CACHE.get(mkt)
            if li_hit and li_hit[1] == snap_gen and (time.monotonic() - li_hit[0]) < _LIVE_INTEGRITY_TTL_SEC * 2:
                snapshot = copy.deepcopy(li_hit[2])
            _trigger_picks_bg_refresh_async(mkt, snapshot)

        try:
            li_st = str(((snapshot.get("live_integrity") or {}).get("status")) or "")
            spot_cache_sync = None
            if li_st in {"EXTENDED_GUARD_ONLY", "MARKET_CLOSED_SKIPPED", "OFFLINE_SKIPPED", ""}:
                spot_cache_sync = (
                    get_cn_universe_cache().get_spot_map_snapshot()
                    if mkt == "CN"
                    else get_us_universe_cache().get_spot_map_snapshot()
                )
            overlay_persisted_lifecycle_on_snapshot(snapshot, mkt)
            _reconcile_same_screen_tracking(snapshot, mkt, spot_cache=spot_cache_sync)
        except Exception:
            pass
        if mkt == "CN" and refresh_ext:
            try:
                cw_snap = snapshot.get("cn_weather") if isinstance(snapshot.get("cn_weather"), dict) else {}
                reg_d = (snapshot.get("regime") or {}).get("details") if isinstance(snapshot.get("regime"), dict) else None
                tot_yi = (cw_snap or {}).get("cn_total_turnover_yi") or (reg_d or {}).get("cn_total_turnover_yi")
                has_delta = (cw_snap or {}).get("cn_turnover_delta_yi") is not None or (reg_d or {}).get("cn_turnover_delta_yi") is not None
                if tot_yi is not None and not has_delta:
                    td_s = (cw_snap or {}).get("trade_date") or str(snapshot.get("date") or "")[:10]
                    tdelta = compute_cn_turnover_delta(tot_yi, td_s)
                    if tdelta:
                        if isinstance(cw_snap, dict):
                            cw_snap.update(tdelta)
                            snapshot["cn_weather"] = cw_snap
                        if isinstance(reg_d, dict):
                            reg_d.update(tdelta)
            except Exception:
                pass
    if date_str is None and isinstance(snapshot, dict):
        try:
            _realign_snapshot_sizing_to_cfg(snapshot, cfg)
        except Exception:
            pass
        if mkt == "CN":
            try:
                nt_for_tr = snapshot.get("cn_national_team")
                nt_disk = load_cached_national_team_overview()
                if isinstance(nt_disk, dict) and nt_disk.get("available"):
                    nt_for_tr = nt_disk
                cn_is_live_now = bool((cn_live_pulse or {}).get("is_intraday"))
                upd_lbl = (
                    f"实时 {str((cn_live_pulse or {}).get('updated_hhmmss') or '')[:5]}"
                    if (cn_live_pulse and cn_live_pulse.get("updated_hhmmss"))
                    else f"{str(snapshot.get('date') or '')[5:10]}基准"
                )
                snapshot["cn_tape_reasoning"] = build_cn_tape_reasoning(
                    regime=snapshot.get("regime"),
                    cn_weather=snapshot.get("cn_weather"),
                    session_rotation=snapshot.get("session_rotation"),
                    national_team=nt_for_tr if isinstance(nt_for_tr, dict) else None,
                    portfolio_allocation=snapshot.get("portfolio_allocation"),
                    cn_dual_track=snapshot.get("cn_dual_track"),
                    risk_warnings=snapshot.get("risk_warnings"),
                    is_intraday=cn_is_live_now,
                    updated_label=upd_lbl,
                )
            except Exception:
                pass
        elif mkt == "US":
            try:
                us_is_live_now = bool((us_live_pulse or {}).get("is_intraday"))
                upd_lbl_us = (
                    f"实时 {str((us_live_pulse or {}).get('updated_hhmmss') or '')[:5]}"
                    if (us_live_pulse and us_live_pulse.get("updated_hhmmss"))
                    else f"{str(snapshot.get('date') or '')[5:10]}基准"
                )
                snapshot["us_tape_reasoning"] = build_us_tape_reasoning(
                    regime=snapshot.get("regime"),
                    macro_tape=(us_live_pulse or {}).get("macro_tape") if isinstance(us_live_pulse, dict) else None,
                    session_rotation=snapshot.get("session_rotation"),
                    quant_strategy_summary=snapshot.get("quant_strategy_summary"),
                    portfolio_allocation=snapshot.get("portfolio_allocation"),
                    is_intraday=us_is_live_now,
                    updated_label=upd_lbl_us,
                )
            except Exception:
                pass

    now_pulse = (
        _annotate_live_events_and_build_now_pulse(
            mkt,
            snapshot,
            us_futures_override=us_futures_prefetched,
            allow_live_futures=refresh_ext,
        )
        if date_str is None
        else None
    )
    radar_data = _load_fresh_radar(mkt) if date_str is None else None
    # Keep CN & US radar mover prices live-updated between 10-minute L2 radar scans using locked L1 spot cache!
    if isinstance(radar_data, dict) and isinstance(radar_data.get("new_movers"), list):
        spot_cache = (
            get_cn_universe_cache().get_spot_map_snapshot()
            if mkt == "CN"
            else get_us_universe_cache().get_spot_map_snapshot()
        )
        if spot_cache:
            for mv in radar_data["new_movers"]:
                if not isinstance(mv, dict):
                    continue
                msym = str(mv.get("symbol") or "").upper()
                sp = spot_cache.get(msym)
                sp_px = float(sp.get("close") or sp.get("price") or 0.0) if sp else 0.0
                if sp and sp_px > 0:
                    if isinstance(mv.get("trade_plan"), dict):
                        mv["trade_plan"]["price"] = round(sp_px, 3)
                    sp_pc = float(sp.get("prev_close") or 0.0)
                    sp_chg = (
                        float(sp["chg_pct"])
                        if sp.get("chg_pct") is not None
                        else ((sp_px / sp_pc - 1.0) * 100.0 if sp_pc > 0 else None)
                    )
                    if isinstance(mv.get("indicators"), dict) and sp_chg is not None:
                        mv["indicators"]["ret_1d_pct"] = round(sp_chg, 2)
    if date_str is None and isinstance(snapshot, dict) and mkt == "CN":
        try:
            snapshot["l1_pool_audit"] = get_cn_l1_pool_audit_snapshot()
        except Exception:
            pass
    sched_audit = get_schedule_audit_status(mkt, cfg, snapshot)

    return sanitize_json(
        {
            "ok": True,
            "market": mkt,
            "snapshot": snapshot,
            "cn_live_pulse": cn_live_pulse,
            "us_live_pulse": us_live_pulse,
            "now_pulse": now_pulse,
            "intraday_radar": radar_data,
            "schedule_audit": sched_audit,
            "history_dates": dates[:30],
            "running": dict(_RUN_IN_PROGRESS),
            "progress": get_picks_run_status(),
            "schedule": cfg,
            "next_runs": compute_next_run_times(cfg),
        }
    )


class DailyPicksScheduler:
    """Beijing-time background scheduler with holiday guard, pre-heated official slots (10:15/14:45),
    and automatic CN intraday L1 (2-min pulse) + L2 (10-min fast radar) refresh loops."""

    def __init__(
        self,
        poll_sec: float = 20.0,
        *,
        max_retries: int = 3,
        window_minutes: int = 180,
        enable_intraday_bg: bool = True,
    ) -> None:
        self.poll_sec = poll_sec
        self.max_retries = max(1, int(max_retries))
        self.window_minutes = max(4, int(window_minutes))
        self.enable_intraday_bg = bool(enable_intraday_bg)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_cn_pulse_mono: float = 0.0
        self._last_cn_radar_mono: float = 0.0
        self._last_cn_warm_date: str = ""
        self._last_us_pulse_mono: float = 0.0
        self._last_us_radar_mono: float = 0.0
        self._last_us_warm_date: str = ""
        self._preheated_slots: set[str] = set()

    def _load_state(self) -> dict[str, Any]:
        return _load_scheduler_state()

    def _save_state(self, state: dict[str, Any], now: datetime | None = None) -> None:
        _save_scheduler_state(state, now=now)

    def _load_fired(self) -> set[str]:
        return set(self._load_state().get("fired_slots") or [])

    def _tick_cn_intraday_background(self, now: datetime, cfg: dict[str, Any]) -> None:
        """During CN trading hours, run L1 2-min pulse + L2 10-min fast radar + pre-slot warmup automatically."""
        if not self.enable_intraday_bg:
            return
        if not is_cn_trading_day(now.date()):
            return
        hm = now.hour * 100 + now.minute
        today_s = now.strftime("%Y-%m-%d")
        now_m = time.monotonic()

        # 1) Morning 09:20 memory cache warm-up so 09:30 open is instant
        if 918 <= hm <= 930 and self._last_cn_warm_date != today_s:
            self._last_cn_warm_date = today_s
            threading.Thread(
                target=lambda: get_cn_universe_cache().ensure_warm(force=True),
                name="CNMorningWarmup",
                daemon=True,
            ).start()

        # 2) Pre-heat 2-3 minutes before each CN official slot (e.g. 10:12 for 10:15, 14:42 for 14:45)
        cn_slots = sorted(cfg.get("cn_times") or [])
        near_official_slot = False
        for hhmm in cn_slots:
            hh, mm = map(int, hhmm.split(":"))
            slot_dt = datetime(now.year, now.month, now.day, hh, mm, tzinfo=TZ_CN)
            diff_min = (slot_dt - now).total_seconds() / 60.0
            if -2.0 <= diff_min <= 4.0:
                near_official_slot = True
            if 1.0 <= diff_min <= 4.0:
                pk = f"{today_s}:{hhmm}"
                if pk not in self._preheated_slots:
                    self._preheated_slots.add(pk)
                    threading.Thread(
                        target=lambda: refresh_cn_live_pulse(force=True),
                        name=f"CNSlotPreheat-{hhmm}",
                        daemon=True,
                    ).start()

        # 3) L1 Live Pulse every 2 minutes during CN trading hours (09:25-11:32, 13:00-15:05)
        in_pulse_win = (925 <= hm <= 1132) or (1300 <= hm <= 1505)
        if in_pulse_win and (now_m - self._last_cn_pulse_mono) >= CN_PULSE_INTERVAL_SEC:
            self._last_cn_pulse_mono = now_m
            threading.Thread(
                target=lambda: refresh_cn_live_pulse(force=True),
                name="CNAutoL1Pulse",
                daemon=True,
            ).start()

        # 4) L2 Fast Opportunity Radar every 10 minutes during active CN hours (09:38-11:26, 13:05-14:38)
        in_radar_win = (938 <= hm <= 1126) or (1305 <= hm <= 1438)
        if (
            in_radar_win
            and not near_official_slot
            and (now_m - self._last_cn_radar_mono) >= CN_RADAR_INTERVAL_SEC
            and not _RUN_IN_PROGRESS.get("CN", False)
        ):
            self._last_cn_radar_mono = now_m
            start_daily_picks_async("CN", live=True, trigger="auto_radar_10m", mode="radar")

    def _tick_us_intraday_background(self, now: datetime, cfg: dict[str, Any]) -> None:
        """During US pre-market & regular hours, run L1 2-min pulse + L2 10-min fast radar + pre-slot warmup automatically."""
        if not self.enable_intraday_bg:
            return
        now_et = now.astimezone(TZ_ET)
        if not is_us_trading_day(now_et.date()):
            return
        et_hm = now_et.hour * 100 + now_et.minute
        today_et_s = now_et.date().isoformat()
        now_m = time.monotonic()

        # 1) Pre-market memory warm-up (08:45-09:20 ET) so 09:30 open & 22:00/23:15 slots are instant
        if 845 <= et_hm <= 920 and self._last_us_warm_date != today_et_s:
            self._last_us_warm_date = today_et_s
            threading.Thread(
                target=lambda: get_us_universe_cache().ensure_warm(force=True),
                name="USMorningWarmup",
                daemon=True,
            ).start()

        # 2) Pre-heat 1-4 minutes before each US official slot (e.g. 22:00, 23:15 UTC+8)
        us_slots = sorted(cfg.get("us_times") or [])
        near_official_slot = False
        today_cn_s = now.strftime("%Y-%m-%d")
        for hhmm in us_slots:
            hh, mm = map(int, hhmm.split(":"))
            slot_dt = datetime(now.year, now.month, now.day, hh, mm, tzinfo=TZ_CN)
            diff_min = (slot_dt - now).total_seconds() / 60.0
            if -2.0 <= diff_min <= 4.0:
                near_official_slot = True
            if 1.0 <= diff_min <= 4.0:
                pk = f"US:{today_cn_s}:{hhmm}"
                if pk not in self._preheated_slots:
                    self._preheated_slots.add(pk)
                    threading.Thread(
                        target=lambda: refresh_us_live_pulse(force=True),
                        name=f"USSlotPreheat-{hhmm}",
                        daemon=True,
                    ).start()

        # 3) L1 Live Pulse every 2 minutes during US pre-market + regular session (08:30-16:05 ET)
        in_pulse_win = 830 <= et_hm <= 1605
        if in_pulse_win and (now_m - self._last_us_pulse_mono) >= US_PULSE_INTERVAL_SEC:
            self._last_us_pulse_mono = now_m
            threading.Thread(
                target=lambda: refresh_us_live_pulse(force=True),
                name="USAutoL1Pulse",
                daemon=True,
            ).start()

        # 4) L2 Fast Opportunity Radar every 10 minutes during active US regular session (09:38-15:48 ET)
        in_radar_win = 938 <= et_hm <= 1548
        if (
            in_radar_win
            and not near_official_slot
            and (now_m - self._last_us_radar_mono) >= US_RADAR_INTERVAL_SEC
            and not _RUN_IN_PROGRESS.get("US", False)
        ):
            self._last_us_radar_mono = now_m
            start_daily_picks_async("US", live=True, trigger="auto_radar_10m", mode="radar")

    def check_once(self, now_cn: datetime | None = None) -> list[str]:
        cfg = load_schedule_config()
        if not cfg.get("enabled", True):
            return []
        now = now_cn or datetime.now(TZ_CN)
        weekdays_only = bool(cfg.get("weekdays_only", True))
        if self.enable_intraday_bg and now_cn is None:
            self._tick_cn_intraday_background(now, cfg)
            self._tick_us_intraday_background(now, cfg)

        state = self._load_state()
        slots: dict[str, dict[str, Any]] = state["slots"]
        triggered: list[str] = []

        # Check both today's and yesterday's Beijing-date slots so late slots (e.g. US 23:15 + 180m -> 02:15 next day)
        # catch up cleanly across Beijing midnight while strictly checking exchange trading days (CN & US holidays/weekends).
        cand_dates = [now.date() - timedelta(days=1), now.date()]
        for mkt, key in (("CN", "cn_times"), ("US", "us_times")):
            slot_times = sorted(cfg.get(key) or [])
            due_candidates: list[tuple[datetime, str, str, int]] = []
            for base_d in cand_dates:
                for hhmm in slot_times:
                    hh, mm = map(int, hhmm.split(":"))
                    slot_dt = datetime(base_d.year, base_d.month, base_d.day, hh, mm, tzinfo=TZ_CN)
                    elapsed_sec = (now - slot_dt).total_seconds()
                    # For live CN official slots, allow 1-minute early launch (e.g. 14:44 -> lands cleanly by 14:45!)
                    lead_sec = -60.0 if (mkt == "CN" and now_cn is None) else 0.0
                    elapsed_min = int(elapsed_sec // 60)
                    if not (lead_sec <= elapsed_sec <= self.window_minutes * 60.0):
                        continue
                    if weekdays_only:
                        if mkt == "CN" and not is_cn_trading_day(base_d):
                            continue
                        if mkt == "US" and not is_us_trading_day(slot_dt.astimezone(TZ_ET).date()):
                            continue
                    due_candidates.append((slot_dt, base_d.isoformat(), hhmm, max(0, elapsed_min)))
            if not due_candidates:
                continue
            # Pick the most recent due slot for this market
            due_candidates.sort(key=lambda x: x[0])
            _slot_dt, date_str, hhmm, elapsed = due_candidates[-1]
            slot_key = f"{mkt}:{date_str}:{hhmm}"

            rec = dict(slots.get(slot_key) or {})
            cur_status = str(rec.get("status") or "")
            attempts = int(rec.get("attempts") or 0)
            if cur_status == "succeeded":
                continue
            if cur_status == "running":
                # Recover stuck 'running' lock after 25 minutes (e.g. crash mid-scan)
                st_raw = rec.get("started_at")
                still_fresh_running = True
                if isinstance(st_raw, str):
                    try:
                        st_dt = datetime.fromisoformat(st_raw)
                        if st_dt.tzinfo is None:
                            st_dt = st_dt.replace(tzinfo=TZ_CN)
                        if (now - st_dt).total_seconds() > 25 * 60:
                            still_fresh_running = False
                    except ValueError:
                        pass
                if still_fresh_running:
                    continue
            if cur_status == "failed" and attempts >= self.max_retries:
                continue

            # Yield cleanly if a manual radar/rebalance scan is already running for this market (retry next poll tick, 0 failures)
            mkt_lock = _MARKET_EXEC_LOCKS[mkt]
            if not mkt_lock.acquire(blocking=False):
                continue
            claimed = False
            try:
                with _PICKS_LOCK:
                    if _RUN_IN_PROGRESS.get(mkt, False):
                        continue
                    _RUN_IN_PROGRESS[mkt] = True
                    claimed = True

                trig_lbl = f"schedule:{hhmm}" if elapsed <= 10 else f"catchup:{hhmm}"
                start_iso = now.isoformat(timespec="seconds")
                slots[slot_key] = {
                    "status": "running",
                    "attempts": attempts + 1,
                    "max_retries": self.max_retries,
                    "started_at": start_iso,
                    "finished_at": None,
                    "last_error": "",
                    "artifact": rec.get("artifact"),
                    "generated_at": rec.get("generated_at"),
                }
                self._save_state(state, now=now)
                triggered.append(slot_key)
                sys.stderr.write(f"[ScoutScheduler] Auto-running {trig_lbl}: {slot_key} (attempt {attempts + 1}/{self.max_retries})\n")
                try:
                    snap = run_daily_picks(mkt, live=True, trigger=trig_lbl)
                    fin_iso = datetime.now(TZ_CN).isoformat(timespec="seconds")
                    artifact = (
                        snap.get("artifact_file")
                        if isinstance(snap, dict) and snap.get("artifact_file")
                        else f"{mkt}_{date_str}.json"
                    )
                    gen_at = snap.get("generated_at") if isinstance(snap, dict) else fin_iso
                    slots[slot_key] = {
                        "status": "succeeded",
                        "attempts": attempts + 1,
                        "max_retries": self.max_retries,
                        "started_at": start_iso,
                        "finished_at": fin_iso,
                        "last_error": "",
                        "artifact": artifact,
                        "generated_at": gen_at,
                    }
                    self._save_state(state)
                except Exception as exc:
                    fin_iso = datetime.now(TZ_CN).isoformat(timespec="seconds")
                    slots[slot_key] = {
                        "status": "failed",
                        "attempts": attempts + 1,
                        "max_retries": self.max_retries,
                        "started_at": start_iso,
                        "finished_at": fin_iso,
                        "last_error": str(exc),
                        "artifact": None,
                        "generated_at": None,
                    }
                    self._save_state(state)
                    sys.stderr.write(f"[ScoutScheduler] Scheduled run failed for {slot_key}: {exc}\n")
            finally:
                if claimed:
                    with _PICKS_LOCK:
                        _RUN_IN_PROGRESS[mkt] = False
                mkt_lock.release()
        return triggered

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.check_once()
            except Exception as exc:
                sys.stderr.write(f"[ScoutScheduler] Loop error: {exc}\n")
            self._stop.wait(self.poll_sec)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="ScoutDailyPicksScheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
