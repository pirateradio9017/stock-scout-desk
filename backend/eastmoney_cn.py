"""Eastmoney (东方财富) live CN sector rotation, board leaders & capital-flow adapter.

Design principles:
- Incremental augmentation ONLY: never replace Tencent daily bars for the 1,025-symbol CN universe.
- Lightweight direct HTTP JSON against `push2.eastmoney.com` (<10 requests per full picks run).
- Strict anti-noise & anti-junk guardrails:
  * Filters pseudo-concept tags (e.g. 昨日涨停, ST股, 破净股, 基金重仓).
  * Filters board leaders by liquidity (turnover >= 3e8 CNY), ST/delisting, and unbuyable limit-ups.
- Resilient in both local CN and overseas VPS environments:
  * Short connect/read timeouts, 60s in-memory TTL cache, optional EASTMONEY_PROXY env var.
  * Circuit breaker opens for 300s after 2 consecutive failures so callers seamlessly fall back
    to the existing Tencent / static 14-theme CN rotation without blocking picks or UI.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

TZ_CN = timezone(timedelta(hours=8))
APP_ROOT = Path(__file__).resolve().parents[1]
EM_DISK_CACHE_PATH = APP_ROOT / "data" / "cn_em_rotation_cache.json"

EM_CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
EM_ULIST_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"
EM_UT_TOKEN = "bd1d9ddb04089700cf9c27f6f7426281"
SINA_HY_URL = "https://vip.stock.finance.sina.com.cn/q/view/newSinaHy.php"
TENCENT_IDX_URL = "http://qt.gtimg.cn/q=s_sh000300"

_EM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
    "Accept": "application/json, text/plain, */*",
    "Connection": "close",
}

EM_TTL_SEC = 180.0
EM_OFFHOURS_TTL_SEC = 1800.0
EM_MIN_GAP_SEC = 0.35
EM_BREAKER_THRESHOLD = 2
EM_BREAKER_COOLDOWN_SEC = 300.0
EM_TIMEOUT = (3.0, 5.5)

_EM_LOCK = threading.RLock()
_EM_REQ_LOCK = threading.Lock()
_EM_LAST_REQ_MONO = 0.0
_EM_CACHE: dict[str, tuple[float, Any]] = {}
_EM_FAIL_STREAK = 0
_EM_BREAKER_UNTIL = 0.0
_EM_LAST_ERR = ""

# Pseudo-concept / statistical board names on Eastmoney that pollute real thematic rotation
_EM_PSEUDO_BOARD_KEYWORDS: tuple[str, ...] = (
    "昨日连板",
    "昨日涨停",
    "昨日触板",
    "ST股",
    "退市",
    "百元股",
    "破净股",
    "基金重仓",
    "机构重仓",
    "社保重仓",
    "QFII重仓",
    "证金持股",
    "MSCI",
    "富时罗素",
    "标准普尔",
    "标普概念",
    "沪股通",
    "深股通",
    "融资融券",
    "转融券",
    "高送转",
    "次新股",
    "注册制次新",
    "创业板综",
    "科创板",
    "HS300",
    "中证500",
    "上证50",
    "AB股",
    "AH股",
    "参股新三板",
    "微盘股",
    "茅指数",
    "宁组合",
    "股权转让",
    "举牌",
    "壳资源",
    "预盈预增",
    "预亏预减",
    "送转预期",
    "高股息精选",
    "北交所",
    "B股",
    "独角兽",
    "昨日首板",
    "连板",
)

# Map Eastmoney board names to Scout Desk CN M1-M9 mainlines (ordered to prevent cross-bucket hijack)
_BOARD_MAINLINE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("M9", ("传媒", "出版", "影视", "院线", "游戏", "广告", "广电", "文化传媒", "数字媒体", "短剧", "动漫")),
    ("M1", ("半导体", "芯片", "集成电路", "光刻", "存储", "封测", "算力", "服务器", "PCB", "电子元件", "消费电子", "电子化学品", "AI芯片", "GPU")),
    ("M2", ("光模块", "CPO", "通信设备", "光通信", "通信", "软件", "AI", "人工智能", "大模型", "云计算", "数据中心", "信创", "网络安全", "互联网服务", "数字经济")),
    ("M3", ("机器人", "人形", "减速器", "军工", "航天", "航空装备", "低空", "无人机", "智驾", "自动驾驶", "汽车", "整车", "自动化", "工业母机", "轨交", "船舶")),
    ("M4", ("电池", "锂电", "固态电池", "储能", "光伏", "风电", "核电", "电网", "特高压", "电力", "逆变器", "充电桩", "氢能", "新能源", "绿电")),
    ("M5", ("黄金", "贵金属", "有色", "铜", "铝", "稀土", "小金属", "煤炭", "石油", "油气", "钢铁", "矿产资源", "战略资源", "油气资源", "能源资源", "基础化工", "化学制品", "化学原料", "化纤", "化肥", "农药", "非金属材料")),
    ("M6", ("医药", "创新药", "医疗", "医疗服务", "医院", "医美", "医美服务", "口腔", "CXO", "生物", "中药", "疫苗", "化学制药", "医疗器械")),
    ("M7", ("证券", "券商", "银行", "保险", "多元金融", "电信运营", "运营商")),
    ("M8", ("白酒", "酿酒", "啤酒", "酒类", "其他酒类", "食品", "饮料", "餐饮", "酒店", "酒店餐饮", "消费", "家电", "白电", "冰洗", "小家电", "化妆品", "品牌化妆品", "零售", "旅游", "免税", "纺织", "农业", "养殖", "地产", "房地产", "建筑", "装修", "建材", "防水材料", "水泥", "环保", "水务", "燃气", "交运", "航运", "港口", "物流", "机场", "民航", "公路", "铁路", "人力资源", "专业服务")),
)


def _get_proxies() -> dict[str, str] | None:
    proxy = os.environ.get("EASTMONEY_PROXY", "").strip()
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s == "-":
            return None
        val = s
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(val: Any) -> int:
    f = _safe_float(val)
    return int(round(f)) if f is not None else 0


def reset_em_circuit_breaker() -> None:
    """Reset in-memory cache and circuit breaker (for tests / manual recovery)."""
    global _EM_FAIL_STREAK, _EM_BREAKER_UNTIL, _EM_LAST_ERR
    with _EM_LOCK:
        _EM_CACHE.clear()
        _EM_FAIL_STREAK = 0
        _EM_BREAKER_UNTIL = 0.0
        _EM_LAST_ERR = ""


def trim_em_memory_cache(max_entries: int = 48) -> None:
    """Bound Eastmoney in-memory response cache so per-symbol capital-flow entries never accumulate unboundedly."""
    cap = max(0, int(max_entries))
    with _EM_LOCK:
        if cap == 0:
            _EM_CACHE.clear()
        elif len(_EM_CACHE) > cap:
            for k_old in list(_EM_CACHE.keys())[:-cap]:
                _EM_CACHE.pop(k_old, None)


def get_em_health() -> dict[str, Any]:
    with _EM_LOCK:
        now = time.monotonic()
        open_sec = max(0.0, _EM_BREAKER_UNTIL - now)
        return {
            "circuit_open": open_sec > 0,
            "cooldown_remaining_sec": round(open_sec, 1),
            "fail_streak": _EM_FAIL_STREAK,
            "last_error": _EM_LAST_ERR,
        }


def _breaker_is_open() -> bool:
    with _EM_LOCK:
        return time.monotonic() < _EM_BREAKER_UNTIL


def _record_success() -> None:
    global _EM_FAIL_STREAK, _EM_BREAKER_UNTIL, _EM_LAST_ERR
    with _EM_LOCK:
        _EM_FAIL_STREAK = 0
        _EM_BREAKER_UNTIL = 0.0
        _EM_LAST_ERR = ""


def _record_failure(err: str) -> None:
    global _EM_FAIL_STREAK, _EM_BREAKER_UNTIL, _EM_LAST_ERR
    with _EM_LOCK:
        _EM_FAIL_STREAK += 1
        _EM_LAST_ERR = str(err)[:160]
        if _EM_FAIL_STREAK >= EM_BREAKER_THRESHOLD:
            _EM_BREAKER_UNTIL = time.monotonic() + EM_BREAKER_COOLDOWN_SEC


def _em_get_json(url: str, params: dict[str, Any], *, force: bool = False) -> dict[str, Any] | None:
    global _EM_LAST_REQ_MONO
    if not force and _breaker_is_open():
        return None
    proxies = _get_proxies()
    req_params = dict(params)
    req_params.setdefault("ut", EM_UT_TOKEN)
    last_err = ""
    # Serialize Eastmoney calls with a gentle gap to prevent concurrent IP disconnects
    with _EM_REQ_LOCK:
        gap = EM_MIN_GAP_SEC - (time.monotonic() - _EM_LAST_REQ_MONO)
        if gap > 0:
            time.sleep(gap)
        sess = requests.Session()
        if not proxies:
            sess.trust_env = False
        try:
            for attempt in range(2):
                try:
                    _EM_LAST_REQ_MONO = time.monotonic()
                    resp = sess.get(
                        url,
                        params=req_params,
                        headers=_EM_HEADERS,
                        timeout=EM_TIMEOUT,
                        proxies=proxies,
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    if isinstance(payload, dict) and payload.get("data") is not None:
                        _record_success()
                        return payload
                    last_err = "empty_data"
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                if attempt == 0:
                    time.sleep(0.4)
        finally:
            sess.close()
    _record_failure(last_err or "request_failed")
    return None


def _cn_em_effective_ttl() -> float:
    from advisor.data_loader import is_cn_trading_day

    now_cn = datetime.now(TZ_CN)
    if not is_cn_trading_day(now_cn.date()):
        return EM_OFFHOURS_TTL_SEC
    hm = now_cn.hour * 60 + now_cn.minute
    if ((9 * 60 + 25) <= hm <= (11 * 60 + 32)) or ((13 * 60) <= hm <= (15 * 60 + 5)):
        return EM_TTL_SEC
    return EM_OFFHOURS_TTL_SEC


def save_cn_rotation_disk_cache(rotation: dict[str, Any]) -> None:
    """Persist latest valid Eastmoney CN rotation snapshot on disk for same-trading-day & weekend resilience."""
    if not isinstance(rotation, dict) or rotation.get("source") != "EASTMONEY" or not rotation.get("active"):
        return
    try:
        from advisor.data_loader import get_last_cn_trading_day

        now_cn = datetime.now(TZ_CN)
        eff_td = get_last_cn_trading_day(now_cn.date())
        if eff_td == now_cn.date() and (now_cn.hour * 60 + now_cn.minute) < (9 * 60 + 25):
            eff_td = get_last_cn_trading_day(now_cn.date() - timedelta(days=1))
        EM_DISK_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        payload = {
            "saved_date_cn": eff_td.isoformat(),
            "rotation": rotation,
        }
        fd, tmp_name = tempfile.mkstemp(prefix=f".{EM_DISK_CACHE_PATH.name}.", suffix=".tmp", dir=str(EM_DISK_CACHE_PATH.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                tmpf.write(json.dumps(payload, ensure_ascii=False))
                tmpf.flush()
                os.fsync(tmpf.fileno())
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, EM_DISK_CACHE_PATH)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception:
        pass


def load_cn_rotation_disk_cache() -> dict[str, Any] | None:
    """Load persisted Eastmoney CN rotation for the latest valid CN trading day (survives weekends/holidays/pre-open)."""
    try:
        if not EM_DISK_CACHE_PATH.is_file():
            return None
        from advisor.data_loader import get_last_cn_trading_day

        obj = json.loads(EM_DISK_CACHE_PATH.read_text(encoding="utf-8"))
        now_cn = datetime.now(TZ_CN)
        latest_td = get_last_cn_trading_day(now_cn.date())
        prev_td = get_last_cn_trading_day(now_cn.date() - timedelta(days=1))
        allowed_dates = {latest_td.isoformat()}
        if (now_cn.hour * 60 + now_cn.minute) < (9 * 60 + 25) or not (latest_td == now_cn.date()):
            allowed_dates.add(prev_td.isoformat())
        if obj.get("saved_date_cn") not in allowed_dates:
            return None
        rot = obj.get("rotation")
        if isinstance(rot, dict) and rot.get("active") and rot.get("themes"):
            return rot
    except Exception:
        return None
    return None


def fetch_cn_tencent_index_quote(*, allow_in_pytest: bool = False) -> dict[str, Any] | None:
    """Zero-rate-limit CSI 300 index quote via Tencent qt.gtimg.cn."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return None
    try:
        resp = requests.get(TENCENT_IDX_URL, timeout=(2.5, 4.0))
        resp.encoding = "gbk"
        m = re.search(r'"([^"]+)"', resp.text)
        if not m:
            return None
        parts = m.group(1).split("~")
        if len(parts) < 6:
            return None
        px = _safe_float(parts[3])
        chg = _safe_float(parts[5])
        if chg is None:
            return None
        trade_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if len(parts) > 30 and re.match(r"^\d{14}$", parts[30].strip()):
            try:
                q_dt = datetime.strptime(parts[30].strip(), "%Y%m%d%H%M%S").replace(tzinfo=TZ_CN)
                trade_utc_str = q_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                pass
        return {
            "sym": "510300.SH",
            "name": parts[1] or "沪深300",
            "change": round(chg, 2),
            "price": round(px, 2) if px and px > 0 else None,
            "trade_utc": trade_utc_str,
        }
    except Exception:
        return None


def fetch_cn_sina_boards(
    top_n: int = 24,
    *,
    allow_in_pytest: bool = False,
) -> list[dict[str, Any]]:
    """Zero-rate-limit full-market CN industry boards from Sina Finance as live hot-standby."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return []
    try:
        resp = requests.get(
            SINA_HY_URL,
            headers={"User-Agent": _EM_HEADERS["User-Agent"], "Referer": "https://finance.sina.com.cn/"},
            timeout=(3.0, 5.5),
        )
        resp.raise_for_status()
        resp.encoding = "gbk"
        m = re.search(r"=\s*(\{.*\})", resp.text, re.S)
        if not m:
            return []
        raw_map = json.loads(m.group(1))
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for code_key, val in raw_map.items():
        parts = str(val or "").split(",")
        if len(parts) < 13:
            continue
        name = parts[1].strip()
        chg = _safe_float(parts[5])
        if not name or chg is None or is_pseudo_board(name):
            continue
        cnt = max(1, _safe_int(parts[2]))
        raw_lead = parts[8].strip().lower()
        lead_code = raw_lead[2:] if raw_lead.startswith(("sh", "sz")) else raw_lead
        lead_mkt = 1 if raw_lead.startswith("sh") else (0 if raw_lead.startswith("sz") else None)
        lead_sym = normalize_em_symbol(lead_code, lead_mkt)
        lead_chg = _safe_float(parts[9])
        lead_px = _safe_float(parts[10])
        lead_name = parts[12].strip()
        out.append(
            {
                "bk_code": str(code_key),
                "name": name,
                "kind": "industry",
                "kind_cn": "行业",
                "mainline_id": classify_cn_board_mainline(name),
                "change": round(chg, 2),
                "price": _safe_float(parts[3]),
                "net_inflow": None,
                "net_inflow_yi": None,
                "up_count": None,
                "down_count": None,
                "constituent_count": cnt,
                "leader_symbol": lead_sym,
                "leader_name": lead_name,
                "leader_change": round(lead_chg, 2) if lead_chg is not None else None,
                "leader_price": round(lead_px, 2) if lead_px and lead_px > 0 else None,
            }
        )
    out.sort(key=lambda x: (-x["change"], x["name"]))
    return out[:top_n]


def is_st_or_junk_name(name: str) -> bool:
    n = str(name or "").strip().upper()
    if not n:
        return True
    return any(tok in n for tok in ("ST", "退市", "退", "PT")) or n.startswith(("N", "C"))


def is_pseudo_board(name: str) -> bool:
    s = str(name or "").strip()
    if not s:
        return True
    return any(k in s for k in _EM_PSEUDO_BOARD_KEYWORDS)


def normalize_em_symbol(code: str, market_flag: int | str | None = None) -> str | None:
    """Convert Eastmoney 6-digit CN stock code to standard 600519.SH / 300308.SZ.

    Excludes BSE (4/8/9 prefix) and B-shares to stay aligned with Scout Desk CN universe.
    """
    c = str(code or "").strip()
    if len(c) != 6 or not c.isdigit():
        return None
    if c.startswith(("600", "601", "603", "605", "688", "689")):
        return f"{c}.SH"
    if c.startswith(("000", "001", "002", "003", "300", "301")):
        return f"{c}.SZ"
    # Fallback using market flag only for standard A-share prefixes
    if market_flag is not None and str(market_flag) in {"0", "1"}:
        if str(market_flag) == "1" and c.startswith("6"):
            return f"{c}.SH"
        if str(market_flag) == "0" and c.startswith(("0", "3")):
            return f"{c}.SZ"
    return None


def to_em_secid(symbol: str) -> str | None:
    """Convert 600519.SH / 300308.SZ to Eastmoney secid 1.600519 / 0.300308."""
    s = str(symbol or "").strip().upper()
    if "." not in s:
        return None
    code, suffix = s.split(".", 1)
    if len(code) != 6 or not code.isdigit():
        return None
    if suffix == "SH":
        return f"1.{code}"
    if suffix == "SZ":
        return f"0.{code}"
    return None


def classify_cn_board_mainline(board_name: str) -> str:
    """Map an Eastmoney board name to Scout Desk CN mainline M1-M8 (or '' for fresh themes)."""
    s = str(board_name or "").strip()
    if not s:
        return ""
    for ml_id, keywords in _BOARD_MAINLINE_RULES:
        if any(k in s for k in keywords):
            return ml_id
    return ""


def _is_limit_up(symbol: str, chg_pct: float | None) -> bool:
    if chg_pct is None:
        return False
    # ChiNext (300/301) & STAR (688/689) have 20% limit; main board has 10% limit
    if symbol.startswith(("300", "301", "688", "689")):
        return chg_pct >= 19.2
    return chg_pct >= 9.6


def fetch_cn_em_index_quote(
    secid: str = "1.000300",
    *,
    force: bool = False,
    allow_in_pytest: bool = False,
) -> dict[str, Any] | None:
    """Fetch real-time CSI 300 index quote from Eastmoney as benchmark anchor."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return None
    cache_key = f"idx:{secid}"
    now_mono = time.monotonic()
    with _EM_LOCK:
        hit = _EM_CACHE.get(cache_key)
        if hit and not force and (now_mono - hit[0]) < _cn_em_effective_ttl():
            return dict(hit[1]) if isinstance(hit[1], dict) else None

    payload = _em_get_json(
        EM_ULIST_URL,
        {
            "fltt": 2,
            "invt": 2,
            "secids": secid,
            "fields": "f12,f14,f2,f3",
        },
        force=force,
    )
    diff = ((payload or {}).get("data") or {}).get("diff") or []
    if not diff:
        return None
    row = diff[0]
    chg = _safe_float(row.get("f3"))
    px = _safe_float(row.get("f2"))
    if chg is None:
        return None
    from advisor.data_loader import get_last_cn_trading_day, is_cn_trading_day

    now_cn_em = datetime.now(TZ_CN)
    if is_cn_trading_day(now_cn_em.date()) and (9 * 60 + 25) <= (now_cn_em.hour * 60 + now_cn_em.minute) <= (15 * 60 + 5):
        em_trade_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        last_td_em = get_last_cn_trading_day(now_cn_em.date())
        em_trade_utc = datetime(last_td_em.year, last_td_em.month, last_td_em.day, 15, 0, tzinfo=TZ_CN).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    res = {
        "sym": "510300.SH" if secid == "1.000300" else str(row.get("f12") or secid),
        "name": str(row.get("f14") or "沪深300"),
        "change": round(chg, 2),
        "price": round(px, 2) if px and px > 0 else None,
        "trade_utc": em_trade_utc,
    }
    with _EM_LOCK:
        _EM_CACHE[cache_key] = (time.monotonic(), dict(res))
    return res


def fetch_cn_em_boards(
    kind: str = "industry",
    top_n: int = 24,
    *,
    descending: bool = True,
    force: bool = False,
    allow_in_pytest: bool = False,
) -> list[dict[str, Any]]:
    """Fetch live Eastmoney industry or concept boards sorted by daily change (desc=leaders, asc=laggards)."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return []
    k = "concept" if str(kind).lower() == "concept" else "industry"
    order_tag = "desc" if descending else "asc"
    cache_key = f"boards:{k}:{top_n}:{order_tag}"
    now_mono = time.monotonic()
    with _EM_LOCK:
        hit = _EM_CACHE.get(cache_key)
        if hit and not force and (now_mono - hit[0]) < EM_TTL_SEC:
            return [dict(x) for x in hit[1]]

    fs = "m:90+t:3+f:!50" if k == "concept" else "m:90+t:2+f:!50"
    # Request extra rows to leave headroom after filtering pseudo-concept tags
    fetch_pz = min(100, max(top_n * 2, 40))
    payload = _em_get_json(
        EM_CLIST_URL,
        {
            "pn": 1,
            "pz": fetch_pz,
            "po": 1 if descending else 0,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": "f3",
            "fs": fs,
            "fields": "f12,f14,f2,f3,f62,f104,f105,f128,f140,f141,f136",
        },
        force=force,
    )
    diff = ((payload or {}).get("data") or {}).get("diff") or []
    if not diff:
        return []

    out: list[dict[str, Any]] = []
    for row in diff:
        name = str(row.get("f14") or "").strip()
        bk_code = str(row.get("f12") or "").strip()
        chg = _safe_float(row.get("f3"))
        if not bk_code or not name or chg is None:
            continue
        if is_pseudo_board(name):
            continue
        inflow = _safe_float(row.get("f62")) or 0.0
        up_cnt = _safe_int(row.get("f104"))
        down_cnt = _safe_int(row.get("f105"))
        lead_sym = normalize_em_symbol(str(row.get("f140") or ""), row.get("f141"))
        lead_name = str(row.get("f128") or "").strip()
        lead_chg = _safe_float(row.get("f136"))
        out.append(
            {
                "bk_code": bk_code,
                "name": name,
                "kind": k,
                "kind_cn": "行业" if k == "industry" else "概念",
                "mainline_id": classify_cn_board_mainline(name),
                "change": round(chg, 2),
                "price": _safe_float(row.get("f2")),
                "net_inflow": round(inflow, 2),
                "net_inflow_yi": round(inflow / 1e8, 2),
                "up_count": up_cnt,
                "down_count": down_cnt,
                "leader_symbol": lead_sym,
                "leader_name": lead_name,
                "leader_change": round(lead_chg, 2) if lead_chg is not None else None,
            }
        )
        if len(out) >= top_n:
            break

    with _EM_LOCK:
        _EM_CACHE[cache_key] = (time.monotonic(), [dict(x) for x in out])
    return out


def fetch_cn_em_board_leaders(
    bk_code: str,
    top_n: int = 5,
    *,
    min_turnover_cny: float = 3e8,
    exclude_limit_up: bool = True,
    force: bool = False,
    allow_in_pytest: bool = False,
) -> list[dict[str, Any]]:
    """Fetch top liquid, non-ST, buyable leader stocks inside an Eastmoney board."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return []
    bk = str(bk_code or "").strip().upper()
    if not bk.startswith("BK"):
        return []
    cache_key = f"leaders:{bk}:{top_n}:{int(min_turnover_cny)}:{int(exclude_limit_up)}"
    now_mono = time.monotonic()
    with _EM_LOCK:
        hit = _EM_CACHE.get(cache_key)
        if hit and not force and (now_mono - hit[0]) < EM_TTL_SEC:
            return [dict(x) for x in hit[1]]

    payload = _em_get_json(
        EM_CLIST_URL,
        {
            "pn": 1,
            "pz": 24,
            "po": 1,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": "f62",
            "fs": f"b:{bk}+f:!50",
            "fields": "f12,f13,f14,f2,f3,f6,f8,f10,f62,f184",
        },
        force=force,
    )
    diff = ((payload or {}).get("data") or {}).get("diff") or []
    if not diff:
        return []

    cands: list[dict[str, Any]] = []
    for row in diff:
        sym = normalize_em_symbol(str(row.get("f12") or ""), row.get("f13"))
        name = str(row.get("f14") or "").strip()
        px = _safe_float(row.get("f2"))
        chg = _safe_float(row.get("f3"))
        turnover = _safe_float(row.get("f6")) or 0.0
        inflow = _safe_float(row.get("f62")) or 0.0
        main_ratio = _safe_float(row.get("f184"))
        if not sym or is_st_or_junk_name(name) or px is None or px <= 0 or chg is None:
            continue
        if turnover < min_turnover_cny:
            continue
        if exclude_limit_up and _is_limit_up(sym, chg):
            continue
        cands.append(
            {
                "sym": sym,
                "name": name,
                "price": round(px, 2),
                "change": round(chg, 2),
                "turnover_cny": round(turnover, 2),
                "turnover_yi": round(turnover / 1e8, 2),
                "net_inflow": round(inflow, 2),
                "net_inflow_yi": round(inflow / 1e8, 2),
                "main_ratio_pct": round(main_ratio, 2) if main_ratio is not None else None,
                "turnover_rate_pct": _safe_float(row.get("f8")),
                "vol_ratio": _safe_float(row.get("f10")),
            }
        )

    # Prioritize positive capital inflow, strong gain, and institutional liquidity
    cands.sort(
        key=lambda x: (
            1 if x["net_inflow"] > 0 else 0,
            x["net_inflow"],
            x["change"],
            x["turnover_cny"],
        ),
        reverse=True,
    )
    out = cands[:top_n]
    with _EM_LOCK:
        _EM_CACHE[cache_key] = (time.monotonic(), [dict(x) for x in out])
    return out


def fetch_cn_em_capital_flow(
    symbols: list[str],
    *,
    force: bool = False,
    allow_in_pytest: bool = False,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch Eastmoney main capital flow & intraday liquidity for CN symbols."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest:
        return {}
    clean_syms = list(dict.fromkeys(str(s).strip().upper() for s in symbols if s))
    secid_pairs = [(s, to_em_secid(s)) for s in clean_syms]
    valid = [(s, sid) for s, sid in secid_pairs if sid]
    if not valid:
        return {}

    now_mono = time.monotonic()
    out: dict[str, dict[str, Any]] = {}
    missing: list[tuple[str, str]] = []
    with _EM_LOCK:
        for s, sid in valid:
            hit = _EM_CACHE.get(f"flow:{s}")
            if hit and not force and (now_mono - hit[0]) < EM_TTL_SEC:
                out[s] = dict(hit[1])
            else:
                missing.append((s, sid))

    if not missing:
        return out

    # Chunk at 60 secids per HTTP request (1 request covers standard 30-50 shortlist)
    for i in range(0, len(missing), 60):
        chunk = missing[i : i + 60]
        secids_str = ",".join(sid for _, sid in chunk)
        payload = _em_get_json(
            EM_ULIST_URL,
            {
                "fltt": 2,
                "invt": 2,
                "secids": secids_str,
                "fields": "f12,f13,f14,f2,f3,f6,f8,f10,f62,f66,f184",
            },
            force=force,
        )
        diff = ((payload or {}).get("data") or {}).get("diff") or []
        for row in diff:
            sym = normalize_em_symbol(str(row.get("f12") or ""), row.get("f13"))
            if not sym:
                continue
            inflow = _safe_float(row.get("f62"))
            super_inflow = _safe_float(row.get("f66"))
            main_ratio = _safe_float(row.get("f184"))
            turnover = _safe_float(row.get("f6"))
            rec = {
                "symbol": sym,
                "source": "EASTMONEY",
                "price": _safe_float(row.get("f2")),
                "chg_pct": _safe_float(row.get("f3")),
                "turnover_cny": round(turnover, 2) if turnover is not None else None,
                "turnover_yi": round(turnover / 1e8, 2) if turnover is not None else None,
                "turnover_rate_pct": _safe_float(row.get("f8")),
                "vol_ratio": _safe_float(row.get("f10")),
                "net_inflow": round(inflow, 2) if inflow is not None else None,
                "net_inflow_yi": round(inflow / 1e8, 2) if inflow is not None else None,
                "super_inflow": round(super_inflow, 2) if super_inflow is not None else None,
                "super_inflow_yi": round(super_inflow / 1e8, 2) if super_inflow is not None else None,
                "main_ratio_pct": round(main_ratio, 2) if main_ratio is not None else None,
            }
            out[sym] = rec
            with _EM_LOCK:
                _EM_CACHE[f"flow:{sym}"] = (time.monotonic(), dict(rec))
    return out


def fetch_cn_em_liquidity_snapshot(
    *,
    top_n: int = 600,
    min_cap_yi: float = 150.0,
    min_turnover_yi: float = 4.0,
    force: bool = False,
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """Lightweight paginated Eastmoney A-share liquidity snapshot sorted by daily turnover (f6).

    Designed for 1.6 GiB VPS RAM ceilings: fetches top-turnover A-shares in <= 6 compact JSON pages
    (~200 KB total) with zero per-stock concurrent polling, filtering out ST / junk / small-cap names.
    """
    if not allow_network:
        return []
    cache_key = f"liq_snap:{top_n}:{int(min_cap_yi)}:{min_turnover_yi:.1f}"
    now_mono = time.monotonic()
    with _EM_LOCK:
        hit = _EM_CACHE.get(cache_key)
        if hit and not force and (now_mono - hit[0]) < 1800.0:
            return [dict(x) for x in hit[1]]

    page_size = 100
    max_pages = max(1, min(8, (int(top_n) + page_size - 1) // page_size))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    # Shanghai & Shenzhen A-share equities (excluding B-shares & bonds)
    fs = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"
    for pn in range(1, max_pages + 1):
        payload = _em_get_json(
            EM_CLIST_URL,
            {
                "pn": pn,
                "pz": page_size,
                "po": 1,
                "np": 1,
                "fltt": 2,
                "invt": 2,
                "fid": "f6",
                "fs": fs,
                "fields": "f12,f13,f14,f2,f3,f5,f6,f8,f9,f20,f21,f23,f100",
            },
            force=force,
        )
        diff = ((payload or {}).get("data") or {}).get("diff") or []
        if not diff:
            break
        reached_floor = False
        for row in diff:
            name = str(row.get("f14") or "").strip()
            if not name or is_st_or_junk_name(name):
                continue
            sym = normalize_em_symbol(str(row.get("f12") or ""), row.get("f13"))
            if not sym or sym in seen:
                continue
            price = _safe_float(row.get("f2"))
            turnover_cny = _safe_float(row.get("f6"))
            total_cap_cny = _safe_float(row.get("f20"))
            float_cap_cny = _safe_float(row.get("f21"))
            if price is None or price <= 0 or turnover_cny is None or turnover_cny <= 0:
                continue
            turnover_yi = turnover_cny / 1e8
            total_cap_yi = (total_cap_cny / 1e8) if (total_cap_cny and total_cap_cny > 0) else None
            float_cap_yi = (float_cap_cny / 1e8) if (float_cap_cny and float_cap_cny > 0) else None
            if turnover_yi < float(min_turnover_yi):
                reached_floor = True
                continue
            if total_cap_yi is not None and total_cap_yi < float(min_cap_yi):
                continue
            seen.add(sym)
            raw_ind = str(row.get("f100") or "").strip()
            ind_clean = "" if raw_ind in {"", "-", "--"} else raw_ind
            out.append(
                {
                    "symbol": sym,
                    "name": name,
                    "industry": ind_clean,
                    "sector": ind_clean,
                    "price": round(price, 3),
                    "chg_pct": _safe_float(row.get("f3")),
                    "volume": _safe_float(row.get("f5")),
                    "turnover_cny": round(turnover_cny, 2),
                    "turnover_yi": round(turnover_yi, 3),
                    "turnover_rate_pct": _safe_float(row.get("f8")),
                    "pe_dyn": _safe_float(row.get("f9")),
                    "pb": _safe_float(row.get("f23")),
                    "total_cap_yi": round(total_cap_yi, 2) if total_cap_yi is not None else None,
                    "float_cap_yi": round(float_cap_yi, 2) if float_cap_yi is not None else None,
                    "source": "EASTMONEY_SNAPSHOT",
                }
            )
            if len(out) >= int(top_n):
                break
        if len(out) >= int(top_n) or reached_floor:
            break

    if out:
        with _EM_LOCK:
            _EM_CACHE[cache_key] = (time.monotonic(), [dict(x) for x in out])
    return out



def fetch_cn_em_l0_cross_section(
    *,
    force: bool = False,
    allow_network: bool = True,
    timeout_sec: float = 4.5,
) -> list[dict[str, Any]]:
    """Fetch full-market (~5,000+ non-ST A-share) L0 cross-section from Eastmoney with fast timeout & breaker fail-open."""
    if not allow_network:
        return []
    cache_key = "em_l0_full_cross_section"
    now_mono = time.monotonic()
    with _EM_LOCK:
        hit = _EM_CACHE.get(cache_key)
        if hit and not force and (now_mono - hit[0]) < 120.0:
            return list(hit[1])
    if not force and _breaker_is_open():
        return []

    t_deadline = time.monotonic() + max(1.5, float(timeout_sec))
    page_size = 200
    max_pages = 30
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    fs = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"

    for pn in range(1, max_pages + 1):
        if time.monotonic() > t_deadline:
            break
        payload = _em_get_json(
            EM_CLIST_URL,
            {
                "pn": pn,
                "pz": page_size,
                "po": 1,
                "np": 1,
                "fltt": 2,
                "invt": 2,
                "fid": "f6",
                "fs": fs,
                "fields": "f12,f13,f14,f2,f3,f6,f8,f9,f10,f15,f16,f17,f18,f20,f21,f23,f100",
            },
            force=force if pn == 1 else False,
        )
        if payload is None:
            break
        diff = ((payload.get("data") or {}).get("diff")) or []
        if not diff:
            break
        for row in diff:
            name = str(row.get("f14") or "").strip()
            if not name or is_st_or_junk_name(name):
                continue
            sym = normalize_em_symbol(str(row.get("f12") or ""), row.get("f13"))
            if not sym or sym in seen:
                continue
            px = _safe_float(row.get("f2"))
            prev_c = _safe_float(row.get("f18"))
            if px is None or px <= 0 or prev_c is None or prev_c <= 0:
                continue
            turn_cny = _safe_float(row.get("f6")) or 0.0
            tcap_cny = _safe_float(row.get("f20")) or 0.0
            fcap_cny = _safe_float(row.get("f21")) or 0.0
            seen.add(sym)
            raw_ind = str(row.get("f100") or "").strip()
            ind_clean = "" if raw_ind in {"", "-", "--"} else raw_ind
            out.append(
                {
                    "symbol": sym,
                    "name": name,
                    "industry": ind_clean,
                    "sector": ind_clean,
                    "price": round(px, 3),
                    "prev_close": round(prev_c, 3),
                    "open": _safe_float(row.get("f17")) or px,
                    "high": _safe_float(row.get("f15")) or px,
                    "low": _safe_float(row.get("f16")) or px,
                    "chg_pct": _safe_float(row.get("f3")),
                    "turnover_yi": round(turn_cny / 1e8, 4) if turn_cny > 0 else 0.0,
                    "turnover_rate_pct": _safe_float(row.get("f8")) or 0.0,
                    "vol_ratio": _safe_float(row.get("f10")) or 0.0,
                    "pe_dyn": _safe_float(row.get("f9")),
                    "pb": _safe_float(row.get("f23")),
                    "total_cap_yi": round(tcap_cny / 1e8, 2) if tcap_cny > 0 else 0.0,
                    "float_cap_yi": round(fcap_cny / 1e8, 2) if fcap_cny > 0 else 0.0,
                    "source": "EASTMONEY_L0",
                }
            )
        if len(diff) < page_size // 2:
            break

    if len(out) >= 2000:
        with _EM_LOCK:
            _EM_CACHE[cache_key] = (time.monotonic(), list(out))
    return out
