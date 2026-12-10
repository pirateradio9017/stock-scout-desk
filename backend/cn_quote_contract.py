"""Strongly-typed A-share (CN) quote & board contract with dual-source adapters and rate-limit guards.

Fits Stock Scout Desk's zero-dependency HTTP architecture:
- Primary quote feed: Eastmoney lightweight batch API (`push2.eastmoney.com/api/qt/ulist.np/get`)
- Backup / reconciliation feeds: Tencent (`qt.gtimg.cn`) and Sina (`hq.sinajs.cn`)
- Sector heat boards: Eastmoney (`_em`) and Tonghuashun (`_ths`, via AKShare)
- Strict sanitization: never emits raw Chinese DataFrame columns, NaN, Inf, or "--"
- Anti-ban rate-limit guard: Beijing-time A-share session awareness (09:15-11:30, 13:00-15:00),
  off-hours close-cache short-circuit (0 network calls), 3s watchlist TTL, 20s board TTL.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Literal

import requests

TZ_CN = timezone(timedelta(hours=8))
APP_ROOT = Path(__file__).resolve().parents[1]
CN_CALENDAR_PATH = APP_ROOT / "backend" / "cn_market_calendar.json"

BoardType = Literal["MAIN_10", "GEM_STAR_20", "BSE_30", "ST_5"]
QuoteStatus = Literal["TRADING", "AUCTION", "SUSPENDED", "CLOSED"]

WATCHLIST_TTL_SEC = 3.0
BOARD_TTL_SEC = 20.0

EM_ULIST_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"
EM_UT_TOKEN = "bd1d9ddb04089700cf9c27f6f7426281"
TENCENT_QT_URL = "http://qt.gtimg.cn/q="
SINA_HQ_URL = "https://hq.sinajs.cn/list="

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Connection": "close",
}

_SIX_DIGIT_RE = re.compile(r"(\d{6})")
_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ST_NAME_RE = re.compile(r"(?:^\*?S?ST|退市|退$)", re.IGNORECASE)

_HOLIDAY_CACHE: set[str] | None = None


def _load_cn_holidays() -> set[str]:
    global _HOLIDAY_CACHE
    if _HOLIDAY_CACHE is not None:
        return _HOLIDAY_CACHE
    holidays: set[str] = set()
    try:
        if CN_CALENDAR_PATH.is_file():
            raw = json.loads(CN_CALENDAR_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in ("holidays", "closed_dates"):
                    vals = raw.get(key)
                    if isinstance(vals, list):
                        holidays.update(str(v)[:10] for v in vals if v)
                for year_val in raw.values():
                    if isinstance(year_val, list):
                        holidays.update(str(v)[:10] for v in year_val if isinstance(v, str) and len(v) >= 10)
    except Exception:
        pass
    _HOLIDAY_CACHE = holidays
    return holidays


def is_cn_trading_day_local(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    return d.isoformat() not in _load_cn_holidays()


def is_cn_trading_hours(dt_cn: datetime | None = None) -> bool:
    """True during Beijing-time A-share sessions: trading weekdays 09:15-11:30 and 13:00-15:00."""
    now = dt_cn.astimezone(TZ_CN) if dt_cn is not None else datetime.now(TZ_CN)
    if not is_cn_trading_day_local(now.date()):
        return False
    mins = now.hour * 60 + now.minute
    return (9 * 60 + 15 <= mins <= 11 * 60 + 30) or (13 * 60 <= mins <= 15 * 60)


def get_cn_session_status(dt_cn: datetime | None = None) -> Literal["AUCTION", "TRADING", "CLOSED"]:
    now = dt_cn.astimezone(TZ_CN) if dt_cn is not None else datetime.now(TZ_CN)
    if not is_cn_trading_day_local(now.date()):
        return "CLOSED"
    mins = now.hour * 60 + now.minute
    if 9 * 60 + 15 <= mins < 9 * 60 + 25:
        return "AUCTION"
    if (9 * 60 + 25 <= mins <= 11 * 60 + 30) or (13 * 60 <= mins <= 15 * 60):
        return "TRADING"
    return "CLOSED"


def normalize_cn_code(raw: str) -> str:
    """Normalize any A-share ticker format ('600519.SH', 'sh600519', '600519') into 6 pure digits."""
    m = _SIX_DIGIT_RE.search(str(raw or "").strip())
    if not m:
        raise ValueError(f"Invalid A-share 6-digit code: {raw!r}")
    return m.group(1)


def detect_cn_board(code: str, name: str = "") -> BoardType:
    """Classify A-share board & daily price limit band."""
    c = normalize_cn_code(code)
    clean_name = str(name or "").strip().upper()
    if c.startswith(("8", "920", "43")):
        return "BSE_30"
    if c.startswith(("300", "301", "688", "689")):
        return "GEM_STAR_20"
    if _ST_NAME_RE.search(clean_name):
        return "ST_5"
    return "MAIN_10"


def board_limit_ratio(board: BoardType) -> float:
    return {
        "ST_5": 0.05,
        "MAIN_10": 0.10,
        "GEM_STAR_20": 0.20,
        "BSE_30": 0.30,
    }[board]


def calc_cn_limit_band(prev_close: float, board: BoardType) -> tuple[float, float]:
    """Compute exact A-share rounded limit-down and limit-up prices (ROUND_HALF_UP to 0.01 CNY)."""
    if not (math.isfinite(prev_close) and prev_close > 0):
        raise ValueError(f"prev_close must be positive finite float, got {prev_close!r}")
    ratio = Decimal(str(board_limit_ratio(board)))
    pc = Decimal(str(prev_close))
    up = float((pc * (Decimal("1") + ratio)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    down = float((pc * (Decimal("1") - ratio)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return down, up


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        s = raw.strip().replace(",", "").replace("%", "")
        if not s or s in {"-", "--", "N/A", "nan", "NaN", "inf", "-inf", "Infinity", "-Infinity", "None"}:
            return None
        raw = s
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _reconcile_volume_shares(raw_vol: float | None, price: float, amount_cny: float, code: str) -> int:
    """Convert raw volume (lots or shares depending on feed/board) into integer shares."""
    if raw_vol is None or not math.isfinite(raw_vol) or raw_vol <= 0:
        return 0
    if amount_cny > 0 and price > 0:
        implied_shares = amount_cny / price
        if implied_shares > 0:
            err_as_lots = abs((raw_vol * 100.0) / implied_shares - 1.0)
            err_as_shares = abs(raw_vol / implied_shares - 1.0)
            return int(round(raw_vol * 100.0 if err_as_lots < err_as_shares else raw_vol))
    # Fallback when amount is zero: STAR board Tencent reports shares, others report lots
    return int(round(raw_vol if code.startswith("688") else raw_vol * 100.0))


@dataclass(frozen=True)
class NormalizedQuote:
    """Canonical strongly-typed A-share quote contract (zero NaN/Inf/'--'/Chinese keys)."""

    code: str
    name: str
    board: BoardType
    status: QuoteStatus
    price: float
    prev_close: float
    pct_chg: float
    amount_cny: float
    volume_shares: int
    source: str
    as_of: str
    is_new_listing: bool = False

    def __post_init__(self) -> None:
        if not re.fullmatch(r"\d{6}", self.code):
            raise ValueError(f"NormalizedQuote.code must be 6 digits, got {self.code!r}")
        if self.board not in ("MAIN_10", "GEM_STAR_20", "BSE_30", "ST_5"):
            raise ValueError(f"Invalid board: {self.board!r}")
        if self.status not in ("TRADING", "AUCTION", "SUSPENDED", "CLOSED"):
            raise ValueError(f"Invalid status: {self.status!r}")
        for fname in ("price", "prev_close", "pct_chg", "amount_cny"):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"NormalizedQuote.{fname} must be finite number, got {val!r}")
        if self.price <= 0 or self.prev_close <= 0:
            raise ValueError(f"price ({self.price}) and prev_close ({self.prev_close}) must be > 0")
        if self.amount_cny < 0 or self.volume_shares < 0:
            raise ValueError(f"amount_cny ({self.amount_cny}) and volume_shares ({self.volume_shares}) must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for k, v in payload.items():
            if _CHINESE_CHAR_RE.search(k):
                raise ValueError(f"Chinese key forbidden in NormalizedQuote payload: {k!r}")
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"Non-finite float forbidden in {k}: {v!r}")
            if isinstance(v, str) and v.strip() == "--":
                raise ValueError(f"Placeholder '--' forbidden in {k}")
        return payload


@dataclass(frozen=True)
class NormalizedBoardItem:
    """Canonical English-keyed sector/concept hot board item (Eastmoney _em or THS _ths)."""

    board_code: str
    name: str
    kind: Literal["industry", "concept"]
    source: Literal["eastmoney_em", "ths"]
    pct_chg: float
    net_inflow_cny: float | None = None
    leader_name: str = ""
    leader_pct_chg: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip() or self.name.strip() == "--":
            raise ValueError(f"Invalid board name: {self.name!r}")
        if not math.isfinite(self.pct_chg):
            raise ValueError(f"Invalid board pct_chg: {self.pct_chg!r}")
        if self.net_inflow_cny is not None and not math.isfinite(self.net_inflow_cny):
            raise ValueError(f"Invalid net_inflow_cny: {self.net_inflow_cny!r}")
        if self.leader_pct_chg is not None and not math.isfinite(self.leader_pct_chg):
            raise ValueError(f"Invalid leader_pct_chg: {self.leader_pct_chg!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_raw_quote(
    *,
    code: str,
    name: str,
    raw_price: Any,
    raw_prev_close: Any,
    raw_pct_chg: Any,
    raw_amount_cny: Any,
    raw_volume: Any,
    source: str,
    as_of: str,
    session_status: Literal["AUCTION", "TRADING", "CLOSED"] | None = None,
    volume_is_shares: bool | None = None,
    explicit_suspended: bool = False,
    is_new_listing: bool = False,
) -> NormalizedQuote:
    """Sanitize raw feed fields into a validated NormalizedQuote (handling NaN/'--'/suspended cleanly)."""
    norm_code = normalize_cn_code(code)
    clean_name = str(name or norm_code).strip()
    if not clean_name or clean_name == "--":
        clean_name = norm_code
    board = detect_cn_board(norm_code, clean_name)

    prev_close = _parse_finite_float(raw_prev_close)
    price = _parse_finite_float(raw_price)
    pct_chg = _parse_finite_float(raw_pct_chg)
    amount_cny = _parse_finite_float(raw_amount_cny)
    vol_num = _parse_finite_float(raw_volume)

    if prev_close is None or prev_close <= 0:
        raise ValueError(f"{norm_code} ({source}): invalid prev_close={raw_prev_close!r}")

    sess = session_status or get_cn_session_status()
    no_trade_price = price is None or price <= 0
    zero_turnover = (amount_cny is None or amount_cny <= 0) and (vol_num is None or vol_num <= 0)

    if explicit_suspended or no_trade_price:
        status: QuoteStatus = "AUCTION" if (sess == "AUCTION" and not explicit_suspended) else "SUSPENDED"
        return NormalizedQuote(
            code=norm_code,
            name=clean_name,
            board=board,
            status=status,
            price=round(prev_close, 4),
            prev_close=round(prev_close, 4),
            pct_chg=0.0,
            amount_cny=0.0,
            volume_shares=0,
            source=source,
            as_of=as_of,
            is_new_listing=is_new_listing,
        )

    eff_amount = max(0.0, float(amount_cny)) if amount_cny is not None else 0.0
    if volume_is_shares is True:
        eff_vol = int(round(max(0.0, vol_num or 0.0)))
    elif volume_is_shares is False:
        eff_vol = int(round(max(0.0, vol_num or 0.0) * 100.0))
    else:
        eff_vol = _reconcile_volume_shares(vol_num, price, eff_amount, norm_code)

    if pct_chg is None:
        pct_chg = ((price - prev_close) / prev_close) * 100.0

    # Distinguish suspended stocks that still carry prev_close with zero volume during active trading
    if zero_turnover and abs(price - prev_close) < 1e-6:
        status = "AUCTION" if sess == "AUCTION" else "SUSPENDED"
    else:
        status = sess

    return NormalizedQuote(
        code=norm_code,
        name=clean_name,
        board=board,
        status=status,
        price=round(price, 4),
        prev_close=round(prev_close, 4),
        pct_chg=round(pct_chg, 2),
        amount_cny=round(eff_amount, 2),
        volume_shares=eff_vol,
        source=source,
        as_of=as_of,
        is_new_listing=is_new_listing,
    )


def _to_em_secid(code: str) -> str:
    c = normalize_cn_code(code)
    # Eastmoney secid: 1 = Shanghai (6xx/5xx), 0 = Shenzhen (0xx/3xx) & Beijing (8xx/920/43x)
    return f"1.{c}" if c.startswith(("5", "6", "900")) else f"0.{c}"


def _to_prefixed_code(code: str) -> str:
    c = normalize_cn_code(code)
    if c.startswith(("5", "6", "900")):
        return f"sh{c}"
    if c.startswith(("8", "920", "43")):
        return f"bj{c}"
    return f"sz{c}"


def fetch_em_quotes_normalized(
    codes: list[str],
    *,
    now_cn: datetime | None = None,
    timeout: tuple[float, float] = (3.0, 5.5),
) -> dict[str, NormalizedQuote]:
    """Primary lightweight batch quote adapter via Eastmoney ulist.np API."""
    if not codes:
        return {}
    norm_codes = [normalize_cn_code(c) for c in codes]
    secids = ",".join(_to_em_secid(c) for c in norm_codes)
    now_dt = now_cn.astimezone(TZ_CN) if now_cn is not None else datetime.now(TZ_CN)
    as_of = now_dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    sess = get_cn_session_status(now_dt)

    headers = {**_BROWSER_HEADERS, "Referer": "https://quote.eastmoney.com/"}
    resp = requests.get(
        EM_ULIST_URL,
        params={
            "fltt": 2,
            "invt": 2,
            "ut": EM_UT_TOKEN,
            "secids": secids,
            "fields": "f12,f14,f2,f3,f5,f6,f18,f148",
        },
        headers=headers,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    diff = ((payload or {}).get("data") or {}).get("diff") or []

    out: dict[str, NormalizedQuote] = {}
    for row in diff:
        if not isinstance(row, dict):
            continue
        raw_code = str(row.get("f12") or "").strip()
        if not raw_code:
            continue
        try:
            q = normalize_raw_quote(
                code=raw_code,
                name=str(row.get("f14") or raw_code),
                raw_price=row.get("f2"),
                raw_prev_close=row.get("f18"),
                raw_pct_chg=row.get("f3"),
                raw_amount_cny=row.get("f6"),  # Eastmoney f6 is already in CNY Yuan
                raw_volume=row.get("f5"),      # Reconciled dynamically against amount_cny / price
                source="eastmoney",
                as_of=as_of,
                session_status=sess,
            )
            out[q.code] = q
        except ValueError:
            continue
    return out


def fetch_tencent_quotes_normalized(
    codes: list[str],
    *,
    now_cn: datetime | None = None,
    timeout: tuple[float, float] = (3.0, 5.5),
) -> dict[str, NormalizedQuote]:
    """Backup / dual-source reconciliation adapter via Tencent qt.gtimg.cn (amt in 万元 -> *10000)."""
    if not codes:
        return {}
    norm_codes = [normalize_cn_code(c) for c in codes]
    prefixed = [_to_prefixed_code(c) for c in norm_codes]
    now_dt = now_cn.astimezone(TZ_CN) if now_cn is not None else datetime.now(TZ_CN)
    as_of = now_dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    sess = get_cn_session_status(now_dt)

    resp = requests.get(
        TENCENT_QT_URL + ",".join(prefixed),
        headers=_BROWSER_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    resp.encoding = "gbk"

    out: dict[str, NormalizedQuote] = {}
    for line in resp.text.splitlines():
        if "=" not in line or "~" not in line:
            continue
        _, rhs = line.split("=", 1)
        parts = rhs.strip().strip('";').split("~")
        if len(parts) < 38:
            continue
        raw_code = parts[2].strip()
        if not _SIX_DIGIT_RE.fullmatch(raw_code):
            continue
        amt_wan = _parse_finite_float(parts[37])
        amt_cny = amt_wan * 10000.0 if amt_wan is not None else None
        try:
            q = normalize_raw_quote(
                code=raw_code,
                name=parts[1].strip(),
                raw_price=parts[3],
                raw_prev_close=parts[4],
                raw_pct_chg=parts[32],
                raw_amount_cny=amt_cny,
                raw_volume=parts[36],
                source="tencent",
                as_of=as_of,
                session_status=sess,
            )
            out[q.code] = q
        except ValueError:
            continue
    return out


def fetch_sina_quotes_normalized(
    codes: list[str],
    *,
    now_cn: datetime | None = None,
    timeout: tuple[float, float] = (3.0, 5.5),
) -> dict[str, NormalizedQuote]:
    """Secondary backup adapter via Sina hq.sinajs.cn (volume in shares, amount in CNY Yuan)."""
    if not codes:
        return {}
    norm_codes = [normalize_cn_code(c) for c in codes]
    prefixed = [_to_prefixed_code(c) for c in norm_codes]
    now_dt = now_cn.astimezone(TZ_CN) if now_cn is not None else datetime.now(TZ_CN)
    as_of = now_dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    sess = get_cn_session_status(now_dt)

    resp = requests.get(
        SINA_HQ_URL + ",".join(prefixed),
        headers={**_BROWSER_HEADERS, "Referer": "https://finance.sina.com.cn/"},
        timeout=timeout,
    )
    resp.raise_for_status()
    resp.encoding = "gbk"

    out: dict[str, NormalizedQuote] = {}
    for line in resp.text.splitlines():
        if '="' not in line:
            continue
        lhs, rhs = line.split('="', 1)
        m = _SIX_DIGIT_RE.search(lhs)
        if not m:
            continue
        raw_code = m.group(1)
        parts = rhs.split('";')[0].split(",")
        if len(parts) < 10:
            continue
        try:
            q = normalize_raw_quote(
                code=raw_code,
                name=parts[0].strip(),
                raw_price=parts[3],
                raw_prev_close=parts[2],
                raw_pct_chg=None,  # Derived deterministically from (price - prev_close) / prev_close * 100
                raw_amount_cny=parts[9],
                raw_volume=parts[8],
                source="sina",
                as_of=as_of,
                session_status=sess,
                volume_is_shares=True,
            )
            out[q.code] = q
        except ValueError:
            continue
    return out


def fetch_cn_quotes_with_fallback(
    codes: list[str],
    *,
    now_cn: datetime | None = None,
) -> tuple[dict[str, NormalizedQuote], str]:
    """Fetch quotes from Eastmoney primary; automatically degrade to Tencent then Sina on failure."""
    for name, fn in (
        ("eastmoney", fetch_em_quotes_normalized),
        ("tencent", fetch_tencent_quotes_normalized),
        ("sina", fetch_sina_quotes_normalized),
    ):
        try:
            res = fn(codes, now_cn=now_cn)
            if res:
                return res, name
        except Exception:
            continue
    return {}, "unavailable"


def fetch_em_boards_normalized(
    kind: Literal["industry", "concept"] = "industry",
    top_n: int = 12,
) -> list[NormalizedBoardItem]:
    """Fetch Eastmoney (_em) industry/concept hot boards as clean NormalizedBoardItem list."""
    from backend.eastmoney_cn import fetch_cn_em_boards

    rows = fetch_cn_em_boards(kind=kind, top_n=top_n, descending=True, force=True, allow_in_pytest=True)
    out: list[NormalizedBoardItem] = []
    for r in rows:
        chg = _parse_finite_float(r.get("change"))
        if chg is None:
            continue
        inflow = _parse_finite_float(r.get("net_inflow"))
        lead_chg = _parse_finite_float(r.get("leader_change"))
        out.append(
            NormalizedBoardItem(
                board_code=str(r.get("bk_code") or ""),
                name=str(r.get("name") or "").strip(),
                kind=kind,
                source="eastmoney_em",
                pct_chg=round(chg, 2),
                net_inflow_cny=round(inflow, 2) if inflow is not None else None,
                leader_name=str(r.get("leader_name") or "").strip(),
                leader_pct_chg=round(lead_chg, 2) if lead_chg is not None else None,
            )
        )
    return out


def fetch_ths_boards_normalized(
    kind: Literal["industry", "concept"] = "industry",
    top_n: int = 12,
) -> list[NormalizedBoardItem]:
    """Fetch Tonghuashun (_ths) industry/concept hot boards via AKShare with zero Chinese column leaks."""
    import akshare as ak

    if kind == "industry":
        df = ak.stock_board_industry_summary_ths()
        name_col = "板块"
        chg_col = "涨跌幅"
        inflow_col = "净流入"
        lead_col = "领涨股"
        lead_chg_col = "领涨股-涨跌幅"
    else:
        df = ak.stock_board_concept_name_ths()
        name_col = "name" if "name" in df.columns else "概念名称"
        chg_col = "涨跌幅" if "涨跌幅" in df.columns else None
        inflow_col = None
        lead_col = None
        lead_chg_col = None

    if df is None or df.empty:
        return []

    out: list[NormalizedBoardItem] = []
    for idx, row in df.head(top_n * 2).iterrows():
        bname = str(row.get(name_col, "") or "").strip()
        if not bname or bname == "--":
            continue
        chg = _parse_finite_float(row.get(chg_col)) if chg_col else 0.0
        if chg is None:
            continue
        inflow_yi = _parse_finite_float(row.get(inflow_col)) if inflow_col else None
        inflow_cny = round(inflow_yi * 1e8, 2) if inflow_yi is not None else None
        lead_name = str(row.get(lead_col, "") or "").strip() if lead_col else ""
        if lead_name == "--":
            lead_name = ""
        lead_chg = _parse_finite_float(row.get(lead_chg_col)) if lead_chg_col else None
        bcode = str(row.get("code", "") or f"THS_{kind[:3].upper()}_{idx}").strip()
        out.append(
            NormalizedBoardItem(
                board_code=bcode,
                name=bname,
                kind=kind,
                source="ths",
                pct_chg=round(chg, 2),
                net_inflow_cny=inflow_cny,
                leader_name=lead_name,
                leader_pct_chg=round(lead_chg, 2) if lead_chg is not None else None,
            )
        )
        if len(out) >= top_n:
            break
    return out


class CNQuoteCacheGuard:
    """Rate-limit & trading-hours cache guard (3s watchlist TTL, 20s board TTL, off-hours close-cache)."""

    def __init__(
        self,
        *,
        watchlist_ttl_sec: float = WATCHLIST_TTL_SEC,
        board_ttl_sec: float = BOARD_TTL_SEC,
        clock_fn: Callable[[], datetime] | None = None,
        mono_fn: Callable[[], float] | None = None,
    ) -> None:
        self.watchlist_ttl_sec = watchlist_ttl_sec
        self.board_ttl_sec = board_ttl_sec
        self._clock_fn = clock_fn or (lambda: datetime.now(TZ_CN))
        self._mono_fn = mono_fn or time.monotonic
        self._lock = threading.RLock()
        self._quote_cache: dict[str, tuple[float, dict[str, NormalizedQuote]]] = {}
        self._board_cache: dict[str, tuple[float, list[NormalizedBoardItem]]] = {}

    def get_quotes(
        self,
        codes: list[str],
        fetcher: Callable[[list[str]], dict[str, NormalizedQuote]],
    ) -> tuple[dict[str, NormalizedQuote], bool]:
        """Return (quotes, served_from_cache). Stops external polling off-hours if close cache exists."""
        norm_codes = sorted({normalize_cn_code(c) for c in codes})
        key = ",".join(norm_codes)
        now_cn = self._clock_fn()
        now_m = self._mono_fn()

        with self._lock:
            hit = self._quote_cache.get(key)
            if hit is not None:
                ts_m, cached_data = hit
                if not is_cn_trading_hours(now_cn):
                    return dict(cached_data), True
                if (now_m - ts_m) < self.watchlist_ttl_sec:
                    return dict(cached_data), True

        fresh = fetcher(norm_codes)
        with self._lock:
            if fresh:
                self._quote_cache[key] = (self._mono_fn(), dict(fresh))
            elif hit is not None:
                return dict(hit[1]), True
        return dict(fresh), False

    def get_boards(
        self,
        kind: Literal["industry", "concept"],
        fetcher: Callable[[Literal["industry", "concept"]], list[NormalizedBoardItem]],
    ) -> tuple[list[NormalizedBoardItem], bool]:
        """Return (boards, served_from_cache) with 20s intraday TTL and off-hours close-cache hold."""
        now_cn = self._clock_fn()
        now_m = self._mono_fn()

        with self._lock:
            hit = self._board_cache.get(kind)
            if hit is not None:
                ts_m, cached_rows = hit
                if not is_cn_trading_hours(now_cn):
                    return list(cached_rows), True
                if (now_m - ts_m) < self.board_ttl_sec:
                    return list(cached_rows), True

        fresh = fetcher(kind)
        with self._lock:
            if fresh:
                self._board_cache[kind] = (self._mono_fn(), list(fresh))
            elif hit is not None:
                return list(hit[1]), True
        return list(fresh), False
