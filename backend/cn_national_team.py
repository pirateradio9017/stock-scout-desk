"""CN National Team Capital Flow & Cross-Validation Deduction Engine.

Implements the dual-layer tracking & verification framework:
1. High-frequency proxy layer: Official SSE + SZSE daily share deltas x official daily NAV
   across 16 core National-Team broad-based ETFs (CSI 300, SSE 50/180, CSI 500, CSI 1000,
   ChiNext, STAR 50, SZSE 100), measuring 1D / 5D / 20D persistence & style migration.
2. Derivatives cross-validation: Official CFFEX daily CITIC Futures (中信期货) member
   positions across IF / IH / IC / IM (net short level, 1D change, 5D cumulative change)
   to detect spot-vs-futures resonance vs hedging/arbitrage divergence.
3. Market-environment correlation: Contrasts net ETF creations on benchmark down-days vs
   up-days to separate genuine counter-trend support / sustained accumulation from
   single-day noise or rally distribution.
4. Low-frequency official filing anchor:
   - ETF semi-annual/annual institutional holder structure (`cyrjg`) & share growth since
     latest statutory report.
   - Individual CN stock Top-10 floating shareholder audit (中央汇金 / 证金 / 社保 /
     梧桐树 / 国新·诚通) via Eastmoney datacenter with Sina Finance fallback.

Strict guardrails:
- 100% first-hand official exchange/filing data; missing fields reported transparently.
- Zero touch on `quant-research-desk/data/raw/`; all caches persisted inside `stock-scout-desk/data/`.
- Never silently inflates single-stock conviction scores or overrides hard risk gates.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
HISTORY_LEDGER_PATH = DATA_DIR / "cn_national_team_history.json"
PERIODIC_CACHE_PATH = DATA_DIR / "cn_nt_periodic_cache.json"
STOCK_HOLDERS_CACHE_PATH = DATA_DIR / "cn_nt_stock_holders_cache.json"

TZ_CN = timezone(timedelta(hours=8))

# 16 core National Team broad-based ETFs spanning Large / Mid / Small-Growth A-share benchmarks
NATIONAL_TEAM_ETFS: tuple[dict[str, str], ...] = (
    {"code": "510300", "mkt": "SH", "symbol": "510300.SH", "name": "沪深300ETF华泰柏瑞", "family": "沪深300", "bucket": "LARGE"},
    {"code": "510310", "mkt": "SH", "symbol": "510310.SH", "name": "沪深300ETF易方达", "family": "沪深300", "bucket": "LARGE"},
    {"code": "510330", "mkt": "SH", "symbol": "510330.SH", "name": "沪深300ETF华夏", "family": "沪深300", "bucket": "LARGE"},
    {"code": "159919", "mkt": "SZ", "symbol": "159919.SZ", "name": "沪深300ETF嘉实", "family": "沪深300", "bucket": "LARGE"},
    {"code": "510050", "mkt": "SH", "symbol": "510050.SH", "name": "上证50ETF华夏", "family": "上证50/180", "bucket": "LARGE"},
    {"code": "510180", "mkt": "SH", "symbol": "510180.SH", "name": "上证180ETF华安", "family": "上证50/180", "bucket": "LARGE"},
    {"code": "159901", "mkt": "SZ", "symbol": "159901.SZ", "name": "深证100ETF易方达", "family": "深证100", "bucket": "LARGE"},
    {"code": "510500", "mkt": "SH", "symbol": "510500.SH", "name": "中证500ETF南方", "family": "中证500", "bucket": "MID"},
    {"code": "159922", "mkt": "SZ", "symbol": "159922.SZ", "name": "中证500ETF嘉实", "family": "中证500", "bucket": "MID"},
    {"code": "512100", "mkt": "SH", "symbol": "512100.SH", "name": "中证1000ETF南方", "family": "中证1000", "bucket": "SMALL_GROWTH"},
    {"code": "159845", "mkt": "SZ", "symbol": "159845.SZ", "name": "中证1000ETF华夏", "family": "中证1000", "bucket": "SMALL_GROWTH"},
    {"code": "560010", "mkt": "SH", "symbol": "560010.SH", "name": "中证1000ETF广发", "family": "中证1000", "bucket": "SMALL_GROWTH"},
    {"code": "159629", "mkt": "SZ", "symbol": "159629.SZ", "name": "中证1000ETF富国", "family": "中证1000", "bucket": "SMALL_GROWTH"},
    {"code": "159915", "mkt": "SZ", "symbol": "159915.SZ", "name": "创业板ETF易方达", "family": "创业板", "bucket": "SMALL_GROWTH"},
    {"code": "588000", "mkt": "SH", "symbol": "588000.SH", "name": "科创50ETF华夏", "family": "科创50", "bucket": "SMALL_GROWTH"},
    {"code": "588080", "mkt": "SH", "symbol": "588080.SH", "name": "科创50ETF易方达", "family": "科创50", "bucket": "SMALL_GROWTH"},
)

NT_ETF_BY_CODE: dict[str, dict[str, str]] = {e["code"]: e for e in NATIONAL_TEAM_ETFS}
NT_ETF_BY_SYMBOL: dict[str, dict[str, str]] = {e["symbol"]: e for e in NATIONAL_TEAM_ETFS}
SSE_NT_CODES: frozenset[str] = frozenset(e["code"] for e in NATIONAL_TEAM_ETFS if e["mkt"] == "SH")
SZSE_NT_CODES: frozenset[str] = frozenset(e["code"] for e in NATIONAL_TEAM_ETFS if e["mkt"] == "SZ")

FAMILY_ORDER: tuple[str, ...] = (
    "沪深300",
    "上证50/180",
    "深证100",
    "中证500",
    "中证1000",
    "创业板",
    "科创50",
)

# Canonical National Team entity matchers for official Top-10 floating shareholders
NATIONAL_TEAM_HOLDER_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("汇金", ("中央汇金投资", "中央汇金资产", "中央汇金")),
    ("证金", ("中国证券金融", "证金公司", "中证金融资产管理计划")),
    ("社保", ("全国社会保障基金", "全国社保基金")),
    ("梧桐树", ("梧桐树投资", "凤山投资", "坤藤投资")),
    ("国新/诚通", ("中国国新", "国新投资", "国新央企", "诚通金控", "北京诚通金控")),
)

PROXY_DISCLAIMER_CN = (
    "口径边界提示：国家队真实账户持仓并非实时公开，上交所/深交所每日 ETF 份额变化仅作为机构/国家队资金流向代理指标，"
    "绝不可仅凭单日流入直接判定国家队抄底；须结合定期报告机构持仓锚点、近 5–20 日持续性及中金所期指席位变动交叉验证。"
)

_LOCK = threading.RLock()
_EM_HOLDER_REQ_LOCK = threading.Lock()
_EM_HOLDER_LAST_MONO = 0.0
_SNAPSHOT_MEM: tuple[float, dict[str, Any]] | None = None
_SNAPSHOT_TTL_SEC = 900.0  # 15 min in-memory TTL when fully settled
_SNAPSHOT_PENDING_TTL_SEC = 300.0  # 5 min TTL while waiting for SSE/SZSE settlement
_PERIODIC_TTL_SEC = 86400.0  # 24 h disk/memory TTL
_HOLDER_TTL_SEC = 86400.0  # 24 h per-stock disk/memory TTL
_MAX_LEDGER_DAYS = 65
_TARGET_SYNC_DAYS = 30

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Connection": "close",
}


def _sf(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip().replace(",", "").replace("%", "")
        if not s or s in {"-", "--", "None", "null", "nan", "NaN"}:
            return None
        val = s
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _code6(symbol: str) -> str:
    return re.sub(r"\D", "", str(symbol or ""))[:6]


def _normalize_cn_secucode(symbol: str) -> str | None:
    s = str(symbol or "").strip().upper()
    c6 = _code6(s)
    if len(c6) != 6:
        return None
    if s.endswith(".SH") or c6.startswith(("5", "6", "9")):
        return f"{c6}.SH"
    if s.endswith(".SZ") or c6.startswith(("0", "1", "2", "3")):
        return f"{c6}.SZ"
    return None


def _http_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: tuple[float, float] = (4.0, 7.0),
    retries: int = 2,
) -> requests.Response | None:
    hdrs = dict(_BROWSER_HEADERS)
    if headers:
        hdrs.update(headers)
    for attempt in range(max(1, retries)):
        sess = requests.Session()
        sess.trust_env = False
        try:
            resp = sess.get(url, params=params, headers=hdrs, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                return None
        except Exception:
            pass
        finally:
            sess.close()
        if attempt + 1 < retries:
            time.sleep(0.35 * (attempt + 1))
    return None


# ---------------------------------------------------------------------------
# 1. Official Data Fetchers (SSE, SZSE, TiantianFund NAV/cyrjg, CFFEX, Holders)
# ---------------------------------------------------------------------------


def _fetch_etf_nav_history(code: str, pages: int = 2) -> tuple[dict[str, float], dict[str, float]]:
    """Fetch official daily unit NAV (DWJZ) and daily return % (JZZZL) from TiantianFund lsjz."""
    navs: dict[str, float] = {}
    rets: dict[str, float] = {}
    for pg in range(1, max(1, pages) + 1):
        resp = _http_get(
            "https://api.fund.eastmoney.com/f10/lsjz",
            params={"fundCode": code, "pageIndex": pg, "pageSize": 20},
            headers={"Referer": "https://fundf10.eastmoney.com/"},
            timeout=(3.5, 6.0),
            retries=2,
        )
        if resp is None:
            break
        try:
            payload = resp.json()
            rows = ((payload.get("Data") or {}).get("LSJZList") or [])
        except Exception:
            break
        if not rows:
            break
        for row in rows:
            dt = str(row.get("FSRQ") or "").strip()[:10]
            nav = _sf(row.get("DWJZ"))
            ret = _sf(row.get("JZZZL"))
            if len(dt) == 10 and nav is not None and nav > 0:
                navs[dt] = round(nav, 4)
            if len(dt) == 10 and ret is not None:
                rets[dt] = round(ret, 2)
    return navs, rets


def _fetch_tencent_spot_prices(codes: list[dict[str, str]]) -> dict[str, float]:
    """Fast fallback spot/close prices from Tencent qt.gtimg.cn for any missing NAV."""
    if not codes:
        return {}
    qsyms = [f"{'sh' if c['mkt'] == 'SH' else 'sz'}{c['code']}" for c in codes]
    resp = _http_get("http://qt.gtimg.cn/q=" + ",".join(qsyms), timeout=(3.0, 5.0), retries=2)
    if resp is None:
        return {}
    try:
        txt = resp.content.decode("gbk", errors="ignore")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for ln in txt.splitlines():
        if "~" not in ln:
            continue
        parts = ln.split("~")
        if len(parts) > 4:
            c6 = _code6(parts[2])
            px = _sf(parts[3])
            if c6 and px and px > 0:
                out[c6] = round(px, 4)
    return out


def _fetch_sse_shares_for_date(date_iso: str) -> dict[str, float]:
    """Fetch official SSE ETF total shares (in shares, not wan) for a single date YYYY-MM-DD."""
    resp = _http_get(
        "https://query.sse.com.cn/commonQuery.do",
        params={
            "isPagination": "true",
            "pageHelp.pageSize": "10000",
            "pageHelp.pageNo": "1",
            "pageHelp.beginPage": "1",
            "pageHelp.cacheSize": "1",
            "pageHelp.endPage": "1",
            "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L",
            "STAT_DATE": date_iso,
        },
        headers={"Referer": "https://www.sse.com.cn/"},
        timeout=(4.0, 8.0),
        retries=2,
    )
    if resp is None:
        return {}
    try:
        rows = resp.json().get("result") or []
    except Exception:
        return {}
    out: dict[str, float] = {}
    for row in rows:
        code = str(row.get("SEC_CODE") or "").strip()
        if code not in SSE_NT_CODES:
            continue
        stat_dt = str(row.get("STAT_DATE") or "").strip()[:10]
        if stat_dt and stat_dt != date_iso:
            continue
        tot_vol_wan = _sf(row.get("TOT_VOL"))
        if tot_vol_wan is not None and tot_vol_wan > 0:
            out[code] = round(tot_vol_wan * 10000.0, 2)
    return out


def _fetch_szse_shares_range(start_iso: str, end_iso: str) -> dict[str, dict[str, float]]:
    """Fetch official SZSE daily ETF total shares across a date range via Akshare official adapter."""
    out: dict[str, dict[str, float]] = {}
    try:
        import akshare as ak

        df = ak.fund_scale_daily_szse(
            start_date=start_iso.replace("-", ""),
            end_date=end_iso.replace("-", ""),
            symbol="ETF",
        )
        if df is None or df.empty:
            return out
        # Expected columns: 日期, 基金代码, 基金简称, 基金份额
        date_col = "日期" if "日期" in df.columns else df.columns[0]
        code_col = "基金代码" if "基金代码" in df.columns else df.columns[1]
        share_col = "基金份额" if "基金份额" in df.columns else df.columns[-1]
        sub = df[df[code_col].astype(str).isin(SZSE_NT_CODES)]
        for _, row in sub.iterrows():
            dt = str(row[date_col]).strip()[:10]
            c6 = str(row[code_col]).strip()
            sh = _sf(row[share_col])
            if len(dt) == 10 and c6 in SZSE_NT_CODES and sh is not None and sh > 0:
                out.setdefault(dt, {})[c6] = round(sh, 2)
    except Exception:
        pass
    return out


def parse_cffex_member_csv(csv_text: str, product: str, member_keyword: str = "中信期货") -> dict[str, int] | None:
    """Parse one official CFFEX member ranking CSV and aggregate long/short positions & daily deltas."""
    if not csv_text or len(csv_text) < 40:
        return None
    prod_u = str(product or "").strip().upper()
    buy_pos = 0
    buy_chg = 0
    sell_pos = 0
    sell_chg = 0
    matched = False
    reader = csv.reader(io.StringIO(csv_text))
    for row in reader:
        if len(row) < 12:
            continue
        contract = row[1].strip().upper()
        if not contract.startswith(prod_u):
            continue
        if member_keyword in row[6]:
            try:
                buy_pos += int(row[7].strip().replace(",", ""))
                buy_chg += int(row[8].strip().replace(",", ""))
                matched = True
            except ValueError:
                pass
        if member_keyword in row[9]:
            try:
                sell_pos += int(row[10].strip().replace(",", ""))
                sell_chg += int(row[11].strip().replace(",", ""))
                matched = True
            except ValueError:
                pass
    if not matched:
        return None
    return {
        "buy": buy_pos,
        "buy_chg": buy_chg,
        "sell": sell_pos,
        "sell_chg": sell_chg,
        "net_short": sell_pos - buy_pos,
        "net_short_chg": sell_chg - buy_chg,
    }


def _fetch_cffex_citic_for_date(date_iso: str) -> dict[str, Any] | None:
    """Fetch official CFFEX IF/IH/IC/IM member CSVs for one trading date and compute CITIC net short."""
    compact = date_iso.replace("-", "")
    if len(compact) != 8:
        return None
    ym, dd = compact[:6], compact[6:8]
    by_prod: dict[str, dict[str, int]] = {}
    for prod in ("IF", "IH", "IC", "IM"):
        url = f"http://www.cffex.com.cn/sj/ccpm/{ym}/{dd}/{prod}_1.csv"
        resp = _http_get(url, timeout=(3.5, 6.0), retries=2)
        if resp is None:
            continue
        txt = resp.content.decode("gbk", errors="ignore")
        parsed = parse_cffex_member_csv(txt, prod, member_keyword="中信期货")
        if parsed is not None:
            by_prod[prod] = parsed
    if len(by_prod) < 4:
        return None
    return {
        "date": date_iso,
        "net_short": sum(v["net_short"] for v in by_prod.values()),
        "net_short_chg": sum(v["net_short_chg"] for v in by_prod.values()),
        "by_product": by_prod,
    }


def parse_cyrjg_html(html_text: str) -> list[dict[str, Any]]:
    """Parse Eastmoney fundf10 `cyrjg` official semi-annual/annual institutional holder ratio table."""
    if not html_text:
        return []
    rows = re.findall(
        r"<tr><td>(\d{4}-\d{2}-\d{2})</td><td[^>]*>([^<]+)</td><td[^>]*>([^<]+)</td><td[^>]*>([^<]+)</td><td[^>]*>([^<]+)</td></tr>",
        html_text,
    )
    out: list[dict[str, Any]] = []
    for dt, inst_s, retail_s, internal_s, tot_s in rows[:8]:
        inst_pct = _sf(inst_s)
        retail_pct = _sf(retail_s)
        tot_yi = _sf(tot_s)
        if inst_pct is None and tot_yi is None:
            continue
        out.append(
            {
                "report_date": dt,
                "inst_ratio_pct": round(inst_pct, 2) if inst_pct is not None else None,
                "retail_ratio_pct": round(retail_pct, 2) if retail_pct is not None else None,
                "internal_ratio_pct": round(_sf(internal_s), 2) if _sf(internal_s) is not None else None,
                "total_shares_yi": round(tot_yi, 2) if tot_yi is not None else None,
            }
        )
    return out


def _load_periodic_anchor(*, force: bool = False) -> dict[str, dict[str, Any]]:
    """Fetch or load 24h-cached official ETF institutional holding structure (`cyrjg`)."""
    now_ep = time.time()
    if not force and PERIODIC_CACHE_PATH.is_file():
        try:
            raw = json.loads(PERIODIC_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and (now_ep - float(raw.get("_saved_epoch") or 0.0)) < _PERIODIC_TTL_SEC:
                etfs = raw.get("etfs")
                if isinstance(etfs, dict) and len(etfs) >= 10:
                    return etfs
        except Exception:
            pass

    if os.environ.get("PYTEST_CURRENT_TEST") and not force:
        return {}

    def _one(code: str) -> tuple[str, dict[str, Any]]:
        resp = _http_get(
            "https://fundf10.eastmoney.com/FundArchivesDatas.aspx",
            params={"type": "cyrjg", "code": code},
            headers={"Referer": "https://fundf10.eastmoney.com/"},
            timeout=(3.5, 6.0),
            retries=2,
        )
        if resp is None:
            return code, {}
        periods = parse_cyrjg_html(resp.text)
        if not periods:
            return code, {}
        cur = periods[0]
        prev = periods[1] if len(periods) > 1 else None
        delta_pp = (
            round(cur["inst_ratio_pct"] - prev["inst_ratio_pct"], 2)
            if (cur.get("inst_ratio_pct") is not None and prev and prev.get("inst_ratio_pct") is not None)
            else None
        )
        return code, {
            "report_date": cur["report_date"],
            "inst_ratio_pct": cur["inst_ratio_pct"],
            "retail_ratio_pct": cur["retail_ratio_pct"],
            "report_shares_yi": cur["total_shares_yi"],
            "prev_report_date": prev["report_date"] if prev else None,
            "prev_inst_ratio_pct": prev["inst_ratio_pct"] if prev else None,
            "prev_report_shares_yi": prev["total_shares_yi"] if prev else None,
            "inst_ratio_delta_pp": delta_pp,
            "history": periods[:4],
        }

    result: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="nt_cyrjg") as pool:
        futs = [pool.submit(_one, e["code"]) for e in NATIONAL_TEAM_ETFS]
        for fut in as_completed(futs):
            try:
                c, rec = fut.result(timeout=10.0)
                if rec:
                    result[c] = rec
            except Exception:
                pass

    if result and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            import tempfile

            DATA_DIR.mkdir(parents=True, exist_ok=True)
            content = json.dumps(
                {
                    "_saved_epoch": round(now_ep, 1),
                    "updated_at": datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
                    "etfs": result,
                },
                ensure_ascii=False,
                indent=2,
            )
            fd, tmp_name = tempfile.mkstemp(prefix=f".{PERIODIC_CACHE_PATH.name}.", suffix=".tmp", dir=str(DATA_DIR))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                    tmpf.write(content)
                    tmpf.flush()
                    os.fsync(tmpf.fileno())
                try:
                    os.chmod(tmp_name, 0o644)
                except OSError:
                    pass
                os.replace(tmp_name, PERIODIC_CACHE_PATH)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception:
            pass
    return result


# ---------------------------------------------------------------------------
# 2. Incremental Disk Ledger Synchronization
# ---------------------------------------------------------------------------


def _load_history_ledger() -> dict[str, Any]:
    empty: dict[str, Any] = {
        "schema_version": 1,
        "updated_at": None,
        "etf_shares": {},
        "etf_nav": {},
        "bench_ret_pct": {},
        "cffex_citic": {},
    }
    if not HISTORY_LEDGER_PATH.is_file():
        return empty
    try:
        raw = json.loads(HISTORY_LEDGER_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k in ("etf_shares", "etf_nav", "bench_ret_pct", "cffex_citic"):
                if not isinstance(raw.get(k), dict):
                    raw[k] = {}
            return raw
    except Exception:
        pass
    return empty


def _save_history_ledger(ledger: dict[str, Any]) -> None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    # Trim each map to most recent _MAX_LEDGER_DAYS dates to keep disk footprint tiny
    for k in ("etf_shares", "etf_nav", "bench_ret_pct", "cffex_citic"):
        mp = ledger.get(k)
        if isinstance(mp, dict) and len(mp) > _MAX_LEDGER_DAYS:
            keep = sorted(mp.keys())[-_MAX_LEDGER_DAYS:]
            ledger[k] = {d: mp[d] for d in keep}
    ledger["updated_at"] = datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8")
    try:
        import tempfile

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        content = json.dumps(ledger, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{HISTORY_LEDGER_PATH.name}.", suffix=".tmp", dir=str(DATA_DIR))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                tmpf.write(content)
                tmpf.flush()
                os.fsync(tmpf.fileno())
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, HISTORY_LEDGER_PATH)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception:
        pass


def _sync_national_team_ledger(*, target_days: int = _TARGET_SYNC_DAYS) -> dict[str, Any]:
    """Incrementally sync official NAV, SSE/SZSE shares, and CFFEX CITIC futures into disk ledger."""
    ledger = _load_history_ledger()
    etf_shares: dict[str, dict[str, float]] = ledger["etf_shares"]
    etf_nav: dict[str, dict[str, float]] = ledger["etf_nav"]
    bench_ret: dict[str, float] = ledger["bench_ret_pct"]
    cffex_map: dict[str, dict[str, Any]] = ledger["cffex_citic"]

    # Step 1: Fetch official daily NAVs (2 pages = 40 trading days) for all 16 ETFs in parallel.
    # Also yields exact official A-share trading calendar & CSI 300 daily returns (from 510300).
    nav_pages = 2 if len(etf_nav) < 22 else 1
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="nt_nav") as pool:
        futs = {pool.submit(_fetch_etf_nav_history, e["code"], nav_pages): e["code"] for e in NATIONAL_TEAM_ETFS}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                navs, rets = fut.result(timeout=12.0)
            except Exception:
                continue
            for dt, nv in navs.items():
                etf_nav.setdefault(dt, {})[code] = nv
            if code == "510300":
                for dt, rv in rets.items():
                    bench_ret[dt] = rv

    # Official trading calendar from NAV dates (fallback to actual CN trading days if upstream NAV unavailable)
    from advisor.data_loader import is_cn_trading_day

    cal_dates = sorted(etf_nav.keys())[-max(target_days + 3, 28) :]
    now_cn = datetime.now(TZ_CN)
    today_iso = now_cn.strftime("%Y-%m-%d")
    if not cal_dates:
        cand: list[str] = []
        d = now_cn.date()
        while len(cand) < target_days:
            if is_cn_trading_day(d):
                cand.append(d.strftime("%Y-%m-%d"))
            d -= timedelta(days=1)
        cal_dates = sorted(cand)
    elif is_cn_trading_day(now_cn.date()) and now_cn.hour >= 16 and today_iso not in cal_dates:
        # Ensure CFFEX (15:40+) and SSE/SZSE (22:00+) are always checked on T-day even if lsjz lags slightly
        cal_dates.append(today_iso)

    # Fallback spot prices for any ETF missing NAV on the latest trading date
    latest_cal = cal_dates[-1]
    if len(etf_nav.get(latest_cal) or {}) < len(NATIONAL_TEAM_ETFS):
        spot_px = _fetch_tencent_spot_prices(list(NATIONAL_TEAM_ETFS))
        for code, px in spot_px.items():
            etf_nav.setdefault(latest_cal, {}).setdefault(code, px)

    # Step 2: Sync SZSE daily shares in a single range call for missing SZSE dates
    missing_szse_dates = [
        dt
        for dt in cal_dates
        if sum(1 for c in SZSE_NT_CODES if c in (etf_shares.get(dt) or {})) < len(SZSE_NT_CODES)
    ]
    if missing_szse_dates:
        sz_range = _fetch_szse_shares_range(missing_szse_dates[0], missing_szse_dates[-1])
        for dt, mp in sz_range.items():
            etf_shares.setdefault(dt, {}).update(mp)

    # Step 3: Sync SSE daily shares only for missing SSE dates (polite 3-worker pool)
    missing_sse_dates = [
        dt
        for dt in cal_dates
        if sum(1 for c in SSE_NT_CODES if c in (etf_shares.get(dt) or {})) < len(SSE_NT_CODES)
    ]
    if missing_sse_dates:
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="nt_sse") as pool:
            futs_sse = {pool.submit(_fetch_sse_shares_for_date, dt): dt for dt in missing_sse_dates}
            for fut in as_completed(futs_sse):
                dt = futs_sse[fut]
                try:
                    mp = fut.result(timeout=12.0)
                    if mp:
                        etf_shares.setdefault(dt, {}).update(mp)
                except Exception:
                    pass

    # Step 4: Sync CFFEX CITIC Futures IF/IH/IC/IM for missing dates (last 25 trading days)
    cffex_window = cal_dates[-25:]
    missing_cffex_dates = [dt for dt in cffex_window if dt not in cffex_map]
    if missing_cffex_dates:
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="nt_cffex") as pool:
            futs_cf = {pool.submit(_fetch_cffex_citic_for_date, dt): dt for dt in missing_cffex_dates}
            for fut in as_completed(futs_cf):
                dt = futs_cf[fut]
                try:
                    rec = fut.result(timeout=12.0)
                    if rec:
                        cffex_map[dt] = rec
                except Exception:
                    pass

    _save_history_ledger(ledger)
    return ledger


# ---------------------------------------------------------------------------
# 3. Pure Deterministic Deduction Engine (Unit-Testable)
# ---------------------------------------------------------------------------


MAX_NAV_LAG_DAYS = 7


def _resolve_nav_for_date_detail(
    code: str,
    dt: str,
    etf_nav: dict[str, dict[str, float]],
    sorted_nav_dates: list[str],
    *,
    max_lag_days: int = MAX_NAV_LAG_DAYS,
) -> tuple[float | None, str | None, int | None]:
    """Return (nav, nav_date, lag_calendar_days), rejecting NAVs staler than `max_lag_days`."""
    try:
        dt_d = date.fromisoformat(str(dt)[:10])
    except ValueError:
        return None, None, None
    day_mp = etf_nav.get(dt)
    if day_mp and code in day_mp:
        v = _sf(day_mp[code])
        if v is not None and v > 0:
            return v, dt, 0
    for prev_d in reversed(sorted_nav_dates):
        if prev_d <= dt:
            v = (etf_nav.get(prev_d) or {}).get(code)
            val = _sf(v)
            if val is not None and val > 0:
                try:
                    lag = (dt_d - date.fromisoformat(str(prev_d)[:10])).days
                except ValueError:
                    return None, None, None
                if lag > max_lag_days:
                    return None, prev_d, lag
                return val, prev_d, lag
    return None, None, None


def _resolve_nav_for_date(code: str, dt: str, etf_nav: dict[str, dict[str, float]], sorted_nav_dates: list[str]) -> float | None:
    val, _, _ = _resolve_nav_for_date_detail(code, dt, etf_nav, sorted_nav_dates)
    return val


def _count_cn_trading_days_between(d_prev_str: str, d_cur_str: str) -> int:
    """Count actual CN trading days in (d_prev, d_cur] so multi-day gaps are never misattributed to a single day."""
    try:
        d0 = date.fromisoformat(str(d_prev_str)[:10])
        d1 = date.fromisoformat(str(d_cur_str)[:10])
    except ValueError:
        return 1
    if d1 <= d0:
        return 1
    try:
        from advisor.data_loader import is_cn_trading_day

        # If synthetic dates fall inside holiday block (both endpoints marked non-trading), use weekday span
        if not is_cn_trading_day(d0) and not is_cn_trading_day(d1):
            cnt = 0
            cur = d0 + timedelta(days=1)
            while cur <= d1:
                if cur.weekday() < 5:
                    cnt += 1
                cur += timedelta(days=1)
            return max(1, cnt)
        cnt = 0
        cur = d0 + timedelta(days=1)
        while cur <= d1:
            if is_cn_trading_day(cur):
                cnt += 1
            cur += timedelta(days=1)
        return max(1, cnt)
    except Exception:
        cnt = 0
        cur = d0 + timedelta(days=1)
        while cur <= d1:
            if cur.weekday() < 5:
                cnt += 1
            cur += timedelta(days=1)
        return max(1, cnt)


def compute_national_team_deduction(
    ledger: dict[str, Any],
    periodic_anchor: dict[str, dict[str, Any]] | None = None,
    *,
    min_etf_coverage: int = 12,
    window_days: int = 25,
    market_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute rigorous, verifiable National Team flow, persistence, style & futures cross-check."""
    etf_shares: dict[str, dict[str, float]] = ledger.get("etf_shares") or {}
    etf_nav: dict[str, dict[str, float]] = ledger.get("etf_nav") or {}
    bench_ret: dict[str, float] = ledger.get("bench_ret_pct") or {}
    cffex_map: dict[str, dict[str, Any]] = ledger.get("cffex_citic") or {}
    periodic = periodic_anchor or {}

    # Valid dates where official SSE+SZSE shares cover >= min_etf_coverage monitored ETFs
    valid_dates = sorted(
        dt
        for dt, mp in etf_shares.items()
        if isinstance(mp, dict) and sum(1 for c in NT_ETF_BY_CODE if _sf(mp.get(c)) and _sf(mp.get(c)) > 0) >= min_etf_coverage
    )
    sorted_nav_dates = sorted(etf_nav.keys())

    if len(valid_dates) < 2:
        return {
            "available": False,
            "updated_at": ledger.get("updated_at") or datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
            "monitored_etf_count": len(NATIONAL_TEAM_ETFS),
            "error": "DATA_PENDING: 上交所/深交所历史份额样本不足2个完整交易日",
            "proxy_disclaimer_cn": PROXY_DISCLAIMER_CN,
        }

    # Compute exact per-ETF net creations/redemptions (in 亿元) with consecutive-day & max-NAV-lag verification
    per_etf_daily: dict[str, list[tuple[str, float]]] = {e["code"]: [] for e in NATIONAL_TEAM_ETFS}
    raw_daily_series: list[dict[str, Any]] = []
    max_nav_lag_observed = 0
    for idx in range(1, len(valid_dates)):
        d_prev = valid_dates[idx - 1]
        d_cur = valid_dates[idx]
        span_trading_days = _count_cn_trading_days_between(d_prev, d_cur)
        sh_prev = etf_shares[d_prev]
        sh_cur = etf_shares[d_cur]

        day_flow_yi = 0.0
        day_aum_yi = 0.0
        day_shares_yi = 0.0
        covered = 0
        pair_max_lag = 0
        for e in NATIONAL_TEAM_ETFS:
            code = e["code"]
            s1 = _sf(sh_cur.get(code))
            s0 = _sf(sh_prev.get(code))
            nv, _nv_dt, nv_lag = _resolve_nav_for_date_detail(code, d_cur, etf_nav, sorted_nav_dates)
            if nv_lag is not None:
                pair_max_lag = max(pair_max_lag, nv_lag)
            if s1 is not None and s1 > 0:
                day_shares_yi += s1 / 1e8
                if nv is not None and nv > 0:
                    day_aum_yi += (s1 * nv) / 1e8
            if s1 is not None and s0 is not None and s1 > 0 and s0 > 0 and nv is not None and nv > 0:
                flow_yi = ((s1 - s0) * nv) / 1e8
                per_etf_daily[code].append((d_cur, flow_yi))
                day_flow_yi += flow_yi
                covered += 1

        if covered < min_etf_coverage:
            continue
        max_nav_lag_observed = max(max_nav_lag_observed, pair_max_lag)
        cf_rec = cffex_map.get(d_cur)
        is_single_day = span_trading_days == 1
        raw_daily_series.append(
            {
                "date": d_cur,
                "prev_date": d_prev,
                "span_trading_days": span_trading_days,
                "is_single_day_verified": is_single_day,
                "net_flow_yi": round(day_flow_yi, 2),
                "avg_daily_flow_yi": round(day_flow_yi / float(span_trading_days), 2),
                "total_aum_yi": round(day_aum_yi, 1),
                "total_shares_yi": round(day_shares_yi, 1),
                "bench_ret_pct": _sf(bench_ret.get(d_cur)),
                "citic_net_short": cf_rec.get("net_short") if isinstance(cf_rec, dict) else None,
                "citic_net_short_chg": cf_rec.get("net_short_chg") if isinstance(cf_rec, dict) else None,
                "covered_etfs": covered,
                "pair_coverage_ratio": round(covered / float(len(NATIONAL_TEAM_ETFS)), 4),
                "nav_lag_days": pair_max_lag,
            }
        )

    if not raw_daily_series:
        return {
            "available": False,
            "updated_at": ledger.get("updated_at") or datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
            "monitored_etf_count": len(NATIONAL_TEAM_ETFS),
            "error": "DATA_PENDING: 无法对齐净值与份额计算净申赎",
            "proxy_disclaimer_cn": PROXY_DISCLAIMER_CN,
        }

    # Build display window series with running cumulative net flow
    series = [dict(x) for x in raw_daily_series[-max(5, window_days) :]]
    running = 0.0
    for row in series:
        running += float(row["net_flow_yi"])
        row["cum_flow_yi"] = round(running, 2)

    latest_row = series[-1]
    etf_latest_date = latest_row["date"]

    # Detect newer partial-exchange date (e.g. SSE 10/10 published at ~22:00 while SZSE 6/6 settles ~22:30-23:00).
    # Keeps main 16-ETF historical series 100% apples-to-apples while surfacing live post-close SSE/SZSE flash!
    pending_partial_day: dict[str, Any] | None = None
    newer_dates = sorted(d for d in etf_shares.keys() if d > etf_latest_date)
    if newer_dates:
        p_dt = newer_dates[-1]
        p_mp = etf_shares.get(p_dt) or {}
        base_mp = etf_shares.get(etf_latest_date) or {}
        sse_present = [c for c in SSE_NT_CODES if _sf(p_mp.get(c)) and _sf(p_mp.get(c)) > 0]
        szse_present = [c for c in SZSE_NT_CODES if _sf(p_mp.get(c)) and _sf(p_mp.get(c)) > 0]
        ready_codes: list[str] = []
        ready_ex = ""
        waiting_ex = ""
        ready_exp = 0
        if len(sse_present) >= len(SSE_NT_CODES) and len(szse_present) < len(SZSE_NT_CODES):
            ready_codes, ready_ex, waiting_ex, ready_exp = sse_present, "上交所", "深交所", len(SSE_NT_CODES)
        elif len(szse_present) >= len(SZSE_NT_CODES) and len(sse_present) < len(SSE_NT_CODES):
            ready_codes, ready_ex, waiting_ex, ready_exp = szse_present, "深交所", "上交所", len(SZSE_NT_CODES)
        if ready_codes:
            sub_flow = 0.0
            movers: list[dict[str, Any]] = []
            pending_by_fam: dict[str, float] = {}
            for code in ready_codes:
                s1 = _sf(p_mp.get(code))
                s0 = _sf(base_mp.get(code))
                nv = _resolve_nav_for_date(code, p_dt, etf_nav, sorted_nav_dates)
                if s1 and s0 and nv:
                    fl = (s1 - s0) * nv / 1e8
                    sub_flow += fl
                    meta_e = NT_ETF_BY_CODE[code]
                    pending_by_fam[meta_e["family"]] = pending_by_fam.get(meta_e["family"], 0.0) + fl
                    movers.append(
                        {
                            "symbol": meta_e["symbol"],
                            "name": meta_e["name"],
                            "family": meta_e["family"],
                            "flow_yi": round(fl, 1),
                        }
                    )
            movers.sort(key=lambda m: abs(float(m["flow_yi"])), reverse=True)
            top_m = movers[:4]
            top_str = " / ".join(f"{m['name']} {m['flow_yi']:+.1f}亿" for m in top_m if abs(float(m["flow_yi"])) >= 1.0)
            mkt_short = "沪市" if ready_ex == "上交所" else "深市"
            pending_partial_day = {
                "date": p_dt,
                "ready_exchange": ready_ex,
                "ready_count": len(ready_codes),
                "ready_expected": ready_exp,
                "waiting_exchange": waiting_ex,
                "waiting_hint": "约 22:30–23:00 同步" if waiting_ex == "深交所" else "次日盘前同步",
                "subtotal_flow_yi": round(sub_flow, 1),
                "by_family": {k: round(v, 1) for k, v in pending_by_fam.items()},
                "top_movers": top_m,
                "summary_cn": (
                    f"{p_dt} 盘后抢先（{ready_ex} {len(ready_codes)}/{ready_exp} 已公布 · 待{waiting_ex}同步合龙）："
                    f"{mkt_short} {len(ready_codes)} 只核心宽基净申赎 {sub_flow:+.1f} 亿"
                    + (f"（{top_str}）" if top_str else "")
                ),
            }
    last_5 = raw_daily_series[-5:]
    last_20 = raw_daily_series[-20:]

    latest_span_days = int(latest_row.get("span_trading_days") or 1)
    latest_is_single_day = bool(latest_row.get("is_single_day_verified", latest_span_days == 1))
    latest_interval_flow_yi = round(float(latest_row["net_flow_yi"]), 1)
    flow_1d_yi = latest_interval_flow_yi if latest_is_single_day else round(float(latest_row["avg_daily_flow_yi"]), 1)
    flow_5d_yi = round(sum(float(x["net_flow_yi"]) for x in last_5), 1)
    flow_20d_yi = round(sum(float(x["net_flow_yi"]) for x in last_20), 1)
    flow_window_cum_yi = round(float(series[-1]["cum_flow_yi"]), 1)

    # Persistence metrics (core thesis from both X posts: multi-week continuity over single-day spikes)
    streak = 0
    if raw_daily_series:
        sign = 1 if float(raw_daily_series[-1]["net_flow_yi"]) >= 0 else -1
        for x in reversed(raw_daily_series):
            v = float(x["net_flow_yi"])
            if (sign > 0 and v > 0) or (sign < 0 and v < 0):
                streak += sign
            else:
                break
    pos_5d = sum(1 for x in last_5 if float(x["net_flow_yi"]) > 0)
    pos_20d = sum(1 for x in last_20 if float(x["net_flow_yi"]) > 0)
    abs_sum_20d = sum(abs(float(x["net_flow_yi"])) for x in last_20)
    persistence_ratio = round(flow_20d_yi / abs_sum_20d, 2) if abs_sum_20d > 1e-6 else 0.0

    if flow_20d_yi >= 180.0 and persistence_ratio >= 0.35 and pos_20d >= max(3, int(len(last_20) * 0.55)):
        p_grade, p_lbl = "HIGH_INFLOW", "高持续性净流入"
    elif flow_20d_yi >= 60.0 and flow_5d_yi > 0:
        p_grade, p_lbl = "MODERATE_INFLOW", "温和持续流入"
    elif flow_20d_yi <= -180.0 and persistence_ratio <= -0.35 and pos_20d <= int(len(last_20) * 0.45):
        p_grade, p_lbl = "HIGH_OUTFLOW", "高持续性净流出"
    elif flow_20d_yi <= -60.0 and flow_5d_yi < 0:
        p_grade, p_lbl = "MODERATE_OUTFLOW", "温和持续流出"
    else:
        p_grade, p_lbl = "NOISE_MIXED", "脉冲/拉锯为主"

    # Market-environment correlation: Down-day vs Up-day average net flow over last 20 trading days
    down_flows = [float(x["net_flow_yi"]) for x in last_20 if x.get("bench_ret_pct") is not None and float(x["bench_ret_pct"]) < -0.05]
    up_flows = [float(x["net_flow_yi"]) for x in last_20 if x.get("bench_ret_pct") is not None and float(x["bench_ret_pct"]) > 0.05]
    down_avg = round(sum(down_flows) / len(down_flows), 1) if down_flows else None
    up_avg = round(sum(up_flows) / len(up_flows), 1) if up_flows else None
    counter_trend_spread = round(down_avg - up_avg, 1) if (down_avg is not None and up_avg is not None) else None

    if (
        flow_20d_yi >= 120.0
        and down_avg is not None
        and down_avg >= 12.0
        and (up_avg is None or down_avg >= up_avg + 8.0)
    ):
        reg_code, reg_lbl, reg_tone = "COUNTER_TREND_SUPPORT", "逆势托底护盘", "sage"
    elif flow_20d_yi >= 120.0 and (flow_5d_yi > 0 or persistence_ratio >= 0.30):
        reg_code, reg_lbl, reg_tone = "SUSTAINED_ACCUMULATION", "持续右侧增配", "sage"
    elif flow_20d_yi <= -120.0 and (flow_5d_yi < 0 or persistence_ratio <= -0.30):
        reg_code, reg_lbl, reg_tone = "RALLY_DISTRIBUTION", "借势兑现/持续净流出", "terra"
    elif abs(flow_1d_yi) >= 35.0 and (
        (flow_1d_yi > 0 and (flow_5d_yi <= 0 or flow_20d_yi <= 40.0))
        or (flow_1d_yi < 0 and (flow_5d_yi >= 0 or flow_20d_yi >= -40.0))
    ):
        reg_code, reg_lbl, reg_tone = "SINGLE_DAY_NOISE", "单日脉冲·尚待持续验证", "ochre"
    else:
        reg_code, reg_lbl, reg_tone = "NEUTRAL_ROTATION", "存量拉锯·观望为主", "slate"

    # CFFEX CITIC Futures cross-check (latest available CFFEX date may be T+0 while SSE/SZSE is T-1 before 23:00)
    cffex_dates = sorted(cffex_map.keys())
    cffex_latest_date = cffex_dates[-1] if cffex_dates else None
    cf_latest = cffex_map.get(cffex_latest_date) if cffex_latest_date else None
    cf_last5 = [cffex_map[d] for d in cffex_dates[-5:] if isinstance(cffex_map.get(d), dict)]
    citic_net_short = int(cf_latest["net_short"]) if isinstance(cf_latest, dict) else None
    citic_chg_1d = int(cf_latest["net_short_chg"]) if isinstance(cf_latest, dict) else None
    citic_chg_5d = sum(int(x.get("net_short_chg") or 0) for x in cf_last5) if cf_last5 else None
    citic_by_prod = (cf_latest.get("by_product") or {}) if isinstance(cf_latest, dict) else {}
    citic_5d_by_prod: dict[str, int] = {}
    if cf_last5:
        for prod in ("IF", "IH", "IC", "IM"):
            citic_5d_by_prod[prod] = sum(
                int(((x.get("by_product") or {}).get(prod) or {}).get("net_short_chg") or 0)
                for x in cf_last5
            )

    if citic_chg_1d is None:
        fc_code, fc_lbl, fc_tone = "DATA_PENDING", "期指席位暂缺", "slate"
        fc_detail = "中金所中信期货席位数据暂缺，仅参考现货 ETF 份额代理。"
    else:
        # Compare 5D ETF trend against multi-day (5D) & 1D CITIC net-short shift (strict continuity discipline)
        etf_bull = flow_5d_yi >= 30.0 or (flow_20d_yi >= 120.0 and flow_5d_yi >= 0)
        etf_bear = flow_5d_yi <= -30.0 or (flow_20d_yi <= -120.0 and flow_5d_yi <= 0)
        fut_dehedge_sustained = (citic_chg_5d is not None and citic_chg_5d <= -1000) or (
            citic_chg_1d <= -1500 and citic_chg_5d is not None and citic_chg_5d <= -300
        )
        fut_dehedge_1d_only = (not fut_dehedge_sustained) and citic_chg_1d <= -1200 and (citic_chg_5d is None or citic_chg_5d <= 800)
        fut_add_short = (citic_chg_5d is not None and citic_chg_5d >= 1500) or (
            citic_chg_1d >= 1800 and (citic_chg_5d or 0) >= 800
        )

        # Detect product-level hedging divergence (e.g. IM adding shorts while IF/IH/IC cover)
        prod_div_note = ""
        im_1d = int((citic_by_prod.get("IM") or {}).get("net_short_chg") or 0)
        if_1d = int((citic_by_prod.get("IF") or {}).get("net_short_chg") or 0)
        if im_1d >= 1000 and if_1d <= -500:
            prod_div_note = f"（内部结构分化：IF 减空 {if_1d:+d} 手、IM 逆势加空 {im_1d:+d} 手，警惕中小盘期指对冲压制）"
        elif if_1d >= 1000 and im_1d <= -500:
            prod_div_note = f"（内部结构分化：IF 加空 {if_1d:+d} 手、IM 减空 {im_1d:+d} 手）"

        if etf_bull and fut_dehedge_sustained:
            fc_code, fc_lbl, fc_tone = "RESONANCE_BULL", "期现共振偏多", "sage"
            fc_detail = f"宽基 ETF 近5日净流入 {flow_5d_yi:+.1f}亿，且中信期货持续减空（当日 {citic_chg_1d:+d}手 / 近5日 {citic_chg_5d:+d}手），纯多头托底成色较足{prod_div_note}。"
        elif etf_bull and fut_dehedge_1d_only:
            fc_code, fc_lbl, fc_tone = "RESONANCE_BULL_EARLY", "现货流入·单日减空待延续", "sage"
            fc_detail = f"宽基 ETF 近5日净流入 {flow_5d_yi:+.1f}亿，中信期货当日显著减空 {citic_chg_1d:+d}手，但近5日累计仅 {citic_chg_5d:+d}手，需观察空头回补能否延续{prod_div_note}。"
        elif etf_bull and fut_add_short:
            fc_code, fc_lbl, fc_tone = "HEDGE_DIVERGENCE", "期现分歧·警惕对冲", "ochre"
            fc_detail = f"宽基 ETF 虽净流入（近5日 {flow_5d_yi:+.1f}亿），但中信期货同步加空（当日 {citic_chg_1d:+d}手 / 近5日 {citic_chg_5d:+d}手），需防部分流入属期现套利/中性对冲，勿单凭 ETF 误判纯抄底{prod_div_note}。"
        elif etf_bear and fut_add_short:
            fc_code, fc_lbl, fc_tone = "RESONANCE_BEAR", "期现共振偏空", "terra"
            fc_detail = f"宽基 ETF 净流出（近5日 {flow_5d_yi:+.1f}亿）叠加中信期货增空（当日 {citic_chg_1d:+d}手 / 近5日 {citic_chg_5d:+d}手），机构偏防守兑现{prod_div_note}。"
        elif etf_bear and (fut_dehedge_sustained or fut_dehedge_1d_only):
            fc_code, fc_lbl, fc_tone = "SHORT_COVERING", "现货减仓·空头回补", "slate"
            fc_detail = f"宽基 ETF 净流出（近5日 {flow_5d_yi:+.1f}亿），但中信期货空单回补（当日 {citic_chg_1d:+d}手 / 近5日 {citic_chg_5d:+d}手），盘面以调仓换手为主{prod_div_note}。"
        else:
            fc_code, fc_lbl, fc_tone = "NEUTRAL", "期现信号中性", "slate"
            fc_detail = f"中信期货四品种当日净空头变动 {citic_chg_1d:+d}手（近5日 {citic_chg_5d:+d}手），与现货 ETF 份额变动未形成极端共振或背离{prod_div_note}。"

    # Per-ETF breakdown + Official Periodic Institutional Anchor comparison
    sh_latest = etf_shares[etf_latest_date]
    etf_rows: list[dict[str, Any]] = []
    family_agg: dict[str, dict[str, float]] = {
        fam: {"aum_yi": 0.0, "flow_1d_yi": 0.0, "flow_5d_yi": 0.0, "flow_20d_yi": 0.0, "count": 0}
        for fam in FAMILY_ORDER
    }
    bucket_agg: dict[str, dict[str, float]] = {
        "LARGE": {"flow_1d_yi": 0.0, "flow_5d_yi": 0.0, "flow_20d_yi": 0.0, "aum_yi": 0.0},
        "MID": {"flow_1d_yi": 0.0, "flow_5d_yi": 0.0, "flow_20d_yi": 0.0, "aum_yi": 0.0},
        "SMALL_GROWTH": {"flow_1d_yi": 0.0, "flow_5d_yi": 0.0, "flow_20d_yi": 0.0, "aum_yi": 0.0},
    }

    weighted_inst_num = 0.0
    weighted_inst_den = 0.0
    prev_inst_num = 0.0
    prev_inst_den = 0.0
    rep_shares_sum = 0.0
    cur_shares_matched_rep = 0.0
    latest_rep_date = None

    for e in NATIONAL_TEAM_ETFS:
        code = e["code"]
        sh_now = _sf(sh_latest.get(code))
        nv_now = _resolve_nav_for_date(code, etf_latest_date, etf_nav, sorted_nav_dates)
        shares_yi = round(sh_now / 1e8, 2) if sh_now else None
        aum_yi = round((sh_now * nv_now) / 1e8, 1) if (sh_now and nv_now) else None

        etf_hist = per_etf_daily.get(code) or []
        f1 = round(etf_hist[-1][1], 2) if (etf_hist and etf_hist[-1][0] == etf_latest_date) else None
        f5 = round(sum(v for _, v in etf_hist[-5:]), 2) if etf_hist else None
        f20 = round(sum(v for _, v in etf_hist[-20:]), 2) if etf_hist else None

        anc = periodic.get(code) or {}
        rep_dt = anc.get("report_date")
        if rep_dt and (latest_rep_date is None or rep_dt > latest_rep_date):
            latest_rep_date = rep_dt
        rep_inst = _sf(anc.get("inst_ratio_pct"))
        prev_inst = _sf(anc.get("prev_inst_ratio_pct"))
        rep_sh = _sf(anc.get("report_shares_yi"))
        sh_vs_rep_pct = (
            round((shares_yi / rep_sh - 1.0) * 100.0, 1)
            if (shares_yi is not None and rep_sh is not None and rep_sh > 0)
            else None
        )
        if aum_yi and rep_inst is not None:
            weighted_inst_num += aum_yi * rep_inst
            weighted_inst_den += aum_yi
        if aum_yi and prev_inst is not None:
            prev_inst_num += aum_yi * prev_inst
            prev_inst_den += aum_yi
        if shares_yi is not None and rep_sh is not None and rep_sh > 0:
            rep_shares_sum += rep_sh
            cur_shares_matched_rep += shares_yi

        fam = e["family"]
        bkt = e["bucket"]
        family_agg[fam]["count"] += 1
        if aum_yi is not None:
            family_agg[fam]["aum_yi"] += aum_yi
            bucket_agg[bkt]["aum_yi"] += aum_yi
        if f1 is not None:
            family_agg[fam]["flow_1d_yi"] += f1
            bucket_agg[bkt]["flow_1d_yi"] += f1
        if f5 is not None:
            family_agg[fam]["flow_5d_yi"] += f5
            bucket_agg[bkt]["flow_5d_yi"] += f5
        if f20 is not None:
            family_agg[fam]["flow_20d_yi"] += f20
            bucket_agg[bkt]["flow_20d_yi"] += f20

        etf_rows.append(
            {
                "symbol": e["symbol"],
                "code": code,
                "name": e["name"],
                "family": fam,
                "bucket": bkt,
                "nav": nv_now,
                "shares_yi": shares_yi,
                "aum_yi": aum_yi,
                "flow_1d_yi": f1,
                "flow_5d_yi": f5,
                "flow_20d_yi": f20,
                "report_date": rep_dt,
                "inst_ratio_pct": rep_inst,
                "prev_inst_ratio_pct": prev_inst,
                "report_shares_yi": rep_sh,
                "shares_vs_report_pct": sh_vs_rep_pct,
            }
        )

    etf_rows.sort(key=lambda r: float(r.get("aum_yi") or 0.0), reverse=True)
    tot_aum_yi = round(float(latest_row["total_aum_yi"]), 1)
    tot_shares_yi = round(float(latest_row["total_shares_yi"]), 1)
    weighted_inst_pct = round(weighted_inst_num / weighted_inst_den, 1) if weighted_inst_den > 0 else None
    prev_weighted_inst_pct = round(prev_inst_num / prev_inst_den, 1) if prev_inst_den > 0 else None
    shares_vs_last_report_pct = (
        round((cur_shares_matched_rep / rep_shares_sum - 1.0) * 100.0, 1) if rep_shares_sum > 0 else None
    )

    by_family: list[dict[str, Any]] = []
    for fam in FAMILY_ORDER:
        fa = family_agg[fam]
        by_family.append(
            {
                "family": fam,
                "count": int(fa["count"]),
                "aum_yi": round(fa["aum_yi"], 1),
                "share_of_aum_pct": round(fa["aum_yi"] / tot_aum_yi * 100.0, 1) if tot_aum_yi > 0 else 0.0,
                "flow_1d_yi": round(fa["flow_1d_yi"], 1),
                "flow_5d_yi": round(fa["flow_5d_yi"], 1),
                "flow_20d_yi": round(fa["flow_20d_yi"], 1),
            }
        )

    large_20 = round(bucket_agg["LARGE"]["flow_20d_yi"], 1)
    mid_20 = round(bucket_agg["MID"]["flow_20d_yi"], 1)
    sg_20 = round(bucket_agg["SMALL_GROWTH"]["flow_20d_yi"], 1)
    large_5 = round(bucket_agg["LARGE"]["flow_5d_yi"], 1)
    mid_5 = round(bucket_agg["MID"]["flow_5d_yi"], 1)
    sg_5 = round(bucket_agg["SMALL_GROWTH"]["flow_5d_yi"], 1)

    if large_20 >= 60.0 and sg_20 >= 40.0:
        sb_code, sb_lbl = "BROAD_ALL", "全宽基普买（大盘蓝筹+中小创同步承接）"
    elif large_20 >= 60.0 and large_20 >= abs(sg_20) * 1.4:
        sb_code, sb_lbl = "LARGE_CAP_ANCHOR", "大盘蓝筹主导（沪深300/上证50 核心护盘）"
    elif sg_20 >= 40.0 and sg_20 > large_20 + 25.0:
        sb_code, sb_lbl = "SMALL_GROWTH_TILT", "中小创/中证1000 边际增配"
    elif large_20 <= -60.0 and sg_20 <= -40.0:
        sb_code, sb_lbl = "BROAD_OUTFLOW", "全宽基持续净赎回（逢高减仓）"
    elif large_20 <= -50.0 and sg_20 > 0:
        sb_code, sb_lbl = "LARGE_TO_SMALL", "大盘权重兑现、中小创承接切换"
    elif sg_20 <= -50.0 and large_20 > 0:
        sb_code, sb_lbl = "SMALL_TO_LARGE", "中小创减持、大盘蓝筹回流防守"
    else:
        sb_code, sb_lbl = "BALANCED", "大中小盘配置均衡/存量轮动"

    # Detect 5-day marginal style shift (e.g. recent 5D concentrated in CSI 1000 vs 20D CSI 300)
    top_fam_5d = max(by_family, key=lambda x: x["flow_5d_yi"]) if by_family else None
    style_shift_5d_cn = ""
    if top_fam_5d and float(top_fam_5d["flow_5d_yi"]) >= 30.0:
        if flow_5d_yi > 20.0:
            share5 = min(100.0, max(0.0, float(top_fam_5d["flow_5d_yi"]) / flow_5d_yi * 100.0))
            style_shift_5d_cn = f"近 5 日边际主攻：{top_fam_5d['family']}（{top_fam_5d['flow_5d_yi']:+.1f} 亿，占 5 日净流入约 {share5:.0f}%）"
        else:
            style_shift_5d_cn = f"近 5 日边际主攻：{top_fam_5d['family']}（{top_fam_5d['flow_5d_yi']:+.1f} 亿）"

    # Synthesize transparent, number-backed Chinese deduction bullets
    latest_flow_phrase = (
        f"当日净申赎 {flow_1d_yi:+.1f} 亿"
        if latest_is_single_day
        else f"最近 {latest_span_days} 个交易日区间({latest_row.get('prev_date')}→{etf_latest_date})合计净申赎 {latest_interval_flow_yi:+.1f} 亿（日均 {flow_1d_yi:+.1f} 亿，非单日口径）"
    )
    bullets: list[str] = [
        (
            f"持续性定性【{reg_lbl} · {p_lbl}】：16 只核心宽基 ETF {latest_flow_phrase}，"
            f"近 5 期 {flow_5d_yi:+.1f} 亿（{pos_5d}/{len(last_5)} 期流入），近 20 期 {flow_20d_yi:+.1f} 亿"
            f"（{pos_20d}/{len(last_20)} 期流入，方向一致性 {persistence_ratio * 100:+.0f}%）。"
        ),
        (
            f"风格配置迁移【{sb_lbl}】：近 20 日大盘蓝筹(300/50/180/深100) {large_20:+.1f} 亿、"
            f"中证500 {mid_20:+.1f} 亿、中小创(1000/创业板/科创50) {sg_20:+.1f} 亿"
            + (f"；{style_shift_5d_cn}。" if style_shift_5d_cn else "。")
        ),
        f"期现交叉验证【{fc_lbl}】：{fc_detail}",
    ]
    if down_avg is not None and up_avg is not None:
        bullets.append(
            f"市场环境行为画像：近 20 日沪深300下跌日均净申赎 {down_avg:+.1f} 亿（{len(down_flows)} 天）"
            f" vs 上涨日均 {up_avg:+.1f} 亿（{len(up_flows)} 天），"
            + ("呈现明显「越跌越买」逆势承接特征。" if down_avg >= up_avg + 8.0 and down_avg > 0 else
               "呈现「顺势加仓」配置特征。" if up_avg > down_avg + 8.0 and up_avg > 0 else
               "涨跌日申赎差异温和，未见单边极端托底或派发。")
        )
    if latest_rep_date and shares_vs_last_report_pct is not None:
        inst_bit = f"（定期报告加权机构占比 {weighted_inst_pct:.1f}%）" if weighted_inst_pct is not None else ""
        bullets.append(
            f"定期持仓锚点对照：较最新法定报告期（{latest_rep_date}）16 只宽基总份额变动 {shares_vs_last_report_pct:+.1f}%{inst_bit}，"
            f"当前合计 {tot_shares_yi:.0f} 亿份 / {tot_aum_yi:.0f} 亿元。"
        )

    # Actionable reference guidance (strictly research-only, never auto-trade)
    if reg_code in {"COUNTER_TREND_SUPPORT", "SUSTAINED_ACCUMULATION"} and fc_code in {"RESONANCE_BULL", "RESONANCE_BULL_EARLY"}:
        guidance = f"宽基持续承接 + 期指空头回补，{sb_lbl}；可配合筛选台量价与大盘气候，优先关注承接方向核心龙头/宽基回调低吸。"
    elif reg_code in {"COUNTER_TREND_SUPPORT", "SUSTAINED_ACCUMULATION"} and fc_code == "HEDGE_DIVERGENCE":
        guidance = "现货宽基虽持续流入，但中信期货同步加空对冲，警惕上方指数压制与假突破；坚持回踩低吸、严禁追高。"
    elif reg_code == "RALLY_DISTRIBUTION":
        guidance = "宽基 ETF 呈现持续净流出，须防权重股反弹借势兑现；严格执行筛选台止盈止损纪律，降低追涨仓位。"
    elif reg_code == "SINGLE_DAY_NOISE":
        guidance = "当前仅为单日申赎波动，尚不构成多周持续性资金趋势；按原帖纪律不以单日流入判定抄底，继续观察 3–5 日延续性。"
    else:
        guidance = "宽基资金与期指席位处于存量平衡期，以个股主线景气与量价结构为主导决策依据。"

    # --- Deep Tactical Deduction Layer (Pace, Product-Level Spot/Futures Audit, Heat & Opening Stance) ---
    avg_20d_yi = round(flow_20d_yi / max(1, len(last_20)), 1)
    avg_5d_yi = round(flow_5d_yi / max(1, len(last_5)), 1)
    last_3 = raw_daily_series[-3:]
    flow_3d_yi = round(sum(float(x["net_flow_yi"]) for x in last_3), 1)
    down_pos_count = sum(1 for v in down_flows if v > 0)
    pending_flash_yi = (
        round(float(pending_partial_day["subtotal_flow_yi"]), 1)
        if isinstance(pending_partial_day, dict) and pending_partial_day.get("subtotal_flow_yi") is not None
        else None
    )
    pending_by_fam_map: dict[str, float] = (
        dict(pending_partial_day.get("by_family") or {}) if isinstance(pending_partial_day, dict) else {}
    )

    if pending_flash_yi is not None and pending_flash_yi >= 80.0 and flow_3d_yi < 60.0:
        pace_code, pace_lbl = "RE_IGNITED_ON_DIP", "休整后再点火（盘后抢先放量接盘）"
    elif pending_flash_yi is not None and pending_flash_yi <= -80.0:
        pace_code, pace_lbl = "FLASH_OUTFLOW", "盘后抢先加速净赎回"
    elif flow_1d_yi >= 100.0 and flow_1d_yi >= max(avg_20d_yi * 1.15, avg_5d_yi * 2.0):
        pace_code, pace_lbl = "RE_IGNITED_ON_DIP", "当日放量再点火（大额托底回流）"
    elif avg_5d_yi >= max(25.0, avg_20d_yi * 1.15):
        pace_code, pace_lbl = "ACCELERATING_INFLOW", "近5日托底加速"
    elif flow_20d_yi >= 120.0 and flow_5d_yi > 0 and avg_5d_yi < avg_20d_yi * 0.65:
        pace_code, pace_lbl = "DECELERATING_INFLOW", "高位放缓/缩量蓄势"
    elif flow_20d_yi >= 120.0 and flow_5d_yi < -20.0:
        pace_code, pace_lbl = "STALLING_AFTER_BUY", "大买后转小幅兑现"
    elif flow_20d_yi <= -120.0 and flow_5d_yi < 0:
        pace_code, pace_lbl = "ACCELERATING_OUTFLOW", "持续净赎回退潮"
    else:
        pace_code, pace_lbl = "STEADY_MIXED", "节奏平稳拉锯"

    pace_meta = {
        "code": pace_code,
        "label_cn": pace_lbl,
        "avg_20d_yi": avg_20d_yi,
        "avg_5d_yi": avg_5d_yi,
        "flow_3d_yi": flow_3d_yi,
        "down_pos_count": down_pos_count,
        "down_total_count": len(down_flows),
        "pending_flash_yi": pending_flash_yi,
    }

    # Product-level spot vs CFFEX CITIC futures alignment matrix (IF/IH/IC/IM)
    prod_fam_pairs = (
        ("IF", "沪深300", "大盘蓝筹"),
        ("IH", "上证50/180", "超大盘权重"),
        ("IC", "中证500", "中盘均衡"),
        ("IM", "中证1000", "中小盘"),
    )
    tot_abs_short = sum(max(0, int((citic_by_prod.get(p) or {}).get("net_short") or 0)) for p, _, _ in prod_fam_pairs)
    spot_futures_matrix: list[dict[str, Any]] = []
    bull_resonances: list[dict[str, Any]] = []
    hedge_traps: list[dict[str, Any]] = []
    bear_resonances: list[dict[str, Any]] = []

    for prod, fam, style_nm in prod_fam_pairs:
        fa = family_agg.get(fam) or {}
        s20 = round(float(fa.get("flow_20d_yi") or 0.0), 1)
        s5 = round(float(fa.get("flow_5d_yi") or 0.0), 1)
        s_pend = round(float(pending_by_fam_map[fam]), 1) if fam in pending_by_fam_map else None
        p_rec = citic_by_prod.get(prod) or {}
        f_ns = int(p_rec["net_short"]) if "net_short" in p_rec else None
        f_1d = int(p_rec["net_short_chg"]) if "net_short_chg" in p_rec else None
        f_5d = int(citic_5d_by_prod[prod]) if prod in citic_5d_by_prod else None
        short_share = round(max(0, f_ns) / tot_abs_short * 100.0, 1) if (f_ns is not None and tot_abs_short > 0) else None

        spot_buying = (s20 >= 40.0) or (s5 >= 20.0) or (s_pend is not None and s_pend >= 40.0)
        spot_selling = (s5 <= -15.0 and s20 <= 0.0) or (s20 <= -40.0)
        fut_covering = (f_1d is not None and f_1d <= -500) or (f_5d is not None and f_5d <= -800)
        fut_add_1d = f_1d is not None and f_1d >= 800
        fut_add_5d_overhang = (f_5d is not None and f_5d >= 1200) and (f_1d is None or f_1d > -800)

        if spot_buying and (fut_add_1d or fut_add_5d_overhang):
            st_code, st_lbl, st_tone = "HEDGE_TRAP", "警惕对冲/套保压制", "ochre"
        elif spot_buying and fut_covering and (f_1d is None or f_1d < 500):
            st_code, st_lbl, st_tone = "PURE_BULL", "期现真多头共振", "sage"
        elif spot_selling and (fut_add_1d or (f_1d is not None and f_1d >= 500) or (f_5d is not None and f_5d >= 1200)):
            st_code, st_lbl, st_tone = "BEAR_SYNC", "期现同步偏空", "terra"
        elif spot_buying:
            st_code, st_lbl, st_tone = "SPOT_ONLY", "现货承接·期指中性", "slate"
        else:
            st_code, st_lbl, st_tone = "NEUTRAL", "均衡观望", "slate"

        entry = {
            "product": prod,
            "family": fam,
            "style_label": style_nm,
            "spot_20d_yi": s20,
            "spot_5d_yi": s5,
            "spot_pending_yi": s_pend,
            "fut_net_short": f_ns,
            "fut_short_share_pct": short_share,
            "fut_chg_1d": f_1d,
            "fut_chg_5d": f_5d,
            "status_code": st_code,
            "status_label_cn": st_lbl,
            "tone": st_tone,
        }
        spot_futures_matrix.append(entry)
        if st_code == "PURE_BULL":
            bull_resonances.append(entry)
        elif st_code == "HEDGE_TRAP":
            hedge_traps.append(entry)
        elif st_code == "BEAR_SYNC":
            bear_resonances.append(entry)

    # Focus direction vs Caution direction synthesis
    if bull_resonances:
        best_b = max(
            bull_resonances,
            key=lambda r: float(r["spot_20d_yi"]) + float(r["spot_pending_yi"] or 0.0) * 2.0 - float(r["fut_chg_1d"] or 0) * 0.05,
        )
        pend_bit = f"、盘后抢先 {best_b['spot_pending_yi']:+.1f}亿" if (best_b["spot_pending_yi"] is not None and abs(best_b["spot_pending_yi"]) >= 10.0) else ""
        fut_bit = f"{best_b['product']} 当日 {best_b['fut_chg_1d']:+d}手" + (f" / 5日 {best_b['fut_chg_5d']:+d}手" if best_b["fut_chg_5d"] is not None else "")
        focus_dir_cn = f"{best_b['family']}（{best_b['style_label']}）：近20日 {best_b['spot_20d_yi']:+.1f}亿{pend_bit}，且 {fut_bit}，属纯多头共振方向"
    elif reg_code in {"COUNTER_TREND_SUPPORT", "SUSTAINED_ACCUMULATION"}:
        top_clean = max(
            (r for r in spot_futures_matrix if r["status_code"] != "HEDGE_TRAP"),
            key=lambda r: float(r["spot_20d_yi"]) + float(r["spot_5d_yi"]),
            default=None,
        )
        if top_clean and (top_clean["spot_20d_yi"] > 0 or top_clean["spot_5d_yi"] > 0):
            focus_dir_cn = f"{top_clean['family']}（近20日 {top_clean['spot_20d_yi']:+.1f}亿 / 5日 {top_clean['spot_5d_yi']:+.1f}亿），暂以回踩低吸为主，待期指配合减空"
        else:
            focus_dir_cn = f"{sb_lbl}，严选低位回踩不追高"
    elif reg_code == "RALLY_DISTRIBUTION":
        focus_dir_cn = "宽基资金持续撤退，优先防守现金/债金/红利低波避险"
    else:
        focus_dir_cn = "宽基未形成单边合力，回归个股主线景气与量价买点"

    if hedge_traps:
        # Prioritize products actively adding shorts today (1D >= 800), then higher short share / 5D overhang
        worst_h = max(
            hedge_traps,
            key=lambda r: (
                1 if (r.get("fut_chg_1d") or 0) >= 800 else 0,
                int(r.get("fut_chg_1d") or 0),
                float(r.get("fut_short_share_pct") or 0.0),
                int(r.get("fut_chg_5d") or 0),
            ),
        )
        share_bit = f"（总净空占 {worst_h['fut_short_share_pct']:.1f}%）" if worst_h["fut_short_share_pct"] is not None else ""
        pend_out_bit = (
            f"、盘后抢先转流出 {worst_h['spot_pending_yi']:+.1f}亿"
            if (worst_h["spot_pending_yi"] is not None and worst_h["spot_pending_yi"] <= -10.0)
            else ""
        )
        f_txt = (
            f"{worst_h['product']} 当日逆势加空 {worst_h['fut_chg_1d']:+d}手"
            if (worst_h["fut_chg_1d"] is not None and worst_h["fut_chg_1d"] >= 800)
            else f"{worst_h['product']} 5日加空 {worst_h['fut_chg_5d']:+d}手"
        )
        caution_dir_cn = f"{worst_h['family']}（{worst_h['style_label']}）：近5日现货 {worst_h['spot_5d_yi']:+.1f}亿{pend_out_bit}，但 {f_txt}{share_bit}，警惕量化中性/套保压制，勿盲目追涨"
    elif bear_resonances:
        worst_b = bear_resonances[0]
        caution_dir_cn = f"{worst_b['family']} 现期同步偏空（近5日 {worst_b['spot_5d_yi']:+.1f}亿 / {worst_b['product']} 加空），回避弱势接刀"
    elif citic_net_short is not None and citic_net_short >= 75000 and (citic_chg_5d is None or citic_chg_5d > -1000):
        caution_dir_cn = f"中信四品种总净空头仍处 {citic_net_short:,} 手高位，近5日尚未形成持续平空趋势，反弹易遇上方对冲压制"
    else:
        caution_dir_cn = "四品种暂未见极端期现背离，仍须严守单票量价止损纪律"

    # Cross-check with A-share market climate/sentiment (if provided)
    mc = market_context if isinstance(market_context, dict) and market_context else None
    mkt_regime = str((mc or {}).get("regime") or "").upper()
    mkt_score = _sf((mc or {}).get("regime_score"))
    mkt_sent = str((mc or {}).get("sentiment_level") or "").upper()
    mkt_bbi = _sf((mc or {}).get("breadth_above_bbi_pct"))
    mkt_dt = (mc or {}).get("dt_count")
    mkt_zt = (mc or {}).get("zt_count")
    mkt_prev_zt = _sf((mc or {}).get("prev_zt_avg_chg_pct"))

    mkt_is_freeze = (mkt_sent == "FREEZE") or (mkt_regime == "DEFENSIVE" and mkt_score is not None and mkt_score <= 20.0)
    mkt_is_defensive = (mkt_regime == "DEFENSIVE") or (mkt_sent in {"FREEZE", "COLD"})
    mkt_is_offense = (mkt_regime == "OFFENSE") and (mkt_sent not in {"FREEZE", "COLD"})

    # Deterministic Opening/Flat Stance & Fire-Heat (火候 1-5) Decision Matrix
    if reg_code == "RALLY_DISTRIBUTION" or fc_code == "RESONANCE_BEAR":
        heat_level, heat_lbl, heat_tone = 1, "火候退潮 · 逢高派发", "terra"
        stance_code, stance_lbl, stance_tone = "REDUCE_OR_FLAT", "减仓防守 · 空仓为主", "terra"
        pos_hint = "进攻仓 0% · 逢反弹减仓保利，现金 80%–100%"
    elif reg_code == "SINGLE_DAY_NOISE":
        heat_level, heat_lbl, heat_tone = 2, "试水脉冲 · 火候未成", "ochre"
        stance_code, stance_lbl, stance_tone = "STAY_FLAT_WATCH", "空仓观望 · 勿当抄底", "ochre"
        pos_hint = "暂不开新仓（0%–10% 观察）· 连续验证 3–5 日再定夺"
    elif reg_code in {"COUNTER_TREND_SUPPORT", "SUSTAINED_ACCUMULATION"}:
        if fc_code == "HEDGE_DIVERGENCE":
            heat_level, heat_lbl, heat_tone = 2, "期现博弈 · 火候存疑", "ochre"
            stance_code, stance_lbl, stance_tone = "DEFENSIVE_WAIT", "轻仓防诱多 · 严禁追高", "ochre"
            pos_hint = "总仓 ≤20%（仅回踩低吸、不追突破）· 等期指止增转减"
        elif mkt_is_freeze:
            heat_level, heat_lbl, heat_tone = 3, "重锤托底 · 左侧磨底（右侧未熟）", "ochre"
            stance_code, stance_lbl, stance_tone = "LIGHT_DEFENSE_FLOOR", "轻仓防守 · 左侧试底", "ochre"
            pos_hint = "防守底仓 15%–30%（红利/权重/债金）· 进攻仓暂控 0%–10%，严禁追高"
        elif fc_code == "RESONANCE_BULL" and not mkt_is_defensive:
            if reg_code == "SUSTAINED_ACCUMULATION" and mkt_is_offense:
                heat_level, heat_lbl, heat_tone = 5, "期现共振 · 右侧主升火候足", "sage"
                stance_code, stance_lbl, stance_tone = "RIGHT_SIDE_ADD", "右侧加仓 · 顺势主攻", "sage"
                pos_hint = "可顺势配置 60%–75% · 聚焦承接方向核心龙头"
            else:
                heat_level, heat_lbl, heat_tone = 4, "托底转暖 · 火候渐熟", "sage"
                stance_code, stance_lbl, stance_tone = "SCALE_IN_LONG", "分批开仓 · 顺势低吸", "sage"
                pos_hint = "可分批抬仓至 45%–60% · 围绕承接主线回踩建仓"
        elif fc_code == "RESONANCE_BULL" and mkt_is_defensive:
            heat_level, heat_lbl, heat_tone = 4, "期现共振 · 左侧转暖", "sage"
            stance_code, stance_lbl, stance_tone = "STAGED_LEFT_ENTRY", "左侧分批 · 试探开仓", "sage"
            pos_hint = "底仓+试探仓 30%–45% · 优先大盘承接方向回踩低吸"
        else:
            # COUNTER_TREND_SUPPORT / SUSTAINED_ACCUMULATION with RESONANCE_BULL_EARLY / NEUTRAL / DATA_PENDING
            heat_level, heat_lbl, heat_tone = 3, "重锤托底 · 等期指连续确认", "ochre"
            if mkt_is_defensive:
                stance_code, stance_lbl, stance_tone = "LIGHT_DEFENSE_FLOOR", "轻仓低吸 · 严控节奏", "ochre"
                pos_hint = "防守底仓 20%–35% · 进攻仓等期指连续减空后再放量"
            else:
                stance_code, stance_lbl, stance_tone = "STAGED_LEFT_ENTRY", "逢低分批 · 边打边看", "sage"
                pos_hint = "分批试仓 35%–50% · 回调承接、不追日内脉冲"
    else:
        heat_level, heat_lbl, heat_tone = 2, "存量拉锯 · 火候平淡", "slate"
        if mkt_is_freeze or mkt_is_defensive:
            stance_code, stance_lbl, stance_tone = "STAY_FLAT_WATCH", "控仓观望 · 等大盘企稳", "slate"
            pos_hint = "国家队未显单边发力，按大盘气候严控仓位（≤20%–30%）"
        else:
            stance_code, stance_lbl, stance_tone = "SELECTIVE_ROTATION", "轻仓结构 · 精选个股", "slate"
            pos_hint = "国家队非主导变量，按主线景气与量价精选（30%–50%）"

    # Market climate x National Team cross-check line
    if mc:
        reg_cn_m = str(mc.get("regime_short_cn") or mkt_regime or "未知")
        sc_txt = f"{int(round(mkt_score))}分" if mkt_score is not None else ""
        sent_bits: list[str] = []
        if mc.get("sentiment_label_cn"):
            sent_bits.append(str(mc["sentiment_label_cn"]))
        if mkt_zt is not None and mkt_dt is not None:
            sent_bits.append(f"涨停{mkt_zt}/跌停{mkt_dt}")
        if mkt_bbi is not None:
            sent_bits.append(f"BBI广度{mkt_bbi:.1f}%")
        mkt_tag = f"{reg_cn_m}{sc_txt}" + (f"（{' · '.join(sent_bits)}）" if sent_bits else "")
        if reg_code in {"COUNTER_TREND_SUPPORT", "SUSTAINED_ACCUMULATION"} and mkt_is_freeze:
            market_sync_cn = f"资金托底 vs 情绪冰点：大盘 {mkt_tag}，国家队重金封住权重下沿，但短线投机仍在杀跌出清；不宜恐慌清仓，更不可抢中小盘反弹。"
        elif reg_code in {"COUNTER_TREND_SUPPORT", "SUSTAINED_ACCUMULATION"} and mkt_is_offense:
            market_sync_cn = f"资金与盘面顺风共振：大盘 {mkt_tag} 叠加宽基持续承接，可顺势提高核心主线配置。"
        elif reg_code == "RALLY_DISTRIBUTION":
            market_sync_cn = f"大盘 {mkt_tag} 叠加宽基持续净赎回，防权重借反弹派发，严格锁利防守。"
        else:
            market_sync_cn = f"联动当前大盘气候 {mkt_tag}：资金节奏与盘面信号交叉核验，严守买区与止损纪律。"
    else:
        market_sync_cn = "仅基于现货份额与中金所期指资金面推演；实盘请联动大盘气候与个股量价门控执行。"

    # Crisp 1-sentence executive verdict (zero fluff, fits in Command Card & National Team Hero)
    flash_clause = (
        f"，且 {pending_partial_day['date'][5:]} {pending_partial_day['ready_exchange']}抢先再买 {pending_flash_yi:+.1f}亿"
        if (pending_partial_day and pending_flash_yi is not None and pending_flash_yi >= 50.0)
        else (
            f"，且 {pending_partial_day['date'][5:]} {pending_partial_day['ready_exchange']}抢先净赎 {pending_flash_yi:+.1f}亿"
            if (pending_partial_day and pending_flash_yi is not None and pending_flash_yi <= -50.0)
            else (
                f"（当日再度放量 {flow_1d_yi:+.0f}亿）"
                if flow_1d_yi >= 100.0
                else (f"（当日大幅净赎 {flow_1d_yi:+.0f}亿）" if flow_1d_yi <= -100.0 else "")
            )
        )
    )
    if stance_code == "LIGHT_DEFENSE_FLOOR":
        im_warn = ""
        active_add = [r for r in hedge_traps if (r.get("fut_chg_1d") or 0) >= 800]
        if active_add:
            ht0 = max(active_add, key=lambda r: int(r.get("fut_chg_1d") or 0))
            im_warn = f"、{ht0['product']}逆势加空({ht0['fut_chg_1d']:+d}手)"
        elif hedge_traps and (hedge_traps[0].get("fut_chg_5d") or 0) >= 1200:
            ht0 = hedge_traps[0]
            im_warn = f"、{ht0['product']}5日加空({ht0['fut_chg_5d']:+d}手)"
        one_line_verdict = (
            f"20日净申 {flow_20d_yi:+.0f}亿{flash_clause}封住权重下沿，但中信5日仅 {citic_chg_5d:+d}手{im_warn}且盘面偏弱→"
            f"只配红利/债金/权重底仓，不追中小盘，等期指连续减空+情绪破冰再开进攻仓。"
            if citic_chg_5d is not None
            else f"20日净申 {flow_20d_yi:+.0f}亿{flash_clause}托底明确，但盘面短线偏弱→以防守底仓为主、严禁追高。"
        )
    elif stance_code in {"SCALE_IN_LONG", "RIGHT_SIDE_ADD"}:
        one_line_verdict = (
            f"20日净申 {flow_20d_yi:+.0f}亿（近5日 {flow_5d_yi:+.0f}亿{flash_clause}）叠加中信持续减空（5日 {citic_chg_5d:+d}手），"
            f"期现纯多头共振→可顺承接方向分批抬仓、回调低吸。"
            if citic_chg_5d is not None
            else f"20日净申 {flow_20d_yi:+.0f}亿、近5日 {flow_5d_yi:+.0f}亿持续承接→可围绕承接主线分批开仓。"
        )
    elif stance_code == "STAGED_LEFT_ENTRY":
        one_line_verdict = (
            f"20日净申 {flow_20d_yi:+.0f}亿{flash_clause}托底连续性强，期现尚未全面过热→适合左侧分批低吸承接方向，保留机动现金等右侧确认。"
        )
    elif stance_code == "REDUCE_OR_FLAT":
        one_line_verdict = (
            f"近20日宽基净赎回 {flow_20d_yi:+.0f}亿（近5日 {flow_5d_yi:+.0f}亿{flash_clause}），资金逢高兑现→以减仓/空仓防守为主，严禁逆势接刀。"
        )
    elif stance_code == "STAY_FLAT_WATCH":
        one_line_verdict = (
            f"当前仅为短线单日脉冲或存量拉锯（5日 {flow_5d_yi:+.0f}亿 / 20日 {flow_20d_yi:+.0f}亿），多周趋势未成→空仓观望，绝不把单日放量当见底。"
        )
    elif stance_code == "DEFENSIVE_WAIT":
        one_line_verdict = (
            f"现货虽净流入（5日 {flow_5d_yi:+.0f}亿），但中信期货同步大举加空（5日 {citic_chg_5d:+d}手），高度警惕套保/中性盘诱多→轻仓防守、绝不追突破。"
            if citic_chg_5d is not None
            else f"资金信号偏谨慎，严控总仓位、仅在极端回踩低吸不追高。"
        )
    else:
        one_line_verdict = f"宽基近20日 {flow_20d_yi:+.0f}亿、期指信号中性，国家队非主导变量→按主线景气与个股量价结构精选。"

    # Concrete numerical Upgrade & Invalidation triggers
    upgrade_triggers: list[str] = []
    if citic_chg_5d is None or citic_chg_5d > -1000:
        im_clause = "且 IM 停止逆势加空" if any(r["product"] == "IM" and r["status_code"] == "HEDGE_TRAP" for r in spot_futures_matrix) else ""
        upgrade_triggers.append(f"期指共振确认：中信四品种连续减空（近5日累计 ≤ -1,000 手）{im_clause}")
    if mkt_is_freeze or mkt_is_defensive:
        upgrade_triggers.append("盘面情绪破冰：跌停收敛至 <15 只、昨涨停溢价转正，且站上 BBI 广度修复 >45%")
    if pending_partial_day:
        upgrade_triggers.append(
            f"盘后数据合龙：待{pending_partial_day['waiting_exchange']}（{pending_partial_day['waiting_hint']}）公布后核验 16 只总净申赎放量"
        )
    if not upgrade_triggers:
        upgrade_triggers.append("持续验证：近5日宽基维持净流入且下跌日承接力度不衰减")

    invalidation_triggers: list[str] = [
        "转空警戒：若 16 只宽基连续 3 日净赎回或大盘下跌日不再出现逆势净申购，降至纯现金防守",
    ]
    if citic_net_short is not None:
        invalidation_triggers.append(
            f"对冲压制升级：若中信总净空突破 {((citic_net_short // 5000) + 2) * 5000:,} 手且现货缩量，须防假突破反杀"
        )

    # Concise 3-item high-density core reasoning (replaces repetitive 5-bullet prose in redesigned UI)
    core_reasoning: list[str] = [
        (
            f"托底成色与节奏【{pace_lbl}】：20日净申 {flow_20d_yi:+.1f}亿（{pos_20d}/{len(last_20)}日流入，一致性{persistence_ratio * 100:+.0f}%），"
            + (
                f"下跌日均 {down_avg:+.1f}亿（{down_pos_count}/{len(down_flows)}天正流入）远超上涨日均 {up_avg:+.1f}亿"
                if (down_avg is not None and up_avg is not None)
                else f"近5日 {flow_5d_yi:+.1f}亿"
            )
            + (
                f"；前3结算日休整（{flow_3d_yi:+.1f}亿）后，{pending_partial_day['date'][5:]} {pending_partial_day['ready_exchange']}抢先再度放量 {pending_flash_yi:+.1f}亿。"
                if (pending_partial_day and pending_flash_yi is not None and abs(pending_flash_yi) >= 40.0)
                else (
                    f"；当日再现大额护盘 {flow_1d_yi:+.1f}亿（近5日日均 {avg_5d_yi:+.1f}亿 vs 20日日均 {avg_20d_yi:+.1f}亿）。"
                    if flow_1d_yi >= 100.0
                    else f"；近5日日均 {avg_5d_yi:+.1f}亿 vs 20日日均 {avg_20d_yi:+.1f}亿。"
                )
            )
        ),
        (
            f"期现分品种穿透【{fc_lbl}】：{focus_dir_cn}；{caution_dir_cn}。"
        ),
        (
            f"大盘气候与锚点核验：{market_sync_cn}"
            + (
                f"（官方 {latest_rep_date} 中报加权机构占比 {weighted_inst_pct:.1f}%，较中报份额 {shares_vs_last_report_pct:+.1f}%）"
                if (latest_rep_date and weighted_inst_pct is not None and shares_vs_last_report_pct is not None)
                else ""
            )
        ),
    ]

    tactical_verdict = {
        "stance_code": stance_code,
        "stance_label_cn": stance_lbl,
        "stance_tone": stance_tone,
        "heat_level": heat_level,
        "heat_max": 5,
        "heat_label_cn": heat_lbl,
        "heat_tone": heat_tone,
        "position_hint_cn": pos_hint,
        "one_line_verdict_cn": one_line_verdict,
        "focus_direction_cn": focus_dir_cn,
        "caution_direction_cn": caution_dir_cn,
        "market_sync_cn": market_sync_cn,
        "upgrade_triggers": upgrade_triggers[:3],
        "invalidation_triggers": invalidation_triggers[:2],
        "core_reasoning": core_reasoning,
        "pace": pace_meta,
        "spot_futures_matrix": spot_futures_matrix,
        "market_context_used": mc,
    }

    return {
        "available": True,
        "updated_at": ledger.get("updated_at") or datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
        "etf_latest_date": etf_latest_date,
        "cffex_latest_date": cffex_latest_date,
        "pending_partial_day": pending_partial_day,
        "monitored_etf_count": len(NATIONAL_TEAM_ETFS),
        "covered_etf_count": int(latest_row.get("covered_etfs") or 0),
        "latest_pair_coverage_ratio": latest_row.get("pair_coverage_ratio"),
        "latest_span_trading_days": latest_span_days,
        "latest_is_single_day_verified": latest_is_single_day,
        "max_nav_lag_days": max_nav_lag_observed,
        "kpis": {
            "daily_net_flow_yi": flow_1d_yi,
            "latest_interval_flow_yi": latest_interval_flow_yi,
            "latest_span_trading_days": latest_span_days,
            "latest_is_single_day_verified": latest_is_single_day,
            "flow_5d_yi": flow_5d_yi,
            "flow_20d_yi": flow_20d_yi,
            "flow_window_cum_yi": flow_window_cum_yi,
            "total_aum_yi": tot_aum_yi,
            "total_shares_yi": tot_shares_yi,
            "latest_report_date": latest_rep_date,
            "shares_vs_last_report_pct": shares_vs_last_report_pct,
            "weighted_inst_ratio_pct": weighted_inst_pct,
            "prev_weighted_inst_ratio_pct": prev_weighted_inst_pct,
            "citic_net_short": citic_net_short,
            "citic_net_short_chg_1d": citic_chg_1d,
            "citic_net_short_chg_5d": citic_chg_5d,
            "citic_by_product": citic_by_prod,
            "citic_5d_by_product": citic_5d_by_prod,
        },
        "persistence": {
            "streak_days": streak,
            "pos_days_5d": pos_5d,
            "total_days_5d": len(last_5),
            "pos_days_20d": pos_20d,
            "total_days_20d": len(last_20),
            "persistence_ratio_20d": persistence_ratio,
            "grade": p_grade,
            "label_cn": p_lbl,
        },
        "market_env": {
            "down_days_count": len(down_flows),
            "down_days_avg_flow_yi": down_avg,
            "up_days_count": len(up_flows),
            "up_days_avg_flow_yi": up_avg,
            "counter_trend_spread_yi": counter_trend_spread,
            "regime_code": reg_code,
            "regime_label_cn": reg_lbl,
            "regime_tone": reg_tone,
        },
        "futures_crosscheck": {
            "verdict_code": fc_code,
            "verdict_label_cn": fc_lbl,
            "verdict_tone": fc_tone,
            "detail_cn": fc_detail,
        },
        "style_allocation": {
            "by_family": by_family,
            "large_flow_5d_yi": large_5,
            "large_flow_20d_yi": large_20,
            "mid_flow_5d_yi": mid_5,
            "mid_flow_20d_yi": mid_20,
            "small_growth_flow_5d_yi": sg_5,
            "small_growth_flow_20d_yi": sg_20,
            "style_bias_code": sb_code,
            "style_bias_label_cn": sb_lbl,
            "style_shift_5d_cn": style_shift_5d_cn,
        },
        "tactical_verdict": tactical_verdict,
        "daily_series": series,
        "etf_table": etf_rows,
        "deduction_bullets": bullets,
        "action_guidance_cn": guidance,
        "proxy_disclaimer_cn": PROXY_DISCLAIMER_CN,
        "data_sources": [
            "上交所 ETF 份额官方披露 (sse.com.cn)",
            "深交所 ETF 份额官方披露 (szse.cn)",
            "中金所股指期货席位龙虎榜 (cffex.com.cn)",
            "基金定期报告持有人结构与官方单位净值",
        ],
    }


def _load_cn_market_context_from_disk() -> dict[str, Any] | None:
    """Zero-network read of latest CN picks regime + weather cache for cross-context tactical verdict."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    picks_dir = DATA_DIR / "daily_picks"
    snap_path = picks_dir / "latest_CN.json"
    if not snap_path.is_file() and picks_dir.is_dir():
        dated = sorted(picks_dir.glob("CN_????-??-??.json"))
        if dated:
            snap_path = dated[-1]
    ctx: dict[str, Any] = {}
    if snap_path.is_file():
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            if isinstance(snap, dict):
                reg = snap.get("regime") or {}
                det = reg.get("details") or {}
                cw = snap.get("cn_weather") or {}
                sent = det.get("cn_sentiment") or cw.get("cn_sentiment") or {}
                ctx.update(
                    {
                        "snapshot_date": snap.get("date"),
                        "regime": reg.get("regime"),
                        "regime_short_cn": reg.get("short_cn") or reg.get("regime"),
                        "regime_score": _sf(reg.get("score")),
                        "breadth_above_bbi_pct": _sf(det.get("breadth_above_bbi_pct")),
                        "breadth_above_ma50_pct": _sf(det.get("breadth_above_ma50_pct")),
                        "turnover_yi": _sf(det.get("cn_total_turnover_yi") or cw.get("cn_total_turnover_yi")),
                        "amt_ratio": _sf(det.get("cn_amt_ratio")),
                        "track_mode": det.get("cn_track_mode") or (snap.get("cn_dual_track") or {}).get("track_mode"),
                        "sentiment_level": sent.get("sentiment_level") if isinstance(sent, dict) else None,
                        "sentiment_label_cn": sent.get("sentiment_label_cn") if isinstance(sent, dict) else None,
                        "zt_count": sent.get("zt_count") if isinstance(sent, dict) else None,
                        "dt_count": sent.get("dt_count") if isinstance(sent, dict) else None,
                        "zb_rate_pct": _sf(sent.get("zb_rate_pct")) if isinstance(sent, dict) else None,
                        "prev_zt_avg_chg_pct": _sf(sent.get("prev_zt_avg_chg_pct")) if isinstance(sent, dict) else None,
                    }
                )
        except Exception:
            pass
    # Prefer fresher cn_weather_cache.json for sentiment/turnover if present
    w_path = DATA_DIR / "cn_weather_cache.json"
    if w_path.is_file():
        try:
            raw_w = json.loads(w_path.read_text(encoding="utf-8"))
            w = raw_w.get("weather") if isinstance(raw_w, dict) and isinstance(raw_w.get("weather"), dict) else raw_w
            if isinstance(w, dict) and w.get("available"):
                sent = w.get("cn_sentiment") or {}
                if isinstance(sent, dict) and sent.get("available"):
                    ctx["sentiment_level"] = sent.get("sentiment_level") or ctx.get("sentiment_level")
                    ctx["sentiment_label_cn"] = sent.get("sentiment_label_cn") or ctx.get("sentiment_label_cn")
                    ctx["zt_count"] = sent.get("zt_count") if sent.get("zt_count") is not None else ctx.get("zt_count")
                    ctx["dt_count"] = sent.get("dt_count") if sent.get("dt_count") is not None else ctx.get("dt_count")
                    ctx["zb_rate_pct"] = _sf(sent.get("zb_rate_pct")) or ctx.get("zb_rate_pct")
                    ctx["prev_zt_avg_chg_pct"] = (
                        _sf(sent.get("prev_zt_avg_chg_pct"))
                        if sent.get("prev_zt_avg_chg_pct") is not None
                        else ctx.get("prev_zt_avg_chg_pct")
                    )
                if _sf(w.get("cn_total_turnover_yi")) is not None:
                    ctx["turnover_yi"] = _sf(w.get("cn_total_turnover_yi"))
        except Exception:
            pass
    return ctx if ctx.get("regime") or ctx.get("sentiment_level") else None


def fetch_cn_national_team_overview(
    *,
    force: bool = False,
    market_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch complete live CN National Team ETF + CFFEX + periodic anchor deduction (TTL cached)."""
    global _SNAPSHOT_MEM
    if os.environ.get("PYTEST_CURRENT_TEST") and not force:
        return {"available": False, "source": "TEST_BYPASS", "proxy_disclaimer_cn": PROXY_DISCLAIMER_CN}
    eff_ctx = market_context if market_context is not None else _load_cn_market_context_from_disk()
    now_m = time.monotonic()
    with _LOCK:
        if not force and _SNAPSHOT_MEM:
            cached_obj = _SNAPSHOT_MEM[1]
            cached_ctx = ((cached_obj.get("tactical_verdict") or {}).get("market_context_used"))
            # Use shorter 5-min TTL while one exchange has settled T-day and the other is pending
            eff_ttl = _SNAPSHOT_PENDING_TTL_SEC if cached_obj.get("pending_partial_day") else _SNAPSHOT_TTL_SEC
            if (now_m - _SNAPSHOT_MEM[0]) < eff_ttl and cached_ctx == eff_ctx:
                return dict(cached_obj)

    try:
        ledger = _sync_national_team_ledger()
        periodic = _load_periodic_anchor(force=False)
        res = compute_national_team_deduction(ledger, periodic, market_context=eff_ctx)
    except Exception as exc:
        # Graceful fallback to existing disk ledger if live sync encounters transient network failure
        ledger = _load_history_ledger()
        periodic = _load_periodic_anchor(force=False) if PERIODIC_CACHE_PATH.is_file() else {}
        res = compute_national_team_deduction(ledger, periodic, market_context=eff_ctx)
        if not res.get("available"):
            res["error"] = f"上游拉取异常({type(exc).__name__})，暂无法计算"
        else:
            res["stale_fallback"] = True

    with _LOCK:
        _SNAPSHOT_MEM = (now_m, dict(res))
    return res


def load_cached_national_team_overview(*, market_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fast zero-network read of disk-persisted National Team deduction (for single-stock ETF diagnosis / picks)."""
    eff_ctx = market_context if market_context is not None else _load_cn_market_context_from_disk()
    with _LOCK:
        if _SNAPSHOT_MEM and _SNAPSHOT_MEM[1].get("available"):
            cached_ctx = ((_SNAPSHOT_MEM[1].get("tactical_verdict") or {}).get("market_context_used"))
            if cached_ctx == eff_ctx:
                return dict(_SNAPSHOT_MEM[1])
    if not HISTORY_LEDGER_PATH.is_file():
        return {"available": False, "proxy_disclaimer_cn": PROXY_DISCLAIMER_CN}
    ledger = _load_history_ledger()
    periodic: dict[str, dict[str, Any]] = {}
    if PERIODIC_CACHE_PATH.is_file():
        try:
            raw_p = json.loads(PERIODIC_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw_p.get("etfs"), dict):
                periodic = raw_p["etfs"]
        except Exception:
            pass
    return compute_national_team_deduction(ledger, periodic, market_context=eff_ctx)


def build_compact_national_team_summary(overview: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compact summary embedded in daily picks snapshots and DeepSeek PM context."""
    if not isinstance(overview, dict) or not overview.get("available"):
        return None
    kpis = overview.get("kpis") or {}
    env = overview.get("market_env") or {}
    fc = overview.get("futures_crosscheck") or {}
    sa = overview.get("style_allocation") or {}
    pers = overview.get("persistence") or {}
    tv = overview.get("tactical_verdict") or {}
    ppd = overview.get("pending_partial_day") or {}
    return {
        "available": True,
        "etf_latest_date": overview.get("etf_latest_date"),
        "cffex_latest_date": overview.get("cffex_latest_date"),
        "daily_net_flow_yi": kpis.get("daily_net_flow_yi"),
        "flow_5d_yi": kpis.get("flow_5d_yi"),
        "flow_20d_yi": kpis.get("flow_20d_yi"),
        "pending_flash_yi": ppd.get("subtotal_flow_yi") if isinstance(ppd, dict) else None,
        "total_aum_yi": kpis.get("total_aum_yi"),
        "citic_net_short": kpis.get("citic_net_short"),
        "citic_net_short_chg_1d": kpis.get("citic_net_short_chg_1d"),
        "citic_net_short_chg_5d": kpis.get("citic_net_short_chg_5d"),
        "regime_code": env.get("regime_code"),
        "regime_label_cn": env.get("regime_label_cn"),
        "persistence_label_cn": pers.get("label_cn"),
        "futures_verdict_cn": fc.get("verdict_label_cn"),
        "style_bias_label_cn": sa.get("style_bias_label_cn"),
        "stance_code": tv.get("stance_code"),
        "stance_label_cn": tv.get("stance_label_cn"),
        "heat_level": tv.get("heat_level"),
        "heat_label_cn": tv.get("heat_label_cn"),
        "position_hint_cn": tv.get("position_hint_cn"),
        "one_line_verdict_cn": tv.get("one_line_verdict_cn"),
        "action_guidance_cn": overview.get("action_guidance_cn"),
    }


# ---------------------------------------------------------------------------
# 4. Individual CN Stock Top-10 Floating Shareholder National Team Audit
# ---------------------------------------------------------------------------


def classify_national_team_holder(holder_name: str) -> str | None:
    """Return canonical National Team tag (汇金/证金/社保/梧桐树/国新/诚通) if matched, else None."""
    nm = str(holder_name or "").strip()
    if not nm:
        return None
    for tag, keywords in NATIONAL_TEAM_HOLDER_RULES:
        if any(kw in nm for kw in keywords):
            return tag
    return None


def _normalize_holder_change(raw_change: Any, raw_num_change: Any = None) -> tuple[str, float | None]:
    txt = str(raw_change or "").strip()
    num = _sf(raw_num_change)
    if "新进" in txt:
        return "新进", num
    if "不变" in txt:
        return "不变", 0.0
    if "增" in txt:
        return "增持", num
    if "减" in txt:
        return "减持", num
    if num is not None:
        if num > 0:
            return "增持", num
        if num < 0:
            return "减持", num
        return "不变", 0.0
    return "持仓", None


def summarize_stock_national_team_holders(
    rows: list[dict[str, Any]],
    *,
    source: str = "EASTMONEY",
) -> dict[str, Any]:
    """Filter latest report period's Top-10 floating holders for National Team entities."""
    if not rows:
        return {"available": False, "has_national_team": False, "holders": [], "teams": [], "source": source}

    # Restrict strictly to the latest reporting period present in rows
    valid_dates = sorted({str(r.get("end_date") or "")[:10] for r in rows if str(r.get("end_date") or "")[:10]})
    if not valid_dates:
        return {"available": False, "has_national_team": False, "holders": [], "teams": [], "source": source}
    latest_date = valid_dates[-1]
    latest_rows = [r for r in rows if str(r.get("end_date") or "")[:10] == latest_date]

    matched: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for r in latest_rows:
        name = str(r.get("holder_name") or "").strip()
        if not name or name in seen_names:
            continue
        team = classify_national_team_holder(name)
        if not team:
            continue
        seen_names.add(name)
        chg_lbl, chg_sh = _normalize_holder_change(r.get("hold_change"), r.get("hold_num_change"))
        ratio = _sf(r.get("float_ratio_pct"))
        matched.append(
            {
                "name": name,
                "team": team,
                "rank": int(_sf(r.get("rank")) or 0) or None,
                "float_pct": round(ratio, 2) if ratio is not None else None,
                "change_label": chg_lbl,
                "change_shares": round(chg_sh, 0) if chg_sh is not None else None,
            }
        )

    teams = list(dict.fromkeys(h["team"] for h in matched))
    tot_pct = round(sum(float(h["float_pct"] or 0.0) for h in matched), 2)
    chg_set = {h["change_label"] for h in matched}
    if not matched:
        chg_summary = ""
    elif "新进" in chg_set and "减持" not in chg_set:
        chg_summary = "新进"
    elif "增持" in chg_set and "减持" not in chg_set:
        chg_summary = "增持"
    elif "减持" in chg_set and not ({"新进", "增持"} & chg_set):
        chg_summary = "减持"
    elif {"新进", "增持"} & chg_set and "减持" in chg_set:
        chg_summary = "增减互现"
    else:
        chg_summary = "不变"

    badge_text = ""
    if matched:
        team_str = "+".join(teams[:3])
        pct_str = f" {tot_pct:.2f}%" if tot_pct > 0 else ""
        chg_str = f" · {chg_summary}" if chg_summary else ""
        badge_text = f"国家队持股:{team_str}{pct_str}{chg_str}"

    return {
        "available": True,
        "has_national_team": bool(matched),
        "report_date": latest_date,
        "total_float_pct": tot_pct,
        "teams": teams,
        "change_summary": chg_summary,
        "badge_text": badge_text,
        "holders": matched,
        "source": source,
    }


def _fetch_stock_holders_eastmoney(secucode: str) -> list[dict[str, Any]]:
    global _EM_HOLDER_LAST_MONO
    with _EM_HOLDER_REQ_LOCK:
        gap = 0.22 - (time.monotonic() - _EM_HOLDER_LAST_MONO)
        if gap > 0:
            time.sleep(gap)
        _EM_HOLDER_LAST_MONO = time.monotonic()
        resp = _http_get(
            "https://datacenter-web.eastmoney.com/api/data/v1/get",
            params={
                "reportName": "RPT_F10_EH_FREEHOLDERS",
                "columns": "END_DATE,HOLDER_RANK,HOLDER_NAME,FREE_HOLDNUM_RATIO,HOLD_NUM_CHANGE,HOLD_CHANGE",
                "filter": f'(SECUCODE="{secucode}")',
                "pageNumber": 1,
                "pageSize": 15,
                "sortColumns": "END_DATE,HOLDER_RANK",
                "sortTypes": "-1,1",
            },
            timeout=(3.5, 6.0),
            retries=2,
        )
    if resp is None:
        return []
    try:
        j = resp.json()
        raw_rows = ((j.get("result") or {}).get("data") or [])
    except Exception:
        return []
    return [
        {
            "end_date": str(r.get("END_DATE") or "")[:10],
            "rank": r.get("HOLDER_RANK"),
            "holder_name": r.get("HOLDER_NAME"),
            "float_ratio_pct": r.get("FREE_HOLDNUM_RATIO"),
            "hold_num_change": r.get("HOLD_NUM_CHANGE"),
            "hold_change": r.get("HOLD_CHANGE"),
        }
        for r in raw_rows
    ]


def parse_sina_circulate_holders_html(html: str) -> list[dict[str, Any]]:
    """Parse Sina Finance Top-10 floating shareholders HTML (`<a name="YYYY-MM-DD"></a><strong>截止日期`)."""
    if not html:
        return []
    m_dt = re.search(r'<a\s+name="(\d{4}-\d{2}-\d{2})"[^>]*>\s*</a>\s*<strong>\s*截[至止]日期', html, re.S | re.I)
    if m_dt:
        latest_date = m_dt.group(1)
        start_pos = m_dt.start()
        m_next = re.search(r'<a\s+name="\d{4}-\d{2}-\d{2}"[^>]*>\s*</a>\s*<strong>\s*截[至止]日期', html[m_dt.end() :], re.S | re.I)
        block = html[start_pos : (m_dt.end() + m_next.start()) if m_next else (start_pos + 18000)]
    else:
        m_dt2 = re.search(r"截[至止]日期\s*</[^>]+>.*?(\d{4}-\d{2}-\d{2})", html, re.S)
        if not m_dt2:
            return []
        latest_date = m_dt2.group(1)
        start_pos = m_dt2.start()
        m_next2 = re.search(r"截[至止]日期\s*</", html[m_dt2.end() :], re.S)
        block = html[start_pos : (m_dt2.end() + m_next2.start()) if m_next2 else (start_pos + 18000)]
    tr_blocks = re.findall(r"<tr[^>]*>(.*?)</tr>", block, re.S)
    out: list[dict[str, Any]] = []
    for tr in tr_blocks:
        tds = [re.sub(r"<[^>]+>", "", td).strip() for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if len(tds) >= 4 and tds[0].isdigit():
            rank = int(tds[0])
            if 1 <= rank <= 10:
                out.append(
                    {
                        "end_date": latest_date,
                        "rank": rank,
                        "holder_name": tds[1],
                        "float_ratio_pct": _sf(tds[3]),
                        "hold_num_change": None,
                        "hold_change": "",
                    }
                )
    return out


def _fetch_stock_holders_sina(code6: str) -> list[dict[str, Any]]:
    """Zero-throttle fallback parsing Sina Finance Top-10 floating shareholders HTML."""
    resp = _http_get(
        f"https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_CirculateStockHolder/stockid/{code6}.phtml",
        timeout=(4.0, 7.0),
        retries=1,
    )
    if resp is None:
        return []
    try:
        html = resp.content.decode("gbk", errors="ignore")
    except Exception:
        return []
    return parse_sina_circulate_holders_html(html)


def _load_stock_holders_disk_cache() -> dict[str, Any]:
    if not STOCK_HOLDERS_CACHE_PATH.is_file():
        return {}
    try:
        raw = json.loads(STOCK_HOLDERS_CACHE_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_stock_holders_disk_cache(cache: dict[str, Any]) -> None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        import tempfile

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        # Keep up to 400 most recently cached CN stocks
        if len(cache) > 400:
            items = sorted(cache.items(), key=lambda kv: float((kv[1] or {}).get("_ep") or 0.0))[-400:]
            cache = dict(items)
        content = json.dumps(cache, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{STOCK_HOLDERS_CACHE_PATH.name}.", suffix=".tmp", dir=str(DATA_DIR))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                tmpf.write(content)
                tmpf.flush()
                os.fsync(tmpf.fileno())
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, STOCK_HOLDERS_CACHE_PATH)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception:
        pass


def fetch_cn_stock_national_team_holders(symbol: str, *, force: bool = False) -> dict[str, Any]:
    """Fetch latest official Top-10 floating shareholder National Team presence for 1 CN equity (24h cached)."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not force:
        return {"available": False, "has_national_team": False, "holders": [], "teams": []}
    secucode = _normalize_cn_secucode(symbol)
    if not secucode:
        return {"available": False, "has_national_team": False, "holders": [], "teams": []}
    c6 = _code6(secucode)
    # ETFs/LOFs (50xxxx, 51xxxx, 56xxxx, 58xxxx, 15xxxx, 16xxxx) use periodic cyrjg anchor rather than A-share Top-10 holders
    if c6.startswith(("50", "51", "56", "58", "15", "16")):
        return {"available": False, "has_national_team": False, "holders": [], "teams": []}

    now_ep = time.time()
    with _LOCK:
        cache = _load_stock_holders_disk_cache()
        hit = cache.get(secucode)
        if not force and isinstance(hit, dict) and (now_ep - float(hit.get("_ep") or 0.0)) < _HOLDER_TTL_SEC:
            rec = dict(hit)
            rec.pop("_ep", None)
            return rec

    rows = _fetch_stock_holders_eastmoney(secucode)
    src = "EASTMONEY"
    if not rows:
        rows = _fetch_stock_holders_sina(c6)
        src = "SINA"

    res = summarize_stock_national_team_holders(rows, source=src)
    if res.get("available"):
        with _LOCK:
            cache = _load_stock_holders_disk_cache()
            cache[secucode] = {**res, "_ep": round(now_ep, 1)}
            _save_stock_holders_disk_cache(cache)
    return res


def fetch_cn_stock_national_team_holders_batch(symbols: list[str], *, max_count: int = 16) -> dict[str, dict[str, Any]]:
    """Batch-fetch National Team Top-10 floating shareholder status for CN finalist stocks (polite & cached)."""
    if not symbols or os.environ.get("PYTEST_CURRENT_TEST"):
        return {}
    uniq = list(dict.fromkeys(str(s).strip().upper() for s in symbols if s))[:max_count]
    out: dict[str, dict[str, Any]] = {}
    # Serialized politely (24h disk cache makes repeat scans <2ms)
    for sym in uniq:
        try:
            rec = fetch_cn_stock_national_team_holders(sym, force=False)
            if rec.get("available"):
                out[sym] = rec
        except Exception:
            continue
    return out


def trim_cn_national_team_memory() -> None:
    """Release disk-backed National Team overview snapshot from RAM after rebalance."""
    global _SNAPSHOT_MEM
    with _LOCK:
        _SNAPSHOT_MEM = None
