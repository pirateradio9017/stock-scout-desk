"""CN Native Market Intelligence: Weather Thermometer, Liquidity/Style, Unlocks, Announcements & Intraday VWAP.

Designed with strict fault isolation, short timeouts, TTL caching, and pytest bypass so any
upstream feed outage degrades gracefully without ever blocking scans or breaking tests.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
WEATHER_CACHE_PATH = DATA_DIR / "cn_weather_cache.json"
TZ_CN = timezone(timedelta(hours=8))

_LOCK = threading.RLock()
_WEATHER_MEM: tuple[float, dict[str, Any]] | None = None
_WEATHER_TTL_SEC = 90.0
_PREV_TURNOVER_MEM: dict[str, tuple[float, dict[str, Any]]] = {}
_PREV_TURNOVER_TTL_SEC = 1800.0
_UNLOCK_MEM: tuple[float, dict[str, dict[str, Any]]] | None = None
_UNLOCK_TTL_SEC = 1800.0
_FORECAST_MEM: tuple[float, dict[str, dict[str, Any]]] | None = None
_FORECAST_TTL_SEC = 1800.0
_MARGIN_MEM: tuple[float, dict[str, Any]] | None = None
_MARGIN_TTL_SEC = 21600.0
_NOTICE_MEM: dict[str, tuple[float, dict[str, Any]]] = {}
_NOTICE_TTL_SEC = 1800.0


def trim_cn_market_intel_memory() -> None:
    """Release bulk unlock/forecast maps & bound per-symbol notice cache after rebalance completion."""
    global _UNLOCK_MEM, _FORECAST_MEM
    with _LOCK:
        _UNLOCK_MEM = None
        _FORECAST_MEM = None
        if len(_PREV_TURNOVER_MEM) > 4:
            for k_old in list(_PREV_TURNOVER_MEM.keys())[:-4]:
                _PREV_TURNOVER_MEM.pop(k_old, None)
        if len(_NOTICE_MEM) > 48:
            for k_old in list(_NOTICE_MEM.keys())[:-48]:
                _NOTICE_MEM.pop(k_old, None)

_NEG_NOTICE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("立案调查", "severe"),
    ("行政处罚", "severe"),
    ("退市风险", "severe"),
    ("风险警示", "severe"),
    ("被实施ST", "severe"),
    ("业绩预亏", "severe"),
    ("首亏", "severe"),
    ("续亏", "severe"),
    ("减持计划", "warn"),
    ("拟减持", "warn"),
    ("减持股份", "warn"),
    ("大股东减持", "warn"),
    ("警示函", "warn"),
    ("监管函", "warn"),
    ("问询函", "warn"),
    ("业绩预减", "warn"),
    ("业绩下修", "warn"),
    ("异常波动", "info"),
    ("质押", "info"),
)
_POS_NOTICE_KEYWORDS: tuple[str, ...] = (
    "业绩预增",
    "业绩快报",
    "扭亏",
    "重大合同",
    "中标",
    "回购股份",
    "增持计划",
    "股权激励",
    "分红派息",
)


def _sf(v: Any) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _code6(symbol: str) -> str:
    return re.sub(r"\D", "", str(symbol or ""))[:6]


def _tencent_prefix(symbol: str) -> str:
    s = str(symbol or "").upper()
    c = _code6(s)
    if s.endswith(".SH") or c.startswith(("5", "6", "9")):
        return f"sh{c}"
    return f"sz{c}"


def _fetch_tencent_indices_and_turnover() -> dict[str, Any]:
    """Fetch live SH+SZ total turnover and 6 major CN style indices from Tencent (<0.2s)."""
    codes = [
        ("sh000001", "上证指数", "sh_idx"),
        ("sz399001", "深证成指", "sz_idx"),
        ("sh000300", "沪深300", "large_core"),
        ("sh000905", "中证500", "mid_growth"),
        ("sh000852", "中证1000", "small_growth"),
        ("sz399006", "创业板指", "chinext"),
        ("sh000688", "科创50", "star50"),
        ("sh000922", "中证红利", "dividend"),
    ]
    url = "http://qt.gtimg.cn/q=" + ",".join(c[0] for c in codes)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        text = resp.read().decode("gbk", errors="ignore")

    parsed: dict[str, dict[str, Any]] = {}
    for line in text.strip().splitlines():
        m = re.match(r'^v_(\w+)="(.*)";?$', line.strip())
        if not m:
            continue
        k, payload = m.group(1), m.group(2)
        parts = payload.split("~")
        if len(parts) < 38:
            continue
        px = _sf(parts[3])
        chg_pct = _sf(parts[32])
        amt_wan = _sf(parts[37])  # 万元
        trade_ts = str(parts[30] or "")
        parsed[k] = {
            "name": parts[1],
            "price": round(px, 2) if px is not None else None,
            "chg_pct": round(chg_pct, 2) if chg_pct is not None else None,
            "turnover_yi": round(amt_wan / 10000.0, 1) if amt_wan is not None else None,
            "trade_date": f"{trade_ts[:4]}-{trade_ts[4:6]}-{trade_ts[6:8]}" if len(trade_ts) >= 8 else None,
        }

    sh_amt = (parsed.get("sh000001") or {}).get("turnover_yi") or 0.0
    sz_amt = (parsed.get("sz399001") or {}).get("turnover_yi") or 0.0
    total_yi = round(sh_amt + sz_amt, 1) if (sh_amt > 0 and sz_amt > 0) else None
    trade_date = (parsed.get("sh000001") or {}).get("trade_date") or (parsed.get("sz399001") or {}).get("trade_date")

    styles: dict[str, dict[str, Any]] = {}
    for code, label, key in codes[2:]:
        if code in parsed:
            styles[key] = {
                "code": code,
                "label": label,
                "price": parsed[code]["price"],
                "chg_pct": parsed[code]["chg_pct"],
            }
    return {
        "available": bool(parsed),
        "trade_date": trade_date,
        "sh_turnover_yi": sh_amt or None,
        "sz_turnover_yi": sz_amt or None,
        "total_turnover_yi": total_yi,
        "styles": styles,
    }


def _cn_elapsed_trading_minutes(now_cn: datetime | None = None) -> float:
    """Return elapsed continuous trading minutes for CN cash equity session (0..240)."""
    cur = now_cn or datetime.now(TZ_CN)
    mins = cur.hour * 60 + cur.minute + cur.second / 60.0
    if mins <= 9 * 60 + 30:
        return 0.0
    if mins <= 11 * 60 + 30:
        return mins - (9 * 60 + 30)
    if mins < 13 * 60:
        return 120.0
    if mins <= 15 * 60:
        return 120.0 + (mins - 13 * 60)
    return 240.0


def _cn_expected_volume_share(elapsed_min: float) -> float:
    """Empirical U-shaped A-share cumulative turnover fraction by elapsed trading minutes (0..240)."""
    if elapsed_min <= 0.0:
        return 0.0
    if elapsed_min >= 240.0:
        return 1.0
    # Empirical A-share intraday volume curve: morning ~59%, first 30m ~24%, tail 30m ~14%
    knots: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (5.0, 0.065),
        (15.0, 0.145),
        (30.0, 0.240),
        (60.0, 0.390),
        (90.0, 0.500),
        (120.0, 0.595),
        (150.0, 0.685),
        (180.0, 0.770),
        (210.0, 0.860),
        (240.0, 1.000),
    )
    for idx in range(1, len(knots)):
        x0, y0 = knots[idx - 1]
        x1, y1 = knots[idx]
        if elapsed_min <= x1:
            t = (elapsed_min - x0) / max(1e-6, x1 - x0)
            return y0 + t * (y1 - y0)
    return 1.0


def _is_cn_turnover_intraday(trade_date: str | None, now_cn: datetime | None = None) -> bool:
    """True only when trade_date is today (CN) and market is in pre-close intraday window (09:25-14:55)."""
    cur_cn = now_cn or datetime.now(TZ_CN)
    if trade_date and str(trade_date)[:10] != cur_cn.strftime("%Y-%m-%d"):
        return False
    if cur_cn.weekday() >= 5:
        return False
    try:
        from advisor.data_loader import is_cn_trading_day

        if not is_cn_trading_day(cur_cn.date()):
            return False
    except Exception:
        pass
    hhmm = cur_cn.hour * 100 + cur_cn.minute
    return 925 <= hhmm < 1455


def _fetch_eastmoney_prev_turnover_yi(trade_date: str | None = None) -> dict[str, Any]:
    """Fetch previous trading day's SH+SZ combined turnover (in 亿元): Sohu hisHq primary + Eastmoney fallback (<0.3s)."""
    td_key = str(trade_date or datetime.now(TZ_CN).strftime("%Y-%m-%d"))[:10]
    now_m = time.monotonic()
    with _LOCK:
        cached = _PREV_TURNOVER_MEM.get(td_key)
        if cached and (now_m - cached[0]) < _PREV_TURNOVER_TTL_SEC:
            return dict(cached[1])

    out: dict[str, Any] = {"available": False}
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return out

    def _fetch_sohu_batch() -> tuple[dict[str, float], dict[str, float]]:
        end_dt = datetime.strptime(td_key, "%Y-%m-%d")
        start_s = (end_dt - timedelta(days=25)).strftime("%Y%m%d")
        end_s = (end_dt + timedelta(days=1)).strftime("%Y%m%d")
        u = f"https://q.stock.sohu.com/hisHq?code=zs_000001,zs_399001&start={start_s}&end={end_s}&stat=1&order=D&period=d"
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = json.loads(resp.read().decode("gbk", errors="ignore"))
        sh_m: dict[str, float] = {}
        sz_m: dict[str, float] = {}
        if isinstance(raw, list):
            for block in raw:
                if not isinstance(block, dict):
                    continue
                code = str(block.get("code") or "")
                target = sh_m if code == "zs_000001" else (sz_m if code == "zs_399001" else None)
                if target is None:
                    continue
                for row in (block.get("hq") or []):
                    if isinstance(row, list) and len(row) >= 9:
                        dt_s = str(row[0])[:10]
                        amt_wan = _sf(row[8])  # 万元
                        if dt_s and amt_wan is not None and amt_wan > 0:
                            target[dt_s] = round(amt_wan / 10000.0, 1)
        return sh_m, sz_m

    def _fetch_em(secid: str) -> dict[str, float]:
        u = (
            f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
            f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
            f"&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt=0&end=20500101&lmt=8"
        )
        req = urllib.request.Request(
            u,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"},
        )
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
        klines = (raw.get("data") or {}).get("klines") or []
        by_dt: dict[str, float] = {}
        for row in klines:
            parts = str(row).split(",")
            if len(parts) >= 7:
                dt_s = parts[0][:10]
                amt = _sf(parts[6])
                if dt_s and amt is not None and amt > 0:
                    by_dt[dt_s] = round(amt / 1e8, 1)
        return by_dt

    for pair_loader in (
        _fetch_sohu_batch,
        lambda: (_fetch_em("1.000001"), _fetch_em("0.399001")),
    ):
        try:
            sh_map, sz_map = pair_loader()
            common_prev = sorted(d for d in (set(sh_map) & set(sz_map)) if d < td_key)
            if common_prev:
                prev_dt = common_prev[-1]
                prev_sh = sh_map[prev_dt]
                prev_sz = sz_map[prev_dt]
                out = {
                    "available": True,
                    "prev_trade_date": prev_dt,
                    "prev_sh_yi": prev_sh,
                    "prev_sz_yi": prev_sz,
                    "prev_turnover_yi": round(prev_sh + prev_sz, 1),
                }
                break
        except Exception:
            continue

    if out.get("available"):
        with _LOCK:
            _PREV_TURNOVER_MEM[td_key] = (now_m, dict(out))
    return out


def compute_cn_turnover_delta(
    total_turnover_yi: float | None,
    trade_date: str | None = None,
    *,
    now_cn: datetime | None = None,
) -> dict[str, Any]:
    """Compute SH+SZ turnover change vs previous trading day (in 亿元 & %) with intraday U-curve full-day projection."""
    tot = _sf(total_turnover_yi)
    if tot is None or tot <= 0:
        return {}
    prev_info = _fetch_eastmoney_prev_turnover_yi(trade_date)
    prev_yi = _sf(prev_info.get("prev_turnover_yi"))
    cur_cn = now_cn or datetime.now(TZ_CN)
    is_intraday = _is_cn_turnover_intraday(trade_date, now_cn=cur_cn)
    res: dict[str, Any] = {
        "cn_turnover_is_intraday": is_intraday,
    }
    if is_intraday:
        elapsed = _cn_elapsed_trading_minutes(cur_cn)
        share = _cn_expected_volume_share(elapsed)
        if elapsed >= 5.0 and share >= 0.05:
            proj_yi = round(tot / share, 1)
            res["cn_turnover_elapsed_min"] = round(elapsed, 1)
            res["cn_projected_turnover_yi"] = proj_yi
            if prev_yi is not None and prev_yi > 0:
                res["cn_projected_delta_yi"] = round(proj_yi - prev_yi, 1)
                res["cn_projected_delta_pct"] = round((proj_yi / prev_yi - 1.0) * 100.0, 1)
    if prev_yi is not None and prev_yi > 0:
        delta_yi = round(tot - prev_yi, 1)
        delta_pct = round((tot / prev_yi - 1.0) * 100.0, 1)
        res.update(
            {
                "cn_prev_trade_date": prev_info.get("prev_trade_date"),
                "cn_prev_turnover_yi": prev_yi,
                "cn_turnover_delta_yi": delta_yi,
                "cn_turnover_delta_pct": delta_pct,
            }
        )
    return res


def _fetch_akshare_sentiment(trade_date_yyyymmdd: str) -> dict[str, Any]:
    """Fetch CN short-term sentiment thermometer in parallel: limit-ups, limit-downs, broken boards, prev-ZT premium."""
    import akshare as ak

    out: dict[str, Any] = {
        "available": False,
        "trade_date": trade_date_yyyymmdd,
        "zt_count": None,
        "dt_count": None,
        "zb_count": None,
        "zb_rate_pct": None,
        "prev_zt_count": None,
        "prev_zt_avg_chg_pct": None,
        "max_board_height": None,
        "sentiment_level": "NEUTRAL",
        "sentiment_label_cn": "正常轮动",
    }

    def _call(fn: Any) -> Any:
        try:
            return fn(date=trade_date_yyyymmdd)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="cn_sent") as pool:
        f_zt = pool.submit(_call, ak.stock_zt_pool_em)
        f_dt = pool.submit(_call, ak.stock_zt_pool_dtgc_em)
        f_zb = pool.submit(_call, ak.stock_zt_pool_zbgc_em)
        f_prev = pool.submit(_call, ak.stock_zt_pool_previous_em)
        df_zt = f_zt.result()
        df_dt = f_dt.result()
        df_zb = f_zb.result()
        df_prev = f_prev.result()

    got_any = False
    if df_zt is not None:
        out["zt_count"] = int(len(df_zt))
        if "连板数" in df_zt.columns and len(df_zt) > 0:
            mb = pd.to_numeric(df_zt["连板数"], errors="coerce").max()
            if pd.notna(mb):
                out["max_board_height"] = int(mb)
        got_any = True

    if df_dt is not None:
        out["dt_count"] = int(len(df_dt))
        got_any = True

    if df_zb is not None:
        out["zb_count"] = int(len(df_zb))
        got_any = True

    if df_prev is not None and len(df_prev) > 0:
        out["prev_zt_count"] = int(len(df_prev))
        if "涨跌幅" in df_prev.columns:
            avg_c = pd.to_numeric(df_prev["涨跌幅"], errors="coerce").dropna().mean()
            if pd.notna(avg_c):
                out["prev_zt_avg_chg_pct"] = round(float(avg_c), 2)
        got_any = True

    if not got_any:
        return out

    out["available"] = True
    zt_c = int(out["zt_count"] or 0)
    dt_c = int(out["dt_count"] or 0)
    zb_c = int(out["zb_count"] or 0)
    if (zt_c + zb_c) > 0:
        out["zb_rate_pct"] = round(zb_c / (zt_c + zb_c) * 100.0, 1)

    prev_zt = out["prev_zt_avg_chg_pct"]
    zb_r = out["zb_rate_pct"] or 0.0

    if (prev_zt is not None and prev_zt <= -1.5) or (dt_c >= 25 and dt_c >= zt_c):
        out["sentiment_level"] = "FREEZE"
        out["sentiment_label_cn"] = "情绪冰点(冻结追高)"
    elif zb_r >= 45.0 or (prev_zt is not None and prev_zt <= -0.5) or dt_c >= 20:
        out["sentiment_level"] = "COLD"
        out["sentiment_label_cn"] = "接力分歧偏弱"
    elif prev_zt is not None and prev_zt >= 1.5 and zt_c >= 50 and dt_c <= 8:
        out["sentiment_level"] = "HOT"
        out["sentiment_label_cn"] = "短线赚钱效应活跃"
    else:
        out["sentiment_level"] = "NEUTRAL"
        out["sentiment_label_cn"] = "正常结构轮动"
    return out


_NEG_CACHE_TTL_SEC = 60.0


def _fetch_official_margin_trend() -> dict[str, Any]:
    """Fetch official SSE + SZSE margin balance (cached 6h on success, <=60s on failure; T+1 settlement safe & date-sorted)."""
    global _MARGIN_MEM
    now_m = time.monotonic()
    with _LOCK:
        if _MARGIN_MEM:
            ttl = _MARGIN_TTL_SEC if _MARGIN_MEM[1].get("available") else _NEG_CACHE_TTL_SEC
            if (now_m - _MARGIN_MEM[0]) < ttl:
                return dict(_MARGIN_MEM[1])
    out: dict[str, Any] = {"available": False}
    try:
        import akshare as ak
    except Exception as exc:
        print(f"[cn_market_intel] akshare import failed in margin trend: {exc}", flush=True)
        with _LOCK:
            _MARGIN_MEM = (now_m, dict(out))
        return out

    end_d = datetime.now(TZ_CN).strftime("%Y%m%d")
    start_d = (datetime.now(TZ_CN) - timedelta(days=25)).strftime("%Y%m%d")
    try:
        sse = ak.stock_margin_sse(start_date=start_d, end_date=end_d)
        if sse is not None and not sse.empty and "信用交易日期" in sse.columns and "融资余额" in sse.columns:
            sse_c = sse[["信用交易日期", "融资余额"]].copy()
            sse_c["dt"] = sse_c["信用交易日期"].astype(str).str.replace("-", "", regex=False).str[:8]
            sse_c["val"] = pd.to_numeric(sse_c["融资余额"], errors="coerce")
            sse_c = sse_c.dropna(subset=["val"]).sort_values("dt", ascending=True).reset_index(drop=True)
            if len(sse_c) >= 2:
                latest_sse = float(sse_c["val"].iloc[-1]) / 1e8
                prev5_sse = float(sse_c["val"].iloc[max(0, len(sse_c) - 6)]) / 1e8
                out["available"] = True
                out["as_of_date"] = str(sse_c["dt"].iloc[-1])
                out["sse_margin_yi"] = round(latest_sse, 1)
                out["sse_margin_5d_chg_yi"] = round(latest_sse - prev5_sse, 1)
    except Exception:
        pass

    # Query SZSE separately using SSE's latest settled T-1 date (walk back across CN holidays/weekends up to 14 days)
    from advisor.data_loader import is_cn_trading_day

    szse_dates = [out["as_of_date"]] if out.get("as_of_date") else []
    now_cn_d = datetime.now(TZ_CN).date()
    for d_back in range(1, 15):
        cand_d = now_cn_d - timedelta(days=d_back)
        if not is_cn_trading_day(cand_d):
            continue
        cand = cand_d.strftime("%Y%m%d")
        if cand not in szse_dates:
            szse_dates.append(cand)
        if len(szse_dates) >= 4:
            break
    for sd in szse_dates[:2]:
        try:
            szse = ak.stock_margin_szse(date=sd)
            if szse is not None and not szse.empty and "融资余额" in szse.columns:
                sv = pd.to_numeric(szse["融资余额"], errors="coerce").dropna()
                if len(sv) > 0:
                    raw_sz = float(sv.iloc[-1])
                    if raw_sz > 1e6:
                        raw_sz = raw_sz / 1e8
                    out["available"] = True
                    out.setdefault("as_of_date", sd)
                    out["szse_margin_yi"] = round(raw_sz, 1)
                    if out.get("sse_margin_yi") is not None:
                        out["total_margin_yi"] = round(float(out["sse_margin_yi"]) + float(out["szse_margin_yi"]), 1)
                    break
        except Exception:
            continue
    with _LOCK:
        _MARGIN_MEM = (now_m, dict(out))
    return out


def load_cached_cn_weather(*, max_age_sec: float = 7200.0) -> dict[str, Any]:
    """Load recent CN weather snapshot from memory or disk (used by single-stock diagnosis for parity)."""
    now_m = time.monotonic()
    with _LOCK:
        if _WEATHER_MEM and (now_m - _WEATHER_MEM[0]) < max_age_sec:
            return dict(_WEATHER_MEM[1])
    if WEATHER_CACHE_PATH.is_file():
        try:
            raw = json.loads(WEATHER_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                saved_ep = float(raw.get("_saved_epoch") or 0.0)
                if (time.time() - saved_ep) <= max_age_sec:
                    return raw
        except Exception:
            pass
    return {}


def fetch_cn_market_weather(*, force: bool = False) -> dict[str, Any]:
    """Fetch complete live CN native weather (SH+SZ turnover, 6 styles, sentiment thermometer, margin)."""
    global _WEATHER_MEM
    if os.environ.get("PYTEST_CURRENT_TEST") and not force:
        return {}
    now_m = time.monotonic()
    with _LOCK:
        if not force and _WEATHER_MEM and (now_m - _WEATHER_MEM[0]) < _WEATHER_TTL_SEC:
            return dict(_WEATHER_MEM[1])

    idx_info: dict[str, Any] = {}
    try:
        idx_info = _fetch_tencent_indices_and_turnover()
    except Exception:
        idx_info = {"available": False}

    # Resolve trade date YYYYMMDD for Akshare sentiment query
    td = str(idx_info.get("trade_date") or datetime.now(TZ_CN).strftime("%Y-%m-%d"))
    td_compact = td.replace("-", "")[:8]

    sentiment: dict[str, Any] = {"available": False}
    try:
        sentiment = _fetch_akshare_sentiment(td_compact)
        # If today's pool is empty before open, weekend, or holiday, walk back across CN trading days (handles long breaks)
        if not sentiment.get("available") or (
            (sentiment.get("zt_count") or 0) == 0 and (sentiment.get("dt_count") or 0) == 0
        ):
            from advisor.data_loader import is_cn_trading_day

            base_dt = datetime.strptime(td_compact, "%Y%m%d").date()
            tried = 0
            for d_back in range(1, 16):
                alt_d = base_dt - timedelta(days=d_back)
                if not is_cn_trading_day(alt_d):
                    continue
                tried += 1
                alt_s = _fetch_akshare_sentiment(alt_d.strftime("%Y%m%d"))
                if alt_s.get("available") and ((alt_s.get("zt_count") or 0) > 0 or (alt_s.get("dt_count") or 0) > 0):
                    sentiment = alt_s
                    break
                if tried >= 3:
                    break
    except Exception:
        pass

    # Margin balance is T-1 settled (6h cache): NEVER block live intraday weather/turnover on slow overseas SSE/SZSE queries!
    margin: dict[str, Any] = {"available": False}
    with _LOCK:
        if _MARGIN_MEM and (time.monotonic() - _MARGIN_MEM[0]) < _MARGIN_TTL_SEC:
            margin = dict(_MARGIN_MEM[1])
    if not margin.get("available") and not os.environ.get("PYTEST_CURRENT_TEST"):
        threading.Thread(target=_fetch_official_margin_trend, name="CNMarginBg", daemon=True).start()
    turn_delta = compute_cn_turnover_delta(idx_info.get("total_turnover_yi"), td)

    weather: dict[str, Any] = {
        "available": bool(idx_info.get("available") or sentiment.get("available")),
        "updated_at": datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
        "trade_date": td,
        "cn_total_turnover_yi": idx_info.get("total_turnover_yi"),
        "sh_turnover_yi": idx_info.get("sh_turnover_yi"),
        "sz_turnover_yi": idx_info.get("sz_turnover_yi"),
        "cn_prev_trade_date": turn_delta.get("cn_prev_trade_date"),
        "cn_prev_turnover_yi": turn_delta.get("cn_prev_turnover_yi"),
        "cn_turnover_delta_yi": turn_delta.get("cn_turnover_delta_yi"),
        "cn_turnover_delta_pct": turn_delta.get("cn_turnover_delta_pct"),
        "cn_turnover_is_intraday": turn_delta.get("cn_turnover_is_intraday", False),
        "cn_turnover_elapsed_min": turn_delta.get("cn_turnover_elapsed_min"),
        "cn_projected_turnover_yi": turn_delta.get("cn_projected_turnover_yi"),
        "cn_projected_delta_yi": turn_delta.get("cn_projected_delta_yi"),
        "cn_projected_delta_pct": turn_delta.get("cn_projected_delta_pct"),
        "live_styles": idx_info.get("styles") or {},
        "cn_sentiment": sentiment if sentiment.get("available") else None,
        "cn_margin": margin if margin.get("available") else None,
        "_saved_epoch": round(time.time(), 1),
    }

    with _LOCK:
        _WEATHER_MEM = (now_m, dict(weather))
    if weather["available"] and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            import tempfile

            DATA_DIR.mkdir(parents=True, exist_ok=True)
            content = json.dumps(weather, ensure_ascii=False, indent=2)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{WEATHER_CACHE_PATH.name}.", suffix=".tmp", dir=str(DATA_DIR))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
                    tmpf.write(content)
                    tmpf.flush()
                    os.fsync(tmpf.fileno())
                try:
                    os.chmod(tmp_name, 0o644)
                except OSError:
                    pass
                os.replace(tmp_name, WEATHER_CACHE_PATH)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception as exc:
            print(f"[cn_market_intel] failed to persist weather cache: {exc}", flush=True)
    return weather


def _fetch_cn_unlock_map() -> dict[str, dict[str, Any]]:
    """Fetch upcoming 35-day CN restricted share unlock details keyed by 6-digit code."""
    global _UNLOCK_MEM
    now_m = time.monotonic()
    with _LOCK:
        if _UNLOCK_MEM:
            ttl = _UNLOCK_TTL_SEC if _UNLOCK_MEM[1] else _NEG_CACHE_TTL_SEC
            if (now_m - _UNLOCK_MEM[0]) < ttl:
                return dict(_UNLOCK_MEM[1])
    mp: dict[str, dict[str, Any]] = {}
    try:
        import akshare as ak

        now_cn = datetime.now(TZ_CN)
        s_d = now_cn.strftime("%Y%m%d")
        e_d = (now_cn + timedelta(days=35)).strftime("%Y%m%d")
        df = ak.stock_restricted_release_detail_em(start_date=s_d, end_date=e_d)
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                c6 = _code6(str(row.get("股票代码") or ""))
                if not c6:
                    continue
                ratio_raw = _sf(row.get("占解禁前流通市值比例"))
                # Akshare FREE_RATIO is strictly a decimal fraction (e.g. 0.052 = 5.2%, 2.50 = 250% float unlock)
                ratio_pct = round(max(0.0, ratio_raw * 100.0), 2) if ratio_raw is not None else 0.0
                val_yi = _sf(row.get("实际解禁市值"))
                val_yi_r = round(val_yi / 1e8, 2) if val_yi is not None else None
                u_date = str(row.get("解禁时间") or "")[:10]
                u_type = str(row.get("限售股类型") or "")
                prev = mp.get(c6)
                if prev is None or ratio_pct > float(prev.get("float_ratio_pct") or 0.0):
                    mp[c6] = {
                        "unlock_date": u_date,
                        "unlock_type": u_type,
                        "float_ratio_pct": ratio_pct,
                        "unlock_value_yi": val_yi_r,
                        "severe": bool(ratio_pct >= 8.0),
                        "warn": bool(ratio_pct >= 3.0),
                    }
    except Exception as exc:
        print(f"[cn_market_intel] unlock map fetch failed: {exc}", flush=True)
    with _LOCK:
        _UNLOCK_MEM = (now_m, dict(mp))
    return mp


def _fetch_cn_earnings_forecast_map() -> dict[str, dict[str, Any]]:
    """Fetch latest upcoming/current quarter CN earnings forecasts (业绩预告) keyed by 6-digit code."""
    global _FORECAST_MEM
    now_m = time.monotonic()
    with _LOCK:
        if _FORECAST_MEM:
            ttl = _FORECAST_TTL_SEC if _FORECAST_MEM[1] else _NEG_CACHE_TTL_SEC
            if (now_m - _FORECAST_MEM[0]) < ttl:
                return dict(_FORECAST_MEM[1])
    mp: dict[str, dict[str, Any]] = {}
    try:
        import akshare as ak

        now_cn = datetime.now(TZ_CN)
        y, m = now_cn.year, now_cn.month
        # Candidate reporting period ends in priority order
        if m >= 10:
            periods = [f"{y}1231", f"{y}0930"]
        elif m >= 7:
            periods = [f"{y}0930", f"{y}0630"]
        elif m >= 4:
            periods = [f"{y}0630", f"{y}0331"]
        else:
            periods = [f"{y}0331", f"{y - 1}1231"]

        for pd_str in periods:
            try:
                df = ak.stock_yjyg_em(date=pd_str)
            except Exception:
                continue
            if df is None or df.empty:
                if df is not None:
                    del df
                continue
            seen_newer_periods = set(mp.keys())

            def _metric_priority(metric_name: str) -> int:
                mn = str(metric_name or "")
                if "归属于上市公司股东的净利润" in mn:
                    return 3
                if "扣除非经常性损益" in mn:
                    return 2
                if "净利润" in mn:
                    return 2
                if "营业收入" in mn:
                    return 0
                return 1

            for _, row in df.iterrows():
                c6 = _code6(str(row.get("股票代码") or ""))
                if not c6 or c6 in seen_newer_periods:
                    continue
                ftype = str(row.get("预告类型") or "").strip()
                metric_nm = str(row.get("预测指标") or "").strip()
                prio = _metric_priority(metric_nm)
                chg = _sf(row.get("业绩变动幅度"))
                notice_d = str(row.get("公告日期") or "")[:10]
                is_pos = any(k in ftype for k in ("预增", "略增", "扭亏", "续盈"))
                is_neg = any(k in ftype for k in ("预减", "略减", "首亏", "续亏", "预亏", "不确定"))
                cand = {
                    "period": pd_str,
                    "metric": metric_nm,
                    "forecast_type": ftype,
                    "chg_pct": round(chg, 1) if chg is not None else None,
                    "notice_date": notice_d,
                    "positive": is_pos,
                    "negative": is_neg,
                    "_prio": prio,
                }
                prev = mp.get(c6)
                if prev is None:
                    mp[c6] = cand
                else:
                    # Negative profit warning ALWAYS overrides positive revenue-only row; otherwise prefer higher metric priority
                    if (is_neg and prio >= 2 and not prev.get("negative")) or (
                        not (prev.get("negative") and int(prev.get("_prio", 0)) >= 2)
                        and prio > int(prev.get("_prio", 0))
                    ):
                        mp[c6] = cand
            del df
        for v in mp.values():
            v.pop("_prio", None)
    except Exception as exc:
        print(f"[cn_market_intel] earnings forecast map fetch failed: {exc}", flush=True)
    with _LOCK:
        _FORECAST_MEM = (now_m, dict(mp))
    return mp


def _fetch_em_stock_notices_one(symbol: str) -> dict[str, Any]:
    """Fetch latest 5 official exchange announcements for one CN stock from Eastmoney (~0.12s)."""
    c6 = _code6(symbol)
    if not c6:
        return {}
    now_m = time.monotonic()
    with _LOCK:
        hit = _NOTICE_MEM.get(c6)
        if hit:
            ttl = _NOTICE_TTL_SEC if hit[1].get("fetch_ok") else _NEG_CACHE_TTL_SEC
            if (now_m - hit[0]) < ttl:
                return dict(hit[1])

    now_dt_cn = datetime.now(TZ_CN)
    decision_date = now_dt_cn.strftime("%Y-%m-%d")
    first_seen_iso = now_dt_cn.isoformat(timespec="seconds")
    out: dict[str, Any] = {
        "notices": [],
        "severe_flags": [],
        "warn_flags": [],
        "positive_catalysts": [],
        "decision_date": decision_date,
        "first_seen_at": first_seen_iso,
        "fetch_ok": False,
    }
    try:
        url = (
            "https://np-anotice-stock.eastmoney.com/api/security/ann"
            f"?sr=-1&page_size=6&page_index=1&ann_type=A&client_source=web&stock_list={c6}&f_node=0&s_node=0"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        out["fetch_ok"] = True
        cutoff = (now_dt_cn - timedelta(days=35)).strftime("%Y-%m-%d")
        for item in ((data.get("data") or {}).get("list") or [])[:6]:
            title = str(item.get("title") or "").strip()
            ndate = str(item.get("notice_date") or "")[:10]
            src_pub_at = str(item.get("display_time") or item.get("notice_date") or "").strip()
            art_code = str(item.get("art_code") or "").strip()
            if not title or (ndate and ndate < cutoff):
                continue
            ev_status = "POST_DATED_NOTICE" if (ndate and ndate > decision_date) else "VERIFIED_VISIBLE"
            out["notices"].append(
                {
                    "date": ndate,
                    "title": title,
                    "source_published_at": src_pub_at or None,
                    "first_seen_at": first_seen_iso,
                    "decision_date": decision_date,
                    "art_code": art_code or None,
                    "evidence_status": ev_status,
                }
            )
            for kw, sev in _NEG_NOTICE_KEYWORDS:
                if kw in title:
                    msg = f"{ndate} 公告「{kw}」:{title[:38]}"
                    if sev == "severe" and msg not in out["severe_flags"]:
                        out["severe_flags"].append(msg)
                    elif sev == "warn" and msg not in out["warn_flags"]:
                        out["warn_flags"].append(msg)
                    break
            for pkw in _POS_NOTICE_KEYWORDS:
                if pkw in title:
                    pmsg = f"{ndate} 公告「{pkw}」:{title[:36]}"
                    if pmsg not in out["positive_catalysts"]:
                        out["positive_catalysts"].append(pmsg)
                    break
    except Exception:
        pass
    with _LOCK:
        _NOTICE_MEM[c6] = (now_m, dict(out))
    return out


def fetch_cn_intraday_vwap_one(symbol: str, *, now_cn: datetime | None = None) -> dict[str, Any]:
    """Fetch Tencent 1-min intraday tape to compute VWAP deviation & 14:30-15:00 tail-spike trap.

    Returns explicit three-state `tail_spike_status`:
      - 'TRIGGERED' (tail_spike_trap=True): verified >=14:35 fresh bar jumping >=3% vs 14:30 AND >=3% vs VWAP
      - 'VERIFIED_CLEAR' (tail_spike_trap=False): verified fresh bar in tail window without triggering both conditions
      - 'NOT_IN_TAIL_WINDOW' (tail_spike_trap=False): market closed / pre-open / before 14:35
      - 'UNKNOWN' (tail_spike_trap=None): missing data, missing upstream date, stale minute bars, or fetch failure
    """
    qsym = _tencent_prefix(symbol)
    cur_cn = now_cn or datetime.now(TZ_CN)

    def _unknown(reason: str, *, last_hhmm: str | None = None, staleness_sec: float | None = None) -> dict[str, Any]:
        return {
            "available": False,
            "tail_spike_status": "UNKNOWN",
            "tail_spike_trap": None,
            "coverage_reason": reason,
            "last_hhmm": last_hhmm,
            "staleness_sec": staleness_sec,
        }

    try:
        from advisor.data_loader import is_cn_trading_day

        if not is_cn_trading_day(cur_cn.date()):
            return {
                "available": False,
                "tail_spike_status": "NOT_IN_TAIL_WINDOW",
                "tail_spike_trap": False,
                "coverage_reason": "NON_TRADING_DAY",
                "last_hhmm": None,
                "staleness_sec": None,
            }
        cur_mins = cur_cn.hour * 60 + cur_cn.minute
        if cur_mins < (9 * 60 + 25):
            return {
                "available": False,
                "tail_spike_status": "NOT_IN_TAIL_WINDOW",
                "tail_spike_trap": False,
                "coverage_reason": "PRE_MARKET_OPEN",
                "last_hhmm": None,
                "staleness_sec": None,
            }

        url = f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={qsym}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        q_block = ((data.get("data") or {}).get(qsym) or {}).get("data") or {}
        pts = q_block.get("data") or []
        if len(pts) < 15:
            return _unknown("INSUFFICIENT_MINUTE_BARS")

        raw_min_date = str(q_block.get("date") or "").replace("-", "").strip()[:8]
        today_compact = cur_cn.strftime("%Y%m%d")
        # Require explicit upstream date matching today (never let missing date pass stale tape through!)
        if not raw_min_date:
            return _unknown("MISSING_UPSTREAM_DATE")
        if raw_min_date != today_compact:
            return _unknown(f"STALE_UPSTREAM_DATE:{raw_min_date}")

        # Parse, filter to regular CN continuous/closing session (09:30-11:30, 13:00-15:00), deduplicate & sort
        reg_by_hhmm: dict[str, tuple[float, float, float]] = {}
        post_close_hhmms: list[str] = []
        raw_last_hhmm = ""
        for raw_pt in pts:
            ps = str(raw_pt).split()
            if len(ps) < 4:
                continue
            hhmm = str(ps[0]).strip()
            if len(hhmm) != 4 or not hhmm.isdigit():
                continue
            raw_last_hhmm = hhmm
            px_i = _sf(ps[1])
            vol_i = _sf(ps[2])
            amt_i = _sf(ps[3])
            if not (px_i and px_i > 0 and vol_i and vol_i > 0 and amt_i and amt_i > 0):
                continue
            if hhmm > "1500":
                post_close_hhmms.append(hhmm)
                continue
            if ("0930" <= hhmm <= "1130") or ("1300" <= hhmm <= "1500"):
                reg_by_hhmm[hhmm] = (px_i, vol_i, amt_i)

        if not reg_by_hhmm:
            return _unknown(
                "NO_REGULAR_SESSION_MINUTE_BARS" if not post_close_hhmms else "ONLY_POST_CLOSE_BARS",
                last_hhmm=raw_last_hhmm or None,
            )

        sorted_hhmms = sorted(reg_by_hhmm.keys())
        last_hhmm = sorted_hhmms[-1]
        last_px, cum_vol_lots, cum_amt = reg_by_hhmm[last_hhmm]

        # Compute wall-clock staleness against regular session clock (reject future bars beyond 60s skew)
        bar_h, bar_m = int(last_hhmm[:2]), int(last_hhmm[2:])
        bar_dt = cur_cn.replace(hour=bar_h, minute=bar_m, second=0, microsecond=0)
        close_dt = cur_cn.replace(hour=15, minute=0, second=0, microsecond=0)
        if bar_dt > cur_cn and (bar_dt - cur_cn).total_seconds() > 60.0:
            return _unknown("FUTURE_MINUTE_BAR", last_hhmm=last_hhmm)
        ref_dt = min(cur_cn, close_dt)
        staleness_sec = round(max(0.0, (ref_dt - bar_dt).total_seconds()), 1)
        # In tail session (>=14:35) or after close, require bar >= 14:35 and within 15 min lag
        if cur_mins >= (14 * 60 + 35) and (last_hhmm < "1435" or staleness_sec > 900.0):
            return _unknown("STALE_MINUTE_TAPE_IN_TAIL_WINDOW", last_hhmm=last_hhmm, staleness_sec=staleness_sec)

        vwap = cum_amt / (cum_vol_lots * 100.0)
        if not (0.2 * last_px <= vwap <= 5.0 * last_px):
            vwap = cum_amt / cum_vol_lots
        if not (0.2 * last_px <= vwap <= 5.0 * last_px):
            return _unknown("INVALID_VWAP_BOUNDS", last_hhmm=last_hhmm, staleness_sec=staleness_sec)
        vwap_dev_pct = round((last_px / vwap - 1.0) * 100.0, 2)

        if cur_mins < (14 * 60 + 35):
            return {
                "available": True,
                "last_hhmm": last_hhmm,
                "raw_last_hhmm": raw_last_hhmm,
                "post_close_bars_excluded": len(post_close_hhmms),
                "last_price": round(last_px, 3),
                "vwap": round(vwap, 3),
                "vwap_dev_pct": vwap_dev_pct,
                "tail_30m_pct": None,
                "tail_spike_trap": False,
                "tail_spike_status": "NOT_IN_TAIL_WINDOW",
                "coverage_reason": "BEFORE_1435",
                "staleness_sec": staleness_sec,
            }

        # Require genuine 14:30 anchor (14:30..14:32) AND adequate deduplicated minute coverage in tail window
        anchor_hhmm = next((h for h in sorted_hhmms if "1430" <= h <= "1432"), None)
        if anchor_hhmm is None:
            return _unknown("MISSING_1430_ANCHOR_BAR", last_hhmm=last_hhmm, staleness_sec=staleness_sec)
        ref_1430_px = reg_by_hhmm[anchor_hhmm][0]
        tail_hhmms = [h for h in sorted_hhmms if h >= anchor_hhmm]
        expected_tail_mins = max(1, min(cur_mins, 15 * 60) - (14 * 60 + 30))
        min_required_tail_bars = max(3, int(expected_tail_mins * 0.4))
        if len(tail_hhmms) < min_required_tail_bars:
            return _unknown(
                f"INSUFFICIENT_TAIL_COVERAGE({len(tail_hhmms)}<{min_required_tail_bars})",
                last_hhmm=last_hhmm,
                staleness_sec=staleness_sec,
            )

        tail_30m_pct = round((last_px / ref_1430_px - 1.0) * 100.0, 2)
        triggered = bool(tail_30m_pct >= 3.0 and vwap_dev_pct >= 3.0)
        return {
            "available": True,
            "last_hhmm": last_hhmm,
            "raw_last_hhmm": raw_last_hhmm,
            "anchor_1430_hhmm": anchor_hhmm,
            "tail_unique_bars": len(tail_hhmms),
            "post_close_bars_excluded": len(post_close_hhmms),
            "last_price": round(last_px, 3),
            "vwap": round(vwap, 3),
            "vwap_dev_pct": vwap_dev_pct,
            "tail_30m_pct": tail_30m_pct,
            "tail_spike_trap": triggered,
            "tail_spike_status": "TRIGGERED" if triggered else "VERIFIED_CLEAR",
            "coverage_reason": "VERIFIED",
            "staleness_sec": staleness_sec,
        }
    except Exception as exc:
        return _unknown(f"FETCH_ERROR:{type(exc).__name__}")


def fetch_cn_event_risk_batch(
    symbols: list[str],
    *,
    include_notices_and_vwap: bool = True,
    max_workers: int = 6,
    allow_in_pytest: bool = False,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch CN unlock warnings, earnings forecasts, official notices & intraday VWAP traps."""
    if not symbols or (os.environ.get("PYTEST_CURRENT_TEST") and not allow_in_pytest):
        return {}
    uniq = list(dict.fromkeys(str(s).upper() for s in symbols if s))
    unlock_map = _fetch_cn_unlock_map()
    forecast_map = _fetch_cn_earnings_forecast_map()

    notices_map: dict[str, dict[str, Any]] = {}
    vwap_map: dict[str, dict[str, Any]] = {}
    queried_set: set[str] = set()
    if include_notices_and_vwap:
        # Query all requested finalists (up to 60 safety cap) instead of silently dropping beyond 20
        target_syms = uniq[:60]
        queried_set = set(target_syms)
        with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(target_syms)))) as pool:
            f_not = {pool.submit(_fetch_em_stock_notices_one, s): s for s in target_syms}
            f_vw = {pool.submit(fetch_cn_intraday_vwap_one, s): s for s in target_syms}
            for fut in as_completed(list(f_not.keys()) + list(f_vw.keys())):
                try:
                    if fut in f_not:
                        notices_map[f_not[fut]] = fut.result(timeout=5.0)
                    else:
                        vwap_map[f_vw[fut]] = fut.result(timeout=5.0)
                except Exception:
                    pass

    out: dict[str, dict[str, Any]] = {}
    for sym in uniq:
        c6 = _code6(sym)
        un = unlock_map.get(c6)
        fc = forecast_map.get(c6)
        nt = notices_map.get(sym) or {}
        vw = vwap_map.get(sym) or {}

        severe_reasons: list[str] = []
        warn_reasons: list[str] = []
        positive_notes: list[str] = []

        if un:
            u_dt_s = str(un.get("unlock_date") or "")[:10]
            try:
                u_days = (datetime.strptime(u_dt_s, "%Y-%m-%d").date() - datetime.now(TZ_CN).date()).days
            except Exception:
                u_days = 30
            u_rat = float(un.get("float_ratio_pct") or 0.0)
            u_vyi = _sf(un.get("unlock_value_yi"))
            is_un_sev = bool(
                0 <= u_days <= 35
                and (
                    (u_days <= 15 and (u_rat >= 5.0 or (u_vyi is not None and u_vyi >= 20.0)))
                    or u_rat >= 8.0
                )
            )
            is_un_warn = bool(
                0 <= u_days <= 35
                and not is_un_sev
                and (
                    (u_days <= 15 and (u_rat >= 2.0 or (u_vyi is not None and u_vyi >= 8.0)))
                    or u_rat >= 3.0
                )
            )
            if is_un_sev:
                severe_reasons.append(
                    f"近期大额解禁({un['unlock_date']}，占流通{u_rat:.1f}%)"
                )
            elif is_un_warn:
                warn_reasons.append(
                    f"近期解禁提示({un['unlock_date']}，占流通{u_rat:.1f}%)"
                )
        if fc:
            ftype_b = str(fc.get("forecast_type") or "")
            fc_chg_b = _sf(fc.get("chg_pct"))
            chg_bit = f"({fc_chg_b:+.0f}%)" if fc_chg_b is not None else ""
            if any(k in ftype_b for k in ("首亏", "续亏", "预亏")) or (fc_chg_b is not None and fc_chg_b <= -50.0):
                severe_reasons.append(f"业绩预告暴雷({ftype_b}{chg_bit})")
            elif fc.get("negative"):
                warn_reasons.append(f"业绩预告温和承压({ftype_b}{chg_bit})")
            elif fc.get("positive"):
                positive_notes.append(f"业绩预告催化({ftype_b}{chg_bit})")
        for sf_msg in (nt.get("severe_flags") or [])[:2]:
            severe_reasons.append(sf_msg)
        for wf_msg in (nt.get("warn_flags") or [])[:2]:
            warn_reasons.append(wf_msg)
        for pn_msg in (nt.get("positive_catalysts") or [])[:2]:
            positive_notes.append(pn_msg)

        if sym not in queried_set:
            tail_status = "NOT_QUERIED"
            tail_trap: bool | None = None
            tail_reason = "NOT_QUERIED"
        elif vw:
            tail_status = str(vw.get("tail_spike_status") or ("TRIGGERED" if vw.get("tail_spike_trap") else ("VERIFIED_CLEAR" if vw.get("available") else "UNKNOWN")))
            tail_trap = vw.get("tail_spike_trap")
            tail_reason = str(vw.get("coverage_reason") or ("VERIFIED" if vw.get("available") else "UNKNOWN"))
        else:
            tail_status = "UNKNOWN"
            tail_trap = None
            tail_reason = "NO_RESPONSE"

        if tail_trap is True:
            warn_reasons.append(
                f"尾盘偷袭警惕(14:35后相对14:30急拉{vw['tail_30m_pct']:+.1f}%，且偏离日内均价VWAP {vw['vwap_dev_pct']:+.1f}%)"
            )

        out[sym] = {
            "unlock": un,
            "earnings_forecast": fc,
            "notices": (nt.get("notices") or [])[:4],
            "notices_first_seen_at": nt.get("first_seen_at"),
            "intraday_vwap": vw if vw.get("available") else None,
            "severe_risk": bool(severe_reasons),
            "tail_spike_trap": tail_trap,
            "tail_spike_status": tail_status,
            "tail_spike_coverage_reason": tail_reason,
            "tail_spike_last_hhmm": vw.get("last_hhmm") if vw else None,
            "tail_spike_staleness_sec": vw.get("staleness_sec") if vw else None,
            "severe_reasons": severe_reasons,
            "warn_reasons": warn_reasons,
            "positive_notes": positive_notes,
        }
    return out
