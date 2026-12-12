"""CN L0 Full-Market Lightweight Snapshot (~5,000+ Non-ST A-Shares, <15MB RAM) & Sentiment Thermometer.

Phase 2 Architecture:
- Protects the 780M/950M Silicon Valley VPS systemd RAM cap by NEVER hydrating heavy DataFrame OHLCV
  for the full 5,000+ A-share market. Instead, stores compact `__slots__` records (`CNL0Row`, ~280B/row,
  ~1.5MB total for 5,200 symbols, peak transient buffer <10MB).
- Multi-tier overseas-VPS resilient live acquisition:
    1) Primary: Eastmoney paginated full-market snapshot (`fetch_cn_em_l0_cross_section`, fast when reachable).
    2) Overseas Standby: Cached daily non-ST symbol directory (Sina `hs_a` once/day + local manifests)
       paired with high-speed Tencent `qt.gtimg.cn` batch spot chunks (zero overseas 502/ban, includes
       exact `limit_up_px`, `limit_down_px`, `vol_ratio`, `float_cap_yi`, `week52_high`, `high`, `low`).
    3) Graceful Fallback: Same/recent trading-day disk snapshot (`data/cn_l0_snapshot_cache.json`) or
       in-memory L1 spot map when offline / upstream timed out.
- Computes full-market cross-sectional Sentiment Thermometer:
    * Advance / Decline / Flat counts & `adv_dec_ratio`
    * Limit-up (`zt_count`), Limit-down (`dt_count`), Touched-limit-up & Broken-board rate (`zb_rate_pct`)
    * Rolling sector/cluster turnover-share crowding percentiles (`sector_crowding_map`)
    * `sentiment_crowded` overheat freeze gate & `sentiment_freeze` ice gate for main pipeline + `strategy_pods`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import requests

from backend.eastmoney_cn import (
    fetch_cn_em_l0_cross_section,
    is_st_or_junk_name,
    normalize_em_symbol,
)
from backend.taxonomy import normalize_symbol_cluster

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
L0_SYMBOL_DIR_CACHE_PATH = DATA_DIR / "cn_l0_symbol_dir.json"
L0_SNAPSHOT_CACHE_PATH = DATA_DIR / "cn_l0_snapshot_cache.json"
L0_SECTOR_HISTORY_CACHE_PATH = DATA_DIR / "cn_l0_sector_turnover_hist.json"
TZ_CN = timezone(timedelta(hours=8))

L0_TTL_INTRADAY_SEC = 110.0
L0_TTL_OFFHOURS_SEC = 1800.0
L0_MIN_FULL_MARKET_ROWS = 2800

_L0_HTTP_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://finance.sina.com.cn/",
}

_ST_RE = re.compile(r"(?:\*?ST|退市|退$|PT|S\*?ST)", re.IGNORECASE)


@dataclass(slots=True, frozen=True)
class CNL0Row:
    """Compact `__slots__` record (~240 bytes) keeping 5,200+ stocks well under 5 MB RAM."""

    symbol: str
    name: str
    cluster: str
    price: float
    prev_close: float
    open_px: float
    high_px: float
    low_px: float
    chg_pct: float
    turnover_yi: float
    float_cap_yi: float
    total_cap_yi: float
    turnover_rate_pct: float
    vol_ratio: float
    limit_up_px: float
    limit_down_px: float
    high_20d_ref: float
    pe_dyn: float | None = None
    pb: float | None = None
    industry: str = ""

    def to_dict(self) -> dict[str, Any]:
        eff_sec = self.cluster if (self.cluster and self.cluster != "CN_OTHER") else self.industry
        return {
            "symbol": self.symbol,
            "name": self.name,
            "cluster": self.cluster,
            "sector": eff_sec,
            "industry": self.industry,
            "price": self.price,
            "prev_close": self.prev_close,
            "open": self.open_px,
            "high": self.high_px,
            "low": self.low_px,
            "chg_pct": self.chg_pct,
            "turnover_yi": self.turnover_yi,
            "float_cap_yi": self.float_cap_yi,
            "total_cap_yi": self.total_cap_yi,
            "turnover_rate_pct": self.turnover_rate_pct,
            "vol_ratio": self.vol_ratio,
            "limit_up_px": self.limit_up_px,
            "limit_down_px": self.limit_down_px,
            "high_20d_ref": self.high_20d_ref,
            "pe_dyn": self.pe_dyn,
            "pb": self.pb,
        }


_L0_LOCK = threading.RLock()
_L0_MEM_SNAP: tuple[float, dict[str, Any], list[CNL0Row]] | None = None
_L0_SYM_DIR_MEM: tuple[str, dict[str, str]] | None = None


def _sf(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, str):
        s = val.strip().replace(",", "").replace("%", "")
        if not s or s in {"-", "--", "N/A", "nan", "NaN"}:
            return default
        val = s
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _sf_opt(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip().replace(",", "").replace("%", "")
        if not s or s in {"-", "--", "N/A", "nan", "NaN"}:
            return None
        val = s
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def is_non_st_ashare_equity(symbol: str, name: str) -> bool:
    """True strictly for standard SH/SZ non-ST/non-delisting A-share equities (excludes BSE/B-shares/ETFs)."""
    sym = str(symbol or "").strip().upper()
    nm = str(name or "").strip()
    if not sym or "." not in sym or not nm:
        return False
    if _ST_RE.search(nm) or is_st_or_junk_name(nm):
        return False
    code, suffix = sym.split(".", 1)
    if len(code) != 6 or not code.isdigit():
        return False
    if suffix == "SH" and code.startswith(("600", "601", "603", "605", "688", "689")):
        return True
    if suffix == "SZ" and code.startswith(("000", "001", "002", "003", "004", "300", "301", "302")):
        return True
    return False


def infer_cn_limit_prices(symbol: str, prev_close: float) -> tuple[float, float]:
    """Compute exact A-share rounded limit-up and limit-down prices from previous close."""
    if prev_close <= 0 or not math.isfinite(prev_close):
        return 0.0, 0.0
    mult = 0.20 if str(symbol).startswith(("300", "301", "688", "689")) else 0.10
    # Standard A-share half-up tick rounding to 0.01 RMB
    up_px = math.floor(prev_close * (1.0 + mult) * 100.0 + 0.5000001) / 100.0
    dn_px = math.floor(prev_close * (1.0 - mult) * 100.0 + 0.5000001) / 100.0
    return round(up_px, 2), round(dn_px, 2)


def _atomic_write_json(path: Path, payload: Any) -> None:
    if os.environ.get("SCOUT_NO_CACHE_WRITE") == "1":
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    except Exception:
        pass


def _tx_code(symbol: str) -> str:
    code, suffix = symbol.split(".", 1)
    return f"{'sh' if suffix == 'SH' else 'sz'}{code}"


def _load_or_fetch_cn_symbol_directory(
    *,
    allow_network: bool = True,
    cache_dir: Path | None = None,
    timeout_sec: float = 8.5,
) -> dict[str, str]:
    """Return ~5,000+ non-ST A-share `{symbol: name}` map (once-daily cached on disk + RAM)."""
    global _L0_SYM_DIR_MEM
    today_cn = datetime.now(TZ_CN).strftime("%Y-%m-%d")
    dir_path = (cache_dir / "cn_l0_symbol_dir.json") if cache_dir is not None else L0_SYMBOL_DIR_CACHE_PATH

    with _L0_LOCK:
        if cache_dir is None and _L0_SYM_DIR_MEM and _L0_SYM_DIR_MEM[0] == today_cn and len(_L0_SYM_DIR_MEM[1]) >= L0_MIN_FULL_MARKET_ROWS:
            return dict(_L0_SYM_DIR_MEM[1])

    disk_syms: dict[str, str] = {}
    if dir_path.is_file():
        try:
            obj = json.loads(dir_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and isinstance(obj.get("symbols"), dict):
                disk_syms = {
                    str(k).upper(): str(v)
                    for k, v in obj["symbols"].items()
                    if is_non_st_ashare_equity(str(k).upper(), str(v))
                }
                if obj.get("trade_date") == today_cn and len(disk_syms) >= L0_MIN_FULL_MARKET_ROWS:
                    if cache_dir is None:
                        with _L0_LOCK:
                            _L0_SYM_DIR_MEM = (today_cn, dict(disk_syms))
                    return disk_syms
        except Exception:
            disk_syms = {}

    if not allow_network:
        return disk_syms

    # Fetch full A-share symbol list from Sina Market_Center (`hs_a`, ~56 pages x 100 rows) with bounded deadline
    fetched: dict[str, str] = {}
    t_deadline = time.monotonic() + max(2.5, timeout_sec)
    total_pages = 56
    try:
        r_cnt = requests.get(
            "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeStockCount",
            params={"node": "hs_a"},
            headers=_L0_HTTP_HEADERS,
            timeout=(2.2, 3.0),
        )
        if r_cnt.status_code == 200:
            raw_c = int(str(r_cnt.text or "").strip().strip('"') or "0")
            if 1000 <= raw_c <= 8500:
                total_pages = min(80, (raw_c + 99) // 100)
    except Exception:
        pass

    def _fetch_dir_page(pg: int) -> list[tuple[str, str]]:
        if time.monotonic() > t_deadline:
            return []
        try:
            resp = requests.get(
                "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData",
                params={
                    "page": pg,
                    "num": 100,
                    "sort": "symbol",
                    "asc": 1,
                    "node": "hs_a",
                    "symbol": "",
                    "_s_r_a": "page",
                },
                headers=_L0_HTTP_HEADERS,
                timeout=(2.2, 3.5),
            )
            if resp.status_code != 200:
                return []
            arr = resp.json()
            if not isinstance(arr, list):
                return []
            pairs: list[tuple[str, str]] = []
            for row in arr:
                if not isinstance(row, dict):
                    continue
                raw_s = str(row.get("symbol") or "").strip().lower()
                code = str(row.get("code") or "").strip()
                nm = str(row.get("name") or "").strip()
                if not code or not nm:
                    continue
                sym = f"{code}.SH" if raw_s.startswith("sh") else (f"{code}.SZ" if raw_s.startswith("sz") else "")
                if sym and is_non_st_ashare_equity(sym, nm):
                    pairs.append((sym, nm))
            return pairs
        except Exception:
            return []

    pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="cn_l0_dir")
    try:
        futs = [pool.submit(_fetch_dir_page, pg) for pg in range(1, total_pages + 1)]
        for fut in as_completed(futs):
            rem = t_deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                for sym, nm in fut.result(timeout=max(0.2, rem)):
                    fetched[sym] = nm
            except Exception:
                continue
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # Merge any static manifest equities so known core leaders are never dropped
    try:
        from advisor.data_loader import get_cn_universe_meta

        for m_sym, m_info in get_cn_universe_meta(include_delisted=False, include_watchlist=True, require_csv=False).items():
            if str(m_info.get("asset_class") or "equity") == "equity":
                nm = str(m_info.get("name") or m_sym)
                if is_non_st_ashare_equity(m_sym, nm):
                    fetched.setdefault(m_sym.upper(), nm)
    except Exception:
        pass

    if len(fetched) >= L0_MIN_FULL_MARKET_ROWS:
        if cache_dir is None:
            with _L0_LOCK:
                _L0_SYM_DIR_MEM = (today_cn, dict(fetched))
        _atomic_write_json(dir_path, {"trade_date": today_cn, "count": len(fetched), "symbols": fetched})
        return fetched

    if disk_syms:
        merged_fb = {**disk_syms, **fetched}
        return merged_fb
    return fetched


def _fetch_tencent_l0_rows(
    sym_dir: Mapping[str, str],
    *,
    base_high20_map: Mapping[str, float] | None = None,
    timeout_sec: float = 8.0,
) -> list[CNL0Row]:
    """Fetch live L0 snapshot for ~5,000+ symbols via Tencent `qt.gtimg.cn` batch chunks (~1.5-2.5s overseas)."""
    if not sym_dir:
        return []
    tx_to_sym = {_tx_code(sym): sym for sym in sym_dir.keys() if "." in sym}
    tx_codes = list(tx_to_sym.keys())
    chunk_size = 150
    chunks = [tx_codes[i : i + chunk_size] for i in range(0, len(tx_codes), chunk_size)]
    t_deadline = time.monotonic() + max(2.0, timeout_sec)
    hi20_lookup = base_high20_map or {}

    def _pull_chunk(chk: list[str]) -> list[CNL0Row]:
        if time.monotonic() > t_deadline:
            return []
        url = f"http://qt.gtimg.cn/q={','.join(chk)}"
        try:
            resp = requests.get(url, headers={"User-Agent": _L0_HTTP_HEADERS["User-Agent"]}, timeout=(2.0, 3.8))
            if resp.status_code != 200 or "~" not in resp.text:
                return []
            resp.encoding = "gbk"
        except Exception:
            return []

        rows_out: list[CNL0Row] = []
        for line in resp.text.splitlines():
            if "=" not in line or "~" not in line:
                continue
            lhs, rhs = line.split("=", 1)
            tx_c = lhs.strip().replace("v_", "")
            sym = tx_to_sym.get(tx_c)
            if not sym:
                continue
            parts = rhs.strip().strip('";').split("~")
            if len(parts) < 50:
                continue
            nm = (parts[1].strip() if len(parts) > 1 and parts[1].strip() else sym_dir.get(sym, sym))
            if not is_non_st_ashare_equity(sym, nm):
                continue
            px = _sf(parts[3])
            prev_c = _sf(parts[4])
            open_px = _sf(parts[5])
            if px <= 0 or prev_c <= 0:
                continue
            chg_pct = _sf(parts[32], default=((px / prev_c - 1.0) * 100.0 if prev_c > 0 else 0.0))
            high_px = _sf(parts[33], default=max(px, open_px))
            low_px = _sf(parts[34], default=min(px, open_px if open_px > 0 else px))
            amt_wan = _sf(parts[37])
            turnover_yi = round(amt_wan / 10000.0, 4) if amt_wan > 0 else 0.0
            if turnover_yi <= 0 and open_px <= 0:
                # Suspended / unquoted ticker today
                continue
            tr_pct = _sf(parts[38])
            pe_dyn = _sf_opt(parts[39])
            float_cap_yi = _sf(parts[44])
            total_cap_yi = _sf(parts[45], default=float_cap_yi)
            pb_val = _sf_opt(parts[46])
            lim_up = _sf(parts[47])
            lim_dn = _sf(parts[48])
            if lim_up <= 0 or lim_dn <= 0:
                lim_up, lim_dn = infer_cn_limit_prices(sym, prev_c)
            vol_ratio = _sf(parts[49])
            w52_hi = _sf(parts[67])
            ref_hi20 = float(hi20_lookup.get(sym) or 0.0)
            if ref_hi20 <= 0 and w52_hi > 0:
                ref_hi20 = w52_hi
            cl = normalize_symbol_cluster("CN", sym, "CN_OTHER", name=nm)
            rows_out.append(
                CNL0Row(
                    symbol=sym,
                    name=nm,
                    cluster=cl,
                    price=round(px, 3),
                    prev_close=round(prev_c, 3),
                    open_px=round(open_px if open_px > 0 else px, 3),
                    high_px=round(high_px if high_px > 0 else px, 3),
                    low_px=round(low_px if low_px > 0 else px, 3),
                    chg_pct=round(chg_pct, 2),
                    turnover_yi=turnover_yi,
                    float_cap_yi=round(float_cap_yi, 2),
                    total_cap_yi=round(total_cap_yi, 2),
                    turnover_rate_pct=round(tr_pct, 2),
                    vol_ratio=round(vol_ratio, 2),
                    limit_up_px=lim_up,
                    limit_down_px=lim_dn,
                    high_20d_ref=round(ref_hi20, 3),
                    pe_dyn=round(pe_dyn, 2) if (pe_dyn is not None and pe_dyn > 0) else None,
                    pb=round(pb_val, 2) if (pb_val is not None and pb_val > 0) else None,
                )
            )
        return rows_out

    collected: list[CNL0Row] = []
    seen_s: set[str] = set()
    pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="cn_l0_tx")
    try:
        futs = [pool.submit(_pull_chunk, c) for c in chunks]
        for fut in as_completed(futs):
            rem = t_deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                for item in fut.result(timeout=max(0.2, rem)):
                    if item.symbol not in seen_s:
                        seen_s.add(item.symbol)
                        collected.append(item)
            except Exception:
                continue
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return collected


def coerce_to_l0_rows(
    raw_rows: Iterable[CNL0Row | Mapping[str, Any]],
    *,
    base_high20_map: Mapping[str, float] | None = None,
) -> list[CNL0Row]:
    """Convert raw Eastmoney/Sina/Tencent/fixture dicts into deduplicated compact `CNL0Row` instances."""
    hi20_lookup = base_high20_map or {}
    out: list[CNL0Row] = []
    seen: set[str] = set()
    for r in raw_rows:
        if isinstance(r, CNL0Row):
            if r.symbol not in seen and is_non_st_ashare_equity(r.symbol, r.name):
                seen.add(r.symbol)
                out.append(r)
            continue
        if not isinstance(r, Mapping):
            continue
        raw_sym = str(r.get("symbol") or "").strip().upper()
        if "." not in raw_sym and raw_sym:
            norm_s = normalize_em_symbol(raw_sym, r.get("market_flag"))
            raw_sym = norm_s or ""
        nm = str(r.get("name") or raw_sym).strip()
        if not is_non_st_ashare_equity(raw_sym, nm) or raw_sym in seen:
            continue
        px = _sf(r.get("price") if r.get("price") is not None else r.get("close"))
        prev_c = _sf(r.get("prev_close"))
        chg = _sf_opt(r.get("chg_pct"))
        if prev_c <= 0 and px > 0 and chg is not None and chg > -99.0:
            prev_c = px / max(0.01, 1.0 + chg / 100.0)
        if px <= 0 or prev_c <= 0:
            continue
        if chg is None:
            chg = (px / prev_c - 1.0) * 100.0
        open_px = _sf(r.get("open"), default=px)
        high_px = _sf(r.get("high"), default=max(px, open_px))
        low_px = _sf(r.get("low"), default=min(px, open_px))
        turn_yi = _sf_opt(r.get("turnover_yi"))
        if turn_yi is None:
            amt_raw = _sf(r.get("turnover_cny") if r.get("turnover_cny") is not None else r.get("amount"))
            turn_yi = amt_raw / 1e8 if amt_raw > 0 else 0.0
        fcap_yi = _sf(r.get("float_cap_yi"))
        tcap_yi = _sf(r.get("total_cap_yi"), default=fcap_yi)
        tr_pct = _sf(r.get("turnover_rate_pct") if r.get("turnover_rate_pct") is not None else r.get("turnover_pct"))
        vr = _sf(r.get("vol_ratio"))
        lim_up = _sf(r.get("limit_up_px"))
        lim_dn = _sf(r.get("limit_down_px"))
        if lim_up <= 0 or lim_dn <= 0:
            lim_up, lim_dn = infer_cn_limit_prices(raw_sym, prev_c)
        hi20 = _sf(r.get("high_20d_ref") if r.get("high_20d_ref") is not None else r.get("high20"))
        if hi20 <= 0:
            hi20 = float(hi20_lookup.get(raw_sym) or _sf(r.get("week52_high")) or 0.0)
        raw_ind = str(
            r.get("industry")
            or r.get("board_name")
            or r.get("sw_industry")
            or r.get("theme")
            or ""
        ).strip()
        if raw_ind in {"-", "--"}:
            raw_ind = ""
        raw_sec = str(r.get("sector") or "").strip()
        if raw_sec in {"-", "--"}:
            raw_sec = ""
        raw_cl = str(r.get("cluster") or raw_sec or "CN_OTHER").strip()
        cl = normalize_symbol_cluster(
            "CN",
            raw_sym,
            raw_cl,
            name=nm,
            sector=raw_sec,
            industry=raw_ind,
        )
        pe_d = _sf_opt(r.get("pe_dyn"))
        pb_v = _sf_opt(r.get("pb"))
        seen.add(raw_sym)
        out.append(
            CNL0Row(
                symbol=raw_sym,
                name=nm,
                cluster=cl,
                price=round(px, 3),
                prev_close=round(prev_c, 3),
                open_px=round(open_px, 3),
                high_px=round(high_px, 3),
                low_px=round(low_px, 3),
                chg_pct=round(float(chg), 2),
                turnover_yi=round(float(turn_yi), 4),
                float_cap_yi=round(fcap_yi, 2),
                total_cap_yi=round(tcap_yi, 2),
                turnover_rate_pct=round(tr_pct, 2),
                vol_ratio=round(vr, 2),
                limit_up_px=lim_up,
                limit_down_px=lim_dn,
                high_20d_ref=round(hi20, 3),
                pe_dyn=round(pe_d, 2) if (pe_d is not None and pe_d > 0) else None,
                pb=round(pb_v, 2) if (pb_v is not None and pb_v > 0) else None,
                industry=raw_ind or (raw_sec if not raw_sec.upper().startswith("CN_") else ""),
            )
        )
    return out


def _update_and_score_l0_sector_crowding(
    cluster_turnovers_yi: Mapping[str, float],
    total_turnover_yi: float,
    *,
    trade_date: str,
    prior_crowding_map: Mapping[str, Mapping[str, float]] | None = None,
    hist_path: Path | None = None,
    persist_history: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute causal sector crowding percentile (0..100) from L0 full-market turnover shares + rolling 120d history."""
    if total_turnover_yi <= 0 or not cluster_turnovers_yi:
        return {}
    h_path = hist_path if hist_path is not None else L0_SECTOR_HISTORY_CACHE_PATH
    hist_by_date: dict[str, dict[str, float]] = {}
    if h_path.is_file():
        try:
            loaded = json.loads(h_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("by_date"), dict):
                for dt_k, cmap in loaded["by_date"].items():
                    if isinstance(cmap, dict):
                        hist_by_date[str(dt_k)[:10]] = {str(ck): float(cv) for ck, cv in cmap.items() if _sf_opt(cv) is not None}
        except Exception:
            hist_by_date = {}

    today_shares: dict[str, float] = {
        cl: round((amt / total_turnover_yi) * 100.0, 3)
        for cl, amt in cluster_turnovers_yi.items()
        if cl and cl != "CN_OTHER" and amt > 0
    }
    if not today_shares:
        return {}

    if trade_date:
        hist_by_date[trade_date[:10]] = today_shares
        # Keep strictly trailing 130 trading days on disk (<35 KB)
        if len(hist_by_date) > 130:
            for old_d in sorted(hist_by_date.keys())[:-130]:
                hist_by_date.pop(old_d, None)
        if persist_history:
            _atomic_write_json(h_path, {"updated_date": trade_date[:10], "by_date": hist_by_date})

    ordered_dates = sorted(d for d in hist_by_date.keys() if not trade_date or d <= trade_date[:10])[-120:]
    has_ts_depth = len(ordered_dates) >= 15

    # Cross-sectional fallback rank across today's active clusters when rolling L0 history is still <15 days
    sorted_today = np.array(sorted(today_shares.values()), dtype=float)
    n_cl = len(sorted_today)
    out: dict[str, dict[str, float]] = {}
    for cl, cur_share in today_shares.items():
        prior_c = (prior_crowding_map or {}).get(cl)
        if has_ts_depth:
            series = np.array(
                [hist_by_date[d][cl] for d in ordered_dates if cl in hist_by_date[d]],
                dtype=float,
            )
            if len(series) >= 15:
                pct = float(np.mean(series <= cur_share) * 100.0)
            else:
                pos = int(np.searchsorted(sorted_today, cur_share, side="right"))
                pct = (pos / float(max(1, n_cl))) * 100.0
        elif prior_c and _sf_opt(prior_c.get("crowding_pct")) is not None:
            # Blend L1 120d historical baseline with live L0 full-market turnover share concentration
            base_pct = float(prior_c["crowding_pct"])
            base_sh = float(prior_c.get("turnover_share_pct") or cur_share)
            ratio_boost = np.clip((cur_share - base_sh) * 3.0, -12.0, 18.0)
            pct = float(np.clip(base_pct + ratio_boost, 1.0, 99.5))
        else:
            pos = int(np.searchsorted(sorted_today, cur_share, side="right"))
            xs_pct = (pos / float(max(1, n_cl))) * 100.0
            # Extreme single-sector turnover concentration (>16% of whole A-share market) elevates crowding >= 92%
            conc_pct = min(99.0, 55.0 + max(0.0, cur_share - 8.0) * 4.6)
            pct = max(xs_pct * 0.88, conc_pct) if cur_share >= 12.0 else (xs_pct * 0.90)
        out[cl] = {
            "crowding_pct": round(float(np.clip(pct, 0.0, 100.0)), 1),
            "turnover_share_pct": round(cur_share, 2),
        }
    return out


def compute_cn_l0_thermometer(
    rows: Iterable[CNL0Row | Mapping[str, Any]],
    *,
    trade_date: str = "",
    source: str = "L0_SNAPSHOT",
    prior_sentiment: Mapping[str, Any] | None = None,
    prior_crowding_map: Mapping[str, Mapping[str, float]] | None = None,
    hist_path: Path | None = None,
    persist_history: bool = True,
) -> dict[str, Any]:
    """Compute A-share full-market L0 Sentiment Thermometer, crowding quantiles & `sentiment_crowded` freeze gate."""
    l0_rows = coerce_to_l0_rows(rows)
    if not l0_rows:
        return {
            "available": False,
            "source": source,
            "trade_date": trade_date,
            "sample_count": 0,
            "sentiment_crowded": False,
            "sentiment_freeze": False,
            "sentiment_level": "NEUTRAL",
            "sentiment_label_cn": "正常结构轮动",
            "sector_crowding_map": {},
        }

    adv_cnt = 0
    dec_cnt = 0
    flat_cnt = 0
    zt_cnt = 0
    dt_cnt = 0
    zb_cnt = 0
    total_turn_yi = 0.0
    cluster_turn: dict[str, float] = {}

    for r in l0_rows:
        if r.chg_pct > 0.02:
            adv_cnt += 1
        elif r.chg_pct < -0.02:
            dec_cnt += 1
        else:
            flat_cnt += 1

        # Exact tick-aware limit-up / limit-down / broken-board detection
        lim_up = r.limit_up_px
        lim_dn = r.limit_down_px
        tol = 0.012  # 1 cent rounding tolerance
        is_zt = lim_up > 0 and r.price >= (lim_up - tol) and r.chg_pct >= 4.0
        touched_zt = lim_up > 0 and r.high_px >= (lim_up - tol) and r.prev_close > 0 and (r.high_px / r.prev_close - 1.0) >= 0.04
        is_dt = lim_dn > 0 and r.price <= (lim_dn + tol) and r.chg_pct <= -4.0

        if is_zt:
            zt_cnt += 1
        elif touched_zt:
            zb_cnt += 1
        if is_dt:
            dt_cnt += 1

        if r.turnover_yi > 0:
            total_turn_yi += r.turnover_yi
            cluster_turn[r.cluster] = cluster_turn.get(r.cluster, 0.0) + r.turnover_yi

    total_n = len(l0_rows)
    adv_pct = round(adv_cnt / float(total_n) * 100.0, 1)
    adv_dec_ratio = round(adv_cnt / float(max(1, dec_cnt)), 2)
    touched_total = zt_cnt + zb_cnt
    zb_rate_pct = round(zb_cnt / float(touched_total) * 100.0, 1) if touched_total > 0 else 0.0

    crowding_map = _update_and_score_l0_sector_crowding(
        cluster_turn,
        total_turn_yi,
        trade_date=trade_date,
        prior_crowding_map=prior_crowding_map,
        hist_path=hist_path,
        persist_history=persist_history,
    )
    top_crowded_clusters = sorted(
        crowding_map.items(),
        key=lambda kv: (kv[1]["crowding_pct"], kv[1]["turnover_share_pct"]),
        reverse=True,
    )
    max_crowding_pct = round(top_crowded_clusters[0][1]["crowding_pct"], 1) if top_crowded_clusters else 50.0
    max_crowding_cluster = top_crowded_clusters[0][0] if top_crowded_clusters else ""
    max_turnover_share_pct = round(top_crowded_clusters[0][1]["turnover_share_pct"], 2) if top_crowded_clusters else 0.0
    top3_share_pct = round(sum(kv[1]["turnover_share_pct"] for kv in top_crowded_clusters[:3]), 2)

    prev_s = prior_sentiment if isinstance(prior_sentiment, Mapping) else {}
    prev_zt_avg = _sf_opt(prev_s.get("prev_zt_avg_chg_pct"))
    max_board_h = prev_s.get("max_board_height")

    # 1) Ice Freeze Gate (`sentiment_freeze`: panic / collapsing relay)
    sentiment_freeze = bool(
        (prev_zt_avg is not None and prev_zt_avg <= -1.5)
        or (dt_cnt >= 25 and dt_cnt >= zt_cnt)
        or (total_n >= 500 and adv_pct <= 14.0 and dt_cnt >= 20)
    )

    # 2) Overheat / Climax Crowding Gate (`sentiment_crowded`: freezes chasing above buy-zone, allows pullbacks)
    # Triggered when:
    #   a) Climax exhaustion / trap: high limit-up attempts (>=45) with high broken-board rate (>=38%)
    #   b) Extreme broad euphoria + sector crowding: adv_pct >= 82%, zt_cnt >= 100, and top sector crowding >= 90%
    #   c) Extreme single-theme siphon: top cluster crowding >= 95% AND turnover share >= 16% while market breadth < 38%
    climax_trap = touched_total >= 45 and zb_rate_pct >= 38.0
    broad_euphoria = adv_pct >= 82.0 and zt_cnt >= 100 and max_crowding_pct >= 90.0
    siphon_overheat = max_crowding_pct >= 95.0 and max_turnover_share_pct >= 16.0 and adv_pct < 38.0
    sentiment_crowded = bool(not sentiment_freeze and (climax_trap or broad_euphoria or siphon_overheat))

    # Temperature 0..100 index for compact cockpit UI readout
    temp_raw = (
        0.42 * adv_pct
        + min(28.0, zt_cnt * 0.28)
        - min(28.0, dt_cnt * 0.85)
        - max(0.0, zb_rate_pct - 20.0) * 0.45
        + 18.0
    )
    temperature_score = round(float(np.clip(temp_raw, 0.0, 100.0)), 1)

    if sentiment_freeze:
        sent_level = "FREEZE"
        sent_label = "情绪冰点(冻结追高)"
    elif sentiment_crowded:
        sent_level = "OVERHEAT"
        sent_label = "情绪过热(冻结追涨)"
    elif zb_rate_pct >= 45.0 or (prev_zt_avg is not None and prev_zt_avg <= -0.5) or dt_cnt >= 20 or adv_pct <= 24.0:
        sent_level = "COLD"
        sent_label = "接力分歧偏弱"
    elif (zt_cnt >= 50 and dt_cnt <= 10 and zb_rate_pct < 35.0 and adv_pct >= 52.0) or (
        prev_zt_avg is not None and prev_zt_avg >= 1.5 and zt_cnt >= 50 and dt_cnt <= 8
    ):
        sent_level = "HOT"
        sent_label = "短线赚钱效应活跃"
    else:
        sent_level = "NEUTRAL"
        sent_label = "正常结构轮动"

    crowded_reason = ""
    if climax_trap:
        crowded_reason = f"冲板分歧过热(触板{touched_total}只/炸板率{zb_rate_pct:.0f}%)"
    elif broad_euphoria:
        crowded_reason = f"全市场情绪亢奋(普涨{adv_pct:.0f}%/涨停{zt_cnt}只/主线拥挤{max_crowding_pct:.0f}%分位)"
    elif siphon_overheat:
        crowded_reason = f"单一主线虹吸过热({max_crowding_cluster}拥挤度{max_crowding_pct:.0f}%分位·占成交{max_turnover_share_pct:.1f}%)"

    return {
        "available": True,
        "source": source,
        "trade_date": trade_date,
        "sample_count": total_n,
        "up_count": adv_cnt,
        "down_count": dec_cnt,
        "flat_count": flat_cnt,
        "adv_pct": adv_pct,
        "adv_dec_ratio": adv_dec_ratio,
        "zt_count": zt_cnt,
        "dt_count": dt_cnt,
        "zb_count": zb_cnt,
        "zb_rate_pct": zb_rate_pct,
        "prev_zt_count": prev_s.get("prev_zt_count"),
        "prev_zt_avg_chg_pct": prev_zt_avg,
        "max_board_height": max_board_h,
        "total_turnover_yi": round(total_turn_yi, 1),
        "max_crowding_pct": max_crowding_pct,
        "max_crowding_cluster": max_crowding_cluster,
        "max_turnover_share_pct": max_turnover_share_pct,
        "top3_turnover_share_pct": top3_share_pct,
        "temperature_score": temperature_score,
        "sentiment_crowded": sentiment_crowded,
        "sentiment_crowded_reason": crowded_reason,
        "sentiment_freeze": sentiment_freeze,
        "sentiment_level": sent_level,
        "sentiment_label_cn": sent_label,
        "sector_crowding_map": crowding_map,
    }


def _effective_l0_ttl_sec() -> float:
    now_cn = datetime.now(TZ_CN)
    if now_cn.weekday() >= 5:
        return L0_TTL_OFFHOURS_SEC
    hm = now_cn.hour * 60 + now_cn.minute
    if ((9 * 60 + 25) <= hm <= (11 * 60 + 35)) or ((12 * 60 + 58) <= hm <= (15 * 60 + 10)):
        return L0_TTL_INTRADAY_SEC
    return L0_TTL_OFFHOURS_SEC


def _save_l0_disk_cache(thermometer: dict[str, Any], rows: list[CNL0Row], *, cache_path: Path | None = None) -> None:
    """Persist compact L0 summary + promotion-eligible subset on disk (<250 KB) for instant cold-start fallback."""
    p = cache_path if cache_path is not None else L0_SNAPSHOT_CACHE_PATH
    # Only persist rows with turnover >= 0.8亿 or float_cap >= 30亿 on disk to keep cache file tiny (<220 KB)
    compact_rows = [
        [
            r.symbol,
            r.name,
            r.cluster,
            r.price,
            r.prev_close,
            r.open_px,
            r.high_px,
            r.low_px,
            r.chg_pct,
            r.turnover_yi,
            r.float_cap_yi,
            r.total_cap_yi,
            r.turnover_rate_pct,
            r.vol_ratio,
            r.limit_up_px,
            r.limit_down_px,
            r.high_20d_ref,
            r.pe_dyn,
            r.pb,
            r.industry,
        ]
        for r in rows
        if r.turnover_yi >= 0.8 or r.float_cap_yi >= 30.0
    ]
    payload = {
        "saved_epoch": round(time.time(), 1),
        "trade_date": thermometer.get("trade_date") or datetime.now(TZ_CN).strftime("%Y-%m-%d"),
        "thermometer": thermometer,
        "compact_rows": compact_rows,
    }
    _atomic_write_json(p, payload)


def _load_l0_disk_cache(*, cache_path: Path | None = None, max_age_days: int = 7) -> tuple[dict[str, Any], list[CNL0Row]] | None:
    p = cache_path if cache_path is not None else L0_SNAPSHOT_CACHE_PATH
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or not isinstance(obj.get("thermometer"), dict):
            return None
        td = str(obj.get("trade_date") or "")[:10]
        if td:
            try:
                age_d = (datetime.now(TZ_CN).date() - datetime.strptime(td, "%Y-%m-%d").date()).days
                if age_d > max_age_days:
                    return None
            except ValueError:
                pass
        rows: list[CNL0Row] = []
        for arr in obj.get("compact_rows") or []:
            if isinstance(arr, list) and len(arr) >= 17:
                sym_c = str(arr[0])
                nm_c = str(arr[1])
                ind_c = str(arr[19]) if (len(arr) > 19 and arr[19] is not None) else ""
                cl_c = str(arr[2] or "CN_OTHER")
                if cl_c in {"", "CN_OTHER", "UNKNOWN", "UNCLASSIFIED"}:
                    cl_c = normalize_symbol_cluster("CN", sym_c, "CN_OTHER", name=nm_c, industry=ind_c)
                rows.append(
                    CNL0Row(
                        symbol=sym_c,
                        name=nm_c,
                        cluster=cl_c,
                        price=float(arr[3]),
                        prev_close=float(arr[4]),
                        open_px=float(arr[5]),
                        high_px=float(arr[6]),
                        low_px=float(arr[7]),
                        chg_pct=float(arr[8]),
                        turnover_yi=float(arr[9]),
                        float_cap_yi=float(arr[10]),
                        total_cap_yi=float(arr[11]),
                        turnover_rate_pct=float(arr[12]),
                        vol_ratio=float(arr[13]),
                        limit_up_px=float(arr[14]),
                        limit_down_px=float(arr[15]),
                        high_20d_ref=float(arr[16]),
                        pe_dyn=float(arr[17]) if (len(arr) > 17 and arr[17] is not None) else None,
                        pb=float(arr[18]) if (len(arr) > 18 and arr[18] is not None) else None,
                        industry=ind_c,
                    )
                )
        th = dict(obj["thermometer"])
        th["from_disk_cache"] = True
        return th, rows
    except Exception:
        return None


def get_cached_cn_l0_thermometer(*, max_age_sec: float = 7200.0) -> dict[str, Any] | None:
    """Fast non-blocking L0 thermometer lookup from memory or recent disk cache."""
    now_m = time.monotonic()
    with _L0_LOCK:
        if _L0_MEM_SNAP and (now_m - _L0_MEM_SNAP[0]) <= max_age_sec:
            return dict(_L0_MEM_SNAP[1])
    disk_hit = _load_l0_disk_cache()
    if disk_hit is not None:
        return disk_hit[0]
    return None


def trim_cn_l0_memory_cache() -> None:
    """Drop transient 5,200-row L0 object lists & symbol directory from RAM after rebalance while keeping thermometer."""
    global _L0_MEM_SNAP, _L0_SYM_DIR_MEM
    with _L0_LOCK:
        _L0_SYM_DIR_MEM = None
        if _L0_MEM_SNAP is not None:
            _L0_MEM_SNAP = (_L0_MEM_SNAP[0], dict(_L0_MEM_SNAP[1]), [])


def fetch_cn_l0_snapshot_and_thermometer(
    *,
    force: bool = False,
    allow_network: bool = True,
    fallback_spot_map: Mapping[str, Mapping[str, Any]] | None = None,
    base_high20_map: Mapping[str, float] | None = None,
    prior_sentiment: Mapping[str, Any] | None = None,
    prior_crowding_map: Mapping[str, Mapping[str, float]] | None = None,
    cache_dir: Path | None = None,
    timeout_sec: float = 9.0,
) -> tuple[dict[str, Any], list[CNL0Row]]:
    """Acquire full-market (~5,000+ non-ST A-share) L0 snapshot + Sentiment Thermometer with graceful overseas fallback."""
    global _L0_MEM_SNAP
    now_m = time.monotonic()
    ttl = _effective_l0_ttl_sec()
    snap_cache_p = (cache_dir / "cn_l0_snapshot_cache.json") if cache_dir is not None else L0_SNAPSHOT_CACHE_PATH
    hist_cache_p = (cache_dir / "cn_l0_sector_turnover_hist.json") if cache_dir is not None else L0_SECTOR_HISTORY_CACHE_PATH

    if not force and cache_dir is None:
        with _L0_LOCK:
            if _L0_MEM_SNAP and _L0_MEM_SNAP[2] and (now_m - _L0_MEM_SNAP[0]) < ttl:
                return dict(_L0_MEM_SNAP[1]), list(_L0_MEM_SNAP[2])

    from advisor.data_loader import get_last_cn_trading_day

    trade_date = get_last_cn_trading_day(datetime.now(TZ_CN).date()).isoformat()
    rows: list[CNL0Row] = []
    source_tag = "NONE"

    if allow_network:
        # Leg 1: Eastmoney compact paginated cross-section (fast single-endpoint when reachable, instant skip if circuit open)
        try:
            em_raw = fetch_cn_em_l0_cross_section(force=force, allow_network=True, timeout_sec=min(4.5, timeout_sec * 0.5))
            if em_raw and len(em_raw) >= L0_MIN_FULL_MARKET_ROWS:
                rows = coerce_to_l0_rows(em_raw, base_high20_map=base_high20_map)
                source_tag = "EASTMONEY_L0_FULL"
        except Exception:
            rows = []

        # Leg 2: Overseas-resilient Sina daily directory + Tencent batch spot quotes (~5,100 non-ST stocks, zero 502)
        if len(rows) < L0_MIN_FULL_MARKET_ROWS:
            sym_dir = _load_or_fetch_cn_symbol_directory(
                allow_network=True,
                cache_dir=cache_dir,
                timeout_sec=min(6.5, timeout_sec * 0.7),
            )
            if sym_dir:
                tx_rows = _fetch_tencent_l0_rows(
                    sym_dir,
                    base_high20_map=base_high20_map,
                    timeout_sec=max(3.0, timeout_sec * 0.75),
                )
                if len(tx_rows) > len(rows):
                    rows = tx_rows
                    source_tag = "TENCENT_L0_FULL" if len(rows) >= L0_MIN_FULL_MARKET_ROWS else "TENCENT_L0_PARTIAL"

    # Leg 3: Graceful fallback to disk cache or warm L1 spot_map when network is disabled / blocked / timed out
    if not rows:
        disk_hit = _load_l0_disk_cache(cache_path=snap_cache_p)
        if disk_hit is not None:
            th_disk, rows_disk = disk_hit
            th_disk = {**th_disk, "degraded_fallback": True, "source": f"{th_disk.get('source', 'L0_DISK')}_CACHED"}
            return th_disk, rows_disk

        if fallback_spot_map:
            spot_dicts = [
                {**dict(sp), "symbol": sym}
                for sym, sp in fallback_spot_map.items()
                if isinstance(sp, Mapping)
            ]
            rows = coerce_to_l0_rows(spot_dicts, base_high20_map=base_high20_map)
            source_tag = "L1_SPOT_DEGRADED_FALLBACK"

    if not rows:
        empty_th = compute_cn_l0_thermometer([], trade_date=trade_date, source="UNAVAILABLE", persist_history=False)
        empty_th["degraded_fallback"] = True
        return empty_th, []

    thermometer = compute_cn_l0_thermometer(
        rows,
        trade_date=trade_date,
        source=source_tag,
        prior_sentiment=prior_sentiment,
        prior_crowding_map=prior_crowding_map,
        hist_path=hist_cache_p,
        persist_history=allow_network and len(rows) >= 500,
    )
    if source_tag in {"L1_SPOT_DEGRADED_FALLBACK", "TENCENT_L0_PARTIAL"}:
        thermometer["degraded_fallback"] = True

    if cache_dir is None:
        with _L0_LOCK:
            _L0_MEM_SNAP = (time.monotonic(), dict(thermometer), list(rows))
    if allow_network and len(rows) >= 500:
        _save_l0_disk_cache(thermometer, rows, cache_path=snap_cache_p)
    return thermometer, rows
