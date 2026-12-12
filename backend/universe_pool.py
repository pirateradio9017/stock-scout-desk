"""Two-Tier High-Visibility Live Universe Pool (`Core + Dynamic`) for CN & US Markets.

Eliminates obscure, illiquid small-cap stocks from ever dominating top recommendations while
respecting the 1.6 GiB VPS RAM constraint via lightweight batch snapshots + once-daily disk/RAM
caching (no per-stock full-market concurrent polling).

Pool Tiers:
  - CN (target 300~400 active symbols):
      * Core: CSI300 / STAR50 / ChiNext50 flagship leaders & core mainline / defensive ETFs.
      * Dynamic: Non-ST/non-delisting, Market Cap >= 150B/10 = 150亿 RMB, 20D Avg Turnover >= 6亿 RMB;
        Track A (主线进攻突破轨) candidates require 20D Avg Turnover >= 10亿 RMB OR Top 15% turnover rank.
  - US (target 200~300 active symbols):
      * Core: Nasdaq-100 + S&P 100 + core industry leaders & macro/sector ETFs.
      * Dynamic: Price >= $15, Market Cap >= $5B, 20D Avg Dollar Volume >= $150M, prioritized by
        20D/60D RS relative strength + dollar volume.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from backend.decision_plan import (
    CN_MAIN_GEM_MIN_AMT_20D_YI,
    CN_MAIN_GEM_MIN_CAP_YI,
    CN_STAR_MIN_AMT_20D_YI,
    CN_STAR_MIN_CAP_YI,
    TZ_ET,
    classify_cn_board_regime,
)
from backend.holding_lifecycle import classify_asset_track
from backend.taxonomy import normalize_symbol_cluster

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "data"
TZ_CN = timezone(timedelta(hours=8))

# ---------------------------------------------------------------------------
# Hard Eligibility Constants (Board-Tiered Fair Competition — Zero Board Quotas)
# ---------------------------------------------------------------------------

CN_MIN_MARKET_CAP_YI = CN_MAIN_GEM_MIN_CAP_YI         # 主板/创业板 总市值 >= 150亿 RMB
CN_MIN_AVG_AMOUNT_20D_YI = CN_MAIN_GEM_MIN_AMT_20D_YI # 主板/创业板 近20日日均成交额 >= 8亿 RMB
CN_STAR_MIN_MARKET_CAP_YI = CN_STAR_MIN_CAP_YI        # 科创板(688*) 总市值 >= 200亿 RMB
CN_STAR_MIN_AVG_AMOUNT_20D_YI = CN_STAR_MIN_AMT_20D_YI  # 科创板(688*) 近20日日均成交额 >= 10亿 RMB
CN_TRACK_A_MIN_AMOUNT_20D_YI = 10.0                   # 主线进攻轨要求日均成交额 >= 10亿 RMB (或主板/创业板排名前15%)
CN_TRACK_A_TOP_LIQ_RANK = 0.85                        # 成交额排名前 15%
CN_ACTIVE_POOL_MIN = 300
CN_ACTIVE_POOL_MAX = 400
CN_ACTIVE_POOL_TARGET = 360

US_MIN_PRICE = 15.0                    # Price >= $15
US_MIN_MARKET_CAP_B = 5.0              # Market Cap >= $5B
US_MIN_AVG_DOLLAR_VOL_20D_M = 150.0    # 20D Avg Dollar Volume >= $150M
US_TRACK_A_MIN_DOLLAR_VOL_20D_M = 250.0
US_TRACK_A_TOP_LIQ_RANK = 0.85
US_ACTIVE_POOL_MIN = 200
US_ACTIVE_POOL_MAX = 300
US_ACTIVE_POOL_TARGET = 260

_ST_JUNK_RE = re.compile(r"(?:\*?ST|退市|退$|PT|S\*?ST)", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Curated Core High-Visibility Anchors (CSI300 / STAR50 / ChiNext50 & NDX100 / S&P100)
# ---------------------------------------------------------------------------

CN_CORE_ETFS: set[str] = {
    # Broad style indices
    "510300.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH", "510050.SH",
    # Core mainline thematic ETFs (Semi / AI / New Energy / Defense / Pharma / Broker / Comm)
    "512480.SH", "588200.SH", "159995.SZ", "515880.SH", "515070.SH", "159819.SZ",
    "515030.SH", "516160.SH", "512660.SH", "512010.SH", "512170.SH", "512880.SH",
    "512760.SH", "515790.SH", "512690.SH", "512400.SH", "515220.SH", "562500.SH",
    # Defensive / Dividend / Gold / Bond anchors
    "510880.SH", "512890.SH", "515080.SH", "515180.SH", "518880.SH", "517520.SH",
    "511010.SH", "511260.SH", "511090.SH", "511360.SH", "512800.SH",
}

CN_CORE_LEADERS: set[str] = {
    # AI Compute / Optical / Servers / Semi Core (高辨识度主线中军)
    "300308.SZ", "300502.SZ", "300394.SZ", "601138.SH", "688256.SH", "688041.SH",
    "688981.SH", "002371.SZ", "688012.SH", "688008.SH", "603501.SH", "603986.SH",
    "002463.SZ", "300476.SZ", "603019.SH", "000977.SZ", "002230.SZ", "688111.SH",
    "688072.SH", "688120.SH", "688521.SH", "688036.SH", "688188.SH", "688271.SH",
    "688047.SH", "688396.SH", "688126.SH", "688099.SH", "002475.SZ", "002384.SZ",
    "002241.SZ", "300433.SZ", "000725.SZ", "000100.SZ", "600584.SH", "002156.SZ",
    "601869.SH", "000063.SZ", "600050.SH", "600941.SH", "601728.SH",
    # New Energy / EV / Auto / Robotics (新能源与智能车中军)
    "300750.SZ", "002594.SZ", "300274.SZ", "300124.SZ", "601127.SH", "601689.SH",
    "002050.SZ", "600104.SH", "601633.SH", "000625.SZ", "601012.SH", "688223.SH",
    "300014.SZ", "002460.SZ", "002466.SZ", "603799.SH", "600438.SH", "600089.SH",
    "600406.SH", "002028.SZ",
    # Financials / Brokers / Insurance (金融中军)
    "300059.SZ", "600030.SH", "601318.SH", "600036.SH", "601398.SH", "601288.SH",
    "601988.SH", "601939.SH", "601166.SH", "000001.SZ", "601601.SH", "601628.SH",
    "601688.SH", "601211.SH", "300033.SZ", "600570.SH",
    # Consumer / Pharma / Healthcare (消费医药核心)
    "600519.SH", "000858.SZ", "000568.SZ", "600809.SH", "000333.SZ", "000651.SZ",
    "600690.SH", "600887.SH", "601888.SH", "300760.SZ", "600276.SH", "603259.SH",
    "300015.SZ", "000661.SZ", "600436.SH", "002352.SZ",
    # Resources / Energy / Power / Defense / Industrials (资源红利军工中军)
    "601899.SH", "600900.SH", "601088.SH", "600938.SH", "601857.SH", "600028.SH",
    "603993.SH", "601600.SH", "600547.SH", "600489.SH", "601985.SH", "600031.SH",
    "600760.SH", "600893.SH", "000768.SZ", "601766.SH", "601919.SH", "601668.SH",
}

US_CORE_ETFS: set[str] = {
    "SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV",
    "XLI", "XLY", "XLP", "XLU", "XLB", "XLC", "XLRE", "ARKK", "IBIT",
    "GLD", "SLV", "GDX", "TLT", "IEF", "SHY", "SGOV", "BIL", "HYG", "LQD",
}

US_CORE_LEADERS: set[str] = {
    # Mega-Cap Tech / AI / Semi (NDX100 & S&P100 leaders)
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "TSLA", "AVGO", "AMD",
    "TSM", "MU", "ARM", "ASML", "KLAC", "LRCX", "AMAT", "MRVL", "ANET", "QCOM",
    "TXN", "ADI", "SNPS", "CDNS", "INTC", "SMCI", "DELL", "HPE", "ORCL", "CRM",
    "NOW", "ADBE", "INTU", "PLTR", "APP", "CRWD", "PANW", "FTNT", "ZS", "NET",
    "DDOG", "SNOW", "MDB", "SHOP", "NFLX", "SPOT", "UBER", "ABNB", "BKNG", "DASH",
    # AI Power / Nuclear / Industrials / Defense
    "GEV", "VST", "CEG", "VRT", "ETN", "PWR", "CAT", "DE", "HON", "GE",
    "RTX", "LMT", "NOC", "GD", "BA", "UNP", "URI", "PH", "TT", "EME", "BE",
    # Financials / Payments / Crypto-Beta
    "BRK-B", "JPM", "GS", "MS", "BAC", "WFC", "C", "BLK", "SCHW", "IBKR",
    "V", "MA", "AXP", "PYPL", "COIN", "HOOD", "SOFI", "SPGI", "ICE", "CME",
    # Healthcare / Biotech / Consumer / Energy
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ISRG", "AMGN", "GILD", "VRTX",
    "REGN", "BSX", "SYK", "DHR", "COST", "WMT", "HD", "LOW", "MCD", "SBUX",
    "CMG", "NKE", "PG", "KO", "PEP", "PM", "CL", "XOM", "CVX", "COP", "SLB", "EOG",
}

_POOL_LOCK = threading.RLock()
_POOL_MEM_CACHE: dict[str, tuple[str, float, dict[str, Any]]] = {}


def _sf(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def is_st_or_delisting_name(name: str) -> bool:
    s = str(name or "").strip()
    if not s:
        return False
    return bool(_ST_JUNK_RE.search(s))


def _estimate_avg_amount_20d(df: pd.DataFrame | None, market: str) -> float | None:
    """Estimate 20-day average daily turnover (CNY for CN, USD for US) from OHLCV frame."""
    if df is None or df.empty:
        return None
    tail = df.tail(20)
    if "amount" in tail.columns:
        amt = pd.to_numeric(tail["amount"], errors="coerce").dropna()
        pos = amt[amt > 0]
        if len(pos) >= 3:
            return float(pos.mean())
    if "close" in tail.columns and "volume" in tail.columns:
        c = pd.to_numeric(tail["close"], errors="coerce")
        v = pd.to_numeric(tail["volume"], errors="coerce")
        dv = (c * v).dropna()
        pos = dv[dv > 0]
        if len(pos) >= 3:
            return float(pos.mean())
    return None


def _estimate_ret(df: pd.DataFrame | None, lookback: int) -> float | None:
    if df is None or len(df) <= lookback or "close" not in df.columns:
        return None
    c = pd.to_numeric(df["close"], errors="coerce").dropna()
    if len(c) <= lookback:
        return None
    c0 = float(c.iloc[-1 - lookback])
    c1 = float(c.iloc[-1])
    if c0 <= 0 or not (math.isfinite(c0) and math.isfinite(c1)):
        return None
    return round((c1 / c0 - 1.0) * 100.0, 2)


def _active_cache_path(market: str, cache_dir: Path | None = None) -> Path:
    base = cache_dir if cache_dir is not None else DATA_DIR
    return base / f"active_universe_cache_{market.upper()}.json"


def _trade_day_stamp(market: str, now_dt: datetime | None = None) -> str:
    cur = now_dt or datetime.now(TZ_CN)
    return cur.astimezone(TZ_CN).strftime("%Y-%m-%d")


def compute_liquidity_visibility_metrics(
    market: str,
    records: list[dict[str, Any]],
    *,
    frames: dict[str, pd.DataFrame] | None = None,
    spot_map: dict[str, dict[str, Any]] | None = None,
    em_snapshot_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute cross-sectional 20D turnover percentile, visibility tier & boost for every symbol.

    Pure, deterministic, works offline on frames/items or live with Eastmoney/Tencent snapshots.
    """
    mkt = market.upper()
    core_set = (CN_CORE_LEADERS | CN_CORE_ETFS) if mkt == "CN" else (US_CORE_LEADERS | US_CORE_ETFS)
    raw_metrics: dict[str, dict[str, Any]] = {}
    eq_turnovers: list[tuple[str, float]] = []

    for rec in records:
        sym = str(rec.get("symbol") or "").strip().upper()
        if not sym:
            continue
        name = str(rec.get("name") or sym)
        track_info = classify_asset_track(sym, mkt, rec)
        is_etf = bool(track_info["is_etf"])
        df = (frames or {}).get(sym)
        sp = (spot_map or {}).get(sym) or {}
        em = (em_snapshot_map or {}).get(sym) or {}
        cn_sv = rec.get("cn_spot_valuation") if isinstance(rec.get("cn_spot_valuation"), dict) else {}

        # Price
        price = _sf(rec.get("price")) or _sf((rec.get("trade_plan") or {}).get("price")) or _sf(sp.get("close") or sp.get("price")) or _sf(em.get("price"))
        if price is None and df is not None and not df.empty and "close" in df.columns:
            price = _sf(df["close"].iloc[-1])

        # 20D average turnover (CN: 亿 RMB; US: $M)
        avg_amt_raw = _sf(rec.get("avg_amount_20d")) or _estimate_avg_amount_20d(df, mkt)
        if mkt == "CN":
            avg_amt_yi = _sf(rec.get("avg_amount_20d_yi"))
            if avg_amt_yi is None and avg_amt_raw is not None and avg_amt_raw > 0:
                avg_amt_yi = avg_amt_raw / 1e8
            if avg_amt_yi is None:
                avg_amt_yi = _sf(em.get("turnover_yi"))
            if avg_amt_yi is None:
                sp_amt = _sf(sp.get("amount"))
                if sp_amt is not None and sp_amt > 0:
                    avg_amt_yi = sp_amt / 1e8
            market_cap_yi = (
                _sf(rec.get("market_cap_yi"))
                or _sf(cn_sv.get("total_cap_yi"))
                or _sf(em.get("total_cap_yi"))
                or _sf(sp.get("total_cap_yi"))
            )
            liq_val = avg_amt_yi
            avg_dv_m = None
            market_cap_b = None
        else:
            avg_dv_m = _sf(rec.get("avg_dollar_vol_20d_m"))
            if avg_dv_m is None and avg_amt_raw is not None and avg_amt_raw > 0:
                avg_dv_m = avg_amt_raw / 1e6
            if avg_dv_m is None:
                sp_amt = _sf(sp.get("amount"))
                if sp_amt is not None and sp_amt > 0:
                    avg_dv_m = sp_amt / 1e6
            market_cap_b = _sf(rec.get("market_cap_b"))
            if market_cap_b is None:
                mc_raw = _sf(rec.get("market_cap")) or _sf(sp.get("market_cap"))
                if mc_raw is not None and mc_raw > 0:
                    market_cap_b = mc_raw / 1e9 if mc_raw > 1e6 else mc_raw
            liq_val = avg_dv_m
            avg_amt_yi = None
            market_cap_yi = None

        is_st = (mkt == "CN") and (is_st_or_delisting_name(name) or bool(rec.get("is_delisted")))
        is_core = sym in core_set
        is_watchlist = bool(rec.get("is_watchlist", False))

        if not is_etf and liq_val is not None and liq_val > 0:
            eq_turnovers.append((sym, float(liq_val)))

        raw_metrics[sym] = {
            "symbol": sym,
            "name": name,
            "market": mkt,
            "asset_class": "etf" if is_etf else "equity",
            "is_etf": is_etf,
            "is_intraday_t0": bool(track_info["is_intraday_t0"]),
            "etf_settlement_label": str(track_info["etf_settlement_label"]),
            "is_core": is_core,
            "is_watchlist": is_watchlist,
            "is_st_or_delisted": is_st,
            "price": round(price, 3) if price is not None else None,
            "avg_amount_20d_yi": round(avg_amt_yi, 2) if avg_amt_yi is not None else None,
            "market_cap_yi": round(market_cap_yi, 1) if market_cap_yi is not None else None,
            "avg_dollar_vol_20d_m": round(avg_dv_m, 2) if avg_dv_m is not None else None,
            "market_cap_b": round(market_cap_b, 2) if market_cap_b is not None else None,
            "_liq_val": liq_val,
        }

    # Compute exact cross-sectional percentile rank of 20D turnover among equities
    sorted_vals = np.array(sorted(v for _, v in eq_turnovers), dtype=float) if eq_turnovers else np.array([], dtype=float)
    n_eq = len(sorted_vals)

    out: dict[str, dict[str, Any]] = {}
    for sym, info in raw_metrics.items():
        liq_val = info.pop("_liq_val")
        is_etf = info["is_etf"]
        is_core = info["is_core"]
        is_st = info["is_st_or_delisted"]

        if is_etf:
            liq_rank = 0.85 if is_core else 0.65
        elif liq_val is not None and n_eq >= 2:
            # Fraction of equities with turnover <= this symbol
            pos = int(np.searchsorted(sorted_vals, float(liq_val), side="right"))
            liq_rank = round(max(0.0, min(1.0, pos / float(n_eq))), 4)
        elif liq_val is not None and n_eq == 1:
            # Single-stock evaluation fallback based on absolute liquidity threshold
            if mkt == "CN":
                liq_rank = 0.90 if liq_val >= 20.0 else (0.80 if liq_val >= 10.0 else (0.60 if liq_val >= 6.0 else 0.25))
            else:
                liq_rank = 0.90 if liq_val >= 400.0 else (0.80 if liq_val >= 200.0 else (0.60 if liq_val >= 150.0 else 0.25))
        else:
            liq_rank = 0.75 if is_core else 0.35

        # Eligibility checks for Dynamic Pool & Track A (Board-Tiered, Zero Artificial Board Quota)
        board_info = classify_cn_board_regime(sym, mkt, "etf" if is_etf else "equity")
        if mkt == "CN":
            amt_yi = info["avg_amount_20d_yi"]
            cap_yi = info["market_cap_yi"]
            is_bse = bool(board_info["is_bse"])
            is_star = bool(board_info["is_star"])
            min_cap_gate = float(board_info["dyn_min_cap_yi"] or CN_MIN_MARKET_CAP_YI)
            min_amt_gate = float(board_info["dyn_min_amt_yi"] or CN_MIN_AVG_AMOUNT_20D_YI)
            if is_bse:
                # Exclude illiquid BSE micro-caps strictly (never pass on missing cap/turnover)
                cap_ok = (cap_yi is not None) and (cap_yi >= min_cap_gate)
                amt_ok = (amt_yi is not None) and (amt_yi >= min_amt_gate)
            else:
                cap_ok = True if (is_etf or cap_yi is None) else (cap_yi >= min_cap_gate)
                amt_ok = True if is_etf else (amt_yi is not None and amt_yi >= min_amt_gate)
            dynamic_eligible = (not is_st) and cap_ok and amt_ok
            track_a_liq_ok = (not is_st) and cap_ok and (
                is_etf
                or (amt_yi is not None and amt_yi >= max(CN_TRACK_A_MIN_AMOUNT_20D_YI, min_amt_gate))
                or (
                    not is_star
                    and not is_bse
                    and amt_yi is not None
                    and amt_yi >= min_amt_gate
                    and liq_rank >= CN_TRACK_A_TOP_LIQ_RANK
                )
                or (amt_yi is None and is_core and not is_bse)
            )
            is_cold = (not is_etf) and (
                is_st
                or (is_bse and not dynamic_eligible)
                or (cap_yi is not None and cap_yi < min_cap_gate)
                or (amt_yi is not None and amt_yi < min_amt_gate)
            )
        else:
            dv_m = info["avg_dollar_vol_20d_m"]
            cap_b = info["market_cap_b"]
            px = info["price"]
            min_cap_gate = None
            min_amt_gate = None
            px_ok = True if (is_etf or px is None) else (px >= US_MIN_PRICE)
            cap_ok = True if (is_etf or cap_b is None) else (cap_b >= US_MIN_MARKET_CAP_B)
            dv_ok = True if is_etf else (dv_m is not None and dv_m >= US_MIN_AVG_DOLLAR_VOL_20D_M)
            dynamic_eligible = px_ok and cap_ok and dv_ok
            track_a_liq_ok = px_ok and cap_ok and (
                is_etf
                or (dv_m is not None and dv_m >= US_TRACK_A_MIN_DOLLAR_VOL_20D_M)
                or (dv_m is not None and dv_m >= US_MIN_AVG_DOLLAR_VOL_20D_M and liq_rank >= US_TRACK_A_TOP_LIQ_RANK)
                or (dv_m is None and is_core)
            )
            is_cold = (not is_etf) and (
                (px is not None and px < US_MIN_PRICE)
                or (cap_b is not None and cap_b < US_MIN_MARKET_CAP_B)
                or (dv_m is not None and dv_m < US_MIN_AVG_DOLLAR_VOL_20D_M)
            )

        # Visibility Tier & Ranking Boost (pushes obscure cold stocks out of Top ranks)
        if is_st:
            vis_tier = "ST_EXCLUDED"
            vis_boost = -25.0
        elif is_cold:
            vis_tier = "COLD_ILLIQUID"
            vis_boost = -10.0 if liq_rank < 0.25 else -6.0
        elif is_core and liq_rank >= 0.70:
            vis_tier = "CORE_LEADER"
            vis_boost = round(4.0 + 2.5 * max(0.0, liq_rank - 0.70) / 0.30, 2)
        elif track_a_liq_ok:
            vis_tier = "HIGH_LIQ"
            vis_boost = round(2.0 + 3.0 * max(0.0, liq_rank - 0.50) / 0.50, 2)
        else:
            vis_tier = "MID_LIQ"
            vis_boost = round(-1.0 + 2.0 * liq_rank, 2)

        pool_tier = (
            "CORE"
            if is_core and not is_st
            else ("DYNAMIC" if dynamic_eligible else ("WATCHLIST" if info["is_watchlist"] and not is_st else "FILTERED_OUT"))
        )

        out[sym] = {
            **info,
            "board_regime": board_info["board_regime"],
            "sub_board": board_info["sub_board"],
            "limit_pct": board_info["limit_pct"],
            "min_cap_yi_gate": min_cap_gate,
            "min_amt_yi_gate": min_amt_gate,
            "liquidity_pct_rank": liq_rank,
            "dynamic_eligible": bool(dynamic_eligible),
            "track_a_liquidity_ok": bool(track_a_liq_ok),
            "visibility_tier": vis_tier,
            "visibility_boost": vis_boost,
            "pool_tier": pool_tier,
        }
    return out


def build_active_universe(
    market: str,
    meta_map: dict[str, dict[str, Any]],
    frames: dict[str, pd.DataFrame] | None = None,
    *,
    spot_map: dict[str, dict[str, Any]] | None = None,
    em_snapshot_rows: list[dict[str, Any]] | None = None,
    target_size: int | None = None,
    now_dt: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build Two-Tier Active Universe (`Core + Dynamic`) within VPS-safe symbol budget.

    CN target: 300~400 active symbols (default 360).
    US target: 200~300 active symbols (default 260).
    """
    mkt = market.upper()
    if mkt == "CN":
        lo_cap, hi_cap, def_target = CN_ACTIVE_POOL_MIN, CN_ACTIVE_POOL_MAX, CN_ACTIVE_POOL_TARGET
        core_etfs = CN_CORE_ETFS
        core_leaders = CN_CORE_LEADERS
    else:
        lo_cap, hi_cap, def_target = US_ACTIVE_POOL_MIN, US_ACTIVE_POOL_MAX, US_ACTIVE_POOL_TARGET
        core_etfs = US_CORE_ETFS
        core_leaders = US_CORE_LEADERS

    preserve_static_base = target_size is None
    eff_target = max(1, min(hi_cap, int(target_size))) if target_size is not None else max(1, len(meta_map) + len(em_snapshot_rows or []))
    em_map = {str(r.get("symbol") or "").upper(): r for r in (em_snapshot_rows or []) if r.get("symbol")}
    static_base_keys = {str(k).upper() for k in meta_map.keys()}

    # Merge any newly discovered high-liquidity Eastmoney dynamic candidates (metadata shell; no eager per-stock fetch)
    combined_meta: dict[str, dict[str, Any]] = {str(k).upper(): dict(v) for k, v in meta_map.items()}
    for sym, row in em_map.items():
        if sym not in combined_meta and mkt == "CN":
            combined_meta[sym] = {
                "symbol": sym,
                "name": row.get("name") or sym,
                "market": "CN",
                "asset_class": "equity",
                "cluster": "CN_OTHER",
                "is_delisted": False,
                "discovered_dynamic": True,
                "cn_spot_valuation": {
                    "pe_dyn": row.get("pe_dyn"),
                    "pb": row.get("pb"),
                    "total_cap_yi": row.get("total_cap_yi"),
                    "float_cap_yi": row.get("float_cap_yi"),
                    "turnover_pct": row.get("turnover_rate_pct"),
                },
            }

    records = list(combined_meta.values())
    vis_map = compute_liquidity_visibility_metrics(
        mkt,
        records,
        frames=frames,
        spot_map=spot_map,
        em_snapshot_map=em_map,
    )

    # Compute RS/momentum priority for Dynamic ranking (US prioritizes 20D/60D RS + Dollar Vol)
    bench_sym = "510300.SH" if mkt == "CN" else "SPY"
    bench_df = (frames or {}).get(bench_sym)
    bench_r20 = _estimate_ret(bench_df, 20) or 0.0
    bench_r60 = _estimate_ret(bench_df, 60) or 0.0

    def _dynamic_priority(sym: str) -> tuple[float, float, str]:
        vm = vis_map[sym]
        df_s = (frames or {}).get(sym)
        r20 = _estimate_ret(df_s, 20)
        r60 = _estimate_ret(df_s, 60)
        rs_score = 0.0
        if r20 is not None:
            rs_score += (r20 - bench_r20) * 0.45
        if r60 is not None:
            rs_score += (r60 - bench_r60) * 0.55
        liq_rk = float(vm.get("liquidity_pct_rank") or 0.0)
        # Composite score: liquidity rank dominates visibility + RS adds live mainline momentum
        comp = liq_rk * 100.0 + max(-20.0, min(35.0, rs_score))
        if vm.get("track_a_liquidity_ok"):
            comp += 15.0
        return (comp, liq_rk, sym)

    selected: dict[str, dict[str, Any]] = {}
    core_count = 0
    dynamic_count = 0
    watchlist_count = 0

    def _add(sym: str, tier_tag: str) -> bool:
        nonlocal core_count, dynamic_count, watchlist_count
        if sym in selected:
            return False
        vm = vis_map.get(sym)
        if not vm or vm.get("is_st_or_delisted"):
            return False
        info = dict(combined_meta[sym])
        info["pool_tier"] = tier_tag
        info["visibility"] = vm
        info["board_regime"] = vm.get("board_regime")
        info["sub_board"] = vm.get("sub_board")
        info["limit_pct"] = vm.get("limit_pct")
        info["avg_amount_20d_yi"] = vm.get("avg_amount_20d_yi")
        info["market_cap_yi"] = vm.get("market_cap_yi")
        info["avg_dollar_vol_20d_m"] = vm.get("avg_dollar_vol_20d_m")
        info["market_cap_b"] = vm.get("market_cap_b")
        info["liquidity_pct_rank"] = vm.get("liquidity_pct_rank")
        info["visibility_tier"] = vm.get("visibility_tier")
        info["visibility_boost"] = vm.get("visibility_boost")
        info["track_a_liquidity_ok"] = vm.get("track_a_liquidity_ok")
        selected[sym] = info
        if tier_tag == "CORE":
            core_count += 1
        elif tier_tag == "DYNAMIC":
            dynamic_count += 1
        elif tier_tag == "WATCHLIST":
            watchlist_count += 1
        return True

    # 1. Always preserve benchmark + Core ETFs + User Watchlist (non-ST)
    for sym in sorted(combined_meta.keys()):
        if sym == bench_sym or sym in core_etfs:
            _add(sym, "CORE")
    for sym, info in combined_meta.items():
        if info.get("is_watchlist") and sym not in selected:
            _add(sym, "WATCHLIST")

    # 2. Core flagship leaders (CSI300/STAR50/ChiNext50 or NDX100/SP100)
    core_cands = [s for s in combined_meta if s in core_leaders and s not in selected]
    core_cands.sort(key=_dynamic_priority, reverse=True)
    for sym in core_cands:
        if len(selected) >= eff_target:
            break
        _add(sym, "CORE")

    # 3. Dynamic high-liquidity + momentum live pool (fair cross-board competition: Main/ChiNext >=150亿 & >=8亿; STAR >=200亿 & >=10亿; US >=$15, >=$5B, >=$150M)
    dyn_cands = [
        s for s in combined_meta
        if s not in selected and vis_map.get(s, {}).get("dynamic_eligible")
    ]
    dyn_cands.sort(key=_dynamic_priority, reverse=True)
    for sym in dyn_cands:
        if len(selected) >= eff_target:
            break
        _add(sym, "DYNAMIC")

    # 4. Static-base preservation vs explicit target_size compatibility:
    #    - Default production path (`target_size is None`): preserve 100% of static base symbols
    #      (NEVER shrink the 1,025 CN / 663 US static base pool down to 360/260!).
    #    - Explicit `target_size` (unit-test budget-cap compatibility): backfill only non-ST/non-cold up to eff_target.
    if preserve_static_base:
        for sym in sorted(static_base_keys):
            if sym in selected:
                continue
            vm = vis_map.get(sym) or {}
            info = dict(combined_meta[sym])
            tier_tag = str(vm.get("pool_tier") or "CORE")
            info["pool_tier"] = tier_tag
            info["visibility"] = vm
            info["board_regime"] = vm.get("board_regime")
            info["sub_board"] = vm.get("sub_board")
            info["limit_pct"] = vm.get("limit_pct")
            info["avg_amount_20d_yi"] = vm.get("avg_amount_20d_yi")
            info["market_cap_yi"] = vm.get("market_cap_yi")
            info["avg_dollar_vol_20d_m"] = vm.get("avg_dollar_vol_20d_m")
            info["market_cap_b"] = vm.get("market_cap_b")
            info["liquidity_pct_rank"] = vm.get("liquidity_pct_rank")
            info["visibility_tier"] = vm.get("visibility_tier")
            info["visibility_boost"] = vm.get("visibility_boost")
            info["track_a_liquidity_ok"] = vm.get("track_a_liquidity_ok")
            selected[sym] = info
    elif len(selected) < min(lo_cap, len(combined_meta)):
        fallback_cands = [
            s for s in combined_meta
            if s not in selected
            and not vis_map.get(s, {}).get("is_st_or_delisted")
            and vis_map.get(s, {}).get("visibility_tier") != "COLD_ILLIQUID"
            and vis_map.get(s, {}).get("sub_board") != "BSE_30"
        ]
        fallback_cands.sort(key=_dynamic_priority, reverse=True)
        for sym in fallback_cands:
            if len(selected) >= min(eff_target, len(combined_meta)):
                break
            _add(sym, "DYNAMIC")

    filtered_out = len(combined_meta) - len(selected)
    track_a_eligible_liq = sum(1 for info in selected.values() if info.get("track_a_liquidity_ok"))
    board_breakdown: dict[str, int] = {}
    for info in selected.values():
        sb = str(info.get("sub_board") or "UNKNOWN")
        board_breakdown[sb] = board_breakdown.get(sb, 0) + 1
    summary = {
        "market": mkt,
        "trade_date": _trade_day_stamp(mkt, now_dt),
        "generated_at": (now_dt or datetime.now(TZ_CN)).astimezone(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
        "source_universe_total": len(combined_meta),
        "active_total": len(selected),
        "static_base_preserved": preserve_static_base,
        "core_count": core_count,
        "dynamic_count": dynamic_count,
        "watchlist_count": watchlist_count,
        "filtered_out_count": filtered_out,
        "track_a_liquidity_ready_count": track_a_eligible_liq,
        "board_breakdown": board_breakdown,
        "target_bounds": [lo_cap, hi_cap],
        "thresholds": (
            {
                "min_market_cap_yi": CN_MIN_MARKET_CAP_YI,
                "min_avg_amount_20d_yi": CN_MIN_AVG_AMOUNT_20D_YI,
                "star_min_market_cap_yi": CN_STAR_MIN_MARKET_CAP_YI,
                "star_min_avg_amount_20d_yi": CN_STAR_MIN_AVG_AMOUNT_20D_YI,
                "track_a_min_amount_20d_yi": CN_TRACK_A_MIN_AMOUNT_20D_YI,
            }
            if mkt == "CN"
            else {
                "min_price": US_MIN_PRICE,
                "min_market_cap_b": US_MIN_MARKET_CAP_B,
                "min_avg_dollar_vol_20d_m": US_MIN_AVG_DOLLAR_VOL_20D_M,
                "track_a_min_dollar_vol_20d_m": US_TRACK_A_MIN_DOLLAR_VOL_20D_M,
            }
        ),
    }
    return selected, summary


def load_or_refresh_active_universe_cache(
    market: str,
    meta_map: dict[str, dict[str, Any]],
    frames: dict[str, pd.DataFrame] | None = None,
    *,
    spot_map: dict[str, dict[str, Any]] | None = None,
    allow_network: bool = False,
    force: bool = False,
    target_size: int | None = None,
    cache_dir: Path | None = None,
    now_dt: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Once-daily RAM + disk cached active universe builder (VPS 1.6 GiB RAM safe)."""
    mkt = market.upper()
    day_key = _trade_day_stamp(mkt, now_dt)
    cache_p = _active_cache_path(mkt, cache_dir=cache_dir)

    if not force:
        with _POOL_LOCK:
            mem = _POOL_MEM_CACHE.get(mkt)
            if mem and mem[0] == day_key and (time.monotonic() - mem[1]) < 14400.0:
                cached_syms = set(mem[2].get("symbols") or [])
                if cached_syms and cached_syms.issubset(set(k.upper() for k in meta_map.keys()) | cached_syms):
                    return _rehydrate_from_cache(mkt, meta_map, mem[2])
        if cache_p.is_file():
            try:
                disk = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(disk, dict) and disk.get("trade_date") == day_key and disk.get("symbols"):
                    with _POOL_LOCK:
                        _POOL_MEM_CACHE[mkt] = (day_key, time.monotonic(), disk)
                    return _rehydrate_from_cache(mkt, meta_map, disk)
            except Exception:
                pass

    em_rows: list[dict[str, Any]] = []
    if mkt == "CN" and allow_network:
        try:
            from backend.eastmoney_cn import fetch_cn_em_liquidity_snapshot

            em_rows = fetch_cn_em_liquidity_snapshot(
                top_n=500,
                min_cap_yi=CN_MIN_MARKET_CAP_YI,
                min_turnover_yi=CN_MIN_AVG_AMOUNT_20D_YI * 0.75,
                force=force,
                allow_network=allow_network,
            )
        except Exception:
            em_rows = []

    active_meta, summary = build_active_universe(
        mkt,
        meta_map,
        frames=frames,
        spot_map=spot_map,
        em_snapshot_rows=em_rows,
        target_size=target_size,
        now_dt=now_dt,
    )

    payload = {
        **summary,
        "symbols": list(active_meta.keys()),
        "metrics_by_symbol": {
            sym: {
                "pool_tier": info.get("pool_tier"),
                "board_regime": info.get("board_regime"),
                "sub_board": info.get("sub_board"),
                "limit_pct": info.get("limit_pct"),
                "visibility_tier": info.get("visibility_tier"),
                "visibility_boost": info.get("visibility_boost"),
                "liquidity_pct_rank": info.get("liquidity_pct_rank"),
                "track_a_liquidity_ok": info.get("track_a_liquidity_ok"),
                "avg_amount_20d_yi": info.get("avg_amount_20d_yi"),
                "market_cap_yi": info.get("market_cap_yi"),
                "avg_dollar_vol_20d_m": info.get("avg_dollar_vol_20d_m"),
                "market_cap_b": info.get("market_cap_b"),
            }
            for sym, info in active_meta.items()
        },
    }
    with _POOL_LOCK:
        _POOL_MEM_CACHE[mkt] = (day_key, time.monotonic(), payload)

    if cache_dir is not None or os.environ.get("SCOUT_NO_CACHE_WRITE") != "1":
        try:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_p.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(cache_p)
        except Exception:
            pass

    return active_meta, summary


def _rehydrate_from_cache(
    mkt: str,
    meta_map: dict[str, dict[str, Any]],
    cached: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    upper_meta = {str(k).upper(): dict(v) for k, v in meta_map.items()}
    metrics_by = cached.get("metrics_by_symbol") or {}
    out: dict[str, dict[str, Any]] = {}
    for sym in cached.get("symbols") or []:
        su = str(sym).upper()
        if su not in upper_meta:
            continue
        info = dict(upper_meta[su])
        m = metrics_by.get(su) or {}
        info.update({k: v for k, v in m.items() if v is not None})
        out[su] = info
    # Always include newly added user watchlist items
    for su, info in upper_meta.items():
        if info.get("is_watchlist") and su not in out:
            out[su] = {**info, "pool_tier": "WATCHLIST"}
    summary = {k: v for k, v in cached.items() if k not in {"symbols", "metrics_by_symbol"}}
    summary["active_total"] = len(out)
    summary["from_cache"] = True
    return out, summary


# ---------------------------------------------------------------------------
# Additive Live Dynamic Universe Expansion (100% Static Base Union, 780MB RAM Safe)
# ---------------------------------------------------------------------------

_DYN_UNIV_LOCK = threading.RLock()
_DYN_UNIV_MEM: dict[str, tuple[str, float, dict[str, Any]]] = {}
_HYDRATE_LOCKS: dict[str, threading.RLock] = {
    "CN": threading.RLock(),
    "US": threading.RLock(),
}
_US_TICKER_CLEAN_RE = re.compile(r"^[A-Z]{1,5}$")
_US_EXCLUDE_NAME_TOKENS: tuple[str, ...] = (
    "warrant",
    "preferred",
    " right",
    "rights",
    " units",
    " unit ",
    "depositary shares representing a ",
    "notes due",
    "debenture",
)
_NASDAQ_SECTOR_TO_CLUSTER: dict[str, str] = {
    "technology": "US_TECH",
    "health care": "US_HEALTH",
    "finance": "US_FIN",
    "energy": "US_ENERGY",
    "consumer discretionary": "US_CONS",
    "consumer staples": "US_STAPLE",
    "industrials": "US_IND",
    "utilities": "US_UTIL",
    "telecommunications": "US_COMM",
    "basic materials": "US_MAT",
    "real estate": "US_REIT",
}
_DISCOVERY_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}


def _parse_num_clean(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).replace("$", "").replace(",", "").replace("%", "").strip()
    if not s or s in {"--", "N/A", "nan", "NaN"}:
        return 0.0
    try:
        f = float(s)
        return f if f == f else 0.0
    except (TypeError, ValueError):
        return 0.0


def _expansion_cache_file(mkt_u: str, cache_dir: Path | None = None) -> Path:
    base = cache_dir if cache_dir is not None else DATA_DIR
    return base / f"dynamic_universe_expansion_{mkt_u}.json"


def _market_day_stamp(mkt_u: str, now_dt: datetime | None = None) -> str:
    tz = TZ_CN if mkt_u == "CN" else TZ_ET
    cur = now_dt if now_dt is not None else datetime.now(tz)
    return cur.astimezone(tz).strftime("%Y-%m-%d") if cur.tzinfo is not None else cur.strftime("%Y-%m-%d")


def _fetch_cn_sina_top_turnover_rows(
    *,
    max_pages: int = 10,
    min_turnover_yi: float = 5.8,
) -> list[dict[str, Any]]:
    """Overseas-VPS-resilient A-share top-turnover snapshot via Sina Market_Center."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    sess = requests.Session()
    sess.headers.update(_DISCOVERY_HEADERS)
    try:
        for pg in range(1, max_pages + 1):
            arr: Any = None
            try:
                resp = sess.get(
                    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData",
                    params={
                        "page": pg,
                        "num": 100,
                        "sort": "amount",
                        "asc": 0,
                        "node": "hs_a",
                        "symbol": "",
                        "_s_r_a": "page",
                    },
                    timeout=(3.0, 4.5),
                )
                if resp.status_code == 200:
                    arr = resp.json()
            except Exception:
                break
            if not isinstance(arr, list) or not arr:
                break
            last_amt_yi = 0.0
            for row in arr:
                if not isinstance(row, dict):
                    continue
                raw_sym = str(row.get("symbol") or "").strip().lower()
                code = str(row.get("code") or "").strip()
                name = str(row.get("name") or "").strip()
                if not code or not name or is_st_or_delisting_name(name):
                    continue
                sym = ""
                if raw_sym.startswith("sh"):
                    sym = f"{code}.SH"
                elif raw_sym.startswith("sz"):
                    sym = f"{code}.SZ"
                if not sym or sym in seen:
                    continue
                px = _parse_num_clean(row.get("trade"))
                amt_yi = _parse_num_clean(row.get("amount")) / 1e8
                cap_yi = _parse_num_clean(row.get("mktcap")) / 1e4
                fcap_yi = _parse_num_clean(row.get("nmc")) / 1e4
                last_amt_yi = amt_yi
                if px <= 0 or amt_yi <= 0:
                    continue
                seen.add(sym)
                out.append(
                    {
                        "symbol": sym,
                        "name": name,
                        "price": round(px, 3),
                        "turnover_yi": round(amt_yi, 3),
                        "total_cap_yi": round(cap_yi, 2) if cap_yi > 0 else None,
                        "float_cap_yi": round(fcap_yi, 2) if fcap_yi > 0 else None,
                        "pe_dyn": _parse_num_clean(row.get("per")) or None,
                        "pb": _parse_num_clean(row.get("pb")) or None,
                        "turnover_rate_pct": _parse_num_clean(row.get("turnoverratio")) or None,
                        "source": "SINA_HS_A_SNAPSHOT",
                    }
                )
            if last_amt_yi < min_turnover_yi:
                break
    finally:
        sess.close()
    return out


def _fetch_us_nasdaq_liquid_rows(
    *,
    min_price: float = 15.0,
    min_cap_b: float = 5.0,
    min_dollar_vol_m: float = 150.0,
) -> list[dict[str, Any]]:
    """Single-request US full-market liquid equity discovery via Nasdaq Screener JSON."""
    out: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            "https://api.nasdaq.com/api/screener/stocks",
            params={"tableonly": "true", "limit": "6500", "download": "true"},
            headers=_DISCOVERY_HEADERS,
            timeout=(3.5, 7.5),
        )
        if resp.status_code != 200:
            return []
        payload = resp.json()
        rows = ((payload.get("data") or {}).get("rows")) if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return []
        for r in rows:
            if not isinstance(r, dict):
                continue
            sym = str(r.get("symbol") or "").strip().upper()
            if not sym or not _US_TICKER_CLEAN_RE.match(sym):
                continue
            name = str(r.get("name") or sym).strip()
            low_nm = name.lower()
            if any(tok in low_nm for tok in _US_EXCLUDE_NAME_TOKENS):
                continue
            px = _parse_num_clean(r.get("lastsale"))
            cap_b = _parse_num_clean(r.get("marketCap")) / 1e9
            vol = _parse_num_clean(r.get("volume"))
            dvol_m = (px * vol) / 1e6
            if px >= min_price and cap_b >= min_cap_b and dvol_m >= min_dollar_vol_m:
                sec = str(r.get("sector") or "").strip().lower()
                raw_cl = _NASDAQ_SECTOR_TO_CLUSTER.get(sec, "US_OTHER")
                out.append(
                    {
                        "symbol": sym,
                        "name": name,
                        "price": round(px, 2),
                        "market_cap_b": round(cap_b, 2),
                        "avg_dollar_vol_20d_m": round(dvol_m, 1),
                        "cluster": raw_cl,
                        "source": "NASDAQ_SCREENER_SNAPSHOT",
                    }
                )
        out.sort(key=lambda x: float(x.get("avg_dollar_vol_20d_m") or 0.0), reverse=True)
    except Exception:
        return []
    return out


# ---------------------------------------------------------------------------
# Phase 2: CN L0 -> L1 Dynamic Anomaly Promotion Funnel & <=1,400 Hard Cap
# ---------------------------------------------------------------------------

CN_L1_HARD_CAP = 1400
CN_L0_PROMOTE_MIN_FLOAT_CAP_YI = 35.0
CN_L0_PROMOTE_MIN_TURNOVER_YI = 2.5
CN_L0_PROMOTE_MIN_VOL_RATIO = 3.0
CN_L1_EVICT_LOW_TURNOVER_YI = 0.85
CN_L1_MAX_STALE_TRADING_DAYS = 5


def filter_cn_l0_promotion_anomalies(
    l0_rows: list[Any],
    *,
    base_high20_map: dict[str, float] | None = None,
    min_float_cap_yi: float = CN_L0_PROMOTE_MIN_FLOAT_CAP_YI,
    min_turnover_yi: float = CN_L0_PROMOTE_MIN_TURNOVER_YI,
    min_vol_ratio: float = CN_L0_PROMOTE_MIN_VOL_RATIO,
) -> list[dict[str, Any]]:
    """Select L0 -> L1 dynamic anomaly promotion candidates strictly obeying Phase 2 funnel gates:
      1. Non-ST / non-delisting standard SH/SZ A-share equity (excludes BSE 30% & ST).
      2. Circulating Market Cap (`float_cap_yi`) >= 35亿 RMB.
      3. Daily Turnover (`turnover_yi`) >= 2.5亿 RMB
         OR (Volume Ratio `vol_ratio` >= 3.0x AND breaks/touches 20-day high).
    """
    from backend.cn_l0_snapshot import CNL0Row, coerce_to_l0_rows, is_non_st_ashare_equity

    hi20_lookup = base_high20_map or {}
    coerced: list[CNL0Row] = coerce_to_l0_rows(l0_rows, base_high20_map=hi20_lookup)
    qualified: list[tuple[float, dict[str, Any]]] = []

    for r in coerced:
        if not is_non_st_ashare_equity(r.symbol, r.name):
            continue
        b_info = classify_cn_board_regime(r.symbol, "CN", "equity")
        if b_info["sub_board"] == "BSE_30":
            continue
        fcap = float(r.float_cap_yi or 0.0)
        if fcap < float(min_float_cap_yi):
            continue
        turn_yi = float(r.turnover_yi or 0.0)
        vr = float(r.vol_ratio or 0.0)
        ref_hi20 = float(hi20_lookup.get(r.symbol) or r.high_20d_ref or 0.0)
        # 20D new-high check: uses exact precomputed 20D high when available, or positive breakout near/at high_20d_ref
        is_20d_high = bool(
            (ref_hi20 > 0 and max(r.price, r.high_px) >= ref_hi20 * 0.998 and r.chg_pct > 0.0)
            or (ref_hi20 <= 0 and r.chg_pct >= 5.5 and r.high_px > 0 and r.price >= r.high_px * 0.985)
        )
        by_turnover = turn_yi >= float(min_turnover_yi)
        by_vol_breakout = (vr >= float(min_vol_ratio)) and is_20d_high
        if not (by_turnover or by_vol_breakout):
            continue

        reason = "TURNOVER_2.5YI" if by_turnover else "VOL3X_20D_HIGH"
        if by_turnover and by_vol_breakout:
            reason = "TURNOVER_AND_VOL3X_20D_HIGH"

        # Priority score rewards institutional turnover + breakout volume expansion
        prio = turn_yi * 10.0 + min(30.0, vr * 4.5) + (18.0 if by_vol_breakout else 0.0) + min(15.0, max(0.0, r.chg_pct) * 1.5)
        rec = r.to_dict()
        rec["promotion_reason"] = reason
        rec["promotion_priority"] = round(prio, 3)
        qualified.append((prio, rec))

    qualified.sort(key=lambda x: (-x[0], x[1]["symbol"]))
    return [item for _, item in qualified]


def enforce_cn_l1_pool_cap_and_eviction(
    cache: Any,
    *,
    l0_map: dict[str, dict[str, Any]] | None = None,
    today_date: str | None = None,
    max_l1_size: int = CN_L1_HARD_CAP,
    min_keep_turnover_yi: float = CN_L1_EVICT_LOW_TURNOVER_YI,
) -> dict[str, Any]:
    """Enforce strict L1 observation pool cap (`<= 1,400` symbols) with stale & low-turnover eviction.

    1. Immediate eviction of dynamic (`discovered_dynamic`) symbols that:
       - became ST/delisting, OR
       - have stale K-line frames (> `CN_L1_MAX_STALE_TRADING_DAYS` calendar gap behind `today_date`), OR
       - faded below `min_keep_turnover_yi` (0.85亿) with `vol_ratio < 1.2` and are not on user's watchlist.
    2. Hard ceiling (`<= max_l1_size`, default 1,400):
       - Never evicts `CN_CORE_ETFS`, `CN_CORE_LEADERS`, benchmark `510300.SH`, or `is_watchlist` symbols.
       - Evicts lowest-liquidity dynamic symbols first (and if static pool alone ever exceeded `max_l1_size`,
         trims lowest-turnover non-core/non-watchlist entries) so `len(cache.meta_map)` & `len(cache.frames)`
         NEVER exceed `max_l1_size`.
    """
    l0_lookup = l0_map or {}
    cur_day = str(today_date or datetime.now(TZ_CN).strftime("%Y-%m-%d"))[:10]
    protected = CN_CORE_ETFS | CN_CORE_LEADERS | {"510300.SH"}
    evicted_stale_or_faded: list[str] = []
    evicted_cap: list[str] = []

    with cache._lock:
        all_syms = list(cache.meta_map.keys())
        for sym in all_syms:
            info = cache.meta_map.get(sym) or {}
            if sym in protected or info.get("is_watchlist"):
                continue
            is_dyn = bool(info.get("discovered_dynamic"))
            nm = str(info.get("name") or sym)
            if is_st_or_delisting_name(nm):
                cache.meta_map.pop(sym, None)
                cache.frames.pop(sym, None)
                if hasattr(cache, "base_stats"):
                    cache.base_stats.pop(sym, None)
                evicted_stale_or_faded.append(sym)
                continue
            if not is_dyn:
                continue

            # Check frame staleness / expiry for dynamically promoted symbols
            df_s = cache.frames.get(sym)
            is_expired = False
            if df_s is None or df_s.empty:
                is_expired = True
            elif "date_str" in df_s.columns and cur_day:
                last_bar_d = str(df_s["date_str"].iloc[-1])[:10]
                try:
                    gap_days = (datetime.strptime(cur_day, "%Y-%m-%d").date() - datetime.strptime(last_bar_d, "%Y-%m-%d").date()).days
                    if gap_days > CN_L1_MAX_STALE_TRADING_DAYS + 4:
                        is_expired = True
                except ValueError:
                    pass

            # Check low-turnover fade against live L0 / spot quote
            l0_row = l0_lookup.get(sym)
            sp_row = cache.last_spot_map.get(sym) if hasattr(cache, "last_spot_map") else None
            live_turn_yi: float | None = None
            live_vr = 1.0
            if l0_row is not None:
                live_turn_yi = _sf(l0_row.get("turnover_yi"))
                live_vr = float(_sf(l0_row.get("vol_ratio")) or 0.0)
            elif isinstance(sp_row, dict) and _sf(sp_row.get("amount")):
                live_turn_yi = float(sp_row["amount"]) / 1e8

            is_low_turnover = (
                live_turn_yi is not None
                and live_turn_yi > 0
                and live_turn_yi < float(min_keep_turnover_yi)
                and live_vr < 1.2
            )
            if is_expired or is_low_turnover:
                cache.meta_map.pop(sym, None)
                cache.frames.pop(sym, None)
                if hasattr(cache, "base_stats"):
                    cache.base_stats.pop(sym, None)
                evicted_stale_or_faded.append(sym)

        # Enforce strict total capacity <= max_l1_size (1,400)
        excess = len(cache.meta_map) - int(max_l1_size)
        if excess > 0:
            evict_pool: list[tuple[int, float, str]] = []
            for sym, info in cache.meta_map.items():
                if sym in protected or info.get("is_watchlist") or str(info.get("asset_class") or "equity") == "etf":
                    continue
                is_dyn_rank = 0 if info.get("discovered_dynamic") else 1
                l0_r = l0_lookup.get(sym) or {}
                turn_est = (
                    _sf(l0_r.get("turnover_yi"))
                    or _sf(info.get("l0_turnover_yi"))
                    or _sf(info.get("avg_amount_20d_yi"))
                    or 0.0
                )
                evict_pool.append((is_dyn_rank, float(turn_est), sym))
            evict_pool.sort(key=lambda x: (x[0], x[1], x[2]))
            for _, _, sym_ev in evict_pool[:excess]:
                cache.meta_map.pop(sym_ev, None)
                cache.frames.pop(sym_ev, None)
                if hasattr(cache, "base_stats"):
                    cache.base_stats.pop(sym_ev, None)
                evicted_cap.append(sym_ev)

        # Keep frames strictly subset-aligned with meta_map so orphan DataFrames never leak RAM
        valid_keys = set(cache.meta_map.keys())
        for orphan_k in [k for k in list(cache.frames.keys()) if k not in valid_keys]:
            cache.frames.pop(orphan_k, None)
            if hasattr(cache, "base_stats"):
                cache.base_stats.pop(orphan_k, None)

        final_total = len(cache.meta_map)
        final_dyn = sum(1 for v in cache.meta_map.values() if v.get("discovered_dynamic"))

    return {
        "l1_total": final_total,
        "l1_cap": int(max_l1_size),
        "dynamic_active": final_dyn,
        "evicted_faded_or_stale": evicted_stale_or_faded,
        "evicted_by_cap": evicted_cap,
    }


def discover_additive_dynamic_universe(
    market: str,
    base_meta: dict[str, dict[str, Any]],
    *,
    allow_network: bool = True,
    force: bool = False,
    max_additions: int | None = None,
    cache_dir: Path | None = None,
    l0_rows: list[Any] | None = None,
    base_high20_map: dict[str, float] | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Discover high-liquidity CN/US leaders & Phase-2 L0 anomaly movers missing from static manifests."""
    mkt_u = str(market or "CN").strip().upper()
    day_key = _market_day_stamp(mkt_u)
    base_keys = {str(k).upper() for k in base_meta.keys()}
    if max_additions is not None:
        cap_add = max(0, int(max_additions))
    elif mkt_u == "CN":
        static_non_dyn = sum(1 for v in base_meta.values() if not (isinstance(v, dict) and v.get("discovered_dynamic")))
        cap_add = max(0, min(360, CN_L1_HARD_CAP - static_non_dyn))
    else:
        cap_add = 200

    cache_p = _expansion_cache_file(mkt_u, cache_dir=cache_dir)
    cached_payload: dict[str, Any] | None = None

    if not force and l0_rows is None:
        if cache_dir is None:
            with _DYN_UNIV_LOCK:
                mem_hit = _DYN_UNIV_MEM.get(mkt_u)
                # Refresh CN intraday L0 anomaly promotion cache every 15 minutes; US keeps 4h cache
                mem_ttl = 900.0 if mkt_u == "CN" else 14400.0
                if mem_hit and mem_hit[0] == day_key and (time.monotonic() - mem_hit[1]) < mem_ttl:
                    cached_payload = mem_hit[2]
        if cached_payload is None and cache_p.is_file() and (mkt_u != "CN" or not allow_network):
            try:
                disk_obj = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(disk_obj, dict) and disk_obj.get("trade_date") == day_key and isinstance(disk_obj.get("items"), list):
                    cached_payload = disk_obj
                    if cache_dir is None:
                        with _DYN_UNIV_LOCK:
                            _DYN_UNIV_MEM[mkt_u] = (day_key, time.monotonic(), disk_obj)
            except Exception:
                cached_payload = None

    raw_items: list[dict[str, Any]] = []
    short_syms: set[str] = set()
    if cache_p.is_file():
        try:
            disk_sh = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(disk_sh, dict) and disk_sh.get("trade_date") == day_key:
                short_syms = {str(s).upper() for s in (disk_sh.get("short_history_syms") or []) if s}
        except Exception:
            pass

    if cached_payload is not None:
        raw_items = [x for x in (cached_payload.get("items") or []) if isinstance(x, dict)]
        short_syms |= {str(s).upper() for s in (cached_payload.get("short_history_syms") or []) if s}
    elif mkt_u == "CN" and l0_rows is not None:
        raw_items = filter_cn_l0_promotion_anomalies(l0_rows, base_high20_map=base_high20_map)
    elif allow_network:
        if mkt_u == "CN":
            # Phase 2: Primary L0 -> L1 dynamic anomaly funnel (~5,000+ non-ST A-share cross-section)
            l0_fetched: list[Any] = []
            try:
                from backend.cn_l0_snapshot import fetch_cn_l0_snapshot_and_thermometer

                _, l0_fetched = fetch_cn_l0_snapshot_and_thermometer(
                    force=force,
                    allow_network=True,
                    base_high20_map=base_high20_map,
                    cache_dir=cache_dir,
                )
            except Exception:
                l0_fetched = []

            if l0_fetched:
                raw_items = filter_cn_l0_promotion_anomalies(l0_fetched, base_high20_map=base_high20_map)
            else:
                # Secondary fallback if full L0 cross-section timed out: Eastmoney/Sina top-turnover pages
                em_rows: list[dict[str, Any]] = []
                try:
                    from backend.eastmoney_cn import fetch_cn_em_liquidity_snapshot

                    em_rows = fetch_cn_em_liquidity_snapshot(
                        top_n=800,
                        min_cap_yi=CN_L0_PROMOTE_MIN_FLOAT_CAP_YI,
                        min_turnover_yi=CN_L0_PROMOTE_MIN_TURNOVER_YI,
                        force=force,
                        allow_network=True,
                    )
                except Exception:
                    em_rows = []
                merged_cn: dict[str, dict[str, Any]] = {str(r["symbol"]).upper(): r for r in em_rows if r.get("symbol")}
                if len(merged_cn) < 60:
                    for sr in _fetch_cn_sina_top_turnover_rows(max_pages=12, min_turnover_yi=CN_L0_PROMOTE_MIN_TURNOVER_YI):
                        su = str(sr.get("symbol") or "").upper()
                        if su and su not in merged_cn:
                            merged_cn[su] = sr
                raw_items = filter_cn_l0_promotion_anomalies(list(merged_cn.values()), base_high20_map=base_high20_map)
        else:
            raw_items = _fetch_us_nasdaq_liquid_rows(
                min_price=15.0,
                min_cap_b=5.0,
                min_dollar_vol_m=150.0,
            )

        if not raw_items and cache_p.is_file():
            try:
                fb_obj = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(fb_obj, dict) and isinstance(fb_obj.get("items"), list):
                    raw_items = [x for x in fb_obj["items"] if isinstance(x, dict)]
                    short_syms |= {str(s).upper() for s in (fb_obj.get("short_history_syms") or []) if s}
            except Exception:
                raw_items = []
        elif raw_items:
            save_obj = {
                "market": mkt_u,
                "trade_date": day_key,
                "updated_at": datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8"),
                "items": raw_items[:600],
                "short_history_syms": sorted(short_syms),
            }
            if cache_dir is None:
                with _DYN_UNIV_LOCK:
                    _DYN_UNIV_MEM[mkt_u] = (day_key, time.monotonic(), save_obj)
            if cache_dir is not None or os.environ.get("SCOUT_NO_CACHE_WRITE") != "1":
                try:
                    cache_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_c = cache_p.with_suffix(".tmp")
                    tmp_c.write_text(json.dumps(save_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmp_c, cache_p)
                except Exception:
                    pass

    added: dict[str, dict[str, Any]] = {}
    for row in raw_items:
        if len(added) >= cap_add:
            break
        su = str(row.get("symbol") or "").strip().upper()
        if not su or su in base_keys or su in short_syms or su in added:
            continue
        nm = str(row.get("name") or su).strip()
        if mkt_u == "CN":
            cl_norm = normalize_symbol_cluster("CN", su, str(row.get("cluster") or "CN_OTHER"), name=nm)
            added[su] = {
                "symbol": su,
                "name": nm,
                "market": "CN",
                "asset_class": "equity",
                "cluster": cl_norm,
                "is_delisted": False,
                "discovered_dynamic": True,
                "pool_tier": "DYNAMIC",
                "promotion_reason": row.get("promotion_reason") or "L0_ANOMALY",
                "l0_turnover_yi": row.get("turnover_yi"),
                "l0_vol_ratio": row.get("vol_ratio"),
                "avg_amount_20d_yi": row.get("turnover_yi"),
                "market_cap_yi": row.get("total_cap_yi") or row.get("float_cap_yi"),
                "float_cap_yi": row.get("float_cap_yi"),
                "cn_spot_valuation": {
                    "pe_dyn": row.get("pe_dyn"),
                    "pb": row.get("pb"),
                    "total_cap_yi": row.get("total_cap_yi"),
                    "float_cap_yi": row.get("float_cap_yi"),
                    "turnover_pct": row.get("turnover_rate_pct"),
                },
            }
        else:
            raw_cl = str(row.get("cluster") or "US_OTHER")
            cl_norm = normalize_symbol_cluster("US", su, raw_cl, name=nm)
            added[su] = {
                "symbol": su,
                "name": nm,
                "market": "US",
                "asset_class": "equity",
                "cluster": cl_norm,
                "leveraged": False,
                "is_otc": False,
                "is_delisted": False,
                "discovered_dynamic": True,
                "pool_tier": "DYNAMIC",
                "price": row.get("price"),
                "market_cap_b": row.get("market_cap_b"),
                "avg_dollar_vol_20d_m": row.get("avg_dollar_vol_20d_m"),
            }
    return added, short_syms


def _record_short_history_symbols(
    mkt_u: str,
    new_short_syms: set[str],
    *,
    cache_dir: Path | None = None,
) -> None:
    if not new_short_syms:
        return
    day_key = _market_day_stamp(mkt_u)
    cache_p = _expansion_cache_file(mkt_u, cache_dir=cache_dir)
    with _DYN_UNIV_LOCK:
        mem_hit = _DYN_UNIV_MEM.get(mkt_u) if cache_dir is None else None
        payload: dict[str, Any] | None = None
        if mem_hit and mem_hit[0] == day_key:
            payload = dict(mem_hit[2])
        elif cache_p.is_file():
            try:
                disk_obj = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(disk_obj, dict) and disk_obj.get("trade_date") == day_key:
                    payload = dict(disk_obj)
            except Exception:
                payload = None
        if payload is not None:
            merged_s = sorted(set(payload.get("short_history_syms") or []) | {s.upper() for s in new_short_syms})
            payload["short_history_syms"] = merged_s
            if cache_dir is None:
                _DYN_UNIV_MEM[mkt_u] = (day_key, time.monotonic(), payload)
            if cache_dir is not None or os.environ.get("SCOUT_NO_CACHE_WRITE") != "1":
                try:
                    cache_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_c = cache_p.with_suffix(".tmp")
                    tmp_c.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmp_c, cache_p)
                except Exception:
                    pass


def expand_warm_universe_cache(
    market: str,
    *,
    allow_network: bool = True,
    hydrate_missing_frames: bool = True,
    on_progress: Any = None,
    l0_rows: list[Any] | None = None,
    max_cn_l1_size: int = CN_L1_HARD_CAP,
) -> int:
    """Merge live L0->L1 dynamic anomaly promotions into warm UniverseCache with strict <=1,400 CN L1 cap."""
    from backend import picks_engine as _pe_mod
    from backend.cn_realtime_engine import get_cn_universe_cache
    from backend.us_realtime_engine import get_us_universe_cache

    mkt_u = str(market or "CN").strip().upper()
    cache = get_us_universe_cache() if mkt_u == "US" else get_cn_universe_cache()
    cache.ensure_warm(force=False)
    with cache._lock:
        base_len = len(cache.meta_map)
    # Only expand full production universes (>=400 static base symbols) unless explicit l0_rows are passed
    if base_len < 400 and l0_rows is None:
        return base_len

    h_lock = _HYDRATE_LOCKS.get(mkt_u) or _DYN_UNIV_LOCK
    with h_lock:
        base_hi20_map: dict[str, float] = {}
        if mkt_u == "CN":
            with cache._lock:
                for sym_s, st_s in getattr(cache, "base_stats", {}).items():
                    if isinstance(st_s, dict) and _sf(st_s.get("high20")):
                        base_hi20_map[sym_s] = float(st_s["high20"])

        # Step 1 (CN): Pre-evict expired / faded low-turnover dynamic entries BEFORE admitting new L0 anomalies
        l0_lookup_map: dict[str, dict[str, Any]] = {}
        if mkt_u == "CN":
            if l0_rows is not None:
                from backend.cn_l0_snapshot import CNL0Row

                for r_it in l0_rows:
                    d_it = r_it.to_dict() if isinstance(r_it, CNL0Row) else (dict(r_it) if isinstance(r_it, dict) else {})
                    s_it = str(d_it.get("symbol") or "").upper()
                    if s_it:
                        l0_lookup_map[s_it] = d_it
            enforce_cn_l1_pool_cap_and_eviction(
                cache,
                l0_map=l0_lookup_map or None,
                today_date=getattr(cache, "loaded_trade_day", None) or _market_day_stamp("CN"),
                max_l1_size=max_cn_l1_size,
            )

        with cache._lock:
            snap_meta = dict(cache.meta_map)
            cur_len = len(snap_meta)

        avail_slots = max(0, int(max_cn_l1_size) - cur_len) if mkt_u == "CN" else None
        added_meta, short_known = discover_additive_dynamic_universe(
            mkt_u,
            snap_meta,
            allow_network=allow_network,
            force=False,
            max_additions=avail_slots,
            l0_rows=l0_rows,
            base_high20_map=base_hi20_map or None,
        )
        if short_known:
            with cache._lock:
                for sk in short_known:
                    if cache.meta_map.get(sk, {}).get("discovered_dynamic"):
                        cache.meta_map.pop(sk, None)
                        cache.frames.pop(sk, None)
                        if hasattr(cache, "base_stats"):
                            cache.base_stats.pop(sk, None)
        if not added_meta:
            if mkt_u == "CN":
                ev_res = enforce_cn_l1_pool_cap_and_eviction(
                    cache,
                    l0_map=l0_lookup_map or None,
                    today_date=getattr(cache, "loaded_trade_day", None) or _market_day_stamp("CN"),
                    max_l1_size=max_cn_l1_size,
                )
                return int(ev_res["l1_total"])
            with cache._lock:
                return len(cache.meta_map)

        missing_net_syms: list[str] = []
        disk_loaded: dict[str, Any] = {}
        for dsym in list(added_meta.keys()):
            with cache._lock:
                existing_df = cache.frames.get(dsym)
            if existing_df is not None and len(existing_df) >= 60:
                continue
            hot_df = _pe_mod._read_live_cache(mkt_u, dsym)
            if hot_df is not None and not hot_df.empty:
                if len(hot_df) >= 60:
                    disk_loaded[dsym] = hot_df.tail(320).reset_index(drop=True)
                else:
                    added_meta.pop(dsym, None)
                continue
            missing_net_syms.append(dsym)

        with cache._lock:
            for dsym, df_d in disk_loaded.items():
                cache.frames[dsym] = df_d
                st_d = cache._compute_symbol_base_stats(df_d)
                if st_d is not None and hasattr(cache, "base_stats"):
                    cache.base_stats[dsym] = st_d
            for dsym, dinfo in added_meta.items():
                if dsym not in missing_net_syms or not hydrate_missing_frames:
                    if dsym in cache.frames and len(cache.frames[dsym]) >= 60:
                        cache.meta_map[dsym] = dinfo

        if hydrate_missing_frames and allow_network and missing_net_syms:
            est_tot = cur_len + len(disk_loaded) + len(missing_net_syms)
            if callable(on_progress):
                on_progress("loading_cache", cur_len + len(disk_loaded), est_tot)
            fetched_ok: dict[str, Any] = {}
            newly_short: set[str] = set()
            disk_to_save: list[tuple[str, Any]] = []

            if mkt_u == "US":
                us_chunks: list[list[str]] = [
                    missing_net_syms[i : i + 25] for i in range(0, len(missing_net_syms), 25)
                ]

                def _dl_us_chunk(chk: list[str]) -> tuple[list[str], dict[str, Any]]:
                    return chk, _pe_mod.fetch_us_live_batch(chk, period="1y")

                done_cnt = 0
                with ThreadPoolExecutor(max_workers=min(2, max(1, len(us_chunks))), thread_name_prefix="us_dyn_hyd") as pool:
                    for fut in as_completed([pool.submit(_dl_us_chunk, c) for c in us_chunks]):
                        chk_s, got_map = fut.result()
                        for s_u in chk_s:
                            df_g = (got_map or {}).get(s_u)
                            if df_g is not None and len(df_g) >= 60:
                                trimmed = df_g.tail(320).reset_index(drop=True)
                                fetched_ok[s_u] = trimmed
                                disk_to_save.append((s_u, trimmed))
                            elif df_g is not None and 0 < len(df_g) < 60:
                                newly_short.add(s_u)
                        done_cnt += len(chk_s)
                        if callable(on_progress):
                            on_progress("loading_cache", min(est_tot, cur_len + len(disk_loaded) + done_cnt), est_tot)
            else:
                def _dl_cn_one(sym_c: str) -> tuple[str, Any]:
                    return sym_c, _pe_mod.fetch_cn_live_one(sym_c, days=300)

                done_cnt_cn = 0
                with ThreadPoolExecutor(max_workers=6, thread_name_prefix="cn_dyn_hyd") as pool:
                    for fut in as_completed([pool.submit(_dl_cn_one, s) for s in missing_net_syms]):
                        s_c, df_c = fut.result()
                        if df_c is not None and len(df_c) >= 60:
                            trimmed_c = df_c.tail(320).reset_index(drop=True)
                            fetched_ok[s_c] = trimmed_c
                            disk_to_save.append((s_c, trimmed_c))
                        elif df_c is not None and 0 < len(df_c) < 60:
                            newly_short.add(s_c)
                        done_cnt_cn += 1
                        if callable(on_progress) and (done_cnt_cn % 16 == 0 or done_cnt_cn == len(missing_net_syms)):
                            on_progress("loading_cache", min(est_tot, cur_len + len(disk_loaded) + done_cnt_cn), est_tot)

            if newly_short:
                _record_short_history_symbols(mkt_u, newly_short)
            if disk_to_save:
                _pe_mod._persist_live_cache_async(mkt_u, disk_to_save)

            with cache._lock:
                for dsym, df_f in fetched_ok.items():
                    if dsym in added_meta:
                        cache.frames[dsym] = df_f
                        cache.meta_map[dsym] = added_meta[dsym]
                        st_f = cache._compute_symbol_base_stats(df_f)
                        if st_f is not None and hasattr(cache, "base_stats"):
                            cache.base_stats[dsym] = st_f

        # Final post-hydration cap & eviction enforcement guarantees CN L1 <= 1,400 strictly
        if mkt_u == "CN":
            ev_final = enforce_cn_l1_pool_cap_and_eviction(
                cache,
                l0_map=l0_lookup_map or None,
                today_date=getattr(cache, "loaded_trade_day", None) or _market_day_stamp("CN"),
                max_l1_size=max_cn_l1_size,
            )
            if hasattr(cache, "last_l1_promotion_audit"):
                cache.last_l1_promotion_audit = ev_final
            return int(ev_final["l1_total"])

        with cache._lock:
            return len(cache.meta_map)
