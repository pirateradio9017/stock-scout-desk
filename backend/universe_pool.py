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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.decision_plan import (
    CN_MAIN_GEM_MIN_AMT_20D_YI,
    CN_MAIN_GEM_MIN_CAP_YI,
    CN_STAR_MIN_AMT_20D_YI,
    CN_STAR_MIN_CAP_YI,
    classify_cn_board_regime,
)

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
        asset_class = str(rec.get("asset_class") or "equity").lower()
        is_etf = asset_class == "etf" or (mkt == "CN" and sym.startswith(("51", "56", "58", "15", "16"))) or (mkt == "US" and sym in US_CORE_ETFS)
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

    eff_target = max(1, min(hi_cap, int(target_size or def_target)))
    em_map = {str(r.get("symbol") or "").upper(): r for r in (em_snapshot_rows or []) if r.get("symbol")}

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

    # 4. If eligible pool is below target floor (e.g. offline test/local subset without market-cap tags),
    # backfill ONLY with highest-turnover non-ST, non-BSE-micro equities that still pass liquidity floor
    if len(selected) < min(lo_cap, len(combined_meta)):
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
