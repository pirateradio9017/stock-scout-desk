"""Agent 1: Data Engineer — clean, blacklist-filtered, anti-lookahead multi-timeframe data layer.

Never interpolates missing bars silently; always tags gaps/suspensions/DATA_PENDING and sets
feed_stale=True when upstream data sources fail or stall.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from desk.models import DataBatchMetadata, MarketType, TIMEFRAME_MINUTES, UniverseSymbol, now_utc8_iso

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from risk_gate import check_blacklist, is_cn_etf, is_crypto_symbol  # noqa: E402

US_TZ = ZoneInfo("America/New_York")
CN_TZ = ZoneInfo("Asia/Shanghai")

REQUIRED_OHLCV_COLS = ("timestamp", "open", "high", "low", "close", "volume")


def _market_tz(market: MarketType) -> ZoneInfo:
    return US_TZ if market == "US" else CN_TZ


def standardize_ohlcv(
    df: pd.DataFrame,
    market: MarketType,
    timeframe: str,
    symbol: str,
    is_close_timestamp: bool = True,
) -> pd.DataFrame:
    """Standardize OHLCV columns, timezone, and explicit close_time without interpolating missing bars."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "close_time",
                "open",
                "high",
                "low",
                "close",
                "raw_close",
                "volume",
                "amount",
                "symbol",
                "is_suspended",
                "gap_flag",
            ]
        )

    out = df.copy()
    col_map = {str(c).strip().lower(): c for c in out.columns}
    for req in REQUIRED_OHLCV_COLS:
        if req not in col_map:
            raise ValueError(f"OHLCV 缺少必需列 '{req}' (实际列: {list(out.columns)})")

    renamed = pd.DataFrame()
    for req in REQUIRED_OHLCV_COLS:
        renamed[req] = out[col_map[req]]

    if "raw_close" in col_map:
        renamed["raw_close"] = pd.to_numeric(out[col_map["raw_close"]], errors="coerce")
    else:
        renamed["raw_close"] = pd.to_numeric(renamed["close"], errors="coerce")

    if "amount" in col_map:
        renamed["amount"] = pd.to_numeric(out[col_map["amount"]], errors="coerce")
    else:
        renamed["amount"] = pd.to_numeric(renamed["close"], errors="coerce") * pd.to_numeric(
            renamed["volume"], errors="coerce"
        )

    for num_col in ("open", "high", "low", "close", "volume"):
        renamed[num_col] = pd.to_numeric(renamed[num_col], errors="coerce")

    tz = _market_tz(market)
    try:
        ts = pd.to_datetime(renamed["timestamp"], errors="coerce")
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(tz)
        else:
            ts = ts.dt.tz_convert(tz)
    except ValueError:
        ts = pd.to_datetime(renamed["timestamp"], utc=True, errors="coerce").dt.tz_convert(tz)

    renamed["timestamp"] = ts
    renamed = renamed.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp")
    renamed = renamed.reset_index(drop=True)

    # Compute exact bar close_time so higher-timeframe alignment never leaks unclosed bars
    if is_close_timestamp:
        if timeframe == "1d":
            close_hour, close_min = (16, 0) if market == "US" else (15, 0)
            renamed["close_time"] = renamed["timestamp"].dt.normalize() + pd.Timedelta(
                hours=close_hour, minutes=close_min
            )
        else:
            renamed["close_time"] = renamed["timestamp"]
    else:
        if timeframe == "1d":
            close_hour, close_min = (16, 0) if market == "US" else (15, 0)
            renamed["close_time"] = renamed["timestamp"].dt.normalize() + pd.Timedelta(
                hours=close_hour, minutes=close_min
            )
        else:
            minutes = TIMEFRAME_MINUTES[timeframe]
            renamed["close_time"] = renamed["timestamp"] + pd.Timedelta(minutes=minutes)

    renamed["symbol"] = symbol.upper()
    renamed["is_suspended"] = renamed["volume"].fillna(0.0) <= 0.0
    renamed["gap_flag"] = np.where(
        renamed[["open", "high", "low", "close"]].isna().any(axis=1),
        "MISSING_OHLC_DATA_PENDING",
        np.where(renamed["is_suspended"], "ZERO_VOLUME_SUSPENDED", ""),
    )
    return renamed


def filter_us_regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """Keep US regular market hours (09:30-16:00 America/New_York) for intraday bars."""
    if df.empty:
        return df
    ny = df["close_time"].dt.tz_convert(US_TZ)
    hhmm = ny.dt.hour * 100 + ny.dt.minute
    return df[(hhmm >= 930) & (hhmm <= 1600)].reset_index(drop=True)


def filter_cn_regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """Keep CN A-share trading sessions (09:30-11:30, 13:00-15:00 Asia/Shanghai) for intraday bars."""
    if df.empty:
        return df
    sh = df["close_time"].dt.tz_convert(CN_TZ)
    hhmm = sh.dt.hour * 100 + sh.dt.minute
    morning = (hhmm >= 930) & (hhmm <= 1130)
    afternoon = (hhmm >= 1300) & (hhmm <= 1500)
    return df[morning | afternoon].reset_index(drop=True)


def align_higher_timeframe(
    low_df: pd.DataFrame,
    high_df: pd.DataFrame,
    high_cols: list[str],
    prefix: str = "htf_",
) -> pd.DataFrame:
    """Align fully closed higher-timeframe bars onto lower-timeframe bars with zero lookahead.

    A higher-timeframe bar is visible at low_df bar i ONLY IF high_df.close_time <= low_df.close_time[i].
    For example, during CN 10:30 15m bar, today's daily bar (closing at 15:00) is NOT closed yet,
    so merge_asof backward selects yesterday's 15:00 daily bar.
    """
    if low_df.empty:
        return low_df.copy()

    low_sorted = low_df.sort_values("close_time").reset_index(drop=True)
    if high_df.empty:
        out = low_sorted.copy()
        for col in high_cols:
            out[f"{prefix}{col}"] = np.nan
        return out

    keep_cols = ["close_time"] + [c for c in high_cols if c != "close_time"]
    high_sorted = high_df[keep_cols].sort_values("close_time").copy()
    rename_map = {c: f"{prefix}{c}" for c in high_cols if c != "close_time"}
    high_sorted = high_sorted.rename(columns=rename_map)
    high_sorted["htf_source_close_time"] = high_sorted["close_time"]

    merged = pd.merge_asof(
        low_sorted,
        high_sorted,
        on="close_time",
        direction="backward",
        allow_exact_matches=True,
    )
    return merged


def evaluate_symbol_eligibility(
    meta: UniverseSymbol,
    ohlcv_daily_or_latest: pd.DataFrame,
) -> tuple[bool, list[str]]:
    """Apply hard blacklist rules using raw_close and 20-day average dollar/CNY turnover."""
    if is_crypto_symbol(meta.symbol, meta.asset_class):
        return False, [f"BLACKLIST_CRYPTO: {meta.symbol}"]

    if ohlcv_daily_or_latest is None or ohlcv_daily_or_latest.empty:
        return False, ["DATA_PENDING: 无有效行情用于资格校验"]

    df = ohlcv_daily_or_latest.sort_values("timestamp")
    latest_raw_price = float(df["raw_close"].iloc[-1])
    tail20 = df.tail(20)
    avg_turnover_20d = float(tail20["amount"].mean()) if "amount" in tail20 else 0.0

    reasons = check_blacklist(
        {
            "market": meta.market,
            "symbol": meta.symbol,
            "name": meta.name,
            "asset_class": meta.asset_class,
            "entry_price": latest_raw_price,
            "avg_dollar_volume_20d": avg_turnover_20d,
            "is_otc": meta.is_otc,
        }
    )
    return len(reasons) == 0, reasons


def detect_gaps(df: pd.DataFrame, timeframe: str) -> tuple[list[dict[str, Any]], float]:
    """Detect missing/NaN bars or suspended zero-volume bars without interpolating them."""
    if df.empty:
        return [{"reason": "DATA_PENDING_EMPTY_SERIES"}], 1.0

    flags: list[dict[str, Any]] = []
    bad_rows = df[df["gap_flag"] != ""]
    for _, row in bad_rows.iterrows():
        flags.append(
            {
                "timestamp": str(row["timestamp"]),
                "symbol": str(row.get("symbol", "")),
                "flag": str(row["gap_flag"]),
            }
        )

    # Also detect unexpected large time jumps on intraday bars (e.g. > 3x bar interval during session)
    if timeframe != "1d" and len(df) > 1:
        expected_min = TIMEFRAME_MINUTES[timeframe]
        diffs = df["timestamp"].diff().dt.total_seconds().div(60.0)
        same_day = df["timestamp"].dt.date == df["timestamp"].shift(1).dt.date
        intraday_gaps = df[same_day & (diffs > expected_min * 2.5)]
        for idx, row in intraday_gaps.iterrows():
            # Allow CN lunch break (11:30 -> 13:00 = 90 min)
            if row["timestamp"].tzinfo is not None:
                local_t = row["timestamp"].tz_convert(CN_TZ)
                if local_t.hour == 13 and diffs.loc[idx] <= 105:
                    continue
            flags.append(
                {
                    "timestamp": str(row["timestamp"]),
                    "symbol": str(row.get("symbol", "")),
                    "flag": f"INTRADAY_GAP_{int(diffs.loc[idx])}M_DATA_PENDING",
                }
            )

    missing_rate = float(len(bad_rows) / len(df)) if len(df) > 0 else 1.0
    return flags, round(missing_rate, 6)


def fetch_us_yfinance(symbol: str, timeframe: str = "1d", period: str = "2y") -> tuple[pd.DataFrame, bool, str]:
    """Fetch real US OHLCV via yfinance. Returns (df, feed_stale, source_label)."""
    interval_map = {"5m": "5m", "15m": "15m", "1h": "60m", "1d": "1d"}
    if timeframe == "4h":
        # Fetch 1h and resample cleanly into closed 4h bars if needed
        yf_interval = "60m"
    elif timeframe in interval_map:
        yf_interval = interval_map[timeframe]
    else:
        raise ValueError(f"不支持的周期: {timeframe}")

    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        raw = ticker.history(period=period, interval=yf_interval, auto_adjust=False)
        if raw is None or raw.empty:
            return pd.DataFrame(), True, f"yfinance:{symbol}:empty"

        raw = raw.reset_index()
        ts_col = "Datetime" if "Datetime" in raw.columns else "Date"
        close_col = "Adj Close" if "Adj Close" in raw.columns else "Close"
        adj_ratio = (raw[close_col] / raw["Close"]).replace([np.inf, -np.inf], 1.0).fillna(1.0)
        df = pd.DataFrame(
            {
                "timestamp": raw[ts_col],
                "open": raw["Open"] * adj_ratio,
                "high": raw["High"] * adj_ratio,
                "low": raw["Low"] * adj_ratio,
                "close": raw[close_col],
                "raw_close": raw["Close"],
                "volume": raw["Volume"],
                "amount": raw["Close"] * raw["Volume"],
            }
        )
        std = standardize_ohlcv(df, market="US", timeframe=("1h" if timeframe == "4h" else timeframe), symbol=symbol)
        if timeframe in {"5m", "15m", "1h", "4h"}:
            std = filter_us_regular_session(std)
        if timeframe == "4h" and not std.empty:
            std = _resample_4h(std, market="US", symbol=symbol)
        return std, False, f"yfinance:{symbol}:{timeframe}"
    except Exception as exc:
        return pd.DataFrame(), True, f"yfinance:{symbol}:ERROR:{exc}"


def _cn_bare_code(symbol: str) -> str:
    return symbol.strip().upper().split(".")[0]


def _cn_tx_symbol(symbol: str) -> str:
    """Convert 688008.SH / 000001.SZ into Tencent prefix format (sh688008 / sz000001)."""
    upper = symbol.strip().upper()
    code = _cn_bare_code(upper)
    if upper.endswith(".SH") or code.startswith(("6", "5")):
        return f"sh{code}"
    if upper.endswith(".SZ") or code.startswith(("0", "3", "1")):
        return f"sz{code}"
    return f"bj{code}"


def _with_retry(fn, retries: int = 2, delay_sec: float = 0.8):
    """Execute upstream fetch with short exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(delay_sec * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def fetch_cn_delisted_registry(base_dir: Path | None = None) -> tuple[pd.DataFrame, Path | None, str]:
    """Fetch official SH & SZ delisted A-share registry to prevent survivorship bias blindspots."""
    try:
        import akshare as ak

        sh = _with_retry(lambda: ak.stock_info_sh_delist(), retries=1, delay_sec=0.5)
        sz = _with_retry(lambda: ak.stock_info_sz_delist(), retries=1, delay_sec=0.5)

        frames: list[pd.DataFrame] = []
        if sh is not None and not sh.empty:
            frames.append(
                pd.DataFrame(
                    {
                        "market": "CN",
                        "exchange": "SH",
                        "symbol": sh["公司代码"].astype(str).str.strip() + ".SH",
                        "name": sh["公司简称"].astype(str).str.strip(),
                        "listed_date": sh["上市日期"].astype(str),
                        "delisted_date": sh["暂停上市日期"].astype(str),
                    }
                )
            )
        if sz is not None and not sz.empty:
            frames.append(
                pd.DataFrame(
                    {
                        "market": "CN",
                        "exchange": "SZ",
                        "symbol": sz["证券代码"].astype(str).str.strip() + ".SZ",
                        "name": sz["证券简称"].astype(str).str.strip(),
                        "listed_date": sz["上市日期"].astype(str),
                        "delisted_date": sz["终止上市日期"].astype(str),
                    }
                )
            )
        if not frames:
            return pd.DataFrame(), None, "akshare_delist:empty"

        combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["symbol"])
        root = base_dir or ROOT_DIR
        out_dir = root / "data" / "universe"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "cn_delisted_registry.csv"
        combined.to_csv(out_path, index=False, encoding="utf-8")
        return combined, out_path, f"akshare_delist:total={len(combined)}"
    except Exception as exc:
        return pd.DataFrame(), None, f"akshare_delist:ERROR:{exc}"


def _build_geometric_qfq_frame(
    hfq_df: pd.DataFrame,
    raw_df: pd.DataFrame | None,
    ts_col: str,
    open_col: str,
    high_col: str,
    low_col: str,
    close_col: str,
    vol_col: str,
    amount_col: str,
    vol_multiplier: float,
) -> pd.DataFrame:
    """Construct strictly positive geometric forward-adjusted OHLCV from back-adjusted (hfq) data.

    Additive qfq on high-dividend CN stocks produces negative historical prices. Scaling positive
    hfq series by (latest_raw_close / latest_hfq_close) preserves exact total-return ratios and
    keeps every historical bar strictly positive while retaining raw_close for lot/floor checks.
    """
    hfq_close = pd.to_numeric(hfq_df[close_col], errors="coerce")
    has_raw = raw_df is not None and len(raw_df) == len(hfq_df)
    raw_close = pd.to_numeric(raw_df[close_col], errors="coerce") if has_raw else hfq_close

    last_hfq = float(hfq_close.iloc[-1])
    last_raw = float(raw_close.iloc[-1])
    scale = (last_raw / last_hfq) if (last_hfq > 0 and last_raw > 0) else 1.0

    vol = pd.to_numeric(hfq_df[vol_col], errors="coerce") * vol_multiplier
    amount = (
        pd.to_numeric(hfq_df[amount_col], errors="coerce")
        if amount_col in hfq_df.columns
        else raw_close * vol
    )
    return pd.DataFrame(
        {
            "timestamp": hfq_df[ts_col],
            "open": pd.to_numeric(hfq_df[open_col], errors="coerce") * scale,
            "high": pd.to_numeric(hfq_df[high_col], errors="coerce") * scale,
            "low": pd.to_numeric(hfq_df[low_col], errors="coerce") * scale,
            "close": hfq_close * scale,
            "raw_close": raw_close,
            "volume": vol,
            "amount": amount,
        }
    )


def fetch_cn_akshare(
    symbol: str,
    timeframe: str = "1d",
    start_date: str = "20230101",
    end_date: str = "20991231",
    asset_class: str = "",
) -> tuple[pd.DataFrame, bool, str]:
    """Fetch real CN A-share stock or ETF OHLCV via akshare with retry & Tencent 1d fallback.

    Daily bars use geometric forward-adjustment (scaled from hfq) to guarantee strictly positive
    prices on high-dividend stocks. Eastmoney lot volumes are multiplied by 100 to match shares.
    """
    code = _cn_bare_code(symbol)
    etf = is_cn_etf(symbol, asset_class)
    try:
        import akshare as ak

        if timeframe == "1d":
            em_err: Exception | None = None
            try:
                if etf:
                    hfq = _with_retry(
                        lambda: ak.fund_etf_hist_em(
                            symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="hfq"
                        )
                    )
                    raw = _with_retry(
                        lambda: ak.fund_etf_hist_em(
                            symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust=""
                        )
                    )
                else:
                    hist_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist")
                    hfq = _with_retry(
                        lambda: hist_fn(
                            symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="hfq"
                        )
                    )
                    raw = _with_retry(
                        lambda: hist_fn(
                            symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust=""
                        )
                    )
                if hfq is not None and not hfq.empty:
                    df = _build_geometric_qfq_frame(
                        hfq, raw, "日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额", 100.0
                    )
                    std = standardize_ohlcv(df, market="CN", timeframe="1d", symbol=symbol)
                    return std, False, f"akshare_em_geo:{symbol}:1d"
            except Exception as exc:
                em_err = exc

            # Fallback to Tencent daily history for stocks (no Eastmoney rate_limit)
            if not etf and hasattr(ak, "stock_zh_a_hist_tx"):
                tx_sym = _cn_tx_symbol(symbol)
                hfq_tx = _with_retry(
                    lambda: ak.stock_zh_a_hist_tx(
                        symbol=tx_sym, start_date=start_date, end_date=end_date, adjust="hfq"
                    ),
                    retries=1,
                )
                raw_tx = _with_retry(
                    lambda: ak.stock_zh_a_hist_tx(
                        symbol=tx_sym, start_date=start_date, end_date=end_date, adjust=""
                    ),
                    retries=1,
                )
                if hfq_tx is not None and not hfq_tx.empty:
                    df = _build_geometric_qfq_frame(
                        hfq_tx, raw_tx, "date", "open", "high", "low", "close", "volume", "amount", 1.0
                    )
                    std = standardize_ohlcv(df, market="CN", timeframe="1d", symbol=symbol)
                    return std, False, f"akshare_tx_fallback:{symbol}:1d"

            err_note = f":EM_ERR={em_err}" if em_err else ":empty"
            return pd.DataFrame(), True, f"akshare:{symbol}:1d{err_note}"

        # Intraday (5m, 15m, 1h, 4h via 60m)
        period_map = {"5m": "5", "15m": "15", "1h": "60", "4h": "60"}
        if timeframe not in period_map:
            raise ValueError(f"不支持的周期: {timeframe}")

        if etf:
            qfq = _with_retry(lambda: ak.fund_etf_hist_min_em(symbol=code, period=period_map[timeframe], adjust="qfq"))
        else:
            qfq = _with_retry(
                lambda: ak.stock_zh_a_hist_min_em(symbol=code, period=period_map[timeframe], adjust="qfq")
            )
        if qfq is None or qfq.empty:
            return pd.DataFrame(), True, f"akshare_min:{symbol}:empty"

        df = pd.DataFrame(
            {
                "timestamp": qfq["时间"],
                "open": qfq["开盘"],
                "high": qfq["最高"],
                "low": qfq["最低"],
                "close": qfq["收盘"],
                "raw_close": qfq["收盘"],
                "volume": pd.to_numeric(qfq["成交量"], errors="coerce") * 100.0,
                "amount": qfq["成交额"] if "成交额" in qfq.columns else qfq["收盘"] * qfq["成交量"] * 100.0,
            }
        )
        std = standardize_ohlcv(df, market="CN", timeframe=("1h" if timeframe == "4h" else timeframe), symbol=symbol)
        std = filter_cn_regular_session(std)
        if timeframe == "4h" and not std.empty:
            std = _resample_4h(std, market="CN", symbol=symbol)
        return std, False, f"akshare_em:{symbol}:{timeframe}"
    except Exception as exc:
        return pd.DataFrame(), True, f"akshare:{symbol}:ERROR:{exc}"


def _resample_4h(df_1h: pd.DataFrame, market: MarketType, symbol: str) -> pd.DataFrame:
    """Resample 1h bars to closed 4h bars per trading day without forward-filling gaps."""
    if df_1h.empty:
        return df_1h
    tz = _market_tz(market)
    work = df_1h.sort_values("close_time").copy()
    local_t = work["close_time"].dt.tz_convert(tz)
    work["trade_date"] = local_t.dt.date
    if market == "CN":
        # CN has 4 trading hours/day (09:30-11:30 & 13:00-15:00) -> 1 session bar or 2x2h;
        # For strict 4h alignment on CN, group by trade_date with exact final close_time 15:00
        work["bucket"] = work["trade_date"].astype(str) + "_4H"
    else:
        # US regular 09:30-16:00 -> bucket 1 (<=13:30) and bucket 2 (>13:30)
        hhmm = local_t.dt.hour * 100 + local_t.dt.minute
        session_half = np.where(hhmm <= 1330, "AM", "PM")
        work["bucket"] = work["trade_date"].astype(str) + "_" + session_half

    agg = (
        work.groupby("bucket", sort=False)
        .agg(
            timestamp=("close_time", "last"),
            close_time=("close_time", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            raw_close=("raw_close", "last"),
            volume=("volume", "sum"),
            amount=("amount", "sum"),
            is_suspended=("is_suspended", "all"),
        )
        .reset_index(drop=True)
    )
    agg["symbol"] = symbol.upper()
    agg["gap_flag"] = np.where(agg["is_suspended"], "ZERO_VOLUME_SUSPENDED", "")
    return agg


def build_clean_dataset(
    universe: list[UniverseSymbol],
    frames_by_symbol: dict[str, pd.DataFrame],
    market: MarketType,
    timeframe: str,
    source: str,
    feed_stale: bool = False,
) -> tuple[dict[str, pd.DataFrame], DataBatchMetadata]:
    """Run blacklist, delisted tracking, and gap audit across a candidate universe."""
    accepted: dict[str, pd.DataFrame] = {}
    excluded_reasons: dict[str, list[str]] = {}
    all_gap_flags: list[dict[str, Any]] = []
    delisted_included = 0
    missing_rates: list[float] = []
    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []

    for sym_meta in universe:
        df = frames_by_symbol.get(sym_meta.symbol, pd.DataFrame())
        ok, reasons = evaluate_symbol_eligibility(sym_meta, df)
        if not ok:
            excluded_reasons[sym_meta.symbol] = reasons
            continue

        gaps, miss_rate = detect_gaps(df, timeframe=timeframe)
        all_gap_flags.extend(gaps)
        missing_rates.append(miss_rate)
        accepted[sym_meta.symbol] = df
        if sym_meta.is_delisted:
            delisted_included += 1
        if not df.empty:
            starts.append(df["timestamp"].min())
            ends.append(df["timestamp"].max())

    metadata = DataBatchMetadata(
        source=source,
        fetched_at_utc8=now_utc8_iso(),
        market=market,
        timeframe=timeframe,
        universe_count=len(accepted),
        delisted_included=delisted_included,
        excluded_blacklist_count=len(excluded_reasons),
        excluded_reasons=excluded_reasons,
        gap_flags=all_gap_flags,
        feed_stale=feed_stale or (len(accepted) == 0),
        coverage_start=str(min(starts)) if starts else None,
        coverage_end=str(max(ends)) if ends else None,
        missing_rate=round(float(np.mean(missing_rates)), 6) if missing_rates else 1.0,
    )
    return accepted, metadata


def save_batch_to_cache(
    accepted: dict[str, pd.DataFrame],
    metadata: DataBatchMetadata,
    base_dir: Path | None = None,
) -> Path:
    """Persist standardized OHLCV CSVs and metadata JSON to data/."""
    root = base_dir or ROOT_DIR
    data_dir = root / "data" / "raw" / metadata.market.lower() / metadata.timeframe
    meta_dir = root / "data" / "metadata"
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    for symbol, df in accepted.items():
        safe_name = symbol.replace("/", "_").replace(":", "_")
        df.to_csv(data_dir / f"{safe_name}.csv", index=False, encoding="utf-8")

    meta_path = meta_dir / f"{metadata.market.lower()}_{metadata.timeframe}_latest.json"
    meta_path.write_text(json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path
