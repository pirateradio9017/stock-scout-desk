"""CN Realtime Engine 2.0: In-Memory Universe Cache, L1 2-Minute Live Pulse & L2 10-Minute Fast Radar.

Solves the 120s+ cold-scan bottleneck and stale four-quadrant cockpit:
- Keeps all ~1,025 CN daily OHLCV frames warm in RAM (~18MB) with precomputed rolling sums
  so full-universe BBI / MA50 breadth & regime score recompute in < 5ms from Tencent batch spots.
- L1 Live Pulse (~1.5-2.5s, auto every 2 min during CN trading hours):
  refreshes live 1,025 spots, real-time breadth & market climate score, projected full-day turnover,
  short-term sentiment thermometer, and live Eastmoney sector rotation.
- L2 Fast Intraday Opportunity Radar (~8-15s, auto every 10 min, 0 DeepSeek calls):
  two-stage funnel (vectorized/fast pre-screen across all 1,025 symbols -> full 6-playbook + 5-pillar
  conviction + CN event risk on top ~100 finalists in parallel), auto-evicting faded movers.
"""

from __future__ import annotations

import copy
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

APP_ROOT = Path(__file__).resolve().parents[1]
TZ_CN = timezone(timedelta(hours=8))

# Ensure quant-research-desk is importable
import sys

def _ensure_paths() -> None:
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))
    env_p = os.environ.get("QUANT_DESK_ROOT", "").strip()
    if env_p:
        qroot = Path(env_p).resolve()
    else:
        bundled = APP_ROOT / "quant-research-desk"
        qroot = bundled if (bundled / "advisor").is_dir() else (APP_ROOT.parent / "quant-research-desk")
    if str(qroot) not in sys.path:
        sys.path.insert(0, str(qroot))


_ensure_paths()

from advisor.advanced_signals import assess_market_regime  # noqa: E402
from backend.cn_l0_snapshot import (  # noqa: E402
    fetch_cn_l0_snapshot_and_thermometer,
    get_cached_cn_l0_thermometer,
)
from backend.strategy_pods import build_sector_rrg_map_from_frames  # noqa: E402
from advisor.data_loader import (  # noqa: E402
    CN_CLUSTER_FALLBACK_ETF,
    CN_CLUSTER_TO_ETF,
    LIVE_CACHE_DIR,
    _has_missing_weekdays,
    _merge_incremental,
    _overlay_cn_spot_bar,
    _read_live_cache,
    _read_local_ohlcv,
    fetch_cn_spot_batch,
    get_cn_universe_meta,
    get_last_cn_trading_day,
    is_market_live_intraday,
    load_macro_snapshot,
)
from backend.cn_market_intel import (  # noqa: E402
    _cn_elapsed_trading_minutes,
    _cn_expected_volume_share,
    fetch_cn_market_weather,
)
from backend.session_rotation import fetch_cn_session_rotation  # noqa: E402

REGIME_SHORT_CN: dict[str, str] = {
    "RISK_ON": "顺风进攻",
    "OFFENSE": "顺风进攻",
    "SELECTIVE": "震荡精选",
    "DEFENSIVE": "逆风防守",
}

CN_PULSE_INTERVAL_SEC = 120.0
CN_PULSE_TTL_SEC = 90.0
CN_RADAR_INTERVAL_SEC = 600.0
CN_CACHE_TAIL_BARS = 265


class CNUniverseWarmCache:
    """Thread-safe in-memory store for ~1,025 CN daily frames + instant BBI/MA50 breadth stats."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._warm_inflight = False
        self.frames: dict[str, pd.DataFrame] = {}
        self.meta_map: dict[str, dict[str, Any]] = {}
        self.base_stats: dict[str, dict[str, float | str]] = {}
        self.rrg_by_etf: dict[str, dict[str, Any]] = {}
        self.rrg_ts: float = 0.0
        self.loaded_trade_day: str = ""
        self.warmed_at: float = 0.0
        self.last_spot_map: dict[str, dict[str, Any]] = {}
        self.last_spot_ts: float = 0.0
        self.last_l0_thermometer: dict[str, Any] = {}
        self.last_l1_promotion_audit: dict[str, Any] = {}

    def is_warm(self, today_str: str | None = None) -> bool:
        with self._lock:
            if (not self.frames and not self.base_stats) or not self.meta_map:
                return False
            if today_str and self.loaded_trade_day != today_str:
                return False
            # Refresh disk cache at most once every 4 hours on the same trading day
            return (time.monotonic() - self.warmed_at) < 14400.0

    @staticmethod
    def _load_symbol_frame_from_disk(sym: str, info: dict[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame()
        p = info.get("csv_path")
        if p and Path(p).exists():
            try:
                df = _read_local_ohlcv(Path(p), "CN", sym)
            except Exception:
                df = pd.DataFrame()
        hot = _read_live_cache("CN", sym)
        if not hot.empty:
            df = _merge_incremental(df, hot, market="CN") if not df.empty else hot
        if not df.empty and len(df) > CN_CACHE_TAIL_BARS:
            df = df.tail(CN_CACHE_TAIL_BARS).reset_index(drop=True)
        return df

    @staticmethod
    def _has_disk_backing(sym: str, info: dict[str, Any]) -> bool:
        p = info.get("csv_path")
        if p and Path(p).exists():
            return True
        return (LIVE_CACHE_DIR / "CN" / f"{sym}.csv").is_file()

    @staticmethod
    def _is_pinned_frame_symbol(sym: str, info: dict[str, Any]) -> bool:
        if str(info.get("asset_class") or "").lower() == "etf":
            return True
        if sym in {"510300.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH", "510880.SH"}:
            return True
        return sym in set(CN_CLUSTER_TO_ETF.values()) or sym in set(CN_CLUSTER_FALLBACK_ETF.values())

    def hydrate_missing_disk_frames(self) -> int:
        """Reload disk-backed CN equity frames evicted during idle compaction prior to full rebalance."""
        with self._lock:
            missing_pairs = [
                (sym, dict(info))
                for sym, info in self.meta_map.items()
                if sym not in self.frames and isinstance(info, dict) and self._has_disk_backing(sym, info)
            ]
            today_td = self.loaded_trade_day
        if not missing_pairs:
            with self._lock:
                return len(self.frames)

        loaded_map: dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="cn_rehyd") as pool:
            for sym, df in pool.map(lambda pair: (pair[0], self._load_symbol_frame_from_disk(pair[0], pair[1])), missing_pairs):
                if not df.empty:
                    loaded_map[sym] = df
        with self._lock:
            for sym, df in loaded_map.items():
                if sym in self.meta_map and sym not in self.frames:
                    self.frames[sym] = df
                    if sym not in self.base_stats:
                        st = self._compute_symbol_base_stats(df, spot_date=today_td or None)
                        if st is not None:
                            self.base_stats[sym] = st
            return len(self.frames)

    @staticmethod
    def _compute_symbol_base_stats(df: pd.DataFrame, spot_date: str | None = None) -> dict[str, float | str] | None:
        """Precompute trailing sums excluding today's unclosed bar (if already present) for <5ms live BBI/MA50."""
        if df is None or len(df) < 55 or "close" not in df.columns:
            return None
        d_col = df["date_str"].astype(str).str[:10] if "date_str" in df.columns else None
        last_d = str(d_col.iloc[-1]) if d_col is not None and len(d_col) else ""
        # Base history strictly BEFORE today's date when spot_date matches last_d
        base_df = df.iloc[:-1] if (spot_date and last_d == spot_date and len(df) >= 56) else df
        closes = pd.to_numeric(base_df["close"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(closes) < 50:
            return None
        vols = (
            pd.to_numeric(base_df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "volume" in base_df.columns
            else np.zeros(len(closes), dtype=float)
        )
        highs = (
            pd.to_numeric(base_df["high"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "high" in base_df.columns
            else closes
        )
        prev_close = float(closes[-1])
        if not (math.isfinite(prev_close) and prev_close > 0):
            return None
        # Raw close factor in case CSV uses adjusted closes vs live raw spot
        raw_c_last = float(base_df["raw_close"].iloc[-1]) if "raw_close" in base_df.columns else prev_close
        adj_ratio = (prev_close / raw_c_last) if (raw_c_last > 0 and math.isfinite(raw_c_last)) else 1.0
        vol20 = float(np.mean(vols[-20:])) if len(vols) >= 20 else float(np.mean(vols))
        high20 = float(np.max(highs[-20:])) if len(highs) >= 20 else float(np.max(highs))
        high60 = float(np.max(highs[-60:])) if len(highs) >= 60 else float(np.max(highs))
        c5 = float(closes[-5]) if len(closes) >= 5 else prev_close
        return {
            "last_base_date": str(base_df["date_str"].iloc[-1])[:10] if "date_str" in base_df.columns else "",
            "prev_close": prev_close,
            "adj_ratio": adj_ratio,
            "sum2": float(np.sum(closes[-2:])),
            "sum5": float(np.sum(closes[-5:])),
            "sum11": float(np.sum(closes[-11:])),
            "sum23": float(np.sum(closes[-23:])),
            "sum49": float(np.sum(closes[-49:])),
            "ma20": float(np.mean(closes[-20:])),
            "vol20": vol20,
            "high20": high20,
            "high60": high60,
            "c5": c5,
        }

    def ensure_warm(self, *, force: bool = False) -> dict[str, Any]:
        """Load all CN local + hot-cache OHLCV frames into memory once (~14s) WITHOUT blocking readers during disk I/O."""
        now_cn = datetime.now(TZ_CN)
        today_td = get_last_cn_trading_day(now_cn.date()).isoformat()
        if not force and self.is_warm(today_td):
            with self._lock:
                return {
                    "loaded": len(self.frames),
                    "total": len(self.meta_map),
                    "trade_day": self.loaded_trade_day,
                    "from_cache": True,
                }

        with self._lock:
            if self._warm_inflight and not force:
                return {
                    "loaded": len(self.frames),
                    "total": len(self.meta_map),
                    "trade_day": self.loaded_trade_day,
                    "from_cache": False,
                    "warming": True,
                }
            self._warm_inflight = True

        try:
            t0 = time.monotonic()
            meta_map = get_cn_universe_meta(include_delisted=False, include_watchlist=True)

            def _load_one(pair: tuple[str, dict[str, Any]]) -> tuple[str, pd.DataFrame]:
                sym, info = pair
                df = pd.DataFrame()
                p = info.get("csv_path")
                if p and Path(p).exists():
                    try:
                        df = _read_local_ohlcv(Path(p), "CN", sym)
                    except Exception:
                        df = pd.DataFrame()
                hot = _read_live_cache("CN", sym)
                if not hot.empty:
                    df = _merge_incremental(df, hot, market="CN") if not df.empty else hot
                if not df.empty and len(df) > CN_CACHE_TAIL_BARS:
                    df = df.tail(CN_CACHE_TAIL_BARS).reset_index(drop=True)
                return sym, df

            frames: dict[str, pd.DataFrame] = {}
            items = list(meta_map.items())
            # Keep background warmup gentle (2 workers + tiny GIL yield) so live HTTP requests NEVER stall on Python GIL
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="cn_warm") as pool:
                for idx_w, (sym, df) in enumerate(pool.map(_load_one, items), 1):
                    if not df.empty:
                        frames[sym] = df
                    if idx_w % 40 == 0:
                        time.sleep(0.005)

            stats: dict[str, dict[str, float | str]] = {}
            for sym, df in frames.items():
                st = self._compute_symbol_base_stats(df, spot_date=today_td)
                if st is not None:
                    stats[sym] = st

            elapsed = round(time.monotonic() - t0, 2)
            with self._lock:
                self.frames = frames
                self.meta_map = meta_map
                self.base_stats = stats
                self.loaded_trade_day = today_td
                self.warmed_at = time.monotonic()
            return {
                "loaded": len(frames),
                "total": len(meta_map),
                "trade_day": today_td,
                "from_cache": False,
                "elapsed_sec": elapsed,
            }
        finally:
            with self._lock:
                self._warm_inflight = False

    def get_spot_map_snapshot(self) -> dict[str, dict[str, Any]]:
        """Thread-safe shallow snapshot of cached spot map."""
        with self._lock:
            return dict(self.last_spot_map)

    def fetch_fresh_spots(
        self,
        *,
        max_age_sec: float = 45.0,
        force: bool = False,
        allow_network: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Fetch live Tencent quotes for all ~1,025 CN symbols (~1.0-1.5s) with short anti-stampede cache."""
        if not allow_network:
            return self.get_spot_map_snapshot()
        self.ensure_warm()
        now_m = time.monotonic()
        with self._lock:
            if not force and self.last_spot_map and (now_m - self.last_spot_ts) < max_age_sec:
                return dict(self.last_spot_map)
            syms = list(self.meta_map.keys())
        spot_map = fetch_cn_spot_batch(syms, chunk_size=100, max_workers=6)
        if spot_map:
            with self._lock:
                self.last_spot_map = dict(spot_map)
                self.last_spot_ts = time.monotonic()
        return spot_map

    def compute_live_breadth(self, spot_map: dict[str, dict[str, Any]], bench_sym: str = "510300.SH") -> tuple[float, float, int]:
        """Compute exact real-time BBI and MA50 market breadth across all ~1,025 CN stocks in <5ms."""
        with self._lock:
            stats_snap = dict(self.base_stats)
        above_bbi = 0
        above_ma50 = 0
        total = 0
        for sym, st in stats_snap.items():
            if sym == bench_sym:
                continue
            sp = spot_map.get(sym)
            sp_px = float(sp.get("close") or sp.get("price") or 0.0) if sp else 0.0
            if sp_px > 0:
                px = sp_px * float(st["adj_ratio"])
            else:
                px = float(st["prev_close"])
            if not (math.isfinite(px) and px > 0):
                continue
            ma3 = (float(st["sum2"]) + px) / 3.0
            ma6 = (float(st["sum5"]) + px) / 6.0
            ma12 = (float(st["sum11"]) + px) / 12.0
            ma24 = (float(st["sum23"]) + px) / 24.0
            bbi = (ma3 + ma6 + ma12 + ma24) / 4.0
            ma50 = (float(st["sum49"]) + px) / 50.0
            total += 1
            if px >= bbi:
                above_bbi += 1
            if px >= ma50:
                above_ma50 += 1
        if total == 0:
            return 0.5, 0.5, 0
        return above_bbi / total, above_ma50 / total, total

    def get_overlaid_frame(self, sym: str, spot_map: dict[str, dict[str, Any]] | None = None) -> pd.DataFrame | None:
        """Return daily frame with live spot bar overlaid (on-demand disk fallback when equity frames are idle-compacted)."""
        with self._lock:
            df = self.frames.get(sym)
            meta_info = dict(self.meta_map.get(sym) or {}) if df is None and sym in self.meta_map else None
            fallback_sp = self.last_spot_map.get(sym) if spot_map is None else None
        if (df is None or df.empty) and meta_info:
            df = self._load_symbol_frame_from_disk(sym, meta_info)
        if df is None or df.empty:
            return None
        sp = spot_map.get(sym) if spot_map is not None else fallback_sp
        if sp:
            last_d = str(df["date_str"].iloc[-1])[:10] if "date_str" in df.columns else ""
            if not last_d or not _has_missing_weekdays(last_d, str(sp.get("date_str") or "")[:10]):
                try:
                    return _overlay_cn_spot_bar(df, sp, sym)
                except Exception:
                    return df
        return df

    def get_rrg_map(self, spot_map: dict[str, dict[str, Any]], *, max_age_sec: float = 300.0) -> dict[str, dict[str, Any]]:
        """Compute or return cached RRG quadrants for all CN proxy ETFs (<0.05s)."""
        now_m = time.monotonic()
        with self._lock:
            if self.rrg_by_etf and (now_m - self.rrg_ts) < max_age_sec:
                return dict(self.rrg_by_etf)
        bench_df = self.get_overlaid_frame("510300.SH", spot_map)
        if bench_df is None or bench_df.empty:
            return {}
        all_proxy_etfs = sorted(set(CN_CLUSTER_TO_ETF.values()) | set(CN_CLUSTER_FALLBACK_ETF.values()))
        overlaid_etf_frames: dict[str, pd.DataFrame] = {"510300.SH": bench_df}
        for etf_sym in all_proxy_etfs:
            if etf_sym == "510300.SH":
                continue
            ef = self.get_overlaid_frame(etf_sym, spot_map)
            if ef is not None and not ef.empty:
                overlaid_etf_frames[etf_sym] = ef
        rrg_map = build_sector_rrg_map_from_frames(overlaid_etf_frames, all_proxy_etfs, "510300.SH")
        with self._lock:
            self.rrg_by_etf = dict(rrg_map)
            self.rrg_ts = time.monotonic()
        return rrg_map

    def trim_transient_buffers(self, *, drop_spots: bool = False, compact_equity_frames: bool = False) -> int:
        """Trim excess OHLCV tail rows (>265 bars), stale spot maps, and optionally idle disk-backed equity DataFrames."""
        evicted = 0
        with self._lock:
            today_td = self.loaded_trade_day or None
            for sym_k, df_k in list(self.frames.items()):
                if not isinstance(df_k, pd.DataFrame) or df_k.empty:
                    continue
                if len(df_k) > CN_CACHE_TAIL_BARS:
                    df_k = df_k.tail(CN_CACHE_TAIL_BARS).reset_index(drop=True)
                    self.frames[sym_k] = df_k
                if sym_k not in self.base_stats:
                    st_k = self._compute_symbol_base_stats(df_k, spot_date=today_td)
                    if st_k is not None:
                        self.base_stats[sym_k] = st_k
                if compact_equity_frames:
                    info_k = self.meta_map.get(sym_k) or {}
                    if not self._is_pinned_frame_symbol(sym_k, info_k) and self._has_disk_backing(sym_k, info_k):
                        self.frames.pop(sym_k, None)
                        evicted += 1
            if drop_spots or (self.last_spot_map and (time.monotonic() - self.last_spot_ts) > 120.0):
                self.last_spot_map.clear()
        return evicted


_CN_CACHE = CNUniverseWarmCache()
_PULSE_LOCK = threading.RLock()
_LIVE_PULSE_MEM: tuple[float, dict[str, Any]] | None = None
_PULSE_IN_FLIGHT = False


def get_cn_universe_cache() -> CNUniverseWarmCache:
    return _CN_CACHE


def get_cached_cn_live_pulse(*, max_age_sec: float = 300.0) -> dict[str, Any] | None:
    with _PULSE_LOCK:
        if _LIVE_PULSE_MEM and (time.monotonic() - _LIVE_PULSE_MEM[0]) <= max_age_sec:
            return copy.deepcopy(_LIVE_PULSE_MEM[1])
    return None


def _sf_opt(val: Any) -> float | None:
    try:
        if val is None or isinstance(val, bool):
            return None
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _fmt_yi_cn(val: float) -> str:
    n = int(round(val))
    abs_n = abs(n)
    sign = "+" if n > 0 else ("-" if n < 0 else "")
    if abs_n >= 10000:
        return f"{sign}{abs_n / 10000:.2f}万亿"
    return f"{sign}{abs_n:,}亿"


def build_cn_tape_reasoning(
    *,
    regime: dict[str, Any] | None = None,
    cn_weather: dict[str, Any] | None = None,
    session_rotation: dict[str, Any] | None = None,
    national_team: dict[str, Any] | None = None,
    portfolio_allocation: dict[str, Any] | None = None,
    cn_dual_track: dict[str, Any] | None = None,
    risk_warnings: list[dict[str, Any]] | None = None,
    is_intraday: bool = False,
    updated_label: str = "",
) -> dict[str, Any]:
    """Synthesize a structured 3-part A-share causal tape-reading brief (zero LLM cost).

    Mirrors US Trading Desk's causal brief architecture (`headline`, `reasoning`, `next_gate`)
    by cross-checking 4 live A-share dimensions:
      1. Climate & breadth (regime score, BBI / MA50 breadth)
      2. Turnover & short-term sentiment (total/projected turnover, delta, ZT/DT, ZB rate, prev-ZT premium)
      3. National Team spot-vs-futures cross-check (20D/5D ETF flow vs CFFEX CITIC futures net-short delta)
      4. Live Eastmoney sector rotation & main capital flow + dual-track execution / red-team avoidance.
    If DeepSeek already produced structured `llm_tape_reasoning` for the current batch, blends
    DeepSeek's thesis with live intraday delta checks.
    """
    reg = regime if isinstance(regime, dict) else {}
    rdet = reg.get("details") if isinstance(reg.get("details"), dict) else {}
    cw = cn_weather if isinstance(cn_weather, dict) else {}
    sent = (cw.get("cn_sentiment") if isinstance(cw.get("cn_sentiment"), dict) else None) or (
        rdet.get("cn_sentiment") if isinstance(rdet.get("cn_sentiment"), dict) else {}
    )
    rot = session_rotation if isinstance(session_rotation, dict) else {}
    nt = national_team if isinstance(national_team, dict) else {}
    pa = portfolio_allocation if isinstance(portfolio_allocation, dict) else {}
    dual = cn_dual_track if isinstance(cn_dual_track, dict) else {}

    reg_code = str(reg.get("regime") or "").upper()
    reg_score = _sf_opt(reg.get("score"))
    bbi_pct = _sf_opt(rdet.get("breadth_above_bbi_pct"))
    ma50_pct = _sf_opt(rdet.get("breadth_above_ma50_pct"))

    # Turnover: prefer projected full-day when intraday
    is_turn_intraday = bool(cw.get("cn_turnover_is_intraday") if cw.get("cn_turnover_is_intraday") is not None else rdet.get("cn_turnover_is_intraday"))
    tot_yi = _sf_opt(cw.get("cn_total_turnover_yi")) or _sf_opt(rdet.get("cn_total_turnover_yi"))
    proj_yi = _sf_opt(cw.get("cn_projected_turnover_yi")) or _sf_opt(rdet.get("cn_projected_turnover_yi"))
    eff_yi = proj_yi if (is_turn_intraday and proj_yi is not None) else tot_yi
    delta_yi = (
        _sf_opt(cw.get("cn_projected_delta_yi"))
        if (is_turn_intraday and _sf_opt(cw.get("cn_projected_delta_yi")) is not None)
        else (_sf_opt(cw.get("cn_turnover_delta_yi")) if _sf_opt(cw.get("cn_turnover_delta_yi")) is not None else _sf_opt(rdet.get("cn_turnover_delta_yi")))
    )
    amt_ratio = _sf_opt(rdet.get("cn_amt_ratio"))

    sent_lv = str(sent.get("sentiment_level") or "").upper()
    zt_cnt = _sf_opt(sent.get("zt_count"))
    dt_cnt = _sf_opt(sent.get("dt_count"))
    zb_rate = _sf_opt(sent.get("zb_rate_pct"))
    prev_zt = _sf_opt(sent.get("prev_zt_avg_chg_pct"))

    # National Team signals (supports both compact summary & full overview)
    nt_kpis = nt.get("kpis") if isinstance(nt.get("kpis"), dict) else {}
    nt_tv = nt.get("tactical_verdict") if isinstance(nt.get("tactical_verdict"), dict) else {}
    nt_fc = nt.get("futures_crosscheck") if isinstance(nt.get("futures_crosscheck"), dict) else {}
    nt_avail = bool(nt.get("available"))
    nt_f20 = _sf_opt(nt.get("flow_20d_yi") if nt.get("flow_20d_yi") is not None else nt_kpis.get("flow_20d_yi"))
    nt_f5 = _sf_opt(nt.get("flow_5d_yi") if nt.get("flow_5d_yi") is not None else nt_kpis.get("flow_5d_yi"))
    nt_fut1 = _sf_opt(nt.get("citic_net_short_chg_1d") if nt.get("citic_net_short_chg_1d") is not None else nt_kpis.get("citic_net_short_chg_1d"))
    nt_fut5 = _sf_opt(nt.get("citic_net_short_chg_5d") if nt.get("citic_net_short_chg_5d") is not None else nt_kpis.get("citic_net_short_chg_5d"))
    nt_stance_code = str(nt.get("stance_code") or nt_tv.get("stance_code") or "").upper()
    nt_fc_code = str(nt_fc.get("code") or "").upper()
    nt_regime_code = str(nt.get("regime_code") or (nt.get("market_env") or {}).get("regime_code") or "").upper()

    # Eastmoney / session rotation leaders & laggards
    themes = rot.get("themes") if isinstance(rot.get("themes"), list) else []
    pulse_leads = rot.get("pulse_leaders") if isinstance(rot.get("pulse_leaders"), list) else []
    pulse_lags = rot.get("pulse_laggards") if isinstance(rot.get("pulse_laggards"), list) else []
    lead_src = pulse_leads if pulse_leads else [t for t in themes[:3] if isinstance(t, dict) and (_sf_opt(t.get("change")) or 0) > 0]
    lag_src = pulse_lags if pulse_lags else [t for t in reversed(themes[-3:]) if isinstance(t, dict) and (_sf_opt(t.get("change")) or 0) < 0]

    def _clean_tname(t: dict[str, Any]) -> str:
        return str(t.get("name") or "").replace("Ⅰ", "").replace("Ⅱ", "").replace("Ⅲ", "").strip()

    lead_names: list[str] = []
    lead_desc_parts: list[str] = []
    for t in lead_src:
        if not isinstance(t, dict):
            continue
        nm = _clean_tname(t)
        if not nm or nm in lead_names:
            continue
        lead_names.append(nm)
        chg = _sf_opt(t.get("change"))
        inflow = _sf_opt(t.get("net_inflow_yi"))
        part = f"「{nm}」"
        if chg is not None:
            part += f"{chg:+.1f}%"
        if inflow is not None and abs(inflow) >= 2.0:
            part += f"(主力{inflow:+.1f}亿)"
        lead_desc_parts.append(part)
        if len(lead_names) >= 2:
            break

    lag_names: list[str] = []
    for t in lag_src:
        if not isinstance(t, dict):
            continue
        nm = _clean_tname(t)
        if nm and nm not in lag_names and nm not in lead_names:
            lag_names.append(nm)
        if len(lag_names) >= 2:
            break

    # State classifications
    is_defensive = reg_code == "DEFENSIVE" or (reg_score is not None and reg_score < 35)
    is_offense = reg_code in {"RISK_ON", "OFFENSE"} or (reg_score is not None and reg_score >= 65)
    is_shrink = (delta_yi is not None and delta_yi <= -1200) or (amt_ratio is not None and amt_ratio < 0.85) or (eff_yi is not None and eff_yi < 16500)
    is_expand = (delta_yi is not None and delta_yi >= 1200) or (amt_ratio is not None and amt_ratio >= 1.12)
    is_freeze = sent_lv in {"FREEZE", "COLD"} or (zb_rate is not None and zb_rate >= 30.0) or (dt_cnt is not None and dt_cnt >= 25)
    nt_big_support = nt_avail and nt_f20 is not None and nt_f20 >= 300
    nt_distributing = nt_avail and nt_f20 is not None and nt_f20 <= -200
    nt_hedge_trap = nt_avail and (
        nt_stance_code == "DEFENSIVE_WAIT"
        or nt_fc_code == "HEDGE_DIVERGENCE"
        or (nt_fut1 is not None and nt_fut1 >= 1200)
    )
    nt_resonance_bull = nt_avail and (
        nt_stance_code in {"RIGHT_SIDE_ADD", "SCALE_IN_LONG"}
        or nt_fc_code == "RESONANCE_BULL"
        or (nt_big_support and nt_fut5 is not None and nt_fut5 <= -1000)
    )

    turn_word = "预计全天" if is_turn_intraday else "两市"
    turn_str = f"{eff_yi / 10000:.2f}万亿" if eff_yi is not None else ""
    delta_str = ""
    if delta_yi is not None:
        if delta_yi <= -50:
            delta_str = f"缩量 {_fmt_yi_cn(abs(delta_yi)).lstrip('+')}"
        elif delta_yi >= 50:
            delta_str = f"放量 {_fmt_yi_cn(delta_yi)}"

    # 1) Stance badge + Headline (core market contradiction / synthesis)
    if nt_big_support and nt_hedge_trap and (is_defensive or is_shrink):
        stance_badge, stance_tone = "托底背离 · 防守控仓", "terra" if is_defensive else "ochre"
        vol_bit = f"{turn_word}{delta_str or f'萎缩至{turn_str}'}" if (delta_str or turn_str) else "量能偏弱"
        fut_bit = f"中信期指加空 {int(round(nt_fut1)):+d} 手" if nt_fut1 is not None and nt_fut1 > 0 else "期指对冲偏空"
        headline = f"国家队 20 日托底 {_fmt_yi_cn(nt_f20)} 封住权重下沿，但{vol_bit}且{fut_bit}，权重护盘与短线接力明显背离"
    elif nt_distributing:
        stance_badge, stance_tone = "宽基派发 · 严控回撤", "terra"
        headline = f"宽基近 20 日净赎回 {_fmt_yi_cn(nt_f20)}" + (f"叠加{turn_word}{delta_str}" if delta_str else "") + "，防权重借反弹兑现，仓位转入防守"
    elif nt_big_support and is_defensive:
        stance_badge, stance_tone = "重锤托底 · 左侧磨底", "ochre"
        bbi_bit = f"全市场仅 {bbi_pct:.0f}% 站上 BBI" if bbi_pct is not None else "赚钱效应偏弱"
        headline = f"国家队 20 日净申 {_fmt_yi_cn(nt_f20)} 托住指数底，但{bbi_bit}" + (f"、{turn_word}{delta_str or turn_str}" if (delta_str or turn_str) else "") + "，右侧火候未熟"
    elif is_offense and (is_expand or nt_resonance_bull):
        stance_badge, stance_tone = "量价共振 · 顺势主攻", "sage"
        lead_bit = f"领涨主线{'、'.join(lead_desc_parts[:2])}" if lead_desc_parts else "核心主线"
        headline = f"{turn_word}{delta_str or turn_str}叠加 BBI 广度走强至 {bbi_pct:.0f}%，{lead_bit}与资金形成右侧共振" if bbi_pct is not None else f"{turn_word}{delta_str or turn_str}，{lead_bit}放量主升"
    elif is_defensive:
        stance_badge, stance_tone = "缩量冰点 · 严禁追高" if is_shrink else "逆风防守 · 轻仓避险", "terra"
        bbi_bit = f"BBI 广度仅 {bbi_pct:.0f}%" if bbi_pct is not None else "大盘广度走弱"
        vol_bit = f"{turn_word}成交 {turn_str}（{delta_str}）" if (turn_str and delta_str) else (f"{turn_word}{delta_str or turn_str}" if (delta_str or turn_str) else "场内缩量")
        headline = f"{vol_bit}且{bbi_bit}，场内缺乏增量承接，冻结追高、以防守底仓应对"
    else:
        stance_badge, stance_tone = "震荡分化 · 精选低吸", "ochre" if is_shrink else "sage"
        lead_bit = f"资金向{'、'.join(lead_desc_parts[:2])}结构性抱团" if lead_desc_parts else "板块快速轮动"
        headline = f"市场处于震荡分化（BBI 广度 {bbi_pct:.0f}% · {turn_word}{turn_str or '常态量能'}），{lead_bit}" if bbi_pct is not None else f"市场震荡分化，{lead_bit}，节奏上只买回踩不追脉冲"

    # 2) Causal reasoning: (A) Why capital is moving / signal authenticity + (B) Execution stance & avoidance
    reason_sents: list[str] = []
    if lead_desc_parts:
        lead_join = "、".join(lead_desc_parts)
        if is_defensive or is_shrink or is_freeze:
            sent_proof_bits: list[str] = []
            if zb_rate is not None:
                sent_proof_bits.append(f"炸板率 {zb_rate:.0f}%")
            if zt_cnt is not None and dt_cnt is not None:
                sent_proof_bits.append(f"涨跌停 {int(zt_cnt)}/{int(dt_cnt)}")
            if prev_zt is not None:
                sent_proof_bits.append(f"昨涨停 {prev_zt:+.1f}%")
            proof_txt = f"（{'、'.join(sent_proof_bits)}）" if sent_proof_bits else ""
            reason_sents.append(
                f"资金真伪拆解：盘面虽有 {lead_join} 领涨，但在{turn_word}{turn_str or '缩量'}{proof_txt}环境下更偏向存量超跌切换而非增量主升，追高次日兑现风险极高。"
            )
        else:
            lag_bit = f"，同时资金撤离「{'/'.join(lag_names)}」" if lag_names else ""
            pzt_bit = f"、昨涨停溢价 {prev_zt:+.1f}%" if prev_zt is not None else ""
            reason_sents.append(
                f"资金站队明确：增量资金集中攻打 {lead_join}{lag_bit}{pzt_bit}，领涨主线具备持续承接基础。"
            )
    else:
        if is_defensive or is_freeze:
            reason_sents.append(
                f"盘面因果：全市场广度偏弱"
                + (f"（BBI {bbi_pct:.0f}% / MA50 {ma50_pct:.0f}%）" if bbi_pct is not None and ma50_pct is not None else "")
                + (f"叠加炸板率 {zb_rate:.0f}%，" if zb_rate is not None else "，")
                + "短线接力容错率低，切忌在缩量反抽中重仓接力。"
            )

    # Execution & red-team guidance
    alloc_pct = _sf_opt(pa.get("allocated_pct"))
    target_pct = _sf_opt(pa.get("target_portfolio_pct"))
    track_mode = str(dual.get("mode") or rdet.get("cn_track_mode") or "").upper()
    pos_clause = (
        f"总仓严控 {alloc_pct:.1f}%（上限 {target_pct:.0f}%、现金留足 {max(0, round(100 - alloc_pct))}%）"
        if (alloc_pct is not None and target_pct is not None)
        else (f"仓位控制在 ≤{target_pct:.0f}%" if target_pct is not None else "轻仓控节奏")
    )
    is_crowded = bool(sent.get("sentiment_crowded") or sent_lv == "OVERHEAT" or rdet.get("cn_sentiment_crowded"))
    if track_mode in {"DEFENSIVE_SHELTER", "DEFENSE_TRACK"} or is_defensive:
        exec_core = f"应对纪律：{pos_clause}，优先红利、国债、黄金防守底仓，只做核心标的回踩低吸、严禁追突破。"
    elif is_crowded:
        crowd_rsn = str(sent.get("sentiment_crowded_reason") or "L0全市场情绪/主线拥挤度过热").strip()
        exec_core = f"应对纪律：{pos_clause}，{crowd_rsn}已触发过热冻结门控（暂停追涨豁免），仅限买区内回踩低吸。"
    elif is_offense:
        exec_core = f"应对纪律：{pos_clause}，聚焦未拥挤领涨主线与机构承接龙头，回踩买区介入、破止损果断执行。"
    else:
        exec_core = f"应对纪律：{pos_clause}，围绕景气与现金流优质标的做结构性低吸，避开高位筹码松动题材。"

    # Preserve red-team avoidance insight from DeepSeek pm_brief or risk_warnings if concrete
    raw_pm_brief = str(pa.get("pm_brief") or "").strip()
    avoid_clause = ""
    if "排雷重点" in raw_pm_brief:
        avoid_part = raw_pm_brief.split("排雷重点", 1)[1].lstrip("：: ").strip()
        if avoid_part:
            avoid_clause = f"排雷重点：{avoid_part}"
    elif isinstance(risk_warnings, list) and risk_warnings:
        rw_names = [str(w.get("name") or w.get("symbol") or "").strip() for w in risk_warnings[:3] if isinstance(w, dict)]
        rw_names = [x for x in rw_names if x]
        if rw_names:
            avoid_clause = f"规避风险池（{'、'.join(rw_names)}等）与业绩预减/高拥挤接刀。"

    if avoid_clause:
        exec_core = exec_core.rstrip("。") + "；" + avoid_clause
    reason_sents.append(exec_core)
    reasoning = "\n".join(reason_sents)

    # 3) Next Gate (verifiable trigger conditions for regime switch)
    gates: list[str] = []
    if is_defensive or is_shrink or nt_hedge_trap:
        if eff_yi is not None and eff_yi < 18000:
            gates.append("两市放量回升至 ≥1.8 万亿")
        elif is_shrink:
            gates.append("两市停止缩量并较上日放量")
        if nt_hedge_trap:
            gates.append("中信期指止增转减空（特别是 IM/IC）")
        if bbi_pct is not None and bbi_pct < 45:
            gates.append("BBI 广度修复至 >45%")
        if zb_rate is not None and zb_rate >= 25:
            gates.append("炸板率回落至 <25% 且昨涨停维持正溢价")
        if not gates:
            gates.append("两市放量企稳且主线连续 2 日净流入")
        next_gate = "进攻重启条件：" + "；".join(f"①②③④"[i] + " " + g for i, g in enumerate(gates[:3])) + "，再逐步抬高进攻仓。"
    else:
        gates.append("两市若缩量跌破 1.6 万亿或炸板率飙升 >32%")
        gates.append("全市场 BBI 广度跌破 48%")
        if nt_avail:
            gates.append("宽基 ETF 转大额净赎回或期指大幅加空")
        next_gate = "防守警戒线：" + "；".join(f"①②③"[i] + " " + g for i, g in enumerate(gates[:3])) + "，触发即主动降仓锁利。"

    # Blend LLM structured tape reasoning if present on official benchmark
    llm_tr = pa.get("llm_tape_reasoning") if isinstance(pa.get("llm_tape_reasoning"), dict) else None
    mode = "LIVE_CAUSAL" if is_intraday else "BENCHMARK_CAUSAL"
    source_label = "盘面因果推演 · 实时联动" if is_intraday else "盘面因果推演"
    live_delta_note = ""
    if llm_tr and llm_tr.get("headline") and llm_tr.get("reasoning"):
        mode = "LLM_PLUS_LIVE"
        source_label = "买方合议 · 因果推演"
        if is_intraday:
            # Keep DeepSeek's benchmark thesis and attach live intraday delta readout if volume/regime shifted
            live_delta_note = headline
            headline = str(llm_tr["headline"]).strip()
            reasoning = str(llm_tr["reasoning"]).strip()
            if llm_tr.get("next_gate"):
                next_gate = str(llm_tr["next_gate"]).strip()
        else:
            headline = str(llm_tr["headline"]).strip()
            reasoning = str(llm_tr["reasoning"]).strip()
            if llm_tr.get("next_gate"):
                next_gate = str(llm_tr["next_gate"]).strip()

    return {
        "available": True,
        "mode": mode,
        "source_label": source_label,
        "stance_badge": stance_badge,
        "stance_tone": stance_tone,
        "headline": headline,
        "reasoning": reasoning,
        "next_gate": next_gate,
        "live_delta_note": live_delta_note,
        "updated_label": updated_label,
    }


def refresh_cn_live_pulse(
    *,
    force: bool = False,
    now_utc: datetime | None = None,
    block_for_warm: bool = False,
    allow_network: bool = True,
    include_national_team: bool = True,
) -> dict[str, Any]:
    """L1 Fast Market Pulse (~1.5-2.5s): live breadth/regime + turnover projection + sentiment + sector rotation."""
    global _LIVE_PULSE_MEM
    if not allow_network:
        return get_cached_cn_live_pulse() or {}

    now_m = time.monotonic()
    with _PULSE_LOCK:
        if not force and _LIVE_PULSE_MEM and (now_m - _LIVE_PULSE_MEM[0]) < CN_PULSE_TTL_SEC:
            return copy.deepcopy(_LIVE_PULSE_MEM[1])
        # Even with force=True, enforce a 6s anti-stampede floor
        if force and _LIVE_PULSE_MEM and (now_m - _LIVE_PULSE_MEM[0]) < 6.0:
            return copy.deepcopy(_LIVE_PULSE_MEM[1])

    t0 = time.monotonic()
    cur_utc = now_utc or datetime.now(timezone.utc)
    now_cn = cur_utc.astimezone(TZ_CN)
    sess_info = is_market_live_intraday("CN", now_utc=cur_utc)

    # Never block an interactive HTTP request for a 14s cold disk warmup (protects Cloudflare 25s edge timeout!)
    today_td = get_last_cn_trading_day(now_cn.date()).isoformat()
    cache_ready = _CN_CACHE.is_warm(today_td)
    if cache_ready:
        warm_info = _CN_CACHE.ensure_warm(force=False)
    elif block_for_warm:
        warm_info = _CN_CACHE.ensure_warm(force=False)
        cache_ready = True
    else:
        warm_info = {"loaded": 0, "warming": True}
        threading.Thread(
            target=lambda: _CN_CACHE.ensure_warm(force=False),
            name="CNLazyWarmup",
            daemon=True,
        ).start()

    # Parallelize Tencent 1,025-spot batch (when warm) + CN weather (turnover/sentiment) + Eastmoney rotation
    # Use shutdown(wait=False) so a slow upstream feed NEVER blocks interactive HTTP past timeout!
    spot_map: dict[str, dict[str, Any]] = {}
    cn_weather: dict[str, Any] = {}
    session_rot: dict[str, Any] | None = None
    l0_thermometer: dict[str, Any] = {}

    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cn_l1_pulse")
    try:
        f_spot = (
            pool.submit(_CN_CACHE.fetch_fresh_spots, max_age_sec=15.0 if force else 45.0, force=force)
            if cache_ready
            else None
        )
        f_weather = pool.submit(fetch_cn_market_weather, force=force)
        f_rot = pool.submit(fetch_cn_session_rotation, force=force)
        f_l0 = pool.submit(
            fetch_cn_l0_snapshot_and_thermometer,
            force=False,
            allow_network=True,
            timeout_sec=7.0,
        )
        if f_spot is not None:
            try:
                spot_map = f_spot.result(timeout=6.0) or {}
            except Exception:
                spot_map = {}
        try:
            cn_weather = f_weather.result(timeout=8.0) or {}
        except Exception:
            cn_weather = {}
        try:
            session_rot = f_rot.result(timeout=6.0)
        except Exception:
            session_rot = None
        try:
            l0_got = f_l0.result(timeout=7.2)
            l0_thermometer = dict(l0_got[0]) if isinstance(l0_got, tuple) and isinstance(l0_got[0], dict) else {}
        except Exception:
            l0_thermometer = get_cached_cn_l0_thermometer() or {}
    finally:
        pool.shutdown(wait=False, cancel_futures=False)

    if l0_thermometer.get("available"):
        base_sent = dict(cn_weather.get("cn_sentiment") or {}) if isinstance(cn_weather.get("cn_sentiment"), dict) else {}
        merged_sent = {
            **base_sent,
            **{k: v for k, v in l0_thermometer.items() if k != "sector_crowding_map" and v is not None},
        }
        if base_sent.get("prev_zt_avg_chg_pct") is not None:
            merged_sent["prev_zt_avg_chg_pct"] = base_sent["prev_zt_avg_chg_pct"]
        if base_sent.get("prev_zt_count") is not None:
            merged_sent["prev_zt_count"] = base_sent["prev_zt_count"]
        if base_sent.get("max_board_height") is not None:
            merged_sent["max_board_height"] = base_sent["max_board_height"]
        cn_weather = dict(cn_weather)
        cn_weather["available"] = True
        cn_weather["cn_sentiment"] = merged_sent
        if cn_weather.get("cn_total_turnover_yi") is None and l0_thermometer.get("total_turnover_yi"):
            cn_weather["cn_total_turnover_yi"] = l0_thermometer["total_turnover_yi"]
        with _CN_CACHE._lock:
            _CN_CACHE.last_l0_thermometer = dict(l0_thermometer)

    # Compute live real-time breadth & market climate score across all ~1,025 symbols (<5ms when warm!)
    b_bbi, b_ma50, breadth_n = _CN_CACHE.compute_live_breadth(spot_map, bench_sym="510300.SH") if (cache_ready and spot_map) else (0.5, 0.5, 0)
    bench_df = _CN_CACHE.get_overlaid_frame("510300.SH", spot_map) if cache_ready else None

    # Build minimal style + bond/gold frames dict for load_macro_snapshot (includes 511010.SH for cn_bond_gold_risk_off!)
    macro_frames: dict[str, pd.DataFrame] = {}
    for k_sym in ("510300.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH", "510880.SH", "511010.SH", "511090.SH", "518880.SH"):
        fdf = _CN_CACHE.get_overlaid_frame(k_sym, spot_map)
        if fdf is not None and not fdf.empty:
            macro_frames[k_sym] = fdf

    try:
        macro_info = load_macro_snapshot("CN", macro_frames, live=False)
    except Exception:
        macro_info = {}

    if cn_weather.get("available"):
        for wk in (
            "cn_total_turnover_yi",
            "cn_prev_trade_date",
            "cn_prev_turnover_yi",
            "cn_turnover_delta_yi",
            "cn_turnover_delta_pct",
            "cn_turnover_is_intraday",
            "cn_turnover_elapsed_min",
            "cn_projected_turnover_yi",
            "cn_projected_delta_yi",
            "cn_projected_delta_pct",
            "cn_sentiment",
            "cn_margin",
        ):
            if cn_weather.get(wk) is not None:
                macro_info[wk] = cn_weather[wk]
        # Feed projected/actual turnover ratio into cn_amt_ratio so assess_market_regime applies the +-14pt turnover factor!
        eff_turn = (
            cn_weather.get("cn_projected_turnover_yi")
            if (cn_weather.get("cn_turnover_is_intraday") and cn_weather.get("cn_projected_turnover_yi"))
            else cn_weather.get("cn_total_turnover_yi")
        )
        if eff_turn is not None:
            macro_info["cn_effective_turnover_yi"] = eff_turn
            prev_turn = cn_weather.get("cn_prev_turnover_yi")
            if prev_turn and float(prev_turn) > 0 and macro_info.get("cn_amt_ratio") is None:
                macro_info["cn_amt_ratio"] = round(float(eff_turn) / float(prev_turn), 3)

    regime_live: dict[str, Any] = {}
    if bench_df is not None and len(bench_df) >= 60:
        try:
            regime_live = assess_market_regime("CN", bench_df, b_bbi, b_ma50, macro_info=macro_info)
            regime_live["short_cn"] = REGIME_SHORT_CN.get(str(regime_live.get("regime") or ""), str(regime_live.get("regime") or ""))
            # Ensure details carry the live projected turnover keys
            rdet = regime_live.setdefault("details", {})
            for wk in (
                "cn_total_turnover_yi",
                "cn_prev_trade_date",
                "cn_prev_turnover_yi",
                "cn_turnover_delta_yi",
                "cn_turnover_delta_pct",
                "cn_turnover_is_intraday",
                "cn_turnover_elapsed_min",
                "cn_projected_turnover_yi",
                "cn_projected_delta_yi",
                "cn_projected_delta_pct",
                "cn_sentiment",
            ):
                if cn_weather.get(wk) is not None:
                    rdet[wk] = cn_weather[wk]
            sent_live = cn_weather.get("cn_sentiment") if isinstance(cn_weather.get("cn_sentiment"), dict) else {}
            if sent_live.get("sentiment_crowded") is not None:
                rdet["cn_sentiment_crowded"] = bool(sent_live.get("sentiment_crowded"))
        except Exception:
            regime_live = {}

    # Synthesize live A-share causal tape reasoning (zero network / zero LLM cost)
    cn_tape_reasoning: dict[str, Any] | None = None
    try:
        from backend.cn_national_team import load_cached_national_team_overview

        nt_cached = load_cached_national_team_overview() if include_national_team else None
        cn_tape_reasoning = build_cn_tape_reasoning(
            regime=regime_live if regime_live else None,
            cn_weather=cn_weather if cn_weather.get("available") else None,
            session_rotation=session_rot if (isinstance(session_rot, dict) and session_rot.get("active")) else None,
            national_team=nt_cached if isinstance(nt_cached, dict) and nt_cached.get("available") else None,
            is_intraday=bool(sess_info["is_intraday"]),
            updated_label=f"实时 {now_cn.strftime('%H:%M')}",
        )
    except Exception:
        cn_tape_reasoning = None

    elapsed_sec = round(time.monotonic() - t0, 2)
    pulse = {
        "ok": True,
        "market": "CN",
        "updated_at": now_cn.strftime("%Y-%m-%d %H:%M:%S UTC+8"),
        "updated_hhmmss": now_cn.strftime("%H:%M:%S"),
        "updated_epoch": round(time.time(), 1),
        "elapsed_sec": elapsed_sec,
        "session": sess_info["session"],
        "session_label": sess_info["label_cn"],
        "is_intraday": bool(sess_info["is_intraday"]),
        "breadth_count": breadth_n,
        "spot_count": len(spot_map),
        "universe_loaded": warm_info.get("loaded", 0),
        "pulse_interval_sec": int(CN_PULSE_INTERVAL_SEC),
        "radar_interval_sec": int(CN_RADAR_INTERVAL_SEC),
        "regime": regime_live if regime_live else None,
        "cn_weather": cn_weather if cn_weather.get("available") else None,
        "cn_l0_thermometer": l0_thermometer if l0_thermometer.get("available") else None,
        "session_rotation": session_rot if (isinstance(session_rot, dict) and session_rot.get("active")) else None,
        "cn_tape_reasoning": cn_tape_reasoning,
    }

    with _PULSE_LOCK:
        _LIVE_PULSE_MEM = (time.monotonic(), copy.deepcopy(pulse))
    return pulse


def select_fast_cn_radar_candidates(
    spot_map: dict[str, dict[str, Any]],
    *,
    exclude_symbols: set[str] | None = None,
    must_include: set[str] | None = None,
    session_rotation: dict[str, Any] | None = None,
    max_candidates: int = 96,
    now_cn: datetime | None = None,
) -> list[str]:
    """Stage-A vectorized/fast pre-filter across all ~1,025 CN symbols (<0.15s) to feed Stage-B institutional eval."""
    excl = {s.upper() for s in (exclude_symbols or set())}
    must = {s.upper() for s in (must_include or set())}
    cur_cn = now_cn or datetime.now(TZ_CN)
    elapsed_min = _cn_elapsed_trading_minutes(cur_cn)
    vol_share = max(0.08, _cn_expected_volume_share(elapsed_min)) if elapsed_min >= 5.0 else 1.0

    # Include hot-board leaders from live Eastmoney rotation if present
    rot_syms: set[str] = set()
    if isinstance(session_rotation, dict) and session_rotation.get("active"):
        for th in (session_rotation.get("themes") or [])[:5]:
            for mem in (th.get("members") or [])[:4]:
                ms = str(mem.get("sym") or "").upper()
                if ms:
                    rot_syms.add(ms)

    bench_sp = spot_map.get("510300.SH") or {}
    bench_c = float(bench_sp.get("close") or bench_sp.get("price") or 0.0)
    bench_pc = float(bench_sp.get("prev_close") or 0.0)
    bench_chg = (
        float(bench_sp["chg_pct"])
        if bench_sp.get("chg_pct") is not None
        else ((bench_c / bench_pc - 1.0) * 100.0 if (bench_c > 0 and bench_pc > 0) else 0.0)
    )

    with _CN_CACHE._lock:
        meta_map = dict(_CN_CACHE.meta_map)
        stats_map = dict(_CN_CACHE.base_stats)

    scored: list[tuple[float, str]] = []
    for sym, st in stats_map.items():
        if sym == "510300.SH" or sym in excl:
            continue
        meta = meta_map.get(sym, {})
        if meta.get("leveraged", False):
            continue
        sp = spot_map.get(sym)
        raw_px = float(sp.get("close") or sp.get("price") or 0.0) if sp else 0.0
        if not sp or raw_px <= 0:
            continue
        sp_pc = float(sp.get("prev_close") or 0.0)
        chg = (
            float(sp["chg_pct"])
            if sp.get("chg_pct") is not None
            else ((raw_px / sp_pc - 1.0) * 100.0 if sp_pc > 0 else 0.0)
        )
        vol = float(sp.get("volume") or 0.0)
        amt = float(sp.get("amount") or 0.0)
        is_etf = str(meta.get("asset_class") or "equity").lower() == "etf"
        is_20cm = sym.startswith(("300", "301", "688", "689"))

        # Hard intraday pre-filter (eliminates dead/suspended/plunging/already-chased stocks immediately)
        if vol <= 0:
            continue
        if chg <= -3.3:
            continue
        chase_cap = 4.0 if is_etf else (9.2 if is_20cm else 5.4)
        if chg >= chase_cap:
            continue
        # Liquidity guard for equities (projected full-day turnover >= 1.5亿 CNY)
        if not is_etf and amt > 0 and (amt / vol_share) < 1.2e8:
            continue

        px = raw_px * float(st["adj_ratio"])
        ma3 = (float(st["sum2"]) + px) / 3.0
        ma6 = (float(st["sum5"]) + px) / 6.0
        ma12 = (float(st["sum11"]) + px) / 12.0
        ma24 = (float(st["sum23"]) + px) / 24.0
        bbi = (ma3 + ma6 + ma12 + ma24) / 4.0
        ma50 = (float(st["sum49"]) + px) / 50.0
        ma20 = float(st["ma20"])
        vol20 = max(1.0, float(st["vol20"]))
        proj_vol_ratio = (vol / vol_share) / vol20
        rel_str = chg - bench_chg

        # Fast composite momentum + structure + liquidity score
        fast_score = 0.0
        if px >= bbi:
            fast_score += 22.0
        else:
            # Allow close-to-BBI pullback/ignition candidates, drop deep broken stocks
            if px < bbi * 0.96:
                continue
        if px >= ma50:
            fast_score += 12.0
        if px >= ma20:
            fast_score += 8.0
        # Reward healthy intraday strength without chasing (+0.5% ~ +4.5% sweet spot)
        if 0.4 <= chg <= 4.5:
            fast_score += 14.0 + min(10.0, rel_str * 3.0)
        elif rel_str > 0.5:
            fast_score += 8.0 + min(8.0, rel_str * 2.5)
        # Reward real volume expansion (1.2x ~ 3.5x projected daily volume)
        if 1.15 <= proj_vol_ratio <= 4.0:
            fast_score += min(16.0, (proj_vol_ratio - 1.0) * 8.0)
        elif proj_vol_ratio > 4.0:
            fast_score += 6.0  # Extreme volume spike could be climax, cap bonus
        # Near 20D/60D breakout bonus
        high20 = float(st["high20"])
        if high20 > 0 and px >= high20 * 0.985:
            fast_score += 10.0
        # Hot sector member bonus
        if sym in rot_syms:
            fast_score += 12.0
        # 5D already parabolic guard
        c5 = float(st["c5"])
        if c5 > 0 and (px / c5 - 1.0) * 100.0 >= (20.0 if is_20cm else 13.5):
            continue
        if is_etf:
            fast_score -= 3.0  # Slight preference for equities in radar unless ETF is truly leading

        scored.append((fast_score, sym))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [sym for _, sym in scored[:max_candidates]]
    # Always append must_include & live rotation members (deduped)
    seen = set(selected)
    for extra in list(must) + list(rot_syms):
        if extra and extra not in seen and extra not in excl and extra in stats_map:
            selected.append(extra)
            seen.add(extra)
    return selected[: max_candidates + 20]
