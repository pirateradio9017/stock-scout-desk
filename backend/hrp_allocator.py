"""#55 Hierarchical Risk Parity (HRP) & #51 No-Leverage Portfolio Volatility Targeting Allocator.

Implements Marcos Lopez de Prado (2016) 3-stage HRP without matrix inversion:
1. 60D EWMA covariance (halflife 30D) + correlation distance matrix d_ij = sqrt(0.5*(1 - rho_ij))
   + global correlation-profile Euclidean distance + agglomerative hierarchical clustering (Ward / Single).
2. Quasi-diagonalization (tree leaf ordering placing correlated peers adjacent).
3. Recursive bisection with inverse-variance portfolio (IVP) cluster variance splits.

Optionally overlays:
- Bounded 5-pillar conviction tilt s_i in [0.75, 1.25] (preserving risk-parity skeleton).
- #51 Strictly no-leverage (L_max <= 1.0) portfolio volatility targeting using max(10D, 20D)
  ex-ante portfolio volatility (asymmetric fast-de-risk / slow-re-risk).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

try:
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    from scipy.spatial.distance import squareform

    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

LinkageMethod = Literal["ward", "single", "average"]

DEFAULT_EWMA_WINDOW = 60
DEFAULT_EWMA_HALFLIFE = 30
DEFAULT_MIN_OVERLAP = 20
DEFAULT_US_TARGET_VOL = 0.15
DEFAULT_CN_TARGET_VOL = 0.18
DEFAULT_VOL_FLOOR = 0.04


def _extract_close_series(df: pd.DataFrame | None) -> pd.Series | None:
    """Extract date-indexed positive float close series from a Scout/Quant OHLCV DataFrame."""
    if df is None or df.empty or "close" not in df.columns:
        return None
    if "date_str" in df.columns:
        idx = df["date_str"].astype(str)
    elif "timestamp" in df.columns:
        idx = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d")
    else:
        idx = pd.RangeIndex(len(df)).astype(str)
    s = pd.Series(pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float), index=idx)
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0.0]
    return s if len(s) >= 6 else None


def _align_return_matrix(
    symbols: list[str],
    frames: dict[str, pd.DataFrame],
    window: int = DEFAULT_EWMA_WINDOW,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Build strictly causal log-return matrix over overlapping dates (and per-symbol standalone returns)."""
    close_map: dict[str, pd.Series] = {}
    ret_map: dict[str, pd.Series] = {}
    for sym in symbols:
        s = _extract_close_series(frames.get(sym))
        if s is not None:
            close_map[sym] = s
            r = np.log(s / s.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
            if len(r) >= 5:
                ret_map[sym] = r

    if len(close_map) < 2:
        return pd.DataFrame(), ret_map

    panel = pd.DataFrame({sym: close_map[sym] for sym in symbols if sym in close_map}).sort_index()
    # Strictly inner-join overlapping dates so stale/holiday NaNs never fabricate zero returns
    ret_df = np.log(panel / panel.shift(1)).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(ret_df) > window:
        ret_df = ret_df.iloc[-window:]
    return ret_df, ret_map


def compute_ewma_cov_corr(
    ret_df: pd.DataFrame,
    *,
    halflife: int = DEFAULT_EWMA_HALFLIFE,
    shrink_to_diag: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly positive-definite EWMA daily covariance and correlation matrices."""
    arr = ret_df.to_numpy(dtype=float)
    n_obs, n_assets = arr.shape
    if n_obs < 2 or n_assets == 0:
        eye = np.eye(max(1, n_assets), dtype=float)
        return eye * (0.015 ** 2), eye

    # Exponential weights newest-last
    decay = math.log(2.0) / max(1.0, float(halflife))
    ages = np.arange(n_obs - 1, -1, -1, dtype=float)
    w = np.exp(-decay * ages)
    w /= w.sum()

    mu = np.sum(arr * w[:, None], axis=0, keepdims=True)
    centered = arr - mu
    cov = (centered.T * w) @ centered
    # Reliability correction for weighted sample variance
    denom = max(1e-6, 1.0 - float(np.sum(w * w)))
    cov = cov / denom
    cov = 0.5 * (cov + cov.T)

    diag = np.maximum(np.diag(cov), 1e-10)
    std = np.sqrt(diag)
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)

    # Automatic small-sample shrinkage toward diagonal to stabilize clustering when obs < 40
    auto_alpha = shrink_to_diag
    if n_obs < 40:
        auto_alpha = max(auto_alpha, min(0.35, (40.0 - n_obs) / 60.0))
    if auto_alpha > 0.0:
        corr = (1.0 - auto_alpha) * corr + auto_alpha * np.eye(n_assets, dtype=float)
        np.fill_diagonal(corr, 1.0)
        cov = corr * np.outer(std, std)
    return cov, corr


def _fallback_single_linkage_order(dist_mat: np.ndarray) -> list[int]:
    """Deterministic pure-NumPy greedy nearest-neighbor ordering if scipy is unavailable."""
    n = dist_mat.shape[0]
    if n <= 2:
        return list(range(n))
    # Start from asset with smallest average distance to others
    start = int(np.argmin(dist_mat.sum(axis=1)))
    order = [start]
    remaining = set(range(n)) - {start}
    while remaining:
        last = order[-1]
        nxt = min(remaining, key=lambda j: (float(dist_mat[last, j]), j))
        order.append(nxt)
        remaining.remove(nxt)
    return order


def _cluster_and_order(
    corr: np.ndarray,
    method: LinkageMethod = "ward",
) -> tuple[list[int], list[int]]:
    """Stage 1 & 2: Correlation distance -> profile Euclidean distance -> linkage -> quasi-diag order."""
    n = corr.shape[0]
    if n <= 1:
        return list(range(n)), [1] * n
    if n == 2:
        c_ids = [1, 1] if corr[0, 1] >= 0.70 else [1, 2]
        return [0, 1], c_ids

    # Metric correlation distance d_ij = sqrt(0.5 * (1 - rho_ij))
    d_base = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(d_base, 0.0)
    # Global correlation profile Euclidean distance d_tilde_ij
    diff = d_base[:, None, :] - d_base[None, :, :]
    d_tilde = np.sqrt(np.sum(diff * diff, axis=2))
    d_tilde = 0.5 * (d_tilde + d_tilde.T)
    np.fill_diagonal(d_tilde, 0.0)

    if _HAS_SCIPY:
        condensed = squareform(d_tilde, checks=False)
        link = linkage(condensed, method=method)
        order = [int(i) for i in leaves_list(link)]
        # Cut tree at moderate distance to label intuitive risk clusters
        max_d = float(np.max(link[:, 2])) if len(link) > 0 else 1.0
        cut_t = max(0.35, 0.55 * max_d)
        raw_clusters = fcluster(link, t=cut_t, criterion="distance")
        cluster_ids = [int(c) for c in raw_clusters]
        return order, cluster_ids

    order = _fallback_single_linkage_order(d_tilde)
    return order, [1] * n


def _get_ivp_cluster_var(cov: np.ndarray, indices: list[int]) -> float:
    """Compute inverse-variance portfolio (IVP) variance for a cluster sub-matrix (no matrix inversion)."""
    sub = cov[np.ix_(indices, indices)]
    diag = np.maximum(np.diag(sub), 1e-12)
    ivp = (1.0 / diag)
    ivp /= ivp.sum()
    var = float(ivp @ sub @ ivp)
    return max(var, 1e-12)


def _recursive_bisection(cov: np.ndarray, order: list[int]) -> np.ndarray:
    """Stage 3: Lopez de Prado top-down recursive bisection allocation."""
    n = cov.shape[0]
    weights = np.ones(n, dtype=float)
    clusters: list[list[int]] = [list(order)]
    while clusters:
        next_clusters: list[list[int]] = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left = cl[:mid]
            right = cl[mid:]
            var_l = _get_ivp_cluster_var(cov, left)
            var_r = _get_ivp_cluster_var(cov, right)
            alpha = 1.0 - var_l / (var_l + var_r)
            weights[left] *= alpha
            weights[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
    total = float(weights.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.full(n, 1.0 / max(1, n), dtype=float)
    return weights / total


def compute_portfolio_ex_ante_vol(
    weights: np.ndarray,
    ret_df: pd.DataFrame,
    *,
    short_window: int = 10,
    long_window: int = 20,
) -> tuple[float | None, float | None, float | None]:
    """Compute #51 asymmetric ex-ante portfolio annualized volatility: max(10D, 20D)."""
    if ret_df.empty or len(ret_df) < 6 or len(weights) != ret_df.shape[1]:
        return None, None, None
    port_ret = ret_df.to_numpy(dtype=float) @ weights
    vol_10 = None
    vol_20 = None
    if len(port_ret) >= short_window:
        s10 = float(np.std(port_ret[-short_window:], ddof=1)) * math.sqrt(252.0)
        if math.isfinite(s10) and s10 > 0:
            vol_10 = s10
    if len(port_ret) >= long_window:
        s20 = float(np.std(port_ret[-long_window:], ddof=1)) * math.sqrt(252.0)
        if math.isfinite(s20) and s20 > 0:
            vol_20 = s20
    elif len(port_ret) >= 6:
        s_all = float(np.std(port_ret, ddof=1)) * math.sqrt(252.0)
        if math.isfinite(s_all) and s_all > 0:
            vol_20 = s_all
    cands = [v for v in (vol_10, vol_20) if v is not None]
    eff_vol = max(cands) if cands else None
    return vol_10, vol_20, eff_vol


def compute_hrp_portfolio_weights(
    symbols: list[str],
    frames: dict[str, pd.DataFrame] | None,
    *,
    market: str = "US",
    conviction_scores: dict[str, float] | None = None,
    window: int = DEFAULT_EWMA_WINDOW,
    halflife: int = DEFAULT_EWMA_HALFLIFE,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    linkage_method: LinkageMethod = "ward",
    apply_conviction_tilt: bool = True,
    target_vol_ann: float | None = None,
    max_leverage: float = 1.0,
) -> dict[str, Any]:
    """Compute #55 HRP weights + bounded conviction tilt + #51 no-leverage Vol Target scalar.

    Handles edge cases gracefully (N=1, missing frames, short overlap < min_overlap) by
    falling back to inverse-volatility or equal-weight with `fallback_used=True`.
    """
    uniq_syms = list(dict.fromkeys(symbols))
    n = len(uniq_syms)
    default_tv = DEFAULT_US_TARGET_VOL if market.upper() == "US" else DEFAULT_CN_TARGET_VOL
    if target_vol_ann is not None:
        raw_tv = float(target_vol_ann)
        eff_target_vol = raw_tv if (math.isfinite(raw_tv) and raw_tv > 0.0) else default_tv
    else:
        eff_target_vol = default_tv
    eff_max_lev = min(1.0, max(0.0, float(max_leverage))) if math.isfinite(float(max_leverage)) else 1.0

    if n == 0:
        return {
            "symbols": [],
            "hrp_base_weights": {},
            "tilted_weights": {},
            "cluster_ids": {},
            "quasi_diag_order": [],
            "effective_obs_days": 0,
            "linkage_method": linkage_method,
            "portfolio_vol_10d_ann": None,
            "portfolio_vol_20d_ann": None,
            "portfolio_vol_eff_ann": None,
            "target_vol_ann": eff_target_vol,
            "vol_target_scalar": None,
            "vol_calibrated": False,
            "fallback_used": True,
            "fallback_reason": "empty_universe",
        }

    if n == 1:
        sym = uniq_syms[0]
        v10 = v20 = veff = None
        obs = 0
        if frames and sym in frames:
            s = _extract_close_series(frames.get(sym))
            if s is not None and len(s) >= 7:
                r = np.log(s / s.shift(1)).dropna()
                obs = int(len(r))
                v10, v20, veff = compute_portfolio_ex_ante_vol(
                    np.array([1.0]), pd.DataFrame({sym: r.iloc[-window:]})
                )
        has_valid_vol = veff is not None and math.isfinite(veff) and veff > 0.0 and obs >= min_overlap
        vt_scalar = (
            round(max(0.0, min(eff_max_lev, eff_target_vol / max(veff, DEFAULT_VOL_FLOOR))), 4)
            if has_valid_vol
            else None
        )
        return {
            "symbols": uniq_syms,
            "hrp_base_weights": {sym: 1.0},
            "tilted_weights": {sym: 1.0},
            "cluster_ids": {sym: 1},
            "quasi_diag_order": [sym],
            "effective_obs_days": obs,
            "linkage_method": linkage_method,
            "portfolio_vol_10d_ann": round(v10, 4) if v10 is not None else None,
            "portfolio_vol_20d_ann": round(v20, 4) if v20 is not None else None,
            "portfolio_vol_eff_ann": round(veff, 4) if veff is not None else None,
            "target_vol_ann": eff_target_vol,
            "vol_target_scalar": vt_scalar,
            "vol_calibrated": has_valid_vol,
            "fallback_used": not has_valid_vol,
            "fallback_reason": "" if has_valid_vol else "single_asset_insufficient_history",
        }

    ret_df, ret_map = _align_return_matrix(uniq_syms, frames or {}, window=window)
    obs_days = int(len(ret_df))
    all_present = ret_df.shape[1] == n and obs_days >= min_overlap

    fallback_used = False
    fallback_reason = ""
    if all_present:
        cov, corr = compute_ewma_cov_corr(ret_df[uniq_syms], halflife=halflife)
        order_idx, c_ids = _cluster_and_order(corr, method=linkage_method)
        w_hrp_arr = _recursive_bisection(cov, order_idx)
        quasi_order = [uniq_syms[i] for i in order_idx]
        cluster_map = {uniq_syms[i]: int(c_ids[i]) for i in range(n)}
    else:
        # Graceful inverse-volatility fallback when frames missing or overlap < min_overlap
        fallback_used = True
        fallback_reason = f"insufficient_overlap({obs_days}<{min_overlap})"
        raw_inv_vols: list[float | None] = []
        for sym in uniq_syms:
            r = ret_map.get(sym)
            if r is not None and len(r) >= 10:
                sd = float(np.std(r.iloc[-window:], ddof=1))
                raw_inv_vols.append(1.0 / max(sd, 1e-4))
            else:
                raw_inv_vols.append(None)
        valid_ivs = [v for v in raw_inv_vols if v is not None and math.isfinite(v) and v > 0]
        median_iv = float(np.median(valid_ivs)) if valid_ivs else 1.0
        inv_vols = [v if v is not None else median_iv for v in raw_inv_vols]
        iv_arr = np.array(inv_vols, dtype=float)
        w_hrp_arr = iv_arr / iv_arr.sum()
        quasi_order = list(uniq_syms)
        cluster_map = {sym: 1 for sym in uniq_syms}

    # Bounded mild conviction tilt s_i in [0.75, 1.25] per QuantLeak #55 spec (NaN -> neutral 70.0)
    if apply_conviction_tilt and conviction_scores:
        tilts = []
        for sym in uniq_syms:
            raw_sc = conviction_scores.get(sym, 70.0)
            try:
                sc = float(raw_sc)
            except (TypeError, ValueError):
                sc = 70.0
            if not math.isfinite(sc):
                sc = 70.0
            t_mult = max(0.75, min(1.25, 0.75 + 0.50 * ((sc - 60.0) / 40.0)))
            tilts.append(t_mult)
        tilt_arr = np.array(tilts, dtype=float)
        w_tilt_arr = w_hrp_arr * tilt_arr
        w_tilt_arr /= w_tilt_arr.sum()
    else:
        w_tilt_arr = w_hrp_arr.copy()

    v10 = v20 = veff = None
    if not ret_df.empty and ret_df.shape[1] == n:
        v10, v20, veff = compute_portfolio_ex_ante_vol(w_tilt_arr, ret_df[uniq_syms])
    has_valid_vol = veff is not None and math.isfinite(veff) and veff > 0.0 and obs_days >= min_overlap
    vt_scalar = (
        round(max(0.0, min(eff_max_lev, eff_target_vol / max(veff, DEFAULT_VOL_FLOOR))), 4)
        if has_valid_vol
        else None
    )

    return {
        "symbols": uniq_syms,
        "hrp_base_weights": {uniq_syms[i]: round(float(w_hrp_arr[i]), 6) for i in range(n)},
        "tilted_weights": {uniq_syms[i]: round(float(w_tilt_arr[i]), 6) for i in range(n)},
        "cluster_ids": cluster_map,
        "quasi_diag_order": quasi_order,
        "effective_obs_days": obs_days,
        "linkage_method": linkage_method,
        "portfolio_vol_10d_ann": round(v10, 4) if v10 is not None else None,
        "portfolio_vol_20d_ann": round(v20, 4) if v20 is not None else None,
        "portfolio_vol_eff_ann": round(veff, 4) if veff is not None else None,
        "target_vol_ann": eff_target_vol,
        "vol_target_scalar": vt_scalar,
        "vol_calibrated": has_valid_vol,
        "fallback_used": fallback_used or (not has_valid_vol),
        "fallback_reason": fallback_reason if fallback_reason else ("" if has_valid_vol else "insufficient_vol_history"),
    }
