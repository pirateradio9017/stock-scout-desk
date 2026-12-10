"""Strictly causal Point-in-Time (PIT) fundamental & earnings alignment helpers.

All joins align bar dates against `effective_date` using backward-only `merge_asof`
so a filing or earnings release can NEVER leak into bars prior to its effective date.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from desk.models import MarketType

FUNDAMENTALS_DIR = Path(__file__).resolve().parents[1] / "data" / "factors" / "fundamentals"


def bar_local_date(ts_series: pd.Series, market: MarketType) -> pd.Series:
    tz = "America/New_York" if market == "US" else "Asia/Shanghai"
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()


def align_pit_to_bars(
    bar_df: pd.DataFrame,
    pit_df: pd.DataFrame,
    market: MarketType,
    value_cols: Sequence[str],
    effective_col: str = "effective_date",
    prefix: str = "pit_",
    add_days_since: bool = True,
) -> pd.DataFrame:
    """Attach strictly causal PIT fundamental snapshot columns to a single symbol's OHLCV bars.

    Every row at bar local date `d` only receives the latest PIT record with `effective_date <= d`.
    """
    out = bar_df.sort_values("timestamp").reset_index(drop=True).copy()
    if pit_df is None or pit_df.empty:
        for col in value_cols:
            out[f"{prefix}{col}"] = np.nan
        if add_days_since:
            out[f"{prefix}days_since"] = np.nan
        return out

    left = pd.DataFrame(
        {
            "_row_idx": np.arange(len(out)),
            "_bar_date": bar_local_date(out["timestamp"], market),
        }
    ).sort_values("_bar_date")

    right = pit_df.copy()
    right["_eff_date"] = pd.to_datetime(right[effective_col]).dt.normalize()
    tie_col = next((c for c in ("report_date", "period_end", "earnings_date", "filed_date") if c in right.columns), None)
    keep_cols = ["_eff_date"] + ([tie_col] if tie_col and tie_col not in value_cols else []) + [c for c in value_cols if c in right.columns]
    right = right[keep_cols].dropna(subset=["_eff_date"])
    sort_cols = ["_eff_date", tie_col] if tie_col else ["_eff_date"]
    right = right.sort_values(sort_cols, kind="mergesort").drop_duplicates("_eff_date", keep="last")

    merged = pd.merge_asof(
        left,
        right,
        left_on="_bar_date",
        right_on="_eff_date",
        direction="backward",
        allow_exact_matches=True,
    ).sort_values("_row_idx")

    for col in value_cols:
        if col in merged.columns:
            out[f"{prefix}{col}"] = merged[col].to_numpy()
        else:
            out[f"{prefix}{col}"] = np.nan
    if add_days_since:
        days = (merged["_bar_date"] - merged["_eff_date"]).dt.days
        out[f"{prefix}days_since"] = days.to_numpy(dtype=float)
    return out


def truncate_pit_table(pit_df: pd.DataFrame, cutoff_date_str: str, effective_col: str = "effective_date") -> pd.DataFrame:
    """Truncate a PIT table strictly to records with effective_date <= cutoff_date_str."""
    if pit_df is None or pit_df.empty:
        return pit_df.copy()
    out = pit_df.copy()
    eff = pd.to_datetime(out[effective_col]).dt.normalize()
    return out.loc[eff <= pd.Timestamp(cutoff_date_str)].reset_index(drop=True)


def load_us_fundamentals(base_dir: Path = FUNDAMENTALS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    sec_df = pd.read_csv(base_dir / "us_sec_pit_quarterly.csv")
    earn_df = pd.read_csv(base_dir / "us_yf_earnings_surprises.csv")
    return sec_df, earn_df


def load_cn_fundamentals(base_dir: Path = FUNDAMENTALS_DIR) -> pd.DataFrame:
    return pd.read_csv(base_dir / "cn_sina_pit_quarterly.csv")
