"""Read-only synchronized portfolio-clock & date-clustered t-stat stress audit for locked us_cs_leader_pullback_v4.

Does NOT modify any strategy parameters, does NOT modify oos_lock_ledger.json.
Evaluates the already-locked Batch 04 OOS candidate under real 3-slot concurrency,
correlation_cluster cap, cash availability, and entry-date-clustered standard errors.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.backtester import _split_frames_chronological, simulate_portfolio_split  # noqa: E402
from scripts.fetch_long_universe import US_LONG_UNIVERSE  # noqa: E402
from scripts.run_batch_04_gate_a import _load_cached_frames  # noqa: E402
from strategies.research_batch_04 import (  # noqa: E402
    SPEC_US_CS_LEADER_PULLBACK_V4,
    prepare_us_batch04_frames,
    signal_us_cs_leader_pullback,
)


def _clustered_t_from_locked_json() -> dict:
    raw = json.loads((ROOT_DIR / "reports" / "batch_04_results.json").read_text(encoding="utf-8"))[0]
    by_date: dict[str, list[float]] = {}
    for tr in raw["trades_oos"]:
        by_date.setdefault(tr["entry_time"], []).append(float(tr["net_return"]))
    means = np.array([float(np.mean(v)) for v in by_date.values()], dtype=float)
    n_d = len(means)
    sd = float(np.std(means, ddof=1)) if n_d > 1 else 0.0
    t_val = float(np.mean(means) / (sd / math.sqrt(n_d))) if sd > 0 else 0.0
    return {
        "unconstrained_oos_trades": len(raw["trades_oos"]),
        "unique_entry_dates": n_d,
        "avg_trades_per_signal_day": round(len(raw["trades_oos"]) / max(1, n_d), 2),
        "date_clustered_mean_ret": round(float(np.mean(means)), 6),
        "date_clustered_std_ret": round(sd, 6),
        "date_clustered_t_stat": round(t_val, 3),
    }


def main() -> int:
    us_1d, us_etf = _load_cached_frames("US", "1d")
    cluster_map = {item.symbol: item.correlation_cluster for item in US_LONG_UNIVERSE}
    frames = prepare_us_batch04_frames(us_1d)
    in_frames, oos_frames = _split_frames_chronological(frames, split_ratio=0.70)

    is_port = simulate_portfolio_split(
        in_frames,
        signal_us_cs_leader_pullback,
        SPEC_US_CS_LEADER_PULLBACK_V4,
        split_name="IN_SAMPLE_70_PORTFOLIO_3SLOT",
        is_etf_map=us_etf,
        cluster_map=cluster_map,
        max_open_positions=3,
        enforce_cluster_cap=True,
    )
    oos_port = simulate_portfolio_split(
        oos_frames,
        signal_us_cs_leader_pullback,
        SPEC_US_CS_LEADER_PULLBACK_V4,
        split_name="OOS_30_PORTFOLIO_3SLOT",
        is_etf_map=us_etf,
        cluster_map=cluster_map,
        max_open_positions=3,
        enforce_cluster_cap=True,
    )
    oos_port_nocluster = simulate_portfolio_split(
        oos_frames,
        signal_us_cs_leader_pullback,
        SPEC_US_CS_LEADER_PULLBACK_V4,
        split_name="OOS_30_PORTFOLIO_3SLOT_NOCLUSTER",
        is_etf_map=us_etf,
        cluster_map=cluster_map,
        max_open_positions=3,
        enforce_cluster_cap=False,
    )

    out = {
        "strategy_id": SPEC_US_CS_LEADER_PULLBACK_V4.strategy_id,
        "locked_unconstrained_clustered_audit": _clustered_t_from_locked_json(),
        "is_portfolio_3slot_cluster_cap": {
            "stats": is_port["stats"].__dict__,
            "clustered_t_stat": is_port["clustered_t_stat"],
            "unique_entry_dates": is_port["unique_entry_dates"],
            "skipped_slot_cap": is_port["skipped_slot_cap"],
            "skipped_cluster_cap": is_port["skipped_cluster_cap"],
            "skipped_cash": is_port["skipped_cash"],
            "max_concurrent_positions": is_port["max_concurrent_positions"],
        },
        "oos_portfolio_3slot_cluster_cap": {
            "stats": oos_port["stats"].__dict__,
            "clustered_t_stat": oos_port["clustered_t_stat"],
            "unique_entry_dates": oos_port["unique_entry_dates"],
            "skipped_slot_cap": oos_port["skipped_slot_cap"],
            "skipped_cluster_cap": oos_port["skipped_cluster_cap"],
            "skipped_cash": oos_port["skipped_cash"],
            "max_concurrent_positions": oos_port["max_concurrent_positions"],
        },
        "oos_portfolio_3slot_no_cluster_cap": {
            "stats": oos_port_nocluster["stats"].__dict__,
            "clustered_t_stat": oos_port_nocluster["clustered_t_stat"],
            "unique_entry_dates": oos_port_nocluster["unique_entry_dates"],
            "skipped_slot_cap": oos_port_nocluster["skipped_slot_cap"],
            "skipped_cash": oos_port_nocluster["skipped_cash"],
            "max_concurrent_positions": oos_port_nocluster["max_concurrent_positions"],
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
