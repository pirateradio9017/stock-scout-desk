"""V3 Audit Package C regression tests (Scout Desk pick_ledger):
- Default selection_mode='first' deduplicates repeated same-day revisions (e.g. 4 versions -> 1)
- Exact cost model matches backtester._calc_side_cost (CN ¥1,000 stock -> ¥11.52 / 1.152%, not 0.25%)
- Malformed JSONL line refuses silent overwrite with PickLedgerCorruptedError
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
QUANT_ROOT = (
    APP_ROOT / "quant-research-desk"
    if (APP_ROOT / "quant-research-desk" / "advisor").is_dir()
    else APP_ROOT.parent / "quant-research-desk"
)
for p in (APP_ROOT, QUANT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.pick_ledger import (
    PickLedgerCorruptedError,
    _compute_row_roundtrip_cost_pct,
    record_daily_picks_to_ledger,
    settle_pick_ledger,
)


def test_pick_ledger_default_first_dedupes_revisions_and_uses_exact_cost_model(tmp_path: Path):
    lp = tmp_path / "pick_ledger.jsonl"
    # 4 revisions of same symbol on same day -> default mode='first' must count 1
    rows = [
        {
            "market": "CN",
            "date": "2026-12-01",
            "symbol": "600519.SH",
            "asset_class": "equity",
            "run_id": f"r{i}",
            "published_at": f"2026-12-01T0{i}:00:00Z",
            "signal_bar_date": "2026-12-01",
            "executable_shares": 100,
            "target_position_pct": 10.0,
            "conviction_score": 80,
            "regime": "SELECTIVE",
        }
        for i in range(1, 5)
    ]
    lp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # ¥10.00 x 100 shares = ¥1,000 notional flat in/out:
    # buy: max(5, 0.25) + 0.01 + 0.50 = 5.51; sell: max(5, 0.25) + 0.50 + 0.01 + 0.50 = 6.01 -> total ¥11.52 (1.152%)
    pct, total_c = _compute_row_roundtrip_cost_pct("CN", 10.0, 10.0, shares=100, is_etf=False)
    assert total_c == pytest.approx(11.52, abs=0.01)
    assert pct == pytest.approx(1.152, abs=0.005)

    df = pd.DataFrame(
        {
            "date_str": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "open": [10.0, 10.0, 10.0],
            "high": [10.1, 10.1, 10.1],
            "low": [9.9, 9.9, 9.9],
            "close": [10.0, 10.0, 10.0],
            "volume": [100000, 100000, 100000],
        }
    )
    res = settle_pick_ledger("CN", frames={"600519.SH": df}, ledger_path=lp)
    assert res["selection_mode"] == "first"
    assert res["total_raw_rows"] == 4
    assert res["total_records"] == 1
    assert res["unique_signal_dates"] == 1
    assert res["unique_symbol_days"] == 1
    # Flat price return after ¥11.52 cost on ¥1,000 = -1.15%
    assert res["recent_records"][0]["ret_1d_pct"] == pytest.approx(-1.15, abs=0.02)


def test_pick_ledger_refuses_silent_overwrite_on_corrupted_line(tmp_path: Path):
    lp = tmp_path / "pick_ledger.jsonl"
    lp.write_text('{"market":"CN","date":"2026-12-01","symbol":"600519.SH"}\n{BROKEN_JSON\n', encoding="utf-8")
    snap = {
        "market": "CN",
        "date": "2026-12-02",
        "generated_at": "2026-12-02 15:30:00 UTC+8",
        "top_picks": [
            {
                "symbol": "000001.SZ",
                "action": "BUY_NOW",
                "conviction_score": 80,
                "trade_plan": {"price": 12.0, "stop_loss": 11.0, "target_1": 13.0, "target_2": 14.0},
                "sizing": {"shares": 100},
            }
        ],
    }
    with pytest.raises(PickLedgerCorruptedError):
        record_daily_picks_to_ledger(snap, ledger_path=lp)
    assert lp.with_suffix(".jsonl.corrupted.bak").exists()
