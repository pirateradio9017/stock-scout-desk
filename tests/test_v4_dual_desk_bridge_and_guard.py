"""Regression tests for v4.0 Dual-Desk Scout Desk upgrades (bridge, lock, extended guard, prefetch)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from backend.trading_desk_bridge import (
    DEFAULT_CROSS_DESK_LOCK_PATH,
    cross_desk_heavy_scan_lock,
    export_scout_us_bridge,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = REPO_ROOT / "frontend" / "index.html"


def test_export_scout_us_bridge_filters_vetoes_and_caps_top5(tmp_path: Path) -> None:
    out_file = tmp_path / "scout_us_bridge.json"
    snap = {
        "market": "US",
        "date": "2026-12-09",
        "top_picks": [
            {
                "symbol": "ANET",
                "action": "BUY_NOW",
                "category": "leader",
                "category_label": "右侧主升",
                "conviction_tier": "A",
                "conviction_score": 84,
                "fusion_score": 88,
                "catalyst_note": "AI网络交换机景气上行，放量突破",
                "valuation_tag": "低估安全垫 (18.52x 预期PE / 较历史中位折价43.3% / 财报质量A级 / 营收+32%)",
                "veto": {},
                "extended_guard": {"active": True, "code": "EXT_NORMAL", "severity": "info"},
            },
            {
                "symbol": "BROKEN",
                "action": "BUY_NOW",
                "category": "leader",
                "conviction_tier": "A",
                "conviction_score": 92,
                "fusion_score": 90,
                "veto": {},
                "extended_guard": {"active": True, "code": "EXT_GAP_BELOW_STOP", "severity": "bad"},
            },
            {
                "symbol": "VETOED",
                "action": "BUY_NOW",
                "category": "leader",
                "conviction_tier": "A",
                "conviction_score": 91,
                "fusion_score": 85,
                "veto": {"ice_veto": True},
                "extended_guard": {"active": True, "code": "EXT_NORMAL", "severity": "info"},
            },
            {
                "symbol": "AVOIDX",
                "action": "AVOID_EXIT",
                "category": "avoid",
                "conviction_tier": "D",
                "conviction_score": 25,
                "fusion_score": 30,
                "veto": {},
            },
            {
                "symbol": "COHR",
                "action": "BUY_BREAKOUT",
                "category": "leader",
                "conviction_tier": "B",
                "conviction_score": 78,
                "fusion_score": 80,
                "short_call": "光模块主升突破",
                "valuation_tag": "PE 28x",
                "veto": {},
            },
            {
                "symbol": "CEG",
                "action": "WAIT_PULLBACK",
                "category": "leader",
                "conviction_tier": "B",
                "conviction_score": 76,
                "fusion_score": 77,
                "veto": {},
            },
            {
                "symbol": "VST",
                "action": "BUY_NOW",
                "category": "leader",
                "conviction_tier": "B",
                "conviction_score": 74,
                "fusion_score": 75,
                "veto": {},
            },
            {
                "symbol": "LITE",
                "action": "BUY_NOW",
                "category": "leader",
                "conviction_tier": "B",
                "conviction_score": 72,
                "fusion_score": 73,
                "veto": {},
            },
            {
                "symbol": "EXTRA",
                "action": "BUY_NOW",
                "category": "leader",
                "conviction_tier": "B",
                "conviction_score": 68,
                "fusion_score": 70,
                "veto": {},
            },
        ],
    }

    written = export_scout_us_bridge(snap, out_path=out_file, max_picks=5)
    assert written == out_file
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["source"] == "stock-scout-desk"
    assert data["market_date"] == "2026-12-09"
    syms = [p["symbol"] for p in data["picks"]]
    assert syms == ["ANET", "COHR", "CEG", "VST", "LITE"]
    assert "BROKEN" not in syms
    assert "VETOED" not in syms
    assert "AVOIDX" not in syms
    assert "EXTRA" not in syms
    assert data["picks"][0]["role_label"].startswith("筛选台")
    assert data["picks"][0]["catalyst_thesis"] == "AI网络交换机景气上行，放量突破"
    assert len(data["picks"][0]["valuation_tag"]) <= 48
    assert data["picks"][0]["valuation_tag"].endswith(")")
    assert "营收+" not in data["picks"][0]["valuation_tag"]

    # Non-US snapshot must be ignored cleanly
    cn_out = tmp_path / "cn_bridge.json"
    assert export_scout_us_bridge({"market": "CN", "top_picks": []}, out_path=cn_out) is None
    assert not cn_out.exists()


def test_cross_desk_heavy_scan_lock_default_path_and_context(tmp_path: Path) -> None:
    assert str(DEFAULT_CROSS_DESK_LOCK_PATH).replace("\\", "/") == "/run/stock-vps-lock/heavy-scan.lock"
    with cross_desk_heavy_scan_lock(tmp_path / "heavy-scan.lock", timeout_sec=1.0) as ok:
        assert isinstance(ok, bool)


def test_frontend_recompute_extended_guard_contract_and_prefetch_cap() -> None:
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    assert "function recomputeExtendedGuard(it, eq)" in html
    assert "it.extended_guard = recomputeExtendedGuard(it, eq);" in html
    assert ".slice(0, 4);" in html
    assert "window.requestIdleCallback" in html
    # AFTER_HOURS / NIGHT_SESSION must NOT be stuffed into isUsActivePulse (keeps /api/extended branch alive)
    m_pulse = re.search(r"const isUsActivePulse\s*=([\s\S]{0,280}?);", html)
    assert m_pulse is not None
    assert "NIGHT_SESSION" not in m_pulse.group(1)
    assert "AFTER_HOURS" not in m_pulse.group(1)

    node_bin = shutil.which("node")
    if not node_bin:
        return
    m_fn = re.search(r"(function recomputeExtendedGuard\(it, eq\)\s*\{[\s\S]*?\n      \})", html)
    assert m_fn is not None, "Could not extract recomputeExtendedGuard function from frontend/index.html"

    js_probe = (
        m_fn.group(1)
        + """
const baseItem = {
  symbol: "MU",
  action: "BUY_NOW",
  leveraged: false,
  trade_plan: { stop_loss: 95.0, chase_limit: 108.0 }
};

const gStop = recomputeExtendedGuard(baseItem, {
  available: true, price: 93.5, chg_pct: -6.5, session_label: "美股夜盘"
});
if (!(gStop && gStop.active === true && gStop.code === "EXT_GAP_BELOW_STOP" && gStop.severity === "bad" && gStop.action_override === "NO_BUY")) {
  throw new Error("STOP breach mismatch: " + JSON.stringify(gStop));
}

const gChase = recomputeExtendedGuard(baseItem, {
  available: true, price: 110.2, chg_pct: 5.2, session_label: "美股盘前"
});
if (!(gChase && gChase.active === true && gChase.code === "EXT_GAP_CHASE_GUARD" && gChase.severity === "warn" && gChase.action_override === "WAIT_PULLBACK")) {
  throw new Error("CHASE breach mismatch: " + JSON.stringify(gChase));
}

const gNorm = recomputeExtendedGuard(baseItem, {
  available: true, price: 101.0, chg_pct: 0.8, session_label: "美股夜盘"
});
if (!(gNorm && gNorm.active === true && gNorm.code === "EXT_NORMAL" && gNorm.severity === "info" && gNorm.action_override === null)) {
  throw new Error("NORMAL recovery mismatch: " + JSON.stringify(gNorm));
}

const gHalt = recomputeExtendedGuard(baseItem, {
  available: true, price: 101.0, chg_pct: 0.8, trading_halted: true, session_label: "美股盘后"
});
if (!(gHalt && gHalt.active === true && gHalt.code === "EXT_TRADING_HALTED" && gHalt.severity === "bad")) {
  throw new Error("HALT mismatch: " + JSON.stringify(gHalt));
}
console.log("OK");
"""
    )
    proc = subprocess.run([node_bin, "-e", js_probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"recomputeExtendedGuard node probe failed:\n{proc.stderr}"
    assert "OK" in proc.stdout
