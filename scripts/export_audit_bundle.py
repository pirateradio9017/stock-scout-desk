#!/usr/bin/env python3
"""One-Click Empirical Audit Bundle Exporter for Stock Scout Desk (Pure Stdlib, LF-only).

Collects verified ground-truth evidence across:
  1. Git state, recent commits, latest commit stat, backend/ diff summary, full-repo CRLF scan,
     and backend/*.py AST PYTEST_CURRENT_TEST ratchet count.
  2. Native local gate & test execution receipts (`scripts/check_wiring.py`, `pytest -q`,
     `node tests/worker_regressions.cjs`) with real return codes & tail outputs.
  3. Live Cloudflare Worker production snapshot (`/api/health`, `X-Spa-Etag`, local SPA hash parity,
     `/api/state` or VPS live runtime snapshot fallback when auth_required=true without local passcode).
  4. Silicon Valley VPS dual-desk watermark snapshot (`127.0.0.1:8799`, `127.0.0.1:8787`,
     `systemctl show stock-scout-desk stock-trading-desk` MemoryCurrent/MemoryHigh in MB; graceful
     `SSH_SKIPPED` if unreachable within 8s).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TZ_CN = timezone(timedelta(hours=8))
DEFAULT_WORKER_BASE = "https://stock-scout-desk.pirateradio9017.workers.dev"
DEFAULT_PREFERRED_OUT = Path(r"E:\edge下载\scout_audit_latest.md")
DEFAULT_FALLBACK_OUT = REPO_ROOT / "artifacts" / "scout_audit_latest.md"

_VPS_PROBE_PY = r"""
import json, subprocess, urllib.request
from pathlib import Path

def fetch_json(url, timeout=4.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return {"status": r.status, "data": json.loads(r.read().decode("utf-8", "replace"))}
    except Exception as exc:
        return {"status": 0, "error": f"{type(exc).__name__}: {exc}"}

def read_cgroup_mem_breakdown(svc_name):
    p = Path(f"/sys/fs/cgroup/system.slice/{svc_name}/memory.stat")
    out = {}
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in {"anon", "file", "inactive_file"}:
                try:
                    out[parts[0]] = int(parts[1])
                except Exception:
                    pass
    return out

def read_systemctl():
    cmd = [
        "systemctl", "show", "stock-scout-desk", "stock-trading-desk",
        "-p", "Id,ActiveState,MemoryCurrent,MemoryHigh",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    services = []
    cur = {}
    for line in p.stdout.splitlines():
        if not line.strip():
            if cur:
                if cur.get("Id"):
                    cur["cgroup_stat"] = read_cgroup_mem_breakdown(cur["Id"])
                services.append(cur)
                cur = {}
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    if cur:
        if cur.get("Id"):
            cur["cgroup_stat"] = read_cgroup_mem_breakdown(cur["Id"])
        services.append(cur)
    return services

def summarize_pick_card(card):
    if not isinstance(card, dict):
        return {}
    sp = card.get("strategy_pod") if isinstance(card.get("strategy_pod"), dict) else {}
    pod_id = sp.get("pod_id") or card.get("pod_id") or ""
    tactic = (
        card.get("tactic")
        or card.get("tactical_tag")
        or card.get("category_label")
        or sp.get("pod_label")
        or sp.get("tactical_tag")
        or card.get("pod_label")
        or ""
    )
    track = card.get("asset_track") or ("ETF" if (card.get("is_etf") or card.get("asset_class") == "etf") else "EQUITY")
    sig_track = card.get("signal_track") or ""
    osr = card.get("osr")
    crit_pass = card.get("critique_passed")
    veto_r = card.get("veto_reason") or ""
    adjs = card.get("critique_adjustments") or []
    ev_g = card.get("event_gate") if isinstance(card.get("event_gate"), dict) else {}
    ev_act = ev_g.get("gate_action") or ""
    ev_summary = (
        f"{ev_act}:{ev_g.get('reason_code') or ''}"
        if ev_act and ev_act != "PASS"
        else ""
    )
    return {
        "symbol": card.get("symbol", ""),
        "name": card.get("name", ""),
        "track": f"{track}/{sig_track}" if sig_track else track,
        "is_etf": bool(card.get("is_etf") or card.get("asset_class") == "etf"),
        "pod": pod_id,
        "tactic": tactic,
        "score": card.get("conviction_score") if card.get("conviction_score") is not None else card.get("rank_score"),
        "tier": card.get("conviction_tier", ""),
        "osr": osr,
        "critique_passed": crit_pass,
        "veto_reason": veto_r,
        "critique_adjustments": adjs[:3] if isinstance(adjs, list) else [],
        "event_gate": ev_summary,
    }

def summarize_snapshot_file(p):
    fp = Path(p)
    if not fp.is_file():
        return None
    try:
        obj = json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    reg = obj.get("regime") if isinstance(obj.get("regime"), dict) else {}
    cov = obj.get("coverage") if isinstance(obj.get("coverage"), dict) else {}
    l1_aud = obj.get("l1_pool_audit") if isinstance(obj.get("l1_pool_audit"), dict) else None
    qss = obj.get("quant_strategy_summary") if isinstance(obj.get("quant_strategy_summary"), dict) else {}
    opr = obj.get("orthogonal_pod_routing") if isinstance(obj.get("orthogonal_pod_routing"), dict) else {}
    pod_hits = (
        obj.get("pod_hit_counts")
        or qss.get("pod_hit_counts")
        or ((opr.get("routing_audit") or {}).get("pod_trigger_counts") if isinstance(opr.get("routing_audit"), dict) else None)
    )
    cn_dt = obj.get("cn_dual_track") if isinstance(obj.get("cn_dual_track"), dict) else {}
    pqr = (
        (pod_hits.get("pod_quota_routing") if isinstance(pod_hits, dict) else None)
        or cn_dt.get("pod_quota_routing")
    )
    return {
        "date": obj.get("date"),
        "generated_at": obj.get("generated_at"),
        "schema_version": obj.get("schema_version"),
        "regime_state": reg.get("regime_state") or reg.get("regime"),
        "regime_score": reg.get("score"),
        "coverage": {
            "total_universe": cov.get("total_universe"),
            "loaded_symbols": cov.get("loaded_symbols"),
            "latest_date": cov.get("latest_date"),
        },
        "l1_pool_audit": l1_aud,
        "pod_hit_counts": pod_hits,
        "pod_quota_routing": pqr,
        "top_picks": [summarize_pick_card(x) for x in (obj.get("top_picks") or [])],
        "etf_top_picks": [summarize_pick_card(x) for x in (obj.get("etf_top_picks") or [])],
    }

data_dir = Path("/opt/stock-scout-desk/data")
if not (data_dir / "daily_picks").is_dir():
    data_dir = Path("/opt/stock-scout-desk/shared/data")
ttl_p = data_dir / "l1_residency_ttl.json"
exp_p = data_dir / "dynamic_universe_expansion_CN.json"
ttl_summary = {}
if ttl_p.is_file():
    try:
        t_obj = json.loads(ttl_p.read_text(encoding="utf-8"))
        if isinstance(t_obj, dict):
            ttl_summary["residency_registry_size"] = len(t_obj)
            ttl_summary["ttl_retained_count"] = sum(
                1 for v in t_obj.values() if isinstance(v, dict) and v.get("pullback_retained")
            )
    except Exception:
        pass
if exp_p.is_file():
    try:
        e_obj = json.loads(exp_p.read_text(encoding="utf-8"))
        if isinstance(e_obj, dict) and isinstance(e_obj.get("ttl_sector_audit"), dict):
            a_obj = e_obj["ttl_sector_audit"]
            ttl_summary["ttl_sector_audit"] = {
                k: a_obj.get(k)
                for k in (
                    "trade_date",
                    "fresh_count",
                    "refreshed_count",
                    "ttl_retained_count",
                    "early_evicted_count",
                    "expired_count",
                    "sector_capped_count",
                    "accepted_count",
                    "max_per_sector",
                    "max_unknown_sector",
                )
                if k in a_obj
            }
    except Exception:
        pass

out = {
    "scout_health": fetch_json("http://127.0.0.1:8799/api/health"),
    "trading_health": fetch_json("http://127.0.0.1:8787/api/health"),
    "systemctl": read_systemctl(),
    "live_snapshots": {
        "US": summarize_snapshot_file(data_dir / "daily_picks" / "latest_US.json"),
        "CN": summarize_snapshot_file(data_dir / "daily_picks" / "latest_CN.json"),
    },
    "cn_ttl_disk_summary": ttl_summary,
}
print(json.dumps(out, ensure_ascii=False))
"""


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _run_cmd(cmd: list[str], *, cwd: Path = REPO_ROOT, timeout: float = 180.0) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return {
            "cmd": " ".join(cmd),
            "returncode": proc.returncode,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
        }
    except Exception as exc:
        return {
            "cmd": " ".join(cmd),
            "returncode": -1,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }


def _tail_lines(text: str, max_lines: int = 25) -> str:
    lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return "(empty)"
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[-max_lines:])


def _find_pytest_python() -> str:
    candidates: list[Path] = [
        Path(sys.executable),
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
        REPO_ROOT.parent / "automation" / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT.parent / "quant-research-desk" / ".venv" / "Scripts" / "python.exe",
    ]
    seen: set[str] = set()
    for cand in candidates:
        s = str(cand)
        if not s or s in seen or not cand.is_file():
            continue
        seen.add(s)
        chk = subprocess.run(
            [s, "-c", "import pytest"],
            capture_output=True,
            check=False,
            timeout=10,
        )
        if chk.returncode == 0:
            return s
    return sys.executable


def _compute_local_spa_fingerprints() -> dict[str, str]:
    html_p = REPO_ROOT / "frontend" / "index.html"
    if not html_p.is_file():
        return {"spa_sha256": "", "x_spa_etag": ""}
    raw = html_p.read_bytes()
    sha16 = hashlib.sha256(raw).hexdigest()[:16]
    text = raw.decode("utf-8", errors="replace")
    # Match JS UTF-16 code unit indexing (`str.length` & `str.charCodeAt(i)` in worker/src/index.js)
    u16 = text.encode("utf-16-le")
    n_u16 = len(u16) // 2
    h1 = 0x811C9DC5
    h2 = 0x9E3779B9
    for idx in range(n_u16):
        c = u16[idx * 2] | (u16[idx * 2 + 1] << 8)
        h1 = ((h1 ^ c) * 0x01000193) & 0xFFFFFFFF
        h2 = ((h2 ^ ((c + idx) & 0xFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
    etag = f'W/"scout-html-{n_u16:x}-{h1:08x}{h2:08x}"'
    return {"spa_sha256": sha16, "x_spa_etag": etag}


def _scan_repo_crlf() -> dict[str, Any]:
    scan_dirs = ("backend", "scripts", "tests", "deploy", "frontend", "worker", ".github")
    exts = {".py", ".js", ".cjs", ".mjs", ".html", ".sh", ".service", ".yml", ".yaml", ".json", ".example"}
    scanned = 0
    crlf_files: list[str] = []
    for d in scan_dirs:
        base = REPO_ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if any(part in {"__pycache__", ".venv", "node_modules", ".wrangler", "fixtures"} for part in p.parts):
                continue
            scanned += 1
            if b"\r\n" in p.read_bytes():
                crlf_files.append(p.relative_to(REPO_ROOT).as_posix())
    return {"scanned": scanned, "crlf_count": len(crlf_files), "crlf_files": crlf_files}


def _scan_pytest_current_test_ast() -> dict[str, Any]:
    backend_dir = REPO_ROOT / "backend"
    by_file: dict[str, int] = {}
    for py_path in sorted(backend_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        cnt = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == "PYTEST_CURRENT_TEST"
        )
        if cnt > 0:
            by_file[py_path.name] = cnt
    return {"total": sum(by_file.values()), "limit": 34, "by_file": by_file}


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 12.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "stock-scout-audit-bundler/1.0",
            "Accept": "application/json",
            **(headers or {}),
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            try:
                data = json.loads(raw)
            except Exception:
                data = {"raw": raw[:400]}
            return {"ok": True, "status": resp.status, "headers": hdrs, "data": data}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return {"ok": False, "status": exc.code, "headers": hdrs, "error": f"HTTP {exc.code}: {body}"}
    except Exception as exc:
        return {"ok": False, "status": 0, "headers": {}, "error": f"{type(exc).__name__}: {exc}"}


def _probe_vps_via_ssh(host_alias: str = "vps-desk", timeout_sec: int = 8) -> dict[str, Any]:
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        return {"status": "SSH_SKIPPED", "reason": "ssh executable not found"}
    cmd = [
        ssh_bin,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout_sec}",
        host_alias,
        "python3",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=_VPS_PROBE_PY.encode("utf-8"),
            capture_output=True,
            timeout=timeout_sec + 8,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            return {"status": "SSH_SKIPPED", "reason": f"exit={proc.returncode} {err[:200]}"}
        raw_out = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
        data = json.loads(raw_out)
        return {"status": "OK", "data": data}
    except subprocess.TimeoutExpired:
        return {"status": "SSH_SKIPPED", "reason": f"SSH probe exceeded {timeout_sec}s timeout"}
    except Exception as exc:
        return {"status": "SSH_SKIPPED", "reason": f"{type(exc).__name__}: {exc}"}


def _summarize_state_card(card: Any) -> dict[str, Any]:
    if not isinstance(card, dict):
        return {}
    sp = card.get("strategy_pod") if isinstance(card.get("strategy_pod"), dict) else {}
    pod_id = str(sp.get("pod_id") or card.get("pod_id") or "")
    tactic = str(
        card.get("tactic")
        or card.get("tactical_tag")
        or card.get("category_label")
        or sp.get("pod_label")
        or sp.get("tactical_tag")
        or card.get("pod_label")
        or ""
    )
    is_etf = bool(card.get("is_etf") or card.get("asset_class") == "etf")
    track = str(card.get("asset_track") or ("ETF" if is_etf else "EQUITY"))
    sig_track = str(card.get("signal_track") or "")
    ev_g = card.get("event_gate") if isinstance(card.get("event_gate"), dict) else {}
    ev_act = str(ev_g.get("gate_action") or "")
    ev_summary = (
        f"{ev_act}:{ev_g.get('reason_code') or ''}"
        if ev_act and ev_act != "PASS"
        else ""
    )
    return {
        "symbol": str(card.get("symbol") or ""),
        "name": str(card.get("name") or ""),
        "track": f"{track}/{sig_track}" if sig_track else track,
        "is_etf": is_etf,
        "pod": pod_id,
        "tactic": tactic,
        "score": card.get("conviction_score") if card.get("conviction_score") is not None else card.get("rank_score"),
        "tier": str(card.get("conviction_tier") or ""),
        "osr": card.get("osr"),
        "critique_passed": card.get("critique_passed"),
        "veto_reason": str(card.get("veto_reason") or ""),
        "critique_adjustments": list(card.get("critique_adjustments") or [])[:3],
        "event_gate": ev_summary,
    }


def _extract_market_summary_from_api_state(mkt_block: Any) -> dict[str, Any] | None:
    if not isinstance(mkt_block, dict):
        return None
    snap = mkt_block.get("snapshot") if isinstance(mkt_block.get("snapshot"), dict) else mkt_block
    if not isinstance(snap, dict):
        return None
    reg = snap.get("regime") if isinstance(snap.get("regime"), dict) else {}
    cov = snap.get("coverage") if isinstance(snap.get("coverage"), dict) else {}
    qss = snap.get("quant_strategy_summary") if isinstance(snap.get("quant_strategy_summary"), dict) else {}
    opr = snap.get("orthogonal_pod_routing") if isinstance(snap.get("orthogonal_pod_routing"), dict) else {}
    pod_hits = (
        snap.get("pod_hit_counts")
        or qss.get("pod_hit_counts")
        or ((opr.get("routing_audit") or {}).get("pod_trigger_counts") if isinstance(opr.get("routing_audit"), dict) else None)
    )
    cn_dt = snap.get("cn_dual_track") if isinstance(snap.get("cn_dual_track"), dict) else {}
    pqr = (
        (pod_hits.get("pod_quota_routing") if isinstance(pod_hits, dict) else None)
        or cn_dt.get("pod_quota_routing")
    )
    return {
        "date": snap.get("date"),
        "generated_at": snap.get("generated_at"),
        "schema_version": snap.get("schema_version"),
        "regime_state": reg.get("regime_state") or reg.get("regime"),
        "regime_score": reg.get("score"),
        "coverage": {
            "total_universe": cov.get("total_universe"),
            "loaded_symbols": cov.get("loaded_symbols"),
            "latest_date": cov.get("latest_date"),
        },
        "l1_pool_audit": snap.get("l1_pool_audit"),
        "pod_hit_counts": pod_hits,
        "pod_quota_routing": pqr,
        "top_picks": [_summarize_state_card(x) for x in (snap.get("top_picks") or [])],
        "etf_top_picks": [_summarize_state_card(x) for x in (snap.get("etf_top_picks") or [])],
    }


def _fmt_mb(raw_bytes: Any) -> str:
    try:
        val = int(str(raw_bytes).strip())
        if val <= 0 or val >= (1 << 60):
            return str(raw_bytes)
        return f"{val / (1024 * 1024):.1f} MB"
    except Exception:
        return str(raw_bytes)


def _render_picks_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["_(empty)_"]
    lines = [
        "| # | Symbol | Track / ETF | Pod / Tactic | Score | OSR / Critique |",
        "|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(rows, 1):
        sym = f"`{r.get('symbol', '')}` {r.get('name', '')}".strip()
        trk = f"{r.get('track', '')} (`is_etf={r.get('is_etf', False)}`)"
        pod_txt = f"`{r.get('pod')}` {r.get('tactic', '')}".strip() if r.get("pod") else (r.get("tactic") or "-")
        sc_txt = f"{r.get('tier', '')} {r.get('score', '-')}".strip()
        osr_v = r.get("osr")
        osr_s = f"{osr_v:.2f}" if isinstance(osr_v, (int, float)) else "-"
        cp = r.get("critique_passed")
        adjs = ",".join(str(a) for a in (r.get("critique_adjustments") or []))
        vr = r.get("veto_reason") or ""
        ev_g_s = r.get("event_gate") or ""
        crit_s = (
            f"osr={osr_s}, pass={cp}"
            + (f", ev={ev_g_s}" if ev_g_s else "")
            + (f", veto={vr}" if vr else "")
            + (f", adj=[{adjs}]" if adjs else "")
        )
        lines.append(f"| {idx} | {sym} | {trk} | {pod_txt} | {sc_txt} | {crit_s} |")
    return lines


def build_audit_markdown(
    *,
    worker_base: str = DEFAULT_WORKER_BASE,
    passcode: str = "",
    ssh_host: str = "vps-desk",
    skip_tests: bool = False,
) -> str:
    now_cn = datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S UTC+8")

    # 1. Git & Gate Static Inventory
    branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])["stdout"].strip()
    head_full = _run_cmd(["git", "rev-parse", "HEAD"])["stdout"].strip()
    head_short = head_full[:12]
    git_status = _run_cmd(["git", "status", "-sb"])["stdout"].strip()
    git_log3 = _run_cmd(["git", "log", "-n", "3", "--oneline"])["stdout"].strip()
    git_show_stat = _run_cmd(["git", "show", "--stat", "--format=medium", "HEAD"])["stdout"].strip()
    backend_diff_stat = _run_cmd(["git", "show", "--stat", "--format=", "HEAD", "--", "backend/"])["stdout"].strip()
    diff_section_header = "--- backend/ diff stat (HEAD) ---"
    if not backend_diff_stat:
        for depth in (3, 2, 1):
            fallback_res = _run_cmd(
                ["git", "diff", f"HEAD~{depth}..HEAD", "--stat", "--", "backend/", "frontend/", "worker/"]
            )
            fb_txt = fallback_res["stdout"].strip()
            if fallback_res["returncode"] == 0 and fb_txt:
                backend_diff_stat = fb_txt
                diff_section_header = (
                    f"--- cumulative business diff (git diff HEAD~{depth}..HEAD --stat -- backend/ frontend/ worker/) ---"
                )
                break
    crlf_info = _scan_repo_crlf()
    pytest_ast = _scan_pytest_current_test_ast()
    local_spa = _compute_local_spa_fingerprints()

    # 2. Local Native Test Receipts
    test_results: list[tuple[str, dict[str, Any]]] = []
    if not skip_tests:
        pytest_py = _find_pytest_python()
        node_bin = shutil.which("node") or "node"
        test_results.append(("check_wiring", _run_cmd([sys.executable, "scripts/check_wiring.py"], timeout=60)))
        test_results.append(("pytest", _run_cmd([pytest_py, "-m", "pytest", "tests", "-q"], timeout=240)))
        test_results.append(("worker_regressions", _run_cmd([node_bin, "tests/worker_regressions.cjs"], timeout=60)))

    # 3. Live Cloudflare Worker Snapshot
    w_base = worker_base.rstrip("/")
    worker_health = _http_get_json(f"{w_base}/api/health", timeout=10.0)
    eff_pass = passcode or os.environ.get("SCOUT_PASSCODE") or os.environ.get("SCOUT_READONLY_PASSCODE") or ""
    state_headers = {"X-Scout-Passcode": eff_pass} if eff_pass else {}
    worker_state = _http_get_json(f"{w_base}/api/state", headers=state_headers, timeout=15.0)

    # 4. Silicon Valley VPS Dual-Desk Snapshot
    vps_probe = _probe_vps_via_ssh(host_alias=ssh_host, timeout_sec=8)

    # Reconcile market summaries (prefer live Worker /api/state; fallback to VPS live snapshots if 401)
    market_source = "Worker /api/state"
    us_summary: dict[str, Any] | None = None
    cn_summary: dict[str, Any] | None = None
    cn_ttl_disk: dict[str, Any] = {}
    if worker_state.get("ok") and isinstance(worker_state.get("data"), dict):
        us_summary = _extract_market_summary_from_api_state(worker_state["data"].get("US"))
        cn_summary = _extract_market_summary_from_api_state(worker_state["data"].get("CN"))
    elif vps_probe.get("status") == "OK":
        market_source = "VPS live runtime snapshots (Worker /api/state auth_required=true)"
        live_snaps = (vps_probe.get("data") or {}).get("live_snapshots") or {}
        us_summary = live_snaps.get("US")
        cn_summary = live_snaps.get("CN")
    if vps_probe.get("status") == "OK":
        cn_ttl_disk = (vps_probe.get("data") or {}).get("cn_ttl_disk_summary") or {}

    wh_data = worker_health.get("data") if isinstance(worker_health.get("data"), dict) else {}
    live_build_sha = str(wh_data.get("build_sha") or "")
    live_spa_sha = str(wh_data.get("spa_sha256") or "")
    live_etag = str((worker_health.get("headers") or {}).get("x-spa-etag") or "")
    sha_match = bool(live_build_sha and head_short.startswith(live_build_sha))
    spa_match = bool(live_spa_sha and live_spa_sha == local_spa["spa_sha256"])
    etag_match = bool(live_etag and live_etag == local_spa["x_spa_etag"])

    lines: list[str] = [
        "# Stock Scout Desk — Empirical Audit Bundle",
        "",
        f"- **Generated At**: `{now_cn}`",
        f"- **Repo Root**: `{REPO_ROOT}`",
        f"- **Branch / HEAD**: `{branch}` @ `{head_short}` (`{head_full}`)",
        f"- **Live Parity**: build_sha=`{live_build_sha or 'N/A'}` (match=`{sha_match}`) | spa_sha256=`{live_spa_sha or 'N/A'}` (match=`{spa_match}`) | X-Spa-Etag match=`{etag_match}`",
        "",
        "## 1. Git & Static Guardrail Status",
        "",
        f"- **CRLF Scan**: scanned `{crlf_info['scanned']}` files, CRLF violations = `{crlf_info['crlf_count']}`"
        + (f" ({crlf_info['crlf_files']})" if crlf_info["crlf_files"] else " (100% pure LF)"),
        f"- **PYTEST_CURRENT_TEST AST Count (`backend/*.py`)**: `{pytest_ast['total']} / {pytest_ast['limit']}` (`{json.dumps(pytest_ast['by_file'], ensure_ascii=False)}`)",
        "",
        "### `git status -sb` & Recent 3 Commits",
        "```text",
        git_status or "(clean)",
        "",
        git_log3,
        "```",
        "",
        "### Latest Commit (`git show --stat HEAD`) & `backend/` Core Diff Summary",
        "```text",
        git_show_stat,
        "",
        diff_section_header,
        backend_diff_stat or "(no backend/frontend/worker changes in recent 3 commits)",
        "```",
        "",
        "## 2. Local Verification Native Receipts",
        "",
    ]

    if not test_results:
        lines.append("_Skipped via `--skip-tests`._")
    else:
        for label, res in test_results:
            rc = res["returncode"]
            badge = "PASS" if rc == 0 else "FAIL"
            lines.extend([
                f"### `{label}` — **{badge}** (exit=`{rc}`, elapsed=`{res['elapsed_sec']}s`)",
                f"- Command: `{res['cmd']}`",
                "```text",
                _tail_lines((res["stdout"] + "\n" + res["stderr"]).strip(), max_lines=25),
                "```",
                "",
            ])

    lines.extend([
        "## 3. Live Worker Production Snapshot",
        "",
        f"- **Worker `/api/health`** (HTTP `{worker_health.get('status')}`):",
        f"  - `build_sha`: `{live_build_sha}` (local HEAD: `{head_short}`, match=`{sha_match}`)",
        f"  - `spa_sha256`: `{live_spa_sha}` (local: `{local_spa['spa_sha256']}`, match=`{spa_match}`)",
        f"  - `X-Spa-Etag`: `{live_etag}` (local: `{local_spa['x_spa_etag']}`, match=`{etag_match}`)",
        f"  - `auth_required`: `{wh_data.get('auth_required')}` | `llm`: `{wh_data.get('llm_provider')}:{wh_data.get('llm_model')}`",
        f"- **Worker `/api/state`** (HTTP `{worker_state.get('status')}`): "
        + ("OK" if worker_state.get("ok") else str(worker_state.get("error") or "unavailable")),
        f"- **Market Board Evidence Source**: `{market_source}`",
        "",
    ])

    for mkt_lbl, summ in (("US", us_summary), ("CN", cn_summary)):
        lines.append(f"### {mkt_lbl} Production Snapshot")
        if not isinstance(summ, dict):
            lines.append("_(unavailable)_")
            lines.append("")
            continue
        lines.append(
            f"- **Date / Generated**: `{summ.get('date')}` / `{summ.get('generated_at')}` | "
            f"**Schema**: `{summ.get('schema_version')}` | "
            f"**Regime**: `{summ.get('regime_state')}` (score=`{summ.get('regime_score')}`)"
        )
        cov = summ.get("coverage") or {}
        lines.append(
            f"- **Universe Coverage**: loaded=`{cov.get('loaded_symbols')}` / total=`{cov.get('total_universe')}` (latest_date=`{cov.get('latest_date')}`)"
        )
        if mkt_lbl == "CN":
            l1_aud = summ.get("l1_pool_audit") or cn_ttl_disk
            lines.append(f"- **CN L1 Dynamic Pool & TTL Audit**: `{json.dumps(l1_aud, ensure_ascii=False)}`")
        raw_phc = summ.get("pod_hit_counts")
        phc_display = (
            {k: v for k, v in raw_phc.items() if k != "pod_quota_routing"}
            if isinstance(raw_phc, dict)
            else {}
        )
        lines.append(
            f"- **Phase 3B Pod Hit Telemetry (`pod_hit_counts`)**: `{json.dumps(phc_display, ensure_ascii=False)}`"
        )
        if summ.get("pod_quota_routing"):
            lines.append(
                f"- **Phase 3C Dynamic Pod Quota Routing (`pod_quota_routing`)**: `{json.dumps(summ.get('pod_quota_routing'), ensure_ascii=False)}`"
            )
        lines.append("")
        lines.append(f"#### {mkt_lbl} `top_picks` ({len(summ.get('top_picks') or [])})")
        lines.extend(_render_picks_table(summ.get("top_picks") or []))
        lines.append("")
        lines.append(f"#### {mkt_lbl} `etf_top_picks` ({len(summ.get('etf_top_picks') or [])})")
        lines.extend(_render_picks_table(summ.get("etf_top_picks") or []))
        lines.append("")

    lines.extend([
        "## 4. Silicon Valley VPS Dual-Desk Watermark Snapshot",
        "",
    ])
    if vps_probe.get("status") != "OK":
        lines.append(f"- **Status**: `SSH_SKIPPED` ({vps_probe.get('reason')})")
    else:
        vdata = vps_probe.get("data") or {}
        sc_h = (vdata.get("scout_health") or {}).get("data") or vdata.get("scout_health")
        td_h = (vdata.get("trading_health") or {}).get("data") or vdata.get("trading_health")
        lines.extend([
            f"- **Scout Desk (`127.0.0.1:8799/api/health`)**: `{json.dumps(sc_h, ensure_ascii=False)}`",
            f"- **Trading Desk (`127.0.0.1:8787/api/health`)**: `{json.dumps(td_h, ensure_ascii=False)}`",
            "",
            "| Service | ActiveState | Anon RSS | Page Cache (`file`) | MemoryCurrent (Total) | MemoryHigh | Anon / High |",
            "|---|---|---|---|---|---|---|",
        ])
        for svc in vdata.get("systemctl") or []:
            mc_raw = svc.get("MemoryCurrent", "")
            mh_raw = svc.get("MemoryHigh", "")
            cg = svc.get("cgroup_stat") if isinstance(svc.get("cgroup_stat"), dict) else {}
            anon_b = cg.get("anon")
            file_b = cg.get("file")
            try:
                base_num = int(anon_b) if anon_b is not None else int(mc_raw)
                pct_s = f"{(base_num / float(int(mh_raw))) * 100.0:.1f}%"
            except Exception:
                pct_s = "-"
            lines.append(
                f"| `{svc.get('Id', '')}` | `{svc.get('ActiveState', '')}` | "
                f"{_fmt_mb(anon_b) if anon_b is not None else '-'} | "
                f"{_fmt_mb(file_b) if file_b is not None else '-'} | "
                f"{_fmt_mb(mc_raw)} | {_fmt_mb(mh_raw)} | {pct_s} |"
            )

    lines.append("")
    return "\n".join(lines)


def resolve_default_output_path() -> Path:
    if DEFAULT_PREFERRED_OUT.parent.is_dir():
        return DEFAULT_PREFERRED_OUT
    return DEFAULT_FALLBACK_OUT


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Export empirical audit bundle for Stock Scout Desk")
    parser.add_argument("--out", default="", help="Override output markdown file path")
    parser.add_argument("--worker-base", default=DEFAULT_WORKER_BASE, help="Cloudflare Worker base URL")
    parser.add_argument("--passcode", default="", help="Optional Scout Desk passcode for Worker /api/state")
    parser.add_argument("--ssh-host", default="vps-desk", help="SSH host alias for VPS watermark probe")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running local test commands")
    args = parser.parse_args(argv)

    out_path = Path(args.out).resolve() if args.out else resolve_default_output_path()
    md = build_audit_markdown(
        worker_base=args.worker_base,
        passcode=args.passcode,
        ssh_host=args.ssh_host,
        skip_tests=args.skip_tests,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8", newline="\n")
    size_bytes = out_path.stat().st_size
    print(f"Audit bundle written: {out_path} ({size_bytes} bytes / {size_bytes / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
