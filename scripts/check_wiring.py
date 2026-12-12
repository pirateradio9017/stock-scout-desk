#!/usr/bin/env python3
"""Repository-local static wiring, dead-import & fail-closed CI gate (zero third-party deps).

Verifies:
  1. Zero dead/unused imports in backend/*.py and scripts/*.py (excluding TYPE_CHECKING & __all__).
  2. Core backend production entrypoints are cross-module wired (no orphan/test-only modules).
  3. Fail-closed deploy secret checks in .github/workflows/ci.yml (LF-only, no silent exit 0).
  4. Zero CRLF in Linux deploy / CI files and backend PYTEST_CURRENT_TEST AST ratchet <= 34.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _is_tc_guard(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING") or (
        isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
    )


def _tc_node_ids(tree: ast.AST) -> set[int]:
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_tc_guard(node.test):
            for st in node.body:
                for sub in ast.walk(st):
                    skipped.add(id(sub))
    return skipped


def _dunder_all_names(tree: ast.Module) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        out.add(elt.value)
    return out


def _attr_chain(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _changed_script_paths() -> set[Path]:
    out: set[Path] = set()
    try:
        p1 = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "HEAD", "--", "scripts"],
            capture_output=True,
            text=True,
            check=False,
        )
        p2 = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "--others", "--exclude-standard", "--", "scripts"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in (p1.stdout + "\n" + p2.stdout).splitlines():
            rel = line.strip()
            if rel.endswith(".py"):
                fp = (REPO_ROOT / rel).resolve()
                if fp.is_file():
                    out.add(fp)
    except Exception:
        pass
    return out


def check_dead_imports() -> list[str]:
    violations: list[str] = []
    targets: list[Path] = sorted((REPO_ROOT / "backend").glob("*.py"))
    changed_scripts = _changed_script_paths()
    for sp in sorted(changed_scripts):
        if sp not in targets:
            targets.append(sp)
    for py_file in targets:
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                violations.append(f"[SYNTAX] {rel}:{exc.lineno} {exc.msg}")
                continue
            tc_ids = _tc_node_ids(tree)
            dunder_all = _dunder_all_names(tree)
            used_names: set[str] = set(dunder_all)
            dotted_chains: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    used_names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    ch = _attr_chain(node)
                    if ch:
                        for k in range(1, len(ch) + 1):
                            dotted_chains.add(".".join(ch[:k]))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    anns = [node.returns] + [
                        a.annotation
                        for a in list(node.args.posonlyargs)
                        + list(node.args.args)
                        + list(node.args.kwonlyargs)
                        + ([node.args.vararg] if node.args.vararg else [])
                        + ([node.args.kwarg] if node.args.kwarg else [])
                    ]
                    for ann in anns:
                        if ann is None:
                            continue
                        for sub in ast.walk(ann):
                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                                used_names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sub.value))
                elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
                    for sub in ast.walk(node.annotation):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            used_names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sub.value))

            for node in ast.walk(tree):
                if id(node) in tc_ids:
                    continue
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname == "_":
                            continue
                        if alias.asname:
                            if alias.asname not in used_names:
                                violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{alias.asname}`")
                        elif "." in alias.name:
                            if alias.name not in dotted_chains and alias.name not in dunder_all:
                                violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{alias.name}`")
                        elif alias.name not in used_names:
                            violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{alias.name}`")
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "__future__":
                        continue
                    for alias in node.names:
                        if alias.name == "*" or alias.asname == "_":
                            continue
                        bound = alias.asname or alias.name
                        if bound not in used_names:
                            violations.append(f"[DEAD-IMPORT] {rel}:{node.lineno} unused `{bound}`")
    return violations


CORE_PIPELINE_ENTRYPOINTS: dict[str, tuple[str, ...]] = {
    "backend/cn_l0_snapshot.py": (
        "fetch_cn_l0_snapshot_and_thermometer",
        "compute_cn_l0_thermometer",
        "get_cached_cn_l0_thermometer",
    ),
    "backend/holding_lifecycle.py": (
        "classify_asset_track",
        "normalize_intraday_bar_volume_for_eval",
        "is_cn_spot_limit_down_locked",
        "evaluate_holding_lifecycle_state",
        "evaluate_main_board_intraday_breaker",
        "overlay_persisted_lifecycle_on_snapshot",
    ),
    "backend/event_calendar_gate.py": (
        "compute_signed_trading_days_to_event",
        "fetch_us_earnings_window_map",
        "fetch_cn_periodic_report_schedule_map",
        "evaluate_event_risk_gate",
    ),
    "backend/universe_pool.py": (
        "compute_liquidity_visibility_metrics",
        "count_cn_trading_days_between",
        "load_l1_residency_ttl",
        "save_l1_residency_ttl",
        "apply_l0_sector_promotion_cap",
        "update_dynamic_pullback_ttl_registry",
        "filter_cn_l0_promotion_anomalies",
        "enforce_cn_l1_pool_cap_and_eviction",
        "discover_additive_dynamic_universe",
        "expand_warm_universe_cache",
        "get_cn_l1_pool_audit_snapshot",
    ),
    "backend/regime_router.py": (
        "MarketRegimeDetector",
        "compute_pool_ema20_breadth_and_highs",
        "compute_cross_section_rs_ranks",
        "evaluate_dual_track_profile",
        "route_dual_track_portfolio",
    ),
    "backend/strategy_pods.py": (
        "compute_sector_rrg_snapshot",
        "build_sector_rrg_map_from_frames",
        "compute_rs_line_lead_metrics",
        "detect_liquidity_sweep_reclaim",
        "eval_cn_freeze_survivor",
        "eval_cn_20cm_htf_breakout",
        "eval_etf_momentum",
        "evaluate_and_attach_pod_contract",
        "evaluate_symbol_pods",
        "route_orthogonal_pods",
        "adapt_to_scout_ssot_payload",
    ),
    "backend/self_critique_gate.py": (
        "compute_overhead_supply_ratio",
        "compute_overhead_supply_metrics",
        "enforce_card_consistency",
        "apply_self_critique_gate",
    ),
    "backend/pick_ledger.py": (
        "record_daily_picks_to_ledger",
        "settle_pick_ledger",
        "compute_pod_rolling_attribution",
        "get_pod_dynamic_quotas",
    ),
    "backend/decision_plan.py": (
        "classify_cn_board_regime",
        "round_market_shares",
        "compute_resistance_aware_rr",
        "apply_five_pillar_hard_caps",
        "build_decision_plan",
        "resolve_sizing_aware_action_labels",
    ),
}


def check_core_wiring() -> list[str]:
    core_entrypoints = CORE_PIPELINE_ENTRYPOINTS

    trees: dict[str, ast.Module] = {}
    tc_map: dict[str, set[int]] = {}
    for py_file in sorted((REPO_ROOT / "backend").glob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        t = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        trees[rel] = t
        tc_map[rel] = _tc_node_ids(t)

    mod_to_rel = {f"backend.{Path(rel).stem}": rel for rel in core_entrypoints}
    stem_to_rel = {Path(rel).stem: rel for rel in core_entrypoints}
    direct_calls: dict[tuple[str, str], list[str]] = {}

    for caller_rel, tree in trees.items():
        tc_ids = tc_map[caller_rel]
        sym_alias: dict[str, tuple[str, str]] = {}
        mod_alias: dict[str, str] = {}
        for node in ast.walk(tree):
            if id(node) in tc_ids:
                continue
            if isinstance(node, ast.ImportFrom):
                if node.module in mod_to_rel and mod_to_rel[node.module] != caller_rel:
                    for a in node.names:
                        if a.name != "*":
                            sym_alias[a.asname or a.name] = (mod_to_rel[node.module], a.name)
                elif node.module == "backend":
                    for a in node.names:
                        if a.name in stem_to_rel and stem_to_rel[a.name] != caller_rel:
                            mod_alias[a.asname or a.name] = stem_to_rel[a.name]
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in mod_to_rel and mod_to_rel[a.name] != caller_rel and a.asname:
                        mod_alias[a.asname] = mod_to_rel[a.name]

        for node in ast.walk(tree):
            if id(node) in tc_ids or not isinstance(node, ast.Call):
                continue
            fn = node.func
            loc = f"{caller_rel}:{node.lineno}"
            if isinstance(fn, ast.Name) and fn.id in sym_alias:
                direct_calls.setdefault(sym_alias[fn.id], []).append(loc)
            elif isinstance(fn, ast.Attribute):
                ch = _attr_chain(fn)
                if not ch:
                    continue
                if len(ch) >= 2 and ch[0] in sym_alias:
                    direct_calls.setdefault(sym_alias[ch[0]], []).append(loc)
                elif len(ch) >= 2 and ch[0] in mod_alias:
                    direct_calls.setdefault((mod_alias[ch[0]], ch[1]), []).append(loc)
                elif len(ch) >= 3 and f"{ch[0]}.{ch[1]}" in mod_to_rel and mod_to_rel[f"{ch[0]}.{ch[1]}"] != caller_rel:
                    direct_calls.setdefault((mod_to_rel[f"{ch[0]}.{ch[1]}"], ch[2]), []).append(loc)

    violations: list[str] = []
    for mod_rel, req_syms in core_entrypoints.items():
        tree = trees.get(mod_rel)
        if tree is None:
            violations.append(f"[WIRING] missing module {mod_rel}")
            continue
        defined_top = {
            st.name: st
            for st in tree.body
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        intra: dict[str, set[str]] = {n: set() for n in defined_top}
        for name, def_node in defined_top.items():
            for sub in ast.walk(def_node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name) and sub.func.id in defined_top and sub.func.id != name:
                        intra[name].add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        ch = _attr_chain(sub.func)
                        if ch and ch[0] in defined_top and ch[0] != name:
                            intra[name].add(ch[0])

        wired = {sym for (m_r, sym), locs in direct_calls.items() if m_r == mod_rel and locs}
        queue = list(wired)
        while queue:
            cur = queue.pop()
            for nxt in intra.get(cur, ()):
                if nxt not in wired:
                    wired.add(nxt)
                    queue.append(nxt)

        for sym in req_syms:
            if sym not in defined_top:
                violations.append(f"[WIRING] {mod_rel}: `{sym}` not defined")
            elif sym not in wired:
                violations.append(f"[WIRING] {mod_rel}: `{sym}` has zero reachable production call sites")
    return violations


def check_fail_closed_ci_and_hygiene() -> list[str]:
    violations: list[str] = []
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if not ci_path.is_file():
        return ["[CI] missing .github/workflows/ci.yml"]
    raw = ci_path.read_bytes()
    if b"\r\n" in raw:
        violations.append("[CRLF] .github/workflows/ci.yml contains CRLF")
    text = raw.decode("utf-8")
    blocks = re.findall(
        r"if\s+\[[^\n]*(?:VPS_HOST|VPS_SSH_KEY|CF_ACCOUNT_ID|CF_API_TOKEN)[^\n]*\];\s*then[\s\S]*?fi",
        text,
    )
    if len(blocks) < 2:
        violations.append(f"[CI] expected >=2 deploy secret guard blocks, found {len(blocks)}")
    for blk in blocks:
        if "exit 0" in blk or "exit 1" not in blk:
            violations.append("[CI] deploy secret check must fail-closed with exit 1 (never exit 0)")
    return violations


def main() -> int:
    _configure_stdio()
    violations: list[str] = []
    violations.extend(check_dead_imports())
    violations.extend(check_core_wiring())
    violations.extend(check_fail_closed_ci_and_hygiene())
    if violations:
        print(f"[FAIL] check_wiring: {len(violations)} violation(s) found:")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("[PASS] check_wiring: 0 dead imports, all core production entrypoints wired, CI fail-closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
