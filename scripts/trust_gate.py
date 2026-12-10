#!/usr/bin/env python3
"""Cross-Desk Automated Trust Gate (L0 + L1 + L2 + optional L3 --live-check).

Validates both Stock Trading Desk (`automation`) and Stock Scout Desk (`stock-scout-desk`):
  L0: Static & SSOT contracts (SPA HTML sync, calendar sync, 19-theme & outlier SSOT,
      pure-LF deploy scripts, inline JS syntax, whole-repo Python AST scope &
      UnboundLocalError/NameError static check, PYTEST_CURRENT_TEST ratchet, lockfiles)
  L1: Real on-disk snapshot sanity + ephemeral local HTTP loopback smoke & latency (<500ms C-04)
      + real Scout `/api/stock/<SYMBOL>` probe matrix (US/CN Top Picks, SPOT, SNDK, XLK, invalid)
      + full Trading Desk endpoint matrix
  L2: Headless Edge/Chrome CDP E2E smoke (1440px & 390px, 0 pageerror/console.error,
      0 leaked internal enums, 0 horizontal overflow, real Top Pick card click -> stock diagnosis,
      history-date roundtrip, 502 degradation)
  L3 (--live-check): Read-only drift & origin-guard verification against live Workers & Caddy origins.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCOUT_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
QUANT_ROOT_DEFAULT = SCOUT_ROOT_DEFAULT.parent / "quant-research-desk"
AUTOMATION_ROOT_DEFAULT = Path(r"E:\Antigravity资料库\股市投研\automation")

TD_WORKER_URL = "https://stock-trading-desk.pirateradio9017.workers.dev"
SD_WORKER_URL = "https://stock-scout-desk.pirateradio9017.workers.dev"
TD_ORIGIN_URL = "https://43-110-59-73.sslip.io"
SD_ORIGIN_URL = "https://scout.43-110-59-73.sslip.io"

# P0 files where raw PYTEST_CURRENT_TEST business short-circuits must be 0
P0_NO_PYTEST_FILES = (
    "backend/trading_desk_bridge.py",
    "backend/us_realtime_engine.py",
    "backend/cn_realtime_engine.py",
)
# Global ceiling across stock-scout-desk/backend/ (ratchet tightened to 34 after empirical audit)
PYTEST_ENV_CEILING = 34

_PYTHON_BUILTINS = set(dir(builtins)) | {
    "__file__",
    "__name__",
    "__doc__",
    "__package__",
    "__spec__",
    "__annotations__",
    "__loader__",
    "__cached__",
    "__builtins__",
}


@dataclass
class CheckResult:
    layer: str
    name: str
    ok: bool
    detail: str
    meta: dict[str, Any] = field(default_factory=dict)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(url: str, timeout: float = 8.0) -> tuple[int, float, dict[str, str], bytes]:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "Antigravity-TrustGate/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, (time.perf_counter() - t0) * 1000.0, hdrs, body
    except urllib.error.HTTPError as e:
        body = e.read()
        hdrs = {k.lower(): v for k, v in e.headers.items()}
        return e.code, (time.perf_counter() - t0) * 1000.0, hdrs, body


def _extract_python_dict_constant(py_path: Path, var_name: str) -> dict[str, list[str]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in tree.body:
        val_node = None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == var_name:
                    val_node = node.value
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == var_name:
                val_node = node.value
        if val_node is not None:
            raw = ast.literal_eval(val_node)
            return {str(k): [str(x).upper() for x in v] for k, v in raw.items()}
    raise KeyError(f"{var_name} not found in {py_path}")


def _extract_js_rotation_themes(js_path: Path) -> dict[str, list[str]]:
    src = js_path.read_text(encoding="utf-8")
    m = re.search(r"const\s+ROTATION_THEMES_EDGE\s*=\s*(\[[\s\S]*?\]);", src)
    if not m:
        raise KeyError(f"ROTATION_THEMES_EDGE not found in {js_path}")
    out = subprocess.check_output(
        ["node", "-e", f"const v = {m.group(1)}; console.log(JSON.stringify(v));"],
        text=True,
        encoding="utf-8",
    )
    arr = json.loads(out)
    return {str(name): [str(x).upper() for x in syms] for name, syms in arr}


# ---------------------------------------------------------------------------
# L0: Whole-Repo Python AST Scope & Definite-Assignment Static Analyzer
# ---------------------------------------------------------------------------

def _collect_target_names(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for e in node.elts:
            _collect_target_names(e, out)
    elif isinstance(node, ast.Starred):
        _collect_target_names(node.value, out)


def _collect_match_pattern_names(pat: ast.AST, out: set[str]) -> None:
    if isinstance(pat, ast.MatchAs):
        if pat.name:
            out.add(pat.name)
        if pat.pattern:
            _collect_match_pattern_names(pat.pattern, out)
    elif isinstance(pat, ast.MatchStar):
        if pat.name:
            out.add(pat.name)
    elif isinstance(pat, ast.MatchSequence):
        for p in pat.patterns:
            _collect_match_pattern_names(p, out)
    elif isinstance(pat, ast.MatchMapping):
        for p in pat.patterns:
            _collect_match_pattern_names(p, out)
        if pat.rest:
            out.add(pat.rest)
    elif isinstance(pat, ast.MatchClass):
        for p in pat.patterns:
            _collect_match_pattern_names(p, out)
        for p in pat.kwd_patterns:
            _collect_match_pattern_names(p, out)
    elif isinstance(pat, ast.MatchOr):
        for p in pat.patterns:
            _collect_match_pattern_names(p, out)


def _collect_func_locals(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[set[str], set[str]]:
    locals_set: set[str] = set()
    nonlocal_or_global: set[str] = set()
    args = fn_node.args
    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        locals_set.add(a.arg)
    if args.vararg:
        locals_set.add(args.vararg.arg)
    if args.kwarg:
        locals_set.add(args.kwarg.arg)

    def walk(node: ast.AST, in_comp: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not in_comp:
                locals_set.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in node.generators:
                walk(gen.iter, in_comp=True)
                for cond in gen.ifs:
                    walk(cond, in_comp=True)
            if isinstance(node, ast.DictComp):
                walk(node.key, in_comp=True)
                walk(node.value, in_comp=True)
            else:
                walk(node.elt, in_comp=True)
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            nonlocal_or_global.update(node.names)
            return
        if isinstance(node, ast.NamedExpr):
            if isinstance(node.target, ast.Name):
                locals_set.add(node.target.id)
            walk(node.value, in_comp=in_comp)
            return
        if not in_comp:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name != "*":
                        locals_set.add(alias.asname or alias.name.split(".")[0])
                return
            if isinstance(node, ast.ExceptHandler):
                if node.name:
                    locals_set.add(node.name)
            elif isinstance(node, ast.Match):
                for c in node.cases:
                    _collect_match_pattern_names(c.pattern, locals_set)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                locals_set.add(node.id)
        for child in ast.iter_child_nodes(node):
            walk(child, in_comp=in_comp)

    for stmt in fn_node.body:
        walk(stmt, in_comp=False)
    locals_set -= nonlocal_or_global
    return locals_set, nonlocal_or_global


def _audit_python_file_scope(py_path: Path) -> list[dict[str, Any]]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    has_star_import = False
    module_names = set(_PYTHON_BUILTINS)

    def collect_mod_bindings(stmts: list[ast.stmt]) -> None:
        nonlocal has_star_import
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                module_names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if a.name == "*":
                        has_star_import = True
                    else:
                        module_names.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    _collect_target_names(t, module_names)
            elif isinstance(node, ast.AnnAssign):
                _collect_target_names(node.target, module_names)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                _collect_target_names(node.target, module_names)
                collect_mod_bindings(node.body)
                collect_mod_bindings(node.orelse)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for it in node.items:
                    if it.optional_vars:
                        _collect_target_names(it.optional_vars, module_names)
                collect_mod_bindings(node.body)
            elif isinstance(node, ast.If):
                collect_mod_bindings(node.body)
                collect_mod_bindings(node.orelse)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                collect_mod_bindings(node.body)
                collect_mod_bindings(node.orelse)
                collect_mod_bindings(node.finalbody)
                for h in node.handlers:
                    if h.name:
                        module_names.add(h.name)
                    collect_mod_bindings(h.body)

    collect_mod_bindings(tree.body)
    issues: list[dict[str, Any]] = []

    def analyze_func(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, enclosing_names: set[str]) -> None:
        local_vars, _ = _collect_func_locals(fn_node)
        init_assigned: set[str] = set()
        args = fn_node.args
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            init_assigned.add(a.arg)
        if args.vararg:
            init_assigned.add(args.vararg.arg)
        if args.kwarg:
            init_assigned.add(args.kwarg.arg)

        def check_expr(
            expr: ast.AST | None,
            def_a: set[str],
            may_a: set[str],
            enc: set[str],
            loc_vars: set[str],
            fname: str,
            comp_bound: frozenset[str] = frozenset(),
        ) -> tuple[set[str], set[str]]:
            if expr is None:
                return def_a, may_a
            if isinstance(expr, ast.Name):
                if isinstance(expr.ctx, ast.Load):
                    nm = expr.id
                    if nm in comp_bound:
                        return def_a, may_a
                    if nm in loc_vars:
                        if nm not in may_a:
                            issues.append(
                                {
                                    "file": str(py_path),
                                    "line": expr.lineno,
                                    "func": fname,
                                    "kind": "UNBOUND_BEFORE_ASSIGN",
                                    "name": nm,
                                }
                            )
                        elif nm not in def_a:
                            issues.append(
                                {
                                    "file": str(py_path),
                                    "line": expr.lineno,
                                    "func": fname,
                                    "kind": "MAYBE_UNBOUND_BRANCH",
                                    "name": nm,
                                }
                            )
                    elif nm not in enc and nm not in module_names and not has_star_import:
                        issues.append(
                            {
                                "file": str(py_path),
                                "line": expr.lineno,
                                "func": fname,
                                "kind": "UNDEFINED_NAME",
                                "name": nm,
                            }
                        )
                return def_a, may_a
            if isinstance(expr, ast.NamedExpr):
                def_a, may_a = check_expr(expr.value, def_a, may_a, enc, loc_vars, fname, comp_bound)
                if isinstance(expr.target, ast.Name) and expr.target.id in loc_vars:
                    def_a = def_a | {expr.target.id}
                    may_a = may_a | {expr.target.id}
                return def_a, may_a
            if isinstance(expr, ast.Lambda):
                largs: set[str] = set()
                for a in list(expr.args.posonlyargs) + list(expr.args.args) + list(expr.args.kwonlyargs):
                    largs.add(a.arg)
                if expr.args.vararg:
                    largs.add(expr.args.vararg.arg)
                if expr.args.kwarg:
                    largs.add(expr.args.kwarg.arg)
                for dv in list(expr.args.defaults) + [d for d in expr.args.kw_defaults if d is not None]:
                    check_expr(dv, def_a, may_a, enc, loc_vars, fname, comp_bound)
                check_expr(expr.body, def_a | loc_vars, may_a | loc_vars, enc | loc_vars, loc_vars, fname, comp_bound | largs)
                return def_a, may_a
            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                cb = set(comp_bound)
                comp_def = set(def_a)
                comp_may = set(may_a)
                for gi, gen in enumerate(expr.generators):
                    comp_def, comp_may = check_expr(
                        gen.iter,
                        comp_def,
                        comp_may,
                        enc,
                        loc_vars,
                        fname,
                        frozenset(cb) if gi > 0 else comp_bound,
                    )
                    _collect_target_names(gen.target, cb)
                    for cond in gen.ifs:
                        # If `cond` passes, walrus targets inside `cond` (including `and` chains) are bound for `elt`
                        cond_def, cond_may = check_expr(cond, comp_def, comp_may, enc, loc_vars, fname, frozenset(cb))
                        # Collect walrus targets inside And-chain / direct NamedExpr of `cond`
                        def _collect_truthy_walrus(n: ast.AST) -> set[str]:
                            if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name):
                                return {n.target.id} | _collect_truthy_walrus(n.value)
                            if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
                                out_w: set[str] = set()
                                for v in n.values:
                                    out_w |= _collect_truthy_walrus(v)
                                return out_w
                            if isinstance(n, ast.Compare):
                                out_w = _collect_truthy_walrus(n.left)
                                for c in n.comparators:
                                    out_w |= _collect_truthy_walrus(c)
                                return out_w
                            return set()
                        comp_def = cond_def | (_collect_truthy_walrus(cond) & loc_vars)
                        comp_may = cond_may | (_collect_truthy_walrus(cond) & loc_vars)
                if isinstance(expr, ast.DictComp):
                    _, comp_may = check_expr(expr.key, comp_def, comp_may, enc, loc_vars, fname, frozenset(cb))
                    _, comp_may = check_expr(expr.value, comp_def, comp_may, enc, loc_vars, fname, frozenset(cb))
                else:
                    _, comp_may = check_expr(expr.elt, comp_def, comp_may, enc, loc_vars, fname, frozenset(cb))
                # Outside the comprehension, loop may run 0 times -> only `may_a` gains walrus bindings
                return def_a, may_a | comp_may
            if isinstance(expr, ast.IfExp):
                def_a, may_a = check_expr(expr.test, def_a, may_a, enc, loc_vars, fname, comp_bound)
                db, mb = check_expr(expr.body, def_a, may_a, enc, loc_vars, fname, comp_bound)
                de, me = check_expr(expr.orelse, def_a, may_a, enc, loc_vars, fname, comp_bound)
                return db & de, mb | me
            if isinstance(expr, ast.BoolOp):
                def_a, may_a = check_expr(expr.values[0], def_a, may_a, enc, loc_vars, fname, comp_bound)
                cur_def, cur_may = def_a, may_a
                for v in expr.values[1:]:
                    cur_def, cur_may = check_expr(v, cur_def, cur_may, enc, loc_vars, fname, comp_bound)
                return def_a, may_a | cur_may
            for child in ast.iter_child_nodes(expr):
                if isinstance(child, ast.expr):
                    def_a, may_a = check_expr(child, def_a, may_a, enc, loc_vars, fname, comp_bound)
            return def_a, may_a

        for dv in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            check_expr(dv, set(), set(), enclosing_names, set(), fn_node.name)

        def check_target_reads(t: ast.AST, def_a: set[str], may_a: set[str]) -> tuple[set[str], set[str]]:
            if isinstance(t, (ast.Tuple, ast.List)):
                for e in t.elts:
                    def_a, may_a = check_target_reads(e, def_a, may_a)
            elif isinstance(t, ast.Starred):
                def_a, may_a = check_target_reads(t.value, def_a, may_a)
            elif isinstance(t, ast.Subscript):
                def_a, may_a = check_expr(t.value, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                def_a, may_a = check_expr(t.slice, def_a, may_a, enclosing_names, local_vars, fn_node.name)
            elif isinstance(t, ast.Attribute):
                def_a, may_a = check_expr(t.value, def_a, may_a, enclosing_names, local_vars, fn_node.name)
            return def_a, may_a

        def check_stmts(stmts: list[ast.stmt], def_a: set[str], may_a: set[str]) -> tuple[set[str], set[str], bool]:
            terminated = False
            for st in stmts:
                if terminated:
                    break
                if isinstance(st, ast.Return):
                    def_a, may_a = check_expr(st.value, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    terminated = True
                elif isinstance(st, ast.Raise):
                    def_a, may_a = check_expr(st.exc, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    def_a, may_a = check_expr(st.cause, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    terminated = True
                elif isinstance(st, (ast.Break, ast.Continue)):
                    terminated = True
                elif isinstance(st, ast.Assign):
                    def_a, may_a = check_expr(st.value, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    for t in st.targets:
                        def_a, may_a = check_target_reads(t, def_a, may_a)
                        bound: set[str] = set()
                        _collect_target_names(t, bound)
                        def_a = def_a | (bound & local_vars)
                        may_a = may_a | (bound & local_vars)
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        def_a, may_a = check_expr(st.value, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                        def_a, may_a = check_target_reads(st.target, def_a, may_a)
                        bound = set()
                        _collect_target_names(st.target, bound)
                        def_a = def_a | (bound & local_vars)
                        may_a = may_a | (bound & local_vars)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Name):
                        nm = st.target.id
                        if nm in local_vars and nm not in may_a:
                            issues.append({"file": str(py_path), "line": st.lineno, "func": fn_node.name, "kind": "UNBOUND_AUGASSIGN", "name": nm})
                        elif nm in local_vars and nm not in def_a:
                            issues.append({"file": str(py_path), "line": st.lineno, "func": fn_node.name, "kind": "MAYBE_UNBOUND_AUGASSIGN", "name": nm})
                    else:
                        def_a, may_a = check_target_reads(st.target, def_a, may_a)
                    def_a, may_a = check_expr(st.value, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                elif isinstance(st, (ast.Import, ast.ImportFrom)):
                    for a in st.names:
                        if a.name != "*":
                            nm = a.asname or a.name.split(".")[0]
                            if nm in local_vars:
                                def_a = def_a | {nm}
                                may_a = may_a | {nm}
                elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if st.name in local_vars:
                        def_a = def_a | {st.name}
                        may_a = may_a | {st.name}
                    analyze_func(st, enclosing_names | local_vars)
                elif isinstance(st, ast.ClassDef):
                    if st.name in local_vars:
                        def_a = def_a | {st.name}
                        may_a = may_a | {st.name}
                    for item in st.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            analyze_func(item, enclosing_names | local_vars)
                elif isinstance(st, ast.If):
                    def_a, may_a = check_expr(st.test, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    db, mb, tb = check_stmts(st.body, def_a, may_a)
                    de, me, te = check_stmts(st.orelse, def_a, may_a)
                    if tb and te:
                        terminated = True
                    elif tb:
                        def_a, may_a = de, me
                    elif te:
                        def_a, may_a = db, mb
                    else:
                        def_a, may_a = db & de, mb | me
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    def_a, may_a = check_expr(st.iter, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    tbound: set[str] = set()
                    _collect_target_names(st.target, tbound)
                    tbound &= local_vars
                    _, mb, _ = check_stmts(st.body, def_a | tbound, may_a | tbound)
                    _, me, _ = check_stmts(st.orelse, def_a, may_a | mb)
                    may_a = may_a | tbound | mb | me
                elif isinstance(st, ast.While):
                    def_a, may_a = check_expr(st.test, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    _, mb, _ = check_stmts(st.body, def_a, may_a)
                    _, me, _ = check_stmts(st.orelse, def_a, may_a | mb)
                    may_a = may_a | mb | me
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        def_a, may_a = check_expr(item.context_expr, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                        if item.optional_vars:
                            b: set[str] = set()
                            _collect_target_names(item.optional_vars, b)
                            def_a = def_a | (b & local_vars)
                            may_a = may_a | (b & local_vars)
                    def_a, may_a, terminated = check_stmts(st.body, def_a, may_a)
                elif isinstance(st, (ast.Try, ast.TryStar)):
                    db, mb, tb = check_stmts(st.body, def_a, may_a)
                    if st.orelse and not tb:
                        db, mb, tb = check_stmts(st.orelse, db, mb)
                    branch_defs = [] if tb else [db]
                    branch_may = mb
                    all_term = tb
                    for h in st.handlers:
                        h_def = def_a
                        h_may = mb
                        if h.name and h.name in local_vars:
                            h_def = h_def | {h.name}
                            h_may = h_may | {h.name}
                        hd, hm, ht = check_stmts(h.body, h_def, h_may)
                        branch_may = branch_may | hm
                        if not ht:
                            all_term = False
                            branch_defs.append(hd)
                    if all_term:
                        terminated = True
                        post_def = def_a
                    else:
                        post_def = set.intersection(*branch_defs) if branch_defs else def_a
                    if st.finalbody:
                        fd, fm, ft = check_stmts(st.finalbody, post_def, branch_may)
                        def_a, may_a = fd, fm
                        if ft:
                            terminated = True
                    else:
                        def_a, may_a = post_def, branch_may
                elif isinstance(st, ast.Match):
                    def_a, may_a = check_expr(st.subject, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    b_defs, b_may, all_t = [], may_a, True
                    for c in st.cases:
                        cb: set[str] = set()
                        _collect_match_pattern_names(c.pattern, cb)
                        cb &= local_vars
                        cd, cm, ct = check_stmts(c.body, def_a | cb, may_a | cb)
                        b_may |= cm
                        if not ct:
                            all_t = False
                            b_defs.append(cd)
                    if all_t and st.cases:
                        terminated = True
                    elif b_defs:
                        def_a = set.intersection(*b_defs)
                        may_a = b_may
                elif isinstance(st, ast.Expr):
                    def_a, may_a = check_expr(st.value, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                elif isinstance(st, ast.Assert):
                    def_a, may_a = check_expr(st.test, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                    def_a, may_a = check_expr(st.msg, def_a, may_a, enclosing_names, local_vars, fn_node.name)
                elif isinstance(st, ast.Delete):
                    for t in st.targets:
                        if isinstance(t, ast.Name) and t.id in local_vars:
                            def_a = def_a - {t.id}
            return def_a, may_a, terminated

        check_stmts(fn_node.body, init_assigned, init_assigned)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            analyze_func(node, set())
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    analyze_func(item, set())

    return issues


def run_l0_checks(auto_root: Path, scout_root: Path, quant_root: Path) -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. SPA HTML vs spa_html.js exact byte sync
    for label, html_p, spa_p in (
        ("td_spa_sync", auto_root / "frontend/index.html", auto_root / "worker/src/spa_html.js"),
        ("sd_spa_sync", scout_root / "frontend/index.html", scout_root / "worker/src/spa_html.js"),
    ):
        if not html_p.is_file() or not spa_p.is_file():
            results.append(CheckResult("L0", label, False, f"Missing {html_p} or {spa_p}"))
            continue
        js_cmd = (
            "import fs from 'fs'; import crypto from 'crypto'; import { pathToFileURL } from 'url';"
            f"const html = fs.readFileSync({json.dumps(str(html_p))}, 'utf8');"
            f"const mod = await import(pathToFileURL({json.dumps(str(spa_p))}).href);"
            "const exp = mod.default ?? mod.SPA_HTML ?? mod[Object.keys(mod)[0]];"
            "const h1 = crypto.createHash('sha256').update(html).digest('hex');"
            "const h2 = crypto.createHash('sha256').update(String(exp)).digest('hex');"
            "console.log(JSON.stringify({match: h1===h2, h1: h1.slice(0,16), h2: h2.slice(0,16)}));"
        )
        proc = subprocess.run(["node", "--input-type=module", "-e", js_cmd], capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            results.append(CheckResult("L0", label, False, f"Node ESM import error: {proc.stderr.strip()[:200]}"))
        else:
            info = json.loads(proc.stdout.strip())
            results.append(
                CheckResult(
                    "L0",
                    label,
                    bool(info["match"]),
                    f"html={info['h1']} vs spa_html.js={info['h2']}",
                    info,
                )
            )

    # 2. Trading Desk calendar_data.js sync
    cal_json = auto_root / "src/us_market_calendar.json"
    cal_js = auto_root / "worker/src/calendar_data.js"
    if cal_json.is_file() and cal_js.is_file():
        js_cmd = (
            "import fs from 'fs'; import { pathToFileURL } from 'url';"
            f"const a = JSON.parse(fs.readFileSync({json.dumps(str(cal_json))}, 'utf8'));"
            f"const m = await import(pathToFileURL({json.dumps(str(cal_js))}).href);"
            "const b = m.default ?? m[Object.keys(m)[0]];"
            "console.log(JSON.stringify({match: JSON.stringify(a) === JSON.stringify(b)}));"
        )
        proc = subprocess.run(["node", "--input-type=module", "-e", js_cmd], capture_output=True, text=True, encoding="utf-8")
        ok = proc.returncode == 0 and json.loads(proc.stdout.strip()).get("match") is True
        results.append(CheckResult("L0", "td_calendar_sync", ok, "us_market_calendar.json == calendar_data.js" if ok else proc.stderr[:200]))

    # 3. C-07 19-Theme SSOT across TD Python, TD Worker, and Scout Python
    try:
        td_themes = _extract_python_dict_constant(auto_root / "src/config.py", "ROTATION_THEMES")
        sd_themes = _extract_python_dict_constant(scout_root / "backend/session_rotation.py", "US_ROTATION_THEMES")
        wk_themes = _extract_js_rotation_themes(auto_root / "worker/src/index.js")
        diffs = []
        if td_themes != sd_themes:
            for k in sorted(set(td_themes) | set(sd_themes)):
                if td_themes.get(k) != sd_themes.get(k):
                    diffs.append(f"TD!=SD [{k}]: {td_themes.get(k)} vs {sd_themes.get(k)}")
        if td_themes != wk_themes:
            for k in sorted(set(td_themes) | set(wk_themes)):
                if td_themes.get(k) != wk_themes.get(k):
                    diffs.append(f"TD!=WK [{k}]: {td_themes.get(k)} vs {wk_themes.get(k)}")
        has_vrt = "VRT" in td_themes.get("公用事业与发电", [])
        ok = len(td_themes) == 19 and not diffs and has_vrt
        detail = f"19 themes exact match across TD/WK/SD (VRT={has_vrt})" if ok else "; ".join(diffs[:4])
        results.append(CheckResult("L0", "c07_rotation_themes_ssot", ok, detail))
    except Exception as exc:
        results.append(CheckResult("L0", "c07_rotation_themes_ssot", False, f"Parse error: {exc}"))

    # 4. C-07 Outlier clipping parity across TD Python, TD Worker, Scout Python
    outlier_targets = [
        ("TD_py", auto_root / "src/ingestion/session_rotation.py", r"_robust_theme_change|15\.0"),
        ("TD_worker", auto_root / "worker/src/index.js", r"robustThemeChange|median|15(\.0)?"),
        ("SD_py", scout_root / "backend/session_rotation.py", r"_robust_theme_change|15\.0"),
    ]
    missing_clip = []
    for tag, path, pat in outlier_targets:
        if not path.is_file():
            missing_clip.append(f"{tag}:missing")
            continue
        txt = path.read_text(encoding="utf-8")
        if tag == "TD_worker":
            has_fn = bool(re.search(r"(robustTheme|trimmedMean|outlier|15\.0|Math\.abs\([^)]*-\s*med)", txt, re.I))
            if not has_fn:
                missing_clip.append("TD_worker:missing_outlier_clip")
        elif not re.search(pat, txt):
            missing_clip.append(f"{tag}:missing_outlier_clip")
    results.append(
        CheckResult(
            "L0",
            "c07_outlier_clipping_parity",
            len(missing_clip) == 0,
            "All 3 engines implement outlier clipping" if not missing_clip else ", ".join(missing_clip),
        )
    )

    # 5. Pure-LF check on deploy/*.sh, *.service, .env.example (both repos) and scout requirements*.txt
    crlf_files = []
    for base in (auto_root, scout_root):
        deploy_dir = base / "deploy"
        check_files = list(deploy_dir.glob("*")) if deploy_dir.is_dir() else []
        if base == scout_root:
            for req_name in ("requirements.txt", "requirements.lock.txt"):
                rp = base / req_name
                if rp.is_file():
                    check_files.append(rp)
        for fp in check_files:
            if fp.is_file() and fp.suffix.lower() in {".sh", ".service", ".example", ".txt", ".py"}:
                if b"\r\n" in fp.read_bytes():
                    crlf_files.append(str(fp))
    results.append(
        CheckResult(
            "L0",
            "deploy_and_req_pure_lf",
            len(crlf_files) == 0,
            "All deploy scripts, unit files & requirements are pure LF" if not crlf_files else f"CRLF found in: {crlf_files}",
        )
    )

    # 6. Inline <script> & worker/src/index.js V8 syntax check
    js_errors = []
    for label, html_p in (("td_html", auto_root / "frontend/index.html"), ("sd_html", scout_root / "frontend/index.html")):
        if not html_p.is_file():
            js_errors.append(f"{label}:missing")
            continue
        html = html_p.read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)</script>", html, re.I)
        for idx, code in enumerate(scripts):
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(code)
                tmp_path = tf.name
            try:
                p = subprocess.run(["node", "--check", tmp_path], capture_output=True, text=True, encoding="utf-8")
                if p.returncode != 0:
                    js_errors.append(f"{label}#script{idx}: {p.stderr.strip()[:160]}")
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
    for label, wk_p in (("td_worker", auto_root / "worker/src/index.js"), ("sd_worker", scout_root / "worker/src/index.js")):
        if wk_p.is_file():
            with tempfile.NamedTemporaryFile("w", suffix=".mjs", encoding="utf-8", delete=False) as tf_m:
                tf_m.write(wk_p.read_text(encoding="utf-8"))
                tmp_mjs_p = tf_m.name
            try:
                p = subprocess.run(["node", "--check", tmp_mjs_p], capture_output=True, text=True, encoding="utf-8")
                if p.returncode != 0:
                    js_errors.append(f"{label}: {p.stderr.strip()[:160]}")
            finally:
                Path(tmp_mjs_p).unlink(missing_ok=True)
    results.append(
        CheckResult(
            "L0",
            "frontend_and_worker_js_syntax",
            len(js_errors) == 0,
            "All inline SPA scripts & Worker modules pass node --check" if not js_errors else "; ".join(js_errors),
        )
    )

    # 7. Whole-repo Python AST Scope & UnboundLocalError / NameError static check
    ast_roots = [
        auto_root / "src",
        scout_root / "backend",
        quant_root / "advisor",
    ]
    scanned_files = 0
    scope_issues: list[dict[str, Any]] = []
    for root in ast_roots:
        if not root.is_dir():
            continue
        for pyf in sorted(root.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            scanned_files += 1
            try:
                scope_issues.extend(_audit_python_file_scope(pyf))
            except SyntaxError as exc:
                scope_issues.append({"file": str(pyf), "line": exc.lineno or 0, "func": "<module>", "kind": "SYNTAX_ERROR", "name": str(exc)})
    sample_str = "; ".join(
        f"{Path(it['file']).name}:{it['line']} {it['func']}() [{it['kind']}] {it['name']}"
        for it in scope_issues[:8]
    )
    results.append(
        CheckResult(
            "L0",
            "python_ast_scope_check",
            len(scope_issues) == 0,
            f"Scanned {scanned_files} files across 3 repos, 0 scope/unbound/undefined issues"
            if not scope_issues
            else f"Found {len(scope_issues)} issue(s) across {scanned_files} files: {sample_str}",
            {"scanned_files": scanned_files, "issue_count": len(scope_issues), "issues": scope_issues[:20]},
        )
    )

    # 8. PYTEST_CURRENT_TEST production short-circuit ratchet
    p0_violations = []
    total_raw = 0
    per_file: dict[str, int] = {}
    sd_backend = scout_root / "backend"
    for pyf in sorted(sd_backend.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        cnt = len(re.findall(r"PYTEST_CURRENT_TEST", txt))
        if cnt:
            rel = f"backend/{pyf.name}"
            per_file[rel] = cnt
            total_raw += cnt
            if rel in P0_NO_PYTEST_FILES:
                p0_violations.append(f"{rel}={cnt}")
    pe_path = sd_backend / "picks_engine.py"
    if pe_path.is_file():
        pe_tree = ast.parse(pe_path.read_text(encoding="utf-8"))
        pe_lines = pe_path.read_text(encoding="utf-8").splitlines()
        for node in pe_tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "get_picks_payload":
                body_src = "\n".join(pe_lines[node.lineno - 1 : node.end_lineno])
                if "PYTEST_CURRENT_TEST" in body_src:
                    p0_violations.append("backend/picks_engine.py:get_picks_payload>0")
    ok_ratchet = (len(p0_violations) == 0) and (total_raw <= PYTEST_ENV_CEILING)
    results.append(
        CheckResult(
            "L0",
            "pytest_shortcircuit_ratchet",
            ok_ratchet,
            f"raw_count={total_raw} (ceiling={PYTEST_ENV_CEILING}), p0_violations={p0_violations}",
            {"total_raw": total_raw, "ceiling": PYTEST_ENV_CEILING, "per_file": per_file},
        )
    )

    # 9. Requirements & lockfiles check (tzdata present in Scout Desk)
    sd_req = scout_root / "requirements.txt"
    sd_lock = scout_root / "requirements.lock.txt"
    td_lock = auto_root / "requirements.lock.txt"
    has_tz = sd_req.is_file() and ("tzdata" in sd_req.read_text(encoding="utf-8").lower())
    locks_ok = sd_lock.is_file() and td_lock.is_file() and has_tz
    results.append(
        CheckResult(
            "L0",
            "requirements_lockfiles",
            locks_ok,
            f"td_lock={td_lock.is_file()} sd_lock={sd_lock.is_file()} sd_tzdata={has_tz}",
        )
    )

    return results


def _wait_ready(url: str, timeout_sec: float = 20.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            code, _, _, _ = _http_get(url, timeout=2.0)
            if code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def _start_ephemeral_servers(
    auto_root: Path,
    scout_root: Path,
    quant_root: Path,
) -> tuple[subprocess.Popen[str], subprocess.Popen[str], int, int, Path, Path]:
    td_port = _pick_free_port()
    sd_port = _pick_free_port()

    td_py = auto_root / ".venv/Scripts/python.exe"
    if not td_py.is_file():
        td_py = auto_root / ".venv/bin/python"
    sd_py = quant_root / ".venv/Scripts/python.exe"
    if not sd_py.is_file():
        sd_py = scout_root / ".venv/bin/python"

    td_err_path = Path(tempfile.mktemp(prefix="trust_gate_td_", suffix=".err.log"))
    sd_err_path = Path(tempfile.mktemp(prefix="trust_gate_sd_", suffix=".err.log"))
    td_err_f = open(td_err_path, "w", encoding="utf-8")
    sd_err_f = open(sd_err_path, "w", encoding="utf-8")

    td_env = os.environ.copy()
    td_env.update(
        {
            "DESK_ENABLE_SCHEDULER": "0",
            "DESK_ORIGIN_SECRET": "",
            "DESK_REQUIRE_ORIGIN_SECRET": "0",
            "DESK_HOST": "127.0.0.1",
            "DESK_PORT": str(td_port),
            "PYTHONUTF8": "1",
        }
    )
    td_proc = subprocess.Popen(
        [str(td_py), "-m", "uvicorn", "src.server:app", "--host", "127.0.0.1", "--port", str(td_port), "--log-level", "warning"],
        cwd=str(auto_root),
        env=td_env,
        stdout=subprocess.DEVNULL,
        stderr=td_err_f,
        text=True,
    )
    td_err_f.close()

    sd_env = os.environ.copy()
    sd_env.update(
        {
            "SCOUT_DEPLOY_MODE": "local",
            "SCOUT_PASSCODE": "",
            "SCOUT_READONLY_PASSCODE": "",
            "SCOUT_ORIGIN_SECRET": "",
            "QUANT_DESK_ROOT": str(quant_root),
            "TRADING_DESK_DATA_DIR": str(auto_root / "data"),
            "TQDM_DISABLE": "1",
            "PYTHONUTF8": "1",
        }
    )
    sd_proc = subprocess.Popen(
        [str(sd_py), str(scout_root / "backend/server.py"), "--host", "127.0.0.1", "--port", str(sd_port)],
        cwd=str(scout_root),
        env=sd_env,
        stdout=subprocess.DEVNULL,
        stderr=sd_err_f,
        text=True,
    )
    sd_err_f.close()

    return td_proc, sd_proc, td_port, sd_port, td_err_path, sd_err_path


def _pick_first_symbol(snapshot_path: Path, fallback: str) -> str:
    if not snapshot_path.is_file():
        return fallback
    try:
        obj = json.loads(snapshot_path.read_text(encoding="utf-8"))
        for item in obj.get("top_picks") or []:
            if isinstance(item, dict) and item.get("symbol"):
                return str(item["symbol"]).strip()
    except Exception:
        pass
    return fallback


def run_l1_checks(
    auto_root: Path,
    scout_root: Path,
    td_url: str,
    sd_url: str,
    max_picks_ms: float = 500.0,
) -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. On-disk snapshot JSON sanity
    disk_targets = [
        ("td_disk_state", auto_root / "data/state.json", ("serverSyncedAt", "mainlines")),
        ("td_disk_live", auto_root / "data/live.json", ("updatedAt", "quotes")),
        ("td_disk_news", auto_root / "data/news.json", ("updatedAt", "items")),
    ]
    for name, fp, req_keys in disk_targets:
        if not fp.is_file():
            results.append(CheckResult("L1", name, False, f"Missing {fp}"))
            continue
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
            missing = [k for k in req_keys if k not in obj]
            results.append(CheckResult("L1", name, not missing, f"keys_ok ({fp.stat().st_size}B)" if not missing else f"missing={missing}"))
        except Exception as exc:
            results.append(CheckResult("L1", name, False, f"JSON parse error: {exc}"))

    # 2. Trading Desk full loopback endpoint matrix
    try:
        code, ms, _, body = _http_get(f"{td_url}/", timeout=10.0)
        ok = code == 200 and b"<!DOCTYPE html>" in body[:200]
        results.append(CheckResult("L1", "td_loopback_index", ok, f"HTTP={code} {ms:.1f}ms ({len(body)}B)"))
    except Exception as exc:
        results.append(CheckResult("L1", "td_loopback_index", False, f"Probe error: {exc}"))

    for ep, name in (
        ("/api/health", "td_loopback_health"),
        ("/api/state", "td_loopback_state"),
        ("/api/live", "td_loopback_live"),
        ("/api/live?sym=NVDA", "td_loopback_live_sym"),
        ("/api/news?limit=5", "td_loopback_news"),
    ):
        try:
            code, ms, _, body = _http_get(f"{td_url}{ep}", timeout=10.0)
            j = json.loads(body.decode("utf-8"))
            ok = code == 200 and isinstance(j, dict)
            extra = ""
            if ep == "/api/health":
                missing_c06 = [k for k in ("ok", "build_sha", "spa_sha256", "quietSkipsCount") if k not in j]
                ok = ok and j.get("ok") is True and not missing_c06
                extra = f" build_sha={j.get('build_sha')} spa={j.get('spa_sha256')} quietSkips={j.get('quietSkipsCount')}"
                if missing_c06:
                    extra += f" missing_C06={missing_c06}"
            results.append(CheckResult("L1", name, ok, f"HTTP={code} {ms:.1f}ms ({len(body)}B){extra}"))
        except Exception as exc:
            results.append(CheckResult("L1", name, False, f"Probe error: {exc}"))

    # 3. Scout Desk core loopback probes (including C-04 latency <500ms and ledger non-crash)
    for ep, name, latency_limit in (
        ("/api/health", "sd_loopback_health", 500.0),
        ("/api/auth/status", "sd_loopback_auth_status", 500.0),
        ("/api/picks?market=US", "sd_loopback_picks_us", max_picks_ms),
        ("/api/picks?market=CN", "sd_loopback_picks_cn", max_picks_ms),
        ("/api/picks/ledger?market=US", "sd_loopback_ledger_us", 3000.0),
        ("/api/picks/ledger?market=CN", "sd_loopback_ledger_cn", 3000.0),
    ):
        try:
            code, ms, _, body = _http_get(f"{sd_url}{ep}", timeout=10.0)
            j = json.loads(body.decode("utf-8"))
            ok = code == 200 and isinstance(j, dict) and (ms <= latency_limit)
            extra = ""
            if ep == "/api/health":
                missing_c06 = [k for k in ("ok", "build_sha", "spa_sha256") if k not in j]
                ok = ok and j.get("ok") is True and not missing_c06
                extra = f" build_sha={j.get('build_sha')} spa={j.get('spa_sha256')}"
                if missing_c06:
                    extra += f" missing_C06={missing_c06}"
            elif ep.startswith("/api/picks?"):
                has_top_radar = "intraday_radar" in j
                ok = ok and has_top_radar
                extra = f" top_intraday_radar={has_top_radar} limit={latency_limit:.0f}ms"
            results.append(CheckResult("L1", name, ok, f"HTTP={code} {ms:.1f}ms ({len(body)}B){extra}"))
        except Exception as exc:
            results.append(CheckResult("L1", name, False, f"Probe error: {exc}"))

    # 4. Real Scout Desk /api/stock/<SYMBOL> live diagnosis probe matrix (closes SPOT UnboundLocalError blind spot!)
    us_top1 = _pick_first_symbol(scout_root / "data/daily_picks/latest_US.json", "SPOT")
    cn_top1 = _pick_first_symbol(scout_root / "data/daily_picks/latest_CN.json", "600519.SH")
    stock_symbols: list[tuple[str, str]] = []
    seen_syms: set[str] = set()
    for sym, tag in (
        ("SPOT", "spot"),
        (us_top1, "us_top1"),
        (cn_top1, "cn_top1"),
        ("SNDK", "sndk"),
        ("XLK", "xlk_etf"),
    ):
        u = sym.upper()
        if u not in seen_syms:
            seen_syms.add(u)
            stock_symbols.append((sym, tag))

    for sym, tag in stock_symbols:
        enc = urllib.parse.quote(sym, safe="")
        try:
            code, ms, _, body = _http_get(f"{sd_url}/api/stock/{enc}", timeout=45.0)
            j = json.loads(body.decode("utf-8"))
            err_txt = str(j.get("error") or "")
            diag = j.get("diagnosis") if isinstance(j.get("diagnosis"), dict) else {}
            chart = j.get("chart") if isinstance(j.get("chart"), dict) else {}
            diag_sym = str(diag.get("symbol") or "").strip()
            diag_action = str(diag.get("action") or "").strip()
            diag_label = str(diag.get("action_label") or "").strip()
            diag_asset = str(diag.get("asset_class") or "").strip()
            diag_score = diag.get("fusion_score")
            has_core_diag = bool(diag_sym and diag_action and diag_label and chart)
            ok = code == 200 and isinstance(j, dict) and j.get("ok") is True and not err_txt and has_core_diag
            extra = f" sym={diag_sym or sym} action={diag_action or 'MISSING'} label={diag_label or 'MISSING'} asset={diag_asset or '-'} score={diag_score}"
            if not has_core_diag and not err_txt:
                extra += " missing_core_diagnosis_or_chart"
            if err_txt:
                extra += f" error={err_txt[:140]}"
            results.append(CheckResult("L1", f"sd_loopback_stock_{tag}", ok, f"HTTP={code} {ms:.1f}ms ({len(body)}B){extra}"))
        except Exception as exc:
            results.append(CheckResult("L1", f"sd_loopback_stock_{tag}", False, f"sym={sym} Probe error: {exc}"))

    # Invalid ticker boundary: must return graceful JSON (404 / ok=False), NEVER 500 or crash
    try:
        code, ms, _, body = _http_get(f"{sd_url}/api/stock/INVALID_NO_SUCH_TICKER_999", timeout=15.0)
        j = json.loads(body.decode("utf-8"))
        ok = code in (400, 404, 200) and code != 500 and isinstance(j, dict) and j.get("ok") is False
        results.append(CheckResult("L1", "sd_loopback_stock_invalid_graceful", ok, f"HTTP={code} {ms:.1f}ms ok={j.get('ok')} err={str(j.get('error') or '')[:80]}"))
    except Exception as exc:
        results.append(CheckResult("L1", "sd_loopback_stock_invalid_graceful", False, f"Probe error: {exc}"))

    return results


def run_l2_browser_checks(
    scout_root: Path,
    td_url: str,
    sd_url: str,
    screenshots_dir: str = "",
) -> list[CheckResult]:
    script = scout_root / "scripts/browser_e2e_smoke.mjs"
    cmd = ["node", str(script), "--td-url", f"{td_url}/", "--sd-url", f"{sd_url}/", "--json"]
    if screenshots_dir:
        cmd.extend(["--screenshots-dir", screenshots_dir])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=150)
    results: list[CheckResult] = []
    try:
        payload = json.loads(proc.stdout)
        for item in payload.get("checks", []):
            detail_parts = []
            if "overflowPx" in item:
                detail_parts.append(f"overflow={item['overflowPx']}px")
            if item.get("pageErrors"):
                detail_parts.append(f"pageErrors={item['pageErrors'][:2]}")
            if item.get("consoleErrors"):
                detail_parts.append(f"consoleErrors={item['consoleErrors'][:2]}")
            if item.get("leakedEnums"):
                detail_parts.append(f"leaked={[x['token'] for x in item['leakedEnums']]}")
            if item.get("name") == "scout_top_pick_click_diagnosis":
                detail_parts.append(
                    f"clicked={item.get('clickedSym')!r} hasErrBanner={item.get('hasErrBanner')} hasErrText={item.get('hasErrText')} tickerRendered={item.get('tickerRendered')}"
                )
            if item.get("name") == "scout_history_roundtrip":
                detail_parts.append(
                    f"skipped={item.get('skipped')} afterReturn={item.get('afterReturn')!r} stateDate={item.get('stateDate')!r}"
                )
            if item.get("name") == "scout_502_degradation":
                detail_parts.append(
                    f"falseEmpty={item.get('hasFalseEmptyWatchlist')} stuckLoading={item.get('stuckLoading')} recoveryCue={item.get('hasRecoveryCue')}"
                )
            results.append(CheckResult("L2", item.get("name", "browser_check"), bool(item.get("ok")), " | ".join(detail_parts) or "ok", item))
        if not results:
            results.append(CheckResult("L2", "browser_e2e_smoke", False, f"No checks returned: {proc.stderr[:240]}"))
    except Exception as exc:
        results.append(CheckResult("L2", "browser_e2e_smoke", False, f"Failed parsing E2E output ({exc}): stdout={proc.stdout[:200]} stderr={proc.stderr[:200]}"))
    return results


def run_l3_live_checks(auto_root: Path, scout_root: Path) -> list[CheckResult]:
    results: list[CheckResult] = []
    td_local_sha = _sha256_bytes((auto_root / "frontend/index.html").read_bytes())[:16]
    sd_local_sha = _sha256_bytes((scout_root / "frontend/index.html").read_bytes())[:16]

    for name, url, exp_sha in (
        ("live_td_worker_html", f"{TD_WORKER_URL}/", td_local_sha),
        ("live_sd_worker_html", f"{SD_WORKER_URL}/", sd_local_sha),
    ):
        try:
            code, ms, hdrs, body = _http_get(url, timeout=12.0)
            got_sha = _sha256_bytes(body)[:16]
            x_spa = hdrs.get("x-spa-etag", "")
            ok = code == 200 and got_sha == exp_sha
            results.append(
                CheckResult("L3", name, ok, f"HTTP={code} {ms:.0f}ms local={exp_sha} live={got_sha} X-Spa-Etag={x_spa or 'missing'}")
            )
        except Exception as exc:
            results.append(CheckResult("L3", name, False, f"Error: {exc}"))

    for name, url in (
        ("live_td_worker_health", f"{TD_WORKER_URL}/api/health"),
        ("live_sd_worker_health", f"{SD_WORKER_URL}/api/health"),
    ):
        try:
            code, ms, _, body = _http_get(url, timeout=12.0)
            j = json.loads(body.decode("utf-8"))
            ok = code == 200 and j.get("ok") is True
            results.append(
                CheckResult(
                    "L3",
                    name,
                    ok,
                    f"HTTP={code} {ms:.0f}ms build_sha={j.get('build_sha')} spa={j.get('spa_sha256')} stateAgeMin={j.get('stateAgeMinutes')}",
                )
            )
        except Exception as exc:
            results.append(CheckResult("L3", name, False, f"Error: {exc}"))

    for name, url in (
        ("live_td_origin_guard_403", f"{TD_ORIGIN_URL}/api/health"),
        ("live_sd_origin_guard_403", f"{SD_ORIGIN_URL}/api/health"),
    ):
        try:
            code, ms, _, _ = _http_get(url, timeout=10.0)
            ok = code == 403
            results.append(CheckResult("L3", name, ok, f"HTTP={code} {ms:.0f}ms (expected 403 Forbidden origin)"))
        except Exception as exc:
            results.append(CheckResult("L3", name, False, f"Error: {exc}"))

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-Desk Automated Trust Gate (L0-L3)")
    parser.add_argument("--automation-dir", type=Path, default=AUTOMATION_ROOT_DEFAULT)
    parser.add_argument("--scout-dir", type=Path, default=SCOUT_ROOT_DEFAULT)
    parser.add_argument("--quant-dir", type=Path, default=QUANT_ROOT_DEFAULT)
    parser.add_argument("--layers", default="L0,L1,L2", help="Comma-separated layers from L0,L1,L2,L3")
    parser.add_argument("--live-check", action="store_true", help="Include read-only L3 live VPS/Worker drift check")
    parser.add_argument("--skip-browser", action="store_true", help="Skip L2 headless browser smoke")
    parser.add_argument("--max-picks-ms", type=float, default=500.0, help="Max allowed loopback latency for /api/picks")
    parser.add_argument("--screenshots-dir", default="", help="Optional dir to save L2 verification screenshots")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args()

    wanted = {x.strip().upper() for x in args.layers.split(",") if x.strip()}
    if args.live_check:
        wanted.add("L3")
    if args.skip_browser:
        wanted.discard("L2")

    all_results: list[CheckResult] = []

    if "L0" in wanted:
        all_results.extend(run_l0_checks(args.automation_dir, args.scout_dir, args.quant_dir))

    if "L1" in wanted or "L2" in wanted:
        td_proc, sd_proc, td_port, sd_port, td_err_p, sd_err_p = _start_ephemeral_servers(
            args.automation_dir, args.scout_dir, args.quant_dir
        )
        td_url = f"http://127.0.0.1:{td_port}"
        sd_url = f"http://127.0.0.1:{sd_port}"
        try:
            td_up = _wait_ready(f"{td_url}/api/health", timeout_sec=20.0)
            sd_up = _wait_ready(f"{sd_url}/api/health", timeout_sec=20.0)
            if not td_up or not sd_up:
                err_hint = []
                if not td_up and td_err_p.is_file():
                    err_hint.append("td_err=" + td_err_p.read_text(encoding="utf-8", errors="replace").strip()[-240:])
                if not sd_up and sd_err_p.is_file():
                    err_hint.append("sd_err=" + sd_err_p.read_text(encoding="utf-8", errors="replace").strip()[-240:])
                all_results.append(
                    CheckResult(
                        "L1",
                        "ephemeral_servers_boot",
                        False,
                        f"td_up={td_up} (port {td_port}), sd_up={sd_up} (port {sd_port}) " + " | ".join(err_hint),
                    )
                )
            else:
                if "L1" in wanted:
                    all_results.extend(run_l1_checks(args.automation_dir, args.scout_dir, td_url, sd_url, max_picks_ms=args.max_picks_ms))
                if "L2" in wanted:
                    all_results.extend(run_l2_browser_checks(args.scout_dir, td_url, sd_url, screenshots_dir=args.screenshots_dir))
        finally:
            for proc in (td_proc, sd_proc):
                try:
                    proc.terminate()
                except Exception:
                    pass
            for proc in (td_proc, sd_proc):
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            for ep in (td_err_p, sd_err_p):
                try:
                    ep.unlink(missing_ok=True)
                except OSError:
                    pass

    if "L3" in wanted:
        all_results.extend(run_l3_live_checks(args.automation_dir, args.scout_dir))

    overall_ok = all(r.ok for r in all_results)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": overall_ok,
                    "passed": sum(1 for r in all_results if r.ok),
                    "failed": sum(1 for r in all_results if not r.ok),
                    "results": [asdict(r) for r in all_results],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print("=== Cross-Desk Trust Gate Report ===")
        for r in all_results:
            tag = "PASS" if r.ok else "FAIL"
            print(f"  [{r.layer}][{tag}] {r.name}: {r.detail}")
        print(f"SUMMARY: {sum(1 for r in all_results if r.ok)}/{len(all_results)} passed | OVERALL={'PASS' if overall_ok else 'FAIL'}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
