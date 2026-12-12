"""Executable static guardrails & contract lint tests for Stock Scout Desk.

Enforces:
1. Read-only research boundary ('只研不交易'): forbids live broker/order-execution SDKs & order calls.
2. Secret hygiene: forbids hardcoded API keys/tokens/passcodes in source, worker, and deploy files.
3. LF-only line endings on Linux shell scripts, systemd units, and .env.example.
4. Clean Python AST syntax across backend/, scripts/, .agents/, and tests/.
5. Exact frontend/index.html <-> worker/src/spa_html.js parity.
6. Clean JS syntax via node --check on worker/src/index.js and frontend/index.html inline scripts.
7. Valid US/CN market calendar JSON and cross-desk US calendar parity when trading desk repo is present.
8. No stale repo-relative code path references inside README.md / AGENTS.md.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.deploy_worker import FRONTEND_HTML, WORKER_INDEX_JS, WORKER_SPA_JS

REPO_ROOT = Path(__file__).resolve().parent.parent
def _resolve_trading_desk_us_calendar() -> Path:
    import os
    candidates = []
    env_root = os.environ.get("TRADING_DESK_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root) / "src" / "us_market_calendar.json")
    candidates.extend([
        REPO_ROOT.parent / "stock-trading-desk" / "src" / "us_market_calendar.json",
        REPO_ROOT.parent / "automation" / "src" / "us_market_calendar.json",
        Path(r"E:\Antigravity资料库\股市投研\automation\src\us_market_calendar.json"),
    ])
    for c in candidates:
        if c.is_file():
            return c
    return candidates[-1]


TRADING_DESK_US_CALENDAR = _resolve_trading_desk_us_calendar()

FORBIDDEN_BROKER_MODULES = frozenset({
    "ib_insync",
    "ibapi",
    "alpaca_trade_api",
    "alpaca",
    "ccxt",
    "robin_stocks",
    "futu",
    "xtquant",
    "qmt",
})

FORBIDDEN_ORDER_CALLS = frozenset({
    "placeOrder",
    "place_order",
    "submit_order",
    "create_order",
    "cancelOrder",
    "cancel_order",
})

SECRET_PATTERNS = (
    re.compile(r"""(?:DEEPSEEK_API_KEY|GEMINI_API_KEY|CF_API_TOKEN|SCOUT_ORIGIN_SECRET)\s*=\s*["'][A-Za-z0-9_\-]{16,}["']"""),
    re.compile(r"""["']sk-[A-Za-z0-9]{20,}["']"""),
    re.compile(r"""["']AIza[0-9A-Za-z\-_]{30,}["']"""),
)

BACKTICK_REPO_PATH_RE = re.compile(
    r"`((?:backend|scripts|frontend|worker|deploy|tests)/[A-Za-z0-9_./-]+)`"
)


def _iter_python_files(dirs: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        base = REPO_ROOT / d
        if not base.exists():
            continue
        for p in base.rglob("*.py"):
            if "__pycache__" in p.parts or ".venv" in p.parts:
                continue
            files.append(p)
    return sorted(files)


def test_read_only_no_live_broker_execution_imports_or_calls() -> None:
    violations: list[str] = []
    for py_file in _iter_python_files(("backend", "scripts")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".", 1)[0]
                    if root_mod in FORBIDDEN_BROKER_MODULES:
                        violations.append(f"{rel}:{node.lineno} imports forbidden broker module '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".", 1)[0]
                if root_mod in FORBIDDEN_BROKER_MODULES:
                    violations.append(f"{rel}:{node.lineno} imports from forbidden broker module '{node.module}'")
            elif isinstance(node, ast.Call):
                func = node.func
                call_name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
                if call_name in FORBIDDEN_ORDER_CALLS:
                    violations.append(f"{rel}:{node.lineno} calls forbidden order API '{call_name}'")
    assert not violations, "Read-only research guardrail violated:\n" + "\n".join(violations)


def test_no_hardcoded_api_secrets() -> None:
    scan_roots = ("backend", "scripts", "deploy", "worker")
    exts = {".py", ".js", ".cjs", ".yml", ".yaml", ".sh", ".toml"}
    violations: list[str] = []
    for root_name in scan_roots:
        base = REPO_ROOT / root_name
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix not in exts or "__pycache__" in p.parts:
                continue
            if p.name == "spa_html.js":
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            rel = p.relative_to(REPO_ROOT).as_posix()
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    violations.append(f"{rel}: matches secret pattern {pat.pattern}")
    assert not violations, "Hardcoded secret detected:\n" + "\n".join(violations)


def test_lf_only_on_linux_deploy_files() -> None:
    targets: list[Path] = []
    deploy_dir = REPO_ROOT / "deploy"
    if deploy_dir.exists():
        targets.extend(deploy_dir.glob("*.sh"))
        targets.extend(deploy_dir.glob("*.service"))
        targets.extend(deploy_dir.glob(".env.example"))
    crlf_files = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in sorted(targets)
        if b"\r\n" in p.read_bytes()
    ]
    assert not crlf_files, f"CRLF detected in Linux deploy files (must be LF): {crlf_files}"


def test_all_python_files_parse_cleanly() -> None:
    for py_file in _iter_python_files(("backend", "scripts", ".agents", "tests")):
        src = py_file.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_file))


def test_worker_spa_html_in_sync_with_frontend() -> None:
    assert FRONTEND_HTML.is_file(), f"Missing {FRONTEND_HTML}"
    if not (REPO_ROOT / "worker").is_dir():
        return
    assert WORKER_SPA_JS.is_file(), f"Missing {WORKER_SPA_JS}; run: python scripts/deploy_worker.py --sync-only"
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    expected = f"const INDEX_HTML = {json.dumps(html, ensure_ascii=False)};\nexport default INDEX_HTML;\n"
    actual = WORKER_SPA_JS.read_text(encoding="utf-8")
    assert actual == expected, (
        "worker/src/spa_html.js is out of sync with frontend/index.html. "
        "Run: python scripts/deploy_worker.py --sync-only"
    )


def test_worker_index_js_and_frontend_inline_scripts_parse_cleanly() -> None:
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
    assert scripts, "Expected inline <script> block in frontend/index.html"
    assert not re.search(r"""onerror\s*=\s*["']?alert\(""", html, flags=re.IGNORECASE)

    node_bin = shutil.which("node")
    if not node_bin:
        return

    # 1) Check frontend inline JS syntax
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write("\n".join(scripts))
        tmp_js = Path(tf.name)
    try:
        proc = subprocess.run([node_bin, "--check", str(tmp_js)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"frontend/index.html inline JS syntax error:\n{proc.stderr}"
    finally:
        tmp_js.unlink(missing_ok=True)

    # 2) Check worker/src/index.js syntax (ESM) when worker/ is present
    if not (REPO_ROOT / "worker").is_dir():
        return
    assert WORKER_INDEX_JS.is_file(), f"Missing {WORKER_INDEX_JS}"
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", encoding="utf-8", delete=False) as tf_w:
        tf_w.write(WORKER_INDEX_JS.read_text(encoding="utf-8"))
        tmp_mjs = Path(tf_w.name)
    try:
        proc_w = subprocess.run([node_bin, "--check", str(tmp_mjs)], capture_output=True, text=True, check=False)
        assert proc_w.returncode == 0, f"worker/src/index.js syntax error:\n{proc_w.stderr}"
    finally:
        tmp_mjs.unlink(missing_ok=True)


def test_market_calendar_json_valid_and_us_parity_with_trading_desk() -> None:
    us_cal_path = REPO_ROOT / "backend" / "us_market_calendar.json"
    cn_cal_path = REPO_ROOT / "backend" / "cn_market_calendar.json"
    us_cal = json.loads(us_cal_path.read_text(encoding="utf-8"))
    cn_cal = json.loads(cn_cal_path.read_text(encoding="utf-8"))
    assert isinstance(us_cal, dict) and us_cal, "us_market_calendar.json must be a non-empty JSON object"
    assert isinstance(cn_cal, dict) and cn_cal, "cn_market_calendar.json must be a non-empty JSON object"

    if TRADING_DESK_US_CALENDAR.is_file():
        td_cal = json.loads(TRADING_DESK_US_CALENDAR.read_text(encoding="utf-8"))
        assert us_cal == td_cal, (
            "backend/us_market_calendar.json drifted from automation/src/us_market_calendar.json"
        )


def test_root_docs_do_not_reference_missing_repo_paths() -> None:
    missing: list[str] = []
    for doc_name in ("README.md", "AGENTS.md"):
        doc_path = REPO_ROOT / doc_name
        if not doc_path.is_file():
            continue
        text = doc_path.read_text(encoding="utf-8")
        for match in BACKTICK_REPO_PATH_RE.finditer(text):
            rel = match.group(1).rstrip("/")
            if "*" in rel or "<" in rel:
                continue
            if not (REPO_ROOT / rel).exists():
                missing.append(f"{doc_name} references missing path `{rel}`")
    assert not missing, "Stale doc references detected:\n" + "\n".join(missing)


def test_pytest_current_test_ast_ratchet_zero_in_p0_files() -> None:
    """P0 core files MUST have strictly 0 native PYTEST_CURRENT_TEST bypasses; total backend count is ratcheted <= 34."""
    p0_files = (
        "picks_engine.py",
        "trading_desk_bridge.py",
        "us_realtime_engine.py",
        "cn_realtime_engine.py",
    )
    backend_dir = REPO_ROOT / "backend"
    counts: dict[str, int] = {}
    for py_path in sorted(backend_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        cnt = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == "PYTEST_CURRENT_TEST"
        )
        counts[py_path.name] = cnt

    for p0_name in p0_files:
        assert counts.get(p0_name, 0) == 0, (
            f"P0 file backend/{p0_name} MUST have 0 PYTEST_CURRENT_TEST branches, found {counts.get(p0_name)}"
        )

    total = sum(counts.values())
    assert total <= 34, f"PYTEST_CURRENT_TEST ratchet exceeded ({total} > 34): { {k: v for k, v in counts.items() if v} }"


def test_us_rotation_themes_parity_with_trading_desk_config() -> None:
    """Contract C-07: Scout Desk US_ROTATION_THEMES must stay 100% aligned with Trading Desk ROTATION_THEMES."""
    td_cfg_path = TRADING_DESK_US_CALENDAR.parent / "config.py"
    if not td_cfg_path.is_file():
        return
    from backend.session_rotation import US_ROTATION_THEMES

    tree = ast.parse(td_cfg_path.read_text(encoding="utf-8"), filename=str(td_cfg_path))
    td_themes: dict[str, tuple[str, ...]] | None = None
    for node in tree.body:
        target_name = None
        val_node = None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "ROTATION_THEMES":
                    target_name = t.id
                    val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "ROTATION_THEMES":
            target_name = node.target.id
            val_node = node.value
        if target_name and val_node is not None:
            raw = ast.literal_eval(val_node)
            td_themes = {str(k): tuple(v) for k, v in raw.items()}
            break
    assert td_themes is not None, "Could not locate ROTATION_THEMES in Trading Desk src/config.py"
    assert US_ROTATION_THEMES == td_themes, (
        "Contract C-07 drift: backend/session_rotation.py US_ROTATION_THEMES != Trading Desk ROTATION_THEMES"
    )


def test_backend_and_advisor_ast_scope_zero_unbound_locals() -> None:
    """Static AST dataflow gate: block any UnboundLocalError / undefined identifier across backend/*.py & advisor/*.py."""
    import builtins

    builtin_names = set(dir(builtins)) | {
        "__file__", "__name__", "__doc__", "__package__", "__spec__", "__cached__", "__annotations__",
    }

    def _scan_file(py_path: Path) -> list[str]:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        mod_names = set(builtin_names)

        def _collect_mod(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    mod_names.add(st.name)
                elif isinstance(st, ast.Import):
                    for a in st.names:
                        mod_names.add(a.asname or a.name.split(".")[0])
                elif isinstance(st, ast.ImportFrom):
                    for a in st.names:
                        if a.name != "*":
                            mod_names.add(a.asname or a.name)
                elif isinstance(st, ast.Assign):
                    for t in st.targets:
                        for sub in ast.walk(t):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                mod_names.add(sub.id)
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    mod_names.add(st.target.id)
                elif isinstance(st, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                    for attr in ("body", "orelse", "finalbody"):
                        sb = getattr(st, attr, None)
                        if sb:
                            _collect_mod(sb)
                    if isinstance(st, ast.Try):
                        for h in st.handlers:
                            if h.name:
                                mod_names.add(h.name)
                            _collect_mod(h.body)

        _collect_mod(tree.body)
        errs: list[str] = []

        def _check_fn(fn: ast.AST, outer: set[str], prefix: str = "") -> None:
            fname = f"{prefix}{getattr(fn, 'name', '<fn>')}"
            args: set[str] = set()
            if hasattr(fn, "args"):
                for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
                    args.add(a.arg)
                if fn.args.vararg:
                    args.add(fn.args.vararg.arg)
                if fn.args.kwarg:
                    args.add(fn.args.kwarg.arg)
            g_nl: set[str] = set()
            l_writes: set[str] = set()

            def _collect_l(nodes: list[ast.AST]) -> None:
                for st in nodes:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        l_writes.add(st.name)
                        continue
                    if isinstance(st, (ast.Global, ast.Nonlocal)):
                        g_nl.update(st.names)
                        continue
                    if isinstance(st, ast.Import):
                        for a in st.names:
                            l_writes.add(a.asname or a.name.split(".")[0])
                        continue
                    if isinstance(st, ast.ImportFrom):
                        for a in st.names:
                            if a.name != "*":
                                l_writes.add(a.asname or a.name)
                        continue
                    if isinstance(st, ast.ExceptHandler) and st.name:
                        l_writes.add(st.name)
                    if isinstance(st, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        for sub in ast.walk(st):
                            if isinstance(sub, ast.NamedExpr):
                                l_writes.add(sub.target.id)
                        continue
                    if isinstance(st, ast.Name) and isinstance(st.ctx, ast.Store):
                        l_writes.add(st.id)
                        continue
                    _collect_l(list(ast.iter_child_nodes(st)))

            _collect_l(fn.body)
            l_writes -= g_nl
            env_outer = outer | args | l_writes

            def _eval(expr: ast.AST | None, definite: set[str], extra: set[str]) -> None:
                if expr is None:
                    return
                if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
                    nm = expr.id
                    if nm in extra:
                        return
                    if nm in l_writes and nm not in args and nm not in definite:
                        errs.append(f"{py_path.name}:{expr.lineno} {fname} UNBOUND_LOCAL `{nm}`")
                    elif nm not in l_writes and nm not in args and nm not in outer and nm not in g_nl:
                        errs.append(f"{py_path.name}:{expr.lineno} {fname} UNDEFINED `{nm}`")
                    return
                if isinstance(expr, ast.NamedExpr):
                    _eval(expr.value, definite, extra)
                    definite.add(expr.target.id)
                    return
                if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    cs = set(extra)
                    for gen in expr.generators:
                        _eval(gen.iter, definite, cs)
                        for sub in ast.walk(gen.target):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                cs.add(sub.id)
                        for ifc in gen.ifs:
                            _eval(ifc, definite, cs)
                    if isinstance(expr, ast.DictComp):
                        _eval(expr.key, definite, cs)
                        _eval(expr.value, definite, cs)
                    else:
                        _eval(expr.elt, definite, cs)
                    return
                if isinstance(expr, ast.Lambda):
                    la = {a.arg for a in list(expr.args.posonlyargs) + list(expr.args.args) + list(expr.args.kwonlyargs)}
                    if expr.args.vararg:
                        la.add(expr.args.vararg.arg)
                    if expr.args.kwarg:
                        la.add(expr.args.kwarg.arg)
                    for d in expr.args.defaults + [x for x in expr.args.kw_defaults if x is not None]:
                        _eval(d, definite, extra)
                    _eval(expr.body, definite, extra | la)
                    return
                if isinstance(expr, ast.IfExp):
                    _eval(expr.test, definite, extra)
                    _eval(expr.body, set(definite), extra)
                    _eval(expr.orelse, set(definite), extra)
                    return
                if isinstance(expr, ast.BoolOp):
                    td = set(definite)
                    for v in expr.values:
                        _eval(v, td, extra)
                    return
                for ch in ast.iter_child_nodes(expr):
                    _eval(ch, definite, extra)

            def _bind(t: ast.AST, definite: set[str]) -> None:
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                    definite.add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for el in t.elts:
                        _bind(el, definite)
                elif isinstance(t, ast.Starred):
                    _bind(t.value, definite)
                elif isinstance(t, ast.Subscript):
                    _eval(t.value, definite, set())
                    _eval(t.slice, definite, set())
                elif isinstance(t, ast.Attribute):
                    _eval(t.value, definite, set())

            def _walk(stmts: list[ast.stmt], definite: set[str]) -> tuple[set[str], bool]:
                cur = set(definite)
                term = False
                for st in stmts:
                    if term:
                        break
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for d in st.decorator_list + st.args.defaults + [x for x in st.args.kw_defaults if x is not None]:
                            _eval(d, cur, set())
                        cur.add(st.name)
                        _check_fn(st, env_outer, prefix=fname + ".")
                    elif isinstance(st, ast.ClassDef):
                        for d in st.decorator_list + st.bases:
                            _eval(d, cur, set())
                        cur.add(st.name)
                        for m in st.body:
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                _check_fn(m, env_outer, prefix=fname + "." + st.name + ".")
                    elif isinstance(st, ast.Assign):
                        _eval(st.value, cur, set())
                        for t in st.targets:
                            _bind(t, cur)
                    elif isinstance(st, ast.AnnAssign):
                        if st.value is not None:
                            _eval(st.value, cur, set())
                            _bind(st.target, cur)
                    elif isinstance(st, ast.AugAssign):
                        if isinstance(st.target, ast.Name) and st.target.id in l_writes and st.target.id not in args and st.target.id not in cur:
                            errs.append(f"{py_path.name}:{st.lineno} {fname} UNBOUND_AUG `{st.target.id}`")
                        else:
                            _eval(st.target, cur, set())
                        _eval(st.value, cur, set())
                        _bind(st.target, cur)
                    elif isinstance(st, (ast.Import, ast.ImportFrom)):
                        for a in st.names:
                            if a.name != "*":
                                cur.add(a.asname or a.name.split(".")[0])
                    elif isinstance(st, ast.If):
                        _eval(st.test, cur, set())
                        b1, t1 = _walk(st.body, set(cur))
                        b2, t2 = _walk(st.orelse, set(cur)) if st.orelse else (set(cur), False)
                        if t1 and t2:
                            term = True
                        elif t1:
                            cur = b2
                        elif t2:
                            cur = b1
                        else:
                            cur = b1 & b2
                    elif isinstance(st, (ast.For, ast.AsyncFor)):
                        _eval(st.iter, cur, set())
                        bi = set(cur)
                        _bind(st.target, bi)
                        _walk(st.body, bi)
                        if st.orelse:
                            _walk(st.orelse, set(cur))
                    elif isinstance(st, ast.While):
                        _eval(st.test, cur, set())
                        _walk(st.body, set(cur))
                        if st.orelse:
                            _walk(st.orelse, set(cur))
                    elif isinstance(st, (ast.With, ast.AsyncWith)):
                        for it in st.items:
                            _eval(it.context_expr, cur, set())
                            if it.optional_vars is not None:
                                _bind(it.optional_vars, cur)
                        cur, term = _walk(st.body, cur)
                    elif isinstance(st, ast.Try):
                        bt, tt = _walk(st.body, set(cur))
                        if st.orelse and not tt:
                            bt, tt = _walk(st.orelse, bt)
                        outs = [] if tt else [bt]
                        for h in st.handlers:
                            if h.type:
                                _eval(h.type, cur, set())
                            hi = set(cur)
                            if h.name:
                                hi.add(h.name)
                            bh, th = _walk(h.body, hi)
                            if not th:
                                outs.append(bh)
                        if not outs:
                            term = True
                        else:
                            cur = set.intersection(*outs)
                        if st.finalbody:
                            cur, tf = _walk(st.finalbody, set(cur))
                            if tf:
                                term = True
                    elif isinstance(st, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                        for ch in ast.iter_child_nodes(st):
                            _eval(ch, cur, set())
                        term = True
                    elif isinstance(st, ast.Expr):
                        _eval(st.value, cur, set())
                    elif isinstance(st, ast.Assert):
                        _eval(st.test, cur, set())
                        if st.msg:
                            _eval(st.msg, cur, set())
                    elif isinstance(st, ast.Delete):
                        for t in st.targets:
                            if isinstance(t, ast.Name):
                                cur.discard(t.id)
                return cur, term

            _walk(fn.body, set(args))

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_fn(node, mod_names)
            elif isinstance(node, ast.ClassDef):
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _check_fn(m, mod_names, prefix=node.name + ".")
        return errs

    dirs = [REPO_ROOT / "backend"]
    bundled_q_adv = REPO_ROOT / "quant-research-desk" / "advisor"
    q_adv = bundled_q_adv if bundled_q_adv.is_dir() else (REPO_ROOT.parent / "quant-research-desk" / "advisor")
    if q_adv.is_dir():
        dirs.append(q_adv)
    all_errs: list[str] = []
    for d in dirs:
        for p in sorted(d.glob("*.py")):
            all_errs.extend(_scan_file(p))
    assert not all_errs, "AST scope/UnboundLocalError hazards detected:\n" + "\n".join(all_errs)


# ---------------------------------------------------------------------------
# Anti-Half-Wired-Engineering Deterministic Gates (4 Hard Enforcements)
# ---------------------------------------------------------------------------


def _is_type_checking_guard(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING") or (
        isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
    )


def _collect_type_checking_ids(tree: ast.AST) -> set[int]:
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    skipped.add(id(sub))
    return skipped


def _collect_dunder_all_exports(tree: ast.Module) -> set[str]:
    exported: set[str] = set()

    def _extract_strs(val: ast.AST) -> set[str]:
        out: set[str] = set()
        if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
            for elt in val.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    out.add(elt.value)
        elif isinstance(val, ast.Constant) and isinstance(val.value, str):
            out.add(val.value)
        return out

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            exported |= _extract_strs(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__" and node.value is not None:
            exported |= _extract_strs(node.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            exported |= _extract_strs(node.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "__all__"
            and node.func.attr in {"append", "extend"}
            and node.args
        ):
            exported |= _extract_strs(node.args[0])
    return exported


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


def test_zero_unused_imports_in_backend() -> None:
    """Gate 1: AST scan of backend/*.py blocking any imported symbol with zero AST references (excluding __all__ / TYPE_CHECKING)."""
    violations: list[str] = []
    for py_file in sorted((REPO_ROOT / "backend").glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tc_ids = _collect_type_checking_ids(tree)
        dunder_all = _collect_dunder_all_exports(tree)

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
                            violations.append(
                                f"{rel}:{node.lineno} unused import `{alias.asname}` (from `import {alias.name} as {alias.asname}`)"
                            )
                    elif "." in alias.name:
                        if alias.name not in dotted_chains and alias.name not in dunder_all:
                            violations.append(
                                f"{rel}:{node.lineno} unused dotted import `{alias.name}`"
                            )
                    else:
                        if alias.name not in used_names:
                            violations.append(
                                f"{rel}:{node.lineno} unused import `{alias.name}` (from `import {alias.name}`)"
                            )
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                mod_lbl = "." * node.level + (node.module or "")
                for alias in node.names:
                    if alias.name == "*" or alias.asname == "_":
                        continue
                    bound = alias.asname or alias.name
                    if bound not in used_names:
                        violations.append(
                            f"{rel}:{node.lineno} unused import `{bound}` (from `from {mod_lbl} import {alias.name}`)"
                        )
    assert not violations, "Unused/dead imports detected in backend/*.py:\n" + "\n".join(violations)


def test_core_pipeline_modules_wired_in_production() -> None:
    """Gate 2: AST call-graph gate proving core entrypoints in universe_pool / regime_router / decision_plan are called in backend/ production code (never test/audit-only orphans)."""
    import importlib.util

    cw_spec = importlib.util.spec_from_file_location("check_wiring_mod", REPO_ROOT / "scripts" / "check_wiring.py")
    assert cw_spec is not None and cw_spec.loader is not None
    cw_mod = importlib.util.module_from_spec(cw_spec)
    cw_spec.loader.exec_module(cw_mod)

    core_entrypoints: dict[str, tuple[str, ...]] = {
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
    assert core_entrypoints == cw_mod.CORE_PIPELINE_ENTRYPOINTS, (
        "CORE_PIPELINE_ENTRYPOINTS drifted between scripts/check_wiring.py and tests/test_guardrails_lint.py"
    )

    backend_files = sorted((REPO_ROOT / "backend").glob("*.py"))
    trees: dict[str, ast.Module] = {}
    tc_map: dict[str, set[int]] = {}
    for py_file in backend_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        t = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        trees[rel] = t
        tc_map[rel] = _collect_type_checking_ids(t)

    # Map module dotted name -> rel path for target core modules
    mod_to_rel = {f"backend.{Path(rel).stem}": rel for rel in core_entrypoints}
    stem_to_rel = {Path(rel).stem: rel for rel in core_entrypoints}

    # 1) Collect direct cross-module production ast.Call sites inside backend/*.py (excluding self-file & TYPE_CHECKING)
    direct_prod_calls: dict[tuple[str, str], list[str]] = {}
    for caller_rel, tree in trees.items():
        tc_ids = tc_map[caller_rel]
        sym_alias_map: dict[str, tuple[str, str]] = {}
        mod_alias_map: dict[str, str] = {}

        for node in ast.walk(tree):
            if id(node) in tc_ids:
                continue
            if isinstance(node, ast.ImportFrom):
                if node.module in mod_to_rel:
                    tgt_rel = mod_to_rel[node.module]
                    if tgt_rel != caller_rel:
                        for alias in node.names:
                            if alias.name != "*":
                                sym_alias_map[alias.asname or alias.name] = (tgt_rel, alias.name)
                elif node.module == "backend":
                    for alias in node.names:
                        if alias.name in stem_to_rel and stem_to_rel[alias.name] != caller_rel:
                            mod_alias_map[alias.asname or alias.name] = stem_to_rel[alias.name]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in mod_to_rel and mod_to_rel[alias.name] != caller_rel:
                        if alias.asname:
                            mod_alias_map[alias.asname] = mod_to_rel[alias.name]

        for node in ast.walk(tree):
            if id(node) in tc_ids or not isinstance(node, ast.Call):
                continue
            fn = node.func
            loc = f"{caller_rel}:{node.lineno}"
            if isinstance(fn, ast.Name) and fn.id in sym_alias_map:
                direct_prod_calls.setdefault(sym_alias_map[fn.id], []).append(loc)
            elif isinstance(fn, ast.Attribute):
                ch = _attr_chain(fn)
                if not ch:
                    continue
                if len(ch) >= 2 and ch[0] in sym_alias_map:
                    # e.g. MarketRegimeDetector.detect(...)
                    direct_prod_calls.setdefault(sym_alias_map[ch[0]], []).append(loc)
                elif len(ch) >= 2 and ch[0] in mod_alias_map:
                    # e.g. _rr_mod.route_dual_track_portfolio(...) or _rr_mod.MarketRegimeDetector.detect(...)
                    direct_prod_calls.setdefault((mod_alias_map[ch[0]], ch[1]), []).append(loc)
                elif len(ch) >= 3 and f"{ch[0]}.{ch[1]}" in mod_to_rel:
                    tgt_rel = mod_to_rel[f"{ch[0]}.{ch[1]}"]
                    if tgt_rel != caller_rel:
                        direct_prod_calls.setdefault((tgt_rel, ch[2]), []).append(loc)

    # 2) Build intra-module top-level def/class call graph for each core module so helpers invoked
    #    inside an actively-wired public entrypoint (e.g. expand_warm_universe_cache -> discover_additive_dynamic_universe)
    #    are verified reachable from cross-module production callers (while unreached intra-module code still fails!).
    violations: list[str] = []
    for mod_rel, req_syms in core_entrypoints.items():
        tree = trees.get(mod_rel)
        if tree is None:
            violations.append(f"{mod_rel}: module file missing")
            continue
        defined_top: dict[str, ast.AST] = {}
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined_top[stmt.name] = stmt

        intra_edges: dict[str, set[str]] = {name: set() for name in defined_top}
        for name, def_node in defined_top.items():
            for sub in ast.walk(def_node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name) and sub.func.id in defined_top and sub.func.id != name:
                        intra_edges[name].add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        ch = _attr_chain(sub.func)
                        if ch and ch[0] in defined_top and ch[0] != name:
                            intra_edges[name].add(ch[0])

        # BFS starting strictly from symbols with real cross-module production call sites in backend/
        wired: set[str] = {
            sym for (m_r, sym), locs in direct_prod_calls.items() if m_r == mod_rel and locs
        }
        queue = list(wired)
        while queue:
            cur = queue.pop()
            for nxt in intra_edges.get(cur, ()):
                if nxt not in wired:
                    wired.add(nxt)
                    queue.append(nxt)

        for sym in req_syms:
            if sym not in defined_top:
                violations.append(f"{mod_rel}: required core entrypoint `{sym}` is not defined")
            elif sym not in wired:
                violations.append(
                    f"{mod_rel}: core entrypoint `{sym}` has ZERO reachable production call sites in backend/ "
                    f"(orphan/test-only code is forbidden)"
                )

    assert not violations, "Orphan core pipeline module entrypoints detected:\n" + "\n".join(violations)


def test_ci_workflow_fail_closed_deploy_secrets() -> None:
    """Gate 4: .github/workflows/ci.yml must be LF-only and fail-closed (exit 1, never silent exit 0) when deploy secrets are missing."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), "Missing .github/workflows/ci.yml"
    raw_bytes = ci_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF detected in .github/workflows/ci.yml (must be LF-only)"
    text = raw_bytes.decode("utf-8")

    for secret_token in ("VPS_HOST", "CF_ACCOUNT_ID", "CF_API_TOKEN"):
        assert secret_token in text, f"Expected {secret_token} secret check in ci.yml"

    # Extract each `if [ -z ... ]; then ... fi` block checking deploy secrets and forbid silent `exit 0`
    guard_blocks = re.findall(
        r"if\s+\[[^\n]*(?:VPS_HOST|VPS_SSH_KEY|CF_ACCOUNT_ID|CF_API_TOKEN)[^\n]*\];\s*then[\s\S]*?fi",
        text,
    )
    assert len(guard_blocks) >= 2, f"Expected >=2 deploy secret guard blocks in ci.yml, found {len(guard_blocks)}"
    for blk in guard_blocks:
        assert "exit 0" not in blk, f"Silent fake-green `exit 0` forbidden on missing deploy secrets:\n{blk}"
        assert "exit 1" in blk, f"Missing fail-closed `exit 1` on missing deploy secrets:\n{blk}"


def test_e2e_run_daily_picks_enforces_dual_track_and_10_seats(monkeypatch, tmp_path: Path) -> None:
    """Gate 3: True entrypoint E2E via run_daily_picks('CN') & run_daily_picks('US') with noisy stochastic OHLCV (zero np.linspace).

    Enforces:
      - RISK_ON produces full 10 seats (7 RIGHT_SIDE_LEADER + 3 PULLBACK_DIP), all 10 allocated & executable
      - CN 10 seats obey Main/ChiNext 100-share multiples AND real SSE STAR 200+1 share rule
      - RISK_OFF contracts Track A (<= 1 seat) and elevates DEFENSIVE_HEDGE to top seats
      - Broad/sector ETFs never steal main equity top_picks seats (routed to etf_top_picks instead)
    """
    import numpy as np
    import pandas as pd
    from backend import picks_engine as pe
    from backend.decision_plan import round_ashare_shares
    import scripts.scan_picks as scan_picks_mod

    # Isolate all writes to tmp_path & disable ledger/bridge/cache writes
    monkeypatch.setattr(pe, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pe, "PICKS_DIR", tmp_path / "daily_picks")
    monkeypatch.setattr(pe, "SCHEDULE_CONFIG_PATH", tmp_path / "schedule_config.json")
    monkeypatch.setattr(pe, "SCHEDULER_STATE_PATH", tmp_path / "scheduler_state.json")
    monkeypatch.setenv("SCOUT_NO_LEDGER_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_BRIDGE_WRITE", "1")
    monkeypatch.setenv("SCOUT_NO_CACHE_WRITE", "1")

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-11-03", periods=210)]

    def _noisy_ohlcv(
        rng: np.random.Generator,
        *,
        start_px: float,
        drift_early: float,
        drift_mid: float,
        drift_late: float,
        daily_sigma: float,
        avg_turnover: float,
        tail_5d_drift: float = 0.001,
        pullback_last_25: float = 0.0,
    ) -> pd.DataFrame:
        n_bars = len(dates)
        rets = np.empty(n_bars, dtype=float)
        # Heterogeneous stochastic return regimes (strictly non-zero variance, zero np.linspace)
        rets[:100] = rng.normal(drift_early, daily_sigma, size=100)
        rets[100:175] = rng.normal(drift_mid, daily_sigma * 0.95, size=75)
        rets[175:205] = rng.normal(drift_late + pullback_last_25, daily_sigma * 0.85, size=30)
        rets[205:] = rng.normal(tail_5d_drift, daily_sigma * 0.45, size=5)
        # Bound tail 5d bars to realistic non-parabolic / non-crash oscillations so signals reflect real trends
        rets[205:] = np.clip(rets[205:], -0.014, 0.018)
        rets[-1] = float(np.clip(rng.normal(tail_5d_drift, daily_sigma * 0.35), -0.006, 0.014))
        assert float(np.std(rets)) > 1e-4, "Test OHLCV MUST carry real stochastic volatility noise"

        close = start_px * np.exp(np.cumsum(rets))
        open_p = close * np.exp(rng.normal(0.0, daily_sigma * 0.25, size=n_bars))
        open_p[0] = start_px
        hi_wick = np.abs(rng.normal(daily_sigma * 0.45, daily_sigma * 0.18, size=n_bars))
        lo_wick = np.abs(rng.normal(daily_sigma * 0.45, daily_sigma * 0.18, size=n_bars))
        # Keep final bar clean (no artificial climax upper wick)
        hi_wick[-1] = float(np.clip(hi_wick[-1], 0.002, 0.008))
        lo_wick[-1] = float(np.clip(lo_wick[-1], 0.002, 0.009))
        high = np.maximum(open_p, close) * (1.0 + hi_wick)
        low = np.minimum(open_p, close) * np.maximum(0.92, 1.0 - lo_wick)

        vol_noise = np.exp(rng.normal(0.0, 0.16, size=n_bars))
        amount = avg_turnover * vol_noise
        volume = np.maximum(1000.0, amount / np.maximum(close, 0.01))
        return pd.DataFrame(
            {
                "date_str": dates,
                "open": np.round(open_p, 4),
                "high": np.round(high, 4),
                "low": np.round(low, 4),
                "close": np.round(close, 4),
                "raw_close": np.round(close, 4),
                "volume": np.round(volume, 1),
                "amount": np.round(amount, 2),
            }
        )

    class _StochasticFundStore:
        def get_snapshot(self, market: str, symbol: str, as_of_date: str | None = None) -> dict[str, Any]:
            sym_u = str(symbol).upper()
            if sym_u.startswith(("51", "15", "58")) or sym_u in {"SPY", "QQQ", "SMH", "XLK", "XLF", "XLE", "GLD", "TLT", "SHY"}:
                return {"available": False}
            return {
                "available": True,
                "source": "PIT_E2E_FIXTURE",
                "ttm_roe_pct": 19.5,
                "roe_pct": 19.5,
                "roe": 0.195,
                "gross_prof": 0.36,
                "cfo_to_ni_pct": 1.25,
                "rev_yoy_pct": 28.0,
                "ni_yoy_pct": 34.0,
                "rev_accel": 8.0,
                "ni_accel": 16.0,
                "net_margin_pct": 18.5,
            }

    def _build_cn_universe(risk_on: bool) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]]:
        rng = np.random.default_rng(20261211 if risk_on else 20261299)
        frames: dict[str, pd.DataFrame] = {}
        meta: dict[str, dict[str, Any]] = {}

        # Core broad & sector ETFs (non-hedge; MUST stay off main top_picks!)
        cn_broad_etfs = [
            ("510300.SH", "沪深300ETF", "CN_INDEX", 4.0),
            ("159915.SZ", "创业板ETF", "CN_CHINEXT", 2.3),
            ("588000.SH", "科创50ETF", "CN_STAR", 1.05),
            ("510500.SH", "中证500ETF", "CN_INDEX", 5.8),
            ("512480.SH", "半导体ETF", "CN_SEMI", 1.15),
            ("515070.SH", "人工智能ETF", "CN_AI", 1.25),
        ]
        for sym, nm, cl, px0 in cn_broad_etfs:
            if risk_on:
                df_i = _noisy_ohlcv(rng, start_px=px0, drift_early=0.0005, drift_mid=0.0014, drift_late=0.0022, daily_sigma=0.0075, avg_turnover=4.5e9, tail_5d_drift=0.0055)
            else:
                df_i = _noisy_ohlcv(rng, start_px=px0, drift_early=0.0004, drift_mid=-0.0012, drift_late=-0.0038, daily_sigma=0.0085, avg_turnover=3.8e9, tail_5d_drift=-0.009)
            frames[sym] = df_i
            meta[sym] = {"symbol": sym, "name": nm, "market": "CN", "asset_class": "etf", "cluster": cl, "leveraged": False}

        # Defensive Hedge ETFs (lead in RISK_OFF)
        cn_hedges = [
            ("510880.SH", "红利ETF", "CN_DIV", 3.1),
            ("518880.SH", "黄金ETF", "CN_GOLD", 6.2),
            ("511010.SH", "国债ETF", "CN_BOND", 112.0),
        ]
        for sym, nm, cl, px0 in cn_hedges:
            frames[sym] = _noisy_ohlcv(
                rng,
                start_px=px0,
                drift_early=0.0003,
                drift_mid=0.0005,
                drift_late=0.0008 if not risk_on else 0.0002,
                daily_sigma=0.0045,
                avg_turnover=1.8e9,
                tail_5d_drift=0.0012,
            )
            meta[sym] = {"symbol": sym, "name": nm, "market": "CN", "asset_class": "etf", "cluster": cl, "leveraged": False}

        # 11 Track A Right-Side Leaders spanning MAIN_10, CHINEXT_20 & STAR_20 across distinct clusters
        cn_leaders = [
            ("601138.SH", "工业富联", "CN_TECH", 28.0, 2200.0, 52.0),
            ("002371.SZ", "北方华创", "CN_CHIP_EQ", 56.0, 1850.0, 44.0),
            ("600036.SH", "招商银行", "CN_BANK", 36.0, 9500.0, 48.0),
            ("000333.SZ", "美的集团", "CN_CONS", 64.0, 4900.0, 39.0),
            ("601899.SH", "紫金矿业", "CN_METAL", 22.0, 4200.0, 54.0),
            ("300308.SZ", "中际旭创", "CN_AI", 48.0, 1500.0, 65.0),
            ("300750.SZ", "宁德时代", "CN_NEW_ENERGY", 72.0, 9800.0, 78.0),
            ("300502.SZ", "新易盛", "CN_COMM", 41.0, 1100.0, 56.0),
            ("688041.SH", "海光信息", "CN_SEMI", 38.0, 2600.0, 51.0),
            ("688981.SH", "中芯国际", "CN_SEMI", 44.0, 5400.0, 62.0),
            ("688012.SH", "中微公司", "CN_CHIP_EQ", 52.0, 1300.0, 36.0),
        ]
        for sym, nm, cl, px0, cap_yi, amt_yi in cn_leaders:
            if risk_on:
                df_l = _noisy_ohlcv(
                    rng,
                    start_px=px0,
                    drift_early=0.0010,
                    drift_mid=0.0042,
                    drift_late=0.0040,
                    daily_sigma=0.0105,
                    avg_turnover=amt_yi * 1e8,
                    tail_5d_drift=0.0018,
                )
            else:
                df_l = _noisy_ohlcv(
                    rng,
                    start_px=px0,
                    drift_early=0.0005,
                    drift_mid=-0.0018,
                    drift_late=-0.0042,
                    daily_sigma=0.0155,
                    avg_turnover=amt_yi * 1e8,
                    tail_5d_drift=-0.006,
                )
            frames[sym] = df_l
            meta[sym] = {
                "symbol": sym,
                "name": nm,
                "market": "CN",
                "asset_class": "equity",
                "cluster": cl,
                "leveraged": False,
                "market_cap_yi": cap_yi,
                "avg_amount_20d_yi": amt_yi,
                "cn_spot_valuation": {"pe_ttm": 24.0, "pe_dyn": 21.0, "pb": 3.4, "total_cap_yi": cap_yi},
            }

        # 6 Track B Quality Pullback Dips (earlier advance -> mild consolidation with ret_60d <= 0, above EMA20/BBI, clean overhang)
        cn_dips = [
            ("600900.SH", "长江电力", "CN_UTIL", 26.0, 6800.0, 28.0),
            ("600276.SH", "恒瑞医药", "CN_PHARMA", 42.0, 3100.0, 26.0),
            ("600030.SH", "中信证券", "CN_BROKER", 24.0, 3600.0, 31.0),
            ("600887.SH", "伊利股份", "CN_STAPLE", 29.0, 2100.0, 22.0),
            ("601668.SH", "中国建筑", "CN_INFRA", 14.0, 2400.0, 21.0),
            ("601318.SH", "中国平安", "CN_FIN", 48.0, 8200.0, 36.0),
        ]
        for sym, nm, cl, px0, cap_yi, amt_yi in cn_dips:
            df_d = _noisy_ohlcv(
                rng,
                start_px=px0,
                drift_early=0.0024,
                drift_mid=-0.0005,
                drift_late=-0.0002 if risk_on else -0.0028,
                daily_sigma=0.0105,
                avg_turnover=amt_yi * 1e8,
                tail_5d_drift=0.0022 if risk_on else -0.005,
            )
            frames[sym] = df_d
            meta[sym] = {
                "symbol": sym,
                "name": nm,
                "market": "CN",
                "asset_class": "equity",
                "cluster": cl,
                "leveraged": False,
                "market_cap_yi": cap_yi,
                "avg_amount_20d_yi": amt_yi,
                "cn_spot_valuation": {"pe_ttm": 15.0, "pe_dyn": 14.0, "pb": 2.1, "total_cap_yi": cap_yi},
            }

        # 36 background equities -> total pool >= 60 (>=40 triggers full_universe_rs_pct_rank + clean top-25% RS separation!)
        bg_clusters = ("CN_AUTO", "CN_CHEM", "CN_COAL", "CN_REAL", "CN_TRANS", "CN_DEFENSE", "CN_MACH")
        for i in range(36):
            sym = f"60{2100 + i:04d}.SH"
            cl = bg_clusters[i % len(bg_clusters)]
            if risk_on:
                # 24 mild-positive background stocks keep breadth > 68% while staying well below leaders' RS
                d_mid = 0.0004 if i < 24 else -0.0010
                d_late = 0.0006 if i < 24 else -0.0014
            else:
                d_mid = -0.0015
                d_late = -0.0036
            frames[sym] = _noisy_ohlcv(
                rng,
                start_px=15.0 + (i % 9) * 3.0,
                drift_early=0.0002,
                drift_mid=d_mid,
                drift_late=d_late,
                daily_sigma=0.012,
                avg_turnover=(4.0 + (i % 6) * 0.8) * 1e8,
                tail_5d_drift=0.0012 if (risk_on and i < 24) else -0.004,
            )
            meta[sym] = {
                "symbol": sym,
                "name": f"样本股{i}",
                "market": "CN",
                "asset_class": "equity",
                "cluster": cl,
                "leveraged": False,
                "market_cap_yi": 130.0 + i * 3.0,
                "avg_amount_20d_yi": 4.0 + (i % 6) * 0.8,
                "cn_spot_valuation": {"pe_ttm": 28.0, "pe_dyn": 26.0, "pb": 2.8, "total_cap_yi": 130.0 + i * 3.0},
            }

        cov = {
            "market": "CN",
            "total_universe": len(meta),
            "loaded_symbols": len(frames),
            "live_mode": False,
            "live_updated": 0,
            "live_failed": 0,
            "latest_date": dates[-1],
        }
        return frames, meta, cov

    def _build_us_universe(risk_on: bool) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]]:
        rng = np.random.default_rng(20261311 if risk_on else 20261399)
        frames: dict[str, pd.DataFrame] = {}
        meta: dict[str, dict[str, Any]] = {}

        us_broad_etfs = [
            ("SPY", "SPDR S&P 500", "US_INDEX", 520.0),
            ("QQQ", "Invesco QQQ", "US_TECH", 450.0),
            ("SMH", "VanEck Semiconductor", "US_SEMI", 230.0),
            ("XLK", "Tech Select SPDR", "US_TECH", 215.0),
            ("XLF", "Financial Select SPDR", "US_FIN", 45.0),
            ("XLE", "Energy Select SPDR", "US_ENERGY", 90.0),
        ]
        for sym, nm, cl, px0 in us_broad_etfs:
            if risk_on:
                df_i = _noisy_ohlcv(rng, start_px=px0, drift_early=0.0005, drift_mid=0.0013, drift_late=0.0020, daily_sigma=0.007, avg_turnover=2.5e9, tail_5d_drift=0.005)
            else:
                df_i = _noisy_ohlcv(rng, start_px=px0, drift_early=0.0003, drift_mid=-0.0013, drift_late=-0.0036, daily_sigma=0.0085, avg_turnover=2.2e9, tail_5d_drift=-0.0085)
            frames[sym] = df_i
            meta[sym] = {"symbol": sym, "name": nm, "market": "US", "asset_class": "etf", "cluster": cl, "leveraged": False}

        us_hedges = [
            ("GLD", "SPDR Gold Shares", "US_GOLD", 235.0),
            ("TLT", "iShares 20+ Year Treasury", "US_BOND", 94.0),
            ("SHY", "iShares 1-3 Year Treasury", "US_BOND", 82.0),
        ]
        for sym, nm, cl, px0 in us_hedges:
            frames[sym] = _noisy_ohlcv(
                rng,
                start_px=px0,
                drift_early=0.0002,
                drift_mid=0.0005,
                drift_late=0.0008 if not risk_on else 0.0002,
                daily_sigma=0.0045,
                avg_turnover=1.2e9,
                tail_5d_drift=0.0012,
            )
            meta[sym] = {"symbol": sym, "name": nm, "market": "US", "asset_class": "etf", "cluster": cl, "leveraged": False}

        us_leaders = [
            ("NVDA", "NVIDIA", "US_SEMI", 110.0, 3200.0, 18000.0),
            ("AVGO", "Broadcom", "US_SEMI", 145.0, 820.0, 4200.0),
            ("MSFT", "Microsoft", "US_CLOUD", 390.0, 3100.0, 8500.0),
            ("META", "Meta Platforms", "US_COMM", 460.0, 1400.0, 6200.0),
            ("ANET", "Arista Networks", "US_TECH", 85.0, 130.0, 1400.0),
            ("GEV", "GE Vernova", "US_IND", 220.0, 95.0, 1200.0),
            ("VRT", "Vertiv", "US_TECH", 92.0, 45.0, 950.0),
            ("JPM", "JPMorgan Chase", "US_FIN", 195.0, 650.0, 2100.0),
            ("LLY", "Eli Lilly", "US_HEALTH", 740.0, 780.0, 2800.0),
            ("CAT", "Caterpillar", "US_IND", 330.0, 180.0, 1100.0),
            ("ORCL", "Oracle", "US_CLOUD", 140.0, 420.0, 1900.0),
        ]
        for sym, nm, cl, px0, cap_b, dv_m in us_leaders:
            if risk_on:
                df_l = _noisy_ohlcv(rng, start_px=px0, drift_early=0.0010, drift_mid=0.0040, drift_late=0.0038, daily_sigma=0.0105, avg_turnover=dv_m * 1e6, tail_5d_drift=0.0016)
            else:
                df_l = _noisy_ohlcv(rng, start_px=px0, drift_early=0.0004, drift_mid=-0.0018, drift_late=-0.0040, daily_sigma=0.015, avg_turnover=dv_m * 1e6, tail_5d_drift=-0.006)
            frames[sym] = df_l
            meta[sym] = {
                "symbol": sym,
                "name": nm,
                "market": "US",
                "asset_class": "equity",
                "cluster": cl,
                "leveraged": False,
                "price": float(df_l["close"].iloc[-1]),
                "market_cap_b": cap_b,
                "avg_dollar_vol_20d_m": dv_m,
            }

        us_dips = [
            ("COST", "Costco", "US_STAPLE", 820.0, 390.0, 1500.0),
            ("UNH", "UnitedHealth", "US_HEALTH", 510.0, 480.0, 1800.0),
            ("HD", "Home Depot", "US_CONS", 360.0, 380.0, 1300.0),
            ("XOM", "Exxon Mobil", "US_ENERGY", 112.0, 490.0, 1600.0),
            ("HON", "Honeywell", "US_IND", 205.0, 140.0, 720.0),
            ("PG", "Procter & Gamble", "US_STAPLE", 162.0, 390.0, 1100.0),
        ]
        for sym, nm, cl, px0, cap_b, dv_m in us_dips:
            df_d = _noisy_ohlcv(
                rng,
                start_px=px0,
                drift_early=0.0023,
                drift_mid=-0.0005,
                drift_late=-0.0002 if risk_on else -0.0026,
                daily_sigma=0.010,
                avg_turnover=dv_m * 1e6,
                tail_5d_drift=0.0020 if risk_on else -0.005,
            )
            frames[sym] = df_d
            meta[sym] = {
                "symbol": sym,
                "name": nm,
                "market": "US",
                "asset_class": "equity",
                "cluster": cl,
                "leveraged": False,
                "price": float(df_d["close"].iloc[-1]),
                "market_cap_b": cap_b,
                "avg_dollar_vol_20d_m": dv_m,
            }

        us_bg_clusters = ("US_UTIL", "US_REIT", "US_MAT", "US_CONS", "US_FIN", "US_ENERGY")
        for i in range(36):
            sym = f"BGS{i:02d}"
            cl = us_bg_clusters[i % len(us_bg_clusters)]
            d_mid = (0.0004 if i < 24 else -0.0010) if risk_on else -0.0016
            d_late = (0.0006 if i < 24 else -0.0014) if risk_on else -0.0036
            df_bg = _noisy_ohlcv(
                rng,
                start_px=35.0 + (i % 8) * 6.0,
                drift_early=0.0002,
                drift_mid=d_mid,
                drift_late=d_late,
                daily_sigma=0.012,
                avg_turnover=(160.0 + (i % 6) * 20.0) * 1e6,
                tail_5d_drift=0.0012 if (risk_on and i < 24) else -0.004,
            )
            frames[sym] = df_bg
            meta[sym] = {
                "symbol": sym,
                "name": f"US Sample {i}",
                "market": "US",
                "asset_class": "equity",
                "cluster": cl,
                "leveraged": False,
                "price": float(df_bg["close"].iloc[-1]),
                "market_cap_b": 12.0 + i,
                "avg_dollar_vol_20d_m": 160.0 + (i % 6) * 20.0,
            }

        cov = {
            "market": "US",
            "total_universe": len(meta),
            "loaded_symbols": len(frames),
            "live_mode": False,
            "live_updated": 0,
            "live_failed": 0,
            "latest_date": dates[-1],
        }
        return frames, meta, cov

    active_univ: dict[str, tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]]] = {}

    def _fake_load_market_universe(market: str, **kwargs):
        return active_univ[str(market).upper()]

    monkeypatch.setattr(scan_picks_mod, "load_market_universe", _fake_load_market_universe)
    monkeypatch.setattr(pe, "_get_live_fund_and_cal", lambda: (_StochasticFundStore(), {}))
    monkeypatch.setattr(pe, "load_cached_national_team_overview", lambda **kwargs: {})

    # ---- 1) CN RISK_ON via true entrypoint run_daily_picks("CN") ----
    active_univ["CN"] = _build_cn_universe(risk_on=True)
    with scan_picks_mod._EVAL_CACHE_LOCK:
        scan_picks_mod._EVAL_CACHE_BY_MKT["CN"].clear()
    snap_cn_on = pe.run_daily_picks("CN", top_n=10, live=False, apply_hysteresis=False)
    assert snap_cn_on["regime"]["regime_state"] == "RISK_ON"
    cn_picks_on = snap_cn_on["top_picks"]
    assert len(cn_picks_on) == 10, f"Expected 10 CN RISK_ON seats, got {len(cn_picks_on)}"
    cn_a_cnt = sum(1 for x in cn_picks_on if x.get("signal_track") == "RIGHT_SIDE_LEADER")
    cn_b_cnt = sum(1 for x in cn_picks_on if x.get("signal_track") == "PULLBACK_DIP")
    assert cn_a_cnt == 7 and cn_b_cnt == 3, (
        f"Expected 7 RIGHT_SIDE_LEADER + 3 PULLBACK_DIP in CN RISK_ON, got A={cn_a_cnt}, B={cn_b_cnt}: "
        f"{[(x['symbol'], x.get('signal_track')) for x in cn_picks_on]}"
    )
    cn_broad_set = {"510300.SH", "159915.SZ", "588000.SH", "510500.SH", "512480.SH", "515070.SH"}
    assert not (cn_broad_set & {x["symbol"] for x in cn_picks_on}), "Broad/sector ETFs must NOT steal CN main equity seats"
    assert len(snap_cn_on.get("etf_top_picks") or []) > 0, "Broad/sector ETFs should route to dedicated etf_top_picks board"

    # Verify all 10 CN seats are executable & strictly obey Main/ChiNext 100-share and STAR 200+1 rules
    star_seats = []
    for p in cn_picks_on:
        sym = str(p["symbol"]).upper()
        sh = int(p.get("exec_shares") or (p.get("sizing") or {}).get("shares") or 0)
        assert sh > 0, f"CN RISK_ON seat {sym} must have executable shares > 0 (got {sh}, pct={p.get('position_pct')})"
        raw_sh = float((p.get("sizing") or {}).get("risk_parity_raw_shares") or sh)
        if sym.startswith(("688", "689")):
            star_seats.append((sym, sh, raw_sh))
            assert sh >= 200, f"STAR seat {sym} must be >= 200 shares (got {sh})"
            assert sh == round_ashare_shares(sym, float(sh)), f"STAR seat {sym} violated 200+1 lot rule: {sh}"
        else:
            assert sh >= 100 and sh % 100 == 0, f"Main/ChiNext seat {sym} must be 100-share multiple (got {sh})"
    assert star_seats, "Expected at least one STAR (688*) leader in CN RISK_ON top 10 to verify 200+1 rule"
    assert snap_cn_on["portfolio_allocation"]["target_active_positions"] == 10
    assert snap_cn_on["portfolio_allocation"]["executable_positions"] == 10

    # ---- 2) CN RISK_OFF via true entrypoint run_daily_picks("CN") ----
    active_univ["CN"] = _build_cn_universe(risk_on=False)
    with scan_picks_mod._EVAL_CACHE_LOCK:
        scan_picks_mod._EVAL_CACHE_BY_MKT["CN"].clear()
    snap_cn_off = pe.run_daily_picks("CN", top_n=10, live=False, apply_hysteresis=False)
    assert snap_cn_off["regime"]["regime_state"] == "RISK_OFF"
    cn_picks_off = snap_cn_off["top_picks"]
    assert len(cn_picks_off) >= 1
    assert sum(1 for x in cn_picks_off if x.get("signal_track") == "RIGHT_SIDE_LEADER") <= 1
    assert cn_picks_off[0].get("signal_track") == "DEFENSIVE_HEDGE"
    assert not (cn_broad_set & {x["symbol"] for x in cn_picks_off}), "Broad/sector ETFs must NOT occupy CN RISK_OFF main seats"

    # ---- 3) US RISK_ON via true entrypoint run_daily_picks("US") ----
    active_univ["US"] = _build_us_universe(risk_on=True)
    with scan_picks_mod._EVAL_CACHE_LOCK:
        scan_picks_mod._EVAL_CACHE_BY_MKT["US"].clear()
    snap_us_on = pe.run_daily_picks("US", top_n=10, live=False, apply_hysteresis=False)
    assert snap_us_on["regime"]["regime_state"] == "RISK_ON"
    us_picks_on = snap_us_on["top_picks"]
    assert len(us_picks_on) == 10, f"Expected 10 US RISK_ON seats, got {len(us_picks_on)}"
    us_a_cnt = sum(1 for x in us_picks_on if x.get("signal_track") == "RIGHT_SIDE_LEADER")
    us_b_cnt = sum(1 for x in us_picks_on if x.get("signal_track") == "PULLBACK_DIP")
    assert us_a_cnt == 7 and us_b_cnt == 3, (
        f"Expected 7 RIGHT_SIDE_LEADER + 3 PULLBACK_DIP in US RISK_ON, got A={us_a_cnt}, B={us_b_cnt}: "
        f"{[(x['symbol'], x.get('signal_track')) for x in us_picks_on]}"
    )
    us_broad_set = {"SPY", "QQQ", "SMH", "XLK", "XLF", "XLE"}
    assert not (us_broad_set & {x["symbol"] for x in us_picks_on}), "Broad/sector ETFs must NOT steal US main equity seats"
    assert all(int(p.get("exec_shares") or (p.get("sizing") or {}).get("shares") or 0) >= 1 for p in us_picks_on)
    assert snap_us_on["portfolio_allocation"]["target_active_positions"] == 10
    assert snap_us_on["portfolio_allocation"]["executable_positions"] == 10

    # ---- 4) US RISK_OFF via true entrypoint run_daily_picks("US") ----
    active_univ["US"] = _build_us_universe(risk_on=False)
    with scan_picks_mod._EVAL_CACHE_LOCK:
        scan_picks_mod._EVAL_CACHE_BY_MKT["US"].clear()
    snap_us_off = pe.run_daily_picks("US", top_n=10, live=False, apply_hysteresis=False)
    assert snap_us_off["regime"]["regime_state"] == "RISK_OFF"
    us_picks_off = snap_us_off["top_picks"]
    assert len(us_picks_off) >= 1
    assert sum(1 for x in us_picks_off if x.get("signal_track") == "RIGHT_SIDE_LEADER") <= 1
    assert us_picks_off[0].get("signal_track") == "DEFENSIVE_HEDGE"
    assert not (us_broad_set & {x["symbol"] for x in us_picks_off}), "Broad/sector ETFs must NOT occupy US RISK_OFF main seats"
