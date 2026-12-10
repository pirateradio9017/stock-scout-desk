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
