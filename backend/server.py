"""Zero-dependency HTTP server for Stock Scout Desk (default port 8799).

Supports both zero-friction local desktop use and hardened VPS + Cloudflare Worker
deployment (`SCOUT_ORIGIN_SECRET` origin guard + `SCOUT_PASSCODE` HMAC cookie lock).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import signal
import sys
import threading
import time
import traceback
import urllib.parse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Ensure stdout/stderr are valid file-like streams when launched headless via pythonw.exe
if sys.stdout is None or sys.stderr is None:
    _log_dir = APP_ROOT / "data"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_fh = open(_log_dir / "server.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    if sys.stdout is None:
        sys.stdout = _log_fh
    if sys.stderr is None:
        sys.stderr = _log_fh

from backend.engine import (  # noqa: E402
    analyze_stock,
    get_llm_status,
    get_macro_strip,
    get_watchlist_with_cache,
    mutate_watchlist,
    prewarm_watchlist_async,
    run_ai_deep_reasoning,
    sanitize_json,
    search_symbols,
    translate_stock_news,
)
from backend.extended_session import (  # noqa: E402
    classify_us_session,
    fetch_us_extended_quotes_batch,
)
from backend.session_rotation import fetch_cn_session_rotation, fetch_us_session_rotation  # noqa: E402
from backend.cn_market_intel import fetch_cn_market_weather  # noqa: E402
from backend.cn_realtime_engine import get_cn_universe_cache, refresh_cn_live_pulse  # noqa: E402
from backend.us_realtime_engine import get_us_universe_cache, refresh_us_live_pulse  # noqa: E402
from backend.cn_national_team import fetch_cn_national_team_overview  # noqa: E402
from backend.pick_ledger import bootstrap_ledger_from_snapshots, settle_pick_ledger  # noqa: E402
from backend.picks_engine import (  # noqa: E402
    DailyPicksScheduler,
    compute_next_run_times,
    get_picks_payload,
    get_picks_run_status,
    load_schedule_config,
    run_daily_picks,
    run_intraday_radar_scan,
    save_schedule_config,
    start_daily_picks_async,
)

FRONTEND_HTML = APP_ROOT / "frontend" / "index.html"
SESSION_COOKIE_NAME = "scout_session"
SESSION_TTL_SEC = 30 * 24 * 3600  # 30 days

_HEALTH_FP_LOCK = threading.Lock()
_SPA_SHA_CACHE: tuple[float, str] = (0.0, "")
_BUILD_SHA_CACHE: str | None = None


def _compute_build_sha() -> str:
    """Return 12-char release commit SHA from .release_commit (or deterministic core backend hash fallback)."""
    global _BUILD_SHA_CACHE
    with _HEALTH_FP_LOCK:
        if _BUILD_SHA_CACHE:
            return _BUILD_SHA_CACHE
    rel_file = APP_ROOT / ".release_commit"
    sha = ""
    try:
        if rel_file.is_file():
            raw = rel_file.read_text(encoding="utf-8").strip().splitlines()
            if raw and raw[0].strip():
                sha = raw[0].strip()[:12]
    except Exception:
        sha = ""
    if not sha:
        h = hashlib.sha256()
        for rel in ("backend/server.py", "backend/picks_engine.py", "backend/engine.py", "backend/conviction_engine.py"):
            p = APP_ROOT / rel
            if p.is_file():
                try:
                    h.update(p.read_bytes())
                except Exception:
                    pass
        sha = h.hexdigest()[:12]
    with _HEALTH_FP_LOCK:
        _BUILD_SHA_CACHE = sha
    return sha


def _compute_spa_sha256() -> str:
    """Return first 16 hex chars of SHA-256 of frontend/index.html (cached by mtime)."""
    global _SPA_SHA_CACHE
    try:
        st = FRONTEND_HTML.stat()
        mtime = float(st.st_mtime)
    except OSError:
        return ""
    with _HEALTH_FP_LOCK:
        if _SPA_SHA_CACHE[0] == mtime and _SPA_SHA_CACHE[1]:
            return _SPA_SHA_CACHE[1]
    try:
        digest = hashlib.sha256(FRONTEND_HTML.read_bytes()).hexdigest()[:16]
    except OSError:
        return ""
    with _HEALTH_FP_LOCK:
        _SPA_SHA_CACHE = (mtime, digest)
    return digest

_RATE_LOCK = threading.Lock()
_LOGIN_FAILS: dict[str, list[float]] = {}
_AI_CALLS: dict[str, list[float]] = {}
_AI_GLOBAL_CALLS: dict[str, list[float]] = {}
_NEWS_TRANS_CALLS: dict[str, list[float]] = {}
_NEWS_GLOBAL_CALLS: dict[str, list[float]] = {}
_REBALANCE_CALLS: dict[str, list[float]] = {}
_REBALANCE_GLOBAL_CALLS: dict[str, list[float]] = {}
_RADAR_CALLS: dict[str, list[float]] = {}
_RADAR_GLOBAL_CALLS: dict[str, list[float]] = {}


def _env_int_pos(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


MAX_REQUEST_BODY_BYTES = 2_000_000


def _deploy_mode() -> str:
    mode = os.environ.get("SCOUT_DEPLOY_MODE", "local").strip().lower()
    return "cloud" if mode == "cloud" else "local"


def _trusted_proxies() -> set[str]:
    raw = os.environ.get("SCOUT_TRUSTED_PROXIES", "127.0.0.1,::1").strip()
    return {p.strip() for p in raw.split(",") if p.strip()}


def _origin_secret() -> str:
    return os.environ.get("SCOUT_ORIGIN_SECRET", "").strip()


def _passcode() -> str:
    return os.environ.get("SCOUT_PASSCODE", "").strip()


def _readonly_passcode() -> str:
    return os.environ.get("SCOUT_READONLY_PASSCODE", "").strip()


def validate_deploy_config(host: str = "127.0.0.1") -> None:
    """Fail-closed startup guard: cloud mode REQUIRES both SCOUT_ORIGIN_SECRET and SCOUT_PASSCODE."""
    mode = _deploy_mode()
    if mode == "cloud":
        missing: list[str] = []
        if not _origin_secret():
            missing.append("SCOUT_ORIGIN_SECRET")
        if not _passcode():
            missing.append("SCOUT_PASSCODE")
        if missing:
            raise RuntimeError(
                f"CLOUD_DEPLOY_MISCONFIGURED: SCOUT_DEPLOY_MODE=cloud 缺少必需安全密钥 ({', '.join(missing)})，拒绝启动。"
            )


def _session_signing_key() -> bytes:
    explicit = os.environ.get("SCOUT_SESSION_SECRET", "").strip()
    if explicit:
        return explicit.encode("utf-8")
    seed = f"scout-session-v1:{_passcode()}:{_readonly_passcode()}:{_origin_secret()}".encode("utf-8")
    return hashlib.sha256(seed).digest()


def _make_session_token(ttl_sec: int = SESSION_TTL_SEC, *, role: str = "full") -> str:
    exp = int(time.time()) + ttl_sec
    norm_role = "readonly" if role == "readonly" else "full"
    payload = f"{exp}.{norm_role}"
    sig = hmac.new(_session_signing_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_session_token_role(token: str) -> str | None:
    if not token or "." not in token:
        return None
    parts = token.strip().split(".")
    if len(parts) == 2:
        exp_str, sig = parts
        if not exp_str.isdigit() or int(exp_str) < int(time.time()):
            return None
        expected = hmac.new(_session_signing_key(), exp_str.encode("ascii"), hashlib.sha256).hexdigest()
        return "full" if hmac.compare_digest(sig, expected) else None
    if len(parts) == 3:
        exp_str, role, sig = parts
        if role not in {"full", "readonly"} or not exp_str.isdigit() or int(exp_str) < int(time.time()):
            return None
        payload = f"{exp_str}.{role}"
        expected = hmac.new(_session_signing_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
        return role if hmac.compare_digest(sig, expected) else None
    return None


def _verify_session_token(token: str) -> bool:
    return _verify_session_token_role(token) is not None


def _check_sliding_rate(bucket: dict[str, list[float]], key: str, limit: int, window_sec: float, record: bool) -> bool:
    now = time.monotonic()
    with _RATE_LOCK:
        stamps = [t for t in bucket.get(key, []) if (now - t) < window_sec]
        if len(stamps) >= limit:
            bucket[key] = stamps
            return False
        if record:
            stamps.append(now)
        if stamps:
            bucket[key] = stamps
        else:
            bucket.pop(key, None)
        return True


class ScoutRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console compact & clean
        sys.stderr.write(f"[ScoutDesk] {self.address_string()} {format % args}\n")

    def _client_ip(self) -> str:
        peer = self.client_address[0] if self.client_address else "unknown"
        # Only trust forwarding headers when direct TCP peer is a configured trusted reverse proxy (e.g. local Caddy)
        if peer in _trusted_proxies():
            cf_ip = (self.headers.get("CF-Connecting-IP") or "").strip()
            if cf_ip:
                return cf_ip
            xff = (self.headers.get("X-Forwarded-For") or "").strip()
            if xff:
                return xff.split(",")[0].strip()
        return peer

    def _is_direct_loopback(self) -> bool:
        peer = self.client_address[0] if self.client_address else ""
        if peer not in {"127.0.0.1", "::1"}:
            return False
        # Requests proxied via Caddy / Cloudflare include forwarding headers and are NOT direct local hits
        if self.headers.get("X-Forwarded-For") or self.headers.get("CF-Connecting-IP"):
            return False
        return True

    def _is_https_request(self) -> bool:
        xfp = (self.headers.get("X-Forwarded-Proto") or "").strip().lower()
        return xfp == "https"

    def _check_origin_guard(self, path: str) -> bool:
        secret = _origin_secret()
        if not secret:
            if _deploy_mode() == "cloud":
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "Cloud origin secret not configured"})
                return False
            return True
        if self._is_direct_loopback():
            return True
        provided = (self.headers.get("X-Scout-Origin-Secret") or "").strip()
        if provided and hmac.compare_digest(provided, secret):
            return True
        self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden origin"})
        return False

    def _session_role(self) -> str | None:
        expected = _passcode()
        ro_expected = _readonly_passcode()
        if not expected and not ro_expected:
            if _deploy_mode() == "cloud":
                return None
            return "full"
        hdr_code = (self.headers.get("X-Scout-Passcode") or "").strip()
        if hdr_code:
            if expected and hmac.compare_digest(hdr_code, expected):
                return "full"
            if ro_expected and hmac.compare_digest(hdr_code, ro_expected):
                return "readonly"
        cookie_hdr = self.headers.get("Cookie") or ""
        if cookie_hdr:
            jar = SimpleCookie()
            try:
                jar.load(cookie_hdr)
                morsel = jar.get(SESSION_COOKIE_NAME)
                if morsel:
                    role = _verify_session_token_role(morsel.value)
                    if role:
                        return role
            except Exception:
                pass
        return None

    def _is_authenticated(self) -> bool:
        return self._session_role() is not None

    def _require_auth(self) -> bool:
        if self._is_authenticated():
            return True
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {"ok": False, "auth_required": True, "error": "请先输入访问口令解锁筛选台"},
        )
        return False

    def _require_full_access(self, action_label: str) -> bool:
        role = self._session_role()
        if role is None:
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "auth_required": True, "error": "请先输入访问口令解锁筛选台"},
            )
            return False
        if role == "readonly":
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"ok": False, "readonly": True, "error": f"当前为只读访客模式，不支持{action_label}（零 API 消耗保护）"},
            )
            return False
        return True

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: list[tuple[str, str]] | None = None,
        head_only: bool = False,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            if content_type.startswith("text/html"):
                self.send_header("X-Frame-Options", "SAMEORIGIN")
            if extra_headers:
                for k, v in extra_headers:
                    self.send_header(k, v)
            self.end_headers()
            if body and not head_only:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: list[tuple[str, str]] | None = None,
        head_only: bool = False,
    ) -> None:
        clean = sanitize_json(payload)
        raw = json.dumps(clean, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            "application/json; charset=utf-8",
            extra_headers=extra_headers,
            head_only=head_only,
        )

    def _read_json_body(self) -> tuple[dict[str, Any] | None, bool]:
        """Read JSON body with strict 2MB ceiling. Returns (body_dict, too_large)."""
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except (TypeError, ValueError):
            return {}, False
        if length > MAX_REQUEST_BODY_BYTES:
            return None, True
        if length <= 0:
            return {}, False
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
            return (obj if isinstance(obj, dict) else {}), False
        except Exception:
            return {}, False

    def setup(self) -> None:
        super().setup()
        try:
            self.request.settimeout(60.0)
        except Exception:
            pass

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_bytes(HTTPStatus.NO_CONTENT, b"", "text/plain; charset=utf-8")

    def do_HEAD(self) -> None:  # noqa: N802
        try:
            self._handle_get(head_only=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
                head_only=True,
            )

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._handle_get(head_only=False)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
            )

    def _handle_get(self, *, head_only: bool) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        if not self._check_origin_guard(path):
            return

        if path in {"/", "/index.html"}:
            if not FRONTEND_HTML.exists():
                self._send_bytes(HTTPStatus.NOT_FOUND, b"index.html missing", "text/plain; charset=utf-8", head_only=head_only)
                return
            html = FRONTEND_HTML.read_bytes()
            self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8", head_only=head_only)
            return

        if path == "/favicon.ico":
            self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon", head_only=head_only)
            return

        if path == "/api/health":
            llm = get_llm_status()
            build_sha = _compute_build_sha()
            spa_sha256 = _compute_spa_sha256()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "stock-scout-desk",
                    "mode": "PAPER_RESEARCH_ONLY",
                    "auth_required": bool(_passcode()),
                    "origin_protected": bool(_origin_secret()),
                    "llm_provider": llm["active_provider"],
                    "llm_model": llm["active_model"],
                    "build_sha": build_sha,
                    "spa_sha256": spa_sha256,
                },
                head_only=head_only,
            )
            return

        if path == "/api/auth/status":
            llm = get_llm_status()
            role = self._session_role()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "locked": bool(_passcode() or _readonly_passcode()),
                    "authenticated": role is not None,
                    "role": role or "anonymous",
                    "llm_provider": llm["active_provider"],
                    "llm_model": llm["active_model"],
                },
                head_only=head_only,
            )
            return

        if not self._require_auth():
            return
        can_force_refresh = self._session_role() != "readonly"

        if path == "/api/macro":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(HTTPStatus.OK, get_macro_strip(force=force), head_only=head_only)
            return

        if path == "/api/rotation":
            mkt = qs.get("market", ["US"])[0].strip().upper()
            if mkt not in {"US", "CN"}:
                mkt = "US"
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            if mkt == "US":
                rot = fetch_us_session_rotation(force=force)
            else:
                rot = fetch_cn_session_rotation(force=force)
                if not rot or not rot.get("active"):
                    snap = (get_picks_payload(market="CN").get("snapshot") or {})
                    rot = snap.get("session_rotation") or rot
            self._send_json(HTTPStatus.OK, {"ok": True, "market": mkt, "rotation": rot}, head_only=head_only)
            return

        if path == "/api/extended":
            raw_syms = qs.get("symbols", [""])[0]
            syms = [s.strip().upper() for s in raw_syms.split(",") if s.strip()][:50]
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            quotes = fetch_us_extended_quotes_batch(syms, force=force, allow_fallback=len(syms) <= 6) if syms else {}
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "session": classify_us_session(), "quotes": quotes},
                head_only=head_only,
            )
            return

        if path == "/api/watchlist":
            self._send_json(HTTPStatus.OK, get_watchlist_with_cache(), head_only=head_only)
            return

        if path == "/api/search":
            q = qs.get("q", [""])[0]
            self._send_json(HTTPStatus.OK, {"query": q, "results": search_symbols(q)}, head_only=head_only)
            return

        if path == "/api/picks":
            mkt = qs.get("market", ["US"])[0].upper()
            date_str = qs.get("date", [""])[0].strip() or None
            refresh_ext = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                get_picks_payload(market=mkt, date_str=date_str, refresh_ext=refresh_ext),
                head_only=head_only,
            )
            return

        if path == "/api/picks/status":
            mkt = qs.get("market", [""])[0].strip().upper() or None
            prog = get_picks_run_status()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "running": {k: bool(v.get("running")) for k, v in prog.items()},
                    "progress": prog.get(mkt) if mkt in {"US", "CN"} else prog,
                },
                head_only=head_only,
            )
            return

        if path == "/api/picks/schedule":
            cfg = load_schedule_config()
            self._send_json(HTTPStatus.OK, {"ok": True, "schedule": cfg, "next_runs": compute_next_run_times(cfg)}, head_only=head_only)
            return

        if path == "/api/picks/ledger":
            mkt = qs.get("market", ["CN"])[0].strip().upper()
            if mkt not in {"US", "CN"}:
                mkt = "CN"
            only_alloc = qs.get("allocated", ["0"])[0] == "1"
            sel_mode = qs.get("mode", ["first"])[0].strip().lower()
            if sel_mode not in {"first", "latest", "all"}:
                sel_mode = "first"
            if qs.get("bootstrap", ["0"])[0] == "1":
                if not self._require_full_access("初始化台账回补"):
                    return
                bootstrap_ledger_from_snapshots(mkt)
            self._send_json(
                HTTPStatus.OK,
                settle_pick_ledger(market=mkt, only_allocated=only_alloc, selection_mode=sel_mode),
                head_only=head_only,
            )
            return

        if path == "/api/cn/weather":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "weather": fetch_cn_market_weather(force=force)},
                head_only=head_only,
            )
            return

        if path == "/api/cn/pulse":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                refresh_cn_live_pulse(force=force),
                head_only=head_only,
            )
            return

        if path == "/api/us/pulse":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                refresh_us_live_pulse(force=force),
                head_only=head_only,
            )
            return

        if path == "/api/cn/national_team":
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "national_team": fetch_cn_national_team_overview(force=force)},
                head_only=head_only,
            )
            return

        if path.startswith("/api/stock/"):
            raw_ticker = urllib.parse.unquote(path[len("/api/stock/") :]).strip()
            if not raw_ticker:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "缺少标的代码"}, head_only=head_only)
                return
            force = can_force_refresh and qs.get("refresh", ["0"])[0] == "1"
            try:
                res = analyze_stock(raw_ticker, force_refresh=force)
                code = HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND
                self._send_json(code, res, head_only=head_only)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"分析失败: {exc}"}, head_only=head_only)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"}, head_only=head_only)

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
            )

    def _handle_post(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/")
        if not self._check_origin_guard(path):
            return

        # Enforce authentication BEFORE reading body on protected routes
        if path not in {"/api/auth/login", "/api/auth/logout"}:
            if not self._require_auth():
                return

        body_opt, too_large = self._read_json_body()
        if too_large:
            self.close_connection = True
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": f"请求体超过 {MAX_REQUEST_BODY_BYTES // (1024 * 1024)}MB 上限"},
                extra_headers=[("Connection", "close")],
            )
            return
        body = body_opt or {}

        if path == "/api/auth/login":
            expected = _passcode()
            ro_expected = _readonly_passcode()
            if not expected and not ro_expected:
                if _deploy_mode() == "cloud":
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "Cloud passcode not configured"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "locked": False, "authenticated": True, "role": "full"})
                return
            ip = self._client_ip()
            if not _check_sliding_rate(_LOGIN_FAILS, ip, limit=10, window_sec=300.0, record=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "尝试次数过多，请 5 分钟后再试"})
                return
            supplied = str(body.get("passcode") or "").strip()
            matched_role: str | None = None
            if supplied and expected and hmac.compare_digest(supplied, expected):
                matched_role = "full"
            elif supplied and ro_expected and hmac.compare_digest(supplied, ro_expected):
                matched_role = "readonly"
            if matched_role is None:
                _check_sliding_rate(_LOGIN_FAILS, ip, limit=10, window_sec=300.0, record=True)
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "访问口令错误"})
                return
            with _RATE_LOCK:
                _LOGIN_FAILS.pop(ip, None)
            tok = _make_session_token(role=matched_role)
            cookie = f"{SESSION_COOKIE_NAME}={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age={SESSION_TTL_SEC}"
            if self._is_https_request():
                cookie += "; Secure"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "locked": True, "authenticated": True, "role": matched_role},
                extra_headers=[("Set-Cookie", cookie)],
            )
            return

        if path == "/api/auth/logout":
            cookie = f"{SESSION_COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
            if self._is_https_request():
                cookie += "; Secure"
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "authenticated": False},
                extra_headers=[("Set-Cookie", cookie)],
            )
            return

        if path == "/api/watchlist":
            if not self._require_full_access("修改自选股列表"):
                return
            sym = str(body.get("symbol") or "").strip()
            res = mutate_watchlist("add", sym, extra_meta=body)
            self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
            return

        if path == "/api/news/translate":
            if not self._require_full_access("调用 AI 快讯精译"):
                return
            sym = str(body.get("symbol") or "").strip()
            if not sym:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "缺少标的代码"})
                return
            ip = self._client_ip()
            news_lim = _env_int_pos("SCOUT_NEWS_RATE_LIMIT", 15)
            news_win = float(_env_int_pos("SCOUT_NEWS_RATE_WINDOW_SEC", 1800, minimum=60))
            news_glob = _env_int_pos("SCOUT_NEWS_GLOBAL_HOURLY_LIMIT", 60)
            if not _check_sliding_rate(_NEWS_TRANS_CALLS, ip, limit=news_lim, window_sec=news_win, record=True) or not _check_sliding_rate(_NEWS_GLOBAL_CALLS, "global", limit=news_glob, window_sec=3600.0, record=True):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "快讯翻译请求过于频繁，请稍后再试"})
                return
            mkt = str(body.get("market") or "").strip().upper()
            nm = str(body.get("name") or "").strip()
            raw_items = body.get("items") if isinstance(body.get("items"), list) else None
            # Honor SCOUT_NEWS_USE_LLM=0 cost guardrail at HTTP layer (disallow client force_llm bypass)
            env_news_llm = os.environ.get("SCOUT_NEWS_USE_LLM", "").strip().lower()
            allow_force_llm = env_news_llm not in {"0", "false", "no", "off"}
            force_llm = bool(body.get("force_llm", False)) and allow_force_llm
            try:
                tr_res = translate_stock_news(sym, market=mkt, name=nm, items=raw_items, force_llm=force_llm)
                self._send_json(HTTPStatus.OK, tr_res)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"快讯翻译失败: {exc}"})
            return

        if path == "/api/ai_reason":
            if not self._require_full_access("调用 AI 深度交叉研判"):
                return
            sym = str(body.get("symbol") or "").strip()
            if not sym:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "缺少标的代码"})
                return
            ip = self._client_ip()
            ai_lim = _env_int_pos("SCOUT_AI_RATE_LIMIT", 6)
            ai_win = float(_env_int_pos("SCOUT_AI_RATE_WINDOW_SEC", 3600, minimum=60))
            ai_glob = _env_int_pos("SCOUT_AI_GLOBAL_HOURLY_LIMIT", 30)
            if not _check_sliding_rate(_AI_CALLS, ip, limit=ai_lim, window_sec=ai_win, record=True) or not _check_sliding_rate(_AI_GLOBAL_CALLS, "global", limit=ai_glob, window_sec=3600.0, record=True):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": f"AI 推演已达节流上限（单 IP 每小时最多 {ai_lim} 次），请优先参考上方量化 CIO 推理"})
                return
            stock_data = analyze_stock(sym, force_refresh=False)
            if not stock_data.get("ok"):
                self._send_json(HTTPStatus.NOT_FOUND, stock_data)
                return
            force = bool(body.get("force", False))
            mode = str(body.get("mode") or "auto").strip().lower()
            ai_res = run_ai_deep_reasoning(stock_data, force=force, mode=mode)
            self._send_json(HTTPStatus.OK, ai_res)
            return

        if path == "/api/picks/run":
            mkt = str(body.get("market") or "US").upper()
            if mkt not in {"US", "CN", "ALL"}:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "market 仅支持 US / CN / ALL"})
                return
            run_async = bool(body.get("async", False))
            raw_mode = str(body.get("mode") or "rebalance").strip().lower()
            mode = "radar" if raw_mode == "radar" else "rebalance"
            action_desc = "触发全市场异动雷达扫描" if mode == "radar" else "重算今日官方基准"
            if not self._require_full_access(action_desc):
                return
            ip = self._client_ip()
            if mode == "rebalance":
                rebal_lim = _env_int_pos("SCOUT_REBALANCE_RATE_LIMIT", 2)
                rebal_glob = _env_int_pos("SCOUT_REBALANCE_GLOBAL_HOURLY_LIMIT", 4)
                if not _check_sliding_rate(_REBALANCE_CALLS, ip, limit=rebal_lim, window_sec=1800.0, record=True) or not _check_sliding_rate(_REBALANCE_GLOBAL_CALLS, "global", limit=rebal_glob, window_sec=3600.0, record=True):
                    self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "官方基准重算触发过于频繁，请使用零消耗的「异动雷达」扫描"})
                    return
            else:
                radar_lim = _env_int_pos("SCOUT_RADAR_RATE_LIMIT", 4)
                radar_glob = _env_int_pos("SCOUT_RADAR_GLOBAL_HOURLY_LIMIT", 20)
                if not _check_sliding_rate(_RADAR_CALLS, ip, limit=radar_lim, window_sec=600.0, record=True) or not _check_sliding_rate(_RADAR_GLOBAL_CALLS, "global", limit=radar_glob, window_sec=3600.0, record=True):
                    self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"ok": False, "error": "异动雷达触发过于频繁，请稍后再试"})
                    return
            trigger_lbl = "manual_radar" if mode == "radar" else "manual_rebalance"
            try:
                if run_async:
                    res = start_daily_picks_async(mkt, live=True, trigger=trigger_lbl, mode=mode)
                    self._send_json(HTTPStatus.ACCEPTED, res)
                elif mode == "radar":
                    if mkt == "ALL":
                        us_r = run_intraday_radar_scan("US", live=True, trigger=trigger_lbl)
                        cn_r = run_intraday_radar_scan("CN", live=True, trigger=trigger_lbl)
                        self._send_json(HTTPStatus.OK, {"ok": True, "mode": "radar", "US": us_r, "CN": cn_r})
                    else:
                        run_intraday_radar_scan(mkt, live=True, trigger=trigger_lbl)
                        self._send_json(HTTPStatus.OK, get_picks_payload(market=mkt))
                elif mkt == "ALL":
                    us_s = run_daily_picks("US", live=True, trigger=trigger_lbl)
                    cn_s = run_daily_picks("CN", live=True, trigger=trigger_lbl)
                    self._send_json(HTTPStatus.OK, {"ok": True, "US": us_s, "CN": cn_s})
                else:
                    run_daily_picks(mkt, live=True, trigger=trigger_lbl)
                    self._send_json(HTTPStatus.OK, get_picks_payload(market=mkt))
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"推票扫描失败: {exc}"})
            return

        if path == "/api/picks/schedule":
            if not self._require_full_access("修改定时计划配置"):
                return
            try:
                cfg = save_schedule_config(body)
                self._send_json(HTTPStatus.OK, {"ok": True, "schedule": cfg, "next_runs": compute_next_run_times(cfg)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"定时配置保存失败: {exc}"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/")
            if not self._check_origin_guard(path):
                return
            if not self._require_full_access("删除自选股"):
                return
            if path.startswith("/api/watchlist/"):
                raw_ticker = urllib.parse.unquote(path[len("/api/watchlist/") :]).strip()
                res = mutate_watchlist("remove", raw_ticker)
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"服务器内部异常: {type(exc).__name__}: {exc}"},
            )


class ScoutHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def create_server(host: str = "127.0.0.1", port: int = 8799) -> ThreadingHTTPServer:
    validate_deploy_config(host)
    return ScoutHTTPServer((host, port), ScoutRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock Scout Desk local/VPS web terminal")
    parser.add_argument("--host", default=os.environ.get("SCOUT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SCOUT_PORT", "8799")))
    parser.add_argument("--no-scheduler", action="store_true", default=False)
    args = parser.parse_args()

    srv = create_server(args.host, args.port)
    scheduler = DailyPicksScheduler(poll_sec=20.0)
    if not args.no_scheduler:
        scheduler.start()
    # Staggered startup warmups to avoid concurrent RAM/GIL spikes on 1.6 GiB VPS
    _wl_timer = threading.Timer(8.0, lambda: prewarm_watchlist_async(force=False))
    _wl_timer.daemon = True
    _wl_timer.name = "WatchlistStartupWarmup"
    _wl_timer.start()
    _warm_timer = threading.Timer(18.0, lambda: get_cn_universe_cache().ensure_warm(force=False))
    _warm_timer.daemon = True
    _warm_timer.name = "CNStartupWarmup"
    _warm_timer.start()
    _us_warm_timer = threading.Timer(34.0, lambda: get_us_universe_cache().ensure_warm(force=False))
    _us_warm_timer.daemon = True
    _us_warm_timer.name = "USStartupWarmup"
    _us_warm_timer.start()

    def _on_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except Exception:
                pass

    llm = get_llm_status()
    print(
        f"Stock Scout Desk running at http://{args.host}:{args.port} "
        f"(Paper/Research Only | llm={llm['active_provider']}:{llm['active_model']} | auth={'ON' if _passcode() else 'OFF'})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        scheduler.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
