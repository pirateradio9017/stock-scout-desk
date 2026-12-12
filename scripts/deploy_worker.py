"""Deploy Stock Scout Desk frontend SPA + VPS-proxying Cloudflare Worker via Cloudflare REST API."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

APP_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_HTML = APP_ROOT / "frontend" / "index.html"
WORKER_DIR = APP_ROOT / "worker"
WORKER_INDEX_JS = WORKER_DIR / "src" / "index.js"
WORKER_SPA_JS = WORKER_DIR / "src" / "spa_html.js"

DEFAULT_WORKER_NAME = "stock-scout-desk"


def sync_spa_module() -> Path:
    """Wrap frontend/index.html into worker/src/spa_html.js as a single-source ES module."""
    if not FRONTEND_HTML.is_file():
        raise FileNotFoundError(f"Missing frontend SPA: {FRONTEND_HTML}")
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    WORKER_SPA_JS.parent.mkdir(parents=True, exist_ok=True)
    module_src = f"const INDEX_HTML = {json.dumps(html, ensure_ascii=False)};\nexport default INDEX_HTML;\n"
    WORKER_SPA_JS.write_text(module_src, encoding="utf-8", newline="\n")
    return WORKER_SPA_JS


def deploy_worker_rest(
    *,
    account_id: str,
    api_token: str,
    worker_name: str = DEFAULT_WORKER_NAME,
    vps_origin_url: str = "",
    vps_origin_secret: str = "",
) -> dict[str, object]:
    if not account_id or not api_token:
        raise ValueError("CF_ACCOUNT_ID and CF_API_TOKEN are required")

    sync_spa_module()
    index_js = WORKER_INDEX_JS.read_text(encoding="utf-8")
    spa_js = WORKER_SPA_JS.read_text(encoding="utf-8")

    headers = {"Authorization": f"Bearer {api_token}"}
    base = f"https://api.cloudflare.com/client/v4/accounts/{account_id}"

    bindings: list[dict[str, str]] = []
    keep_bindings = ["secret_text", "plain_text"]
    if vps_origin_url:
        bindings.append({"type": "plain_text", "name": "VPS_ORIGIN_URL", "text": vps_origin_url.rstrip("/")})
        keep_bindings = ["secret_text"]

    metadata = {
        "main_module": "index.js",
        "compatibility_date": "2024-11-01",
        "keep_bindings": keep_bindings,
        "bindings": bindings,
    }

    files = {
        "metadata": ("metadata.json", json.dumps(metadata), "application/json"),
        "index.js": ("index.js", index_js.encode("utf-8"), "application/javascript+module"),
        "spa_html.js": ("spa_html.js", spa_js.encode("utf-8"), "application/javascript+module"),
    }
    resp = requests.put(f"{base}/workers/scripts/{worker_name}", headers=headers, files=files, timeout=30.0)
    if resp.status_code >= 400 or not resp.json().get("success", False):
        raise RuntimeError(f"Worker upload failed ({resp.status_code}): {resp.text[:400]}")
    upload_json = resp.json()

    if vps_origin_secret:
        sec_resp = requests.put(
            f"{base}/workers/scripts/{worker_name}/secrets",
            headers={**headers, "Content-Type": "application/json"},
            json={"name": "VPS_ORIGIN_SECRET", "text": vps_origin_secret, "type": "secret_text"},
            timeout=20.0,
        )
        if sec_resp.status_code >= 400 or not sec_resp.json().get("success", False):
            raise RuntimeError(f"Worker secret bind failed ({sec_resp.status_code}): {sec_resp.text[:300]}")

    sub_resp = requests.post(
        f"{base}/workers/scripts/{worker_name}/subdomain",
        headers={**headers, "Content-Type": "application/json"},
        json={"enabled": True},
        timeout=20.0,
    )
    if sub_resp.status_code >= 400:
        raise RuntimeError(f"Subdomain enable failed ({sub_resp.status_code}): {sub_resp.text[:300]}")

    # Resolve account workers.dev subdomain cleanly
    sub_name = "pirateradio9017"
    try:
        r_sub = requests.get(f"{base}/workers/subdomain", headers=headers, timeout=15.0)
        if r_sub.status_code == 200:
            sub_name = r_sub.json().get("result", {}).get("subdomain") or sub_name
    except Exception:
        pass

    return {
        "ok": True,
        "worker": worker_name,
        "vps_origin_url": vps_origin_url.rstrip("/") or "(preserved)",
        "origin_secret_updated": bool(vps_origin_secret),
        "worker_etag": upload_json.get("result", {}).get("etag", ""),
        "url": f"https://{worker_name}.{sub_name}.workers.dev/",
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Deploy Stock Scout Desk Cloudflare Worker")
    parser.add_argument("--sync-only", action="store_true", help="Only sync worker/src/spa_html.js")
    parser.add_argument("--worker-name", default=os.getenv("CF_SCOUT_WORKER_NAME", DEFAULT_WORKER_NAME))
    parser.add_argument("--vps-origin-url", default=os.getenv("SCOUT_VPS_ORIGIN_URL", ""))
    parser.add_argument("--vps-origin-secret", default=os.getenv("SCOUT_ORIGIN_SECRET", ""))
    args = parser.parse_args(argv)

    spa_path = sync_spa_module()
    if args.sync_only:
        print(f"Synced SPA module: {spa_path}")
        return 0

    result = deploy_worker_rest(
        account_id=os.getenv("CF_ACCOUNT_ID", "").strip(),
        api_token=os.getenv("CF_API_TOKEN", "").strip(),
        worker_name=args.worker_name.strip(),
        vps_origin_url=args.vps_origin_url.strip(),
        vps_origin_secret=args.vps_origin_secret.strip(),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
