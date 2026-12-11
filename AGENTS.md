# Stock Scout Desk — Agent Rules

- **Read-only (`只研不交易`)**: No broker/order APIs; never modify `/opt/stock-scout-desk/shared/data/raw` or `quant-research-desk/data/raw/`; keep port `8799` isolated from `8787`.
- **Verify**: Run `python -m pytest tests -q` & `node tests/worker_regressions.cjs` (must pass without local `data/raw/`).
- **Worker parity**: After editing `frontend/index.html`, run `python scripts/deploy_worker.py --sync-only` (`worker/src/spa_html.js`); deploy only via `python scripts/deploy_worker.py` (never bare `wrangler deploy`).
- **VPS Auto-Deploy**: Push to `main` triggers CI (`verify` -> serial `deploy <sha>` via `/usr/local/bin/deploy-stock-scout.sh`, lock `/var/lock/stock-vps-serial-deploy.lock`).
- **Hygiene**: Never commit secrets, `.env`, `data/`, or `quant-research-desk/data/raw/`; keep `deploy/*.sh`, `deploy/*.service`, `.github/workflows/*.yml` LF-only.
- **No Half-Wired Modules or Synthetic Bypass Proofs**: Never declare a pipeline feature done by testing new helpers in isolation or via synthetic `scripts/audit_*.py` scripts. Every pipeline change MUST be wired into the top-level production entrypoint (`run_daily_picks` / `analyze_stock` / HTTP API) and verified end-to-end.
- **Decompose Monolith Edits**: When modifying `backend/picks_engine.py` (>1,500 lines), trace and update ALL upstream/downstream call sites (loader -> pre-shortlist ranker -> enricher -> selector -> allocator) before running tests; retire superseded production branches instead of leaving dual split-brain paths.
- **Live Surface Verification**: After pushing to `main`, verify GitHub Actions jobs (`verify`, `deploy-vps`, `deploy-worker`) all succeed and check live `/api/health` `build_sha` + Worker `X-Spa-Etag` parity before reporting completion.
