# Stock Scout Desk — Agent Rules

- **Read-only (`只研不交易`)**: Never add live broker execution/order APIs; never modify `/opt/stock-scout-desk/shared/data/raw` or `quant-research-desk/data/raw/`; keep port `8799` isolated from trading desk `8787`.
- **Verify before finishing**: Run `python -m pytest tests -q` and `node tests/worker_regressions.cjs` (all tests must pass without local `data/raw/`).
- **Frontend/Worker parity & deploy**: After editing `frontend/index.html`, run `python scripts/deploy_worker.py --sync-only` so `worker/src/spa_html.js` stays in sync; always deploy the Worker via `python scripts/deploy_worker.py` (never bare `wrangler deploy` without `keep_vars = true`, or `VPS_ORIGIN_URL` gets wiped).
- **VPS Atomic Auto-Deploy**: Pushing runtime/deploy changes to `main` triggers GitHub Actions (`verify` -> serial forced-command `deploy <sha>` via `/usr/local/bin/deploy-stock-scout.sh`, protected by `/var/lock/stock-vps-serial-deploy.lock`).
- **Deploy hygiene**: Never commit/hardcode API keys, `.env`, `data/`, or `quant-research-desk/data/raw/`; keep `deploy/*.sh`, `deploy/*.service`, and `.github/workflows/*.yml` LF-only.
