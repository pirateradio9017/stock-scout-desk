#!/usr/bin/env bash
set -euo pipefail

# Restricted SSH forced-command wrapper installed at /usr/local/bin/deploy-stock-scout.sh
# Bound to a dedicated ed25519 key in authorized_keys with:
#   command="/usr/local/bin/deploy-stock-scout.sh",no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty,no-user-rc
# Accepts ONLY: "deploy <40-hex-commit-sha>"

RAW_CMD="${SSH_ORIGINAL_COMMAND:-}"
if [[ ! "${RAW_CMD}" =~ ^deploy[[:space:]]+([0-9a-f]{40})$ ]]; then
  echo "[DENIED] Restricted scout deploy key only accepts: 'deploy <40-hex-sha>'" >&2
  exit 1
fi

COMMIT_SHA="${BASH_REMATCH[1]}"

exec env \
  SCOUT_COMMIT="${COMMIT_SHA}" \
  SCOUT_REQUIRE_ON_BRANCH="1" \
  bash /opt/stock-scout-desk/current/deploy/update_vps.sh
