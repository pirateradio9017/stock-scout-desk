#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Stock Trading Desk & Stock Scout Desk — 2026-12-08 线上运维热修脚本（待确认）
# 注意：本脚本为本地起草预案，请先阅读 audit/vps-ops-runbook.md 核对后在 VPS 执行。
# 支持 DRY_RUN=1 预演（只打印动作，不改文件、不重启服务）：
#   sudo DRY_RUN=1 bash /tmp/vps_hotfix_20261208.sh
# 正式执行（默认不改动 DESK_ORIGIN_SECRET，除非显式传入 NEW_DESK_ORIGIN_SECRET）：
#   sudo bash /tmp/vps_hotfix_20261208.sh
# 可选环境变量：
#   DRY_RUN=0                       设为 1 仅预演
#   BACKFILL_LEDGER=1               默认 1，以 stockscout 身份回补 12-08 缺失台账
#   APPLY_SYSTEMD_TUNING=0          设为 1 时同步新 MemoryMax/XDG_CACHE_HOME/TQDM_DISABLE（需已发布最新代码）
#   NEW_DESK_ORIGIN_SECRET=""       显式传入时写入交易台 .env 并开启 DESK_REQUIRE_ORIGIN_SECRET=1
#                                   （切记同时更新 Cloudflare Worker Secret VPS_ORIGIN_SECRET！）
# ==============================================================================

DRY_RUN="${DRY_RUN:-0}"
BACKFILL_LEDGER="${BACKFILL_LEDGER:-1}"
APPLY_SYSTEMD_TUNING="${APPLY_SYSTEMD_TUNING:-0}"
NEW_DESK_ORIGIN_SECRET="${NEW_DESK_ORIGIN_SECRET:-}"

TD_APP="/opt/stock-trading-desk"
SD_APP="/opt/stock-scout-desk"

run_cmd() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY-RUN] $*"
  else
    "$@"
  fi
}

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] 请使用 root 或 sudo 运行此脚本。" >&2
  exit 1
fi

echo "=== [1/5] 修复筛选台 data/ 属主与 pick_ledger.jsonl 权限 (P0-1) ==="
echo "--- 修复前 root 归属文件清单 ---"
find "${SD_APP}/data" -user root -ls 2>/dev/null || true

run_cmd chown -R stockscout:stockdesk "${SD_APP}/data"
run_cmd chmod 755 "${SD_APP}/data" "${SD_APP}/data/daily_picks"
if [[ -f "${SD_APP}/data/pick_ledger.jsonl" ]]; then
  run_cmd chmod 640 "${SD_APP}/data/pick_ledger.jsonl"
fi
# 清理遗留的 frontend 备份文件
for bak in "${SD_APP}"/frontend/index.html.bak.*; do
  if [[ -f "${bak}" ]]; then
    run_cmd rm -f "${bak}"
  fi
done

# 确认 stockscout 对 pick_ledger.jsonl 与交易台 state.json 均可读
if [[ "${DRY_RUN}" != "1" ]]; then
  sudo -u stockscout test -r "${SD_APP}/data/pick_ledger.jsonl" && echo "[OK] stockscout 可读 pick_ledger.jsonl"
  sudo -u stockscout test -r "${TD_APP}/data/state.json" && echo "[OK] stockscout 可读 trading-desk state.json"
fi

echo ""
echo "=== [2/5] 以最小权限账户 stockscout 回补 2026-12-08 缺失台账 ==="
SD_WORK="${SD_APP}"
if [[ -L "${SD_APP}/current" && -d "${SD_APP}/current/backend" ]]; then
  SD_WORK="${SD_APP}/current"
fi
if [[ "${BACKFILL_LEDGER}" == "1" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY-RUN] sudo -u stockscout ${SD_APP}/.venv/bin/python -c 'bootstrap_ledger_from_snapshots(\"CN\"); bootstrap_ledger_from_snapshots(\"US\")'"
  else
    sudo -u stockscout env PYTHONPATH="${SD_WORK}" QUANT_DESK_ROOT="${SD_WORK}/quant-research-desk" \
      "${SD_APP}/.venv/bin/python" -c '
import json
from backend.pick_ledger import bootstrap_ledger_from_snapshots
res_cn = bootstrap_ledger_from_snapshots("CN")
res_us = bootstrap_ledger_from_snapshots("US")
print("LEDGER_BACKFILL_CN:", json.dumps(res_cn, ensure_ascii=False))
print("LEDGER_BACKFILL_US:", json.dumps(res_us, ensure_ascii=False))
'
    chmod 640 "${SD_APP}/data/pick_ledger.jsonl" || true
  fi
fi

echo ""
echo "=== [3/5] 核查交易台 DESK_ORIGIN_SECRET 源站保护 (P0-3) ==="
TD_ENV="${TD_APP}/.env"
if [[ -f "${TD_ENV}" ]]; then
  CUR_LEN="$(grep -E '^DESK_ORIGIN_SECRET=' "${TD_ENV}" | tail -n 1 | cut -d= -f2- | tr -d '\r\"'\'' ' | wc -c | tr -d ' ')"
  echo "当前 DESK_ORIGIN_SECRET 字符长度: ${CUR_LEN}"
  if [[ -n "${NEW_DESK_ORIGIN_SECRET}" ]]; then
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[DRY-RUN] 将更新 ${TD_ENV} 中的 DESK_ORIGIN_SECRET (长度=${#NEW_DESK_ORIGIN_SECRET}) 并设置 DESK_REQUIRE_ORIGIN_SECRET=1"
    else
      sed -i '/^DESK_ORIGIN_SECRET=/d' "${TD_ENV}"
      sed -i '/^DESK_REQUIRE_ORIGIN_SECRET=/d' "${TD_ENV}"
      printf 'DESK_ORIGIN_SECRET=%s\nDESK_REQUIRE_ORIGIN_SECRET=1\n' "${NEW_DESK_ORIGIN_SECRET}" >> "${TD_ENV}"
      chown root:stockdesk "${TD_ENV}"
      chmod 640 "${TD_ENV}"
      echo "[OK] 已写入 DESK_ORIGIN_SECRET 与 DESK_REQUIRE_ORIGIN_SECRET=1（未打印密钥明文）"
      echo "[IMPORTANT] 请立即同步更新 Cloudflare Worker Secret VPS_ORIGIN_SECRET，然后重启 stock-trading-desk！"
    fi
  elif [[ "${CUR_LEN}" -le 1 ]]; then
    echo "[WARN] DESK_ORIGIN_SECRET 仍为空！Caddy 源站 https://43-110-59-73.sslip.io 当前无源站保护。"
    echo "       如需开启：先在 Cloudflare Worker 写入相同 VPS_ORIGIN_SECRET，再以 NEW_DESK_ORIGIN_SECRET=... 重跑本脚本。"
  else
    echo "[OK] DESK_ORIGIN_SECRET 已配置（非空）。"
  fi
fi

echo ""
echo "=== [4/5] 可选：应用调优后的 systemd 内存上限与日志参数 (P1-2 / P1-4 / P2) ==="
if [[ "${APPLY_SYSTEMD_TUNING}" == "1" ]]; then
  TD_UNIT_SRC="${TD_APP}/current/deploy/stock-trading-desk.service"
  SD_UNIT_SRC="${SD_WORK}/deploy/stock-scout-desk.service"
  if [[ -f "${TD_UNIT_SRC}" ]]; then
    run_cmd cp "${TD_UNIT_SRC}" /etc/systemd/system/stock-trading-desk.service
  fi
  if [[ -f "${SD_UNIT_SRC}" ]]; then
    run_cmd cp "${SD_UNIT_SRC}" /etc/systemd/system/stock-scout-desk.service
  fi
  run_cmd systemctl daemon-reload
  run_cmd systemctl restart stock-trading-desk.service
  run_cmd systemctl restart stock-scout-desk.service
else
  echo "[INFO] APPLY_SYSTEMD_TUNING=0，跳过重启（随正常发布 update_vps.sh 一并生效）。"
fi

echo ""
echo "=== [5/5] 串行只读回环验收 ==="
curl -fsS --max-time 5 http://127.0.0.1:8787/api/health | python3 -m json.tool
curl -fsS --max-time 5 http://127.0.0.1:8799/api/health | python3 -m json.tool

SD_CODE=""
if [[ -f "${SD_APP}/.env" ]]; then
  SD_CODE="$(grep -E '^SCOUT_READONLY_PASSCODE=' "${SD_APP}/.env" | head -n 1 | cut -d= -f2- | tr -d '\r' | sed 's/^["'\'']//;s/["'\'']$//' || true)"
  if [[ -z "${SD_CODE}" ]]; then
    SD_CODE="$(grep -E '^SCOUT_PASSCODE=' "${SD_APP}/.env" | head -n 1 | cut -d= -f2- | tr -d '\r' | sed 's/^["'\'']//;s/["'\'']$//' || true)"
  fi
fi
if [[ -n "${SD_CODE}" ]]; then
  for ep in "/api/picks/ledger?market=US" "/api/picks/ledger?market=CN" "/api/picks?market=US" "/api/picks?market=CN"; do
    meta="$(curl -sS --max-time 10 -o /dev/null -w 'HTTP=%{http_code} TIME=%{time_total}s SIZE=%{size_download}' -H "X-Scout-Passcode: ${SD_CODE}" "http://127.0.0.1:8799${ep}" || echo 'ERR')"
    echo "VERIFY [SD ${ep}] ${meta}"
  done
  unset SD_CODE
fi

echo "=== HOTFIX SCRIPT FINISHED ==="
