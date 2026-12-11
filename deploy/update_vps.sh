#!/usr/bin/env bash
set -euo pipefail

# Stock Scout Desk — 可复现、不可变目录原子切换、健康检查失败自动回滚的 VPS 更新脚本
# 支持双模式：
#   1) Git 原子发布模式（默认，GitHub Actions / 手机端推送自动触发）：
#      sudo SCOUT_COMMIT=<40-hex-sha> SCOUT_REQUIRE_ON_BRANCH=1 bash update_vps.sh
#   2) 离线热包兼容模式（显式传入 BUNDLE_PATH）：
#      sudo BUNDLE_PATH=/tmp/stock-scout-desk-hot.tar.gz bash update_vps.sh
#
# 可选环境变量：
#   SCOUT_BRANCH=main                              跟踪分支
#   SCOUT_COMMIT=<full_or_short_sha>               锁定精确已验证提交（推荐生产环境指定）
#   SCOUT_REPO_URL=https://github.com/pirateradio9017/stock-scout-desk.git
#   SCOUT_REQUIRE_ON_BRANCH=0|1                    设为 1 强制校验提交位于 origin/<branch> 历史内
#   BUNDLE_PATH=                                   若显式设置且文件存在，走压缩包发布模式
#   SCOUT_PIP_USE_LOCK=1                           默认优先使用 requirements.lock.txt 锁定依赖
#   SCOUT_KEEP_RELEASES=4                          保留最近 N 个不可变发布目录供回滚
#   SCOUT_PORT=8799                                本机监听端口

APP_DIR="/opt/stock-scout-desk"
RELEASES_DIR="${APP_DIR}/releases"
REPO_CACHE="${APP_DIR}/repo"
CURRENT_LINK="${APP_DIR}/current"
DATA_DIR="${APP_DIR}/data"
SHARED_DIR="${APP_DIR}/shared"
SHARED_RAW_DIR="${SHARED_DIR}/data/raw"
SHARED_QUANT_DATA="${APP_DIR}/quant-research-desk/data"
SHARED_WATCHLIST="${APP_DIR}/quant-research-desk/advisor/watchlist.json"
SHARED_JOURNAL="${APP_DIR}/quant-research-desk/advisor/signal_journal.jsonl"
TRADING_DESK_STATE="/opt/stock-trading-desk/data/state.json"
VENV_DIR="${APP_DIR}/.venv"
ENV_FILE="${APP_DIR}/.env"
SERVICE_USER="stockscout"
SERVICE_GROUP="stockdesk"
BRANCH="${SCOUT_BRANCH:-main}"
TARGET_COMMIT="${SCOUT_COMMIT:-}"
REPO_URL="${SCOUT_REPO_URL:-https://github.com/pirateradio9017/stock-scout-desk.git}"
BUNDLE_PATH="${BUNDLE_PATH:-}"
USE_LOCK="${SCOUT_PIP_USE_LOCK:-1}"
KEEP_RELEASES="${SCOUT_KEEP_RELEASES:-4}"
UNIT_FILE="/etc/systemd/system/stock-scout-desk.service"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] 请使用 root 或 sudo 运行此脚本。" >&2
  exit 1
fi

if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
  echo "[ERROR] 系统用户 ${SERVICE_USER} 不存在，请先运行 install_vps.sh 初始化。" >&2
  exit 1
fi

# 宿主机级串行部署锁（与交易台共用 /var/lock/stock-vps-serial-deploy.lock，严防 1.6 GiB RAM 并发构建 OOM）
DEPLOY_LOCK="/var/lock/stock-vps-serial-deploy.lock"
if command -v flock >/dev/null 2>&1; then
  mkdir -p /var/lock
  exec 9>"${DEPLOY_LOCK}"
  if ! flock -w 240 9; then
    echo "[ERROR] 获取宿主机串行部署锁 ${DEPLOY_LOCK} 超时（240s），为防 1.6 GiB OOM 终止并发部署。" >&2
    exit 1
  fi
fi

PORT="$(grep -E '^SCOUT_PORT=' "${ENV_FILE}" 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r\"'\'' ' || true)"
PORT="${PORT:-${SCOUT_PORT:-8799}}"

ensure_shared_raw_isolation() {
  mkdir -p "${SHARED_DIR}/data"
  # 若历史 data/raw 仍在 quant-research-desk/data/raw（真实目录而非软链），无损迁入 shared/data/raw
  if [[ -d "${SHARED_QUANT_DATA}/raw" && ! -L "${SHARED_QUANT_DATA}/raw" ]]; then
    if [[ ! -e "${SHARED_RAW_DIR}" ]]; then
      echo "==> 迁移只读原始行情数据至持久化隔离区 ${SHARED_RAW_DIR}..."
      mv "${SHARED_QUANT_DATA}/raw" "${SHARED_RAW_DIR}"
    fi
  fi
  if [[ -d "${SHARED_RAW_DIR}" ]]; then
    chown -R "root:${SERVICE_GROUP}" "${SHARED_RAW_DIR}"
    chmod -R a+rX,a-w "${SHARED_RAW_DIR}"
    if [[ -d "${SHARED_QUANT_DATA}" && ! -L "${SHARED_QUANT_DATA}/raw" && ! -e "${SHARED_QUANT_DATA}/raw" ]]; then
      ln -sfn "${SHARED_RAW_DIR}" "${SHARED_QUANT_DATA}/raw"
    elif [[ -d "${SHARED_QUANT_DATA}" && -L "${SHARED_QUANT_DATA}/raw" ]]; then
      ln -sfn "${SHARED_RAW_DIR}" "${SHARED_QUANT_DATA}/raw"
    fi
  fi
}

fix_data_permissions() {
  mkdir -p "${DATA_DIR}/daily_picks"
  chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "${DATA_DIR}"
  chmod 755 "${DATA_DIR}" "${DATA_DIR}/daily_picks"
  # 跨台重扫描非 sticky 共享锁目录（root:stockdesk 2770，与交易台共享且规避 fs.protected_regular=2）
  install -d -m 2770 -o root -g "${SERVICE_GROUP}" /run/stock-vps-lock
  if [[ -d /etc/tmpfiles.d ]]; then
    printf 'd /run/stock-vps-lock 2770 root %s -\n' "${SERVICE_GROUP}" > /etc/tmpfiles.d/stock-vps-lock.conf
  fi
  if [[ -f "${DATA_DIR}/pick_ledger.jsonl" ]]; then
    chown "${SERVICE_USER}:${SERVICE_GROUP}" "${DATA_DIR}/pick_ledger.jsonl"
    chmod 640 "${DATA_DIR}/pick_ledger.jsonl"
  fi
  if [[ -f "${SHARED_WATCHLIST}" ]]; then
    chown "${SERVICE_USER}:${SERVICE_GROUP}" "${SHARED_WATCHLIST}"
    chmod 640 "${SHARED_WATCHLIST}"
  fi
  if [[ -f "${SHARED_JOURNAL}" ]]; then
    chown "${SERVICE_USER}:${SERVICE_GROUP}" "${SHARED_JOURNAL}"
    chmod 640 "${SHARED_JOURNAL}"
  fi
  if [[ -f "${ENV_FILE}" ]]; then
    sed -i 's/^DEEPSEEK_PORTFOLIO_MODEL=deepseek-v4-pro[[:space:]]*$/DEEPSEEK_PORTFOLIO_MODEL=deepseek-flash/' "${ENV_FILE}"
    sed -i 's/^DEEPSEEK_REASON_MODEL=deepseek-v4-pro[[:space:]]*$/DEEPSEEK_REASON_MODEL=deepseek-flash/' "${ENV_FILE}"
    grep -qE '^DEEPSEEK_PORTFOLIO_MODEL=' "${ENV_FILE}" || echo 'DEEPSEEK_PORTFOLIO_MODEL=deepseek-flash' >> "${ENV_FILE}"
    grep -qE '^DEEPSEEK_REASON_MODEL=' "${ENV_FILE}" || echo 'DEEPSEEK_REASON_MODEL=deepseek-flash' >> "${ENV_FILE}"
    grep -qE '^DEEPSEEK_FLASH_THINKING=' "${ENV_FILE}" || echo 'DEEPSEEK_FLASH_THINKING=disabled' >> "${ENV_FILE}"
    grep -qE '^DEEPSEEK_REASONING_EFFORT=' "${ENV_FILE}" || echo 'DEEPSEEK_REASONING_EFFORT=low' >> "${ENV_FILE}"
    grep -qE '^SCOUT_NEWS_USE_LLM=' "${ENV_FILE}" || echo 'SCOUT_NEWS_USE_LLM=0' >> "${ENV_FILE}"
    chown "root:${SERVICE_GROUP}" "${ENV_FILE}"
    chmod 640 "${ENV_FILE}"
  fi
}

verify_service_health() {
  local port="$1"
  local py_bin="$2"
  local expected_sha="${3:-}"
  local health_json=""
  for _i in $(seq 1 25); do
    if health_json="$(curl -fsS --max-time 4 "http://127.0.0.1:${port}/api/health" 2>/dev/null)"; then
      break
    fi
    sleep 1
  done
  if [[ -z "${health_json}" ]]; then
    echo "[ERROR] /api/health 在 25 秒内未就绪" >&2
    return 1
  fi
  printf '%s\n' "${health_json}" | "${py_bin}" -c '
import json, sys
d = json.load(sys.stdin)
assert d.get("ok") is True, f"health ok != True: {d}"
exp = sys.argv[1]
got = d.get("build_sha")
if exp and got and got != "dev":
    assert got.startswith(exp[:8]) or exp.startswith(got[:8]), f"build_sha mismatch: expected {exp}, got {got}"
print(json.dumps(d, ensure_ascii=False, indent=2))
' "${expected_sha}" || return 1

  # 验证 /api/auth/status 可用且返回合法 JSON
  if ! curl -fsS --max-time 4 "http://127.0.0.1:${port}/api/auth/status" | "${py_bin}" -c 'import json,sys; d=json.load(sys.stdin); assert d.get("ok") is True' >/dev/null; then
    echo "[ERROR] /api/auth/status 校验失败" >&2
    return 1
  fi

  # 校验 shared/data/raw 软链与只读边界
  if [[ -d "${SHARED_RAW_DIR}" ]]; then
    local resolved_raw=""
    resolved_raw="$(readlink -f "${CURRENT_LINK}/quant-research-desk/data/raw" 2>/dev/null || true)"
    if [[ "${resolved_raw}" != "$(readlink -f "${SHARED_RAW_DIR}")" ]]; then
      echo "[ERROR] data/raw 软链未指向 ${SHARED_RAW_DIR} (actual=${resolved_raw})" >&2
      return 1
    fi
    if sudo -u "${SERVICE_USER}" test -w "${SHARED_RAW_DIR}"; then
      echo "[ERROR] 安全红线违背：${SERVICE_USER} 对 ${SHARED_RAW_DIR} 具有写权限！" >&2
      return 1
    fi
    echo "    [OK] shared/data/raw 软链与只读隔离校验通过 (${resolved_raw})"
  fi

  # 校验与《美股交易台》state.json 的只读联动边界
  if [[ -f "${TRADING_DESK_STATE}" ]]; then
    if ! sudo -u "${SERVICE_USER}" test -r "${TRADING_DESK_STATE}"; then
      echo "[ERROR] 跨台联动异常：${SERVICE_USER} 无法读取 ${TRADING_DESK_STATE}" >&2
      return 1
    fi
    if sudo -u "${SERVICE_USER}" test -w "${TRADING_DESK_STATE}"; then
      echo "[ERROR] 安全红线违背：${SERVICE_USER} 对 ${TRADING_DESK_STATE} 具有写权限！" >&2
      return 1
    fi
    echo "    [OK] 双台只读联动校验通过 (${SERVICE_USER} read-only on trading-desk state.json)"
  fi

  # 若存在只读口令或访问口令（仅内存中读取，绝不打印），附加验证 /api/picks/ledger 与 /api/picks 快读
  local code=""
  if [[ -f "${ENV_FILE}" ]]; then
    code="$(grep -E '^SCOUT_READONLY_PASSCODE=' "${ENV_FILE}" | head -n 1 | cut -d= -f2- | tr -d '\r' | sed 's/^["'\'']//;s/["'\'']$//' || true)"
    if [[ -z "${code}" ]]; then
      code="$(grep -E '^SCOUT_PASSCODE=' "${ENV_FILE}" | head -n 1 | cut -d= -f2- | tr -d '\r' | sed 's/^["'\'']//;s/["'\'']$//' || true)"
    fi
  fi
  if [[ -n "${code}" ]]; then
    if ! curl -fsS --max-time 45 -H "X-Scout-Passcode: ${code}" "http://127.0.0.1:${port}/api/picks/ledger?market=CN" >/dev/null; then
      echo "[ERROR] /api/picks/ledger?market=CN 校验失败（请检查 pick_ledger.jsonl 属主/权限）" >&2
      return 1
    fi
    local picks_time
    picks_time="$(curl -fsS --max-time 5 -o /dev/null -w '%{time_total}' -H "X-Scout-Passcode: ${code}" "http://127.0.0.1:${port}/api/picks?market=US" || echo "99")"
    echo "    [OK] /api/picks?market=US 回环耗时=${picks_time}s"
  fi
  return 0
}

render_unit_for_root() {
  local work_root="$1"
  local src_unit="${work_root}/deploy/stock-scout-desk.service"
  if [[ ! -f "${src_unit}" ]]; then
    src_unit="${APP_DIR}/deploy/stock-scout-desk.service"
  fi
  sed \
    -e "s|^WorkingDirectory=.*|WorkingDirectory=${work_root}|" \
    -e "s|^ExecStart=.*|ExecStart=${VENV_DIR}/bin/python ${work_root}/backend/server.py --host 127.0.0.1 --port ${PORT}|" \
    -e "s|^Environment=QUANT_DESK_ROOT=.*|Environment=QUANT_DESK_ROOT=${work_root}/quant-research-desk|" \
    "${src_unit}" > "${UNIT_FILE}"
  if ! grep -qE '^Environment=QUANT_DESK_ROOT=' "${UNIT_FILE}"; then
    sed -i "/^WorkingDirectory=/a Environment=QUANT_DESK_ROOT=${work_root}/quant-research-desk" "${UNIT_FILE}"
  fi
}

mkdir -p "${RELEASES_DIR}" "${DATA_DIR}/daily_picks"
ensure_shared_raw_isolation
fix_data_permissions

PREV_RELEASE=""
PREV_UNIT_BAK="$(mktemp /tmp/scout-unit-bak.XXXXXX)"
trap 'rm -f "${PREV_UNIT_BAK}"' EXIT
if [[ -f "${UNIT_FILE}" ]]; then
  cp -a "${UNIT_FILE}" "${PREV_UNIT_BAK}"
fi
if [[ -L "${CURRENT_LINK}" ]]; then
  PREV_RELEASE="$(readlink -f "${CURRENT_LINK}" || true)"
fi

TARGET_SHA=""
BUILD_SHA=""
RELEASE_NAME=""
RELEASE_DIR=""

if [[ -n "${BUNDLE_PATH}" ]]; then
  if [[ ! -f "${BUNDLE_PATH}" ]]; then
    echo "[ERROR] 未找到部署包: ${BUNDLE_PATH}" >&2
    exit 1
  fi
  BUILD_SHA="${SCOUT_BUILD_SHA:-$(sha256sum "${BUNDLE_PATH}" | awk '{print substr($1,1,12)}')}"
  TARGET_SHA="${BUILD_SHA}"
  RELEASE_NAME="$(date -u +%Y%m%dT%H%M%SZ)-${BUILD_SHA}"
  RELEASE_DIR="${RELEASES_DIR}/${RELEASE_NAME}"
  echo "==> [1/6] 解压离线部署包至不可变目录 ${RELEASE_DIR} (build ${BUILD_SHA})..."
  mkdir -p "${RELEASE_DIR}"
  tar -xzf "${BUNDLE_PATH}" -C "${RELEASE_DIR}"
  printf '%s\n' "${BUILD_SHA}" > "${RELEASE_DIR}/.release_commit"
else
  if [[ ! -d "${REPO_CACHE}/.git" ]]; then
    echo "==> 初始化只读 Git 仓库缓存 ${REPO_CACHE} (${REPO_URL})..."
    git clone --quiet --branch "${BRANCH}" "${REPO_URL}" "${REPO_CACHE}"
  else
    git -C "${REPO_CACHE}" remote set-url origin "${REPO_URL}"
  fi
  echo "==> 拉取远端代码 (${BRANCH})..."
  git -C "${REPO_CACHE}" fetch --tags origin "${BRANCH}" --quiet
  if [[ -n "${TARGET_COMMIT}" ]]; then
    TARGET_SHA="$(git -C "${REPO_CACHE}" rev-parse --verify "${TARGET_COMMIT}^{commit}")"
    if [[ "${SCOUT_REQUIRE_ON_BRANCH:-0}" == "1" ]]; then
      if ! git -C "${REPO_CACHE}" merge-base --is-ancestor "${TARGET_SHA}" "origin/${BRANCH}"; then
        echo "[ERROR] 提交 ${TARGET_SHA} 不在 origin/${BRANCH} 历史中，拒绝受限部署。" >&2
        exit 1
      fi
    fi
  else
    TARGET_SHA="$(git -C "${REPO_CACHE}" rev-parse --verify "origin/${BRANCH}^{commit}")"
  fi
  BUILD_SHA="${TARGET_SHA:0:12}"
  RELEASE_NAME="$(date -u +%Y%m%dT%H%M%SZ)-${BUILD_SHA}"
  RELEASE_DIR="${RELEASES_DIR}/${RELEASE_NAME}"
  echo "==> [1/6] 从 Git 构建不可变发布目录 ${RELEASE_DIR} (commit ${BUILD_SHA})..."
  mkdir -p "${RELEASE_DIR}"
  git -C "${REPO_CACHE}" archive "${TARGET_SHA}" | tar -x -C "${RELEASE_DIR}"
  printf '%s\n' "${TARGET_SHA}" > "${RELEASE_DIR}/.release_commit"
fi

# 挂载持久化目录与运行态文件（严禁覆盖线上 data/、shared/data/raw 与 watchlist.json）
echo "==> [2/6] 关联持久化数据目录、shared/data/raw 只读软链与自选池..."
rm -rf "${RELEASE_DIR}/data"
ln -sfn "${DATA_DIR}" "${RELEASE_DIR}/data"

mkdir -p "${RELEASE_DIR}/quant-research-desk/advisor"
if [[ -d "${SHARED_QUANT_DATA}" ]]; then
  # 仅同步静态 metadata / universe / universe_manifest.json 到共享数据区，绝不触碰 raw 与因子行情数据
  for meta_sub in metadata universe; do
    if [[ -d "${RELEASE_DIR}/quant-research-desk/data/${meta_sub}" ]]; then
      mkdir -p "${SHARED_QUANT_DATA}/${meta_sub}"
      cp -a "${RELEASE_DIR}/quant-research-desk/data/${meta_sub}/." "${SHARED_QUANT_DATA}/${meta_sub}/"
    fi
  done
  if [[ -d "${RELEASE_DIR}/quant-research-desk/data/factors" ]]; then
    while IFS= read -r -d '' mf; do
      rel_mf="${mf#${RELEASE_DIR}/quant-research-desk/data/}"
      mkdir -p "${SHARED_QUANT_DATA}/$(dirname "${rel_mf}")"
      cp -a "${mf}" "${SHARED_QUANT_DATA}/${rel_mf}"
    done < <(find "${RELEASE_DIR}/quant-research-desk/data/factors" -type f -name 'universe_manifest.json' -print0)
  fi
  rm -rf "${RELEASE_DIR}/quant-research-desk/data"
  ln -sfn "${SHARED_QUANT_DATA}" "${RELEASE_DIR}/quant-research-desk/data"
elif [[ -d "${SHARED_RAW_DIR}" ]]; then
  mkdir -p "${RELEASE_DIR}/quant-research-desk/data"
  rm -rf "${RELEASE_DIR}/quant-research-desk/data/raw"
  ln -sfn "${SHARED_RAW_DIR}" "${RELEASE_DIR}/quant-research-desk/data/raw"
fi
if [[ -f "${SHARED_WATCHLIST}" ]]; then
  ln -sfn "${SHARED_WATCHLIST}" "${RELEASE_DIR}/quant-research-desk/advisor/watchlist.json"
fi
if [[ -f "${SHARED_JOURNAL}" ]]; then
  ln -sfn "${SHARED_JOURNAL}" "${RELEASE_DIR}/quant-research-desk/advisor/signal_journal.jsonl"
fi

# 同步环境依赖（1.6 GiB VPS 复用共享 .venv，仅在锁文件哈希变更时执行 pip 安装）
echo "==> [3/6] 校验 Python 虚拟环境依赖..."
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  python3 -m venv "${VENV_DIR}"
fi
REQ_TARGET="${RELEASE_DIR}/requirements.txt"
if [[ "${USE_LOCK}" == "1" && -f "${RELEASE_DIR}/requirements.lock.txt" ]]; then
  REQ_TARGET="${RELEASE_DIR}/requirements.lock.txt"
fi
REQ_HASH="$(sha256sum "${REQ_TARGET}" | awk '{print $1}')"
STAMP_FILE="${VENV_DIR}/.deps_sha256"
CUR_HASH="$(cat "${STAMP_FILE}" 2>/dev/null || true)"
if [[ "${REQ_HASH}" != "${CUR_HASH}" ]]; then
  echo "    检测到依赖清单变化，安装 $(basename "${REQ_TARGET}")..."
  "${VENV_DIR}/bin/pip" install --quiet -r "${REQ_TARGET}"
  printf '%s\n' "${REQ_HASH}" > "${STAMP_FILE}"
else
  echo "    依赖指纹一致，跳过 pip 安装（节省 1.6 GiB 主机内存）"
fi

# 同步 .env 中 QUANT_DESK_ROOT 指向 current/quant-research-desk（避免读到旧目录模块）
if [[ -f "${ENV_FILE}" ]]; then
  if grep -qE '^QUANT_DESK_ROOT=' "${ENV_FILE}"; then
    sed -i "s|^QUANT_DESK_ROOT=.*|QUANT_DESK_ROOT=${CURRENT_LINK}/quant-research-desk|" "${ENV_FILE}"
  else
    echo "QUANT_DESK_ROOT=${CURRENT_LINK}/quant-research-desk" >> "${ENV_FILE}"
  fi
fi

# 代码目录仅 root 可写、stockscout 只读；不解引用软链（保护 data/ 与 shared/data/raw）
echo "==> [4/6] 收口文件属主与权限..."
chown -hR "root:${SERVICE_GROUP}" "${RELEASE_DIR}"
find "${RELEASE_DIR}" -not -type l -exec chmod a+rX,go-w {} +
rm -f "${APP_DIR}"/frontend/index.html.bak.* 2>/dev/null || true
ensure_shared_raw_isolation
fix_data_permissions

echo "==> [5/6] 原子切换 current -> ${RELEASE_DIR} 并重启 stock-scout-desk..."
ln -sfn "${RELEASE_DIR}" "${CURRENT_LINK}.next"
mv -Tf "${CURRENT_LINK}.next" "${CURRENT_LINK}"
render_unit_for_root "${CURRENT_LINK}"
systemctl daemon-reload
systemctl restart stock-scout-desk.service

echo "==> [6/6] 执行健康、双台只读联动与快读延迟验收..."
if ! verify_service_health "${PORT}" "${VENV_DIR}/bin/python" "${BUILD_SHA}"; then
  echo "[ERROR] 新版本 ${RELEASE_NAME} 健康检查失败，立即执行自动回滚！" >&2
  if [[ -n "${PREV_RELEASE}" && -d "${PREV_RELEASE}" ]]; then
    ln -sfn "${PREV_RELEASE}" "${CURRENT_LINK}.rollback"
    mv -Tf "${CURRENT_LINK}.rollback" "${CURRENT_LINK}"
    render_unit_for_root "${CURRENT_LINK}"
  else
    rm -f "${CURRENT_LINK}"
    if [[ -s "${PREV_UNIT_BAK}" ]]; then
      cp -a "${PREV_UNIT_BAK}" "${UNIT_FILE}"
    fi
    if [[ -f "${ENV_FILE}" ]]; then
      sed -i "s|^QUANT_DESK_ROOT=.*|QUANT_DESK_ROOT=${APP_DIR}/quant-research-desk|" "${ENV_FILE}"
    fi
  fi
  systemctl daemon-reload
  systemctl restart stock-scout-desk.service
  verify_service_health "${PORT}" "${VENV_DIR}/bin/python" "" || true
  exit 1
fi

# 清理超出保留数量的旧 release（永不删除当前版本）
if [[ "${KEEP_RELEASES}" -gt 0 ]]; then
  mapfile -t ALL_RELEASES < <(ls -1dt "${RELEASES_DIR}"/* 2>/dev/null || true)
  kept=0
  for r in "${ALL_RELEASES[@]}"; do
    if [[ "${r}" == "${RELEASE_DIR}" ]]; then
      kept=$((kept + 1))
      continue
    fi
    if [[ "${kept}" -lt "${KEEP_RELEASES}" ]]; then
      kept=$((kept + 1))
      continue
    fi
    rm -rf "${r}"
  done
fi

echo "==> 发布成功: ${RELEASE_NAME} (commit ${TARGET_SHA})"
