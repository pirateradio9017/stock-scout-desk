#!/usr/bin/env bash
set -euo pipefail

# Stock Scout Desk — Ubuntu 24.04/22.04 一键部署脚本（与 /opt/stock-trading-desk 完全隔离共存）
# 用法示例：
#   1) 使用已上传压缩包安装（推荐，免 git 凭据）：
#      sudo BUNDLE_PATH=/tmp/stock-scout-desk-vps.tar.gz SCOUT_PASSCODE='你的口令' SCOUT_ORIGIN_SECRET='随机密钥' bash install_vps.sh
#   2) 自定义域名（可选，默认自动使用 scout.<IP>.sslip.io 申请正式 HTTPS 证书）：
#      sudo SCOUT_DOMAIN=scout.example.com bash install_vps.sh

APP_DIR="/opt/stock-scout-desk"
TRADING_DESK_ENV="/opt/stock-trading-desk/.env"
BUNDLE_PATH="${BUNDLE_PATH:-/tmp/stock-scout-desk-vps.tar.gz}"
SCOUT_DOMAIN="${SCOUT_DOMAIN:-}"
SCOUT_PORT="${SCOUT_PORT:-8799}"
SKIP_PROXY="${SCOUT_SKIP_PROXY:-0}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] 请使用 root 或 sudo 运行此脚本。" >&2
  exit 1
fi

echo "==> [1/6] 检查系统基础依赖 (Python 3 / venv / curl / tar)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip curl tar ca-certificates

echo "==> [2/6] 部署代码与量化基础数据到 ${APP_DIR}..."
mkdir -p "${APP_DIR}"
if [[ -f "${BUNDLE_PATH}" ]]; then
  # 保留已有的 .env、线上自选池与历史推票记录，避免升级覆盖
  TMP_KEEP="$(mktemp -d)"
  trap 'rm -rf "${TMP_KEEP}"' EXIT
  [[ -f "${APP_DIR}/.env" ]] && cp -a "${APP_DIR}/.env" "${TMP_KEEP}/.env"
  [[ -f "${APP_DIR}/quant-research-desk/advisor/watchlist.json" ]] && cp -a "${APP_DIR}/quant-research-desk/advisor/watchlist.json" "${TMP_KEEP}/watchlist.json"
  [[ -d "${APP_DIR}/data/daily_picks" ]] && cp -a "${APP_DIR}/data/daily_picks" "${TMP_KEEP}/daily_picks"
  [[ -f "${APP_DIR}/data/schedule_config.json" ]] && cp -a "${APP_DIR}/data/schedule_config.json" "${TMP_KEEP}/schedule_config.json"

  tar -xzf "${BUNDLE_PATH}" -C "${APP_DIR}"

  [[ -f "${TMP_KEEP}/.env" ]] && cp -a "${TMP_KEEP}/.env" "${APP_DIR}/.env"
  if [[ -f "${TMP_KEEP}/watchlist.json" ]]; then
    mkdir -p "${APP_DIR}/quant-research-desk/advisor"
    cp -a "${TMP_KEEP}/watchlist.json" "${APP_DIR}/quant-research-desk/advisor/watchlist.json"
  fi
  if [[ -d "${TMP_KEEP}/daily_picks" ]]; then
    mkdir -p "${APP_DIR}/data/daily_picks"
    cp -an "${TMP_KEEP}/daily_picks/." "${APP_DIR}/data/daily_picks/" || true
  fi
  [[ -f "${TMP_KEEP}/schedule_config.json" ]] && cp -a "${TMP_KEEP}/schedule_config.json" "${APP_DIR}/data/schedule_config.json"
else
  echo "[ERROR] 未找到部署包: ${BUNDLE_PATH}" >&2
  exit 1
fi
mkdir -p "${APP_DIR}/data/daily_picks"

echo "==> [3/6] 创建 Python 虚拟环境并安装依赖..."
if [[ ! -x "${APP_DIR}/.venv/bin/python" ]]; then
  python3 -m venv "${APP_DIR}/.venv"
fi
"${APP_DIR}/.venv/bin/pip" install --quiet --upgrade pip
"${APP_DIR}/.venv/bin/pip" install --quiet -r "${APP_DIR}/requirements.txt"

echo "==> [4/6] 配置生产环境变量 (${APP_DIR}/.env)..."
ENV_FILE="${APP_DIR}/.env"

read_env_val() {
  local file="$1" key="$2"
  [[ -f "${file}" ]] || return 0
  grep -E "^${key}=" "${file}" | tail -n 1 | cut -d '=' -f 2- | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//" || true
}

if [[ ! -f "${ENV_FILE}" ]]; then
  DS_KEY="${DEEPSEEK_API_KEY:-$(read_env_val "${TRADING_DESK_ENV}" DEEPSEEK_API_KEY)}"
  GM_KEY="${GEMINI_API_KEY:-$(read_env_val "${TRADING_DESK_ENV}" GEMINI_API_KEY)}"
  ORIGIN_SEC="${SCOUT_ORIGIN_SECRET:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}"
  PASSCODE="${SCOUT_PASSCODE:-}"
  if [[ -z "${PASSCODE}" && -t 0 ]]; then
    read -r -s -p "请设置个股投研台访问口令 (SCOUT_PASSCODE，回车自动生成): " PASSCODE || true
    echo ""
  fi
  if [[ -z "${PASSCODE}" ]]; then
    PASSCODE="$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')"
    echo "    [INFO] 已自动生成访问口令并写入 ${ENV_FILE}（请用 grep ^SCOUT_PASSCODE= ${ENV_FILE} 查看）"
  fi
  cat > "${ENV_FILE}" <<EOF
DEEPSEEK_API_KEY=${DS_KEY}
GEMINI_API_KEY=${GM_KEY}
SCOUT_LLM_PROVIDER=auto
DEEPSEEK_PORTFOLIO_MODEL=${DEEPSEEK_PORTFOLIO_MODEL:-deepseek-flash}
DEEPSEEK_REASON_MODEL=${DEEPSEEK_REASON_MODEL:-deepseek-flash}
DEEPSEEK_FLASH_THINKING=${DEEPSEEK_FLASH_THINKING:-disabled}
DEEPSEEK_REASONING_EFFORT=${DEEPSEEK_REASONING_EFFORT:-low}
DEEPSEEK_NEWS_MODEL=${DEEPSEEK_NEWS_MODEL:-deepseek-flash}
SCOUT_NEWS_USE_LLM=${SCOUT_NEWS_USE_LLM:-0}
TRADING_DESK_DATA_DIR=/opt/stock-trading-desk/data

SCOUT_DEPLOY_MODE=cloud
SCOUT_HOST=127.0.0.1
SCOUT_PORT=${SCOUT_PORT}
QUANT_DESK_ROOT=${APP_DIR}/quant-research-desk

SCOUT_ORIGIN_SECRET=${ORIGIN_SEC}
SCOUT_PASSCODE=${PASSCODE}
EOF
  chmod 600 "${ENV_FILE}"
  echo "    已生成 ${ENV_FILE}（权限 600；已自动复用现有 DeepSeek/Gemini 密钥配置）"
else
  # 如显式传入新密钥或口令，则按需更新；否则保留现有配置
  if [[ -n "${SCOUT_ORIGIN_SECRET:-}" ]]; then
    sed -i '/^SCOUT_ORIGIN_SECRET=/d' "${ENV_FILE}"
    echo "SCOUT_ORIGIN_SECRET=${SCOUT_ORIGIN_SECRET}" >> "${ENV_FILE}"
  fi
  if [[ -n "${SCOUT_PASSCODE:-}" ]]; then
    sed -i '/^SCOUT_PASSCODE=/d' "${ENV_FILE}"
    echo "SCOUT_PASSCODE=${SCOUT_PASSCODE}" >> "${ENV_FILE}"
  fi
  if [[ -n "${DEEPSEEK_API_KEY:-}" ]]; then
    sed -i '/^DEEPSEEK_API_KEY=/d' "${ENV_FILE}"
    echo "DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}" >> "${ENV_FILE}"
  fi
  grep -qE '^DEEPSEEK_PORTFOLIO_MODEL=' "${ENV_FILE}" || echo 'DEEPSEEK_PORTFOLIO_MODEL=deepseek-flash' >> "${ENV_FILE}"
  grep -qE '^DEEPSEEK_FLASH_THINKING=' "${ENV_FILE}" || echo 'DEEPSEEK_FLASH_THINKING=disabled' >> "${ENV_FILE}"
  grep -qE '^DEEPSEEK_REASONING_EFFORT=' "${ENV_FILE}" || echo 'DEEPSEEK_REASONING_EFFORT=low' >> "${ENV_FILE}"
  grep -qE '^SCOUT_NEWS_USE_LLM=' "${ENV_FILE}" || echo 'SCOUT_NEWS_USE_LLM=0' >> "${ENV_FILE}"
  grep -qE '^TRADING_DESK_DATA_DIR=' "${ENV_FILE}" || echo 'TRADING_DESK_DATA_DIR=/opt/stock-trading-desk/data' >> "${ENV_FILE}"
  chmod 600 "${ENV_FILE}"
  echo "    保留并更新已有 ${ENV_FILE}"
fi

echo "==> [5/6] 注册并启动 systemd 常驻服务 (stock-scout-desk)..."
cp "${APP_DIR}/deploy/stock-scout-desk.service" /etc/systemd/system/stock-scout-desk.service
systemctl daemon-reload
systemctl enable stock-scout-desk.service >/dev/null
systemctl restart stock-scout-desk.service

HEALTH_OK=0
for _ in $(seq 1 25); do
  if curl -fsS "http://127.0.0.1:${SCOUT_PORT}/api/health" >/dev/null 2>&1; then
    HEALTH_OK=1
    break
  fi
  sleep 1
done
if [[ "${HEALTH_OK}" != "1" ]]; then
  echo "[ERROR] stock-scout-desk 启动健康检查失败，最近日志：" >&2
  journalctl -u stock-scout-desk -n 30 --no-pager >&2 || true
  exit 1
fi
echo "    本机健康检查通过: $(curl -fsS "http://127.0.0.1:${SCOUT_PORT}/api/health")"

echo "==> [6/6] 配置 Caddy 独立 HTTPS 反向代理（不改动现有美股交易台规则）..."
PUBLIC_IP="$(curl -fsS --max-time 6 https://api.ipify.org || curl -fsS --max-time 6 https://ifconfig.me || echo '')"
ACCESS_URL="http://127.0.0.1:${SCOUT_PORT}"
if [[ "${SKIP_PROXY}" != "1" ]]; then
  if ! command -v caddy >/dev/null 2>&1; then
    echo "    安装 Caddy..."
    apt-get install -y -qq gnupg debian-keyring debian-archive-keyring apt-transport-https
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -qq
    apt-get install -y -qq caddy
  fi
  if [[ -z "${SCOUT_DOMAIN}" && -n "${PUBLIC_IP}" ]]; then
    SCOUT_DOMAIN="scout.${PUBLIC_IP//./-}.sslip.io"
  fi
  if [[ -n "${SCOUT_DOMAIN}" ]]; then
    CADDYFILE="/etc/caddy/Caddyfile"
    mkdir -p /etc/caddy/sites.d
    touch "${CADDYFILE}"
    cp -a "${CADDYFILE}" "${CADDYFILE}.bak.$(date +%Y%m%d%H%M%S)"
    if ! grep -Fq "import /etc/caddy/sites.d/*.caddy" "${CADDYFILE}"; then
      printf "\nimport /etc/caddy/sites.d/*.caddy\n" >> "${CADDYFILE}"
    fi
    cat > /etc/caddy/sites.d/stock-scout-desk.caddy <<EOF
${SCOUT_DOMAIN} {
    encode zstd gzip
    reverse_proxy 127.0.0.1:${SCOUT_PORT}
}
EOF
    if caddy validate --config "${CADDYFILE}" >/dev/null 2>&1; then
      systemctl enable caddy >/dev/null
      systemctl reload caddy || systemctl restart caddy
      ACCESS_URL="https://${SCOUT_DOMAIN}"
    else
      echo "[ERROR] Caddyfile 校验失败，已保留原配置，请检查 ${CADDYFILE} 与 /etc/caddy/sites.d/" >&2
      exit 1
    fi
  fi
fi

echo "============================================================"
echo " Stock Scout Desk VPS 部署完成！"
echo " 源站 HTTPS: ${ACCESS_URL}"
echo " 服务状态  : systemctl status stock-scout-desk"
echo " 实时日志  : journalctl -u stock-scout-desk -f"
echo " 环境变量  : ${ENV_FILE} (chmod 600)"
echo "============================================================"
