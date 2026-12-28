#!/usr/bin/env bash
set -euo pipefail

REGION="ap-south-1"
ACCOUNT_ID="448070555269"
SECRET_ID="rag-app"
APP_DIR="/opt/rag-app"
APP_USER="ubuntu"

command -v aws >/dev/null 2>&1 || { echo "AWS CLI is not installed" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "jq is not installed" >&2; exit 1; }

SECRET_JSON="$(aws secretsmanager get-secret-value \
  --region "${REGION}" \
  --secret-id "${SECRET_ID}" \
  --query SecretString \
  --output text)"

if [ -z "${SECRET_JSON}" ] || [ "${SECRET_JSON}" = "None" ]; then
  echo "Secrets Manager secret ${SECRET_ID} has no SecretString" >&2
  exit 1
fi

printf '%s' "${SECRET_JSON}" | jq -er 'to_entries | map("\(.key)=\(.value | tostring)") | join("\n")' \
  > "${APP_DIR}/.env"
chmod 600 "${APP_DIR}/.env"
chown "${APP_USER}:${APP_USER}" "${APP_DIR}/.env"

aws ecr get-login-password --region "${REGION}" \
  | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"

docker compose -f "${APP_DIR}/docker-compose.yml" pull
docker compose -f "${APP_DIR}/docker-compose.yml" up -d --remove-orphans
docker compose -f "${APP_DIR}/docker-compose.yml" ps