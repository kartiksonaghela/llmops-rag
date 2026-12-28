#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/rag-app"

if [ -f "${APP_DIR}/docker-compose.yml" ]; then
  docker compose -f "${APP_DIR}/docker-compose.yml" down
fi