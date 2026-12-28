#!/usr/bin/env bash
set -euo pipefail

HEALTH_URL="http://127.0.0.1:8000/health/dependencies"
COMPOSE_FILE="/opt/rag-app/docker-compose.yml"
ATTEMPTS=3
SLEEP_SECONDS=15
CURL_TIMEOUT=120

for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
  if RESPONSE="$(curl --fail --silent --show-error \
    --max-time "${CURL_TIMEOUT}" "${HEALTH_URL}")"; then
    if printf '%s' "${RESPONSE}" | jq -e '.overall_health == "healthy"' >/dev/null; then
      echo "API dependency health check passed."
      exit 0
    fi
  fi

  echo "Health check ${attempt}/${ATTEMPTS} not ready yet."
  if (( attempt < ATTEMPTS )); then
    sleep "${SLEEP_SECONDS}"
  fi
done

echo "API failed the dependency health check; recent container logs:" >&2
docker compose -f "${COMPOSE_FILE}" logs --tail=100 >&2 || true
exit 1