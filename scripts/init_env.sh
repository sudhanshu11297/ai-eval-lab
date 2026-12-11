#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# init_env.sh: create .env from .env.example with freshly generated secrets.
# Safe to re-run: an existing .env is kept, and only values still set to
# CHANGEME (or missing keys) are filled in. Your model choices are preserved.
# -----------------------------------------------------------------------------
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env"
EXAMPLE="${ROOT_DIR}/.env.example"

if [[ ! -f "${ENV_FILE}" ]]; then
  cp "${EXAMPLE}" "${ENV_FILE}"
  echo "Created .env from .env.example"
else
  # Append any keys that exist in the example but not yet in .env (older Phase 1 .env files).
  while IFS= read -r line; do
    [[ "${line}" =~ ^[A-Z_]+= ]] || continue
    key="${line%%=*}"
    grep -qE "^${key}=" "${ENV_FILE}" || echo "${line}" >> "${ENV_FILE}"
  done < "${EXAMPLE}"
fi

rand_hex() { openssl rand -hex "$1"; }
set_if_placeholder() {  # key value
  local key="$1" value="$2"
  if grep -qE "^${key}=(.*CHANGEME.*)?$" "${ENV_FILE}"; then
    # Use a temp file instead of sed -i for macOS/Linux portability.
    awk -v k="${key}" -v v="${value}" 'BEGIN{FS=OFS="="} $1==k {$0=k"="v} {print}' "${ENV_FILE}" > "${ENV_FILE}.tmp" && mv "${ENV_FILE}.tmp" "${ENV_FILE}"
  fi
}

PK="pk-lf-$(rand_hex 16)"
SK="sk-lf-$(rand_hex 16)"
set_if_placeholder LANGFUSE_INIT_PROJECT_PUBLIC_KEY "${PK}"
set_if_placeholder LANGFUSE_INIT_PROJECT_SECRET_KEY "${SK}"
# The native backend uses the same project keys.
PK_NOW="$(grep -E '^LANGFUSE_INIT_PROJECT_PUBLIC_KEY=' "${ENV_FILE}" | cut -d= -f2-)"
SK_NOW="$(grep -E '^LANGFUSE_INIT_PROJECT_SECRET_KEY=' "${ENV_FILE}" | cut -d= -f2-)"
set_if_placeholder LANGFUSE_PUBLIC_KEY "${PK_NOW}"
set_if_placeholder LANGFUSE_SECRET_KEY "${SK_NOW}"
set_if_placeholder LANGFUSE_INIT_USER_PASSWORD "$(rand_hex 12)"
set_if_placeholder LANGFUSE_SALT "$(rand_hex 32)"
set_if_placeholder LANGFUSE_ENCRYPTION_KEY "$(rand_hex 32)"
set_if_placeholder LANGFUSE_NEXTAUTH_SECRET "$(rand_hex 32)"
set_if_placeholder POSTGRES_PASSWORD "$(rand_hex 16)"
set_if_placeholder CLICKHOUSE_PASSWORD "$(rand_hex 16)"
set_if_placeholder REDIS_PASSWORD "$(rand_hex 16)"
set_if_placeholder MINIO_ROOT_PASSWORD "$(rand_hex 16)"
set_if_placeholder GRAFANA_ADMIN_PASSWORD "$(rand_hex 12)"

if grep -q "CHANGEME" "${ENV_FILE}"; then
  echo "WARNING: some CHANGEME values remain in .env:" >&2
  grep -n "CHANGEME" "${ENV_FILE}" >&2
fi
echo
echo "Logins (stored in .env, which git ignores):"
echo "  Langfuse  http://localhost:3000  user: $(grep -E '^LANGFUSE_INIT_USER_EMAIL=' "${ENV_FILE}" | cut -d= -f2-)  password: see LANGFUSE_INIT_USER_PASSWORD in .env"
echo "  Grafana   http://localhost:3001  user: admin  password: see GRAFANA_ADMIN_PASSWORD in .env"
