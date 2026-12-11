#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# pull_models.sh: download every model listed in .env (candidates, evaluator,
# and the RAG embedding model).
#
# Why a script instead of typing `ollama pull` three times?
#   The list of models lives in ONE place (.env). The backend (Phase 2), the
#   evaluator (Phase 5) and this script all read the same list, so they can
#   never drift apart. That "single source of truth" habit matters a lot once
#   you start comparing models: a typo in one place means you silently
#   evaluate a different model than you think.
#
# Usage (from the project root):   ./scripts/pull_models.sh
# -----------------------------------------------------------------------------
set -euo pipefail   # stop on the first error, on unset variables, and on pipe failures

# Resolve the project root no matter where the script is called from.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "ERROR: ${ENV_FILE} not found. Run: ./scripts/init_env.sh" >&2
  exit 1
fi

# Read only the two keys we need from .env (ignores comments and other keys).
# `|| true` keeps `set -e` from aborting when grep finds nothing; we check below.
CANDIDATES="$(grep -E '^CANDIDATE_MODELS=' "${ENV_FILE}" | tail -n1 | cut -d= -f2- || true)"
EVALUATOR="$(grep -E '^EVALUATOR_MODEL=' "${ENV_FILE}" | tail -n1 | cut -d= -f2- || true)"
# Embedding model for RAG (Phase 10); optional in Phase 1 .env files.
EMBEDDING="$(grep -E '^EMBEDDING_MODEL=' "${ENV_FILE}" | tail -n1 | cut -d= -f2- || true)"

if [[ -z "${CANDIDATES}" || -z "${EVALUATOR}" ]]; then
  echo "ERROR: CANDIDATE_MODELS and EVALUATOR_MODEL must both be set in .env" >&2
  exit 1
fi

# Fail early with a helpful message if the Ollama CLI or server is missing.
if ! command -v ollama >/dev/null 2>&1; then
  echo "ERROR: 'ollama' command not found. Install Ollama first (see docs/phase-01)." >&2
  exit 1
fi
if ! ollama list >/dev/null 2>&1; then
  echo "ERROR: Ollama server is not reachable. On macOS open the Ollama app," >&2
  echo "       or run 'ollama serve' in another terminal." >&2
  exit 1
fi

# Split "a,b,c" into an array and append the evaluator.
IFS=',' read -r -a MODELS <<< "${CANDIDATES}"
MODELS+=("${EVALUATOR}")
[[ -n "${EMBEDDING}" ]] && MODELS+=("${EMBEDDING}")

echo "Models to pull: ${MODELS[*]}"
for model in "${MODELS[@]}"; do
  model="$(echo "${model}" | xargs)"   # trim whitespace around each name
  [[ -z "${model}" ]] && continue
  echo
  echo "==> ollama pull ${model}"
  # `ollama pull` is idempotent: if the model is already present and current,
  # it only verifies the layers and finishes quickly.
  ollama pull "${model}"
done

echo
echo "Done. Installed models:"
ollama list
