#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:${HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="${MADOKA_FORECAST_LOG_DIR:-${HOME}/.local/state/madoka-forecast}"
LOG_FILE="${LOG_DIR}/poll.log"
LOCK_DIR="${TMPDIR:-/tmp}/madoka-forecast-poll.lock"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

mkdir -p "${LOG_DIR}"

# Non-blocking single-instance lock (skip quietly if previous run still active)
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] previous poll still running, skipping" >> "${LOG_FILE}"
  exit 0
fi
trap 'rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT

cd "${REPO_DIR}"
MODE_FLAG="${1:---live}"
TOURNAMENTS="${MADOKA_FORECAST_TOURNAMENTS:-minibench,spring-futureeval-2027}"
PASSES="${MADOKA_FORECAST_PASSES:-2}"
MAX_QUESTIONS="${MADOKA_FORECAST_MAX:-6}"
export MADOKA_FORECAST_MODEL="${MADOKA_FORECAST_MODEL:-gemini-4-neon-medium}"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] poll start (${MODE_FLAG}, tournaments=${TOURNAMENTS})" >> "${LOG_FILE}"
PYTHONPATH=src "${PYTHON_BIN}" -m madoka_forecast.cli poll \
  --tournaments "${TOURNAMENTS}" \
  --passes "${PASSES}" \
  --max "${MAX_QUESTIONS}" \
  ${MODE_FLAG} >> "${LOG_FILE}" 2>&1 || echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] poll exited non-zero" >> "${LOG_FILE}"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] poll done" >> "${LOG_FILE}"
