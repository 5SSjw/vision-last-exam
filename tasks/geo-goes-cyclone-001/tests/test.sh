#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${VLE_WORKSPACE_DIR:-/workspace}"
LOG_DIR="${VLE_LOG_DIR:-/logs/verifier}"
PYTHON_BIN="${VLE_PYTHON:-python3}"

mkdir -p "${LOG_DIR}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/evaluate.py" \
  --gt "${SCRIPT_DIR}/gt.json" \
  --pred "${WORKSPACE_DIR}/answer.json" \
  --reward "${LOG_DIR}/reward.txt" \
  --report "${LOG_DIR}/report.json"
