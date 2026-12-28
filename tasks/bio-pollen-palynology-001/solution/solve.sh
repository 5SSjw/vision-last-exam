#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "${WORKSPACE_DIR}"

cat <<'EOF' > "${WORKSPACE_DIR}/answer.json"
{
  "predictions": {
    "q_01": "D",
    "q_02": "C",
    "q_03": "D",
    "q_04": "B",
    "q_05": "B",
    "q_06": "A",
    "q_07": "C",
    "q_08": "D",
    "q_09": "C",
    "q_10": "A",
    "q_11": "B",
    "q_12": "A"
  }
}
EOF
