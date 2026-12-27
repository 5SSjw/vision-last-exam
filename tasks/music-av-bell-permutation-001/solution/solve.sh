#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"
cat <<'EOF' > "$workspace/answer.json"
{
  "final_slots": {
    "slot_1": "F5",
    "slot_2": "C6",
    "slot_3": "B5",
    "slot_4": "D5",
    "slot_5": "E5",
    "slot_6": "G5",
    "slot_7": "C5",
    "slot_8": "A5"
  }
}
EOF
