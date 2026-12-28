#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"
cat <<'EOF' > "$workspace/answer.json"
{
  "final_slots": {
    "slot_1": {
      "top": 2,
      "front": 4
    },
    "slot_2": {
      "top": 6,
      "front": 5
    },
    "slot_3": {
      "top": 5,
      "front": 3
    },
    "slot_4": {
      "top": 3,
      "front": 2
    },
    "slot_5": {
      "top": 3,
      "front": 2
    },
    "slot_6": {
      "top": 3,
      "front": 6
    }
  }
}
EOF
