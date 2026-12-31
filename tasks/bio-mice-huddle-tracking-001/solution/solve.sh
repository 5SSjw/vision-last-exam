#!/usr/bin/env bash
set -euo pipefail

# Oracle reference solution for pure visual hyper-capacity task vle/bio-mice-huddle-tracking-001.
# Ground truth comes from the published Nature Methods (2026) UDMT multi-animal tracking dataset
# (Zenodo 14580256 & 20355567, CC-BY-4.0).
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"
cat <<'JSON_EOF' > "$workspace/answer.json"
{
  "matches": {
    "clip_a": {
      "M01": "E02",
      "M02": "E09",
      "M03": "E08",
      "M04": "E07",
      "M05": "E05",
      "M06": "E10",
      "M07": "E06",
      "M08": "E01",
      "M09": "E04",
      "M10": "E03"
    },
    "clip_b": {
      "M01": "E05",
      "M02": "E03",
      "M03": "E07",
      "M04": "E08",
      "M05": "E02",
      "M06": "E10",
      "M07": "E09",
      "M08": "E06",
      "M09": "E01",
      "M10": "E04"
    }
  }
}
JSON_EOF
