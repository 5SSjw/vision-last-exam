#!/usr/bin/env bash
set -euo pipefail

# Oracle reference solution for pure visual hyper-capacity task vle/bio-whaleshark-reid-001.
# Ground truth comes from expert-validated Wildbook for Whale Sharks multi-year photo-ID records
# (LILA BC / Wild Me, CDLA-Permissive-1.0).
cat <<'EOF' > /workspace/answer.json
{
  "matches": {
    "Q01": "G65",
    "Q02": "NONE",
    "Q03": "G50",
    "Q04": "NONE",
    "Q05": "G66",
    "Q06": "NONE",
    "Q07": "G12",
    "Q08": "NONE",
    "Q09": "G64",
    "Q10": "G39",
    "Q11": "G40",
    "Q12": "G52",
    "Q13": "G31",
    "Q14": "NONE",
    "Q15": "G16",
    "Q16": "G15",
    "Q17": "G32",
    "Q18": "NONE",
    "Q19": "G48",
    "Q20": "G19",
    "Q21": "G29",
    "Q22": "G09",
    "Q23": "G57",
    "Q24": "G71",
    "Q25": "G42",
    "Q26": "G10",
    "Q27": "G68",
    "Q28": "NONE",
    "Q29": "NONE",
    "Q30": "G02",
    "Q31": "G30",
    "Q32": "G58"
  }
}
EOF
