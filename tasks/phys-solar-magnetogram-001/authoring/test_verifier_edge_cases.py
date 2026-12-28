#!/usr/bin/env python3
"""Verifier edge-case test suite for phys-solar-magnetogram-001 v2."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
EVAL = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"


def run_eval(pred_text: str | None) -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as td:
        pred_p = Path(td) / "answer.json"
        rew_p = Path(td) / "reward.txt"
        rep_p = Path(td) / "report.json"
        if pred_text is not None:
            pred_p.write_text(pred_text, encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(EVAL), "--gt", str(GT_PATH), "--pred", str(pred_p), "--reward", str(rew_p), "--report", str(rep_p)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"evaluate.py crashed: {r.stderr}"
        return int(rew_p.read_text().strip()), json.loads(rep_p.read_text())


def main() -> None:
    gt_full = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt = {k: gt_full[k] for k in ("chronological_order", "distractor_magnetograms", "distractor_euv171", "triplets")}

    assert run_eval(json.dumps(gt))[0] == 1

    # Order-independent distractors
    g2 = copy.deepcopy(gt)
    g2["distractor_magnetograms"] = list(reversed(g2["distractor_magnetograms"]))
    g2["distractor_euv171"] = list(reversed(g2["distractor_euv171"]))
    assert run_eval(json.dumps(g2))[0] == 1

    # Inclusive boundary: exact +2.5000 deg passes; +2.5001 deg fails!
    g_in = copy.deepcopy(gt)
    g_in["triplets"]["c_01"]["m_to_c_roll_deg"] = (g_in["triplets"]["c_01"]["m_to_c_roll_deg"] + 2.5) % 360.0
    assert run_eval(json.dumps(g_in))[0] == 1

    g_out = copy.deepcopy(gt)
    g_out["triplets"]["c_01"]["m_to_c_roll_deg"] = (g_out["triplets"]["c_01"]["m_to_c_roll_deg"] + 2.5001) % 360.0
    assert run_eval(json.dumps(g_out))[0] == 0

    # Malformed / missing / NaN
    for bad in [None, "", "{bad", '{"chronological_order": NaN}']:
        assert run_eval(bad)[0] == 0

    # Extra key, duplicate key, whitespace key, int-as-bool, single polarity flip, single mirror flip, single swap
    g_extra = copy.deepcopy(gt); g_extra["extra"] = 1
    assert run_eval(json.dumps(g_extra))[0] == 0

    dup = json.dumps(gt)[:-1] + ', "distractor_euv171": ' + json.dumps(gt["distractor_euv171"]) + "}"
    assert run_eval(dup)[0] == 0

    g_ws = copy.deepcopy(gt); g_ws["triplets"][" c_01 "] = g_ws["triplets"].pop("c_01")
    assert run_eval(json.dumps(g_ws))[0] == 0

    g_ib = copy.deepcopy(gt); g_ib["triplets"]["c_01"]["polarity_inverted"] = int(g_ib["triplets"]["c_01"]["polarity_inverted"])
    assert run_eval(json.dumps(g_ib))[0] == 0

    g_pol = copy.deepcopy(gt); g_pol["triplets"]["c_01"]["polarity_inverted"] = not g_pol["triplets"]["c_01"]["polarity_inverted"]
    assert run_eval(json.dumps(g_pol))[0] == 0

    g_mir = copy.deepcopy(gt); g_mir["triplets"]["c_01"]["e_mirrored"] = not g_mir["triplets"]["c_01"]["e_mirrored"]
    assert run_eval(json.dumps(g_mir))[0] == 0

    g_sw = copy.deepcopy(gt)
    g_sw["chronological_order"][0], g_sw["chronological_order"][1] = g_sw["chronological_order"][1], g_sw["chronological_order"][0]
    assert run_eval(json.dumps(g_sw))[0] == 0

    print("ALL VERIFIER EDGE-CASE TESTS PASSED (15/15)")


if __name__ == "__main__":
    main()
