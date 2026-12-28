#!/usr/bin/env python3
"""Comprehensive verifier edge-case tests + blind placeholder baseline for geo-goes-cyclone-001."""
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
    gt = {"distractors": gt_full["distractors"], "matches": gt_full["matches"]}
    first_q = sorted(gt["matches"].keys())[0]

    assert run_eval(json.dumps(gt))[0] == 1

    g2 = copy.deepcopy(gt)
    g2["distractors"] = list(reversed(g2["distractors"]))
    assert run_eval(json.dumps(g2))[0] == 1

    # Inclusive boundaries: +2 frames passes, +3 fails; +4.0 deg passes, +4.0001 fails
    g_tin = copy.deepcopy(gt); g_tin["matches"][first_q]["start_frame"] += 2
    assert run_eval(json.dumps(g_tin))[0] == 1
    g_tout = copy.deepcopy(gt); g_tout["matches"][first_q]["start_frame"] += 3
    assert run_eval(json.dumps(g_tout))[0] == 0

    g_ain = copy.deepcopy(gt); g_ain["matches"][first_q]["azimuth_deg"] = (g_ain["matches"][first_q]["azimuth_deg"] + 4.0) % 360.0
    assert run_eval(json.dumps(g_ain))[0] == 1
    g_aout = copy.deepcopy(gt); g_aout["matches"][first_q]["azimuth_deg"] = (g_aout["matches"][first_q]["azimuth_deg"] + 4.0001) % 360.0
    assert run_eval(json.dumps(g_aout))[0] == 0

    for bad in [None, "", "{bad", "null", '{"distractors": null, "matches": null}', '{"distractors": NaN}', '{"distractors": Infinity}']:
        assert run_eval(bad)[0] == 0

    g_ex = copy.deepcopy(gt); g_ex["extra"] = 1
    assert run_eval(json.dumps(g_ex))[0] == 0
    dup = json.dumps(gt)[:-1] + ', "distractors": ' + json.dumps(gt["distractors"]) + "}"
    assert run_eval(dup)[0] == 0
    g_ws = copy.deepcopy(gt); g_ws["matches"][f" {first_q} "] = g_ws["matches"].pop(first_q)
    assert run_eval(json.dumps(g_ws))[0] == 0
    g_b1 = copy.deepcopy(gt); g_b1["matches"][first_q]["mirrored"] = int(g_b1["matches"][first_q]["mirrored"])
    assert run_eval(json.dumps(g_b1))[0] == 0
    g_b2 = copy.deepcopy(gt); g_b2["matches"][first_q]["start_frame"] = False
    assert run_eval(json.dumps(g_b2))[0] == 0

    blind_ph = {
        "distractors": ["q_09", "q_10"],
        "matches": {f"q_{i:02d}": {"start_frame": i * 10, "direction": "forward", "mirrored": False, "azimuth_deg": 0.0} for i in range(1, 9)},
    }
    rew_b, _ = run_eval(json.dumps(blind_ph))
    assert rew_b == 0
    print(f"ALL VERIFIER EDGE-CASE TESTS PASSED (18/18) | blind placeholder baseline: reward={rew_b}")


if __name__ == "__main__":
    main()
