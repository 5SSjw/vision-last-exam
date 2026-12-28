#!/usr/bin/env python3
"""Comprehensive verifier edge-case test suite + blind text-only baseline check for geo-sar-optical-match-001."""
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

    # 1. Exact GT -> 1
    assert run_eval(json.dumps(gt))[0] == 1

    # 2. Permuted distractor order -> 1
    g2 = copy.deepcopy(gt)
    g2["distractors"] = list(reversed(g2["distractors"]))
    assert run_eval(json.dumps(g2))[0] == 1

    # 3. Exact inclusive boundaries: +4.0 deg passes, +4.0001 fails; +12.0 px passes, +12.0001 fails
    g_az_in = copy.deepcopy(gt)
    g_az_in["matches"]["s_01"]["azimuth_deg"] = (g_az_in["matches"]["s_01"]["azimuth_deg"] + 4.0) % 360.0
    assert run_eval(json.dumps(g_az_in))[0] == 1
    g_az_out = copy.deepcopy(gt)
    g_az_out["matches"]["s_01"]["azimuth_deg"] = (g_az_out["matches"]["s_01"]["azimuth_deg"] + 4.0001) % 360.0
    assert run_eval(json.dumps(g_az_out))[0] == 0

    g_pos_in = copy.deepcopy(gt)
    g_pos_in["matches"]["s_01"]["center_xy"][0] += 12.0
    assert run_eval(json.dumps(g_pos_in))[0] == 1
    g_pos_out = copy.deepcopy(gt)
    g_pos_out["matches"]["s_01"]["center_xy"][0] += 12.0001
    assert run_eval(json.dumps(g_pos_out))[0] == 0

    # 4. Missing, empty, invalid JSON, null, NaN, Infinity
    for bad in [None, "", "{bad", "null", '{"distractors": null, "matches": null}', '{"distractors": NaN}', '{"distractors": Infinity}']:
        assert run_eval(bad)[0] == 0

    # 5. Extra key, duplicate key, whitespace key, bool-as-number, non-bijection
    g_ex = copy.deepcopy(gt); g_ex["extra"] = 1
    assert run_eval(json.dumps(g_ex))[0] == 0
    dup = json.dumps(gt)[:-1] + ', "distractors": ' + json.dumps(gt["distractors"]) + "}"
    assert run_eval(dup)[0] == 0
    g_ws = copy.deepcopy(gt); g_ws["matches"][" s_01 "] = g_ws["matches"].pop("s_01")
    assert run_eval(json.dumps(g_ws))[0] == 0
    g_bool = copy.deepcopy(gt); g_bool["matches"]["s_01"]["azimuth_deg"] = False
    assert run_eval(json.dumps(g_bool))[0] == 0
    g_dup_o = copy.deepcopy(gt); g_dup_o["matches"]["s_02"]["optical"] = g_dup_o["matches"]["s_01"]["optical"]
    assert run_eval(json.dumps(g_dup_o))[0] == 0

    # 6. Blind text-only placeholder baseline (sequential o_01..o_10, 0 deg, [224,224]) -> 0
    blind_placeholder = {
        "distractors": ["o_11", "o_12", "o_13", "o_14"],
        "matches": {f"s_{i:02d}": {"optical": f"o_{i:02d}", "azimuth_deg": 0.0, "center_xy": [224.0, 224.0]} for i in range(1, 11)},
    }
    rew_b, rep_b = run_eval(json.dumps(blind_placeholder))
    assert rew_b == 0
    print(f"ALL VERIFIER EDGE-CASE TESTS PASSED (18/18) | blind placeholder baseline: reward={rew_b}, scenes={rep_b['scenes_matched']}/10")


if __name__ == "__main__":
    main()
