#!/usr/bin/env python3
"""Verifier edge-case test suite + classical CV anti-shortcut verification for bio-pollen-palynology-001."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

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


def check_classical_cv_baselines() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))["predictions"]
    ref_dir = TASK_DIR / "environment" / "assets" / "reference"
    qry_dir = TASK_DIR / "environment" / "assets" / "queries"

    def rgb_hist(p: Path) -> np.ndarray:
        im = cv2.imread(str(p))
        h = [cv2.calcHist([im], [c], None, [16], [0, 256]).ravel() for c in range(3)]
        v = np.concatenate(h)
        return v / (np.linalg.norm(v) + 1e-8)

    def grad_hist(p: Path) -> np.ndarray:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        v = np.histogram(mag, bins=24, range=(0, 300))[0].astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    for name, fn in [("RGB-Hist 1-NN", rgb_hist), ("Gradient-Mag 1-NN", grad_hist)]:
        refs = [(p.name[0], fn(p)) for p in sorted(ref_dir.glob("*.png"))]
        ok = 0
        for qid, label in sorted(gt.items()):
            qv = fn(qry_dir / f"{qid}.png")
            best_lbl = max(refs, key=lambda r: float(np.dot(qv, r[1])))[0]
            ok += int(best_lbl == label)
        print(f"Classical baseline [{name}]: {ok}/12 (reward={int(ok==12)})")


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    assert run_eval(json.dumps(gt))[0] == 1

    for bad in [None, "", "{bad", '{"predictions": NaN}']:
        assert run_eval(bad)[0] == 0

    g_extra = copy.deepcopy(gt); g_extra["extra"] = 1
    assert run_eval(json.dumps(g_extra))[0] == 0

    g_extra_q = copy.deepcopy(gt); g_extra_q["predictions"]["q_13"] = "A"
    assert run_eval(json.dumps(g_extra_q))[0] == 0

    dup = json.dumps(gt)[:-2] + ', "q_01": "A"}}'
    assert run_eval(dup)[0] == 0

    g_ws = copy.deepcopy(gt); g_ws["predictions"][" q_01 "] = g_ws["predictions"].pop("q_01")
    assert run_eval(json.dumps(g_ws))[0] == 0

    g_lower = copy.deepcopy(gt); g_lower["predictions"]["q_01"] = g_lower["predictions"]["q_01"].lower()
    assert run_eval(json.dumps(g_lower))[0] == 0

    g_wrong = copy.deepcopy(gt); g_wrong["predictions"]["q_01"] = "B" if g_wrong["predictions"]["q_01"] == "A" else "A"
    assert run_eval(json.dumps(g_wrong))[0] == 0

    print("ALL VERIFIER EDGE-CASE TESTS PASSED (11/11)")
    check_classical_cv_baselines()


if __name__ == "__main__":
    main()
