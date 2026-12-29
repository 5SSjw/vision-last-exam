#!/usr/bin/env python3
"""Edge-case tests for game-polyhedra-tumble-001 verifier."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
EVAL_PY = TASK_DIR / "tests" / "evaluate.py"
GT_JSON = TASK_DIR / "tests" / "gt.json"


def run_eval(payload: str | None) -> tuple[int, str, dict]:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        pred = tdir / "answer.json"
        rew = tdir / "reward.txt"
        rep = tdir / "report.json"
        if payload is not None:
            pred.write_text(payload, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(EVAL_PY), "--gt", str(GT_JSON), "--pred", str(pred), "--reward", str(rew), "--report", str(rep)],
            capture_output=True,
            text=True,
        )
        return res.returncode, rew.read_text().strip(), json.loads(rep.read_text())


def main() -> None:
    gt = json.loads(GT_JSON.read_text(encoding="utf-8"))
    base = {"final_slots": copy.deepcopy(gt["final_slots"])}

    # 1. Exact GT passes
    rc, rew, _ = run_eval(json.dumps(base))
    assert rc == 0 and rew == "1"

    # 2. Invalid opposite-face pair (top + front == 7) fails
    opp = copy.deepcopy(base)
    opp["final_slots"]["slot_1"]["front"] = 7 - opp["final_slots"]["slot_1"]["top"]
    rc, rew, _ = run_eval(json.dumps(opp))
    assert rc == 0 and rew == "0"

    # 3. Boolean face rejected
    bval = copy.deepcopy(base)
    bval["final_slots"]["slot_1"]["top"] = True
    rc, rew, _ = run_eval(json.dumps(bval))
    assert rc == 0 and rew == "0"

    # 4. Duplicate JSON key rejected
    raw = json.dumps(base)
    dup = '{"final_slots": {}, ' + raw[1:]
    rc, rew, _ = run_eval(dup)
    assert rc == 0 and rew == "0"

    # 5. Extra slot key rejected
    extra = copy.deepcopy(base)
    extra["final_slots"]["slot_7"] = {"top": 1, "front": 2}
    rc, rew, _ = run_eval(json.dumps(extra))
    assert rc == 0 and rew == "0"

    # 6. Malformed / missing / NaN inputs exit 0 with reward 0
    for bad in (None, "", "{bad", "null", "[]", '{"final_slots": NaN}'):
        rc, rew, _ = run_eval(bad)
        assert rc == 0 and rew == "0"

    print("All game-polyhedra-tumble-001 verifier edge-case tests PASSED.")


if __name__ == "__main__":
    main()
