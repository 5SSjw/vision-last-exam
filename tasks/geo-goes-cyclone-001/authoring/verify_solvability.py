#!/usr/bin/env python3
"""Independent blind solvability verification for geo-goes-cyclone-001."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "ws"
        logs = Path(td) / "logs"
        ws.mkdir()
        shutil.copy2(TASK_DIR / "environment" / "assets" / "input.mp4", ws / "input.mp4")
        env = dict(os.environ)
        env["VLE_WORKSPACE_DIR"] = str(ws)
        env["VLE_LOG_DIR"] = str(logs)
        env["VLE_PYTHON"] = sys.executable
        subprocess.run(["bash", str(TASK_DIR / "solution" / "solve.sh")], check=True, env=env)
        subprocess.run(["bash", str(TASK_DIR / "tests" / "test.sh")], check=True, env=env)
        rew = int((logs / "reward.txt").read_text().strip())
        rep = json.loads((logs / "report.json").read_text())
    print("BLIND SOLVER REWARD:", rew)
    print(json.dumps(rep, indent=2))
    assert rew == 1, "Blind solver failed!"


if __name__ == "__main__":
    main()
