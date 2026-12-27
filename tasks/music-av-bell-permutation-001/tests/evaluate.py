#!/usr/bin/env python3
"""Offline deterministic binary verifier for music-av-bell-permutation-001."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _no_dup_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _reject_constant(token: str) -> object:
    raise ValueError(f"non-finite JSON constant: {token}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    gt_slots: dict[str, str] = gt["final_slots"]
    valid_notes = set(gt["valid_notes"])

    report: dict[str, object] = {
        "task": "vle/music-av-bell-permutation-001",
        "valid_format": False,
        "matched_slots": 0,
        "total_slots": len(gt_slots),
        "passed": False,
        "reward": 0,
        "error": None,
    }

    if not args.pred.is_file():
        report["error"] = f"prediction file not found: {args.pred}"
    else:
        try:
            raw = args.pred.read_text(encoding="utf-8")
            pred = json.loads(raw, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_constant)
        except Exception as exc:
            pred = None
            report["error"] = f"invalid JSON: {exc}"

        if pred is not None:
            if not isinstance(pred, dict) or set(pred.keys()) != {"final_slots"}:
                report["error"] = "top-level JSON must be an object with exact key 'final_slots'"
            elif not isinstance(pred["final_slots"], dict):
                report["error"] = "'final_slots' must be a JSON object"
            else:
                pmap = pred["final_slots"]
                stripped = [k.strip() for k in pmap.keys()]
                if len(set(stripped)) != len(stripped):
                    report["error"] = "slot keys collide after whitespace stripping"
                elif set(pmap.keys()) != set(gt_slots.keys()):
                    report["error"] = (
                        f"expected exact keys {sorted(gt_slots.keys())}, got {sorted(pmap.keys())}"
                    )
                else:
                    vals = list(pmap.values())
                    if not all(isinstance(v, str) and v in valid_notes for v in vals):
                        report["error"] = "all values must be valid note strings in C5..C6"
                    elif len(set(vals)) != len(gt_slots):
                        report["error"] = "final_slots must be a 1-to-1 bijection (all 8 notes distinct)"
                    else:
                        report["valid_format"] = True
                        matched = sum(1 for k, gv in gt_slots.items() if pmap[k] == gv)
                        report["matched_slots"] = matched
                        report["passed"] = (matched == len(gt_slots))
                        report["reward"] = 1 if report["passed"] else 0

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{report['reward']}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
