#!/usr/bin/env python3
"""Offline deterministic binary verifier for game-polyhedra-tumble-001."""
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


def is_die_face(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 6


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    gt_slots: dict[str, dict[str, int]] = gt["final_slots"]

    report: dict[str, object] = {
        "task": "vle/game-polyhedra-tumble-001",
        "valid_format": False,
        "matched_slots": 0,
        "total_slots": len(gt_slots),
        "per_slot": {},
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
                    per_slot = {}
                    ok_fmt = True
                    matched = 0
                    for sk, gval in gt_slots.items():
                        item = pmap[sk]
                        if not isinstance(item, dict) or set(item.keys()) != {"top", "front"}:
                            ok_fmt = False
                            report["error"] = f"{sk}: must be object with exact keys 'top' and 'front'"
                            break
                        top, front = item["top"], item["front"]
                        if not is_die_face(top) or not is_die_face(front):
                            ok_fmt = False
                            report["error"] = f"{sk}: top and front must be integers in 1..6"
                            break
                        if top == front or (top + front == 7):
                            ok_fmt = False
                            report["error"] = f"{sk}: (top={top}, front={front}) is not a valid orthogonal die face pair"
                            break
                        is_match = (top == gval["top"] and front == gval["front"])
                        if is_match:
                            matched += 1
                        per_slot[sk] = {"matched": is_match}
                    if ok_fmt:
                        report["valid_format"] = True
                        report["per_slot"] = per_slot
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
