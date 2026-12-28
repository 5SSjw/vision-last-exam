#!/usr/bin/env python3
"""Offline deterministic binary verifier for bio-pollen-palynology-001."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

VALID_QUERIES = {f"q_{i:02d}" for i in range(1, 13)}
VALID_CLASSES = {"A", "B", "C", "D"}


class DuplicateOrBadKeyError(ValueError):
    pass


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen: set[str] = set()
    for k, v in pairs:
        if not isinstance(k, str):
            raise DuplicateOrBadKeyError("Non-string JSON key")
        ks = k.strip()
        if ks != k:
            raise DuplicateOrBadKeyError(f"Key has leading/trailing whitespace: {k!r}")
        if k in out or ks in seen:
            raise DuplicateOrBadKeyError(f"Duplicate or whitespace-colliding key: {k!r}")
        seen.add(ks)
        out[k] = v
    return out


def _no_nan(val: str) -> Any:
    raise ValueError(f"Disallowed JSON constant: {val}")


def evaluate(gt_path: Path, pred_path: Path) -> tuple[int, dict[str, Any]]:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))["predictions"]

    if not pred_path.is_file():
        return 0, {"passed": False, "reason": "missing_prediction_file"}
    raw = pred_path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return 0, {"passed": False, "reason": "empty_prediction_file"}

    try:
        pred = json.loads(raw, object_pairs_hook=_strict_pairs_hook, parse_constant=_no_nan)
    except Exception as exc:
        return 0, {"passed": False, "reason": f"invalid_json: {exc}"}

    if not isinstance(pred, dict) or set(pred.keys()) != {"predictions"}:
        return 0, {"passed": False, "reason": "top_level_keys_must_be_only_predictions"}

    preds = pred["predictions"]
    if not isinstance(preds, dict) or set(preds.keys()) != VALID_QUERIES:
        return 0, {"passed": False, "reason": "predictions_keys_must_be_exact_q_01_through_q_12"}

    correct = 0
    per_query = {}
    for qid in sorted(VALID_QUERIES):
        val = preds[qid]
        if type(val) is not str or val not in VALID_CLASSES:
            return 0, {"passed": False, "reason": f"invalid_class_label_for_{qid}"}
        ok = val == gt[qid]
        correct += int(ok)
        per_query[qid] = {"pred": val, "correct": ok}

    passed = correct == 12
    report = {
        "passed": passed,
        "correct": correct,
        "total": 12,
        "accuracy": round(correct / 12.0, 4),
        "per_query": per_query,
    }
    return (1 if passed else 0), report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--reward", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()
    try:
        reward, report = evaluate(args.gt, args.pred)
    except Exception as exc:
        reward, report = 0, {"passed": False, "reason": f"unexpected_error: {exc}"}
    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{reward}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
