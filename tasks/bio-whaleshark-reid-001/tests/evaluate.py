#!/usr/bin/env python3
"""Deterministic binary open-set verifier for vle/bio-whaleshark-reid-001."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VALID_QUERIES = {f"Q{i:02d}" for i in range(1, 33)}
VALID_GALLERY = {f"G{i:02d}" for i in range(1, 73)}
VALID_VALUES = VALID_GALLERY | {"NONE"}


def strict_object_pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject literal duplicate keys and whitespace-colliding keys."""
    out: dict[str, object] = {}
    seen_stripped: set[str] = set()
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError(f"non-string JSON key: {key!r}")
        if key in out:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        sk = key.strip()
        if sk in seen_stripped:
            raise ValueError(f"whitespace-colliding JSON object key: {key!r}")
        seen_stripped.add(sk)
        out[key] = value
    return out


def reject_non_finite(token: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant: {token!r}")


def parse_prediction_file(pred_path: Path) -> tuple[dict[str, str] | None, str | None]:
    if not pred_path.is_file():
        return None, f"prediction file not found: {pred_path}"
    try:
        raw_bytes = pred_path.read_bytes()
        if len(raw_bytes) == 0:
            return None, "prediction file is empty"
        if len(raw_bytes) > 1_000_000:
            return None, "prediction file exceeds 1 MB limit"
        text = raw_bytes.decode("utf-8")
    except Exception as exc:
        return None, f"unable to read UTF-8 prediction file: {exc}"

    try:
        data = json.loads(
            text,
            object_pairs_hook=strict_object_pairs_hook,
            parse_constant=reject_non_finite,
        )
    except Exception as exc:
        return None, f"invalid JSON: {exc}"

    if not isinstance(data, dict):
        return None, "root JSON value must be an object"
    if set(data.keys()) != {"matches"}:
        return None, f"root JSON object must contain only key 'matches', got {sorted(data.keys())}"

    matches = data["matches"]
    if not isinstance(matches, dict):
        return None, "'matches' must be a JSON object"

    if any(k != k.strip() for k in matches.keys()):
        return None, "query keys in 'matches' must not contain leading/trailing whitespace"

    pred_keys = set(matches.keys())
    if pred_keys != VALID_QUERIES:
        missing = sorted(VALID_QUERIES - pred_keys)
        extra = sorted(pred_keys - VALID_QUERIES)
        return None, f"invalid query key set: missing={missing[:5]}, extra={extra[:5]}"

    cleaned: dict[str, str] = {}
    used_gallery: set[str] = set()
    for qid in sorted(VALID_QUERIES):
        val = matches[qid]
        if not isinstance(val, str):
            return None, f"value for {qid} must be a string, got {type(val).__name__}"
        if val != val.strip():
            return None, f"value for {qid} must not contain leading/trailing whitespace: {val!r}"
        if val not in VALID_VALUES:
            return None, f"value for {qid} must be G01-G72 or NONE, got {val!r}"
        if val != "NONE":
            if val in used_gallery:
                return None, f"duplicate gallery ID assigned (non-NONE mapping must be injective): {val!r}"
            used_gallery.add(val)
        cleaned[qid] = val

    return cleaned, None


def evaluate(gt_path: Path, pred_path: Path) -> dict[str, object]:
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_matches: dict[str, str] = gt_data["matches"]
    assert set(gt_matches.keys()) == VALID_QUERIES
    gt_non_none = [v for v in gt_matches.values() if v != "NONE"]
    assert len(set(gt_non_none)) == len(gt_non_none)

    pred_matches, err = parse_prediction_file(pred_path)
    report: dict[str, object] = {
        "task": "vle/bio-whaleshark-reid-001",
        "valid_format": False,
        "error": err,
        "correct_count": 0,
        "matched_correct": 0,
        "matched_total": len(gt_non_none),
        "none_correct": 0,
        "none_total": len(VALID_QUERIES) - len(gt_non_none),
        "total": len(VALID_QUERIES),
        "continuous_score": 0.0,
        "exact_match": False,
        "passed": False,
        "reward": 0,
    }

    if pred_matches is not None and err is None:
        correct = sum(1 for qid in VALID_QUERIES if pred_matches[qid] == gt_matches[qid])
        matched_ok = sum(1 for qid in VALID_QUERIES if gt_matches[qid] != "NONE" and pred_matches[qid] == gt_matches[qid])
        none_ok = sum(1 for qid in VALID_QUERIES if gt_matches[qid] == "NONE" and pred_matches[qid] == "NONE")
        exact = correct == len(VALID_QUERIES)
        report["valid_format"] = True
        report["correct_count"] = correct
        report["matched_correct"] = matched_ok
        report["none_correct"] = none_ok
        report["continuous_score"] = round(correct / len(VALID_QUERIES), 6)
        report["exact_match"] = exact
        report["passed"] = exact
        report["reward"] = 1 if exact else 0
        report["pred_matches"] = pred_matches
        report["gt_matches"] = gt_matches
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifier for vle/bio-whaleshark-reid-001")
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    report = evaluate(args.gt, args.pred)
    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{report['reward']}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
