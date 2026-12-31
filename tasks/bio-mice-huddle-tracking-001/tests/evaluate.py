#!/usr/bin/env python3
"""Deterministic binary verifier for vle/bio-mice-huddle-tracking-001."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VALID_CLIPS = {"clip_a", "clip_b"}
VALID_START_IDS = {f"M{i:02d}" for i in range(1, 11)}
VALID_END_IDS = {f"E{i:02d}" for i in range(1, 11)}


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


def parse_prediction_file(pred_path: Path) -> tuple[dict[str, dict[str, str]] | None, str | None]:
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
    if set(matches.keys()) != VALID_CLIPS:
        return None, f"'matches' must have exact keys {sorted(VALID_CLIPS)}, got {sorted(matches.keys())}"

    cleaned: dict[str, dict[str, str]] = {}
    for cname in sorted(VALID_CLIPS):
        cmap = matches[cname]
        if not isinstance(cmap, dict):
            return None, f"'{cname}' must be a JSON object"
        if any(k != k.strip() for k in cmap.keys()):
            return None, f"keys in '{cname}' must not contain leading/trailing whitespace"
        if set(cmap.keys()) != VALID_START_IDS:
            missing = sorted(VALID_START_IDS - set(cmap.keys()))
            extra = sorted(set(cmap.keys()) - VALID_START_IDS)
            return None, f"invalid keys in '{cname}': missing={missing[:5]}, extra={extra[:5]}"

        used_end: set[str] = set()
        clip_clean: dict[str, str] = {}
        for sid in sorted(VALID_START_IDS):
            val = cmap[sid]
            if not isinstance(val, str):
                return None, f"{cname}.{sid} must be a string, got {type(val).__name__}"
            if val != val.strip():
                return None, f"{cname}.{sid} must not contain leading/trailing whitespace: {val!r}"
            if val not in VALID_END_IDS:
                return None, f"{cname}.{sid} out of range E01-E10: {val!r}"
            if val in used_end:
                return None, f"duplicate end ID in '{cname}' (mapping must be bijective): {val!r}"
            used_end.add(val)
            clip_clean[sid] = val
        cleaned[cname] = clip_clean

    return cleaned, None


def evaluate(gt_path: Path, pred_path: Path) -> dict[str, object]:
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_matches: dict[str, dict[str, str]] = gt_data["matches"]
    assert set(gt_matches.keys()) == VALID_CLIPS
    for cname in VALID_CLIPS:
        assert set(gt_matches[cname].keys()) == VALID_START_IDS
        assert set(gt_matches[cname].values()) == VALID_END_IDS

    pred_matches, err = parse_prediction_file(pred_path)
    total = len(VALID_CLIPS) * len(VALID_START_IDS)
    report: dict[str, object] = {
        "task": "vle/bio-mice-huddle-tracking-001",
        "valid_format": False,
        "error": err,
        "correct_count": 0,
        "total": total,
        "by_clip": {"clip_a": 0, "clip_b": 0},
        "continuous_score": 0.0,
        "exact_match": False,
        "passed": False,
        "reward": 0,
    }

    if pred_matches is not None and err is None:
        by_clip = {}
        correct = 0
        for cname in sorted(VALID_CLIPS):
            c_ok = sum(1 for sid in VALID_START_IDS if pred_matches[cname][sid] == gt_matches[cname][sid])
            by_clip[cname] = c_ok
            correct += c_ok
        exact = correct == total
        report["valid_format"] = True
        report["correct_count"] = correct
        report["by_clip"] = by_clip
        report["continuous_score"] = round(correct / total, 6)
        report["exact_match"] = exact
        report["passed"] = exact
        report["reward"] = 1 if exact else 0
        report["pred_matches"] = pred_matches
        report["gt_matches"] = gt_matches
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifier for vle/bio-mice-huddle-tracking-001")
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
