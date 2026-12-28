#!/usr/bin/env python3
"""Offline deterministic binary verifier for geo-goes-cyclone-001."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

VALID_Q = {f"q_{i:02d}" for i in range(1, 11)}
VALID_DIRS = {"forward", "reversed"}
TOP_KEYS = {"distractors", "matches"}
ENTRY_KEYS = {"start_frame", "direction", "mirrored", "azimuth_deg"}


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


def _is_finite_num(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


def _circ_err(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def evaluate(gt_path: Path, pred_path: Path) -> tuple[int, dict[str, Any]]:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    t_tol = int(gt.get("start_frame_tolerance", 2))
    az_tol = float(gt.get("azimuth_tolerance_deg", 4.0))

    if not pred_path.is_file():
        return 0, {"passed": False, "reason": "missing_prediction_file"}
    raw = pred_path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return 0, {"passed": False, "reason": "empty_prediction_file"}

    try:
        pred = json.loads(raw, object_pairs_hook=_strict_pairs_hook, parse_constant=_no_nan)
    except Exception as exc:
        return 0, {"passed": False, "reason": f"invalid_json: {exc}"}

    if not isinstance(pred, dict) or set(pred.keys()) != TOP_KEYS:
        return 0, {"passed": False, "reason": "top_level_keys_mismatch"}

    dists = pred["distractors"]
    matches = pred["matches"]
    if not isinstance(dists, list) or len(dists) != 2 or not all(type(x) is str for x in dists) or len(set(dists)) != 2:
        return 0, {"passed": False, "reason": "invalid_distractors"}
    if not isinstance(matches, dict) or len(matches) != 8:
        return 0, {"passed": False, "reason": "matches_must_have_8_clips"}

    dist_set = set(dists)
    match_set = set(matches.keys())
    if not dist_set.isdisjoint(match_set) or (dist_set | match_set) != VALID_Q:
        return 0, {"passed": False, "reason": "clip_partition_not_equal_to_q_01_through_q_10"}

    for qid, entry in matches.items():
        if not isinstance(entry, dict) or set(entry.keys()) != ENTRY_KEYS:
            return 0, {"passed": False, "reason": f"invalid_entry_keys_for_{qid}"}
        st = entry["start_frame"]
        dr = entry["direction"]
        mr = entry["mirrored"]
        az = entry["azimuth_deg"]
        if type(st) is not int or not (0 <= st <= 90):
            return 0, {"passed": False, "reason": f"invalid_start_frame_for_{qid}"}
        if type(dr) is not str or dr not in VALID_DIRS:
            return 0, {"passed": False, "reason": f"invalid_direction_for_{qid}"}
        if type(mr) is not bool:
            return 0, {"passed": False, "reason": f"invalid_mirrored_for_{qid}"}
        if not _is_finite_num(az) or float(az) < 0.0 or float(az) >= 360.0:
            return 0, {"passed": False, "reason": f"invalid_azimuth_for_{qid}"}

    gt_dists = set(gt["distractors"])
    gt_matches = gt["matches"]
    dist_exact = dist_set == gt_dists

    t_ok = d_ok = m_ok = a_ok = full_ok = 0
    max_t_err = 0
    max_a_err = 0.0
    per_q: dict[str, Any] = {}
    for qid, ge in sorted(gt_matches.items()):
        pe = matches.get(qid)
        if pe is None:
            per_q[qid] = {"present": False}
            continue
        terr = abs(int(pe["start_frame"]) - int(ge["start_frame"]))
        aerr = _circ_err(float(pe["azimuth_deg"]), float(ge["azimuth_deg"]))
        max_t_err = max(max_t_err, terr)
        max_a_err = max(max_a_err, aerr)
        _t = terr <= t_tol
        _d = pe["direction"] == ge["direction"]
        _m = pe["mirrored"] == ge["mirrored"]
        _a = aerr <= az_tol
        _f = _t and _d and _m and _a
        t_ok += int(_t); d_ok += int(_d); m_ok += int(_m); a_ok += int(_a); full_ok += int(_f)
        per_q[qid] = {
            "present": True, "t_err": terr, "t_ok": _t,
            "dir_ok": _d, "mir_ok": _m, "az_err_deg": round(aerr, 4), "az_ok": _a,
        }

    passed = bool(dist_exact and full_ok == 8)
    report = {
        "passed": passed,
        "distractors_exact": dist_exact,
        "distractors_matched": len(dist_set & gt_dists),
        "start_frame_within_tol": t_ok,
        "direction_correct": d_ok,
        "mirrored_correct": m_ok,
        "azimuth_within_tol": a_ok,
        "full_matches": full_ok,
        "max_start_frame_err": max_t_err,
        "max_azimuth_err_deg": round(max_a_err, 4),
        "per_query": per_q,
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
