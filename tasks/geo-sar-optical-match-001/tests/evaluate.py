#!/usr/bin/env python3
"""Offline deterministic binary verifier for geo-sar-optical-match-001."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

VALID_S = {f"s_{i:02d}" for i in range(1, 11)}
VALID_O = {f"o_{i:02d}" for i in range(1, 15)}
TOP_KEYS = {"distractors", "matches"}
ENTRY_KEYS = {"optical", "azimuth_deg", "center_xy"}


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
    az_tol = float(gt.get("azimuth_tolerance_deg", 4.0))
    pos_tol = float(gt.get("center_tolerance_px", 12.0))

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

    if not isinstance(dists, list) or len(dists) != 4 or not all(type(x) is str for x in dists) or len(set(dists)) != 4:
        return 0, {"passed": False, "reason": "invalid_distractors"}
    if not isinstance(matches, dict) or set(matches.keys()) != VALID_S:
        return 0, {"passed": False, "reason": "matches_keys_must_be_exact_s_01_through_s_10"}

    used_o: set[str] = set()
    for sid, entry in matches.items():
        if not isinstance(entry, dict) or set(entry.keys()) != ENTRY_KEYS:
            return 0, {"passed": False, "reason": f"invalid_entry_keys_for_{sid}"}
        oid = entry["optical"]
        az = entry["azimuth_deg"]
        xy = entry["center_xy"]
        if type(oid) is not str or oid not in VALID_O:
            return 0, {"passed": False, "reason": f"invalid_optical_id_for_{sid}"}
        if not _is_finite_num(az) or float(az) < 0.0 or float(az) >= 360.0:
            return 0, {"passed": False, "reason": f"invalid_azimuth_for_{sid}"}
        if not isinstance(xy, list) or len(xy) != 2 or not all(_is_finite_num(c) for c in xy):
            return 0, {"passed": False, "reason": f"invalid_center_xy_for_{sid}"}
        if not (0.0 <= float(xy[0]) < 448.0 and 0.0 <= float(xy[1]) < 448.0):
            return 0, {"passed": False, "reason": f"center_xy_out_of_bounds_for_{sid}"}
        used_o.add(oid)

    dist_set = set(dists)
    if len(used_o) != 10 or not used_o.isdisjoint(dist_set) or (used_o | dist_set) != VALID_O:
        return 0, {"passed": False, "reason": "optical_partition_invalid"}

    dist_exact = dist_set == set(gt["distractors"])
    scene_ok = az_ok = pos_ok = full_ok = 0
    max_az_err = 0.0
    max_pos_err = 0.0
    per_sar: dict[str, Any] = {}

    for sid in sorted(VALID_S):
        pe = matches[sid]
        ge = gt["matches"][sid]
        s_ok = pe["optical"] == ge["optical"]
        a_err = _circ_err(float(pe["azimuth_deg"]), float(ge["azimuth_deg"]))
        p_err = math.hypot(float(pe["center_xy"][0]) - float(ge["center_xy"][0]),
                           float(pe["center_xy"][1]) - float(ge["center_xy"][1]))
        max_az_err = max(max_az_err, a_err)
        max_pos_err = max(max_pos_err, p_err)
        a_ok = s_ok and (a_err <= az_tol)
        c_ok = s_ok and (p_err <= pos_tol)
        f_ok = s_ok and a_ok and c_ok
        scene_ok += int(s_ok); az_ok += int(a_ok); pos_ok += int(c_ok); full_ok += int(f_ok)
        per_sar[sid] = {
            "scene_ok": s_ok,
            "azimuth_err_deg": round(a_err, 4),
            "azimuth_ok": a_ok,
            "center_err_px": round(p_err, 4),
            "center_ok": c_ok,
        }

    passed = bool(dist_exact and full_ok == 10)
    report = {
        "passed": passed,
        "distractors_exact": dist_exact,
        "distractors_matched": len(dist_set & set(gt["distractors"])),
        "scenes_matched": scene_ok,
        "azimuths_within_tol": az_ok,
        "centers_within_tol": pos_ok,
        "full_matches": full_ok,
        "max_azimuth_err_deg": round(max_az_err, 4),
        "max_center_err_px": round(max_pos_err, 4),
        "per_sar": per_sar,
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
