#!/usr/bin/env python3
"""Strict binary {0, 1} verifier for forensics-prnu-sensor-001."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

MAX_ANSWER_BYTES = 1_000_000
VALID_CAMERAS = {"CAM_01", "CAM_02", "CAM_03", "CAM_04"}
EXPECTED_EVIDENCE_IDS = [f"E{i:02d}" for i in range(1, 13)]
REQUIRED_ENTRY_KEYS = {"camera_id", "mirrored", "angle_deg", "scale", "center_xy"}

CENTER_TOL_PX = 2.5
ANGLE_TOL_DEG = 0.6
SCALE_TOL = 0.01
EPS = 1e-6


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nonstandard_constant(token: str) -> Any:
    raise ValueError(f"Invalid JSON numeric constant: {token!r}")


def _parse_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}")
    try:
        f = float(val)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} out of float range: {exc}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f!r}")
    return f


def _circular_angle_diff_deg(a: float, b: float) -> float:
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return min(d, 360.0 - d)


def load_strict_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Missing answer file: {path}")
    size = path.stat().st_size
    if size > MAX_ANSWER_BYTES:
        raise ValueError(f"Answer file too large ({size} bytes > {MAX_ANSWER_BYTES})")
    raw = path.read_text(encoding="utf-8")
    return json.loads(
        raw,
        object_pairs_hook=_strict_object_pairs_hook,
        parse_constant=_reject_nonstandard_constant,
    )


def evaluate(answer_path: Path, gt_path: Path) -> dict[str, Any]:
    gt_root = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_ev = gt_root["evidence"]

    try:
        pred_root = load_strict_json(answer_path)
    except Exception as exc:
        return {
            "reward": 0,
            "valid_format": False,
            "error": str(exc),
            "passed": 0,
            "total": len(EXPECTED_EVIDENCE_IDS),
            "per_evidence": {},
        }

    if not isinstance(pred_root, dict) or set(pred_root.keys()) != {"evidence"}:
        return {
            "reward": 0,
            "valid_format": False,
            "error": "Top-level JSON must be an object with exact key 'evidence'",
            "passed": 0,
            "total": len(EXPECTED_EVIDENCE_IDS),
            "per_evidence": {},
        }

    pred_ev = pred_root["evidence"]
    if not isinstance(pred_ev, dict) or set(pred_ev.keys()) != set(EXPECTED_EVIDENCE_IDS):
        return {
            "reward": 0,
            "valid_format": False,
            "error": f"'evidence' must be an object with exact keys {EXPECTED_EVIDENCE_IDS}",
            "passed": 0,
            "total": len(EXPECTED_EVIDENCE_IDS),
            "per_evidence": {},
        }

    per_evidence: dict[str, Any] = {}
    passed = 0

    for eid in EXPECTED_EVIDENCE_IDS:
        entry = pred_ev[eid]
        if not isinstance(entry, dict) or set(entry.keys()) != REQUIRED_ENTRY_KEYS:
            return {
                "reward": 0,
                "valid_format": False,
                "error": f"{eid} must be an object with exact keys {sorted(REQUIRED_ENTRY_KEYS)}",
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        cam = entry["camera_id"]
        if not isinstance(cam, str) or cam not in VALID_CAMERAS:
            return {
                "reward": 0,
                "valid_format": False,
                "error": f"{eid}.camera_id must be one of {sorted(VALID_CAMERAS)}",
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        mir = entry["mirrored"]
        if not isinstance(mir, bool):
            return {
                "reward": 0,
                "valid_format": False,
                "error": f"{eid}.mirrored must be a boolean",
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        try:
            ang = _parse_finite_float(entry["angle_deg"], f"{eid}.angle_deg")
            sc = _parse_finite_float(entry["scale"], f"{eid}.scale")
        except ValueError as exc:
            return {
                "reward": 0,
                "valid_format": False,
                "error": str(exc),
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        if ang < 0.0 or ang >= 360.0:
            return {
                "reward": 0,
                "valid_format": False,
                "error": f"{eid}.angle_deg must lie in [0, 360), got {ang}",
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        if sc <= 0.0:
            return {
                "reward": 0,
                "valid_format": False,
                "error": f"{eid}.scale must be positive, got {sc}",
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        cxy = entry["center_xy"]
        if not isinstance(cxy, list) or len(cxy) != 2:
            return {
                "reward": 0,
                "valid_format": False,
                "error": f"{eid}.center_xy must be a 2-element list [cx, cy]",
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        try:
            cx = _parse_finite_float(cxy[0], f"{eid}.center_xy[0]")
            cy = _parse_finite_float(cxy[1], f"{eid}.center_xy[1]")
        except ValueError as exc:
            return {
                "reward": 0,
                "valid_format": False,
                "error": str(exc),
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        if not (0.0 <= cx < 640.0 and 0.0 <= cy < 640.0):
            return {
                "reward": 0,
                "valid_format": False,
                "error": f"{eid}.center_xy must lie in [0, 640) x [0, 640), got {[cx, cy]}",
                "passed": 0,
                "total": len(EXPECTED_EVIDENCE_IDS),
                "per_evidence": {},
            }

        gt = gt_ev[eid]
        cam_ok = cam == gt["camera_id"]
        mir_ok = mir == gt["mirrored"]
        center_err = math.hypot(cx - float(gt["center_xy"][0]), cy - float(gt["center_xy"][1]))
        angle_err = _circular_angle_diff_deg(ang, float(gt["angle_deg"]))
        scale_err = abs(sc - float(gt["scale"]))

        ok = (
            cam_ok
            and mir_ok
            and center_err <= CENTER_TOL_PX + EPS
            and angle_err <= ANGLE_TOL_DEG + EPS
            and scale_err <= SCALE_TOL + EPS
        )
        if ok:
            passed += 1
        per_evidence[eid] = {
            "pass": ok,
            "camera_ok": cam_ok,
            "mirrored_ok": mir_ok,
            "center_err_px": round(center_err, 4),
            "angle_err_deg": round(angle_err, 4),
            "scale_err": round(scale_err, 5),
        }

    reward = 1 if passed == len(EXPECTED_EVIDENCE_IDS) else 0
    return {
        "reward": reward,
        "valid_format": True,
        "error": None,
        "passed": passed,
        "total": len(EXPECTED_EVIDENCE_IDS),
        "per_evidence": per_evidence,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", "--answer", dest="pred", type=Path, default=Path("/workspace/answer.json"))
    ap.add_argument("--gt", type=Path, default=Path(__file__).resolve().parent / "gt.json")
    ap.add_argument("--report", "--out", dest="report", type=Path, default=None)
    ap.add_argument("--reward", type=Path, default=None)
    args = ap.parse_args()

    res = evaluate(args.pred, args.gt)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if args.reward is not None:
        args.reward.parent.mkdir(parents=True, exist_ok=True)
        args.reward.write_text(f"{res['reward']}\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
