#!/usr/bin/env python3
"""Offline deterministic binary verifier for phys-solar-magnetogram-001 v2."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

VALID_C = {f"c_{i:02d}" for i in range(1, 11)}
VALID_M = {f"m_{i:02d}" for i in range(1, 14)}
VALID_E = {f"e_{i:02d}" for i in range(1, 14)}
TOP_KEYS = {"chronological_order", "distractor_magnetograms", "distractor_euv171", "triplets"}
ENTRY_KEYS = {
    "c_mirrored",
    "magnetogram",
    "m_mirrored",
    "polarity_inverted",
    "euv171",
    "e_mirrored",
    "m_to_c_roll_deg",
}


class DuplicateOrBadKeyError(ValueError):
    pass


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen_stripped: set[str] = set()
    for k, v in pairs:
        if not isinstance(k, str):
            raise DuplicateOrBadKeyError("Non-string key")
        ks = k.strip()
        if ks != k:
            raise DuplicateOrBadKeyError(f"Key has leading/trailing whitespace: {k!r}")
        if k in out or ks in seen_stripped:
            raise DuplicateOrBadKeyError(f"Duplicate or whitespace-colliding key: {k!r}")
        seen_stripped.add(ks)
        out[k] = v
    return out


def _no_nan(val: str) -> Any:
    raise ValueError(f"Disallowed JSON constant: {val}")


def _circ_err(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _is_finite_num(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


def evaluate(gt_path: Path, pred_path: Path) -> tuple[int, dict[str, Any]]:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    tol = float(gt.get("roll_tolerance_deg", 2.5))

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

    order = pred["chronological_order"]
    dm = pred["distractor_magnetograms"]
    de = pred["distractor_euv171"]
    triplets = pred["triplets"]

    if not isinstance(order, list) or len(order) != 10 or not all(type(x) is str for x in order):
        return 0, {"passed": False, "reason": "invalid_chronological_order"}
    if set(order) != VALID_C:
        return 0, {"passed": False, "reason": "chronological_order_not_bijection_of_c_01_10"}
    if not isinstance(dm, list) or len(dm) != 3 or not all(type(x) is str for x in dm) or len(set(dm)) != 3:
        return 0, {"passed": False, "reason": "invalid_distractor_magnetograms"}
    if not isinstance(de, list) or len(de) != 3 or not all(type(x) is str for x in de) or len(set(de)) != 3:
        return 0, {"passed": False, "reason": "invalid_distractor_euv171"}
    if not isinstance(triplets, dict) or set(triplets.keys()) != VALID_C:
        return 0, {"passed": False, "reason": "triplets_keys_not_c_01_10"}

    used_m: set[str] = set()
    used_e: set[str] = set()
    for cid, entry in triplets.items():
        if not isinstance(entry, dict) or set(entry.keys()) != ENTRY_KEYS:
            return 0, {"passed": False, "reason": f"invalid_entry_keys_for_{cid}"}
        for bk in ("c_mirrored", "m_mirrored", "polarity_inverted", "e_mirrored"):
            if type(entry[bk]) is not bool:
                return 0, {"passed": False, "reason": f"non_bool_{bk}_for_{cid}"}
        if type(entry["magnetogram"]) is not str or entry["magnetogram"] not in VALID_M:
            return 0, {"passed": False, "reason": f"invalid_magnetogram_id_for_{cid}"}
        if type(entry["euv171"]) is not str or entry["euv171"] not in VALID_E:
            return 0, {"passed": False, "reason": f"invalid_euv171_id_for_{cid}"}
        if not _is_finite_num(entry["m_to_c_roll_deg"]):
            return 0, {"passed": False, "reason": f"invalid_roll_for_{cid}"}
        rv = float(entry["m_to_c_roll_deg"])
        if rv < 0.0 or rv >= 360.0:
            return 0, {"passed": False, "reason": f"roll_out_of_range_0_360_for_{cid}"}
        used_m.add(entry["magnetogram"])
        used_e.add(entry["euv171"])

    if len(used_m) != 10 or not used_m.isdisjoint(set(dm)) or (used_m | set(dm)) != VALID_M:
        return 0, {"passed": False, "reason": "magnetogram_partition_invalid"}
    if len(used_e) != 10 or not used_e.isdisjoint(set(de)) or (used_e | set(de)) != VALID_E:
        return 0, {"passed": False, "reason": "euv171_partition_invalid"}

    order_exact = order == gt["chronological_order"]
    order_pos = sum(1 for a, b in zip(order, gt["chronological_order"]) if a == b)
    dm_exact = set(dm) == set(gt["distractor_magnetograms"])
    de_exact = set(de) == set(gt["distractor_euv171"])

    m_ok = e_ok = cm_ok = mm_ok = em_ok = pol_ok = roll_ok = 0
    max_roll_err = 0.0
    per_c: dict[str, Any] = {}
    for cid in sorted(VALID_C):
        pe = triplets[cid]
        ge = gt["triplets"][cid]
        err = _circ_err(float(pe["m_to_c_roll_deg"]), float(ge["m_to_c_roll_deg"]))
        max_roll_err = max(max_roll_err, err)
        _m = pe["magnetogram"] == ge["magnetogram"]
        _e = pe["euv171"] == ge["euv171"]
        _cm = pe["c_mirrored"] == ge["c_mirrored"]
        _mm = pe["m_mirrored"] == ge["m_mirrored"]
        _em = pe["e_mirrored"] == ge["e_mirrored"]
        _pol = pe["polarity_inverted"] == ge["polarity_inverted"]
        _rol = err <= tol  # exact inclusive comparison without pre-rounding
        m_ok += int(_m); e_ok += int(_e)
        cm_ok += int(_cm); mm_ok += int(_mm); em_ok += int(_em)
        pol_ok += int(_pol); roll_ok += int(_rol)
        per_c[cid] = {
            "m_ok": _m, "e_ok": _e, "c_mir_ok": _cm, "m_mir_ok": _mm,
            "e_mir_ok": _em, "pol_ok": _pol, "roll_err_deg": round(err, 4), "roll_ok": _rol,
        }

    passed = bool(
        order_exact and dm_exact and de_exact
        and m_ok == 10 and e_ok == 10
        and cm_ok == 10 and mm_ok == 10 and em_ok == 10
        and pol_ok == 10 and roll_ok == 10
    )
    report = {
        "passed": passed,
        "order_exact": order_exact,
        "order_position_matches": order_pos,
        "distractor_m_exact": dm_exact,
        "distractor_e_exact": de_exact,
        "magnetogram_matches": m_ok,
        "euv171_matches": e_ok,
        "c_mirrored_correct": cm_ok,
        "m_mirrored_correct": mm_ok,
        "e_mirrored_correct": em_ok,
        "polarity_correct": pol_ok,
        "rolls_within_tol": roll_ok,
        "max_roll_err_deg": round(max_roll_err, 4),
        "per_continuum": per_c,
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
