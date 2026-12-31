#!/usr/bin/env python3
"""Adversarial controls, classical-tracker baselines, and 24 verifier edge-case tests for vle/bio-mice-huddle-tracking-001."""
from __future__ import annotations

import copy
import json
import random
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "tests"))
from evaluate import evaluate  # noqa: E402


def eval_pred(gt_path: Path, matches: dict[str, dict[str, str]]) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({"matches": matches}, tf)
        p = Path(tf.name)
    try:
        return evaluate(gt_path, p)
    finally:
        p.unlink(missing_ok=True)


def run_raw_case(gt_path: Path, raw_content: bytes | str | None) -> dict:
    if raw_content is None:
        return evaluate(gt_path, Path("/tmp/nonexistent_vle_mice_pred_999999.json"))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tf:
        tf.write(raw_content.encode("utf-8") if isinstance(raw_content, str) else raw_content)
        p = Path(tf.name)
    try:
        return evaluate(gt_path, p)
    finally:
        p.unlink(missing_ok=True)


def load_frames(mp4_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


def run_bgsub_cc_tracker(frames: list[np.ndarray], sp: np.ndarray, ep: np.ndarray) -> list[int]:
    bg = np.median(frames[::15], axis=0).astype(np.float32)
    pos = sp.copy()
    vel = np.zeros_like(pos)
    for fr in frames[1:]:
        diff = bg - fr.astype(np.float32)
        mask = cv2.morphologyEx((diff > 45).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        pts = [cents[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 250]
        pred = pos + vel
        if not pts:
            pos = pred
            continue
        det = np.array(pts, dtype=np.float64)
        cost = np.linalg.norm(pred[:, None, :] - det[None, :, :], axis=-1)
        r, c = linear_sum_assignment(cost)
        for ri, ci in zip(r, c):
            if cost[ri, ci] < 50.0:
                vel[ri] = 0.6 * (det[ci] - pos[ri]) + 0.4 * vel[ri]
                pos[ri] = det[ci]
            else:
                vel[ri] *= 0.5
                pos[ri] = pred[ri]
    _, c = linear_sum_assignment(np.linalg.norm(pos[:, None, :] - ep[None, :, :], axis=-1))
    return [int(ci) for ci in c]


def run_lk_tracker(frames: list[np.ndarray], sp: np.ndarray, ep: np.ndarray) -> list[int]:
    pos = sp.copy()
    prev = frames[0]
    for fr in frames[1:]:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, fr, pos.astype(np.float32), None, winSize=(31, 31), maxLevel=3)
        ok_m = st.ravel() == 1
        pos[ok_m] = nxt[ok_m]
        prev = fr
    _, c = linear_sum_assignment(np.linalg.norm(pos[:, None, :] - ep[None, :, :], axis=-1))
    return [int(ci) for ci in c]


def run_seeded_kmeans_tracker(frames: list[np.ndarray], sp: np.ndarray, ep: np.ndarray) -> list[int]:
    bg = np.median(frames[::15], axis=0).astype(np.float32)
    pos = sp.copy()
    vel = np.zeros_like(pos)
    for fr in frames[1:]:
        diff = bg - fr.astype(np.float32)
        ys, xs = np.where(diff > 45)
        if len(xs) >= 100:
            pts = np.column_stack([xs, ys]).astype(np.float32)
            centers = (pos + vel).astype(np.float32)
            for _ in range(3):
                lab = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(-1).argmin(axis=1)
                for k in range(10):
                    sel = pts[lab == k]
                    if len(sel) >= 10:
                        centers[k] = sel.mean(axis=0)
            vel = 0.5 * (centers - pos) + 0.5 * vel
            pos = centers.astype(np.float64)
    _, c = linear_sum_assignment(np.linalg.norm(pos[:, None, :] - ep[None, :, :], axis=-1))
    return [int(ci) for ci in c]


def run_verifier_edge_cases(gt_path: Path) -> None:
    gt_matches = json.loads(gt_path.read_text(encoding="utf-8"))["matches"]
    assert run_raw_case(gt_path, json.dumps({"matches": gt_matches}))["reward"] == 1
    sw = copy.deepcopy(gt_matches)
    sw["clip_a"]["M01"], sw["clip_a"]["M02"] = sw["clip_a"]["M02"], sw["clip_a"]["M01"]
    r = run_raw_case(gt_path, json.dumps({"matches": sw}))
    assert r["valid_format"] is True and r["reward"] == 0 and r["correct_count"] == 18
    sw2 = copy.deepcopy(gt_matches)
    sw2["clip_b"]["M09"], sw2["clip_b"]["M10"] = sw2["clip_b"]["M10"], sw2["clip_b"]["M09"]
    r = run_raw_case(gt_path, json.dumps({"matches": sw2}))
    assert r["valid_format"] is True and r["reward"] == 0 and r["correct_count"] == 18
    for bad in [None, "", "{bad", b"\xff\xfe\x00\x02", json.dumps([gt_matches]), json.dumps({"matches": gt_matches, "extra": 1}), json.dumps({"matches": {"clip_a": gt_matches["clip_a"]}})]:
        assert run_raw_case(gt_path, bad)["valid_format"] is False
    ec = copy.deepcopy(gt_matches); ec["clip_c"] = copy.deepcopy(gt_matches["clip_a"])
    assert run_raw_case(gt_path, json.dumps({"matches": ec}))["valid_format"] is False
    bl = copy.deepcopy(gt_matches); bl["clip_a"] = list(gt_matches["clip_a"].items())
    assert run_raw_case(gt_path, json.dumps({"matches": bl}))["valid_format"] is False
    ms = copy.deepcopy(gt_matches); del ms["clip_a"]["M10"]
    assert run_raw_case(gt_path, json.dumps({"matches": ms}))["valid_format"] is False
    es = copy.deepcopy(gt_matches); es["clip_a"]["M11"] = "E01"
    assert run_raw_case(gt_path, json.dumps({"matches": es}))["valid_format"] is False
    dv = copy.deepcopy(gt_matches); dv["clip_a"]["M02"] = dv["clip_a"]["M01"]
    assert run_raw_case(gt_path, json.dumps({"matches": dv}))["valid_format"] is False
    for bad_e in ["E11", "E00", gt_matches["clip_a"]["M01"].lower(), f" {gt_matches['clip_a']['M01']} "]:
        oe = copy.deepcopy(gt_matches); oe["clip_b"]["M01"] = bad_e
        assert run_raw_case(gt_path, json.dumps({"matches": oe}))["valid_format"] is False
    inner_a = ", ".join(f'"{k}": "{v}"' for k, v in gt_matches["clip_a"].items())
    for raw_dup in [
        '{"matches": {"clip_a": {"M01": "E01", ' + inner_a + '}, "clip_b": ' + json.dumps(gt_matches["clip_b"]) + "}}",
        '{"matches": {"clip_a": {" M01 ": "E01", ' + inner_a + '}, "clip_b": ' + json.dumps(gt_matches["clip_b"]) + "}}",
    ]:
        assert run_raw_case(gt_path, raw_dup)["valid_format"] is False
    for bad_val in [1, True, None, ["E04"]]:
        nv = copy.deepcopy(gt_matches); nv["clip_a"]["M01"] = bad_val
        assert run_raw_case(gt_path, json.dumps({"matches": nv}))["valid_format"] is False
    for tok in ["NaN", "Infinity", "-Infinity", "9" * 500]:
        assert run_raw_case(gt_path, '{"matches": {"clip_a": {"M01": ' + tok + '}, "clip_b": {}}}')["valid_format"] is False
    assert run_raw_case(gt_path, " " * 1_100_000)["valid_format"] is False
    print("ALL 24 VERIFIER EDGE-CASE TESTS PASSED!")


def main() -> None:
    assets = TASK_DIR / "environment/assets"
    gt_path = TASK_DIR / "tests/gt.json"
    meta = json.loads((assets / "mice.json").read_text(encoding="utf-8"))

    clip_frames = {}
    for cname in ("clip_a", "clip_b"):
        frs = load_frames(assets / meta[cname]["video"])
        assert len(frs) == meta[cname]["num_frames"] == 1801
        assert frs[0].shape == (686, 600)
        clip_frames[cname] = frs

    mids = [f"M{i:02d}" for i in range(1, 11)]
    eids = [f"E{i:02d}" for i in range(1, 11)]

    m_ord, m_nn, m_cc, m_lk, m_km, m_rand = {}, {}, {}, {}, {}, {}
    rng = random.Random(42)
    for cname in ("clip_a", "clip_b"):
        s_sorted = sorted(mids, key=lambda s: meta[cname]["start_mice"][s][0])
        e_sorted = sorted(eids, key=lambda e: meta[cname]["end_mice"][e][0])
        m_ord[cname] = dict(zip(s_sorted, e_sorted))

        sp = np.array([meta[cname]["start_mice"][s] for s in mids], dtype=np.float64)
        ep = np.array([meta[cname]["end_mice"][e] for e in eids], dtype=np.float64)
        _, c = linear_sum_assignment(np.linalg.norm(sp[:, None, :] - ep[None, :, :], axis=-1))
        m_nn[cname] = {mids[i]: eids[int(c[i])] for i in range(10)}

        m_cc[cname] = {mids[i]: eids[j] for i, j in enumerate(run_bgsub_cc_tracker(clip_frames[cname], sp, ep))}
        m_lk[cname] = {mids[i]: eids[j] for i, j in enumerate(run_lk_tracker(clip_frames[cname], sp, ep))}
        m_km[cname] = {mids[i]: eids[j] for i, j in enumerate(run_seeded_kmeans_tracker(clip_frames[cname], sp, ep))}

        perm = list(eids)
        rng.shuffle(perm)
        m_rand[cname] = dict(zip(mids, perm))

    for name, pred in [
        ("order_preserving_x", m_ord),
        ("start_end_nearest_neighbor", m_nn),
        ("bgsub_cc_kalman_hungarian", m_cc),
        ("lucas_kanade_optical_flow", m_lk),
        ("seeded_kmeans_kalman", m_km),
        ("blind_random_bijection", m_rand),
    ]:
        rep = eval_pred(gt_path, pred)
        summary = {"baseline": name, "correct": rep["correct_count"], "total": rep["total"], "by_clip": rep["by_clip"], "valid_format": rep["valid_format"], "reward": rep["reward"]}
        print(json.dumps(summary))
        assert rep["reward"] == 0, f"Baseline unexpectedly passed: {summary}"
    print("ALL 6 ADVERSARIAL / CLASSICAL TRACKER CONTROLS PASSED (reward = 0)")
    run_verifier_edge_cases(gt_path)


if __name__ == "__main__":
    main()
