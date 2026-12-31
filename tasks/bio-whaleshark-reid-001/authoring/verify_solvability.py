#!/usr/bin/env python3
"""Adversarial anti-shortcut baselines and 24 verifier edge-case tests for vle/bio-whaleshark-reid-001."""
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


def eval_pred(gt_path: Path, matches: dict[str, str]) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({"matches": matches}, tf)
        p = Path(tf.name)
    try:
        return evaluate(gt_path, p)
    finally:
        p.unlink(missing_ok=True)


def run_raw_case(gt_path: Path, raw_content: bytes | str | None) -> dict:
    if raw_content is None:
        return evaluate(gt_path, Path("/tmp/nonexistent_vle_whaleshark_pred_999999.json"))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tf:
        tf.write(raw_content.encode("utf-8") if isinstance(raw_content, str) else raw_content)
        p = Path(tf.name)
    try:
        return evaluate(gt_path, p)
    finally:
        p.unlink(missing_ok=True)


def assign_hungarian(sim: np.ndarray, qids: list[str], gids: list[str], none_thresh: float | None = None) -> dict[str, str]:
    r, c = linear_sum_assignment(-sim)
    out = {}
    for ri, ci in zip(r, c):
        if none_thresh is not None and sim[ri, ci] < none_thresh:
            out[qids[ri]] = "NONE"
        else:
            out[qids[ri]] = gids[ci]
    return out


def run_verifier_edge_cases(gt_path: Path) -> None:
    gt_matches = json.loads(gt_path.read_text(encoding="utf-8"))["matches"]
    # 1. Exact GT pass
    r = run_raw_case(gt_path, json.dumps({"matches": gt_matches}))
    assert r["valid_format"] is True and r["reward"] == 1 and r["correct_count"] == 32 and r["matched_correct"] == 24 and r["none_correct"] == 8
    # 2. One matched query flipped to NONE -> reward=0
    f1 = copy.deepcopy(gt_matches); f1["Q01"] = "NONE"
    r = run_raw_case(gt_path, json.dumps({"matches": f1}))
    assert r["valid_format"] is True and r["reward"] == 0 and r["correct_count"] == 31
    # 3. One NONE query flipped to an unused gallery ID -> reward=0
    unused_g = next(f"G{i:02d}" for i in range(1, 73) if f"G{i:02d}" not in set(gt_matches.values()))
    f2 = copy.deepcopy(gt_matches); f2["Q02"] = unused_g
    r = run_raw_case(gt_path, json.dumps({"matches": f2}))
    assert r["valid_format"] is True and r["reward"] == 0 and r["correct_count"] == 31
    # 4. All NONE is valid_format=True, reward=0 (8/32)
    r = run_raw_case(gt_path, json.dumps({"matches": {k: "NONE" for k in gt_matches}}))
    assert r["valid_format"] is True and r["reward"] == 0 and r["correct_count"] == 8
    # 5-10. Missing/empty/malformed/binary/wrong root
    for bad in [None, "", "{bad", b"\xff\xfe\x00\x02", json.dumps([gt_matches]), json.dumps({"matches": gt_matches, "extra": 1})]:
        assert run_raw_case(gt_path, bad)["valid_format"] is False
    # 11. matches is list
    assert run_raw_case(gt_path, json.dumps({"matches": list(gt_matches.items())}))["valid_format"] is False
    # 12-13. Missing Q32 / extra Q33
    m1 = copy.deepcopy(gt_matches); del m1["Q32"]
    assert run_raw_case(gt_path, json.dumps({"matches": m1}))["valid_format"] is False
    m2 = copy.deepcopy(gt_matches); m2["Q33"] = "NONE"
    assert run_raw_case(gt_path, json.dumps({"matches": m2}))["valid_format"] is False
    # 14. Duplicate non-NONE gallery ID rejected (injectivity!)
    dup = copy.deepcopy(gt_matches); dup["Q02"] = gt_matches["Q01"]
    assert run_raw_case(gt_path, json.dumps({"matches": dup}))["valid_format"] is False
    # 15-18. Out-of-range / lowercase / whitespace value rejected
    for bad_v in ["G00", "G73", "none", "g01", " NONE ", f" {gt_matches['Q01']} "]:
        bv = copy.deepcopy(gt_matches); bv["Q01"] = bad_v
        assert run_raw_case(gt_path, json.dumps({"matches": bv}))["valid_format"] is False
    # 19-20. Literal duplicate & whitespace-colliding JSON keys rejected
    inner = ", ".join(f'"{k}": "{v}"' for k, v in gt_matches.items())
    for raw_dup in ['{"matches": {"Q01": "NONE", ' + inner + "}}", '{"matches": {" Q01 ": "NONE", ' + inner + "}}"]:
        assert run_raw_case(gt_path, raw_dup)["valid_format"] is False
    # 21. Non-string values rejected
    for bad_val in [1, True, None, ["G01"]]:
        nv = copy.deepcopy(gt_matches); nv["Q01"] = bad_val
        assert run_raw_case(gt_path, json.dumps({"matches": nv}))["valid_format"] is False
    # 22-23. NaN / Infinity / oversized int 10**400 rejected without crash
    for tok in ["NaN", "Infinity", "-Infinity", "9" * 500]:
        assert run_raw_case(gt_path, '{"matches": {"Q01": ' + tok + "}}")["valid_format"] is False
    # 24. Oversized file (> 1 MB) rejected gracefully
    assert run_raw_case(gt_path, " " * 1_100_000)["valid_format"] is False
    print("ALL 24 VERIFIER EDGE-CASE TESTS PASSED!")


def main() -> None:
    gal_dir = TASK_DIR / "environment/assets/gallery"
    qry_dir = TASK_DIR / "environment/assets/queries"
    gt_path = TASK_DIR / "tests/gt.json"

    gids = [f"G{i:02d}" for i in range(1, 73)]
    qids = [f"Q{i:02d}" for i in range(1, 33)]
    g_imgs = {g: cv2.imread(str(gal_dir / f"{g}.jpg")) for g in gids}
    q_imgs = {q: cv2.imread(str(qry_dir / f"{q}.jpg")) for q in qids}
    assert all(v is not None for v in g_imgs.values()) and all(v is not None for v in q_imgs.values())

    # 1. Raw grayscale ZNCC + Hungarian (forced & open-set thresholded)
    def norm_gray(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (128, 64)).astype(np.float32)
        g -= g.mean()
        return g / (np.linalg.norm(g) + 1e-8)

    qg = np.stack([norm_gray(q_imgs[q]).ravel() for q in qids])
    gg = np.stack([norm_gray(g_imgs[g]).ravel() for g in gids])
    sim_zncc = qg @ gg.T

    # 2. Sobel edge ZNCC + Hungarian
    def norm_sobel(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (128, 64)).astype(np.float32)
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        e -= e.mean()
        return e / (np.linalg.norm(e) + 1e-8)

    sim_sobel = np.stack([norm_sobel(q_imgs[q]).ravel() for q in qids]) @ np.stack([norm_sobel(g_imgs[g]).ravel() for g in gids]).T

    # 3. Full-image SIFT Lowe-ratio + Hungarian (forced & thresholded)
    sift = cv2.SIFT_create(nfeatures=600)
    q_des = [sift.detectAndCompute(cv2.cvtColor(q_imgs[q], cv2.COLOR_BGR2GRAY), None)[1] for q in qids]
    g_des = [sift.detectAndCompute(cv2.cvtColor(g_imgs[g], cv2.COLOR_BGR2GRAY), None)[1] for g in gids]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    sim_sift = np.zeros((len(qids), len(gids)), dtype=np.float64)
    for qi, d1 in enumerate(q_des):
        if d1 is None or len(d1) < 2:
            continue
        for gi, d2 in enumerate(g_des):
            if d2 is None or len(d2) < 2:
                continue
            ms = bf.knnMatch(d1, d2, k=2)
            sim_sift[qi, gi] = sum(1 for m, n in ms if m.distance < 0.75 * n.distance)

    # 4. RGB color histogram cosine + Hungarian
    def rgb_hist(im):
        h = np.concatenate([cv2.calcHist([im], [c], None, [16], [0, 256]).ravel() for c in range(3)])
        return h / (np.linalg.norm(h) + 1e-8)

    sim_rgb = np.stack([rgb_hist(q_imgs[q]) for q in qids]) @ np.stack([rgb_hist(g_imgs[g]) for g in gids]).T

    # 5. Image dimensions / aspect-ratio shortcut
    q_h = np.array([q_imgs[q].shape[0] for q in qids], dtype=np.float64)
    g_h = np.array([g_imgs[g].shape[0] for g in gids], dtype=np.float64)
    sim_dim = -np.abs(q_h[:, None] - g_h[None, :])

    # 6. All-NONE trivial baseline & blind random open-set baseline
    pred_all_none = {q: "NONE" for q in qids}
    rng = random.Random(42)
    pool = list(gids)
    rng.shuffle(pool)
    pred_rand = {q: ("NONE" if i % 4 == 0 else pool[i]) for i, q in enumerate(qids)}

    baselines = [
        ("raw_gray_zncc_forced", assign_hungarian(sim_zncc, qids, gids)),
        ("raw_gray_zncc_openset_t035", assign_hungarian(sim_zncc, qids, gids, none_thresh=0.35)),
        ("sobel_edge_zncc", assign_hungarian(sim_sobel, qids, gids)),
        ("sift_ratio_matches_forced", assign_hungarian(sim_sift, qids, gids)),
        ("sift_ratio_matches_openset_t8", assign_hungarian(sim_sift, qids, gids, none_thresh=8.0)),
        ("rgb_color_histogram", assign_hungarian(sim_rgb, qids, gids)),
        ("image_dimensions_shortcut", assign_hungarian(sim_dim, qids, gids)),
        ("all_none_baseline", pred_all_none),
        ("blind_random_openset", pred_rand),
    ]
    for name, pred in baselines:
        rep = eval_pred(gt_path, pred)
        summary = {
            "baseline": name,
            "correct": rep["correct_count"],
            "matched_ok": rep["matched_correct"],
            "none_ok": rep["none_correct"],
            "total": rep["total"],
            "valid_format": rep["valid_format"],
            "reward": rep["reward"],
        }
        print(json.dumps(summary))
        assert rep["reward"] == 0, f"Baseline unexpectedly passed: {summary}"
    print(f"ALL {len(baselines)} ADVERSARIAL / CLASSICAL CV CONTROLS PASSED (reward = 0)")
    run_verifier_edge_cases(gt_path)


if __name__ == "__main__":
    main()
