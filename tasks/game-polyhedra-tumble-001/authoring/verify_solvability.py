#!/usr/bin/env python3
"""Independent blind 3D SO(3) solver proving 100% solvability of game-polyhedra-tumble-001 from raw video pixels only."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

TASK_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = TASK_DIR / "environment" / "assets" / "input.mp4"

# Known camera & table geometry from instruction.md
W, H = 960, 540
CAM_POS = np.array([0.0, 9.8, 15.2], dtype=np.float64)
CAM_TARGET = np.array([0.0, 0.0, 0.5], dtype=np.float64)
FOCAL_PX = 1280.0
CX, CY = W / 2.0, H / 2.0
SLOT_WX = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0], dtype=np.float64)
CUBE_HALF = 0.52

_fwd = CAM_TARGET - CAM_POS
_fwd /= np.linalg.norm(_fwd)
_right = np.array([1.0, 0.0, 0.0])
_down = np.cross(_fwd, _right)
_down /= np.linalg.norm(_down)
_right = np.cross(_down, _fwd)
_right /= np.linalg.norm(_right)
R_CAM = np.vstack([_right, _down, _fwd])

FACE_NORMALS = {
    1: np.array([0.0, 0.0, 1.0]),
    6: np.array([0.0, 0.0, -1.0]),
    2: np.array([0.0, 1.0, 0.0]),
    5: np.array([0.0, -1.0, 0.0]),
    3: np.array([1.0, 0.0, 0.0]),
    4: np.array([-1.0, 0.0, 0.0]),
}
FACE_DEFS = [
    (1, np.array([0, 0, 1.0]),  np.array([1, 0, 0.0]),  np.array([0, 1, 0.0])),
    (6, np.array([0, 0, -1.0]), np.array([1, 0, 0.0]),  np.array([0, -1, 0.0])),
    (2, np.array([0, 1, 0.0]),  np.array([1, 0, 0.0]),  np.array([0, 0, -1.0])),
    (5, np.array([0, -1, 0.0]), np.array([-1, 0, 0.0]), np.array([0, 0, -1.0])),
    (3, np.array([1, 0, 0.0]),  np.array([0, -1, 0.0]), np.array([0, 0, -1.0])),
    (4, np.array([-1, 0, 0.0]), np.array([0, 1, 0.0]),  np.array([0, 0, -1.0])),
]
LIGHT_DIR = np.array([-0.42, 0.35, 0.84], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def project_pts(pts_w: np.ndarray) -> np.ndarray:
    pc = (pts_w - CAM_POS) @ R_CAM.T
    z = np.maximum(pc[:, 2], 0.1)
    return np.column_stack([CX + FOCAL_PX * (pc[:, 0] / z), CY + FOCAL_PX * (pc[:, 1] / z)])


def build_R_from_top_front(top_f: int, front_f: int) -> np.ndarray:
    """Recover exact R in O subset SO(3) mapping local face normals to (+Z, +Y)."""
    n_t = FACE_NORMALS[top_f]
    n_f = FACE_NORMALS[front_f]
    n_r = np.cross(n_f, n_t)
    # R @ n_r = (1,0,0), R @ n_f = (0,1,0), R @ n_t = (0,0,1) -> rows of R are n_r, n_f, n_t!
    return np.vstack([n_r, n_f, n_t])


def read_top_front(R: np.ndarray) -> tuple[int, int]:
    top_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0, 0, 1])))
    front_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0, 1, 0])))
    return top_f, front_f


def count_gold_pips_in_poly(frame: np.ndarray, poly_2d: np.ndarray) -> int:
    """Count gold laser-projected pips inside a projected face polygon on frame 0."""
    mask_face = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask_face, np.round(poly_2d).astype(np.int32), 255)
    # Shrink slightly to avoid border edge
    mask_face = cv2.erode(mask_face, np.ones((5, 5), np.uint8))
    b, g, r = frame[..., 0].astype(int), frame[..., 1].astype(int), frame[..., 2].astype(int)
    # Gold pip: high R, medium G, low B
    gold = ((mask_face > 0) & (r - b > 80) & (r > 160)).astype(np.uint8) * 255
    num, _, stats, _ = cv2.connectedComponentsWithStats(gold)
    return sum(1 for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= 12)


def detect_cube_centroids(frame: np.ndarray) -> list[tuple[float, float]]:
    """Detect the 6 bright ivory cubes against the dark navy table."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = (gray > 88).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    pts = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 1500:
            pts.append((float(centroids[i][0]), float(centroids[i][1])))
    return pts


def render_cube_edges_and_mask(center_w: np.ndarray, R: np.ndarray, roi_box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Fast local grayscale render of a cube inside roi_box=(x0,y0,x1,y1) for blind SO(3) pose scoring."""
    x0, y0, x1, y1 = roi_box
    rw, rh = x1 - x0, y1 - y0
    patch = np.zeros((rh, rw), dtype=np.uint8)
    mask = np.zeros((rh, rw), dtype=np.uint8)
    faces = []
    for _, n_loc, u_loc, v_loc in FACE_DEFS:
        n_w = R @ n_loc
        fc_w = center_w + CUBE_HALF * n_w
        view_vec = CAM_POS - fc_w
        if float(np.dot(n_w, view_vec)) <= 0.0:
            continue
        u_w, v_w = R @ u_loc, R @ v_loc
        quad_w = np.array([
            fc_w + CUBE_HALF * (-u_w - v_w),
            fc_w + CUBE_HALF * (u_w - v_w),
            fc_w + CUBE_HALF * (u_w + v_w),
            fc_w + CUBE_HALF * (-u_w + v_w),
        ])
        q2d = project_pts(quad_w) - np.array([[x0, y0]])
        depth = float(np.linalg.norm(fc_w - CAM_POS))
        ndotl = max(0.0, float(np.dot(n_w, LIGHT_DIR)))
        vdir = view_vec / np.linalg.norm(view_vec)
        hvec = LIGHT_DIR + vdir
        hvec /= np.linalg.norm(hvec)
        spec = max(0.0, float(np.dot(n_w, hvec))) ** 24
        lum = 0.34 + 0.62 * ndotl + 0.16 * spec
        gray_val = int(np.clip(226.0 * lum, 0, 255))
        faces.append((depth, q2d, gray_val))
    faces.sort(key=lambda item: -item[0])
    for _, q2d, gval in faces:
        pi = np.round(q2d).astype(np.int32)
        cv2.fillConvexPoly(patch, pi, gval)
        cv2.polylines(patch, [pi], True, 54, 2)
        cv2.fillConvexPoly(mask, pi, 255)
    return patch, mask


def ray_intersect_z(u_px: float, v_px: float, z_plane: float) -> np.ndarray:
    """Back-project pixel (u,v) onto horizontal plane z = z_plane."""
    d_cam = np.array([(u_px - CX) / FOCAL_PX, (v_px - CY) / FOCAL_PX, 1.0], dtype=np.float64)
    d_w = R_CAM.T @ d_cam
    t = (z_plane - CAM_POS[2]) / d_w[2]
    return CAM_POS + t * d_w


def main() -> None:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    nf = len(frames)

    # 1. Decode initial (top, front) from gold laser pips on frame 0
    R_tracks = []
    for s in range(6):
        cw = np.array([SLOT_WX[s], 0.0, CUBE_HALF])
        # Top face (+Z) polygon
        q_top = project_pts(np.array([
            cw + np.array([-CUBE_HALF, -CUBE_HALF, CUBE_HALF]),
            cw + np.array([ CUBE_HALF, -CUBE_HALF, CUBE_HALF]),
            cw + np.array([ CUBE_HALF,  CUBE_HALF, CUBE_HALF]),
            cw + np.array([-CUBE_HALF,  CUBE_HALF, CUBE_HALF]),
        ]))
        # Front face (+Y) polygon
        q_front = project_pts(np.array([
            cw + np.array([-CUBE_HALF, CUBE_HALF,  CUBE_HALF]),
            cw + np.array([ CUBE_HALF, CUBE_HALF,  CUBE_HALF]),
            cw + np.array([ CUBE_HALF, CUBE_HALF, -CUBE_HALF]),
            cw + np.array([-CUBE_HALF, CUBE_HALF, -CUBE_HALF]),
        ]))
        top_n = count_gold_pips_in_poly(frames[0], q_top)
        front_n = count_gold_pips_in_poly(frames[0], q_front)
        print(f"Initial slot_{s+1}: top={top_n}, front={front_n}")
        R_tracks.append(build_R_from_top_front(top_n, front_n))

    # 2. Track 2D centroids across all frames
    pts0 = sorted(detect_cube_centroids(frames[0]), key=lambda p: p[0])
    assert len(pts0) == 6
    tracks_2d = np.zeros((nf, 6, 2), dtype=np.float64)
    tracks_2d[0] = np.array(pts0)
    for f in range(1, nf):
        pts = np.array(detect_cube_centroids(frames[f]))
        pred = tracks_2d[f - 1] if f == 1 else (2.0 * tracks_2d[f - 1] - tracks_2d[f - 2])
        cost = np.linalg.norm(pred[:, None, :] - pts[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            tracks_2d[f, r] = pts[c]

    # 3. Detect each motion round automatically from global frame-to-frame centroid motion speed
    # For each motion round, identify which of the 9 axis-angle candidates {X,Y,Z} x {+90,-90,180}
    # best matches the observed mid-round frames (purely from raw pixel match, zero GT access!)
    speeds = np.max(np.linalg.norm(np.diff(tracks_2d, axis=0), axis=2), axis=1)
    # Also compute pixel-difference energy around each cube (since static-slot cubes rotate in place!)
    grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) for fr in frames]
    frame_diffs = np.array([float(np.mean(np.abs(grays[i] - grays[i - 1]))) for i in range(1, nf)])
    # Find active rounds after t = 1.40 s (f >= 84) where frame_diff > 0.6
    active = frame_diffs > 0.6
    round_windows = []
    i = int(1.40 * fps)
    while i < len(active):
        if active[i]:
            s = i
            while i < len(active) and (active[i] or (i + 3 < len(active) and active[i + 3])):
                i += 1
            e = i
            if e - s >= 20:
                round_windows.append((s, e))
        else:
            i += 1
    print(f"Detected {len(round_windows)} tumbling rounds from video motion energy.")

    # Candidate rotations per round: (axis_vec, total_angle)
    candidates = [
        (np.array([1.0, 0.0, 0.0]),  math.pi / 2.0),
        (np.array([1.0, 0.0, 0.0]), -math.pi / 2.0),
        (np.array([1.0, 0.0, 0.0]),  math.pi),
        (np.array([0.0, 1.0, 0.0]),  math.pi / 2.0),
        (np.array([0.0, 1.0, 0.0]), -math.pi / 2.0),
        (np.array([0.0, 1.0, 0.0]),  math.pi),
        (np.array([0.0, 0.0, 1.0]),  math.pi / 2.0),
        (np.array([0.0, 0.0, 1.0]), -math.pi / 2.0),
        (np.array([0.0, 0.0, 1.0]),  math.pi),
    ]

    # Score each of the 9 SO(3) trajectory hypotheses at 5 intermediate frames inside each round!
    for r_idx, (fs, fe) in enumerate(round_windows):
        dur_f = fe - fs
        sample_us = [0.22, 0.36, 0.50, 0.64, 0.78]
        for c in range(6):
            best_err = 1e18
            best_dR = np.eye(3)
            for ax_vec, ang in candidates:
                total_err = 0.0
                for u in sample_us:
                    fi = min(nf - 1, fs + int(round(u * dur_f)))
                    se = 3.0 * u**2 - 2.0 * u**3
                    su = math.sin(math.pi * u)
                    wz = CUBE_HALF + 0.55 * su
                    px, py = tracks_2d[fi, c]
                    cw = ray_intersect_z(px, py, wz)
                    R_hyp = rodrigues(ax_vec, ang * se) @ R_tracks[c]
                    x0 = max(0, int(px) - 70)
                    y0 = max(0, int(py) - 70)
                    x1 = min(W, int(px) + 70)
                    y1 = min(H, int(py) + 70)
                    rend, msk = render_cube_edges_and_mask(cw, R_hyp, (x0, y0, x1, y1))
                    obs = grays[fi][y0:y1, x0:x1]
                    # Compare full ROI (cube + dark background silhouette + face shading!)
                    bg_obs = np.where(obs > 72, obs, 0.0)
                    total_err += float(np.mean(np.abs(rend.astype(np.float32) - bg_obs)))
                if total_err < best_err:
                    best_err = total_err
                    best_dR = rodrigues(ax_vec, ang)
            R_tracks[c] = np.round(best_dR @ R_tracks[c]).astype(np.float64)

    # 4. Read final slot ordering (left-to-right at last frame) and (top, front) faces
    final_order = sorted(range(6), key=lambda c: tracks_2d[-1, c, 0])
    final_slots = {}
    for s, c in enumerate(final_order):
        tf, ff = read_top_front(R_tracks[c])
        final_slots[f"slot_{s+1}"] = {"top": tf, "front": ff}
    pred = {"final_slots": final_slots}
    print("Blind 3D SO(3) solver prediction:", pred)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        pfile = tdir / "answer.json"
        rfile = tdir / "reward.txt"
        repfile = tdir / "report.json"
        pfile.write_text(json.dumps(pred, indent=2), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                str(TASK_DIR / "tests" / "evaluate.py"),
                "--gt", str(TASK_DIR / "tests" / "gt.json"),
                "--pred", str(pfile),
                "--reward", str(rfile),
                "--report", str(repfile),
            ],
            check=True,
        )
        print("Verifier report:", repfile.read_text())
        assert rfile.read_text().strip() == "1", "Blind SO(3) solver did NOT pass!"
        print("BLIND 3D SO(3) SOLVABILITY PROOF PASSED (reward=1)!")


if __name__ == "__main__":
    main()
