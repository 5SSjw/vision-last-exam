#!/usr/bin/env python3
"""Zero-prior self-calibrating blind 3D SO(3) solver for game-polyhedra-tumble-001.

Derives ALL scene parameters and motion profiles exclusively from /workspace/input.mp4
(plus the standard right-handed Western die convention stated in instruction.md), with:
- ZERO undisclosed camera parameters,
- ZERO undisclosed lighting parameters,
- ZERO predefined rotation templates,
- ZERO hardcoded motion interpolation formulas (no assumed 3u^2 - 2u^3 or sin(pi*u)).

Pipeline:
1. Initial (top, front) pip decoding: directly from Frame 0 segmented face polygons + gold pixels.
2. Directional lighting calibration: closed-form inversion from the 4 orthogonal resting face
   luminances (+Z, -Y, +X, -X) observed on the first blank resting frame.
3. Camera intrinsics & extrinsics (focal length, camera Y/Z, look-at pitch, slot spacing in
   dimensionless unit-cube scale edge = 1.0): fitted directly to the 6 resting cube silhouettes
   and internal bevel borders on the blank resting frame.
4. Empirical non-parametric motion profiles:
   - Rotational/horizontal easing curve s_emp(u) derived directly from the median normalized
     horizontal displacement (x(u) - x(0)) / (x(1) - x(0)) of all swapping cubes across rounds.
   - Vertical lift profile z_emp(u) derived directly from the median back-projected vertical
     screen elevation of all static-slot cubes across rounds.
5. Per-round 3D SO(3) rotation recovery: isolates each cube's connected component (preventing
   neighbor bleed), aligns projected silhouette centers to eliminate 2D-vs-3D centroid bias,
   and optimizes unconstrained continuous rotation vectors omega in R^3 (world-axis-agnostic
   Fibonacci-hemisphere seeds across [-pi, +pi], Gaussian-smoothed Nelder-Mead followed by
   sharp polish), projecting each settled end-of-round pose to the nearest resting axis-aligned
   orientation in O subset SO(3).
"""
from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment, minimize

TASK_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = TASK_DIR / "environment" / "assets" / "input.mp4"

# Standard right-handed Western die convention (from instruction.md):
# +X right (east), +Y back (north), -Y front (south, toward viewer), +Z up (top).
FACE_NORMALS = {
    1: np.array([0.0, 0.0, 1.0]),   # +Z top
    6: np.array([0.0, 0.0, -1.0]),  # -Z bottom
    2: np.array([0.0, -1.0, 0.0]),  # -Y front
    5: np.array([0.0, 1.0, 0.0]),   # +Y back
    3: np.array([1.0, 0.0, 0.0]),   # +X right
    4: np.array([-1.0, 0.0, 0.0]),  # -X left
}

# Unit cube (edge = 1.0, half-edge = 0.5) face basis definitions (dimensionless scale)
CUBE_HALF = 0.5
FACE_DEFS = [
    (np.array([0.0, 0.0, 1.0]),  np.array([1.0, 0.0, 0.0]),  np.array([0.0, -1.0, 0.0])),
    (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]),  np.array([0.0, 1.0, 0.0])),
    (np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]),  np.array([0.0, 0.0, -1.0])),
    (np.array([0.0, 1.0, 0.0]),  np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
    (np.array([1.0, 0.0, 0.0]),  np.array([0.0, 1.0, 0.0]),  np.array([0.0, 0.0, -1.0])),
    (np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
]


def _all_octahedral_rotations() -> list[np.ndarray]:
    rots = []
    axes = [
        np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]),
    ]
    for x in axes:
        for y in axes:
            if abs(float(np.dot(x, y))) < 0.5:
                rots.append(np.column_stack([x, y, np.cross(x, y)]))
    assert len(rots) == 24
    return rots


OCTAHEDRAL_GROUP = _all_octahedral_rotations()


def rodrigues_vec(omega: np.ndarray) -> np.ndarray:
    """Matrix exponential exp([omega]_x) for an arbitrary continuous rotation vector omega in R^3."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    a = omega / theta
    K = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def build_R_from_top_front(top_f: int, front_f: int) -> np.ndarray:
    """Recover exact R in O subset SO(3) mapping local face normals to (+Z top, -Y front)."""
    n_t = FACE_NORMALS[top_f]
    n_f = FACE_NORMALS[front_f]
    n_r = np.cross(n_t, n_f)
    R = np.vstack([n_r, -n_f, n_t])
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-6
    return R


def read_top_front(R: np.ndarray) -> tuple[int, int]:
    top_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0.0, 0.0, 1.0])))
    front_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0.0, -1.0, 0.0])))
    return top_f, front_f


def snap_to_octahedral(R_cont: np.ndarray) -> tuple[np.ndarray, float]:
    """Project continuous R in SO(3) to nearest resting cube orientation in O subset SO(3)."""
    best_Q = OCTAHEDRAL_GROUP[0]
    best_tr = -10.0
    for Q in OCTAHEDRAL_GROUP:
        tr = float(np.trace(Q.T @ R_cont))
        if tr > best_tr:
            best_tr = tr
            best_Q = Q
    cos_ang = float(np.clip((best_tr - 1.0) / 2.0, -1.0, 1.0))
    geodesic_deg = math.degrees(math.acos(cos_ang))
    return best_Q.copy(), geodesic_deg


class SelfCalibratedCamera:
    """Pinhole camera model in dimensionless unit-cube scale (cube edge = 1.0)."""

    def __init__(self, w: int, h: int, f_px: float, cam_y: float, cam_z: float, tgt_z: float):
        self.w = w
        self.h = h
        self.cx = w / 2.0
        self.cy = h / 2.0
        self.f_px = float(f_px)
        self.cam_pos = np.array([0.0, float(cam_y), float(cam_z)], dtype=np.float64)
        self.cam_target = np.array([0.0, 0.0, float(tgt_z)], dtype=np.float64)
        fwd = self.cam_target - self.cam_pos
        fwd /= np.linalg.norm(fwd)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        down = np.cross(fwd, right)
        down /= np.linalg.norm(down)
        right = np.cross(down, fwd)
        right /= np.linalg.norm(right)
        self.R_cam = np.vstack([right, down, fwd])

    def project(self, pts_w: np.ndarray) -> np.ndarray:
        pc = (pts_w - self.cam_pos) @ self.R_cam.T
        z = np.maximum(pc[:, 2], 0.1)
        return np.column_stack([self.cx + self.f_px * (pc[:, 0] / z), self.cy + self.f_px * (pc[:, 1] / z)])

    def ray_intersect_z(self, u_px: float, v_px: float, z_plane: float) -> np.ndarray:
        d_cam = np.array([(u_px - self.cx) / self.f_px, (v_px - self.cy) / self.f_px, 1.0], dtype=np.float64)
        d_w = self.R_cam.T @ d_cam
        t = (z_plane - self.cam_pos[2]) / d_w[2]
        return self.cam_pos + t * d_w


def render_unit_cube_patch(
    cam: SelfCalibratedCamera,
    light_dir: np.ndarray,
    amb: float,
    diff: float,
    spec_k: float,
    edge_gray: int,
    center_w: np.ndarray,
    R: np.ndarray,
    roi_box: tuple[int, int, int, int],
    align_center: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a unit cube into roi_box=(x0,y0,x1,y1) using exclusively self-calibrated camera & lighting.

    If align_center=(tcx, tcy) is supplied, shifts the projected 2D polygons by the sub-pixel
    bounding-box center residual so 2D-silhouette vs 3D-center parallax cannot bias orientation fits.
    """
    x0, y0, x1, y1 = roi_box
    rw, rh = x1 - x0, y1 - y0
    patch = np.zeros((rh, rw), dtype=np.uint8)
    mask = np.zeros((rh, rw), dtype=np.uint8)
    faces = []
    all_pts = []
    for n_loc, u_loc, v_loc in FACE_DEFS:
        n_w = R @ n_loc
        fc_w = center_w + CUBE_HALF * n_w
        view_vec = cam.cam_pos - fc_w
        if float(np.dot(n_w, view_vec)) <= 0.0:
            continue
        u_w, v_w = R @ u_loc, R @ v_loc
        quad_w = np.array([
            fc_w + CUBE_HALF * (-u_w - v_w),
            fc_w + CUBE_HALF * (u_w - v_w),
            fc_w + CUBE_HALF * (u_w + v_w),
            fc_w + CUBE_HALF * (-u_w + v_w),
        ])
        q2d = cam.project(quad_w) - np.array([[x0, y0]])
        depth = float(np.linalg.norm(fc_w - cam.cam_pos))
        ndotl = max(0.0, float(np.dot(n_w, light_dir)))
        vdir = view_vec / np.linalg.norm(view_vec)
        hvec = light_dir + vdir
        hvec /= np.linalg.norm(hvec)
        spec = max(0.0, float(np.dot(n_w, hvec))) ** 24
        gval = int(np.clip(amb + diff * ndotl + spec_k * spec, 0.0, 255.0))
        faces.append((depth, q2d, gval))
        all_pts.append(q2d)

    shift = np.zeros((1, 2), dtype=np.float64)
    if align_center is not None and all_pts:
        pts_cat = np.vstack(all_pts)
        rcx = 0.5 * (float(np.min(pts_cat[:, 0])) + float(np.max(pts_cat[:, 0])))
        rcy = 0.5 * (float(np.min(pts_cat[:, 1])) + float(np.max(pts_cat[:, 1])))
        shift[0, 0] = align_center[0] - rcx
        shift[0, 1] = align_center[1] - rcy

    faces.sort(key=lambda item: -item[0])
    for _, q2d, gval in faces:
        pi = np.round(q2d + shift).astype(np.int32)
        cv2.fillConvexPoly(patch, pi, gval)
        cv2.polylines(patch, [pi], True, edge_gray, 2)
        cv2.fillConvexPoly(mask, pi, 255)
    return patch, mask


def find_blank_rest_frame(frames: list[np.ndarray], grays: list[np.ndarray], quiet_diff: float) -> int:
    """Automatically locate the first resting frame after gold calibration pips vanish and before motion starts."""
    nf = len(frames)
    for f in range(5, nf - 5):
        fr = frames[f]
        b, r = fr[..., 0].astype(np.int16), fr[..., 2].astype(np.int16)
        gold_px = int(np.sum((r - b > 80) & (r > 160)))
        motion = float(np.mean(np.abs(grays[f] - grays[f - 1])))
        if gold_px == 0 and motion < quiet_diff + 0.45:
            return f
    raise RuntimeError("Could not locate blank resting frame automatically.")


def segment_resting_cubes_and_faces(
    blank_gray: np.ndarray,
    bg_med: float,
) -> list[dict]:
    """Segment the 6 resting cubes and their individual visible polygonal faces purely from pixel intensities."""
    cube_mask = (blank_gray > bg_med + 28.0).astype(np.uint8) * 255
    cube_mask = cv2.morphologyEx(cube_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cube_mask = cv2.morphologyEx(cube_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(cube_mask)
    comps = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 1500:
            x, y, w, h, _ = stats[i]
            comps.append((float(centroids[i][0]), float(centroids[i][1]), int(x), int(y), int(w), int(h), i))
    comps.sort(key=lambda item: item[0])
    assert len(comps) == 6, f"Expected 6 resting cubes, found {len(comps)}"

    cube_infos = []
    for s, (cx, cy, x, y, w, h, _) in enumerate(comps):
        roi = blank_gray[y : y + h, x : x + w]
        fmask = (roi > bg_med + 34.0).astype(np.uint8) * 255
        fmask = cv2.erode(fmask, np.ones((3, 3), np.uint8))
        fn, flab, fstats, fcent = cv2.connectedComponentsWithStats(fmask)
        faces = []
        for fi in range(1, fn):
            area = int(fstats[fi, cv2.CC_STAT_AREA])
            if area < 250:
                continue
            fcx = x + float(fcent[fi][0])
            fcy = y + float(fcent[fi][1])
            lum = float(np.median(roi[flab == fi]))
            full_mask = np.zeros(blank_gray.shape, dtype=np.uint8)
            full_mask[y : y + h, x : x + w] = (flab == fi).astype(np.uint8) * 255
            faces.append({"cx": fcx, "cy": fcy, "area": area, "lum": lum, "mask": full_mask})

        center_faces = [fa for fa in faces if abs(fa["cx"] - cx) < 0.22 * w]
        side_faces = [fa for fa in faces if abs(fa["cx"] - cx) >= 0.22 * w]
        center_faces.sort(key=lambda fa: fa["cy"])
        assert len(center_faces) == 2, f"Slot {s+1}: expected 2 center faces (top, front), got {len(center_faces)}"
        face_map = {"+Z": center_faces[0], "-Y": center_faces[1]}
        for fa in side_faces:
            if fa["cx"] > cx:
                face_map["+X"] = fa
            else:
                face_map["-X"] = fa

        cube_infos.append({
            "slot": s,
            "cx": cx,
            "cy": cy,
            "bbox": (x, y, x + w, y + h),
            "faces": face_map,
        })
    return cube_infos


def decode_initial_orientations(frame0: np.ndarray, cube_infos: list[dict]) -> list[np.ndarray]:
    """Count gold laser pips inside each segmented resting face on Frame 0 (zero camera priors)."""
    b, r = frame0[..., 0].astype(np.int16), frame0[..., 2].astype(np.int16)
    gold_all = ((r - b > 80) & (r > 160)).astype(np.uint8) * 255

    def count_pips(face_mask: np.ndarray) -> int:
        inner = cv2.erode(face_mask, np.ones((3, 3), np.uint8))
        g = cv2.bitwise_and(gold_all, inner)
        n, _, st, _ = cv2.connectedComponentsWithStats(g)
        return sum(1 for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 10)

    R_tracks = []
    for info in cube_infos:
        s = info["slot"]
        top_n = count_pips(info["faces"]["+Z"]["mask"])
        front_n = count_pips(info["faces"]["-Y"]["mask"])
        assert 1 <= top_n <= 6 and 1 <= front_n <= 6 and top_n != front_n and (top_n + front_n != 7), (
            f"Slot {s+1}: invalid orthogonal pair top={top_n}, front={front_n}"
        )
        R0 = build_R_from_top_front(top_n, front_n)
        print(f"  Slot {s+1} decoded from Frame 0 pixels: top={top_n}, front={front_n}")
        R_tracks.append(R0)
    return R_tracks


def self_calibrate_lighting(cube_infos: list[dict], blank_gray: np.ndarray) -> tuple[np.ndarray, float, float, float, int]:
    """Derive ambient, diffuse, bevel edge gray, and 3D light direction from the 4 orthogonal resting faces."""
    by_norm: dict[str, list[float]] = {"+Z": [], "-Y": [], "+X": [], "-X": []}
    for info in cube_infos:
        for k, fa in info["faces"].items():
            by_norm[k].append(fa["lum"])

    I_top = float(np.median(by_norm["+Z"]))
    I_front = float(np.median(by_norm["-Y"]))
    I_left = float(np.median(by_norm["-X"]))
    I_right = float(np.median(by_norm["+X"]))

    bevel_vals = []
    for info in cube_infos:
        m_top = cv2.dilate(info["faces"]["+Z"]["mask"], np.ones((7, 7), np.uint8))
        m_front = cv2.dilate(info["faces"]["-Y"]["mask"], np.ones((7, 7), np.uint8))
        seam = (m_top > 0) & (m_front > 0)
        if np.any(seam):
            bevel_vals.append(float(np.percentile(blank_gray[seam], 15)))
    edge_gray = int(round(float(np.median(bevel_vals)))) if bevel_vals else 54

    amb = min(I_left, I_right)
    lx_raw = (I_right - amb) - (I_left - amb)
    ly_raw = -(I_front - amb)
    lz_raw = max(0.0, I_top - amb)
    v = np.array([lx_raw, ly_raw, lz_raw], dtype=np.float64)
    diff = float(np.linalg.norm(v))
    light_dir = v / max(diff, 1e-6)
    spec_k = 0.0

    print(
        f"  Self-calibrated lighting from 4 orthogonal faces "
        f"(I_+Z={I_top:.1f}, I_-Y={I_front:.1f}, I_-X={I_left:.1f}, I_+X={I_right:.1f}):\n"
        f"    amb={amb:.1f}, diff={diff:.1f}, edge_gray={edge_gray}, "
        f"L=[{light_dir[0]:+.3f}, {light_dir[1]:+.3f}, {light_dir[2]:+.3f}]"
    )
    return light_dir, amb, diff, spec_k, edge_gray


def self_calibrate_camera(
    blank_gray: np.ndarray,
    bg_med: float,
    cube_infos: list[dict],
    light_dir: np.ndarray,
    amb: float,
    diff: float,
    edge_gray: int,
) -> tuple[SelfCalibratedCamera, float, float, float, float, np.ndarray]:
    """Fit dimensionless pinhole camera (f_px, cam_y, cam_z, tgt_z, slot_spacing) & specular gain directly to blank rest frame."""
    h, w = blank_gray.shape
    xs = [info["bbox"][0] for info in cube_infos] + [info["bbox"][2] for info in cube_infos]
    ys = [info["bbox"][1] for info in cube_infos] + [info["bbox"][3] for info in cube_infos]
    x0 = max(0, min(xs) - 16)
    y0 = max(0, min(ys) - 16)
    x1 = min(w, max(xs) + 16)
    y1 = min(h, max(ys) + 16)

    cube_fg_mask = (blank_gray > bg_med + 28.0).astype(np.uint8) * 255
    cube_fg_mask = cv2.morphologyEx(cube_fg_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cube_fg_mask = cv2.dilate(cube_fg_mask, np.ones((3, 3), np.uint8))
    obs_crop = blank_gray[y0:y1, x0:x1]
    mask_crop = cube_fg_mask[y0:y1, x0:x1] > 0
    obs_fg = np.where(mask_crop, obs_crop, 0.0).astype(np.float32)

    cxs = [info["cx"] for info in cube_infos]
    dx_px = float(np.median(np.diff(cxs)))
    w_px = float(np.median([info["bbox"][2] - info["bbox"][0] for info in cube_infos]))
    d_slot_init = dx_px / max(w_px, 1.0) * 1.05
    top_areas = [info["faces"]["+Z"]["area"] for info in cube_infos]
    front_areas = [info["faces"]["-Y"]["area"] for info in cube_infos]
    elev_init = math.atan2(float(np.median(top_areas)), max(float(np.median(front_areas)), 1.0))

    I_eye = np.eye(3, dtype=np.float64)

    def render_all_six(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f_px, px_scale, elev, tgt_z, d_slot, spec_k = params
        cam_dist = f_px / px_scale
        cam_y = -cam_dist * math.cos(elev)
        cam_z = cam_dist * math.sin(elev)
        cam = SelfCalibratedCamera(w, h, f_px, cam_y, cam_z, tgt_z)
        canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cmask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for s in range(6):
            wx = (s - 2.5) * d_slot
            cw = np.array([wx, 0.0, CUBE_HALF], dtype=np.float64)
            p2d = cam.project(cw[None, :])[0]
            lx0 = max(x0, int(p2d[0]) - 85)
            ly0 = max(y0, int(p2d[1]) - 85)
            lx1 = min(x1, int(p2d[0]) + 85)
            ly1 = min(y1, int(p2d[1]) + 85)
            if lx1 <= lx0 or ly1 <= ly0:
                continue
            p_sub, m_sub = render_unit_cube_patch(
                cam, light_dir, amb, diff, max(0.0, spec_k), edge_gray, cw, I_eye, (lx0, ly0, lx1, ly1)
            )
            dst_sl = (slice(ly0 - y0, ly1 - y0), slice(lx0 - x0, lx1 - x0))
            sel = m_sub > 0
            canvas[dst_sl][sel] = p_sub[sel]
            cmask[dst_sl][sel] = 255
        return canvas, cmask

    def loss_fn(params: np.ndarray) -> float:
        f_px, px_scale, elev, tgt_z, d_slot, spec_k = params
        if not (
            450.0 < f_px < 3500.0
            and 30.0 < px_scale < 200.0
            and 0.25 < elev < 1.35
            and 1.2 < d_slot < 3.5
            and -2.0 < tgt_z < 3.0
            and -5.0 <= spec_k <= 80.0
        ):
            return 1e6
        rend, _ = render_all_six(params)
        return float(np.mean(np.abs(rend.astype(np.float32) - obs_fg)))

    best_x = None
    best_loss = 1e18
    for f_try in (750.0, 1050.0, 1350.0, 1750.0):
        x_try = np.array([f_try, w_px * 0.85, elev_init, 0.5, d_slot_init, 20.0], dtype=np.float64)
        res = minimize(loss_fn, x_try, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-3})
        if res.fun < best_loss:
            best_loss = float(res.fun)
            best_x = res.x.copy()

    res = minimize(loss_fn, best_x, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-4})
    f_px, px_scale, elev, tgt_z, d_slot, spec_k = res.x
    cam_dist = f_px / px_scale
    spec_k = max(0.0, float(spec_k))
    cam_y = -cam_dist * math.cos(elev)
    cam_z = cam_dist * math.sin(elev)
    cam = SelfCalibratedCamera(w, h, f_px, cam_y, cam_z, tgt_z)

    _, rmask = render_all_six(res.x)
    obs_mask = obs_fg > 0
    iou = float(np.sum((rmask > 0) & obs_mask)) / max(1.0, float(np.sum((rmask > 0) | obs_mask)))

    # Refine Blinn-Phong lighting using self-calibrated camera view vectors
    obs_faces = []
    n_map = {
        "+Z": np.array([0.0, 0.0, 1.0]),
        "-Y": np.array([0.0, -1.0, 0.0]),
        "+X": np.array([1.0, 0.0, 0.0]),
        "-X": np.array([-1.0, 0.0, 0.0]),
    }
    for info in cube_infos:
        wx = (info["slot"] - 2.5) * d_slot
        cw = np.array([wx, 0.0, CUBE_HALF])
        for k, fa in info["faces"].items():
            n_w = n_map[k]
            vdir = cam.cam_pos - (cw + CUBE_HALF * n_w)
            vdir /= np.linalg.norm(vdir)
            obs_faces.append((n_w, vdir, fa["lum"]))

    def light_loss(lp: np.ndarray) -> float:
        a_, d_, sk_, lx_, ly_, lz_ = lp
        ln = math.sqrt(lx_ * lx_ + ly_ * ly_ + lz_ * lz_)
        if ln < 1e-6 or a_ < 20.0 or d_ < 20.0 or sk_ < 0.0 or sk_ > 90.0:
            return 1e6
        L_ = np.array([lx_ / ln, ly_ / ln, lz_ / ln])
        err = 0.0
        for n_w, vdir, y_obs in obs_faces:
            ndotl = max(0.0, float(np.dot(n_w, L_)))
            hv = L_ + vdir
            hv /= np.linalg.norm(hv)
            sp = max(0.0, float(np.dot(n_w, hv))) ** 24
            err += (a_ + d_ * ndotl + sk_ * sp - y_obs) ** 2
        return err

    l_res = minimize(
        light_loss,
        np.array([amb, diff, spec_k, light_dir[0], light_dir[1], light_dir[2]]),
        method="Nelder-Mead",
        options={"maxiter": 600},
    )
    a_ref, d_ref, sk_ref, lx_r, ly_r, lz_r = l_res.x
    L_ref = np.array([lx_r, ly_r, lz_r], dtype=np.float64)
    L_ref /= np.linalg.norm(L_ref)

    print(
        f"  Self-calibrated camera (unit-cube scale edge=1.0, resting silhouette IoU={iou:.4f}, L1={res.fun:.2f}):\n"
        f"    f_px={f_px:.1f}, cam_pos=(0, {cam_y:.3f}, {cam_z:.3f}), tgt_z={tgt_z:.3f}, d_slot={d_slot:.3f}\n"
        f"  Refined Blinn-Phong light: amb={a_ref:.1f}, diff={d_ref:.1f}, spec={sk_ref:.1f}, "
        f"L=[{L_ref[0]:+.3f}, {L_ref[1]:+.3f}, {L_ref[2]:+.3f}]"
    )
    return cam, float(d_slot), float(a_ref), float(d_ref), float(sk_ref), L_ref


def detect_cubes_with_labels(gray: np.ndarray, bg_med: float) -> tuple[list[tuple[float, float, int]], np.ndarray]:
    """Detect the 6 bright ivory cubes using threshold safely below the darkest shadowed face (amb ~ 75.5)."""
    mask = (gray > bg_med + 28.0).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    pts = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 1200:
            pts.append((float(centroids[i][0]), float(centroids[i][1]), i))
    return pts, labels


def derive_empirical_motion_profiles(
    cam: SelfCalibratedCamera,
    tracks_2d: np.ndarray,
    round_windows: list[tuple[int, int]],
    nf: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive non-parametric easing s_emp(u) and lift z_emp(u) purely from observed 2D trajectories.

    - s_emp(u): median normalized horizontal progress (x(u) - x(0)) / (x(1) - x(0)) across all
      slot-swapping cubes (replaces any hardcoded easing polynomial such as 3u^2 - 2u^3).
    - z_emp(u): median back-projected vertical lift z(u) - 0.5 across all static-slot cubes
      (replaces any hardcoded height profile such as h * sin(pi * u)).
    """
    u_grid = np.linspace(0.0, 1.0, 35)
    s_curves = []
    z_curves = []
    zs_lut = np.linspace(CUBE_HALF, CUBE_HALF + 1.5, 301)

    for fs, fe in round_windows:
        dur = fe - fs
        for c in range(6):
            dx = tracks_2d[fe, c, 0] - tracks_2d[fs, c, 0]
            if abs(dx) > 40.0:
                x0, x1 = tracks_2d[fs, c, 0], tracks_2d[fe, c, 0]
                s_curves.append([
                    (tracks_2d[min(nf - 1, fs + int(round(u * dur))), c, 0] - x0) / (x1 - x0)
                    for u in u_grid
                ])
            elif float(np.linalg.norm(tracks_2d[fe, c] - tracks_2d[fs, c])) < 3.0:
                p0 = cam.ray_intersect_z(tracks_2d[fs, c, 0], tracks_2d[fs, c, 1], CUBE_HALF)
                pts3 = np.column_stack([np.full_like(zs_lut, p0[0]), np.full_like(zs_lut, p0[1]), zs_lut])
                vs_proj = cam.project(pts3)[:, 1]
                z_curves.append([
                    float(zs_lut[int(np.argmin(np.abs(vs_proj - tracks_2d[min(nf - 1, fs + int(round(u * dur))), c, 1])))]) - CUBE_HALF
                    for u in u_grid
                ])

    assert len(s_curves) >= 16 and len(z_curves) >= 8, "Insufficient trajectories to derive empirical motion profiles."
    s_emp_grid = np.clip(np.median(s_curves, axis=0), 0.0, 1.0)
    s_emp_grid[0], s_emp_grid[-1] = 0.0, 1.0
    # Enforce monotonicity on the empirical progress profile
    s_emp_grid = np.maximum.accumulate(s_emp_grid)
    z_emp_grid = np.clip(np.median(z_curves, axis=0), 0.0, None)
    z_emp_grid[0], z_emp_grid[-1] = 0.0, 0.0

    print(
        f"  Derived non-parametric motion profiles purely from video "
        f"({len(s_curves)} swap tracks, {len(z_curves)} static-slot lift tracks):\n"
        f"    s_emp(u=[0.2, 0.5, 0.8]) = [{np.interp(0.2, u_grid, s_emp_grid):.3f}, "
        f"{np.interp(0.5, u_grid, s_emp_grid):.3f}, {np.interp(0.8, u_grid, s_emp_grid):.3f}]\n"
        f"    z_emp(u=[0.2, 0.5, 0.8]) = [{np.interp(0.2, u_grid, z_emp_grid):.3f}, "
        f"{np.interp(0.5, u_grid, z_emp_grid):.3f}, {np.interp(0.8, u_grid, z_emp_grid):.3f}] cube-edges"
    )
    return u_grid, s_emp_grid, z_emp_grid


def fibonacci_hemisphere(n: int) -> list[np.ndarray]:
    """Generate n quasi-uniform unit axes on the upper hemisphere (agnostic to world X/Y/Z axes)."""
    axes = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        z = (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = golden * i
        axes.append(np.array([r * math.cos(phi), r * math.sin(phi), z], dtype=np.float64))
    return axes


def main() -> None:
    t0 = time.time()
    print(
        f"Environment: Python {platform.python_version()} | "
        f"numpy {np.__version__} | scipy {scipy.__version__} | opencv {cv2.__version__}"
    )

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
    h, w = frames[0].shape[:2]
    grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) for fr in frames]
    bg_med = float(np.median(grays[0]))
    print(f"Loaded {VIDEO_PATH.name}: {w}x{h} @ {fps:.1f} fps, {nf} frames, bg_med={bg_med:.1f}")

    frame_diffs = np.array([float(np.mean(np.abs(grays[i] - grays[i - 1]))) for i in range(1, nf)])
    quiet_diff = float(np.percentile(frame_diffs, 15))

    # Stage 1: Automatically locate blank resting frame, segment resting faces, decode Frame 0 pips
    print("\n[Stage 1] Segmenting resting cubes & decoding Frame 0 pips (zero camera priors)...")
    blank_idx = find_blank_rest_frame(frames, grays, quiet_diff)
    print(f"  Located blank resting calibration frame at f={blank_idx} (t={blank_idx/fps:.2f}s)")
    cube_infos = segment_resting_cubes_and_faces(grays[blank_idx], bg_med)
    R_tracks = decode_initial_orientations(frames[0], cube_infos)

    # Stage 2: Self-calibrate lighting from the 4 orthogonal resting face luminances
    print("\n[Stage 2] Self-calibrating directional lighting from resting faces...")
    light_dir0, amb0, diff0, _, edge_gray = self_calibrate_lighting(cube_infos, grays[blank_idx])

    # Stage 3: Self-calibrate pinhole camera intrinsics & extrinsics in dimensionless unit-cube scale
    print("\n[Stage 3] Self-calibrating camera intrinsics & extrinsics from blank resting frame...")
    cam, d_slot, amb, diff, spec_k, light_dir = self_calibrate_camera(
        grays[blank_idx], bg_med, cube_infos, light_dir0, amb0, diff0, edge_gray
    )

    # Stage 4: Track 2D centroids + connected component IDs & derive empirical motion profiles
    print("\n[Stage 4] Tracking 6 cubes & deriving empirical motion profiles directly from video...")
    tracks_2d = np.zeros((nf, 6, 2), dtype=np.float64)
    frame_labels: list[np.ndarray] = []
    frame_cids = np.zeros((nf, 6), dtype=np.int32)
    for f in range(nf):
        pts_full, labels = detect_cubes_with_labels(grays[f], bg_med)
        assert len(pts_full) == 6, f"Frame {f}: expected 6 cubes, found {len(pts_full)}"
        if f == 0:
            pts_sorted = sorted(pts_full, key=lambda p: p[0])
            tracks_2d[0] = np.array([(p[0], p[1]) for p in pts_sorted])
            frame_cids[0] = [p[2] for p in pts_sorted]
        else:
            pts = np.array([(p[0], p[1]) for p in pts_full])
            pred = tracks_2d[f - 1] if f == 1 else (2.0 * tracks_2d[f - 1] - tracks_2d[f - 2])
            ri, ci = linear_sum_assignment(np.linalg.norm(pred[:, None, :] - pts[None, :, :], axis=2))
            for r, c in zip(ri, ci):
                tracks_2d[f, r] = pts[c]
                frame_cids[f, r] = pts_full[c][2]
        frame_labels.append(labels)

    active = frame_diffs > (quiet_diff + 0.6)
    round_windows = []
    i = blank_idx + 1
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
    print(f"  Detected {len(round_windows)} active tumbling rounds from frame-difference energy.")
    u_grid, s_emp_grid, z_emp_grid = derive_empirical_motion_profiles(cam, tracks_2d, round_windows, nf)

    # Stage 5: Unconstrained continuous 3D SO(3) trajectory optimization (ZERO templates, ZERO parametric curves!)
    print("\n[Stage 5] Optimizing continuous 3D rotation vectors omega in R^3 (world-axis-agnostic Fibonacci seeds + Nelder-Mead)...")
    fib_axes = fibonacci_hemisphere(40)
    coarse_omegas = [ax * ang for ax in fib_axes for ang in (-math.pi, -math.pi * 0.52, math.pi * 0.52, math.pi)]
    sample_us = [0.16, 0.28, 0.39, 0.50, 0.61, 0.72, 0.84]
    snap_angles: list[float] = []
    margins: list[float] = []
    best_losses: list[float] = []

    for r_idx, (fs, fe) in enumerate(round_windows):
        dur_f = fe - fs
        for c in range(6):
            obs_samples = []
            for u in sample_us:
                fi = min(nf - 1, fs + int(round(u * dur_f)))
                se = float(np.interp(u, u_grid, s_emp_grid))
                wz = CUBE_HALF + float(np.interp(u, u_grid, z_emp_grid))
                px, py = tracks_2d[fi, c]
                cw = cam.ray_intersect_z(px, py, wz)
                x0, y0 = max(0, int(px) - 64), max(0, int(py) - 64)
                x1, y1 = min(w, int(px) + 64), min(h, int(py) + 64)

                # Isolate ONLY cube c's connected component (dilated 2 px to include its bevel border)
                cid = int(frame_cids[fi, c])
                cmask = (frame_labels[fi][y0:y1, x0:x1] == cid).astype(np.uint8) * 255
                cmask_dil = cv2.dilate(cmask, np.ones((5, 5), np.uint8)) > 0
                ys_c, xs_c = np.where(cmask > 0)
                tcx = 0.5 * (float(xs_c.min()) + float(xs_c.max()))
                tcy = 0.5 * (float(ys_c.min()) + float(ys_c.max()))
                obs = grays[fi][y0:y1, x0:x1]
                bg_obs = np.where(cmask_dil, obs, 0.0).astype(np.float32)
                bg_obs_blur = cv2.GaussianBlur(bg_obs, (5, 5), 1.0)
                obs_samples.append((se, cw, (x0, y0, x1, y1), (tcx, tcy), bg_obs, bg_obs_blur))

            R_start = R_tracks[c]

            def eval_omega_blur(omega: np.ndarray) -> float:
                nw = float(np.linalg.norm(omega))
                if nw > 3.55:
                    return 1e5 + nw * 100.0
                err = 0.0
                for se, cw, box, tc, _, bb in obs_samples:
                    R_hyp = rodrigues_vec(omega * se) @ R_start
                    rend, _ = render_unit_cube_patch(
                        cam, light_dir, amb, diff, spec_k, edge_gray, cw, R_hyp, box, align_center=tc
                    )
                    err += float(np.mean(np.abs(cv2.GaussianBlur(rend.astype(np.float32), (5, 5), 1.0) - bb)))
                return err / len(obs_samples)

            def eval_omega_sharp(omega: np.ndarray) -> float:
                nw = float(np.linalg.norm(omega))
                if nw > 3.55:
                    return 1e5 + nw * 100.0
                err = 0.0
                for se, cw, box, tc, bo, _ in obs_samples:
                    R_hyp = rodrigues_vec(omega * se) @ R_start
                    rend, _ = render_unit_cube_patch(
                        cam, light_dir, amb, diff, spec_k, edge_gray, cw, R_hyp, box, align_center=tc
                    )
                    err += float(np.mean(np.abs(rend.astype(np.float32) - bo)))
                return err / len(obs_samples)

            scored = sorted([(eval_omega_blur(w0), w0) for w0 in coarse_omegas], key=lambda item: item[0])
            seeds = []
            for _, w0 in scored:
                if all(float(np.linalg.norm(w0 - s0)) > 0.55 for s0 in seeds):
                    seeds.append(w0)
                if len(seeds) >= 4:
                    break

            refined = []
            for w_seed in seeds:
                res1 = minimize(
                    eval_omega_blur,
                    w_seed,
                    method="Nelder-Mead",
                    options={"maxiter": 140, "xatol": 0.004, "fatol": 0.01},
                )
                res2 = minimize(
                    eval_omega_sharp,
                    res1.x,
                    method="Nelder-Mead",
                    options={"maxiter": 60, "xatol": 0.002, "fatol": 0.01},
                )
                Q_cand, geo = snap_to_octahedral(rodrigues_vec(res2.x) @ R_start)
                refined.append((float(res2.fun), res2.x.copy(), Q_cand, geo))

            refined.sort(key=lambda item: item[0])
            best_loss, _, R_snapped, geo_deg = refined[0]
            other_losses = [item[0] for item in refined[1:] if float(np.trace(item[2].T @ R_snapped)) < 2.5]
            margin = (min(other_losses) / max(best_loss, 1e-6)) if other_losses else 99.0
            snap_angles.append(geo_deg)
            margins.append(margin)
            best_losses.append(best_loss)
            R_tracks[c] = R_snapped

        print(
            f"  Round {r_idx+1:2d}/{len(round_windows)} solved | "
            f"max snap residual = {max(snap_angles[-6:]):5.2f} deg | "
            f"min 2nd-best margin = {min(margins[-6:]):.2f}x"
        )

    print(
        f"\nContinuous SO(3) convergence across all {len(snap_angles)} cube-rounds:\n"
        f"  sharp L1 loss:          median={float(np.median(best_losses)):.2f}, max={max(best_losses):.2f}\n"
        f"  geodesic snap residual: median={float(np.median(snap_angles)):.2f} deg, "
        f"p95={float(np.percentile(snap_angles, 95)):.2f} deg, max={max(snap_angles):.2f} deg (<< 45 deg)\n"
        f"  2nd-best O-state ratio: min={min(margins):.2f}x, median={float(np.median(margins)):.2f}x"
    )

    # Stage 6: Read final slot ordering (left-to-right at last frame) and (top, front) faces
    final_order = sorted(range(6), key=lambda c: tracks_2d[-1, c, 0])
    final_slots = {}
    for s, c in enumerate(final_order):
        tf, ff = read_top_front(R_tracks[c])
        final_slots[f"slot_{s+1}"] = {"top": tf, "front": ff}
    pred = {"final_slots": final_slots}
    print(f"\nZero-prior blind solver prediction ({time.time() - t0:.1f}s):", pred)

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
        assert rfile.read_text().strip() == "1", "Zero-prior blind SO(3) solver did NOT pass!"
        print("ZERO-PRIOR BLIND 3D SO(3) SOLVABILITY PROOF PASSED (reward=1)!")


if __name__ == "__main__":
    main()
