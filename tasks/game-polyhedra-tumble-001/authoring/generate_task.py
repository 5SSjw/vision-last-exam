#!/usr/bin/env python3
"""Generate game-polyhedra-tumble-001: 6 blank 3D cubes undergoing continuous, pause-free non-Abelian SO(3) tumbling."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
GT_PATH = TASK_DIR / "tests" / "gt.json"
SOLVE_PATH = TASK_DIR / "solution" / "solve.sh"

W, H = 960, 540
FPS = 24
DURATION = 18.0
N_FRAMES = int(FPS * DURATION)
SHUTTER_SUBFRAMES = 5
SHUTTER_FRAC = 0.55  # Realistic 198-degree cinema shutter exposure blur

# Camera parameters (standard right-handed world: +X right/east, +Y away/north, -Y front/south toward viewer, +Z up)
CAM_POS = np.array([0.0, -9.8, 15.2], dtype=np.float64)
CAM_TARGET = np.array([0.0, 0.0, 0.5], dtype=np.float64)
FOCAL_PX = 1280.0
CX, CY = W / 2.0, H / 2.0

_fwd = CAM_TARGET - CAM_POS
_fwd /= np.linalg.norm(_fwd)
_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_down = np.cross(_fwd, _right)
_down /= np.linalg.norm(_down)
_right = np.cross(_down, _fwd)
_right /= np.linalg.norm(_right)
R_CAM = np.vstack([_right, _down, _fwd])

SLOT_WX = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0], dtype=np.float64)
CUBE_HALF = 0.52

FACE_NORMALS = {
    1: np.array([0.0, 0.0, 1.0]),   # +z top
    6: np.array([0.0, 0.0, -1.0]),  # -z bottom
    2: np.array([0.0, -1.0, 0.0]),  # -y front (south, toward viewer)
    5: np.array([0.0, 1.0, 0.0]),   # +y back (north, away from viewer)
    3: np.array([1.0, 0.0, 0.0]),   # +x right (east)
    4: np.array([-1.0, 0.0, 0.0]),  # -x left (west)
}

FACE_DEFS = [
    (1, np.array([0, 0, 1.0]),  np.array([1, 0, 0.0]),  np.array([0, -1, 0.0])),
    (6, np.array([0, 0, -1.0]), np.array([1, 0, 0.0]),  np.array([0, 1, 0.0])),
    (2, np.array([0, -1, 0.0]), np.array([1, 0, 0.0]),  np.array([0, 0, -1.0])),
    (5, np.array([0, 1, 0.0]),  np.array([-1, 0, 0.0]), np.array([0, 0, -1.0])),
    (3, np.array([1, 0, 0.0]),  np.array([0, 1, 0.0]),  np.array([0, 0, -1.0])),
    (4, np.array([-1, 0, 0.0]), np.array([0, -1, 0.0]), np.array([0, 0, -1.0])),
]

PIP_LAYOUTS = {
    1: [(0.0, 0.0)],
    2: [(-0.46, -0.46), (0.46, 0.46)],
    3: [(-0.48, -0.48), (0.0, 0.0), (0.48, 0.48)],
    4: [(-0.46, -0.46), (0.46, -0.46), (-0.46, 0.46), (0.46, 0.46)],
    5: [(-0.48, -0.48), (0.48, -0.48), (0.0, 0.0), (-0.48, 0.48), (0.48, 0.48)],
    6: [(-0.48, -0.50), (0.48, -0.50), (-0.48, 0.0), (0.48, 0.0), (-0.48, 0.50), (0.48, 0.50)],
}

# Upper-front-left directional light: distinct shading on +Z (top), -X (left), -Y (front), +X (right shadowed)
LIGHT_DIR = np.array([-0.54, -0.24, 0.81], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return 3.0 * x * x - 2.0 * x * x * x


def rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    nrm = float(np.linalg.norm(a))
    if nrm < 1e-10 or abs(angle_rad) < 1e-10:
        return np.eye(3, dtype=np.float64)
    a = a / nrm
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def rot_log(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis-angle logarithm of R in SO(3)."""
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-7:
        return np.array([1.0, 0.0, 0.0]), 0.0
    if abs(ang - math.pi) < 1e-4:
        # Extract eigenvector for eigenvalue +1
        vals, vecs = np.linalg.eigh(R + R.T)
        ax = vecs[:, int(np.argmax(vals))]
        return ax / np.linalg.norm(ax), ang
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / (2.0 * math.sin(ang))
    return ax / np.linalg.norm(ax), ang


def all_octahedral_rotations() -> list[np.ndarray]:
    rots = []
    axes = [
        np.array([1, 0, 0.0]), np.array([-1, 0, 0.0]),
        np.array([0, 1, 0.0]), np.array([0, -1, 0.0]),
        np.array([0, 0, 1.0]), np.array([0, 0, -1.0]),
    ]
    for x in axes:
        for y in axes:
            if abs(np.dot(x, y)) < 0.5:
                rots.append(np.column_stack([x, y, np.cross(x, y)]))
    assert len(rots) == 24
    return rots


def read_top_front(R: np.ndarray) -> tuple[int, int]:
    top_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0, 0, 1])))
    front_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0, -1, 0])))
    return top_f, front_f


def project_pts(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pc = (pts_w - CAM_POS) @ R_CAM.T
    z = np.maximum(pc[:, 2], 0.1)
    u = CX + FOCAL_PX * (pc[:, 0] / z)
    v = CY + FOCAL_PX * (pc[:, 1] / z)
    return np.column_stack([u, v]), z


def make_background(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rv = np.hypot((xx - W / 2) / (W * 0.7), (yy - H / 2) / (H * 0.7))
    vig = np.clip(1.0 - 0.35 * rv**2, 0.55, 1.0)
    grain = rng.normal(0.0, 2.2, size=(H, W, 1)).astype(np.float32)
    bg = np.zeros((H, W, 3), dtype=np.float32)
    bg[..., 0] = 64.0 * vig
    bg[..., 1] = 44.0 * vig
    bg[..., 2] = 32.0 * vig
    img = np.clip(bg + grain, 0, 255).astype(np.uint8)
    for sx in SLOT_WX:
        ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ring_w = np.column_stack([sx + 0.72 * np.cos(ang), 0.72 * np.sin(ang), np.zeros_like(ang)])
        pts2d, _ = project_pts(ring_w)
        cv2.polylines(img, [np.round(pts2d).astype(np.int32)], True, (86, 66, 52), 1, cv2.LINE_AA)
    return img


def render_cube(
    frame: np.ndarray,
    center_w: np.ndarray,
    R: np.ndarray,
    pip_alpha: float = 0.0,
) -> None:
    corners_local = np.array(
        [[sx, sy, sz] for sx in (-CUBE_HALF, CUBE_HALF) for sy in (-CUBE_HALF, CUBE_HALF) for sz in (-CUBE_HALF, CUBE_HALF)],
        dtype=np.float64,
    )
    corners_w = corners_local @ R.T + center_w
    t_sh = corners_w[:, 2] / LIGHT_DIR[2]
    sh_w = corners_w - t_sh[:, None] * LIGHT_DIR[None, :]
    sh_w[:, 2] = 0.0
    sh_2d, _ = project_pts(sh_w)
    hull = cv2.convexHull(np.round(sh_2d).astype(np.int32))
    sh_overlay = frame.copy()
    cv2.fillConvexPoly(sh_overlay, hull, (16, 12, 10), cv2.LINE_AA)
    sh_str = float(np.clip(0.45 - 0.14 * max(0.0, center_w[2] - CUBE_HALF), 0.18, 0.45))
    cv2.addWeighted(sh_overlay, sh_str, frame, 1.0 - sh_str, 0.0, frame)

    faces_to_draw = []
    for fnum, n_loc, u_loc, v_loc in FACE_DEFS:
        n_w = R @ n_loc
        fc_w = center_w + CUBE_HALF * n_w
        view_vec = CAM_POS - fc_w
        if float(np.dot(n_w, view_vec)) <= 0.0:
            continue
        u_w = R @ u_loc
        v_w = R @ v_loc
        quad_w = np.array([
            fc_w + CUBE_HALF * (-u_w - v_w),
            fc_w + CUBE_HALF * (u_w - v_w),
            fc_w + CUBE_HALF * (u_w + v_w),
            fc_w + CUBE_HALF * (-u_w + v_w),
        ])
        quad_2d, zc = project_pts(quad_w)
        depth = float(np.mean(zc))
        ndotl = max(0.0, float(np.dot(n_w, LIGHT_DIR)))
        vdir = view_vec / np.linalg.norm(view_vec)
        hvec = LIGHT_DIR + vdir
        hvec /= np.linalg.norm(hvec)
        spec = max(0.0, float(np.dot(n_w, hvec))) ** 24
        lum = 0.34 + 0.62 * ndotl + 0.16 * spec
        col = (
            int(np.clip(208.0 * lum, 0, 255)),
            int(np.clip(226.0 * lum, 0, 255)),
            int(np.clip(238.0 * lum, 0, 255)),
        )
        faces_to_draw.append((depth, fnum, fc_w, u_w, v_w, quad_2d, col))

    faces_to_draw.sort(key=lambda item: -item[0])
    for _, fnum, fc_w, u_w, v_w, quad_2d, col in faces_to_draw:
        pts_i = np.round(quad_2d).astype(np.int32)
        cv2.fillConvexPoly(frame, pts_i, col, cv2.LINE_AA)
        # Realistic smooth ivory faces (no artificial dark outline; only natural face-to-face shading contrast)

        if pip_alpha > 0.01:
            pip_layer = frame.copy()
            for pu, pv in PIP_LAYOUTS[fnum]:
                ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                pr = 0.115
                ring = np.array([
                    fc_w + CUBE_HALF * ((pu + pr * math.cos(a)) * u_w + (pv + pr * math.sin(a)) * v_w)
                    for a in ang
                ])
                p2d, _ = project_pts(ring)
                cv2.fillConvexPoly(pip_layer, np.round(p2d).astype(np.int32), (24, 152, 232), cv2.LINE_AA)
            cv2.addWeighted(pip_layer, pip_alpha, frame, 1.0 - pip_alpha, 0.0, frame)


def random_unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261229)
    O_rots = all_octahedral_rotations()

    init_idx = rng.choice(len(O_rots), size=6, replace=False)
    init_R = [O_rots[i].copy() for i in init_idx]

    # Continuous, PAUSE-FREE non-Abelian 3D tumbling from t = 1.65 s to t = 17.15 s (15.50 s non-stop!)
    # 24 variable-duration swap segments with ZERO resting pauses between segments and
    # arbitrary tilted intermediate 3D poses (cubes NEVER settle flat until t = 17.15 s!).
    n_segs = 24
    t_motion_start = 1.65
    t_motion_end = 17.15
    raw_durs = rng.uniform(0.50, 0.78, size=n_segs)
    seg_durs = raw_durs * ((t_motion_end - t_motion_start) / float(np.sum(raw_durs)))
    seg_starts = np.concatenate([[t_motion_start], t_motion_start + np.cumsum(seg_durs[:-1])])
    seg_ends = t_motion_start + np.cumsum(seg_durs)

    # 1. Build collision-free continuous 3D slot-swapping schedule across the 18 segments
    slot_to_cube = list(range(6))
    pos_segs = []
    for r in range(n_segs):
        chosen_moves = None
        for _ in range(300):
            slots = [int(x) for x in rng.permutation(6)]
            p1 = (slots[0], slots[1])
            p2 = (slots[2], slots[3])
            statics = [slots[4], slots[5]]
            a1 = float(rng.choice([-1.58, 1.58]))
            a2 = float(-a1)
            ts = np.linspace(0, 1, 29)
            se = 3 * ts**2 - 2 * ts**3
            su = np.sin(np.pi * ts)
            cand_moves = [
                (slot_to_cube[p1[0]], p1[0], p1[1], a1),
                (slot_to_cube[p1[1]], p1[1], p1[0], -a1),
                (slot_to_cube[p2[0]], p2[0], p2[1], a2 * 0.88),
                (slot_to_cube[p2[1]], p2[1], p2[0], -a2 * 0.88),
            ]
            xs = [(1 - se) * SLOT_WX[a] + se * SLOT_WX[b] for _, a, b, _ in cand_moves] + [np.full_like(ts, SLOT_WX[s]) for s in statics]
            ys = [arc * su for _, _, _, arc in cand_moves] + [np.zeros_like(ts) for _ in statics]
            zs_chk = np.full_like(ts, CUBE_HALF + 0.55)
            p2ds = [project_pts(np.column_stack([xs[k], ys[k], zs_chk]))[0] for k in range(6)]
            ok_clear = True
            for i in range(6):
                for j in range(i + 1, 6):
                    if float(np.min(np.hypot(xs[i] - xs[j], ys[i] - ys[j]))) < 1.80:
                        ok_clear = False
                        break
                    if float(np.min(np.linalg.norm(p2ds[i] - p2ds[j], axis=1))) < 128.0:
                        ok_clear = False
                        break
                if not ok_clear:
                    break
            if ok_clear:
                chosen_moves = (cand_moves, p1, p2)
                break
        assert chosen_moves is not None
        open_moves, p1, p2 = chosen_moves
        cube_slot_start = [0] * 6
        for s, c in enumerate(slot_to_cube):
            cube_slot_start[c] = s
        slot_to_cube[p1[0]], slot_to_cube[p1[1]] = slot_to_cube[p1[1]], slot_to_cube[p1[0]]
        slot_to_cube[p2[0]], slot_to_cube[p2[1]] = slot_to_cube[p2[1]], slot_to_cube[p2[0]]
        pos_segs.append({
            "t0": float(seg_starts[r]),
            "t1": float(seg_ends[r]),
            "cube_slot_start": cube_slot_start,
            "open_moves": open_moves,
        })

    final_cube_slot = [0] * 6
    for s, c in enumerate(slot_to_cube):
        final_cube_slot[c] = s

    # 2. Build INDEPENDENT, ASYNCHRONOUS, CONTINUOUS SO(3) rotation trajectories for each of the 6 cubes!
    # Each cube has its own random asynchronous knot times (zero synchronized pauses!),
    # arbitrary tilted intermediate poses in SO(3) (NOT axis-aligned octahedral states!),
    # and continuous angular velocity through knots, landing smoothly on an exact O-element only at t_motion_end.
    cube_rot_trajs = []
    final_R = []
    for c in range(6):
        # 28..33 independent random rotational knots per cube (asynchronous across cubes!)
        n_k = int(rng.integers(28, 34))
        dt_raw = rng.uniform(0.38, 0.62, size=n_k)
        dt_k = dt_raw * ((t_motion_end - t_motion_start) / float(np.sum(dt_raw)))
        t_knots = np.concatenate([[t_motion_start], t_motion_start + np.cumsum(dt_k)])
        t_knots[-1] = t_motion_end

        # Build continuous sequence of arbitrary 3D rotations (every intermediate pose is a generic non-octahedral SO(3) pose!)
        R_knots = [init_R[c].copy()]
        seg_axes = []
        seg_angs = []
        for k in range(n_k - 1):
            ax = random_unit_vec(rng)
            # 125..178 deg continuous rotation per ~0.5s knot (~240-360 deg/s = ~15-27 deg/frame peak!)
            ang = float(rng.uniform(math.radians(125.0), math.radians(178.0)))
            R_next = rodrigues(ax, ang) @ R_knots[-1]
            R_knots.append(R_next)
            seg_axes.append(ax)
            seg_angs.append(ang)

        # Final segment lands smoothly on a random target octahedral orientation in O (at least 60 deg away from R_knots[-1])
        cands_O = []
        for Q in O_rots:
            dR = Q @ R_knots[-1].T
            ax, ang = rot_log(dR)
            if math.radians(65.0) <= ang <= math.radians(165.0):
                cands_O.append((Q, ax, ang))
        Q_end, ax_end, ang_end = cands_O[int(rng.integers(0, len(cands_O)))]
        R_knots.append(Q_end.copy())
        seg_axes.append(ax_end)
        seg_angs.append(ang_end)
        final_R.append(Q_end.copy())

        # Independent continuous mid-air lift harmonics (cubes stay airborne continuously from t_motion_start..t_motion_end!)
        z_freq = float(rng.uniform(1.6, 2.7))
        z_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        z_amp = float(rng.uniform(0.14, 0.24))
        z_base = float(rng.uniform(0.46, 0.62))

        cube_rot_trajs.append({
            "t_knots": t_knots,
            "R_knots": R_knots,
            "axes": seg_axes,
            "angs": seg_angs,
            "z_freq": z_freq,
            "z_phase": z_phase,
            "z_amp": z_amp,
            "z_base": z_base,
        })

    def eval_cube_rot(c: int, t: float) -> np.ndarray:
        tr = cube_rot_trajs[c]
        if t <= t_motion_start:
            return tr["R_knots"][0]
        if t >= t_motion_end:
            return tr["R_knots"][-1]
        tk = tr["t_knots"]
        idx = int(np.searchsorted(tk, t, side="right")) - 1
        idx = max(0, min(len(tr["axes"]) - 1, idx))
        u = float(np.clip((t - tk[idx]) / max(1e-9, tk[idx + 1] - tk[idx]), 0.0, 1.0))
        # Blend smoothstep with linear (0.55 linear + 0.45 smoothstep) so cube NEVER pauses at intermediate knots!
        if idx == 0:
            s = smoothstep(u)
        elif idx == len(tr["axes"]) - 1:
            s = smoothstep(u)
        else:
            s = 0.65 * u + 0.35 * smoothstep(u)
        return rodrigues(tr["axes"][idx], tr["angs"][idx] * s) @ tr["R_knots"][idx]

    def eval_cube_z(c: int, t: float) -> float:
        if t <= t_motion_start or t >= t_motion_end:
            return CUBE_HALF
        tr = cube_rot_trajs[c]
        # Smooth takeoff in first 0.40s and smooth touchdown in last 0.40s; continuously airborne in between!
        env = smoothstep((t - t_motion_start) / 0.40) * smoothstep((t_motion_end - t) / 0.40)
        return CUBE_HALF + env * (tr["z_base"] + tr["z_amp"] * math.sin(tr["z_freq"] * (t - t_motion_start) + tr["z_phase"]))

    bg = make_background(rng)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4 = ASSETS_DIR / "input.mp4"

    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(FPS),
        "-i", "-",
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        "-map_metadata", "-1", "-fflags", "+bitexact",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    def render_at_time(t: float) -> np.ndarray:
        frame = bg.copy()
        if t <= 1.15:
            pip_alpha = 1.0
        elif t < 1.35:
            pip_alpha = (1.35 - t) / 0.20
        else:
            pip_alpha = 0.0

        cube_poses = []
        if t < t_motion_start:
            for c in range(6):
                cube_poses.append((np.array([SLOT_WX[c], 0.0, CUBE_HALF]), init_R[c]))
        elif t >= t_motion_end:
            for c in range(6):
                cube_poses.append((np.array([SLOT_WX[final_cube_slot[c]], 0.0, CUBE_HALF]), final_R[c]))
        else:
            # Find active slot-swap segment
            seg = pos_segs[-1]
            for ps in pos_segs:
                if ps["t0"] <= t < ps["t1"]:
                    seg = ps
                    break
            u = float(np.clip((t - seg["t0"]) / max(1e-9, seg["t1"] - seg["t0"]), 0.0, 1.0))
            se_pos = smoothstep(u)
            su_pos = math.sin(math.pi * u)
            move_by_cube = {c: (a, dst, arc) for c, a, dst, arc in seg["open_moves"]}
            for c in range(6):
                if c in move_by_cube:
                    a, dst, arc = move_by_cube[c]
                    wx = (1.0 - se_pos) * SLOT_WX[a] + se_pos * SLOT_WX[dst]
                    wy = arc * su_pos
                else:
                    wx = SLOT_WX[seg["cube_slot_start"][c]]
                    wy = 0.0
                wz = eval_cube_z(c, t)
                R_now = eval_cube_rot(c, t)
                cube_poses.append((np.array([wx, wy, wz]), R_now))

        cube_poses.sort(key=lambda item: -float(np.linalg.norm(item[0] - CAM_POS)))
        for cw, Rw in cube_poses:
            render_cube(frame, cw, Rw, pip_alpha=pip_alpha)
        return frame

    sub_offs = np.linspace(-0.5 * SHUTTER_FRAC / FPS, 0.5 * SHUTTER_FRAC / FPS, SHUTTER_SUBFRAMES)
    for f in range(N_FRAMES):
        t_center = f / FPS
        if t_center < t_motion_start - 0.05 or t_center > t_motion_end + 0.05:
            frame = render_at_time(t_center)
        else:
            acc = np.zeros((H, W, 3), dtype=np.float32)
            for dt in sub_offs:
                acc += render_at_time(max(0.0, t_center + float(dt))).astype(np.float32)
            frame = np.clip(np.round(acc / SHUTTER_SUBFRAMES), 0, 255).astype(np.uint8)
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {stderr}")

    final_slots = {}
    init_slots = {}
    for s in range(6):
        t0, f0 = read_top_front(init_R[s])
        init_slots[f"slot_{s+1}"] = {"top": t0, "front": f0}
        c_end = slot_to_cube[s]
        tf, ff = read_top_front(final_R[c_end])
        final_slots[f"slot_{s+1}"] = {"top": tf, "front": ff}

    gt_payload = {
        "task": "vle/game-polyhedra-tumble-001",
        "initial_slots": init_slots,
        "final_slots": final_slots,
        "continuous_pause_free_motion": True,
        "num_swap_segments": n_segs,
        "rotational_knots_per_cube": [len(tr["axes"]) for tr in cube_rot_trajs],
    }
    GT_PATH.write_text(json.dumps(gt_payload, indent=2) + "\n", encoding="utf-8")

    oracle_json = json.dumps({"final_slots": final_slots}, indent=2)
    solve_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'workspace="${VLE_WORKSPACE_DIR:-/workspace}"\n'
        'mkdir -p "$workspace"\n'
        'cat <<\'EOF\' > "$workspace/answer.json"\n'
        f"{oracle_json}\n"
        "EOF\n"
    )
    SOLVE_PATH.write_text(solve_sh, encoding="utf-8", newline="\n")
    SOLVE_PATH.chmod(0o755)
    print(f"Generated {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)")
    print("Continuous pause-free knots per cube:", [len(tr["axes"]) for tr in cube_rot_trajs])
    print("Initial:", init_slots)
    print("Final:  ", final_slots)


if __name__ == "__main__":
    main()
