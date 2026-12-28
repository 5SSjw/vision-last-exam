#!/usr/bin/env python3
"""Generate game-polyhedra-tumble-001: 6 blank 3D cubes undergoing non-Abelian SO(3) tumbling + slot swaps."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
GT_PATH = TASK_DIR / "tests" / "gt.json"
SOLVE_PATH = TASK_DIR / "solution" / "solve.sh"

W, H = 960, 540
FPS = 60
DURATION = 14.0
N_FRAMES = int(FPS * DURATION)

# Camera parameters (standard right-handed world: +X right/east, +Y away/north, -Y front/south toward viewer, +Z up)
CAM_POS = np.array([0.0, -9.8, 15.2], dtype=np.float64)
CAM_TARGET = np.array([0.0, 0.0, 0.5], dtype=np.float64)
FOCAL_PX = 1280.0
CX, CY = W / 2.0, H / 2.0

# Build right-handed OpenCV camera basis (R_cam: world -> camera, +x right, +y down, +z forward)
_fwd = CAM_TARGET - CAM_POS
_fwd /= np.linalg.norm(_fwd)
_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_down = np.cross(_fwd, _right)
_down /= np.linalg.norm(_down)
_right = np.cross(_down, _fwd)
_right /= np.linalg.norm(_right)
R_CAM = np.vstack([_right, _down, _fwd])  # 3x3, det = +1, world +Z projects UP (-v), world -Y projects DOWN (+v)

SLOT_WX = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0], dtype=np.float64)
CUBE_HALF = 0.52

# Standard right-handed Western die face normals in local frame when R = I
# (1, 2, 3) are counterclockwise around their shared corner: n_2 x n_3 = (-Y) x (+X) = +Z = n_1
FACE_NORMALS = {
    1: np.array([0.0, 0.0, 1.0]),   # +z top
    6: np.array([0.0, 0.0, -1.0]),  # -z bottom
    2: np.array([0.0, -1.0, 0.0]),  # -y front (south, toward viewer)
    5: np.array([0.0, 1.0, 0.0]),   # +y back (north, away from viewer)
    3: np.array([1.0, 0.0, 0.0]),   # +x right (east)
    4: np.array([-1.0, 0.0, 0.0]),  # -x left (west)
}

# Local 2D (u, v) tangent basis for each face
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

# Upper-front-left directional light: illuminates +Z (top), -Y (front), and -X (left); shadows +X (right)
LIGHT_DIR = np.array([-0.42, -0.35, 0.84], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def all_octahedral_rotations() -> list[np.ndarray]:
    """Generate all 24 proper cube rotations in O subset SO(3)."""
    rots = []
    axes = [np.array([1, 0, 0.0]), np.array([-1, 0, 0.0]), np.array([0, 1, 0.0]),
            np.array([0, -1, 0.0]), np.array([0, 0, 1.0]), np.array([0, 0, -1.0])]
    for x in axes:
        for y in axes:
            if abs(np.dot(x, y)) < 0.5:
                z = np.cross(x, y)
                R = np.column_stack([x, y, z])
                rots.append(R)
    assert len(rots) == 24
    return rots


def read_top_front(R: np.ndarray) -> tuple[int, int]:
    """Given world-from-local rotation R, return (top_face (+Z), front_face (-Y))."""
    top_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0, 0, 1])))
    front_f = max(FACE_NORMALS, key=lambda f: float(np.dot(R @ FACE_NORMALS[f], [0, -1, 0])))
    return top_f, front_f


def project_pts(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project Nx3 world points to Nx2 image pixels and depth z_cam."""
    pc = (pts_w - CAM_POS) @ R_CAM.T
    z = np.maximum(pc[:, 2], 0.1)
    u = CX + FOCAL_PX * (pc[:, 0] / z)
    v = CY + FOCAL_PX * (pc[:, 1] / z)
    return np.column_stack([u, v]), z


def make_background(rng: np.random.Generator) -> np.ndarray:
    """Create dark slate-navy felt table with subtle perspective slot rings."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rv = np.hypot((xx - W / 2) / (W * 0.7), (yy - H / 2) / (H * 0.7))
    vig = np.clip(1.0 - 0.35 * rv**2, 0.55, 1.0)
    grain = rng.normal(0.0, 2.2, size=(H, W, 1)).astype(np.float32)
    bg = np.zeros((H, W, 3), dtype=np.float32)
    # BGR dark slate navy felt
    bg[..., 0] = 64.0 * vig
    bg[..., 1] = 44.0 * vig
    bg[..., 2] = 32.0 * vig
    img = np.clip(bg + grain, 0, 255).astype(np.uint8)
    # Project subtle table grid markers for the 6 resting slots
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
    """Render a shaded 3D ivory cube with soft table shadow, beveled edges, and optional gold laser pips."""
    # 1. Soft projected shadow on table z = 0
    corners_local = np.array(
        [[sx, sy, sz] for sx in (-CUBE_HALF, CUBE_HALF) for sy in (-CUBE_HALF, CUBE_HALF) for sz in (-CUBE_HALF, CUBE_HALF)],
        dtype=np.float64,
    )
    corners_w = corners_local @ R.T + center_w
    # Project along -LIGHT_DIR onto z=0
    t_sh = corners_w[:, 2] / LIGHT_DIR[2]
    sh_w = corners_w - t_sh[:, None] * LIGHT_DIR[None, :]
    sh_w[:, 2] = 0.0
    sh_2d, _ = project_pts(sh_w)
    hull = cv2.convexHull(np.round(sh_2d).astype(np.int32))
    sh_overlay = frame.copy()
    cv2.fillConvexPoly(sh_overlay, hull, (16, 12, 10), cv2.LINE_AA)
    sh_str = float(np.clip(0.45 - 0.14 * max(0.0, center_w[2] - CUBE_HALF), 0.18, 0.45))
    cv2.addWeighted(sh_overlay, sh_str, frame, 1.0 - sh_str, 0.0, frame)

    # 2. Painter's algorithm for the 6 faces (backface cull by view vector)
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
        # Lambertian + ambient + subtle specular ivory shading
        ndotl = max(0.0, float(np.dot(n_w, LIGHT_DIR)))
        vdir = view_vec / np.linalg.norm(view_vec)
        hvec = LIGHT_DIR + vdir
        hvec /= np.linalg.norm(hvec)
        spec = max(0.0, float(np.dot(n_w, hvec))) ** 24
        lum = 0.34 + 0.62 * ndotl + 0.16 * spec
        # Warm ivory BGR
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
        # Crisp beveled dark edge outline
        cv2.polylines(frame, [pts_i], True, (52, 54, 58), 2, cv2.LINE_AA)

        # Optional initial calibration gold laser pips (only during t = 0..1.35 s)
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


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261227)
    O_rots = all_octahedral_rotations()

    # Random initial 3D orientations for the 6 cubes (all distinct initial (top, front))
    init_idx = rng.choice(len(O_rots), size=6, replace=False)
    init_R = [O_rots[i].copy() for i in init_idx]

    # Schedule 16 rounds from t = 1.50 s to 13.02 s (0.72 s per round: 0.56 s motion + 0.16 s settle)
    # World rotation axes: X (pitch), Y (roll), Z (yaw)
    axis_pool = [
        ("X", np.array([1.0, 0.0, 0.0])),
        ("Y", np.array([0.0, 1.0, 0.0])),
        ("Z", np.array([0.0, 0.0, 1.0])),
    ]
    angle_pool = [math.pi / 2.0, -math.pi / 2.0, math.pi]

    cur_R = [R.copy() for R in init_R]
    slot_to_cube = list(range(6))
    rounds = []
    t_cursor = 1.50
    round_dur = 0.72
    move_dur = 0.56

    for r in range(16):
        t_start = t_cursor
        t_move_end = t_start + move_dur
        t_end = t_start + round_dur
        t_cursor = t_end

        # Pick 2 disjoint pairs to swap slots (collision-free curved arcs in Y)
        # Keep adjacent or near-adjacent pairs so curved arcs stay cleanly inside frame with generous clearance
        slots = [int(x) for x in rng.permutation(6)]
        pairs = [(slots[0], slots[1]), (slots[2], slots[3])]
        # Check Y-arc clearance
        arc_choices = [(1.45, -1.45), (-1.45, 1.45), (1.75, -1.15), (-1.75, 1.15)]
        chosen_moves = None
        for _ in range(200):
            slots = [int(x) for x in rng.permutation(6)]
            p1 = (slots[0], slots[1])
            p2 = (slots[2], slots[3])
            statics = [slots[4], slots[5]]
            a1 = float(rng.choice([-1.55, 1.55]))
            a2 = float(-a1)
            # Sample trajectories
            ts = np.linspace(0, 1, 25)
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
            ok_clear = True
            for i in range(6):
                for j in range(i + 1, 6):
                    if float(np.min(np.hypot(xs[i] - xs[j], ys[i] - ys[j]))) < 1.68:
                        ok_clear = False
                        break
                if not ok_clear:
                    break
            if ok_clear:
                chosen_moves = (cand_moves, p1, p2)
                break
        assert chosen_moves is not None
        open_moves, p1, p2 = chosen_moves

        # Pick a non-trivial 3D world-axis rotation for EVERY cube (avoid repeating same axis consecutively)
        rot_specs = []
        for c in range(6):
            ax_name, ax_vec = axis_pool[int(rng.integers(0, 3))]
            ang = float(angle_pool[int(rng.integers(0, 3))])
            rot_specs.append((ax_name, ax_vec, ang))

        # Snapshot start state
        cube_slot_start = [0] * 6
        for s, c in enumerate(slot_to_cube):
            cube_slot_start[c] = s
        R_start = [R.copy() for R in cur_R]

        # Advance state
        slot_to_cube[p1[0]], slot_to_cube[p1[1]] = slot_to_cube[p1[1]], slot_to_cube[p1[0]]
        slot_to_cube[p2[0]], slot_to_cube[p2[1]] = slot_to_cube[p2[1]], slot_to_cube[p2[0]]
        for c in range(6):
            _, ax_vec, ang = rot_specs[c]
            dR = rodrigues(ax_vec, ang)
            # Snap to nearest exact integer entry to prevent float drift across 16 rounds
            cur_R[c] = np.round(dR @ cur_R[c]).astype(np.float64)

        rounds.append({
            "t_start": t_start,
            "t_move_end": t_move_end,
            "t_end": t_end,
            "cube_slot_start": cube_slot_start,
            "R_start": R_start,
            "open_moves": open_moves,
            "rot_specs": rot_specs,
        })

    final_cube_slot = [0] * 6
    for s, c in enumerate(slot_to_cube):
        final_cube_slot[c] = s

    # Render 840 frames at 60 fps (strictly silent video, zero audio streams, stripped metadata)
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

    for f in range(N_FRAMES):
        t = f / FPS
        frame = bg.copy()
        # Laser calibration pips visible [0.0..1.15], fade out [1.15..1.35], 0 thereafter
        if t <= 1.15:
            pip_alpha = 1.0
        elif t < 1.35:
            pip_alpha = (1.35 - t) / 0.20
        else:
            pip_alpha = 0.0

        cube_poses = []
        active_r = None
        for rs in rounds:
            if rs["t_start"] <= t < rs["t_end"]:
                active_r = rs
                break

        if active_r is not None:
            u = float(np.clip((t - active_r["t_start"]) / (active_r["t_move_end"] - active_r["t_start"]), 0.0, 1.0))
            se = 3.0 * u**2 - 2.0 * u**3
            su = math.sin(math.pi * u)
            move_by_cube = {c: (a, dst, arc) for c, a, dst, arc in active_r["open_moves"]}
            for c in range(6):
                if c in move_by_cube:
                    a, dst, arc = move_by_cube[c]
                    wx = (1.0 - se) * SLOT_WX[a] + se * SLOT_WX[dst]
                    wy = arc * su
                else:
                    wx = SLOT_WX[active_r["cube_slot_start"][c]]
                    wy = 0.0
                wz = CUBE_HALF + 0.55 * su
                _, ax_vec, ang = active_r["rot_specs"][c]
                R_now = rodrigues(ax_vec, ang * se) @ active_r["R_start"][c]
                cube_poses.append((np.array([wx, wy, wz]), R_now))
        elif t < rounds[0]["t_start"]:
            for c in range(6):
                cube_poses.append((np.array([SLOT_WX[c], 0.0, CUBE_HALF]), init_R[c]))
        else:
            for c in range(6):
                cube_poses.append((np.array([SLOT_WX[final_cube_slot[c]], 0.0, CUBE_HALF]), cur_R[c]))

        # Painter's order across cubes (farthest from camera first)
        cube_poses.sort(key=lambda item: -float(np.linalg.norm(item[0] - CAM_POS)))
        for cw, Rw in cube_poses:
            render_cube(frame, cw, Rw, pip_alpha=pip_alpha)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {stderr}")

    # Build GT: final_slots slot_1..slot_6 -> {"top": int, "front": int}
    final_slots = {}
    init_slots = {}
    for s in range(6):
        t0, f0 = read_top_front(init_R[s])
        init_slots[f"slot_{s+1}"] = {"top": t0, "front": f0}
        c_end = slot_to_cube[s]
        tf, ff = read_top_front(cur_R[c_end])
        final_slots[f"slot_{s+1}"] = {"top": tf, "front": ff}

    gt_payload = {
        "task": "vle/game-polyhedra-tumble-001",
        "initial_slots": init_slots,
        "final_slots": final_slots,
        "num_rounds": len(rounds),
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
    print("Initial:", init_slots)
    print("Final:  ", final_slots)


if __name__ == "__main__":
    main()
