#!/usr/bin/env python3
"""Generate music-av-bell-permutation-001: 8 identical brass handbells, 34 curved swaps + 4 opaque velvet tunnels + AV chimes."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
GT_PATH = TASK_DIR / "tests" / "gt.json"
SOLVE_PATH = TASK_DIR / "solution" / "solve.sh"

W, H = 960, 540
FPS = 60
DURATION = 20.0
N_FRAMES = int(FPS * DURATION)
SR = 48000

SLOT_X = np.array([116.0, 220.0, 324.0, 428.0, 532.0, 636.0, 740.0, 844.0])
SLOT_Y = 270.0
BELL_R = 26

NOTES = [
    ("C5", 523.25),
    ("D5", 587.33),
    ("E5", 659.25),
    ("F5", 698.46),
    ("G5", 783.99),
    ("A5", 880.00),
    ("B5", 987.77),
    ("C6", 1046.50),
]
NOTE_FREQ = dict(NOTES)


def make_background(rng: np.random.Generator) -> np.ndarray:
    """Create textured dark green baize table background with subtle vignette and slot markers."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r_vig = np.hypot((xx - W / 2) / (W * 0.65), (yy - H / 2) / (H * 0.65))
    vig = np.clip(1.0 - 0.35 * r_vig**2, 0.55, 1.0)
    grain = rng.normal(0.0, 3.0, size=(H, W, 1)).astype(np.float32)
    base = np.zeros((H, W, 3), dtype=np.float32)
    # BGR dark emerald felt
    base[..., 0] = 36.0 * vig
    base[..., 1] = 68.0 * vig
    base[..., 2] = 28.0 * vig
    bg = np.clip(base + grain, 0, 255).astype(np.uint8)
    # Subtle brass inlays marking the 8 resting slots (no labels, pure geometry)
    for sx in SLOT_X:
        cv2.circle(bg, (int(sx), int(SLOT_Y)), BELL_R + 7, (48, 86, 40), 1, cv2.LINE_AA)
    return bg


def make_bell_sprite() -> tuple[np.ndarray, np.ndarray]:
    """Create a 76x76 BGR shaded brass handbell sprite + alpha mask (100% identical across all 8 bells)."""
    sz = 76
    c = sz / 2.0
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    dx, dy = xx - c, yy - c
    r = np.hypot(dx, dy)

    bgr = np.zeros((sz, sz, 3), dtype=np.float32)
    alpha = np.zeros((sz, sz), dtype=np.float32)

    # Soft offset drop shadow
    r_sh = np.hypot(dx - 5.0, dy - 6.0)
    sh_alpha = np.clip((BELL_R + 4.0 - r_sh) / 8.0, 0.0, 1.0) * 0.45
    alpha = np.maximum(alpha, sh_alpha)

    # Metallic brass dome (top-down view)
    in_bell = np.clip((BELL_R - r) / 1.5 + 0.5, 0.0, 1.0)
    # Directional lighting from upper-left (-0.5, -0.6, 0.62)
    rn = np.clip(r / BELL_R, 0.0, 0.999)
    nz = np.sqrt(1.0 - rn**2)
    nx = (dx / BELL_R)
    ny = (dy / BELL_R)
    ndotl = np.clip(-0.48 * nx - 0.58 * ny + 0.66 * nz, 0.0, 1.0)
    # Specular highlight
    hx, hy, hz = -0.26, -0.32, 0.91
    spec = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0) ** 28

    # Concentric machined brass ring grooves
    groove = 1.0 + 0.05 * np.sin(r * 1.4)
    # Brass BGR colors
    b_col = (48.0 + 110.0 * ndotl) * groove + 150.0 * spec
    g_col = (128.0 + 115.0 * ndotl) * groove + 185.0 * spec
    r_col = (155.0 + 100.0 * ndotl) * groove + 195.0 * spec

    # Dark outer rim bevel
    rim = np.exp(-((r - (BELL_R - 1.5)) ** 2) / 3.0)
    b_col *= (1.0 - 0.35 * rim)
    g_col *= (1.0 - 0.35 * rim)
    r_col *= (1.0 - 0.35 * rim)

    # Dark ebony center handle cap (radius 9 px)
    in_cap = np.clip((9.0 - r) / 1.2 + 0.5, 0.0, 1.0)
    cap_lit = 28.0 + 55.0 * np.clip(-0.4 * nx - 0.5 * ny + 0.75 * nz, 0.0, 1.0) + 95.0 * (spec**1.5)
    # Tiny brass finial screw at center (radius 3 px)
    in_fin = np.clip((3.2 - r) / 0.8 + 0.5, 0.0, 1.0)

    b_final = b_col * (1.0 - in_cap) + cap_lit * in_cap
    g_final = g_col * (1.0 - in_cap) + cap_lit * in_cap
    r_final = r_col * (1.0 - in_cap) + cap_lit * in_cap

    b_final = b_final * (1.0 - in_fin) + 95.0 * in_fin
    g_final = g_final * (1.0 - in_fin) + 190.0 * in_fin
    r_final = r_final * (1.0 - in_fin) + 225.0 * in_fin

    bgr[..., 0] = np.clip(b_final, 0, 255) * in_bell
    bgr[..., 1] = np.clip(g_final, 0, 255) * in_bell
    bgr[..., 2] = np.clip(r_final, 0, 255) * in_bell
    alpha = np.clip(in_bell + sh_alpha * (1.0 - in_bell), 0.0, 1.0)
    return bgr, alpha


def synth_bell_tone(f0: float, dur: float = 0.36) -> np.ndarray:
    """Synthesize realistic bronze handbell tone with classic church/handbell partials."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    # Classic bell partial ratios relative to prime (1.0): hum(0.5), prime(1.0), tierce(1.2), quint(1.5), nominal(2.0)
    partials = [
        (0.50, 0.22, 6.0),
        (1.00, 1.00, 9.5),
        (1.20, 0.35, 13.0),
        (1.50, 0.28, 16.0),
        (2.00, 0.40, 20.0),
    ]
    sig = np.zeros(n, dtype=np.float64)
    for ratio, amp, decay in partials:
        sig += amp * np.exp(-decay * t) * np.sin(2.0 * np.pi * (f0 * ratio) * t)
    # Smooth 3 ms strike attack envelope
    att_n = int(SR * 0.003)
    sig[:att_n] *= np.linspace(0.0, 1.0, att_n)
    # Soft fade-out last 15 ms
    rel_n = int(SR * 0.015)
    sig[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)
    return sig / (np.max(np.abs(sig)) + 1e-9) * 0.72


def composite_sprite(canvas: np.ndarray, sprite: np.ndarray, alpha: np.ndarray, cx: float, cy: float) -> None:
    sz = sprite.shape[0]
    x0 = int(round(cx - sz / 2.0))
    y0 = int(round(cy - sz / 2.0))
    x1, y1 = x0 + sz, y0 + sz
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    sx1 = sz - max(0, x1 - W)
    sy1 = sz - max(0, y1 - H)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    a = alpha[sy0:sy1, sx0:sx1, None]
    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    sp = sprite[sy0:sy1, sx0:sx1]
    canvas[cy0:cy1, cx0:cx1] = np.clip(roi * (1.0 - a) + sp * a, 0, 255).astype(np.uint8)


def draw_velvet_tunnel(frame: np.ndarray, x_left: float, x_right: float, alpha_cover: float) -> None:
    """Draw opaque dark-crimson velvet arch completely covering two adjacent slots."""
    if alpha_cover <= 0.01:
        return
    pad_x = 46
    x1 = int(round(x_left - pad_x))
    x2 = int(round(x_right + pad_x))
    y1 = int(round(SLOT_Y - 58))
    y2 = int(round(SLOT_Y + 58))
    overlay = frame.copy()
    # Drop shadow
    cv2.rectangle(overlay, (x1 + 6, y1 + 8), (x2 + 6, y2 + 8), (12, 18, 12), -1)
    # Velvet body (BGR dark crimson)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (32, 22, 118), -1)
    # Top highlight band to give 3D arch curvature
    cv2.rectangle(overlay, (x1 + 3, y1 + 14), (x2 - 3, y1 + 34), (48, 34, 148), -1)
    # Gold embroidered trim border
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (65, 175, 210), 2)
    cv2.addWeighted(overlay, alpha_cover, frame, 1.0 - alpha_cover, 0.0, frame)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261227)

    # Initial assignment: random permutation of the 8 notes in slots 0..7
    note_names = [n for n, _ in NOTES]
    init_notes = list(rng.permutation(note_names))
    # bell_id b (0..7) permanently owns note init_notes[b]; track which slot each bell is in
    slot_to_bell = list(range(8))

    # Build event schedule
    chimes: list[tuple[float, int, str]] = []  # (t_start, bell_id, tag)

    # Phase 1: Calibration chimes (t = 0.30..3.10 s, step 0.40 s) in random slot order
    cal_order = list(rng.permutation(8))
    for idx, s in enumerate(cal_order):
        t0 = 0.30 + idx * 0.40
        chimes.append((t0, slot_to_bell[s], f"cal_slot_{s+1}"))

    # Phase 2: 18 rounds from t = 3.70 s to 18.82 s (each round 0.84 s)
    # Rounds 3, 7, 11, 15 (0-indexed: 2, 6, 10, 14) include an opaque velvet tunnel!
    tunnel_rounds = {2: (1, 2), 6: (4, 5), 10: (2, 3), 14: (5, 6)}  # adjacent slot pairs
    round_specs = []
    t_cursor = 3.70
    round_dur = 0.84

    def check_round_clearance(
        open_moves: list[tuple[int, int, int, float]],
        static_slots: list[int],
        tunnel_pair: tuple[int, int] | None,
    ) -> bool:
        """Verify all visible bells maintain solid-body clearance >= 62 px and clear any tunnel box."""
        # Build trajectory sampler over u in [0, 1]
        ts = np.linspace(0.0, 1.0, 41)
        s_ease = 3.0 * ts**2 - 2.0 * ts**3
        sin_u = np.sin(np.pi * ts)
        xs_list = []
        ys_list = []
        for _, a, dst, arc in open_moves:
            xs_list.append((1.0 - s_ease) * SLOT_X[a] + s_ease * SLOT_X[dst])
            ys_list.append(SLOT_Y + arc * sin_u)
        for s in static_slots:
            xs_list.append(np.full_like(ts, SLOT_X[s]))
            ys_list.append(np.full_like(ts, SLOT_Y))
        xs = np.array(xs_list)  # (K, 41)
        ys = np.array(ys_list)
        k = len(xs_list)
        for i in range(k):
            for j in range(i + 1, k):
                dmin = float(np.min(np.hypot(xs[i] - xs[j], ys[i] - ys[j])))
                if dmin < 62.0:
                    return False
        if tunnel_pair is not None:
            tx1 = SLOT_X[tunnel_pair[0]] - 46 - BELL_R - 8
            tx2 = SLOT_X[tunnel_pair[1]] + 46 + BELL_R + 8
            ty1 = SLOT_Y - 58 - BELL_R - 8
            ty2 = SLOT_Y + 58 + BELL_R + 8
            for i in range(len(open_moves)):
                in_box = (xs[i] >= tx1) & (xs[i] <= tx2) & (ys[i] >= ty1) & (ys[i] <= ty2)
                if np.any(in_box):
                    return False
        return True

    for r in range(18):
        t_start = t_cursor
        t_move_end = t_start + 0.56  # motion takes 0.56 s; 0.28 s dwell/chime window
        t_end = t_start + round_dur
        t_cursor = t_end

        if r in tunnel_rounds:
            ts0, ts1 = tunnel_rounds[r]
            do_swap = bool(rng.integers(0, 2))
            free_slots = [s for s in range(8) if s not in (ts0, ts1)]
            # Sample collision-free open pairs + arcs that also clear the velvet tunnel
            for _attempt in range(500):
                perm_free = list(rng.permutation(free_slots))
                cand_pairs = [(int(perm_free[0]), int(perm_free[1])), (int(perm_free[2]), int(perm_free[3]))]
                cand_static = [int(perm_free[4]), int(perm_free[5])]
                cand_moves = []
                for a, b in cand_pairs:
                    arc1 = float(rng.choice([-1, 1]) * rng.uniform(85.0, 175.0))
                    arc2 = float(-np.sign(arc1) * rng.uniform(85.0, 175.0))
                    cand_moves.append((slot_to_bell[a], a, b, arc1))
                    cand_moves.append((slot_to_bell[b], b, a, arc2))
                if check_round_clearance(cand_moves, cand_static, (ts0, ts1)):
                    open_pairs = cand_pairs
                    open_moves = cand_moves
                    break
            else:
                raise RuntimeError(f"Could not find collision-free tunnel round {r}")
            b_t0, b_t1 = slot_to_bell[ts0], slot_to_bell[ts1]
            for a, b in open_pairs:
                slot_to_bell[a], slot_to_bell[b] = slot_to_bell[b], slot_to_bell[a]
            if do_swap:
                slot_to_bell[ts0], slot_to_bell[ts1] = slot_to_bell[ts1], slot_to_bell[ts0]
            chime_slot = int(rng.choice([ts0, ts1]))
            chime_bell = slot_to_bell[chime_slot]
            chimes.append((t_move_end + 0.05, chime_bell, f"tunnel_r{r+1}_slot_{chime_slot+1}"))
            round_specs.append({
                "round": r + 1,
                "t_start": t_start,
                "t_move_end": t_move_end,
                "t_end": t_end,
                "tunnel": {
                    "slots": (ts0, ts1),
                    "bells_before": (b_t0, b_t1),
                    "swapped": do_swap,
                    "chime_slot": chime_slot,
                    "chime_bell": chime_bell,
                },
                "open_moves": open_moves,
            })
        else:
            n_pairs = 3 if (r % 2 == 0) else 2
            for _attempt in range(500):
                slots = [int(x) for x in rng.permutation(8)]
                cand_pairs = [(slots[2 * i], slots[2 * i + 1]) for i in range(n_pairs)]
                cand_static = slots[2 * n_pairs :]
                cand_moves = []
                for a, b in cand_pairs:
                    arc1 = float(rng.choice([-1, 1]) * rng.uniform(68.0, 185.0))
                    arc2 = float(-np.sign(arc1) * rng.uniform(68.0, 185.0))
                    cand_moves.append((slot_to_bell[a], a, b, arc1))
                    cand_moves.append((slot_to_bell[b], b, a, arc2))
                if check_round_clearance(cand_moves, cand_static, None):
                    open_pairs = cand_pairs
                    open_moves = cand_moves
                    break
            else:
                raise RuntimeError(f"Could not find collision-free open round {r}")
            for a, b in open_pairs:
                slot_to_bell[a], slot_to_bell[b] = slot_to_bell[b], slot_to_bell[a]
            round_specs.append({
                "round": r + 1,
                "t_start": t_start,
                "t_move_end": t_move_end,
                "t_end": t_end,
                "tunnel": None,
                "open_moves": open_moves,
            })

    # Precompute bell positions (x, y) for every frame 0..N_FRAMES-1
    pos_x = np.zeros((N_FRAMES, 8), dtype=np.float64)
    pos_y = np.zeros((N_FRAMES, 8), dtype=np.float64)

    # Simulate forward cleanly frame-by-frame using piecewise smooth cubic ease-in-out
    cur_slot = list(range(8))  # bell_id -> current slot index
    # Reconstruct bell->slot at start of each round
    bell_slot_at_round_start: list[list[int]] = []
    sim_s2b = list(range(8))
    for rspec in round_specs:
        b2s = [0] * 8
        for s, b in enumerate(sim_s2b):
            b2s[b] = s
        bell_slot_at_round_start.append(b2s)
        # Advance sim_s2b
        for b, a, dst, _ in rspec["open_moves"]:
            sim_s2b[dst] = b
        if rspec["tunnel"] is not None:
            ts0, ts1 = rspec["tunnel"]["slots"]
            b0, b1 = rspec["tunnel"]["bells_before"]
            if rspec["tunnel"]["swapped"]:
                sim_s2b[ts0], sim_s2b[ts1] = b1, b0
            else:
                sim_s2b[ts0], sim_s2b[ts1] = b0, b1
    assert sim_s2b == slot_to_bell

    final_b2s = [0] * 8
    for s, b in enumerate(slot_to_bell):
        final_b2s[b] = s

    tunnel_vis: list[tuple[float, float, float] | None] = [None] * N_FRAMES

    for f in range(N_FRAMES):
        t = f / FPS
        # Find active round
        placed = False
        for r_idx, rspec in enumerate(round_specs):
            if rspec["t_start"] <= t < rspec["t_end"]:
                b2s = bell_slot_at_round_start[r_idx]
                # Start from resting slot
                for b in range(8):
                    pos_x[f, b] = SLOT_X[b2s[b]]
                    pos_y[f, b] = SLOT_Y
                u_raw = (t - rspec["t_start"]) / (rspec["t_move_end"] - rspec["t_start"])
                u = float(np.clip(u_raw, 0.0, 1.0))
                # Smoothstep ease-in-out
                s_ease = 3.0 * u**2 - 2.0 * u**3
                # Open moves
                for b, a, dst, arc in rspec["open_moves"]:
                    pos_x[f, b] = (1.0 - s_ease) * SLOT_X[a] + s_ease * SLOT_X[dst]
                    pos_y[f, b] = SLOT_Y + arc * math.sin(math.pi * u)
                # Tunnel moves
                if rspec["tunnel"] is not None:
                    ts0, ts1 = rspec["tunnel"]["slots"]
                    b0, b1 = rspec["tunnel"]["bells_before"]
                    swapped = rspec["tunnel"]["swapped"]
                    # Velvet cover smoothly descends [0..0.12], fully opaque [0.12..0.88], lifts [0.88..1.0]
                    if u < 0.12:
                        cov = u / 0.12
                    elif u <= 0.88:
                        cov = 1.0
                    elif u < 1.0:
                        cov = (1.0 - u) / 0.12
                    else:
                        cov = 0.0
                    if cov > 0.0:
                        tunnel_vis[f] = (SLOT_X[ts0], SLOT_X[ts1], cov)
                    # Motion inside tunnel happens strictly while cov == 1.0 (u in [0.18, 0.82])
                    if u <= 0.18:
                        pos_x[f, b0], pos_x[f, b1] = SLOT_X[ts0], SLOT_X[ts1]
                    elif u >= 0.82:
                        if swapped:
                            pos_x[f, b0], pos_x[f, b1] = SLOT_X[ts1], SLOT_X[ts0]
                        else:
                            pos_x[f, b0], pos_x[f, b1] = SLOT_X[ts0], SLOT_X[ts1]
                    else:
                        # Hidden under opaque tunnel
                        xm = 0.5 * (SLOT_X[ts0] + SLOT_X[ts1])
                        pos_x[f, b0], pos_x[f, b1] = xm, xm
                placed = True
                break
        if not placed:
            if t < round_specs[0]["t_start"]:
                for b in range(8):
                    pos_x[f, b] = SLOT_X[b]
                    pos_y[f, b] = SLOT_Y
            else:
                for b in range(8):
                    pos_x[f, b] = SLOT_X[final_b2s[b]]
                    pos_y[f, b] = SLOT_Y

    # Apply subtle clapper-recoil micro-vibration (+-3.5 px damped 22 Hz oscillation over 0.14 s) at each chime
    for t0, b_id, _ in chimes:
        f0 = int(round(t0 * FPS))
        for df in range(0, int(0.14 * FPS)):
            fi = f0 + df
            if 0 <= fi < N_FRAMES:
                dt = df / FPS
                amp = 3.8 * math.exp(-16.0 * dt) * math.sin(2.0 * math.pi * 22.0 * dt)
                pos_x[fi, b_id] += amp
                pos_y[fi, b_id] += 0.65 * amp

    # Synthesize synchronized 48 kHz mono audio track
    audio = rng.normal(0.0, 0.0018, size=int(SR * DURATION))  # quiet room floor
    for t0, b_id, _ in chimes:
        tone = synth_bell_tone(NOTE_FREQ[init_notes[b_id]], dur=0.35)
        s0 = int(round(t0 * SR))
        s1 = min(len(audio), s0 + len(tone))
        audio[s0:s1] += tone[: s1 - s0]
    audio = np.clip(audio, -0.95, 0.95)
    audio_i16 = (audio * 32767.0).astype(np.int16)

    # Render frames and mux with ffmpeg (stripped metadata)
    bg = make_background(rng)
    sprite_bgr, sprite_alpha = make_bell_sprite()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4 = ASSETS_DIR / "input.mp4"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "audio.wav"
        raw_vid = tmp_dir / "video.mp4"
        wavfile.write(wav_path, SR, audio_i16)

        # Pipe raw BGR frames directly to ffmpeg for crisp H.264 quality
        cmd_vid = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(FPS),
            "-i", "-",
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k", "-ac", "1", "-ar", str(SR),
            "-map_metadata", "-1", "-fflags", "+bitexact",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd_vid, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f in range(N_FRAMES):
            frame = bg.copy()
            # Draw bells
            for b in range(8):
                composite_sprite(frame, sprite_bgr, sprite_alpha, pos_x[f, b], pos_y[f, b])
            # Draw velvet tunnel on top (100% opaque when active)
            tv = tunnel_vis[f]
            if tv is not None:
                draw_velvet_tunnel(frame, tv[0], tv[1], tv[2])
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}): {stderr}")

    final_slots = {f"slot_{s+1}": init_notes[slot_to_bell[s]] for s in range(8)}
    gt_payload = {
        "task": "vle/music-av-bell-permutation-001",
        "valid_notes": note_names,
        "initial_slots": {f"slot_{s+1}": init_notes[s] for s in range(8)},
        "final_slots": final_slots,
        "num_open_swaps": sum(len(rs["open_moves"]) // 2 for rs in round_specs),
        "num_tunnels": len(tunnel_rounds),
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
    print(f"Generated {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB), final_slots={final_slots}")


if __name__ == "__main__":
    main()
