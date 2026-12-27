#!/usr/bin/env python3
"""Independent blind audio-visual solver for music-av-bell-permutation-001 (reads ONLY input.mp4)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

TASK_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = TASK_DIR / "environment" / "assets" / "input.mp4"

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


def detect_bells(frame: np.ndarray) -> list[tuple[float, float]]:
    """Detect brass bells via warm golden hue/brightness against green baize (excluding crimson tunnel)."""
    b, g, r = frame[..., 0].astype(float), frame[..., 1].astype(float), frame[..., 2].astype(float)
    # Brass has high R and G, low B; green baize has G > R; crimson tunnel has R >> G
    brass_mask = ((r > 105) & (g > 90) & (r - b > 35) & (g - b > 25)).astype(np.uint8) * 255
    brass_mask = cv2.morphologyEx(brass_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    brass_mask = cv2.morphologyEx(brass_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(brass_mask)
    pts = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if 400 <= area <= 4000:
            pts.append((float(centroids[i][0]), float(centroids[i][1])))
    return pts


def detect_tunnel_bbox(frame: np.ndarray) -> tuple[float, float] | None:
    """Detect crimson velvet tunnel x-span if present."""
    b, g, r = frame[..., 0].astype(float), frame[..., 1].astype(float), frame[..., 2].astype(float)
    crim = ((r > 95) & (r - g > 55) & (r - b > 55)).astype(np.uint8)
    if crim.sum() < 4000:
        return None
    xs = np.where(crim.any(axis=0))[0]
    return float(xs.min()), float(xs.max())


def classify_chime_pitch(audio: np.ndarray, sr: int, t_onset: float) -> str:
    """Classify bronze bell prime frequency from 0.25 s window after onset using harmonic-comb score."""
    s0 = max(0, int((t_onset + 0.01) * sr))
    s1 = min(len(audio), s0 + int(0.24 * sr))
    seg = audio[s0:s1]
    if len(seg) < 1024:
        return "C5"
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win, n=32768))
    freqs = np.fft.rfftfreq(32768, d=1.0 / sr)

    best_note, best_score = "", -1.0
    for name, f0 in NOTES:
        # Score dominant prime (1.0x) + hum (0.5x) + tierce (1.2x) + quint (1.5x) + nominal (2.0x)
        sc = 0.0
        for ratio, w in ((1.0, 2.5), (0.5, 0.5), (1.2, 0.8), (1.5, 0.7), (2.0, 0.9)):
            f_tgt = f0 * ratio
            mask = np.abs(freqs - f_tgt) <= 8.0
            if mask.any():
                sc += w * float(np.max(spec[mask]))
        if sc > best_score:
            best_score = sc
            best_note = name
    return best_note


def main() -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        subprocess.run(
            [ffmpeg, "-y", "-i", str(VIDEO_PATH), "-ac", "1", "-ar", "48000", str(wav_path)],
            check=True,
            capture_output=True,
        )
        sr, data = wavfile.read(wav_path)
        audio = data.astype(np.float64) / 32768.0

    # 1. Detect acoustic chime onsets from RMS energy envelope
    hop = 240  # 5 ms
    env = np.array([np.sqrt(np.mean(audio[i : i + hop] ** 2)) for i in range(0, len(audio) - hop, hop)])
    diff_env = np.maximum(0.0, np.diff(env, prepend=env[0]))
    peaks, _ = find_peaks(diff_env, height=0.04, distance=int(0.25 / 0.005))
    onset_times = [p * 0.005 for p in peaks]
    print(f"Detected {len(onset_times)} acoustic chimes at {[round(t, 2) for t in onset_times]}")

    # 2. Read all video frames, detect bells & tunnels
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames_pts: list[list[tuple[float, float]]] = []
    tunnel_spans: list[tuple[float, float] | None] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_pts.append(detect_bells(fr))
        tunnel_spans.append(detect_tunnel_bbox(fr))
    cap.release()
    nf = len(frames_pts)

    # Frame 0 establishes the 8 canonical slot x-coordinates (sorted left to right)
    init_pts = sorted(frames_pts[0], key=lambda p: p[0])
    assert len(init_pts) == 8, f"expected 8 bells at frame 0, got {len(init_pts)}"
    slot_x = np.array([p[0] for p in init_pts])

    # Track 8 bell trajectories; pause/flag tunnel pairs whenever a tunnel covers 2 bells
    tracks = np.zeros((nf, 8, 2), dtype=np.float64)
    for i, p in enumerate(init_pts):
        tracks[0, i] = p

    # Note assigned to each track_id (0..7)
    track_note: dict[int, str] = {}

    # Calibration chimes (t < 3.6 s): find which track has max recoil displacement in [t, t+0.12s]
    # First track frame-to-frame during calibration (all 8 bells visible & stationary except +-3.5px recoil)
    cal_end_f = int(3.6 * fps)
    for f in range(1, cal_end_f):
        pts = np.array(frames_pts[f])
        cost = np.linalg.norm(tracks[f - 1, :, None, :] - pts[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            tracks[f, r] = pts[c]

    for t_on in [t for t in onset_times if t < 3.6]:
        f0 = int(round(t_on * fps))
        f1 = min(cal_end_f, f0 + int(0.14 * fps))
        # Recoil energy = max deviation from mean position in window
        window = tracks[f0:f1]
        recoil = np.max(np.linalg.norm(window - window[0:1], axis=2), axis=0)
        b_idx = int(np.argmax(recoil))
        pitch = classify_chime_pitch(audio, sr, t_on)
        track_note[b_idx] = pitch
        print(f"  Cal t={t_on:.2f}s -> track {b_idx} (slot {b_idx+1}) = {pitch} (recoil={recoil[b_idx]:.2f}px)")

    assert len(track_note) == 8 and len(set(track_note.values())) == 8, f"calibration failed: {track_note}"

    # 3. Track frames cal_end_f .. nf-1, resolving opaque velvet tunnels via post-tunnel AV chimes!
    in_tunnel = False
    tunnel_tracks: list[int] = []
    tunnel_end_pending = False
    tunnel_pair_after: list[int] = []

    for f in range(cal_end_f, nf):
        pts = frames_pts[f]
        tspan = tunnel_spans[f]

        if tspan is not None and len(pts) < 8:
            # Tunnel active: identify which 2 tracks are inside the tunnel x-span on first occluded frame
            if not in_tunnel:
                in_tunnel = True
                x_lo, x_hi = tspan
                tunnel_tracks = [
                    i for i in range(8) if x_lo <= tracks[f - 1, i, 0] <= x_hi
                ]
                # Ensure exactly 2 tracks closest to tunnel center
                if len(tunnel_tracks) != 2:
                    xc = 0.5 * (x_lo + x_hi)
                    tunnel_tracks = sorted(range(8), key=lambda i: abs(tracks[f - 1, i, 0] - xc))[:2]
            visible_tracks = [i for i in range(8) if i not in tunnel_tracks]
            pts_arr = np.array(pts)
            # Match visible tracks using constant-velocity prediction
            pred_pos = 2.0 * tracks[f - 1, visible_tracks] - tracks[f - 2, visible_tracks]
            cost = np.linalg.norm(pred_pos[:, None, :] - pts_arr[None, :, :], axis=2)
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                tracks[f, visible_tracks[r]] = pts_arr[c]
            # Hold occluded tracks at previous position until tunnel opens
            for ti in tunnel_tracks:
                tracks[f, ti] = tracks[f - 1, ti]
        else:
            if in_tunnel and len(pts) == 8:
                # Tunnel just opened! Assign the 6 visible tracks first, then provisionally assign the 2 emerged points
                in_tunnel = False
                visible_tracks = [i for i in range(8) if i not in tunnel_tracks]
                pts_arr = np.array(pts)
                pred_pos = 2.0 * tracks[f - 1, visible_tracks] - tracks[f - 2, visible_tracks]
                cost = np.linalg.norm(pred_pos[:, None, :] - pts_arr[None, :, :], axis=2)
                ri, ci = linear_sum_assignment(cost)
                used_c = set()
                for r, c in zip(ri, ci):
                    tracks[f, visible_tracks[r]] = pts_arr[c]
                    used_c.add(c)
                rem_c = [c for c in range(8) if c not in used_c]
                # Provisionally match the 2 emerged points to tunnel_tracks by nearest x
                rem_pts = sorted([(pts_arr[c], c) for c in rem_c], key=lambda x: x[0][0])
                t_sorted = sorted(tunnel_tracks, key=lambda ti: tracks[f - 1, ti, 0])
                for ti, (pt, _) in zip(t_sorted, rem_pts):
                    tracks[f, ti] = pt
                tunnel_end_pending = True
                tunnel_pair_after = list(t_sorted)
                tunnel_open_t = f / fps
            elif len(pts) == 8:
                pts_arr = np.array(pts)
                pred_pos = 2.0 * tracks[f - 1] - tracks[f - 2]
                cost = np.linalg.norm(pred_pos[:, None, :] - pts_arr[None, :, :], axis=2)
                ri, ci = linear_sum_assignment(cost)
                for r, c in zip(ri, ci):
                    tracks[f, r] = pts_arr[c]
            else:
                # Rare partial-detection frame: extrapolate smoothly
                tracks[f] = tracks[f - 1]

        # Check if we passed a post-tunnel chime window (0.20 s after tunnel opened) -> resolve swap parity!
        if tunnel_end_pending and (f / fps) >= tunnel_open_t + 0.22:
            # Find the acoustic chime inside [tunnel_open_t - 0.05, tunnel_open_t + 0.20]
            cand = [t for t in onset_times if tunnel_open_t - 0.05 <= t <= tunnel_open_t + 0.20]
            assert len(cand) == 1, f"expected 1 post-tunnel chime near {tunnel_open_t:.2f}s, got {cand}"
            t_ch = cand[0]
            pitch = classify_chime_pitch(audio, sr, t_ch)
            fc0 = int(round(t_ch * fps))
            fc1 = min(f, fc0 + int(0.14 * fps))
            win = tracks[fc0:fc1, tunnel_pair_after]
            rec = np.max(np.linalg.norm(win - win[0:1], axis=2), axis=0)
            recoiled_track = tunnel_pair_after[int(np.argmax(rec))]
            other_track = tunnel_pair_after[1 - int(np.argmax(rec))]
            if track_note[recoiled_track] != pitch:
                # They SWAPPED inside the opaque tunnel! Swap their note identities!
                assert track_note[other_track] == pitch, (
                    f"chime pitch {pitch} matches neither tunnel track ({track_note[recoiled_track]}, {track_note[other_track]})"
                )
                track_note[recoiled_track], track_note[other_track] = track_note[other_track], track_note[recoiled_track]
                print(f"  Tunnel resolved at t={t_ch:.2f}s: SWAPPED! ({recoiled_track} now {pitch})")
            else:
                print(f"  Tunnel resolved at t={t_ch:.2f}s: NO SWAP ({recoiled_track} is {pitch})")
            tunnel_end_pending = False

    # 4. Read final slot assignment at last frame (sorted left-to-right by x)
    final_order = sorted(range(8), key=lambda i: tracks[-1, i, 0])
    final_slots = {f"slot_{s+1}": track_note[b_idx] for s, b_idx in enumerate(final_order)}
    pred = {"final_slots": final_slots}
    print("Blind solver final_slots:", pred)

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
        assert rfile.read_text().strip() == "1", "Blind solver did NOT pass!"
        print("BLIND AUDIO-VISUAL SOLVABILITY PROOF PASSED (reward=1)!")


if __name__ == "__main__":
    main()
