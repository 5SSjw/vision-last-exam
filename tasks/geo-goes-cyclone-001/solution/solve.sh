#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="${VLE_WORKSPACE_DIR:-/workspace}"
PYTHON_BIN="${VLE_PYTHON:-python3}"

"${PYTHON_BIN}" - "${WORKSPACE_DIR}" <<'PY'
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import fft
from scipy.ndimage import median_filter

ws = Path(sys.argv[1])
cap = cv2.VideoCapture(str(ws / "input.mp4"))
frames = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
cap.release()
assert len(frames) == 220, f"Expected 220 frames, got {len(frames)}"

SZ = 320
CX = CY = (SZ - 1) / 2.0
yy, xx = np.indices((SZ, SZ))
INNER = np.hypot(xx - CX, yy - CY) <= 110.0

ref_ir = frames[:100]
q_clips = {f"q_{k+1:02d}": frames[100 + k * 12 + 2 : 100 + k * 12 + 12] for k in range(10)}


def detect_eye(im):
    f = im.astype(np.float32)
    ring = cv2.GaussianBlur(f, (0, 0), 14.0) - cv2.GaussianBlur(f, (0, 0), 2.5)
    bg = cv2.GaussianBlur(f, (0, 0), 22.0)
    sc = ring * (bg > 180.0) * INNER
    _, _, _, ml = cv2.minMaxLoc(sc)
    return float(ml[0]), float(ml[1])


ref_eyes = np.array([detect_eye(im) for im in ref_ir])
ref_ex = median_filter(ref_eyes[:, 0], size=7)
ref_ey = median_filter(ref_eyes[:, 1], size=7)

N_TH = 360
ths = np.arange(N_TH) * (2.0 * np.pi / N_TH)
rs = np.arange(14, 108, 2)[:, None]
ux = (rs * np.cos(ths)).astype(np.float32)
uy = (-rs * np.sin(ths)).astype(np.float32)


def eye_polar_seq(seq, ex_arr, ey_arr):
    ps = []
    for im, ex, ey in zip(seq, ex_arr, ey_arr):
        mx = (float(ex) + ux).astype(np.float32)
        my = (float(ey) + uy).astype(np.float32)
        p = cv2.remap(im.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        a = p - np.median(p, axis=1, keepdims=True)
        a = a - cv2.GaussianBlur(a, (0, 0), 5.0)
        ps.append(a / (np.linalg.norm(a) + 1e-8))
    ps = np.stack(ps, axis=0)
    dp = np.diff(ps, axis=0)
    dp = dp / (np.linalg.norm(dp, axis=(1, 2), keepdims=True) + 1e-8)
    return fft.rfft(ps, axis=2), fft.rfft(dp, axis=2)


F_ref_s, F_ref_d = eye_polar_seq(ref_ir, ref_ex, ref_ey)


def hp_2d(im):
    f = im.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), 9.0)


ref_hp = [hp_2d(im) for im in ref_ir]

scored = []
for qid, clip in q_clips.items():
    best = (-1e9, 0, "forward", False, 0.0, None, None, None)
    for mir in (False, True):
        c_use = [cv2.flip(im, 1) for im in clip] if mir else clip
        q_eyes = np.array([detect_eye(im) for im in c_use])
        qex = median_filter(q_eyes[:, 0], size=5)
        qey = median_filter(q_eyes[:, 1], size=5)
        for rev in (False, True):
            c_seq = c_use[::-1] if rev else c_use
            ex_s = qex[::-1] if rev else qex
            ey_s = qey[::-1] if rev else qey
            Fq_s, Fq_d = eye_polar_seq(c_seq, ex_s, ey_s)
            for t in range(91):
                cs = fft.irfft((F_ref_s[t : t + 10] * np.conj(Fq_s)).sum(axis=(0, 1)), n=N_TH) / 10.0
                cd = fft.irfft((F_ref_d[t : t + 9] * np.conj(Fq_d)).sum(axis=(0, 1)), n=N_TH) / 9.0
                comb = 0.35 * cs + 0.65 * cd
                idx = int(np.argmax(comb))
                sc = float(comb[idx])
                if sc > best[0]:
                    best = (sc, t, "reversed" if rev else "forward", mir, (idx * 360.0 / N_TH) % 360.0, c_seq, ex_s, ey_s)
    sc, t0, pdir, pmir, pang, c_seq, ex_s, ey_s = best

    # Stage 2: Exact 2D eye-recentered high-pass temporal refinement within t0 +/- 4!
    # Rotate each query frame CCW by +pang around its eye and crop a 180x180 eye-centered patch -> correlate against eye-centered ref_hp!
    q_patches = []
    for im, ex, ey in zip(c_seq, ex_s, ey_s):
        M = cv2.getRotationMatrix2D((float(ex), float(ey)), float(pang), 1.0)
        M[0, 2] += 90.0 - float(ex)
        M[1, 2] += 90.0 - float(ey)
        rot = cv2.warpAffine(im, M, (180, 180), flags=cv2.INTER_CUBIC, borderValue=0)
        h = hp_2d(rot)[15:165, 15:165]
        q_patches.append(h / (np.linalg.norm(h) + 1e-8))

    best_t2 = (-1e9, t0)
    for t in range(max(0, t0 - 4), min(91, t0 + 5)):
        tot = 0.0
        for k in range(10):
            rx, ry = int(round(ref_ex[t + k])), int(round(ref_ey[t + k]))
            rp = ref_hp[t + k][ry - 75 : ry + 75, rx - 75 : rx + 75]
            if rp.shape != (150, 150):
                continue
            rp = rp / (np.linalg.norm(rp) + 1e-8)
            tot += float((rp * q_patches[k]).sum())
        if tot > best_t2[0]:
            best_t2 = (tot, t)
    scored.append((sc, qid, int(best_t2[1]), pdir, pmir, round(float(pang) % 360.0, 2)))

scored.sort(reverse=True)
distractors = sorted([x[1] for x in scored[8:]])
matches = {}
for _, qid, st, pdir, pmir, pang in scored[:8]:
    matches[qid] = {
        "start_frame": st,
        "direction": pdir,
        "mirrored": pmir,
        "azimuth_deg": pang,
    }

ans = {
    "distractors": distractors,
    "matches": {k: matches[k] for k in sorted(matches.keys())},
}
(ws / "answer.json").write_text(json.dumps(ans, indent=2) + "\n", encoding="utf-8")
PY
