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
from scipy.optimize import linear_sum_assignment

ws = Path(sys.argv[1])
SZ = 640
CX = CY = (SZ - 1) / 2.0
R_SUN = 285.0

ref_c = cv2.imread(str(ws / "ref_t0_continuum.png"), cv2.IMREAD_GRAYSCALE)
ref_m = cv2.imread(str(ws / "ref_t0_magnetogram.png"), cv2.IMREAD_GRAYSCALE)
ref_e = cv2.imread(str(ws / "ref_t0_euv171.png"), cv2.IMREAD_GRAYSCALE)

c_ids = [f"c_{i:02d}" for i in range(1, 11)]
m_ids = [f"m_{i:02d}" for i in range(1, 14)]
e_ids = [f"e_{i:02d}" for i in range(1, 14)]
c_imgs = {k: cv2.imread(str(ws / "continuum" / f"{k}.png"), cv2.IMREAD_GRAYSCALE) for k in c_ids}
m_imgs = {k: cv2.imread(str(ws / "magnetogram" / f"{k}.png"), cv2.IMREAD_GRAYSCALE) for k in m_ids}
e_imgs = {k: cv2.imread(str(ws / "euv171" / f"{k}.png"), cv2.IMREAD_GRAYSCALE) for k in e_ids}

N_TH = 1440
ths = np.arange(N_TH) * (2.0 * np.pi / N_TH)
rs_hmi = np.arange(20, 265, 2)[:, None]
px_h = (CX + rs_hmi * np.cos(ths)).astype(np.float32)
py_h = (CY - rs_hmi * np.sin(ths)).astype(np.float32)


def polar_feat(im, px, py, kind):
    p = cv2.remap(im.astype(np.float32), px, py, cv2.INTER_LINEAR)
    if kind == "c":
        med = np.median(p, axis=1, keepdims=True)
        f = np.maximum(0.0, med - p - 12.0)
    elif kind == "m":
        f = np.maximum(0.0, np.abs(p - 128.0) - 20.0)
    else:
        med = np.median(p, axis=1, keepdims=True)
        f = np.maximum(0.0, p - med - 15.0)
    f = f - f.mean()
    return f / (np.linalg.norm(f) + 1e-8)


def corr_1d(fa, fb):
    cc = fft.irfft(fft.rfft(fa, axis=1) * np.conj(fft.rfft(fb, axis=1)), n=N_TH, axis=1).sum(axis=0)
    idx = int(np.argmax(cc))
    return float(cc[idx]), (idx * 360.0 / N_TH) % 360.0


def match_o2(im_a, kind_a, px_a, py_a, im_b, kind_b, px_b, py_b):
    fa = polar_feat(im_a, px_a, py_a, kind_a)
    best = (-1.0, False, 0.0)
    for fl in (False, True):
        imb = cv2.flip(im_b, 1) if fl else im_b
        fb = polar_feat(imb, px_b, py_b, kind_b)
        sc, ang = corr_1d(fa, fb)
        if sc > best[0]:
            best = (sc, fl, ang)
    return best


# Step 1: Calibrate AIA 171 / HMI plate-scale ratio directly from ref_t0
fm_ref = polar_feat(ref_m, px_h, py_h, "m")
best_sc = (-1.0, 0.85)
for sc in np.linspace(0.78, 0.96, 37):
    px_e_try = (CX + (rs_hmi * sc) * np.cos(ths)).astype(np.float32)
    py_e_try = (CY - (rs_hmi * sc) * np.sin(ths)).astype(np.float32)
    fe_ref = polar_feat(ref_e, px_e_try, py_e_try, "e")
    val, _ = corr_1d(fm_ref, fe_ref)
    if val > best_sc[0]:
        best_sc = (val, float(sc))
sc_aia = best_sc[1]
px_e = (CX + (rs_hmi * sc_aia) * np.cos(ths)).astype(np.float32)
py_e = (CY - (rs_hmi * sc_aia) * np.sin(ths)).astype(np.float32)

# Step 2: Pair c_i <-> m_j (relative flip + roll) via O(2) polar FFT + Hungarian
score_cm = np.zeros((10, 13), dtype=np.float64)
rel_cm = {}
for i, cid in enumerate(c_ids):
    for j, mid in enumerate(m_ids):
        sc, rel_flip, m_to_c_if_c_unflipped = match_o2(c_imgs[cid], "c", px_h, py_h, m_imgs[mid], "m", px_h, py_h)
        score_cm[i, j] = sc
        rel_cm[(cid, mid)] = (rel_flip, m_to_c_if_c_unflipped)

r_cm, c_cm = linear_sum_assignment(-score_cm)
c_to_m = {c_ids[r]: m_ids[c] for r, c in zip(r_cm, c_cm)}
distractor_m = sorted(set(m_ids) - set(c_to_m.values()))

# Step 3: Pair m_j <-> e_k (relative flip) via calibrated AIA plate scale + O(2) polar FFT + Hungarian
score_me = np.zeros((10, 13), dtype=np.float64)
rel_me = {}
for i, cid in enumerate(c_ids):
    mid = c_to_m[cid]
    for j, eid in enumerate(e_ids):
        sc, rel_flip, _ = match_o2(m_imgs[mid], "m", px_h, py_h, e_imgs[eid], "e", px_e, py_e)
        score_me[i, j] = sc
        rel_me[(cid, eid)] = rel_flip

r_me, c_me = linear_sum_assignment(-score_me)
c_to_e = {c_ids[r]: e_ids[c] for r, c in zip(r_me, c_me)}
distractor_e = sorted(set(e_ids) - set(c_to_e.values()))

# Step 4: Chain all 10 epochs step-by-step from ref_t0 using spherical Westward solar rotation on the rich full-disk magnetogram |B_los|!
YY, XX = np.indices((SZ, SZ))
disk_u = (XX - CX) / R_SUN
disk_v = -(YY - CY) / R_SUN
inside_s = (disk_u ** 2 + disk_v ** 2) <= 0.94 ** 2
lat_d = np.zeros_like(disk_u)
lon_d = np.zeros_like(disk_u)
lat_d[inside_s] = np.arcsin(np.clip(disk_v[inside_s], -1, 1))
cos_lat = np.maximum(np.cos(lat_d), 1e-4)
lon_d[inside_s] = np.arcsin(np.clip(disk_u[inside_s] / cos_lat[inside_s], -1, 1))

# Precompute spherical-shift remap coordinates for +1.70 deg Westward (1 three-hour step!)
d_rad = np.radians(1.70)
lon_src = lon_d - d_rad
valid_step = inside_s & (np.abs(lon_src) < np.radians(82.0))
xs_step = (CX + R_SUN * np.cos(lat_d) * np.sin(lon_src)).astype(np.float32)
ys_step = (CY - R_SUN * np.sin(lat_d)).astype(np.float32)


def shift_sphere_1step(im, border_val=128):
    w = cv2.remap(im, xs_step, ys_step, cv2.INTER_LINEAR, borderValue=border_val)
    return np.where(valid_step, w, border_val).astype(np.uint8)


# Precompute |B_los| polar features for both flip hypotheses of all 10 matched magnetograms
m_feats = {}
for cid in c_ids:
    mid = c_to_m[cid]
    for fl in (False, True):
        im_u = cv2.flip(m_imgs[mid], 1) if fl else m_imgs[mid]
        m_feats[(cid, fl)] = polar_feat(im_u, px_h, py_h, "m")

curr_m_north = ref_m.copy()
used = set()
chronological_order = []
triplets = {}

for step in range(10):
    pred_next_m = shift_sphere_1step(curr_m_north, border_val=128)
    fp_pred = polar_feat(pred_next_m, px_h, py_h, "m")
    best = (-1.0, None, False, 0.0)
    for cid in c_ids:
        if cid in used:
            continue
        for m_mir in (False, True):
            sc, ang_to_north = corr_1d(fp_pred, m_feats[(cid, m_mir)])
            if sc > best[0]:
                best = (sc, cid, m_mir, ang_to_north)
    _, cid, m_mir, ang_m_to_north = best
    used.add(cid)
    chronological_order.append(cid)

    mid = c_to_m[cid]
    eid = c_to_e[cid]
    # Exact c_mirrored and e_mirrored from relative flip parity!
    rel_flip_cm, _ = rel_cm[(cid, mid)]
    c_mir = bool(m_mir ^ rel_flip_cm)
    rel_flip_me = rel_me[(cid, eid)]
    e_mir = bool(m_mir ^ rel_flip_me)

    # Exact canonical m_to_c_roll_deg between un-mirrored m and un-mirrored c!
    im_cu = cv2.flip(c_imgs[cid], 1) if c_mir else c_imgs[cid]
    im_mu = cv2.flip(m_imgs[mid], 1) if m_mir else m_imgs[mid]
    _, m_to_c_roll = corr_1d(polar_feat(im_cu, px_h, py_h, "c"), polar_feat(im_mu, px_h, py_h, "m"))

    # Align m_unflip to Solar North Up (CCW by ang_m_to_north) and check signed Zeeman polarity against pred_next_m!
    M_north = cv2.getRotationMatrix2D((CX, CY), ang_m_to_north, 1.0)
    m_aligned = cv2.warpAffine(im_mu, M_north, (SZ, SZ), flags=cv2.INTER_CUBIC, borderValue=128)
    mask_in = valid_step & (np.abs(pred_next_m.astype(np.float32) - 128.0) > 18.0)
    a_s = pred_next_m[mask_in].astype(np.float32) - 128.0
    b_s = m_aligned[mask_in].astype(np.float32) - 128.0
    signed_corr = float((a_s * b_s).sum() / (np.linalg.norm(a_s) * np.linalg.norm(b_s) + 1e-8))
    pol_inv = bool(signed_corr < 0.0)
    # Restore true polarity for next step's reference template!
    curr_m_north = (255 - m_aligned).astype(np.uint8) if pol_inv else m_aligned

    triplets[cid] = {
        "c_mirrored": c_mir,
        "magnetogram": mid,
        "m_mirrored": m_mir,
        "polarity_inverted": pol_inv,
        "euv171": eid,
        "e_mirrored": e_mir,
        "m_to_c_roll_deg": round(float(m_to_c_roll) % 360.0, 2),
    }

ans = {
    "chronological_order": chronological_order,
    "distractor_magnetograms": distractor_m,
    "distractor_euv171": distractor_e,
    "triplets": {k: triplets[k] for k in sorted(triplets.keys())},
}
(ws / "answer.json").write_text(json.dumps(ans, indent=2) + "\n", encoding="utf-8")
PY
