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
from scipy.optimize import linear_sum_assignment

ws = Path(sys.argv[1])
SZ = 224
CX = CY = (SZ - 1) / 2.0
yy, xx = np.indices((SZ, SZ))
DISK_IN = np.hypot(xx - CX, yy - CY) <= 100.0


def masked_ncc(img, tmpl, mask_bool):
    m = mask_bool.astype(np.float32)
    n_pix = float(m.sum())
    num = cv2.matchTemplate(img, tmpl, cv2.TM_CCORR)
    s1 = cv2.matchTemplate(img, m, cv2.TM_CCORR)
    s2 = cv2.matchTemplate(img * img, m, cv2.TM_CCORR)
    var = np.maximum(s2 - (s1 * s1) / n_pix, 1e-6)
    return num / np.sqrt(var)


def feat_sar(img, rot_deg, scale=1.0):
    M = cv2.getRotationMatrix2D((CX, CY), float(rot_deg), 1.0)
    r = cv2.warpAffine(img, M, (SZ, SZ), flags=cv2.INTER_CUBIC, borderValue=0)
    mval = float(r[DISK_IN].mean())
    rf = np.where(DISK_IN, r.astype(np.float32), mval)
    f = cv2.GaussianBlur(cv2.medianBlur(rf.astype(np.uint8), 5).astype(np.float32), (0, 0), 2.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if scale != 1.0:
        nsz = int(round(SZ * scale))
        mag = cv2.resize(mag, (nsz, nsz), interpolation=cv2.INTER_AREA)
        f = cv2.resize(f, (nsz, nsz), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(DISK_IN.astype(np.uint8), (nsz, nsz), interpolation=cv2.INTER_NEAREST) > 0
    else:
        mk = DISK_IN

    def norm_m(a):
        a2 = np.where(mk, a - a[mk].mean(), 0.0).astype(np.float32)
        return a2 / (float(np.linalg.norm(a2)) + 1e-6)

    return norm_m(mag), norm_m(f), mk


def feat_opt(bgr, scale=1.0):
    r = bgr[:, :, 2].astype(np.float32)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = cv2.GaussianBlur(0.6 * r + 0.4 * g, (0, 0), 2.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if scale != 1.0:
        nh, nw = int(round(bgr.shape[0] * scale)), int(round(bgr.shape[1] * scale))
        mag = cv2.resize(mag, (nw, nh), interpolation=cv2.INTER_AREA)
        f = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
    return mag.astype(np.float32), f.astype(np.float32)


s_ids = [f"s_{i:02d}" for i in range(1, 11)]
o_ids = [f"o_{i:02d}" for i in range(1, 15)]
sar_imgs = {k: cv2.imread(str(ws / "sar" / f"{k}.png"), cv2.IMREAD_GRAYSCALE) for k in s_ids}
opt_imgs = {k: cv2.imread(str(ws / "optical" / f"{k}.png")) for k in o_ids}

opt_c = {k: feat_opt(im, scale=0.5) for k, im in opt_imgs.items()}
opt_f = {k: feat_opt(im, scale=1.0) for k, im in opt_imgs.items()}

# Stage 1: Coarse 0.5x structural cross-modal registration every 6 deg + Hungarian bijection
score_mat = np.zeros((10, 14), dtype=np.float64)
coarse_ang = {}
for i, sid in enumerate(s_ids):
    s_rots_c = [(ang, *feat_sar(sar_imgs[sid], ang, scale=0.5)) for ang in range(0, 360, 6)]
    for j, oid in enumerate(o_ids):
        om, ol = opt_c[oid]
        best = (-1e9, 0.0)
        for ang, sm, sl, mk in s_rots_c:
            comb = 0.65 * masked_ncc(om, sm, mk) + 0.35 * masked_ncc(ol, sl, mk)
            _, mv, _, _ = cv2.minMaxLoc(comb)
            if mv > best[0]:
                best = (float(mv), float(ang))
        score_mat[i, j] = best[0]
        coarse_ang[(sid, oid)] = best[1]

ri, ci = linear_sum_assignment(-score_mat)
matched_o = set()
matches = {}

# Stage 2: Full-resolution 1.0 deg refinement on matched pairs
for r, c in zip(ri, ci):
    sid, oid = s_ids[r], o_ids[c]
    matched_o.add(oid)
    ang0 = coarse_ang[(sid, oid)]
    om, ol = opt_f[oid]
    best = (-1e9, ang0, 224.0, 224.0)
    for da in np.arange(-6.0, 6.5, 1.0):
        ang = (ang0 + da) % 360.0
        sm, sl, mk = feat_sar(sar_imgs[sid], ang, scale=1.0)
        comb = 0.65 * masked_ncc(om, sm, mk) + 0.35 * masked_ncc(ol, sl, mk)
        _, mv, _, ml = cv2.minMaxLoc(comb)
        if mv > best[0]:
            best = (float(mv), ang, float(ml[0] + 111.5), float(ml[1] + 111.5))
    matches[sid] = {
        "optical": oid,
        "azimuth_deg": round(float(best[1]) % 360.0, 2),
        "center_xy": [round(best[2], 2), round(best[3], 2)],
    }

ans = {
    "distractors": sorted(set(o_ids) - matched_o),
    "matches": {k: matches[k] for k in sorted(matches.keys())},
}
(ws / "answer.json").write_text(json.dumps(ans, indent=2) + "\n", encoding="utf-8")
PY
