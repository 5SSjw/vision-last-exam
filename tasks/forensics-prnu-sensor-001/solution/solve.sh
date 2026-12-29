#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.fft import irfft2, rfft2

WS = Path(os.environ.get("VLE_WORKSPACE_DIR", "/workspace"))
H_SENSOR = 640
W_SENSOR = 640
QSZ = 384
CAMERAS = ["CAM_01", "CAM_02", "CAM_03", "CAM_04"]
EVIDENCE_IDS = [f"E{i:02d}" for i in range(1, 13)]


def zero_mean_rc(w: np.ndarray) -> np.ndarray:
    w = w - w.mean(axis=1, keepdims=True)
    w = w - w.mean(axis=0, keepdims=True)
    return w


def wiener_dft_local(w: np.ndarray) -> np.ndarray:
    fs = np.fft.fftshift(np.fft.fft2(w))
    m2 = (fs.real * fs.real + fs.imag * fs.imag).astype(np.float32)
    s2 = float(np.mean(m2))
    v = np.full_like(m2, np.inf)
    for k in (3, 5, 7, 9):
        loc = cv2.boxFilter(m2, -1, (k, k), borderType=cv2.BORDER_REFLECT)
        v = np.minimum(v, np.maximum(loc - s2, 0.0))
    return np.fft.ifft2(np.fft.ifftshift(fs * (s2 / (v + s2 + 1e-12)))).real.astype(np.float32)


def extract_residual(img_u8: np.ndarray, h_nlm: float = 5.0) -> np.ndarray:
    den = cv2.fastNlMeansDenoising(
        img_u8, None, h=h_nlm, templateWindowSize=7, searchWindowSize=21
    )
    w = zero_mean_rc(img_u8.astype(np.float32) - den.astype(np.float32))
    return zero_mean_rc(wiener_dft_local(w))


def build_d4_bank(flat_root: Path):
    k_stack, meta = [], []
    for ci, cam in enumerate(CAMERAS):
        num = np.zeros((H_SENSOR, W_SENSOR), dtype=np.float64)
        den = np.zeros((H_SENSOR, W_SENSOR), dtype=np.float64)
        for p in sorted((flat_root / cam).glob("*.png")):
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            w = extract_residual(g, h_nlm=5.0)
            gf = g.astype(np.float64)
            num += w.astype(np.float64) * gf
            den += gf * gf
        k_base = zero_mean_rc(wiener_dft_local(zero_mean_rc((num / (den + 1e-6)).astype(np.float32))))
        for k_rot in range(4):
            kr = np.rot90(k_base, k_rot)
            for mir in (False, True):
                k_stack.append(np.fliplr(kr).copy() if mir else kr.copy())
                meta.append((ci, k_rot, mir))
    return rfft2(np.stack(k_stack, axis=0).astype(np.float32), workers=4), meta


def warp_inscribed(prod_q: np.ndarray, scale: float, tilt_deg: float):
    rad = math.radians(tilt_deg)
    ins = int(math.floor(QSZ / (scale * (abs(math.cos(rad)) + abs(math.sin(rad)))))) - 4
    c_q = (QSZ - 1) / 2.0
    c_i = (ins - 1) / 2.0
    co, si = math.cos(-rad), math.sin(-rad)
    inv_s = 1.0 / scale
    mat = np.array(
        [
            [inv_s * co, inv_s * si, c_i - inv_s * (co * c_q + si * c_q)],
            [-inv_s * si, inv_s * co, c_i - inv_s * (-si * c_q + co * c_q)],
        ],
        dtype=np.float32,
    )
    patch = cv2.warpAffine(
        prod_q, mat, (ins, ins), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    patch -= float(patch.mean())
    return patch, ins


def solve_one(q_u8: np.ndarray, kf_bank: np.ndarray, meta, scales: np.ndarray, tilts: np.ndarray) -> dict:
    prod_q = extract_residual(q_u8, h_nlm=5.0) * q_u8.astype(np.float32)
    best_score, best_state = -1.0, None
    for s in scales:
        for tdeg in tilts:
            patch, ins = warp_inscribed(prod_q, float(s), float(tdeg))
            pad = np.zeros((H_SENSOR, W_SENSOR), dtype=np.float32)
            pad[:ins, :ins] = patch
            corr = irfft2(kf_bank * np.conj(rfft2(pad)), s=(H_SENSOR, W_SENSOR), workers=4)
            vh, vw = H_SENSOR - ins + 1, W_SENSOR - ins + 1
            flat = corr[:, :vh, :vw].reshape(len(meta), -1)
            idxs = np.argmax(flat, axis=1)
            peaks = flat[np.arange(len(meta)), idxs]
            approx_pces = (peaks * np.abs(peaks)) / (np.mean(flat * flat, axis=1) + 1e-18)
            j = int(np.argmax(approx_pces))
            if float(approx_pces[j]) > best_score:
                py, px = divmod(int(idxs[j]), vw)
                best_score = float(approx_pces[j])
                best_state = (j, float(s), float(tdeg), px, py, ins)

    j0, s0, t0, px0, py0, ins0 = best_state
    ci, k_rot, mir = meta[j0]
    kf_one = kf_bank[j0]
    best_ref = (best_score, s0, t0, px0, py0, ins0)
    for ds in np.linspace(-0.005, 0.005, 11):
        sr = float(np.clip(s0 + ds, 0.88, 1.16))
        for dtg in np.linspace(-0.35, 0.35, 9):
            tr = float(np.clip(t0 + dtg, -4.0, 4.0))
            patch, ins = warp_inscribed(prod_q, sr, tr)
            pad = np.zeros((H_SENSOR, W_SENSOR), dtype=np.float32)
            pad[:ins, :ins] = patch
            valid = irfft2(kf_one * np.conj(rfft2(pad)), s=(H_SENSOR, W_SENSOR))[: H_SENSOR - ins + 1, : W_SENSOR - ins + 1]
            idx = int(np.argmax(valid))
            py, px = divmod(idx, valid.shape[1])
            pk = float(valid[py, px])
            mask = np.ones_like(valid, dtype=bool)
            mask[max(0, py - 5) : py + 6, max(0, px - 5) : px + 6] = False
            pce = (pk * abs(pk)) / (float(np.mean(valid[mask] ** 2)) + 1e-18)
            if pce > best_ref[0]:
                best_ref = (pce, sr, tr, px, py, ins)

    _, s_est, t_est, px_f, py_f, ins_f = best_ref
    cx_d = px_f + (ins_f - 1) / 2.0
    cy_d = py_f + (ins_f - 1) / 2.0
    if mir:
        cx_r, cy_r = (W_SENSOR - 1) - cx_d, cy_d
        angle_deg = (k_rot * 90.0 - t_est) % 360.0
    else:
        cx_r, cy_r = cx_d, cy_d
        angle_deg = (k_rot * 90.0 + t_est) % 360.0
    x, y = cx_r, cy_r
    for _ in range(k_rot):
        x, y = (W_SENSOR - 1) - y, x
    return {
        "camera_id": CAMERAS[ci],
        "mirrored": bool(mir),
        "angle_deg": round(float(angle_deg), 3),
        "scale": round(float(s_est), 4),
        "center_xy": [round(float(x), 2), round(float(y), 2)],
    }


def main() -> None:
    kf_bank, meta = build_d4_bank(WS / "flatfields")
    scales = np.arange(0.90, 1.141, 0.0045)
    tilts = np.arange(-3.5, 3.51, 0.35)
    out = {"evidence": {}}
    for eid in EVIDENCE_IDS:
        q = cv2.imread(str(WS / "evidence" / f"{eid}.png"), cv2.IMREAD_GRAYSCALE)
        out["evidence"][eid] = solve_one(q, kf_bank, meta, scales, tilts)
    (WS / "answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PY
