#!/usr/bin/env python3
"""Build geo-sar-optical-match-001 from real co-registered ESA Sentinel-1 RTC (VV) & Sentinel-2 L2A (RGB) imagery."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

RAW_DIR = Path(
    os.environ.get(
        "SAR_OPT_RAW_DIR",
        "/Users/niky/.gemini/antigravity/brain/c5e826e6-7b02-4d0f-98c3-5e892a20dad7/scratch/real_raw/sar_opt",
    )
)
TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"

CHIP_SZ = 224
SCENE_SZ = 448
CX = CY = (CHIP_SZ - 1) / 2.0
R_MASK = 108.0
R_IN = 100.0
SEED = 20261231

YY, XX = np.indices((CHIP_SZ, CHIP_SZ))
DISK = np.hypot(XX - CX, YY - CY) <= R_MASK
DISK_IN = np.hypot(XX - CX, YY - CY) <= R_IN


def masked_ncc(img: np.ndarray, tmpl: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    m = mask_bool.astype(np.float32)
    n_pix = float(m.sum())
    num = cv2.matchTemplate(img, tmpl, cv2.TM_CCORR)
    s1 = cv2.matchTemplate(img, m, cv2.TM_CCORR)
    s2 = cv2.matchTemplate(img * img, m, cv2.TM_CCORR)
    var = np.maximum(s2 - (s1 * s1) / n_pix, 1e-6)
    return num / np.sqrt(var)


def _feat_sar_half(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mval = float(img[DISK_IN].mean())
    rf = np.where(DISK_IN, img.astype(np.float32), mval)
    f = cv2.GaussianBlur(cv2.medianBlur(rf.astype(np.uint8), 5).astype(np.float32), (0, 0), 2.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.resize(np.hypot(gx, gy), (CHIP_SZ // 2, CHIP_SZ // 2), interpolation=cv2.INTER_AREA)
    f2 = cv2.resize(f, (CHIP_SZ // 2, CHIP_SZ // 2), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(DISK_IN.astype(np.uint8), (CHIP_SZ // 2, CHIP_SZ // 2), interpolation=cv2.INTER_NEAREST) > 0

    def norm_m(a: np.ndarray) -> np.ndarray:
        a2 = np.where(mk, a - a[mk].mean(), 0.0).astype(np.float32)
        return a2 / (float(np.linalg.norm(a2)) + 1e-6)

    return norm_m(mag), norm_m(f2), mk


def _feat_opt_half(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = bgr[:, :, 2].astype(np.float32)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = cv2.GaussianBlur(0.6 * r + 0.4 * g, (0, 0), 2.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.resize(np.hypot(gx, gy), (SCENE_SZ // 2, SCENE_SZ // 2), interpolation=cv2.INTER_AREA)
    f2 = cv2.resize(f, (SCENE_SZ // 2, SCENE_SZ // 2), interpolation=cv2.INTER_AREA)
    return mag.astype(np.float32), f2.astype(np.float32)


def main() -> None:
    s2 = cv2.imread(str(RAW_DIR / "s2_rgb.png"))
    vv = cv2.imread(str(RAW_DIR / "s1_vv.png"), cv2.IMREAD_GRAYSCALE)
    stac_meta = json.loads((RAW_DIR / "stac_meta.json").read_text(encoding="utf-8"))
    assert s2 is not None and vv is not None and s2.shape[:2] == vv.shape
    H, W = vv.shape

    # Select top 14 structurally rich, non-overlapping 448x448 scenes (each 4.48 km x 4.48 km at 10 m/px)
    cand_scenes = []
    for r in range(H // SCENE_SZ):
        for c in range(W // SCENE_SZ):
            y0, x0 = r * SCENE_SZ, c * SCENE_SZ
            om, ol = _feat_opt_half(s2[y0 : y0 + SCENE_SZ, x0 : x0 + SCENE_SZ])
            chip = np.where(DISK, vv[y0 + 112 : y0 + 336, x0 + 112 : x0 + 336], 0).astype(np.uint8)
            sm, sl, mk = _feat_sar_half(chip)
            comb = 0.65 * masked_ncc(om, sm, mk) + 0.35 * masked_ncc(ol, sl, mk)
            _, mv, _, ml = cv2.minMaxLoc(comb)
            err = float(np.hypot(ml[0] * 2 - 112, ml[1] * 2 - 112))
            if err <= 6.0:
                cand_scenes.append((float(mv), r, c, y0, x0))
    cand_scenes.sort(reverse=True)
    assert len(cand_scenes) >= 14
    chosen = cand_scenes[:14]

    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR)
    (ASSETS_DIR / "sar").mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "optical").mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    perm_sc = rng.permutation(14)

    true_meta: dict[int, dict] = {}
    distractors: list[str] = []
    prov_opt: dict[str, dict] = {}

    for oi, idx in enumerate(perm_sc, start=1):
        snr, r, c, y0, x0 = chosen[int(idx)]
        oid = f"o_{oi:02d}"
        opt_tile = s2[y0 : y0 + SCENE_SZ, x0 : x0 + SCENE_SZ].copy()
        cv2.imwrite(str(ASSETS_DIR / "optical" / f"{oid}.png"), opt_tile, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        prov_opt[oid] = {"grid_rc": [r, c], "origin_yx": [y0, x0], "role": "true" if idx < 10 else "distractor"}

        if idx < 10:
            cx = int(rng.integers(140, 309))
            cy = int(rng.integers(140, 309))
            big = vv[y0 + cy - 160 : y0 + cy + 160, x0 + cx - 160 : x0 + cx + 160]
            rot_deg = round(float(rng.uniform(0.0, 360.0)), 1)
            # Rotate raw SAR by -rot_deg CCW so rotating stored SAR CCW by +rot_deg aligns it with the Optical scene!
            M = cv2.getRotationMatrix2D((159.5, 159.5), float(-rot_deg), 1.0)
            br = cv2.warpAffine(big, M, (320, 320), flags=cv2.INTER_CUBIC, borderValue=0)
            chip = np.where(DISK, br[48:272, 48:272], 0).astype(np.uint8)
            true_meta[int(idx)] = {"optical": oid, "center_xy": [cx, cy], "azimuth_deg": rot_deg, "chip": chip}
        else:
            distractors.append(oid)

    perm_s = rng.permutation(10)
    matches_gt: dict[str, dict] = {}
    prov_sar: dict[str, dict] = {}
    for si, ti in enumerate(perm_s, start=1):
        sid = f"s_{si:02d}"
        tm = true_meta[int(ti)]
        cv2.imwrite(str(ASSETS_DIR / "sar" / f"{sid}.png"), tm["chip"], [cv2.IMWRITE_PNG_COMPRESSION, 9])
        matches_gt[sid] = {
            "optical": tm["optical"],
            "azimuth_deg": tm["azimuth_deg"],
            "center_xy": tm["center_xy"],
        }
        prov_sar[sid] = {
            "optical": tm["optical"],
            "azimuth_deg": tm["azimuth_deg"],
            "center_xy": tm["center_xy"],
        }

    gt = {
        "distractors": sorted(distractors),
        "matches": {sid: matches_gt[sid] for sid in sorted(matches_gt.keys())},
        "azimuth_tolerance_deg": 4.0,
        "center_tolerance_px": 12.0,
    }
    (TESTS_DIR / "gt.json").write_text(json.dumps(gt, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in ASSETS_DIR.rglob("*.png"))
    prov = {
        "source": "ESA Copernicus Sentinel-1 RTC (VV) & Sentinel-2 L2A (Visual RGB) via Microsoft Planetary Computer",
        "license": "CC-BY-4.0",
        "stac_metadata": stac_meta,
        "image_count": 24,
        "sar_resolution": f"{CHIP_SZ}x{CHIP_SZ}",
        "optical_resolution": f"{SCENE_SZ}x{SCENE_SZ}",
        "circular_aperture_radius_px": R_MASK,
        "total_asset_bytes": total_bytes,
        "seed": SEED,
        "optical_scenes": prov_opt,
        "sar_chips": prov_sar,
    }
    (TASK_DIR / "authoring" / "build_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Built 24 SAR-Optical PNGs ({total_bytes / 1048576:.2f} MiB)")
    print("GT distractors:", sorted(distractors))


if __name__ == "__main__":
    main()
