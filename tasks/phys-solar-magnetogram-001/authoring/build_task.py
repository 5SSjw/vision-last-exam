#!/usr/bin/env python3
"""Build phys-solar-magnetogram-001 v2 from real NASA SDO/HMI & SDO/AIA (HMIIC, HMIB, AIA 171A) observations."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

RAW_DIR = Path(
    os.environ.get(
        "SDO_V2_RAW_DIR",
        "/Users/niky/.gemini/antigravity/brain/c5e826e6-7b02-4d0f-98c3-5e892a20dad7/scratch/real_raw/sdo_v2",
    )
)
TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"

SZ = 640
CX = CY = (SZ - 1) / 2.0
R_MASK_NATIVE = 448.0  # strips all NASA bottom-left browse text cleanly at 1024x1024
R_MASK_OUT = 278.0
SEED = 20261229

Y0, X0 = np.indices((1024, 1024))
DISK_NATIVE = np.hypot(X0 - 511.5, Y0 - 511.5) <= R_MASK_NATIVE
YY, XX = np.indices((SZ, SZ))
DISK_OUT = np.hypot(XX - CX, YY - CY) <= R_MASK_OUT


def load_clean(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert im is not None and im.shape == (1024, 1024), f"Bad image {path}"
    im_m = np.where(DISK_NATIVE, im, 0).astype(np.uint8)
    rz = cv2.resize(im_m, (SZ, SZ), interpolation=cv2.INTER_AREA)
    return np.where(DISK_OUT, rz, 0).astype(np.uint8)


def scramble(im: np.ndarray, roll_deg: float, mirrored: bool, invert_polarity: bool = False) -> np.ndarray:
    # 1. Counterclockwise rotation around disk center
    M = cv2.getRotationMatrix2D((CX, CY), float(roll_deg), 1.0)
    out = cv2.warpAffine(im, M, (SZ, SZ), flags=cv2.INTER_CUBIC, borderValue=0)
    # 2. Optional horizontal mirror reflection
    if mirrored:
        out = cv2.flip(out, 1)
    # 3. Optional Zeeman polarity inversion inside disk
    if invert_polarity:
        out = (255 - out).astype(np.uint8)
    out = np.where(DISK_OUT, out, 0).astype(np.uint8)
    return out


def save_png(path: Path, im: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), im, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    assert ok, f"Failed writing {path}"


def main() -> None:
    hmiic_files = sorted(RAW_DIR.glob("*_1024_HMIIC.jpg"))
    hmib_files = sorted(RAW_DIR.glob("*_1024_HMIB.jpg"))
    euv_files = sorted(RAW_DIR.glob("*_1024_0171.jpg"))
    assert len(hmiic_files) == len(hmib_files) == len(euv_files) == 14

    # Clean assets dir
    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR)
    (ASSETS_DIR / "continuum").mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "magnetogram").mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "euv171").mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(parents=True, exist_ok=True)

    # Index 1 is ref_t0 = 2024-05-08 00:00 UTC
    ref_idx = 1
    save_png(ASSETS_DIR / "ref_t0_continuum.png", load_clean(hmiic_files[ref_idx]))
    save_png(ASSETS_DIR / "ref_t0_magnetogram.png", load_clean(hmib_files[ref_idx]))
    save_png(ASSETS_DIR / "ref_t0_euv171.png", load_clean(euv_files[ref_idx]))

    # True 10 epochs: indices 2..11 (2024-05-08 03:00 .. 2024-05-09 06:00, exact 3h spacing)
    # Distractor 3 epochs: indices 0, 12, 13 (2024-05-07 18:00, 2024-05-09 09:00, 2024-05-09 12:00)
    true_idxs = list(range(2, 12))
    cand_idxs = [0] + list(range(2, 14))  # 13 total

    rng = np.random.default_rng(SEED)
    perm_c = rng.permutation(len(true_idxs))
    perm_m = rng.permutation(len(cand_idxs))
    perm_e = rng.permutation(len(cand_idxs))

    epoch_to_c: dict[int, dict] = {}
    epoch_to_m: dict[int, dict] = {}
    epoch_to_e: dict[int, dict] = {}

    for slot, pi in enumerate(perm_c, start=1):
        ep = true_idxs[int(pi)]
        cid = f"c_{slot:02d}"
        roll = round(float(rng.uniform(0.0, 360.0)), 2)
        mir = bool(rng.integers(0, 2))
        save_png(ASSETS_DIR / "continuum" / f"{cid}.png", scramble(load_clean(hmiic_files[ep]), roll, mir, False))
        epoch_to_c[ep] = {"id": cid, "roll": roll, "mirrored": mir, "source": hmiic_files[ep].name}

    distractor_m = []
    for slot, pi in enumerate(perm_m, start=1):
        ep = cand_idxs[int(pi)]
        mid = f"m_{slot:02d}"
        roll = round(float(rng.uniform(0.0, 360.0)), 2)
        mir = bool(rng.integers(0, 2))
        pol = bool(rng.integers(0, 2))
        save_png(ASSETS_DIR / "magnetogram" / f"{mid}.png", scramble(load_clean(hmib_files[ep]), roll, mir, pol))
        epoch_to_m[ep] = {"id": mid, "roll": roll, "mirrored": mir, "polarity_inverted": pol, "source": hmib_files[ep].name}
        if ep not in true_idxs:
            distractor_m.append(mid)

    distractor_e = []
    for slot, pi in enumerate(perm_e, start=1):
        ep = cand_idxs[int(pi)]
        eid = f"e_{slot:02d}"
        roll = round(float(rng.uniform(0.0, 360.0)), 2)
        mir = bool(rng.integers(0, 2))
        save_png(ASSETS_DIR / "euv171" / f"{eid}.png", scramble(load_clean(euv_files[ep]), roll, mir, False))
        epoch_to_e[ep] = {"id": eid, "roll": roll, "mirrored": mir, "source": euv_files[ep].name}
        if ep not in true_idxs:
            distractor_e.append(eid)

    chronological_order = [epoch_to_c[ep]["id"] for ep in true_idxs]
    triplets = {}
    for ep in true_idxs:
        ci = epoch_to_c[ep]
        mi = epoch_to_m[ep]
        ei = epoch_to_e[ep]
        # m_unflip = R(roll_m) raw, c_unflip = R(roll_c) raw => R(roll_c - roll_m) aligns m_unflip onto c_unflip!
        m_to_c_roll = round((ci["roll"] - mi["roll"]) % 360.0, 2)
        triplets[ci["id"]] = {
            "c_mirrored": ci["mirrored"],
            "magnetogram": mi["id"],
            "m_mirrored": mi["mirrored"],
            "polarity_inverted": mi["polarity_inverted"],
            "euv171": ei["id"],
            "e_mirrored": ei["mirrored"],
            "m_to_c_roll_deg": m_to_c_roll,
        }

    gt = {
        "chronological_order": chronological_order,
        "distractor_magnetograms": sorted(distractor_m),
        "distractor_euv171": sorted(distractor_e),
        "triplets": {cid: triplets[cid] for cid in sorted(triplets.keys())},
        "roll_tolerance_deg": 2.5,
    }
    (TESTS_DIR / "gt.json").write_text(json.dumps(gt, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in ASSETS_DIR.rglob("*.png"))
    prov = {
        "source": "NASA Solar Dynamics Observatory (SDO) HMI & AIA 1024-browse archive (AR 3664, 2024-05-07 to 2024-05-09)",
        "license": "Public-Domain-US-Government",
        "image_count": 39,
        "resolution": f"{SZ}x{SZ}",
        "total_asset_bytes": total_bytes,
        "ref_t0_sources": {
            "continuum": hmiic_files[ref_idx].name,
            "magnetogram": hmib_files[ref_idx].name,
            "euv171": euv_files[ref_idx].name,
        },
        "seed": SEED,
        "continuum_epochs": {str(k): v for k, v in epoch_to_c.items()},
        "magnetogram_epochs": {str(k): v for k, v in epoch_to_m.items()},
        "euv171_epochs": {str(k): v for k, v in epoch_to_e.items()},
    }
    (TASK_DIR / "authoring" / "build_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Built 39 SDO PNGs ({total_bytes / 1048576:.2f} MiB) and tests/gt.json")
    print("GT chronological_order:", chronological_order)
    print("GT distractor_magnetograms:", sorted(distractor_m))
    print("GT distractor_euv171:", sorted(distractor_e))


if __name__ == "__main__":
    main()
