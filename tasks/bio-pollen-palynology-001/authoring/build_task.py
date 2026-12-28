#!/usr/bin/env python3
"""Build bio-pollen-palynology-001 from PLOS ONE CC-BY-4.0 POLEN23E real optical microscopy specimens."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

RAW_DIR = Path(
    os.environ.get(
        "POLEN23E_RAW_DIR",
        "/Users/niky/.gemini/antigravity/brain/c5e826e6-7b02-4d0f-98c3-5e892a20dad7/scratch/real_raw/polen23e",
    )
)
TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"

SZ = 320
SEED = 20261229

# Visually audited, deduplicated, border-clean, sharp voucher specimens (4 refs + 3 queries per species)
CURATED = {
    "A": {
        "species": "Dipteryx alata",
        "family": "Fabaceae",
        "folder": "dipteryx",
        "refs": ["dipteryx_30.jpg", "dipteryx_20.jpg", "dipteryx_31.jpg", "dipteryx_25.jpg"],
        "queries": ["dipteryx_34.jpg", "dipteryx_27.jpg", "dipteryx_33.jpg"],
    },
    "B": {
        "species": "Qualea multiflora",
        "family": "Vochysiaceae",
        "folder": "qualea",
        "refs": ["qualea_08.jpg", "qualea_31.jpg", "qualea_13.jpg", "qualea_11.jpg"],
        "queries": ["qualea_14.jpg", "qualea_06.jpg", "qualea_28.jpg"],
    },
    "C": {
        "species": "Protium heptaphyllum",
        "family": "Burseraceae",
        "folder": "protium",
        "refs": ["protium_22.jpg", "protium_03.jpg", "protium_27.jpg", "protium_06.jpg"],
        "queries": ["protium_26.jpg", "protium_08.jpg", "protium_04.jpg"],
    },
    "D": {
        "species": "Schinus terebinthifolius",
        "family": "Anacardiaceae",
        "folder": "schinus",
        "refs": ["schinus_01.jpg", "schinus_06.jpg", "schinus_08.jpg", "schinus_27.jpg"],
        "queries": ["schinus_23.jpg", "schinus_05.jpg", "schinus_04.jpg"],
    },
}


def standardize(im: np.ndarray, rot_k: int) -> np.ndarray:
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    border = np.concatenate([gray[:6, :].ravel(), gray[-6:, :].ravel(), gray[:, :6].ravel(), gray[:, -6:].ravel()])
    bg = float(np.median(border))
    # Normalize background strictly to 220 and match interior contrast to eliminate color/stain/brightness shortcuts
    norm = gray * (220.0 / max(bg, 60.0))
    # Match grain interior contrast (pixels darker than 205) to uniform mean=130, std=36 while keeping bg ~220
    fg = norm < 200.0
    if fg.sum() > 200:
        f_vals = norm[fg]
        norm[fg] = (f_vals - float(f_vals.mean())) / (float(f_vals.std()) + 1e-6) * 36.0 + 130.0
    norm = np.clip(norm, 0, 255).astype(np.uint8)
    s = max(h, w)
    pt = (s - h) // 2
    pb = s - h - pt
    pl = (s - w) // 2
    pr = s - w - pl
    sq = cv2.copyMakeBorder(norm, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    out = cv2.resize(sq, (SZ, SZ), interpolation=cv2.INTER_CUBIC)
    if rot_k % 4:
        out = np.rot90(out, rot_k % 4).copy()
    return out


def main() -> None:
    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR)
    ref_dir = ASSETS_DIR / "reference"
    qry_dir = ASSETS_DIR / "queries"
    ref_dir.mkdir(parents=True, exist_ok=True)
    qry_dir.mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    provenance_refs = {}
    query_pool = []

    for label, spec in CURATED.items():
        for idx, fname in enumerate(spec["refs"], start=1):
            src = RAW_DIR / spec["folder"] / fname
            im = cv2.imread(str(src))
            assert im is not None, f"Missing {src}"
            rot_k = int(rng.integers(0, 4))
            out = standardize(im, rot_k)
            out_name = f"{label}_{idx}.png"
            cv2.imwrite(str(ref_dir / out_name), out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            provenance_refs[out_name] = {
                "label": label,
                "species": spec["species"],
                "source_file": fname,
                "native_size": f"{im.shape[1]}x{im.shape[0]}",
                "rot90_k": rot_k,
            }
        for fname in spec["queries"]:
            query_pool.append((label, spec["species"], spec["folder"], fname))

    perm = rng.permutation(len(query_pool))
    predictions_gt = {}
    provenance_queries = {}
    for slot, pi in enumerate(perm, start=1):
        label, species, folder, fname = query_pool[int(pi)]
        src = RAW_DIR / folder / fname
        im = cv2.imread(str(src))
        assert im is not None, f"Missing {src}"
        rot_k = int(rng.integers(0, 4))
        out = standardize(im, rot_k)
        qid = f"q_{slot:02d}"
        cv2.imwrite(str(qry_dir / f"{qid}.png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        predictions_gt[qid] = label
        provenance_queries[qid] = {
            "label": label,
            "species": species,
            "source_file": fname,
            "native_size": f"{im.shape[1]}x{im.shape[0]}",
            "rot90_k": rot_k,
        }

    gt = {"predictions": predictions_gt}
    (TESTS_DIR / "gt.json").write_text(json.dumps(gt, indent=2) + "\n", encoding="utf-8")

    # Also write oracle solve.sh matching VLE microscopy convention (e.g. bio-bioscan-cryptic-001)
    solve_sh = TASK_DIR / "solution" / "solve.sh"
    solve_sh.parent.mkdir(parents=True, exist_ok=True)
    solve_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        'WORKSPACE_DIR="${VLE_WORKSPACE_DIR:-/workspace}"\n'
        'mkdir -p "${WORKSPACE_DIR}"\n\n'
        'cat <<\'EOF\' > "${WORKSPACE_DIR}/answer.json"\n'
        + json.dumps(gt, indent=2)
        + "\nEOF\n",
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in ASSETS_DIR.rglob("*.png"))
    prov = {
        "dataset": "POLEN23E (Brazilian Savannah Pollen Grains, PLOS ONE 2016)",
        "doi_paper": "10.1371/journal.pone.0157044",
        "doi_data": "10.6084/m9.figshare.1525086.v1",
        "license": "CC-BY-4.0",
        "image_count": 28,
        "resolution": f"{SZ}x{SZ}",
        "total_asset_bytes": total_bytes,
        "seed": SEED,
        "references": provenance_refs,
        "queries": provenance_queries,
    }
    (TASK_DIR / "authoring" / "build_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Built 28 POLEN23E PNGs ({total_bytes / 1048576:.2f} MiB)")
    print("GT predictions:", predictions_gt)


if __name__ == "__main__":
    main()
