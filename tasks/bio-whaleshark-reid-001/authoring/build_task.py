#!/usr/bin/env python3
"""Deterministic asset builder for vle/bio-whaleshark-reid-001 (Open-Set Multi-Year Photo-ID).

Reproduces the 72 gallery (G01-G72) and 32 query (Q01-Q32: 24 recaptured + 8 uncatalogued NONE)
left-flank whale shark images from the official LILA BC / Wild Me Whale Shark ID archive
(CDLA-Permissive-1.0). Selection uses only objective criteria (viewpoint == 'left', single-shark
frame, bounding box >= 650x220 px, dated 2010-2020 encounters, cross-year recapture separation
1-5 years for matched pairs, visual audit for strict zero divers/faces/logos) with zero VLM or
solver-based scene filtering.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2

MATCHED_24 = [
    "bb27ae2e", "e26305d0", "1ff27bf9", "21027863",
    "95e2f184", "a785af89", "672dbdf0", "96583bb9",
    "bc57a667", "a7a1965c", "d02b4261", "aedfdac4",
    "058c2047", "d638c399", "b2ec24c6",
    "2fa8a4bb", "341569f2", "3f47e775", "69f95579",
    "791b3b3e", "952e5077", "9e360c34", "b68ab3d0",
    "c0ff5120",
]
# 8 visually audited clean 2017-2019 Ningaloo left-flank sharks strictly absent from gallery
UNMATCHED_8 = [
    "0d0160ac", "e24ef44c", "f8433e57", "57bc1889",
    "e533ee6d", "be434349", "1d372763", "ecec2054",
]
# 12 additional visually audited clean 2015-2017 distractors (zero divers/faces)
EXTRA_DIST_12 = [
    "4bf26c00", "65b576f8", "cca77495", "ffb923bd",
    "62f461c0", "f93c2b81", "ebc20e8a", "94c078c8",
    "e91aa226", "ef0a201a", "8e2646ba", "8b066c82",
]
DIST_EXCLUDE = {"f1490c88", "7cd6c6f1", "25478344", "056fc114"}
SHUFFLE_SEED = 2026123103


def clean_flank_crop(img_path: Path, bbox: list[float], max_w: int = 640):
    im = cv2.imread(str(img_path))
    if im is None:
        raise RuntimeError(f"Failed to read {img_path}")
    H, W = im.shape[:2]
    x, y, w, h = bbox
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(W, int(x + w))
    # Remove bottom 12-13% of raw frames so dive-boat copyright strips never appear.
    y1 = min(int(H * 0.87), int(y + h))
    if y1 - y0 < 120:
        y1 = min(int(H * 0.91), int(y + h))
    crop = im[y0:y1, x0:x1]
    if crop.shape[1] > max_w:
        scale = max_w / crop.shape[1]
        crop = cv2.resize(
            crop,
            (max_w, max(1, int(round(crop.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return crop


def build(raw_coco_dir: Path, task_dir: Path) -> None:
    ann = json.loads((raw_coco_dir / "annotations/instances_train2020.json").read_text(encoding="utf-8"))
    img_by_id = {im["id"]: im for im in ann["images"]}
    img_ann_cnt = Counter(a["image_id"] for a in ann["annotations"])

    by_name = defaultdict(list)
    for a in ann["annotations"]:
        if a.get("viewpoint") == "left" and a.get("name") and img_ann_cnt[a["image_id"]] == 1:
            im = img_by_id[a["image_id"]]
            x, y, w, h = a["bbox"]
            dc = str(im.get("date_captured", ""))
            yr = dc[:4] if dc[:4].isdigit() else "0"
            if w >= 650 and h >= 220 and 2010 <= int(yr) <= 2020:
                by_name[a["name"]].append((int(yr), dc, im["file_name"], a["bbox"]))

    def resolve_pref(pref: str) -> str:
        hits = [n for n in by_name if n.startswith(pref)]
        assert len(hits) == 1, f"Expected unique match for {pref}, got {hits}"
        return hits[0]

    matched_records = []
    used_names = set()
    for pref in MATCHED_24:
        nm = resolve_pref(pref)
        used_names.add(nm)
        rows = by_name[nm]
        yrs = sorted(set(r[0] for r in rows))
        r1 = sorted([r for r in rows if r[0] == yrs[0]], key=lambda x: -(x[3][2] * x[3][3]))[0]
        r2 = sorted([r for r in rows if r[0] == yrs[-1]], key=lambda x: -(x[3][2] * x[3][3]))[0]
        matched_records.append((nm, yrs[0], yrs[-1], r1, r2))

    unmatched_records = []
    for pref in UNMATCHED_8:
        nm = resolve_pref(pref)
        assert nm not in used_names
        used_names.add(nm)
        rows = by_name[nm]
        yrs = sorted(set(r[0] for r in rows))
        r_late = sorted([r for r in rows if r[0] == yrs[-1]], key=lambda x: -(x[3][2] * x[3][3]))[0]
        unmatched_records.append((nm, yrs[-1], r_late))

    extra_dist_records = []
    for pref in EXTRA_DIST_12:
        nm = resolve_pref(pref)
        assert nm not in used_names
        used_names.add(nm)
        rows = by_name[nm]
        yrs = sorted(set(r[0] for r in rows))
        r_early = sorted([r for r in rows if r[0] == yrs[0]], key=lambda x: -(x[3][2] * x[3][3]))[0]
        extra_dist_records.append((nm, nm[:8], yrs[0], r_early))

    dist_pool = []
    for nm, rows in by_name.items():
        if nm in used_names or nm[:8] in DIST_EXCLUDE:
            continue
        yrs = sorted(set(r[0] for r in rows))
        if len(yrs) == 1 and 2013 <= yrs[0] <= 2019:
            r1 = sorted(rows, key=lambda x: -(x[3][2] * x[3][3]))[0]
            dist_pool.append((nm, nm[:8], yrs[0], r1))
    dist_pool.sort(key=lambda x: (-(x[3][3][2] * x[3][3][3]), x[1]))
    distractors_48 = dist_pool[:36] + extra_dist_records
    assert len(distractors_48) == 48

    gal_dir = task_dir / "environment/assets/gallery"
    qry_dir = task_dir / "environment/assets/queries"
    for d in (gal_dir, qry_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.jpg"):
            old.unlink()

    gal_items = [
        ("matched", i, rec[0], rec[1], rec[3][2], clean_flank_crop(raw_coco_dir / "images/train2020" / rec[3][2], rec[3][3]))
        for i, rec in enumerate(matched_records)
    ] + [
        ("dist", j, rec[0], rec[2], rec[3][2], clean_flank_crop(raw_coco_dir / "images/train2020" / rec[3][2], rec[3][3]))
        for j, rec in enumerate(distractors_48)
    ]
    qry_items = [
        ("matched", i, rec[0], rec[2], rec[4][2], clean_flank_crop(raw_coco_dir / "images/train2020" / rec[4][2], rec[4][3]))
        for i, rec in enumerate(matched_records)
    ] + [
        ("unmatched", j, rec[0], rec[1], rec[2][2], clean_flank_crop(raw_coco_dir / "images/train2020" / rec[2][2], rec[2][3]))
        for j, rec in enumerate(unmatched_records)
    ]

    # Verify strict individual disjointness across all 80 biological sharks
    gal_uuids = {it[2] for it in gal_items}
    unm_uuids = {it[2] for it in qry_items if it[0] == "unmatched"}
    assert len(gal_uuids) == 72 and len(unm_uuids) == 8 and gal_uuids.isdisjoint(unm_uuids)

    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(gal_items)
    rng.shuffle(qry_items)

    idx_to_gid = {}
    manifest = {"gallery": {}, "queries": {}}
    for gi, (kind, idx, nm, yr, fn, im) in enumerate(gal_items, 1):
        gid = f"G{gi:02d}"
        if kind == "matched":
            idx_to_gid[idx] = gid
        cv2.imwrite(str(gal_dir / f"{gid}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        manifest["gallery"][gid] = {
            "role": kind,
            "individual_uuid": nm,
            "year": yr,
            "source_file": fn,
            "shape": [int(im.shape[0]), int(im.shape[1])],
        }

    gt = {}
    for qi, (kind, idx, nm, yr, fn, im) in enumerate(qry_items, 1):
        qid = f"Q{qi:02d}"
        target = idx_to_gid[idx] if kind == "matched" else "NONE"
        gt[qid] = target
        cv2.imwrite(str(qry_dir / f"{qid}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        manifest["queries"][qid] = {
            "role": kind,
            "matched_gallery": target,
            "individual_uuid": nm,
            "year": yr,
            "source_file": fn,
            "shape": [int(im.shape[0]), int(im.shape[1])],
        }

    (task_dir / "tests/gt.json").write_text(json.dumps({"matches": gt}, indent=2) + "\n", encoding="utf-8")
    (task_dir / "authoring/provenance_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Rebuilt {len(gal_items)} gallery and {len(qry_items)} query images (24 matched + 8 NONE) into {task_dir}")
    print("GT preview:", gt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-coco-dir", required=True, type=Path)
    ap.add_argument("--task-dir", default=Path(__file__).resolve().parents[1], type=Path)
    args = ap.parse_args()
    build(args.raw_coco_dir, args.task_dir)
