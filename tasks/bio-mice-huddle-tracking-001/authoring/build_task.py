#!/usr/bin/env python3
"""Deterministic asset builder for vle/bio-mice-huddle-tracking-001.

Reproduces the two strictly disjoint 1801-frame (45.025 s, 40 fps, 600x686) silent H.264
laboratory videos (clip_a.mp4, clip_b.mp4), endpoint coordinate manifest (mice.json), and
bijective ground truth (tests/gt.json) from the CC-BY-4.0 Nature Methods (2026) UDMT
benchmark (Zenodo 14580256: mice_10_600x686_40Hz_6min.mp4; Zenodo 20355567:
Annotation/10-mice-1207-full/gt/gt.txt).

Clip selection uses purely objective geometric criteria with zero solver-based filtering:
the first two strictly disjoint (gap >= 300 frames) 1801-frame (45.025 s, 6-step) annotated
intervals whose start and end frames have all 10 mice mutually separated by >= 42 px
(gt 3->9 = video frames 600..2400; gt 16->22 = video frames 4500..6300).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2

CLIPS = [
    ("clip_a", 3, 9, 600, 2400),
    ("clip_b", 16, 22, 4500, 6300),
]
SHUFFLE_SEED = 2026123117


def get_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_gt_centers(gt_txt: Path) -> dict[int, dict[int, tuple[float, float]]]:
    by_f: dict[int, dict[int, tuple[float, float]]] = defaultdict(dict)
    for line in gt_txt.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        f, tid, x, y, w, h = [float(v) for v in line.split(",")[:6]]
        by_f[int(f)][int(tid)] = (round(x + w / 2.0, 2), round(y + h / 2.0, 2))
    return by_f


def build(raw_video: Path, gt_txt: Path, task_dir: Path) -> None:
    by_f = load_gt_centers(gt_txt)
    assets_dir = task_dir / "environment/assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg()

    rng = random.Random(SHUFFLE_SEED)
    mice_meta: dict[str, object] = {}
    gt_matches: dict[str, dict[str, str]] = {}
    manifest: dict[str, object] = {
        "source_video": "Zenodo 14580256 / mice_10_600x686_40Hz_6min.mp4",
        "source_annotations": "Zenodo 20355567 / Annotation/10-mice-1207-full/gt/gt.txt",
        "annotation_stride_frames": 300,
        "clips": {},
    }

    for cname, gf0, gf1, vf0, vf1 in CLIPS:
        out_mp4 = assets_dir / f"{cname}.mp4"
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(raw_video),
                "-vf", f"select='between(n\\,{vf0}\\,{vf1})',setpts=PTS-STARTPTS",
                "-r", "40", "-an", "-map_metadata", "-1",
                "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p",
                str(out_mp4),
            ],
            check=True,
        )
        cap = cv2.VideoCapture(str(out_mp4))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        assert n_frames == 1801 and width == 600 and height == 686, (cname, n_frames, width, height)

        tids = sorted(by_f[gf0].keys())
        assert tids == list(range(1, 11)) and sorted(by_f[gf1].keys()) == tids

        # Order start IDs M01-M10 left-to-right by x (tie-break y)
        start_order = sorted(tids, key=lambda t: (by_f[gf0][t][0], by_f[gf0][t][1]))
        # Randomly shuffle end IDs E01-E10 so zero label ordering or ID correlation exists
        end_order = list(tids)
        rng.shuffle(end_order)
        # Ensure non-identity permutation
        while sum(a == b for a, b in zip(start_order, end_order)) > 2:
            rng.shuffle(end_order)

        tid_to_eid = {tid: f"E{i:02d}" for i, tid in enumerate(end_order, 1)}
        start_coords = {f"M{i:02d}": [by_f[gf0][tid][0], by_f[gf0][tid][1]] for i, tid in enumerate(start_order, 1)}
        end_coords = {f"E{i:02d}": [by_f[gf1][tid][0], by_f[gf1][tid][1]] for i, tid in enumerate(end_order, 1)}
        clip_gt = {f"M{i:02d}": tid_to_eid[tid] for i, tid in enumerate(start_order, 1)}

        mice_meta[cname] = {
            "video": f"{cname}.mp4",
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "num_frames": n_frames,
            "start_frame": 0,
            "end_frame": n_frames - 1,
            "start_mice": start_coords,
            "end_mice": end_coords,
        }
        gt_matches[cname] = clip_gt
        manifest["clips"][cname] = {
            "gt_frames": [gf0, gf1],
            "source_video_frames": [vf0, vf1],
            "start_track_ids_M01_to_M10": start_order,
            "end_track_ids_E01_to_E10": end_order,
            "mp4_bytes": out_mp4.stat().st_size,
        }

    (assets_dir / "mice.json").write_text(json.dumps(mice_meta, indent=2) + "\n", encoding="utf-8")
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests/gt.json").write_text(json.dumps({"matches": gt_matches}, indent=2) + "\n", encoding="utf-8")
    (task_dir / "authoring").mkdir(parents=True, exist_ok=True)
    (task_dir / "authoring/provenance_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Built bio-mice-huddle-tracking-001 successfully!")
    print("GT:", json.dumps(gt_matches))
    print("Sizes:", {c: round(v["mp4_bytes"] / 1e6, 2) for c, v in manifest["clips"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-video", required=True, type=Path)
    ap.add_argument("--gt-txt", required=True, type=Path)
    ap.add_argument("--task-dir", default=Path(__file__).resolve().parents[1], type=Path)
    args = ap.parse_args()
    build(args.raw_video, args.gt_txt, args.task_dir)
