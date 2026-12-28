#!/usr/bin/env python3
"""Build geo-goes-cyclone-001 from real NOAA GOES-16 ABI 1-minute mesoscale scans of Hurricane Milton (Oct 8, 2024)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

RAW_DIR = Path(
    os.environ.get(
        "GOES_RAW_DIR",
        "/Users/niky/.gemini/antigravity/brain/c5e826e6-7b02-4d0f-98c3-5e892a20dad7/scratch/real_raw/goes16_milton",
    )
)
TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"

SZ = 320
CX = CY = (SZ - 1) / 2.0
R_MASK = 152.0
FPS = 6
SEED = 20261231

YY, XX = np.indices((SZ, SZ))
DISK = np.hypot(XX - CX, YY - CY) <= R_MASK


def make_query_frame(im500: np.ndarray, dx: int, dy: int, rot_deg: float, mirrored: bool) -> np.ndarray:
    x0 = int(round(90 + dx))
    y0 = int(round(90 + dy))
    c = im500[y0 : y0 + SZ, x0 : x0 + SZ]
    # Rotate raw by -rot_deg CCW, then optional horizontal flip ->
    # Solver undo: horizontally flip if mirrored, then rotate CCW by +rot_deg to align onto reference IR!
    M = cv2.getRotationMatrix2D((CX, CY), float(-rot_deg), 1.0)
    r = cv2.warpAffine(c, M, (SZ, SZ), flags=cv2.INTER_CUBIC, borderValue=0)
    if mirrored:
        r = cv2.flip(r, 1)
    return np.where(DISK, r, 0).astype(np.uint8)


def main() -> None:
    manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
    irs = [cv2.imread(str(RAW_DIR / f"ir_{i:03d}.png"), cv2.IMREAD_GRAYSCALE) for i in range(100)]
    wvs = [cv2.imread(str(RAW_DIR / f"wv_{i:03d}.png"), cv2.IMREAD_GRAYSCALE) for i in range(100)]
    dwvs = [cv2.imread(str(RAW_DIR / "dist_wv" / f"dwv_{i:03d}.png"), cv2.IMREAD_GRAYSCALE) for i in range(22)]
    assert all(x is not None for x in irs + wvs + dwvs)

    # Reference 100-frame continuous Thermal-IR (Band 13, 10.3 um) storm video
    ref_ir = [np.where(DISK, im[90:410, 90:410], 0).astype(np.uint8) for im in irs]

    # 8 true 10-minute Water-Vapor (Band 08, 6.2 um) clips + 2 real out-of-window distractor clips (from 2h later!)
    starts = [4, 16, 28, 40, 52, 64, 76, 86]
    cands = [("true", st, wvs[st : st + 10]) for st in starts] + [
        ("dist", -1, dwvs[0:10]),
        ("dist", -2, dwvs[12:22]),
    ]

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(cands))

    raw_frames: list[np.ndarray] = list(ref_ir)
    black = np.zeros((SZ, SZ), dtype=np.uint8)
    distractors: list[str] = []
    matches_gt: dict[str, dict] = {}
    prov_queries: dict[str, dict] = {}

    for slot, pi in enumerate(perm, start=1):
        qid = f"q_{slot:02d}"
        kind, st, seq = cands[int(pi)]
        dx = int(rng.integers(-34, 35))
        dy = int(rng.integers(-34, 35))
        rot_deg = round(float(rng.uniform(0.0, 360.0)), 1)
        mirrored = bool(rng.integers(0, 2))
        reversed_flag = bool(rng.integers(0, 2))
        direction = "reversed" if reversed_flag else "forward"

        clip = [make_query_frame(im, dx, dy, rot_deg, mirrored) for im in seq]
        if reversed_flag:
            clip = clip[::-1]

        raw_frames.extend([black, black])
        raw_frames.extend(clip)

        if kind == "true":
            matches_gt[qid] = {
                "start_frame": int(st),
                "direction": direction,
                "mirrored": mirrored,
                "azimuth_deg": rot_deg,
            }
        else:
            distractors.append(qid)

        prov_queries[qid] = {
            "role": "true" if kind == "true" else "distractor_2h_later",
            "start_frame": int(st) if kind == "true" else None,
            "start_utc": manifest["timestamps"][st] if kind == "true" else "202428220xx",
            "crop_offset_dx_dy": [dx, dy],
            "direction": direction,
            "mirrored": mirrored,
            "azimuth_deg": rot_deg,
        }

    assert len(raw_frames) == 220
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = ASSETS_DIR / "input.mp4"

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "gray",
        "-s", f"{SZ}x{SZ}", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-map_metadata", "-1", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, err = proc.communicate(b"".join(f.tobytes() for f in raw_frames))
    assert proc.returncode == 0, f"ffmpeg failed: {err.decode(errors='replace')}"

    gt = {
        "distractors": sorted(distractors),
        "matches": {k: matches_gt[k] for k in sorted(matches_gt.keys())},
        "start_frame_tolerance": 2,
        "azimuth_tolerance_deg": 4.0,
    }
    (TESTS_DIR / "gt.json").write_text(json.dumps(gt, indent=2) + "\n", encoding="utf-8")

    prov = {
        "source": "NOAA GOES-16 ABI Level-1b Mesoscale Sector 2 (M2) — Category 5 Hurricane Milton (2024-10-08 17:00-20:25 UTC)",
        "bands": {
            "reference_frames_0_99": "ABI Band 13 (10.3 um Clean Longwave Thermal IR, 190-302 K brightness temperature, 1 min/frame)",
            "query_clips_q01_q10": "ABI Band 08 (6.2 um Upper-Level Tropospheric Water Vapor, 195-255 K brightness temperature, 1 min/frame)",
        },
        "license": "Public-Domain-US-Government",
        "video_spec": {
            "width": SZ, "height": SZ, "fps": FPS,
            "total_frames": len(raw_frames), "duration_sec": round(len(raw_frames) / FPS, 2),
            "file_bytes": mp4_path.stat().st_size,
        },
        "seed": SEED,
        "queries": prov_queries,
    }
    (TASK_DIR / "authoring" / "build_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Built {mp4_path} ({mp4_path.stat().st_size / 1048576:.2f} MiB, {len(raw_frames)} frames)")
    print("GT distractors:", sorted(distractors))


if __name__ == "__main__":
    main()
