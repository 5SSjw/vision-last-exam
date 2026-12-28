# 4D Spatiotemporal Cross-Spectral Tropical Cyclone Video Synchronization

You are given a silent grayscale geostationary weather satellite video at `/workspace/input.mp4` (`320×320`, `6 fps`, `220` frames total, `0` audio streams), recording a Category 5 tropical cyclone at exact `1.0 minute/frame` physical cadence inside a circular viewport aperture (`R = 152 px` centered at `(159.5, 159.5)`).

## Video Structure

- **Reference Thermal-IR sequence (0-based frames `[0, 99]`, 100 frames = 100 continuous minutes):**
  - Clean Longwave Thermal Infrared (`10.3 µm`, cold overshooting cloud tops bright, warm pinhole eye and ocean surface dark) in true chronological (`forward`) order, un-mirrored, and North-Up (`0°`).
- **Candidate Upper-Level Water-Vapor query clips (`q_01` .. `q_10`, 10 clips of 10 frames = 10 minutes each):**
  - Each clip is preceded by **`2` solid-black separator frames** (all pixels `0`).
  - For `k = 0..9`, query clip `q_{k+1:02d}` occupies exact 0-based frame indices `[100 + 12*k + 2, 100 + 12*k + 11]` (inclusive, 10 frames per clip), and frames `100 + 12*k` and `100 + 12*k + 1` are black separators.
  - All 10 query clips are recorded in a different atmospheric channel (**`6.2 µm` Upper-Level Tropospheric Water Vapor**, opaque to the warm ocean surface).
  - Exactly **`8`** query clips come from distinct 10-minute windows strictly inside the 100-minute Thermal-IR reference (`start_frame` in `0..90`, where `start_frame` is the 0-based reference frame index matching the **earliest chronological frame** of that 10-minute clip).
  - Exactly **`2`** query clips are **out-of-window distractors** captured ~2 hours later during the same storm (same hurricane eye structure, zero temporal overlap with frames `0..99`).

## Exact Per-Clip Geometric & Temporal Scrambling

Every query clip `q_k` was generated from its 10 chronological native `6.2 µm` Water-Vapor frames by applying the following four operations **in this exact order**:

1. **Unknown sub-window crop translation (`±34 px` in `x` and `y`)** relative to the reference Thermal-IR viewport — so the cyclone pinhole eye is **NOT** located at the circular aperture center `(159.5, 159.5)` and must be tracked/re-centered before rotational registration.
2. **Clockwise in-plane rotation by `azimuth_deg`** (equivalently `cv2.getRotationMatrix2D((159.5, 159.5), -azimuth_deg, 1.0)`), so that rotating the un-flipped query clip **counterclockwise** by `+azimuth_deg` in `[0, 360)` (standard OpenCV image coordinates, `+x` right, `+y` down) aligns its orientation to North-Up (`0°`, matching the Thermal-IR reference).
3. **Optional horizontal mirror reflection** (`cv2.flip(img, 1)`, left-to-right flip) if `mirrored = true`, or unchanged if `mirrored = false`. *(Note: both `mirrored` and temporal reversal invert the apparent eyewall spin direction, so spin chirality alone only determines `mirrored XOR reversed`; matching the true 4D convective evolution against frames `0..99` is required to decouple them.)*
4. **Optional temporal reversal** of the 10-frame sequence if `direction = "reversed"`, or unchanged chronological order if `direction = "forward"`.

## Required Output

Write your final answer strictly to `/workspace/answer.json` matching this exact schema (synthetic placeholders shown — do not copy values):

```json
{
  "distractors": ["q_09", "q_10"],
  "matches": {
    "q_01": {
      "start_frame": 10,
      "direction": "forward",
      "mirrored": false,
      "azimuth_deg": 123.4
    },
    "q_02": {
      "start_frame": 25,
      "direction": "reversed",
      "mirrored": true,
      "azimuth_deg": 45.0
    }
  }
}
```

### Strict Grading Rules

The offline verifier assigns binary reward `1` if and only if **all** of the following hold (otherwise `0`):

1. Top-level JSON object contains **only** the two keys `"distractors"` and `"matches"` (rejecting missing, extra, duplicate, or whitespace-colliding keys).
2. `"distractors"` is a list of 2 distinct clip IDs from `q_01..q_10` matching the exact 2 out-of-window distractors (order-independent) and disjoint from `"matches"`.
3. `"matches"` contains **exactly** the 8 true in-window clip IDs (union with `"distractors"` equals `q_01..q_10`), each mapping to an object with **only** the 4 keys:
   - `"start_frame"`: exact integer in `[0, 90]` within `|start_frame - gt_start_frame| <= 2` (inclusive),
   - `"direction"`: exact string `"forward"` or `"reversed"` matching ground truth,
   - `"mirrored"`: exact JSON boolean `true` or `false` matching ground truth,
   - `"azimuth_deg"`: finite number in `[0, 360)` with circular angular error `<= 4.0` degrees (inclusive, evaluated without pre-threshold rounding).
4. All `2 / 2` distractors and all `8 / 8` matched clips pass every check simultaneously.
