# Cross-Modal Spaceborne SAR-to-Optical Sub-Scene Localization & Azimuth Recovery

You are given **`24` real co-registered Earth-observation satellite PNGs** acquired over the same river-delta region at identical `10 m/pixel` ground resolution across two fundamentally different physical sensors:

## Workspace Files

- **Query Synthetic Aperture Radar (SAR) chips (`/workspace/sar/s_01.png` .. `/workspace/sar/s_10.png`):**
  - `10` grayscale C-band SAR (VV polarization, log-dB backscatter) circular radar chips (`224×224` pixels, circular aperture radius `R = 108 px` centered at `(111.5, 111.5)`).
  - Note the cross-modal radar physics: smooth open water and wide canals produce dark specular backscatter, metallic/urban structures and bridges produce bright corner-reflector returns, and coherent microwave imaging exhibits multiplicative speckle noise (classical keypoint matchers such as SIFT/ORB fail across SAR and optical imagery).
  - Each SAR chip `s_i` was extracted from **one unique optical scene** at an unknown interior sub-scene center `(cx, cy)` (`140 <= cx, cy <= 308`) and rotated by an unknown **continuous oblique heading** (reflecting arbitrary orbital track orientation, with **no mirror reflections** and exact `1:1` pixel scale).
- **Candidate True-Color Optical RGB scenes (`/workspace/optical/o_01.png` .. `/workspace/optical/o_14.png`):**
  - `14` non-overlapping `448×448` pixel (`4.48 km × 4.48 km`) cloud-free true-color optical satellite scenes from the same delta region.
  - Exactly **`10`** scenes each contain the footprint of exactly **one** SAR chip (`s_01..s_10`, a 1-to-1 bijection).
  - Exactly **`4`** scenes are **distractors** from the same delta that contain none of the 10 SAR chips.

## Geometric Convention

- **`azimuth_deg` in `[0, 360)`:** The counterclockwise in-plane rotation angle (standard OpenCV image coordinates with `+x` right and `+y` down, i.e., `cv2.getRotationMatrix2D((111.5, 111.5), +azimuth_deg, 1.0)` — where `+90°` rotates the top of the SAR chip to the left edge) required to rotate `/workspace/sar/s_i.png` so that its terrain orientation matches its matched optical scene `/workspace/optical/o_j.png`.
- **`center_xy = [cx, cy]`:** The 2-element pixel coordinate `[cx, cy]` (with `x` horizontal rightwards `0..447`, `y` vertical downwards `0..447`) of the center of the aligned SAR chip `(111.5, 111.5)` inside the `448×448` optical scene `/workspace/optical/o_j.png`.

## Required Output

Write your final answer strictly to `/workspace/answer.json` matching this exact schema (synthetic placeholders shown — do not copy values):

```json
{
  "distractors": ["o_11", "o_12", "o_13", "o_14"],
  "matches": {
    "s_01": {
      "optical": "o_01",
      "azimuth_deg": 123.4,
      "center_xy": [224.0, 224.0]
    },
    "s_02": {
      "optical": "o_02",
      "azimuth_deg": 45.0,
      "center_xy": [200.0, 250.0]
    }
  }
}
```

### Strict Grading Rules

The offline verifier assigns binary reward `1` if and only if **all** of the following hold (otherwise `0`):

1. Top-level JSON object contains **only** the two keys `"distractors"` and `"matches"` (rejecting missing, extra, duplicate, or whitespace-colliding keys).
2. `"distractors"` is a list of 4 distinct IDs from `o_01..o_14` matching the exact 4 distractor scenes (order-independent) and disjoint from the 10 matched optical scenes.
3. `"matches"` contains **exactly** the 10 keys `s_01..s_10`, each mapping to an object with **only** the 3 keys:
   - `"optical"`: exact matched optical scene ID from `o_01..o_14` (10 distinct matched IDs; union with `"distractors"` equals `o_01..o_14`),
   - `"azimuth_deg"`: finite number in `[0, 360)` with circular angular error `<= 4.0` degrees (inclusive, evaluated without pre-threshold rounding),
   - `"center_xy"`: 2-element list `[cx, cy]` of finite numbers (`0 <= cx, cy < 448`) with Euclidean distance `hypot(cx - gt_cx, cy - gt_cy) <= 12.0` pixels (inclusive, evaluated without pre-threshold rounding).
4. All `10 / 10` matches, `4 / 4` distractors, `10 / 10` azimuth angles, and `10 / 10` center coordinates pass simultaneously.
