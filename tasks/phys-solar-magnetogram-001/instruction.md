# Multi-Instrument Solar Atmosphere Inversion (Photosphere, Magnetogram & EUV Corona)

You are given **`39` real `640x640` grayscale solar observation PNGs** from three instruments observing three different layers of the solar atmosphere, all masked to a centered circular aperture (`R = 278 px`, center `(319.5, 319.5)`):

## Workspace Files

- **Reference epoch `t_0` (un-rotated `0°`, un-mirrored, Solar North up, true magnetic polarity):**
  - `/workspace/ref_t0_continuum.png`: Photosphere white-light continuum (dark sunspot umbrae/penumbrae).
  - `/workspace/ref_t0_magnetogram.png`: Line-of-sight Zeeman magnetogram (`128` neutral; bright = positive `+B_los`, dark = negative `-B_los`).
  - `/workspace/ref_t0_euv171.png`: Extreme Ultraviolet (`171 Å`) coronal emission (`~600,000 K` plasma loops). Note that the EUV telescope has a **different native optical plate scale** from the photosphere/magnetogram instrument (the solar limb radius is smaller in `/workspace/ref_t0_euv171.png` than in `/workspace/ref_t0_continuum.png` and `/workspace/ref_t0_magnetogram.png`); calibrate this plate-scale ratio directly from the `t_0` reference triplet.
- **Candidate observations (shuffled filenames across all three folders):**
  - `/workspace/continuum/c_01.png` .. `/workspace/continuum/c_10.png`: **`10` photosphere continuum disks** captured at **`10` strictly increasing epochs strictly AFTER `t_0`**, spaced at regular **`3-hour`** intervals (`t_0 + 3h, t_0 + 6h, ..., t_0 + 30h`). Because the Sun rotates rigidly/differentially from solar East (left) to solar West (right) at `~13.5°/day` (`~1.7°` per 3 hours), active regions drift monotonically westward across the spherical solar disk.
  - `/workspace/magnetogram/m_01.png` .. `/workspace/magnetogram/m_13.png`: **`13` line-of-sight magnetograms** — exactly **`10`** are simultaneous partners of `c_01..c_10`, and exactly **`3`** are **distractors** captured at distinct nearby epochs outside the 10-epoch window.
  - `/workspace/euv171/e_01.png` .. `/workspace/euv171/e_13.png`: **`13` EUV `171 Å` coronal disks** — exactly **`10`** are simultaneous (within a few minutes) partners of `c_01..c_10`, and exactly **`3`** are **distractors** captured at the same 3 nearby epochs outside the window.

## Exact Scrambling & Geometric Convention

Every candidate image in `continuum/`, `magnetogram/`, and `euv171/` was generated from its canonical Solar-North-Up circular disk by applying the following operations **in this exact order**:

1. **Counterclockwise in-plane rotation** around `(319.5, 319.5)` by a continuous unknown angle `roll` in `[0°, 360°)` (standard OpenCV image coordinates: `+x` right, `+y` down, `cv2.getRotationMatrix2D((319.5, 319.5), +roll, 1.0)` — e.g., `+90°` moves Solar North from the top edge to the left edge).
2. **Optional horizontal mirror reflection** (`cv2.flip(img, 1)`, left-to-right flip) if `mirrored = true`, otherwise unchanged (`mirrored = false`).
3. *(Magnetograms `m_01..m_13` ONLY)* **Optional Zeeman magnetic polarity inversion** (`255 - pixel` inside the circular disk, swapping `+B_los <-> -B_los`) if `polarity_inverted = true`, otherwise unchanged (`polarity_inverted = false`).

### Definition of `m_to_c_roll_deg`

For each matched pair `(c_i, m_j)`:
- First undo each image's horizontal mirror reflection if mirrored (`c_unflip = cv2.flip(c_i, 1)` if `c_mirrored` else `c_i`; `m_unflip = cv2.flip(m_j, 1)` if `m_mirrored` else `m_j`). Both `c_unflip` and `m_unflip` now have proper orientation (`det > 0`).
- `m_to_c_roll_deg` in `[0, 360)` is the counterclockwise rotation angle (`cv2.getRotationMatrix2D((319.5, 319.5), +angle, 1.0)`) that aligns `m_unflip` onto `c_unflip` (equivalently `(roll_c - roll_m) mod 360`).

## Required Output

Write your final answer strictly to `/workspace/answer.json` matching this exact schema (synthetic placeholders shown — do not copy values):

```json
{
  "chronological_order": [
    "c_01", "c_02", "c_03", "c_04", "c_05",
    "c_06", "c_07", "c_08", "c_09", "c_10"
  ],
  "distractor_magnetograms": ["m_11", "m_12", "m_13"],
  "distractor_euv171": ["e_11", "e_12", "e_13"],
  "triplets": {
    "c_01": {
      "c_mirrored": false,
      "magnetogram": "m_01",
      "m_mirrored": true,
      "polarity_inverted": false,
      "euv171": "e_01",
      "e_mirrored": false,
      "m_to_c_roll_deg": 123.4
    }
  }
}
```

### Strict Grading Rules

The offline verifier assigns binary reward `1` if and only if **all** of the following hold (otherwise `0`):

1. Top-level JSON object contains **only** the four keys `"chronological_order"`, `"distractor_magnetograms"`, `"distractor_euv171"`, and `"triplets"` (rejecting missing, extra, duplicate, or whitespace-colliding keys).
2. `"chronological_order"` is a permutation of `c_01..c_10` matching the exact earliest-to-latest chronological order.
3. `"distractor_magnetograms"` is a list of 3 distinct IDs from `m_01..m_13` matching the exact distractor set (order-independent) and disjoint from the 10 matched magnetograms in `"triplets"`.
4. `"distractor_euv171"` is a list of 3 distinct IDs from `e_01..e_13` matching the exact distractor set (order-independent) and disjoint from the 10 matched EUV images in `"triplets"`.
5. `"triplets"` contains **exactly** the 10 keys `c_01..c_10`, each mapping to an object with **only** the 7 keys `"c_mirrored"` (bool), `"magnetogram"` (str), `"m_mirrored"` (bool), `"polarity_inverted"` (bool), `"euv171"` (str), `"e_mirrored"` (bool), and `"m_to_c_roll_deg"` (finite number in `[0, 360)`).
6. All 10 matched magnetograms, 10 matched EUV images, all 30 mirror booleans, all 10 Zeeman polarity booleans, and the 10-epoch chronological order match ground truth **exactly**, AND every `m_to_c_roll_deg` has circular angular error `<= 2.5` degrees (inclusive, evaluated without pre-threshold rounding).
