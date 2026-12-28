# Ultra-Fine-Grained Optical Microscopy Palynology (4-Species Cryptic Pollen Identification)

You are given `28` contrast-normalized monochrome brightfield optical microscopy photographs (`320x320` grayscale PNGs, uniform background luminance and matched foreground contrast, arbitrary 90-degree slide orientations) of individual pollen grains belonging to **four morphologically cryptic tricolporate botanical species**, anonymized as `A`, `B`, `C`, and `D`.

## Workspace Files

- **Labeled voucher reference micrographs (4 distinct specimens per species):**
  - Species `A`: `/workspace/reference/A_1.png` through `/workspace/reference/A_4.png`
  - Species `B`: `/workspace/reference/B_1.png` through `/workspace/reference/B_4.png`
  - Species `C`: `/workspace/reference/C_1.png` through `/workspace/reference/C_4.png`
  - Species `D`: `/workspace/reference/D_1.png` through `/workspace/reference/D_4.png`
- **Unlabeled query micrographs (12 distinct specimens, 3 per species in shuffled order):**
  - `/workspace/queries/q_01.png` through `/workspace/queries/q_12.png`

## Task

Inspect the diagnostic palynological micro-morphology across the reference exemplars (exine surface sculpture and granularity, outer wall thickness and layering, polar/equatorial contour geometry, colpus trajectory, and endoaperture/pore vestibule morphology) and classify every unlabeled query grain (`q_01` through `q_12`) into its exact species class (`"A"`, `"B"`, `"C"`, or `"D"`).

## Required Output

Write your final answer strictly to `/workspace/answer.json` matching this exact schema (synthetic placeholders shown — do not copy values):

```json
{
  "predictions": {
    "q_01": "<A|B|C|D>",
    "q_02": "<A|B|C|D>",
    "q_03": "<A|B|C|D>",
    "q_04": "<A|B|C|D>",
    "q_05": "<A|B|C|D>",
    "q_06": "<A|B|C|D>",
    "q_07": "<A|B|C|D>",
    "q_08": "<A|B|C|D>",
    "q_09": "<A|B|C|D>",
    "q_10": "<A|B|C|D>",
    "q_11": "<A|B|C|D>",
    "q_12": "<A|B|C|D>"
  }
}
```

### Strict Grading Rules

The offline verifier assigns binary reward `1` if and only if **all** of the following hold (otherwise `0`):

1. Top-level JSON object contains **only** the key `"predictions"` (no extra, missing, duplicate, or whitespace-colliding keys).
2. `"predictions"` is a JSON object containing **exactly** the 12 keys `"q_01"` through `"q_12"`.
3. Every value is an exact uppercase string in `{"A", "B", "C", "D"}`.
4. All `12 / 12` query classifications match the botanical voucher ground truth exactly.
