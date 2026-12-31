# Dense Multi-Mouse Social Huddle Identity Tracking

You are given two silent top-down laboratory ethology videos (`/workspace/clip_a.mp4` and `/workspace/clip_b.mp4`, each 1801 frames at 40 fps, 45.025 s duration, resolution `600x686` px) recording **10 visually identical black C57BL/6 laboratory mice** freely roaming inside a circular bedding arena. Throughout both recordings, the mice frequently cluster into tight dark huddles, climb over and under one another, intertwine tails, and rapidly separate along curved trajectories.

## Provided Files
- `/workspace/clip_a.mp4`: 1801-frame top-down ethology video (frames `0` through `1800`).
- `/workspace/clip_b.mp4`: 1801-frame top-down ethology video (frames `0` through `1800`, strictly disjoint in time from `clip_a.mp4`).
- `/workspace/mice.json`: For each clip (`clip_a` and `clip_b`), exact `(x, y)` pixel centers (`x` rightwards from 0, `y` downwards from 0) of all **10 mice** at `start_frame = 0` (`M01` through `M10`, ordered left-to-right) and the exact `(x, y)` pixel centers of those **exact same 10 mice** at `end_frame = 1800` (`E01` through `E10`, randomly shuffled).

## Task
Track each of the 10 marked mice (`M01`–`M10`) continuously from frame `0` through frame `1800` in both `clip_a.mp4` and `clip_b.mp4`, preserving exact individual identity through all multi-mouse huddles, climbing occlusions, and sudden turns, and map every starting mouse ID (`M01`–`M10`) to its exact ending mouse ID (`E01`–`E10`). Within each clip, the mapping is a strict 1-to-1 bijection.

Write your final answer as valid JSON to `/workspace/answer.json` using the exact schema below (synthetic placeholder values shown):

```json
{
  "matches": {
    "clip_a": {
      "M01": "E01",
      "M02": "E10",
      "...": "...",
      "M10": "E09"
    },
    "clip_b": {
      "M01": "E01",
      "M02": "E10",
      "...": "...",
      "M10": "E09"
    }
  }
}
```

## Format & Evaluation Requirements
- The root JSON object must contain only the key `"matches"`, mapping to an object with exact keys `"clip_a"` and `"clip_b"`.
- Each clip object must contain exact keys `"M01"` through `"M10"` mapped bijectively (each value used exactly once) to `"E01"` through `"E10"`.
- Scoring is strict binary pass/fail (`1` if and only if all 20 start-to-end mouse identities across both clips match the ground truth; `0` otherwise).
