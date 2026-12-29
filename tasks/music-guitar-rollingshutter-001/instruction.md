Transcribe the chronological sequence of musical notes plucked on the guitar in the silent video.

- Input video: `/workspace/input.mp4` (`1280x720`, `29.83 fps`, `12.57 s`, silent)
- Camera calibration: the sensor's vertical rolling-shutter scan rate is `61.9 Hz` across the full `720 px` frame height (total vertical readout time `~16.16 ms`; a vibrating string showing $N$ spatial wave cycles across `720 px` oscillates at $f = 61.9 \times N\text{ Hz}$).
- Output file: `/workspace/answer.json`

Write a UTF-8 JSON object to `/workspace/answer.json` containing the top-level key `events` (do not include duplicate or whitespace-colliding keys):

```json
{
  "events": [
    ["<note>", ...],
    ...
  ]
}
```

Formatting and scoring rules:
- `events` is a non-empty chronological list of pluck events (`<= 500` events) from start to end of the video.
- Each event is a non-empty list of `1–6` scientific pitch names played on that pluck (`1` note for a single-string pluck; multiple notes if multiple strings are plucked together; order within a simultaneous chord is ignored).
- Use standard scientific pitch notation (e.g., `E2`, `F3`, `A#3` or `Bb3`, `C4`, `D4`, `F4`). Enharmonic equivalents (such as `A#3` and `Bb3`) are treated as identical.
- Binary reward (`1` or `0`): `reward = 1` if and only if the enharmonic-normalized event sequence exactly matches every ground-truth pluck event in chronological order; otherwise `0`.

Example format (illustrative placeholder only):

```json
{
  "events": [
    ["A3"],
    ["E3"],
    ["C4", "E4"]
  ]
}
```
