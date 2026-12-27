The synchronized audio-visual video `/workspace/input.mp4` (`960x540`, `60 fps`, `20.0 s`, `48 kHz` **mono** audio) shows **8 visually identical brass handbells** resting across 8 horizontal slots (`slot_1` on the far left through `slot_8` on the far right).

Each of the 8 handbells is uniquely tuned to one note of the C-major octave:
- `C5` (`523.25 Hz`)
- `D5` (`587.33 Hz`)
- `E5` (`659.25 Hz`)
- `F5` (`698.46 Hz`)
- `G5` (`783.99 Hz`)
- `A5` (`880.00 Hz`)
- `B5` (`987.77 Hz`)
- `C6` (`1046.50 Hz`)

Each bell produces a classic handbell partial spectrum (hum at `0.50x`, dominant prime at `1.00x`, minor-third tierce at `1.20x`, quint at `1.50x`, and nominal at `2.00x` of the listed fundamental frequency). Whenever a bell rings, it exhibits a brief, subtle mechanical clapper-recoil tremor (~`3-4 px` damped oscillation).

### Sequence Structure

1. **Calibration (`0.0 s - 3.6 s`):** All 8 bells ring once in a shuffled order while resting in their starting slots, binding each initial slot to its pitch.
2. **High-Speed Multi-Pair Swaps & Opaque Velvet Tunnels (`3.7 s - 19.0 s`):** Across 18 rapid rounds, multiple pairs of identical bells simultaneously cross along curved trajectories. During **4 opaque crimson-velvet tunnel events**, two adjacent bells are completely hidden beneath an opaque velvet cover and either swap positions or return to their original sides; immediately after the cover lifts, one of those two bells rings with a subtle recoil tremor so its pitch resolves whether a swap occurred inside the tunnel.
3. **Final Rest (`19.2 s - 20.0 s`):** All 8 identical bells rest silently in `slot_1` (leftmost) through `slot_8` (rightmost).

### Required Output

Identify the exact musical note of the bell resting in each final slot (`slot_1` through `slot_8`, ordered left to right).

Write a single UTF-8 JSON object to `/workspace/answer.json` with exact single top-level key `"final_slots"` (no duplicate keys and no extra keys):

```json
{
  "final_slots": {
    "slot_1": "<C5|D5|E5|F5|G5|A5|B5|C6>",
    "slot_2": "<C5|D5|E5|F5|G5|A5|B5|C6>",
    "slot_3": "<C5|D5|E5|F5|G5|A5|B5|C6>",
    "slot_4": "<C5|D5|E5|F5|G5|A5|B5|C6>",
    "slot_5": "<C5|D5|E5|F5|G5|A5|B5|C6>",
    "slot_6": "<C5|D5|E5|F5|G5|A5|B5|C6>",
    "slot_7": "<C5|D5|E5|F5|G5|A5|B5|C6>",
    "slot_8": "<C5|D5|E5|F5|G5|A5|B5|C6>"
  }
}
```

### Scoring Rules

Strict binary reward (`1` or `0`): `reward = 1` if and only if `"final_slots"` contains exactly keys `"slot_1"` through `"slot_8"`, forms a valid 1-to-1 bijection over the 8 notes, and matches all 8 ground-truth notes exactly; otherwise `0`.
