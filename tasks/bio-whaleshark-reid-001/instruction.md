# Open-Set Multi-Year Wild Whale Shark Photo-Identification

You are given real underwater left-flank photographs of wild whale sharks (*Rhincodon typus*) from Ningaloo Marine Park:

- `/workspace/gallery/G01.jpg` through `/workspace/gallery/G72.jpg`: **72 distinct reference whale sharks** catalogued in earlier field surveys.
- `/workspace/queries/Q01.jpg` through `/workspace/queries/Q32.jpg`: **32 distinct later-year field encounters** of wild whale sharks.

Each whale shark possesses a lifelong, individually unique constellation of pale dermal spots and vertical bars behind its fifth gill slit and above the pectoral fin, which persists unchanged across years despite differences in camera distance, body flexion, swim angle, water turbidity, underwater color cast, and surface sunlight caustics.

## Task
Perform **open-set biometric re-identification**:
- Some query sharks (`Q01`–`Q32`) are multi-year recaptures of a unique individual in the reference gallery (`G01`–`G72`).
- Other query sharks are **previously uncatalogued individuals** whose individual does **not** appear anywhere in `G01`–`G72`; these must be labeled `"NONE"`.
- Because every gallery image represents a distinct individual and every query image represents a distinct individual, each gallery ID (`G01`–`G72`) may be assigned to **at most one** query (injective over matched queries), while `"NONE"` may appear multiple times.

Write your final answer as valid JSON to `/workspace/answer.json` using the exact schema below (synthetic placeholder values shown):

```json
{
  "matches": {
    "Q01": "G01",
    "Q02": "G02",
    "Q03": "NONE",
    "...": "...",
    "Q32": "G03"
  }
}
```

## Format & Evaluation Requirements
- The root JSON object must contain only the key `"matches"`, mapping each exact query ID `"Q01"` through `"Q32"` to either a gallery ID `"G01"` through `"G72"` or `"NONE"`.
- Every non-`"NONE"` gallery ID must be distinct (no duplicate gallery IDs).
- Scoring is strict binary pass/fail (`1` if and only if all 32 open-set assignments match the ground truth; `0` otherwise).
