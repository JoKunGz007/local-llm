> Test images: `data/receipts_sample/` (gitignored; copied from personal-finance-app 2026-09-30). Engine output goes in `out/`, which is also gitignored.

# Handoff: local OCR experiment (a side project, separate repo)

Written 2026-09-30 from the `personal-finance-app` session. This starts a **new repo**. It must not add
files to `D:\Projects\personal-finance-app`.

## The question
Can a model running on the owner's laptop read his Thai banking and shopping screenshots as well as
Google Cloud Vision does in the finance app today? Answer it with measurements, not impressions.

It is an experiment. The finance app keeps Vision (decided 2026-09-30): the first 1,000 units a month
are free, and Vision works from the phone when the laptop is off. A local engine would be adopted
only if it clearly wins, and it would then **replace** Vision, not run beside it. The app refuses a
second engine by design, because every grammar change would need measuring twice (`lib/vision-ocr.ts`,
"No fallback, deliberately").

An LLM for classifying or extracting whole records was **dropped**. The owner only uploads kinds of
file the app already parses, so this is OCR only.

## Hardware (read 2026-09-30)
- Lenovo 82RD, AMD Ryzen 7 6800H (8 cores, 16 threads), **15.2 GB RAM**, Windows 11 Home.
- **NVIDIA RTX 3070 Laptop, 8 GB VRAM**, driver 546.92. There is also the integrated Radeon, which isn't useful here.
- Free disk: D: 233 GB, C: 82 GB.

8 GB of VRAM fits a 3B vision-language model at full precision and a 7B one quantized (about 4-bit). Anything larger won't fit.

## The contract a candidate must meet
The finance app's parsers consume only this shape (`lib/slip-ocr.ts`):

```ts
type OcrWord = { text: string; left: number; top: number; right: number; bottom: number };
```

These are words with axis-aligned pixel boxes. The parsers rebuild lines from the vertical overlap
of the boxes, because a Thai tone mark makes a taller box. They ignore the engine's own
line or paragraph grouping.

- **Engines that return word boxes** (PaddleOCR, EasyOCR and the like) can plug straight in.
- **Vision-language models that return text or markdown** (Typhoon OCR, Qwen2.5-VL / Qwen3-VL) have
  no boxes. To use one, either get boxes some other way or rewrite the parsers. That cost has to be
  counted before one of them can "win".

Vision is called as `DOCUMENT_TEXT_DETECTION` with language hints `["th", "en"]`. Without the hint,
Thai tone marks land on the wrong base character, and a local engine needs the same care.

## Baselines to beat (from the finance app's DECISIONS)
Measure each subject separately. The finance app records as a gotcha that an OCR result on one
subject doesn't govern another; this rule has been broken four times.

| Subject | Vision's result | Local tesseract (rejected) | Source |
|---|---|---|---|
| Bank notification cards | 99 / 100 fields with digits | 70 / 100 | D-117, D-118, D-120 |
| Transfer slips (amount located and parsed) | 23 / 23 | 16 / 23, and no figure parsed in the shipped path | D-128, D-129 |
| 7-Eleven receipt screenshots (stitched) | 21 / 21 read complete | not measured | D-210 |
| LINE MAN order screenshots | 14 samples, all read | not measured | D-223 |

The DECISIONS entries are in the finance repo: the index is at the top of `DECISIONS.md`, and older entries are
under `docs/decisions/`.

## Candidates, cheapest first
Check current versions before starting. This list is from the model's training knowledge, not a fresh search.

1. **PaddleOCR** (has a Thai recognition model; gives boxes).
2. **EasyOCR** (supports Thai; gives boxes).
3. **Typhoon OCR** (SCB 10X, built for Thai and English documents, based on Qwen2.5-VL, 3B and 7B; text output).
4. A general VLM such as **Qwen2.5-VL-7B / Qwen3-VL** through Ollama or llama.cpp (text output).

## What to measure per engine, per subject
- **Accuracy at field level** against hand-checked ground truth: amount, date, time, reference and
  account digits. Characters right is not the measure; a field the grammar can parse is.
- Seconds per image on the RTX 3070, and peak VRAM use.
- For text-only engines: how much parser work it would take to use them.

The cleanest comparison runs the finance app's own parsers over each engine's `OcrWord[]` JSON.
Have this repo write one JSON file per image, and ask in the finance repo for a script that feeds
those files through the real parsers. Don't copy the parsers here, because a copy measures itself
(D-113).

## Data and privacy (binding)
- The test images are the owner's **real** screenshots. They stay local and gitignored. Nothing
  real (image, OCR text, amount, account digit or reference) goes into a commit, a fixture, a doc
  or a screenshot. The finance repo's rules are in `docs/FIXTURE_POLICY.md` and `AGENTS.md` § Finance invariants.
- The finance repo keeps Vision's cached words for the 14 LINE MAN samples in its gitignored
  `.runtime/lineman-vision/`. Use them only as Vision's baseline output, and only with the owner's
  go-ahead in that session.
- Commits and pushes need the owner's explicit yes, as in the finance repo.

## Done means
One table per subject (engine × accuracy × seconds × VRAM) and a single-sentence verdict: adopt X for subject
Y, or keep Vision. If the verdict is to adopt, the change is made in the finance repo as a new
DECISIONS entry, with its own measurement taken there.

## Progress

Checkpoint 2026-10-04. Both engines run on CPU over all 71 images; proxy scores only (not the measure).

**Subjects as sampled** (the subject name is used in every file name, e.g. `ground_truth/<subject>.jsonl`):

| Subject | Folder | Answer-key rows | Checked by |
|---|---|---|---|
| `slips` | top level | 23 | Claude second pass (D-006), 0 changes; references also verified against QR 23/23 |
| `cards` | `line/` | 30 (28 cards + 2 excluded in-app lists; 13 images) | Claude second pass, 0 changes |
| `seven` | `7-11/` screenshots (the 2 PDFs are not OCR) | 21 | Claude second pass (TID fixed on 13 rows); owner checked `items` (3 rows fixed) |
| `lineman` | `food_delivery/lineman/` | 14 (7 orders × 2) | owner, all 140 fields, 0 changes |

Rows carry `_checked` (`owner` / `claude`) and 7-Eleven rows `_owner_fields: ["items"]`. Original drafts are kept
as `ground_truth/<subject>.draft.jsonl`. How the key was made: D-003; how it was checked: D-006.
`food_delivery/grab/` (38) and `lineman/notice/` (2) have no baseline and no answer key; out of scope for now.

**Tools** (all in this folder, none print values):
- `qr_check.py`: decodes each slip's QR and records `qr_reference` beside the hand-read reference.
- `review_page.py <subject> [fields]`: builds `ground_truth/<subject>[_<fields>]_review.html`; A approves a whole
  screenshot, fields are read-only until double-clicked; Download saves `<tag>.checked.json`.
- `second_pass.py tiles|show|compare`: blind re-read tooling used by the review subagents (D-006).
- `ocr_run.py <engine> [--gpu] [--resume]`: writes `out/<engine>/<subject>/<image>.json` (`OcrWord[]`) plus
  `timing.json`; 6 CPU threads by default (`OCR_THREADS`). Run one engine at a time.
- `score_proxy.py <engine>...`: rough early score (value appears in the text). **Not the measure**; the
  measure is the finance parsers.
- `FINANCE_REQUEST.md`: the text to paste into a finance-repo session to get the real scoring harness.

**Engines** (D-004): CPU builds. EasyOCR 1.7.2 / torch 2.14.0+cpu in `.venv/easyocr`; PaddleOCR 3.7.0 /
paddlepaddle 3.3.1 in `.venv/paddle` (PP-OCRv5 server det + `th_PP-OCRv5_mobile_rec`, oneDNN off, see GOTCHAS).
Weights cached in `models/` on D:. GPU builds (2026-10-05, CUDA 12.6 on driver 546.92 / CUDA 12.3): torch
2.14.0+cu126 in `.venv/easyocr-gpu`, paddlepaddle-gpu 3.3.1 cu126 in `.venv/paddle-gpu`; `--gpu` writes `out/<engine>-gpu/`.

**Proxy result, 2026-10-04** (`score_proxy.py easyocr paddle`, against the checked key; case-insensitive since
2026-10-04, because the key masks account digits as both x and X). "App fields" = what the finance app reads from
OCR text; for slips that is only amount and date (`lib/slip-ocr.ts`; reference comes from the QR, accounts unread).

| Subject | EasyOCR all | PaddleOCR all | EasyOCR app fields | PaddleOCR app fields |
|---|---|---|---|---|
| slips | 109/143 (76%) | 132/143 (92%) | 42/46 (91%) | 45/46 (98%) |
| cards | 155/159 (97%) | 155/159 (97%) | – | – |
| seven | 358/390 (92%) | 387/390 (99%) | – | – |
| lineman | 63/70 (90%) | 70/70 (100%) | – | – |

Paddle's slip misses (2026-10-04, counts only): 6 references with one Latin letter/digit swap, 4 accounts with the
last digit misread, and 1 amount never detected (SCB slip: the label was found, no box drawn on the short figure
at the right of its row). The app shows a crop of label + value (D-087 there), so that slip falls back to typing.

CPU median seconds per image: EasyOCR 12–25 s; PaddleOCR 24–27 s on receipts and ~121 s on cards screenshots
(6 threads, oneDNN off; EasyOCR ran on all cores while sharing the machine).

**GPU result, 2026-10-05** (RTX 3070 Laptop, all 71 images, first image excluded as warm-up). Proxy scores are
identical to CPU for Paddle on every subject; EasyOCR differs by one LINE MAN field (64 vs 63 of 70).

| Subject | PaddleOCR median / max | EasyOCR median / max |
|---|---|---|
| lineman | 0.29 s / 0.32 s | 1.12 s / 1.42 s |
| slips | 0.26 s / 0.50 s | 0.71 s / 1.84 s |
| seven | 0.33 s / 0.36 s | 1.68 s / 1.77 s |
| cards | 0.46 s / 0.55 s | 1.36 s / 2.13 s |
| peak VRAM | 1,827 MB | 2,960 MB |

**Remaining, in order** (LINE MAN weighs most, D-007)
1. ~~Why PaddleOCR misses slip fields~~ done 2026-10-04 (above).
2. Owner pastes `FINANCE_REQUEST.md` into a finance-repo session; run its harness for the real per-subject tables,
   with Vision's cached LINE MAN words as the baseline. Report owner-checked rows separately (D-006).
3. ~~GPU builds, then seconds and peak VRAM~~ done 2026-10-05 (above).
4. Typhoon OCR / Qwen-VL candidates, counting the parser work their text-only output needs.
