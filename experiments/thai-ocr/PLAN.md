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
