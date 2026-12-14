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

**Real result, 2026-10-05** (finance app's shipped parsers over each engine's `out/`, scored against the checked
key; harness and full write-up in the finance repo's gitignored `.runtime/local-ocr-compare.*`). Replaces the
proxy scores (`score_proxy.py`, now only a quick sanity check). Digit fields correct / total; "wrong" = filled
with a value that differs from the key.

| Subject | PaddleOCR (CPU = GPU) | EasyOCR (CPU / GPU) | Vision (cached words) |
|---|---|---|---|
| **lineman**, 7 orders | **48/56**, 0 wrong, 6/7 orders | 0/56, 0/7 orders | **56/56**, 0 wrong, 7/7 |
| seven, 13 receipts / 21 screenshots | 16/117, 2 wrong, 2/13 complete | 0/117 | 117/117, 13/13 |
| slips, 23 | 53/59, 0 wrong | 50/59, 0 wrong | no cache |
| cards, 28 + 2 in-app lists | 96/112, 3 wrong | 97/112 CPU, 94/112 GPU, 3 wrong | no cache |

Causes (counts only):
- **lineman.** Paddle reads all 14 pages; one order is refused as `NEEDS_MORE`. EasyOCR: all 14 pages refused as
  `NOT_AN_ORDER`, because its Thai model emits Latin text in lower case and the page heading never matches.
  Text fields (restaurant, dishes, discount names) score poorly for every engine, Vision included (an icon read as
  text; the app trims a restaurant-name suffix the key keeps), so judge on digit fields.
- **seven.** Paddle: only 7/21 screenshots pass the header check (branch line fails on 11, receipt-number line
  on 3), and item lines are not all right even on the 2 receipts read. EasyOCR reads none of the Thai header labels.
- **slips.** Amount refusals: Paddle `VALUE_NOT_MONEY`×3, `LABEL_NOT_FOUND`×2, `NO_VALUE_BESIDE_LABEL`×1; EasyOCR
  `LABEL_NOT_FOUND`×3, `VALUE_NOT_MONEY`×2, `DATE_NOT_FOUND`×2. Locating the amount for the crop: 20/23 for every
  engine. The 5 KBANK slips' two-digit year is refused by design (D-031 there) and left out; reference and accounts
  aren't scored (QR / not read).
- **cards.** 27/28 cards found by every engine, both in-app lists correctly yield none; most refusals are balance,
  date/time and own account not located; the same 3 wrong fills for every engine.

Harness rules worth knowing: a refused order or receipt counts all its fields as refused; words are only trimmed
(as the app's Vision adapter does), so **an engine adapter must emit one word per box with clean text**; LINE MAN
orders are scored one order (two screenshots) at a time, since in one 14-screenshot run the app holds back second
screenshots of orders to the same address by design (Vision then gets 1/7, and Paddle joins 1 order wrongly).

**Verdict (2026-10-05): keep Vision.** Paddle comes close on LINE MAN (48/56 vs 56/56, never a wrong digit) but
fails 7-Eleven screenshots (16/117). EasyOCR can't read LINE MAN or 7-Eleven at all. Slips and cards have no Vision
baseline in this run; earlier Vision results are in the baselines table above.

CPU median seconds per image: EasyOCR 12–25 s; PaddleOCR 24–27 s on receipts and ~121 s on cards screenshots
(6 threads, oneDNN off; EasyOCR ran on all cores while sharing the machine).

**GPU timing, 2026-10-05** (RTX 3070 Laptop, all 71 images, first image excluded as warm-up). Paddle's parsed
results are identical on CPU and GPU.

| Subject | PaddleOCR median / max | EasyOCR median / max |
|---|---|---|
| lineman | 0.29 s / 0.32 s | 1.12 s / 1.42 s |
| slips | 0.26 s / 0.50 s | 0.71 s / 1.84 s |
| seven | 0.33 s / 0.36 s | 1.68 s / 1.77 s |
| cards | 0.46 s / 0.55 s | 1.36 s / 2.13 s |
| peak VRAM | 1,827 MB | 2,960 MB |

**Remaining, in order** (LINE MAN weighs most, D-007)
1. ~~Why PaddleOCR misses slip fields~~ done 2026-10-04 (above).
2. ~~Real per-subject tables from the finance parsers~~ done 2026-10-05 (above). Re-run command is in the finance
   repo's `.runtime/local-ocr-compare.RESULT.md`.
3. ~~GPU builds, then seconds and peak VRAM~~ done 2026-10-05 (above).
4. Typhoon OCR / Qwen-VL candidates, counting the parser work their text-only output needs.
5. ~~Paddle's LINE MAN gap~~ explained and closed on this key 2026-10-05, see "Paddle tuning" below. Next: confirm on
   LINE MAN screenshots the key has never seen (the setting was picked from 5 trials on these same 7 orders).

**Paddle tuning, 2026-10-05.** The one refused LINE MAN order is a join refusal (`NO_OVERLAP` inside the plan): the
app joins an order's two screenshots only if a line just above `Menu` reads the same on both, and Paddle dropped
one Thai combining mark (tone/vowel, char 11 of 23) from that line on one screenshot. Tone marks sit above the
text line, so the detection box was the suspect. Trials (`ocr_run.py` with `OCR_VARIANT`, `PADDLE_OPTS`,
`PADDLE_SCALE`; GPU; finance parsers, digit fields correct):

| Trial | LINE MAN digits | orders | wrong | 7-Eleven digits | s/image |
|---|---|---|---|---|---|
| baseline (unclip 1.5) | 48/56 | 6/7 | 0 | 16/117 | 0.29 |
| `text_det_unclip_ratio` 2.0 | 48/56 | 6/7 | 0 | 17/117 | 0.29 |
| **`text_det_unclip_ratio` 2.5** | **56/56** | **7/7** | **0** | 0/117 | 0.29 |
| detection side 1280 (max) | 24/56 | 3/7 | 0 | 0/117 | 0.18 |
| image upscaled 1.5x | 48/56 | 6/7 | 0 | 0/117 | 0.60 |
| image upscaled 2x | 48/56 | 6/7 | 0 | 0/117 | 1.00 |

Vision on the same key: 56/56, 7/7, 0 wrong; 7-Eleven 117/117. With unclip 2.5 Paddle **ties Vision on LINE MAN**
(all fields 71/84 vs Vision 69/84; text fields are weak for every engine) but reads no 7-Eleven screenshot at all,
(cause not checked; looser boxes probably run the receipt's close-set header lines together). Caveats: 7 orders, and the setting was chosen on them, so it
needs fresh screenshots before it means anything; the app would need per-subject settings (or to know the subject
before OCR) to keep both. Diagnostic: finance repo `.runtime/lineman-paddle-why.harness.ts` (masked shapes only).

**Next round, planned 2026-12-14** (owner: worth doing out of interest, cost aside; Gemini Neon consult
`.tmp/agy_ocr_plan.md`, its PLAN citations checked; web research same day, partly unverified).
- **New test key:** 57 real images whose total and date come from the ledger and are confirmed by a same-day
  bank-statement row: 36 slips (`quick_check`, linked by QR payload, no OCR) + 21 7-Eleven screenshots (linked by
  receipt number from Vision's cached words, used only to link). Built by `.tmp/receipts/link_key.py` from a hosted
  read-only query (owner grant 2026-12-14); key and ledger pulls stay in gitignored `.tmp/receipts/`. LINE MAN has no
  key yet. **Never train on these 57.** Metric: exact field pass (total to the satang, date) per subject, 0 wrong digits.
- **Order:** (1) confirm the 7-Eleven/slip misses are recognizer-bound: 2–4 px vertical padding on recognizer crops,
  no global upscaling (it gave 0/117 above); (2) fine-tune `th_PP-OCRv5_mobile_rec` in `.venv/paddle-gpu`: ~4,000
  crops = ~1,800 real crops from Paddle det boxes aligned to Vision cached words (overlap ≥0.6, drop merges), ~150
  owner-checked hard crops upsampled 3–5×, ~2,000 synthetic lines rendered in WSL with HarfBuzz/raqm (Windows PIL
  drops Thai marks) in 6–10 fonts; low LR (~1e-4); split by receipt, not crop; regression-check LINE MAN and cards;
  (3) Typhoon OCR V2 0.8B then 2B zero-shot in WSL (vLLM/Ollama, no confirmed GGUF; long side ≥1,600 px; custom
  licence; outputs layout blocks, not word boxes, so the parsers can't take it directly); (4) OpenThai 2.2 (iApp,
  ONNX, Apache) optional. Deferred: Typhoon QLoRA (barely fits 8 GB; Paddle iterates ~20× faster).
- VLM reference on the same 57 (llm-capability hard-eval § Real-receipt vision test): Gemma 4 12B and Nemotron E4B
  48/57, Qwen4 42; Nemotron E4B (195 s for 57) is the baseline to beat.
