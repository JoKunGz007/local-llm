> Test images: `data/receipts_sample/` (gitignored; copied from `D:\Projects\personal-finance-app` 2026-09-30). Engine output goes in `out/` (gitignored). Never add files to the finance repo.

# Local OCR experiment

## The question
Can a local model on this laptop read Thai banking and shopping screenshots as well as Google Cloud Vision in the finance app? Measure, don't guess. Finance app keeps Vision (2026-09-30: 1,000 free units/mo, works from phone); a local engine is adopted only if it clearly wins and **replaces** Vision (`lib/vision-ocr.ts`, "No fallback, deliberately"). Whole-record LLM extraction was **dropped**: OCR only.

## Hardware (read 2026-09-30)
Lenovo 82RD, AMD Ryzen 7 6800H (8 cores, 16 threads), **15.2 GB RAM**, Windows 11 Home; **NVIDIA RTX 3070 Laptop, 8 GB VRAM** (driver 546.92; 621.47 since 2026-12-15; Radeon unused); D: 233 GB, C: 82 GB (2026-09-30; D: 165.1 GB, C: 63.4 GB on 2026-12-28). 8 GB VRAM fits a 3B VLM at full precision or ~7B at 4-bit.

## Contract, baselines & candidates
Finance parsers (`lib/slip-ocr.ts`) consume `OcrWord[]`: `{ text: string; left: number; top: number; right: number; bottom: number }` (axis-aligned pixel boxes; parsers rebuild lines by vertical overlap for Thai tone marks and ignore engine line grouping). Vision uses `DOCUMENT_TEXT_DETECTION` with language hints `["th", "en"]`. Word-box engines (PaddleOCR, EasyOCR) plug straight in; text/markdown VLMs (Typhoon OCR, SCB 10X Qwen2.5-VL 3B/7B, Qwen3-VL via Ollama or llama.cpp) need boxes or parser rewrites (count that cost).

Measure each subject separately (results on one don't govern another). Baselines from finance `DECISIONS.md` / `docs/decisions/`:

| Subject | Vision's result | Local tesseract (rejected) | Source |
|---|---|---|---|
| Bank notification cards | 99 / 100 fields with digits | 70 / 100 | D-117, D-118, D-120 |
| Transfer slips (amount located and parsed) | 23 / 23 | 16 / 23, and no figure parsed in the shipped path | D-128, D-129 |
| 7-Eleven receipt screenshots (stitched) | 21 / 21 read complete | not measured | D-210 |
| LINE MAN order screenshots | 14 samples, all read | not measured | D-223 |

**Measure & done means:** per-subject field accuracy (amount, date, time, reference, account digits) via the finance app's real parsers (don't copy parsers here, D-113), seconds/image and peak VRAM on RTX 3070, plus parser-work cost for text-only VLMs → one table per subject + adopt/keep-Vision verdict.
**Privacy (binding):** `data/` screenshots are real and gitignored — never put real text, images, amounts, account digits or references in commits, fixtures, docs or screenshots (`docs/FIXTURE_POLICY.md`, `AGENTS.md` § Finance invariants). Finance repo's cached Vision words for the 14 LINE MAN samples live in gitignored `.runtime/lineman-vision/` (baseline only, owner OK). Commits/pushes need owner's explicit yes.

## Progress

Checkpoint 2026-12-29 (D-028–D-032, D-035, D-037): keep Vision (billing reopened 2026-12-25, hard-capped at 800/mo in DB by `personal-finance-app` D-316); **`v6_medium_det + soup(50/25/25)`** (`0.50 V4.2-ep3 + 0.25 V4.1-ep4 + 0.25 V1-ep4`, `vpad4-2, min_conf=0.50`, `0.14–0.25 s/img`, `1,050 MB` VRAM) is the best unified local checkpoint (`56/56` old LM, **`5/5` Dec-2026 LM** `12/12` chevrons, `1/1` held-out 7-Eleven, **`108/117` 7-Eleven `0w`** w/ **`13/13` raw exact payment**, **`13/13` net line**, **`279/279` intact prices / `0` splits**, `20/21` headers, **`59/59` slips `0w`**, **`36/36` `quick_check` amts `0w`**, **`109/112` cards**). Clean synthetic pipeline promoted to `experiments/thai-ocr/{synth_gen.py,synth_train.yaml,diag_ocr.py,test_synth_pipeline.py}` (`42/42` unit tests pass). Active `thai-ocr` iteration paused here (see `§ Next round`).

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
2.14.0+cu126 in `.venv/easyocr-gpu`, paddlepaddle-gpu 3.3.1 cu126 in `.venv/paddle-gpu`; `--gpu` writes `out/<engine>-gpu/`. OpenThai 2.2 (2026-12-25, rejected D-029): `.venv/openthai` + `models/openthai2.2/`.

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

**Remaining (2026-10-05, superseded by 2026-12-25 `vpad4-2`, D-028–D-029 & `§ Next round` below):** (1) Confirm Paddle's `text_det_unclip_ratio 2.5` LINE MAN setting on held-out screenshots (replaced by `vpad4-2`; earlier re-run command in finance `.runtime/local-ocr-compare.RESULT.md`); (2) Evaluate Typhoon OCR / Qwen-VL counting parser-work cost (done in D-014 / D-028).

**Word-box splitting check, 2026-12-23 (`ocr_run.py` GPU, finance parsers):**
- `return_word_box=True` (`paddle-gpu-wordbox`): **regressed badly** — PaddleOCR 3.x shatters Thai/digit runs into 1–3 char sub-boxes (`len=1`: `382 → 1,681`, `len=2`: `41 → 933`), dropping LINE MAN `48→0/56` (`MALFORMED_LINE`×7), 7-Eleven `15→0/117` (`NOT_A_RECEIPT`×21), cards `96→58/112` (21 wrong), slips `53/59` (2 wrong).
- `return_word_box=False` + proportional whitespace splitting (`paddle-gpu-ws-only`, now `ocr_run.py` default): **eliminated all 3 `VALUE_NOT_MONEY` slip refusals**, lifting **slips `53/59 → 56/59` (`20/23` complete, 0 wrong)** with zero regressions on LINE MAN (`48/56`, 6/7), cards (`96/112`, 18/28), or 7-Eleven (`15/117`, 2/13; 0.36–0.60 s/image, `1,827 MB` VRAM).

**Recognizer crop-padding & det-vs-rec diagnostic, 2026-12-25 (`ocr_run.py` GPU, finance parsers):**
- **Overlap audit (57-key vs disk):** All `21/21` `7-11/` screenshots (and `.runtime/receipt-vision/`) and `3/23` `ground_truth/slips.jsonl` images are exact SHA-256 duplicates of the 57-key (`0` non-57 7-Eleven images or Vision caches exist on disk; `29` non-57 slips exist across top-level + `quick_check`). `personal-finance-app/receipts_sample/food_delivery/lineman/` holds `4` extra screenshots (`2` orders) beyond the `14` in `data/`.
- **Detector vs recognizer (Vision-aligned):** On `seven` (`3,425` Vision words), baseline Paddle has `0.0%` Thai detection misses (`0/1,975`), `0.2%` digit misses (`2/849`), and `1` vertical merge (vs `206` merges under `unclip 2.5`), while `th_PP-OCRv5_mobile_rec` drops Thai marks on `8.2%` (`161/1,975`) and misreads base/digit glyphs on `8.3%` (`283/3,425`).
- **Crop padding (`PADDLE_CROP_PAD="top,bot,x"`, wraps `_OCRPipeline._crop_by_polys` without inflating `rec_polys`, preserving unpadded aspect ratio for `rot90`; `~0.25–0.46 s/img`, `1,834 MB` VRAM):**
  - **`4,2,0` (`vpad4-2`, now `ocr_run.py` default):** **LINE MAN `56/56`** (`7/7` orders, `0` wrong, `71/84` all fields vs Vision `69/84`, `0` wrong single-drain joins; also `2/2` extra held-out LINE MAN orders parsed `OK` with checksum pass), **slips `58/59`** (`22/23`, `0` wrong; cured both `LABEL_NOT_FOUND`), **cards `107/112`** (`28/28` cards found, `1` wrong vs `3`), **7-Eleven `32/117`** (`4/13` receipts, `13/21` pages; note `local-ocr-compare.harness.ts` line 258 had a stale `discounts` type mismatch depressing 7-Eleven counts to `29/117` — Vision itself dropped `117→107/117` there). On the `36` `quick_check` slips (`57-key`, `10.1 s` total), `vpad4-2` got **`35/36` amounts (`0` wrong)** and `19/36` dates (`17` `DATE_NOT_FOUND`, `0` wrong — extra Thai/noise tokens injected on date lines).
  - **7-Eleven root cause & algorithmic `dual-rec` ceiling (2026-12-25):** Inter-line gaps on 7-Eleven are clean (`min 7 px`, `med 17 px`; `vpad4-1` collapsed `เลขที่ใบเสร็จ` `21/21` → `เลขที่บเสร็จ` via `48 px` resize-phase fragility, not line bleed). Across all 234 priced item lines, Paddle had `0` wrong quantities and `0` wrong non-zero prices (`158/158` exact); **100% of digit/item failures** were two Thai-vs-Latin prior confusions inside `th_PP-OCRv5_mobile_rec`: **`0.00N` → `0.OON`** (`76/76` zero-priced promo lines) and **`7-Eleven` → `7-Eleveท`** (`11/21` base / `7/21` `vpad4-2` / `2/21` `vpad4-0`). Crop sharpening (`2×` Lanczos + unsharp) changed nothing. Pure algorithmic dual-recognizer routing (re-recognizing pure-ASCII crops and `>= 75%` ASCII sub-tokens with already-cached `PP-OCRv6_medium_rec`, `0.31–0.57 s/img`, `2.2 GB` VRAM, zero parser hacks) lifted Paddle 7-Eleven to **`108/117`** (`12/13` complete/items, `0` wrong) on `vpad4-2` (LINE MAN `56/56`, slips `58/59`, cards `105/112`) and **`117/117`** (`13/13`, `0` wrong) on `vpad4-0`, **but `payment method` stayed `0/13` exact** (Thai+Latin glyph errors inside `th_PP-OCRv5_mobile_rec`), confirming recognizer fine-tuning is still required.

**Typhoon OCR V2 (`0.8B` & `2B`, `Q8_0` GGUF + `f16 mmproj`) zero-shot + offline feasibility check, 2026-12-25 (D-028):**
- Ran via `llama-server` on Colab L4 (`commit 5090ef2`, `--jinja --reasoning off -c 40960 --image-max-tokens 16384 -np 1 --port 18080`, `upscale_min_long(1600)`, `2.05` CUs, VM deleted; `108/108` `parse_ok`, `0` trunc, `0` reasoning leaks on both). Median layout time on L4: `0.8B` **`4.86 s/img`** (`577 s`), `2B` **`8.57 s/img`** (`1,002 s`) — ~15–30× slower than local Paddle GPU `vpad4-2` (`0.26–0.46 s/img`).
- **Shipped finance parsers (baseline adapter + offline `0` CU adapter/tolerance ceiling):**
  - **Slips (`23` keyed) & `quick_check` (`36`, 57-key):** BOTH `0.8B` and `2B` hit **`59/59`** (`23/23` complete, `0` wrong) and **`36/36` amounts + `36/36` dates** (`36/36` both, `0` wrong) — beating Paddle `vpad4-2` (`58/59`, `35/36` amt / `19/36` date).
  - **Cards (`28` + `2` lists):** BOTH `0.8B` and `2B` hit **`107/112`** with **`0` wrong** (`23/28` and `24/28` all right, `28/28` found) vs Paddle `107/112` (`1` wrong).
  - **7-Eleven (`13` receipts / `21` pages, corrected `discounts` scoring):** Baseline `0.8B` **`72/117`** (`8/13`, `0` wrong; all `6/21` header fails were `สาชา` vs `สาขา`) and `2B` **`36/117`** (`4/13`, `0` wrong, `21/21` pages; `TID*`×8 / `R*`×6 → `NEEDS_MORE`×8). With 1–2 char tolerances (`สา[ขช]า` / `TID[#*]`+`R[#*]`), `0.8B` reaches **`117/117`** (`13/13` complete/items, `0` wrong, `11/13` payment) and `2B` reaches **`108/117`** (`12/13`, `0` wrong, `8/12` payment; `1` `NO_OVERLAP`).
  - **LINE MAN (`7` orders / `14` imgs, D-007 primary):** Baseline `0.8B` `8/56` (`1/7`, extra `2/2`) and `2B` `24/56` (`3/7`, extra `1/2`). Lifting wrapped trailing `฿/$ n.nn` to line 0 right-edge (generic adapter, zero parser changes) takes `2B` to **`48/56`** (`6/7`, `0` wrong, `0` wrong 14-drain joins) and `0.8B` to `24/56` (`40/56`, `5/7` if also splitting glued timestamps). Remaining misses are unfixable model omissions (`2B` omitted dish prices on pair 4 & extra order 2; `0.8B` omitted a dish price on pair 3 and order time + discount `-` signs on pair 4).
- **57-key direct VLM KIE (`bench_receipts.py` prompt):** `0.8B` `0/57` (`25/57` amt, `0/57` date — literal Thai/BE dates); `2B` `19/57` (`46/57` amt: `36/36` slip / `10/21` 7-11, `24/57` date) — well behind `Nemotron E4B` / `Gemma 4 12B` (`48/57`).
- **Verdict (D-028):** Keep Vision; do not download `typhoon-ocr2` GGUFs locally.

**OpenThai 2.2, `quick_check` date diagnosis & synthetic-only `th_PP-OCRv5_mobile_rec` fine-tuning, 2026-12-25 (D-029):**
- **OpenThai 2.2 (`iapp/OpenThai2.2-OCR-Text-20261127`, 2.02M params, ~8 MB ONNX, CPU `threads=4`, `0 MB` VRAM, native `words` boxes verified):** `0.41–0.71 s/img` median across 111 images, but fails mobile screenshots & receipts under shipped finance parsers: **LINE MAN `0/56`** (`0/7` orders, `0/2` extra, `12/14` pg), **7-Eleven `0/117`** (`0/13`, `10/21` pg), **slips `46/59`** (`1` wrong), **cards `101/112`** (`1` wrong, `26/28` found), **`quick_check` `3/36`** (`12/36` amt with **`7` wrong**, `20/36` date). Masked inspection confirmed genuine model/digit omissions. Rejected.
- **`quick_check` `17/36` `DATE_NOT_FOUND` root cause (Paddle `vpad4-2`, offline):** `17/17` misses are caused by `PP-OCRv5_server_det` detecting the tall top-right `K+` bank logo (`y=37–131`, `20/36` slips vs `0/36` on Typhoon V2), which vertically overlaps and appends onto the date line in `groupIntoLines` (`...น.K+`, bridging the title on `12/17`), breaking `MONTH_NAME_DATE`'s end-of-line anchor (`14/17` pure logo suffix/bridge; `3/17` also had a date-line glyph glitch).
- **Synthetic-only `th_PP-OCRv5_mobile_rec` fine-tuning (`WSL PangoCairo/HarfBuzz`, 20 Thai fonts, zero real data / zero 57-key leakage; `968/968` param match with official `.pdparams`; `AMP O1`, `bs=32`, 4 epochs ≈ `18 min` on RTX 3070, `5.8–6.4 GB` VRAM):**
  - Controlled 2×2 detector × recognizer ablation (`vpad4-2`, corrected `discounts` scoring):
    - `v5_server_det` + OFFICIAL (base): LM `56/56`, 7-11 `32/117` (`4/13`, `0/13` items), slips `58/59`, cards `107/112` (`1w`), qc `35/36` amt / `19/36` date (`0.27–0.46 s/img`, `1.8 GB`).
    - `v6_medium_det` + OFFICIAL: LM `56/56` (`+2/2`), 7-11 `17/117` (`4/21` pg), slips **`59/59`**, cards `105/112` (`0w`), qc **`36/36`** amt / `16/36` date (`0.14–0.26 s/img`, `1.05 GB`).
    - **`v6_medium_det` + `Synth V1 ep4` (`LR=1e-4`, 18K crops):** **LM `56/56`** (`7/7`, `+2/2`), **7-Eleven `116/117`** (`13/13` complete, `12/13` items, `21/21` pg, `76/76` `0.00N` / `0` `OON`, `21/21` `7-Eleven`, `1/13` payment), **slips `59/59`** (`0w`), **qc `36/36` amt** / `16/36` date, cards `98/112` (`1w`; `dt` dropped `28→19` from missing `/` in `วันที่/เวลา`) at `0.14–0.26 s/img`, `1,050 MB` VRAM. (`v5det + Synth V1 ep4` also fixed `7-Eleven 21/21` & `0.00N 74/76`, but decoded the small icon left of `สาขา` as `A สาขา 7-Eleven`, failing `0/21` branch regex.)
    - **`v6_medium_det` + `Synth V2` (`LR=8e-5`, 18K rebalanced crops adding `วันที่/เวลา` slash labels, `เ`-vs-`L` contrast & glued Thai+`7App` payment vocab):** **`ep4`** restored cards to **`107/112`** (`1w`) with LM `56/56` (`+2/2`), slips `59/59`, qc `36/36` amt, and **`best_accuracy`** hit **`110/112` cards (`0w`)** (LM `55/56`, `1w`), but lower LR & reduced `0.00N`/`7-Eleven` share left 7-Eleven under-converged at epoch 4 (`35–36/117`, `18/21` pg).
  - **Verdict (D-029):** Keep Vision; synthetic-only fine-tuning proves single-model `0.14–0.26 s/img` Paddle can hit `116/117` 7-Eleven, `59/59` slips, `56/56` LINE MAN, and `110/112` (`0w`) cards — next run combines `Synth V2`'s vocabulary with `LR=1e-4`, `5–6` epochs (and non-57 real crops when available).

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
- **Cross-repo drift audit (2026-12-28, D-030):**
  - **LINE MAN layout changed in Dec 2026:** `personal-finance-app` updated `lib/delivery-lineman.ts` (`D-320`, `D-321`, 2026-12-25/28) for LINE MAN's redesigned Order Details page (pinned order time above `Order No`, pinned-time join instead of lines above `Menu`, `Call restaurant` boundary, whole-baht / struck-through dish prices, `Low-cost delivery`, `Payment Method` replacing `Pay … with …`, `>`/`<` back arrow, stripping bank icons `K +`/`38`). All 14 keyed LINE MAN images in `data/` (and all 18 in `personal-finance-app/receipts_sample/food_delivery/lineman/`, newest `2026-10-02`) use the old layout — so D-007 primary validation needs **Dec 2026 layout LINE MAN screenshots**, not more old-layout ones.
  - **Other finance-app parser & Vision changes since Oct 5:** slips gained payee/memo extraction, 2-digit year completion, 3× year-crop re-read, and no-QR printed-reference capture (`D-250`–`D-262`); 7-Eleven gained `TIME_DISPUTED` 2× header-time crop re-read + `timeCandidates` and explicit missing-`R#` refusal (`D-317`, `D-320`); Vision billing reopened 2026-12-25 under an 800/mo DB cap (`D-316`) and 30-day Inbox retention (`D-321`).
  - **Pruned follow-ups:** dropped the `quick_check` `K+` logo filter check (slips are secondary per D-007) and dropped patching stale `personal-finance-app/.runtime/local-ocr-compare.harness.ts` (keep the unified scorer inside `local-llm`).
- **Held-out Dec-2026 validation & `Synth V3` fine-tune (2026-12-28, D-031):**
  - **32 new unique non-57 screenshots** staged in gitignored `data/receipts_sample/`: `food_delivery/lineman_dec2026/` (`12` imgs: `5` valid Dec-2026 orders + `1` shared-เป๋าตัง negative), `7-11_new/heldout/` (`5` imgs: `1` valid 2-page receipt `946+948`, `1` true non-overlapping pair `950+951`, `1` no-`R#` negative `949`), and `7-11_new/tax_inv_requested/` (`15` non-57 7-Eleven receipts carrying `ขอใบกำกับภาษีแล้ว` on the `รายการสินค้า` row, refused by `personal-finance-app` `BODY_START = /^รายการสินค้า$/u` even on Vision).
  - **2×2 diagnostic + `min_conf=0.50`:** Official `v5det + vpad4-2 (c=0.0)` scored **`5/5` Dec-2026 LINE MAN (`12/12` pg, `paotang` refused)** (`32/117` 7-Eleven, `0/1` held-out `946+948`). `PP-OCRv6_medium_det` at `c=0.0` boxed the `<` back-arrow icon at `0.308–0.424` confidence (`5–6/12` pg); adding **`min_conf=0.50`** lifted **`v6det + Synth V1 ep4`** (`0.18–0.41 s/img`, `1,050 MB` VRAM) to **`5/5` Dec-2026 LINE MAN (`12/12` pg, `planCap=5/5`, `paotang` refused)**, **`56/56` old LM (`+2/2` extra)**, **`116/117` 7-Eleven (`13/13` comp, `12/13` items, `1/13` pay)**, **`1/1` held-out 7-Eleven (`946+948`, `12` items, `noR` refused)**, **`59/59` slips (`0w`)**, **`36/36` `quick_check` amts (`0w`)**, and **`99/112` (`0w`) cards**.
  - **7-Eleven payment diagnosis & `Synth V3` (`20K` train / `1.5K` val, `LR=1e-4`, `6` epochs, adding condensed `ู` vs `ุ` + `เ` vs `L` contrast & Dec-2026 LM UI):** 12/12 `Synth V1` payment misses were `เ → L` (`12/12`), `ู → ุ` (`8/12`), and `ท → n` (`1/12`). **`Synth V3 ep3` (`v6det`, `c=0.50`)** jumped exact 7-Eleven `payment method` from **`1/13` → `6/8` (`75%`)** alongside **`56/56` old LM**, **`5/5` Dec-2026 LM (`12/12` pg)**, **`59/59` slips**, **`109/112` (`0w`) cards**, and **`36/36` `quick_check` amts** — but the 6-epoch high-LR schedule caused CTC decimal-space overfitting (`DD . DD`, `0 . 00N`: `trail_dot`/`lead_dot` `0` at `ep1` → `8` at `ep3` → `>30` at `ep6`), dropping 7-Eleven to `69/117` (`8/13`) at `ep3`, `25/117` at `ep4`, and `8–9/117` at `ep5–ep6` (`0/117` at `pad=4,4,0`; `ep6` still held `5/5` Dec-2026 LM and `110/112` `0w` cards).
  - **Geometry root cause, `Synth V4` (2026-12-28, D-032) & `Synth V4.1` (2026-12-29, D-035):** A 4-epoch Cosine rerun on `synth_data_v3` still produced `23–86` decimal-space splits (`17–45/117` 7-Eleven), disproving the 6-epoch LR hypothesis. Measuring `char_w / height` (`cph`) exposed a `25–35%` compression mismatch (`synth_v3` prices `0.47` vs real 7-Eleven `0.60`, Thai `0.29` vs real `0.40–0.44`). Geometry-matched **`Synth V4`** (`20K` train / `1.5K` val, modern Thai sans + monospace ASCII prices + Pango positive `letter_spacing`, `x_scale 0.80–1.34`; val `acc = 99.73%`) hit **`279/279` intact prices (`0` splits)** and **`10/13` payment** (`ep3`/`best`), but glued `ยอดสุทธิ <N> ชิ้น` (`7/10` receipts, `36/117` parser). **`Synth V4.1`** (`20K` train / `1.5K` val, positive `letter_spacing` restricted strictly to single-token pure-ASCII crops + explicit `ยอดสุทธิ <N> ชิ้น`, 4 epochs Cosine, val `acc=99.73%`) hit **`13/13` payment (`0` `e→L`, `0` `ู→ุ`)**, **`13/13` `ยอดสุทธิ <N> ชิ้น`**, **`279/279` intact prices (`0` splits across all 4 checkpoints)**, **`108/112` (`0w`) cards**, **`56/56` old LM (`+2/2`)**, **`1/1` held-out 7-Eleven (`5/5` pg, `12` it)**, **`36/36` `quick_check` amts**, and `58/59` slips on `ep4` — missing only `6/21` `7-Eleven → 7-Eleve*` (`90/117`, `10/10` payment on parsed receipts) and `5/12` Dec-2026 LM pages where `v6det`'s `<` back-arrow icon box decoded as `[A-Z]` at `conf >= 0.50` (`NOT_AN_ORDER`, while `V4.1-best` passed `5/5` Dec-2026 LM `12/12` pg).
- **Status / optional later polish (paused per D-037):** Active `thai-ocr` work is done for now (Vision kept; **`v6det + soup(50/25/25)`** remains the unbeaten unified local champion). Note (2026-12-29): `Synth V4.3` & surgical `V4.3b` closed the last `7-Eleven` header miss (`21/21` headers, `12/12` chevrons) but exposed 3 reproducibility bugs in the promoted rewrite of `synth_gen.py` (`fmt_money()` emitting `0.001–0.009` instead of `0.00N`/`0.00T`, stripped contrast/payment/font pools, logical vs tight `ink` extents; see `GOTCHAS.md` & `DECISIONS.md` D-037). Only if revisited out of curiosity: `experiments/thai-ocr/synth_gen.py` is now fixed back to exact `V4.2` parity (`19/19` + `23/23` tests pass, `0/22,550` planner mismatches vs original `gen_synth_v4_2.py`, WSL tight-ink smoke verified); surgical `Synth V4.4` confirmed V4.2 price/chevron parity and hit `117/117` (`21/21` headers) on `ep2`, but dropped payment (`0/13`) and all 8 `V4.4` soups returned to `20/21` headers with `1–4/13` payment, leaving `soup(50/25/25)` unbeaten. Next if revisited: check payment-contrast stabilization alongside surgical `7-Eleven` headers and `ocr_run.py` default `OCR_MIN_CONF` / detector flag — Done when one checkpoint holds `56/56` old LM, `5/5` Dec-2026 LM, `>=115/117` 7-Eleven with `>=12/13` payment and `0` decimal splits, `1/1` held-out 7-Eleven, `59/59` slips, and `>=109/112` (`0w`) cards (check: `python experiments/thai-ocr/diag_ocr.py <tag>` + `score_all_v3.harness.ts`). Deferred: Typhoon QLoRA. Completed (2026-12-25–29, D-028–D-032, D-035, D-037): `vpad4-2` default, Typhoon OCR V2 `0.8B`/`2B` Colab eval + offline ceiling, Paddle 7-Eleven root-cause & `PP-OCRv6` dual-rec ceiling, OpenThai 2.2 zero-shot eval (rejected), `quick_check` `K+` logo diagnosis, held-out Dec-2026 LINE MAN & 7-Eleven validation (`min_conf=0.50`), leak-free WSL PangoCairo synthetic fine-tune pipeline (`V1`–`V4.2`) + `soup(50/25/25)` weight soup.
- VLM reference on the same 57 (llm-capability hard-eval § Real-receipt vision test): Gemma 4 12B and Nemotron E4B
  48/57, Qwen4 42; Nemotron E4B (195 s for 57) is the baseline to beat.
