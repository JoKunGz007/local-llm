# Request to paste into a personal-finance-app session

Status: Historical (harness built 2026-10-05 as `D:\Projects\personal-finance-app\.runtime\local-ocr-compare.harness.ts`), checked 2026-12-23

Paste the text below into a Claude session opened in `D:\Projects\personal-finance-app`.
It asks for one gitignored harness there; nothing is added to the app itself.

---

I'm comparing local OCR engines against Cloud Vision in a separate repo, `D:\Projects\local-llm`
(see its `experiments/thai-ocr/PLAN.md`). I grant a read of `receipts_sample/` and of
`D:\Projects\local-llm\experiments\thai-ocr\out\` and `...\ground_truth\` for this session.

Please write a throwaway harness under `.runtime/` (gitignored, like `card-ocr-accuracy.harness.ts`)
that feeds each engine's saved words through **this app's real parsers**, and scores the result against
the owner-checked answer key. Don't copy any parser into the other repo (D-113).

Inputs:
- `local-llm/experiments/thai-ocr/out/<engine>/<subject>/<image file>.json`: an `OcrWord[]` per image,
  exactly the `lib/slip-ocr.ts` shape. Subjects are `slips` (the 23 top-level images), `cards` (`line/`),
  `seven` (`7-11/` screenshots), `lineman` (`food_delivery/lineman/`, 14 images = 7 orders).
- `local-llm/experiments/thai-ocr/ground_truth/<subject>.jsonl`: one row per image (per card for `cards`),
  with field values as printed. Rows whose `layout` starts with `excluded:` are the in-app lists.

**LINE MAN matters most** (I mostly import LINE MAN screenshots now); do it first and report it first.
Engines with output: `easyocr`, `paddle` (CPU), `easyocr-gpu`, `paddle-gpu`.

Per subject, run what the shipped path runs:
- slips: `proposeAmount` / `locateAmount` per bank, and `readPrintedDate`.
- cards: `findCards` + `locateCardFields` + `readCardDirection` per layout.
- seven: `readScreenshotPage`, `groupScreenshotPages`, `readScreenshotReceipt`; report stitched receipts read complete.
- lineman: `readLinemanPage`, `readLinemanOrder`; report orders read.

Also add a `vision` engine: for `lineman`, use the cached words in `.runtime/lineman-vision/` (I approve
using them as Vision's baseline for this comparison). For the other subjects, only if cached Vision
words already exist; don't call Vision just for this.

Output: print one table per subject — engine × fields parsed correctly / total (digit fields separately),
refusals, and receipts or orders read complete. Counts only, no values. Write per-field details to a
gitignored file under `.runtime/` for me to look at.

Invocation should be one command I can re-run after each new engine, e.g.
`npx tsx .runtime/local-ocr-compare.harness.ts paddle-gpu paddle easyocr vision`.
