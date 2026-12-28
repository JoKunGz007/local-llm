# Categorise: can a local model categorise the owner's bank transactions?

Started 2026-10-04. **Deferred**: the owner will first build categories in the finance app, then supply the answer key. The measuring half of personal-finance-app `PLAN.md` task 25 (decision D-090 there).
This repo measures; the finance repo builds. Nothing here writes to the finance app's database.

## The question
Can rules plus a model running on this laptop put the owner's transactions into the right category
often enough to apply automatically? Automatic was the owner's choice (D-090 there): a few thousand rows
are not something anyone clicks through. A wrong category moves no total and can be fixed, so the bar is
"right most of the time and fast enough for a whole history", not "never wrong".

## What the finance repo already settled (task 25, D-090, D-097, D-190)
- Storage exists: `transaction_overlays.category_id` / `description`, written only through `mutate_overlay`.
  The categories page and a per-row editor shipped 2026-09-12 (D-190). Nothing is categorised yet.
- A machine-applied category must stay distinguishable from the owner's own choice: its own provenance table,
  which moves the backup version (D-097). That's the finance repo's build, not this repo's.
- **Rules first.** Firefly-III-style rules ("description contains X → category Y") are the baseline. The model
  is measured on what the rules leave, not against nothing.
- **Where it runs.** D-090 called it a desk job, since the hosted server can't reach the laptop. The owner said
  2026-10-04 they are fine with the hosted app reaching the laptop. That is the finance repo's call to make:
  it needs a tunnel with authentication, the laptop must be on, and the call stays server-side so the CSP
  doesn't change. This experiment doesn't depend on it; it only reports seconds per row.

## Data (real, stays local)
- Input: each transaction's bank description, counterparty, direction, amount and date, exported from the
  finance app into `data/transactions/` (gitignored). The export needs the owner's go-ahead in a finance-repo
  session. Only the fields above; no account numbers.
- Report counts and percentages only. No description, name or amount goes into a doc, commit or chat.

## Answer key
None exists: the owner has categorised nothing yet (2026-10-04). So:
1. **Category list first.** The owner decides it. Claude can propose one from counts of description patterns,
   shown as counts per pattern, not as raw rows unless the owner grants a real-data read that session.
2. **Labelled sample.** Claude drafts labels for a stratified sample (most-frequent counterparties plus a random
   tail), the owner checks them on a review page, as with the OCR key (D-003, D-006). Around 300 rows to start.
3. The checked labels can be imported into the finance app afterwards as the owner's own choices, so the work
   isn't wasted.

## Method, cheapest first
1. **Rule coverage.** How many rows do a few dozen keyword rules cover, and how accurate are they on the key?
   Repeat counterparties (a shop, a transfer to a regular person) should dominate.
2. **Model on the remainder.** Prompt with the category list and a few examples; ask for one category or "unsure".
   An "unsure" counts as left for the owner, not as an error.
3. **Optional:** similarity to already-labelled rows (embeddings), a cheap middle step between rules and a model.

## Candidates (from training knowledge, 2026-10-04; check current versions before installing)
Must fit 8 GB VRAM and read Thai.
- **Typhoon 2** (SCB 10X, Thai-tuned; ~8B, 4-bit).
- **Qwen3** around 8B at 4-bit.
- **Gemma 3** (4B full or 12B 4-bit if it fits).
Runtime: Ollama or llama.cpp, models in `models/` on D:.
*(Update 2026-12-28: `D-009` / `D-025` chose `llama.cpp` (`models/gguf/`) / `PolyStrata` / `Basalt-Ampere` over Ollama; re-check against current local models — `Qwen3.5-9B`, `gemma-4-12b`, `gemma-4-E2B`, `Nemotron-3.5-Bolt-E4B`, `Qwen4-35B-A3B`, `gemma-4-26B` — when resuming.)*

## What to measure
- Rules: rows covered and accuracy on the key.
- Each model on the rules' remainder: accuracy, "unsure" rate, wrong-but-confident rate, per category.
- Seconds per row and peak VRAM on the RTX 3070; time for the whole history.

## Progress
- 2026-10-04: plan written, then deferred. The owner will set up categories in the finance app from their own
  transactions and hand over the answer key from there; that replaces steps 1-2 of "Answer key" above.
  Resume when that key exists: export the transactions, then the rule baseline.
- 2026-10-05: the owner will message the finance repo first (categories and the key come from there); the next
  local-llm session picks this experiment up.
- 2026-12-09 (D-009): paused to run `experiments/llm-capability/`; remains paused waiting for finance-app categories and answer key.
