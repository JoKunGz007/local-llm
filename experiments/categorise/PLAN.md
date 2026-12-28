# Categorise & Statement Insights: can a local model analyse the owner's bank statement rows?

Started 2026-10-04 as the measuring half of `personal-finance-app` `PLAN.md` task 25 (auto-categorisation, D-090 there).
**Reframed & parked (D-030, 2026-12-28):** `personal-finance-app` already shipped categories, provenance/review tables, and deterministic rules (`D-245`, `D-249`) and explicitly has **no LLM categorisation step planned** (`personal-finance-app/PLAN.md` task 25). Kept here to test local LLM capability on **analysing bank statement rows for insights** (spending summaries, recurring/anomaly detection, merchant rollups, natural-language Q&A over local ledger exports — and optionally classifying leftover uncategorised merchants) later.
This repo measures; the finance repo builds. Nothing here writes to the finance app's database.

## The question
Originally: can rules plus a local model categorise bank transactions automatically? Now (D-030): given exported bank statement rows (plus any existing deterministic categories/matches), how accurately and usefully can a local LLM analyse them for spending insights — without hallucinating totals, dates, or merchants?

## What the finance repo already shipped (checked 2026-12-28: D-245, D-249, Open item 5)
- **Categories & provenance are live (`D-245`, 2026-10-05, backup v14):** 32 active categories (14 one-level subcategories), append-only `category_provenance` (`owner`/`rule`/`match`/`model`) and `category_reviews` tables, running automatically on ledger open.
- **Deterministic auto-categorisation is live (`D-245`, `D-249`, 2026-10-07):** own transfers → app matches (rides/deliveries/receipts) → owner history → `lib/category-rules.ts` keyword & amount-gated rules.
- **No LLM categoriser is planned there** (`personal-finance-app/PLAN.md` task 25). Remaining uncategorised rows (`Open item 5`, 769/1,716 on 2026-10-21, with only 2 owner-settled rows for history) are mostly unlabelled repeat merchants, policy choices, deterministic rule tweaks (e.g. reading matched slip payees), and manual-by-nature rows (person transfers, opaque `รายการผ่าน INTERNET`) that statement text alone cannot resolve.
- **Where a future local LLM would run:** `local-llm` desk/offline analysis over local exports first; live hosted calls remain the finance repo's call if ever needed.

## Data (real, stays local)
- Input: each transaction's bank description, counterparty, direction, amount and date, exported from the
  finance app into `data/transactions/` (gitignored). The export needs the owner's go-ahead in a finance-repo
  session. Only the fields above; no account numbers.
- Report counts and percentages only. No description, name or amount goes into a doc, commit or chat.

## Scope when resumed (statement-row insights)
1. **Export:** read-only local export of statement rows (description, counterparty/matched label, existing category/source, direction, amount, date; no account numbers) into gitignored `data/transactions/` with owner approval.
2. **Tool-assisted vs pure-prompt analysis:** test whether local daily drivers (`Qwen4-35B-A3B` on `PolyStrata`/`Basalt-Ampere`, `gemma-4-12b`, `Qwen3.5-9B`, `gemma-4-26B`) produce grounded spending insights (recurring charges, category/merchant trends, anomaly flags, natural-language queries) — comparing direct prompting vs Python/SQL tool calls so arithmetic stays exact.
3. **Optional leftover categorisation:** only if still useful after `personal-finance-app` Open item 5, measure local models on the remaining named-merchant descriptions not covered by `lib/category-rules.ts` or owner history.

## Candidates (checked 2026-12-28)
Runtime: `PolyStrata` / `Basalt-Ampere` / `llama.cpp` (`models/gguf/`, D-009 / D-025) — supersedes the 2026-10-04 Ollama/Typhoon-2/Qwen3/Gemma-3 shortlist. Current local models to test when resuming: `Qwen4-35B-A3B-UD-IQ2_XXS`, `gemma-4-26B-A4B-it-UD-Q3_K_M`, `gemma-4-12b-it-IQ4_XS`, `Qwen3.5-9B-UD-Q4_K_XL`, `gemma-4-E2B`.

## What to measure
- Exactness on numeric/date claims against deterministic ground truth computed from the export (zero hallucinated totals or rows).
- Usefulness/precision on recurring-merchant, trend, and anomaly insights (and, if tested, accuracy / "unsure" / wrong-but-confident rate on leftover merchants).
- Wall time, tok/s, context fit (16K–64K for multi-month exports), and peak VRAM on the RTX 3070.

## Progress
- 2026-10-04: original categorisation plan written, then deferred pending finance-app categories and key.
- 2026-10-05–2026-10-07 (finance repo): categories, provenance tables, and deterministic rules shipped in `personal-finance-app` (`D-245`, `D-249`).
- 2026-12-09 (D-009): paused to run `experiments/llm-capability/`.
- 2026-12-28 (D-030): cross-repo audit confirmed the original task-25 premise was stale (`personal-finance-app` has no LLM categoriser planned); reframed and kept parked to test local LLM statement-row analysis / insights later.
