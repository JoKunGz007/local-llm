# Decisions

Append-only. Record what was chosen, why, and what was rejected.

## D-001 · 2026-09-30 · Own repo, broader than OCR
Why: this is research into what the laptop can run, not a feature of any one app. personal-finance-app
refuses a second OCR engine by design and must not gain experiment files. Thai OCR is the first
experiment, not the scope.
Data: `data/receipts_sample/` was copied from personal-finance-app's gitignored `receipts_sample/`
(113 files, 23 MB) and is gitignored here too.

## D-002 · 2026-09-30 · No subagents at the start
Why: a few small scripts that nearly every task edits, which is the claude-cache-timer case in
claude-usage, not ge150-fw. Scripts that print summaries are cheaper than delegating.
Revisit: if median context per main call passes ~200K, or long CUDA/driver debugging dominates, add
one read-only investigator on Sonnet. No implementer. Recorded in claude-usage as D-006.
