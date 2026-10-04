# Handoff

**Headline (2026-10-05):** thai-ocr has its real measure (finance parsers): keep Vision. PaddleOCR with
`text_det_unclip_ratio` 2.5 ties Vision on the 7 LINE MAN orders (56/56 digit fields, 0 wrong) but reads no
7-Eleven screenshot; it needs fresh LINE MAN screenshots to confirm. GPU builds work (~0.3 s per image).
**Next session: the categorisation experiment** ([experiments/categorise/PLAN.md](experiments/categorise/PLAN.md),
D-008). It waits on the owner, who will first message the finance repo and build categories there.

## Read in this order
1. [CLAUDE.md](CLAUDE.md): rules (real data stays local; commits need the owner's yes; subagent routing).
2. [README.md](README.md): hardware, layout, experiment index.
3. The experiment's `PLAN.md`: [categorise](experiments/categorise/PLAN.md) next;
   [thai-ocr](experiments/thai-ocr/PLAN.md) § Progress for OCR state.
4. [DECISIONS.md](DECISIONS.md) and [GOTCHAS.md](GOTCHAS.md).

## Mutable state
- **Git:** everything through 2026-10-05 committed on `main`; nothing pushed.
- **Grants:** viewing real screenshots is granted per session (D-003, D-006); ask again. The finance-repo
  session of 2026-10-05 approved Vision's cached LINE MAN words for the comparison; that grant was spent there.
- **Finance repo `.runtime/` (gitignored, not ours to commit):** `local-ocr-compare.harness.ts` and its
  `RESULT.md` (re-run command for new engine outputs), plus `lineman-paddle-why.harness.ts` written from this
  repo on 2026-10-05 (masked shapes only; disposable).
- **Subagents:** `llm-investigator` used once (slip misses, 2026-10-04); the others not yet.
- **Downloads folder:** `lineman.checked.json`, `seven_items.checked.json` are merged; the old
  `slips.checked.json` (2026-09-30) is obsolete. All can be deleted by the owner.
- **Local, not in git:** venvs `.venv/easyocr`, `.venv/paddle` (CPU) and `.venv/easyocr-gpu`, `.venv/paddle-gpu`
  (CUDA 12.6), their wheels in `.venv/wheels/` (`fetch.sh`), pip cache `.venv/pip-cache`; model weights in
  `models/` (`ocr_run.py` sets the cache paths); `logs/`; `experiments/thai-ocr/ground_truth/` and `out/`
  (including the trial folders `out/paddle-gpu-<variant>/`).
