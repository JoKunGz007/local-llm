# Handoff

**Headline (2026-10-04):** thai-ocr answer key checked (owner + Claude second pass); EasyOCR and PaddleOCR
run on CPU over all 71 images. On the proxy score PaddleOCR leads on every subject. Next: why it misses
slip fields, then the real measure in the finance repo.

**Also 2026-10-04:** slip-miss investigation done (half were a scoring case bug, now fixed); LINE MAN is the
OCR subject that matters (D-007); categorisation experiment planned and deferred (D-008). GPU builds installed
2026-10-05: PaddleOCR ~0.3 s per LINE MAN image on the RTX 3070 (CPU ~25 s). Real measure (finance parsers):
keep Vision; Paddle 48/56 LINE MAN digit fields (6/7 orders, 0 wrong) vs Vision 56/56; 7-Eleven 16/117.

## Read in this order
1. [CLAUDE.md](CLAUDE.md): rules (real data stays local; commits need the owner's yes; subagent routing).
2. [README.md](README.md): hardware, layout, experiment index.
3. [experiments/thai-ocr/PLAN.md](experiments/thai-ocr/PLAN.md): the question, then § Progress for state and next steps.
4. [DECISIONS.md](DECISIONS.md) and [GOTCHAS.md](GOTCHAS.md).

## Mutable state
- **Git:** everything through 2026-10-04 committed on `main`; nothing pushed.
- **Grants:** viewing the real screenshots is granted per session (D-003, D-006); ask again before reading
  them or drafting new rows. Using Vision's cached LINE MAN words must be approved in a finance-repo session
  (`experiments/thai-ocr/FINANCE_REQUEST.md`); not yet done.
- **Subagents:** `.claude/agents/llm-*.md` load at session start; they were created mid-session on
  2026-10-04 and have not been used yet (the second pass used general-purpose agents).
- **Downloads folder:** `lineman.checked.json`, `seven_items.checked.json` are merged; the old
  `slips.checked.json` (2026-09-30) is empty and obsolete. All can be deleted by the owner.
- **Local, not in git:** `.venv/easyocr`, `.venv/paddle` (Python 3.13), `logs/`, `experiments/thai-ocr/ground_truth/`,
  `experiments/thai-ocr/out/`, model weights in `models/` (moved off C: 2026-10-04; `ocr_run.py` sets `EASYOCR_MODULE_PATH`, `PADDLE_PDX_CACHE_HOME`, `HF_HOME`). GPU venvs `.venv/easyocr-gpu`, `.venv/paddle-gpu`; their wheels in `.venv/wheels/` (`fetch.sh`), pip cache `.venv/pip-cache`.
