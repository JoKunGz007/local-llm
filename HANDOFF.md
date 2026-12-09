# Handoff

**Headline (2026-12-09):** Finance-app work (`categorise`, `thai-ocr` follow-ups) is paused (D-009). Active experiment is
[experiments/llm-capability/PLAN.md](experiments/llm-capability/PLAN.md): `llama.cpp` `b13099` (CUDA 12.4) is verified on
the RTX 3070 (`8,191 MiB`), and `Qwen3.5-4B-Q4_K_M` (`2.55 GB`) cleared Phase 1 at **93.4–98.1 tok/s** generation
(**3,290–3,725 tok/s** prompt eval) across `0–8192` depth with **4,976 MiB** peak VRAM (`1,370 MiB` baseline). Next:
`Qwen3.5-9B-Q4_K_M` (`5.29 GB`).
Previous `thai-ocr` verdict (2026-10-05): keep Vision (PaddleOCR `text_det_unclip_ratio` 2.5 ties Vision on the 7 LINE MAN
orders at 56/56 digit fields, ~0.3 s/image on GPU, but reads 0/117 on 7-Eleven).

## Read in this order
1. [CLAUDE.md](CLAUDE.md): rules (real data stays local; commits need the owner's yes; subagent routing).
2. [README.md](README.md): hardware, layout, experiment index.
3. The experiment's `PLAN.md`: [llm-capability](experiments/llm-capability/PLAN.md) active;
   [categorise](experiments/categorise/PLAN.md) paused; [thai-ocr](experiments/thai-ocr/PLAN.md) § Progress for OCR state.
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
- **Local, not in git:** `bin/llama-cpp/` (`llama.cpp b13099` CUDA 12.4 binaries + zips); `models/gguf/Qwen3.5-4B-Q4_K_M.gguf`; `experiments/llm-capability/out/Qwen3.5-4B-Q4_K_M_ngl99.json`; venvs `.venv/easyocr`, `.venv/paddle` (CPU) and `.venv/easyocr-gpu`, `.venv/paddle-gpu`
  (CUDA 12.6), their wheels in `.venv/wheels/` (`fetch.sh`), pip cache `.venv/pip-cache`; model weights in
  `models/` (`ocr_run.py` sets the cache paths); `logs/`; `experiments/thai-ocr/ground_truth/` and `out/`
  (including the trial folders `out/paddle-gpu-<variant>/`).
