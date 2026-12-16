# local-llm — agent notes

Start at `README.md`, then the active experiment's `PLAN.md`.
`DECISIONS.md` is append-only; machine traps go in `GOTCHAS.md`.

- **Real data stays local.** `data/` and every `out/` hold the owner's real screenshots and their OCR.
  Never put their content in a commit, doc, chat reply or screenshot. Report scores, not text.
  Only exception: the owner's own Google Colab for heavy jobs (D-016).
- **Keep bulky output out of context.** Scripts write raw results to files and print only a summary
  table. Run installs, model downloads and benchmarks in the background; read the tail of the log
  only if something fails.
- **Check versions before installing.** Candidate lists in plans come from training knowledge.
- **Commits and pushes need the owner's explicit yes.**
- **Before recording an adoption or rejection in `DECISIONS.md`:** (1) run `python experiments/llm-capability/compare.py <base.json> <cand.json>` to surface confounders (driver, flags, `-ncmoe`, MTP, KV, prompt-token drift, WDDM spill) instead of guessing causes from summary lines; (2) inspect 2–3 actual failing task outputs plus the server log's template/load lines to confirm failures are model errors rather than harness/template/truncation bugs; (3) never write `"not checked"` as a root cause.

## Subagents — work as orchestrator (D-005)

This session plans, decides, talks to the owner, handles real data and edits continuity docs.
Subagents do the heavy reading and settled edits, and never see real data content, except the
answer-key second pass (D-006): review agents read screenshots via `second_pass.py`, write verdicts to
gitignored `ground_truth/`, and report counts only.

- **"Where is X"** → user-level `explorer` (Haiku, read-only; claude-config D-029); `model: "sonnet"` when the answer must explain how the code works.
- **"Why does X happen / does X hold"** (failed run, traceback, install/driver trouble, odd score) →
  `llm-investigator` (read-only, Opus, medium effort). Give one question, where to start, the answer needed.
- **Settled implementation** → `llm-implementer` (Sonnet). Name the files, the change and the check.
  If it returns stuck or the task turns into debugging, re-route to the investigator or re-run with
  `model: "opus"`.
- **Risky change review** (scoring, ground-truth merge, possible data leak) → `llm-reviewer` (Sonnet).
- **~20–40 tool calls per delegation**; split bigger work, one non-trivial item per run.
- Each subagent report ends with **Worth recording**. Put those items in the right doc (`GOTCHAS.md`, `notes/`, `DECISIONS.md` or this file) before the session ends; subagents don't edit docs.
- **Do inline:** trivial edits, small-output commands, anything reading real data (screenshots, OCR text,
  ground truth), scoring-method judgement, owner contact, continuity docs.
