# local-llm — agent notes

Read `README.md`, then the experiment's `PLAN.md`. `DECISIONS.md` is append-only.

- **Real data stays local.** `data/` and every `out/` hold the owner's real screenshots and their OCR.
  Never put their content in a commit, doc, chat reply or screenshot. Report scores, not text.
- **Keep bulky output out of context.** Scripts write raw results to files and print only a summary
  table. Run installs, model downloads and benchmarks in the background; read the tail of the log
  only if something fails.
- **No subagents yet** (D-002). Revisit after 3–5 sessions using `D:\Projects\claude-usage\tools\analyze.py`.
- **Check versions before installing.** Candidate lists in plans come from training knowledge.
- **Commits and pushes need the owner's explicit yes.**
