# Decisions

Append-only. Record what was chosen, why, and what was rejected.

## D-001 · 2026-09-30 · Own repo, broader than OCR
Why: this is research into what the laptop can run, not a feature of any one app. personal-finance-app
refuses a second OCR engine by design and must not gain experiment files. Thai OCR is the first
experiment, not the scope.
Data: `data/receipts_sample/` was copied from personal-finance-app's gitignored `receipts_sample/`
(113 files, 23 MB) and is gitignored here too.

## D-002 · 2026-09-30 · No subagents at the start
> Superseded by D-005 (2026-10-04).
Why: a few small scripts that nearly every task edits, which is the claude-cache-timer case in
claude-usage, not ge150-fw. Scripts that print summaries are cheaper than delegating.
Revisit: if median context per main call passes ~200K, or long CUDA/driver debugging dominates, add
one read-only investigator on Sonnet. No implementer. Recorded in claude-usage as D-006.

## D-003 · 2026-09-30 · Answer key drafted by Claude, checked by the owner
Why: typing 88 rows of fields by hand is slow; checking a filled-in draft is fast. The owner agreed to
Claude viewing the real screenshots in-session, on the condition that values stay in gitignored files and
never appear in chat, docs or commits.
How: `experiments/thai-ocr/ground_truth/<subject>.jsonl` (gitignored), one row per image or per card.
Every slip reference was cross-checked against the slip's QR code (23/23 match, `qr_check.py`); money
figures on 7-Eleven and LINE MAN were cross-checked against their own printed totals while drafting.
The owner ticks or corrects each field on `<subject>_review.html` (`review_page.py`); a row counts as
ground truth only once checked. LINE MAN rows leave out the name, phone and addresses; nothing measures them.
Rejected: seeding the key from Vision's output, because it would bias the key toward the engine being compared against.

## D-004 · 2026-09-30 · Accuracy on CPU first; GPU timing later
> Update 2026-12-28: GPU builds and RTX 3070 timing completed 2026-10-05 (`experiments/thai-ocr/PLAN.md`).
> Caveat 2026-12-23 (audit): EasyOCR `cards` differed CPU (`97/112`) vs GPU (`94/112`); `ocr_run.py` also violated the `OcrWord[]` word-box contract (emitting line-level boxes without `return_word_box=True` / splitting) until fixed 2026-12-23.
Why: the network gives ~280 KB/s and drops connections, so the 2.6 GB CUDA build of PyTorch would take
hours, and the local DNS does not resolve Paddle's GPU wheel host (`paddle-whl.cdn.bcebos.com`).
Accuracy does not depend on the device, so both engines are installed as CPU builds from PyPI / the PyTorch
CPU index and scored first. Seconds and peak VRAM on the RTX 3070 wait for the GPU builds.
Versions checked 2026-09-30: paddleocr 3.7.0, paddlepaddle 3.3.1, easyocr 1.7.2, torch 2.14.0, Python 3.13
(3.14 is the machine default; 3.13 chosen for wheel availability).

## D-005 · 2026-10-04 · Orchestrator with three subagents (replaces D-002)
> Update 2026-12-28: `llm-investigator` is now pinned to `model: opus`, `effort: medium` (`.claude/agents/llm-investigator.md`, `CLAUDE.md`).
Why: the owner asked for the personal-finance-app pattern now, before D-002's 3–5-session measurement.
Engine runs, install trouble and tracebacks are about to dominate, which is D-002's own revisit trigger.
How: `.claude/agents/` holds `llm-investigator` (read-only, session model), `llm-implementer` (Sonnet,
settled edits only) and `llm-reviewer` (Sonnet, read-only; measurement validity, ground-truth merge,
data leakage). Rules in `CLAUDE.md` § Subagents. Subagents never open real data content (`data/`, `out/`,
`ground_truth/`, screenshots); only the parent does, under the per-session grant in D-003.
Revisit: after 3–5 sessions, check with `D:\Projects\claude-usage\tools\analyze.py` whether delegation
actually cut context per call; drop agents that went unused.

## D-006 · 2026-10-04 · Claude second pass stands in for most of the owner check (amends D-003)
> Caveat 2026-12-23 (audit): only 14/88 rows (`lineman`, `0/117` `seven` digits) were owner-checked, EasyOCR broke a TID-length tie, and `second_pass.py` `mask()` leaked exact digit/line lengths until fixed 2026-12-23.
Why: the owner checked LINE MAN in full (140 fields) and found 1 error, a one-character slip in a long
Thai name (99.3% right). Checking the other 770 fields by hand was too tiring to finish.
How: Claude re-reads every slips / cards / 7-Eleven screenshot in tiles, field by field, re-adds totals and
uses the slip QR codes. Rows get `_checked: "owner"` or `_checked: "claude"`; fields still in doubt go back
to the owner. Scores are reported both ways (owner-checked rows only, and all rows). Drafts are kept as
`<subject>.draft.jsonl`. Weakness: a re-read by the same reader can repeat its own misreading; the
LINE MAN error rate is the estimate of what remains.
Subagents (owner's request, 2026-10-04, narrows D-005): the second pass runs in general-purpose subagents
so the screenshots stay out of the parent's context. Each reads its rows blind (field names and a format
mask from `second_pass.py tiles`), then compares with the draft (`compare`) and settles only the mismatches.
Verdicts go to `ground_truth/<subject>.pass2.<i>-<j>.json`; agents report counts, never values.
Result (2026-10-04): slips 23/23 and cards 30/30 rows unchanged. 7-Eleven: every TID had one zero too many in
the draft (13 rows); one review agent caught it, the other agreed with the draft, and a pixel glyph count plus
EasyOCR's text settled it at 25 digits. One extra Thai vowel in a cut-off item name (2 rows, same receipt).
Slip references stay QR-verified. The 7-Eleven `items` field (long Thai text, where both slips happened) goes
to the owner on `seven_items_review.html`; everything else is `_checked: "claude"`.
Correction (2026-10-04): the one LINE MAN "error" was not in the draft. It was a stray "a" typed into a field
by the page's A shortcut while that field had focus (reverted; fields are now read-only until double-clicked).
So LINE MAN was 140/140. The owner's `items` check on 7-Eleven found 2 more Thai misreads (3 rows: one item
spelling on one receipt, one consonant on a receipt captured twice). The owner checked numbers closely and
only glanced over item text, so 7-Eleven item text is the least certain part of the key.

## D-007 · 2026-10-04 · LINE MAN screenshots are the main OCR job
Why: the owner says they now rarely import bank slips. Statements and 7-Eleven tax invoices arrive as PDF files
(a text layer, not OCR), and 7-Eleven app screenshots are occasional, since the emailed invoice is more detailed.
The screenshot they import most is LINE MAN.
Consequence: when choosing an engine and judging speed, LINE MAN counts most. Slips and 7-Eleven receipts stay in
the key as secondary checks; no more effort goes into slip-only fixes (such as the one SCB amount Paddle missed).
LINE bank notification cards (`cards`) are covered by the statement PDFs too, so they are secondary like slips.
Statement PDFs and 7-Eleven invoices are already handled in the finance repo; nothing for this repo to do.

## D-008 · 2026-10-04 · Second experiment: transaction categorisation
> Superseded in part by D-030 (2026-12-28): `personal-finance-app` already shipped categories & rules (`D-245`/`D-249`) with no LLM categoriser planned; `experiments/categorise/` is reframed and kept parked for local-LLM statement-row analysis / insights.
Why: the owner wants finance-app task 25's automatic half (categorise transactions with a local LLM). D-090
there says to measure before building, with keyword rules as the baseline; that measuring belongs here (D-001).
No answer key exists (nothing categorised yet), so the owner sets the category list and checks a Claude-drafted
sample, as with the OCR key. Plan: `experiments/categorise/PLAN.md`.
Noted for the finance repo: the owner is fine with the hosted app calling a model on the laptop, which reverses
D-090's "desk job" there; that build choice (tunnel, auth, laptop on) is the finance repo's to record.

## D-009 · 2026-12-09 · Pause finance-app experiments; start general local LLM capability benchmark
> Update 2026-12-28: `thai-ocr` resumed in D-028–D-029 (`categorise` stays paused); driver updated to `621.47`, and text Qwen4 moved to `PolyStrata` / `Basalt-Ampere` in D-025.
Why: the owner paused personal-finance-app items (`categorise` and `thai-ocr` follow-ups) to measure what this laptop can do as a general-purpose local LLM host.
How: `experiments/llm-capability/` runs in two phases — Phase 1 establishes the hardware ceiling first (prompt/generation tok/s, peak VRAM, context-depth scaling, and the GPU/CPU offload cliff across a 4B / 9B / 14B `Q4_K_M` ladder), because quality tests only matter for models that run at usable speed; Phase 2 runs a scripted suite (coding, JSON/tool calling, general reasoning, Thai/Thai-English) on the models that clear Phase 1.
Runtime: portable `llama.cpp` (`b13099`, CUDA 12.4 build, with Vulkan as fallback if CUDA 12.4 fails on driver `546.92`) in `bin/llama-cpp/`, weights in `models/gguf/`. Chosen over Ollama/LM Studio for reproducible low-level measurements without background services.

## D-010 · 2026-12-10 · Local LLM daily-driver choices on 8 GB RTX 3070
> Update 2026-12-15: `experiments/llm-capability/PLAN.md` § Daily-driver now leads with Qwen4-35B-A3B UD-IQ2_XXS (hard eval v2.1, D-013–D-015); the picks below follow it.
> Update 2026-12-10: Passing `-np 1` (single slot) lets `gemma-4-12b-it-IQ4_XS` run `--ctx 32768` cleanly (`9/9` NIAH up to `31.5K` at `562–1060 tok/s` pp and `33.5–38.4 tok/s` tg; `experiments/llm-capability/out/niah_gemma-4-12b-it-IQ4_XS_kvq8_0_np1_32k.json`), lifting the `16K` ceiling for single-user daily driving.
> Update 2026-12-10: Passing `-np 1` also lets `Qwen3.5-9B-UD-Q4_K_XL` run `--ctx 65536` cleanly (`9/9` NIAH up to `63.5K` at `1,625–1,859 tok/s` pp and `33.8–50.5 tok/s` tg; `experiments/llm-capability/out/niah_Qwen3.5-9B-UD-Q4_K_XL_kvq8_0_np1_64k.json`).
> Update 2026-12-10: `gemma-4-E2B-it-Q4_K_M.gguf` (`3,789 MiB` peak VRAM up to `32K`, `88.4–133.4 tok/s` tg, **17/18** capability w/ `5/5` tools & `4/4` Thai, `9/9` `32K` NIAH; `experiments/llm-capability/lossless-formats.md`) beats `Qwen3.5-4B-Q4_K_M` as the lighter, faster, higher-scoring multitasking companion (and beats lossless `gemma-4-E2B-it-AmaFloat` on VRAM, speed, and score).
Why: Phase 1/2 benchmarks (`Qwen3.5-4B-Q4_K_M`, `Qwen3.5-9B-UD-Q4_K_XL`, `gemma-4-12b-it-IQ4_XS`) settled the speed/VRAM/capability trade-offs on the 8 GB RTX 3070 Laptop GPU.
How:
- Always pass `-fa on -ctk q8_0 -ctv q8_0` (verified zero WikiText-2 PPL loss across all three models; fits 9B/12B inside 8 GB VRAM).
- **Primary quality & Thai daily driver (`<= 16K` ctx):** `gemma-4-12b-it-IQ4_XS.gguf` (`--ngl 99 -c 16384`; `--reasoning off` scores **17/18** at `43.9 tok/s`, `--reasoning on --reasoning-budget 512` scores **18/18** at `40.1 tok/s`; `9/9` NIAH up to `15.5K`).
- **Long-context (`32K`) & fast prompt-eval daily driver:** `Qwen3.5-9B-UD-Q4_K_XL.gguf` (`--ngl 99 -c 32768`; `9/9` NIAH up to `31.5K`, **16/18** capability, `43–57 tok/s`, `4.367` vs `3.111` Thai chars/token).
- **Low-VRAM / shared-GPU companion:** `Qwen3.5-4B-Q4_K_M.gguf` (`~5.0–5.3 GiB` peak VRAM up to `32K`, `69–98 tok/s`, `9/9` NIAH, **14/18** capability).
Evidence: `experiments/llm-capability/PLAN.md`, `experiments/llm-capability/bench_hw.py`, `experiments/llm-capability/bench_niah.py`, `experiments/llm-capability/bench_cap.py`.

## D-011 · 2026-12-13 · Stay in Hybrid mode; free dGPU VRAM per run instead
> Update 2026-12-28: USB-C → DP on the left-top port was later verified in D-020 (`0 MiB` idle dGPU VRAM), superseding the HDMI workaround while on DP.
Why: CUDA speed is the same in every mode; only free VRAM differs. dGPU-only would put the whole desktop
on the RTX 3070; iGPU-only (`llt feature set hybrid-mode onigpuonly`) powers it off, so no CUDA and no
external monitor (it is on HDMI, which `Win32_VideoController` shows driven by the NVIDIA adapter).
How: Hybrid `on` stays. Before big-context or ceiling runs, `tools/llm-gpu-mode.ps1 on`, restart the apps it
lists, `off` after. dwm/Explorer (~620 MiB of the ~1.6 GB idle use) stay on the dGPU while the external
monitor is in use. Rejected: testing USB-C video ports wired to the iGPU (owner, 2026-12-13).
Evidence: GOTCHAS § Desktop apps hold ~1.3 GB; `\GPU Process Memory(*)\Dedicated Usage` counters 2026-12-13.

## D-012 · 2026-12-13 · Hard eval v2 replaces v1; flag tuning for long prompts stops
> Caveat 2026-12-23 (audit): v2.1 `Qwen4 26/31` vs `Gemma 12B 25/31` is `McNemar p = 1.0`, and `hard-eval.md` switched `Macro` from `macro_pass_rate` (Gemma `0.861` > Qwen4 `0.817`) to `macro_mean_score`; v2 `Qwen3.5-4B` `5/8` long included 2 server CUDA OOM crashes.
> Superseded in part by D-013 (2026-12-13): long prompts use `-ncmoe 24`, not 28.
Why: v1 Thai (3/3) and tools (4/4) were at ceiling for every model, so model gaps rested on ~3 points of
coding and long context. Long-prompt flag tuning (`-ncmoe 24/28/30`, `-ub 1024`, tuned MTP, `--cache-ram 0`)
never beat `-ncmoe 28` MTP off by more than ~5 %; RAM (16 GB) is the limit.
How: `bench_hard.py` v2 (more coding, new Thai, ambiguity/tool-first/grounding tasks, 28K exact recall,
`--grounding-prompt` on tools + grounding only). v1 and v2 scores are not comparable (`metadata.eval_version`,
absent in v1 files). One run per model at temperature 0; a gap of ≤2–3 points is a tie, broken by
category macro-average and coding partial scores. Long prompts: `-ncmoe 28`, MTP off.
Evidence: `experiments/llm-capability/hard-eval.md` (tuning table, v2 spec); `.tmp/agy_tuning_evalv2.md`
(Gemini consult, untracked); llm-reviewer pass on commit `2299d50`.

## D-013 · 2026-12-13 · Qwen4 long prompts at `-ncmoe 24`; drop DFlash2 drafter and Swift
> Update 2026-12-14: Swift reasoning-on untested → tested, no gain (D-014).
Why: a clean re-check (no subagents) gave `-ncmoe 24` 150 s vs 168 s at `28` on four 16K tasks, with less
disk read and 7.0 GB peak VRAM; `22` was no faster and left ~500 MiB. Pinning `-t 8 -tb 8` was slower.
On eval v2 the sagittarius-a DFlash2 drafter gave the same answers as `draft-mtp` but slower decode, and
Swift-Qwen4 (reasoning off) scored 15 vs 16/22 at the same speed.
How: long prompts `-ncmoe 24`, MTP off; short prompts stay `-ncmoe 28` + `draft-mtp` (MTP at 24 risks VRAM:
7.8 GB in the tuning batch). DFlash2 and Swift are not pursued; Swift reasoning-on is untested.
Evidence: `experiments/llm-capability/hard-eval.md` § v2 results; `out/tune2_*`, `out/v2_*` (gitignored).

## D-014 · 2026-12-14 · Qwen4 keeps reasoning off and default samplers; receipts go to the thai-ocr round
> Update 2026-12-15: QUASAR IQ2_XXS tested → tie band, UD-IQ2_XXS kept, IQ2_S step-up not queued (D-015).
Why: on coding + Thai + grounding (16 tasks) with reasoning on, budget 512, neither `--presence-penalty 1.0` (12.1)
nor `--repeat-penalty 1.05` (12.8) beat reasoning off (13.0, coding 7.5); both cost Thai points. Swift-Qwen4 with
reasoning on scored 11.8 / 11.7 (budget 512 / 1024). On the 57 real receipts Gemma 4 12B and Nemotron E4B lead
(48/57); Qwen models misread Thai slip months and every model takes the 7-Eleven subtotal on ~6/21. Triage of five
Reddit leads agreed with Gemini Neon in two rounds (`.tmp/agy_reddit_consult*.md`).
How: Qwen4 stays reasoning off, default samplers. Skip Unbound v1.4, LPCompact, NVFP4 builds and ISTA GSQ-RCO IQ3.
Test one quant change: QUASAR-QAT IQ2_XXS (same RAM as UD-IQ2_XXS) on full v2.1 plus one receipt row; adopt it if
≥29/31 or ≥30.5 points with short MTP ≥35 tok/s and long wall ≤420 s. Receipt effort moves to
`experiments/thai-ocr/PLAN.md` § Next round, Nemotron E4B as the VLM baseline. If QUASAR IQ2_XXS passes, stop; if it
lands in the tie band, the only step-up is QUASAR IQ2_S (13.38 GB): IQ3 quants (15.5 GB+) are out on 15 GB RAM
(every Reddit IQ3 report had 32 GB). No engram-table (BF16 vs IQ4_NL) test; MTP stays on for short prompts.
Evidence: `experiments/llm-capability/hard-eval.md` § Reddit leads, § Real-receipt vision test; `out/pen_*` (gitignored).

## D-015 · 2026-12-15 · Keep Qwen4 UD-IQ2_XXS on llama.cpp; QUASAR, ik_llama.cpp and the trunk recipe stop
> Superseded by D-025 (2026-12-23): text Qwen4 `UD-IQ2_XXS` moves to `PolyStrata` (`--kv nvfp4`, `138 tok/s` short) and `Basalt-Ampere` (`--kv k8v4`, `18.0/23` short & `8/8` long); `llama.cpp` stays only for `--mmproj` vision / HDMI fallback.
> Caveat 2026-12-16 (audit): `bench_cap.py` omitted `--jinja`, so `ik_llama.cpp` silently ignored `--reasoning off` (−15 prompt tokens, 8.2× CoT bloat on short coding); `ik_long.json` actually finished 7/8, though long-context `73 tok/s` prefill / `11.2 tok/s` tg remains unviable. Short coding with `--jinja` enabled is an optional re-check.
Why: QUASAR-QAT IQ2_XXS tied the baseline on v2.1 (26/31, 28.5 vs 28.0 points, inside the ±2–3 band, below the
D-014 bar) and was worse on receipts (38 vs 42/57, slips 22 vs 27). ik_llama.cpp (`cbccaf3`) ran 3× slower per
coding task with 2–8× longer output and was stopped after 5 tasks. The Reddit "trunk matters" recipe (r/LocalLLM
1yjyil1) would cost ~0.8 GiB VRAM and a 35–70 GB download; QUASAR already raises much of that trunk and only ties.
How: UD-IQ2_XXS + llama.cpp `b13099` stays the Qwen4 setup. QUASAR IQ2_S (D-014's step-up) is not queued. Next is the
thai-ocr round; Strata and Basalt-Ampere wait for the driver update (`experiments/llm-capability/PLAN.md`).
`bench_cap.py --load-mode skip` omits `-lm` for forks without it.
Evidence: `experiments/llm-capability/hard-eval.md` § QUASAR-QAT, § ik_llama.cpp, § Reddit "trunk matters";
`out/qsr_*` (gitignored); `.tmp/agy_trunk_consult.md`.

## D-016 · 2026-12-15 · Real data may go to the owner's Google Colab
Why: the owner has Colab compute through Google AI Pro and said (2026-12-15) they are fine with their screenshots
and OCR being uploaded there, so fine-tuning, custom quants and other jobs too big for 8 GB VRAM / 16 GB RAM can
use real data.
How: Colab under the owner's own account is the one exception to "real data stays local". It still never goes into
commits, docs, chat replies or third-party services. Use it for occasional heavy jobs, not as a daily inference
backend: 12 h session cap, cold start, GPUs "subject to availability". If a model has to be reached from the
laptop, use Google's own `colab ssh` tunnel (Linux/macOS CLI, so WSL here), not a public cloudflared/ngrok tunnel,
which reads as a banned "web service"/"remote proxy" under the Colab FAQ.
Evidence: owner in chat; Colab FAQ https://research.google.com/colaboratory/faq.html (secondhand on the full list).

## D-017 · 2026-12-15 · Drop `--moe-cache-mib` on 16 GB RAM; next Strata Compact, then a pruned custom quant on Colab
> Update 2026-12-28: Strata Compact rejected in D-019; D-015 superseded by D-025 (`PolyStrata` / `Basalt-Ampere`).
> Update 2026-12-15: the Colab prune is parked; ready-made pruned GGUFs are tried locally first (D-022).
Why: the 6-run matrix (`bench_speed.py`, `out/speed_*.json`) found no win. Best was cache 3600 at `-ncmoe 40`: +6 % tg at
depth 0 (bar was +15 %), -6 % at 16K, prefill 240 vs 936 tok/s, disk read 21.7 vs 0.5 GB per 100 generated tokens.
Moving every expert layer to mmapped host memory overflows ~15 GB RAM, and the cache only fills on decode, so prefill
streams from NVMe. MTP acceptance in the probe (0.35 at depth 0, 0.94 at 16K) is a raw-`/completion` prompt artefact;
real tasks give 0.75–0.99. Gemini Neon agrees (`.tmp/agy_cache_quant_consult.md`).
How: D-015 stays (UD-IQ2_XXS, `-ncmoe 28` + MTP). Retest the cache only with more RAM. Next: (1) Strata Compact on the
short set vs 18/23, quality first; (2) on Colab (D-016), REAP expert pruning 256 → 192 per layer + an imatrix from held-out
task data (never the eval sets), quantised to the UD-IQ2_XXS mix. Adopt only with no shared-memory spill, ≥ 18/23 with no
Thai/tool drop, and ≥ +15 % tg or ≥ 50 % less long-prompt disk read; one retry at 216 experts if 192 drops below 17/23.
MTP speed probes switch to the chat endpoint with realistic prompts.
Evidence: `out/moecache_status.log`, `out/speed_*.json` (gitignored), `.tmp/agy_cache_quant_consult.md`.

## D-018 · 2026-12-15 · Use `-b/-ub 2048` for Qwen4 UD-IQ2_XXS runs
> Caveat 2026-12-23 (audit): `349 MiB` baseline was the iGPU race (actual in-phase `215→223→430 MiB`); `-b/-ub 2048` + `-ncmoe 28 + MTP` spilled `402–471 MiB` WDDM shared VRAM on every D-024 MTP run; `bench_cap.py` now decouples `-b 2048 -ub 512` (2026-12-23).
> Caveat 2026-12-16 (audit): `187.3 s` vs `363.7 s` confounded `-b 2048` with driver `546.92 -> 621.47` (`+28%` decode); the same-day controlled `bench_speed.py` probe still confirms `934 -> 1,780 tok/s` pp@16K. Combining `-b 2048` with `-ncmoe 28 + draft-mtp` on `base4` spilled `404.3 MiB` to WDDM shared VRAM.
Why: `bench_speed.py --batch` probe at `-ncmoe 24` (depth 16K): pp 934 → 1,780 tok/s at 2048 (4096: 1,829, but shared
memory 349 → 430 MiB and ~240 MiB VRAM left); tg unchanged (~38 tok/s); peak VRAM 7,179 → 7,755 MiB; disk read per prompt
about the same, so the gain is bigger GPU batches, not fewer expert reads (AmaFloat's grouped prefill doesn't carry over
through this knob). Long tasks (`bench_hard --only long`, same config): 8/8 in 187.3 s vs 8/8 in 363.7 s at 512.
How: pass `--batch 2048` to `bench_hard` / `bench_speed` / `bench_cap` for Qwen4 from now on; recheck VRAM headroom
when combining with `-ncmoe 28` + MTP (D-015), which was not tested here.
Evidence: `out/speed_ub*.json`, `out/batch_status.log`, `out/ub2048_q4_long.json` (gitignored).

## D-019 · 2026-12-15 · Strata Compact does not replace llama.cpp UD-IQ2_XXS
Why: Strata 0.2.30 app + q4_lite engine 0.1.79, Compact pack (2.13 bpw), 32K, MTP/drafting/thinking off, `--tune skip`,
same `bench_hard` short set through `--base-url` (temperature 0, same max_tokens): **14/23** vs 18/23 (coding 2/9 vs 6/9,
tools 6/7 vs 7/7, Thai 2/3 both, grounding 4/4 vs 3/4); mean decode 48.7 vs 44.2 tok/s. Three coding answers had
syntax errors; an echo test reproduced nested brackets exactly, so the tokenizer is not at fault: it is the 2-bit pack.
Gemini Neon's fairness checklist (`.tmp/agy_audio_strata_consult.md`) holds for this run.
How: D-015 stays. Strata's larger packs (Balanced 22.6 GB) stream from NVMe on 16 GB RAM; retest only with more RAM.
Setup notes: the app needs the engine copied to `%LOCALAPPDATA%\Strata\components\shapes\q4_lite\engine\0.1.79-windows-x86_64-cuda-cuda12\`
and the four HF tokenizer files in `models/strata/tokenizer/` (the Compact download ships none).
Evidence: `out/strata_compact_short.json` (gitignored).

## D-020 · 2026-12-15 · Strata's engine on our UD-IQ2_XXS does not replace llama.cpp
> Superseded by D-025 (2026-12-23): `PolyStrata v0.2.20-poly.16` (direct in-place GGUF + `--ram-experts-mib 4608` + `--vram-physical` + `--kv nvfp4`) clears quality parity at `3.57×` speed, and `Basalt-Ampere v0.10.0-ampere.1` (`--kv k8v4`) beats `llama.cpp` on quality and long context.
> Update 2026-12-23: USB-C → DP on left-top port verified 2026-12-17 (`D:\Projects\legion\display-gpu.md`, `DP · AMD iGPU`, `0 MiB` idle dGPU VRAM, `dGPU D3`), superseding the HDMI main-display workaround while on DP.
> Caveat 2026-12-16 (audit): the 28K long-set failure was not a `--ctx 8192` script slip — Strata lacks `/tokenize`, so the `5.942 chars/tok` fallback inflated 28K prompts to `39.2K–40.5K` (overflowing `--max-context 32768`) and inflated passing 16K prompts to `22.7K–24.3K` (`4/4` at `38.3 tok/s`).
Why: Strata 0.2.30 engine serving our `Qwen4-35B-A3B-UD-IQ2_XXS` (split + iq_pack, `.tmp/strata_iq2xxs.sh`, `--ram-keep-gib 4`)
on the same `bench_hard` short set: **16/23** vs 18/23 (coding 5/9 vs 6/9, tools 6/7 vs 7/7, Thai 2/3 and grounding 3/4 both),
mean decode 44.4 vs 44.2 tok/s. So the weights, not Strata's engine, set quality, and the engine adds no speed here.
Its expert arena (12.67 GiB) did not fit in RAM, so cold experts came from mmap/SSD. Long set: the 16K tasks
passed 4/4, but the 28K ones errored at once because the client ran with `--ctx 8192` (a script slip); not rerun,
since the short set already misses the bar.
How: D-015 and D-018 stay. No `STRATA_RAM_KEEP_GIB 2` rerun: speed parity on a quality loss gives it nothing to win.
Retest Strata only with more RAM (owner plans no upgrade).
Also: D-011's rejection of the USB-C video test no longer holds. The owner is getting a USB-C to DP cable
(2026-12-15) to check whether that port drives the Mi Monitor from the iGPU (`D:\Projects\legion\display-gpu.md`).
Until then the VRAM lever is the main-display switch (GOTCHAS).
Evidence: `out/strata_iq2xxs_{short,long}.json`, `models/strata-iq2xxs/status.log` (gitignored).

## D-021 · 2026-12-15 · Score the Colab pruned quant over several runs, not one greedy pass
> Update 2026-12-15: "Thai too" dropped from the adopt bar; multi-run scoring applies to any prune, local or Colab (D-022).
Why: D-020's 18 vs 16 on identical weights is four task flips both ways (Strata lost `hc_expr_eval`, `hc_csv_quoted`,
`ht_ambiguous`, won `hc_iso_duration`; exact McNemar p = 0.625), so a single temperature-0 pass on 23 tasks can swing
2 tasks from numeric-path noise alone. D-017's single-run bar (≥ 18/23, no Thai/tool drop) could reject a good prune.
Gemini Neon consult (`.tmp/agy_strata_d020_consult.md`), flips checked against the JSONs by Claude.
How: for the D-017 prune, (1) Colab gate before downloading: held-out perplexity on a mixed Thai/code/tool/English set
within +5 % of UD-IQ2_XXS; (2) locally, one greedy pass plus 3 seeds at temperature 0.25 on the short set, for both the
prune and the UD-IQ2_XXS baseline; adopt if the mean pass is within 0.5 task of baseline (Thai and tools too), with
no shared-memory spill and the D-017 speed or disk-read bar met; try 216 experts only if perplexity is over +5 % or
the mean drops more than 1.5 tasks. Strata is closed; its `--ple-io direct` idea (bypass the page cache for the
per-layer embedding shard) is worth a look only if pruned long runs still thrash RAM.

## D-022 · 2026-12-15 · Qwen4 is the coding/tools model; Thai quality may drop in a prune
Why: the owner (2026-12-15) needs Qwen4 mainly for coding and tools; Thai tasks are small or none, the finance app's
Thai goes through image/OCR models (thai-ocr), and Thai wording can use another model. Web check the same day found
ready-made expert-pruned Qwen4-35B-A3B GGUFs (jianghu03 224 experts, imatrix-scored, MTP kept; anik-jha REAP50 128
experts, 10 GB and 12.5 GB; others unopened), and English-calibrated REAP is known to hurt other languages most.
How: for D-017/D-021, calibrate on code, tool JSON and English only; the adopt bar drops "no Thai drop" and keeps
coding + tool tasks, no shared-memory spill and the speed or disk-read bar. Try ready-made prunes locally before any
Colab spend; Colab only if a prune has to be re-quantised from BF16.

## D-023 · 2026-12-16 · Reject REAP50 128-expert Qwen4; pivot to n-gram shard profiling + gentler 224E local GGUF slicing
> Update 2026-12-28: Steps (1)–(3) resolved (`per_layer_token_embd` `IQ3_XXS`/`Q3_K` ruled out `2026-12-16`; `224E` rejected in D-024; `thai-ocr` run in D-028–D-029). Selection file path: `models/gguf/Qwen4-35B-A3B-REAP50-anik/selections/qwen4-reap50.json`.
> Caveat 2026-12-16 (audit): speed compared REAP50 `-ncmoe 28` vs baseline `-ncmoe 24` (equal ~7.3 GiB VRAM, 4 extra CPU layers) and REAP50 spilled `282.6 MiB` shared VRAM at 16K. Quality collapse is verified genuine (`--ple` load + GGUF headers/templates checked).
Why: overnight 4-run D-021 eval on `Qwen4-35B-A3B-16GB-REAP50-UD-Q4_K_XL.gguf` (`-ncmoe 28`, MTP off — GGUF lacks MTP layers — `--ple` reusing our `UD-IQ2_XXS` shard 2) scored **14.25 ± 1.26 / 23** (coding **4.25/9** vs 5.5, tools **5.50/7** vs 7/7 with `ht_error_recovery` 0/4, grounding 4/4, Thai 0.5/3), failing both D-021/D-022 bars even at Q4_K_XL. Clean speed was also slower than `UD-IQ2_XXS` (`-ncmoe 24` MTP off: `39.8` vs `43.2 tok/s` @0, `36.7` vs `40.8 tok/s` @16K, `1,726` vs `1,824 tok/s` pp@16K). Slicing our 2-bit `UD-IQ2_XXS` to the same 128-expert `qwen4-reap50.json` would not clear quality. Note: `anik-jha` REAP25 keeps 25% (64 experts, more aggressive), so skip it too.
How: delete the 13.39 GB REAP50 GGUF (keep `selections/qwen4-reap50.json` for reference). Long-term order: (1) profile n-gram shard (`per_layer_token_embd.weight`) share of 16K-prompt disk reads on `UD-IQ2_XXS` and test whether `b13099` accepts `IQ3_XXS`/`Q3_K` on that tensor (benefits every Qwen4 variant); (2) test gentler GGUF-to-GGUF slicing (`jianghu03/qwen4-35b-a3b-224e`, 224 experts, imatrix-scored, keeps MTP) directly on our `UD-IQ2_XXS` shard 1; (3) once Qwen4 settles, move to `experiments/thai-ocr/PLAN.md` § Next round; keep Qwen4 + Kiwix/local-doc MCP in the Grounding backlog.
Evidence: `out/reap50_overnight.log`, `out/reap50_t*.json`, `out/speed_{base,reap50}_clean_*.json` (gitignored).

## D-024 · 2026-12-16 · Reject coding-calibrated 224E Qwen4 prune; broader-calibration or 240E retry left open
> Update 2026-12-28: Qwen4 text daily drivers moved to `PolyStrata` / `Basalt-Ampere` in D-025; `240E` retry remains optional backlog (`experiments/llm-capability/PLAN.md` § Later).
> Caveat 2026-12-23 (audit): total-score gap (`-0.50`) is ~1 SE (`SD=0.96, n=4`); every MTP arm spilled `402–535 MiB` shared VRAM, and `nomtp` `224E` 16K hit `27–30×` standby-cache disk thrash (`1.83–2.30 GB`, `-3.5` to `-4.8 tok/s`).
Why: losslessly sliced `Qwen4-35B-A3B-UD-IQ2_XXS` shard 1 from 256 → 224 experts (`11.88 → 10.65 GB`, `-1.23 GB`, hardlinked shard 2, all 911 tensors byte-verified, `blk.40` MTP sliced from its own `--nextn` imatrix counts on a ~15.8K-token held-out coding/tool-JSON/technical-English corpus, `0.42%` avg pruned mass). Two fresh-context `pro` adversarial audits confirmed the slicer is bug-free and single-turn `prompt_tokens` match 100%, but under the patched `bench_hard.py` scorer (`base4` offline re-scored: `17.25 → 17.75 ± 0.96 / 23` via `hg_counterfactual_calc` `+2`), 4-run D-021 `q4_224e` (`-ncmoe 26 + draft-mtp`) scored **17.25 ± 0.96 / 23** (`-0.50` overall) and regressed **`-1.25` tasks** on Qwen4's core D-022 target (`coding + tools`: **11.25/16** vs **12.50/16** — `tools 6.00/7` every run vs `7.00/7`, `ht_ambiguous 1/4` vs `4/4` via premature booking, `hc_csv_quoted 0/4` vs `3/4`, plus two 8,192-token self-correction loops). On same-day controlled `bench_speed.py`, coding-calibrated `224E` dropped prose MTP acceptance (`0.63–0.69 → 0.50–0.58`), leaving equal-VRAM MTP slower (`38.3/39.1` vs `40.1/43.7 tok/s`) despite `~4%` lower per-step latency (`~67 vs ~70 ms/step`) and `0.86–0.87` MTP acceptance on coding/tool tasks; without MTP (`-ncmoe 20` vs `24`), `224E` gained `+1.6 tok/s` at d0 (`43.5` vs `41.9`) and `+87 tok/s` `pp@16K` (`1,798` vs `1,710`). (`bench_hard.py`'s `50.98 vs 38.70 tok/s` was confounded by `base4`'s RAM-pressure run at `-ncmoe 28`.)
How: stock `UD-IQ2_XXS` (D-015 / D-018) remains the Qwen4 daily driver. Leave one optional follow-up open for next session: broader English + tool-refusal + coding calibration and/or gentler `240E` slicing (testing `nomtp` speed in isolation without sweep-order standby-cache thrash); if that also misses D-021/D-022, close Qwen4 pruning and delete the pruned GGUFs.
Evidence: `out/q4_224e_t*.json`, `out/base4_t*.json`, `out/speed_{base_256e,q4_224e}_*.json`, `logs/imatrix_224e.log` (gitignored).

## D-025 · 2026-12-23 · Adopt PolyStrata (`nvfp4`) for fast short Qwen4 and Basalt-Ampere (`k8v4`) for accuracy & long context
> Update 2026-12-28 (D-033): Extended to real filled `64K–256K` (`260,101` tokens, `2/2` recall) on `Basalt-Ampere v0.11.0-ampere.4` (`--kv nvfp4 --ram-reserve-mib 1024 --resident-budget-gib 2`: `2,958–3,060 tok/s` pp, `59.0–60.2 tok/s` tg) and `PolyStrata v0.2.20-poly.18` (`--kv nvfp4` @ 64K `81.3 tok/s`; `--kv-block-cache 4096` @ 128K/256K `66.1`/`55.4 tok/s`).
Why: Controlled speed/telemetry probes (`bench_speed.py` methodology, RTX 3070 `0 MiB` idle on USB-C → DP, driver `621.47`, ~8 GiB free RAM) and full 4-run D-021 `bench_hard.py` evaluations on our existing `Qwen4-35B-A3B-UD-IQ2_XXS` show both Ampere-optimized engines dramatically outperform `llama.cpp b13099` (`base4` re-scored `17.75 ± 0.96 / 23`, `coding+tools 12.50/16`, `38.7 tok/s` `bench_hard`, `40.1/43.7 tok/s` speed probe @ 0/16K, `1,558–1,710 tok/s` `pp@16K`):
- **`PolyStrata v0.2.20-poly.16`** (reads 2-shard GGUF in place, zero conversion; `--kv nvfp4 --vram-physical --vram-pool --vram-reserve-mib 384 --ram-experts-mib 4608 --ple-direct --prompt-cache 0`, MTP-8, `5,866 / 10,496` routed experts in VRAM): **4-run D-021 `17.25 ± 1.71 / 23`** (`[19, 15, 18, 17]`, greedy `19/23`, `coding+tools 11.75/16` with `0.808` coding mean partial score, `thai 2.00/3`, `grounding 3.50/4`) at **`138.0 tok/s`** mean (**3.57×** `llama.cpp`); speed probe **`99.8 tok/s`** @0 / **`100.0 tok/s`** @16K / **`1,850.5 tok/s`** `pp@16K` (`peakVRAM 7,715 MiB`, `peakShared 984.2 MiB` constant across `phys384`/`phys512`/`dxgi` → pinned staging, zero WDDM overflow; `--no-draft` `77.8/83.8 tok/s`, `1,911 tok/s` `pp@16K`). `--kv q4_0` regressed (`15.75 ± 0.96 / 23`, `coding+tools 10.25/16`, `130.4 tok/s`). Transcript & log inspection confirmed failures were genuine model errors (`hc_*`, `ht_ambiguous` premature booking) plus one strict-regex refusal miss on `ht_tool_absent` (`"did not return a result"`).
- **`Basalt-Ampere v0.10.0-ampere.1`** (`convert.py --gguf ... --no-vision --compat-bf16` → `22.45 GiB` `packs/basalt-qwen4-iq2xxs/qwen4.basalt`, no MTP drafter / `--spec 0`; `--kv k8v4 --ple-io direct --resident-budget-gib 4 --reasoning-effort none --prompt-cache 0`): **4-run D-021 `18.00 ± 1.41 / 23`** (`[17, 20, 17, 18]`, `coding+tools 12.00/16`, `tools 6.75/7`, `thai 2.25/3`, `grounding 3.75/4`) at **`78.9 tok/s`** (**2.04×** `llama.cpp`, zero drafter); **`8/8`** on `--only long` (`16K` & `28K`) in **`113.2 s`** at **`72.9 tok/s`** (vs `llama.cpp` `187.3 s`); speed probe **`76.3/79.2 tok/s`** (`k8v4`) and **`83.6/82.5 tok/s`** (`nvfp4`) @ 0/16K, **`2,249–2,455 tok/s`** `pp@16K`, **`9.3 MB/100tok`** 16K decode & **`871 MB`** 16K prefill NVMe reads (via 1M-entry `--ple-row-cache`), `peakVRAM 6,995 MiB`, `/tokenize` supported, zero `compare.py` red flags. (`--kv nvfp4` greedy scored `16/23`, coding `4/9` vs `k8v4` `6/9`.)
How: Use `PolyStrata` (`packs/polystrata-qwen4-iq2xxs/strata-qwen4-phys.json`, `--kv nvfp4`, DP-only) for interactive short coding/chat when maximum decode speed matters; use `Basalt-Ampere` (`packs/basalt-qwen4-iq2xxs/qwen4.basalt`, `--kv k8v4`) for long context (`16K–32K`), lowest NVMe wear, or highest short accuracy. Keep `llama.cpp` for `--mmproj` vision or HDMI sessions. Do not download the `24.68 GiB` community STQ-Trellis Qwen4 pack unless owner wants a separate quality check (local `UD-IQ2_XXS` already converts and runs at `18/23`).
Evidence: `out/speed_poly_*.json`, `out/speed_basalt_*.json`, `out/poly_phys384_{nvfp4,q4_0}_t*.json`, `out/basalt_{nvfp4,k8v4}_t*.json`, `out/basalt_k8v4_long_t0_s42.json`, `out/{poly_phys384_nvfp4,poly_phys384_q4_0}.engine.log`, `out/basalt_k8v4.server.log` (gitignored).

## D-026 · 2026-12-24 · Keep D-025 short daily drivers (DFlash-2 optional for greedy/long); reject Muse Glimmer 1.5 and `b13636 --moe-cache-fit` on 8 GB VRAM / 15.2 GB RAM
> Update 2026-12-24: `models/gguf/Muse-Glimmer-1.5-30B/`, `packs/basalt-glimmer-*`, and `models/gguf/Qwen4-35B-A3B-UD-IQ2_XXS-224E/` deleted (`133.4 GiB` free on `D:`).
Why:
- **Qwen4 `UD-IQ2_XXS` + DFlash-2 (`models/drafters/Qwen4-35B-A3B-Dflash2`, spliced into `qwen4.basalt` via `convert.py --drafter`, `--kv k8v4 --ple-io direct --resident-budget-gib 4 --ram-reserve-mib 1024 --spec 8`):** Fast (`105.8/109.0 tok/s` speed probe @ 0/16K, peak `132.4 tok/s`, `pp@16K 2,149.8 tok/s`; `142.0 tok/s` 8-seed `bench_hard` mean; `8/8` on `--only long` `16K/28K` in **`103.5 s`** at **`116.2 tok/s`** vs `113.2 s` / `72.9 tok/s` without drafter), and `compare.py` + server log + engine source (`solo.cpp`, `commit.cpp`) confirmed zero harness, truncation, or rollback bugs (`0` red flags across all 9 pairs; greedy `t=0` scored **`18/23`**, `coding+tools 14/16`). However, across **8 `bench_hard` short runs** (`t=0` + 7 `t=0.25` seeds: `[18, 17, 14, 16, 18, 16, 18, 15]`), DFlash-2 averaged **`16.50 ± 1.51 / 23`** (`18.59/23` partial pts, `coding+tools 11.12/16`, `coding` partial `0.697`, `t=0.25`-only mean `16.29/23`), consistently below both `Basalt --spec 0` (`18.00 ± 1.41 / 23`, `19.77` pts, `12.00/16`) and `PolyStrata` (`17.25 ± 1.71 / 23`, `19.81` pts, `11.75/16`, `0.808` coding partial). Inspecting failing outputs (`s1–s7`) confirmed genuine model errors (`hc_topo_deps` dropped `]` in `dict[str, list[str]):` on `s1–s3` then passed `3/4` on `s4–s7`; `ht_ambiguous 4/8`; `hg_counterfactual_calc 3/8`; `ht_tool_first` memory fallback on `s5`). DFlash-2 also raises 16K NVMe decode reads `9×` (`9.3 → 83.1 MB/100tok`, prefill `0.87 → 9.1 GB`) and requires `--ram-reserve-mib 1024` (default `2048` leaves only `0.3 GiB` experts in RAM).
- **`Muse Glimmer 1.5` (`30B` dense: ~27.8B LM + 1.8B ViT-G/14; no local MoE variant):** Exceeds 8 GB VRAM even at `IQ2_XXS` (`8.63 GB`), pinning decode to the CPU-offload cliff on both engines:
  - `Basalt-Ampere`: `5.0/4.9 tok/s` (`nvfp4`/`int8`, default `1024 MiB` VRAM reserve), `7.1 tok/s` (`--vram-reserve-mib 256`, `cuda0=5.8 GiB`, `ram=2.2 GiB`); `IQ3_XXS` (`11.29 GB`) and `--spec 16` refused to load due to a hardcoded `available - 4 GiB` mapped RAM cap (`museglimmer/model.cpp:380-382`).
  - `llama.cpp b13636` (`-fitt 512`, `q8_0` KV, `32K`): **`8.7 tok/s`** (`IQ2_XXS`), `4.0 tok/s` (`IQ3_XXS`), `3.57 tok/s` (`IQ2_XXS` + `dflash2`, drafter displaced target layers to CPU), and `~3.85 tok/s` vision (`mmproj-INT4`, ignores `--reasoning off`, task 1 took `3m 25s`). At `5–16×` slower than `Gemma 4 12B` (`44 tok/s`) and `Qwen4` (`138–146 tok/s`), quality passes are skipped on this hardware (`PLAN.md` Phase 1 gate).
- **`llama.cpp b13636` `--moe-cache-fit` on Qwen4 `UD-IQ2_XXS` (`-cmoe -ot per_layer_token_embd=CPU --moe-cache-cpu-share 0 -fitt 512 -b 2048 -ub 2048 -ctk q4_0 -ctv q4_0`):** Strictly dominated on 15.2 GB RAM — MTP on (`3,386 MiB` cache) `30.5/26.9 tok/s`, `pp@16K 587.7 tok/s`, **`2,106/1,905 MB/100tok`** decode & **`57.8 GB`** prefill NVMe reads; MTP off (`3,921 MiB`) `38.7/39.7 tok/s`, `pp@16K 633.3 tok/s`, **`1,260/1,006 MB/100tok`** decode & **`51.1 GB`** prefill reads — slower than `b13099 -ncmoe 24` (`43.2/40.8 tok/s`, `1,824 tok/s` pp) and `3–4×` behind `PolyStrata` / `Basalt-Ampere`.
How: D-025's short daily drivers stand (`PolyStrata --kv nvfp4` for fast sampled short tasks; `Basalt-Ampere --kv k8v4 --spec 0` for max accuracy & `9.3 MB/100tok` NVMe wear). Keep DFlash-2 spliced into `qwen4.basalt` only as an optional greedy (`t=0`) / long-context speed mode (`--spec 8 --ram-reserve-mib 1024`, `116.2 tok/s` long; passing `--spec 0` disables it cleanly, or `undo-dflash2` reverses the splice). Do not run `Muse Glimmer 1.5` locally on 8 GB VRAM (use Colab per D-016 if ever needed; keep `models/gguf/Muse-Glimmer-1.5-30B/` and `packs/basalt-glimmer-*` until owner approves deletion). Keep `llama.cpp b13099` for `--mmproj` vision / HDMI fallback; drop `b13636 --moe-cache-fit`.
Evidence: `out/speed_basalt_q4_dflash2_k8v4_s8*.json`, `out/basalt_q4_dflash2_k8v4_t*.json`, `out/basalt_q4_dflash2_k8v4_extra_t*.json`, `out/basalt_q4_dflash2_k8v4_long_t0_s42.json`, `out/basalt_q4_dflash2_k8v4*.server.log`, `out/speed_basalt_glimmer_*.json`, `out/speed_b13636_*.json` (gitignored).

## D-027 · 2026-12-24 · Keep Qwen4 `UD-IQ2_XXS` after 10-model Colab `bench_v3` funnel (no new downloads)
> Update 2026-12-28: `gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` (`11.85 GiB`) has since been downloaded and SHA-256 verified to `models/gguf/gemma-4-26B-A4B-it-UD-Q3_K_M/` for local benchmarking; `thai-ocr` ran in D-028–D-029.
Why: Screened 10 candidates on `bench_v3.py` (45 code-scored tasks: 20 coding incl. 5 multi-turn sandbox agents, 15 research, 10 tools) on a Google Colab L4 24 GB VM (`llama-server` commit `77fe485`, `--ctx 32768`, `q8_0` KV, `--reasoning off`, ~14.1 CUs total; VM deleted cleanly after Stage 2, `182.57` CUs remaining).
- **Stage 1 (greedy `t=0, seed=42`, 10 models):** `gemma4_26b_q3km` **`36/45`** (`80.0%`, C `14/20` incl. `5/5` agent, R `15/15`, T `7/10`, `4` trunc, `60.4 tok/s`), `gemma4_26b_iq4xs` **`35/45`** (`77.8%`, C `12/20` w/ `3/5` agent, R `15/15`, T `8/10`, `2` trunc, `57.4 tok/s`), baseline **`qwen4_iq2xxs`** **`34/45`** (`75.6%`, C `10/20` w/ `3/5` agent, R `15/15`, T `9/10`, `0` trunc, `68.6 tok/s`), `groot_q4km` `32/45` (C `9/20`, `2` trunc, `1,103` toks/solved), `qwen4_gsq_iq2s` `31/45` (paired cleanly with Unsloth `IQ4_NL` PLE shard 2, `0` trunc), `gemma4_26b_q2kxl` `31/45` (agent collapsed `1/5`), `tiel_iq3xxs` `30/45` (C `7/20`), `qwen4_iq2xs` `30/45`, `groot_iq3xs` `29/45`, `inkling2_iq3xxs` `26/45` (C `3/20`, `18` truncs — audit confirmed `inkling2_iq3xxs` ignored `--reasoning off`, emitting uncapped `reasoning_content` on `25/45` tasks).
- **Stage 2 (3 sampled seeds `t=0.25`, `seeds 101/202/303`, finalists chosen via unanimous Gemini Neon + Opus 5.6 consult):**
  - `gemma4_26b_q3km`: **`34.33/45` (`76.3% ± 3.4%`)**, `pass^3` **`30/45`** (`66.7%`), Coding `12.00/20` (`v2_single_shot 6.00/9`, `single_shot 3.33/6`, **`agent 2.67/5` with `agent pass^3 = 0/5`**), Research `15/15`, Tools `7.33/10`, `4/135` truncations (`hc_unified_diff` truncated all 4/4 seeds).
  - `qwen4_iq2xxs`: **`33.67/45` (`74.8% ± 2.6%`)**, `pass^3` **`30/45`** (`66.7%`), Coding `9.67/20` (`v2_single_shot 6.00/9`, `single_shot 0.67/6`, **`agent 3.00/5` with `agent pass^3 = 2/5`**), Research `15/15`, Tools **`9.00/10`**, `0/135` truncations.
  - Paired bootstrap: **`+1.48 pp` (95% CI `[-8.89, +11.85] pp`, `p = 0.7582`, 6 wins / 6 losses)** — statistical tie overall. `compare.py` + server log + output audits confirmed `--reasoning off` held (`0` reasoning tokens on both finalists), zero template/parser bugs, and genuine model errors (`gemma4_26b_q3km` Stage 2 agent misses ran 12 valid tool turns failing visible tests; `ht_tool_first`/`ht_tool_absent` are known unprompted Gemma 4 tool-grounding misses).
  - `gemma4_26b_q3km` failed both consultants' pre-registered download gates (Overall `< +3.0 pp`, Coding `+2.33 < +2.5/+3.0`, Agent `pass^3` `0/5 < 4/5` and below baseline `2/5`, Tools `7.33` vs `9.00`, slower on L4 `60.4` vs `68.6 tok/s`). Stage 2 `bench_hard` `16K/28K` long & `--grounding-prompt` follow-ups hit a Colab kernel `KeyboardInterrupt` after `v3_3seed` and were not re-run since primary download gates had already failed.
How: Keep D-025 `Qwen4-35B-A3B-UD-IQ2_XXS` (`PolyStrata` + `Basalt-Ampere`) as daily driver; zero home `fetchbox` downloads queued. Only narrow niche where `gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` (`11.85 GiB`) clearly beat Qwen4 was hard single-shot coding (`3.33/6` vs `0.67/6`: `vc_sql_ledger`, `vc_async_limiter`, `vc_ts_state_machine`), available for optional later download if wanted. Next active project track is `experiments/thai-ocr/PLAN.md` § Next round.
Evidence: `experiments/llm-capability/out/v3_colab/stage1_*_t0_s42.{json,server.log}`, `stage1_leaderboard.md`, `stage2_{gemma4_26b_q3km,qwen4_iq2xxs}_t0.25_s{101,202,303}.json`, `stage2_finalists.md` (gitignored).

## D-028 · 2026-12-25 · Keep Vision after Typhoon OCR V2 (`0.8B`/`2B`) Colab eval, offline adapter/tolerance check & Paddle `dual-rec` 7-Eleven test
Why: Evaluated official `typhoon-ocr2-0.8b-Q8_0` (`0.95 GiB` + `mmproj`) and `typhoon-ocr2-2b-Q8_0` (`2.50 GiB` + `mmproj`) on Google Colab L4 (`llama-server` commit `5090ef2`, `--jinja --reasoning off -c 40960 --image-max-tokens 16384 -np 1 --port 18080`, `upscale_min_long(1600)`, `2.05` CUs spent, VM deleted cleanly; `108/108` `parse_ok`, `0` trunc, `0` reasoning leaks on both) across all 108 unique screenshots (`57-key`, `lineman`, `seven`, `slips`, `cards`, plus `4` extra LINE MAN screenshots) using both official full-page layout OCR (adapted to `OcrWord[]` and scored through shipped `personal-finance-app` parsers) and direct `bench_receipts.py` 57-key `{total, date}` KIE, followed by offline (`0` CU) adapter/tolerance feasibility checks and a local RTX 3070 PaddleOCR 7-Eleven root-cause & algorithmic ceiling test:
- **Stale scoring harness note:** `personal-finance-app/.runtime/local-ocr-compare.harness.ts` line 258 compared `key.discounts` (`string[]`) against `r.discounts` (`ReceiptDiscount[]`), falsely marking every 7-Eleven receipt with discounts as `WRONG` (depressing even Vision `117→107/117`). Corrected 7-Eleven digit scores (mapping `d.amountMinor`) are reported below.
- **Typhoon V2 fails D-007 primary subject (`lineman`) even after adapter fixes:** Baseline layout adapter scored `8/56` (`0.8B`, `1/7` orders, `2/2` extra) and `24/56` (`2B`, `3/7` orders, `1/2` extra) vs Vision and Paddle `vpad4-2` **`56/56`** (`7/7`). Lifting trailing currency (`฿/$ n.nn`) from wrapped multi-line dish blocks up to line 0's right edge (generic geometry, zero parser edits) lifts `2B` to **`48/56`** (`6/7`, `0` wrong, `0` wrong 14-drain joins) and `0.8B` to `24/56` (`40/56`, `5/7` if also splitting glued `DD MON YY HH:MM` timestamps). Remaining misses are unfixable model omissions (`2B` omitted dish prices on pair 4 and extra order 2; `0.8B` omitted a dish price on pair 3 and omitted order time + both discount `-` signs on pair 4).
- **Typhoon V2 7-Eleven (`13` receipts / `21` pages):** Baseline `0.8B` scored `72/117` (`8/13`, `0` wrong; `6/21` pages failed solely on `สาชา` vs `สาขา`) and `2B` scored `36/117` (`4/13`, `0` wrong, `21/21` pages; `TID*`×8 / `R*`×6 → `NEEDS_MORE`×8). A 1–2 char tolerance (`สา[ขช]า` / `TID[#*]`+`R[#*]`) lifts `0.8B` to **`117/117` (`13/13` complete, `13/13` items, `0` wrong, `11/13` payment)** and `2B` to **`108/117` (`12/13`, `12/13` items, `0` wrong, `8/12` payment)** — strong, but still missing `2/13`–`4/12` payment methods (keyed for ledger matching) and `4.86–8.57 s/img` even on L4 (~`15–30×` slower than local Paddle GPU).
- **Typhoon V2 slips, cards & direct KIE:** Through shipped parsers, both `0.8B` and `2B` hit **`59/59`** (`23/23`, `0` wrong) on keyed slips, **`36/36`** (`0` wrong) on `quick_check` slips (beating Paddle `vpad4-2` `35/36` amt / `19/36` date), and **`107/112` (`0` wrong)** on cards (`28/28` found). Direct 57-key KIE lagged badly (`0.8B` `0/57`, `2B` `19/57` vs `Nemotron E4B` / `Gemma 4 12B` `48/57`).
- **PaddleOCR 7-Eleven root cause & algorithmic dual-rec ceiling (local RTX 3070):** Inter-line gaps on 7-Eleven are clean (`min 7 px`, `med 17 px`; `vpad4-1` collapsed `เลขที่ใบเสร็จ` `21/21` → `เลขที่บเสร็จ` via CTC `48 px` resize-phase fragility, not line bleed). Across all 234 priced item lines, `th_PP-OCRv5_mobile_rec` had `0` wrong quantities and `0` wrong non-zero prices (`158/158` exact); **100% of digit/item failures** came from two Thai-vs-Latin prior confusions: **`0.00N` → `0.OON`** (`76/76` zero-priced promo lines) and **`7-Eleven` → `7-Eleveท`** (`11/21` base / `7/21` `vpad4-2` / `2/21` `vpad4-0`). Crop sharpening (`2×` Lanczos + unsharp) changed nothing (`76` `OON`, `7` `7-Eleveท`). Routing pure-ASCII crops and `>= 75%` ASCII sub-tokens to already-cached `PP-OCRv6_medium_rec` (`0` Thai chars, `0.31–0.57 s/img`, `2.2 GB` VRAM, zero parser hacks) lifted Paddle 7-Eleven from `32/117` (`4/13`, `0/13` items) to **`108/117`** (`12/13` complete/items, `0` wrong) on `vpad4-2` (keeping `56/56` LINE MAN, `58/59` slips; cards `105/112`) and **`117/117`** (`13/13`, `0` wrong) on `vpad4-0` — **but 7-Eleven `payment method` stayed `0/13` exact** (`th_PP-OCRv5_mobile_rec` Thai/mixed glyph errors) and `quick_check` slip dates stayed `19/36`, proving fine-tuning `th_PP-OCRv5_mobile_rec` on non-57 data is still required.
How: Keep Google Cloud Vision in `personal-finance-app`; do not download `typhoon-ocr2` GGUFs locally and hold off shipping `dual-rec` in `ocr_run.py` until fresh non-57 7-Eleven & LINE MAN screenshots arrive for D-007 validation and `th_PP-OCRv5_mobile_rec` fine-tuning.
Evidence: `experiments/thai-ocr/out/typhoon2-{0.8b,2b}-q8/` (gitignored), `personal-finance-app/.runtime/local-ocr-compare.details.tsv` (gitignored), `experiments/thai-ocr/PLAN.md`.

## D-029 · 2026-12-25 · Reject OpenThai 2.2 zero-shot; verify leak-free synthetic `th_PP-OCRv5_mobile_rec` fine-tune pipeline (keep Vision)
Why: Completed the zero-new-screenshot `thai-ocr` round (OpenThai 2.2 zero-shot, `quick_check` date root-cause diagnosis, and WSL HarfBuzz/PangoCairo synthetic-only `th_PP-OCRv5_mobile_rec` fine-tuning), scored through unmodified `personal-finance-app` parsers (with corrected `r.discounts.map(d => d.amountMinor)`):
- **OpenThai 2.2 (`iapp/OpenThai2.2-OCR-Text-20261127`, 2.02M params, ~8 MB ONNX, CPU `threads=4`, `0 MB` VRAM, native `words` boxes verified):** Fast on CPU (`0.41–0.71 s/img` across 111 images), but rejected across every subject: **LINE MAN `0/56`** (`0/7` orders, `0/2` extra, `12/14` pg), **7-Eleven `0/117`** (`0/13`, `10/21` pg), **slips `46/59`** (`1` wrong), **cards `101/112`** (`1` wrong, `26/28` found), **`quick_check` `3/36`** (`12/36` amt with **`7` wrong** — disqualifying silent wrong-money fills — `20/36` date). Masked inspection confirmed genuine model/digit errors on mobile screenshots and condensed receipts (consistent with iApp's own receipt benchmark caveat).
- **Paddle `vpad4-2` `quick_check` `17/36` `DATE_NOT_FOUND` diagnosis:** `17/17` misses stem from `PP-OCRv5_server_det` detecting the tall top-right `K+` bank logo (`y=37–131`, `20/36` slips vs `0/36` on Typhoon V2), which overlaps and appends onto the date line in `groupIntoLines` (`...น.K+`, bridging the title on `12/17`), breaking `MONTH_NAME_DATE`'s end-of-line anchor (`14/17` pure logo suffix/bridge; `3/17` also had a date-line glyph glitch).
- **Synthetic-only `th_PP-OCRv5_mobile_rec` fine-tuning (`WSL PangoCairo/HarfBuzz` ctypes renderer, 20 Thai fonts, zero real data / zero 57-key leakage; `968/968` param match with official `th_PP-OCRv5_mobile_rec_pretrained.pdparams`; `PaddleOCR-src` `AMP O1`, `bs=32`, 4 epochs ≈ `18 min` on RTX 3070, `5.8–6.4 GB` VRAM):**
  - Controlled 2×2 detector × recognizer ablation (`vpad4-2`) revealed PaddleOCR 3.7 auto-switches to `PP-OCRv6_medium_det` (`0.14–0.26 s/img`, `1,050 MB` VRAM) when `text_recognition_model_dir` is set without `text_detection_model_name`.
  - **`v6_medium_det` + `Synth V1 ep4` (`LR=1e-4`, 18K synthetic crops):** **LINE MAN `56/56`** (`7/7`, `+2/2` extra), **7-Eleven `116/117`** (`13/13` complete, `12/13` items, `21/21` pg, `76/76` `0.00N` / `0` `OON`, `21/21` `7-Eleven`, `1/13` payment), **slips `59/59`** (`0w`), **`quick_check` `36/36` amt** / `16/36` date, cards `98/112` (`1w`; `dt` dropped `28→19` because `Synth V1` omitted `/` in `วันที่/เวลา`) — proving pure-synthetic fine-tuning cures both 7-Eleven recognizer bugs in one `0.14–0.26 s/img` model. (`v5det + Synth V1 ep4` also fixed `7-Eleven 21/21` and `0.00N 74/76`, but decoded the icon left of `สาขา` as `A สาขา 7-Eleven`, failing `0/21` branch regex.)
  - **`v6_medium_det` + `Synth V2` (`LR=8e-5`, 18K crops adding `วันที่/เวลา` slash-labels, `เ`-vs-`L` contrast & glued Thai+`7App` payment vocab):** **`ep4`** restored cards to **`107/112`** (`1w`) with LM `56/56` (`+2/2`), slips `59/59`, qc `36/36` amt, and **`best_accuracy`** reached **`110/112` cards (`0w`)** (beating Vision/Typhoon `107/112`, LM `55/56` `1w`), while lower LR and reduced `0.00N`/`7-Eleven` weight left 7-Eleven under-converged at epoch 4 (`35–36/117`, `18/21` pg).
How: Keep Google Cloud Vision in `personal-finance-app`; drop OpenThai 2.2. Next `thai-ocr` step: run `Synth V2` at `LR=1e-4` for `5–6` epochs (with `0.00N`/`7-Eleven` weight restored alongside slash-labels & payment vocab) and drop in fresh non-57 7-Eleven & LINE MAN screenshots when provided by owner.
Evidence: `experiments/thai-ocr/out/openthai2.2-cpu{,-words}/`, `experiments/thai-ocr/out/paddle-gpu-{v6det-official,v5det-ft1-ep*,v6det-ft1-ep*,ft-synth1-*,v6det-ft2-*,v5det-ft2-*}-vpad4-2/`, `.tmp/paddle_rec_ft/{synth_data,synth_data_v2,ckpt_synth_v1,ckpt_synth_v2}/` (all gitignored), `experiments/thai-ocr/PLAN.md`.

## D-030 · 2026-12-28 · Reconcile finance-app drift: reframe `categorise` for statement insights, prune stale `thai-ocr` follow-ups
Why: Direct inspection of `D:\Projects\personal-finance-app` (`PLAN.md`, `DECISIONS.md`, `docs/gotchas/parsing.md`, git history, and sample timestamps) showed two areas of cross-repo drift:
- **`experiments/categorise/` (finance-app task 25):** `personal-finance-app` already shipped 32 categories (14 subcategories), provenance/review tables (backup v14), and deterministic auto-categorisation (`D-245`, `D-249`, Oct 2026), and its `PLAN.md` task 25 explicitly states *"An LLM step is not planned."* The original premise ("nothing categorised yet; build a rule baseline first") was stale.
- **`experiments/thai-ocr/`:** `personal-finance-app` updated `lib/delivery-lineman.ts` on 2026-12-25/28 (`D-320`, `D-321`) for LINE MAN's Dec 2026 UI redesign (pinned order time above `Order No`, pinned-time join, `Call restaurant` boundary, whole-baht / struck-through prices, `Low-cost delivery`, `Payment Method`, `>`/`<` back arrow, icon stripping), while every LINE MAN screenshot in `data/` and `personal-finance-app/receipts_sample/food_delivery/lineman/` (newest `2026-10-02`) is from the old layout — leaving 0% coverage of the live D-007 primary UI. Slip/7-Eleven parsers also evolved (`D-250`–`D-262`, `D-317`, `D-320`), and Vision is back up under an 800/mo DB cap (`D-316`).
How:
- Keep `experiments/categorise/` parked and reframed to test local LLM capability on **analysing bank statement rows for insights** (spending trends, recurring/anomalies, natural-language Q&A over local exports — and optionally leftover merchants) rather than waiting on categories to be built.
- In `experiments/thai-ocr/`, drop the secondary `quick_check` `K+` logo filter check (slips are secondary per D-007) and drop patching stale `personal-finance-app/.runtime/local-ocr-compare.harness.ts` (keep the unified scorer inside `local-llm`). Require **Dec 2026 layout LINE MAN screenshots** for D-007 validation; keep `Synth V2 @ LR=1e-4` (`5–6` epochs) as an optional local fine-tune step.
Evidence: `D:\Projects\personal-finance-app\{PLAN.md,DECISIONS.md,docs/gotchas/parsing.md}`, commits `0af7ace`, `77dcef9`, `d7d61f9`, `experiments/categorise/PLAN.md`, `experiments/thai-ocr/PLAN.md`, `README.md`.

## D-031 · 2026-12-28 · Validate held-out Dec-2026 LINE MAN & 7-Eleven samples; `min_conf=0.50` fixes `v6det` chevron reads, `Synth V3` proves payment gain (`6/8`) & reveals 6-epoch decimal-space overfitting (keep Vision)
> Update 2026-12-28 (D-032): A 4-epoch Cosine rerun on `synth_data_v3` still produced `23–86` decimal-space splits, disproving the 6-epoch LR hypothesis; the true root cause was a `25–35%` synthetic crop width mismatch fixed in `Synth V4` (`0` splits across all 4 epochs, `10/13` exact payment).
Why: Staged 32 fresh unique non-57 screenshots in gitignored `data/receipts_sample/` (`food_delivery/lineman_dec2026/`: 12 imgs = 5 valid Dec-2026 orders + 1 shared-เป๋าตัง negative; `7-11_new/heldout/`: 5 imgs = 1 valid 2-page receipt `946+948`, 1 true non-overlapping pair `950+951`, 1 no-`R#` negative `949`; `7-11_new/tax_inv_requested/`: 15 non-57 7-Eleven receipts carrying `ขอใบกำกับภาษีแล้ว` on the `รายการสินค้า` row, refused by `personal-finance-app`'s `BODY_START = /^รายการสินค้า$/u` even on Vision) and ran a controlled 2×2 diagnostic + 6-epoch `Synth V3` fine-tune scored through unmodified `personal-finance-app` parsers across all 7 subjects (`128` images):
- **`PP-OCRv6_medium_det` + `min_conf=0.50` cures Dec-2026 LINE MAN:** At `min_conf=0.0`, `v6det` boxed the `<` back-arrow icon next to `Order details` at `0.308–0.424` confidence (`L`/`Z`/digit vs `0.766–0.929` for valid `<` and `0.98–1.00` for `Order details`), collapsing Dec-2026 LINE MAN to `5–6/12` pg (`1/5` orders). Filtering at `min_conf=0.50` lifted **`v6det + Synth V1 ep4`** (`1,050 MB` VRAM, `0.18–0.41 s/img`) to **`5/5` Dec-2026 LINE MAN (`12/12` pg, `planCap=5/5`, `paotang` refused)**, **`56/56` old LINE MAN (`+2/2` extra)**, **`116/117` 7-Eleven (`13/13` comp, `12/13` items, `1/13` pay)**, **`1/1` held-out 7-Eleven (`946+948`, `12` items, `noR` refused)**, **`59/59` slips (`0w`)**, **`36/36` `quick_check` amts (`0w`)**, and **`99/112` (`0w`) cards**. Official `v5det + vpad4-2 (c=0.0)` also scored **`5/5` Dec-2026 LINE MAN (`12/12` pg)** and `56/56` old LM, with `32/117` 7-Eleven (`0/1` held-out `946+948`), `58/59` slips, `107/112` (`1w`) cards.
- **7-Eleven payment-method diagnosis & `Synth V3` (`20K` train / `1.5K` val, `LR=1e-4`, 6 epochs, `AMP O1`, `bs=32`, adding condensed `ู` vs `ุ` + `เ` vs `L` contrast & Dec-2026 LM UI):** Masked diff on `Synth V1 ep4` showed 12/12 payment misses were `เ → L` (`12/12`), `ู → ุ` (`8/12`), and `ท → n` (`1/12`, `lenDiff=0`). **`Synth V3 ep3` (`v6det`, `c=0.50`)** jumped exact 7-Eleven `payment method` from **`1/13` → `6/8` (`75%`)** while scoring **`56/56` old LM**, **`5/5` Dec-2026 LM (`12/12` pg)**, **`59/59` slips (`0w`)**, **`109/112` (`0w`) cards**, and **`36/36` `quick_check` amts** — confirming the synthetic contrast works. However, running `LR=1e-4` across 6 epochs (`3,750` steps, staying high-LR through `ep2–ep3`) caused CTC to overfit and insert spaces around decimal points (`DD . DD`, `0 . 00N`: `trail_dot`/`lead_dot` grew `0` at `ep1` → `8` at `ep3` → `>30` at `ep6`, despite `0` `OON` errors), dropping 7-Eleven to `69/117` (`8/13`) at `ep3`, `25/117` at `ep4`, and `8–9/117` at `ep5–ep6` (`0/117` at `pad=4,4,0`) while `ep6` still held `56/56` old LM, `5/5` Dec-2026 LM, and `110/112` (`0w`) cards.
How: Keep Google Cloud Vision in `personal-finance-app`. Best single local checkpoint today is `v6det + Synth V1 ep4 (vpad4-2, min_conf=0.50)`. Next optional `thai-ocr` step: train `Synth V3` data on a **4-epoch Cosine schedule** (~2,250 steps, matching `Synth V1`'s decay) so LR settles before decimal-space overfitting, unifying `ep3`'s `6/8` payment + `109/112` cards with `V1`'s `116/117` 7-Eleven (`1/1` held-out) and `5/5` Dec-2026 LINE MAN.
Evidence: `experiments/thai-ocr/out/paddle-gpu-{v5det-official-vpad4-2-all7,v6det-ft1-ep4-vpad4-2-c50,v6det-ft3-ep{1,2,3,4,5,6}-vpad4-2-c50,v6det-ft3-best-vpad4-2-c50,v6det-ft3-ep6-vpad4-4-c50}/` (gitignored), `.tmp/paddle_rec_ft/{synth_data_v3,ckpt_synth_v3,exported_synth_v3,train_synth_v3.log}` (gitignored), `experiments/thai-ocr/PLAN.md`.

## D-032 · 2026-12-28 · Prove synthetic crop-width root cause of CTC decimal splits (`Synth V4`: `279/279` prices, `10/13` 7-Eleven pay); defer `Synth V4.1` and prioritize `64K–256K` LLM context
> Update 2026-12-29 (D-035): `Synth V4.1` completed — restricting positive `letter_spacing` to single-token ASCII crops fixed `ยอดสุทธิ <N> ชิ้น` (`13/13`) and lifted 7-Eleven payment to `13/13` (`279/279` prices, `108/112` `0w` cards); `v6det + Synth V1 ep4 (min_conf=0.50)` stays best unified local checkpoint.
Why: Controlled 4-epoch Cosine reruns on `th_PP-OCRv5_mobile_rec` (`AMP O1`, `LR=1e-4`, `warmup_epoch=1`, `bs=32`, evaluated with `PP-OCRv6_medium_det`, `pad=4,2,0`, `min_conf=0.50` across all 7 subjects / `128` images) pinned down the exact geometry mechanism behind D-031's decimal-space regression:
- **`Synth V3 4-epoch` disproved the 6-epoch LR hypothesis:** Running `synth_data_v3` on a 4-epoch Cosine schedule (`2,500` steps, matching `Synth V1`) still produced `23–86` decimal-space splits across `ep2–ep4` (`0.00N` collapsed `76 → 5` at `ep4`, `lone=15, trail=61, lead=10`, dropping 7-Eleven to `17–45/117` and slips `59 → 56/59`, with `0/13` payment `e→L: 11`). Checking all historical `V1`/`V2`/`V3` checkpoints confirmed even `V1 ep2` (`50` splits) and `V2 ep4` (`42` splits) had the same instability.
- **Root cause — `25–35%` horizontal compression mismatch:** Measuring scale-invariant `char_w / height` (`cph`) on real screenshots vs `synth_data_v3` showed real 7-Eleven prices sit at `p10=0.56, med=0.60, p90=0.61` (`slips 0.45/0.52/0.58`, `cards 0.43/0.51/0.60`) and real Thai across all 5 subjects sits at `med=0.40–0.44` (`p10=0.31–0.35`), whereas `synth_data_v3` sat at `0.37/0.47/0.57` (prices) and `0.20/0.29/0.42` (Thai) due to narrow legacy fonts (`Cordia`/`Browallia`/`Angsana`), `x_scale 0.65–0.96` squishing, and zero monospace/letter-spacing.
- **`Synth V4` (geometry-matched `20K` train / `1.5K` val, zero real data: dropped narrow legacy fonts, added monospace `Consolas`/`Courier New`/`DejaVu Sans Mono`/`Ubuntu Mono` for ASCII prices, Pango positive `letter_spacing`, `x_scale 0.80–1.34`; verified `price cph 0.48/0.61/0.76`, `thai cph 0.27/0.39/0.53`; val `acc = 99.73%`):**
  - **100% eliminated decimal-space splits across every epoch (`ep2`, `ep3`, `ep4`, `best`):** **`279/279`** intact prices, **`76/76` `0.00N`**, **`0` `OON`**, **`0` `lone/trail/lead_dot`** — and lifted exact 7-Eleven payment to **`10/13` (`0` `e→L`)** at `ep3`/`best` alongside **`56/56`** old LM, **`5/5`** Dec-2026 LM (`ep3`), **`59/59`** slips (`ep2`/`ep4`), and **`36/36`** `quick_check` amts (`105/112` `1w` cards).
  - **Over-correction on multi-word Thai lines:** Applying positive `letter_spacing` (`0–2.2 pt`) to multi-word Thai crops pushed the CTC space threshold too wide, gluing the narrow space in `ยอดสุทธิ <N> ชิ้น` on `7/10` receipts (`parseReceiptText` `"No payment line was found."` ×6 because `NET_LINE` never armed the payment block) and keeping 7-Eleven parser score at `36/117` (`4/13`).
How: Keep Google Cloud Vision in `personal-finance-app` and `v6det + Synth V1 ep4 (vpad4-2, min_conf=0.50)` as the best unified local OCR checkpoint. Defer the 1-run **`Synth V4.1`** fix (restrict positive `letter_spacing` strictly to single-token ASCII/price crops, `0` letter-spacing on multi-word Thai lines, include `ยอดสุทธิ N ชิ้น` explicitly) for later; next session shifts to the owner's main current goal — pushing **real filled LLM context size (`64K–256K`)** on 8 GB VRAM / 15.2 GB RAM (`Basalt-Ampere` + `KyokoTanaami/strata-relic` + `PolyStrata`, `experiments/llm-capability/PLAN.md`).
Evidence: `experiments/thai-ocr/out/paddle-gpu-v6det-{ft3ep4,ft4}-{ep2,ep3,ep4,best}-vpad4-2-c50/` (gitignored), `.tmp/paddle_rec_ft/{synth_data_v4,ckpt_synth_v3_ep4,ckpt_synth_v4,train_synth_v3_ep4.log,train_synth_v4.log}` (gitignored), `experiments/thai-ocr/PLAN.md`.

## D-033 · 2026-12-28 · Real filled `64K–256K` Qwen4 context ladder: adopt `Basalt-Ampere v0.11` (`nvfp4`) & `PolyStrata v0.2.20-poly.18` (`--kv-block-cache 4096`); keep `strata-relic v0.1.0` as low-wear reference; reject BasinKV & PolyStrata stage/draft/cold-LUT flags
> Update 2026-12-28 (D-034): Local 45-task `bench_v3` (`t=0, seed=42, ctx=32768`) confirmed `Basalt k8v4` matches Colab `q8_0` (`34/45`, `11/20` coding) while `nvfp4` drops single-shot coding (`Basalt nvfp4` `31/45`, `PolyStrata nvfp4` `32/45`, both `0/6` `vc_*`, while keeping `15/15` research & `8–9/10` tools) — prefer `k8v4` for coding and `nvfp4` for long-context reading/synthesis or fast agent/tool loops.
Why: Ran a 27-config detached real-filled long-context ladder (`64,503` / `130,145` / `260,101` non-repeating operational log tokens, 2 distinct 6-digit passkeys at 25% & 75% depth + 256-token summary, `t=0`, `seed=42`, `prompt-cache=0`, `conversation-cache-mib=0`, Edge closed, `8,490 MB` free RAM, RTX 3070 `0 MiB` idle on USB-C → DP, driver `621.47`, `bench_speed.Sampler` VRAM/DXGI-Shared/RAM/NVMe telemetry) on `Qwen4-35B-A3B-UD-IQ2_XXS` across three updated Ampere engines — **all three reached real filled `256K` (`260,101` tokens) with `2/2` exact-format dual-passkey recall and coherent summaries**:
- **`Basalt-Ampere v0.11.0-ampere.4` (`qwen4.basalt`, `--ple-io direct --prompt-cache 0 --conversation-cache-mib 0 --spec 0 --reasoning-effort none`, `8/8` passed `2/2`):**
  - **256K winner (`--kv nvfp4 --ram-reserve-mib 1024 --resident-budget-gib 2`):** **`2,957.5 tok/s`** prefill (`92.9 s` total wall), **`59.0 tok/s`** decode (zero drafter), **`6,883 MiB`** VRAM (below `7.25 GiB` DXGI cap), `2,280 MB` minRAM free, **`53.4 MB/100tok`** decode disk (`76.7 GB` prefill disk; placed `2.3 GiB` RAM experts + `6.3 GiB` CUDA0 + elastic `1.8 GiB` `nvfp4` KV).
  - **128K (`--kv nvfp4 --resident-budget-gib 1`):** **`3,060.2 tok/s`** pp (`47.2 s` wall), **`60.2 tok/s`** tg, `6,883 MiB` VRAM, `700 MiB` Shared, `3,205 MB` minRAM, `269 MB/100tok` decDisk (`57.7 GB` pfDisk).
  - **64K (`--kv k8v4 --resident-budget-gib 1/2`):** `2,308–2,356 tok/s` pp, `53.6–58.7 tok/s` tg, `6,995 MiB` VRAM, `700 MiB` Shared, `31.9–32.9 s` wall.
  - **`k8v4` / `int8 + kv-disk` @ 128K–256K:** `k8v4 + --kv-resident 20480` hit `2,448 pp / 56.7 tg` @ 128K and `2,458–2,461 pp / 51.7–55.0 tg` @ 256K (`111 s` wall), while `int8 + --kv-resident 20480 + --kv-disk` hit `2,838 pp / 50.3 tg` @ 256K (`96.9 s` wall, `3,324 MB` minRAM). Server logs showed pinned RAM KV (`~2.1 GiB` for `k8v4`) pushed Basalt's RAM floor over budget, capping RAM experts at `0.3 GiB` (`4.1 GiB` on SSD) and causing `165–189 GB` prefill SSD reads (`463–586 MB/100tok` decode).
- **`PolyStrata v0.2.20-poly.18` (in-place GGUF, `--vram-physical --vram-pool --vram-reserve-mib 384 --ple-direct --prompt-cache 0`, MTP-8, `11/11` passed `2/2`):**
  - **64K exact (`--kv nvfp4 --ram-experts-mib 3072`):** `1,944.1 tok/s` pp, **`81.3 tok/s`** decode, `7,643 MiB` VRAM, `3,557 MB` minRAM, **`6.6 GB`** prefill disk, **`126.8 MB/100tok`** decode disk (`36.3 s` wall).
  - **128K & 256K exact (`--kv nvfp4 --kv-block-cache 4096 --ram-experts-mib 2048/1024`):** **`1,976.7 pp / 66.1 tg`** @ 128K (`70.0 s` wall, `13.7 GB` pfDisk, `216 MB/100t` decDisk) and **`1,939.8 pp / 55.4 tg`** @ 256K (`140.8 s` wall, `42.8 GB` pfDisk, `534 MB/100t` decDisk, `2,085 MB` minRAM; after prefill `--kv-block-cache 4096` reclaimed `1.38 GiB` VRAM back to `3,838 → 5,386` experts, keeping `81.6%` MTP-8 acceptance).
  - **BasinKV rejected (settles C6/C17):** Both `--basinkv-qsa` and `--basinkv-index sphere` (`--basinkv-hot-quant q8_0 --basinkv-kv-quant wht_int4`) passed `2/2` recall at 128K & 256K, but prefill collapsed `2.5–4.1×` (`782 tok/s` @ 128K, `477–478 tok/s` @ 256K → `548–550 s` wall vs `140.8 s`) with higher prefill disk reads (`63.9–90.1 GB`) and no decode win (`48.7–65.4 tok/s`).
  - **Untested 64K flags rejected (all regressed vs `1,944 pp / 81.3 tg / 127 MB/100t`):** `--stage-ring 1 --stage-next 1 --draft-head-q4 --draft-vocab-file` (`1,396 pp / 74.1 tg`), `--stage-ring 1 --stage-next 1 --draft-screen` (`1,345 pp / 74.4 tg`), and `--cold-q2-lut` (`78.3 s` load, `1,908 pp / 51.7 tg`, `880 MB/100t` decDisk).
- **`strata-relic v0.1.0` (`trunk40.gguf` + `iq_pack.py --compat-bf16` + `qwen4exp-40x256.strp`, `STRATA_EXACT=1`, `--ple-io direct --ple-ram-heads 0 --kv-resident 20480`):**
  - Default `0/5` crashed immediately on long prefill with CUDA `illegal memory access` (`PLE rows' upload` / `prefill to_bf16`) triggered by auto-enabled `STRATA_PREFILL_LAYER_MAJOR` (32K super-chunks).
  - Setting **`STRATA_PREFILL_LAYER_MAJOR=0`** fixed `3/3` cleanly (`2/2` exact recall each): `64K k8v4` `1,558.7 pp / 48.6 tg` (`4.1 GB` pfDisk, `46.7 s`), `128K k8v4` `1,540.2 pp / 47.9 tg` (`2.9 GB` pfDisk, `78.7 MB/100t` decDisk, `89.9 s`), and `256K q4_0` `1,430.6 pp / 47.5 tg` (**`4.3 GB` pfDisk — `10–18×` less prefill NVMe wear**, `94.2 MB/100t` decDisk, `187.2 s`, `6,615 MiB` VRAM), at the cost of slower prefill and tighter host RAM (`854 MB` minRAM free at 256K from `3.2–4.1 GiB` page-locked RAM experts).
How: For **`64K`** real filled Qwen4 context, use **`PolyStrata v0.2.20-poly.18`** (`--kv nvfp4 --ram-experts-mib 3072`: `81.3 tok/s`, `6.6 GB` pfDisk, DP-only) or `Basalt-Ampere v0.11` (`--kv k8v4` if max short accuracy / DXGI headroom matters). For **`128K–256K`**, use **`Basalt-Ampere v0.11.0-ampere.4`** (`--kv nvfp4 --ram-reserve-mib 1024 --resident-budget-gib 2 --ple-io direct --prompt-cache 0 --conversation-cache-mib 0 --spec 0`: `2,958–3,060 tok/s` pp, `59.0–60.2 tok/s` tg, `53.4 MB/100t` decDisk at 256K) for fastest turnaround, or **`PolyStrata v0.2.20-poly.18`** (`--kv nvfp4 --kv-block-cache 4096`: `1,940–1,977 pp / 55.4–66.1 tg`, `2–4×` less prefill NVMe wear, in-place GGUF). Keep `strata-relic v0.1.0` (`STRATA_PREFILL_LAYER_MAJOR=0`) as an optional MIT exact-math / lowest-NVMe-wear (`4.3 GB` @ 256K) reference. Do not use BasinKV, `--stage-ring`, `--draft-head-q4`, `--draft-screen`, or `--cold-q2-lut` on this laptop.
Evidence: `experiments/llm-capability/out/longctx_ladder_summary.md`, `longctx_ladder.log`, `longctx_*.{json,server.log}` (27 runs, gitignored).

## D-034 · 2026-12-28 · Local `bench_v3` (`nvfp4` vs `k8v4`) & `Gemma 4 26B-A4B UD-Q3_K_M` benchmark: keep `Basalt k8v4` for coding, `nvfp4` for fast agent/tools & `128K–256K` reading, and `Gemma 4 26B` (`PolyStrata --kv int8`) as optional single-shot coding specialist
Why: Ran a detached `0`-CU local suite (Edge closed, RTX 3070 `0 MiB` idle on USB-C → DP, driver `621.47`, `ctx=32768`, `bench_speed.Sampler` VRAM/Shared/RAM/NVMe telemetry) covering (a) 45-task greedy `bench_v3.py` (`t=0, seed=42`) parity on `Qwen4-35B-A3B-UD-IQ2_XXS`, (b) local `gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` (`11.85 GiB`) speed probes (`d=0, 16384`, `reps=3, gen=256`), and (c) local `bench_v3.py` on the winning Gemma 4 26B engine, followed by `compare.py` across all pairs and direct failing-output + server/engine log audits:
- **Qwen4 `UD-IQ2_XXS` local `bench_v3.py` (`45` tasks, `0` reasoning leaks, `0` truncations across all 3 runs):**
  - **`Basalt-Ampere v0.11.0-ampere.4` `--kv k8v4` (`--resident-budget-gib 4 --ple-io direct --prompt-cache 0 --conversation-cache-mib 0 --spec 0 --reasoning-effort none`):** **`34/45` (`75.6%`)** at **`79.8 tok/s`** (`514.8 s` wall vs Colab L4 `611.6 s`, `7,115 MiB` VRAM, `2,006 MiB` Shared, `3,057 MB` minRAM) — matches D-027 Colab L4 `q8_0` (`34/45`) overall (`+3 / -3` flips, `0` `compare.py` red flags) with **Coding `11/20`** (`6/9` v2, `2/6` v3, `3/5` agent), **Research `15/15`**, **Tools `8/10`**.
  - **`Basalt-Ampere v0.11.0-ampere.4` `--kv nvfp4` (exact same-engine A/B, `0` confounders, `0` red flags):** **`31/45` (`68.9%`, `-3` vs `k8v4`)** at `82.2 tok/s` (`567.0 s` wall — slower overall due to extra agent retries; `7,115 MiB` VRAM, `3,071 MB` minRAM). Every net loss landed in **Coding (`11 → 8/20`: `v2 6/9`, `v3 0/6`, `agent 2/5`; Research `15/15` and Tools `8/10` tied)** via `-4` losses (`hc_semver_sort`, `vc_ts_state_machine`, `vc_log_parser_stream`, `va_router_middleware`) vs `+1` win (`hc_csv_quoted`). Output/log audit confirmed genuine code-logic misses (`0` template/truncation bugs, identical `prompt_tokens`).
  - **`PolyStrata v0.2.20-poly.18` `--kv nvfp4` (`--vram-physical --vram-pool --vram-reserve-mib 384 --ram-experts-mib 4608 --ple-direct --prompt-cache 0`, MTP-8, `5,863/10,496` experts in VRAM):** **`32/45` (`71.1%`)** at **`129.8 tok/s`** (`369.5 s` wall — `1.66×` faster than Colab L4; `7,711 MiB` VRAM, `472 MiB` Shared, `2,479 MB` minRAM). Showed the same `nvfp4` single-shot coding dip (`8/20`: `v2 4/9`, `v3 0/6`), while excelling on **multi-turn agent coding (`4/5`)**, **Research (`15/15`)**, and **Tools (`9/10`, matching Colab)**.
- **`gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` (`11.85 GiB`) local speed & `bench_v3.py`:**
  - `Basalt-Ampere` only converts Gemma 4 from Google's ~52 GB BF16 checkpoint (`tools/convert/checkpoint_gemma4.py`), not from GGUF, so local `UD-Q3_K_M.gguf` ran on `PolyStrata v0.2.20-poly.18` (in-place GGUF; tokenizer extracted & round-trip verified to `packs/polystrata-gemma4-26b-q3km/tokenizer/`) and `llama.cpp b13099`.
  - **Speed probe (`d=0, 16384`, `reps=3, gen=256`, `ctx=32768`):** **`PolyStrata v0.2.20-poly.18 --kv int8 --ram-experts-mib 4096 --no-draft`** crushed `llama.cpp` by **~3×** even without a draft model — **`69.0 tok/s`** @ d0, **`59.6 tok/s`** @ 16K, **`1,833.8 tok/s`** `pp@16K`, **`9.1 MB/100t`** decDisk, `965 MB` pfDisk, `7,777 MiB` VRAM (`1,705/3,840` experts in `4.2 GiB` VRAM), `602 MiB` Shared, `1,999 MB` minRAM (`--kv int8k`: `67.2 / 58.9 tok/s`, `1,856.8` pp@16K, `13.2 MB/100t`, `2,624 MB` minRAM). **`llama.cpp b13099`** (`q8_0` KV, `-b/-ub 2048`) ran at `21.7 / 20.5 tok/s` (`-cmoe`, `929.0` pp@16K, `113.4 MB/100t`, **`17 MB`** minRAM) and `23.8 / 23.3 tok/s` (`-ncmoe 26`, `1,026.1` pp@16K, `19.5 MB/100t`, **`51 MB`** minRAM).
  - **Local `bench_v3.py` (`PolyStrata --kv int8`, `45` tasks, `t=0, seed=42`):** **`33/45` (`73.3%`)** at **`76.6 tok/s`** (`1,096.0 s` wall — faster than Colab L4's `60.4 tok/s` / `1,231 s`!), `7,817 MiB` VRAM, `514 MiB` Shared, `2,528 MB` minRAM, `0` reasoning leaks. Breakdown: **Coding `11/20`** (`5/9` v2, **`3/6` v3 single-shot** — passing `vc_sql_ledger`, `vc_async_limiter`, `vc_ts_state_machine` — `3/5` agent), **Research `15/15`**, **Tools `7/10`** (same unprompted `ht_tool_first` / `ht_tool_absent` misses as Colab), and the exact same **`4` 8,192-tok truncations** (`hc_unified_diff`, `hc_csv_quoted`, `vc_regex_escape`, `vc_patch_apply`; `-4 / +1` vs Colab Stage 1 `36/45`, in line with D-027 Stage 2's `34.33 ± 1.5 / 45` / `agent 2.67/5`).
How: Keep **`Qwen4-35B-A3B-UD-IQ2_XXS`** as primary daily driver, with a sharper KV split: use **`Basalt-Ampere v0.11 --kv k8v4`** (`34/45`, `11/20` coding, `79.8 tok/s`) for short/medium coding (`<= 64K`) — and `Basalt --kv k8v4 --kv-resident 20480` (`2,458 pp / 55 tg` @ 256K) for precision-sensitive `128K–256K` coding; use **`Basalt-Ampere v0.11 --kv nvfp4`** (`2,958–3,060 pp / 59–60 tg`) for `128K–256K` research/reading/synthesis (where `nvfp4` holds `15/15` research and `2/2` passkey recall); and use **`PolyStrata v0.2.20-poly.18 --kv nvfp4`** (`129.8 tok/s`, `4/5` agent, `9/10` tools, `15/15` research) for fast interactive agent/tool/chat loops. Keep **`gemma-4-26B-A4B-it-UD-Q3_K_M.gguf`** locally on **`PolyStrata v0.2.20-poly.18 --kv int8`** (`69–77 tok/s`, `~2.0–2.5 GB` free RAM, DP-only) as an optional local specialist for hard single-shot coding (`3/6` `vc_*`); skip `llama.cpp` for Gemma 4 26B on 15.2 GB RAM.
Evidence: `experiments/llm-capability/out/v3_gemma4_summary.md`, `v3_gemma4_suite.log`, `v3_{basalt11_k8v4,basalt11_nvfp4,poly18_nvfp4}_qwen4_t0_s42.{json,telemetry.json,server.log}`, `speed_{poly18,llama_b13099}_gemma4_26b_*.{json,server.log}`, `v3_gemma4_26b_q3km_local_t0_s42.{json,telemetry.json,server.log,engine.log}` (all gitignored).

## D-035 · 2026-12-29 · Complete `Synth V4.1` (`13/13` 7-Eleven pay, `13/13` net line, `279/279` prices, `108/112` `0w` cards); keep Vision & `v6det + Synth V1 ep4` unified local baseline
Why: Trained and evaluated `Synth V4.1` (`20,000` train / `1,500` val WSL2 PangoCairo crops, zero real data, 4 epochs Cosine, `LR=1e-4`, `warmup=1`, `AMP O1`, `bs=32`, ~20m6s RTX 3070, best val `acc=0.99728`, `norm_edit_dis=0.99973` at ep4; evaluated across all 7 subjects / `128` images with `PP-OCRv6_medium_det + vpad4-2 + min_conf=0.50`, `0.14–0.25 s/img`, `1,050 MB` VRAM). The surgical V4.1 fix restricted positive Pango `letter_spacing` strictly to single-token pure-ASCII crops (`2,327` train / `212` val, `multiword=0, thai=0`), kept uniform `x_scale` on Thai, and explicitly added `ยอดสุทธิ <N> ชิ้น [<amt>]` (`150` train / `13` val):
- **Both D-032 targets hit 100% simultaneously on `V4.1-ep4`:** **`279/279`** intact 7-Eleven prices, **`76/76` `0.00N`**, **`0` `OON`**, and **`0` `lone/trail/lead_dot`** across all 4 exported checkpoints (`ep2`, `ep3`, `ep4`, `best`), **`13/13` `ยอดสุทธิ <N> ชิ้น`** (`0` glued), and **`13/13` exact 7-Eleven payment (`e→L=0, ู→ุ=0, other=0`)** — the first `100%` payment checkpoint (`ep2` `11/13` pay / `12/13` net; `ep3` `2/13` pay / `13/13` net; `best` `0/13` pay / `13/13` net).
- **Full 7-subject shipped-parser scorecard (`V4.1-ep4` vs `V4.1-best` vs control `V1-ep4`):**
  - `V4.1-ep4`: old LM **`56/56`** (`7/7`, `+2/2`), 7-Eleven held-out **`1/1` (`5/5` pg, `12` items, `noRRef=true`)**, cards **`108/112` (`0w`, `28/28` found)**, `quick_check` **`36/36` amt (`0w`)**, slips `58/59 (0w)`, 7-Eleven `90/117` (`10/13` comp/items, **`10/10` payment**, `15/21` pg, `6` `NOT_A_RECEIPT`), Dec-2026 LM `1/5` (`7/12` pg, `paotangRef=false`).
  - `V4.1-best`: old LM `56/56`, Dec-2026 LM **`5/5` (`12/12` pg)**, cards **`108/112` (`0w`)**, slips `58/59`, `quick_check` `36/36` amt, 7-Eleven `45/117` (`10/21` pg, `0/5` pay).
- **Value-free root-cause check confirmed all `V4.1-ep4` page refusals are two narrow single-glyph quirks:**
  - On `seven`, all `6/21` `NOT_A_RECEIPT` misses are `7-Eleven → 7-Eleve*` (`15/21` exact `7-Eleven`, `6` `7-Eleve*`; `21/21` `รายการสินค้า`, `21/21` `สาขา`, `21/21` `รหัสร้าน`, `21/21` date, `20/21` `เลขที่ใบเสร็จ`).
  - On `lineman_dec2026`, all `5/5` refused pages failed `NOT_AN_ORDER` (`HEADING = /^[<>]?\s*Order details\b/u`) solely because `PP-OCRv6_medium_det` boxed the `<` back-arrow icon left of `Order details` and `V4.1-ep4` decoded it as a single uppercase letter `[A-Z]` at `conf >= 0.50` (`none=1, ltgt=6, upper1=5, other=0`), whereas `V1-ep4` (`none=7, ltgt=5, upper1=0`) and `V4.1-best` (`none=6, ltgt=6, upper1=0`) passed `12/12` pages; every other fixed check on those 5 pages (`Menu`, `Order No`, pinned timestamp, `Call restaurant`) was `100%` intact.
How: Keep Google Cloud Vision in `personal-finance-app` (800/mo DB cap, D-316) and keep `v6det + Synth V1 ep4 (vpad4-2, min_conf=0.50)` as the best single unified local checkpoint (`5/5` Dec-2026 LM, `56/56` old LM, `116/117` 7-Eleven, `1/1` held-out 7-Eleven, `59/59` slips, `36/36` `quick_check` amts, `99/112` `0w` cards). Stop active `thai-ocr` iteration here unless the owner later wants an optional polish run adding `7-Eleven` header weight + left-edge icon/chevron handling.
Evidence: `experiments/thai-ocr/out/paddle-gpu-v6det-ft4_1-{ep2,ep3,ep4,best}-vpad4-2-c50/` (gitignored), `.tmp/paddle_rec_ft/{synth_data_v4_1,ckpt_synth_v4_1,exported_synth_v4_1,ft_th_ppocrv5_synth_v4_1.yaml,train_synth_v4_1.log}` (gitignored), `experiments/thai-ocr/PLAN.md`.
