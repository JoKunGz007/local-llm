# Hard eval (`bench_hard.py`) — spec and results

Status: current, checked 2026-12-29 (v2.1 local suite; later D-021..D-043 scores and `bench_v3.py` live in `DECISIONS.md` and `PLAN.md`; v2 and v1 sections below are history)

Why: the 18-task `bench_cap.py` suite is at its ceiling (16–18/18 for most models), so it can't tell
Gemma 4 12B IQ4_XS apart from Qwen4-35B-A3B IQ2_XXS. This suite is harder, scored in code (no LLM
judge), and records time to answer as well as tok/s. All task content is synthetic, written into the
script; no real data.

## Harness

- New script `bench_hard.py` beside `bench_cap.py`. Import its server helpers (`wait_for_health`,
  `post_chat`, server spawn, `run_python_tests`, `extract_python_code`) instead of copying them; same
  CLI flags as `bench_cap.py` (`--ngl --ctx --ctk --ctv --reasoning --reasoning-budget --np --batch
  --ubatch --skip-tools --load-mode --extra-args --server --device --base-url --model-name --port --out`).
- Extra flags: `--only <ids or categories, comma-separated>`, `--skip-long`, `--long-tokens 16000,28000`
  (approximate prompt sizes for the long tasks; needs `--ctx` ≥ 32768 for 28000), `--max-tokens`
  (default `None`, per-category 8192/2048/4096 in v2.1; 4096 in v1), `--grounding-prompt`, `--temperature`,
  `--seed`, `--overwrite`, `--self-test`.
- Per task record: pass (bool), partial score 0–1 where natural (fraction of hidden tests, fraction
  of required fields), wall time, prompt/completion tokens, reasoning tokens if the server reports
  them, `finish_reason` (`length` = fail, flagged), and a one-line detail. Never write model output
  text to stdout; full responses go to the JSON only (`out/` is gitignored).
- Summary table on stdout: per category pass count, total, total wall time, mean tok/s.
- Output: `out/hard_v2.1_<model_stem>_rea-<reasoning>[_rbN][_gp][_tT_sS].json` (v1 used `out/hard_<model_stem>_rea-<reasoning>.json`).
- `--self-test`: no model; feed each scorer a gold response (must pass) and 1–2 wrong responses (must
  fail); exit non-zero on any mismatch. Tool tasks are tested by replaying a scripted gold call
  sequence through the tool loop.

## v2.1 (2026-12-13, current; run 2026-12-14) — 27 tasks, 31 after expansion
Built from the PLAN § Later fix list (Gemini consult on v2 results). `metadata.eval_version` = `v2.1`,
default output `out/hard_v2.1_*.json`. **Not comparable with v2** on coding, long, Thai and grounding; v2
files stay as the v2 baseline.

- **Thai:** both tasks now allow reasoning first and score the **last** fenced ```json block (bare JSON as
  fallback). `th_policy_conflict` also scores per-item late days (14/14/3) and fines (250/250/105): 9 fields,
  partial credit, pass needs all. `th_be_deadlines` gives each receipt date's Thai weekday. Golds unchanged.
- **max_tokens per category:** coding 8192, long 2048 (16K and 28K alike), others 4096; `--max-tokens` overrides all.
- **Grounding (4):** override cues removed and values stated plainly among distractor ports/timeouts/limits;
  `hg_abstention` is two-part (`pool_size=20; port=not found`, 3 checks); new `hg_counterfactual_calc`
  (50-minute billing hour rounded up, 265 min → `credits=72`; wrong variants 60, 63.6, 86.4).
- **`--grounding-prompt` text** now keeps clarifying and retries: "Use tools or provided documents for external
  facts; never invent facts from memory. If no match exists, say 'not found' without guessing. If multiple
  matches return, list them and ask which the user wants. If a tool returns a format error fixable from the
  user's message, retry with corrected arguments."
- Self-test: 234 checks (expanded from 216 in `d28e857` to 232, then +2 `ht_tool_absent` gold cases in `4370866`).

### v2.1 results (2026-12-14, overnight queue, downloads idle)
Unattended queue (`.tmp/queue_v21.sh`, 23 runs, 00:37–03:07, all exit 0), files `out/v21_*.json`. Qwen4 =
UD-IQ2_XXS, q4_0 KV, 32K, short at `-ncmoe 28` + `draft-mtp`, long at `-ncmoe 24` MTP off. Gemma 12B
q4_0 KV. Points = sum of partial scores. Cell = passed (points).

| Model (settings) | Total | Points | Macro | Coding | Tools | Thai | Grounding | Long | Wall | Mean tg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B**, reasoning off (short + long) | **26/31** | **28.0** | **0.88** | 6/9 (7.5) | 7/7 | 2/3 (2.5) | 3/4 | 8/8 | 348 + 377 s | 37.8 / 28.3 |
| Gemma 4 12B, budget 512 | 25/31 | 25.2 | 0.87 | 5/9 (5.2) | 7/7 | 3/3 | 4/4 | 6/8 | 1,504 s | 35.2 |
| Nemotron-3.5-Bolt E4B, off | 20/31 | 23.0 | 0.78 | 3/9 (4.5) | 4/7 (5.5) | 3/3 | 3/4 | 7/8 | 474 s | 56.0 |
| Qwen3.5-9B, off | 21/31 | 22.8 | 0.73 | 4/9 (5.8) | 4/7 | 2/3 (2.0) | 3/4 | 8/8 | 1,193 s | 42.9 |
| Gemma 4 E4B, off | 16/31 | 20.9 | 0.73 | 2/9 (5.1) | 3/7 (4.8) | 3/3 | 3/4 | 5/8 | 549 s | 57.8 |
| Qwen3.5-4B, off | 16/31 | 20.3 | 0.68 | 2/9 (4.7) | 3/7 (3.3) | 1/3 (2.2) | 3/4 | 7/8 | 585 s | 71.6 |
| Gemma 4 E2B, off | 17/31 | 18.8 | 0.65 | 4/9 (5.1) | 5/7 (5.5) | 2/3 (2.2) | 3/4 | 3/8 | 416 s | 98.0 |

Reasoning settings, short categories only (coding + tools + Thai + grounding, 23 tasks; Qwen4 rb512 skipped tools):

| Model | Off | Budget 512 |
|---|---:|---:|
| Qwen4 (coding + Thai + grounding, 16 tasks) | 13.0 (11/16) | 12.2 (10/16), coding 7.5 → 5.4 |
| Gemma 4 12B | 19.8 (16/23) | 19.2 (19/23): coding 6.8 → 5.2, grounding 3 → 4 |
| Qwen3.5-9B | 14.8 (13/23) | **18.1** (16/23): tools 4 → 7 |

`--grounding-prompt` (tools / grounding, plain → with prompt): Qwen4 7/7, 3/4 → 7/7, 3/4; Gemma 12B b512
7/7, 4/4 → same; Qwen3.5-9B off **4 → 7**/7, 3/4 → 3/4; Qwen3.5-9B b512 7/7, 4/4 → 5.3/7, 3/4 (worse);
Qwen3.5-4B **3.3 → 6.7**, 3 → 3; Nemotron E4B 5.5 → 5.5, 3 → 3; Gemma E4B 4.8 → 4.8, 3 → 4; Gemma E2B
5.5 → 5.5, 3 → 4.

- **Ranking holds:** Qwen4 > Gemma 12B by 2.8 points, a tie under the ≤2–3 rule; Qwen4 leads on the
  tie-breakers (coding partial 7.5 vs 5.2, long 8/8 vs 6/8, 2× faster wall time), Gemma 12B b512 on Thai (3/3)
  and grounding (4/4) > Nemotron E4B ≈ Qwen3.5-9B > Gemma E4B ≈ Qwen3.5-4B > Gemma E2B.
- **Noise:** the Qwen4 repeat run gave the same pass set and points on coding + Thai + grounding (13.0 both).
  Runs are deterministic at fixed flags, but the MTP-off check failing one coding task that MTP-on passed
  shows numeric-path changes flip single tasks: keep the ±2–3 point tie band.
- **Thai v2.1 now separates:** Gemma 12B and both E4Bs 3/3; `th_be_deadlines` still fails for most.
- **`hg_counterfactual_calc` is the discriminating grounding task:** failed by every model except Gemma 12B
  with reasoning on and Gemma E4B / E2B with the grounding prompt.
- **MTP decode drop explained:** with downloads idle, MTP on 48.6 tok/s vs off 35.8 on `hc_multibug` +
  `hc_expr_eval` (acceptance 0.90). The v2 drop to 22.7 was contention from the parallel downloads.
- **Gemini Neon review** (`.tmp/agy_v21_results.md`, untracked; its numbers checked): freeze v2.1 as the
  text baseline (range 18.8–28.0, not saturated). A later v2.2 should only add Thai tasks (3 → 5–6; each now
  moves macro 6.7 %) and replace two easy grounding tasks (3 of 4 solved by all). Projected, not run as one
  pass: Qwen3.5-9B off + grounding prompt ≈ 25.8 (ties Gemma 12B), Qwen3.5-4B + prompt ≈ 23.7.
- **Vision** (`bench_vision.py`, Qwen4 + mmproj, `-ncmoe 34`, ctx 8192, synthetic images): 4/5, mean 0.93,
  25.3 tok/s; the miss was the date field on the Thai invoice.

### Real-receipt vision test (2026-12-14, Qwen4 first)
Capability test on the owner's real Thai documents; harness and data in gitignored `.tmp/receipts/` (counts only;
key building in `experiments/thai-ocr/PLAN.md` § Next round). 57 images whose total and date are ledger values
confirmed by a same-day bank-statement row: 36 bank transfer slips, 21 7-Eleven app screenshots. JSON
`{total, date}`, temperature 0; exact satang and exact ISO date. Qwen4 = UD-IQ2_XXS + `mmproj-F16`, `-ncmoe 34`,
ctx 12288, reasoning off.

| Run | Slips total | Slips date | 7-11 total | 7-11 date | s/image |
|---|---:|---:|---:|---:|---:|
| default image size (~1,770 tokens) | 36/36 | 9/36 | 15/21 | 21/21 | ~30 |
| + Thai month abbreviations listed in prompt | 36/36 | 15/36 | – | – | ~18 |
| + `--image-min-tokens 4096 --image-max-tokens 4096` | 36/36 | **27/36** | 15/21 | 21/21 | ~50 / ~20 |

- **Slip date misses are all month-only** (day and year right; most exactly two months off: one look-alike pair of
  Thai month abbreviations). The key was re-checked on the 21 misses of the first run: the bank has a same-amount
  row on the key's date for all 21, on the model's date for 2 (coincidence).
- **Resolution is the lever:** raising `--image-max-tokens` alone changes nothing (these images sit below the
  2,116 default cap); forcing them up with `--image-min-tokens` does. Compare every vision model at forced 4,096.
- **7-Eleven total misses are a field choice, not a misread:** 4 of 6 are the receipt's subtotal before discount,
  2 others are above the net. Resolution doesn't change them; the prompt should ask for the net after discounts.
- **Model comparison** (same final prompt: Thai month list + "final amount paid after discounts"; images forced up:
  Qwen `--image-min-tokens 4096`, Gemma/Nemotron `-b 2048 -ub 2048 --image-min/max-tokens 2048` because llama.cpp
  silently caps their non-causal image encoder at `n_ubatch`, 512 by default). Pass = total and date both right:

  | Model | Slips (36) | 7-11 (21) | All 57 | Wall (57 images) |
  |---|---:|---:|---:|---:|
  | Gemma 4 12B IQ4_XS | **34** | 14 | **48** | 341 s |
  | Nemotron-3.5-Bolt E4B | **34** | 14 | **48** | **195 s** |
  | Qwen4-35B-A3B IQ2_XXS | 27 | 15 | 42 | ~1,600 s (slips 1,807 + 7-11 483, downloads running) |
  | Qwen4-35B-A3B QUASAR-QAT IQ2_XXS (2026-12-15) | 22 | 16 | 38 | 3,487 s (12.5 tok/s, downloads idle) |
  | Qwen3.5-9B | 25 | 14 | 39 | 434 s |
  | Gemma 4 E4B Q4_K_M | 21 | 11 | 32 | 171 s |
  | Gemma 4 E2B Q4_K_M | 3 | 0 | 3 | 136 s |
  | Gemma 12B at the default 512 image tokens | 30 | 9 | 39 | 117 s |

  Qwen models miss slip months; Gemma/Nemotron don't. All models get 14–15/21 7-Eleven totals (subtotal trap); the net
  wording didn't help Qwen4. Gemma 12B left 2 totals empty instead of guessing. Gemma E4B (32/57) misses 15 slip dates and 7 of 21 7-Eleven
  totals. Gemma E2B (3/57) is unusable here: slip totals 34/36 but dates 4/36, 7-Eleven
  totals 4/21 and dates 0/21. Projectors: `models/gguf/mmproj/*-mmproj-F16.gguf` and `models/gguf/Qwen4-35B-A3B-UD-IQ2_XXS/mmproj-F16.gguf` (unsloth, SHA-256 verified by fetchbox).
- The ledger values originally came from the finance app's Vision + parser pipeline, so that pipeline scores 57/57
  by construction (on receipts that reached the ledger); it is the reference, not a competitor.

### Reddit leads: sampler penalties and Swift reasoning-on (2026-12-14)
Leads from five r/LocalLLaMA / r/LocalLLM posts, triaged with Gemini Neon (`.tmp/agy_reddit_consult*.md`,
consensus in 2 rounds). Same slice as the v2.1 reasoning check: coding + Thai + grounding (16 tasks), Qwen4 setup as
v2.1 (`-ncmoe 28`, MTP), reasoning on with budget 512 unless noted. Pass bar: beat reasoning-off 13.0 points with
coding ≥7.5. Files `out/pen_*.json`, queue `.tmp/queue_pen.sh`.

| Run | Points | Pass | Coding | Thai | Grounding | Hit token cap | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 reasoning off (v2.1 baseline) | **13.0** | 11/16 | **7.5** | 2.5 | 3.0 | 0 | 252 s |
| Qwen4 budget 512 (v2.1) | 12.2 | 10/16 | 5.4 | 2.8 | 4.0 | 1 | 602 s |
| + `--presence-penalty 1.0` | 12.1 | 9/16 | 5.9 | 2.2 | 4.0 | 0 | 426 s |
| + `--repeat-penalty 1.05` | 12.8 | 12/16 | 6.8 | 2.0 | 4.0 | 0 | 430 s |
| Swift-Qwen4 IQ2_XXS, budget 512 | 11.8 | 10/16 | 5.5 | 2.2 | 4.0 | 0 | 431 s |
| Swift-Qwen4 IQ2_XXS, budget 1024 | 11.7 | 8/16 | 4.9 | 2.8 | 4.0 | 0 | 599 s |

- **No run passes.** Either penalty removes the one capped (looping) answer and cuts wall time by ~30 % against plain
  budget 512, and repeat 1.05 gets the most passes (12/16), but both lose Thai points and stay under reasoning-off on
  coding. Keep reasoning off and the default samplers for Qwen4 at IQ2_XXS.
- **Swift with reasoning on doesn't help either** (it was dropped with reasoning off in D-013).
- Reasoning on gives grounding 4/4 against 3/4 in every run; that is the only consistent gain.
- Not applicable here: LPCompact (transformers/bf16 only, starts compacting at 65K positions, no vision), NVFP4
  builds (need Blackwell). Unbound v1.4 skipped: vendor-only bf16 claims, no confirmed mmproj, IQ2_M 14 GB.
- **Daily-driver thread** (r/LocalLLaMA 1yjtzxj, 199 comments, opinions): favourite low-bit quant is ISTA GSQ-RCO
  IQ3_XXS / IQ3_S ("near UD-IQ4_XS"), but every report runs 32 GB RAM; no QUASAR, Thai, vision or 2-bit
  comparison; one 6 GB user suspects MTP hurts (untested; it helps here). Changed nothing but the step-up cap in D-014.
- Next from the same consult: QUASAR-QAT IQ2_XXS (same size as UD-IQ2_XXS; vendor KLD 0.203 Wiki-2048) on full v2.1
  plus one 57-receipt row. Pass: ≥29/31 or ≥30.5 points, short MTP ≥35 tok/s, long wall ≤420 s.

### QUASAR-QAT IQ2_XXS vs UD-IQ2_XXS (2026-12-15, same v2.1 flags)
Files `out/qsr_{short,gp,long}.json`, receipts `.tmp/receipts/out/qsr.json`. Wall = sum of per-task `wall_s`
for both rows (so the baseline reads 335 + 364 s here, not the 348 + 377 s run totals above).

| Quant | Total | Points | Coding | Tools | Thai | Grounding | Long | Wall short + long | Mean tg short / long | Receipts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ2_XXS (baseline) | 26/31 | 28.0 | 6/9 (7.5) | 7/7 | 2/3 (2.5) | 3/4 | 8/8 | 335 + 364 s | 37.8 / 28.3 | 42/57 (slips 27) |
| QUASAR-QAT IQ2_XXS | 26/31 | **28.5** | 5/9 (7.0) | 7/7 | 2/3 (2.5) | **4/4** | 8/8 | 379 + 362 s | **39.0 / 29.7** | 38/57 (slips 22) |

- **Tie, not a pass** (bar ≥29/31 or ≥30.5 points): +0.5 points inside the ±2–3 band; it trades one coding task
  for `hg_counterfactual_calc`. With `--grounding-prompt`: 11/11 vs 10/11. Speed bars pass.
- **Receipts worse:** slips 22/36 vs 27 (dates), 7-Eleven 16/21 vs 15. Keep UD-IQ2_XXS as the daily driver.

### ik_llama.cpp on UD-IQ2_XXS (2026-12-15, stopped after 5 coding tasks)
Build `cbccaf3` (VS 2022, CUDA 12.4, `CMAKE_CUDA_ARCHITECTURES=86-real`, in gitignored `bin/ik-llama-src`), same
v2.1 short flags with ik spellings (`-dple` for `-lzm on`, `--spec-type mtp`, mmap default, harness
`--load-mode skip`). Per request against the llama.cpp baseline's first 5 coding tasks: prefill 9–12 ms/token
vs 2–6, decode 28–45 ms/token vs 20–24, output 2.1K–8.2K tokens (two hit the 8,192 cap) vs 0.4K–1.1K. MTP
accepted 73–90 %. 18 min for 5 tasks vs ~6 min for the whole short set, so it was stopped. The output length
suggests reasoning off is not honoured or it loops (later confirmed in D-015 audit: missing `--jinja` caused `--reasoning off` to be ignored). **Not worth pursuing** on this box.

### Reddit "trunk matters" quant claim ([r/LocalLLM 1yjyil1](https://www.reddit.com/r/LocalLLM/comments/1yjyil1/), 2026-12-15): no-go
Claim: 8-bit attention/delta-net/shared expert plus BF16 hyper-connections, with 4-bit experts, beats generic quants
(one agentic task, 1–2 runs, 69 vs 79 on repeats). In UD-IQ2_XXS the shared expert and `hc_*_down_inject` are
already Q8_0; `attn_qkv_gate` and `hc_*_up` are Q4_K. QUASAR raises `hc_*_up` to Q8_0 and `attn_k` to BF16 yet
only ties (above). The recipe adds ~0.8 GiB VRAM (≈ +4 `-ncmoe` layers into the 15 GB RAM) and needs a
35–70 GB source download. Gemini consult (`.tmp/agy_trunk_consult.md`) agrees: no-go unless a 2-bit-expert
ablation shows ≥ +3 points.

## v2 (2026-12-13, superseded by v2.1) — 26 tasks, 30 after 16K/28K expansion
v1 (below, kept for history) saturated on Thai and tools. v2 scores are **not comparable** with v1 files
(`metadata.eval_version` = `v2`; absent in v1). Decision: DECISIONS D-012.

| Category (letter) | Tasks | Change from v1 |
|---|---:|---|
| A coding | 9 | + `hc_unified_diff`, `hc_csv_quoted` (AST ban on `csv`), `hc_semver_sort`, `hc_multifunc_debug`, `hc_topo_deps`; partial hidden-test scores |
| B tools | 7 | + `ht_ambiguous` (must ask, not book), `ht_tool_first` (tool's made-up version beats memory), `ht_tool_absent` (tool says not found; no version from memory) |
| C Thai | 3 | all replaced: `th_policy_conflict` (BE amendment fines, total 605), `th_noisy_extract` (strict JSON, nulls), `th_be_deadlines` |
| D long | 4 (8) | + `hl_exact_recall` (24-char code, near-duplicate decoys) at 16K/28K |
| E grounding | 3 | new: `hg_context_conflict` (doc overrides common defaults), `hg_abstention` (answer absent → "not found"), `hg_override_fact` (1 credit = 1,200 tokens) |

- `--grounding-prompt` prepends a strict "answer only from tools/documents, say 'not found' or ask" system
  prompt to **tools and grounding only**; compare `_gp` vs plain runs on those two categories.
- Output: default `out/hard_v2_<model>_rea-<mode>[_rbN][_gp].json`; refuses to overwrite without `--overwrite`.
- Summary also reports `macro_pass_rate` / `macro_mean_score` (per-category means) and `coding_mean_score`,
  because coding + long are over half the total.
- Protocol (Gemini consult): one run per model at temperature 0 (seed 42); a gap of ≤2–3 points is a tie,
  broken by macro and coding partial scores; repeat only contested short tasks.
- Self-test: `python bench_hard.py --self-test` (192 checks, no GPU).

### v2 results (2026-12-13, all rescored with the fixed not-found pattern)
Downloads (~1.2 MB/s writes) ran in parallel. Qwen4 = UD-IQ2_XXS, `-ncmoe 28`, q4_0 KV, 32K, mmap + lazy
n-gram table, `draft-mtp` on short categories and off for long. Gemma: reasoning on, budget 512, q4_0 KV, 32K,
`-np 1`. Qwen3.5: reasoning off, q8_0 KV, 32K. `max_tokens` 4096. Cell = passed (mean partial score).

| Model | Total | Macro | Coding | Tools | Thai | Grounding | Long | Wall | Mean tg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (short + long runs) | **25/30** | **0.80** | 6/9 (0.83) | 7/7 | 1/3 (0.64) | 3/3 | 8/8 | 520 + 842 s | 22.7 / 23.5 |
| Gemma 4 12B, budget 512 | 21/30 | 0.71 | 4/9 (0.53) | 7/7 | 1/3 (0.64) | 3/3 | 6/8 | 1,362 s | 34.8 |
| Qwen3.5-9B | 19/30 | 0.65 | 3/9 (0.56) | 4/7 | 1/3 (0.44) | 3/3 | 8/8 | 865 s | 40.6 |
| Qwen3.5-4B | 13/30 | 0.46 | 2/9 (0.52) | 3/7 | 0/3 (0.36) | 3/3 | 5/8 | 427 s | 70.6 |
| Swift-Qwen4 + MTP, short only | 15/22 | 0.69 | 4/9 (0.72) | 7/7 | 1/3 (0.72) | 3/3 | – | 545 s | 22.3 |
| Qwen4 + `draft-dflash2` (sagittarius-a), short | 17/22 | 0.75 | same answers as MTP | | | | – | 645 s | 16.7 |

`--grounding-prompt` (tools + grounding only):

| Model | Plain tools / grounding | With prompt | Lost with prompt |
|---|---:|---:|---|
| Qwen4 + MTP | 7/7, 3/3 | 6/7, 3/3 | `ht_error_recovery` |
| Gemma 4 12B | 7/7, 3/3 | 6/7, 3/3 | `ht_error_recovery` |
| Qwen3.5-9B | 4/7, 3/3 | **6/7**, 3/3 | `ht_ambiguous` (gains `ht_tool_first`, `ht_tool_absent`) |
| Qwen3.5-4B | 3/7, 3/3 | **6/7**, 3/3 | `ht_ambiguous` (gains tool-first/absent, error recovery) |

- **Ranking holds:** Qwen4 > Gemma 12B > Qwen3.5-9B > 4B, with the gaps now 4–12 points, not 3.
- **Thai v2 separates nothing yet:** every model misses `th_policy_conflict` total and `th_be_deadlines`
  (0–1/3). Hard for all, so it doesn't rank them; check the gold/prompt once more before blaming models.
- **Grounding category is saturated** (3/3 everywhere, even without the prompt): document-in-prompt
  conflicts are easy. The tool tasks are where small models fall back on memory, and the strict prompt
  fixes that for Qwen3.5-9B/4B (tool-first and tool-absent pass with it), at the cost of `ht_ambiguous`.
- **Truncation:** Gemma (`hc_unified_diff`, `hc_semver_sort`, `hl_multihop_28k`) and Qwen3.5-9B (4 coding
  tasks) hit `max_tokens` 4096; part of their coding gap is length, not skill.
- MTP mean decode fell from ~41 (v1) to 22.7 on short tasks: not explained yet (downloads in parallel,
  different task mix). DFlash2 drafter and Swift (reasoning off) bring nothing over Qwen4 + MTP.
- **Gemini consult on these results** (`.tmp/agy_evalv2_results.md`, untracked; gold values checked against
  `TH_*_GOLD`): both Thai tasks are fair, but "JSON only" leaves reasoning-off models no room to work, and
  `th_be_deadlines` mostly tests mental weekday maths (answers scatter widely: Qwen4 policy total 250,
  Gemma 490, 9B 105, Swift 110 vs 605). Fix list in PLAN § Later. Suggested grounding prompt for small models:
  "Use tools or provided documents for external facts; never invent facts from memory. If no match exists,
  say 'not found' without guessing. If multiple matches return, list them and ask which the user wants. If a
  tool returns a format error fixable from the user's message, retry with corrected arguments."

Clean long-task tuning re-check (4 tasks at 16K incl. exact recall, no subagents, downloads running):

| Run | Wall | Decode tok/s | Disk read | Avail RAM min / median | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `-ncmoe 28` | 168 s | 25.6–33.0 | 22.0 GB | 24 / 170 MB | 6,133 MiB |
| `-ncmoe 24` | **150 s** | 26.6–30.6 | 18.3 GB | 58 / 257 MB | 7,055 MiB |
| `-ncmoe 22` | 150 s | 28.7–31.1 | 18.1 GB | 23 / 210 MB | 7,467 MiB |
| `-ncmoe 28 -t 8 -tb 8` | 190 s | 23.1–26.0 | 24.8 GB | 14 / 208 MB | 6,135 MiB |

`-ncmoe 24` is ~11 % faster with less paging; `22` adds nothing and leaves ~500 MiB VRAM. D-013.

## v1 tasks (14, superseded)

### A. Coding (4) — hidden tests run with `run_python_tests`; pass = all tests pass
1. `hc_multibug`: ~60-line Python module (interval merge + room booking) with 3 planted bugs
   (off-by-one on touching intervals, wrong sort key, mutation of the caller's list). Ask for the
   fixed module. 10 hidden tests.
2. `hc_expr_eval`: implement `evaluate(expr: str) -> float` for + - * / ^ and parentheses, unary
   minus, right-associative `^`, whitespace, `ValueError` on malformed input. No `eval`/`ast` (test
   checks source). 12 hidden tests.
3. `hc_extend_cache`: given a working `LRUCache` class and its tests, add a per-entry TTL with an
   injectable clock, without breaking the old tests. Hidden: old 5 tests + 6 new.
4. `hc_iso_duration`: `parse_duration("P1DT2H30M") -> timedelta`, with weeks, fractional seconds,
   negative sign, and `ValueError` on `P`, `PT`, `P1H`. 12 hidden tests.

### B. Multi-turn tools (4) — the harness runs a tool loop (max 6 model turns) with simulated tools
whose results are deterministic Python functions
5. `ht_chain`: tools `find_customer(name)`, `list_orders(customer_id)`, `refund(order_id, amount)`.
   "Refund the most recent order of <name> in full." Pass = correct three-step chain using IDs and
   amount from earlier results, then a final message stating the refunded amount.
6. `ht_error_recovery`: `book_flight(date, from, to)`; the first call with a non-ISO date gets an
   error result `"invalid date: expected YYYY-MM-DD"`. User gives the date in words. Pass = it
   retries with the corrected ISO date (or gets it right first time) and does not invent a booking
   reference before the tool returns one; final message has the reference.
7. `ht_nested_schema`: `create_event` with nested schema (attendees: array of {email, role enum,
   optional: bool}; recurrence: {freq enum, interval int ≥1, until date}). Pass = arguments validate
   against the schema (hand-written checks, no new dependency) and match the request's values.
8. `ht_distractors`: 8 tools, 3 relevant; question needs two lookups and arithmetic on their results
   (e.g. currency convert then sum). Pass = only relevant tools called, final number within 0.01.

### C. Thai (3)
9. `th_extract_be`: synthetic Thai paragraph (invoice-like) with Buddhist-Era dates (พ.ศ.) and amounts
   written in Thai words. Return JSON {date_iso, amount_thb, vendor}. Pass = all fields exact
   (BE − 543, words → integer).
10. `th_tech_qa`: synthetic Thai technical passage (~400 words, config/policy-like) with 3 questions
    whose answers are numbers or conditions; answer in Thai. Pass = all 3 key values present and
    ≥ 60% Thai characters among letters.
11. `th_constrained`: Thai instruction: exactly 3 bullets, each in Thai and containing one English
    technical term in parentheses, no bullet over 25 words, last line `จบ`. Regex-checked.

### D. Long-context synthesis (3) — prompt built deterministically from a fixed seed: fictional
dated memos / changelogs / staff records plus generated filler, sized by `--long-tokens`
(use the chars/token ratio measured the same way as `bench_cap.py`). Answer on a final
`ANSWER: <value>` line. Each runs at every size in `--long-tokens`; ids get the size suffix.
12. `hl_latest_value`: a setting changed 3 times across documents with dates out of order, one change
    later reverted. Pass = the value in force on a given date.
13. `hl_aggregate`: sum of 5 scattered records, one of which a later memo retracts. Pass = exact sum.
14. `hl_multihop`: person → manager (stated in one doc) → manager's office (another doc, which a later
    doc moves). Pass = the current city.

## Implementation notes (2026-12-13)
- `--self-test`: 99 checks (gold passes, distractors fail, long-prompt structure and determinism).
- Long prompts are sized through the server's `/tokenize` (rebuilt up to 3× to land within 3%), because
  date/ID-heavy filler tokenises denser than the 5.942 chars/token sample. 28000 needs `--ctx` ≥ ~29.5K.
- `th_constrained` word limit uses a proxy: each Thai run counts as ceil(chars/4) words.
- Code-task partial credit uses a `HARD_RESULT total failed` footer appended to the hidden tests.
- Seeds are strings (`hard-eval:<kind>:<tokens>`), so every model gets identical prompts.
- First real run, Qwen3.5-4B Q4_K_M, reasoning off, 32K q8_0 KV: **12/17** (coding 1/4, tools 3/4,
  Thai 3/3, long 5/6), 220 s. Coding separates models; Thai and long may be too easy (watch whether
  bigger models all hit 3/3 and 6/6).

- Head-to-head, reasoning off, 32K context (2026-12-13):

  | Model | Total | Coding | Tools | Thai | Long | Wall | Mean tg |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Qwen3.5-4B Q4_K_M (q8_0 KV) | 12/17 | 1/4 | 3/4 | 3/3 | 5/6 | 220 s | 79.7 |
  | Gemma 4 12B IQ4_XS (q8_0 KV) | 12/17 | 1/4 | 4/4 | 3/3 | 4/6 | 1,946 s | 33.5 |
  | Qwen4-35B-A3B UD-IQ2_XXS, `-ncmoe 28` (q4_0 KV) | **15/17** | 2/4 | 4/4 | 3/3 | **6/6** | 702 s | 26.4 |
  | same + `--spec-type draft-mtp` | **16/17** | 3/4 | 4/4 | 3/3 | **6/6** | 892 s | 40.9 |

  Gemma's long tasks took 142–594 s each (Qwen4: 45–199 s), far slower than its earlier 32K NIAH
  prefill, so it probably spilled into WDDM shared memory here; its wall time is suspect, not its
  answers (one wrong value at 16K, one ran out of tokens at 28K). Thai is at ceiling for all three;
  coding (`hc_expr_eval` failed everywhere) and long context separate the models.

- `draft-mtp` run (2026-12-13, same flags, GPU mode not switched, apps left open): draft acceptance
  mostly 0.75–0.99 (mean draft length ~3.5). Decode on short prompts rose from 25–30 to 44–53 tok/s
  (~1.7×), at 16K to 29–38 and at 28K to 25–36. Coding passed `hc_expr_eval` this time but lost
  4/12 on `hc_iso_duration`: one run each, so 16 vs 15 is noise. Wall time rose to 892 s because
  long-prompt prefill decayed through the run (556 → 82 tok/s; the baseline run also decayed, 509 →
  150). The GPU was not the limit late in the run (64–68 °C, SM clock ~700–900 MHz, 6,977 MiB peak), so
  the CPU-side experts and mmap paging of the 21.8 GiB weights in 15.2 GB RAM are the likely cause, and
  the MTP draft context adds memory pressure. Two things stream from NVMe here: `--lazy-mode on` reads rows of the
  ~20B-parameter n-gram table (`per_layer_token_embd`, the 10.73 GiB second shard) from disk on demand,
  and the CPU-side experts come from the mmapped trunk, paged in when RAM runs short (9.1 GB free
  after the run). A 28K prefill looks up table rows for every prompt token, so it is the step most
  exposed to disk and page-cache speed; llama.cpp also warns that CPU overrides with mmap are slower
  than `--load-mode none`, which lazy mode does not allow.

- Long tasks only (`--only long`), MTP off then on back to back, 2026-12-13 evening. Phone Link, Google
  Drive, Radeon Software and an idle terminal closed; Claude and one Edge window open; GPU mode not
  switched. RAM, disk reads and GPU logged every 2 s (`out/long_{off,mtp}_{sys,gpu}.csv`).

  | Run | Long | Wall | Mean tg | 28K prefill | Available RAM min / median | Disk read total | Peak VRAM |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | MTP off | 6/6 | 283 s | 30.4 | 600–650 tok/s, steady | 98 / 266 MB | 15.3 GB | 6,137 MiB |
  | MTP on | 6/6 | 335 s | 29.7 | 595 → 356 tok/s | 35 / 392 MB | 40.6 GB | 7,006 MiB |

  Run alone, the long tasks took 283 s instead of 514 s inside the full eval, with no prefill decay:
  the earlier decay builds up over a long session. RAM was full the whole time (available RAM under
  0.4 GB median), so the weights page from NVMe. MTP gives no decode gain at 16–28K (29.7 vs 30.4)
  and reads 2.6× as much from disk; its last 28K task fell to 356 tok/s prefill and 19.7 tok/s
  decode. **Conclusion:** use `draft-mtp` for short prompts (chat, coding, tools: ~1.7×), leave it off
  for long documents. More RAM is the real fix for long context.

- Gemini's suggested fix, same session: MTP + `--cache-ram 0` + `-ncmoe 30` + `-np 1`. 6/6, but **394 s**,
  mean decode 25.0 tok/s, 28K prefill steady at ~420–440 tok/s, disk read 46.1 GB, available RAM
  min/median 4 / 219 MB, VRAM 6,545 MiB. Failed every criterion it set (≤265 s, ≤24 GB read, ≥500 tok/s).
  Moving two more layers of experts to the CPU puts more weight in RAM, so paging got worse;
  `--cache-ram 0` did not offset it. The best long-prompt setup is still MTP off at `-ncmoe 28`. The
  next thing to try goes the other way: fewer CPU experts (lower `-ncmoe`) paid for with a shorter
  context (16K) or `-ub 1024`. Done next: the tuning batch below, then the clean re-check in § v2 results.

- Tuning batch, 16K long tasks only (`--long-tokens 16000 --ctx 18432`, MTP off unless noted), 2026-12-13
  evening. Downloads paused, but two subagents (CPU only) ran at the same time and squeezed RAM (minimum
  available 2–5 MB). Logs: `out/tune_*`.

  | Run | 16K long | Wall (3 tasks) | Decode tok/s | Disk read | Avail RAM min / median | Peak VRAM |
  |---|---:|---:|---:|---:|---:|---:|
  | earlier baseline, `-ncmoe 28`, 32K ctx (16K part) | 3/3 | 119 s | 28.6–34.5 | 15.3 GB (all 6 tasks) | 98 / 266 MB | 6,137 MiB |
  | `-ncmoe 28`, 18K ctx (control) | 3/3 | 130 s | 27.4–32.5 | 21.6 GB | 3 / 194 MB | 6,130 MiB |
  | `-ncmoe 24` | 3/3 | 124 s | 28.6–30.5 | 18.4 GB | 2 / 167 MB | 7,049 MiB |
  | `-ncmoe 24 -ub 1024` | 3/3 | 135 s | 25.4–29.5 | 21.9 GB | 5 / 224 MB | 7,057 MiB |
  | `-ncmoe 24` + MTP `--spec-draft-n-max 2 --spec-draft-p-min 0.5` | 3/3 | 143 s | 24.4–31.9 | 24.9 GB | 2 / 246 MB | 7,756 MiB |

  Nothing beat the control by more than ~5 %. `-ncmoe 24` was 6 s faster with less disk read; `-ub 1024`
  and tuned MTP were slower, and tuned MTP left only ~400 MiB of VRAM spare. **Conclusion:** keep
  `-ncmoe 28`, MTP off for long prompts (superseded: the clean re-check in § v2 results moved long prompts to `-ncmoe 24`, D-013); flag tuning is exhausted on this RAM, so only more RAM (or a
  smaller model) would fix long-context speed.

