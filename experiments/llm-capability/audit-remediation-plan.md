# Audit Remediation & Next-Session Plan (2026-12-16)

Status: Historical (harness fixes landed in `d28e857`, doc caveats & REAP50 cleanup completed, 224E evaluated in D-024, engines adopted in D-025), checked 2026-12-29

Context: An adversarial 3-subagent audit on 2026-12-16 verified that REAP50's capability collapse is real (`--ple` loaded cleanly, chat templates/vocabs byte-for-byte identical), but uncovered several harness/measurement bugs and confounded comparisons in D-015, D-017, D-018, D-020, and D-023. This session added the `DECISIONS.md` gate in [CLAUDE.md](../../CLAUDE.md) and built [compare.py](compare.py). Execute the items below next session in order.

---

## 1. Harness Fixes (do before running new benchmarks)

### 1.1 `bench_cap.py`
- **`extract_python_code` (`bench_cap.py:74-79`):** Strip any `<think>...</think>` prefix (everything up to and including `</think>`) before scanning fenced blocks, and score the **last** fenced block (`blocks[-1]`) instead of concatenating all blocks (with fallback to earlier blocks only if needed). Fixes verified false negatives (`pen_sw_rb512.json` `hc_topo_deps` `0.0 -> 1.0`, `strata_compact_short.json` `hc_extend_cache` `0.0 -> 0.545`).

### 1.2 `bench_hard.py`
- **Tool loop `reasoning_content` & pass consistency (`L3350-3363`):**
  - Preserve/inspect `reasoning_content` when `content` is empty on a `stop` turn, OR document/fix fallback so valid tool chains aren't falsely marked `"no final answer within the turn limit"` (fixes `v21_q9_rb512_gp.json` `ht_error_recovery` / `ht_distractors`; landed in `d28e857` by logging `empty_content_has_rc` without fallback recovery).
  - When `not final` or `truncated` (`L3366-3369`) forces `passed = False`, also handle `score` consistently (don't leave `passed=False, score=1.0` on `ht_nested_schema` or `score=0.545` leaking from truncated runs).
- **`score_hg_calc` (`L2585-2588`):** Use `found[-1]` instead of `found[0]` (consistent with `parse_answer` at `L2913-2916`), so self-corrections like `**credits=60** ... credits=72` pass instead of failing on the first draft number.
- **`score_ambiguous` (`L2160`):** Accept clear clarifying requests without requiring a literal `"?"` (e.g. `"Please specify which venue..."`).
- **`score_distractors` (`L1975-1978`):** Include `looked_up` in the `passed` boolean (`clean and looked_up and answer`), not just `clean and answer`.
- **`hc_topo_deps` `htest_9` (`L1501-1505`):** Rename test node `"a"` to a non-English-article token (e.g., `"node_a"`) so natural error messages like `"Found a dependency cycle..."` don't fail `_ht_words`.
- **Metadata stamping:** Record `driver_version` (from `nvidia-smi`) and `server_cmd` (or `"base_url"` target info) into `metadata` on every `bench_hard.py` run so `compare.py` can check them automatically.
- **Re-score check:** After patching, verify `python bench_hard.py --self-test` passes and add unit tests covering each fix above.

### 1.3 `bench_speed.py`
- **Eliminate shutdown iGPU race (`L124-127, L239-253`):** Call `sampler.stop()` **before** `proc.terminate(); proc.wait()` so lagged `typeperf` readings vs post-exit `nvidia-smi` never match the AMD iGPU (`349 MiB` bug).
- **Fix `disk_read_mb` / `mb_per_100tok` (`L210-234`):** Exclude cold warmup `reps[0]` from the disk-read window (`sampler.window(t_warm_end, t_phase1)`), separate prefill vs decode read windows (or stop dividing 48K-prompt prefill reads by 768 decode tokens), and record exact sample timestamps (`dt`) instead of assuming 1.000s intervals.
- **Chat-endpoint MTP probe (`L204-214`, D-017):** Replace raw `/completion` + `ignore_eos` with realistic `/v1/chat/completions` prompts (matching real 0.75–0.99 MTP acceptance instead of the 0.35 artefact).
- **Metadata stamping:** Record `driver_version` in top-level JSON output.

---

## 2. Doc Corrections & REAP50 Cleanup

- **Annotate `DECISIONS.md` caveats (append-only rule: add brief correction notes, don't rewrite history):**
  - **D-015 (`ik_llama.cpp`):** Note `bench_cap.py` omitted `--jinja` (so `ik_llama.cpp` silently ignored `--reasoning off`, causing −15 prompt tokens and 8.2× CoT bloat; `ik_long.json` actually finished `7/8`, though long-context `73 tok/s` prefill / `11.2 tok/s` tg remains unviable).
  - **D-018 (`-b/-ub 2048`):** Note `187.3 s` vs `363.7 s` confounded `-b 2048` with driver `546.92 -> 621.47` (`+28%` decode); same-day controlled probe confirms `934 -> 1,780 tok/s` pp@16K; flag `404.3 MiB` WDDM spill on `base4` (`-ncmoe 28 + draft-mtp + -b 2048`).
  - **D-020 (`Strata` long-context):** Correct `"--ctx 8192 (a script slip)"` — Strata lacks `/tokenize`, so `5.942 chars/tok` fallback inflated 28K prompts to `39.2K–40.5K` (overflowing `--max-context 32768`) and inflated passing 16K prompts to `22.7K–24.3K` (`4/4` at `38.3 tok/s`).
  - **D-023 (`REAP50`):** Note speed compared REAP50 `-ncmoe 28` vs baseline `-ncmoe 24` (equal ~7.3 GiB VRAM, 4 extra CPU layers) and REAP50 spilled `282.6 MiB` shared VRAM at 16K.
- **Delete the 13.39 GB REAP50 GGUF:** Remove `models/gguf/Qwen4-35B-A3B-REAP50-anik/Qwen4-35B-A3B-16GB-REAP50-UD-Q4_K_XL.gguf` (keep `selections/qwen4-reap50.json` for reference) and verify reclaimed space on `D:`.
- **Run `/doc-health`:** Trim/archive `experiments/llm-capability/PLAN.md` (>215 lines).

---

## 3. Next Experiments (post-fixes)

1. **N-gram shard (`per_layer_token_embd.weight`) profiling & `IQ3_XXS`/`Q3_K` check:**
   - Check `bin/llama-cpp/llama-quantize.exe --help` (`--allow-requantize`, `--tensor-type`) and `llama-server.exe --help` (`--n-expert`, `--ple`).
   - Check `wpr.exe` / `procmon` availability for per-file I/O profiling of `UD-IQ2_XXS` shard 1 vs shard 2 during a 16K `bench_speed.py` run.
   - Smoke-test whether `b13099` accepts `IQ3_XXS` / `Q3_K` on `per_layer_token_embd.weight`.
2. **Gentler 224E local GGUF slicing:**
   - Inspect `jianghu03/qwen4-35b-a3b-224e` (`prune_gguf.py` and `experts.json`) via Hugging Face / `web-search.py`.
   - Slice `UD-IQ2_XXS` shard 1 to 224 experts keeping MTP, then evaluate with the patched `bench_hard.py` (4-run D-021) + patched `bench_speed.py` + `compare.py`.
3. **Optional (`#3`):** Re-check `ik_llama.cpp` short coding with `--jinja` enabled to settle whether its short-prompt speed beats mainline `b13099` when thinking is actually off.

---

## 4. How to Iterate / Stress-Test / Disprove the Guardrails

Next session, treat `compare.py` and the patched harness as guilty until proven innocent:
1. **Re-run `compare.py` on existing historical pairs** after any update to verify zero uncaught confounders and check for noisy false positives (e.g., `v21_q4_long` vs `strata_iq2xxs_long`, `v21_q4_long` vs `ik_long`, `base4_t0_s42` vs `reap50_t0_s42`, `speed_ub512` vs `speed_ub2048`).
2. **Adversarial self-check on the patched `bench_hard.py` scorer:** Re-score existing JSONs offline (without re-running models) using the updated `extract_python_code`, `score_hg_calc`, and `reasoning_content` logic to confirm scores only move in intended directions and no valid passes turn into false fails.
3. **Fresh-context adversarial audit:** Before accepting/rejecting 224E or n-gram re-quantisation in `DECISIONS.md`, spawn a read-only `pro` subagent to try to disprove the `compare.py` output and conclusion from raw logs/JSONs.
