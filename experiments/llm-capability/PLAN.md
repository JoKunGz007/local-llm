# LLM Capability: how capable is this laptop for running local LLMs?

Started 2026-12-09 (D-009), pausing the finance-app experiments; since D-014 / D-015 the thai-ocr round is next, `categorise` stays paused.

## The question
How capable is this laptop for running local LLMs — first the **hardware ceiling** (model size, quantization, context length, tok/s, VRAM, and the CPU-offload cliff), then **capability** on the models that fit comfortably (coding & debugging, structured JSON & tool calling, general reasoning, and Thai / Thai-English)?

## Hardware & network snapshot (2026-12-09)
- **Laptop:** Lenovo 82RD, AMD Ryzen 7 6800H (8C/16T), **15.2 GB RAM**, Windows 11 Home.
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU, **8,192 MiB VRAM** (~6,344 MiB free with desktop apps open), driver `621.47` (CUDA `13.5`; `546.92` / CUDA `12.3` until 2026-12-15).
- **Disk:** `D:` 149.8 GB free (`C:` 87.2 GB free).
- **Network:** ~717 KB/s (~2.5 GB/hr) from Hugging Face; large downloads use a resumable lock-guarded `curl.exe -C -` script (`download.ps1`).

## Runtime
- Portable **`llama.cpp` `b13099`** in `bin/llama-cpp/` (gitignored):
  - Primary: CUDA 12.4 (`llama-b13099-bin-win-cuda-12.4-x64.zip`, 359.5 MB + `cudart-llama-bin-win-cuda-12.4-x64.zip`, 373.3 MB).
  - Fallback: Vulkan (`llama-b13099-bin-win-vulkan-x64.zip`, 36.9 MB) if CUDA 12.4 fails on driver `546.92`.

## Phase 1 — Hardware ceiling (speed, VRAM, context, offload cliff)
Measure a `Q4_K_M` size ladder (`models/gguf/`):
1. `unsloth/Qwen3.5-4B-GGUF` → `Qwen3.5-4B-Q4_K_M.gguf` (2.55 GB) — fast baseline, fits comfortably in VRAM with long context.
2. `unsloth/Qwen3.5-9B-GGUF` → `Qwen3.5-9B-Q4_K_M.gguf` (5.29 GB) — 8 GB VRAM sweet-spot candidate.
3. `unsloth/Qwen3-14B-GGUF` → `Qwen3-14B-Q4_K_M.gguf` (8.38 GB) — exceeds 8 GB VRAM; measures the partial CPU-offload cliff.

Measurements via `bench_hw.py` (`llama-bench.exe` + `nvidia-smi` polling):
- Prompt eval (`pp512`, `pp2048`) and token generation (`tg128`) tok/s, 3 runs each.
- Context-depth scaling (`-d 0,2048,4096,8192`) with Flash Attention (`-fa 1`).
- Baseline and peak VRAM (MiB) via `nvidia-smi`.
- Partial-offload `-ngl` sweep on 14B (and 9B if tight at 8K context).

## Phase 2 — Capability suite (models that clear Phase 1 at usable speed)
Run a repeatable, scripted prompt suite against local `llama-server` (`/v1/chat/completions`, temperature 0) covering:
1. **Coding & debugging** (Python/TS fixes, explaining bugs, writing small functions).
2. **Structured JSON & tool calling** (strict schema adherence, function-call selection/arguments).
3. **General chat & reasoning** (instruction following, multi-step logic, concise summarization).
4. **Thai & Thai-English mixed** (comprehension, natural phrasing, mixed Thai/English prompts).

Optional Phase 2 candidates once Phase 1 settles the VRAM/speed budget:
- `unsloth/gemma-4-E4B-it-GGUF` → `gemma-4-E4B-it-Q4_K_M.gguf` (4.64 GB).
- A Typhoon 8B Thai-tuned GGUF (SCB 10X).

## Phase 1 results
### `Qwen3.5-4B-Q4_K_M.gguf` (2.55 GB, `-ngl 99`, `-fa 1`, 2026-12-09)
- **VRAM (`nvidia-smi`):** baseline `1,370 MiB`, peak `4,976 MiB` (`+3,606 MiB` delta); elapsed `37.5 s`.
- **Throughput (`llama-bench.exe`, 3 runs each):**

| Depth | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---:|---:|---:|---:|
| 0 | 3675.07 ± 128.51 | 3725.14 ± 19.45 | 98.11 ± 0.31 |
| 2048 | 3724.65 ± 49.60 | 3604.16 ± 15.74 | 95.79 ± 0.29 |
| 4096 | 3537.87 ± 27.85 | 3542.74 ± 99.27 | 94.86 ± 1.39 |
| 8192 | 3290.21 ± 95.05 | 3313.74 ± 3.40 | 93.43 ± 0.90 |

### `Qwen3.5-4B-Q4_K_M.gguf` with `q8_0` KV cache (`-ctk q8_0 -ctv q8_0`, `-ngl 99`, `-fa 1`, 2026-12-10)
- **VRAM (`nvidia-smi`):** baseline `1,286 MiB`, peak `5,319 MiB` (`+4,033 MiB` delta); elapsed `56.6 s`.
- **Throughput (`llama-bench.exe`, 3 runs each):**

| Depth | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---:|---:|---:|---:|
| 0 | 3774.65 ± 57.83 | 3680.71 ± 39.66 | 95.70 ± 0.55 |
| 8192 | 3256.74 ± 92.66 | 3180.10 ± 25.31 | 88.55 ± 0.13 |
| 16384 | 2794.47 ± 49.90 | 2812.48 ± 33.54 | 81.52 ± 0.75 |
| 32768 | 2309.85 ± 84.71 | 2237.01 ± 46.51 | 69.21 ± 0.11 |

### `Qwen3.5-9B-UD-Q4_K_XL.gguf` (5.56 GB, `-ngl 99`, `-fa 1`, 2026-12-10)
- **VRAM (`nvidia-smi`):** baseline `1,672 MiB`, peak `7,910 MiB` (`+6,238 MiB` delta); elapsed `64.5 s`.
- **Throughput (`llama-bench.exe`, 3 runs each):**

| Depth | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---:|---:|---:|---:|
| 0 | 2203.62 ± 63.89 | 2202.25 ± 22.73 | 60.48 ± 0.89 |
| 2048 | 2116.97 ± 6.42 | 2059.10 ± 19.35 | 58.42 ± 0.48 |
| 4096 | 2079.41 ± 46.11 | 2063.45 ± 12.80 | 58.21 ± 0.46 |
| 8192 | 1969.34 ± 44.92 | 1848.85 ± 14.04 | 55.63 ± 4.30 |

### `Qwen3.5-9B-UD-Q4_K_XL.gguf` with `q8_0` KV cache (`-ctk q8_0 -ctv q8_0`, `-ngl 99`, `-fa 1`, 2026-12-10)
- **VRAM (`nvidia-smi`):** baseline `1,521 MiB`, peak `7,837 MiB` (`+6,316 MiB` delta); elapsed `96.7 s`.
- **Throughput (`llama-bench.exe`, 3 runs each):**

| Depth | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---:|---:|---:|---:|
| 0 | 2122.17 ± 34.83 | 2097.66 ± 29.28 | 57.43 ± 0.36 |
| 8192 | 1972.15 ± 12.57 | 1927.71 ± 46.77 | 54.03 ± 0.25 |
| 16384 | 1799.08 ± 103.68 | 1830.21 ± 39.89 | 54.02 ± 0.59 |
| 32768 | 1370.70 ± 5.85 | 1392.95 ± 19.90 | 43.08 ± 3.50 |

### CPU-offload cliff (`Qwen3.5-9B-UD-Q4_K_XL.gguf`, `q8_0` KV cache, `-fa 1`, 2026-12-10)

| `-ngl` | Peak VRAM (MiB) | `pp512` @ 0 | `tg128` @ 0 | `pp512` @ 4096 / 8192 | `tg128` @ 4096 / 8192 |
|---:|---:|---:|---:|---:|---:|
| `99` (all GPU) | 7,837 | 2122.17 ± 34.83 | 57.43 ± 0.36 | 1972.15 ± 12.57 (8192) | 54.03 ± 0.25 (8192) |
| `28` (partial CPU) | 6,661 | 1569.74 ± 12.26 | 27.46 ± 1.65 | 1584.22 ± 35.52 (4096) | 27.20 ± 0.91 (4096) |
| `24` (more CPU) | 6,158 | 1317.21 ± 72.38 | 18.08 ± 0.35 | 1369.54 ± 64.72 (4096) | 17.76 ± 0.21 (4096) |

### `gemma-4-12b-it-IQ4_XS.gguf` with `q8_0` KV cache (`-ctk q8_0 -ctv q8_0`, `-ngl 99`, `-fa 1`, 2026-12-10)
- **VRAM (`nvidia-smi`):** baseline `1,186 MiB`, peak `7,895 MiB` (`+6,709 MiB` delta); elapsed `95.2 s`. Fits all layers in 8 GB VRAM up to `8192` depth cleanly; in `llama-server` (`n_slots = 4` default), `--ctx 16384` fits (`7,886 MiB` VRAM), whereas `--ctx 32768` spills into WDDM shared system RAM (`7,916 MiB` VRAM, dropping to `75 tok/s` pp / `11.8 tok/s` tg).
- **Throughput (`llama-bench.exe`, 3 runs each):**

| Depth | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---:|---:|---:|---:|
| 0 | 939.79 ± 10.69 | 558.61 ± 9.61 | 46.98 ± 0.29 |
| 4096 | 205.16 ± 1.31 | 1025.95 ± 9.49 | 44.30 ± 0.41 |
| 8192 | 823.07 ± 5.30 | 785.94 ± 6.05 | 42.85 ± 0.15 |

### Needle-in-a-Haystack (`bench_niah.py`, `q8_0` KV cache, `reasoning=off`, 2026-12-10)
9 probes per model (`10%`, `50%`, `90%` depth across 3 target lengths):

| Model | Ctx / Lengths | Low | Mid | High | Score | `pp` @ Max (tok/s) | Total wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B-Q4_K_M` | `32K` (`8K / 16K / 31.5K`) | 3/3 | 3/3 | 3/3 | **9/9** | 2,801–2,862 | 61.9 |
| `Qwen3.5-9B-UD-Q4_K_XL` | `32K` (`8K / 16K / 31.5K`) | 3/3 | 3/3 | 3/3 | **9/9** | 1,833–1,841 | 96.9 |
| `Qwen3.5-9B-UD-Q4_K_XL` (`-np 1`) | `48K` (`16K / 32K / 47.5K`) | 3/3 | 3/3 | 3/3 | **9/9** | 1,736–1,748 | 170.2 |
| `Qwen3.5-9B-UD-Q4_K_XL` (`-np 1`) | `64K` (`32K / 48K / 63.5K`) | 3/3 | 3/3 | 3/3 | **9/9** | 1,625–1,629 | 266.6 |
| `gemma-4-12b-it-IQ4_XS` (`np=4` default) | `16K` (`4K / 8K / 15.5K`) | 3/3 | 3/3 | 3/3 | **9/9** | 139.9–153.7 | 426.6 |
| `gemma-4-12b-it-IQ4_XS` (`-np 1`) | `32K` (`8K / 16K / 31.5K`) | 3/3 | 3/3 | 3/3 | **9/9** | 562.1–563.1 | 264.4 |

Note on `Qwen3.5-9B-UD-Q4_K_XL`: with single-slot `-np 1` (`q8_0` KV), `64K` (`--ctx 65536`) fits without WDDM spill (`1,825–1,859 tok/s` pp @ `32K`, `1,625–1,629 tok/s` pp @ `63.5K`, `33.8–50.5 tok/s` tg).
Note on `gemma-4-12b-it-IQ4_XS`: with default `n_slots = 4`, `--ctx 32768` spilled into WDDM shared RAM (`75 tok/s` pp, `11.8 tok/s` tg, timing out at `16K`). Passing `-np 1` (single slot) keeps `32K` fast (`991.6–1059.5 tok/s` pp @ `8K`, `562.1–563.1 tok/s` pp @ `31.5K`, `33.5–38.4 tok/s` tg).

### `llama-perplexity` KV-cache check (`wikitext-2-test.txt`, `-c 512 --chunks 32`, `-fa on`, 2026-12-10)
Note: raw WikiText-2 PPL is **not comparable across Qwen3.5 vs Gemma 4** (different vocabularies/tokenizers and instruction-tuned formatting); use PPL strictly to compare `f16` vs `q8_0` KV cache within each model.

| Model | KV Cache | PPL (`± stderr`) | Wall (s) |
|---|---|---:|---:|
| `Qwen3.5-4B-Q4_K_M` | `f16` | `8.2396 ± 0.24316` | 10.9 |
| `Qwen3.5-4B-Q4_K_M` | `q8_0` | `8.2364 ± 0.24307` | 10.2 |
| `Qwen3.5-9B-UD-Q4_K_XL` | `f16` | `7.0594 ± 0.19794` | 16.7 |
| `Qwen3.5-9B-UD-Q4_K_XL` | `q8_0` | `7.0591 ± 0.19787` | 15.4 |
| `gemma-4-12b-it-IQ4_XS` | `f16` | `288.1467 ± 17.73228` | 29.1 |
| `gemma-4-12b-it-IQ4_XS` | `q8_0` | `287.2213 ± 17.69183` | 27.8 |

## Phase 2 results (`bench_cap.py` v2, 18 tasks, `ctx=8192`, `q8_0` KV cache, 2026-12-10)
Tokenizer efficiency (`chars/token`): `Qwen3.5` `th=4.367, en=5.942`; `Gemma 4` `th=3.111, en=5.874` (`Qwen3.5` is ~40% more token-dense on Thai).

| Model | Reasoning | Coding | JSON & Tools | Reasoning | Thai | Total | Avg Gen (tok/s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B-Q4_K_M` | `off` | 3/5 | 4/5 | 4/4 | 3/4 | **14/18** | 90.78 | 42.3 |
| `Qwen3.5-9B-UD-Q4_K_XL` | `off` | 5/5 | 5/5 | 4/4 | 2/4 | **16/18** | 57.69 | 65.2 |
| `Qwen3.5-9B-UD-Q4_K_XL` | `on (budget=512)` | 4/5 | 5/5 | 3/4 | 4/4 | **16/18** | 57.40 | 209.5 |
| `gemma-4-12b-it-IQ4_XS` | `off` | 5/5 | 4/5 | 4/4 | 4/4 | **17/18** | 43.88 | 93.2 |
| `gemma-4-12b-it-IQ4_XS` | `on (budget=512)` | 5/5 | 5/5 | 4/4 | 4/4 | **18/18** | 40.10 | 289.1 |

Notes on misses (and earlier v1 12-task uncapped thinking run):
- `Qwen3.5-4B` (`off`): missed `code_write_py` (`tuple` item assignment), `code_parse_cron`, `tool_missing_arg` (fabricated a `2023-10-25` datetime), and `thai_exam_logic` (picked `ก` instead of `ข`).
- `Qwen3.5-9B` (`off`): aced **5/5** coding, **5/5** JSON/tools (including multi-turn chaining + refusing fabricated reminder dates), and **4/4** reasoning; missed `thai_rewrite` (kept one stiff phrase) and `thai_exam_logic` (omitted `ANSWER:` marker).
- `Qwen3.5-9B` (`on`, `budget=512`): aced **4/4** Thai (`thai_rewrite` + `thai_exam_logic`) and **5/5** JSON/tools in `209.5 s`, while missing `code_parse_cron` and `instruct_ifeval_hard` (used forbidden markdown formatting).
- `gemma-4-12b-it-IQ4_XS` (`off`): aced **5/5** coding, **4/4** reasoning, and **4/4** Thai in `93.2 s`; only miss was `tool_missing_arg` (fabricated `2023-10-27 10:00`).
- `gemma-4-12b-it-IQ4_XS` (`on`, `budget=512`): aced **18/18** (`40.1 tok/s`, `289.1 s`), refusing fabricated reminder args cleanly.
- Earlier v1 12-task `Qwen3.5-9B` (`on`, uncapped, `max_tokens=2048`) scored **8/12** (`272.2 s`) because 4 tasks hit `finish_reason=length` inside thinking tokens.

## Daily-driver recommendation (RTX 3070 Laptop 8 GB VRAM)
Always enable Flash Attention (`-fa on`) and `q8_0` KV cache (`-ctk q8_0 -ctv q8_0`) — verified zero perplexity loss and keeps 9B/12B fits inside 8 GB VRAM.

0. **Highest quality (eval v2.1 26/31, 28.0 points, 2026-12-14): `Qwen4-35B-A3B-UD-IQ2_XXS`** (mmap + lazy n-gram table, `-ot per_layer_token_embd=CPU`, `q4_0` KV, `-np 1`). Short chat/coding/tools: `-ncmoe 28` + `--spec-type draft-mtp`; long documents: `-ncmoe 24`, MTP off (D-013). Needs most of the 16 GB RAM: close heavy apps; use Gemma 12B below when multitasking. Reasoning stays off (budget 512 scored lower). Vision works with `--mmproj` (4/5 synthetic, `-ncmoe 34`, ctx 8192). Details: [hard-eval.md](hard-eval.md) § v2.1 results.
   - **Small-model tip (v2.1):** Qwen3.5-9B/4B need `--grounding-prompt`-style system text for tool use (tools 4→7 and 3.3→6.7 of 7), with reasoning **off** (with budget 512 the prompt made 9B tools worse, 7→5.3). Nemotron E4B (23.0 points, 3/3 Thai, 56 tok/s) is the best small model without prompt tuning. Gemma 12B: budget 512 for Thai/grounding, reasoning off for coding (6.8 vs 5.2).
1. **Primary quality & Thai daily driver (`<= 32K` single-slot): `gemma-4-12b-it-IQ4_XS.gguf`**
   - Flags: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 -c 32768` (or `-c 16384` if keeping default `n_slots = 4`). Use `--reasoning off` for fast chat/coding/Thai at `~44 tok/s` (**17/18**); switch to `--reasoning on --reasoning-budget 512` for **18/18** accuracy / strict missing-arg tool refusal at `~40 tok/s`.
   - Trade-off: `562–1,060 tok/s` prompt eval (`-np 1`) and `3.11` Thai chars/tok.
2. **Long-context (`32K–64K`) & fastest prompt-eval daily driver: `Qwen3.5-9B-UD-Q4_K_XL.gguf`**
   - Flags: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768` (or `-np 1 -c 65536` for single-slot `64K`: `9/9` NIAH up to `63.5K` at `1,625–1,859 tok/s` pp, `33.8–50.5 tok/s` tg; at `32K`: `43–57 tok/s` gen, `1,371–2,122 tok/s` prompt eval, `9/9` NIAH up to `31.5K`, **16/18** capability, `4.37` Thai chars/tok).
   - Use `--reasoning off` for coding/tools (`5/5` each) and `--reasoning on --reasoning-budget 512` for Thai (`4/4`).
3. **Lightweight / multitasking companion (when VRAM is shared):**
   - `gemma-4-E2B-it-Q4_K_M.gguf` (`2.89 GiB`, `3,789 MiB` peak VRAM up to `32K`: `88.4–133.4 tok/s` tg, `1,933–12,483 tok/s` pp, `9/9` `32K` NIAH, **17/18** capability with `5/5` tools & `4/4` Thai).
   - `Qwen3.5-4B-Q4_K_M.gguf` (`2.55 GB`, `5.0–5.3 GiB` peak VRAM up to `32K`: `69–98 tok/s`, `9/9` NIAH, **14/18** capability).

## Done means
- A Phase 1 hardware ceiling table (model × quant × `-ngl` × context depth × `pp`/`tg` tok/s × peak VRAM).
- A Phase 2 capability scorecard across the passing models.
- A concrete recommendation of which model(s) and settings to use as a daily driver on this laptop.

## Active follow-up
- Lossless BF16 weight & KV-cache evaluation (`q12h`/`Q11B`/`Q12KV` + `AmaFloat` CUDA/Vulkan): tracked in [lossless-formats.md](lossless-formats.md); paused since 2026-12-10 (that file also logs the later E4B and Qwen4 runs).

## Later (backlog, owner OK per item)
- **Eval v2.1 run** (2026-12-14): results in [hard-eval.md](hard-eval.md) § v2.1 results. MTP drop item closed (contention from downloads: 48.6 vs 35.8 tok/s with them idle).
- **Next: the thai-ocr round** ([../thai-ocr/PLAN.md](../thai-ocr/PLAN.md) § Next round). QUASAR-QAT IQ2_XXS tied UD-IQ2_XXS and ik_llama.cpp was slower (D-015, [hard-eval.md](hard-eval.md)); Qwen4 quant/engine work on llama.cpp stops here.
- **Next: expert-pruned Qwen4, locally (D-022; Colab parked).** Qwen4 is the coding/tools model, Thai may drop. (1) Baseline done: mean 17.25/23, coding 5.5/9, tools 7/7 (Progress 2026-12-15; `out/base4_run.sh` is the run template). Its speed is invalid (RAM pressure, GOTCHAS); re-measure with apps closed. (2) anik-jha REAP50 128-expert UD-Q4_K_XL (13.39 GB, fetchbox #29 downloading (~65% at 2026-12-16 08:44); unattended runner `out/reap50_overnight.py` queued for baseline clean speed + REAP50 `--ple`/ncmoe probe + 4-run D-021 eval + REAP50 clean speed; `models/gguf/Qwen4-35B-A3B-REAP50-anik/`): load with `--ple` = our shard 2 (same size, different hash: split header); download their n-gram file only if it fails. Same 4 runs + speed. (3) Slice our UD-IQ2_XXS to their 128 experts (`selections/qwen4-reap50.json`, fetchbox #30) GGUF-to-GGUF, method like jianghu03 `prune_gguf.py` (needs `--n-expert`); speed pick. (4) n-gram table: measure its share of 16K-prompt disk reads first (Process Monitor / WPR per-file reads); if it matters, quantise it to IQ3_XXS (~7.8 GB) or Q3_K from ISTA-DASLab Q8_0 and keep it in RAM beside the sliced model (`.tmp/agy_ngram_consult.md`; first check b13099 accepts an IQ3 table). Old Colab plan and its blockers (BF16 ~114 GB > A100-40GB RAM, +8-12 % tg only): `.tmp/agy_prune_review.md`. Optional after: Unbound `i1-IQ2_XXS`. Basalt-Ampere waits ([community-leads.md](community-leads.md)).
- **Grounding (tool/document over training knowledge):** compare `--grounding-prompt` off vs on per model. If a strict prompt keeps a model grounded, consider a small local RAG/web-lookup setup (search tool + doc folder) for the daily driver; if not, try reasoning-on and quote-the-source answers first. Separate project; don't build before the numbers.
- **LLT power preset:** retest the long tasks on a performance preset while plugged in (owner's click).
- **QLoRA a 4B** for one narrow task (OCR field extraction), only if prompting keeps failing.

## Progress
- 2026-12-09: Plan written; `llama.cpp b13099` (CUDA 12.4) verified on RTX 3070 Laptop GPU (`8,191 MiB` total, driver `546.92`).
- 2026-12-09: `Qwen3.5-4B-Q4_K_M.gguf` (`2.55 GB`) downloaded and benchmarked (`out/Qwen3.5-4B-Q4_K_M_ngl99.json`): `93.4–98.1` tok/s generation and `3,290–3,725` tok/s prompt eval across `0–8192` depth, peak `4,976 MiB` VRAM. Next: `Qwen3.5-9B-Q4_K_M.gguf` (`5.29 GB`).
- 2026-12-10: `Qwen3.5-9B-UD-Q4_K_XL.gguf` (`5.56 GB`) downloaded and benchmarked (`out/Qwen3.5-9B-UD-Q4_K_XL_ngl99.json`): `55.6–60.5` tok/s generation and `1,849–2,204` tok/s prompt eval across `0–8192` depth, peak `7,910 MiB` VRAM (`1,672 MiB` baseline). Next: `gemma-4-12b-it-IQ4_XS.gguf` once its `fetchbox` download finishes.
- 2026-12-10: Tested `Qwen3.5-9B-UD-Q4_K_XL.gguf` with `-ctk q8_0 -ctv q8_0` up to `32,768` depth (`out/Qwen3.5-9B-UD-Q4_K_XL_ngl99_kvq8_0.json`): **54.0 tok/s** at `16,384` and **43.1 tok/s** at `32,768` (`7,837 MiB` peak VRAM). Built `bench_cap.py` (12-task Phase 2 suite) and ran `4B (off)` (**11/12**, `94.2 tok/s`), `9B (off)` (**11/12**, `58.5 tok/s`, `3/3` coding), and `9B (on)` (**8/12**, `272.2 s`, 4 tasks hit `2048` token limit in thinking).
- 2026-12-10: Completed `9B` capped-thinking (`budget=512`, **12/12** in `126.7 s`), `9B` CPU-offload cliff (`ngl=28`: `27.5 tok/s`, `ngl=24`: `18.1 tok/s`), and `4B` `q8_0` long-context sweep (`69.2 tok/s` at `32,768` depth, `5,319 MiB` peak VRAM); queued CUDA 12.4.1 and Vulkan SDK in `fetchbox` for future source builds.
- 2026-12-10: Built `bench_niah.py` (`9/9` pass on both `4B` and `9B` across `8K/16K/31.5K` with `q8_0` KV), upgraded `bench_cap.py` to v2 (`18` tasks + `th=4.367`/`en=5.942` chars/tok: `4B off` **14/18**, `9B off` **16/18** w/ `5/5` coding & tools, `9B budget=512` **16/18** w/ `4/4` Thai), and verified `q8_0` KV causes zero perplexity loss via `llama-perplexity` (`4B`: `8.2396` vs `8.2364`; `9B`: `7.0594` vs `7.0591`). Next: benchmark `gemma-4-12b-it-IQ4_XS.gguf` once `fetchbox` finishes.
- 2026-12-10: `gemma-4-12b-it-IQ4_XS.gguf` (`5.94 GB`) verified and benchmarked at `--ngl 99` (`q8_0` KV): `42.9–47.0 tok/s` gen across `0–8192` depth (`7,895 MiB` peak VRAM), `9/9` NIAH at `--ctx 16384` (`4K/8K/15.5K`, while `--ctx 32768` spilled to WDDM shared RAM and timed out), `17/18` capability (`reasoning=off`, `43.9 tok/s`, `th=3.111`/`en=5.874` chars/tok) and **18/18** with `--reasoning-budget 512` (`40.1 tok/s`), and zero `q8_0` KV perplexity loss (`287.22` vs `288.15` `f16`). Added daily-driver recommendation (`Gemma 4 12B IQ4_XS` up to `16K`, `Qwen3.5-9B` for `32K` long context, `Qwen3.5-4B` for shared-VRAM multitasking).
- 2026-12-10: Verified `gemma-4-12b-it-IQ4_XS.gguf` fits `32K` cleanly with single-slot `-np 1` (`9/9` NIAH up to `31.5K` at `562–1,060 tok/s` pp and `33.5–38.4 tok/s` tg); updated [bench_niah.py](bench_niah.py) and [bench_cap.py](bench_cap.py) (`--np`, `--server`, `--device`, `--base-url`) and started lossless-format follow-ups in [lossless-formats.md](lossless-formats.md) (`q12h` Vulkan `Q12KV` `9/9` NIAH on `Qwen3.5-9B`, `AmaFloat` CUDA `12.4.1` build with `.version 8.3` PTX rewrite verified via `gemv-bench.exe`).
- 2026-12-10: Verified `Qwen3.5-9B-UD-Q4_K_XL.gguf` fits `48K` and `64K` cleanly with `-np 1` (`9/9` NIAH up to `63.5K` at `1,625–1,859 tok/s` pp, `33.8–50.5 tok/s` tg), added `--skip-tools`, `--server`, `--device`, `--np`, and usage speed fallback to `bench_cap.py` and `--bench`, `--device` to `bench_hw.py`, and ran `gemma-4-12b-it-IQ4_XS` Vulkan `Q12KV` (`9/9` `32K` NIAH) plus CUDA vs Vulkan `llama-bench` comparisons in [lossless-formats.md](lossless-formats.md).
- 2026-12-10: Benchmarked `gemma-4-E2B-it-AmaFloat` (`12/14` non-tool `73.4 tok/s`, `9/9` true-`31.5K` NIAH w/ `--kvz`), patched `q12h` Vulkan `Qwen3.5-4B-Lossless-Q12H-Q11B` (`0/18` → `13/18`, `8.59 tok/s`), and verified `gemma-4-E2B-it-Q4_K_M.gguf` on CUDA `b13099` (`3,789 MiB` peak VRAM, `88.4–133.4 tok/s` tg, `17/18` capability, `9/9` `32K` NIAH; beats `AmaFloat` on speed, VRAM, and score).
- 2026-12-13: Benchmarked the E4B pair on CUDA `b13099` (E2B-baseline flags): `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL` **17/18**, `68.6 tok/s`, `5,889 MiB` peak, `9/9` `32K` NIAH; `gemma-4-E4B-it-Q4_K_M` **16/18**, `63.6 tok/s`, `5,451 MiB`, `9/9` NIAH (details in [lossless-formats.md](lossless-formats.md)). Fixed a `bench_hw.py` console crash on the `±` sign (cp874 code page; JSON was already saved).
- 2026-12-13: Read six Reddit threads on Qwen4-35B-A3B on small GPUs and local agents, and checked 39 claims with a web-research agent and Gemini Neon (`agy`, three rounds to consensus) plus local `llama-server --help`: [community-leads.md](community-leads.md). Key: upstream `b13099` already has `--spec-type draft-mtp` / `draft-dflash2`; `--lazy-mode on` needs mmap; Strata, PolyStrata and Betelgeuse ship Windows builds; a desktop RTX 3070 8 GB reportedly gets 45–55 t/s decode with PolyStrata (32 GB RAM). Test queue added.
- 2026-12-13: `Qwen4-35B-A3B-UD-IQ2_XXS` runs on this laptop with upstream `b13099` (`-lm mmap -lzm on -ot per_layer_token_embd=CPU`): depth-0 `tg128` `27.2 / 33.6 / 40.8 tok/s` at `-ncmoe 40 / 30 / 22` (`3.6 / 6.2 / 7.6 GB` peak VRAM). Added `--extra-args` passthrough to `bench_hw.py` / `bench_cap.py` / `bench_niah.py`; `llm-gpu-mode.ps1` now never touches `claude.exe`. Queued in `fetchbox`: Swift-Qwen4-35B-A3B IQ2_XXS trunk (n-gram shard hardlinked from the identical Unsloth file), sagittarius-a DFlash2 drafter, Strata 0.2.30 installer + CUDA 12 engine.
- 2026-12-13: Qwen4-35B-A3B IQ2_XXS depth sweep (`q4_0` KV, mmap + lazy n-gram table) at `-ncmoe 28/26/24`: best was `28` with `36.9 → 27.1 tok/s` tg from depth 0 to 32K, `766` pp2048 at 32K, `6,717 MiB` peak; non-monotonic across N (heat/order suspected) — see [lossless-formats.md](lossless-formats.md). Asked Gemini Neon what to run next: build a harder eval first because `bench_cap.py` is at ceiling. Spec in [hard-eval.md](hard-eval.md); `bench_hard.py` part 1 (harness, coding, multi-turn tools) built and self-tested; `bench_cap.py` server spawn factored into `build_server_cmd()` / `start_server()` (argv unchanged).
- 2026-12-13: Hard eval head-to-head (reasoning off, 32K): Qwen4-35B-A3B IQ2_XXS `-ncmoe 28` **15/17** (6/6 long, 702 s) vs Gemma 4 12B IQ4_XS 12/17 (1,946 s, long tasks likely spilled to shared memory) vs Qwen3.5-4B 12/17 — see [hard-eval.md](hard-eval.md). Despite 2-bit weights and slower decode, Qwen4 is the strongest local model so far; next: `--spec-type draft-mtp`, then Swift / DFlash2.
- 2026-12-13: Pushed `a2cfc94`; Gemini Neon reviewed the Qwen4 results (keep `-ncmoe 28` for headroom, not as proven fastest; 15 vs 12 rests on coding + long; promote upstream `draft-dflash2` + sagittarius-a ahead of Strata; grow coding tasks, replace saturated Thai). Ran the hard eval with `--spec-type draft-mtp`: **16/17**, decode ~1.7× on short prompts (acceptance 0.75–0.99), but long-prompt prefill decayed through the run (RAM/mmap pressure suspected, GPU not the limit), so wall time rose 702 → 892 s — see [hard-eval.md](hard-eval.md).
- 2026-12-13: Long tasks only, MTP off vs on with RAM/disk logged: off 6/6 in 283 s (steady 600–650 tok/s prefill), on 6/6 in 335 s with 2.6× the disk reads and no decode gain; RAM full throughout (median <0.4 GB available). The full-eval prefill decay builds up over a long session. Use `draft-mtp` for short prompts only — see [hard-eval.md](hard-eval.md).
- 2026-12-13: MTP + `--cache-ram 0` + `-ncmoe 30` on the long tasks: 394 s, 46 GB disk read — worse; more CPU experts means more paging. Gemini Neon on downloads: Strata Compact + PLE-Q4 is enough for the Strata test (queued in `fetchbox` as #16/#17, ~23 GB); skip Qwen3.8-27B (dense, ~6–10 tok/s estimated at IQ3_XXS) and Flash-Next (smallest GGUF ~66 GB); optional `mmproj-F16.gguf` (899 MB) would add vision to Qwen4.
- 2026-12-13: Long-task tuning batch at 16K (`-ncmoe 24`, `-ub 1024`, tuned MTP): none beat `-ncmoe 28` MTP off by more than ~5 %; tuned MTP was slowest (143 vs 130 s) and used 7.8 GB VRAM — see [hard-eval.md](hard-eval.md). Hard eval v2 merged (30 tasks after expansion: 9 coding, 7 tools, 3 new Thai, 8 long incl. exact recall, 3 grounding; `--grounding-prompt`; reviewed by llm-reviewer and Gemini) — see [hard-eval.md](hard-eval.md) § v2, DECISIONS D-012. Reddit question on forcing retrieval over training knowledge → grounding tasks; backlog in "Later".
- 2026-12-13: Clean tuning re-check (4 long tasks at 16K, no subagents): `-ncmoe 24` 150 s vs 168 s at `28` (−11 %, 18.3 vs 22.0 GB read, 7,055 MiB); `22` same speed with 7,467 MiB; `-t 8 -tb 8` worse (190 s) → long prompts now `-ncmoe 24` (D-013). Eval v2, Qwen4: short + MTP 16/22 (17/22 after the not-found scorer fix), long 8/8 (MTP off), tools+grounding with `--grounding-prompt` 9/10; DFlash2 drafter (sagittarius-a) same answers but slower (16.7 vs 22.7 tok/s); Swift-Qwen4 15/22, no gain. New Thai tasks are hard (1/3 for both). See [hard-eval.md](hard-eval.md) § v2 results.
- 2026-12-13: Eval v2 baseline done (rescored): Qwen4 **25/30** (macro 0.80) > Gemma 4 12B budget 512 21/30 > Qwen3.5-9B 19/30 > 4B 13/30. Grounding 3/3 for all (saturated); `--grounding-prompt` lifts Qwen3.5-9B/4B tools 4→6 and 3→6 of 7. New Thai tasks fail for every model — see [hard-eval.md](hard-eval.md) § v2 results.
- 2026-12-13: Built eval v2.1 (PLAN § Later fixes a–e): Thai tasks reason-first with last-fenced-JSON scoring, per-item policy fields and given weekdays; max_tokens per category (coding 8192, long 2048); grounding docs without override cues and with distractors, two-part abstention, new `hg_counterfactual_calc`; new `--grounding-prompt` text. 27 tasks (31 expanded), 216 self-test checks; no model run yet — see [hard-eval.md](hard-eval.md) § v2.1.
- 2026-12-14: Eval v2.1 overnight queue (23 runs, unattended): Qwen4 **26/31** (28.0 points, macro 0.88) > Gemma 4 12B budget 512 25/31 (25.2) > Nemotron E4B 23.0 ≈ Qwen3.5-9B 22.8 > Gemma E4B 20.9 ≈ Qwen3.5-4B 20.3 > Gemma E2B 18.8. Repeat run identical (noise ≈ 0); reasoning budget 512 helps only Qwen3.5-9B; MTP on 48.6 vs off 35.8 tok/s with downloads idle; Qwen4 vision 4/5 on synthetic images (`bench_vision.py`). See [hard-eval.md](hard-eval.md) § v2.1 results.
- 2026-12-14: Real-receipt vision test on 57 bank-confirmed images (36 slips, 21 7-Eleven; key from a read-only hosted ledger query): Gemma 4 12B and Nemotron E4B **48/57** (Nemotron 195 s), Qwen4 42, Qwen3.5-9B 39. Image resolution is the lever (Gemma family needs `-ub 2048` or llama.cpp caps images at 512 tokens; Qwen needs `--image-min-tokens 4096`); Qwen models misread Thai slip months; every model takes the 7-Eleven subtotal on ~6/21. Gemini Neon reviewed v2.1 (tie on points with Gemma 12B) and planned the thai-ocr round.
- 2026-12-14: Receipt test finished: Gemma E4B 32/57, E2B 3/57. Reddit leads (D-014): sampler penalties and Swift reasoning-on don't beat Qwen4 reasoning off (12.8 / 12.1 / 11.8 vs 13.0 on 16 tasks) — [hard-eval.md](hard-eval.md) § Reddit leads.
- 2026-12-15: Read five Reddit threads (r/LocalLLM 1ykl2te, 1ykqjs8, 1ykvxse; r/LocalLLaMA 1ykl38p, 1ykgrob) and consulted Gemini Neon: the lead is llama.cpp's `--moe-cache-mib` expert cache, present in `b13099` and untested; queued after the driver re-check (§ Later). Unbound now has an `i1-IQ2_XXS`; phone NVQ2 port skipped.
- 2026-12-15: Driver regression check on 621.47: no regression (18/23, identical per-task scores; 44.2 vs 37.8 tok/s, `out/drv621_q4_short.json`). GPU mode alone doesn't free VRAM while the HDMI-wired Mi Monitor is the main display (Chromium apps follow its GPU); `tools/set-main-display.ps1` added, details in [GOTCHAS](../../GOTCHAS.md). Next: the `--moe-cache-mib` matrix.
- 2026-12-15: `--moe-cache-mib` matrix (new `bench_speed.py`, llama-server probe; llama-bench lacks the flag): no win, best +6 % tg at depth 0, prefill ~4× slower, 40× more disk read; dropped (D-017, `out/speed_*.json`). Read Strata / Basalt-Ampere / Overtone / AmaFloat / Colab-tunnel leads ([community-leads.md](community-leads.md)); owner approved Colab for real data (D-016).
- 2026-12-15: `-b/-ub` probe (`bench_speed.py --batch`, `-ncmoe 24`): 2048 nearly doubles 16K prefill (934 → 1,780 tok/s), tg unchanged, no extra spill; long tasks 8/8 in 187 s vs 364 s. Adopted (D-018). iGPU UMA carve-out is 512 MB (15.19 of 16 GB visible): nothing to gain in BIOS. Strata app install still pending (owner's OK; installer SHA-256 matches the v0.2.30 release).
- 2026-12-15: Strata Compact on the short set: 14/23 vs 18/23 (coding 2/9), 48.7 vs 44.2 tok/s; not adopted (D-019). Next: Colab pruned-quant plan (`.tmp/agy_cache_quant_consult.md` § Part 2).
- 2026-12-15: Strata engine on our UD-IQ2_XXS: 16/23 at 44.4 tok/s (D-020), not adopted; the gap is 4 two-way task flips, so the Colab prune is scored over several runs (D-021). Strata files deleted (34 GB). Next: Colab pruned quant (owner OK given 2026-12-15).
- 2026-12-15: Colab plan re-checked before spending (web + Gemini): ready-made pruned Qwen4 GGUFs exist (jianghu03 224E, anik-jha REAP50 128E / REAP25, tmiland 128E, DonFurkan 160E) and the n-gram table is a separate 11.52 GB file; owner: Thai not needed from Qwen (D-022), so prune locally first. `bench_hard.py --temperature/--seed` added (216 self-test checks). Baseline run 1: 18/23, 32.8 tok/s under RAM pressure.
- 2026-12-15: D-021 baseline, 4 runs on UD-IQ2_XXS (t0/s42, t0.25/s1-3, `out/base4_*.json`): 18,17,17,17 -> mean **17.25/23** (sd 0.5); no-Thai 15.5/20; coding 5.5/9 (5-6), tools 7/7 every run, grounding 3/4 every run. Flaky: hc_expr_eval, hc_iso_duration, hc_csv_quoted, th_policy_conflict; never pass: hc_unified_diff, hc_semver_sort, th_be_deadlines, hg_counterfactual_calc. Bar for a prune: coding 4-run mean >= ~5, tools 7/7. Speed invalid (RAM full).
