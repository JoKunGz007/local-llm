# LLM Capability: how capable is this laptop for running local LLMs?

Started 2026-12-09 (D-009), pausing the finance-app experiments; since D-014 / D-015 the thai-ocr round is next, `categorise` stays paused.

## The question
How capable is this laptop for running local LLMs — first the **hardware ceiling** (model size, quantization, context length, tok/s, VRAM, and the CPU-offload cliff), then **capability** on the models that fit comfortably (coding & debugging, structured JSON & tool calling, general reasoning, and Thai / Thai-English)?

## Hardware & network snapshot (2026-12-09)
- **Laptop:** Lenovo 82RD, AMD Ryzen 7 6800H (8C/16T), **15.2 GB RAM**, Windows 11 Home.
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU, **8,192 MiB VRAM** (`~6,344 MiB` free on HDMI baseline; `0 MiB` idle on left-top USB-C → DP since 2026-12-17, D-020), driver `621.47` (CUDA `13.5`; `546.92` / CUDA `12.3` until 2026-12-15).
- **Disk:** `D:` 149.8 GB free (`C:` 87.2 GB free) on 2026-12-09; `D:` 165.1 GB / `C:` 63.4 GB free on 2026-12-28.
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

0. **Highest quality & `64K–256K` context (`Qwen4-35B-A3B-UD-IQ2_XXS`, D-025/D-026/D-033/D-034):**
   - **Highest accuracy & coding (`<= 64K`, or precision-sensitive `128K–256K`):** **`Basalt-Ampere v0.11.0-ampere.4`** (`qwen4.basalt`, `--ple-io direct --prompt-cache 0 --conversation-cache-mib 0 --spec 0 --reasoning-effort none`): **`--kv k8v4 --resident-budget-gib 4`** matches Colab `q8_0` on local `bench_v3` (**`34/45`**, Coding **`11/20`**, Research `15/15`, Tools `8/10`, `0` trunc, `79.8 tok/s`, `514.8 s`), holds `18.00 ± 1.41 / 23` short (`9.3 MB/100tok` NVMe) and `8/8` @ `16K–28K`, and scales to `256K` with `--kv-resident 20480` (`2,458 pp / 55.0 tg`).
   - **Fastest `128K–256K` filled reading/synthesis (`nvfp4`):** **`Basalt-Ampere v0.11.0-ampere.4`** `--kv nvfp4 --ram-reserve-mib 1024 --resident-budget-gib 2` hits **`3,060 pp / 60.2 tg`** @ `128K` (`47.2 s`) and **`2,958 pp / 59.0 tg`** @ `256K` (`260,101` tok, `92.9 s`, `6,883 MiB` VRAM, `53.4 MB/100tok` decDisk, `2/2` recall), holding `15/15` Research & `8/10` Tools on `bench_v3` (`31/45` overall — `-3` on single-shot coding vs `k8v4`, D-034). Spliced DFlash-2 (`--spec 8 --ram-reserve-mib 1024`) stays optional for greedy/long speed only (`116.2 tok/s` @ 16K/28K, D-026).
   - **Fastest interactive agent/tools/chat & `64K` filled context:** **`PolyStrata v0.2.20-poly.18`** (`--kv nvfp4 --vram-physical --vram-pool --vram-reserve-mib 384 --ram-experts-mib 4608` short / `3072` @ `64K` `--ple-direct --prompt-cache 0`, MTP-8, in-place GGUF, DP-only): **`129.8 tok/s`** on `bench_v3` (`32/45`, **`4/5` agent**, **`9/10` tools**, `15/15` research, `0/6` `vc_*`, `369.5 s` wall), `138.0 tok/s` `bench_hard` (`17.25 ± 1.71 / 23`, greedy `19/23`), and **`81.3 tok/s`** @ `64K` (`6.6 GB` pfDisk, `2/2` recall); add `--kv-block-cache 4096` for `128K–256K` (`1,977 pp / 66.1 tg` @ 128K, `1,940 pp / 55.4 tg` @ 256K, `13.7`/`42.8 GB` pfDisk).
   - **Optional local hard single-shot coding specialist (`Gemma 4 26B-A4B UD-Q3_K_M`, D-034):** **`PolyStrata v0.2.20-poly.18`** (`--kv int8` or `--kv int8k`, `--vram-physical --vram-pool --vram-reserve-mib 384 --ram-experts-mib 4096 --prompt-cache 0 --no-draft`, in-place GGUF, DP-only): **`69.0 tok/s`** @ d0 / **`59.6 tok/s`** @ 16K / **`1,834 tok/s`** `pp@16K` (`9.1 MB/100t` decDisk, `~2.0–2.5 GB` free RAM, ~3× faster than `llama.cpp`), scoring **`33/45`** on local `bench_v3` at **`76.6 tok/s`** with **`3/6` hard single-shot coding** (`vc_sql_ledger`, `vc_async_limiter`, `vc_ts_state_machine`), `15/15` research, `7/10` tools, and `4` 8K truncations.
   - **Lowest `256K` prefill NVMe wear (optional MIT reference):** **`strata-relic v0.1.0`** (`STRATA_PREFILL_LAYER_MAJOR=0`, `STRATA_EXACT=1`, `--kv-resident 20480`, `--kv k8v4` @ 64K/128K, `--kv q4_0` @ 256K): `2/2` recall up to `256K` at `1,431–1,559 pp / 47.5–48.6 tg` and only `2.9–4.3 GB` prefill disk (`854 MB` minRAM free at 256K).
   - Keep `llama.cpp b13099` only for `--mmproj` vision (`4/5` synthetic, `-ncmoe 34`, ctx 8192) or HDMI fallback. Close heavy apps on 16 GB RAM; reasoning stays off. Details: [hard-eval.md](hard-eval.md) § v2.1 results & `DECISIONS.md` D-025–D-026, D-033–D-034.
   - **Small-model tip (v2.1):** Qwen3.5-9B/4B need `--grounding-prompt`-style system text for tool use (tools 4→7 and 3.3→6.7 of 7), with reasoning **off** (with budget 512 the prompt made 9B tools worse, 7→5.3). Nemotron E4B (23.0 points, 3/3 Thai, 56 tok/s) is the best small model without prompt tuning. Gemma 12B: budget 512 for Thai/grounding, reasoning off for coding (6.8 vs 5.2).
1. **Primary quality & Thai daily driver (`<= 32K` single-slot): `gemma-4-12b-it-IQ4_XS.gguf`**
   - Flags: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 1 -c 32768` (or `-c 16384` if keeping default `n_slots = 4`). Use `--reasoning off` for fast chat/coding/Thai at `~44 tok/s` (**17/18**); switch to `--reasoning on --reasoning-budget 512` for **18/18** accuracy / strict missing-arg tool refusal at `~40 tok/s`.
   - Trade-off: `562–1,060 tok/s` prompt eval (`-np 1`) and `3.11` Thai chars/tok.
2. **Long-context (`32K–64K`) & fastest prompt-eval daily driver: `Qwen3.5-9B-UD-Q4_K_XL.gguf`**
   - Flags: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768` (or `-np 1 -c 65536` for single-slot `64K`: `9/9` NIAH up to `63.5K` at `1,625–1,859 tok/s` pp, `33.8–50.5 tok/s` tg; at `32K`: `43–57 tok/s` gen, `1,371–2,122 tok/s` prompt eval, `9/9` NIAH up to `31.5K`, **16/18** capability, `4.37` Thai chars/tok).
   - Use `--reasoning off` for coding/tools (`5/5` each) and `--reasoning on --reasoning-budget 512` for Thai (`4/4`).
3. **Lightweight / multitasking companion (when VRAM is shared):**
   - `gemma-4-E2B-it-Q4_K_M.gguf` (`2.89 GiB`, `3,789 MiB` peak VRAM up to `32K`: `88.4–133.4 tok/s` tg, `1,933–12,483 tok/s` pp, `9/9` `32K` NIAH, **17/18** capability with `5/5` tools & `4/4` Thai).
   - `Qwen3.5-4B-Q4_K_M.gguf` (`2.55 GB`, `5.0–5.3 GiB` peak VRAM up to `32K`: `69–98 tok/s`, `9/9` NIAH, **14/18** capability; removed from disk, superseded by E2B).

## Done means
- A Phase 1 hardware ceiling table (model × quant × `-ngl` × context depth × `pp`/`tg` tok/s × peak VRAM).
- A Phase 2 capability scorecard across the passing models.
- A concrete recommendation of which model(s) and settings to use as a daily driver on this laptop.

## Active follow-up
- Lossless BF16 weight & KV-cache evaluation (`q12h`/`Q11B`/`Q12KV` + `AmaFloat` CUDA/Vulkan): tracked in [lossless-formats.md](lossless-formats.md); paused since 2026-12-10 (that file also logs the later E4B and Qwen4 runs).

## Later (backlog, owner OK per item)
- **Eval v2.1 run** (2026-12-14): results in [hard-eval.md](hard-eval.md) § v2.1 results. MTP drop item closed (contention from downloads: 48.6 vs 35.8 tok/s with them idle).
- **Optional local `llm-capability` follow-ups (`0` CUs):** (1) If using `Gemma 4 26B` regularly on `PolyStrata`, test the `440 MiB` `MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` drafter for speed (Done when `d=0/16K` `tg` and `bench_v3` scores are measured with `--draft-model`, check: `.tmp/v3_gemma4_bench/run_v3_gemma4_suite.py`); (2) optional 3-seed (`t=0.25`) local `bench_v3` confirmation on `Basalt k8v4` vs `PolyStrata nvfp4` if multi-seed CI is ever wanted (Done when `--compare-bootstrap` reports 95% CI, check: `python experiments/llm-capability/bench_v3.py --compare-bootstrap ...`).
- **Open leftovers (Qwen4 / Colab):** Optional Colab custom Qwen4 quant/repack (e.g. `GSQ-RCO IQ3_XXS` + smaller Engram, STQ-Trellis, or `240E` retry per D-016/D-024) only if owner wants higher quality at `256K` and approves CU spend (`180.28` CUs remaining). Done when a Colab gate passes D-027/D-021 bars before any local download.
- **Thai OCR round** ([../thai-ocr/PLAN.md](../thai-ocr/PLAN.md) § Next round, D-028–D-032): keeping Vision (`v6_medium_det + Synth V1 ep4 (vpad4-2, min_conf=0.50)` best unified local checkpoint; `Synth V4` eliminated `100%` of decimal splits & hit `10/13` 7-Eleven pay; `Synth V4.1` spacing fix deferred for later).
- **Grounding (tool/document over training knowledge) & Kiwix/Wikipedia offline stack:** compare `--grounding-prompt` off vs on per model. If a strict prompt keeps a model grounded, research and implement a Qwen4 + Kiwix/Wikipedia offline grounding stack (`zim-mcp` + `supergateway` serving a no-pic Wikipedia ZIM for LLM tool calls, optional `kiwix-serve` maxi ZIM for human reference links, `llama-server` WebUI + strict citation prompt; [community-leads.md](community-leads.md)) or a small local doc/search MCP for the daily driver; if not, try reasoning-on and quote-the-source answers first. Separate project; don't build before the numbers.
- **LLT power preset:** retest the long tasks on a performance preset while plugged in (owner's click).
- **QLoRA a 4B** for one narrow task (OCR field extraction), only if prompting keeps failing.

## Progress
- **2026-12-09..10 (Phase 1 & 2 baseline):** Verified `llama.cpp b13099` CUDA 12.4 on RTX 3070 (`8,191 MiB`, driver `546.92`), built `bench_hw.py`, `bench_cap.py` (v2, 18 tasks), and `bench_niah.py`, and benchmarked `Qwen3.5-4B`, `Qwen3.5-9B` (up to `64K` w/ `-np 1`), `gemma-4-12b-it-IQ4_XS` (up to `32K` w/ `-np 1`, **18/18** at `budget=512`), `gemma-4-E2B`, and lossless `q12h`/`AmaFloat` builds (tables above; D-009, D-010, [lossless-formats.md](lossless-formats.md)).
- **2026-12-13 (E4B & Qwen4-35B-A3B):** Benchmarked `Nemotron-3.5-Bolt-E4B` (**17/18**) and `gemma-4-E4B` (**16/18**; [lossless-formats.md](lossless-formats.md)). Triaged 6 Reddit threads ([community-leads.md](community-leads.md)), verified `Qwen4-35B-A3B-UD-IQ2_XXS` (`-lm mmap -lzm on -ot per_layer_token_embd=CPU`, `q4_0` KV), built `bench_hard.py` v1 → v2 → v2.1 (27 tasks / 31 expanded, 216 self-test checks), tuned long prompts to `-ncmoe 24` MTP off vs short `-ncmoe 28` + `draft-mtp`, and dropped DFlash2/Swift (D-011–D-013, [hard-eval.md](hard-eval.md)).
- **2026-12-14 (Eval v2.1 & receipts):** Overnight 23-run v2.1 queue crowned `Qwen4-35B-A3B-UD-IQ2_XXS` (**26/31**, `28.0` pts) over `Gemma 4 12B` (`25/31`, `25.2`), with `MTP` `48.6` vs `35.8 tok/s` idle and Qwen4 vision `4/5` synthetic. On 57 real receipts, `Gemma 4 12B` & `Nemotron E4B` tied at **48/57** vs `Qwen4` `42/57`; sampler/reasoning tweaks failed (D-014, [hard-eval.md](hard-eval.md)).
- **2026-12-15 (Driver 621.47, tuning & Strata/pruning):** Verified `QUASAR-QAT` tie & `ik_llama.cpp` stop (D-015), driver `621.47` (`44.2 vs 37.8 tok/s`, `tools/set-main-display.ps1`), dropped `--moe-cache-mib` (`bench_speed.py`, D-017), adopted `-b/-ub 2048` (`934 → 1,780 tok/s` pp@16K, D-018), rejected Strata Compact (`14/23`, D-019) and Strata engine on `UD-IQ2_XXS` (`16/23`, D-020; deleted 34 GB), adopted 4-run D-021 scoring (`base4` mean **17.25 ± 0.5 / 23**: coding `5.5/9`, tools `7/7`, grounding `3/4`), and focused Qwen4 on coding/tools (D-022).
- **2026-12-16 (REAP50 rejection, audit, remediation & 224E):** Rejected REAP50 (`14.25 ± 1.26 / 23`, D-023), ran 3-subagent audit, built [compare.py](compare.py), patched `bench_cap.py`/`bench_hard.py`/`bench_speed.py`, annotated D-015/D-018/D-020/D-023 caveats, and ruled out `per_layer_token_embd.weight` `IQ3_XXS`/`Q3_K` re-quant (`ncols 128 % 256 != 0`). Locally sliced `UD-IQ2_XXS` shard 1 to `224E` (`11.88 → 10.65 GB`, 911/911 tensors byte-verified, `blk.40` MTP sliced via `--nextn`), evaluated via 4-run D-021 `bench_hard.py` + `bench_speed.py` + 2 `pro` adversarial audits → rejected in D-024 (`17.25` vs re-scored `base4` `17.75 / 23`, `coding + tools` `11.25` vs `12.50/16`); broader-calibration / `240E` retry left open.
- **2026-12-23 (Audit remediation + PolyStrata & Basalt-Ampere Qwen4 engine benchmarks, D-025):** Fixed 11 harness/tool/OCR scripts (verified 232 `bench_hard`, 47 `bench_vision`, `compare`, and 81 unit tests; committed `d28e857`). Benchmarked `PolyStrata v0.2.20-poly.16` (`--kv nvfp4`, MTP-8: **`99.8–100.0 tok/s`** speed probe, **`138.0 tok/s`** `bench_hard`, `17.25 ± 1.71 / 23`, greedy `19/23`; `--kv q4_0` `15.75/23`) and `Basalt-Ampere v0.10.0-ampere.1` (converted `22.45 GiB` `qwen4.basalt`, `--kv k8v4`, `--spec 0`: **`18.00 ± 1.41 / 23`** short, **`8/8`** long `16K/28K` in `113.2 s` at `72.9 tok/s`, **`2,249–2,455 tok/s`** `pp@16K`, `9.3 MB/100tok` NVMe reads) → adopted both over `llama.cpp b13099` for text Qwen4 (D-025).
- **2026-12-23..24 (DFlash-2, Glimmer 1.5 & `b13636 --moe-cache-fit`, D-026):** Spliced DFlash-2 into `qwen4.basalt` (`--spec 8 --ram-reserve-mib 1024`): `105.8/109.0 tok/s` speed probe, **`8/8`** long `16K/28K` in `103.5 s` at `116.2 tok/s`, greedy `18/23`, but 8-seed `bench_hard` averaged **`16.50 ± 1.51 / 23`** (`18.59` pts, `142.0 tok/s`, `83.1 MB/100tok`) → kept optional for greedy/long only. Rejected `Muse Glimmer 1.5` (30B dense: `7.1–8.7 tok/s` `IQ2_XXS`, `4.0` `IQ3_XXS`, `~3.85` vision) and `llama.cpp b13636 --moe-cache-fit` (`26.9–39.7 tok/s`, `51–58 GB` 16K prefill NVMe thrash).
- **2026-12-24 (v3 eval suite & Colab 2-stage funnel, D-027):** Built `bench_v3.py`, `v3_tasks_{coding,agent,research,tools}.py`, `colab_bench_v3.{py,ipynb}`, and `test_v3_harness.py` (45 tasks, 225/225 `--self-test`, 14/14 unit tests). Screened 10 candidates on Colab L4 (`~14.1` CUs, VM deleted): Stage 1 greedy top 3 were `gemma4_26b_q3km` (`36/45`, `14/20` coding), `gemma4_26b_iq4xs` (`35/45`), and baseline `qwen4_iq2xxs` (`34/45`, `0` trunc, `9/10` tools), while `groot_q4km` (`32`), `qwen4_gsq_iq2s` (`31`), `gemma4_26b_q2kxl` (`31`), `tiel_iq3xxs` (`30`), `qwen4_iq2xs` (`30`), `groot_iq3xs` (`29`), and `inkling2_iq3xxs` (`26`, ignored `--reasoning off`, `18` trunc) trailed. In Stage 2 (3 sampled seeds `t=0.25`), `gemma4_26b_q3km` tied overall (`34.33` vs `33.67/45`, `+1.48 pp [-8.89, +11.85]`, `p=0.758`, `pass^3 30/45` both) and dropped on multi-turn agent coding (`0/5` `pass^3` vs `2/5`) and tools (`7.33` vs `9.00/10`) → kept `Qwen4 UD-IQ2_XXS` daily driver (`gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` later downloaded for local speed check).
- **2026-12-28 (`64K → 128K → 256K` real filled context ladder, D-033):** Ran 27 detached runs (`64,503` / `130,145` / `260,101` tokens, dual passkeys @ 25% & 75% + 256-tok summary, Edge closed, `0 MiB` idle VRAM, driver `621.47`). All three engines hit **`2/2` exact recall at `256K`**: **`Basalt-Ampere v0.11.0-ampere.4`** (`--kv nvfp4 --ram-reserve-mib 1024 --resident-budget-gib 2`: **`2,958 tok/s` pp**, **`59.0 tok/s` tg**, `92.9 s` wall, `6,883 MiB` VRAM, **`53.4 MB/100t`** decDisk; `128K nvfp4`: **`3,060 pp / 60.2 tg`** in `47.2 s`), **`PolyStrata v0.2.20-poly.18`** (`64K nvfp4`: **`81.3 tg`**, `6.6 GB` pfDisk; `128K`/`256K` `--kv-block-cache 4096`: `1,977 pp / 66.1 tg` and `1,940 pp / 55.4 tg`, `13.7`/`42.8 GB` pfDisk), and **`strata-relic v0.1.0`** (after fixing CUDA `layer-major` prefill crash with `STRATA_PREFILL_LAYER_MAJOR=0`: `1,431–1,559 pp / 47.5–48.6 tg`, **`2.9–4.3 GB`** pfDisk). Rejected BasinKV (`2.5–4.1×` slower prefill) and PolyStrata `--stage-ring`/`--draft-head-q4`/`--draft-screen`/`--cold-q2-lut` (all regressed @ 64K).
- **2026-12-28 (Local `bench_v3` `nvfp4` parity & `Gemma 4 26B-A4B` benchmark, D-034):** Ran 8 detached local runs (`ctx=32768`, `t=0, seed=42`, Edge closed, `0 MiB` idle VRAM, `compare.py` + failing-output/log audited). On `Qwen4 UD-IQ2_XXS`, **`Basalt-Ampere v0.11 --kv k8v4`** matched Colab `q8_0` at **`34/45`** (`11/20` coding, `15/15` research, `8/10` tools, `79.8 tok/s`, `514.8 s`, `0` trunc), while **`Basalt --kv nvfp4`** (`31/45`, `8/20` coding, `82.2 tok/s`) and **`PolyStrata poly.18 --kv nvfp4`** (`32/45`, `8/20` coding with `4/5` agent, `9/10` tools, **`129.8 tok/s`**, `369.5 s`) both dropped single-shot coding (`0/6` `vc_*`) while preserving `15/15` research & `8–9/10` tools. On **`gemma-4-26B-A4B-it-UD-Q3_K_M.gguf`** (`Basalt` is BF16-only), **`PolyStrata poly.18 --kv int8 --ram-experts-mib 4096 --no-draft`** ran **~3× faster** than `llama.cpp b13099` (`69.0 / 59.6 tok/s`, `1,834` pp@16K, `9.1 MB/100t`, `1,999 MB` minRAM vs `21.7–23.8 tok/s` and `17–51 MB` minRAM) and hit **`33/45`** on local `bench_v3` at **`76.6 tok/s`** (`1,096 s`, **`3/6` `vc_*`**, `15/15` research, `7/10` tools, `4` truncs).
