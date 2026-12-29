# LLM Capability — Phase 1 & Phase 2 Baseline (2026-12-09..10)
Status: Historical (2026-12-09..10 llama.cpp b13099 / driver 546.92 baseline archived from PLAN.md; Qwen3.5-4B removed), checked 2026-12-29

Historical Phase 1 (hardware ceiling, offload cliff, NIAH, `llama-perplexity` KV check) and Phase 2 (`bench_cap.py` v2, 18 tasks) baseline measurements archived verbatim from [PLAN.md](PLAN.md) (`llama.cpp b13099` CUDA 12.4 on RTX 3070 Laptop 8 GB VRAM, driver `546.92`).

## Phase 1 — Hardware ceiling setup
Measure a `Q4_K_M` size ladder (`models/gguf/`):
1. `unsloth/Qwen3.5-4B-GGUF` → `Qwen3.5-4B-Q4_K_M.gguf` (2.55 GB) — fast baseline, fits comfortably in VRAM with long context.
2. `unsloth/Qwen3.5-9B-GGUF` → `Qwen3.5-9B-Q4_K_M.gguf` (5.29 GB) — 8 GB VRAM sweet-spot candidate.
3. `unsloth/Qwen3-14B-GGUF` → `Qwen3-14B-Q4_K_M.gguf` (8.38 GB) — exceeds 8 GB VRAM; measures the partial CPU-offload cliff.

Measurements via `bench_hw.py` (`llama-bench.exe` + `nvidia-smi` polling):
- Prompt eval (`pp512`, `pp2048`) and token generation (`tg128`) tok/s, 3 runs each.
- Context-depth scaling (`-d 0,2048,4096,8192`) with Flash Attention (`-fa 1`).
- Baseline and peak VRAM (MiB) via `nvidia-smi`.
- Partial-offload `-ngl` sweep on 14B (and 9B if tight at 8K context).

## Phase 2 — Capability suite setup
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
