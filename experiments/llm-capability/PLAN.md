# LLM Capability: how capable is this laptop for running local LLMs?

Started 2026-12-09 (D-009). Finance-app experiments (`categorise`, `thai-ocr` follow-ups) are paused.

## The question
How capable is this laptop for running local LLMs — first the **hardware ceiling** (model size, quantization, context length, tok/s, VRAM, and the CPU-offload cliff), then **capability** on the models that fit comfortably (coding & debugging, structured JSON & tool calling, general reasoning, and Thai / Thai-English)?

## Hardware & network snapshot (2026-12-09)
- **Laptop:** Lenovo 82RD, AMD Ryzen 7 6800H (8C/16T), **15.2 GB RAM**, Windows 11 Home.
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU, **8,192 MiB VRAM** (~6,344 MiB free with desktop apps open), driver `546.92` (CUDA `12.3`).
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

## Done means
- A Phase 1 hardware ceiling table (model × quant × `-ngl` × context depth × `pp`/`tg` tok/s × peak VRAM).
- A Phase 2 capability scorecard across the passing models.
- A concrete recommendation of which model(s) and settings to use as a daily driver on this laptop.

## Progress
- 2026-12-09: Plan written; `llama.cpp b13099` (CUDA 12.4) verified on RTX 3070 Laptop GPU (`8,191 MiB` total, driver `546.92`).
- 2026-12-09: `Qwen3.5-4B-Q4_K_M.gguf` (`2.55 GB`) downloaded and benchmarked (`out/Qwen3.5-4B-Q4_K_M_ngl99.json`): `93.4–98.1` tok/s generation and `3,290–3,725` tok/s prompt eval across `0–8192` depth, peak `4,976 MiB` VRAM. Next: `Qwen3.5-9B-Q4_K_M.gguf` (`5.29 GB`).
