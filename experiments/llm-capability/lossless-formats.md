# Lossless BF16 / KV-Cache Format Evaluation

Status: Historical (lossless formats paused 2026-12-10; E4B/Qwen4 baselines superseded by hard-eval.md and D-025; staged `models/amaf/`, Swift, and drafter weights cleaned up), checked 2026-12-29

Follow-up inside [llm-capability](PLAN.md) testing whether lossless BF16 weight compression (`q12h`/`Q11B` and `AmaFloat`) or lossless KV-cache compression (`Q12KV`, `--kvz`) improves VRAM fit or speed on the 8 GB RTX 3070 Laptop GPU (`sm_86`, driver `546.92`).

## Local Toolchain (Gitignored Builds)
- **CUDA Toolkit `12.4.1`:** `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe` (`V12.4.131`), installed toolkit-only so driver `546.92` (CUDA `12.3`) stayed untouched.
- **Vulkan SDK `1.4.363.1`:** `C:\VulkanSDK\1.4.363.1\Bin\glslc.exe` (`shaderc v2026.4`).

## 1. `wcarsond/q12h` (`bin/q12h-src/`)
- **Build:** `ggml-org/llama.cpp` (`6050b467c07a95c7b87debd4ddac2f8ba8d9b807`) patched with `0001..0015`, built with `-DGGML_VULKAN=ON -DLLAMA_USE_PREBUILT_UI=OFF` into `bin/q12h-src/build/bin/Release/`.
  - Devices (`--list-devices`): `Vulkan0` = RTX 3070 Laptop GPU (`8033 MiB`), `Vulkan1` = AMD Radeon Graphics (`8034 MiB`).
- **Verified `Q12KV` (`-dev Vulkan0 -fa on -ngl 99`, 2026-12-10):**
  - `Qwen3.5-4B-Q4_K_M.gguf` WikiText-2 PPL (`-c 512 --chunks 32`): `-ctk q12kv -ctv q12kv` = `8.2366 ± 0.24310` (`16.4 s`) vs `-ctk f16 -ctv f16` = `8.2311 ± 0.24287` (`23.2 s`). Vulkan `llama-bench` (`f16` KV, `0/4096/8192`): `pp512` `2105.80` / `1841.06` / `1607.94`, `tg128` `75.47` / `76.79` / `71.24` tok/s (`llama-bench.exe` rejects `-ctk q12kv` because only `common/arg.cpp` was patched).
  - `Qwen3.5-9B-UD-Q4_K_XL.gguf` WikiText-2 PPL (`-c 512 --chunks 32`): `-ctk q12kv -ctv q12kv` = `7.0637 ± 0.19817` (`22.2 s`, [ppl log](out/ppl_vk_Qwen3.5-9B-UD-Q4_K_XL_kvq12kv.log)) vs `-ctk f16 -ctv f16` = `7.0650 ± 0.19823` (`27.8 s`, [ppl log](out/ppl_vk_Qwen3.5-9B-UD-Q4_K_XL_kvf16.log)).
  - `Qwen3.5-9B-UD-Q4_K_XL.gguf` 32K NIAH (`--ctx 32768 --np 1 -ctk q12kv -ctv q12kv`): **9/9 PASS** (`203.1 s`, `838.9–1130.3 tok/s` pp, `30.7–39.2 tok/s` tg after first-probe shader warmup; [niah_Qwen3.5-9B-UD-Q4_K_XL_vk_kvq12kv_np1.json](out/niah_Qwen3.5-9B-UD-Q4_K_XL_vk_kvq12kv_np1.json)).
  - `gemma-4-12b-it-IQ4_XS.gguf` WikiText-2 PPL (`-c 512 --chunks 32`): `-ctk q12kv -ctv q12kv` = `257.3405 ± 15.68402` (`61.4 s`, [ppl log](out/ppl_vk_gemma-4-12b-it-IQ4_XS_kvq12kv.log)) vs `-ctk f16 -ctv f16` = `269.4547 ± 16.50630` (`46.6 s`, [ppl log](out/ppl_vk_gemma-4-12b-it-IQ4_XS_kvf16.log)).
  - `gemma-4-12b-it-IQ4_XS.gguf` 32K NIAH (`--ctx 32768 --np 1 -ctk q12kv -ctv q12kv`): **9/9 PASS** (`449.4 s`, `361.4–472.2 tok/s` pp, `7.8–8.3 tok/s` tg; [niah_gemma-4-12b-it-IQ4_XS_vk_kvq12kv_np1.json](out/niah_gemma-4-12b-it-IQ4_XS_vk_kvq12kv_np1.json)).
- **Vulkan vs CUDA `llama-bench` (`-dev Vulkan0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`, 2026-12-10):**
  - `Qwen3.5-9B-UD-Q4_K_XL.gguf` (`7,296 MiB` peak VRAM, `154.0 s`, [json](out/Qwen3.5-9B-UD-Q4_K_XL_vk_ngl99_kvq8_0.json)): `pp512` `1246.46 / 1008.79 / 853.30 / 643.20`, `pp2048` `1257.97 / 1015.90 / 848.70 / 643.65`, `tg128` `47.58 / 44.90 / 42.98 / 38.95` tok/s across `0/8192/16384/32768` depth (vs CUDA `b13099`: `1370.7–2122.2` pp, `43.08–57.43` tg).
  - `gemma-4-12b-it-IQ4_XS.gguf` (`6,824 MiB` peak VRAM, `241.8 s`, [json](out/gemma-4-12b-it-IQ4_XS_vk_ngl99_kvq8_0.json)): `pp512` `519.55 / 435.15 / 408.16`, `pp2048` `495.67 / 435.45 / 396.82`, `tg128` `9.11 / 9.02 / 8.91` tok/s across `0/4096/8192` depth (vs CUDA `b13099`: `558.6–1026.0` pp, `42.85–46.98` tg). Vulkan `IQ4_XS` token generation is ~5× slower than CUDA even without VRAM spill (`6,824 MiB`), so keep `gemma-4-12b-it-IQ4_XS` on CUDA.
- **Packer pre-flight:** [pack_lossless_bf16.py](../../bin/q12h-src/q12h/tools/pack_lossless_bf16.py) verified with `numpy 2.5.1` + `ggml-base.dll` (`q11b` block `256` / `372` B, `q12h` block `256` / `412` B).
- **Verified `Q11B` / `Q12H` lossless BF16 weights (`Qwen3.5-4B-BF16.gguf` → `Qwen3.5-4B-Lossless-Q12H-Q11B.gguf`, 2026-12-10):**
  - **Pack:** `8,424,393,632` B (`7.85 GiB`) → `6,729,468,832` B (`6.27 GiB`), saving `1.58 GiB` (`-20.1%`) across `4,204,789,760` weights (`Q11B=32`, `Q12H=217`, `BF16_fallback=0`) with **0 bit diffs** in `54.7 s` ([pack log](out/pack_Qwen3.5-4B-Lossless-Q12H-Q11B.log)).
  - **Vulkan `llama-bench` (`-dev Vulkan0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`, [json](out/Qwen3.5-4B-Lossless-Q12H-Q11B_vk_ngl99_kvq8_0.json)):** Baseline `1,071 MiB`, peak `7,216 MiB` VRAM (`+6,145 MiB` delta, fits in 8 GB VRAM without WDDM spill), elapsed `193.5 s`. Throughput across `0/4096/8192` depth: `pp512` `1154.11 / 1128.00 / 1045.50`, `pp2048` `1280.20 / 1171.99 / 1039.27`, `tg128` `9.20 / 9.02 / 9.07` tok/s (vs `Qwen3.5-4B-Q4_K_M` on Vulkan `71.2–76.8` tok/s tg / CUDA `93.4–98.1` tok/s tg).
  - **Vulkan `llama-perplexity` constraint:** At `-ngl 99` (both default `batch_size=2048, n_seq=4` and `-b 512 -ub 512`), `llama-perplexity.exe` hit `ErrorOutOfDeviceMemory` trying to allocate a `1,271,398,400` B (`1.18 GiB`) logits/compute buffer for `vocab=248,320` on top of the `6.27 GiB` weights; partial offload (`-ngl 28 -b 512 -ub 512`) initialized cleanly without OOM, then thrashed on the 15.2 GB host pagefile (~6.7 GB RAM working set) and was cancelled after ~23 min.
  - **Vulkan `mul_mat_vec.comp` `get_dm` bug & local fix (2026-12-10):** Pre-fix `bench_cap.py` on `Qwen3.5-4B-Lossless-Q12H-Q11B.gguf` (`Vulkan0`, `q12kv`) scored `0/18` (`avg_gen = 9.11 tok/s`, `2062.3 s`, degenerate `GGGG...` loops; [json](out/cap_Qwen3.5-4B-Lossless-Q12H-Q11B_rea-off.json)) because `0014-q12kv-flash-attn-and-numcols-hoist.patch` omitted `get_dm(ib, a_offset).x` for `DATA_A_Q12H` shift-offset blocks in `mul_mat_vec.comp` (upstream `wcarsond/q12h` at `5874a3a` has no fix yet; `-ngl 0` CPU answered `'2 + 2 equals 4.'`). Patched `mul_mat_vec.comp` locally and rebuilt `llama-server`/`llama-bench`: both `-ctk q8_0` and `-ctk q12kv` on `Vulkan0` now return `'2 + 2 equals 4.'` (`finish_reason=stop`).
  - **Post-fix Vulkan `bench_cap.py` (`-dev Vulkan0 -ngl 99 -np 1 -b 512 -ub 512 -ctk q12kv -ctv q12kv --reasoning off`, [json](out/cap_Qwen3.5-4B-Lossless-Q12H-Q11B_vk_fixed_rea-off.json)):** **13/18 PASS** (`coding 3/5`, `json_tools 3/5`, `reasoning 4/4`, `thai 3/4`), `avg_gen = 8.59 tok/s`, `wall = 399.1 s`, `chars/tok: th=4.367, en=5.942` (misses: `code_write_py`, `code_parse_cron`, `tool_multiturn` turn 2, `tool_missing_arg`, `thai_exam_logic`).

## 2. `AmaLS367/AmaFloat` (`bin/amafloat-src/`)
- **Local Windows patches (gitignored checkout):**
  1. `crates/amafloat-engine/src/loader.rs`: replaced Unix-only `std::os::unix::fs::FileExt::read_exact_at` with portable `std::io::{Read, Seek, SeekFrom}`.
  2. `crates/amafloat-engine/build.rs`: rewrites `nvcc 12.4` PTX `.version 8.4` → `.version 8.3` so driver `546.92` (CUDA `12.3`) can JIT it without `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
- **Build & runtime:** Built release binaries (`amafloat.exe`, `amafloat-run.exe`, `amafloat-serve.exe`, `gemv-bench.exe`, `gpu-bench.exe`, `qwen4-check.exe`) with `CUDARC_CUDA_VERSION=12040`, `CUDA_COMPUTE_CAP=86`, `AMAF_PTX_ARCH=75`, MSVC 2022, and Vulkan SDK `glslc.exe`. `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin` must be on `PATH` at runtime.
- **Verified microbenchmarks (2026-12-10):**
  - `gemv-bench.exe` (CUDA on RTX 3070 Laptop GPU): `512 MiB` read peaked at `417.3 GB/s`; `248320×1024` CUDA graph reached `399.5 GB/s`.
  - `gpu-bench.exe list` (Vulkan): `0: NVIDIA GeForce RTX 3070 Laptop GPU`, `1: AMD Radeon(TM) Graphics` (full kernel timing requires a local `.safetensors` directory via `--model`).
- **Verified `gemma-4-E2B-it-AmaFloat` (`amafloat-run.exe`, `model.amaf` `6.40 GiB`, 2026-12-10):**
  - `--hz` (`--ctx 4096`, `--max-tokens 128 --ignore-eos`): `2,988.1 MiB` GEMV weights + `72.0 MiB` KV cache in VRAM, `4,827 MiB` peak VRAM (`nvidia-smi`), **`80.22 tok/s`** decode (`12.465 ms/tok`), `125.8 tok/s` prefill.
  - `--hz --kvz` (`--ctx 4096`, `--max-tokens 128 --ignore-eos`): `2,988.1 MiB` GEMV weights + `57.4 MiB` KVZ (`0.00 MiB` overflow), `4,758 MiB` peak VRAM (`nvidia-smi`), **`70.91 tok/s`** decode (`14.103 ms/tok`), `119.5 tok/s` prefill; at `--ctx 8192`, KVZ = `112.5 MiB` (`4,873 MiB` peak VRAM, `3,167 MiB` free).
  - Note: `amafloat-run.exe --chat` only supports ChatML/Llama 3 templates (`unknown chat format` on Gemma 4); use raw prompts in `amafloat-run.exe` or Jinja templates in `amafloat-serve.exe`.
- **Verified `gemma-4-E2B-it-AmaFloat` (`amafloat-serve.exe`, 2026-12-10):**
  - `bench_cap.py --skip-tools` (`--hz --ctx 8192`, [json](out/cap_gemma-4-E2B-it-AmaFloat_hz_rea-off.json), [log](out/amafloat_serve_e2b_hz_8k.log)): **12/14 PASS** (`coding 4/5`, `json_tools 1/1`, `reasoning 4/4`, `thai 3/4`), `avg_gen = 73.4 tok/s`, `wall = 85.2 s` (misses: `code_parse_cron`, `thai_en_mixed` emitted `thai=0`). Server logged `1,232.7–2,353.0 tok/s` prefill and `71.5–83.0 tok/s` decode.
  - `bench_niah.py` (`--hz --kvz --ctx 32768`, [json](out/niah_gemma-4-E2B-it-AmaFloat_hz_kvz_32k.json), [log](out/amafloat_serve_e2b_hz_kvz_32k.log)): **9/9 PASS** (`88.6 s` wall), `443.3 MiB` KVZ cache (`5,376 MiB` VRAM used, `2,656 MiB` free), `1,081.0–2,189.3 tok/s` prefill and `50.6–67.3 tok/s` decode across `5,131` / `10,327` / `19,829` actual prompt tokens (`--lengths 8192,16384,31500` fell back to `len(text)//4` because `amafloat-serve.exe` has no `/tokenize` route).
  - `bench_niah.py` true-31.5K (`--hz --kvz --ctx 32768 --chars-per-tok 6.35`, [json](out/niah_gemma-4-E2B-it-AmaFloat_hz_kvz_true32k.json), [log](out/amafloat_serve_e2b_hz_kvz_true32k.log)): **9/9 PASS** (`177.5 s` wall) across `8,122–8,124` (`1,783.3–1,871.6 tok/s` pp, `61.8–65.4 tok/s` tg), `16,312` (`1,258.2–1,262.0 tok/s` pp, `55.2–56.0 tok/s` tg), and `31,432` actual prompt tokens (`791.0–793.3 tok/s` pp, `45.6–47.8 tok/s` tg).
- **Staged model files (later cleaned up; `models/amaf/` now empty):** `models/amaf/gemma-4-E2B-it-AmaFloat/` held `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, and `README.md`.
- **Apples-to-apples baseline: `gemma-4-E2B-it-Q4_K_M.gguf` (`2.89 GiB`, CUDA `b13099`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, 2026-12-10):**
  - `bench_hw.py` (`0/4096/8192/16384/32768`, [json](out/gemma-4-E2B-it-Q4_K_M_ngl99_kvq8_0.json)): baseline `1,414 MiB`, peak **`3,789 MiB`** VRAM (`+2,375 MiB` delta, `46.1 s`). `pp512`: `12,482.91 / 7,243.46 / 5,133.39 / 3,313.75 / 1,933.08` tok/s; `pp2048`: `11,957.29 / 7,288.39 / 5,272.61 / 3,400.01 / 1,943.66` tok/s; `tg128`: `133.42 / 124.18 / 116.96 / 105.03 / 88.41` tok/s.
  - `bench_cap.py` (`--ctx 8192 --np 1 --batch 512 --reasoning off`, [json](out/cap_gemma-4-E2B-it-Q4_K_M_rea-off.json)): **17/18 PASS** (`13/14` non-tool vs `12/14` on `AmaFloat`; `coding 4/5`, `json_tools 5/5`, `reasoning 4/4`, `thai 4/4`), `avg_gen = 120.67 tok/s`, `wall = 52.4 s`, `chars/tok: th=3.111, en=5.874` (only miss: `code_parse_cron`).
  - `bench_niah.py` (`--ctx 32768 --np 1 --batch 512`, [json](out/niah_gemma-4-E2B-it-Q4_K_M_kvq8_0_np1_32k.json)): **9/9 PASS** (`43.7 s` wall) across `8,122–8,124` (`6,171.0–7,458.5 tok/s` pp), `16,364` (`5,305.0–5,417.0 tok/s` pp), and `31,484` tokens (`3,525.3–3,536.8 tok/s` pp).
  - **Takeaway vs `AmaFloat` (`model.amaf` `6.40 GiB`):** `Q4_K_M` uses `~1.0–1.6 GiB` less peak VRAM (`3,789` vs `4,827–5,376 MiB`), decodes `~1.6×` faster (`120.7` vs `73.4 tok/s`), prefills `~4.5×` faster at `31.5K` (`3,525–3,537` vs `791–793 tok/s`), supports full tool calling (`5/5`), and scores higher (`13/14` vs `12/14` non-tool).

- **E4B pair on CUDA `b13099` (same flags as the E2B baseline: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, `--np 1 --batch 512`, `reasoning off`, 2026-12-13):**

  | | `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL` (`4.71 GiB`) | `gemma-4-E4B-it-Q4_K_M` (`4.64 GiB`) |
  |---|---|---|
  | `bench_cap.py` v2 | **17/18** (`coding 4/5`, tools `5/5`, reasoning `4/4`, Thai `4/4`; miss `code_parse_cron`), `68.6 tok/s` avg, `73.6 s` | 16/18 (`coding 4/5`, Thai `3/4`; misses `code_parse_cron`, `thai_en_mixed` answered with no Thai), `63.6 tok/s` avg, `84.4 s` |
  | `bench_hw.py` `tg128` @ `0/4K/8K/16K/32K` | `77.9 / 71.4 / 67.0 / 58.8 / 49.2` | `67.6 / 62.8 / 59.4 / 53.6 / 45.0` |
  | `bench_hw.py` `pp512` @ same depths | `5,437 / 3,923 / 3,086 / 2,213 / 1,384` | `5,405 / 3,652 / 2,632 / 1,921 / 1,236` |
  | Peak VRAM (`bench_hw.py`, `32K` depth) | `5,889 MiB` | `5,451 MiB` |
  | `bench_niah.py` `32K` | 9/9 (`1,977–3,670 tok/s` pp) | 9/9 (`1,957–3,267 tok/s` pp) |

  JSON: `out/<model>_ngl99_kvq8_0.json`, `out/cap_<model>_rea-off.json`, `out/niah_<model>_kvq8_0_np1_32k.json`.
  **Takeaway:** Bolt E4B edges Gemma 4 E4B on score (`17` vs `16`) and speed (`~8–15%`) for `~440 MiB` more VRAM. Bolt matches `Qwen3.5-9B` / beats it on score (`17` vs `16/18`) at higher speed; `gemma-4-E2B-it-Q4_K_M` ties it on score (`17/18`) at `~1.75×` the speed and `~2.1 GB` less VRAM, so E2B stays the fast pick.

- **`Qwen4-35B-A3B-UD-IQ2_XXS` fit probe (upstream `b13099` CUDA, 2026-12-13):** `llama-bench` at depth `0`, `-fa on -ctk q4_0 -ctv q4_0 -lm mmap -lzm on -ot per_layer_token_embd=CPU`, desktop apps moved to the iGPU (`llm-gpu-mode.ps1 on`, baseline `814–861 MiB`). It runs: the n-gram shard streams lazily from NVMe.

  | `-ncmoe` (expert layers on CPU) | `pp512` | `pp2048` | `tg128` | Peak VRAM |
  |---:|---:|---:|---:|---:|
  | 40 (all) | 167.8 | 522.9 | 27.2 | 3,551 MiB |
  | 30 | 265.2 | 665.5 | 33.6 | 6,211 MiB |
  | 22 | 324.6 | 770.9 | **40.8** | 7,639 MiB |

  JSON: `out/qwen4-iq2xxs_probe_ncmoe{40,30,22}.json`. `ncmoe 22` leaves ~550 MiB, too little for long-context KV; next is a depth sweep (`4K/16K/32K`) at `ncmoe 24–28` to find the best fit, then `--spec-type draft-mtp`. `pp512` stddev is large (cold mmap pages on the first run).

- **Depth sweep (same flags, 2026-12-13, run back to back in the order 28 → 26 → 24):** `tg128` / `pp2048` tok/s by depth.

  | `-ncmoe` | tg @0 | tg @4K | tg @16K | tg @32K | pp2048 @32K | Peak VRAM |
  |---:|---:|---:|---:|---:|---:|---:|
  | 28 | **36.9** | **35.2** | **30.8** | **27.1** | 766 | 6,717 MiB |
  | 26 | 30.4 | 29.9 | 28.3 | 26.1 | 743 | 7,171 MiB |
  | 24 | 32.0 | 31.5 | 29.9 | 25.5 | 743 | 7,621 MiB |

  JSON: `out/qwen4-iq2xxs_sweep_ncmoe{28,26,24}.json`. Not monotonic in `-ncmoe` (more experts on GPU should be faster, and the depth-0 probe got 40.8 at 22), so run order / heat probably matters: the laptop GPU was at 72 °C right after. Until an interleaved repeat says otherwise, **`ncmoe 28`** is the working choice: fastest here and ~1.4 GB VRAM headroom at 32K (later: short prompts stay at 28 + MTP, long prompts moved to 24, D-013). At 32K it decodes slower than Gemma 4 12B IQ4_XS (33.5–38.4) and Qwen3.5-9B (43.1), so Qwen4 has to win on quality (hard eval, [hard-eval.md](hard-eval.md)).

## Downloads & benchmark status
- **Verified & benchmarked:** `#7` `gemma-4-E2B-it-Q4_K_M.gguf` (`2.89 GiB`); `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` & `gemma-4-E4B-it-Q4_K_M.gguf` (2026-12-13, above).
- **Benchmarked 2026-12-13:** `Qwen4-35B-A3B-UD-IQ2_XXS` (`11.06 GiB` + `10.73 GiB`) — probe and depth sweep above, hard eval in [hard-eval.md](hard-eval.md). Flags: `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -ncmoe 28 -ctk q4_0 -ctv q4_0` (long prompts `-ncmoe 24`, D-013), after `tools/llm-gpu-mode.ps1 on` and closing heavy apps.
- **Downloaded, verified (SHA-256) in `fetchbox` (2026-12-13); Swift and the drafter since benchmarked (D-013, D-014, D-041) and deleted from disk:**
  - `Swift-Qwen4-35B-A3B-IQ2_XXS` (`models/gguf/Swift-Qwen4-35B-A3B-IQ2_XXS/`, deleted after D-013/D-014; re-tested & rejected on `bench_v3` in D-041; part 2 was a hardlink to the identical Unsloth n-gram shard).
  - `sagittarius-a` DFlash2 drafter `models/gguf/drafters/Qwen4-35B-A3B-DFlash2-MXFP4.gguf` (`211 MiB`, deleted after D-013).
  - Strata `0.2.30` installer + `strata-q4-lite-0.1.79` CUDA 12 engine (`bin/strata/`, later installed, tested & rejected in D-019/D-020).
- **Downloaded (queued in `fetchbox` 2026-12-13; on disk 2026-12-15):** `#16` Strata `Qwen4-35B-A3B-Compact.strata` (11.49 GB) and `#17` `Qwen4-35B-A3B-PLE-Q4.gguf` (11.52 GB; a different file from Unsloth's table shard, so no hardlink) into `models/strata/`, from `strata-engine/Qwen4-35B-A3B-Strata` (both tested and deleted after D-019/D-020); `#18` Unsloth `mmproj-F16.gguf` (899 MB, vision for Qwen4) into `models/gguf/Qwen4-35B-A3B-UD-IQ2_XXS/` (used for the Qwen4 vision runs, [hard-eval.md](hard-eval.md)).
- Test queue and engine options: [community-leads.md](community-leads.md).
