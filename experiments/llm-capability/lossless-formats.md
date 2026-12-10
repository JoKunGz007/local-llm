# Lossless BF16 / KV-Cache Format Evaluation

Status: in progress, checked 2026-12-10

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
- **Packer pre-flight:** [pack_lossless_bf16.py](../../bin/q12h-src/q12h/tools/pack_lossless_bf16.py) verified with `numpy 2.5.1` + `ggml-base.dll` (`q11b` block `256` / `372` B, `q12h` block `256` / `412` B).

## 2. `AmaLS367/AmaFloat` (`bin/amafloat-src/`)
- **Local Windows patches (gitignored checkout):**
  1. `crates/amafloat-engine/src/loader.rs`: replaced Unix-only `std::os::unix::fs::FileExt::read_exact_at` with portable `std::io::{Read, Seek, SeekFrom}`.
  2. `crates/amafloat-engine/build.rs`: rewrites `nvcc 12.4` PTX `.version 8.4` → `.version 8.3` so driver `546.92` (CUDA `12.3`) can JIT it without `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
- **Build & runtime:** Built release binaries (`amafloat.exe`, `amafloat-run.exe`, `amafloat-serve.exe`, `gemv-bench.exe`, `gpu-bench.exe`, `qwen4-check.exe`) with `CUDARC_CUDA_VERSION=12040`, `CUDA_COMPUTE_CAP=86`, `AMAF_PTX_ARCH=75`, MSVC 2022, and Vulkan SDK `glslc.exe`. `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin` must be on `PATH` at runtime.
- **Verified microbenchmarks (2026-12-10):**
  - `gemv-bench.exe` (CUDA on RTX 3070 Laptop GPU): `512 MiB` read peaked at `417.3 GB/s`; `248320×1024` CUDA graph reached `399.5 GB/s`.
  - `gpu-bench.exe list` (Vulkan): `0: NVIDIA GeForce RTX 3070 Laptop GPU`, `1: AMD Radeon(TM) Graphics` (full kernel timing requires a local `.safetensors` directory via `--model`).
- **Staged model files:** `models/amaf/gemma-4-E2B-it-AmaFloat/` holds `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, and `README.md`.

## Pending Downloads & Next Benchmarks
1. **`Qwen3.5-4B-BF16.gguf` (`7.85 GiB`, `fetchbox` #5):** Once verified, pack via `pack_lossless_bf16.py` into `Q11B`/`Q12H` and benchmark speed/VRAM/PPL/capability vs `Qwen3.5-4B-Q4_K_M.gguf` (`14/18`, `8.2396` PPL, `93–98 tok/s` CUDA / `71–77 tok/s` Vulkan).
2. **`gemma-4-E2B-it-AmaFloat/model.amaf` (`6.40 GiB`, `fetchbox` #6):** Once verified, benchmark `amafloat-run.exe` / `amafloat-serve.exe` (`--hz`, `--kvz`) with [bench_cap.py](bench_cap.py) `--base-url` and [bench_niah.py](bench_niah.py) `--base-url`.
