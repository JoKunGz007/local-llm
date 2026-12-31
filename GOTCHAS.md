# Gotchas

Repeatable traps on this machine and in this repo. Symptom / cause / avoidance / check.

## Large downloads stall; Paddle's GPU host doesn't resolve
- **Symptom:** `pip install` of CUDA PyTorch sits for hours with `ConnectionResetError 10054` and resumes;
  Paddle GPU install loops on `Failed to resolve 'paddle-whl.cdn.bcebos.com'`.
- **Cause:** the connection gives ~280 KB/s and drops long transfers; the local resolver (`127.0.2.2`)
  doesn't resolve Paddle's CDN. Measured 2026-09-30.
- **Avoid:** prefer CPU wheels from PyPI / `download.pytorch.org/whl/cpu` for accuracy work (D-004). For a GPU
  wheel, download it with a resumable `curl -C -` into `.venv/wheels/` and `pip install` the file.
- **Check:** `curl -s -o /dev/null -m 15 -w "%{speed_download}\n" <wheel url>`; `nslookup <host>`.

## pip logs look frozen while downloading
- **Symptom:** `logs/install_*.log` doesn't change for many minutes.
- **Cause:** with output redirected, pip prints no progress bar, only a line when each file starts.
- **Check:** watch the python process CPU time, or the size of `%TEMP%\pip-unpack-*`, before assuming a hang.

## Default Python is 3.14
- **Symptom:** a package has no wheel for this Python.
- **Cause:** `python` is 3.14; ML wheels lag. 3.13 is also installed.
- **Avoid:** make venvs with `py -3.13 -m venv .venv/<engine>`. One venv per engine, so torch and paddle
  CUDA libraries never share one.

## Writing real values to files is blocked in auto mode
- **Symptom:** a Bash append of answer-key rows is denied ("Sensitive-Source Provenance").
- **Cause:** the auto-mode classifier stops values read from the owner's real images being written out.
- **Avoid:** get the owner's explicit go-ahead in chat for that session before drafting answer keys
  (given 2026-09-30, D-003). Keep such files under a gitignored `ground_truth/` or `out/`.

## Review pages built by string templates
- **Symptom:** the review page is blank, or a regenerated page throws a syntax error.
- **Cause:** `review_page.py` embeds JavaScript in a Python string: `\n` inside it must be written `\\n`, and
  code that reads another row's state must run after every row is initialised.
- **Check:** before opening a page, run its script against a stub DOM with node (as done 2026-09-30),
  or open it and look for the "N / M fields checked" counter.

## EasyOCR crashes on first run under a redirected Windows console (2026-10-04)
Its model-download progress bar prints `█`, which cp1252 stdout can't encode → `UnicodeEncodeError`.
Run with `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`. Also: its log is one huge progress line — read it with
`tail -c 2000` or `grep`, never `grep -n` on the whole line.

## PaddleOCR 3.7 / paddlepaddle 3.3.1 CPU: oneDNN crash (2026-10-04)
Text detection fails with `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support
[pir::ArrayAttribute<pir::DoubleAttribute>]` (onednn_instruction.cc). Pass `enable_mkldnn=False` to
`PaddleOCR(...)`; CPU runs slower but this is an accuracy pass (D-004). Weights download fine from HuggingFace.

## Reading long runs of repeated characters (2026-10-04)
Both Claude readers can miscount a run like `000000000` the same way: the 7-Eleven TID draft had one zero too
many on all 13 receipts and one of two blind re-reads agreed with it. Settle counts by measuring (monospace
glyph segmentation of a crop) or against an engine's text, not by looking again.

## Review page shortcuts vs focused fields (2026-10-04)
A single-letter shortcut typed into a focused text box silently changed a value and, because editing ticks a
field, saved it as a correction. Fields are now read-only until double-clicked, and saved progress is keyed by
a hash of the data. When merging any checked file, diff it against the draft and inspect every change.

## Paddle GPU warns about cuDNN 9.5 vs 9.9 (2026-10-05)
paddlepaddle-gpu 3.3.1 (cu126) pins `nvidia-cudnn-cu12==9.5.1.17` from PyPI but was built against 9.9, so every
run logs "may cause serious incompatible bug". Scores were identical to CPU on all 71 images, so it is left as
is. If a GPU run ever disagrees with CPU, upgrade that one package first. The install also pulls ~1.5 GB of
`nvidia-*` wheels from PyPI; set `PIP_CACHE_DIR` to D: (`.venv/pip-cache`) so they don't land on C:.

## Stopping a background download leaves its loop running (2026-10-04)
- **Symptom:** a resumable wheel grew past its real size (750 MB for a 552 MB file) after a restart.
- **Cause:** stopping the Claude background task killed the shell, not the `sh fetch.sh` loop or its `curl`, so two
  loops appended to one file. Separately, curl's own `--retry` restarts a `-C -` download from zero.
- **Avoid:** `fetch.sh` (historical/removed; replaced by `experiments/llm-capability/download.ps1` and `fetchbox`) took a lock dir, retried only in its own loop, and checked the final size against the
  server's. After stopping a download, kill leftover `sh`/`curl` processes whose command line names `fetch.sh` or `.whl`.
- **Check:** `tasklist //FI "IMAGENAME eq curl.exe"` shows at most one curl.

## PowerShell 5.1 `$ErrorActionPreference = "Stop"` + `*>` aborts on native stderr (2026-12-09)
- **Symptom:** A script calling `llama-bench.exe` or `curl.exe` with `*>` redirection and `$ErrorActionPreference = "Stop"` throws `NativeCommandError` and exits 1 even when the tool succeeds or writes normal progress/info to stderr.
- **Cause:** Windows PowerShell 5.1 treats redirected stderr lines from native executables as PowerShell error records when `$ErrorActionPreference` is `"Stop"`.
- **Avoid:** Temporarily set `$ErrorActionPreference = "Continue"` around native executable calls (restoring it in `finally`) and check `$LASTEXITCODE` explicitly.

## Windows WDDM shared-VRAM spillover silently throttles llama-server (2026-12-10)
- **Symptom:** `llama-server` logs `common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort`, does not crash with CUDA OOM, and instead runs ~4–10× slower (e.g. `gemma-4-12b-it-IQ4_XS` at `--ctx 32768` dropped from `~43 tok/s` to `11.8 tok/s` gen and `75 tok/s` pp, timing out on 16K prompts).
- **Cause:** Windows WDDM pages excess VRAM allocations into shared system RAM when weights + KV cache + compute buffer exceed ~8 GB VRAM (especially with `llama-server`'s default `n_slots = 4`).
- **Avoid:** Cap `-c` to what fits in dedicated VRAM (e.g. `-c 16384` for `gemma-4-12b-it-IQ4_XS` with default `n_slots = 4`), pass `-np 1` (single slot, which lets `gemma-4-12b-it-IQ4_XS` run `--ctx 32768` at `562–1060 tok/s` pp and `33.5–38.4 tok/s` tg with `9/9` NIAH), lower `-ngl`, or set NVIDIA Control Panel `Program Settings → CUDA - Sysmem Fallback Policy → Prefer No Sysmem Fallback` on `bin/llama-cpp/llama-server.exe` and `bin/amafloat-src/target/release/amafloat-{serve,run}.exe` so VRAM overflow fails fast instead of silently paging into host RAM.
- **Check:** Inspect `.server.log` for `failed to fit params to free device memory` and verify `tg` tok/s stays near the `llama-bench` baseline.

## CUDA 12.4 `nvcc` PTX 8.4 rejected by NVIDIA driver 546.92 (CUDA 12.3) (2026-12-10)
> Update 2026-12-15: driver is now 621.47 (CUDA 13.5), so this applies only on an older driver.
- **Symptom:** Rust/CUDA driver-API binaries built with CUDA Toolkit `12.4.1` (`AmaFloat`) fail at runtime with `DriverError(CUDA_ERROR_UNSUPPORTED_PTX_VERSION, "the provided PTX was compiled with an unsupported toolchain.")`, or exit `-1073741515` (`0xC0000135`) if CUDA DLLs aren't on `PATH`.
- **Cause:** `nvcc 12.4` stamps generated `.ptx` with `.version 8.4`, whereas driver `546.92` supports up to CUDA `12.3` (PTX `8.3`). Separately, dynamically linked `cudarc` binaries need `CUDA\v12.4\bin` on `PATH` at launch.
- **Avoid:** In `build.rs`, rewrite `.version 8.4` → `.version 8.3` in emitted `.ptx` files (or compile `sm_86` `.cubin`s directly), and prepend `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin` to `$env:PATH` before running binaries.
- **Verify:** `gemv-bench.exe` runs cleanly on the RTX 3070 Laptop GPU (`417.3 GB/s` on `512 MiB` reads).

## Vulkan IQ4_XS and Q11B/Q12H token generation is ~5–8× slower than CUDA (2026-12-10)
- **Symptom:** On `q12h` Vulkan (`Vulkan0`), `gemma-4-12b-it-IQ4_XS` generates at `8.9–9.1 tok/s` (`6,824 MiB` VRAM, no spill) vs `42.9–47.0 tok/s` on CUDA `b13099`, and `Qwen3.5-4B-Lossless-Q12H-Q11B` generates at `9.0–9.2 tok/s` (`7,216 MiB` VRAM) vs `71–77 tok/s` Vulkan / `93–98 tok/s` CUDA on `Q4_K_M`. Meanwhile `Qwen3.5-9B-UD-Q4_K_XL` holds `39.0–47.6 tok/s` on Vulkan vs `43.1–57.4 tok/s` on CUDA.
- **Cause:** The Vulkan backend on this `q12h` `llama.cpp` base lacks fast `IQ4_XS` / `Q11B` / `Q12H` `mul_mat_vec` kernels compared to CUDA `Q4_K_M` / `Q4_K_XL`.
- **Avoid:** Keep `IQ4_XS` models (`gemma-4-12b-it-IQ4_XS`) on CUDA `b13099`; treat Vulkan `Q11B/Q12H` as accuracy/format verification rather than a daily-driver speed path.
- **Check:** Compare `bench_hw.py` `tg128` against the CUDA baseline (`experiments/llm-capability/PLAN.md`).

## llama-perplexity on 6+ GiB large-vocab (248K) Vulkan models OOMs at -ngl 99 and thrashes host RAM at -ngl 28 (2026-12-10)
- **Symptom:** Running `llama-perplexity.exe` (`-dev Vulkan0 -ngl 99`) on `Qwen3.5-4B-Lossless-Q12H-Q11B.gguf` (`6.27 GiB`) aborts with `vk::Device::allocateMemory: ErrorOutOfDeviceMemory` on a `1,271,398,400` B (`1.18 GiB`) allocation even with `-b 512 -ub 512`; dropping to `-ngl 28` avoids the VRAM OOM but holds `~6.7 GB` host RAM and thrashes the pagefile on a 15.2 GB laptop (`>23 min` for 32 chunks).
- **Cause:** `llama-perplexity` requests logits for every token in the `n_ctx=512` chunk across `vocab=248,320`, adding `1.18 GiB` compute scratch on top of the `6.27 GiB` weights (exceeding `8,033 MiB` VRAM), whereas `-ngl 28` offloads layers onto an already tight 15.2 GB host RAM pool.
- **Avoid:** Don't run `llama-perplexity` on 6+ GiB `248K`-vocab Vulkan models with `-ngl 28` while working on the laptop; use `llama-bench` / `llama-server` (`--np 1 --batch 512`, which computes last-token logits only).
- **Check:** Monitor free physical RAM (`Win32_OperatingSystem`) before running partial-offload perplexity jobs.

## q12h Vulkan `mul_mat_vec.comp` omits `get_dm()` for `Q12H` shift-offset blocks (2026-12-10)
- **Symptom:** Running `Qwen3.5-4B-Lossless-Q12H-Q11B.gguf` on `q12h` `Vulkan0` (`-fa on -ctk q12kv -ctv q12kv`, `-fa on -ctk q8_0 -ctv q8_0`, and `-fa off -ctk f16 -ctv f16`) scored `0/18` in `bench_cap.py` and emitted degenerate `'GGGGGGGG...'` loops, while `-ngl 0` CPU-only returned `'2 + 2 equals 4.'` (`finish_reason=stop`).
- **Cause:** `0014-q12kv-flash-attn-and-numcols-hoist.patch` hoisted `NUM_COLS` in `bin/q12h-src/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp` (`#if K_PER_ITER == 8 && (defined(DATA_A_Q12H) || defined(DATA_A_Q11B) || defined(DATA_A_Q12KV))`) without calling `get_dm(ib, a_offset).x`; `Q11B`/`Q12KV` return `1.0`, whereas `Q12H` shift-offset blocks rely on `get_dm()` for their `2^(base-134)` scale (upstream `wcarsond/q12h` at `5874a3a` has no fix yet).
- **Avoid:** Patch `mul_mat_vec.comp` locally to multiply `(dot(bv0_arr[j], v) + dot(bv1_arr[j], v2)) * get_dm(ib, a_offset).x` when `DATA_A_Q12H` is defined and rebuild `llama-server` / `llama-bench` (`cmake --build bin\q12h-src\build --config Release --target llama-server llama-bench -j 4`).
- **Verify:** Both `-ctk q8_0 -ctv q8_0` and `-ctk q12kv -ctv q12kv` on `Vulkan0` return `'2 + 2 equals 4.'` (`finish_reason=stop`).

## Desktop apps hold ~1.3 GB of dGPU VRAM even in Hybrid mode (2026-12-13)
- **Symptom:** with no model loaded, `nvidia-smi` shows 1,357 / 8,192 MiB used and ~15 desktop apps (Edge, WebView2,
  Claude, Spotify, Bitwarden, Terminal, Radeon Software…) as `C+G` on the RTX 3070, although LLT reports Hybrid on.
- **Cause:** apps started while the external screen (wired to the dGPU) was in use stay on the dGPU until restarted.
  Pure dGPU mode would be worse: every app and the desktop would then render there. Compute speed is unaffected either way.
- **Avoid:** before a big-context or ceiling run, `tools/llm-gpu-mode.ps1 on` (sets those apps to Power saving / iGPU),
  restart the apps it lists, and run `off` afterwards (restores the earlier preferences). Run it from a normal terminal:
  the Claude app's shell sees a private copy of HKCU, so writes from there don't reach other apps. The app's
  Terminal panel runs the owner's real shell, so Claude can run it there (`run_in_terminal`) instead.
- **Check:** `tools/llm-gpu-mode.ps1 status` (VRAM used + apps still on the dGPU). Measured later (2026-12-15 below): restarting Edge, Spotify, Steam and LINE with the laptop as main display dropped dGPU use from `~1,000` to `~620 MiB` on HDMI; switching Mi Monitor to left-top USB-C → DP (2026-12-23) keeps idle dGPU VRAM at `0 MiB`. (2026-12-13 note: how much VRAM a
  full restart actually frees was unmeasured until 2026-12-15.)

## Python scripts crash printing non-ASCII to the console
- **Symptom:** `UnicodeEncodeError: 'charmap' codec can't encode character '\xb1'` (or `≠`) at a `print`; the
  traceback goes through `encodings\cp874.py`. Seen in `bench_hw.py` on its `±` table column (2026-12-13).
- **Cause:** the console code page is Thai `cp874`. `python -I` ignores `PYTHONIOENCODING`, so setting it doesn't help.
- **Avoid:** in scripts that print tables, call `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` first
  (done in `bench_hw.py`); in one-liners, do the same. Write JSON before printing so a crash loses nothing.
- **Check:** `python -I -c "print('±')"` fails; with the reconfigure line it prints.

## `--lazy-mode on` needs mmap; `--load-mode none` breaks it
- **Symptom:** a Qwen4-35B-A3B command copied from a guide (`--load-mode none --lazy-mode on`) loads the n-gram table
  into RAM instead of streaming it, and 15.2 GB RAM runs out.
- **Cause:** upstream `llama-server` (`b13099`) help: lazy mode "requires mmap"; `none` is "no special loading mode".
  The guide (T2 in `experiments/llm-capability/community-leads.md`) used the Betelgeuse fork.
- **Avoid:** use `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`. `bench_cap.py` / `bench_niah.py`
  now default to `--load-mode auto` (updated 2026-12-23; previously `none` at `--ngl >= 99`), so still pass `--load-mode mmap` explicitly for MoE + n-gram models.
- **Check:** `bin/llama-cpp/llama-server.exe --help | grep -A4 lazy-mode`.

## Qwen4-35B-A3B long prompts are RAM-bound: raising `-ncmoe` makes it worse (2026-12-13)
- **Symptom:** on 15.2 GB RAM, 16–28K prompts read 15–46 GB from NVMe per 6-task run and prefill decays over a long session; available RAM stays under ~0.4 GB.
- **Cause:** the 11.06 GiB trunk is mmapped and the n-gram table streams lazily, so CPU-side experts page from disk. A higher `-ncmoe` puts more experts on the CPU (in RAM), and `--spec-type draft-mtp` adds memory pressure (2.6× the disk reads). `llama-server` also keeps up to 8 GiB of old prompt state by default (`--cache-ram 8192`); setting it to 0 did not offset `-ncmoe 30`.
- **Fix / rule:** for long prompts use MTP off at `-ncmoe 24` (11 % faster than 28 on a clean system, D-013; lower than 24 gains nothing); use `draft-mtp` only for short prompts. Other RAM users (subagents, apps) skew these runs: benchmark with them closed. Evidence: [hard-eval.md](experiments/llm-capability/hard-eval.md).

## `bench_hard.py`: never index `TASKS` by position; hidden-test helpers use `_ht_` (2026-12-13)
Inserting tasks silently broke a self-test check that used `TASKS[4]`; look tasks up by id. Hidden-test
code is appended after the model's code in one namespace, so helpers named like `_bad` can be overridden by
a candidate; new suites use the `_ht_` prefix. Result files: v2.1 default names start `hard_v2.1_` (v2: `hard_v2_`; plus `_gp`
with `--grounding-prompt`), and an existing file is not overwritten without `--overwrite`.

## PIL here has no raqm: Thai stacked marks drop in rendered images (2026-12-14)
`bench_vision.py` draws its synthetic images with PIL, which on this machine lacks libraqm, so Thai tone marks
and upper vowels are dropped or misplaced. The scored fields (digits, Latin text) still render correctly; don't
add Thai-text fields to vision golds without checking the rendering first. Check: `PIL.features.check('raqm')`.

## `bench_cap.build_server_cmd` has no `--mmproj` (2026-12-14)
Vision runs need the projector; `bench_vision.py` appends `--mmproj` itself and defaults `-b 2048 -ub 2048` (plus `--image-max-tokens 2048` when supported, updated 2026-12-23).
Other scripts reusing `build_server_cmd` won't load vision unless they do the same.

## llama.cpp vision: image tokens silently capped (2026-12-14)
- **Gemma-family projectors** (Gemma 4, Nemotron Bolt E4B): the server logs `cap image_max_tokens ... to 512
  (n_ubatch = 512) because model needs non-causal attention on image`. Pass `-b 2048 -ub 2048` with
  `--image-min-tokens 2048 --image-max-tokens 2048`; on real receipts this took Gemma 12B from 39 to 48/57.
- **Qwen-VL projectors:** default cap 2,116 tokens, but phone screenshots already sit below it (~1,770), so raising
  `--image-max-tokens` changes nothing; `--image-min-tokens 4096` forces upscaling (slip dates 15 → 27/36).
- Check the server log's `prompt processing, n_tokens =` line to see what an image really cost.

## `agy -p "/usage"` from Git Bash
MSYS mangles the `/usage` argument into a path; run it from PowerShell.

## Chromium apps follow the main display's GPU, not GPU mode (2026-12-15)
> Update 2026-12-23: Superseded when running Mi Monitor on left-top USB-C → DP (`DP · AMD iGPU`, verified 2026-12-17 in `D:\Projects\legion\display-gpu.md`), which keeps desktop/Chromium apps off the RTX 3070 (`0 MiB` idle VRAM, `dGPU D3`). Only applies when using HDMI.
The Mi Monitor on HDMI is wired to the RTX 3070. While it was the main display, Chromium/Electron apps (Discord,
Edge, Bitwarden, Spotify, Steam web helper, WebView2) put their GPU process on the dGPU whatever their per-app
"Power saving" preference said; Discord did so even minimized. With the laptop panel made the main display
(Settings > Display > Make this my main display), a restarted Discord's GPU process stayed off `nvidia-smi` for a
minute, and moving its window onto the Mi Monitor (11:06) did not pull it back. After restarting Edge, Spotify,
Steam and LINE with the laptop as main, dGPU use fell from ~1,000 to ~620 MiB. Apps keep their adapter until they
restart. `tools/set-main-display.ps1` switches the main display (DISPLAY1 laptop, DISPLAY6 Mi Monitor). For the most free VRAM on a long run: laptop panel as main
display, `llm-gpu-mode.ps1 on`, restart the listed apps. Left as is, desktop apps hold about 1 GB; the 621.47
baseline (44.2 tok/s) was measured that way. The main-display switch plus restarts is the lever; what
`llm-gpu-mode.ps1` adds on top is unmeasured, so leave it off unless a run proves it helps.

## `--moe-cache-mib` speed needs llama-server, and MTP probes need real prompts (2026-12-15)
- **Symptom:** `llama-bench` in `b13099` rejects `--moe-cache-mib`; through `bench_speed.py`, MTP showed 26 tok/s at depth 0 but 50 at 16K (draft acceptance 0.35 vs 0.94).
- **Cause:** the flag exists only in `llama-server`. The probe sends raw `/completion` text with no chat template: an open "long essay" prompt is out of distribution for the MTP head, and repetitive 16K filler makes drafting trivially easy. Real tasks give 0.75–0.99.
- **Avoid:** measure cache/offload flags with `bench_speed.py` (port 18081; via `bench_cap.build_server_cmd` with `--jinja`, `-fa on`, `--reasoning-format deepseek`, and `--batch`/`--ubatch`; updated 2026-12-23 with DXGI LUID matching, `typeperf` CSV timestamps, `\Memory\Available MBytes`, and multi-prompt chat requests). Judge MTP on chat-template prompts or `bench_hard.py`, not raw `/completion`. Compare cache runs with `base_nomtp`.
- **Verify:** `out/speed_base_mtp.json` `draft_accept_mean` per depth.

## PowerShell 5.1 `Get-Content -Raw | Set-Content` garbles UTF-8 docs (2026-12-15)
- **Symptom:** a one-line edit to `CLAUDE.md` showed every line changed: em dashes became mojibake and a BOM appeared.
- **Cause:** 5.1 reads BOM-less UTF-8 as the ANSI code page, and `-Encoding utf8` writes a BOM.
- **Avoid:** edit docs with the Edit tool or a Bash heredoc, not PowerShell read-modify-write. `Add-Content -Encoding utf8` appending ASCII-safe text was fine.
- **Verify:** `git diff --stat` shows only the lines you meant; `head -c3 <file> | od -An -tx1` is not `ef bb bf`.

## Strata app on Windows: engine, tokenizer, and the GGUF allow-list (2026-12-15)
> Historical: Strata was rejected in D-019/D-020 and `models/strata/` was removed.
- The app finds no engine until the package sits at `%LOCALAPPDATA%\Strata\components\shapes\q4_lite\engine\<version>-windows-x86_64-cuda-cuda12\`
  (`strata update` would download 0.1.73 cuda13 instead of our 0.1.79 q4_lite).
- The Compact `.strata` download has no tokenizer: put the four HF files (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
  `generation_config.json` from `strata-engine/Qwen4-35B-A3B-Strata/tokenizer/`) in `models/strata/tokenizer/`; setup converts them into `packs/` (gitignored).
- `strata launch --model-path` only takes the GGUF builds in `qwen4_family.GGUF_BUILDS` (no UD-IQ2_XXS); run the split/pack tools and `serve.server` by hand instead.
- `strata-desktop.exe --help` starts the app's host, not help. The CLI is `control\bin\strata.cmd`; stop a server with `strata launch --stop`.

## Speed numbers are invalid while RAM is full (2026-12-15)
- Symptom: Qwen4 UD-IQ2_XXS short set gave 32.8 tok/s vs 44.2 on the same config; the laptop lagged.
- Cause: with the Claude app (~1.4 GB), Edge, Discord and Spotify open, available RAM fell to ~90 MB; Windows paged ~60K pages/s and read ~250 MB/s from the NVMe, so mmapped experts were re-read. Scores are unaffected (18/23 again).
- Avoid: treat such runs as quality-only; measure speed with heavy apps closed and `\Memory\Available MBytes` checked first. To see who holds dGPU VRAM, use the `\GPU Process Memory(*)\Dedicated Usage` counter split by `luid` (nvidia-smi shows N/A per process under WDDM).
- Verify: `Get-Counter '\Memory\Available MBytes','\Memory\Pages/sec'` before and during a run.

## Upstream `yanyu03` `prune_gguf.py` `GGML_TYPES` table truncates `IQ2_XXS`/`IQ2_XS`/`IQ3_XXS` (2026-12-16)
- Symptom: slicing `UD-IQ2_XXS` shard 1 (`11.88 GB`) from 256 → 224 experts with upstream `yanyu03/qwen4-224-expert-prune`'s `prune_gguf.py` produced a `9.65 GB` file instead of `10.65 GB` (smaller than `11.88 * 224/256`).
- Cause: upstream `GGML_TYPES` had wrong `type_size_bytes` for `IQ2_XXS` (`54` vs `66`), `IQ2_XS` (`66` vs `74`), `IQ3_XXS` (`74` vs `98`), and `IQ1_S` (`98` vs `50`) — unnoticed by upstream because they only sliced `UD-IQ4_XS`.
- Avoid: use the corrected `GGML_TYPES` (`16: (256, 66)`, `17: (256, 74)`, `18: (256, 98)`, `19: (256, 50)`) and assert every source tensor's `tensor_nbytes(dims, ttype)` matches its actual `next_offset - offset` span (`< align` padding) before writing.
- Verify: `prune_gguf_local.py` (disposable local script, not tracked) printed `verified all 911 source tensor byte spans against GGML_TYPES` and wrote `10.65 GB` for 224E.

## PaddleOCR 3.7 word-box NumPy scalars, array truthiness & `return_word_box=True` Thai shattering (2026-12-23)
- **Symptom:** (1) `isinstance(poly[0], (int, float))` is `False` on `np.int32`/`np.float32` 1D boxes from `text_word_boxes` (`TypeError: 'numpy.int32' object is not subscriptable`), and `res.get("text_word_region") or res.get("text_word_boxes")` raises `ValueError: The truth value of an array with more than one element is ambiguous`; (2) passing `return_word_box=True` on Thai `PP-OCRv5` shatters strings into 1–3 char sub-boxes (`len=1`: `382 → 1,681`, `len=2`: `41 → 933`), tanking finance parsers (`lineman` `48→0/56`, `seven` `15→0/117`, `cards` `96→58/112` with 21 wrong fills).
- **Avoid:** Check `isinstance(poly[0], numbers.Real)` in `ocr_run.box()`, use explicit `is None` checks on `text_word_region` / `text_word_boxes`, and default `return_word_box=False` in `ocr_run.py` — proportional whitespace splitting (`split_word_boxes`) alone lifts `slips` `53/59 → 56/59` (`20/23` complete, 0 wrong) with zero regressions. Tested in `experiments/thai-ocr/test_thai_ocr_scripts.py`.

## PolyStrata `v0.2.20-poly.16` on Qwen4 `UD-IQ2_XXS` (2026-12-23)
- **Symptom:** `/tokenize` returns HTTP 404 (so `bench_hard.py --only long` falls back to `5.942 chars/tok` and inflates 28K prompts past `32768`); `--kv q4_0` regresses `-1.50` tasks vs `--kv nvfp4` (`15.75` vs `17.25/23`); `--ple-direct` reads `~4.4 GB` per 16K prefill from NVMe; `peakShared` reports `984 MiB` even under DXGI budget (`6,949 MiB` VRAM).
- **Cause:** `984 MiB` is pinned host staging (not WDDM overflow); `--kv nvfp4` (E2M1 + per-16 FP8 scales) preserves attention range better than linear `q4_0`; PolyStrata enforces a `3,072 MiB` host RAM floor that trims `--ram-experts-mib 4608` dynamically; `--vram-physical --vram-reserve-mib 384` ignores the `7,250 MiB` DXGI cap and is only safe while the RTX 3070 drives no display (USB-C → DP).
- **Avoid:** Use `--kv nvfp4 --vram-physical --vram-pool --vram-reserve-mib 384 --ram-experts-mib 4608 --ple-direct` only on DP (drop `--vram-physical` on HDMI); add `.venv/polystrata/Lib/site-packages/nvidia/cu13/bin/x86_64` to `lib_dirs` for `cublas64_13.dll`; use Basalt-Ampere for long prompts that need `/tokenize` or low 16K NVMe prefill wear.
- **Verify:** `out/speed_poly_*.json` (`peakShared = 984.2 MiB` constant across `phys384`/`phys512`/`dxgi`), `out/poly_phys384_{nvfp4,q4_0}_t*.json`.

## Basalt-Ampere `v0.10.0-ampere.1` on Qwen4 `UD-IQ2_XXS` (2026-12-23)
- **Symptom:** `convert.py --gguf` fails on `Q8_0` `hc_*`/`ssm_*` tensors and missing `--mmproj`; converted `.basalt` pack (`22.45 GiB`) has no MTP drafter; `--kv nvfp4` lags `--kv k8v4` on greedy coding (`4/9` vs `6/9`); `/health` returns `"images": false` while ready; `peakShared` reports `~2.9–3.0 GiB`.
- **Cause:** `convert.py` requires `--no-vision --compat-bf16` and drops GGUF `blk.40` (drafters require `--sections-from` / `--drafter`); `bin/basalt.exe` requires CUDA 13.0 `cublas64_13.dll` on `PATH`; `~3.0 GiB` shared GPU memory is Basalt's page-locked resident RAM expert tier (`~2.4 GiB`) + staging, not WDDM overflow.
- **Avoid:** Convert with `--no-vision --compat-bf16`; serve with `--kv k8v4 --ple-io direct --resident-budget-gib 4 --spec 0 --reasoning-effort none --prompt-cache 0`; parse `/health` JSON (`status == "ok"`) rather than substring-checking `"false"`.
- **Verify:** `out/speed_basalt_{nvfp4,k8v4}_res4.json`, `out/basalt_k8v4_t*.json`, `out/basalt_k8v4_long_t0_s42.json`.

## Basalt-Ampere DFlash-2 (`--spec 8`) needs `--ram-reserve-mib 1024` and drops quality at `t=0.25` (2026-12-24)
- **Symptom:** With default `--ram-reserve-mib 2048`, splicing DFlash-2 into `qwen4.basalt` placed only `0.3 GiB` experts in RAM (`5,133` on SSD, `215.6 MB/100tok` 16K decode reads); even with `--ram-reserve-mib 1024`, 8-seed `bench_hard` averaged `16.50 ± 1.51 / 23` (`t=0.25` 7-seed mean `16.29/23`) vs `--spec 0` `18.00 ± 1.41 / 23`, despite greedy `t=0` scoring `18/23` short and `8/8` long (`116.2 tok/s`).
- **Cause:** DFlash-2 takes `~0.4 GiB` VRAM (`cuda0=6.0` vs `6.4 GiB`) plus host arena, pushing the default `2048 MiB` RAM floor over budget; at `t > 0`, `Basalt-Ampere`'s `solo.cpp` switches from exact greedy argmax to DFlash-2 rejection sampling (`df2_draw_temp=0.4`, top-`k` `q_p`).
- **Avoid:** Pass `--ram-reserve-mib 1024` whenever using `--spec 8`, and limit `--spec 8` to greedy (`t=0`) or long-context speed runs; keep `--spec 0` for sampled short tasks and lowest NVMe wear (`9.3` vs `83.1 MB/100tok`).
- **Verify:** `out/speed_basalt_q4_dflash2_k8v4_s8{_r1024,}.json`, `out/basalt_q4_dflash2_k8v4{_extra,}_t*.json`.

## `Muse Glimmer 1.5` RAM floor, `-ngl 99` vs `-fitt 512`, and ignored `--reasoning off` (2026-12-24)
- **Symptom:** On `Basalt-Ampere`, `Muse Glimmer 1.5` refuses to load `IQ3_XXS` (`11.29 GB`) or `IQ2_XXS --spec 16` even with `--ram-reserve-mib 512`; on `llama.cpp b13636`, `bench_vision.py` disables `-fitt 512` and Glimmer still emits thinking blocks despite `--reasoning off`.
- **Cause:** `bin/basalt-ampere-src/src/models/museglimmer/model.cpp:380-382` hardcodes `mapped_budget = available - 4 GiB` (ignoring `--ram-reserve-mib`) and defaults `--vram-reserve-mib` to `1024 MiB`; `bench_vision.py` passes `-ngl 99` by default, which overrides `-fitt 512`.
- **Avoid:** For partial-offload `b13636` vision runs, launch `llama-server` with `-fitt 512` (no `-ngl 99`) and point `bench_vision.py --base-url` at it. On 8 GB VRAM / 15.2 GB RAM, Glimmer 30B dense is too slow (`8.7 tok/s` text, `~3.85 tok/s` vision, D-026).
- **Verify:** `out/speed_basalt_glimmer_*.json`, `out/speed_b13636_glimmer_*.json`.

## `llama.cpp b13636 --moe-cache-fit` causes severe NVMe thrash on 15.2 GB RAM (2026-12-24)
- **Symptom:** Qwen4 `UD-IQ2_XXS` with `-cmoe -ot per_layer_token_embd=CPU --moe-cache-cpu-share 0 -fitt 512` ran slower than `b13099 -ncmoe 24` (`30.5/26.9 tok/s` MTP on, `38.7/39.7 tok/s` MTP off; `588–633 tok/s` `pp@16K`) while reading `51–58 GB` per 16K prefill and `1,006–2,106 MB/100tok` on decode.
- **Cause:** Moving every routed expert layer out of dedicated GPU offload (`-cmoe`) into a `3.3–3.9 GiB` dynamic cache on 15.2 GB RAM forces cold expert slabs to stream from the mmapped GGUF on NVMe on every prefill and decode miss.
- **Avoid:** Do not use `--moe-cache-fit` on 15.2 GB RAM; use `PolyStrata` or `Basalt-Ampere` (D-025, D-026) or `b13099` static `-ncmoe 24/28`.
- **Verify:** `out/speed_b13636_q4_moefit_{mtp,nomtp}.json`.

## Google Colab Public MCP API, port `8080`, and Jupyter `execute_code` stdout (2026-12-24)
- **Symptom:** (1) `colab new` via legacy `/tun/m/assign` fails with 30s HTTP 503 on L4/A100 (retrying risks a temporary cooldown); (2) `llama-server` fails to bind default port `8080`; (3) bare `subprocess.run(...)` inside Jupyter `execute_code` drops subprocess output; (4) `execute_code` HTTP streams drop after ~5 min (`ChunkedEncodingError`) and long multi-step cells (`>35–55 min`) can receive a kernel `KeyboardInterrupt`; (5) `HF_HUB_ENABLE_HF_TRANSFER` is deprecated.
- **Cause:** Colab occupies port `8080` for its own runtime proxy; IPython does not capture native child stdout unless piped; Google's HTTP proxy cuts long SSE streams around 5 min (while keeping the remote `executionId` alive).
- **Avoid:** Use the Colab Public MCP API (`https://colaboratory.googleapis.com/mcp` with `X-Goog-User-Project: local-llm-colab` + `colab-cli` OAuth2 token) and reattach on `ChunkedEncodingError` using the same `executionId`; always pass `--port 18080` (now default in `colab_bench_v3.py`) and `HF_XET_HIGH_PERFORMANCE=1`; pipe child stdout/stderr in Python and tee to a log file; for jobs over ~4 min (builds, multi-image runs), launch detached (`start_new_session=True`, PID + log file) and poll in `<= 210 s` bounded cells so the ~5 min `execute_code` `KeyboardInterrupt` never kills the job; pull outputs immediately after each step.
- **Verify:** `colab_bench_v3.py stage1 --dry-run` prints `--port 18080`; `test_v3_harness.py` passes `14/14`.

## `Inkling-2-Mini-UD-IQ3_XXS` ignores `--reasoning off` on `llama.cpp` (2026-12-24)
- **Symptom:** On `llama-server` (`commit 77fe485`, `--jinja --reasoning off`), `Inkling-2-Mini-UD-IQ3_XXS` scored `26/45` (`3/20` coding) with `18` 8,192-token truncations (`no code in response`) and took `61 min` on L4.
- **Cause:** Despite `--reasoning off`, `25/45` tasks emitted uncapped `reasoning_content` (`content=''`) straight into the 8,192-token generation limit. Also, Unsloth moved `Inkling-2-Mini-UD-Q2_K_XL.gguf` from `Mainline_Support/` to the repo root (fixed in `colab_bench_v3.py`).
- **Avoid:** Do not benchmark `Inkling-2-Mini` under `--reasoning off` without verifying `reasoning_content` stays empty or capping `--reasoning-budget`.
- **Verify:** `experiments/llm-capability/out/v3_colab/stage1_inkling2_iq3xxs_t0_s42.json`.

## PaddleOCR recognizer crop padding must preserve unpadded `rot90` aspect ratio (2026-12-25)
- **Symptom:** Expanding PaddleX `CropByPolys` boxes vertically (to recover clipped Thai tone marks) can flip narrow single-character/digit boxes sideways if `CropByPolys.get_rotate_crop_image`'s `dst_img_height / dst_img_width >= 1.5` check runs on the padded box dimensions; separately, `pad_bot=1` (`vpad4-1`) collapses 7-Eleven `เลขที่ใบเสร็จ` to `0/21` (`เลขที่บเสร็จ` × 21) while `pad_bot=0` and `pad_bot=2` both read `21/21`.
- **Cause:** A `10×12` box (`ratio=1.2`) padded by `±4 px` vertically becomes `10×20` (`ratio=2.0 >= 1.5`), triggering `np.rot90`; and on 7-Eleven (whose consecutive lines actually have `7–17 px` clean gaps), `1 px` crop-height changes shift the `48 px` resize interpolation phase inside `th_PP-OCRv5_mobile_rec`, flipping CTC decoding of leading vowels across identical header lines.
- **Avoid:** Compute `should_rot90` from the **unpadded** box aspect ratio before applying padding, keep output `rec_polys` unchanged, and use asymmetric `PADDLE_CROP_PAD="4,2,0"` (now default in `experiments/thai-ocr/ocr_run.py`).
- **Verify:** `experiments/thai-ocr/test_thai_ocr_scripts.py` (`test_pad_quad_for_crop_clamps_and_preserves_rot90`, `23/23` pass).

## PaddleOCR 3.7 custom `text_recognition_model_dir` silently switches detector to `PP-OCRv6_medium_det` (2026-12-25)
- **Symptom:** Passing `lang="th"` with `text_recognition_model_dir=<custom>` logs `lang and ocr_version will be ignored when model names or model directories are not None` and downloads/loads `PP-OCRv6_medium_det` (`1,050 MB` VRAM, `0.14–0.26 s/img`) instead of `PP-OCRv5_server_det` (`1,826 MB` VRAM, `0.27–0.46 s/img`), confounding recognizer A/B evaluations.
- **Cause:** PaddleOCR 3.7 skips its `lang="th"` → `PP-OCRv5_server_det` mapping whenever any explicit model name or directory is provided. Separately, `PP-OCRv5_server_det` detects small UI icons/logos (`K+` on KBANK slips causing `17/36` `quick_check` `DATE_NOT_FOUND`; small store icon left of `สาขา` on 7-Eleven) that `PP-OCRv6_medium_det` ignores.
- **Avoid:** Always pass `text_detection_model_name="PP-OCRv5_server_det"` (or `"PP-OCRv6_medium_det"`) explicitly whenever specifying `text_recognition_model_dir`, and run a 2×2 detector × recognizer check before attributing gains.
- **Verify:** Inspect `Creating model: (...)` lines at startup and compare `v5det` vs `v6det` under identical recognizer weights.

## PaddleOCR `th_PP-OCRv5_mobile_rec` fine-tuning on 8 GB VRAM: WDDM spill & `RecConAug` `ext_op_transform_idx` (2026-12-25)
- **Symptom:** (1) Training `th_PP-OCRv5_mobile_rec` with `batch_size_per_card: 64` hits `8,003 / 8,192 MiB` VRAM (even under `AMP O1`) and stalls indefinitely at `60 W` with zero logged steps; (2) using `SimpleDataSet` + `RecConAug` with `ext_op_transform_idx: 2` throws `KeyError: 'ext_data'`; (3) WSL `cairo_scale` before `pango_cairo_create_layout` clips the right ~15–20% of rendered synthetic crops.
- **Cause:** `MultiHead` (`CTCHead` + `NRTRHead` transformer decoder) at `bs=64` overflows 8 GB VRAM into Windows WDDM shared memory; `SimpleDataSet.get_ext_data()` slices `transforms[:ext_op_transform_idx]`, which must stop at `1` (`DecodeImage`) right before `RecConAug`; Pango measures layout extents unscaled before Cairo scaling.
- **Avoid:** Train on 8 GB VRAM with `use_amp: true`, `amp_level: O1`, `amp_dtype: float16`, `batch_size_per_card: 32`, `SimpleDataSet` + `RecResizeImg [3, 48, 320]`, `ext_op_transform_idx: 1`, `num_workers: 0`, and `FLAGS_allocator_strategy=auto_growth` (`5.8–6.4 GB` VRAM, ~`4.5 min/epoch` for 18K crops). For WSL PangoCairo synthetic crops, render at `1.0×` onto a generous canvas, crop to `ink` bbox, then blit with `cairo_scale(x_scale, 1.0)` onto the padded target surface.
- **Verify:** `.tmp/paddle_rec_ft/train_synth_v2.log` (`max_mem_allocated: 5839 MB`, `65–80 samples/s`, 4 epochs in ~18 min, `968/968` param match).

## `PP-OCRv6_medium_det` boxes the Dec-2026 LINE MAN `<` back-arrow icon at `0.31–0.42` confidence (2026-12-28)
> Update 2026-12-29 (D-035): Fine-tuned `Synth V4.1-ep4` pushed the same `<` icon misread (`[A-Z] Order details`) above `0.50` confidence on `5/12` Dec-2026 LM pages (`none=1, ltgt=6, upper1=5`), whereas `V1-ep4` and `V4.1-best` stayed `0` `upper1` (`12/12` pg) — so `min_conf=0.50` alone is not immune to recognizer drift on unlabelled UI icons.
- **Symptom:** Running `PP-OCRv6_medium_det` at `min_conf=0.0` fails `5–9/12` Dec-2026 LINE MAN screenshots with `NOT_AN_ORDER` (`L Order details`, `Z Order details`, `2 Order details`) even though `PP-OCRv5_server_det` passes `12/12` (`5/5` orders).
- **Cause:** `PP-OCRv6_medium_det` detects the UI back-arrow chevron `<` left of `Order details` (`left ≈ 27, 54×60`), and `th_PP-OCRv5_mobile_rec` misreads that icon with low confidence (`0.308–0.424`) vs `0.766–0.929` when read cleanly as `<` and `0.98–1.00` for `Order details`.
- **Avoid:** Filter recognizer outputs with `min_conf=0.50` (`OCR_MIN_CONF=0.50`) whenever using `PP-OCRv6_medium_det` (clean `0.34` margin below valid `<` reads).
- **Verify:** `v6det + Synth V1 ep4` at `min_conf=0.50` scores `12/12` pg / `5/5` valid Dec-2026 LINE MAN orders (`+ 1/1` เป๋าตัง refused), `56/56` old LM, `116/117` 7-Eleven, `59/59` slips, `36/36` `quick_check` amts (D-031).

## `th_PP-OCRv5_mobile_rec` synthetic crop-width & `letter_spacing` control CTC space insertion/gluing (2026-12-28)
- **Symptom:** (1) On `Synth V1` (`ep2`/`ep3`), `V2`, and `V3` (both 6-epoch and 4-epoch Cosine), CTC splits real 7-Eleven and slip decimal points with spaces (`DD . DD`, `0 . 00N`; `23–184` `lone/trail/lead_dot` tokens despite `0` `OON` errors), collapsing 7-Eleven receipts (`17–69/117`); (2) conversely, adding positive Pango `letter_spacing` (`0–2.2 pt`) to multi-word Thai lines in `Synth V4` eliminated `100%` of decimal splits (`0` across all 4 epochs) but glued real spaces in `ยอดสุทธิ <N> ชิ้น` (`7/10` receipts).
- **Cause:** Real 7-Eleven prices have `char_w / height` `p10=0.56, med=0.60, p90=0.61` (`slips 0.45/0.52/0.58`) and real Thai across all 5 subjects has `med=0.40–0.44`, whereas `Synth V1–V3` compressed crops to `0.47` (prices) and `0.29` (Thai) via narrow legacy fonts (`Cordia`/`Browallia`/`Angsana`) and `x_scale 0.65–0.96` — pushing real tabular `.` gaps past the shrunk CTC space boundary. Adding wide `letter_spacing` to multi-word Thai lines swings the space threshold the other way and drops real narrow spaces.
- **Avoid:** Match synthetic `char_w / height` to real screenshots (`~0.48–0.75` prices via monospace + positive `letter_spacing` on single-token ASCII/price crops only; `~0.30–0.55` Thai via modern sans at `0` `letter_spacing` on multi-word lines), verify `cph` distributions before training, and check both decimal-split counts and `ยอดสุทธิ <N> ชิ้น` spacing on every exported epoch.
- **Verify:** `experiments/thai-ocr/out/paddle-gpu-v6det-{ft3ep4,ft4,ft4_1}-{ep2,ep3,ep4,best}-vpad4-2-c50/seven/` (`ft4` & `ft4_1`: `279/279` intact prices, `76/76` `0.00N`, `0` splits across all 4 epochs; `ft4_1-ep4`: `13/13` `ยอดสุทธิ <N> ชิ้น` and `13/13` exact 7-Eleven payment; D-032, D-035).

## `strata-relic v0.1.0` on Unsloth `UD-IQ2_XXS` GGUF & `STRATA_PREFILL_LAYER_MAJOR` CUDA crash (2026-12-28)
- **Symptom:** (1) `relic-launch.exe` creates `trunk40.gguf` (`11.39 GB`) then aborts with `Unsupported conversion for blk.0.hc_attn_up.weight`; (2) `strata.exe --serve` rejects `--spec 0` on native IQ packs and expects an `81,944`-byte profile (`b"STRP"` header vs Basalt's `81,940`-byte `.prof`); (3) short smoke prompts pass, but every `64K–256K` prefill crashes immediately with `ERR prefill: the PLE rows' upload failed: an illegal memory access was encountered` or `ERR fatal GPU error: prefill to_bf16: an illegal memory access was encountered`.
- **Cause:** Unsloth stores `hc_*` tensors as `Q8_0` (needs `iq_pack.py --compat-bf16`); native IQ packs require `--spec >= 2`; and on long prompts with spilled experts, `strata-relic` auto-enables `layer-major pp-pool prefill` (32,768-token super-chunks), which faults on this 8 GB RTX 3070 setup. Also note `--serve` emits `READY <ctx> ...` (not bare `READY`), and `FileExpertSource` reserves a `4 GiB` host RAM floor before pinning its RAM expert complement.
- **Avoid:** Build `--pack` with `iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16`; prepend `b"STRP"` to `qwen4exp-40x256.prof` (`qwen4exp-40x256.strp`); pass `--spec 2 --suffix-draft 0 --lookup-max-t 0 --lookup-chain 0 --ple-io direct --ple-ram-heads 0 --kv-resident 20480` and set **`STRATA_PREFILL_LAYER_MAJOR=0`** in the environment.
- **Verify:** `experiments/llm-capability/out/longctx_relic_{k8v4_nolm_64k,k8v4_nolm_128k,q4_nolm_256k}.{json,server.log}` (`3/3` pass with `2/2` exact passkey recall, `1,431–1,559 tok/s` pp, `47.5–48.6 tok/s` tg, `2.9–4.3 GB` prefill disk; D-033).

## `Basalt-Ampere v0.11.0-ampere.4` `64K–256K` RAM-floor cap & `nvfp4` vs `k8v4` SSD prefill wear (2026-12-28)
- **Symptom:** Running `Basalt-Ampere v0.11` at `64K–256K` with default `--ram-reserve-mib 2048` (or with `--kv k8v4 --kv-resident 20480` even at `--ram-reserve-mib 1024`) logs `--resident-budget-gib N exceeds available-room estimate 0.0` and places only `0.3 GiB` of experts in RAM (`4.0–4.2 GiB` on SSD), causing `44–189 GB` of prefill NVMe reads and `463–691 MB/100tok` decode reads; separately, `GET /health` returns HTTP `200` with `{"loaded": false}` while loading unless `--health-loading 503` is passed.
- **Cause:** Windows file cache plus `~2.1 GiB` of pinned host RAM for `256K` `k8v4` KV streaming pushes Basalt's RAM headroom estimate to `0`, preventing RAM expert placement. By contrast, `--kv nvfp4` keeps elastic KV (`1.8 GiB` ceiling at `256K`) on GPU/elastic rather than reserving pinned RAM.
- **Avoid:** For `128K–256K` on 15.2 GB RAM, use `--kv nvfp4 --ram-reserve-mib 1024 --resident-budget-gib 2 --ple-io direct --prompt-cache 0 --conversation-cache-mib 0 --spec 0 --health-loading 503` (check `loaded == true` on `/health`), or use `PolyStrata --kv nvfp4 --kv-block-cache 4096` / `strata-relic` (`STRATA_PREFILL_LAYER_MAJOR=0`) when minimizing prefill NVMe wear is top priority.
- **Verify:** `experiments/llm-capability/out/longctx_basalt_nvfp4_ramres1k_256k.{json,server.log}` (`placed ram 2.3GiB`, `2,958 tok/s` pp, `59.0 tok/s` tg, `53.4 MB/100tok` decode disk, `76.7 GB` vs `165.2 GB` prefill disk on `k8v4`; D-033).

## `Basalt-Ampere v0.11` `--reasoning-budget-tokens` + `--answer-room` clamping & `+16` wrap-up (2026-12-29)
- **Symptom:** Starting `basalt serve` with `--reasoning-budget-tokens 3072 --answer-room 2560` caps `reasoning_tokens` at `1,536` on `max_tokens=4096` requests (`research`, `tools`, multi-turn `agent`) and `3,088` on `max_tokens=8192` single-shot coding requests; similarly, `budget=1024` caps at `1,040` and causes mid-thought cutoffs on hard coding (`11/20` vs `14/20` at `3072`).
- **Cause:** Basalt reserves `--answer-room` tokens out of each request's `max_tokens` (`min(budget, max_tokens - answer_room)` → `1,520` on `4096`-cap requests) and allows a `16`-token model wrap-up after hitting the budget (`1,520+16=1,536`, `3,072+16=3,088`).
- **Avoid:** Set `--reasoning-budget-tokens 3072 --answer-room 2560 --thinking-loop-tokens 64 --thinking-max-codeblocks 4` with `max_tokens >= 8192` for single-shot coding tasks so thinking is neither choked at `1024` nor able to starve the code block (D-039).
- **Verify:** `experiments/llm-capability/out/v3_basalt11_k8v4_qwen4_rlow_b3072_{coding_t0_s42,3seed}.server.log` (`thinking budget 1520`/`3072`, `rt` peaks `1536`/`3088`).

## `Gemma 4 26B-A4B` GGUF local engines (`Basalt` BF16-only, `llama.cpp` RAM starvation) & `Qwen4` `--kv nvfp4` single-shot coding dip (2026-12-28)
- **Symptom:** (1) `Basalt-Ampere`'s `convert.py --gguf` does not convert `gemma4` GGUFs (`checkpoint_gemma4.py` only reads Google's ~52 GB BF16 checkpoint); (2) `llama.cpp b13099` on `gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` (`-cmoe` / `-ncmoe 26`, `ctx=32768`, `q8_0` KV) drives available host RAM down to `17–51 MB` on 15.2 GB RAM and runs at `21–24 tok/s`; (3) on `Qwen4-35B-A3B-UD-IQ2_XXS`, `--kv nvfp4` drops single-shot coding (`bench_v3` `vc_*` `0/6` on both `Basalt v0.11` `31/45` and `PolyStrata poly.18` `32/45`, vs `Basalt k8v4` `34/45` / `11/20` coding) even while holding `15/15` Research and `8–9/10` Tools; (4) `PolyStrata`'s `strata_tokenizer.py --gguf <file> --out <dir>` writes into `<dir>/tokenizer/` (nesting an extra `tokenizer/` folder if `<dir>` already ends in `tokenizer`).
- **Cause:** Gemma 4 26B `UD-Q3_K_M` (`11.85 GiB`) has `~10.3 GB` of routed experts that `llama.cpp` mmaps without a bounded hot-RAM cap, whereas `PolyStrata` (`--ram-experts-mib 4096`) bounds host RAM cleanly (`1,999–2,624 MB` minRAM, `69–77 tok/s`); Qwen4 `nvfp4` 4-bit KV quantization loses precision on long multi-constraint single-shot code generation compared to `k8v4`'s INT8 keys.
- **Avoid:** Run `gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` locally on `PolyStrata v0.2.20-poly.18` (`--kv int8` or `--kv int8k`, `--ram-experts-mib 4096 --vram-physical --vram-pool --vram-reserve-mib 384 --draft-model models/gguf/gemma-4-26B-A4B-it-UD-Q3_K_M/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` for `86.4 / 71.2 tok/s`, D-036), passing the parent folder to `strata_tokenizer.py --out` (not `<parent>/tokenizer`); on Qwen4, use `Basalt --kv k8v4` whenever coding precision matters and reserve `--kv nvfp4` for `128K–256K` reading/synthesis or fast `PolyStrata` agent/tool loops.
- **Verify:** `experiments/llm-capability/out/v3_gemma4_summary.md`, `v3_{basalt11_k8v4,basalt11_nvfp4,poly18_nvfp4}_qwen4_t0_s42.json`, `speed_{poly18,llama_b13099}_gemma4_26b_*.json`, `v3_gemma4_26b_q3km_local_t0_s42.json` (D-034).

## Kiwix `download.kiwix.org` `.meta4` metalink & `openzim-mcp` native HTTP (2026-12-29)
- **Symptom:** Passing `https://download.kiwix.org/zim/wikipedia/<file>.zim` to `fetchbox` downloads a `~51 KB` XML `.meta4` metalink instead of the multi-GB `.zim` archive (failing `--sha256` immediately).
- **Cause:** `download.kiwix.org` 301-redirects to `lb.download.kiwix.org` (MirrorBrain), which serves a `.meta4` XML metalink to non-browser HTTP clients depending on headers.
- **Avoid:** Fetch the `.zim.sha256` from `download.kiwix.org` and enqueue a direct mirror URL such as `https://dumps.wikimedia.org/kiwix/zim/wikipedia/<file>.zim` (or `https://ftp.nluug.nl/pub/kiwix/zim/wikipedia/<file>.zim`) with `--sha256 <hex>`. Separately, `uvx openzim-mcp` ships prebuilt Windows `libzim` wheels (Python 3.14 verified) and supports native `--transport http --host 127.0.0.1 --port <port>` without requiring `supergateway`.
- **Verify:** `curl.exe -sI https://dumps.wikimedia.org/kiwix/zim/wikipedia/wikipedia_en_top_nopic_2026-12.zim` (`200 OK`, `Content-Length: 3467743184`, `Accept-Ranges: bytes`), `tools/grounding-mcp/start-grounding-mcp.ps1 -Mode kiwix -ZimDir D:\zims -Bridge -Port 8765`, and `experiments/llm-capability/out/live_openzim_mcp_qwen4.json` (`3/3` EN/TH/absent pass). Note: when spawning `openzim-mcp --transport http` from Python `subprocess.Popen`, redirect `stdout`/`stderr` to a file or `DEVNULL` (never unread `PIPE`), or Windows' 4 KB pipe buffer deadlocks the HTTP server after the first few requests.

## Promoted `experiments/thai-ocr/synth_gen.py` reproducibility drift vs original `V4.2` (2026-12-29)
- **Symptom:** Retraining PaddleOCR `th_PP-OCRv5_mobile_rec` from the promoted `experiments/thai-ocr/synth_gen.py` (`Synth V4.3` & surgical `Synth V4.3b`) hit `21/21` `7-Eleven` headers and `12/12` chevrons, but collapsed `0.00N` (`zero_00n=0, oon=12–63`) and 7-Eleven payment (`0/13`) even when keeping rendering untouched on prices/payments.
- **Cause:** Three omissions introduced during the clean rewrite of `synth_gen.py` vs the original `gen_synth_v4_2.py` that built `.tmp/paddle_rec_ft/synth_data_v4_2`: (1) `fmt_money()` generated `f"0.00{rng.randint(1, 9)}"` (`0.001–0.009`) instead of literal tax-flag letters `0.00N`/`0.00T`/`0.00B` (`0` vs `1,131` samples); (2) `THAI_SARA_E_CONTRAST`, `THAI_UU_VS_U_CONTRAST`, 85-entry `PAYMENT_PHRASES`, and Windows receipt fonts (`Leelawadee UI`, `Consolas`, `Courier New`) were stripped; (3) `render_crop()` padded `logical` line height instead of tight `ink` extents (`pango_layout_get_pixel_extents`).
- **Avoid:** Fixed 2026-12-29: `experiments/thai-ocr/synth_gen.py` is synced back to the exact `V4.2` pools, literal `0.00N`/`0.00T` formatting, Fontconfig custom dirs, fail-closed `--dict`, and tight `ink`-extent cropping (`test_synth_pipeline.py` now enforces exact pool sizes, `0.00N`, tight-ink geometry, and missing-`--dict` failure). Keep those invariants intact before any future retrain.
- **Verify:** `python -m unittest -v experiments/thai-ocr/test_synth_pipeline.py` (`19/19` pass) and compare `0.00N` counts in `train_list.txt` (`986` in `synth_data_v4_2` vs `0` in `synth_data_v4_3b`).

## `bench_v3` / `bench_cap` audit traps: `__main__` self-tests, `length` zeroing, & external server metadata (2026-12-29)
- **Symptom:** (1) `a100_qwen4_ud35_iq4xs` failed `hc_expr_eval` with `code did not run: ValueError` even though its parser functions were valid; (2) `a100_gemma4_26b_q3km` passed visible + `5/5` hidden tests on `va_csv_pipeline` yet scored `0.0`; (3) external `--base-url` runs record `reasoning_budget: null` and `ctx: null` in JSON metadata.
- **Cause:** `bench_cap.run_python_tests` runs candidate code as `__main__`, so a buggy `if __name__ == "__main__"` self-test aborts before hidden tests; `bench_v3` / `compare.py` forces score `0` when any turn ends with `finish_reason="length"`; and external servers don't expose launch flags to `bench_v3.py`.
- **Avoid:** Always inspect failing transcripts and `.server.log` (not just pass counts or JSON metadata) when auditing `bench_v3` runs, compare both pass count and `mean_score` (D-040), and echo `llama-server --version` plus the exact server launch command into the `.server.log` header (Colab `llama-server` logs omit build version and `-ctk`/`-ctv`/`--reasoning-budget` CLI flags).
- **Verify:** `experiments/llm-capability/out/v3_colab_opt2/a100_{qwen4_ud35_iq4xs,gemma4_26b_q3km}_r3072_gp_t0_s42.{json,server.log}` and `a100_gemma4_26b_q3km_r3072_gp_3seed.server.log` (D-041).

## `strata-relic v0.2.0` portable server lockdown & low-RAM expert-cache collapse (2026-12-29)
- **Symptom:** Launching `bin/strata-relic-v0.2.0/serve/server.py` with a custom JSON config exits immediately (`Use a fresh engine configuration from launch.cmd.`), or with a native IQ pack exits (`pack is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK`), or when host RAM has only `~2.9 GiB` free decodes at `5.9–6.9 tok/s` while reading `18–21 GB` from SSD over 300 tokens.
- **Cause:** `serve/portable.py` strictly whitelists config keys (requiring `arch="qwen4exp_q4_lite"`, `dll=root`, no `--serve` in `args`, `tokenizer` under `root/models/.../tokenizer`, `log` under `root/run/...`, and rejecting `reasoning_effort`/`reasoning_budget_tokens` in JSON); native IQ packs require `--spec >= 2` (falling back to suffix drafts without a DFlash-2 `.pack`); and SM86 auto-switches enable `ADAPT_FETCH` by default (non-bit-identical unless `STRATA_ADAPT_FETCH=0`). On 15.2 GB RAM with heavy background apps leaving `<3 GiB` free, `--expert-cache auto` shrinks resident RAM experts to `0.47–1.21 GiB`, forcing `~15%` of routed experts to hit NVMe every token.
- **Avoid:** Close heavy RAM consumers (leaving `>=8 GiB` free) before benchmarking `strata-relic v0.2.0` locally, avoid `--kv-resident 20480` on short `32K` runs (keeps pinned KV out of RAM), and set `STRATA_ADAPT_FETCH=0` for deterministic comparisons. For custom reasoning-budget/MCP server control or source-level engine work, build from the MIT upstream repo rather than the locked `portable.py` wrapper.
- **Verify:** `experiments/llm-capability/out/probe_strata_relic_v020.json` and `bin/strata-relic-v0.2.0/serve/portable.py`.

## `Gemma 4 26B` `ffn_down_exps` `ne0=704` & local Windows `sm_86` build toolchain (2026-12-29)
> Update 2026-12-29: Dry-building `bin/polystrata-src` locally proved CUDA `12.4.131` + VS 2022 `17.10` (`MSVC 14.40.33807`) is unusable for C++20 `.cu` builds — `nvcc 12.4` `cudafe++` crashes with `0xC0000409` on MSVC `14.40`'s C++20 STL headers under `-std=c++20`, while `-DCMAKE_CUDA_STANDARD=17` fails on `iq_kernels.cu`/`moe_mxfp8.cu`/`moe_p1a.cu` C++20 template lambdas (`[&]<int...>`). Both `PolyStrata v0.2.20-poly.18` (`BUILD.json`) and `Basalt-Ampere` (`release.yml`) build with **CUDA `13.0.2`** (driver `621.47` supports CUDA `13.5`). **CUDA `13.0.2` silent-install trap (verified 2026-12-29):** CUDA 13.0 split `include/crt/host_config.h` into `crt_13.0` and `nvvm/bin/cicc.exe` + `libdevice.10.bc` into `nvvm_13.0` (separate from `nvcc_13.0`), and `cuda_13.0.2_windows_network.exe -s` returns to the prompt immediately while `setup.exe` runs silently in the background (use `Start-Process ... -Wait -PassThru` to wait and capture `ExitCode`). Passing `-s nvcc_13.0 crt_13.0 nvvm_13.0 cudart_13.0 cublas_13.0 cublas_dev_13.0 curand_dev_13.0 visual_studio_integration_13.0` installed CUDA `13.0.88` and built `bin/polystrata-src` (`18adb51`) cleanly (`130/130`, `0` errors, `93.5 MB` `strata-poly.exe`, `sm_86`, `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64` on `PATH` for runtime DLLs). Update VS 2022 to `17.14+` (`MSVC >= 19.44`) later if ever compiling `basalt-ampere-src`.
- **Symptom:** (1) Every sub-11 GiB Gemma 4 26B GGUF (`UD-IQ3_S`, `UD-Q2_K_XL`, `UD-IQ2_M`, Bartowski `IQ2_S`) keeps `blk.*.ffn_down_exps.weight` at `IQ4_NL` (`3.99 GiB`, 4.5 bpw) while compressing only `ffn_gate_up_exps`; (2) `where nvcc`, `where cmake`, and `where ninja` all fail in default shells, and `basalt-ampere-src` CMake fails version checks.
- **Cause:** `blk.*.ffn_down_exps.weight` has `dims=(704, 2816, 128)` (`704 % 256 != 0`, `704 % 32 == 0`), so no 256-element superblock quant (`IQ2_*`, `IQ3_*`, `Q2_K`, `Q3_K`, `IQ4_XS`) can quantize it in standard GGUF — only 32-element block types (`IQ4_NL`, `MXFP4` `3.77 GiB`, `Q4_0`, `Q8_0`). On this laptop, CUDA `12.4` (`nvcc 12.4.131`), VS 2022 Community MSVC `14.40.33807`, CMake `3.28.3`, and Ninja `1.11.0` are installed under `C:\Program Files\...` (off `PATH`), which satisfies `bin/polystrata-src` (`CMake >= 3.24` + CUDA 12) but is below `bin/basalt-ampere-src` (`CMake >= 3.30` + CUDA 13).
- **Avoid:** When planning custom Gemma 4 26B quants, budget `3.77–3.99 GiB` for `ffn_down_exps` (`MXFP4`/`IQ4_NL`) and reclaim VRAM via `Q6_K`/`Q5_K` `attn_*` + `dense_ffn` (`0.31–0.55 GiB` freed directly into `PolyStrata`'s VRAM expert pool). For local `polystrata-src` Windows `sm_86` builds, pass explicit VS CMake/Ninja and CUDA `13.0` `nvcc` paths (`-DCMAKE_CUDA_ARCHITECTURES=86`).
- **Verify:** `models/gguf/gemma-4-26B-A4B-it-UD-Q3_K_M/gemma-4-26B-A4B-it-UD-Q3_K_M.gguf` tensor header (`dims=(704, 2816, 128)`) and `bin/polystrata/v0.2.20-poly.18/BUILD.json`.

## `PolyStrata v0.2.20-poly.18` `--kv` arch flags, `Qwen4` `--kv q8_0` thinking-ON doorbell spin, & Windows `RouterLookahead` (2026-12-29)
> Update 2026-12-30: Even hardened `bellfix v2` (`STRATA_POLY_BELL=1`) reproduced the `100% GPU` (`53.1 W`) silent hang on `s202` thinking token `56` (`510+ s`, zero watchdog error) after finishing `s101` (`37/45`). Always set **`STRATA_POLY_BELL=0`** (paired with `STRATA_PLE_THREADS=11`, `--expert-swaps 16`, `--conversation-cache-min-free-mib 1024`) for `Qwen4 --kv q8_0` thinking-ON — verified `0` hangs / `0` truncs across all 135 tasks (`37.00/45`, `103–114 tok/s`, `~57 GiB/seed`, D-045).
- **Symptom:** (1) `strata-poly.exe --kv k8v4` exits with code 2 (`unknown format`), and `--kv int8k` exits on `Qwen4` (`int8 and int8k are Gemma 4's; use --kv q8_0`); (2) running shipped `poly.18` on `Qwen4` with `--kv q8_0` and thinking ON (`reasoning_effort="low"`, `--reasoning-budget-tokens 3072`) ran 13 requests at `90–122 tok/s` then froze at thinking token `1459` on `vc_patch_apply` with `100%` GPU utilization (`52 W`) for >8 min (`8.71 GiB` RAM free, no 60 s timeout error); (3) on `vc_regex_escape` (`t=0`), greedy repetition (`'/a'` × 256) ends as `length` via `repeat_stop_tokens`.
- **Cause:** `PolyStrata` separates Gemma 4 KV formats (`int8`/`int8k`) from `qwen4exp` (`q8_0`/`nvfp4`/`q4_0`). Source investigation of `bin/polystrata-src` traced the silent low-power `100% GPU` hang to device-side doorbell spin `bell_wait_ge` (`bell.cuh:46-60`, `__nanosleep(500)`, no GPU timeout): `Engine::bell_serve()` (`engine.cpp:19807-19895`) is the only host path that acks the doorbell and holds the 60 s watchdog, while multiple blocking `cudaStreamSynchronize`/`cudaEventSynchronize` sites (rollback catches, `stage`/`stage_rest`/`gather_slot`, `moe_agg`, router `ev_` waits) bypassed it (`trim_kv` at `main.cpp:1287` was a red herring, and soft think-bias starts at 85% = `2611/3072`). Separately, `mtp.cpp:1925–1971` is PLE n-gram prefetch only (Gemma 4 `--draft-model` is in `gemma4.cpp`); routed-expert lookahead (`RouterLookahead` in `core/expert_source.cpp:3561,5436–5441`) is unused by `engine/src/poly/` (`qwen4exp`/`gemma4`), has Linux-only `set_io_prefetch` (`warm()` is advisory `PrefetchVirtualMemory` on Windows), and its `min(n_tok, 8)` clamp is a no-op on 8-row CUDA builds (`--spec 8` = 1 base + 7 drafts, `kWindowMaxT=8`; only truncates 16-row HIP `--batch`).
- **Avoid:** On shipped `poly.18`, use `--kv q8_0` on `Qwen4` only for **thinking-OFF** (`34/45` @ `103.7 tok/s`, `0` hangs); disabling doorbell via `STRATA_POLY_BELL=0` costs `-13%` decode (`112.78 → 98.17 tok/s` on 6 `vc_*` tasks). In local `bin/polystrata-src/engine/src/poly/engine.cpp` (`sm_86` build, D-043), guarding 19 sync/catch sites with `bell_serve()`/`bell_unwind()` passed greedy `t=0` 45-task thinking-ON `bench_v3` (`35/45`, mean `0.924`, `113.95 tok/s`, `64.2 GB` NVMe), **but reproduced the >60 s `100% GPU` (`53–54 W`) silent hang on sampled `t=0.25` seed 101 at token 233** (`88+ s`, zero watchdog error) due to remaining unguarded raw `cudaEventSynchronize` sites (`engine.cpp:15791` `shrink_host_ram()`, `qwen4.cpp:4053,14378-14418,14865`, `engine.cpp:28949,31680`), watchdog blind spots (`make_pool_wait` `19954-19976`, `bell_unwind()` `19925`), and the 2-slot `dslot[s&1u]` deferred-bell ring (`kernels.cu:5073`). Use `Basalt-Ampere v0.11 --kv k8v4` for reliable `0`-hang thinking-ON, or set `STRATA_POLY_BELL=0` (`~98 tok/s`) on `PolyStrata --kv q8_0` thinking-ON. Note also `PolyStrata` omits `usage.reasoning_tokens` (`None` in `bench_v3` JSON; inspect `reasoning_content`/`transcript` or `.server.log`).
- **Verify:** `experiments/llm-capability/out/v3_poly18_q8_0_qwen4_{t0_s42,rlow_b3072_t0_s42}.{server.log,engine.log}`, `experiments/llm-capability/out/probe_sm86_q8_rlow_bell_{on,off}.{json,engine.log}`, `experiments/llm-capability/out/v3_poly_sm86_bellfix_q8_0_qwen4_rlow_b3072_{t0_s42,gp_3seed}.{server.log,engine.log}`, and `git -C bin/polystrata-src diff` (D-042, D-043).

## Colab ghost `Unknown notebook | GPU` session, `/tun/m/assign` `HTTP 503`, & Web UI T4 fallback (2026-12-29)
- **Symptom:** `colab_pub.py create` returns `Precondition check failed` (`AssignFailure [4]`) after `43–50 s` for both `A100` (`SHAPE_STANDARD` / `SHAPE_HIGHMEM`) and `L4`, and `colab --logtostderr new --gpu A100` returns `POST /tun/m/assign` `HTTP 503 Service Unavailable`, even though `colab_pub.py list`, `colab sessions`, Web UI `Manage sessions` (`No active sessions`), and `/tun/m/ccu-info` (`assignmentsCount: 0`, `eligibleGpus: ["G4","A100","L4","T4"]`) report zero active sessions and CPU runtimes allocate in 1 s. Under pool exhaustion, selecting A100 or L4 in Colab Web UI silently falls back to Tesla T4 (`15 GB` VRAM, `12.7 GB` RAM, `2` vCPU), which drops/resets mid-compile of `llama.cpp` `ggml-cuda`.
- **Cause:** Either a disconnected ghost `Unknown notebook | GPU` session (visible only in Colab Web UI `Runtime -> Manage sessions`) or genuine A100/L4 pool exhaustion during peak hours: earlier on 2026-12-29 Web UI connected cleanly to an L4 (`52.96 GB RAM`), ruling out account denylist (`outcome: 5`), while later at 23:00 ICT both A100 and L4 fell back to T4 in Web UI too.
- **Avoid:** Check `https://colab.research.google.com/` → `Runtime -> Manage sessions` for ghost sessions; **never loop automated `create_runtime` / `colab new` retries** (rapid failed `/tun/m/assign` calls risk tripping instant `outcome: 5` `DENYLISTED`). Do not compile `llama.cpp` CUDA on a 2-vCPU / 12 GB RAM T4 fallback; terminate the T4 session and wait for off-peak L4/A100 availability (or connect via `colab-mcp` `open_colab_browser_connection` once L4/A100 allocates).
- **Verify:** `colab --logtostderr usage`, Colab Web UI `Manage sessions` (`No active sessions`) + single Web UI L4/T4 checks (`2026-12-29`).

## `PolyStrata` cold-start PCIe H2D probe clamps `--expert-swaps` to `8` (fixed `kSwapPins=2` cost) (2026-12-30)
- **Symptom:** On RTX 3070 Laptop, `strata-poly.exe` logs `STRATA_POLY_TRIM_STACK: PCIe H2D probe 1.7–3.4 GB/s -> expert swaps 8 (base 64)` on some launches (while identical commands measure `13.3–13.4 GB/s` on other launches), permanently throttling dynamic expert swaps for the whole session.
- **Cause:** `probe_h2d_gbps()` (`bin/polystrata-src/engine/src/poly/engine.cpp:11585–11626`) runs a tiny 16 MiB H2D burst at init when the laptop dGPU can still be in a transient low-power PCIe P-state. Meanwhile `start_swaps()` (`engine.hpp:3378`, `engine.cpp:9396–9398`) allocates only **`kSwapPins = 2` fixed pinned host buffers** (`3.38 MiB` total on `Qwen4`, `8.04 MiB` on `Gemma 4 26B`) regardless of `N` — `--expert-swaps N` only sizes the small descriptor array and caps in-flight uploads (`0` extra VRAM/RAM per swap slot).
- **Avoid:** Pass `--expert-swaps 32` (or `64`) explicitly in engine args (`engine.cpp:13786` skips the probe whenever `opt_.expert_swaps >= 0`). Leave `VRAM pressure guard` and `host RAM trim` alone (they prevent WDDM spillover), and keep `STRATA_POLY_AHEAD` off (upstream notes `15–20%` slower decode on WDDM).
- **Verify:** `bin/polystrata-src/engine/src/poly/engine.cpp:9396–9398,11585–11626,13786` and `experiments/llm-capability/out/v3_poly_sm86_bell0_q8_0_qwen4_rlow_b3072_gp_3seed.engine.log`.

## `PolyStrata` `gemma4` `sm_86` quant rules, `247.5 GB` cold-expert spill, & thinking-only loop recovery (2026-12-30)
> Update 2026-12-30 (Full 45-task run & CUDA lib dir): On a full 45-task `Gemma 4 26B` run starting at `8.09 GiB` free RAM (vs `9.0 GiB` in the 3-task sweep), `--ram-experts-mib 5120` + `--conversation-cache-min-free-mib 1024` still cut NVMe wear `-31.1%` (`170.6` vs `247.5 GB`) and trims `366 → 23`, but briefly hit `min_avail_ram=0.0 MB` during sustained coding (`+113.5 s` coding wall, `68–75 tok/s` vs `83–93` on D-040), neutralizing the fused-MoE wall speedup (`2405.2` vs `2367.3 s` total, even though Research `-8.4%` and Tools `-19.8%` sped up). Start `ram=5120` runs with `>= 9.0 GiB` free RAM (or use `4608`/smaller quant when `~8 GiB` free). Also note `.venv\polystrata\Lib\site-packages\nvidia\cu13\bin\x86_64` uses `x86_64` (unlike system CUDA toolkit `CUDA\v13.0\bin\x64`); keep venv `x86_64` first in `lib_dirs` and `PATH` so launchers match the benchmarked cuBLAS DLLs, and note `serve.server` `/health` returns `{"status":"ok","loaded":bool}` — wait for `loaded == true`.
> Update 2026-12-30: Verified locally in `sweep_poly_knobs.py` (`9.0 GiB` free RAM, `experiments/llm-capability/out/sweep_poly_knobs_summary.md`): lowering `--conversation-cache-min-free-mib 1024` at `--ram-experts-mib 4096` **worsened** Gemma 4 (`0 MB` minRAM, `45–75 GiB` disk) when OS file-cache pressure triggered trims, whereas raising **`--ram-experts-mib 5120`** alongside `--conversation-cache-min-free-mib 1024 --expert-swaps 32` + `sm_86` fused MoE (`STRATA_POLY_MOE_FUSED=1`) held `5.0 / 5.8 GiB` cold experts in managed RAM, eliminating trims (`0` RAM trims, `0` VRAM guards), lifting `minRAM` to **`2,033 MB`**, and cutting disk wear to **`71.5 MB/100 tok`** (`7.55 GiB` / `86.9 tok/s` / `138.3 s`). Also note `Split<20>` (`IQ4_NL`) / `Split<39>` (`MXFP4`) in `moe_grouped.cu` require `__fmul_rn(d, static_cast<float>(sumi))` on CUDA (matching `Split<23>`) to avoid `1-ULP` NVCC `FFMA` contraction when `n_items > 32` (`704 / 32 * 2 = 44`).
- **Symptom:** (1) Attempting 256-block quants (`IQ2_*`, `IQ3_*`, `Q2_K`–`Q6_K`) on `Gemma 4 26B` `ffn_down_exps` fails at load; (2) local `Gemma 4 26B UD-Q3_K_M` (`11.85 GiB`) reads `247.5 GB` from NVMe over 45 tasks even with `gemma4.prof` populated (`3,820/3,840` entries), logging dozens of `host RAM recovered after engine trim: ... (floor 3072 MiB)` lines (`176×` on `Qwen4` seed 101); (3) `"reasoning_loop_recovery": "wrap"` does not stop Gemma 4's `8192`-cap `# Wait...` answer-channel loops, and `PolyStrata` strips model-card `presence_penalty` whenever requests send `temperature=0`; (4) `--kv int8k` uses *more* VRAM than `--kv int8`, and `cuobjdump` stack trimming saves `0 B` on `sm_86`.
- **Cause:** `cpu_expert_types_ok` (`poly/cpu_experts.cpp:553–565`, `engine.cpp:6705`) rejects 256-blk types on `ne0=704` (`ffn_down_exps` must stay 32-blk: `IQ4_NL`, `MXFP4`, `Q8_0`, `Q4_0`/`Q5_0`/`Q5_1`/`Q2_0`, while `ffn_gate_up_exps` supports all `IQ2`/`IQ3`/`Q2_K`–`Q6_K`; upstream `poly_moe_fused_run` silently skipped **all** 4-bit `gemma4` quants because `engine.cpp:19309` gated out `gelu_` and `moe_grouped.cu` lacked `Fmt<20>`/`Fmt<39>` — fixed locally in `.tmp/polystrata-build-sm86/strata-poly.exe`, D-044; MTP drafter is quant-independent and defaults to `--mtp-window 4` on `gemma4` vs `8` on `qwen4`, `main.cpp:8715`). On Windows, `soft_mmap_` (`cold_budget.hpp:29-32`, default for `--ram-experts-mib >= 0` unless `STRATA_COLD_POOL=1`/`--pool-uncached`; note `STRATA_POLY_STAGE_UNCACHED=1` requires `O_DIRECT`/`F_NOCACHE` and is a no-op on Windows, `engine.cpp:16020-16022`) enforces `soft_floor = 3072 MiB` from default `--conversation-cache-min-free-mib 2560` (`poly_memory_defaults.hpp:12`): every 5 s below `3072 MiB` free RAM, `shrink_host_ram()` → `trim_mapped_experts(true)` calls `VirtualUnlock` on **both cold and hot (`kept_`) mapped experts** (`engine.cpp:869-878,15739-15753`), causing repeated NVMe re-faults on top of `UD-Q3_K_M`'s `~1.74 GiB` cold-expert spill (no hard code clamp on explicit `--ram-experts-mib`, only an adaptive `1 GiB` swap floor at `engine.cpp:12456-12478`). `--kv int8k` leaves V in FP16 (`3.0625` vs `2.125 B/elem`, `+44%` more KV VRAM than `--kv int8`, `gemma4.cpp:272,302-309`), and scanning all `3,864` `sm_86` functions with CUDA `13.0.85` `cuobjdump` yields `max_stack = 1,336 B` (`native_mmvq_il_pf_kernel<IlQ5K>`) → limit `1,344 B > 1,024 B` default (`0 B` trimmed). In `terminal/serve/server.py:15021–15024`, `reasoning_loop_recovery` runs only while `parser.state == "reasoning"`, `DegenerateLoopGuard` (`base.py:221`) catches only structural/tool-tag storms, and `_HESITATION_NON_PROSE_RE` (`base.py:349`) skips `#` comments/code/bullets (offline answer-channel reuse scored `0/21` hesitation TP and `11/21` repeat-coverage TP cutting open fences). Also note `bench_v3.py:200-202` zeroes any truncated task even when all hidden tests pass, and `llama-server` verbosity-3 logs omit tensor quant/VRAM load lines.
- **Avoid:** Keep `--kv int8` on 8 GB VRAM; test `--conversation-cache-min-free-mib 1024` (or `STRATA_COLD_POOL=1`) and `--mtp-window {6,8}` to cut Windows `VirtualUnlock` NVMe thrash and amortize expert reads; use smaller sub-10.8 GiB Gemma 4 quants (Part B or custom `MXFP4` `ffn_down_exps` + `IQ3_XXS`/`IQ2_S` `gate_up` + `Q5_K`/`Q6_K` attn/dense via ungated `unsloth/gemma-4-26B-A4B-it-GGUF` BF16 + `imatrix_unsloth.gguf_file`); and test explicit `bench_v3.py --presence-penalty` / `--penalty-last-n` (verified forwarded by `serve/server.py:3335–3351`) or `reasoning_budget_tokens=4608` rather than extending `server.py`'s existing detector.
- **Verify:** `bin/polystrata-src/engine/src/poly/{cpu_experts.cpp,native_mmvq.cu,gemma4.cpp,engine.cpp,main.cpp}`, `bin/polystrata-src/terminal/serve/{server.py,base.py}`, `packs/polystrata-gemma4-26b-q3km/gemma4.prof`.

## `PolyStrata` Windows/CUDA env no-ops, in-place `--expert-profile` mutation, & RAM-trim soft floor (2026-12-30)
- **Symptom:** Tuning sweeps on Windows + CUDA (`sm_86`) see zero effect from `STRATA_WIN_DIRECT_UPLOAD`, `STRATA_PINNED_UPLOAD`, `STRATA_POOL_UNCACHED`, `STRATA_AUTO_WINDOW`, `STRATA_POLY_PIN_WORKERS`, `STRATA_POLY_WDDM_RESERVE_FLOOR_MIB`, `STRATA_WDDM_MARGIN_MIB`, or `STRATA_POLY_BELL` on Gemma 4; sequential sweep cases silently mutate `--expert-profile` in place; and `Gemma 4` (`--ram-experts-mib 5120`, `--conversation-cache-min-free-mib 1024`) still trims at `8.09 GiB` starting free RAM.
- **Cause:** Source audit of `bin/polystrata-src` (`18adb51`) confirmed: (1) `STRATA_WIN_DIRECT_UPLOAD`/`STRATA_PINNED_UPLOAD` are AMD/HIP-only (`_WIN32 && STRATA_USE_HIP`, `engine.cpp:7428–7462`); `STRATA_POOL_UNCACHED` lacks `O_DIRECT`/`F_NOCACHE` on MSVC and still uses cached `ReadFile` (`engine.cpp:13711–13718,16033–16057`); `STRATA_AUTO_WINDOW` is Metal-only (`engine.cpp:13512–13544`); `STRATA_POLY_PIN_WORKERS` is Linux-only (`cpu_experts.cpp:266–281`); `STRATA_POLY_WDDM_RESERVE_FLOOR_MIB` only applies when `--vram-reserve-mib < 0` (`engine.cpp:8436–8442`) and `STRATA_WDDM_MARGIN_MIB` is bypassed by `--vram-physical` (`engine.cpp:2403–2413`); `Gemma4` never overrides `bells()` (`engine.hpp:1489`), so `STRATA_POLY_BELL` is a no-op on Gemma 4; and `STRATA_READ_AHEAD` defaults **ON** on Windows through the cached file handle (`engine.cpp:748–772`). (2) There is no `--expert-profile-save` flag — `--expert-profile FILE` is read at load and atomically rewritten in place every `<= 10 s` under `--serve` and on clean exit (`main.cpp:242,7770–7777,9675`). (3) `--conversation-cache-min-free-mib 1024` sets a soft floor of `1,280 MiB` (`min_free + min(512, min_free/4)`, polled every `250 ms`, `conversation_memory.hpp:210–234`), so `8.09 GiB` free RAM minus `5,120 MiB` RAM experts plus mapped dense/PLE/KV pages repeatedly crosses `1,280 MiB`. (4) On MSVC, `cpu_experts.cpp` compiles without `/arch:AVX2` (SSE2 for scalar activation loops; AVX2/FMA lives in `strata_quant` + `cpu_iq*` TUs), and upstream `dot_avx2.cpp` lacked `dot_x4` and `avx2_dot_rows` for `IQ4_NL`/`MXFP4` (added locally in uncommitted `bin/polystrata-src`; note pre-existing `poly_cpu_x4_test.exe` exits 1 unless `STRATA_POLY_CPU_IQ8=0` due to upstream `iq2_xs`/`iq3_s` IQ8 diffs).
- **Avoid:** Skip those Windows/CUDA no-op knobs; pass `--vram-reserve-mib` explicitly (`256` vs `384`) and `--mtp-window` explicitly; copy `--expert-profile` to a per-case snapshot before A/B sweeps; and test `STRATA_READ_AHEAD=0` / `ram=4608` / `STRATA_COLD_POOL=1` when starting near `8 GiB` free RAM.
- **Verify:** `bin/polystrata-src/engine/src/poly/{engine.cpp,engine.hpp,main.cpp,cpu_experts.cpp,conversation_memory.hpp,gemma4.hpp}` and `bin/polystrata-src/engine/src/quant/x86/dot_avx2.cpp`.

## `PolyStrata` `sm_86` Track B sweep traps: `VRAM pressure guard` (`reserve/2`), OS page-cache bias, Zen 3+ `256-blk` AVX2 `dot_x4`, & un-graphed `Gemma4::draft_step` (2026-12-30)
> Update 2026-12-31 (Phase 3 profiler & guided sweep on `.tmp/polystrata-build-sm86/strata-poly.exe`): `STRATA_POLY_STEP_PROFILE=1` showed `VRAM pressure guard` costs only `0.015–0.022 ms/st` directly on Qwen4 (`cpu` `9.5–16.7` + `route` `9.8–20.3` + `draft` `3.0–4.6 ms/st` dominate), Gemma 4 `--mtp-window 6` still hit `19` VRAM guards at `--vram-reserve-mib 448` (`44.72 ms/st`), and `STRATA_QWEN4_PLE_AHEAD=1` regressed Qwen4 (`35.75` vs `33.48 ms/st`). Setting `STRATA_POLY_CPU_SPIN_US=0` with `--ram-experts-mib 4608` gave Gemma 4's best low-trim probe (`39.70 ms/st`, `90.65 tok/s`, `0` trims, `0` VRAM guards, `2.50 MB/st` NVMe, `2,154 MB` minRAM vs default spin `46.20 ms/st`, `2` trims, `256 MB` minRAM). `Gemma4::draft_step` CUDA graph + `dense_ffn_fused` cut `draft_ms/st` `-23%` to `-25%` (`4.56→3.42` / `4.05→3.12 ms/st`), and `Gemma4::repack_q8_planes()` (`197` tensors, `1,639.8 MiB`, `0 MiB` extra VRAM) + fused QKV/`q8_` MLP cut `route_wait_ms` `-1.15 ms/st` (`18.36→17.21`) and `draft_ms` `-0.20 ms/st` (`-28.5%` total draft reduction) with `+9.0%` 3.3K prefill (`809.9→882.9 tok/s`), though host RAM trims near the `1,280 MiB` floor still swing total `ms/st` by `±1–2 ms/st`. Evidence: `experiments/llm-capability/out/{profile_p3/profile_p3_metrics.json,sweep_p3_guided/sweep_p3_guided_metrics.json,ab_g4_q8planes/ab_g4_q8planes_metrics.json}`.
- **Symptom:** (1) On `Qwen4` (`--vram-physical --vram-reserve-mib 384`), `VRAM pressure guard` fires `22–35×` per 3-task run (`card_free(nvml)=181 MiB < 192 MiB`), and on `Gemma 4`, `--mtp-window 6` / `8` jumps VRAM guards `0 → 22–26` while slowing decode step time (`41.5 → 44.6–49.7 ms/step`); (2) a forward-only 3-task sweep showed an apparent `-15%` (`36.1 → 30.7 ms/step`) win on `Qwen4` (`MOE_HOST_FUSED` + AVX2 `dot_iq2_xxs_q8_K_opt`) that disappeared in a reverse-order warm-cache A/B (`2-run mean` `33.8–34.4 ms/step` across all 4 configs; `q4_pre_trackb` hit `32.08 ms/step` and `2.06 MB/step` when run 4th on warm cache); (3) all `256-blk` AVX2 `dot_x4` kernels (`IQ2_XXS`, `IQ3_XXS`, `Q3_K`, `Q4_K`, `IQ4_XS`) regress `15–28%` from DRAM on Ryzen 7 6800H, and `dot_avx2.cpp:1676` dispatches `IQ3_XXS` to `dot_iq3_xxs_q8_K_opt` (`3.67/3.63 GB/s`), which trails original `dot_iq3_xxs_q8_K` (`3.94/4.74 GB/s`) on Zen 3+.
- **Cause:** Under `--vram-physical`, `compute_wddm_runtime_margins` (`wddm_runtime_floor.hpp:43–62`) sets `shrink_mib = max(reserve/2, 64) = 192 MiB` checked every `120 ms` against `card_free(nvml)`; post-load graphs/KV/draft consume `~203 MiB`, dropping free VRAM to `181 MiB` (`11 MiB` under `192`) and repeatedly shrinking `arena`/`vpool` (`--vram-reserve-mib 256` worsens it: `56 < 128 MiB`). On 15.2 GB RAM, OS standby file-cache warmth and host RAM trims swing 3-task step latency by `±6 ms/step` (`±18%`), masking smaller kernel deltas unless sweeps are interleaved/reversed and normalized by `ms/step = gen_ms / (gen_tok - acc_tok)`. In AVX2 `256-blk` `dot_x4`, 8 `Q8_K` YMM vectors + 4 row accumulators spill past 16 YMM registers while `Q8_K` already fits in 32 KB L1D. On `Gemma 4`, `Gemma4::draft_step` (`gemma4.cpp:990–1034`) runs raw un-graphed `lin`/`attend_int8`/`geglu` launches (without `dense_ffn_fused` or CUDA graph capture). Also note `STRATA_QWEN4_PLE_AHEAD` defaults OFF on Win32 (`qwen4.cpp:710`), `STRATA_POLY_DENSE_TC`/`Q8_TC` are prefill-only (`n >= 128`), and `DMTP_*`/`GR_*` knobs are Qwen4-only.
- **Avoid:** Compare `PolyStrata` sweeps by `ms/step` (independent of MTP acceptance luck) with reverse/interleaved warm-cache A/B before claiming a speedup; test higher `--vram-reserve-mib` (`448`/`512`) rather than `256` to stop `192 MiB` guard churn; keep `Gemma 4` at default `--mtp-window 4` until VRAM guards are cleared; reject `NT512`, `STAGE_NEXT`, `COLD_POOL`, `READ_AHEAD=0`, Qwen4 `ram=3584`, and `256-blk` AVX2 `dot_x4` on Zen 3+.
- **Verify:** `experiments/llm-capability/out/sweep_sm86_opt_summary.md`, `experiments/llm-capability/out/sweep_sm86_opt_r2/`, `bin/polystrata-src/engine/src/poly/{engine.cpp,gemma4.cpp,qwen4.cpp,wddm_runtime_floor.hpp}`, and `bin/polystrata-src/engine/src/quant/x86/dot_avx2.cpp`.
