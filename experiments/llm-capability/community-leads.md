# Community leads — Qwen4-35B-A3B on small GPUs (Reddit, Dec 2026)

Status: current, checked 2026-12-16

Claims from six Reddit threads, checked three ways: Claude's reading, a Claude web-research agent (GitHub / Hugging Face pages), and Gemini Neon through `agy` (web search, three rounds until we agreed). Local evidence from this laptop wins over both.

**Verdicts:** **VERIFIED** (primary source or local check agrees) · **UNVERIFIED** (single source, can't check by reading) · **CORRECTED** (claim wrong or misleading as stated) · **TEST** (only a run on this laptop settles it; see the queue at the bottom).

## Sources

| ID | Thread | Hardware | Post |
|---|---|---|---|
| T1 | Qwen4 35B setup for 8 GB VRAM + 32 GB RAM, ~50–60 t/s at 171K+ ctx | RTX 5060 Mobile 8 GB, 32 GB DDR5, Linux | [r/LocalLLaMA 1ygf86y](https://www.reddit.com/r/LocalLLaMA/comments/1ygf86y/) |
| T2 | Guide: Qwen4-35B-A3B up to 195 tok/s on RTX 3060 12 GB + 16 GB RAM | RTX 3060 12 GB, 16 GB single-channel DDR4, Linux | [r/LocalLLaMA 1yi5so0](https://www.reddit.com/r/LocalLLaMA/comments/1yi5so0/) |
| T3 | Strata ported to GTX 1080 Ti (sm_61), Qwen4-35B IQ4_XS ~82 tok/s, 256K ctx | GTX 1080 Ti 11 GB, 32 GB RAM | [r/LocalLLaMA 1yguc6l](https://www.reddit.com/r/LocalLLaMA/comments/1yguc6l/) |
| T4 | Qwen3.8 Flash-Next still beats Qwen4-35B-A3B on hard tasks, 693 runs | RTX 5080 16 GB, 128 GB RAM, Linux | [r/Qwen_AI 1yiph7a](https://www.reddit.com/r/Qwen_AI/comments/1yiph7a/) (crosspost of the r/LocalLLM post) |
| T5 | Are my expectations high or am I an idiot? (local Qwen vs Codex for coding) | M1 Max 64 GB, LM Studio | [r/LocalLLM 1yh0hvj](https://www.reddit.com/r/LocalLLM/comments/1yh0hvj/) |
| T6 | Best way to force a model not to use weight knowledge (fetch it outside)? | mini PC, 35B-A3B / QFN / 4B models | [r/LocalLLaMA 1yfwq2k](https://www.reddit.com/r/LocalLLaMA/comments/1yfwq2k/) |

T5 and T6 were read later from full URLs the owner sent; Gemini's earlier search-snippet summaries of them caught the gist but missed most specifics.

### More threads read later (Dec 2026), for revisiting
Cited by ID in [hard-eval.md](hard-eval.md) and `DECISIONS.md` (D-014, D-015), or read as background.

| Thread | Used for | Post |
|---|---|---|
| Qwen4-35B-A3B quantisation discovery: the trunk matters | D-015 no-go | [r/LocalLLM 1yjyil1](https://www.reddit.com/r/LocalLLM/comments/1yjyil1/) |
| Which Qwen 4 35B version are you daily driving? | D-014 (QUASAR pick, ISTA IQ3, Unbound) | [r/LocalLLaMA 1yjtzxj](https://www.reddit.com/r/LocalLLaMA/comments/1yjtzxj/) |
| Qwen 4 35B vs Qwen3.8 Flash-Next on real work (T4 original) | T4 | [r/LocalLLM 1yfw8qk](https://www.reddit.com/r/LocalLLM/comments/1yfw8qk/) |
| Got Basalt running standalone on an RTX 3090 | Basalt-Ampere (after driver update) | [r/LocalLLM 1yildj1](https://www.reddit.com/r/LocalLLM/comments/1yildj1/) |
| llama.cpp vs Basalt on Qwen4, RTX 5070 Ti 16 GB | engine gap | [r/LocalLLM 1ygmz2a](https://www.reddit.com/r/LocalLLM/comments/1ygmz2a/) |
| Inference engine megadebate (Strata / Basalt) | engine gap | [r/unsloth 1yg9dfu](https://www.reddit.com/r/unsloth/comments/1yg9dfu/) |
| Qwen4 finally got me to move on from llama.cpp | engine gap | [r/LocalLLaMA 1ygdctq](https://www.reddit.com/r/LocalLLaMA/comments/1ygdctq/) |
| Inference engines are becoming too fragmented | background | [r/LocalLLaMA 1y30a6x](https://www.reddit.com/r/LocalLLaMA/comments/1y30a6x/) |
| Local LLM engine that worked better for you | background | [r/LowEndLocalAI 1y53vo4](https://www.reddit.com/r/LowEndLocalAI/comments/1y53vo4/) |
| Basalt: fast Blackwell inference engine for Qwen | Basalt (RTX 50 only) | [r/LocalLLaMA 1x4xmxb](https://www.reddit.com/r/LocalLLaMA/comments/1x4xmxb/) |
| Basalt Flash-Next at 665 tok/s | Basalt (RTX 50 only) | [r/LocalLLaMA 1x223ai](https://www.reddit.com/r/LocalLLaMA/comments/1x223ai/) |
| Is there a way to disable reasoning per request? | reasoning off | [r/LocalLLaMA 1ti3fvm](https://www.reddit.com/r/LocalLLaMA/comments/1ti3fvm/) |
| (topic not recorded) | — | [r/LocalLLaMA 1sk6kst](https://www.reddit.com/r/LocalLLaMA/comments/1sk6kst/) |
| How good are local LLMs these days? (3060 Ti 8 GB: Q4 ~40 tok/s, 48K q8 KV, "run their moe cache tuning script") | expert cache lead (below) | [r/LocalLLM 1ykl2te](https://www.reddit.com/r/LocalLLM/comments/1ykl2te/) |
| Unbound vs Unsloth Qwen4-35B-A3B, language mixing | Unbound Thai check | [r/LocalLLaMA 1ykl38p](https://www.reddit.com/r/LocalLLaMA/comments/1ykl38p/) |
| Qwen4-35B-A3B on a 2020 OnePlus Nord (NVQ2 2-bit experts, 4 of 8 experts) | skip: custom engine; 4 experts costs IFEval 80→51 | [r/LocalLLaMA 1ykgrob](https://www.reddit.com/r/LocalLLaMA/comments/1ykgrob/) |
| Anyone using 2B–4B models daily? / List of local LLMs to have | background only | [r/LocalLLM 1ykqjs8](https://www.reddit.com/r/LocalLLM/comments/1ykqjs8/), [r/LocalLLM 1ykvxse](https://www.reddit.com/r/LocalLLM/comments/1ykvxse/) |
| I want to start using local LLM (beginner, RX 9070 XT) | background: LM Studio, ISTA-DASLab quants over Unsloth, Strata mentions | [r/LocalLLM 1ykjbn2](https://www.reddit.com/r/LocalLLM/comments/1ykjbn2/) |
| Overtone: real-time music restoration models | audio, not LLM: skipped for products; R&D tools noted in `sound-enhancer/notes/audio-ml-tools.md` | [r/LocalLLaMA 1yjht1l](https://www.reddit.com/r/LocalLLaMA/comments/1yjht1l/) |
| Strata on RTX 4070 Laptop 8 GB + 16 GB RAM: Compact 24–31 tok/s, `--mtp off`; Balanced streams from NVMe | Strata expectation for 16 GB RAM | [r/Qwen_AI 1ye2t2r](https://www.reddit.com/r/Qwen_AI/comments/1ye2t2r/) |
| Strata 8 GB 50 tg / 700 pp; "half of Strata's speed is tuning" | Strata vs llama.cpp | [r/LocalLLaMA 1yfjwoa](https://www.reddit.com/r/LocalLLaMA/comments/1yfjwoa/) |
| RTX 3070 laptop + 32 GB RAM, llama.cpp UD-Q4_K_XL 32 tok/s at 96K | same GPU, more RAM | [r/LocalLLaMA 1ycm5zt](https://www.reddit.com/r/LocalLLaMA/comments/1ycm5zt/) |
| RTX 3070 8 GB + 64 GB RAM: Strata 119 vs llama.cpp ~64 tok/s | RAM is the limit | [r/LocalLLM 1yiqha8](https://www.reddit.com/r/LocalLLM/comments/1yiqha8/) |
| 3060 Ti 8 GB + 64 GB RAM, Strata 58–90 tok/s | RAM is the limit | [r/LocalLLaMA 1yebxq8](https://www.reddit.com/r/LocalLLaMA/comments/1yebxq8/) |
| Basalt `mixed-gpu` (3060 as expert peer behind a Blackwell card) | Basalt background | [r/LocalLLM 1xzsdme](https://www.reddit.com/r/LocalLLM/comments/1xzsdme/) |
| I managed to fit Gemma 4 E2B into 4 GB of VRAM: [AmaFloat](https://github.com/AmaLS367/AmaFloat) (Apache-2.0), lossless BF16 codec (Huffman-coded exponent byte, ~67 % size) + own Rust/CUDA engine | no use for GGUF/IQ2 (BF16 only); its Qwen4 hot-expert VRAM cache (decayed counts, async copy, 89.8 % hits on an L40S with 38–45 GB host RAM) is a design reference | [r/LocalLLM 1yiwcj1](https://www.reddit.com/r/LocalLLM/comments/1yiwcj1/), [benchmarks](https://github.com/AmaLS367/AmaFloat/blob/master/docs/model-benchmarks.md), llama.cpp port claim [retransmit](https://github.com/mchowy-troll/retransmit) (unread) |
| `nvidia/Qwen4-35B-NVFP4` · Hugging Face | Official NVIDIA ModelOpt NVFP4 quant (400–500+ tok/s on RTX 50 / Blackwell via Basalt/vLLM/SGLang). Skip on RTX 3070 Ampere 8 GB (no native NVFP4, too large) | [r/LocalLLaMA 1yljrqm](https://www.reddit.com/r/LocalLLaMA/comments/1yljrqm/nvidiaqwen435bnvfp4_hugging_face/), [nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) |
| Engram tables can transfer across models (15× cheaper engram training) | Pretrained n-gram/engram tables transfer across models with a small per-model adapter. Background only (inference-only here; reinforces `--ple` shard modularity) | [r/LocalLLaMA 1ylj5qa](https://www.reddit.com/r/LocalLLaMA/comments/1ylj5qa/engram_tables_can_transfer_across_models_and/) |
| Cool combo: Qwen4 35b + Kiwix/Wikipedia | Offline Wikipedia ZIM (no-pic via `zim-mcp` + `supergateway` for LLM tool calls; maxi via `kiwix-serve` for human links) + `llama-server` WebUI + strict citation prompt; saved for `PLAN.md` § Later Grounding/local-RAG | [r/LocalLLaMA 1ym0tr2](https://www.reddit.com/r/LocalLLaMA/comments/1ym0tr2/cool_combo_qwen4_35b_kiwixwikipedia/) |

**Strata / Basalt-Ampere check (2026-12-15).** Strata [niko1221/strata](https://github.com/niko1221/strata) 0.2.29, MIT, own engine:
on 16 GB RAM only the Compact pack (2.13 bpw QAT, 11.6 GiB RAM) stays off the SSD; expect ~24–31 tok/s, below our 44.
Basalt-Ampere [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) v0.7.2-ampere.1 (2026-12-11), community fork,
tested only on a 3090 under Linux; every working Basalt report has 32–64 GB RAM. Order: Strata Compact (quality check vs 18/23)
after the cache matrix; Basalt waits for an 8 GB RTX 30 report or more RAM. Also [ildargiv/basalt-3060-12gb](https://github.com/ildargiv/basalt-3060-12gb) (32 GB RAM minimum).

**Expert cache lead (2026-12-15, untested here).** Upstream `b13099` has `--moe-cache-mib N` and `--moe-cache-cpu-share F`
(`llama-server --help`), so C13's "fork-only" label was wrong for `--moe-cache-mib`. It caches hot experts of host-held
layers in VRAM; only decode batches (≤32 tokens) fill it. Reports: RTX 5070 Laptop 8 GB, IQ2_XS, 96 GB RAM, `--n-cpu-moe 40
--moe-cache-mib 3800` → 76 vs 36–42 tok/s decode, 96 % hit rate; a 2 GB cache already hit 87 %; `cpu-share 0.25` cost 8 tok/s
([pepitedata part 1](https://pepitedata.com/llama-cpp-moe-tuning-8gb-gpu-part-1)). P5200 16 GB: +40–60 % decode, `auto` value refused
on b13024, `scripts/moe-cache-tune.py` under-counts free VRAM with `-md` (issue #31911) and fails on a split table
([llama.cpp discussion #33910](https://github.com/ggml-org/llama.cpp/discussions/33910)). Neither had 15 GB RAM; the open question is
long-prompt prefill at `-ncmoe 40` with an mmapped trunk. Gemini Neon's 6-run matrix and stop rule: `.tmp/agy_moecache_consult.md`.
Unbound now has a third-party `i1-IQ2_XXS` (22.7 GB with the PLE table, trunk size unchecked).

The D-014 repeat-penalty post's ID wasn't kept.

## What matters for this laptop (8 GB VRAM, 15.2 GB RAM, Windows)

1. **The ceiling test is realistic, and other engines may do much better than stock llama.cpp.** A desktop RTX 3070 8 GB (+32 GB DDR4) reproduced T1's setup at **1,200–1,300 t/s prefill, 45–55 t/s decode (prose), ~95 t/s (code)** at 100K ctx (T1 comment, UNVERIFIED). Our RAM is half that, so expect less. T3 measured stock llama.cpp at ~31–33 t/s vs ~82 t/s for Strata on the same 1080 Ti (OP admits test lengths differed).
2. **Strata, PolyStrata and Betelgeuse all run natively on Windows** (VERIFIED):
   - Strata: [niko1221/strata](https://github.com/niko1221/strata) ships `Strata-0.2.28-windows-x64-setup.exe`; README says every Qwen4-35B pack starts on a 6 GiB card. Packs: Compact 11.49 GB (12 GiB card), Balanced 22.64 GB, Ultra 28.08 GB; also runs Unsloth UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS. Official support is RTX 20–50 (Pascal only through community patches).
   - PolyStrata: [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata), one-click Windows/Linux install (`START-HERE.bat`), OpenAI/Anthropic API on localhost.
   - Betelgeuse: [Betelgeuse-AI/Betelgeuse](https://github.com/betelgeuse-ai/betelgeuse), llama.cpp fork (`bel-server`), Windows CUDA 12/13 packages (GGUF only). README warns that not every upstream llama.cpp model is supported.
3. **Our `UD-IQ2_XXS` download is the right shape.** Unsloth splits each Qwen4 quant into trunk + MTP head, then the n-gram ("engram") table. Our two files (11.06 GiB + 10.73 GiB ≈ 11.9 + 11.5 GB) match Unsloth's 11.5 GB IQ4_NL table (VERIFIED, [Unsloth docs](https://unsloth.ai/docs/models/qwen4.md)). Unsloth aims UD-IQ2_XXS at 12 GB RAM+VRAM. MTP is embedded in all quants.
4. **Upstream llama.cpp `b13099` already has most of the speed tricks** (VERIFIED from our local `llama-server --help`): `--spec-type` includes `draft-mtp` and `draft-dflash2`; `--cache-ram` is upstream (prompt cache; T2 comment: returning to an 11K conversation went from ~6.2 s to <0.9 s). The web-research agent thought upstream had only DFlash v1, and Gemini thought DFlash2 was Betelgeuse-only; both corrected by our binary. The `sagittarius-a` DFlash2 drafter's card names `bel-server`; upstream `draft-dflash2` loads it too (eval v2: same answers as `draft-mtp`, slower decode; D-013).
5. **`--lazy-mode on` needs mmap** (VERIFIED, local help). T2's `--load-mode none --lazy-mode on` contradicts this on upstream; it may only work in the Betelgeuse fork. Keep our plan's `--load-mode mmap --lazy-mode on`. Note: `bench_cap.py` / `bench_niah.py` default to `--load-mode none` when `--ngl >= 99`, so pass `--load-mode mmap` for Qwen4.
6. **Be careful with sparse KV (BasinKV) for coding.** A T2 commenter at 120K populated context: GPU-resident Q4_0 KV gave 1,881 pp / 30.7 tg and passed needle retrieval; BasinKV gave 1,414 / 21.3 and **failed** (UNVERIFIED, single report). T1's OP checked BasinKV with one 170K hidden-detail test only. BasinKV itself is real ([zellige-ai/basinkv](https://github.com/zellige-ai/basinkv): bounded-VRAM sparse KV with host int8/wht-int4 compression; its benchmark numbers are self-reported). Our `bench_niah.py` can settle it (TEST).
7. **Windows takes VRAM.** A T2 commenter said Windows takes ~2 GB VRAM vs ~0.4–1 GB for a Linux desktop. VERIFIED here: ~620 MiB dwm/Explorer + ~800 MiB apps, ~6,344 MiB free with desktop apps open (see `GOTCHAS.md`, D-011).
8. **Swift-Qwen4-35B-A3B: same model, about half the thinking tokens** (VERIFIED it exists: [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B); its claims of 54% fewer thinking tokens and higher scores than the base model are self-reported). Thinking time is the slow part on this laptop, so it's worth testing if GGUF quants appear (not checked).
9. **Make lookups mandatory in code, not just in the prompt** (T6, UNVERIFIED practice, agreed by most replies): for small models, run the search/RAG step before the model sees the question, check quoted support against the retrieved text, reject answers with an empty tool log, and allow a "not in the sources" answer. Fits our `bench_cap.py` tool tasks if we ever add a grounding test.
10. **Halve headline speeds.** T2's 195 t/s title is a DFlash2 speculative peak on coding; the same OP reports ordinary decode 63–69 t/s and ~75 t/s average on real agent work. Commenters: typical 70–90 t/s; a 3090 "should do ~280" but sees 150–180 on Strata.

## Claim table

| # | Claim (source) | Verdict |
|---|---|---|
| C1 | Qwen4-35B-A3B GSQ-RCO IQ3_XXS by ISTA-DASLab, BF16 n-gram table, Q8_0 mmproj, embedded MTP (T1) | VERIFIED: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) has IQ2_S, Q2_K_XL, IQ3_XXS (15.54 GB), IQ3_S (16.61 GB); n-gram table 40.96 GB BF16 / 21.76 GB Q8_0, kept in system RAM with the 1.02 GB token embedding. No IQ2_XXS. Card says it needs llama.cpp PR #33626 |
| C2 | Engine PolyStrata 0.2.20-poly.12, 262,144 ctx (T1) | VERIFIED (engine exists, Windows + Linux); exact build not checked |
| C3 | 64 t/s decode @4K, 78.7 @16K; 1,182 / 1,356 prefill; 171K prompt at 588 pp / 68.9 tg; MTP acceptance 50–65% (T1) | TEST (hardware-specific) |
| C4 | IQ3_S with the same flags halves decode to 25–35 t/s; the extra ~1 GB tips 8 GB VRAM over (T1) | TEST |
| C5 | Flags `--basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4 --vram-pool --tail-skip 4 --defer-rank 4 --ram-experts-mib 6800`; BasinKV may lower context quality (T1) | VERIFIED that BasinKV and wht_int4 exist; quality is TEST (see 6 above) |
| C6 | Sparse KV + IQ3_XXS hurts exact symbol and diff recall ~80K back (T1 comment) | UNVERIFIED, plausible |
| C7 | Desktop RTX 3070 8 GB + 32 GB DDR4 reproduced T1: 1,200–1,300 pp, 45–55 tg prose, ~95 tg code (T1 comment) | UNVERIFIED; closest match to this laptop |
| C8 | Basalt + NVFP4 is better on RTX 50; T1 OP got 7 t/s with it (T1 comment) | VERIFIED that Basalt is a Blackwell/NVFP4 Strata fork; skip on Ampere |
| C9 | Betelgeuse: OP's own llama.cpp fork with phase-aware expert cache, DFlash2, host-backed KV (T2) | VERIFIED (OP discloses authorship; post flagged AI-written by a bot) |
| C10 | UD-IQ4_XS vs GSQ IQ3_XXS: pp@16K 2,312 / 2,325; decode 63.3 / 69.1; speculative 104.7 / 149.1; coding peak 151.5 / 195.3 (T2) | VERIFIED that the drafter's HF card repeats the same numbers (same author); speed on our laptop is TEST |
| C11 | Prefer Unsloth UD-IQ4_XS; GSQ IQ3 decodes only ~12% faster (slower unpacking); GSQ bug above 32K populated context on the host-KV path (T2) | VERIFIED that the repos exist; the rest is UNVERIFIED |
| C12 | `sagittarius-a` MXFP4 DFlash2 drafter, ~276 MiB VRAM total (T2) | VERIFIED: [Betelgeuse-AI/sagittarius-a](https://huggingface.co/Betelgeuse-AI/sagittarius-a), 5-block drafter, 212 MB file; 276 MiB includes draft KV and compute reserve |
| C13 | Short-context flags: `--load-mode none --lazy-mode on --n-cpu-moe 25 -ot '…per_layer_token_embd\.weight=CPU' -ctk q4_0 -ctv q4_0` plus fork-only `--ple --moe-cache-mib --prefill-ubatch` (T2) | CORRECTED: `draft-dflash2` is upstream too (point 4); `none` + lazy contradicts upstream (point 5); `--moe-cache-mib` is upstream too (§ Expert cache lead) |
| C14 | 512K profile puts historical KV in host RAM as NVFP4; allocated ≠ populated; UD tested populated only to 64K (T2) | UNVERIFIED; OP's own caveat |
| C15 | Releasing expert cache during prefill for layer streaming: 8K pp went 500–600 → ~2,033 t/s (T2) | UNVERIFIED, plausible |
| C16 | Strata grouped kernel faster at 1 token per expert (71 vs 103 µs), much slower at 2,048 (26 vs 3.3 µs) (T2) | UNVERIFIED; microbenchmark, as OP says |
| C17 | Q4_0 GPU KV beat host NVFP4 KV at 120K and passed needle retrieval; BasinKV failed it; sequential DFlash2 matched greedy decode exactly, batched verify diverged; `--cache-ram 4096` speeds returning turns (T2 comment) | Batched ≠ sequential: VERIFIED (drafter card). `--cache-ram` upstream: VERIFIED. Retrieval: TEST |
| C18 | ISTA quant fell into endless thinking loops near 600K ctx; UD Q6 fixed it (T2 comment) | UNVERIFIED; beyond our RAM anyway |
| C19 | Title speed is a peak; typical 70–90 t/s (T2 comments) | VERIFIED: the OP confirms ordinary decode is 63–69 |
| C20 | Windows uses ~2 GB VRAM (T2 comment) | VERIFIED here: ~1.4–1.8 GB |
| C21 | Strata sm_61 patch pack, from a P100 (sm_60) port (T3) | VERIFIED: [7mz4-dev/sm_61-Strata-Special-Kernels](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels), [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels). Not relevant to sm_86 |
| C22 | Weights mostly on NVMe, hot experts in VRAM, 11 GB PLE table on NVMe; 232K prompt proven (T3) | VERIFIED as Strata's design (VRAM / RAM / NVMe tiers); the 232K run is the OP's own |
| C23 | 81.6 t/s decode at 91K with ~76% draft acceptance vs llama.cpp ~31–33 t/s (T3) | UNVERIFIED; unequal tests, OP's admission |
| C24 | CUDA 13 drops Pascal; use CUDA 12.8 + driver ≥ 570.26 (T3) | VERIFIED: [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html) remove offline compilation for Maxwell / Pascal / Volta. Driver minimum not checked |
| C25 | Strata on P40 24 GB: ~60–70 tg, 800 pp, IQ4_XS + 500K ctx + MTP; docker `ghcr.io/niko1221/strata:0.2.27-cuda12` (T3 comment) | Docker images VERIFIED ([DOCKER.md](https://github.com/Niko1221/Strata/blob/main/docs/DOCKER.md)); that exact tag not seen |
| C26 | "There is a Basalt fork for RTX 40s" (T3 OP reply) | VERIFIED: base Basalt targets RTX 50; [basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) is a separate fork |
| C27 | 77 own tasks (German prompts) × 3 runs, code-checked, no LLM judge (T4) | UNVERIFIED; private suite |
| C28 | All tasks: Flash-Next DQ8 230/231, Qwen4 ExpQ8 220/231, Qwen4 NVFP4 216/231; hard agent pack 24 / 21 / 19 (first try 17 / 6 / 8); 95 / 191 / 365 tok/s (T4) | UNVERIFIED; the ordering is plausible (much bigger model) |
| C29 | Size mismatch (Flash-Next 125B-A6B + ~51B n-gram vs 35B-A3B + ~20B n-gram); a 2–3 pass review loop on Qwen4 matches one Flash-Next pass; Qwen's model card shows the same ordering (T4 comments) | Sizes VERIFIED ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B total, 3B active, 20B n-gram embedding, 2B MTP, 40 layers, 256 experts). The model-card ordering sub-claim is UNVERIFIED (neither checker found a Flash-Next comparison). Review loop: UNVERIFIED |
| C30 | Flash-Next IQ3_XXS ~50 tok/s on a 48 GB M4 Pro with the "Splash" streaming backend; ~70% of experts resident gives a ~99.5% decode hit rate (T4 comment) | Splash exists (Gemini, search only); the numbers are UNVERIFIED. Mac-only, not relevant |

| C31 | 32K context is too small for agentic coding; use 128K–256K with 8-bit KV; compact with the main model, not a 4B (T5 comments) | UNVERIFIED advice. 128K+ won't fit in ~6.3 GB free VRAM here without Q4_0 KV or host KV |
| C32 | On M1/M2 use the [paperniuk/splash](https://github.com/paperniuk/splash) fork; oMLX + Splash + DFlash for Qwen4-35B (T5 comments) | VERIFIED the repo exists (M1 focus not confirmed). Mac only |
| C33 | [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) with MTP and "Activate FP16" in oMLX (T5 comment) | VERIFIED the repo exists; the toggle isn't checked. Mac only |
| C34 | A "Swift" Qwen4-35B-A3B variant reasons less; run it at xhigh effort (T5 comment) | VERIFIED (point 8); its gains are self-reported |
| C35 | Qwen4-35B MLX in LM Studio looped on tool calls after ~20 min; GGUF steadier than MLX (T5 OP) | UNVERIFIED anecdote |
| C36 | A system-prompt line saying a lot of time has passed since training, and to use web_search for versions and APIs, works well on late-2026 models (T6, top comment) | UNVERIFIED (no controlled test) |
| C37 | 4B models still skip lookups and invent real-looking URLs; reject replies with an empty tool log (T6 comment) | UNVERIFIED |
| C38 | Pre-fetch search/RAG in code; require a supporting quote per claim and reject quotes missing from the retrieved text; allow "not in the sources" (T6 comment) | UNVERIFIED pattern (point 9) |
| C39 | A prompt alone can't force tool use; enforce it with hooks or programmatic gates (T6 comments) | UNVERIFIED; most replies agree |

## Test queue (run on this laptop)

In order. Each one needs the RAM prep from the ceiling-test plan in [lossless-formats.md](lossless-formats.md): `tools/llm-gpu-mode.ps1 on` and closing heavy apps, with the owner's OK.

1. **Baseline** (done 2026-12-13: depth sweep picks `-ncmoe 28`, `36.9 → 27.1` tg from depth 0 to 32K, `6,717 MiB` peak; hard eval 15/17; see [lossless-formats.md](lossless-formats.md), [hard-eval.md](hard-eval.md)): upstream `b13099` with `Qwen4-35B-A3B-UD-IQ2_XXS`, `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --n-cpu-moe N -ctk q4_0 -ctv q4_0`. Record tg/pp at 4K/16K/32K, peak VRAM, free RAM.
2. **Same plus `--spec-type draft-mtp`** (first run 2026-12-13: acceptance 0.75–0.99, ~1.7× decode on short prompts, long-prefill decay unresolved; see [hard-eval.md](hard-eval.md)) (MTP is embedded): measure acceptance and tg gain (T1 reports 50–65% acceptance).
3. **Strata on Windows** (installer, Compact pack or our UD file): same depths. This tests whether the 2–3× engine gap in C7 / C23 holds at 15.2 GB RAM. Waits for the driver update (Strata needs ≥ 576.02); installer, engine and Compact pack are on disk.
4. **Retrieval check:** `bench_niah.py` against each engine's OpenAI endpoint (`--base-url`), dense Q4_0 KV vs BasinKV if an engine offers it (C6 / C17).
5. Swift-Qwen4-35B-A3B IQ2_XXS (downloaded 2026-12-13; tested reasoning off on eval v2: no gain, D-013; reasoning on: no gain, D-014; **done**): same baseline, comparing thinking tokens and wall time per `bench_cap.py` task (C34).
6. Optional: Betelgeuse + `sagittarius-a` DFlash2 drafter (C10 / C12). The upstream half is done: `draft-dflash2` loads the drafter and is slower than `draft-mtp` on eval v2 (D-013); Betelgeuse itself is untried.

7. **AmaFloat on a small dense model: already done 2026-12-10.** On Gemma 4 E2B, Q4_K_M beat it on every axis (≈1.0–1.6 GiB less VRAM, 120.7 vs 73.4 tok/s, 4.5× prefill at 31.5K, 17/18 vs 12/14); see [lossless-formats.md](lossless-formats.md). That was our build `95f6fc7` (2026-12-10 03:31 +0400); upstream is 65 commits newer (`44ae301`, 2026-12-15): tool calls in `amafloat-serve` (we ran `--skip-tools`), batched prefill (Qwen4 CUDA; Vulkan ×5–9 on an RTX 3050), a Vulkan engine for Gemma 4, structured output. Worth one rebuild and re-run of the E2B pair (tools + prefill); VRAM can't close the gap (6.40 GiB `.amaf` vs 2.89 GiB Q4_K_M). Not for Qwen4-35B: its `.amaf` is 76 GB.

Skip: Basalt / NVFP4 (Blackwell only), Pascal patches, Flash-Next (125B; too big for 15.2 GB RAM even when streamed), 512K–600K context profiles.
