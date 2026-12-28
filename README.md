# local-llm

What can models running on this laptop actually do, measured rather than guessed?

## Results so far, in short
- **LLMs on an 8 GB GPU (llama.cpp):** an 18-task test set (coding, JSON and tool calls, reasoning, Thai)
  run at temperature 0. Gemma 4 12B passed 18/18 at about 40 tokens/s; Qwen 3.5 9B passed 16/18 and handles
  64K context; Qwen 3.5 4B passed 14/18 but runs at 70-98 tokens/s. A long-context recall test (a fact hidden
  at 10%, 50% and 90% depth) passed 9/9 on each.
- **A bigger model streamed from disk:** Qwen4-35B-A3B at 2-bit (IQ2_XXS, experts partly in RAM) tops a harder
  31-task test (26/31 against Gemma 4 12B's 25/31). On `llama.cpp` it ran at ~38 tokens/s on short prompts;
  since D-025/D-033 (2026-12-28), `PolyStrata v0.2.20-poly.18` (`--kv nvfp4`, MTP-8) reaches **138 tok/s** short
  (`17.25/23`, greedy `19/23`) and **81.3 / 66.1 / 55.4 tok/s** on real filled `64K / 128K / 256K` (`2/2` passkey
  recall via `--kv-block-cache 4096`), while `Basalt-Ampere v0.11.0-ampere.4` hits **18.0/23** short (`--kv k8v4`)
  and **2,958–3,060 tok/s prefill / 59.0–60.2 tok/s decode** at real filled **`128K–256K`** (`260,101` tokens,
  `--kv nvfp4`, `92.9 s` total wall at `256K`, `2/2` recall). Reading total and date from 57 real receipts, Gemma 4
  12B and Nemotron E4B got 48 right, Qwen4 42.
- **Thai OCR:** local engines have not yet replaced Google Cloud Vision on my own banking and delivery-app
  screenshots — fine-tuned PaddleOCR (`v6_medium_det + Synth V1 ep4`, `min_conf=0.50`) passes **5/5 held-out
  Dec-2026 LINE MAN orders** (`56/56` old layout) and `116/117` 7-Eleven (`1/1` held-out), while geometry-matched
  `Synth V4` eliminated `100%` of CTC decimal splits (`279/279` prices, `10/13` exact payment) with a `Synth V4.1`
  spacing fix deferred for later, so my finance app keeps Vision (D-028–D-032).

Scripts were written with Claude Code; I chose the questions, checked the answer keys by hand and decided
what the numbers mean. Details and raw figures are in each experiment's `PLAN.md`.

## Hardware (read 2026-09-30)
- Lenovo 82RD, Ryzen 7 6800H (8C/16T), 15.2 GB RAM, Windows 11 Home
- RTX 3070 Laptop, **8 GB VRAM**, driver 621.47 (546.92 until 2026-12-15)
- 8 GB fits a ~3B vision-language model at full precision, or a ~7B one at about 4-bit.

## Layout
- `experiments/<name>/`: one folder per question, each with its own `PLAN.md` and results.
  A result on one subject doesn't carry over to another.
- `data/`: real inputs. **Gitignored.**
- `models/`: downloaded weights. Gitignored.

## Experiments
| Experiment | Question | Status |
|---|---|---|
| [thai-ocr](experiments/thai-ocr/PLAN.md) | Can a local engine match Google Vision on Thai banking and shopping screenshots? | Keep Vision (D-028–D-032, 2026-12-28): Typhoon OCR V2 (`0.8B`/`2B`) and OpenThai 2.2 rejected; `v6_medium_det + Synth V1 ep4 (min_conf=0.50, 0.18–0.41 s/img, 1.05 GB VRAM)` stays best unified checkpoint (`5/5` Dec-2026 LM, `56/56` old LM, `116/117` 7-Eleven, `1/1` held-out, `59/59` slips, `36/36` `quick_check` amts, `99/112` `0w` cards); geometry-matched `Synth V4` hit `0` decimal splits (`279/279` prices) & `10/13` 7-Eleven payment before multi-word Thai `letter_spacing` glued `ยอดสุทธิ <N> ชิ้น`. Deferred: `Synth V4.1` (single-token price spacing only) |
| [categorise](experiments/categorise/PLAN.md) | Can a local LLM analyse bank statement rows for insights (originally finance-app task 25 categorisation)? | Parked (D-030, 2026-12-28): finance app already shipped categories & rules (`D-245`/`D-249`, no LLM categoriser planned); kept for future local-LLM statement-analysis / insight experiments |
| [llm-capability](experiments/llm-capability/PLAN.md) | How capable is this laptop for running local LLMs (speed/VRAM ceiling, then coding/tools/reasoning/Thai)? | Active follow-up (D-025–D-027, D-033, 2026-12-28): **`Qwen4-35B-A3B` UD-IQ2_XXS** stays daily driver (`33.67/45` Colab `bench_v3`, `9/10` tools; hard eval v2.1 **26/31** in [hard-eval.md](experiments/llm-capability/hard-eval.md)). Real filled **`256K`** (`260,101` tok, `2/2` recall) verified on 8 GB VRAM: **`Basalt-Ampere v0.11`** `--kv nvfp4` hits **`2,958 tok/s` pp / `59.0 tok/s` tg** (`92.9 s` wall, `53.4 MB/100t` decDisk; `128K`: `3,060 / 60.2`; short `--kv k8v4` `18.0/23`), **`PolyStrata v0.2.20-poly.18`** hits `138 tok/s` short & **`81.3 / 66.1 / 55.4 tok/s`** @ `64K / 128K / 256K` (`--kv-block-cache 4096`, `4×` less pfDisk), and **`strata-relic v0.1.0`** (`STRATA_PREFILL_LAYER_MAJOR=0`) hits `47.5 tok/s` @ `256K` (`4.3 GB` pfDisk); `llama.cpp b13099` kept for `--mmproj` vision. Small daily drivers: `gemma-4-12b-it-IQ4_XS` (`18/18`), `Qwen3.5-9B` (`16/18`, `64K`), `gemma-4-E2B` (`17/18`, `121 tok/s`). Next local (`0` CUs): benchmark `gemma-4-26B-Q3_K_M` & local `bench_v3.py` on `Basalt`/`PolyStrata` ([community-leads.md](experiments/llm-capability/community-leads.md), [lossless-formats.md](experiments/llm-capability/lossless-formats.md)) |

## Privacy
The screenshots in `data/` are real. No image, OCR text, amount, account digit or reference goes into
a commit, doc or screenshot. Commit only aggregate numbers (fields correct, seconds, VRAM).
