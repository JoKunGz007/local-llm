# local-llm

What can models running on this laptop actually do, measured rather than guessed?

## Results so far, in short
- **LLMs on an 8 GB GPU (llama.cpp):** an 18-task test set (coding, JSON and tool calls, reasoning, Thai)
  run at temperature 0. Gemma 4 12B passed 18/18 at about 40 tokens/s; Qwen 3.5 9B passed 16/18 and handles
  64K context; Qwen 3.5 4B passed 14/18 but runs at 70-98 tokens/s. A long-context recall test (a fact hidden
  at 10%, 50% and 90% depth) passed 9/9 on each.
- **A bigger model streamed from disk:** Qwen4-35B-A3B at 2-bit (IQ2_XXS, experts partly in RAM) tops a harder
  31-task test (26/31 against Gemma 4 12B's 25/31). On `llama.cpp` it ran at ~38 tokens/s on short prompts;
  since D-025 (2026-12-23), `PolyStrata` (`--kv nvfp4`, MTP-8) reaches **138 tok/s** on short tasks (`17.25/23`,
  greedy `19/23`) and `Basalt-Ampere` (`--kv k8v4`) reaches **18.0/23** short and **8/8** long `16K/28K` at
  **72.9 tok/s** (`2,249–2,455 tok/s` prefill). Reading total and date from 57 real receipts, Gemma 4 12B and
  Nemotron E4B got 48 right, Qwen4 42.
- **Thai OCR:** local engines could not replace Google Cloud Vision on my own banking and delivery-app
  screenshots (PaddleOCR 48 of 56 fields against Vision's 56 of 56), so my finance app keeps Vision.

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
| [thai-ocr](experiments/thai-ocr/PLAN.md) | Can a local engine match Google Vision on Thai banking and shopping screenshots? | Keep Vision (D-028–D-029, 2026-12-25): OpenThai 2.2 CPU rejected (`0/56` LM, `0/117` 7-11, `7` wrong `quick_check` amts); `quick_check` Paddle `17/36` date misses diagnosed (`K+` logo suffix in `groupIntoLines`); leak-free WSL PangoCairo synthetic-only `th_PP-OCRv5_mobile_rec` fine-tuning (`v6det`, `0.14–0.26 s/img`, `1.05 GB` VRAM) lifted 7-Eleven `32→116/117` (`13/13`, `12/13` items, `76/76` `0.00N`, `21/21` `7-Eleven`, `1/13` pay) + `59/59` slips + `56/56` LM + `36/36` `quick_check` amts (`V1`, cards `98/112`), while `V2` (slash-labels) lifted cards to `107–110/112` (`0`w) (`35–36/117` 7-11 at lower LR). Next: `Synth V2` `5–6` epochs @ `LR=1e-4` + fresh non-57 screenshots |
| [categorise](experiments/categorise/PLAN.md) | Can rules plus a local model categorise the owner's bank transactions (finance-app task 25)? | paused (2026-12-09): waits for finance-app work |
| [llm-capability](experiments/llm-capability/PLAN.md) | How capable is this laptop for running local LLMs (speed/VRAM ceiling, then coding/tools/reasoning/Thai)? | Active follow-up (D-025–D-027, 2026-12-24): **`Qwen4-35B-A3B` UD-IQ2_XXS** stays daily driver after 10-model Colab `bench_v3` funnel (D-027: Stage 2 3-seed `33.67/45`, `pass^3 30/45`, `9/10` tools, `0` trunc vs `Gemma-4-26B-Q3_K_M` `34.33/45`, `+1.48 pp`, `p=0.758`, `0/5` agent `pass^3`); engines are `PolyStrata` (`138 tok/s` short, `17.25/23`) and `Basalt-Ampere` (`18.0/23` short, `8/8` long at `72.9 tok/s`, `2,249–2,455 tok/s` pp@16K; optional DFlash-2 `--spec 8` hits `116.2 tok/s` long `8/8` but drops sampled short to `16.50/23` over 8 seeds); `Muse Glimmer 1.5` (`7.1–8.7 tok/s`) and `b13636 --moe-cache-fit` rejected; `llama.cpp b13099` kept for `--mmproj` vision. Hard eval v2.1 ([hard-eval.md](experiments/llm-capability/hard-eval.md)): **Qwen4 26/31** > Gemma 12B 25/31 > Nemotron E4B ≈ Qwen3.5-9B. Smaller daily drivers (`llama.cpp`, `q8_0` KV): `gemma-4-12b-it-IQ4_XS` (**18/18** v2 w/ `budget=512` at `40.1 tok/s`, `9/9` NIAH `32K` w/ `-np 1`); `Qwen3.5-9B-UD-Q4_K_XL` (**16/18** v2, `9/9` NIAH `64K` w/ `-np 1`, `43–57 tok/s`); Bolt E4B **17/18** (`68.6 tok/s`); `gemma-4-E2B` (**17/18**, `121 tok/s`); `Qwen3.5-4B` (**14/18**, `69–98 tok/s`). Next: `thai-ocr` round & optional offline Kiwix grounding ([lossless-formats.md](experiments/llm-capability/lossless-formats.md), [community-leads.md](experiments/llm-capability/community-leads.md)) |

## Privacy
The screenshots in `data/` are real. No image, OCR text, amount, account digit or reference goes into
a commit, doc or screenshot. Commit only aggregate numbers (fields correct, seconds, VRAM).
