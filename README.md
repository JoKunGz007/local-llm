# local-llm

What can models running on this laptop actually do, measured rather than guessed?

## Results so far, in short
- **LLMs on an 8 GB GPU (llama.cpp):** an 18-task test set (coding, JSON and tool calls, reasoning, Thai)
  run at temperature 0. Gemma 4 12B passed 18/18 at about 40 tokens/s; Qwen 3.5 9B passed 16/18 and handles
  64K context; Qwen 3.5 4B passed 14/18 but runs at 70-98 tokens/s. A long-context recall test (a fact hidden
  at 10%, 50% and 90% depth) passed 9/9 on each.
- **A bigger model streamed from disk:** Qwen4-35B-A3B at 2-bit (IQ2_XXS, experts partly in RAM) tops a harder
  31-task test (26/31 against Gemma 4 12B's 25/31) and hits **34/45** `--reasoning off` (matching Colab `q8_0` and
  within 1 task of 4.25-bit `UD3.5-IQ4_XS` `35/45`, closing 2–4 bit quant hunting in D-038) — and **39/45** greedy
  (**`35.33/45`**, `pass^3 31/45`, Coding `+11.7 pp`, Agents `86.7%` across 3 sampled seeds `t=0.25`, D-039) locally on
  `Basalt-Ampere v0.11` (`--kv k8v4`, bounded `--reasoning-effort low --reasoning-budget-tokens 3072 --answer-room 2560`,
  `74–76 tok/s`; `--spec 8`: `36/45` @ `138.8 tok/s`). Since D-025/D-033/D-034,
  `PolyStrata v0.2.20-poly.18` (`--kv nvfp4`, MTP-8) reaches **130–138 tok/s** short (`32/45` `bench_v3`, `4/5` agent,
  `9/10` tools) and **81.3 / 66.1 / 55.4 tok/s** on real filled `64K / 128K / 256K` (`2/2` passkey recall via
  `--kv-block-cache 4096`), while `Basalt-Ampere v0.11.0-ampere.4` hits **2,958–3,060 tok/s prefill / 59.0–60.2 tok/s
  decode** at real filled **`128K–256K`** (`260,101` tokens, `--kv nvfp4`, `92.9 s` wall, `2/2` recall; `k8v4` preferred
  for coding). `gemma-4-26B-A4B-it-UD-Q3_K_M` also runs locally on `PolyStrata --kv int8` with its `440 MiB` MTP drafter
  at **86.4 / 71.2 tok/s** (`0`-flip `t=0` parity @ `89.4 tok/s`, ~3× faster than `llama.cpp`; `33/45` thinking-off;
  **`38/45` @ `80.9 tok/s`** locally — `5/5` agents, `4/6` `vc_*`, `10/10` tools — and **`38.67/45` (`pass^3 36/45`, `+7.4 pp`, `p=0.0477`, greedy `40/45`)** on Colab A100 with
  bounded thinking `budget=3072` + `--grounding-prompt`, D-034/D-036/D-040/D-041). Local grounding MCP (`tools/grounding-mcp/`)
  passed `17/17` unit tests, `3/3` live E2E local-docs checks, and `3/3` live E2E offline EN+TH Wikipedia checks
  (`openzim-mcp` native HTTP) with `Qwen4`. Reading total and date from 57 real receipts, Gemma 4 12B and Nemotron E4B got 48 right, Qwen4 42.
- **Thai OCR:** local engines have not yet replaced Google Cloud Vision on my own banking and delivery-app
  screenshots — fine-tuned PaddleOCR (`v6_medium_det + soup(50/25/25)` = `0.50 V4.2-ep3 + 0.25 V4.1-ep4 + 0.25 V1-ep4`,
  `min_conf=0.50`, `0.14–0.25 s/img`, `1.05 GB` VRAM) unifies **5/5 held-out Dec-2026 LINE MAN** (`12/12` `<` chevrons),
  **56/56** old LM, **1/1** held-out 7-Eleven, **`108/117` (`0w`)** 7-Eleven with **`13/13` raw exact payment**, **`13/13` net line**,
  **`279/279` intact prices (`0` splits)**, **`59/59`** slips, **`36/36`** `quick_check` amts, and **`109/112`** cards
  (missing only `1/21` `7-Eleven` header), so my finance app keeps Vision (D-028–D-032, D-035, D-037).

Scripts were written with Claude Code; I chose the questions, checked the answer keys by hand and decided
what the numbers mean. Details and raw figures are in each experiment's `PLAN.md`.

## Hardware (updated 2026-12-15)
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
| [thai-ocr](experiments/thai-ocr/PLAN.md) | Can a local engine match Google Vision on Thai banking and shopping screenshots? | Keep Vision (D-028–D-032, D-035, D-037, 2026-12-29): Typhoon OCR V2 (`0.8B`/`2B`) and OpenThai 2.2 rejected; **`v6_medium_det + soup(50/25/25)`** (`0.50 V4.2-ep3 + 0.25 V4.1-ep4 + 0.25 V1-ep4`, `min_conf=0.50`, `0.14–0.25 s/img`, `1.05 GB` VRAM) is best unified local checkpoint (`5/5` Dec-2026 LM `12/12` chevrons, `56/56` old LM, `1/1` held-out 7-Eleven, `108/117` `0w` 7-Eleven w/ `13/13` raw payment & `279/279` prices / `0` splits, `20/21` headers, `59/59` slips, `36/36` `qc` amts, `109/112` cards); clean synthetic pipeline promoted (`42/42` tests pass; paused) |
| [categorise](experiments/categorise/PLAN.md) | Can a local LLM analyse bank statement rows for insights (originally finance-app task 25 categorisation)? | Parked (D-030, 2026-12-28): finance app already shipped categories & rules (`D-245`/`D-249`, no LLM categoriser planned); kept for future local-LLM statement-analysis / insight experiments |
| [llm-capability](experiments/llm-capability/PLAN.md) | How capable is this laptop for running local LLMs (speed/VRAM ceiling, then coding/tools/reasoning/Thai)? | Active follow-up (D-025–D-027, D-033–D-034, D-036, D-038–D-043, 2026-12-29): **`Qwen4-35B-A3B` UD-IQ2_XXS** stays fast daily driver (Colab sweeps closed 2–4 bit quant hunting both thinking-off `35` vs `34/45` and thinking-on `38` vs `37/45`, and rejected `Swift-Qwen4` `34/45` ON / `25/45` OFF). Local `bench_v3` on **`Basalt-Ampere v0.11 --kv k8v4`** hits **`39/45` greedy** (`37/45` w/ `--grounding-prompt`, matching A100 2-bit; `71–76 tok/s`) and **`35.33/45` (`pass^3 31/45`, Coding `+11.7 pp`, Agents `86.7%`, Tools `29/30` w/ GP)** over 3 sampled seeds `t=0.25` with bounded reasoning (`budget=3072`; `--spec 8`: `36/45` @ `138.8 tok/s`), vs `34/45` `--reasoning-effort none` (`79.8 tok/s`) and **`PolyStrata`**: patched local `sm_86` **`--kv q8_0`** (`bellfix`, D-043) ran greedy thinking-ON at **`35/45` (`mean 0.924`, `0` trunc, `113.95 tok/s`, `64.2 GB` NVMe)** but reproduced a doorbell hang on `t=0.25` (keep `Basalt k8v4` or pass `STRATA_POLY_BELL=0` `~98 tok/s`), shipped `poly.18 --kv q8_0` hits **`34/45`** thinking-OFF (`103.7 tok/s`), and **`--kv nvfp4`** hits **`32/45`** (`129.8 tok/s`). Real filled **`256K`** (`260,101` tok, `2/2` recall) verified on 8 GB VRAM (`Basalt nvfp4` **`2,958 pp / 59.0 tg`**, `PolyStrata` **`81.3 / 66.1 / 55.4 tg`** @ `64K/128K/256K`, `strata-relic v0.1.0` `47.5 tg`; `v0.2.0` rejected). **`gemma-4-26B-A4B-it-UD-Q3_K_M`** runs on **`PolyStrata --kv int8` + MTP** at **`86.4 / 71.2 tok/s`** (`33/45` off; **`38/45` @ `80.9 tok/s`** locally — `5/5` agents, `4/6` `vc_*`, `10/10` tools — and **`38.67/45` `pass^3 36/45` (`+7.4 pp`, `p=0.0477`, greedy `40/45`)** on A100 3-seed w/ `budget=3072` + GP; concise prompting rejected `13/20`). `tools/grounding-mcp/` passed `17/17` tests, `3/3` local-docs E2E, and `3/3` offline EN+TH Wikipedia (`openzim-mcp` HTTP) E2E w/ `Qwen4`; `llama.cpp b13099` kept for `--mmproj` vision ([community-leads.md](experiments/llm-capability/community-leads.md), [lossless-formats.md](experiments/llm-capability/lossless-formats.md)) |

## Privacy
The screenshots in `data/` are real. No image, OCR text, amount, account digit or reference goes into
a commit, doc or screenshot. Commit only aggregate numbers (fields correct, seconds, VRAM).
