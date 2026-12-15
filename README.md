# local-llm

What can models running on this laptop actually do, measured rather than guessed?

## Results so far, in short
- **LLMs on an 8 GB GPU (llama.cpp):** an 18-task test set (coding, JSON and tool calls, reasoning, Thai)
  run at temperature 0. Gemma 4 12B passed 18/18 at about 40 tokens/s; Qwen 3.5 9B passed 16/18 and handles
  64K context; Qwen 3.5 4B passed 14/18 but runs at 70-98 tokens/s. A long-context recall test (a fact hidden
  at 10%, 50% and 90% depth) passed 9/9 on each.
- **A bigger model streamed from disk:** Qwen4-35B-A3B at 2-bit (IQ2_XXS, experts partly in RAM) runs at about
  38 tokens/s on short prompts and tops a harder 31-task test (26/31 against Gemma 4 12B's 25/31). Reading total
  and date from 57 real receipts, Gemma 4 12B and Nemotron E4B got 48 right, Qwen4 42.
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
| [thai-ocr](experiments/thai-ocr/PLAN.md) | Can a local engine match Google Vision on Thai banking and shopping screenshots? | Real measure done 2026-10-05: keep Vision. Paddle 48/56 LINE MAN digit fields vs Vision 56/56, ~0.3 s/image on GPU; fails 7-Eleven. Next round (recognizer fine-tune, 57-image ledger key) planned 2026-12-14 |
| [categorise](experiments/categorise/PLAN.md) | Can rules plus a local model categorise the owner's bank transactions (finance-app task 25)? | paused (2026-12-09): waits for finance-app work |
| [llm-capability](experiments/llm-capability/PLAN.md) | How capable is this laptop for running local LLMs (speed/VRAM ceiling, then coding/tools/reasoning/Thai)? | done (2026-12-10); follow-up runs logged in [lossless-formats.md](experiments/llm-capability/lossless-formats.md): **`Qwen4-35B-A3B` IQ2_XXS runs** (MoE + NVMe-streamed n-gram table, `40.8 tok/s` at depth 0, 2026-12-13; Reddit leads and test queue in [community-leads.md](experiments/llm-capability/community-leads.md)); Bolt E4B **17/18** at `68.6 tok/s`; `gemma-4-12b-it-IQ4_XS` (**18/18** v2 w/ `budget=512` at `40.1 tok/s`, `17/18` `off` at `43.9 tok/s`, `9/9` NIAH `32K` w/ `-np 1`); `Qwen3.5-9B-UD-Q4_K_XL` (**16/18** v2, `9/9` NIAH `64K` w/ `-np 1`, `43–57 tok/s`); `Qwen3.5-4B` (**14/18** v2, `9/9` NIAH `32K`, `69–98 tok/s`). Hard eval v2.1 (2026-12-14, [hard-eval.md](experiments/llm-capability/hard-eval.md)): **Qwen4 26/31** > Gemma 12B 25/31 > Nemotron E4B ≈ Qwen3.5-9B. Daily driver: `Qwen4-35B-A3B` for top quality (needs most RAM) / `Gemma 4 12B IQ4_XS` (`-np 1` `32K`) / `Qwen3.5-9B` (`-np 1` `64K` fastest pp) |

## Privacy
The screenshots in `data/` are real. No image, OCR text, amount, account digit or reference goes into
a commit, doc or screenshot. Commit only aggregate numbers (fields correct, seconds, VRAM).
