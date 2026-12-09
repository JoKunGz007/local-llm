# local-llm

What can models running on this laptop actually do, measured rather than guessed?

## Hardware (read 2026-09-30)
- Lenovo 82RD, Ryzen 7 6800H (8C/16T), 15.2 GB RAM, Windows 11 Home
- RTX 3070 Laptop, **8 GB VRAM**, driver 546.92
- 8 GB fits a ~3B vision-language model at full precision, or a ~7B one at about 4-bit.

## Layout
- `experiments/<name>/`: one folder per question, each with its own `PLAN.md` and results.
  A result on one subject doesn't carry over to another.
- `data/`: real inputs. **Gitignored.**
- `models/`: downloaded weights. Gitignored.

## Experiments
| Experiment | Question | Status |
|---|---|---|
| [thai-ocr](experiments/thai-ocr/PLAN.md) | Can a local engine match Google Vision on Thai banking and shopping screenshots? | Real measure done 2026-10-05: keep Vision. Paddle 48/56 LINE MAN digit fields vs Vision 56/56, ~0.3 s/image on GPU; fails 7-Eleven |
| [categorise](experiments/categorise/PLAN.md) | Can rules plus a local model categorise the owner's bank transactions (finance-app task 25)? | paused (2026-12-09): waits for finance-app work |
| [llm-capability](experiments/llm-capability/PLAN.md) | How capable is this laptop for running local LLMs (speed/VRAM ceiling, then coding/tools/reasoning/Thai)? | active (2026-12-10): `Qwen3.5-4B` (93–98 tok/s, 11/12 Phase 2) and `Qwen3.5-9B-UD-Q4_K_XL` (56–60 tok/s, 32K w/ `q8_0` KV, 11/12 Phase 2 w/ `reasoning=off`); `gemma-4-12b-it-IQ4_XS` downloading |

## Privacy
The screenshots in `data/` are real. No image, OCR text, amount, account digit or reference goes into
a commit, doc or screenshot. Commit only aggregate numbers (fields correct, seconds, VRAM).
