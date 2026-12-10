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
| [llm-capability](experiments/llm-capability/PLAN.md) | How capable is this laptop for running local LLMs (speed/VRAM ceiling, then coding/tools/reasoning/Thai)? | done (2026-12-10), active lossless follow-up in [lossless-formats.md](experiments/llm-capability/lossless-formats.md): `gemma-4-12b-it-IQ4_XS` (**18/18** v2 w/ `budget=512` at `40.1 tok/s`, `17/18` `off` at `43.9 tok/s`, `9/9` NIAH `32K` w/ `-np 1`); `Qwen3.5-9B-UD-Q4_K_XL` (**16/18** v2, `9/9` NIAH `64K` w/ `-np 1`, `43–57 tok/s`); `Qwen3.5-4B` (**14/18** v2, `9/9` NIAH `32K`, `69–98 tok/s`). Daily driver: `Gemma 4 12B IQ4_XS` (`-np 1` `32K`) / `Qwen3.5-9B` (`-np 1` `64K` fastest pp) |

## Privacy
The screenshots in `data/` are real. No image, OCR text, amount, account digit or reference goes into
a commit, doc or screenshot. Commit only aggregate numbers (fields correct, seconds, VRAM).
