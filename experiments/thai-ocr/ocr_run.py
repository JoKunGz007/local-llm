"""Run one OCR engine over every image in the answer key and save OcrWord[] JSON per image.

Usage (run with that engine's venv):
  .venv/easyocr/Scripts/python experiments/thai-ocr/ocr_run.py easyocr    (GPU: .venv/easyocr-gpu, --gpu)
  .venv/paddle/Scripts/python  experiments/thai-ocr/ocr_run.py paddle     (GPU: .venv/paddle-gpu, --gpu)

Writes out/<engine>[-gpu]/<subject>/<image>.json (gitignored) in the finance app's contract,
  [{"text", "left", "top", "right", "bottom"}, ...]
plus out/<engine>/timing.json. Prints only counts, seconds and peak VRAM, never text.
--resume skips images whose JSON already exists (timing then covers only the new ones).
CPU threads default to 6 so the PC stays usable; override with OCR_THREADS. Run one engine at a time.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
# Keep model weights on D: in the repo's gitignored models/, not under the user profile on C:
MODELS = HERE.parents[1] / "models"
os.environ.setdefault("EASYOCR_MODULE_PATH", str(MODELS / "easyocr"))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(MODELS / "paddlex"))
os.environ.setdefault("HF_HOME", str(MODELS / "huggingface"))
IMAGES = HERE.parents[1] / "data" / "receipts_sample"
FOLDER = {"slips": "", "cards": "line", "seven": "7-11", "lineman": "food_delivery/lineman"}

engine = sys.argv[1]
gpu = "--gpu" in sys.argv
resume = "--resume" in sys.argv
threads = int(os.environ.get("OCR_THREADS", "6"))
# Paddle tuning trials: PADDLE_OPTS is JSON passed to PaddleOCR(...), PADDLE_SCALE upscales the image first
# (boxes are mapped back to the original pixels). Name each trial with OCR_VARIANT; it suffixes the out/ folder.
variant = os.environ.get("OCR_VARIANT", "")
subjects = os.environ.get("OCR_SUBJECTS", "").split()


def images():
    for subject, folder in FOLDER.items():
        seen = set()
        for line in (HERE / "ground_truth" / f"{subject}.jsonl").read_text(encoding="utf-8").splitlines():
            name = json.loads(line)["file"]
            if name not in seen:
                seen.add(name)
                yield subject, IMAGES / folder / name


def box(poly):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return {"left": int(min(xs)), "top": int(min(ys)), "right": int(max(xs)), "bottom": int(max(ys))}


if engine == "easyocr":
    import easyocr
    import torch

    torch.set_num_threads(threads)
    reader = easyocr.Reader(["th", "en"], gpu=gpu)

    def read(path):
        return [{"text": t, **box(p)} for p, t, _ in reader.readtext(str(path))]

    def peak_vram_mb():
        return torch.cuda.max_memory_allocated() / 2**20 if gpu else None

elif engine == "paddle":
    import paddle
    from paddleocr import PaddleOCR

    # enable_mkldnn=False: paddlepaddle 3.3.1's oneDNN path fails on PP-OCRv5 under PIR (GOTCHAS.md)
    ocr = PaddleOCR(lang="th", device="gpu" if gpu else "cpu", enable_mkldnn=False, cpu_threads=threads,
                    use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                    **json.loads(os.environ.get("PADDLE_OPTS", "{}")))
    scale = float(os.environ.get("PADDLE_SCALE", "1"))

    def read(path):
        source = str(path)
        if scale != 1:
            import numpy as np
            from PIL import Image
            im = Image.open(path).convert("RGB")
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
            source = np.asarray(im)[:, :, ::-1].copy()  # Paddle expects BGR like cv2
        words = []
        for res in ocr.predict(source):
            for t, p in zip(res["rec_texts"], res["rec_polys"]):
                words.append({"text": t, **box((p / scale).tolist())})
        return words

    def peak_vram_mb():
        return paddle.device.cuda.max_memory_allocated() / 2**20 if gpu else None

else:
    sys.exit(f"unknown engine {engine}")

# GPU runs get their own folder so they never overwrite the CPU results; score it as `<engine>-gpu`
out = HERE / "out" / ((f"{engine}-gpu" if gpu else engine) + (f"-{variant}" if variant else ""))
timing, first = {}, True
for subject, path in images():
    if subjects and subject not in subjects:
        continue
    dest = out / subject / f"{path.name}.json"
    if resume and dest.exists():
        continue
    t0 = time.perf_counter()
    words = read(path)
    secs = time.perf_counter() - t0
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    if not first:  # the first image pays for model warm-up
        timing.setdefault(subject, []).append(secs)
    first = False
    timing.setdefault("_words", {}).setdefault(subject, 0)
    timing["_words"][subject] += len(words)

summary = {s: {"images": len(v), "median_s": round(statistics.median(v), 2), "max_s": round(max(v), 2)}
           for s, v in timing.items() if not s.startswith("_")}
vram = peak_vram_mb()
(out / "timing.json").write_text(json.dumps({"device": "gpu" if gpu else "cpu", "peak_vram_mb": vram,
                                             "subjects": summary, "words": timing["_words"]}, indent=1))
print(f"{engine} on {'gpu' if gpu else 'cpu'}  peak VRAM {vram and round(vram)} MB")
for s, v in summary.items():
    print(f"  {s:8} images {v['images']:3}  median {v['median_s']:6.2f}s  max {v['max_s']:6.2f}s  words {timing['_words'][s]}")
