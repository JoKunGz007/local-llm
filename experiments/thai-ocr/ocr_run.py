"""Run one OCR engine over every image in the answer key and save OcrWord[] JSON per image.

Usage (run with that engine's venv):
  .venv/easyocr/Scripts/python experiments/thai-ocr/ocr_run.py easyocr    (GPU: .venv/easyocr-gpu, --gpu)
  .venv/paddle/Scripts/python  experiments/thai-ocr/ocr_run.py paddle     (GPU: .venv/paddle-gpu, --gpu)

Writes out/<engine>[-gpu]/<subject>/<image>.json (gitignored) in the finance app's contract,
  [{"text", "left", "top", "right", "bottom"}, ...]
plus out/<engine>/timing.json. Prints only counts, seconds and peak VRAM, never text.
--resume skips images whose JSON already exists (merging counts and timing into timing.json).
CPU threads default to 6 so the PC stays usable; override with OCR_THREADS. Run one engine at a time.
"""
import json
import math
import numbers
import os
import re
import statistics
import sys
import tempfile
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


def images():
    for subject, folder in FOLDER.items():
        seen = set()
        for line in (HERE / "ground_truth" / f"{subject}.jsonl").read_text(encoding="utf-8").splitlines():
            name = json.loads(line)["file"]
            if name not in seen:
                seen.add(name)
                yield subject, IMAGES / folder / name


def box(poly, scale: float = 1.0) -> dict[str, int]:
    """Convert polygon points or [x0, y0, x1, y1] box into integer pixel bounds."""
    if len(poly) == 4 and isinstance(poly[0], numbers.Real):
        x0, y0, x1, y1 = poly
        xs, ys = (x0, x1), (y0, y1)
    else:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
    return {
        "left": math.floor(min(xs) / scale),
        "top": math.floor(min(ys) / scale),
        "right": math.ceil(max(xs) / scale),
        "bottom": math.ceil(max(ys) / scale),
    }


def split_word_boxes(text: str, left: int, top: int, right: int, bottom: int) -> list[dict]:
    """Split a multi-word span on whitespace into proportional non-overlapping OcrWord dicts."""
    matches = list(re.finditer(r"\S+", text))
    if not matches:
        return []
    if len(matches) == 1 and matches[0].group(0) == text:
        return [{"text": text, "left": left, "top": top, "right": right, "bottom": bottom}]
    total_chars = len(text)
    width = right - left
    if width <= 0:
        return [{"text": m.group(0), "left": left, "top": top, "right": right, "bottom": bottom} for m in matches]
    out = []
    prev_right = left
    n = len(matches)
    for idx, m in enumerate(matches):
        remaining = n - idx
        w_left = left + round(width * m.start() / total_chars)
        w_right = left + round(width * m.end() / total_chars)
        if width >= n:
            w_left = max(prev_right, min(w_left, right - remaining))
            w_right = max(w_left + 1, min(w_right, right - (remaining - 1)))
        else:
            w_left = max(prev_right, min(w_left, right))
            w_right = max(w_left, min(w_right, right))
        out.append({"text": m.group(0), "left": w_left, "top": top, "right": w_right, "bottom": bottom})
        prev_right = w_right
    return out


def extract_easyocr_words(results, word_split: bool = True, min_conf: float = 0.0) -> list[dict]:
    """Convert EasyOCR readtext output tuples into OcrWord dicts."""
    words = []
    for poly, text, conf in results:
        if conf is not None and conf < min_conf:
            continue
        b = box(poly)
        if word_split:
            words.extend(split_word_boxes(text, b["left"], b["top"], b["right"], b["bottom"]))
        elif text:
            words.append({"text": text, **b})
    return words


def extract_paddle_words(res: dict, scale: float = 1.0, word_split: bool = True, min_conf: float = 0.0) -> list[dict]:
    """Convert one PaddleOCR 3.x result dict into OcrWord dicts, preferring native word boxes."""
    words = []
    texts = res.get("rec_texts", [])
    polys = res.get("rec_polys", [])
    scores = res.get("rec_scores")
    word_texts_all = res.get("text_word") if word_split else None
    if word_split:
        word_regions_all = res.get("text_word_region")
        if word_regions_all is None:
            word_regions_all = res.get("text_word_boxes")
    else:
        word_regions_all = None

    for idx, (line_text, line_poly) in enumerate(zip(texts, polys)):
        if scores is not None and idx < len(scores) and scores[idx] is not None and scores[idx] < min_conf:
            continue
        if (
            word_split
            and word_texts_all is not None
            and word_regions_all is not None
            and idx < len(word_texts_all)
            and idx < len(word_regions_all)
            and word_texts_all[idx] is not None
            and word_regions_all[idx] is not None
            and len(word_texts_all[idx]) == len(word_regions_all[idx])
            and len(word_texts_all[idx]) > 0
        ):
            for wt, wb in zip(word_texts_all[idx], word_regions_all[idx]):
                b = box(wb, scale=scale)
                words.extend(split_word_boxes(wt, b["left"], b["top"], b["right"], b["bottom"]))
            continue

        b = box(line_poly, scale=scale)
        if word_split:
            words.extend(split_word_boxes(line_text, b["left"], b["top"], b["right"], b["bottom"]))
        elif line_text:
            words.append({"text": line_text, **b})
    return words


def parse_crop_pad(spec: str) -> tuple[int, int, int]:
    """Parse PADDLE_CROP_PAD ('top,bot,x', 'top,bot', 'v', or '') into (pad_top, pad_bot, pad_x)."""
    s = (spec or "").strip()
    if not s or s == "0":
        return (0, 0, 0)
    parts = [p.strip() for p in s.split(",")]
    if len(parts) not in (1, 2, 3):
        raise ValueError(f"invalid PADDLE_CROP_PAD {spec!r}: expected 'v', 'top,bot', or 'top,bot,x'")
    vals = [int(p) for p in parts]
    if any(v < 0 for v in vals):
        raise ValueError(f"invalid PADDLE_CROP_PAD {spec!r}: padding must be >= 0")
    if len(vals) == 1:
        return (vals[0], vals[0], 0)
    if len(vals) == 2:
        return (vals[0], vals[1], 0)
    return (vals[0], vals[1], vals[2])


def pad_quad_for_crop(points, pad_top: int, pad_bot: int, pad_x: int, h_img: int, w_img: int):
    """Expand an ordered [TL, TR, BR, BL] quad for recognizer cropping, clamped to image bounds.

    Returns (padded_quad_float32, should_rot90) where should_rot90 is computed from the unpadded
    aspect ratio (>= 1.5) so vertical padding never flips a narrow digit box sideways.
    """
    import numpy as np

    box_arr = np.array(points, dtype=np.float32, copy=True)
    orig_w = float(max(np.linalg.norm(box_arr[0] - box_arr[1]), np.linalg.norm(box_arr[2] - box_arr[3])))
    orig_h = float(max(np.linalg.norm(box_arr[0] - box_arr[3]), np.linalg.norm(box_arr[1] - box_arr[2])))
    should_rot90 = (orig_w > 0.0) and (orig_h / orig_w >= 1.5)

    if pad_top or pad_bot or pad_x:
        v_down = (box_arr[3] - box_arr[0]) + (box_arr[2] - box_arr[1])
        n_down = float(np.linalg.norm(v_down))
        u_down = (v_down / n_down) if n_down > 1e-6 else np.array([0.0, 1.0], dtype=np.float32)

        v_right = (box_arr[1] - box_arr[0]) + (box_arr[2] - box_arr[3])
        n_right = float(np.linalg.norm(v_right))
        u_right = (v_right / n_right) if n_right > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)

        box_arr[0] = box_arr[0] - u_down * pad_top - u_right * pad_x
        box_arr[1] = box_arr[1] - u_down * pad_top + u_right * pad_x
        box_arr[2] = box_arr[2] + u_down * pad_bot + u_right * pad_x
        box_arr[3] = box_arr[3] + u_down * pad_bot - u_right * pad_x

        box_arr[:, 0] = np.clip(box_arr[:, 0], 0, max(w_img - 1, 0))
        box_arr[:, 1] = np.clip(box_arr[:, 1], 0, max(h_img - 1, 0))

    return box_arr, should_rot90


class _PaddedCropByPolys:
    """Wrap PaddleX CropByPolys to pad recognizer crops without altering returned rec_polys."""

    def __init__(self, orig_cropper, pad_top: int, pad_bot: int, pad_x: int):
        self.orig = orig_cropper
        self.pad_top = pad_top
        self.pad_bot = pad_bot
        self.pad_x = pad_x

    def __call__(self, img, dt_polys):
        if getattr(self.orig, "det_box_type", None) != "quad":
            return self.orig(img, dt_polys)
        import cv2
        import numpy as np

        h_img, w_img = img.shape[:2]
        out = []
        for poly in dt_polys:
            bounding_box = cv2.minAreaRect(np.array(poly).astype(np.int32))
            pts = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])
            idx_a, idx_d = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
            idx_b, idx_c = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
            ordered = [pts[idx_a], pts[idx_b], pts[idx_c], pts[idx_d]]
            padded, should_rot90 = pad_quad_for_crop(ordered, self.pad_top, self.pad_bot, self.pad_x, h_img, w_img)
            crop_w = max(1, int(max(np.linalg.norm(padded[0] - padded[1]), np.linalg.norm(padded[2] - padded[3]))))
            crop_h = max(1, int(max(np.linalg.norm(padded[0] - padded[3]), np.linalg.norm(padded[1] - padded[2]))))
            pts_std = np.float32([[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]])
            M = cv2.getPerspectiveTransform(padded, pts_std)
            dst_img = cv2.warpPerspective(
                img, M, (crop_w, crop_h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC
            )
            if should_rot90:
                dst_img = np.rot90(dst_img)
            out.append(dst_img)
        return out


def attach_paddle_crop_pad(ocr_obj, pad_top: int, pad_bot: int, pad_x: int) -> bool:
    """Attach recognizer crop padding to PaddleOCR's inner PaddleX pipeline; returns True if applied."""
    if not (pad_top or pad_bot or pad_x):
        return False
    pipe = getattr(ocr_obj, "paddlex_pipeline", None)
    inner = getattr(pipe, "_pipeline", pipe) if pipe is not None else None
    orig = getattr(inner, "_crop_by_polys", None)
    if inner is None or orig is None:
        raise RuntimeError("Could not locate PaddleX _crop_by_polys hook for PADDLE_CROP_PAD")
    inner._crop_by_polys = _PaddedCropByPolys(orig, pad_top, pad_bot, pad_x)
    return True


def _write_json_atomic(path: Path, data: dict) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=1))
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def run_images(items, out: Path, read_fn, resume: bool, device: str, peak_vram_fn):
    """Run OCR over items, save per-image JSONs, and merge summary/word counts into timing.json."""
    timing_path = out / "timing.json"
    existing = json.loads(timing_path.read_text(encoding="utf-8")) if (resume and timing_path.exists()) else {}

    non_warmup_secs: dict[str, list[float]] = {}
    all_secs: dict[str, list[float]] = {}
    run_images_count: dict[str, int] = {}
    run_words: dict[str, int] = {}
    first = True

    for subject, path in items:
        dest = out / subject / f"{path.name}.json"
        if resume and dest.exists():
            continue
        t0 = time.perf_counter()
        words = read_fn(path)
        secs = time.perf_counter() - t0
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        # Warmup exclusion applies only to latency stats so images and _words stay aligned.
        if not first:
            non_warmup_secs.setdefault(subject, []).append(secs)
        all_secs.setdefault(subject, []).append(secs)
        first = False
        run_images_count[subject] = run_images_count.get(subject, 0) + 1
        run_words[subject] = run_words.get(subject, 0) + len(words)

    merged_subjects = dict(existing.get("subjects", {}))
    merged_words = dict(existing.get("words", {}))

    for s, n_new in run_images_count.items():
        non_warmup = non_warmup_secs.get(s)
        if s in merged_subjects:
            old = merged_subjects[s]
            old_n = old.get("images", 0)
            tot_n = old_n + n_new
            if non_warmup:
                # Resumed runs lack prior per-image latencies, so merged median_s is a
                # count-weighted approximation (marked with median_approx=True).
                new_med = statistics.median(non_warmup)
                new_max = max(non_warmup)
                merged_med = round((old.get("median_s", 0.0) * old_n + new_med * n_new) / tot_n, 2) if tot_n else 0.0
                merged_max = round(max(old.get("max_s", 0.0), new_max), 2)
                merged_subjects[s] = {
                    "images": tot_n,
                    "median_s": merged_med,
                    "max_s": merged_max,
                    "median_approx": True,
                }
            else:
                # Only the cold-start warmup image ran (n_new == 1); keep prior latency stats.
                merged_entry = {
                    "images": tot_n,
                    "median_s": old.get("median_s", 0.0),
                    "max_s": old.get("max_s", 0.0),
                }
                if old.get("median_approx"):
                    merged_entry["median_approx"] = True
                merged_subjects[s] = merged_entry
        else:
            secs_list = non_warmup or all_secs[s]
            new_med = statistics.median(secs_list)
            new_max = max(secs_list)
            merged_subjects[s] = {"images": n_new, "median_s": round(new_med, 2), "max_s": round(new_max, 2)}
        merged_words[s] = merged_words.get(s, 0) + run_words[s]

    vram = peak_vram_fn()
    old_vram = existing.get("peak_vram_mb")
    if resume and old_vram is not None:
        vram = old_vram if vram is None else max(old_vram, vram)

    out.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        timing_path,
        {"device": device, "peak_vram_mb": vram, "subjects": merged_subjects, "words": merged_words},
    )
    return merged_subjects, merged_words


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        sys.exit("usage: ocr_run.py <easyocr|paddle> [--gpu] [--resume]")
    engine = args[0]
    gpu = "--gpu" in args
    resume = "--resume" in args
    threads = int(os.environ.get("OCR_THREADS", "6"))
    # Paddle tuning trials: PADDLE_OPTS is JSON passed to PaddleOCR(...), PADDLE_SCALE upscales the image first
    # (boxes are mapped back to the original pixels). Name each trial with OCR_VARIANT; it suffixes the out/ folder.
    variant = os.environ.get("OCR_VARIANT", "")
    subjects = os.environ.get("OCR_SUBJECTS", "").split()
    word_split = os.environ.get("OCR_WORD_SPLIT", "1") != "0"
    min_conf = float(os.environ.get("OCR_MIN_CONF", "0.0"))

    if engine == "easyocr":
        import easyocr
        import torch

        torch.set_num_threads(threads)
        reader = easyocr.Reader(["th", "en"], gpu=gpu)

        def read(path):
            return extract_easyocr_words(reader.readtext(str(path)), word_split=word_split, min_conf=min_conf)

        def peak_vram_mb():
            return torch.cuda.max_memory_allocated() / 2**20 if gpu else None

    elif engine == "paddle":
        import paddle
        from paddleocr import PaddleOCR

        paddle_opts = json.loads(os.environ.get("PADDLE_OPTS", "{}"))
        # Keep return_word_box=False by default: on Thai PP-OCRv5, return_word_box=True shatters
        # tokens into 1-3 char sub-boxes (tanking finance parsers to 0/56 lineman, 0/117 seven),
        # whereas proportional whitespace splitting alone lifts slips 53/59 -> 56/59 with 0 regressions.
        paddle_opts.setdefault("return_word_box", False)
        # enable_mkldnn=False: paddlepaddle 3.3.1's oneDNN path fails on PP-OCRv5 under PIR (GOTCHAS.md)
        ocr = PaddleOCR(
            lang="th",
            device="gpu" if gpu else "cpu",
            enable_mkldnn=False,
            cpu_threads=threads,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            **paddle_opts,
        )
        # Asymmetric vertical padding on recognizer crops (default top=4, bot=2, x=0) preserves
        # stacked Thai tone marks/vowels without inflating output OcrWord boxes or merging close lines
        # (2026-12-25 diagnostic: lineman 48->56/56, slips 56->58/59, cards 96->107/112, seven 15->29/117).
        # Set PADDLE_CROP_PAD=0 to disable.
        pad_top, pad_bot, pad_x = parse_crop_pad(os.environ.get("PADDLE_CROP_PAD", "4,2,0"))
        attach_paddle_crop_pad(ocr, pad_top, pad_bot, pad_x)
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
                words.extend(extract_paddle_words(res, scale=scale, word_split=word_split, min_conf=min_conf))
            return words

        def peak_vram_mb():
            return paddle.device.cuda.max_memory_allocated() / 2**20 if gpu else None

    else:
        sys.exit(f"unknown engine {engine}")

    # GPU runs get their own folder so they never overwrite the CPU results; score it as `<engine>-gpu`
    out = HERE / "out" / ((f"{engine}-gpu" if gpu else engine) + (f"-{variant}" if variant else ""))
    items = [(subject, path) for subject, path in images() if not subjects or subject in subjects]
    summary, words_map = run_images(
        items=items,
        out=out,
        read_fn=read,
        resume=resume,
        device="gpu" if gpu else "cpu",
        peak_vram_fn=peak_vram_mb,
    )
    vram = json.loads((out / "timing.json").read_text(encoding="utf-8"))["peak_vram_mb"]
    print(f"{engine} on {'gpu' if gpu else 'cpu'}  peak VRAM {vram and round(vram)} MB")
    for s, v in summary.items():
        approx = "~" if v.get("median_approx") else " "
        print(f"  {s:8} images {v['images']:3}  median {approx}{v['median_s']:6.2f}s  max {v['max_s']:6.2f}s  words {words_map.get(s, 0)}")


if __name__ == "__main__":
    main()
