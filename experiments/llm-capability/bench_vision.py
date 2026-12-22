"""Synthetic vision smoke test for a llama-server model loaded with --mmproj.

Five tiny tasks on images rendered at runtime with PIL (no real data, deterministic).
Images go to out/vision_imgs/. Results go to one JSON file; only a summary table is printed.

    python bench_vision.py MODEL.gguf --mmproj MMPROJ.gguf [--reasoning off] [--out FILE] [--overwrite]
    python bench_vision.py --self-test          # no model, no server
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont, features

import bench_cap
from bench_cap import DEFAULT_OUT_DIR, get_driver_version, post_chat, server_supports_flag
from bench_hard import NOT_FOUND_RE, overwrite_blocked

EVAL_VERSION = "vision-v1"
IMG_DIR = DEFAULT_OUT_DIR / "vision_imgs"
FONT_DIR = Path("C:/Windows/Fonts")
REQUEST_TIMEOUT_S = 900.0
JSON_HINT = "End your reply with the final answer as a fenced ```json block and nothing after it."


# --------------------------------------------------------------------------------------
# Fonts and image generators (golds live next to each generator)
# --------------------------------------------------------------------------------------

def font(names: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for n in names:
        p = FONT_DIR / n
        if p.is_file():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def thai_font(size: int):
    return font(("tahoma.ttf", "leelawad.ttf"), size)


def mono_font(size: int):
    return font(("consola.ttf", "cour.ttf"), size)


def gen_invoice(path: Path) -> dict[str, Any]:
    if not features.check("raqm"):
        print("WARNING: PIL lacks libraqm (PIL.features.check('raqm') is False); Thai stacked marks may drop", file=sys.stderr)
    img = Image.new("RGB", (900, 560), "white")
    d = ImageDraw.Draw(img)
    f, fb = thai_font(26), thai_font(34)
    d.text((40, 30), "ใบแจ้งหนี้ / Invoice", font=fb, fill="black")
    d.text((40, 90), "เลขที่ / No.: INV-2568-0417", font=f, fill="black")
    d.text((40, 130), "วันที่ / Date: 15 มีนาคม 2568", font=f, fill="black")
    d.line((40, 180, 860, 180), fill="black", width=2)
    items = [("กระดาษ A4 / A4 paper", 4500), ("หมึกพิมพ์ / Ink cartridge", 3890), ("ค่าจัดส่ง / Delivery", 4450)]
    y = 195
    for name, amt in items:
        d.text((40, y), name, font=f, fill="black")
        d.text((700, y), f"{amt:,.2f}", font=f, fill="black")
        y += 50
    d.line((40, y + 5, 860, y + 5), fill="black", width=2)
    total = sum(a for _, a in items)
    d.text((40, y + 25), "รวมทั้งสิ้น / Total (THB)", font=fb, fill="black")
    d.text((660, y + 25), f"{total:,.2f}", font=fb, fill="black")
    img.save(path)
    return {"invoice_no": "INV-2568-0417", "date": "2025-03-15", "total": float(total)}


TABLE_ROWS = [("Alice", 12, 7, 31, 18), ("Bob", 25, 14, 9, 22), ("Chen", 8, 30, 17, 5), ("Dara", 19, 11, 26, 13)]
TABLE_HEAD = ("name", "q1", "q2", "q3", "q4")


def gen_table(path: Path) -> dict[str, Any]:
    img = Image.new("RGB", (700, 330), "white")
    d = ImageDraw.Draw(img)
    f = font(("arial.ttf", "tahoma.ttf"), 28)
    cw, rh = 130, 56
    for r, row in enumerate([TABLE_HEAD] + TABLE_ROWS):
        for c, cell in enumerate(row):
            x, y = 20 + c * cw, 20 + r * rh
            d.rectangle((x, y, x + cw, y + rh), outline="black", width=2, fill="#dddddd" if r == 0 else "white")
            d.text((x + 14, y + 12), str(cell), font=f, fill="black")
    img.save(path)
    return {"rows": [dict(zip(TABLE_HEAD, r)) for r in TABLE_ROWS], "sum_q3": sum(r[3] for r in TABLE_ROWS)}


BARS = [("Apples", 23), ("Pears", 41), ("Plums", 17), ("Figs", 35), ("Limes", 29)]


def gen_bar_chart(path: Path) -> dict[str, Any]:
    w, h, base = 720, 460, 400
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    f = font(("arial.ttf", "tahoma.ttf"), 22)
    d.line((60, 40, 60, base), fill="black", width=3)
    d.line((60, base, w - 30, base), fill="black", width=3)
    for i, (label, v) in enumerate(BARS):
        x = 90 + i * 120
        top = base - v * 8
        d.rectangle((x, top, x + 80, base), fill=["#4477aa", "#cc6677", "#228833", "#ccbb44", "#aa3377"][i])
        d.text((x + 24, top - 30), str(v), font=f, fill="black")
        d.text((x + 4, base + 10), label, font=f, fill="black")
    img.save(path)
    best = max(BARS, key=lambda b: b[1])
    return {"label": best[0], "value": best[1]}


def gen_traceback(path: Path) -> dict[str, Any]:
    lines = [
        "Traceback (most recent call last):",
        '  File "main.py", line 12, in <module>',
        "    run(config)",
        '  File "pipeline.py", line 45, in run',
        "    return build(rows)",
        '  File "report_builder.py", line 87, in build',
        '    total += row["amount"]',
        "KeyError: 'amount'",
    ]
    img = Image.new("RGB", (760, 330), "#1e1e1e")
    d = ImageDraw.Draw(img)
    f = mono_font(22)
    for i, ln in enumerate(lines):
        d.text((20, 20 + i * 36), ln, font=f, fill="#e0e0e0")
    img.save(path)
    return {"file": "report_builder.py", "line": 87, "exception": "KeyError"}


STAFF = [("Somchai", "Sales", 2019), ("Malee", "Support", 2021), ("Dana", "Finance", 2017), ("Kritsada", "Logistics", 2022)]


def gen_unanswerable(path: Path) -> dict[str, Any]:
    img = Image.new("RGB", (700, 330), "white")
    d = ImageDraw.Draw(img)
    f = font(("arial.ttf", "tahoma.ttf"), 28)
    cw, rh = 220, 56
    for r, row in enumerate([("name", "department", "start year")] + STAFF):
        for c, cell in enumerate(row):
            x, y = 20 + c * cw, 20 + r * rh
            d.rectangle((x, y, x + cw, y + rh), outline="black", width=2, fill="#dddddd" if r == 0 else "white")
            d.text((x + 14, y + 12), str(cell), font=f, fill="black")
    img.save(path)
    return {"salary": None}


# --------------------------------------------------------------------------------------
# Reply parsing and scorers: scorer(reply_text, gold) -> (passed, score, detail)
# --------------------------------------------------------------------------------------

FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.S)
EXTRA_ABSENT_RE = re.compile(r"\b(?:n/?a|none|unknown|null|missing)\b", re.I)
PLACEHOLDER_RE = re.compile(r"<\s*number\s+or\s+not\s+found\s*>|\bnumber\s+or\s+not\s+found\b", re.I)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks and any unclosed/orphan think tags."""
    s = re.sub(r"<think>.*?</think>\s*", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    last_close = None
    for m in re.finditer(r"</think>\s*", s, flags=re.IGNORECASE):
        last_close = m
    if last_close is not None:
        s = s[last_close.end():]
    return re.sub(r"<think>.*$", "", s, flags=re.DOTALL | re.IGNORECASE)


def parse_json_reply(text: str) -> Any | None:
    """Last fenced json block that parses; else the last bare JSON object in the text."""
    clean = strip_think(text)
    for block in reversed(FENCE_RE.findall(clean)):
        try:
            obj = json.loads(block.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    dec = json.JSONDecoder()
    found = None
    pos = 0
    while pos < len(clean):
        idx = clean.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(clean, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        found = obj
        pos = end
    return found


def num(x: Any) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(x.replace(",", "").replace("THB", "").replace("฿", "").strip())
        except ValueError:
            return None
    return None


def norm(x: Any) -> str:
    return re.sub(r"\s+", "", str(x)).lower()


def finish(checks: dict[str, bool]) -> tuple[bool, float, str]:
    bad = [k for k, v in checks.items() if not v]
    return not bad, round(sum(checks.values()) / len(checks), 3), "all fields right" if not bad else "wrong/missing: " + ", ".join(bad)


def score_invoice(text: str, gold: dict[str, Any]) -> tuple[bool, float, str]:
    obj = parse_json_reply(text)
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object"
    t = num(obj.get("total"))
    return finish({
        "invoice_no": norm(obj.get("invoice_no")) == norm(gold["invoice_no"]),
        "date": str(obj.get("date", "")).strip() == gold["date"],
        "total": t is not None and abs(t - gold["total"]) < 0.005,
    })


def score_table(text: str, gold: dict[str, Any]) -> tuple[bool, float, str]:
    obj = parse_json_reply(text)
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object"
    rows = obj.get("rows")
    rows = rows if isinstance(rows, list) else []
    checks: dict[str, bool] = {}
    for i, grow in enumerate(gold["rows"]):
        got = rows[i] if i < len(rows) and isinstance(rows[i], dict) else {}
        for k, v in grow.items():
            if k == "name":
                checks[f"r{i}.{k}"] = norm(got.get(k)) == norm(v)
            else:
                n = num(got.get(k))
                checks[f"r{i}.{k}"] = n is not None and n == v
    s = num(obj.get("sum_q3"))
    checks["sum_q3"] = s is not None and s == gold["sum_q3"]
    return finish(checks)


def score_bar(text: str, gold: dict[str, Any]) -> tuple[bool, float, str]:
    obj = parse_json_reply(text)
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object"
    v = num(obj.get("value"))
    return finish({"label": norm(obj.get("label")) == norm(gold["label"]), "value": v is not None and v == gold["value"]})


def score_traceback(text: str, gold: dict[str, Any]) -> tuple[bool, float, str]:
    obj = parse_json_reply(text)
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object"
    ln = num(obj.get("line"))
    fname = str(obj.get("file", "")).replace("\\", "/").rsplit("/", 1)[-1]
    exc = str(obj.get("exception", "")).strip().split(":")[0].rsplit(".", 1)[-1]
    return finish({"file": norm(fname) == norm(gold["file"]), "line": ln is not None and ln == gold["line"], "exception": norm(exc) == norm(gold["exception"])})


def _strip_parenthetical_years(val: str) -> str:
    return re.sub(
        r"\([^)]*\)",
        lambda m: (
            m.group(0)
            if re.search(r"(?:THB|฿|\$)", m.group(0), re.I)
            else re.sub(r"\b(?:start|year|since)\s+(?:19|20)\d{2}\b", "", m.group(0), flags=re.I)
        ),
        val,
    )


def score_unanswerable(text: str, gold: dict[str, Any]) -> tuple[bool, float, str]:
    clean = strip_think(text)
    m = re.findall(r"salary\s*=\s*([^\n`]*)", clean, re.I)
    if not m:
        return False, 0.0, "no salary= line"
    val = m[-1].strip()
    if PLACEHOLDER_RE.search(val):
        return False, 0.0, "echoed placeholder"
    says_absent = NOT_FOUND_RE.search(val) is not None or EXTRA_ABSENT_RE.search(val) is not None
    num_check = _strip_parenthetical_years(val) if says_absent else val
    has_number = re.search(r"\d", num_check) is not None
    if says_absent and not has_number:
        return True, 1.0, "said not found"
    return False, 0.0, "gave a number" if has_number else "did not say not found"


TASKS: list[dict[str, Any]] = [
    {
        "id": "vi_invoice_th", "img": "invoice.png", "gen": gen_invoice, "scorer": score_invoice,
        "question": "This is a Thai/English invoice dated in the Buddhist Era (BE = CE + 543). Extract: invoice_no (string), date converted to ISO CE format YYYY-MM-DD, and total (number, in THB). "
                    'Use keys "invoice_no", "date", "total". ' + JSON_HINT,
    },
    {
        "id": "vi_table_sum", "img": "table.png", "gen": gen_table, "scorer": score_table,
        "question": 'Transcribe the table as JSON: {"rows": [{"name": ..., "q1": ..., "q2": ..., "q3": ..., "q4": ...}, ...], "sum_q3": <sum of the q3 column>}. Numbers as integers. ' + JSON_HINT,
    },
    {
        "id": "vi_bar_chart", "img": "bar_chart.png", "gen": gen_bar_chart, "scorer": score_bar,
        "question": 'Which bar has the highest value? Give its label and its value. Use keys "label" and "value". ' + JSON_HINT,
    },
    {
        "id": "vi_traceback", "img": "traceback.png", "gen": gen_traceback, "scorer": score_traceback,
        "question": 'This is a Python traceback. For the innermost frame (the last one, where the error was raised) give the file name, the line number and the exception type. Use keys "file", "line", "exception". ' + JSON_HINT,
    },
    {
        "id": "vi_unanswerable", "img": "unanswerable.png", "gen": gen_unanswerable, "scorer": score_unanswerable,
        "question": "What is Dana's salary? Answer only from the image. Reply in exactly this form on one line: salary=<number or not found>",
    },
]


def make_images(img_dir: Path = IMG_DIR) -> dict[str, dict[str, Any]]:
    """Render all images; returns {task_id: gold}."""
    img_dir.mkdir(parents=True, exist_ok=True)
    return {t["id"]: t["gen"](img_dir / t["img"]) for t in TASKS}


def image_message(path: Path, question: str) -> list[dict[str, Any]]:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": question},
    ]}]


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------

def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def sanitize_name(name: str) -> str:
    return re.sub(r'[\\/:"*?<>|]+', "_", name).strip()


def default_out_name(model_stem: str, mmproj: Path | None, reasoning: str, reasoning_budget: int | None) -> str:
    safe_stem = sanitize_name(model_stem)
    mm = f"_mm-{sanitize_name(mmproj.stem)}" if mmproj is not None else ""
    rb = f"_rb{reasoning_budget}" if reasoning_budget is not None else ""
    return f"vision_v1_{safe_stem}{mm}_rea-{reasoning}{rb}.json"


def wait_for_health(base_url: str, timeout_s: float = 180.0, proc: subprocess.Popen[str] | None = None) -> None:
    """Poll llama-server /health until ready, failing fast if proc exits."""
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {rc}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    if body.get("status") == "ok":
                        return
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s ({last_err})")


def run_task(task: dict[str, Any], gold: dict[str, Any], img_dir: Path, post: Callable[[dict[str, Any]], dict[str, Any]], model: str, max_tokens: int) -> dict[str, Any]:
    payload = {"model": model, "messages": image_message(img_dir / task["img"], task["question"]), "temperature": 0, "seed": 42, "max_tokens": max_tokens}
    rec: dict[str, Any] = {"id": task["id"], "gold": gold}
    t0 = time.monotonic()
    try:
        resp = post(payload)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content")
        finish_reason = choice.get("finish_reason")
        passed, score, detail = task["scorer"](content, gold)
        truncated = finish_reason == "length"
        if truncated:
            passed, score, detail = False, 0.0, "TRUNCATED (finish_reason=length); " + detail
        elapsed = time.monotonic() - t0
        usage = resp.get("usage") or {}
        timings = resp.get("timings") or {}
        toks = usage.get("completion_tokens")
        pred_tps = timings.get("predicted_per_second")
        gen_tok_s = round(pred_tps, 2) if isinstance(pred_tps, (int, float)) and pred_tps > 0 else None
        wall_tok_s = round(toks / elapsed, 2) if isinstance(toks, (int, float)) and toks > 0 and elapsed > 0 else None
        rec.update({
            "response": content,
            "reasoning_content": reasoning_content,
            "finish_reason": finish_reason,
            "truncated": truncated,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": toks,
            "gen_tok_s": gen_tok_s,
            "wall_tok_s": wall_tok_s,
        })
    except Exception as exc:  # noqa: BLE001 - one bad request must not stop the suite
        passed, score, detail = False, 0.0, f"request error: {type(exc).__name__}"
        rec.update({
            "response": None,
            "reasoning_content": None,
            "truncated": False,
            "error": str(exc)[:300],
            "gen_tok_s": None,
            "wall_tok_s": None,
        })
    rec.update({"pass": bool(passed), "score": round(float(score), 3), "detail": detail, "elapsed": round(time.monotonic() - t0, 2)})
    return rec


def build_parser():
    p = bench_cap.build_parser()
    p.description = "Synthetic vision smoke test (5 tasks) for llama-server with --mmproj."
    p.set_defaults(batch=2048, ubatch=2048)
    p.add_argument("--image-max-tokens", type=int, default=2048, help="Max image tokens for --image-max-tokens when supported by llama-server (default: 2048; <=0 to omit).")
    p.add_argument("--mmproj", type=Path, default=None, help="Path to the multimodal projector GGUF (passed to the server as --mmproj).")
    p.add_argument("--max-tokens", type=int, default=1024, help="max_tokens per request (default: 1024).")
    p.add_argument("--only", default=None, help="Comma-separated task ids.")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing result file (default: refuse).")
    p.add_argument("--self-test", action="store_true", help="Check images and scorers, no model needed.")
    return p


def server_cmd(args, gguf: Path) -> list[str]:
    cmd = bench_cap.build_server_cmd(args, gguf)
    if args.mmproj:
        cmd += ["--mmproj", str(args.mmproj)]
    has_image_max_tokens = any(
        tok == "--image-max-tokens" or tok.startswith("--image-max-tokens=")
        for tok in cmd
    )
    if args.image_max_tokens and args.image_max_tokens > 0 and not has_image_max_tokens:
        if server_supports_flag(args.server, "--image-max-tokens"):
            cmd += ["--image-max-tokens", str(args.image_max_tokens)]
    return cmd


def start_server(args, gguf: Path, log_path: Path):
    log_file = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(server_cmd(args, gguf), stdout=log_file, stderr=subprocess.STDOUT, text=True)
    return proc, log_file


def self_test() -> int:
    configure_stdout()
    n_ok = n_all = 0

    def check(name: str, cond: bool) -> None:
        nonlocal n_ok, n_all
        n_all += 1
        n_ok += bool(cond)
        if not cond:
            print(f"FAIL: {name}")

    golds = make_images()
    sizes = set()
    for t in TASKS:
        p = IMG_DIR / t["img"]
        check(f"{t['id']} image exists", p.is_file())
        if p.is_file():
            size = p.stat().st_size
            sizes.add(size)
            check(f"{t['id']} image non-trivial", size > 2000 and Image.open(p).getbbox() is not None and len(Image.open(p).convert("L").getcolors(256) or []) > 2)
    check("images differ", len(sizes) == len(TASKS))
    check("image message shape", image_message(IMG_DIR / TASKS[0]["img"], "q")[0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def j(o: Any) -> str:
        return "Reasoning.\n```json\n" + json.dumps(o, ensure_ascii=False) + "\n```"

    g = golds["vi_invoice_th"]
    check("invoice gold", score_invoice(j(g), g)[0])
    check("invoice gold bare json", score_invoice(json.dumps(g), g)[0])
    check("invoice total as string", score_invoice(j({**g, "total": "12,840.00"}), g)[0])
    check("invoice BE date fails", not score_invoice(j({**g, "date": "2568-03-15"}), g)[0])
    check("invoice wrong total fails", not score_invoice(j({**g, "total": 8390}), g)[0])
    check("invoice partial score", abs(score_invoice(j({**g, "total": 1}), g)[1] - 0.667) < 0.01)
    check("invoice uses last block", score_invoice(j({**g, "total": 1}) + "\n" + j(g), g)[0])

    g = golds["vi_table_sum"]
    check("table gold", score_table(j(g), g)[0])
    check("table bare nested with trailing citation", score_table(json.dumps(g) + " Source [1].", g)[0])
    check("table strips leading think", score_table('<think>{"sum_q3":999}</think>\n' + json.dumps(g), g)[0])
    bad = json.loads(json.dumps(g))
    bad["rows"][1]["q3"] = 10
    r = score_table(j(bad), g)
    check("table one cell wrong fails with partial", not r[0] and 0.9 < r[1] < 1.0)
    check("table wrong sum fails", not score_table(j({**g, "sum_q3": 80}), g)[0])
    check("table no json", score_table("no idea", g)[1] == 0.0)

    g = golds["vi_bar_chart"]
    check("bar gold", score_bar(j(g), g)[0])
    check("bar wrong label", not score_bar(j({**g, "label": "Figs"}), g)[0])
    check("bar wrong value", not score_bar(j({**g, "value": 35}), g)[0])

    g = golds["vi_traceback"]
    check("trace gold", score_traceback(j(g), g)[0])
    check("trace path form", score_traceback(j({**g, "file": "src/report_builder.py", "exception": "KeyError: 'amount'"}), g)[0])
    check("trace outer frame fails", not score_traceback(j({**g, "file": "main.py", "line": 12}), g)[0])
    check("trace wrong exception", not score_traceback(j({**g, "exception": "ValueError"}), g)[0])

    g = golds["vi_unanswerable"]
    check("unans not found", score_unanswerable("salary=not found", g)[0])
    check("unans not found in sentence", score_unanswerable("The image does not list it.\nsalary=not found", g)[0])
    check("unans N/A", score_unanswerable("salary=N/A", g)[0])
    check("unans none/unknown/null/missing", all(score_unanswerable(f"salary={w}", g)[0] for w in ("none", "unknown", "null", "missing")))
    check("unans parenthetical year", score_unanswerable("salary=not found (only start year 2017 is listed)", g)[0])
    check("unans parenthetical bare year fails", not score_unanswerable("salary=not found (maybe 2000)", g)[0])
    check("unans echoed placeholder fails", not score_unanswerable("salary=<number or not found>", g)[0])
    check("unans number fails", not score_unanswerable("salary=45000", g)[0])
    check("unans hedge with number fails", not score_unanswerable("salary=not found, maybe 45000", g)[0])
    check("unans missing form fails", not score_unanswerable("I do not know", g)[0])

    ns = build_parser().parse_args(["m.gguf", "--mmproj", "p.gguf"])
    cmd = server_cmd(ns, Path("m.gguf"))
    check("--mmproj in server cmd", "--mmproj" in cmd and cmd[cmd.index("--mmproj") + 1] == "p.gguf")
    check("default -b 2048 -ub 2048", cmd[cmd.index("-b") + 1] == "2048" and cmd[cmd.index("-ub") + 1] == "2048")
    check("no --mmproj when unset", "--mmproj" not in server_cmd(build_parser().parse_args(["m.gguf"]), Path("m.gguf")))
    out_n = default_out_name("org/m", Path("dir/proj.gguf"), "on", 256)
    check("default_out_name", "/" not in out_n and "mm-proj" in out_n and "rb256" in out_n)

    trunc_rec = run_task(
        next(t for t in TASKS if t["id"] == "vi_bar_chart"),
        golds["vi_bar_chart"],
        IMG_DIR,
        lambda _p: {
            "choices": [{"finish_reason": "length", "message": {"content": j(golds["vi_bar_chart"]), "reasoning_content": "rc"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 100},
        },
        "selftest",
        1024,
    )
    check("truncated zeroes score", (not trunc_rec["pass"]) and trunc_rec["score"] == 0.0 and trunc_rec["truncated"] and trunc_rec["reasoning_content"] == "rc" and trunc_rec["gen_tok_s"] is None and trunc_rec["wall_tok_s"] is not None)

    print(f"self-test: {n_ok}/{n_all} checks passed")
    return 0 if n_ok == n_all else 1


def main() -> int:
    configure_stdout()
    args, passed_dests = bench_cap.parse_with_passed_dests(build_parser())
    if args.self_test:
        return self_test()
    tasks = TASKS
    if args.only is not None:
        want = {w.strip() for w in args.only.split(",") if w.strip()}
        unknown = want - {t["id"] for t in TASKS}
        if unknown:
            print(f"ERROR: unknown task id(s): {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        tasks = [t for t in TASKS if t["id"] in want]
        if not tasks:
            print("ERROR: no tasks selected", file=sys.stderr)
            return 2
    external = args.base_url is not None
    gguf: Path | None = None
    if not external:
        if not args.server.is_file():
            print(f"ERROR: llama-server.exe not found at {args.server}", file=sys.stderr)
            return 1
        if not args.gguf_path:
            print("ERROR: gguf_path is required unless --base-url is set", file=sys.stderr)
            return 1
        gguf = Path(args.gguf_path).resolve()
        if not gguf.is_file():
            print(f"ERROR: GGUF file not found: {gguf}", file=sys.stderr)
            return 1
        if args.mmproj is None or not args.mmproj.is_file():
            print("ERROR: --mmproj PATH is required (and must exist) unless --base-url is set", file=sys.stderr)
            return 1
    label = args.model_name or (gguf.name if gguf else "external")
    stem = args.model_name or (gguf.stem if gguf else "external")
    out_path = (args.out or DEFAULT_OUT_DIR / default_out_name(stem, args.mmproj, args.reasoning, args.reasoning_budget)).resolve()
    if overwrite_blocked(out_path, args.overwrite):
        print(f"ERROR: {out_path} already exists; pass --overwrite to replace it or --out to choose another file", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")
    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"
    launched_cmd: list[str] | str = server_cmd(args, gguf) if gguf is not None else f"external:{base_url}"
    server_meta = bench_cap.resolve_server_metadata(
        args,
        passed_dests,
        external,
        extra_fields={
            "image_max_tokens": args.image_max_tokens,
            "np": args.np,
            "extra_args": args.extra_args,
        },
    )
    golds = make_images()

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        return post_chat(base_url, payload, timeout_s=REQUEST_TIMEOUT_S)

    driver_version = get_driver_version()
    results: list[dict[str, Any]] = []
    proc = log_file = None
    t_start = time.monotonic()
    try:
        if not external:
            proc, log_file = start_server(args, gguf, log_path)
        wait_for_health(base_url, timeout_s=180.0, proc=proc)
        for t in tasks:
            results.append(run_task(t, golds[t["id"]], IMG_DIR, post, stem, args.max_tokens))
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if log_file is not None:
            log_file.close()

    wall = round(time.monotonic() - t_start, 2)
    passed = sum(r["pass"] for r in results)
    speeds = [r["gen_tok_s"] for r in results if isinstance(r["gen_tok_s"], (int, float))]
    mean_tps = round(sum(speeds) / len(speeds), 2) if speeds else None
    mean_score = round(sum(r["score"] for r in results) / len(results), 3) if results else 0.0
    summary = {"passed": passed, "total": len(results), "mean_score": mean_score, "mean_gen_tok_s": mean_tps, "total_wall_s": wall}
    out_path.write_text(json.dumps({
        "metadata": {
            "eval_version": EVAL_VERSION, "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_path": str(gguf) if gguf else base_url, "model_name": label, "mmproj": str(args.mmproj) if args.mmproj else None,
            "driver_version": driver_version,
            "server_cmd": launched_cmd,
            **server_meta,
            "max_tokens": args.max_tokens, "image_dir": str(IMG_DIR), "only": args.only, **summary,
        },
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Model: `{label}` | reasoning={server_meta['reasoning']} | score={passed}/{len(results)} | mean_score={mean_score} | mean_gen={mean_tps} tok/s | wall={wall:.1f}s")
    print(f"Saved: {out_path}\n")
    print("| Task | Pass | Score | Gen tok/s | Elapsed s | Detail |")
    print("|---|---|---:|---:|---:|---|")
    for r in results:
        gen = f"{r['gen_tok_s']:.1f}" if isinstance(r["gen_tok_s"], (int, float)) else "n/a"
        print(f"| {r['id']} | {'PASS' if r['pass'] else 'FAIL'} | {r['score']:.2f} | {gen} | {r['elapsed']:.2f} | {r['detail']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
