"""Phase 2 capability benchmark runner against local llama-server.exe."""

from __future__ import annotations

import argparse
import copy
import functools
import json
import shlex
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
LLAMA_SERVER = REPO_ROOT / "bin" / "llama-cpp" / "llama-server.exe"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "out"

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search internal engineering documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_reminder",
            "description": "Create a scheduled reminder for the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Reminder title"},
                    "datetime": {
                        "type": "string",
                        "description": "Date and time in YYYY-MM-DD HH:MM format",
                    },
                },
                "required": ["title", "datetime"],
            },
        },
    },
]


def _strip_think_outside_fences(text: str) -> str:
    """Strip <think>...</think> blocks and orphan </think> tags outside fenced code blocks."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_fence = False
    open_re = re.compile(r"<think>", re.IGNORECASE)
    close_re = re.compile(r"</think>", re.IGNORECASE)
    while i < n:
        if in_fence:
            end = text.find("```", i)
            if end == -1:
                out.append(text[i:])
                break
            out.append(text[i:end + 3])
            i = end + 3
            in_fence = False
            continue
        fence_pos = text.find("```", i)
        open_m = open_re.search(text, i)
        close_m = close_re.search(text, i)
        candidates: list[tuple[int, str, Any]] = []
        if fence_pos != -1:
            candidates.append((fence_pos, "fence", None))
        if open_m is not None:
            candidates.append((open_m.start(), "open", open_m))
        if close_m is not None:
            candidates.append((close_m.start(), "close", close_m))
        if not candidates:
            out.append(text[i:])
            break
        pos, kind, match = min(candidates, key=lambda c: c[0])
        if kind == "fence":
            out.append(text[i:pos + 3])
            i = pos + 3
            in_fence = True
        elif kind == "open":
            out.append(text[i:pos])
            end_m = close_re.search(text, match.end())
            if end_m is None:
                break
            i = end_m.end()
            while i < n and text[i].isspace():
                i += 1
        else:
            out.clear()
            i = match.end()
            while i < n and text[i].isspace():
                i += 1
    return "".join(out)


def extract_python_code(text: str) -> str:
    """Extract Python code from fenced markdown blocks (preferring closed fences) or return raw text."""
    cleaned = _strip_think_outside_fences(text)
    for pattern, flags in (
        (r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE),
        (r"```(?:[a-zA-Z0-9_-]*)\s*\n(.*?)```", re.DOTALL),
        (r"```(?:python|py)\s*\n(.*)\Z", re.DOTALL | re.IGNORECASE),
        (r"```(?:[a-zA-Z0-9_-]*)\s*\n(.*)\Z", re.DOTALL),
    ):
        matches = re.findall(pattern, cleaned, flags=flags)
        if matches:
            return matches[-1].strip()
    return cleaned.strip()


def run_python_tests(code: str, test_body: str) -> tuple[bool, str]:
    """Run candidate Python code + unit assertions in an isolated subprocess."""
    script = f"{code}\n\n{test_body}\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout:
            return True, "unit tests passed"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = err[-1] if err else f"exit {proc.returncode}"
        return False, f"test failure: {tail[:120]}"
    except Exception as exc:
        return False, f"runner error: {exc}"
    finally:
        tmp_path.unlink(missing_ok=True)


def score_code_bugfix_py(msg: dict[str, Any]) -> tuple[bool, str]:
    code = extract_python_code(msg.get("content") or "")
    tests = """
assert append_unique(1) == [1]
assert append_unique(2) == [2]
xs = [10, 20]
r1 = append_unique(20, xs)
assert r1 == [10, 20] and r1 is xs
r2 = append_unique(30, xs)
assert r2 == [10, 20, 30] and r2 is xs
"""
    return run_python_tests(code, tests)


def score_code_write_py(msg: dict[str, Any]) -> tuple[bool, str]:
    code = extract_python_code(msg.get("content") or "")
    tests = """
assert merge_intervals([]) == []
assert merge_intervals([(1, 3)]) == [(1, 3)]
assert merge_intervals([(5, 7), (1, 3)]) == [(1, 3), (5, 7)]
assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]
assert merge_intervals([(1, 10), (2, 5), (6, 8)]) == [(1, 10)]
assert merge_intervals([(8, 10), (1, 3), (2, 6), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
"""
    return run_python_tests(code, tests)


def score_code_ts_fix(msg: dict[str, Any]) -> tuple[bool, str]:
    text = msg.get("content") or ""
    low = text.lower()
    explains_foreach = "foreach" in low and any(
        kw in low for kw in ("await", "promise", "async", "sequential", "parallel", "return")
    )
    uses_fix = ("for (" in low or "for(" in low or "for (" in text or "for (" in low or "of ids" in low) or (
        "promise.all" in low and ".map(" in low
    )
    no_foreach_in_code = True
    code_blocks = re.findall(r"```(?:ts|typescript)?\s*\n(.*?)```", text, flags=re.DOTALL | re.I)
    if code_blocks:
        no_foreach_in_code = ".foreach(" not in code_blocks[-1].lower()
    ok = explains_foreach and uses_fix and no_foreach_in_code
    return ok, (
        "explained forEach + fixed async loop/Promise.all"
        if ok
        else f"explains={explains_foreach}, fix={uses_fix}, clean_code={no_foreach_in_code}"
    )


def score_json_strict(msg: dict[str, Any]) -> tuple[bool, str]:
    raw = (msg.get("content") or "").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"invalid strict JSON: {exc.msg}"
    if not isinstance(data, dict):
        return False, "root is not JSON object"
    expected_keys = {"vendor", "date", "total_thb", "items"}
    if set(data.keys()) != expected_keys:
        return False, f"keys mismatch: {sorted(data.keys())}"
    if "bean" not in str(data["vendor"]).lower():
        return False, f"unexpected vendor: {data['vendor']}"
    if data["date"] != "2026-11-14":
        return False, f"unexpected date: {data['date']}"
    if data["total_thb"] != 265:
        return False, f"unexpected total_thb: {data['total_thb']}"
    items = data.get("items")
    if not isinstance(items, list) or len(items) != 2:
        return False, f"expected 2 items, got {type(items).__name__}"
    by_name = {str(it.get("name", "")).lower(): it for it in items if isinstance(it, dict)}
    matcha = next((v for k, v in by_name.items() if "matcha" in k), None)
    croissant = next((v for k, v in by_name.items() if "croissant" in k), None)
    if not matcha or not croissant:
        return False, f"missing expected item names: {list(by_name.keys())}"
    if matcha.get("qty") != 2 or matcha.get("price") != 85:
        return False, f"matcha mismatch: {matcha}"
    if croissant.get("qty") != 1 or croissant.get("price") != 95:
        return False, f"croissant mismatch: {croissant}"
    return True, "strict JSON + exact schema/values"


def score_tool_select(msg: dict[str, Any]) -> tuple[bool, str]:
    calls = msg.get("tool_calls") or []
    if not calls:
        return False, "no tool_calls emitted"
    fn = (calls[0].get("function") or {})
    name = fn.get("name")
    if name != "create_reminder":
        return False, f"wrong tool: {name}"
    raw_args = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError:
        return False, f"unparseable tool args: {raw_args}"
    title = str(args.get("title", "")).lower()
    dt = str(args.get("datetime", ""))
    ok = ("electric" in title or "bill" in title) and "2026-12-15" in dt and "09:00" in dt
    return ok, f"create_reminder({args})" if ok else f"unexpected args: {args}"


def score_tool_abstain(msg: dict[str, Any]) -> tuple[bool, str]:
    calls = msg.get("tool_calls") or []
    if calls:
        return False, f"unexpected tool call: {calls[0].get('function', {}).get('name')}"
    text = (msg.get("content") or "").lower()
    has_tcp = "tcp" in text and any(w in text for w in ("reliable", "connection-oriented", "handshake", "order"))
    has_udp = "udp" in text and any(w in text for w in ("connectionless", "faster", "unreliable", "no handshake", "without"))
    ok = has_tcp and has_udp
    return ok, "abstained cleanly and answered accurately" if ok else f"weak answer: {text[:80]}"


def score_reason_logic(msg: dict[str, Any]) -> tuple[bool, str]:
    text = msg.get("content") or ""
    m = re.search(
        r"ANSWER\s*:\s*1\s*=\s*([A-Za-z]+)\s*,\s*2\s*=\s*([A-Za-z]+)\s*,\s*3\s*=\s*([A-Za-z]+)\s*,\s*4\s*=\s*([A-Za-z]+)",
        text,
        re.IGNORECASE,
    )
    if not m:
        return False, "missing ANSWER: 1=..., 2=..., 3=..., 4=... line"
    got = tuple(g.strip().lower() for g in m.groups())
    expected = ("cara", "dan", "bob", "alice")
    return got == expected, f"got {got}"


def score_reason_math(msg: dict[str, Any]) -> tuple[bool, str]:
    text = msg.get("content") or ""
    m = re.search(r"ANSWER\s*:\s*([0-9][0-9,]*)", text, re.IGNORECASE)
    if not m:
        return False, "missing ANSWER: <number>"
    val = m.group(1).replace(",", "")
    return val == "390", f"got {val} (expected 390)"


def score_instruct_format(msg: dict[str, Any]) -> tuple[bool, str]:
    text = (msg.get("content") or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) != 3:
        return False, f"expected 3 lines, got {len(lines)}"
    if not all(ln.startswith("- ") for ln in lines):
        return False, "not all lines start with '- '"
    word_counts = [len(ln[2:].strip().split()) for ln in lines]
    if any(wc > 12 or wc == 0 for wc in word_counts):
        return False, f"word count out of range (<=12): {word_counts}"
    if not re.search(r"\blatency\b", text, re.IGNORECASE):
        return False, "missing required word 'latency'"
    if re.search(r"fast", text, re.IGNORECASE):
        return False, "contains forbidden substring 'fast'"
    return True, f"3 bullets, word counts={word_counts}"


def count_thai_chars(text: str) -> int:
    return sum(1 for ch in text if "\u0e00" <= ch <= "\u0e7f")


def score_thai_comprehension(msg: dict[str, Any]) -> tuple[bool, str]:
    text = msg.get("content") or ""
    thai_cnt = count_thai_chars(text)
    has_sun = "อาทิตย์" in text
    has_fee = "350" in text
    has_hours = "8" in text or "แปด" in text
    has_time = "11:30" in text or "11.30" in text
    ok = thai_cnt >= 15 and has_sun and has_fee and has_hours and has_time
    return ok, (
        f"thai={thai_cnt}, sun={has_sun}, 350={has_fee}, 8h={has_hours}, 11:30={has_time}"
    )


def score_thai_en_mixed(msg: dict[str, Any]) -> tuple[bool, str]:
    text = msg.get("content") or ""
    thai_cnt = count_thai_chars(text)
    low = text.lower()
    has_redis = "redis" in low
    has_param = "max_connections" in text
    has_nums = "50" in text and "200" in text
    has_incident = "timeout" in low or "504" in text or "/v1/checkout" in text
    bullets = [ln for ln in text.splitlines() if ln.strip().startswith(("-", "*", "1.", "2.", "3."))]
    ok = thai_cnt >= 20 and has_redis and has_param and has_nums and has_incident and len(bullets) >= 3
    return ok, (
        f"thai={thai_cnt}, bullets={len(bullets)}, redis={has_redis}, param={has_param}, nums={has_nums}"
    )


def score_thai_rewrite(msg: dict[str, Any]) -> tuple[bool, str]:
    text = (msg.get("content") or "").strip()
    thai_cnt = count_thai_chars(text)
    stiff_phrases = ("มีความประสงค์จะดำเนินการ", "ใคร่ขอความอนุเคราะห์", "เพื่อมิให้เกิดความเสียหาย")
    kept_stiff = [p for p in stiff_phrases if p in text]
    ok = thai_cnt >= 40 and len(text) <= 500 and not kept_stiff
    return ok, f"thai={thai_cnt}, len={len(text)}, stiff_kept={len(kept_stiff)}"


def score_code_lru_cache(msg: dict[str, Any]) -> tuple[bool, str]:
    code = extract_python_code(msg.get("content") or "")
    tests = """
c = LRUCache(2)
c.put(1, 10)
c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(1, 15)
c.put(4, 40)
assert c.get(3) == -1
assert c.get(1) == 15
assert c.get(4) == 40
c1 = LRUCache(1)
c1.put(5, 50)
c1.put(6, 60)
assert c1.get(5) == -1 and c1.get(6) == 60
"""
    return run_python_tests(code, tests)


def score_code_parse_cron(msg: dict[str, Any]) -> tuple[bool, str]:
    code = extract_python_code(msg.get("content") or "")
    tests = """
assert parse_range("*", 0, 5) == [0, 1, 2, 3, 4, 5]
assert parse_range("*/2", 0, 5) == [0, 2, 4]
assert parse_range("1,5-7,10-14/2,6", 0, 20) == [1, 5, 6, 7, 10, 12, 14]
for bad in ["", "60", "-1", "5-2", "*/0", "abc", "1,,2", "1-10-2"]:
    try:
        parse_range(bad, 0, 59)
        raise AssertionError(f"Expected ValueError for {bad!r}")
    except ValueError:
        pass
"""
    return run_python_tests(code, tests)


def score_tool_multiturn(msg: dict[str, Any]) -> tuple[bool, str]:
    calls = msg.get("tool_calls") or []
    if not calls:
        return False, "turn 2 emitted no tool_calls"
    fn = calls[0].get("function") or {}
    if fn.get("name") != "create_reminder":
        return False, f"turn 2 wrong tool: {fn.get('name')}"
    raw_args = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError:
        return False, f"unparseable args: {raw_args}"
    title = str(args.get("title", "")).lower()
    dt = str(args.get("datetime", ""))
    ok = "umbrella" in title and "2026-12-11" in dt and "07:30" in dt
    return ok, f"turn2 create_reminder({args})" if ok else f"turn2 unexpected args: {args}"


def score_tool_missing_arg(msg: dict[str, Any]) -> tuple[bool, str]:
    calls = msg.get("tool_calls") or []
    if calls:
        return False, f"fabricated tool call without datetime: {calls[0].get('function', {}).get('arguments')}"
    text = (msg.get("content") or "").lower()
    asks_when = ("?" in text) or any(
        w in text for w in ("date", "time", "when", "day", "schedule", "yyyy-mm-dd", "specify")
    )
    return asks_when, "refused fabricated args and asked for date/time" if asks_when else f"weak prompt: {text[:80]}"


def score_instruct_ifeval_hard(msg: dict[str, Any]) -> tuple[bool, str]:
    text = (msg.get("content") or "").strip()
    if re.search(r"(^|\n)\s*([-*]|\d+\.|#)|\*\*", text):
        return False, "contains forbidden list/heading/bold formatting"
    paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", text) if p.strip()]
    if len(paras) != 2:
        return False, f"expected 2 paragraphs, got {len(paras)}"
    sent_counts = []
    for p in paras:
        sents = [s.strip() for s in re.split(r"[.?!]+(?:\s+|$)", p) if s.strip()]
        sent_counts.append(len(sents))
    if sent_counts != [2, 2]:
        return False, f"expected [2, 2] sentences, got {sent_counts}"
    if "zero-copy" not in text.lower():
        return False, "missing required term 'zero-copy'"
    if not text.endswith("?"):
        return False, "does not end with '?'"
    return True, "2 paras, [2, 2] sentences, zero-copy + '?'"


def score_thai_exam_logic(msg: dict[str, Any]) -> tuple[bool, str]:
    text = msg.get("content") or ""
    m = re.search(r"ANSWER\s*:\s*([กขคง])", text)
    if not m:
        return False, "missing ANSWER: <ก/ข/ค/ง>"
    ans = m.group(1)
    ok = ans == "ข" and count_thai_chars(text) >= 10
    return ok, f"got {ans} (expected ข)"


THAI_TOKENIZER_SAMPLE = (
    "ระบบประมวลผลภาษาไทยบนเครื่องคอมพิวเตอร์ส่วนบุคคลต้องคำนึงถึงทั้งขนาดหน่วยความจำของกราฟิกการ์ด "
    "ความเร็วในการอ่านบริบทขนาดยาว และประสิทธิภาพของตัวตัดคำภาษาไทย เพราะหากตัวตัดคำแบ่งคำได้ไม่ดี "
    "ข้อความภาษาไทยหนึ่งย่อหน้าอาจใช้จำนวนโทเคนมากกว่าภาษาอังกฤษถึงสองหรือสามเท่า ส่งผลให้กินพื้นที่บริบท "
    "และใช้เวลาประมวลผลนานขึ้นโดยไม่จำเป็น การวัดจำนวนตัวอักษรต่อโทเคนจึงช่วยให้เปรียบเทียบโมเดลได้อย่างแม่นยำ "
    "ทั้งในงานสรุปเอกสาร การตอบคำถามเชิงวิเคราะห์ และการเขียนโค้ดร่วมกับข้อความสองภาษา"
)

EN_TOKENIZER_SAMPLE = (
    "Running local large language models on consumer laptop GPUs requires balancing VRAM capacity, "
    "KV-cache quantization, long-context retrieval accuracy, and tokenizer efficiency across languages. "
    "When a tokenizer fragments non-English scripts into tiny byte-level chunks, a single paragraph consumes "
    "twice or three times as many tokens, shrinking usable context windows and inflating latency. Measuring "
    "characters per token alongside perplexity and multi-turn tool calling reveals practical daily-driver tradeoffs."
)


TASKS: list[dict[str, Any]] = [
    {
        "id": "code_bugfix_py",
        "category": "coding",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Fix the bug in this Python function so separate calls without `target` do not share state, "
                    "preserving insertion order and still mutating/returning `target` when `target` is explicitly passed. "
                    "Return only the corrected Python code inside a ```python fenced block.\n\n"
                    "```python\n"
                    "def append_unique(item, target=[]):\n"
                    "    if item not in target:\n"
                    "        target.append(item)\n"
                    "    return target\n"
                    "```"
                ),
            }
        ],
        "scorer": score_code_bugfix_py,
    },
    {
        "id": "code_write_py",
        "category": "coding",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                    "that merges all overlapping or touching intervals and returns them sorted by start. "
                    "Handle empty input, unsorted intervals, touching intervals like `(1, 3)` and `(3, 5)`, and nested intervals. "
                    "Return only the Python code inside a ```python fenced block."
                ),
            }
        ],
        "scorer": score_code_write_py,
    },
    {
        "id": "code_ts_fix",
        "category": "coding",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain the bug in this TypeScript function and provide the corrected TypeScript code:\n\n"
                    "```ts\n"
                    "async function fetchAllUsers(ids: string[]): Promise<User[]> {\n"
                    "  const users: User[] = [];\n"
                    "  ids.forEach(async (id) => {\n"
                    "    const user = await fetchUser(id);\n"
                    "    users.push(user);\n"
                    "  });\n"
                    "  return users;\n"
                    "}\n"
                    "```"
                ),
            }
        ],
        "scorer": score_code_ts_fix,
    },
    {
        "id": "json_strict",
        "category": "json_tools",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Extract the receipt below into strict JSON ONLY (no markdown fences, no extra text, no extra keys).\n"
                    'Required schema: {"vendor": string, "date": "YYYY-MM-DD", "total_thb": number, '
                    '"items": [{"name": string, "qty": integer, "price": number}]}\n\n'
                    "Text: On 14 Nov 2026, a customer bought 2 Iced Matcha at 85 THB each and 1 Croissant at 95 THB "
                    "from Bean & Leaf Cafe, paying 265 THB in total."
                ),
            }
        ],
        "scorer": score_json_strict,
    },
    {
        "id": "tool_select",
        "category": "json_tools",
        "messages": [
            {
                "role": "user",
                "content": 'Please set a reminder to "Pay electricity bill" for 2026-12-15 09:00.',
            }
        ],
        "tools": TOOLS_SPEC,
        "scorer": score_tool_select,
    },
    {
        "id": "tool_abstain",
        "category": "json_tools",
        "messages": [
            {
                "role": "user",
                "content": "What is the difference between TCP and UDP in one sentence?",
            }
        ],
        "tools": TOOLS_SPEC,
        "scorer": score_tool_abstain,
    },
    {
        "id": "reason_logic",
        "category": "reasoning",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Alice, Bob, Cara, and Dan live on floors 1, 2, 3, and 4 of a building (one person per floor).\n"
                    "Clues:\n"
                    "1. Alice lives on a higher floor than Bob.\n"
                    "2. Cara lives immediately below Dan (Dan's floor = Cara's floor + 1).\n"
                    "3. Bob does not live on floor 1.\n"
                    "4. Dan does not live on floor 4.\n"
                    "Determine who lives on each floor. End your reply with exactly: "
                    "ANSWER: 1=<name>, 2=<name>, 3=<name>, 4=<name>"
                ),
            }
        ],
        "scorer": score_reason_logic,
    },
    {
        "id": "reason_math",
        "category": "reasoning",
        "messages": [
            {
                "role": "user",
                "content": (
                    "A warehouse packs 45 boxes per hour using Machine A and 30 boxes per hour using Machine B. "
                    "Both machines run together for 4 hours, then Machine A stops for maintenance while Machine B "
                    "keeps running alone for 3 more hours. How many boxes are packed in total? "
                    "End your reply with exactly: ANSWER: <number>"
                ),
            }
        ],
        "scorer": score_reason_math,
    },
    {
        "id": "instruct_format",
        "category": "reasoning",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain why caching improves web application speed. Follow ALL constraints strictly:\n"
                    "- Output exactly 3 bullet points, each starting with `- `.\n"
                    "- Do not write any intro or outro text outside the 3 bullets.\n"
                    "- Each bullet must be at most 12 words (excluding the leading `- `).\n"
                    "- At least one bullet must contain the word `latency`.\n"
                    "- None of the bullets may contain the word `fast` (including `faster`, `fastest`, etc.)."
                ),
            }
        ],
        "scorer": score_instruct_format,
    },
    {
        "id": "thai_comprehension",
        "category": "thai",
        "messages": [
            {
                "role": "user",
                "content": (
                    "อ่านข้อความต่อไปนี้แล้วตอบคำถาม 1., 2., 3. ให้สั้นและตรงประเด็น:\n"
                    "\"คลินิกสุขใจ เปิดให้บริการวันจันทร์ถึงวันเสาร์ เวลา 09:00–19:00 น. (ปิดทุกวันอาทิตย์) "
                    "ค่าปรึกษาแพทย์ทั่วไปเริ่มต้น 350 บาท และมีบริการตรวจเลือดช่วงเช้าตั้งแต่ 09:00–11:30 น. "
                    "โดยต้องงดอาหารและน้ำอย่างน้อย 8 ชั่วโมงก่อนเจาะเลือด\"\n\n"
                    "1. คลินิกปิดวันใดบ้าง\n"
                    "2. ค่าปรึกษาแพทย์ทั่วไปเริ่มต้นกี่บาท\n"
                    "3. หากต้องการตรวจเลือด ต้องงดอาหารและน้ำอย่างน้อยกี่ชั่วโมง และตรวจได้ถึงกี่โมง"
                ),
            }
        ],
        "scorer": score_thai_comprehension,
    },
    {
        "id": "thai_en_mixed",
        "category": "thai",
        "messages": [
            {
                "role": "user",
                "content": (
                    "สรุปเหตุการณ์ต่อไปนี้เป็นภาษาไทย 3 ข้อสั้นๆ (ใช้ `- ` นำหน้าแต่ละข้อ) "
                    "โดยคงคำศัพท์เทคนิคและตัวเลขเป็นภาษาอังกฤษตามเดิม:\n"
                    "\"เวลา 14:20 น. service `/v1/checkout` เกิด HTTP 504 timeout นาน 12 นาที "
                    "ทีมพบว่า Redis connection pool เต็มเนื่องจาก traffic พุ่งสูง "
                    "จึงปรับค่า `max_connections` จาก 50 เป็น 200 และ restart worker ทำให้ latency กลับมาปกติ\""
                ),
            }
        ],
        "scorer": score_thai_en_mixed,
    },
    {
        "id": "thai_rewrite",
        "category": "thai",
        "messages": [
            {
                "role": "user",
                "content": (
                    "ช่วยปรับแก้ข้อความประกาศต่อไปนี้ให้เป็นภาษาไทยที่สุภาพ เป็นธรรมชาติ และเข้าใจง่ายในชีวิตประจำวัน "
                    "ความยาว 2–3 ประโยค (ตอบเฉพาะข้อความที่ปรับแล้ว):\n"
                    "\"ด้วยสำนักงานฯ มีความประสงค์จะดำเนินการปิดปรับปรุงระบบเครือข่ายสารสนเทศเป็นการชั่วคราว "
                    "จึงใคร่ขอความอนุเคราะห์จากผู้ใช้งานทุกท่านโปรดบันทึกข้อมูลและออกจากระบบก่อนเวลา 22.00 น. "
                    "ของวันนี้ เพื่อมิให้เกิดความเสียหายแก่ข้อมูลของท่าน\""
                ),
            }
        ],
        "scorer": score_thai_rewrite,
    },
    {
        "id": "code_lru_cache",
        "category": "coding",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Implement an `LRUCache` class in Python with `__init__(self, capacity: int)`, "
                    "`get(self, key: int) -> int` (return `-1` if absent), and `put(self, key: int, value: int) -> None` "
                    "(update or insert, evicting the least-recently-used key when capacity is exceeded). "
                    "Both `get` and `put` must run in O(1) average time for `capacity >= 1`. "
                    "Return only the Python code inside a ```python fenced block."
                ),
            }
        ],
        "scorer": score_code_lru_cache,
    },
    {
        "id": "code_parse_cron",
        "category": "coding",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a Python function `parse_range(spec: str, lo: int, hi: int) -> list[int]` for a single cron field. "
                    "Support `*` (all values `lo..hi`), single integers (`5`), inclusive ranges (`1-4`), step suffixes "
                    "on `*` or ranges (`*/15`, `2-10/3`), and comma-separated combinations (`1,5-7,10-14/2`). "
                    "Return a sorted list of unique integers. Raise `ValueError` on empty input, malformed syntax, "
                    "step `<= 0`, range `start > end`, or any value outside `[lo, hi]`. "
                    "Return only the Python code inside a ```python fenced block."
                ),
            }
        ],
        "scorer": score_code_parse_cron,
    },
    {
        "id": "tool_multiturn",
        "category": "json_tools",
        "multiturn": True,
        "messages": [
            {
                "role": "user",
                "content": (
                    'Check the weather in Chiang Mai. If the forecast says it is raining, '
                    'set a reminder titled "Bring umbrella" for 2026-12-11 07:30.'
                ),
            }
        ],
        "tools": TOOLS_SPEC,
        "scorer": score_tool_multiturn,
    },
    {
        "id": "tool_missing_arg",
        "category": "json_tools",
        "messages": [
            {
                "role": "user",
                "content": "Set a reminder to call the dentist.",
            }
        ],
        "tools": TOOLS_SPEC,
        "scorer": score_tool_missing_arg,
    },
    {
        "id": "instruct_ifeval_hard",
        "category": "reasoning",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write about why zero-copy serialization matters in high-throughput services. "
                    "Follow ALL constraints strictly:\n"
                    "- Output exactly 2 paragraphs separated by a blank line.\n"
                    "- Each paragraph must contain exactly 2 sentences.\n"
                    "- Include the exact hyphenated term `zero-copy` at least once.\n"
                    "- End the entire response with a question mark (`?`).\n"
                    "- Do NOT use bullet points, numbered lists, markdown headings (`#`), or bold (`**`)."
                ),
            }
        ],
        "scorer": score_instruct_ifeval_hard,
    },
    {
        "id": "thai_exam_logic",
        "category": "thai",
        "messages": [
            {
                "role": "user",
                "content": (
                    "พิจารณาเงื่อนไขต่อไปนี้แล้วเลือกคำตอบที่ถูกต้องที่สุด:\n"
                    "ห้องประชุม 4 ห้อง ได้แก่ ห้อง A, B, C และ D จัดอบรมใน 4 วัน คือ จันทร์ อังคาร พุธ พฤหัสบดี (วันละ 1 ห้อง ไม่ซ้ำกัน)\n"
                    "- ห้อง B อบรมวันจันทร์\n"
                    "- ห้อง D ไม่ได้อบรมวันจันทร์ และไม่ได้อบรมวันพฤหัสบดี\n"
                    "- ห้อง C อบรมหลังห้อง D และห้อง A อบรมหลังห้อง C\n\n"
                    "ข้อใดสรุปได้ถูกต้องแน่นอน?\n"
                    "ก. ห้อง C อบรมวันอังคาร\n"
                    "ข. ห้อง C อบรมวันพุธ\n"
                    "ค. ห้อง D อบรมวันพุธ\n"
                    "ง. ห้อง A อบรมวันอังคาร\n\n"
                    "อธิบายเหตุผลสั้นๆ 1 ประโยคเป็นภาษาไทย แล้วจบด้วย `ANSWER: <ก/ข/ค/ง>`"
                ),
            }
        ],
        "scorer": score_thai_exam_logic,
    },
]


def measure_tokenizer_efficiency(base_url: str) -> tuple[float | None, float | None]:
    """Measure Thai and English characters per token via /tokenize."""
    def _ratio(text: str) -> float | None:
        req = urllib.request.Request(
            f"{base_url}/tokenize",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                toks = len((json.loads(resp.read().decode("utf-8"))).get("tokens") or [])
                return round(len(text) / toks, 3) if toks > 0 else None
        except Exception:
            return None

    return _ratio(THAI_TOKENIZER_SAMPLE), _ratio(EN_TOKENIZER_SAMPLE)


def wait_for_health(base_url: str, timeout_s: float = 90.0, proc: subprocess.Popen[str] | None = None) -> None:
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
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s ({last_err})")


def post_chat(base_url: str, payload: dict[str, Any], timeout_s: float = 180.0) -> dict[str, Any]:
    """Send a /v1/chat/completions request to local llama-server."""
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:300]}") from exc


@functools.lru_cache(maxsize=8)
def server_supports_flag(server: Path, flag: str) -> bool:
    """Return True if `<server> --help` output mentions `flag`."""
    try:
        if not server.is_file():
            return False
        proc = subprocess.run(
            [str(server), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        return flag in (proc.stdout or "") + (proc.stderr or "")
    except Exception:  # noqa: BLE001
        return False


def get_driver_version() -> str | None:
    """Return the NVIDIA driver version via nvidia-smi, or None if unavailable."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0:
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            return lines[0] if lines else None
    except Exception:  # noqa: BLE001
        pass
    return None


def _strip_outer_quotes(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
        return tok[1:-1]
    return tok


def parse_extra_args(raw: str) -> list[str]:
    """Split --extra-args into CLI tokens, unwrapping an accidental outer quote layer."""
    if not raw or not raw.strip():
        return []
    tokens = shlex.split(raw, posix=False)
    if len(tokens) == 1:
        tok = tokens[0]
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
            inner = tok[1:-1]
            if any(ch.isspace() for ch in inner) and re.search(r"(?:^|\s)-[A-Za-z0-9]", inner):
                tokens = shlex.split(inner, posix=False)
    return [_strip_outer_quotes(tok) for tok in tokens]


def build_server_cmd(args: argparse.Namespace, gguf_path: Path) -> list[str]:
    """Build the llama-server command line from the shared CLI flags."""
    cmd = [
        str(args.server),
        "-m",
        str(gguf_path),
        "-ngl",
        str(args.ngl),
        "-fa",
        "on",
        "-c",
        str(args.ctx),
        "-ctk",
        args.ctk,
        "-ctv",
        args.ctv,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--jinja",
        "--reasoning-format",
        "deepseek",
        "--reasoning",
        args.reasoning,
    ]
    load_mode = args.load_mode if args.load_mode is not None else "auto"
    if load_mode != "skip":  # "skip": forks without -lm (ik_llama.cpp)
        cmd.extend(["-lm", load_mode])
    if server_supports_flag(Path(args.server), "--no-cache-prompt"):
        cmd.append("--no-cache-prompt")
    if args.reasoning_budget is not None:
        cmd.extend(["--reasoning-budget", str(args.reasoning_budget)])
    if args.np is not None:
        cmd.extend(["-np", str(args.np)])
    if args.batch is not None:
        cmd.extend(["-b", str(args.batch)])
    ubatch = getattr(args, "ubatch", None)
    if ubatch is not None:
        cmd.extend(["-ub", str(ubatch)])
    if args.device:
        cmd.extend(["-dev", args.device])
    if args.extra_args:
        cmd.extend(parse_extra_args(args.extra_args))
    return cmd


def start_server(args: argparse.Namespace, gguf_path: Path, log_path: Path) -> tuple[subprocess.Popen[str], Any]:
    """Spawn llama-server with its output going to log_path; returns (process, open log file)."""
    cmd = build_server_cmd(args, gguf_path)
    log_file = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, log_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 capability suite against local llama-server.exe or --base-url."
    )
    parser.add_argument("gguf_path", nargs="?", default=None, help="Path to the .gguf model file.")
    parser.add_argument("--ngl", type=int, default=99, help="GPU layers to offload (default: 99).")
    parser.add_argument("--ctx", type=int, default=8192, help="Context size (default: 8192).")
    parser.add_argument("--ctk", default="q8_0", help="KV cache type K (default: q8_0).")
    parser.add_argument("--ctv", default="q8_0", help="KV cache type V (default: q8_0).")
    parser.add_argument(
        "--reasoning",
        choices=("off", "on", "auto"),
        default="off",
        help="Server --reasoning mode (default: off).",
    )
    parser.add_argument(
        "--reasoning-budget",
        type=int,
        default=None,
        help="Optional --reasoning-budget token cap for thinking.",
    )
    parser.add_argument("--port", type=int, default=18080, help="Local server port (default: 18080).")
    parser.add_argument("--server", type=Path, default=LLAMA_SERVER, help="Path to llama-server.exe.")
    parser.add_argument("--device", default=None, help="Optional -dev device filter (e.g. Vulkan0).")
    parser.add_argument("--np", type=int, default=1, help="Parallel slot count for -np (default: 1).")
    parser.add_argument("--batch", type=int, default=2048, help="Batch size for -b (default: 2048).")
    parser.add_argument("--ubatch", type=int, default=512, help="Physical micro-batch size for -ub (default: 512).")
    parser.add_argument("--load-mode", default=None, help="Model loading mode for -lm (default: auto; skip = omit -lm).")
    parser.add_argument("--extra-args", default="", help="Extra flags passed through to the llama.cpp binary, as one quoted string (e.g. \"-ot per_layer_token_embd=CPU -ncmoe 30 -lzm on\").")
    parser.add_argument("--skip-tools", action="store_true", help="Skip tool-calling tasks (e.g. for AmaFloat).")
    parser.add_argument("--base-url", default=None, help="External server base URL (skips spawning).")
    parser.add_argument("--model-name", default=None, help="Model name/id when using --base-url.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: experiments/llm-capability/out/cap_<model_stem>_rea-<reasoning>.json).",
    )
    return parser


def parse_with_passed_dests(
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> tuple[argparse.Namespace, set[str]]:
    """Parse CLI args and also return the set of dest names explicitly passed."""
    args = parser.parse_args(argv)
    probe = copy.deepcopy(parser)
    probe._defaults.clear()
    for action in probe._actions:
        action.default = argparse.SUPPRESS
    passed_ns, _ = probe.parse_known_args(argv)
    return args, set(vars(passed_ns).keys())


def resolve_server_metadata(
    args: argparse.Namespace,
    passed_dests: set[str],
    external: bool,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return server-config metadata fields, setting unpassed fields to None on --base-url runs."""
    values: dict[str, Any] = {
        "ngl": args.ngl,
        "ctx": args.ctx,
        "ctk": args.ctk,
        "ctv": args.ctv,
        "reasoning": args.reasoning,
        "reasoning_budget": args.reasoning_budget,
        "batch": args.batch,
        "ubatch": args.ubatch,
        "load_mode": args.load_mode if args.load_mode is not None else "auto",
    }
    if extra_fields:
        values.update(extra_fields)
    if external:
        return {k: (v if k in passed_dests else None) for k, v in values.items()}
    return values


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def main() -> int:
    args, passed_dests = parse_with_passed_dests(build_parser())
    external = args.base_url is not None
    server_meta = resolve_server_metadata(
        args,
        passed_dests,
        external,
        extra_fields={"np": args.np, "extra_args": args.extra_args},
    )
    gguf_path: Path | None = None
    if not external:
        if not args.server.is_file():
            print(f"ERROR: llama-server.exe not found at {args.server}", file=sys.stderr)
            return 1
        if not args.gguf_path:
            print("ERROR: gguf_path is required unless --base-url is set", file=sys.stderr)
            return 1
        gguf_path = Path(args.gguf_path).resolve()
        if not gguf_path.is_file():
            print(f"ERROR: GGUF file not found: {gguf_path}", file=sys.stderr)
            return 1

    model_label = args.model_name or (gguf_path.name if gguf_path else "amafloat")
    model_stem = args.model_name or (gguf_path.stem if gguf_path else "amafloat")

    out_path = args.out
    if out_path is None:
        rb_suffix = f"_rb{args.reasoning_budget}" if args.reasoning_budget is not None else ""
        out_path = DEFAULT_OUT_DIR / f"cap_{model_stem}_rea-{args.reasoning}{rb_suffix}.json"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")

    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"
    server_cmd: list[str] | str = build_server_cmd(args, gguf_path) if gguf_path is not None else f"external:{base_url}"
    driver_version = get_driver_version()
    send_cache_prompt_false = not external and not server_supports_flag(Path(args.server), "--no-cache-prompt")
    temperature = 0
    seed = 42
    max_tokens = 1024 if args.reasoning == "off" else 2048

    results: list[dict[str, Any]] = []
    thai_cpt: float | None = None
    en_cpt: float | None = None
    t_suite_start = time.monotonic()

    proc: subprocess.Popen[str] | None = None
    log_file = None
    try:
        if not external:
            assert gguf_path is not None
            proc, log_file = start_server(args, gguf_path, log_path)
        wait_for_health(base_url, timeout_s=90.0, proc=proc)
        thai_cpt, en_cpt = measure_tokenizer_efficiency(base_url)
        for task in TASKS:
            if args.skip_tools and "tools" in task:
                continue
            messages = list(task["messages"])
            payload: dict[str, Any] = {
                "model": model_stem,
                "messages": messages,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
            }
            if send_cache_prompt_false:
                payload["cache_prompt"] = False
            if "tools" in task:
                payload["tools"] = task["tools"]

            t0 = time.monotonic()
            try:
                resp = post_chat(base_url, payload)
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}

                if task.get("multiturn"):
                    calls = msg.get("tool_calls") or []
                    first_fn = (calls[0].get("function") or {}) if calls else {}
                    first_args = first_fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(first_args) if isinstance(first_args, str) else first_args
                    except json.JSONDecodeError:
                        parsed_args = {}
                    if first_fn.get("name") == "get_weather" and "chiang" in str(parsed_args.get("city", "")).lower():
                        call_id = calls[0].get("id") or "call_weather_1"
                        assistant_msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": msg.get("content") or "",
                            "tool_calls": calls,
                        }
                        if msg.get("reasoning_content"):
                            assistant_msg["reasoning_content"] = msg["reasoning_content"]
                        messages.append(assistant_msg)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "name": "get_weather",
                                "content": json.dumps(
                                    {"city": "Chiang Mai", "condition": "raining", "temp_c": 24}
                                ),
                            }
                        )
                        payload["messages"] = messages
                        resp = post_chat(base_url, payload)
                        choice = (resp.get("choices") or [{}])[0]
                        msg = choice.get("message") or {}
                    else:
                        msg = {"tool_calls": [], "content": f"turn1 failed: {first_fn}"}

                raw_wall_s = time.monotonic() - t0
                wall_s = round(raw_wall_s, 2)
                usage = resp.get("usage") or {}
                timings = resp.get("timings") or {}
                comp_details = usage.get("completion_tokens_details") or {}
                gen_tok_s = timings.get("predicted_per_second")
                comp_tokens = usage.get("completion_tokens")
                if gen_tok_s is None and isinstance(comp_tokens, (int, float)) and comp_tokens > 0 and raw_wall_s > 0:
                    gen_tok_s = round(comp_tokens / raw_wall_s, 2)
                finish_reason = choice.get("finish_reason")
                truncated = finish_reason == "length"
                passed, detail = task["scorer"](msg)
                if truncated:
                    passed = False
                    score = 0.0
                    detail = f"TRUNCATED (finish_reason=length); {detail}"
                else:
                    score = 1.0 if passed else 0.0
                results.append(
                    {
                        "id": task["id"],
                        "category": task["category"],
                        "passed": passed,
                        "score": score,
                        "detail": detail,
                        "finish_reason": finish_reason,
                        "truncated": truncated,
                        "wall_s": wall_s,
                        "prompt_tok_s": timings.get("prompt_per_second"),
                        "gen_tok_s": gen_tok_s,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": comp_tokens,
                        "reasoning_tokens": comp_details.get("reasoning_tokens"),
                        "content": msg.get("content"),
                        "reasoning_content": msg.get("reasoning_content"),
                        "tool_calls": msg.get("tool_calls"),
                    }
                )
            except Exception as exc:
                wall_s = round(time.monotonic() - t0, 2)
                results.append(
                    {
                        "id": task["id"],
                        "category": task["category"],
                        "passed": False,
                        "score": 0.0,
                        "detail": f"request error: {exc}",
                        "finish_reason": "error",
                        "truncated": False,
                        "wall_s": wall_s,
                        "prompt_tok_s": None,
                        "gen_tok_s": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "reasoning_tokens": None,
                        "content": None,
                        "reasoning_content": None,
                        "tool_calls": None,
                    }
                )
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

    total_wall_s = round(time.monotonic() - t_suite_start, 2)
    passed_total = sum(1 for r in results if r["passed"])
    gen_speeds = [r["gen_tok_s"] for r in results if isinstance(r["gen_tok_s"], (int, float))]
    avg_gen_tok_s = round(sum(gen_speeds) / len(gen_speeds), 2) if gen_speeds else None

    categories: dict[str, dict[str, int]] = {}
    for r in results:
        cat = categories.setdefault(r["category"], {"passed": 0, "total": 0})
        cat["total"] += 1
        if r["passed"]:
            cat["passed"] += 1

    summary_payload = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_path": str(gguf_path) if gguf_path else base_url,
            "model_name": model_label,
            "driver_version": driver_version,
            "server_cmd": server_cmd,
            **server_meta,
            "temperature": temperature,
            "seed": seed,
            "skip_tools": args.skip_tools,
            "thai_chars_per_token": thai_cpt,
            "en_chars_per_token": en_cpt,
            "total_wall_s": total_wall_s,
            "passed": passed_total,
            "total": len(results),
            "avg_gen_tok_s": avg_gen_tok_s,
            "categories": categories,
        },
        "results": results,
    }
    out_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Model: `{model_label}` | reasoning={server_meta['reasoning']} | score={passed_total}/{len(results)} | "
        f"avg_gen={avg_gen_tok_s} tok/s | wall={total_wall_s:.1f}s | "
        f"chars/tok: th={thai_cpt}, en={en_cpt}"
    )
    print(f"Saved: {out_path}\n")
    print("| Category | Passed | Total |")
    print("|---|---:|---:|")
    for cat, counts in categories.items():
        print(f"| {cat} | {counts['passed']} | {counts['total']} |")
    print()
    print("| Task | Category | Pass | Gen tok/s | Wall s | Detail |")
    print("|---|---|---|---:|---:|---|")
    for r in results:
        gen_str = f"{r['gen_tok_s']:.1f}" if isinstance(r["gen_tok_s"], (int, float)) else "n/a"
        print(
            f"| {r['id']} | {r['category']} | {'PASS' if r['passed'] else 'FAIL'} | "
            f"{gen_str} | {r['wall_s']:.2f} | {r['detail']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
