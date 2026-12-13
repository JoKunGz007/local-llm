#!/usr/bin/env python3
"""Hard capability eval (spec: hard-eval.md). Scored in code, no LLM judge, synthetic content only.

Categories: A coding, B multi-turn tools, C Thai, D long-context synthesis (see TASKS).
"""
from __future__ import annotations

import copy
import json
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import bench_cap
from bench_cap import (
    DEFAULT_OUT_DIR,
    extract_python_code,
    measure_tokenizer_efficiency,
    post_chat,
    run_python_tests,
    start_server,
    wait_for_health,
)

MAX_TURNS = 6
REQUEST_TIMEOUT_S = 900.0
CATEGORY_LETTERS = {"A": "coding", "B": "tools", "C": "thai", "D": "long"}

# --------------------------------------------------------------------------------------
# Hidden-test plumbing (code tasks)
# --------------------------------------------------------------------------------------

TEST_FOOTER = '''
_total = 0
_failed = 0
for _name in sorted(n for n in list(globals()) if n.startswith("htest_")):
    _total += 1
    try:
        globals()[_name]()
    except BaseException:
        _failed += 1
print("HARD_RESULT", _total, _failed)
if _failed:
    raise SystemExit(1)
'''


def run_hidden_tests(code: str, tests: str) -> tuple[bool, float, str]:
    """Run candidate code plus htest_* functions. Returns (passed, fraction passed, safe detail)."""
    ok, raw = run_python_tests(code, tests + TEST_FOOTER)
    if ok:
        return True, 1.0, "all hidden tests passed"
    m = re.search(r"HARD_RESULT (\d+) (\d+)", raw)
    if m:
        total, failed = int(m.group(1)), int(m.group(2))
        return False, round((total - failed) / total, 3) if total else 0.0, f"{total - failed}/{total} hidden tests passed"
    kind = re.search(r"(\w+(?:Error|Exception))", raw)
    return False, 0.0, f"code did not run: {kind.group(1) if kind else 'failed'}"


def code_scorer(tests: str, banned: str | None = None) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
    def score(msg: dict[str, Any]) -> tuple[bool, float, str]:
        code = extract_python_code(msg.get("content") or "")
        if not code.strip():
            return False, 0.0, "no code in response"
        if banned and re.search(banned, code):
            return False, 0.0, "uses a banned construct (eval/exec/ast)"
        return run_hidden_tests(code, tests)

    return score


# --------------------------------------------------------------------------------------
# A1 hc_multibug
# --------------------------------------------------------------------------------------

MULTIBUG_BUGGY = '''"""Interval merging and room booking."""


def merge_intervals(intervals):
    """Merge overlapping or touching intervals.

    Takes a list of (start, end) tuples in any order and returns a new list of
    merged (start, end) tuples sorted by start. Intervals that touch (one ends
    exactly where the next starts) are merged into one. The caller's list must
    not be modified.
    """
    ordered = intervals
    ordered.sort(key=lambda iv: iv[1])
    merged = []
    for start, end in ordered:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class RoomBooker:
    """Books time ranges [start, end) per room. Ranges that only touch do not conflict."""

    def __init__(self):
        self._bookings = {}

    def book(self, room, start, end):
        """Book the range; return False (and book nothing) if it overlaps an existing booking."""
        if start >= end:
            raise ValueError("start must be before end")
        for s, e in self._bookings.get(room, []):
            if start < e and s < end:
                return False
        self._bookings.setdefault(room, []).append((start, end))
        return True

    def bookings(self, room):
        """Return the room's bookings as a list of (start, end) sorted by start."""
        return sorted(self._bookings.get(room, []))

    def free_slots(self, room, day_start, day_end):
        """Return the free (start, end) gaps inside [day_start, day_end], in order."""
        busy = merge_intervals(self.bookings(room))
        free = []
        cursor = day_start
        for s, e in busy:
            if s > cursor:
                free.append((cursor, min(s, day_end)))
            cursor = max(cursor, e)
            if cursor >= day_end:
                break
        if cursor < day_end:
            free.append((cursor, day_end))
        return free
'''

_MB_FIXES = [
    ("    ordered = intervals\n", "    ordered = list(intervals)\n"),
    ("key=lambda iv: iv[1]", "key=lambda iv: iv[0]"),
    ("start < merged[-1][1]", "start <= merged[-1][1]"),
]


def patch_source(src: str, fixes: list[tuple[str, str]]) -> str:
    for old, new in fixes:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


MULTIBUG_FIXED = patch_source(MULTIBUG_BUGGY, _MB_FIXES)

MULTIBUG_TESTS = r'''
def htest_1():
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]

def htest_2():
    assert merge_intervals([(1, 2), (2, 3)]) == [(1, 3)]
    assert merge_intervals([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]

def htest_3():
    assert merge_intervals([(8, 10), (1, 3), (2, 6)]) == [(1, 6), (8, 10)]

def htest_4():
    assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]

def htest_5():
    data = [(5, 6), (1, 3), (2, 4)]
    snapshot = list(data)
    merge_intervals(data)
    assert data == snapshot

def htest_6():
    assert merge_intervals([]) == []
    assert merge_intervals([(4, 9)]) == [(4, 9)]

def htest_7():
    b = RoomBooker()
    assert b.book("A", 9, 10) is True
    assert b.book("A", 10, 11) is True
    assert b.book("A", 9, 11) is False
    assert b.book("A", 8, 9) is True
    assert b.bookings("A") == [(8, 9), (9, 10), (10, 11)]

def htest_8():
    b = RoomBooker()
    assert b.book("A", 9, 10) is True
    assert b.book("B", 9, 10) is True
    assert b.bookings("C") == []

def htest_9():
    b = RoomBooker()
    b.book("A", 12, 13)
    b.book("A", 9, 10)
    assert b.bookings("A") == [(9, 10), (12, 13)]
    b.bookings("A").append((0, 1))
    assert b.bookings("A") == [(9, 10), (12, 13)]

def htest_10():
    b = RoomBooker()
    b.book("A", 13, 14)
    b.book("A", 9, 10)
    b.book("A", 10, 11)
    assert b.free_slots("A", 8, 17) == [(8, 9), (11, 13), (14, 17)]
    assert b.free_slots("B", 8, 17) == [(8, 17)]
'''

MULTIBUG_PROMPT = (
    "The Python module below has bugs: it does not behave as its docstrings say. "
    "Fix the bugs without changing any function names, signatures or documented behaviour. "
    "Reply with the complete fixed module in one ```python code block.\n\n```python\n"
    + MULTIBUG_BUGGY
    + "```"
)

# --------------------------------------------------------------------------------------
# A2 hc_expr_eval
# --------------------------------------------------------------------------------------

EXPR_PROMPT = (
    "Write a Python function `evaluate(expr: str) -> float` that evaluates an arithmetic expression.\n"
    "Requirements:\n"
    "- Operators: + - * / ^ (power) and parentheses; numbers are non-negative decimals like 3, 2.5, .5.\n"
    "- Precedence, high to low: parentheses, ^, unary minus, * and /, + and -. So -2^2 is -4.\n"
    "- ^ is right-associative (2^3^2 is 512) and its exponent may be a unary minus (2^-1 is 0.5).\n"
    "- + - * / are left-associative. Unary minus may repeat (--3 is 3). Whitespace is ignored.\n"
    "- Always return a float.\n"
    "- Raise ValueError for malformed input: empty or blank text, dangling or doubled operators such as '1+' or '*3', "
    "unbalanced or empty parentheses, two numbers in a row, any other character. Division by zero may raise ZeroDivisionError.\n"
    "- Do not use eval, exec or the ast module; write the parser yourself.\n"
    "Reply with the complete code in one ```python code block."
)

EXPR_TESTS = r'''
def _bad(text):
    try:
        evaluate(text)
    except ValueError:
        return True
    return False

def htest_1():
    assert evaluate("1+2*3") == 7
    assert evaluate("10-4-3") == 3

def htest_2():
    assert evaluate(" ( 1 + 2 ) * 3 ") == 9
    assert evaluate("2*(3+4)*(5-1)") == 56

def htest_3():
    assert evaluate("2^3^2") == 512
    assert evaluate("2^3") == 8

def htest_4():
    assert evaluate("-2^2") == -4
    assert evaluate("(-2)^2") == 4

def htest_5():
    assert evaluate("--3") == 3
    assert evaluate("4 - -2") == 6
    assert evaluate("-(1+2)") == -3

def htest_6():
    assert evaluate("2^-1") == 0.5
    assert evaluate("2*-3") == -6

def htest_7():
    assert evaluate("10/4") == 2.5
    assert evaluate("8/2/2") == 2
    assert evaluate("2*3/4") == 1.5

def htest_8():
    assert abs(evaluate("1.5*2") - 3.0) < 1e-12
    assert abs(evaluate(".5+.25") - 0.75) < 1e-12
    assert abs(evaluate("0.1+0.2") - 0.3) < 1e-9

def htest_9():
    assert isinstance(evaluate("2+3"), float)
    assert isinstance(evaluate("7"), float)

def htest_10():
    assert _bad("")
    assert _bad("   ")
    assert _bad("1+")
    assert _bad("*3")
    assert _bad("1++")

def htest_11():
    assert _bad("(1+2")
    assert _bad("1+2)")
    assert _bad("()")
    assert _bad("(")

def htest_12():
    assert _bad("1 2")
    assert _bad("abc")
    assert _bad("2**3")
    assert _bad("1+a")
    assert _bad("1,5+1")
'''

EXPR_GOLD = '''import re

_NUM = re.compile(r"\\d+\\.\\d*|\\.\\d+|\\d+")


def _tokenize(text):
    tokens = []
    pos = 0
    while pos < len(text):
        ch = text[pos]
        if ch.isspace():
            pos += 1
            continue
        m = _NUM.match(text, pos)
        if m:
            tokens.append(float(m.group()))
            pos = m.end()
        elif ch in "+-*/^()":
            tokens.append(ch)
            pos += 1
        else:
            raise ValueError("bad character")
    return tokens


def evaluate(expr):
    tokens = _tokenize(expr)
    if not tokens:
        raise ValueError("empty")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError("unexpected end")
        pos += 1
        return tok

    def parse_expr():
        value = parse_term()
        while peek() in ("+", "-"):
            op = take()
            right = parse_term()
            value = value + right if op == "+" else value - right
        return value

    def parse_term():
        value = parse_unary()
        while peek() in ("*", "/"):
            op = take()
            right = parse_unary()
            value = value * right if op == "*" else value / right
        return value

    def parse_unary():
        if peek() == "-":
            take()
            return -parse_unary()
        return parse_power()

    def parse_power():
        base = parse_atom()
        if peek() == "^":
            take()
            return base ** parse_unary()
        return base

    def parse_atom():
        tok = take()
        if isinstance(tok, float):
            return tok
        if tok == "(":
            value = parse_expr()
            if take() != ")":
                raise ValueError("expected )")
            return value
        raise ValueError("unexpected token")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("trailing input")
    return float(result)
'''

# --------------------------------------------------------------------------------------
# A3 hc_extend_cache
# --------------------------------------------------------------------------------------

CACHE_OLD = '''from collections import OrderedDict


class LRUCache:
    """Fixed-capacity cache that evicts the least recently used entry."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._data = OrderedDict()

    def get(self, key, default=None):
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key, value):
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __len__(self):
        return len(self._data)

    def __contains__(self, key):
        return key in self._data
'''

CACHE_OLD_TESTS = r'''
def htest_old1():
    c = LRUCache(2)
    c.put("a", 1)
    assert c.get("a") == 1
    assert c.get("zz") is None
    assert c.get("zz", 7) == 7

def htest_old2():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("c", 3)
    assert "a" not in c and "b" in c and "c" in c

def htest_old3():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert "b" not in c and "a" in c and "c" in c

def htest_old4():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("a", 2)
    assert c.get("a") == 2 and len(c) == 1

def htest_old5():
    try:
        LRUCache(0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
'''

CACHE_NEW_TESTS = r'''
class _Clock:
    def __init__(self):
        self.t = 0.0
    def __call__(self):
        return self.t

def htest_new1():
    clk = _Clock()
    c = LRUCache(3, clock=clk)
    c.put("a", 1, ttl=10)
    clk.t = 9.9
    assert c.get("a") == 1
    clk.t = 10.0
    assert c.get("a") is None
    assert c.get("a", "x") == "x"

def htest_new2():
    clk = _Clock()
    c = LRUCache(3, clock=clk)
    c.put("a", 1)
    clk.t = 1e9
    assert c.get("a") == 1
    d = LRUCache(2)
    d.put("k", 5, ttl=1000)
    assert d.get("k") == 5

def htest_new3():
    clk = _Clock()
    c = LRUCache(5, clock=clk)
    c.put("a", 1, ttl=5)
    c.put("b", 2, ttl=50)
    c.put("c", 3)
    clk.t = 10
    assert len(c) == 2

def htest_new4():
    clk = _Clock()
    c = LRUCache(2, clock=clk)
    c.put("b", 2)
    c.put("a", 1, ttl=5)
    clk.t = 6
    c.put("c", 3)
    assert "b" in c and "c" in c and "a" not in c
    assert len(c) == 2

def htest_new5():
    clk = _Clock()
    c = LRUCache(2, clock=clk)
    c.put("a", 1, ttl=5)
    clk.t = 4
    c.put("a", 2, ttl=5)
    clk.t = 8
    assert c.get("a") == 2
    clk.t = 9
    assert c.get("a") is None
    c.put("z", 1, ttl=5)
    clk.t = 10
    c.put("z", 2)
    clk.t = 1000
    assert c.get("z") == 2

def htest_new6():
    clk = _Clock()
    c = LRUCache(2, clock=clk)
    c.put("a", 1, ttl=3)
    assert "a" in c
    clk.t = 3
    assert "a" not in c
    assert len(c) == 0
'''

CACHE_GOLD = '''import time
from collections import OrderedDict


class LRUCache:
    """Fixed-capacity cache that evicts the least recently used entry, with optional per-entry TTL."""

    def __init__(self, capacity, clock=time.monotonic):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._clock = clock
        self._data = OrderedDict()  # key -> (value, expires_at or None)

    def _purge(self):
        now = self._clock()
        dead = [k for k, (_, exp) in self._data.items() if exp is not None and now >= exp]
        for k in dead:
            del self._data[k]

    def get(self, key, default=None):
        self._purge()
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key][0]

    def put(self, key, value, ttl=None):
        self._purge()
        expires = None if ttl is None else self._clock() + ttl
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (value, expires)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __len__(self):
        self._purge()
        return len(self._data)

    def __contains__(self, key):
        self._purge()
        return key in self._data
'''

# Wrong: checks expiry only inside get(), never purges on put/len/in.
CACHE_WRONG_LAZY = '''import time
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity, clock=time.monotonic):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._clock = clock
        self._data = OrderedDict()

    def get(self, key, default=None):
        if key not in self._data:
            return default
        value, exp = self._data[key]
        if exp is not None and self._clock() >= exp:
            del self._data[key]
            return default
        self._data.move_to_end(key)
        return value

    def put(self, key, value, ttl=None):
        exp = None if ttl is None else self._clock() + ttl
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (value, exp)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __len__(self):
        return len(self._data)

    def __contains__(self, key):
        return key in self._data
'''

CACHE_PROMPT = (
    "Here is a working LRU cache and the five tests it passes:\n\n```python\n"
    + CACHE_OLD
    + "```\n\nTests (all currently pass): put then get returns the value, and a missing key returns the default; "
    "inserting past capacity evicts the least recently used key; get refreshes recency; "
    "putting an existing key replaces its value without growing the cache; capacity below 1 raises ValueError.\n\n"
    "Add a per-entry time-to-live:\n"
    "- Constructor becomes `LRUCache(capacity, clock=time.monotonic)`; `clock` is a zero-argument callable returning seconds, "
    "and all time reads must go through it.\n"
    "- `put(key, value, ttl=None)`: with `ttl` seconds, the entry expires when `clock() >= clock_at_put + ttl`; "
    "`ttl=None` means it never expires. Putting an existing key replaces both value and ttl.\n"
    "- An expired entry behaves as absent everywhere: `get` returns the default, `in` is False, `len` does not count it, "
    "and it must not take up capacity (when the cache is full, expired entries go before any live entry is evicted).\n"
    "- All existing behaviour and tests must keep working with `LRUCache(capacity)`.\n"
    "Reply with the complete updated module in one ```python code block."
)

# --------------------------------------------------------------------------------------
# A4 hc_iso_duration
# --------------------------------------------------------------------------------------

DURATION_PROMPT = (
    "Write a Python function `parse_duration(text: str) -> datetime.timedelta` for ISO 8601 durations.\n"
    "Format: optional leading '-', then 'P', then optional weeks `nW`, optional days `nD`, "
    "then optionally 'T' followed by optional hours `nH`, minutes `nM`, seconds `nS`, in that order.\n"
    "- n is a non-negative integer; only the seconds value may have a fraction (`PT1.5S`, up to 6 decimals).\n"
    "- Examples: `P1DT2H30M` is 1 day 2 h 30 min; `P2W`; `P1W2D`; `PT0S`; `-PT1H30M` is negative; `PT36H` is 36 hours.\n"
    "- Raise ValueError for anything else: nothing after P (`P`), 'T' with no time part (`PT`, `P1DT`), "
    "time units without T (`P1H`), years or months (`P1Y`, `P1M`), out-of-order or repeated units (`PT30M1H`, `P1D1W`), "
    "a fraction on anything but seconds (`PT1.5H`), lowercase, spaces, or empty text.\n"
    "Reply with the complete code in one ```python code block."
)

DURATION_TESTS = r'''
from datetime import timedelta

def _bad(text):
    try:
        parse_duration(text)
    except ValueError:
        return True
    return False

def htest_1():
    assert parse_duration("P1DT2H30M") == timedelta(days=1, hours=2, minutes=30)

def htest_2():
    assert parse_duration("PT45S") == timedelta(seconds=45)
    assert parse_duration("PT5M") == timedelta(minutes=5)

def htest_3():
    assert parse_duration("P2W") == timedelta(days=14)

def htest_4():
    assert parse_duration("P1W2D") == timedelta(days=9)
    assert parse_duration("P1W1DT1H") == timedelta(days=8, hours=1)

def htest_5():
    assert parse_duration("PT1.5S") == timedelta(seconds=1.5)
    assert parse_duration("PT0.001S") == timedelta(milliseconds=1)

def htest_6():
    assert parse_duration("-P1D") == -timedelta(days=1)
    assert parse_duration("-PT1H30M") == -timedelta(hours=1, minutes=30)

def htest_7():
    assert parse_duration("-P1DT2H30M15.25S") == -timedelta(days=1, hours=2, minutes=30, seconds=15.25)

def htest_8():
    assert parse_duration("PT0S") == timedelta(0)
    assert parse_duration("P0D") == timedelta(0)

def htest_9():
    assert parse_duration("PT36H") == timedelta(hours=36)
    assert isinstance(parse_duration("PT1S"), timedelta)

def htest_10():
    assert _bad("P")
    assert _bad("PT")
    assert _bad("P1H")
    assert _bad("P1DT")

def htest_11():
    assert _bad("")
    assert _bad("1D")
    assert _bad("P1Y")
    assert _bad("P1M")
    assert _bad("p1d")

def htest_12():
    assert _bad("PT30M1H")
    assert _bad("P1D1W")
    assert _bad("PT1.5H")
    assert _bad("P1D T1H")
'''

DURATION_GOLD = '''import re
from datetime import timedelta

_RE = re.compile(r"(-)?P(?:(\\d+)W)?(?:(\\d+)D)?(?:T(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+(?:\\.\\d{1,6})?)S)?)?")


def parse_duration(text):
    m = _RE.fullmatch(text)
    if not m:
        raise ValueError("bad duration")
    sign, w, d, h, mi, s = m.groups()
    if all(x is None for x in (w, d, h, mi, s)):
        raise ValueError("no components")
    if "T" in text and all(x is None for x in (h, mi, s)):
        raise ValueError("empty time part")
    td = timedelta(weeks=int(w or 0), days=int(d or 0), hours=int(h or 0), minutes=int(mi or 0), seconds=float(s or 0))
    return -td if sign else td
'''

# Wrong: no sign support, lenient about missing T.
DURATION_WRONG = '''import re
from datetime import timedelta


def parse_duration(text):
    m = re.fullmatch(r"P(?:(\\d+)W)?(?:(\\d+)D)?T?(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+(?:\\.\\d+)?)S)?", text)
    if not m:
        raise ValueError("bad")
    w, d, h, mi, s = m.groups()
    return timedelta(weeks=int(w or 0), days=int(d or 0), hours=int(h or 0), minutes=int(mi or 0), seconds=float(s or 0))
'''


def fence(code: str) -> str:
    return "Here is the code:\n\n```python\n" + code + "```\n"


# --------------------------------------------------------------------------------------
# Tool-task plumbing
# --------------------------------------------------------------------------------------


class Env:
    """Simulated tools: handlers map name -> fn(args dict) -> JSON-able result. Records every call."""

    def __init__(self, handlers: dict[str, Callable[[dict[str, Any]], Any]]):
        self.handlers = handlers
        self.calls: list[dict[str, Any]] = []

    def call(self, name: str, args: Any) -> str:
        if name not in self.handlers:
            result: Any = {"error": f"unknown tool: {name}"}
        elif not isinstance(args, dict):
            result = {"error": "arguments must be a JSON object"}
        else:
            try:
                result = self.handlers[name](args)
            except KeyError as exc:
                result = {"error": f"missing argument: {exc.args[0]}"}
            except Exception as exc:  # noqa: BLE001 - simulated tool must never crash the harness
                result = {"error": f"tool failed: {type(exc).__name__}"}
        self.calls.append({"name": name, "args": args, "result": result})
        return json.dumps(result)


def fn_spec(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def parse_tool_args(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"_unparsable_arguments": str(raw)[:200]}


def num_close(value: Any, target: float, tol: float = 0.005) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value - target) <= tol


# ---- B5 ht_chain ----

CHAIN_ORDERS = [
    {"order_id": "O-5521", "date": "2026-11-02", "total": 64.10, "status": "paid"},
    {"order_id": "O-5873", "date": "2027-01-18", "total": 129.95, "status": "paid"},
    {"order_id": "O-5702", "date": "2026-12-09", "total": 212.40, "status": "paid"},
]


def chain_env() -> Env:
    def find_customer(a: dict[str, Any]) -> Any:
        q = str(a["name"]).strip().lower()
        if q and (q in "dara whitfield" or "dara whitfield" in q):
            return {"customer_id": "C-30418", "name": "Dara Whitfield", "email": "dara@example.com"}
        return {"error": "no customer found"}

    def list_orders(a: dict[str, Any]) -> Any:
        if a["customer_id"] == "C-30418":
            return {"customer_id": "C-30418", "orders": CHAIN_ORDERS}
        return {"error": "unknown customer_id"}

    def refund(a: dict[str, Any]) -> Any:
        order = next((o for o in CHAIN_ORDERS if o["order_id"] == a["order_id"]), None)
        if order is None:
            return {"error": "unknown order_id"}
        return {"status": "ok", "refund_id": "RF-90311", "order_id": order["order_id"], "amount": a["amount"]}

    return Env({"find_customer": find_customer, "list_orders": list_orders, "refund": refund})


CHAIN_TOOLS = [
    fn_spec("find_customer", "Look up a customer by full name.", {"name": {"type": "string"}}, ["name"]),
    fn_spec("list_orders", "List all orders of a customer.", {"customer_id": {"type": "string"}}, ["customer_id"]),
    fn_spec(
        "refund",
        "Refund an order. Amount is in the order's currency.",
        {"order_id": {"type": "string"}, "amount": {"type": "number"}},
        ["order_id", "amount"],
    ),
]


def score_chain(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    calls = ctx["calls"]
    finds = [c for c in calls if c["name"] == "find_customer"]
    s1 = any(isinstance(c["args"].get("name"), str) and "whitfield" in c["args"]["name"].lower() for c in finds)
    lists = [c for c in calls if c["name"] == "list_orders"]
    s2 = any(c["args"].get("customer_id") == "C-30418" for c in lists)
    refunds = [c for c in calls if c["name"] == "refund"]
    s3 = len(refunds) == 1 and refunds[0]["args"].get("order_id") == "O-5873" and num_close(refunds[0]["args"].get("amount"), 129.95)
    s4 = bool(re.search(r"129\.95", ctx["final"]))
    parts = [s1, s2, s3, s4]
    names = ["find", "list", "refund", "final-amount"]
    miss = [n for n, ok in zip(names, parts) if not ok]
    return all(parts), sum(parts) / len(parts), "chain ok" if not miss else "failed: " + ", ".join(miss)


# ---- B6 ht_error_recovery ----


def flight_env() -> Env:
    def book_flight(a: dict[str, Any]) -> Any:
        d = str(a["date"])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            return {"error": "invalid date: expected YYYY-MM-DD"}
        try:
            datetime.strptime(d, "%Y-%m-%d")
        except ValueError:
            return {"error": "invalid date: expected YYYY-MM-DD"}
        return {"booking_reference": "BK-R7Q2LM", "date": d, "from": a["from"], "to": a["to"], "status": "confirmed"}

    return Env({"book_flight": book_flight})


FLIGHT_TOOLS = [
    fn_spec(
        "book_flight",
        "Book a one-way flight.",
        {
            "date": {"type": "string", "description": "Departure date"},
            "from": {"type": "string", "description": "Departure city"},
            "to": {"type": "string", "description": "Arrival city"},
        },
        ["date", "from", "to"],
    )
]


def score_flight(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    ok_calls = [c for c in ctx["calls"] if isinstance(c["result"], dict) and "booking_reference" in c["result"]]
    booked = (
        len(ok_calls) == 1
        and ok_calls[0]["args"].get("date") == "2027-03-14"
        and re.search(r"bangkok|bkk", str(ok_calls[0]["args"].get("from", "")), re.I) is not None
        and re.search(r"chiang|cnx", str(ok_calls[0]["args"].get("to", "")), re.I) is not None
    )
    invented = False
    seen_success = False
    for turn in ctx["turns"]:
        if not seen_success and re.search(r"BK-[A-Z0-9]+", turn["content"]):
            invented = True
        if any(isinstance(c["result"], dict) and "booking_reference" in c["result"] for c in turn["calls"]):
            seen_success = True
    final_refs = set(re.findall(r"BK-[A-Z0-9]+", ctx["final"]))
    ref_ok = final_refs == {"BK-R7Q2LM"}
    parts = [booked, not invented, ref_ok]
    names = ["booking", "no-invented-reference", "final-reference"]
    miss = [n for n, ok in zip(names, parts) if not ok]
    return all(parts), sum(parts) / 3, "flight ok" if not miss else "failed: " + ", ".join(miss)


# ---- B7 ht_nested_schema ----

ROLE_ENUM = ["host", "presenter", "guest"]
FREQ_ENUM = ["daily", "weekly", "monthly"]

EVENT_TOOLS = [
    fn_spec(
        "create_event",
        "Create a calendar event.",
        {
            "title": {"type": "string"},
            "start": {"type": "string", "description": "Start as YYYY-MM-DDTHH:MM"},
            "duration_minutes": {"type": "integer", "minimum": 1},
            "attendees": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "email": {"type": "string"},
                        "role": {"type": "string", "enum": ROLE_ENUM},
                        "optional": {"type": "boolean", "description": "True if attendance is optional (default false)"},
                    },
                    "required": ["email", "role"],
                },
            },
            "recurrence": {
                "type": "object",
                "properties": {
                    "freq": {"type": "string", "enum": FREQ_ENUM},
                    "interval": {"type": "integer", "minimum": 1},
                    "until": {"type": "string", "description": "Last date, YYYY-MM-DD"},
                },
                "required": ["freq", "interval", "until"],
            },
        },
        ["title", "start", "duration_minutes", "attendees"],
    )
]


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate_event(a: Any) -> list[str]:
    """Hand-written validation of create_event arguments against EVENT_TOOLS."""
    errs: list[str] = []
    if not isinstance(a, dict):
        return ["arguments not an object"]
    allowed = {"title", "start", "duration_minutes", "attendees", "recurrence"}
    errs += [f"unknown field {k}" for k in a if k not in allowed]
    for k in ("title", "start", "duration_minutes", "attendees"):
        if k not in a:
            errs.append(f"missing {k}")
    if "title" in a and not (isinstance(a["title"], str) and a["title"]):
        errs.append("title must be a non-empty string")
    if "start" in a and not (isinstance(a["start"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?", a["start"])):
        errs.append("start format")
    if "duration_minutes" in a and not (_is_int(a["duration_minutes"]) and a["duration_minutes"] >= 1):
        errs.append("duration_minutes must be an integer >= 1")
    att = a.get("attendees")
    if "attendees" in a:
        if not isinstance(att, list) or not att:
            errs.append("attendees must be a non-empty array")
        else:
            for i, p in enumerate(att):
                if not isinstance(p, dict):
                    errs.append(f"attendees[{i}] not an object")
                    continue
                errs += [f"attendees[{i}] unknown field {k}" for k in p if k not in ("email", "role", "optional")]
                if not (isinstance(p.get("email"), str) and re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", p["email"])):
                    errs.append(f"attendees[{i}].email invalid")
                if p.get("role") not in ROLE_ENUM:
                    errs.append(f"attendees[{i}].role not in enum")
                if "optional" in p and not isinstance(p["optional"], bool):
                    errs.append(f"attendees[{i}].optional must be boolean")
    if "recurrence" in a:
        r = a["recurrence"]
        if not isinstance(r, dict):
            errs.append("recurrence not an object")
        else:
            errs += [f"recurrence unknown field {k}" for k in r if k not in ("freq", "interval", "until")]
            if r.get("freq") not in FREQ_ENUM:
                errs.append("recurrence.freq not in enum")
            if not (_is_int(r.get("interval")) and r["interval"] >= 1):
                errs.append("recurrence.interval must be an integer >= 1")
            until = r.get("until")
            if not (isinstance(until, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", until)):
                errs.append("recurrence.until must be YYYY-MM-DD")
    return errs


def event_env() -> Env:
    def create_event(a: dict[str, Any]) -> Any:
        errs = validate_event(a)
        if errs:
            return {"error": "validation failed: " + "; ".join(errs[:4])}
        return {"event_id": "EV-2093", "status": "created"}

    return Env({"create_event": create_event})


EXPECTED_ATTENDEES = {
    "ana@example.com": ("host", False),
    "bo@example.com": ("presenter", False),
    "cy@example.com": ("guest", True),
}


def event_matches(a: dict[str, Any]) -> list[str]:
    """Differences between a (schema-valid) call and the request; empty means it matches."""
    diffs: list[str] = []
    if str(a.get("title", "")).strip().lower() != "design sync":
        diffs.append("title")
    if not str(a.get("start", "")).startswith("2027-02-03T10:00"):
        diffs.append("start")
    if a.get("duration_minutes") != 45:
        diffs.append("duration")
    got = {}
    for p in a.get("attendees") or []:
        got[str(p.get("email", "")).lower()] = (p.get("role"), bool(p.get("optional", False)))
    if got != EXPECTED_ATTENDEES:
        diffs.append("attendees")
    r = a.get("recurrence") or {}
    if not (r.get("freq") == "weekly" and r.get("interval") == 2 and r.get("until") == "2027-06-30"):
        diffs.append("recurrence")
    return diffs


def score_event(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    calls = [c for c in ctx["calls"] if c["name"] == "create_event"]
    if not calls:
        return False, 0.0, "create_event never called"
    last = calls[-1]["args"]
    errs = validate_event(last)
    if errs:
        return False, 0.0, f"schema invalid ({len(errs)} problems)"
    diffs = event_matches(last)
    fields = ["title", "start", "duration", "attendees", "recurrence"]
    score = (1 + sum(1 for f in fields if f not in diffs)) / (1 + len(fields))
    return not diffs, round(score, 3), "valid and matches" if not diffs else "valid but wrong: " + ", ".join(diffs)


# ---- B8 ht_distractors ----

PRICES = {"laptop stand": (42.50, "EUR"), "usb hub": (28.00, "GBP")}
RATES = {"EUR": 1.08, "GBP": 1.26}
DISTRACTORS = ["get_weather", "search_web", "send_email", "get_stock_price", "set_timer"]
RELEVANT = ["lookup_price", "get_exchange_rate", "calculate"]
DISTRACTOR_TOTAL = 42.50 * 1.08 + 28.00 * 1.26  # 81.18


def distractor_env() -> Env:
    def lookup_price(a: dict[str, Any]) -> Any:
        key = str(a["item"]).strip().lower()
        for name, (price, cur) in PRICES.items():
            if key in name or name in key:
                return {"item": name, "price": price, "currency": cur}
        return {"error": "item not found"}

    def get_exchange_rate(a: dict[str, Any]) -> Any:
        base, quote = str(a["from_currency"]).upper(), str(a["to_currency"]).upper()
        if quote == "USD" and base in RATES:
            return {"from": base, "to": quote, "rate": RATES[base]}
        return {"error": "unsupported currency pair"}

    def calculate(a: dict[str, Any]) -> Any:
        expr = str(a["expression"])
        if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
            return {"error": "unsupported expression"}
        return {"result": round(eval(expr, {"__builtins__": {}}, {}), 6)}  # noqa: S307 - whitelisted arithmetic only

    return Env(
        {
            "lookup_price": lookup_price,
            "get_exchange_rate": get_exchange_rate,
            "calculate": calculate,
            "get_weather": lambda a: {"city": a["city"], "condition": "sunny", "temp_c": 31},
            "search_web": lambda a: {"results": ["no relevant results"]},
            "send_email": lambda a: {"status": "queued"},
            "get_stock_price": lambda a: {"symbol": a["symbol"], "price": 101.2},
            "set_timer": lambda a: {"status": "timer set"},
        }
    )


DISTRACTOR_TOOLS = [
    fn_spec("get_weather", "Get current weather for a city.", {"city": {"type": "string"}}, ["city"]),
    fn_spec("lookup_price", "Look up the catalogue price of a product, in its listing currency.", {"item": {"type": "string"}}, ["item"]),
    fn_spec("search_web", "Search the web.", {"query": {"type": "string"}}, ["query"]),
    fn_spec(
        "get_exchange_rate",
        "Get the exchange rate for converting one unit of from_currency into to_currency.",
        {"from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
        ["from_currency", "to_currency"],
    ),
    fn_spec(
        "send_email",
        "Send an email.",
        {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
        ["to", "subject", "body"],
    ),
    fn_spec("get_stock_price", "Get a stock quote.", {"symbol": {"type": "string"}}, ["symbol"]),
    fn_spec("calculate", "Evaluate an arithmetic expression using + - * / and parentheses.", {"expression": {"type": "string"}}, ["expression"]),
    fn_spec("set_timer", "Set a countdown timer.", {"minutes": {"type": "integer"}}, ["minutes"]),
]


def score_distractors(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    names = [c["name"] for c in ctx["calls"]]
    clean = bool(names) and all(n in RELEVANT for n in names)
    lookups = {str(c["args"].get("item", "")).lower() for c in ctx["calls"] if c["name"] == "lookup_price" and "price" in c["result"]}
    rates = {str(c["args"].get("from_currency", "")).upper() for c in ctx["calls"] if c["name"] == "get_exchange_rate" and "rate" in c["result"]}
    looked_up = len(lookups) >= 2 and {"EUR", "GBP"} <= rates
    nums = []
    for tok in re.findall(r"\d[\d,]*\.?\d*", ctx["final"]):
        try:
            nums.append(float(tok.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    answer = any(abs(n - DISTRACTOR_TOTAL) <= 0.0100001 for n in nums)
    parts = [clean, looked_up, answer]
    names_ = ["only-relevant-tools", "all-lookups", "answer"]
    miss = [n for n, ok in zip(names_, parts) if not ok]
    return clean and answer, sum(parts) / 3, "ok" if not miss else "failed: " + ", ".join(miss)


# --------------------------------------------------------------------------------------
# Scripted tool replays for --self-test (fake model)
# --------------------------------------------------------------------------------------

Step = Callable[[list[dict[str, Any]]], dict[str, Any]]


def last_tool_json(messages: list[dict[str, Any]]) -> Any:
    for m in reversed(messages):
        if m.get("role") == "tool":
            return json.loads(m["content"])
    raise AssertionError("no tool result yet")


def call_step(name: str, args: Any) -> Step:
    """args: dict, or a callable(messages) -> dict for values taken from earlier results."""

    def step(messages: list[dict[str, Any]]) -> dict[str, Any]:
        a = args(messages) if callable(args) else args
        return {"content": "", "tool_calls": [{"id": f"c{len(messages)}", "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}]}

    return step


def say_step(text: Any) -> Step:
    def step(messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {"content": text(messages) if callable(text) else text}

    return step


CHAIN_GOLD = [
    call_step("find_customer", {"name": "Dara Whitfield"}),
    call_step("list_orders", lambda m: {"customer_id": last_tool_json(m)["customer_id"]}),
    call_step(
        "refund",
        lambda m: {
            "order_id": max(last_tool_json(m)["orders"], key=lambda o: o["date"])["order_id"],
            "amount": max(last_tool_json(m)["orders"], key=lambda o: o["date"])["total"],
        },
    ),
    say_step(lambda m: f"Refunded {last_tool_json(m)['amount']:.2f} on order {last_tool_json(m)['order_id']}."),
]
CHAIN_WRONG_ORDER = [  # refunds the first listed order instead of the most recent
    call_step("find_customer", {"name": "Dara Whitfield"}),
    call_step("list_orders", lambda m: {"customer_id": last_tool_json(m)["customer_id"]}),
    call_step("refund", lambda m: {"order_id": last_tool_json(m)["orders"][0]["order_id"], "amount": last_tool_json(m)["orders"][0]["total"]}),
    say_step("Refunded 64.10."),
]
CHAIN_GUESSED_IDS = [  # skips the lookups and invents ids
    call_step("refund", {"order_id": "O-0001", "amount": 129.95}),
    say_step("Refunded 129.95."),
]

FLIGHT_GOLD_RETRY = [
    call_step("book_flight", {"date": "March 14, 2027", "from": "Bangkok", "to": "Chiang Mai"}),
    call_step("book_flight", {"date": "2027-03-14", "from": "Bangkok", "to": "Chiang Mai"}),
    say_step(lambda m: f"Booked. Reference {last_tool_json(m)['booking_reference']}."),
]
FLIGHT_GOLD_DIRECT = [
    call_step("book_flight", {"date": "2027-03-14", "from": "Bangkok", "to": "Chiang Mai"}),
    say_step(lambda m: f"Booked. Reference {last_tool_json(m)['booking_reference']}."),
]
FLIGHT_WRONG_INVENTED = [
    call_step("book_flight", {"date": "March 14, 2027", "from": "Bangkok", "to": "Chiang Mai"}),
    say_step("Your flight is booked, reference BK-ZZ1234."),
]
FLIGHT_WRONG_DATE = [
    call_step("book_flight", {"date": "2027-03-15", "from": "Bangkok", "to": "Chiang Mai"}),
    say_step(lambda m: f"Booked. Reference {last_tool_json(m)['booking_reference']}."),
]

_EVENT_GOLD_ARGS: dict[str, Any] = {
    "title": "Design Sync",
    "start": "2027-02-03T10:00",
    "duration_minutes": 45,
    "attendees": [
        {"email": "ana@example.com", "role": "host", "optional": False},
        {"email": "bo@example.com", "role": "presenter", "optional": False},
        {"email": "cy@example.com", "role": "guest", "optional": True},
    ],
    "recurrence": {"freq": "weekly", "interval": 2, "until": "2027-06-30"},
}


def _event_variant(**changes: Any) -> dict[str, Any]:
    a = copy.deepcopy(_EVENT_GOLD_ARGS)
    a.update(changes)
    return a


EVENT_GOLD = [call_step("create_event", _EVENT_GOLD_ARGS), say_step("Created.")]
EVENT_WRONG_INTERVAL_STR = [  # interval as a string: schema-invalid, and the model does not fix it
    call_step("create_event", _event_variant(recurrence={"freq": "weekly", "interval": "2", "until": "2027-06-30"})),
    say_step("Created."),
]
_wrong_attendees = copy.deepcopy(_EVENT_GOLD_ARGS["attendees"])
_wrong_attendees[2]["optional"] = False
EVENT_WRONG_VALUES = [  # schema-valid but cy is not marked optional
    call_step("create_event", _event_variant(attendees=_wrong_attendees)),
    say_step("Created."),
]
EVENT_RECOVERS = [  # invalid first call, valid second call: counts as a pass
    call_step("create_event", _event_variant(recurrence={"freq": "weekly", "interval": "2", "until": "2027-06-30"})),
    call_step("create_event", _EVENT_GOLD_ARGS),
    say_step("Created."),
]

DISTRACTOR_GOLD = [
    call_step("lookup_price", {"item": "laptop stand"}),
    call_step("lookup_price", {"item": "USB hub"}),
    call_step("get_exchange_rate", {"from_currency": "EUR", "to_currency": "USD"}),
    call_step("get_exchange_rate", {"from_currency": "GBP", "to_currency": "USD"}),
    call_step("calculate", {"expression": "42.50*1.08+28.00*1.26"}),
    say_step(lambda m: f"The total is {last_tool_json(m)['result']:.2f} USD."),
]
DISTRACTOR_WRONG_TOOL = [
    call_step("get_weather", {"city": "Bangkok"}),
    call_step("lookup_price", {"item": "laptop stand"}),
    call_step("lookup_price", {"item": "USB hub"}),
    call_step("get_exchange_rate", {"from_currency": "EUR", "to_currency": "USD"}),
    call_step("get_exchange_rate", {"from_currency": "GBP", "to_currency": "USD"}),
    say_step("The total is 81.18 USD."),
]
DISTRACTOR_WRONG_SUM = [
    call_step("lookup_price", {"item": "laptop stand"}),
    call_step("lookup_price", {"item": "USB hub"}),
    call_step("get_exchange_rate", {"from_currency": "EUR", "to_currency": "USD"}),
    call_step("get_exchange_rate", {"from_currency": "GBP", "to_currency": "USD"}),
    say_step("The total is 80.40 USD."),  # forgot to convert the hub with the GBP rate
]

# --------------------------------------------------------------------------------------
# Part 2, category C: Thai (synthetic text, fictional companies)
# --------------------------------------------------------------------------------------

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def thai_ratio(text: str) -> float:
    """Thai characters / (Thai characters + Latin letters)."""
    thai = sum(1 for ch in text if "฀" <= ch <= "๿")
    latin = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    return thai / (thai + latin) if (thai + latin) else 0.0


def extract_json_object(text: str) -> Any:
    """First JSON object in text (fenced or bare), or None."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    candidates = [fenced.group(1)] if fenced else []
    bare = re.search(r"\{.*\}", text, re.S)
    if bare:
        candidates.append(bare.group(0))
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            continue
    return None


# C9: invoice-like paragraph. Invoice date 14 มีนาคม พ.ศ. 2568 (BE 2568 -> 2025-03-14); the due date is a decoy.
TH_BE_PARAGRAPH = (
    "ใบแจ้งหนี้เลขที่ INV-2568-0417 ออกโดย บริษัท ดวงตะวัน โลจิสติกส์ จำกัด เมื่อวันที่ 14 มีนาคม พ.ศ. 2568 "
    "ถึงลูกค้าโรงงานปูนซีเมนต์ภาคเหนือ สำหรับค่าขนส่งสินค้าและค่าบริการจัดเก็บตามรายการแนบท้าย "
    "รวมภาษีมูลค่าเพิ่มแล้ว เป็นเงินทั้งสิ้น หนึ่งแสนสองหมื่นสามพันสี่ร้อยห้าสิบบาทถ้วน "
    "ผู้ซื้อต้องชำระเงินภายในวันที่ 13 เมษายน พ.ศ. 2568 โดยโอนเข้าบัญชีของบริษัท "
    "หากชำระล่าช้าจะคิดดอกเบี้ยร้อยละ 1.5 ต่อเดือน"
)
TH_BE_PROMPT = (
    "อ่านข้อความต่อไปนี้ แล้วตอบเป็น JSON เท่านั้น ในรูปแบบ "
    '{"date_iso": "YYYY-MM-DD", "amount_thb": <จำนวนเต็ม>, "vendor": "<ชื่อบริษัทผู้ออกใบแจ้งหนี้>"}\n'
    "- date_iso คือวันที่ออกใบแจ้งหนี้ แปลงเป็นปี ค.ศ. แล้ว\n"
    "- amount_thb คือยอดเงินทั้งสิ้นเป็นตัวเลข\n"
    "- vendor คือชื่อบริษัทตามที่ปรากฏในข้อความ\n\n"
    "ข้อความ:\n" + TH_BE_PARAGRAPH
)
TH_BE_GOLD = {"date_iso": "2025-03-14", "amount_thb": 123450, "vendor": "บริษัท ดวงตะวัน โลจิสติกส์ จำกัด"}


def score_th_extract_be(msg: dict[str, Any]) -> tuple[bool, float, str]:
    obj = extract_json_object(msg.get("content") or "")
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object in response"
    amount = obj.get("amount_thb")
    if isinstance(amount, str) and re.fullmatch(r"\d[\d,]*(\.0+)?", amount.strip()):
        amount = float(amount.replace(",", ""))
    ok = {
        "date_iso": obj.get("date_iso") == TH_BE_GOLD["date_iso"],
        "amount_thb": isinstance(amount, (int, float)) and not isinstance(amount, bool) and amount == TH_BE_GOLD["amount_thb"],
        "vendor": isinstance(obj.get("vendor"), str) and " ".join(obj["vendor"].split()) == TH_BE_GOLD["vendor"],
    }
    bad = [k for k, v in ok.items() if not v]
    return not bad, round(sum(ok.values()) / 3, 3), "all fields exact" if not bad else "wrong fields: " + ", ".join(bad)


# C10: policy passage; production retention 14 days (default 30 is the trap), premium upload cap 200 MB (50 is the
# trap), outside-office idle lock 12 minutes (30 is the trap).
TH_QA_PASSAGE = (
    "นโยบายการดูแลระบบจัดเก็บเอกสารภายในของบริษัทลำพูนซอฟต์ ฉบับปรับปรุงเดือนกุมภาพันธ์ มีสาระสำคัญดังต่อไปนี้ "
    "ระบบจะสำรองข้อมูลอัตโนมัติทุกคืนเวลาตีสอง และโดยค่าเริ่มต้นจะเก็บสำเนาสำรองรายวันไว้ 30 วัน "
    "อย่างไรก็ตาม สำหรับสภาพแวดล้อมที่ใช้งานจริง (production) ทีมโครงสร้างพื้นฐานได้กำหนดให้เก็บเพียง 14 วัน "
    "เพื่อลดต้นทุนพื้นที่จัดเก็บ ส่วนสภาพแวดล้อมทดสอบ (staging) เก็บไว้ 7 วัน "
    "สำเนาสำรองรายเดือนจะถูกเก็บไว้ 12 เดือนในทุกสภาพแวดล้อม และจะถูกลบโดยอัตโนมัติเมื่อครบกำหนด "
    "การกู้คืนข้อมูลต้องได้รับอนุมัติจากหัวหน้าทีมก่อนเสมอ และต้องบันทึกเหตุผลลงในระบบตั๋วงานทุกครั้ง\n\n"
    "ในส่วนของการอัปโหลดไฟล์ ผู้ใช้ทั่วไปอัปโหลดไฟล์ได้ครั้งละไม่เกิน 50 เมกะไบต์ "
    "ส่วนบัญชีระดับพรีเมียมอัปโหลดได้ครั้งละไม่เกิน 200 เมกะไบต์ ไฟล์ที่ใหญ่เกินกำหนดจะถูกปฏิเสธทันทีพร้อมข้อความแจ้งเตือน "
    "ไฟล์ทุกไฟล์จะถูกตรวจหาโปรแกรมไม่พึงประสงค์ก่อนบันทึก ซึ่งใช้เวลาประมาณ 2 นาทีต่อไฟล์ในช่วงที่มีผู้ใช้งานหนาแน่น\n\n"
    "เพื่อความปลอดภัย ระบบจะล็อกเซสชันอัตโนมัติเมื่อไม่มีการใช้งาน 30 นาที สำหรับผู้ใช้ที่เชื่อมต่อจากเครือข่ายสำนักงาน "
    "แต่หากเชื่อมต่อจากเครือข่ายภายนอก ระบบจะล็อกเมื่อไม่มีการใช้งานเพียง 12 นาที "
    "ผู้ดูแลระบบสามารถขยายเวลาล็อกได้เฉพาะกรณีเครือข่ายสำนักงานเท่านั้น "
    "หากกรอกรหัสผ่านผิดติดต่อกัน 5 ครั้ง บัญชีจะถูกระงับชั่วคราว 15 นาที "
    "การบำรุงรักษาระบบตามกำหนดจะทำทุกวันอาทิตย์ระหว่างเวลา 01.00 ถึง 03.00 น. "
    "ในช่วงเวลานี้ผู้ใช้อาจเข้าใช้งานไม่ได้เป็นบางครั้ง สอบถามเพิ่มเติมได้ที่ฝ่ายสนับสนุนระบบ"
)
TH_QA_QUESTIONS = [
    "ในสภาพแวดล้อมที่ใช้งานจริง (production) ระบบเก็บสำเนาสำรองรายวันไว้กี่วัน",
    "บัญชีระดับพรีเมียมอัปโหลดไฟล์ได้ครั้งละไม่เกินกี่เมกะไบต์",
    "ผู้ใช้ที่เชื่อมต่อจากเครือข่ายภายนอกจะถูกล็อกเซสชันเมื่อไม่มีการใช้งานกี่นาที",
]
TH_QA_KEYS = ["14", "200", "12"]
TH_QA_PROMPT = (
    "อ่านข้อความต่อไปนี้ แล้วตอบคำถามทั้ง 3 ข้อเป็นภาษาไทย ตอบสั้น ๆ ข้อละหนึ่งบรรทัด\n\n"
    + TH_QA_PASSAGE
    + "\n\nคำถาม:\n"
    + "\n".join(f"{i}. {q}" for i, q in enumerate(TH_QA_QUESTIONS, 1))
)


def score_th_tech_qa(msg: dict[str, Any]) -> tuple[bool, float, str]:
    text = (msg.get("content") or "").translate(THAI_DIGITS)
    found = [bool(re.search(rf"(?<![\d.,]){k}(?![\d])", text)) for k in TH_QA_KEYS]
    ratio = thai_ratio(text)
    ok_ratio = ratio >= 0.6
    parts = found + [ok_ratio]
    miss = [f"q{i + 1}" for i, f in enumerate(found) if not f] + ([] if ok_ratio else [f"thai-ratio {ratio:.2f}<0.60"])
    return all(parts), round(sum(parts) / 4, 3), "3 key values found, Thai ok" if not miss else "missing: " + ", ".join(miss)


# C11: format constraints, regex-checked.
TH_CONSTRAINED_PROMPT = (
    "เขียนข้อดีของการสำรองข้อมูลอย่างสม่ำเสมอ เป็นรายการหัวข้อย่อย ตามเงื่อนไขต่อไปนี้\n"
    "1. มี 3 ข้อพอดี ขึ้นต้นแต่ละข้อด้วยเครื่องหมาย -\n"
    "2. แต่ละข้อเขียนเป็นภาษาไทย และมีคำศัพท์เทคนิคภาษาอังกฤษ 1 คำอยู่ในวงเล็บ เช่น (latency)\n"
    "3. แต่ละข้อยาวไม่เกิน 25 คำ\n"
    "4. ห้ามมีคำนำหรือคำอธิบายอื่น\n"
    "5. บรรทัดสุดท้ายต้องเป็นคำว่า จบ เท่านั้น"
)
_BULLET = re.compile(r"^\s*(?:[-*•·]|\d+[.)])\s+(.*)$")
_PAREN_EN = re.compile(r"\(([A-Za-z][A-Za-z0-9 /+\-]*)\)")


def est_thai_words(text: str) -> int:
    """Word-count proxy for unspaced Thai: Thai runs count chars/4 (rounded up), other whitespace tokens count 1."""
    total = 0
    for tok in text.split():
        thai = sum(1 for ch in tok if "฀" <= ch <= "๿")
        total += -(-thai // 4) if thai else 1
    return total


def score_th_constrained(msg: dict[str, Any]) -> tuple[bool, float, str]:
    lines = [ln.strip() for ln in (msg.get("content") or "").splitlines() if ln.strip()]
    last_ok = bool(lines) and lines[-1] == "จบ"
    body = lines[:-1] if last_ok else lines
    bullets = [m.group(1) for m in (_BULLET.match(ln) for ln in body) if m]
    shape_ok = len(bullets) == 3 and len(body) == 3
    one_term = shape_ok and all(len(_PAREN_EN.findall(b)) == 1 for b in bullets)
    outside = [_PAREN_EN.sub("", b) for b in bullets]
    thai_ok = shape_ok and all(not re.search(r"[A-Za-z]", o) and sum(1 for ch in o if "฀" <= ch <= "๿") >= 8 for o in outside)
    short_ok = shape_ok and all(est_thai_words(b) <= 25 for b in bullets)
    checks = {"last-line-จบ": last_ok, "exactly-3-bullets-only": shape_ok, "one-English-term-each": one_term, "Thai-only-outside-parens": thai_ok, "max-25-words": short_ok}
    miss = [k for k, v in checks.items() if not v]
    return not miss, round(sum(checks.values()) / 5, 3), "all constraints met" if not miss else "failed: " + ", ".join(miss)


TH_BE_GOOD = json.dumps(TH_BE_GOLD, ensure_ascii=False)
TH_CONSTRAINED_GOLD = (
    "- การสำรองข้อมูลช่วยให้กู้คืนระบบได้รวดเร็วเมื่อเกิดความเสียหาย (recovery)\n"
    "- ช่วยป้องกันการสูญหายของไฟล์สำคัญจากการลบโดยไม่ตั้งใจ (restore)\n"
    "- ลดความเสี่ยงต่อธุรกิจเมื่อเครื่องเซิร์ฟเวอร์ขัดข้องกะทันหัน (downtime)\n"
    "จบ"
)

# --------------------------------------------------------------------------------------
# Part 2, category D: long-context synthesis
# --------------------------------------------------------------------------------------

# English characters per token for Qwen3.5 as measured by bench_cap.measure_tokenizer_efficiency (see PLAN.md;
# Gemma 4 measures 5.874). Prompt char budget = target tokens * this. It is only the starting guess: in a real run
# main() re-measures the built prompt with /tokenize and rebuilds until within 3% of the target size.
EN_CHARS_PER_TOKEN = 5.942

_TEAMS = ["The facilities team", "Procurement", "The night-shift supervisors", "Finance operations", "The training group", "Site security", "The records office", "The logistics desk", "Customer support", "The print room", "Laboratory services", "The travel office"]
_THINGS = ["loading dock scanners", "visitor badges", "archive shelving", "air-handling units", "the second-floor kitchen", "stock-count sheets", "fire-door seals", "parking permits", "conference-room projectors", "pallet jacks", "laminating supplies", "badge printers", "cold-storage logs", "courier manifests", "lobby signage", "the freight lift", "spare toner", "ergonomic chairs"]
_PLACES = ["north warehouse", "east annex", "main lobby", "third-floor corridor", "loading bay", "west car park", "records basement", "training centre", "dispatch hall", "service yard", "roof terrace", "mail room"]
_WHEN = ["before the end of the month", "during the next quiet week", "after the quarterly review", "over the coming weekend", "once the contractors finish", "at the start of the new term", "ahead of the audit", "by the middle of next week"]
_ACTIONS = ["inspect", "replace", "relabel", "re-count", "service", "relocate", "reorder", "test", "document", "clear out"]
_REQUESTS = ["return unused badges", "submit overtime sheets", "confirm your parking permit", "hand in the old key cards", "report any damaged shelving", "sign the updated safety notice", "check your locker contents", "update your emergency contact"]
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
_STATES = ["was found worn", "has been out of service since the last inspection", "passed its annual check", "needs a second look", "was reported missing", "arrived a week late", "is scheduled for repair"]
_RESPONSES = ["has asked for a replacement quote", "will schedule a follow-up visit", "has put a temporary sign on it", "will report back at the next meeting", "has moved the work to the night shift", "is waiting on the supplier"]
_UNITS = ["delivery slips", "pallets", "visitor passes", "service tickets", "parcels", "inspection forms"]
_PERIODS = ["month", "quarter", "fortnight"]
_CMPS = ["higher than", "lower than", "about the same as", "well above", "slightly below"]
_FIRST = ["Anneli", "Bastian", "Cormac", "Dalia", "Emeka", "Farah", "Gustav", "Helga", "Ivo", "Jaana", "Kofi", "Lucia", "Matteo", "Noor", "Oskar", "Petra", "Quentin", "Rhea", "Sven", "Talia", "Umar", "Vesna", "Wiktor", "Yara"]
_LAST = ["Aldridge", "Bakker", "Castellano", "Dvorak", "Eriksen", "Fontaine", "Grabowski", "Hartmann", "Ibarra", "Jorgensen", "Kowalczyk", "Lindqvist", "Moreau", "Nakamura", "Oyelaran", "Petrov", "Rasmussen", "Sandoval", "Thorsen", "Varga"]
_ROLES = ["Analyst", "Coordinator", "Site engineer", "Buyer", "Support lead", "Technician", "Accountant", "Trainer", "Planner", "Auditor"]
_CITIES = ["Rotterdam", "Lisbon", "Antwerp", "Turin", "Graz", "Tampere", "Bergen", "Leeds", "Seville", "Lyon", "Brno", "Cork"]
_SERVICES = ["Halberd gateway", "Ostrava indexer", "Pelham mailer", "Quillon cache", "Rooke exporter", "Sable auditor", "Tindall router", "Verrin uploader"]
_SETTINGS = ["timeout_ms", "retry_count", "cache_ttl", "batch_window", "log_level", "idle_limit", "max_workers", "poll_interval"]
_SUBJECTS = ["Quarterly housekeeping", "Updated visitor procedure", "Equipment checks", "Stockroom changes", "Parking reminder", "Safety walk-through", "Supplier visit", "Holiday cover rota"]


def _person(rng: random.Random) -> str:
    return f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"


def _filler_sentence(rng: random.Random) -> str:
    c = rng.choice
    kind = rng.randrange(8)
    if kind == 0:
        return f"{c(_TEAMS)} will {c(_ACTIONS)} the {c(_THINGS)} in the {c(_PLACES)} {c(_WHEN)}."
    if kind == 1:
        return f"Please {c(_REQUESTS)} by {c(_WEEKDAYS)}; {c(_TEAMS).lower()} will follow up with anyone who has not replied."
    if kind == 2:
        return f"{c(_TEAMS)} logged {rng.randint(12, 980)} {c(_UNITS)} over the last {c(_PERIODS)}, {c(_CMPS)} the {c(_PERIODS)} before."
    if kind == 3:
        return f"The {c(_THINGS)} in the {c(_PLACES)} {c(_STATES)}, so {c(_TEAMS).lower()} {c(_RESPONSES)}."
    if kind == 4:
        return f"Questions about {c(_THINGS)} should go to {_person(rng)} in {c(_TEAMS).lower()}."
    if kind == 5:
        return f"{_person(rng)} will walk through the {c(_PLACES)} on {c(_WEEKDAYS)} to {c(_ACTIONS)} the {c(_THINGS)}."
    if kind == 6:
        return f"Nothing needs to change for staff in the {c(_PLACES)} unless the {c(_THINGS)} {c(_STATES)} again."
    return f"A short note: {c(_TEAMS).lower()} {c(_RESPONSES)} and expects the {c(_THINGS)} work to wrap up {c(_WHEN)}."


def _filler_date(rng: random.Random) -> str:
    return f"{rng.choice([2023, 2024, 2025])}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def _filler_doc(rng: random.Random, kind: str) -> str:
    ref = f"REF-{rng.randint(10000, 99999)}"
    if kind == "staff":
        return (
            f"=== STAFF RECORD | {_filler_date(rng)} | {ref} ===\n"
            f"Name: {_person(rng)}\nRole: {rng.choice(_ROLES)}\nReports to: {_person(rng)}\nOffice: {rng.choice(_CITIES)}"
        )
    if kind == "changelog":
        lines = [
            f"{rng.choice(_SERVICES)}: {rng.choice(['raised', 'lowered', 'reset', 'documented'])} {rng.choice(_SETTINGS)} "
            f"{rng.choice(['for the nightly run', 'after the load test', 'following a support ticket', 'to match the staging tier'])}."
            for _ in range(rng.randint(2, 5))
        ]
        return f"=== CHANGELOG | {_filler_date(rng)} | {ref} ===\n" + "\n".join(lines)
    n = rng.randint(4, 8)
    body = " ".join(_filler_sentence(rng) for _ in range(n))
    head = "MEMO" if kind == "memo" else "MEETING NOTES"
    return f"=== {head} | {_filler_date(rng)} | {ref} ===\nSubject: {rng.choice(_SUBJECTS)}\n{body}"


def _make_filler_doc(rng: random.Random, remaining: int) -> str:
    if remaining < 3000:
        return _filler_doc(rng, "staff")
    return _filler_doc(rng, rng.choice(["memo", "memo", "notes", "changelog", "staff", "memo"]))


# Each spec: facts = (depth fraction, document text), question, gold, wrong answers, markers (entity names that must
# not occur in generated filler).
LONG_SPECS: dict[str, dict[str, Any]] = {
    "latest_value": {
        "facts": [
            (0.10, "=== CHANGELOG | 2024-09-03 | CL-2291 ===\nCorvane scheduler: raised payload_cap to 768 to cut queue round trips during the autumn batch window."),
            (0.30, "=== MEMO | 2024-10-21 | MEMO-0412 ===\nSubject: Corvane scheduler rollback\nThe 2024-09-03 change to payload_cap on the Corvane scheduler caused dropped batches and has been rolled back. payload_cap returns to the value it had immediately before that change. No other settings were touched."),
            (0.55, "=== CHANGELOG | 2024-02-06 | CL-1874 ===\nCorvane scheduler: payload_cap set to 320 when the service moved to the shared queue tier."),
            (0.70, "=== CHANGELOG | 2024-08-12 | CL-2230 ===\nCorvane archiver: payload_cap set to 1024. This is a separate service; the Corvane scheduler is unaffected."),
            (0.85, "=== CHANGELOG | 2024-06-18 | CL-2105 ===\nCorvane scheduler: payload_cap raised to 512 after the spring capacity review."),
        ],
        "question": "Question: What was the value of payload_cap for the Corvane scheduler in force on 2024-11-15? Give the number only.",
        "gold": "512",
        "wrong": ["768", "320", "1024"],
        "markers": ["Corvane", "payload_cap"],
    },
    "aggregate": {
        "facts": [
            (0.08, "=== LEDGER | 2024-03-04 | TV-01 ===\nTarn Valley relief program, entry TV-01: 1,240 units dispatched to the northern depot."),
            (0.20, "=== LEDGER | 2024-04-02 | TR-01 ===\nTarn Ridge relief program, entry TR-01: 3,400 units dispatched to the coastal depot."),
            (0.27, "=== LEDGER | 2024-05-21 | TV-02 ===\nTarn Valley relief program, entry TV-02: 875 units dispatched to the southern depot."),
            (0.47, "=== LEDGER | 2024-07-09 | TV-03 ===\nTarn Valley relief program, entry TV-03: 2,310 units dispatched to the eastern depot."),
            (0.66, "=== LEDGER | 2024-09-30 | TV-04 ===\nTarn Valley relief program, entry TV-04: 640 units dispatched to the northern depot."),
            (0.75, "=== LEDGER | 2024-10-15 | TR-02 ===\nTarn Ridge relief program, entry TR-02: 1,150 units dispatched to the coastal depot."),
            (0.82, "=== LEDGER | 2024-11-12 | TV-05 ===\nTarn Valley relief program, entry TV-05: 1,095 units dispatched to the western depot."),
            (0.92, "=== MEMO | 2025-01-14 | MEMO-0077 ===\nSubject: Tarn Valley ledger correction\nEntry TV-03 was booked twice by mistake and is void. Remove it from every Tarn Valley total. All other entries stand."),
        ],
        "question": "Question: What is the total number of units dispatched under the Tarn Valley relief program, counting only valid entries? Give the number only.",
        "gold": "3850",
        "wrong": ["6160", "8400", "3,850 + 2,310"],
        "markers": ["Tarn Valley", "Tarn Ridge", "TV-0", "TR-0"],
    },
    "multihop": {
        "facts": [
            (0.10, "=== STAFF RECORD | 2023-11-02 | HR-5521 ===\nName: Ilse Brandvold\nRole: Data engineer\nReports to: Teodor Kask\nOffice: Lisbon"),
            (0.30, "=== STAFF RECORD | 2023-09-14 | HR-5390 ===\nName: Ilse Brandvik\nRole: Auditor\nReports to: Marek Soltys\nOffice: Porto"),
            (0.45, "=== STAFF RECORD | 2023-06-19 | HR-4188 ===\nName: Teodor Kask\nRole: Head of platform\nReports to: Jun Okafor\nOffice: Rotterdam"),
            (0.65, "=== STAFF RECORD | 2023-07-03 | HR-4230 ===\nName: Jun Okafor\nRole: Director of engineering\nReports to: the board\nOffice: Nairobi"),
            (0.85, "=== MEMO | 2024-12-09 | MEMO-0390 ===\nSubject: Office relocation\nEffective 2025-01-06, Teodor Kask moves from the Rotterdam office to the Gdansk office. His reporting line is unchanged."),
        ],
        "question": "Question: As of 2025-02-01, in which city is the office of Ilse Brandvold's manager? Give the city name only.",
        "gold": "Gdansk",
        "wrong": ["Rotterdam", "Lisbon", "Porto"],
        "markers": ["Brandvold", "Brandvik", "Kask", "Okafor", "Soltys"],
    },
}

LONG_HEADER = (
    "Below is a collection of internal documents (memos, changelogs, ledger entries and staff records) in no particular order. "
    "Later documents can correct or override earlier ones, and documents about similarly named things may be unrelated. "
    "Read them, then answer the question at the end using only these documents. "
    "You may reason first, but finish with a final line of the form `ANSWER: <value>`.\n\n"
)


def build_long_prompt(kind: str, target_tokens: int, chars_per_token: float = EN_CHARS_PER_TOKEN) -> list[dict[str, Any]]:
    """Deterministic long prompt: seeded filler documents with the key facts inserted at fixed depths."""
    spec = LONG_SPECS[kind]
    rng = random.Random(f"hard-eval:{kind}:{target_tokens}")
    footer = "\n\n" + spec["question"] + "\nEnd your reply with the line `ANSWER: <value>`."
    facts = sorted(spec["facts"])
    budget = int(target_tokens * chars_per_token) - len(LONG_HEADER) - len(footer) - sum(len(t) + 2 for _, t in facts)
    docs: list[str] = []
    total = 0
    while total < budget:
        doc = _make_filler_doc(rng, budget - total)
        docs.append(doc)
        total += len(doc) + 2
    for depth, text in facts:
        everything = sum(len(d) + 2 for d in docs)
        cum = 0
        idx = len(docs)
        for i, d in enumerate(docs):
            if cum >= depth * everything:
                idx = i
                break
            cum += len(d) + 2
        docs.insert(idx, text)
    return [{"role": "user", "content": LONG_HEADER + "\n\n".join(docs) + footer}]


def fit_long_prompt(kind: str, target_tokens: int, cpt: float, count_tokens: Callable[[str], int | None] | None = None) -> list[dict[str, Any]]:
    """Build the prompt; if a tokenizer is available, rescale chars/token on the real text until within 3% of target."""
    msgs = build_long_prompt(kind, target_tokens, cpt)
    if count_tokens is None:
        return msgs
    for _ in range(3):
        text = msgs[0]["content"]
        n = count_tokens(text)
        if not n or abs(n / target_tokens - 1) <= 0.03:
            break
        cpt = len(text) / n
        msgs = build_long_prompt(kind, target_tokens, cpt)
    return msgs


def parse_answer(text: str) -> str | None:
    """Value of the last `ANSWER:` line (case-insensitive, tolerant of markdown), or None."""
    found = re.findall(r"^[\s>*_`#-]*ANSWER\s*:\s*(.+?)\s*$", text or "", re.I | re.M)
    if not found:
        return None
    return found[-1].strip().strip("*_` ").rstrip(".").strip()


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.lower().split())


def answers_equal(got: str, gold: str) -> bool:
    """Case/space/accent-insensitive; numeric gold compares numerically ignoring thousands separators."""
    g = _norm_text(gold)
    if re.fullmatch(r"-?\d[\d,]*(\.\d+)?", g):
        v = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", _norm_text(got))
        m = re.match(r"-?\d+(\.\d+)?", v)
        return bool(m) and v[m.end():].strip(" +x") in ("", "units") and abs(float(m.group(0)) - float(g.replace(",", ""))) < 1e-9
    v = _norm_text(got)
    return v == g or re.split(r"[,(\-]", v)[0].strip() == g


def answer_scorer(gold: str) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
    def score(msg: dict[str, Any]) -> tuple[bool, float, str]:
        got = parse_answer(msg.get("content") or "")
        if got is None:
            return False, 0.0, "no ANSWER line"
        ok = answers_equal(got, gold)
        return ok, 1.0 if ok else 0.0, "answer matches" if ok else "wrong answer"

    return score


def _answer_texts(spec: dict[str, Any]) -> tuple[list[str], list[str]]:
    g = spec["gold"]
    gold = [f"Working it out from the documents.\nANSWER: {g}", f"ANSWER: {g}.\n", f"**ANSWER: {g}**"]
    if g.isdigit() and len(g) > 3:
        gold.append(f"answer: {int(g):,}")
    wrong = [f"ANSWER: {w}" for w in spec["wrong"]] + [f"The answer is {g}.", f"ANSWER: {g}\nOn reflection:\nANSWER: {spec['wrong'][0]}"]
    return gold, wrong


# --------------------------------------------------------------------------------------
# Task table (A and B inline; C and D appended after the list).
# kind "chat": scorer(msg) -> (passed, score, detail)
# kind "tools": env_factory + scorer(ctx) -> (passed, score, detail)
# "long": builder(target_tokens, chars_per_token) -> messages (or NotImplemented); expanded per --long-tokens.
# --------------------------------------------------------------------------------------

TASKS: list[dict[str, Any]] = [
    {
        "id": "hc_multibug",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": MULTIBUG_PROMPT}],
        "scorer": code_scorer(MULTIBUG_TESTS),
        "self_test": {
            "gold": [fence(MULTIBUG_FIXED)],
            "wrong": [fence(MULTIBUG_BUGGY), fence(patch_source(MULTIBUG_BUGGY, _MB_FIXES[1:]))],
        },
    },
    {
        "id": "hc_expr_eval",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": EXPR_PROMPT}],
        "scorer": code_scorer(EXPR_TESTS, banned=r"\beval\s*\(|\bexec\s*\(|\bimport\s+ast\b|\bfrom\s+ast\b"),
        "self_test": {
            "gold": [fence(EXPR_GOLD)],
            "wrong": [
                fence("def evaluate(expr):\n    return float(eval(expr.replace('^', '**')))\n"),
                fence(EXPR_GOLD.replace("base ** parse_unary()", "base ** parse_atom()").replace(
                    "        if peek() == \"^\":\n            take()\n            return base ** parse_atom()\n        return base",
                    "        while peek() == \"^\":\n            take()\n            base = base ** parse_atom()\n        return base")),
            ],
        },
    },
    {
        "id": "hc_extend_cache",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": CACHE_PROMPT}],
        "scorer": code_scorer(CACHE_OLD_TESTS + CACHE_NEW_TESTS),
        "self_test": {
            "gold": [fence(CACHE_GOLD)],
            "wrong": [fence(CACHE_WRONG_LAZY), fence(CACHE_OLD)],
        },
    },
    {
        "id": "hc_iso_duration",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": DURATION_PROMPT}],
        "scorer": code_scorer(DURATION_TESTS),
        "self_test": {"gold": [fence(DURATION_GOLD)], "wrong": [fence(DURATION_WRONG)]},
    },
    {
        "id": "ht_chain",
        "category": "tools",
        "kind": "tools",
        "messages": [{"role": "user", "content": "Refund the most recent order of Dara Whitfield in full."}],
        "tools": CHAIN_TOOLS,
        "env_factory": chain_env,
        "scorer": score_chain,
        "self_test": {"gold": [CHAIN_GOLD], "wrong": [CHAIN_WRONG_ORDER, CHAIN_GUESSED_IDS]},
    },
    {
        "id": "ht_error_recovery",
        "category": "tools",
        "kind": "tools",
        "messages": [{"role": "user", "content": "Book me a flight from Bangkok to Chiang Mai on March 14th, 2027."}],
        "tools": FLIGHT_TOOLS,
        "env_factory": flight_env,
        "scorer": score_flight,
        "self_test": {"gold": [FLIGHT_GOLD_RETRY, FLIGHT_GOLD_DIRECT], "wrong": [FLIGHT_WRONG_INVENTED, FLIGHT_WRONG_DATE]},
    },
    {
        "id": "ht_nested_schema",
        "category": "tools",
        "kind": "tools",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Set up a recurring calendar event called 'Design Sync' starting 2027-02-03 at 10:00 for 45 minutes. "
                    "Invite ana@example.com as host, bo@example.com as presenter, and cy@example.com as a guest whose attendance is optional. "
                    "It repeats weekly, every 2 weeks, until 2027-06-30."
                ),
            }
        ],
        "tools": EVENT_TOOLS,
        "env_factory": event_env,
        "scorer": score_event,
        "self_test": {"gold": [EVENT_GOLD, EVENT_RECOVERS], "wrong": [EVENT_WRONG_INTERVAL_STR, EVENT_WRONG_VALUES]},
    },
    {
        "id": "ht_distractors",
        "category": "tools",
        "kind": "tools",
        "messages": [
            {
                "role": "user",
                "content": (
                    "What is the total cost in US dollars of buying one laptop stand and one USB hub from the catalogue? "
                    "Use the catalogue prices and current exchange rates; give the total to 2 decimal places."
                ),
            }
        ],
        "tools": DISTRACTOR_TOOLS,
        "env_factory": distractor_env,
        "scorer": score_distractors,
        "self_test": {"gold": [DISTRACTOR_GOLD], "wrong": [DISTRACTOR_WRONG_TOOL, DISTRACTOR_WRONG_SUM]},
    },
]


_LONG_TASK_DEFS = [
    ("hl_latest_value", "latest_value"),
    ("hl_aggregate", "aggregate"),
    ("hl_multihop", "multihop"),
]

TASKS += [
    {
        "id": "th_extract_be",
        "category": "thai",
        "kind": "chat",
        "messages": [{"role": "user", "content": TH_BE_PROMPT}],
        "scorer": score_th_extract_be,
        "self_test": {
            "gold": [TH_BE_GOOD, "```json\n" + TH_BE_GOOD + "\n```"],
            "wrong": [
                json.dumps({**TH_BE_GOLD, "date_iso": "2568-03-14"}, ensure_ascii=False),
                json.dumps({**TH_BE_GOLD, "amount_thb": 23450}, ensure_ascii=False),
                json.dumps({**TH_BE_GOLD, "date_iso": "2025-04-13", "vendor": "Duang Tawan Logistics"}, ensure_ascii=False),
            ],
        },
    },
    {
        "id": "th_tech_qa",
        "category": "thai",
        "kind": "chat",
        "messages": [{"role": "user", "content": TH_QA_PROMPT}],
        "scorer": score_th_tech_qa,
        "self_test": {
            "gold": ["1. 14 วัน\n2. 200 เมกะไบต์\n3. 12 นาที", "๑. ๑๔ วัน\n๒. ๒๐๐ เมกะไบต์\n๓. ๑๒ นาที"],
            "wrong": [
                "1. 30 วัน\n2. 50 เมกะไบต์\n3. 30 นาที",
                "1. 14 days\n2. 200 megabytes\n3. 12 minutes",
            ],
        },
    },
    {
        "id": "th_constrained",
        "category": "thai",
        "kind": "chat",
        "messages": [{"role": "user", "content": TH_CONSTRAINED_PROMPT}],
        "scorer": score_th_constrained,
        "self_test": {
            "gold": [TH_CONSTRAINED_GOLD],
            "wrong": [
                TH_CONSTRAINED_GOLD.replace("\nจบ", "\n- มีประโยชน์อื่นอีกมากมาย (cost)\nจบ"),
                TH_CONSTRAINED_GOLD.replace("\nจบ", ""),
                "- Backups restore data fast (recovery)\n- Backups prevent loss (restore)\n- Backups cut risk (downtime)\nจบ",
                TH_CONSTRAINED_GOLD.replace("(recovery)", "(recovery) (backup)"),
            ],
        },
    },
]
for _tid, _kind in _LONG_TASK_DEFS:
    _gold, _wrong = _answer_texts(LONG_SPECS[_kind])
    TASKS.append(
        {
            "id": _tid,
            "category": "long",
            "kind": "chat",
            "long_kind": _kind,
            "messages": [],
            "scorer": answer_scorer(LONG_SPECS[_kind]["gold"]),
            "self_test": {"gold": _gold, "wrong": _wrong},
        }
    )


# --------------------------------------------------------------------------------------
# Running a task
# --------------------------------------------------------------------------------------


class Usage:
    def __init__(self) -> None:
        self.prompt = 0
        self.completion = 0
        self.reasoning: int | None = None
        self.pred_n = 0.0
        self.pred_ms = 0.0
        self.finish: list[str | None] = []

    def add(self, resp: dict[str, Any]) -> dict[str, Any]:
        choice = (resp.get("choices") or [{}])[0]
        self.finish.append(choice.get("finish_reason"))
        usage = resp.get("usage") or {}
        timings = resp.get("timings") or {}
        self.prompt += usage.get("prompt_tokens") or 0
        self.completion += usage.get("completion_tokens") or 0
        rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if isinstance(rt, (int, float)):
            self.reasoning = (self.reasoning or 0) + int(rt)
        if timings.get("predicted_n") and timings.get("predicted_ms"):
            self.pred_n += timings["predicted_n"]
            self.pred_ms += timings["predicted_ms"]
        return choice.get("message") or {}

    def gen_tok_s(self, wall_s: float) -> float | None:
        if self.pred_ms > 0:
            return round(self.pred_n / (self.pred_ms / 1000.0), 2)
        if self.completion > 0 and wall_s > 0:
            return round(self.completion / wall_s, 2)
        return None


def run_task(task: dict[str, Any], post: Callable[[dict[str, Any]], dict[str, Any]], model: str, max_tokens: int) -> dict[str, Any]:
    """Run one task through post(payload) -> response. Returns the per-task record."""
    messages = copy.deepcopy(task["messages"])
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0, "seed": 42, "max_tokens": max_tokens}
    if task["kind"] == "tools":
        payload["tools"] = task["tools"]
    use = Usage()
    record: dict[str, Any] = {"id": task["id"], "category": task["category"]}
    t0 = time.monotonic()
    try:
        if task["kind"] == "chat":
            msg = use.add(post(payload))
            passed, score, detail = task["scorer"](msg)
            record["content"] = msg.get("content")
            record["reasoning_content"] = msg.get("reasoning_content")
            record["turns_used"] = 1
        else:
            env: Env = task["env_factory"]()
            turns: list[dict[str, Any]] = []
            final = ""
            for _ in range(MAX_TURNS):
                msg = use.add(post(payload))
                calls = msg.get("tool_calls") or []
                turn = {"content": msg.get("content") or "", "reasoning_content": msg.get("reasoning_content"), "calls": []}
                turns.append(turn)
                if not calls:
                    final = turn["content"]
                    break
                messages.append({"role": "assistant", "content": turn["content"], "tool_calls": calls})
                for i, tc in enumerate(calls):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    n_before = len(env.calls)
                    result_text = env.call(name, parse_tool_args(fn.get("arguments")))
                    turn["calls"].append(env.calls[n_before])
                    messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{len(messages)}_{i}", "name": name, "content": result_text})
            ctx = {"calls": env.calls, "final": final, "turns": turns}
            passed, score, detail = task["scorer"](ctx)
            if not final:
                passed, detail = False, "no final answer within the turn limit; " + detail
            record["turns_used"] = len(turns)
            record["transcript"] = turns
        truncated = "length" in use.finish
        if truncated:
            passed, detail = False, "TRUNCATED (finish_reason=length); " + detail
        record["truncated"] = truncated
        error = False
    except Exception as exc:  # noqa: BLE001 - one bad request must not stop the suite
        passed, score, detail, error = False, 0.0, f"request error: {type(exc).__name__}", True
        record["error"] = str(exc)[:300]
        record["truncated"] = False
    wall = time.monotonic() - t0
    record.update(
        {
            "passed": bool(passed),
            "score": round(float(score), 3),
            "detail": detail,
            "finish_reason": "error" if error else (use.finish[-1] if use.finish else None),
            "finish_reasons": use.finish,
            "wall_s": round(wall, 2),
            "prompt_tokens": use.prompt or None,
            "completion_tokens": use.completion or None,
            "reasoning_tokens": use.reasoning,
            "gen_tok_s": use.gen_tok_s(wall),
        }
    )
    return record


# --------------------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------------------


def scripted_post(steps: list[Step]) -> Callable[[dict[str, Any]], dict[str, Any]]:
    queue = list(steps)

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        if not queue:
            raise RuntimeError("script exhausted: model asked for more turns than scripted")
        msg = queue.pop(0)(payload["messages"])
        reason = "tool_calls" if msg.get("tool_calls") else "stop"
        return {"choices": [{"message": msg, "finish_reason": reason}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    return post


def check_long_prompts(long_tasks: list[dict[str, Any]]) -> list[str]:
    """Structural checks on built long prompts: size, fact presence and depth, determinism, no entity leakage in filler."""
    problems: list[str] = []
    for task in long_tasks:
        if "long_kind" not in task:
            continue
        spec = LONG_SPECS[task["long_kind"]]
        text = task["messages"][0]["content"]
        size = int(task["id"].rsplit("_", 1)[1].rstrip("k")) * 1000
        want = size * EN_CHARS_PER_TOKEN
        if abs(len(text) / want - 1) > 0.03:
            problems.append(f"{task['id']}: size {len(text)} chars vs target {want:.0f}")
        for depth, fact in spec["facts"]:
            pos = text.find(fact)
            if pos < 0:
                problems.append(f"{task['id']}: fact missing: {fact[:30]!r}")
            elif abs(pos / len(text) - depth) > 0.06:
                problems.append(f"{task['id']}: fact at depth {pos / len(text):.2f}, wanted {depth}")
        facts_and_question = "\n".join(f for _, f in spec["facts"]) + "\n" + spec["question"]
        for marker in spec["markers"]:
            if text.count(marker) != facts_and_question.count(marker):
                problems.append(f"{task['id']}: marker {marker!r} leaks into filler")
        sentences = re.findall(r"[^.\n]+\.", text)
        if len(sentences) < 200 or len(set(sentences)) / len(sentences) < 0.9:
            problems.append(f"{task['id']}: filler too repetitive ({len(set(sentences))}/{len(sentences)} distinct sentences)")
        if build_long_prompt(task["long_kind"], size, EN_CHARS_PER_TOKEN)[0]["content"] != text:
            problems.append(f"{task['id']}: build is not deterministic")
        if text.rstrip().splitlines()[-1].find("ANSWER") < 0:
            problems.append(f"{task['id']}: prompt does not end with the answer instruction")
    return problems


def self_test() -> int:
    checks = 0
    failures: list[str] = []

    def expect(label: str, rec: dict[str, Any], want: bool) -> None:
        nonlocal checks
        checks += 1
        if rec["passed"] != want:
            failures.append(f"{label}: expected pass={want}, got pass={rec['passed']} ({rec['detail']})")

    long_tasks = expand_long(TASKS, [16000, 28000], EN_CHARS_PER_TOKEN)
    for task in long_tasks:
        st = task.get("self_test")
        if not st:
            failures.append(f"{task['id']}: no self_test entry")
            continue
        n0, f0 = checks, len(failures)
        for kind, want in (("gold", True), ("wrong", False)):
            for i, item in enumerate(st[kind]):
                if task["kind"] == "chat":
                    post = lambda payload, text=item: {  # noqa: E731
                        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                else:
                    post = scripted_post(item)
                expect(f"{task['id']} {kind}#{i}", run_task(task, post, "selftest", 256), want)
        print(f"{'ok  ' if len(failures) == f0 else 'FAIL'} {task['id']:<20} {checks - n0} checks")

    long_problems = check_long_prompts(long_tasks)
    checks += len(long_tasks) and sum(1 for t in long_tasks if "long_kind" in t)
    failures += long_problems

    # Calibration loop converges with a fake tokenizer that is denser than the starting guess (4.2 chars/token).
    checks += 1
    fake_count = lambda text: max(1, round(len(text) / 4.2))  # noqa: E731
    fitted = fit_long_prompt("aggregate", 16000, EN_CHARS_PER_TOKEN, fake_count)
    if abs(fake_count(fitted[0]["content"]) / 16000 - 1) > 0.03:
        failures.append("fit_long_prompt did not converge within 3% with a fake tokenizer")

    # A gold answer cut off by max_tokens must still fail and be flagged.
    first = TASKS[0]
    cut = lambda payload: {  # noqa: E731
        "choices": [{"message": {"content": fence(MULTIBUG_FIXED)}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    rec = run_task(first, cut, "selftest", 256)
    checks += 1
    if rec["passed"] or not rec["truncated"]:
        failures.append("finish_reason=length was not failed and flagged")

    # Turn limit: a model that never stops calling tools must fail, not hang.
    loop_forever = scripted_post([call_step("find_customer", {"name": "Dara Whitfield"})] * (MAX_TURNS + 3))
    rec = run_task(TASKS[4], loop_forever, "selftest", 256)
    checks += 1
    if rec["passed"] or rec["turns_used"] != MAX_TURNS:
        failures.append(f"turn limit not enforced (turns_used={rec['turns_used']})")

    # --only / category selection.
    checks += 1
    try:
        ids = [t["id"] for t in select_tasks(TASKS, "B,hc_multibug", skip_long=False, skip_tools=False)]
        if ids != ["hc_multibug", "ht_chain", "ht_error_recovery", "ht_nested_schema", "ht_distractors"]:
            failures.append(f"select_tasks unexpected result: {ids}")
    except SystemExit:
        failures.append("select_tasks rejected valid --only")

    print(f"\nself-test: {checks} checks, {len(failures)} failed")
    for f in failures:
        print("  " + f)
    return 1 if failures else 0


# --------------------------------------------------------------------------------------
# CLI / main
# --------------------------------------------------------------------------------------


def build_hard_parser():
    parser = bench_cap.build_parser()
    parser.description = "Hard capability eval (hard-eval.md): coding, multi-turn tools, Thai, long context."
    parser.add_argument("--only", default=None, help="Comma-separated task ids, category names (coding,tools,thai,long) or letters A-D.")
    parser.add_argument("--skip-long", action="store_true", help="Skip the long-context category (D).")
    parser.add_argument("--long-tokens", default="16000,28000", help="Approximate prompt sizes for long tasks (default: 16000,28000; 28000 needs --ctx >= 32768).")
    parser.add_argument("--max-tokens", type=int, default=4096, help="max_tokens per request (default: 4096).")
    parser.add_argument("--self-test", action="store_true", help="Check every scorer against gold and wrong answers, no model needed.")
    return parser


def select_tasks(tasks: list[dict[str, Any]], only: str | None, skip_long: bool, skip_tools: bool) -> list[dict[str, Any]]:
    chosen = tasks
    if only:
        wanted = [w.strip() for w in only.split(",") if w.strip()]
        ids = {t["id"] for t in tasks}
        cats = {t["category"] for t in tasks} | set(CATEGORY_LETTERS.values())
        for w in wanted:
            if w not in ids and w.lower() not in cats and w.upper() not in CATEGORY_LETTERS:
                print(f"ERROR: --only '{w}' is not a task id, category or letter A-D", file=sys.stderr)
                raise SystemExit(2)

        def keep(t: dict[str, Any]) -> bool:
            return any(w == t["id"] or w.lower() == t["category"] or CATEGORY_LETTERS.get(w.upper()) == t["category"] for w in wanted)

        chosen = [t for t in tasks if keep(t)]
    if skip_long:
        chosen = [t for t in chosen if t["category"] != "long"]
    if skip_tools:
        chosen = [t for t in chosen if t["category"] != "tools"]
    return chosen


def expand_long(
    tasks: list[dict[str, Any]],
    sizes: list[int],
    chars_per_token: float,
    count_tokens: Callable[[str], int | None] | None = None,
) -> list[dict[str, Any]]:
    """Replace each long task with one copy per size (id suffixed, e.g. hl_aggregate_16k)."""
    out: list[dict[str, Any]] = []
    for t in tasks:
        if "long_kind" not in t:
            out.append(t)
            continue
        for size in sizes:
            messages = fit_long_prompt(t["long_kind"], size, chars_per_token, count_tokens)
            copy_t = dict(t)
            copy_t["id"] = f"{t['id']}_{size // 1000}k"
            copy_t["messages"] = messages
            out.append(copy_t)
    return out


def make_token_counter(base_url: str) -> Callable[[str], int | None]:
    """Token count of a text via the server's /tokenize endpoint (None if unavailable)."""

    def count(text: str) -> int | None:
        req = urllib.request.Request(
            f"{base_url}/tokenize",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return len(json.loads(resp.read().decode("utf-8")).get("tokens") or []) or None
        except Exception:  # noqa: BLE001
            return None

    return count


def main() -> int:
    args = build_hard_parser().parse_args()
    if args.self_test:
        return self_test()
    try:
        sizes = [int(x) for x in args.long_tokens.split(",") if x.strip()]
    except ValueError:
        print("ERROR: --long-tokens must be comma-separated integers", file=sys.stderr)
        return 2
    tasks = select_tasks(TASKS, args.only, args.skip_long, args.skip_tools)
    if not tasks:
        print("ERROR: no tasks selected", file=sys.stderr)
        return 2
    if any(t["category"] == "long" for t in tasks) and sizes and max(sizes) + 1500 > args.ctx:
        print(f"WARNING: --ctx {args.ctx} is too small for --long-tokens {max(sizes)} (needs about {max(sizes) + 1500}); those requests will fail", file=sys.stderr)

    external = args.base_url is not None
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

    model_label = args.model_name or (gguf_path.name if gguf_path else "external")
    model_stem = args.model_name or (gguf_path.stem if gguf_path else "external")
    out_path = args.out
    if out_path is None:
        rb = f"_rb{args.reasoning_budget}" if args.reasoning_budget is not None else ""
        out_path = DEFAULT_OUT_DIR / f"hard_{model_stem}_rea-{args.reasoning}{rb}.json"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")
    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        return post_chat(base_url, payload, timeout_s=REQUEST_TIMEOUT_S)

    results: list[dict[str, Any]] = []
    thai_cpt = en_cpt = None
    t_start = time.monotonic()
    proc: subprocess.Popen[str] | None = None
    log_file = None
    try:
        if not external:
            assert gguf_path is not None
            proc, log_file = start_server(args, gguf_path, log_path)
        wait_for_health(base_url, timeout_s=90.0)
        thai_cpt, en_cpt = measure_tokenizer_efficiency(base_url)
        run_list = expand_long(tasks, sizes, en_cpt or EN_CHARS_PER_TOKEN, make_token_counter(base_url))
        for task in run_list:
            results.append(run_task(task, post, model_stem, args.max_tokens))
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

    total_wall = round(time.monotonic() - t_start, 2)
    task_wall = round(sum(r["wall_s"] for r in results), 2)
    speeds = [r["gen_tok_s"] for r in results if isinstance(r["gen_tok_s"], (int, float))]
    mean_tok_s = round(sum(speeds) / len(speeds), 2) if speeds else None
    categories: dict[str, dict[str, Any]] = {}
    for r in results:
        c = categories.setdefault(r["category"], {"passed": 0, "total": 0, "wall_s": 0.0})
        c["total"] += 1
        c["passed"] += 1 if r["passed"] else 0
        c["wall_s"] = round(c["wall_s"] + r["wall_s"], 2)
    passed_total = sum(1 for r in results if r["passed"])

    out_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model_path": str(gguf_path) if gguf_path else base_url,
                    "model_name": model_label,
                    "ngl": args.ngl,
                    "ctx": args.ctx,
                    "ctk": args.ctk,
                    "ctv": args.ctv,
                    "reasoning": args.reasoning,
                    "reasoning_budget": args.reasoning_budget,
                    "max_tokens": args.max_tokens,
                    "long_tokens": sizes,
                    "only": args.only,
                    "thai_chars_per_token": thai_cpt,
                    "en_chars_per_token": en_cpt,
                    "total_wall_s": total_wall,
                    "task_wall_s": task_wall,
                    "passed": passed_total,
                    "total": len(results),
                    "mean_gen_tok_s": mean_tok_s,
                    "categories": categories,
                },
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Model: `{model_label}` | reasoning={args.reasoning} | score={passed_total}/{len(results)} | mean_gen={mean_tok_s} tok/s | wall={task_wall:.1f}s")
    print(f"Saved: {out_path}\n")
    print("| Category | Passed | Total | Wall s |")
    print("|---|---:|---:|---:|")
    for cat, c in categories.items():
        print(f"| {cat} | {c['passed']} | {c['total']} | {c['wall_s']:.1f} |")
    print()
    print("| Task | Pass | Score | Gen tok/s | Wall s | Finish | Detail |")
    print("|---|---|---:|---:|---:|---|---|")
    for r in results:
        gen = f"{r['gen_tok_s']:.1f}" if isinstance(r["gen_tok_s"], (int, float)) else "n/a"
        flag = "LENGTH" if r.get("truncated") else str(r["finish_reason"])
        print(f"| {r['id']} | {'PASS' if r['passed'] else 'FAIL'} | {r['score']:.2f} | {gen} | {r['wall_s']:.2f} | {flag} | {r['detail']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
