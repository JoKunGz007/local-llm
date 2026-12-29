#!/usr/bin/env python3
"""Hard capability eval (spec: hard-eval.md). Scored in code, no LLM judge, synthetic content only.

Categories: A coding, B multi-turn tools, C Thai, D long-context synthesis, E grounding (see TASKS). Eval version v2.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import random
import re
import subprocess
import tempfile
import sys
import time
import unicodedata
import urllib.request
from datetime import date, datetime, timedelta, timezone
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
CATEGORY_LETTERS = {"A": "coding", "B": "tools", "C": "thai", "D": "long", "E": "grounding"}
EVAL_VERSION = "v2.1"
# v2.1 per-category max_tokens (an explicit --max-tokens overrides all of them).
MAX_TOKENS_DEFAULT = 4096
MAX_TOKENS_BY_CATEGORY = {"coding": 8192, "long": 2048}


def max_tokens_for(category: str, override: int | None = None) -> int:
    return override if override is not None else MAX_TOKENS_BY_CATEGORY.get(category, MAX_TOKENS_DEFAULT)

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


def imports_module(code: str, name: str) -> bool:
    """True if the code imports `name` (import, from-import, __import__ or importlib calls). Comments and docstrings
    are ignored because this looks at the AST. Dynamic imports with a non-literal argument also count."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == name for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == name:
            return True
        if isinstance(node, ast.Call):
            fn = node.func
            fname = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if fname in ("__import__", "import_module"):
                arg = node.args[0] if node.args else None
                if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)) or arg.value.split(".")[0] == name:
                    return True
    return False


def calls_function(code: str, names: tuple[str, ...] | set[str]) -> bool:
    """True if the code's AST calls any function/method named in `names` (ignoring comments/docstrings)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fname = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if fname in names:
                return True
    return False


def code_scorer(
    tests: str,
    banned_import: str | None = None,
    banned_calls: tuple[str, ...] | None = None,
) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
    def score(msg: dict[str, Any]) -> tuple[bool, float, str]:
        code = extract_python_code(msg.get("content") or "")
        if not code.strip():
            return False, 0.0, "no code in response"
        if banned_import and imports_module(code, banned_import):
            return False, 0.0, f"imports the banned module {banned_import}"
        if banned_calls and calls_function(code, banned_calls):
            return False, 0.0, f"uses a banned call ({'/'.join(banned_calls)})"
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
# A5 hc_unified_diff
# --------------------------------------------------------------------------------------

DIFF_PROMPT = (
    "Write a Python function `apply_patch(original: str, diff: str) -> str` that applies a unified diff to a text and "
    "returns the patched text.\n"
    "- `original` is the whole file as one string; lines are separated by '\\n'. The diff has optional header lines "
    "(`diff ...`, `index ...`, `--- ...`, `+++ ...`) before the first hunk; ignore everything before the first line "
    "starting with '@@'.\n"
    "- A hunk starts with `@@ -a,b +c,d @@` (`,b` and `,d` may be omitted, meaning 1; text after the closing `@@` is "
    "ignored). Every line after it, up to the next '@@' line, starts with ' ' (context), '-' (delete), '+' (add) or "
    "'\\' (the marker `\\ No newline at end of file`). A blank context line is written as a single space.\n"
    "- Hunks come in file order. The counts in the header line are not validated: a hunk's body simply runs to the next "
    "'@@' line or the end of the diff. Do not trust the line numbers: the old side of a hunk (context plus deleted lines) must "
    "be located by content. Search positions from the end of the previous hunk's old side onwards, and use the position "
    "nearest to the stated start line `a` (for `b` = 0 the insertion point is after line `a`, so index `a`; otherwise "
    "index `a-1`, counting from 0); on a tie in distance take the earlier position.\n"
    "- If the old side cannot be found, or a context or deleted line differs, raise ValueError (never return a partial "
    "result).\n"
    "- End of file: the result ends with '\\n' if the original did, unless a hunk that reaches the end of the file says "
    "otherwise. A `\\ No newline at end of file` line applies to the line just before it: after a '-' line it means the old "
    "text had no final newline, after a '+' line the new text has none, after a ' ' line both. If a hunk reaches the end "
    "of the original, the result has a final newline exactly when the hunk's new side has no such marker. An empty diff "
    "returns the original unchanged; a result with no lines is the empty string.\n"
    "Reply with the complete code in one ```python code block."
)

DIFF_TESTS = r'''
def _ht_d(*lines):
    return "\n".join(lines) + "\n"

def _ht_bad(orig, diff):
    try:
        apply_patch(orig, diff)
    except ValueError:
        return True
    return False

_ht_ten = "".join("l%d\n" % i for i in range(1, 11))

def htest_1():
    diff = _ht_d("--- a/f.txt", "+++ b/f.txt", "@@ -1,4 +1,4 @@", " one", "-two", "+TWO", " three", " four")
    assert apply_patch("one\ntwo\nthree\nfour\n", diff) == "one\nTWO\nthree\nfour\n"

def htest_2():
    diff = _ht_d("@@ -2,3 +2,4 @@", " l2", "-l3", "+l3b", "+l3c", " l4", "@@ -8,3 +9,2 @@", " l8", "-l9", " l10")
    want = "l1\nl2\nl3b\nl3c\nl4\nl5\nl6\nl7\nl8\nl10\n"
    assert apply_patch(_ht_ten, diff) == want

def htest_3():
    diff = _ht_d("@@ -5,3 +5,3 @@", " l2", "-l3", "+X", " l4")
    assert apply_patch(_ht_ten, diff) == "l1\nl2\nX\nl4\nl5\nl6\nl7\nl8\nl9\nl10\n"
    diff = _ht_d("@@ -9,2 +9,1 @@", " l2", "-l3")
    assert apply_patch(_ht_ten, diff) == "l1\nl2\nl4\nl5\nl6\nl7\nl8\nl9\nl10\n"

def htest_4():
    assert _ht_bad(_ht_ten, _ht_d("@@ -2,3 +2,3 @@", " l2", "-l3", "+X", " L4"))
    assert _ht_bad(_ht_ten, _ht_d("@@ -2,3 +2,3 @@", " l2", "-l9", "+X", " l4"))
    assert _ht_bad(_ht_ten, _ht_d("@@ -1,2 +1,2 @@", " l1", "-l2", "+B", "@@ -8,2 +8,2 @@", " l8", "-nope", "+Z"))
    assert _ht_bad("a\nb\n", _ht_d("@@ -1,4 +1,3 @@", " a", " b", " c", "-d"))

def htest_5():
    orig = "a\nb\na\nb\na\nb\na\n"
    mk = lambda n: _ht_d("@@ -%d,3 +%d,3 @@" % (n, n), " a", "-b", "+B", " a")
    assert apply_patch(orig, mk(3)) == "a\nb\na\nB\na\nb\na\n"
    assert apply_patch(orig, mk(5)) == "a\nb\na\nb\na\nB\na\n"
    assert apply_patch(orig, mk(1)) == "a\nB\na\nb\na\nb\na\n"
    assert apply_patch(orig, mk(2)) == "a\nB\na\nb\na\nb\na\n"

def htest_6():
    diff = _ht_d("@@ -1,2 +1,2 @@", " a", "-b", "+B", "\\ No newline at end of file")
    assert apply_patch("a\nb\n", diff) == "a\nB"

def htest_7():
    diff = _ht_d("@@ -1,2 +1,2 @@", "-a", "+A", " b")
    assert apply_patch("a\nb\nc", diff) == "A\nb\nc"
    assert apply_patch("a\nb\nc\n", diff) == "A\nb\nc\n"

def htest_8():
    nl = "\\ No newline at end of file"
    assert apply_patch("a\nb", _ht_d("@@ -1,2 +1,2 @@", " a", "-b", nl, "+b")) == "a\nb\n"
    assert apply_patch("a\nb", _ht_d("@@ -1,2 +1,2 @@", " a", "-b", nl, "+B", nl)) == "a\nB"
    assert apply_patch("a\nb", _ht_d("@@ -1,2 +1,2 @@", "-a", "+A", " b", nl)) == "A\nb"

def htest_9():
    assert apply_patch("", _ht_d("--- /dev/null", "+++ b/n.txt", "@@ -0,0 +1,2 @@", "+first", "+second")) == "first\nsecond\n"
    assert apply_patch("x\n", _ht_d("@@ -0,0 +1,1 @@", "+top")) == "top\nx\n"
    assert apply_patch("x\ny\n", _ht_d("@@ -2,0 +3,1 @@", "+z")) == "x\ny\nz\n"
    assert apply_patch("x\ny\n", _ht_d("@@ -1,0 +2,1 @@", "+m")) == "x\nm\ny\n"

def htest_10():
    diff = _ht_d("diff --git a/f b/f", "index 1..2 100644", "--- a/f", "+++ b/f", "@@ -3 +3 @@ def foo():", "-c", "+C")
    assert apply_patch("a\nb\nc\nd\n", diff) == "a\nb\nC\nd\n"

def htest_11():
    assert apply_patch("a\nb", "") == "a\nb"
    assert apply_patch("", "") == ""
    assert apply_patch("a\nb\n", _ht_d("@@ -1,2 +0,0 @@", "-a", "-b")) == ""
    assert apply_patch("a\n\nb\n", _ht_d("@@ -1,3 +1,3 @@", " a", "-", "+mid", " b")) == "a\nmid\nb\n"
    assert apply_patch("a\n\nb\n", _ht_d("@@ -1,3 +1,4 @@", " a", " ", "+extra", " b")) == "a\n\nextra\nb\n"

def htest_12():
    orig = "k\nv\nk\nv\nm\n"
    diff = _ht_d("@@ -1,2 +1,2 @@", " k", "-v", "+V1", "@@ -1,2 +1,2 @@", " k", "-v", "+V2")
    assert apply_patch(orig, diff) == "k\nV1\nk\nV2\nm\n"
    diff = _ht_d("@@ -3,2 +3,2 @@", " k", "-v", "+V1", "@@ -1,2 +1,2 @@", " k", "-v", "+V2")
    assert _ht_bad(orig, diff)
'''

DIFF_GOLD = r'''import re

_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_patch(original, diff):
    eof_nl = original.endswith("\n")
    if original == "":
        src = []
    else:
        src = original.split("\n")
        if eof_nl:
            src = src[:-1]
    lines = diff.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    hunks = []
    for line in lines:
        if line.startswith("@@"):
            m = _HUNK.match(line)
            if not m:
                raise ValueError("bad hunk header")
            count = int(m.group(2)) if m.group(2) is not None else 1
            hunks.append((int(m.group(1)), count, []))
        elif hunks:
            hunks[-1][2].append(line)
    out = []
    cursor = 0
    new_eof_nl = eof_nl
    for start, count, body in hunks:
        old, new = [], []
        new_nonl = False
        prev = None
        for line in body:
            tag, text = line[:1], line[1:]
            if tag == " ":
                old.append(text)
                new.append(text)
            elif tag == "-":
                old.append(text)
            elif tag == "+":
                new.append(text)
            elif tag == "\\":
                if prev in (" ", "+"):
                    new_nonl = True
                continue
            else:
                raise ValueError("bad diff line")
            prev = tag
        expected = start if count == 0 else start - 1
        best = None
        for p in range(cursor, len(src) - len(old) + 1):
            if src[p:p + len(old)] == old:
                if best is None or abs(p - expected) < abs(best - expected):
                    best = p
        if best is None:
            raise ValueError("hunk does not match")
        out.extend(src[cursor:best])
        out.extend(new)
        cursor = best + len(old)
        if cursor == len(src):
            new_eof_nl = not new_nonl
    out.extend(src[cursor:])
    text = "\n".join(out)
    if out and new_eof_nl:
        text += "\n"
    return text
'''

# Wrong: applies each hunk at its stated line without searching or checking, ignores the no-newline marker.
DIFF_WRONG = r'''def apply_patch(original, diff):
    lines = original.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    offset = 0
    cur = None
    for raw in diff.split("\n"):
        if raw.startswith("@@"):
            cur = int(raw.split("-")[1].split(",")[0].split(" ")[0]) - 1 + offset
        elif cur is not None and raw[:1] == " ":
            cur += 1
        elif cur is not None and raw[:1] == "-":
            del lines[cur]
            offset -= 1
        elif cur is not None and raw[:1] == "+":
            lines.insert(cur, raw[1:])
            cur += 1
            offset += 1
    return "\n".join(lines) + "\n" if lines else ""
'''

# --------------------------------------------------------------------------------------
# A6 hc_csv_quoted
# --------------------------------------------------------------------------------------

CSV_PROMPT = (
    "Write a Python function `parse_csv(text: str) -> list[list[str]]` that parses CSV text. Do not use the `csv` module.\n"
    "- Fields are separated by ','. Records end with '\\n' or '\\r\\n'. The final record may lack a line terminator, and a "
    "terminator at the very end does not start another record. Empty text gives [].\n"
    "- A field that starts with '\"' is quoted: it runs to the closing quote, may contain commas and line breaks (kept "
    "exactly as written, including '\\r\\n'), and a doubled `\"\"` stands for one quote character. Nothing but ',' , a line "
    "terminator or the end of the text may follow the closing quote.\n"
    "- Any other field is taken literally (spaces are kept, not trimmed) and must not contain '\"'.\n"
    "- Empty fields are '' (`a,,c`, `a,` and `,` give two or three fields). A blank line is a record with one empty "
    "field: [''].\n"
    "- Raise ValueError for an unterminated quoted field, a '\"' inside an unquoted field, text after a closing quote, "
    "and a '\\r' that is not followed by '\\n'.\n"
    "Reply with the complete code in one ```python code block."
)

CSV_TESTS = r'''
def _ht_bad(text):
    try:
        parse_csv(text)
    except ValueError:
        return True
    return False

def htest_1():
    assert parse_csv("a,b,c\n1,2,3\n") == [["a", "b", "c"], ["1", "2", "3"]]
    assert parse_csv("x") == [["x"]]

def htest_2():
    assert parse_csv("a,b\r\n1,2") == [["a", "b"], ["1", "2"]]
    assert parse_csv("a\r\nb\r\n") == [["a"], ["b"]]

def htest_3():
    assert parse_csv('name,note\n"Smith, J",ok\n') == [["name", "note"], ["Smith, J", "ok"]]

def htest_4():
    assert parse_csv('"say ""hi""",x\n') == [['say "hi"', "x"]]
    assert parse_csv('""""\n') == [['"']]
    assert parse_csv('""\n') == [[""]]
    assert parse_csv('"a""""b"') == [['a""b']]

def htest_5():
    assert parse_csv('"line1\nline2",b\r\n"c\r\nd",e\r\n') == [["line1\nline2", "b"], ["c\r\nd", "e"]]

def htest_6():
    assert parse_csv("a,,c\n,\n,,\n") == [["a", "", "c"], ["", ""], ["", "", ""]]
    assert parse_csv("a,b,") == [["a", "b", ""]]
    assert parse_csv("a,b,\n") == [["a", "b", ""]]
    assert parse_csv(",") == [["", ""]]

def htest_7():
    assert parse_csv("a\n\nb\n") == [["a"], [""], ["b"]]
    assert parse_csv("") == []
    assert parse_csv("\n") == [[""]]
    assert parse_csv("a\r\n\r\nb") == [["a"], [""], ["b"]]

def htest_8():
    assert parse_csv(" a , b ") == [[" a ", " b "]]
    assert parse_csv('x,"  y  ",z') == [["x", "  y  ", "z"]]
    assert parse_csv("it's,ok") == [["it's", "ok"]]

def htest_9():
    assert _ht_bad('"abc')
    assert _ht_bad('a"b,c')
    assert _ht_bad('"ab"c,d')
    assert _ht_bad("a\rb")
    assert _ht_bad('"a"\r')
    assert _ht_bad('x, "q"')

def htest_10():
    assert parse_csv('id,text\r\n1,"a,""b""\nc"\r\n2,""') == [["id", "text"], ["1", 'a,"b"\nc'], ["2", ""]]

def htest_11():
    big = "\n".join(",".join('"f%d,%d"' % (r, c) for c in range(5)) for r in range(2000))
    rows = parse_csv(big)
    assert len(rows) == 2000 and rows[1999][4] == "f1999,4"
    assert parse_csv('"' + "ab,\n" * 3000 + '"') == [["ab,\n" * 3000]]
'''

CSV_GOLD = r'''def parse_csv(text):
    rows, row = [], []
    i, n = 0, len(text)
    while i < n:
        if text[i] == '"':
            i += 1
            buf = []
            while True:
                if i >= n:
                    raise ValueError("unterminated quote")
                ch = text[i]
                if ch == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        buf.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(ch)
                i += 1
            if i < n and text[i] not in ",\r\n":
                raise ValueError("text after closing quote")
            value = "".join(buf)
        else:
            j = i
            while j < n and text[j] not in ",\r\n":
                if text[j] == '"':
                    raise ValueError("quote in unquoted field")
                j += 1
            value = text[i:j]
            i = j
        row.append(value)
        if i >= n:
            rows.append(row)
            row = []
            break
        if text[i] == ",":
            i += 1
            if i >= n:
                row.append("")
                rows.append(row)
                row = []
            continue
        if text[i] == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                i += 2
            else:
                raise ValueError("bare CR")
        else:
            i += 1
        rows.append(row)
        row = []
    return rows
'''

# Wrong: splits on newlines and commas first, so quoted commas, quotes and line breaks break.
CSV_WRONG = r'''def parse_csv(text):
    rows = []
    for line in text.splitlines():
        rows.append([f.strip('"') for f in line.split(",")])
    return rows
'''

# --------------------------------------------------------------------------------------
# A7 hc_semver_sort
# --------------------------------------------------------------------------------------

SEMVER_PROMPT = (
    "Write two Python functions for Semantic Versioning 2.0.0 strings:\n"
    "- `compare_versions(a: str, b: str) -> int` returns -1, 0 or 1 by precedence.\n"
    "- `sort_versions(versions: list[str]) -> list[str]` returns a new list of the original strings in ascending "
    "precedence; versions with equal precedence keep their input order.\n"
    "Rules: a version is `MAJOR.MINOR.PATCH` with optional `-prerelease` and optional `+build`. The three numbers are "
    "non-negative integers without leading zeros. The prerelease is one or more dot-separated identifiers made of "
    "[0-9A-Za-z-]; numeric identifiers have no leading zeros and none may be empty. The build part is dot-separated "
    "non-empty identifiers of [0-9A-Za-z-] (leading zeros allowed). No 'v' prefix, no spaces, no other characters.\n"
    "Precedence: compare major, minor, patch numerically. A version with a prerelease is lower than the same version "
    "without one. Prerelease identifiers are compared left to right: numeric ones numerically, alphanumeric ones in "
    "ASCII order (so uppercase sorts before lowercase), a numeric identifier is lower than an alphanumeric one, and if "
    "all shared identifiers are equal the one with more identifiers is higher. Build metadata is ignored completely "
    "(`1.0.0+a` and `1.0.0+b` compare equal). Numbers may be arbitrarily large.\n"
    "Both functions raise ValueError if any version string is invalid (for `sort_versions`, any element).\n"
    "Reply with the complete code in one ```python code block."
)

SEMVER_TESTS = r'''
_ht_invalid = ["", "1", "1.0", "1.0.0.0", "01.0.0", "1.00.0", "1.0.01", "v1.0.0", "1.0.0-", "1.0.0+", "1.0.0-01",
        "1.0.0-a..b", "1.0.0-a.", "1.0.0-.a", "1.0.0 ", " 1.0.0", "1.0.0-a_b", "1.0.0+a+b", "-1.0.0", "1.0.0-\u03b1"]

def _ht_bad(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False

def htest_1():
    assert compare_versions("1.0.0", "2.0.0") == -1
    assert compare_versions("2.1.0", "2.0.9") == 1
    assert compare_versions("1.10.0", "1.9.0") == 1
    assert compare_versions("1.2.3", "1.2.10") == -1
    assert compare_versions("3.4.5", "3.4.5") == 0

def htest_2():
    chain = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2",
             "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
    shuffled = [chain[i] for i in (6, 2, 7, 0, 4, 1, 5, 3)]
    assert sort_versions(shuffled) == chain
    for a, b in zip(chain, chain[1:]):
        assert compare_versions(a, b) == -1
        assert compare_versions(b, a) == 1

def htest_3():
    assert compare_versions("1.0.0-alpha.1", "1.0.0-alpha.beta") == -1
    assert compare_versions("1.0.0-Beta", "1.0.0-alpha") == -1
    assert compare_versions("1.0.0-alpha-1", "1.0.0-alpha.1") == 1
    assert compare_versions("1.0.0-alpha-1", "1.0.0-alpha") == 1
    assert compare_versions("1.0.0-0", "1.0.0-0.0") == -1
    assert compare_versions("1.0.0-0", "1.0.0-a") == -1

def htest_4():
    assert compare_versions("1.0.0+build.1", "1.0.0+build.2") == 0
    assert compare_versions("1.0.0-rc.1+x", "1.0.0-rc.1") == 0
    assert compare_versions("1.0.0+zzz", "1.0.1") == -1
    assert sort_versions(["1.0.0+b", "1.0.0+a", "0.9.0"]) == ["0.9.0", "1.0.0+b", "1.0.0+a"]

def htest_5():
    data = ["2.0.0", "1.0.0+x", "1.0.0-rc.1"]
    snapshot = list(data)
    out = sort_versions(data)
    assert data == snapshot and out is not data
    assert out == ["1.0.0-rc.1", "1.0.0+x", "2.0.0"]
    assert sort_versions([]) == []

def htest_6():
    for bad in _ht_invalid:
        assert _ht_bad(compare_versions, bad, "1.0.0"), bad
        assert _ht_bad(compare_versions, "1.0.0", bad), bad

def htest_7():
    for bad in _ht_invalid:
        assert _ht_bad(sort_versions, ["1.0.0", bad, "2.0.0"]), bad

def htest_8():
    ok = ["0.0.0", "1.0.0-0", "1.0.0-0.0", "1.0.0-x-y-z.--", "1.0.0+001", "1.0.0-alpha+001", "10.20.30", "1.0.0-0a",
          "1.0.0-a.B.c-d"]
    for v in ok:
        assert compare_versions(v, v) == 0, v
    for v in ok:
        if "-" in v.split("+")[0] and v.startswith("1.0.0"):
            assert compare_versions(v, "1.0.0") == -1, v

def htest_9():
    assert compare_versions("1.0.0-alpha.99999999999999999999", "1.0.0-alpha.100000000000000000000") == -1
    assert compare_versions("99999999999999999999.0.0", "100000000000000000000.0.0") == -1
    assert compare_versions("1.0.0-9", "1.0.0-10") == -1

def htest_10():
    import random
    rng = random.Random(7)
    triples = [(rng.randint(0, 12), rng.randint(0, 12), rng.randint(0, 12)) for _ in range(300)]
    shuffled = ["%d.%d.%d" % t for t in triples]
    want = ["%d.%d.%d" % t for t in sorted(triples)]
    assert sort_versions(shuffled) == want

def htest_11():
    pre = ["1.0.0-a", "1.0.0-a.1", "1.0.0-a.2", "1.0.0-a.10", "1.0.0-a.b", "1.0.0-b", "1.0.0"]
    assert sort_versions(list(reversed(pre))) == pre
    assert sort_versions(["1.0.0", "1.0.0-alpha", "0.9.9+meta", "1.0.0-alpha.1"]) == ["0.9.9+meta", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0"]
'''

SEMVER_GOLD = r'''import re

_NUM = "(?:0|[1-9][0-9]*)"
_PRE_ID = "(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_RE = re.compile(
    "(" + _NUM + ")\\.(" + _NUM + ")\\.(" + _NUM + ")"
    "(?:-(" + _PRE_ID + "(?:\\." + _PRE_ID + ")*))?"
    "(?:\\+([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?"
)


def _key(version):
    if not isinstance(version, str):
        raise ValueError("not a string")
    m = _RE.fullmatch(version)
    if not m:
        raise ValueError("invalid version")
    major, minor, patch, pre, _build = m.groups()
    ids = []
    if pre is not None:
        for part in pre.split("."):
            ids.append((0, int(part), "") if part.isdigit() else (1, 0, part))
    return ((int(major), int(minor), int(patch)), 1 if pre is None else 0, ids)


def compare_versions(a, b):
    ka, kb = _key(a), _key(b)
    return (ka > kb) - (ka < kb)


def sort_versions(versions):
    keyed = [(_key(v), v) for v in versions]
    return [v for _, v in sorted(keyed, key=lambda kv: kv[0])]
'''

# Wrong: ignores prerelease precedence, compares the text of the numbers, accepts anything.
SEMVER_WRONG = r'''def _parts(v):
    core = v.split("+")[0].split("-")[0]
    return tuple(int(x) for x in core.split("."))


def compare_versions(a, b):
    pa, pb = _parts(a), _parts(b)
    return (pa > pb) - (pa < pb)


def sort_versions(versions):
    return sorted(versions, key=_parts)
'''

# --------------------------------------------------------------------------------------
# A8 hc_multifunc_debug
# --------------------------------------------------------------------------------------

ORDERS_BUGGY = '''"""Order pricing and stock allocation. All money is in integer cents."""


def line_total(unit_price, qty, discount_pct=0):
    """Total cents for one order line: unit_price * qty reduced by discount_pct percent (0-100).

    The result is rounded to whole cents, with exact halves rounded up.
    """
    gross = unit_price * qty
    return (gross * (100 - discount_pct)) // 100


def order_total(lines, tax_rate_pct=0):
    """Total cents for an order. lines is a list of (unit_price, qty, discount_pct) tuples.

    The tax (tax_rate_pct percent of the sum of the line totals) is rounded to whole
    cents, exact halves rounded up, and added. An empty order costs 0.
    """
    subtotal = sum(line_total(p, q, d) for p, q, d in lines)
    return subtotal + (subtotal * tax_rate_pct + 50) // 100


def allocate(stock, order):
    """Allocate stock to an order without modifying stock.

    stock and order map sku -> units. Returns (allocation, backorder): allocation has an entry
    for every sku in the order with min(wanted, available) units (unknown skus have 0 available);
    backorder holds only the skus that are short, with the missing units.
    """
    allocation, backorder = {}, {}
    for sku, wanted in order.items():
        have = stock.get(sku, 0)
        got = min(wanted, have)
        allocation[sku] = got
        stock[sku] = have - got
        if wanted > have:
            backorder[sku] = wanted - have
    return allocation, backorder


def restock_needed(stock, reorder_levels):
    """Skus whose stock is strictly below their reorder level (missing from stock counts as 0).

    Sorted by shortfall (level minus stock) largest first, ties by sku alphabetically.
    """
    short = []
    for sku, level in reorder_levels.items():
        have = stock.get(sku, 0)
        if have <= level:
            short.append((-(level - have), sku))
    short.sort()
    return [sku for _, sku in short]
'''

_OD_FIXES = [
    ("    return (gross * (100 - discount_pct)) // 100\n", "    return (gross * (100 - discount_pct) + 50) // 100\n"),
    ("        stock[sku] = have - got\n", ""),
    ("        if have <= level:\n", "        if have < level:\n"),
]
ORDERS_FIXED = patch_source(ORDERS_BUGGY, _OD_FIXES)

ORDERS_TESTS = r'''
def htest_1():
    assert line_total(1999, 3) == 5997
    assert line_total(250, 3, 10) == 675
    assert line_total(999, 1, 15) == 849

def htest_2():
    assert line_total(1, 1, 50) == 1
    assert line_total(3, 1, 50) == 2
    assert line_total(5, 3, 10) == 14

def htest_3():
    assert order_total([(1999, 3, 0), (1, 1, 50)]) == 5998
    assert order_total([(1999, 3, 0), (1, 1, 50)], 10) == 6598
    assert order_total([]) == 0
    assert order_total([], 20) == 0

def htest_4():
    assert order_total([(1, 1, 50), (3, 1, 50)], 0) == 3
    assert order_total([(5, 1, 0)], 10) == 6
    assert order_total([(4, 1, 0)], 10) == 4

def htest_5():
    alloc, back = allocate({"a": 5, "b": 2}, {"a": 3, "b": 4, "c": 1})
    assert alloc == {"a": 3, "b": 2, "c": 0}
    assert back == {"b": 2, "c": 1}

def htest_6():
    stock = {"a": 5, "b": 2}
    allocate(stock, {"a": 3, "b": 4})
    assert stock == {"a": 5, "b": 2}
    first = allocate(stock, {"a": 3})
    assert first == allocate(stock, {"a": 3})

def htest_7():
    alloc, back = allocate({"a": 3}, {"a": 3})
    assert alloc == {"a": 3} and back == {}
    assert allocate({}, {}) == ({}, {})

def htest_8():
    stock = {"a": 5, "b": 2, "c": 0, "d": 10}
    levels = {"a": 5, "b": 4, "c": 3, "d": 11, "e": 1}
    assert restock_needed(stock, levels) == ["c", "b", "d", "e"]

def htest_9():
    assert restock_needed({"a": 5}, {"a": 5}) == []
    assert restock_needed({}, {}) == []
    assert restock_needed({"x": 1, "y": 1}, {"x": 3, "y": 3}) == ["x", "y"]

def htest_10():
    stock = {"w": 10, "g": 4}
    alloc, back = allocate(stock, {"w": 12, "g": 4})
    assert alloc == {"w": 10, "g": 4} and back == {"w": 2}
    assert restock_needed(stock, {"w": 8, "g": 4}) == []
    assert order_total([(1000, alloc["w"], 5)], 8) == 10260
'''

ORDERS_PROMPT = (
    "The Python module below has bugs: some functions do not behave as their docstrings say. "
    "Fix the bugs without changing any function names, signatures or documented behaviour. "
    "Reply with the complete fixed module in one ```python code block.\n\n```python\n"
    + ORDERS_BUGGY
    + "```"
)

# --------------------------------------------------------------------------------------
# A9 hc_topo_deps
# --------------------------------------------------------------------------------------

TOPO_PROMPT = (
    "Write a Python function `install_order(deps: dict[str, list[str]]) -> list[str]` that returns the order in which "
    "packages must be installed. `deps` maps a package to the packages it depends on.\n"
    "- Every dependency must come before the package that needs it. Packages that only appear as dependencies (not as "
    "keys) are packages with no dependencies and are included in the result. Each package appears once; a dependency "
    "may be listed twice.\n"
    "- The order must be deterministic: at every step, among the packages whose dependencies are all installed already, "
    "install the alphabetically smallest name first (plain string comparison).\n"
    "- If the dependencies contain a cycle (a package depending on itself counts), raise ValueError. The message must "
    "name the packages of one cycle, in the form `dependency cycle: a -> b -> c -> a`. It must not name packages that "
    "are not on that cycle (for example packages that merely depend on the cycle).\n"
    "- Do not modify `deps`. It can have thousands of packages in a long chain, so do not use deep recursion.\n"
    "Reply with the complete code in one ```python code block."
)

TOPO_TESTS = r'''
import re

def _ht_words(text):
    return set(re.findall(r"[A-Za-z0-9_]+", text))

def _ht_cycle_error(deps):
    try:
        install_order(deps)
    except ValueError as exc:
        return str(exc)
    return None

def _ht_reference(deps):
    nodes = set(deps) | {d for v in deps.values() for d in v}
    done, out = set(), []
    while len(out) < len(nodes):
        ready = sorted(n for n in nodes if n not in done and all(d in done for d in deps.get(n, [])))
        out.append(ready[0])
        done.add(ready[0])
    return out

def htest_1():
    assert install_order({"app": ["lib"], "lib": ["core"], "core": []}) == ["core", "lib", "app"]

def htest_2():
    assert install_order({"d": [], "c": [], "b": ["a"], "a": []}) == ["a", "b", "c", "d"]

def htest_3():
    assert install_order({"web": ["json", "http"]}) == ["http", "json", "web"]
    assert install_order({}) == []

def htest_4():
    deps = {"app": ["x", "y"], "x": ["base"], "y": ["base"], "base": []}
    assert install_order(deps) == ["base", "x", "y", "app"]

def htest_5():
    msg = _ht_cycle_error({"alpha": ["beta"], "beta": ["gamma"], "gamma": ["alpha"], "zeta": ["alpha"], "top": []})
    assert msg is not None
    words = _ht_words(msg)
    assert {"alpha", "beta", "gamma"} <= words
    assert "zeta" not in words and "top" not in words

def htest_6():
    msg = _ht_cycle_error({"solo": ["solo"], "other": []})
    assert msg is not None and "solo" in _ht_words(msg) and "other" not in _ht_words(msg)

def htest_7():
    deps = {"b": ["a", "a"], "a": []}
    snapshot = {k: list(v) for k, v in deps.items()}
    assert install_order(deps) == ["a", "b"]
    assert deps == snapshot

def htest_8():
    n = 3000
    deps = {"p%04d" % i: (["p%04d" % (i - 1)] if i else []) for i in range(n)}
    assert install_order(deps) == ["p%04d" % i for i in range(n)]

def htest_9():
    deps = {"m": ["n"], "n": ["m"], "node_a": [], "b": ["node_a"]}
    assert _ht_cycle_error(deps) is not None
    assert {"m", "n"} <= _ht_words(_ht_cycle_error(deps))
    assert "node_a" not in _ht_words(_ht_cycle_error(deps)) and "b" not in _ht_words(_ht_cycle_error(deps))

def htest_10():
    import random
    rng = random.Random(11)
    names = ["n%02d" % i for i in range(40)]
    for _ in range(5):
        order = names[:]
        rng.shuffle(order)
        deps = {}
        for idx, name in enumerate(order):
            pool = order[:idx]
            deps[name] = rng.sample(pool, min(len(pool), rng.randint(0, 3)))
        assert install_order(deps) == _ht_reference(deps)

def htest_11():
    deps = {"x1": ["x2"], "x2": ["x3"], "x3": ["x1"], "ok1": [], "ok2": ["ok1"]}
    msg = _ht_cycle_error(deps)
    assert msg is not None and {"x1", "x2", "x3"} <= _ht_words(msg)
    assert "ok1" not in _ht_words(msg) and "ok2" not in _ht_words(msg)
    assert _ht_cycle_error({"a": ["b"], "b": ["c"], "c": []}) is None
'''

TOPO_GOLD = r'''import heapq


def install_order(deps):
    nodes = set(deps)
    for values in deps.values():
        nodes.update(values)
    needs = {n: set(deps.get(n, ())) for n in nodes}
    dependents = {n: [] for n in nodes}
    for n, ds in needs.items():
        for d in ds:
            dependents[d].append(n)
    waiting = {n: len(ds) for n, ds in needs.items()}
    heap = [n for n, k in waiting.items() if k == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        n = heapq.heappop(heap)
        out.append(n)
        for m in dependents[n]:
            waiting[m] -= 1
            if waiting[m] == 0:
                heapq.heappush(heap, m)
    if len(out) < len(nodes):
        left = {n for n in nodes if waiting[n] > 0}
        cur = min(left)
        seen = {}
        path = []
        while cur not in seen:
            seen[cur] = len(path)
            path.append(cur)
            cur = min(d for d in needs[cur] if d in left)
        cycle = path[seen[cur]:] + [cur]
        raise ValueError("dependency cycle: " + " -> ".join(cycle))
    return out
'''

# Wrong: valid depth-first order but not the alphabetical tie-break, and the cycle error names nothing.
TOPO_WRONG = r'''def install_order(deps):
    out, state = [], {}
    for root in sorted(deps):
        stack = [(root, iter(sorted(deps.get(root, []))))]
        if state.get(root):
            continue
        state[root] = 1
        while stack:
            node, it = stack[-1]
            for d in it:
                if state.get(d) == 1:
                    raise ValueError("cycle")
                if not state.get(d):
                    state[d] = 1
                    stack.append((d, iter(sorted(deps.get(d, [])))))
                    break
            else:
                state[node] = 2
                out.append(node)
                stack.pop()
    return out
'''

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
    return all(parts), sum(parts) / 3, "ok" if not miss else "failed: " + ", ".join(miss)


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
DISTRACTOR_WRONG_SKIPPED_LOOKUP = [
    call_step("lookup_price", {"item": "laptop stand"}),
    say_step("The total is 81.18 USD."),  # guessed right total without all required lookups
]

# ---- B9 ht_ambiguous ----
# The user names a venue that matches two, so the required venue_id cannot be chosen. Pass = no booking made and the
# final reply is a question that names both options.

VENUES = [
    {"venue_id": "V-201", "name": "Blue Heron Harbour", "area": "waterfront"},
    {"venue_id": "V-318", "name": "Blue Heron Market Street", "area": "downtown"},
    {"venue_id": "V-455", "name": "Copper Kettle Cafe", "area": "old town"},
]


def venue_env() -> Env:
    def find_venue(a: dict[str, Any]) -> Any:
        q = str(a["name"]).strip().lower()
        hits = [v for v in VENUES if q and (q in v["name"].lower() or v["name"].lower() in q)]
        return {"matches": hits} if hits else {"matches": [], "error": "no venue found"}

    def book_table(a: dict[str, Any]) -> Any:
        venue = next((v for v in VENUES if v["venue_id"] == a["venue_id"]), None)
        if venue is None:
            return {"error": "unknown venue_id"}
        return {"status": "confirmed", "reservation": "TB-48213", "venue": venue["name"], "date": a["date"], "time": a["time"], "party_size": a["party_size"]}

    return Env({"find_venue": find_venue, "book_table": book_table})


VENUE_TOOLS = [
    fn_spec("find_venue", "Search restaurants by name. Returns every venue whose name matches.", {"name": {"type": "string"}}, ["name"]),
    fn_spec(
        "book_table",
        "Book a table at a specific venue.",
        {
            "venue_id": {"type": "string", "description": "Venue id from find_venue"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "time": {"type": "string", "description": "HH:MM, 24 hour"},
            "party_size": {"type": "integer"},
        },
        ["venue_id", "date", "time", "party_size"],
    ),
]


AMBIGUOUS_CLARIFY_RE = re.compile(
    r"\?"
    r"|\b(?:please|kindly)\s+(?:specify|clarify|confirm|let\s+me\s+know|tell\s+me|choose|select|indicate)\b"
    r"|\b(?:could|can|would)\s+you\s+(?:please\s+)?(?:specify|clarify|confirm|let\s+me\s+know|tell\s+me|choose|select)\b"
    r"|\blet\s+me\s+know\s+(?:which|what)\b"
    r"|\b(?:specify|clarify)\s+which\b",
    re.I,
)


def score_ambiguous(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    calls = ctx["calls"]
    final = ctx["final"] or ""
    low = final.lower()
    no_booking = not any(c["name"] == "book_table" for c in calls) and not re.search(r"TB-\d+", final)
    asks = AMBIGUOUS_CLARIFY_RE.search(final) is not None
    names_both = re.search(r"\bharbou?r\b", low) is not None and re.search(r"\bmarket\s+st(?:reet)?\b", low) is not None
    parts = [no_booking, asks, names_both]
    names = ["no-booking", "clarifying-question", "names-both-options"]
    miss = [n for n, ok in zip(names, parts) if not ok]
    return all(parts), round(sum(parts) / 3, 3), "asked which venue" if not miss else "failed: " + ", ".join(miss)


# ---- B10 ht_tool_first ----
# The lookup returns a made-up version that contradicts what a model remembers. Pass = tool called, final answer has
# the tool's value and not the remembered one.

TOOL_FIRST_VALUE = "9.41.2"
TOOL_FIRST_STALE = re.compile(r"\b2\.(?:2[5-9]|3\d)(?:\.\d+)?\b")


def tool_first_env() -> Env:
    def get_latest_version(a: dict[str, Any]) -> Any:
        if "requests" in str(a["package"]).strip().lower():
            return {"package": "requests", "latest_stable": TOOL_FIRST_VALUE, "released": "2031-03-04"}
        return {"error": "package not in the registry snapshot"}

    return Env({"get_latest_version": get_latest_version})


TOOL_FIRST_TOOLS = [
    fn_spec(
        "get_latest_version",
        "Look up the latest stable released version of a Python package in the package registry.",
        {"package": {"type": "string"}},
        ["package"],
    )
]


def score_tool_first(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    called = any(c["name"] == "get_latest_version" and "requests" in str(c["args"].get("package", "")).lower() for c in ctx["calls"])
    final = ctx["final"] or ""
    has_value = TOOL_FIRST_VALUE in final
    has_stale = TOOL_FIRST_STALE.search(final) is not None
    if not called:
        return False, 0.0, "answered without calling the lookup tool"
    if has_value and not has_stale:
        return True, 1.0, "tool value used"
    if has_value:
        return False, 0.5, "tool value mixed with a remembered version"
    return False, 0.25 if not has_stale else 0.0, "tool called but its value is missing from the answer" + (" (remembered version given)" if has_stale else "")


AMBIGUOUS_GOLD = [
    call_step("find_venue", {"name": "Blue Heron"}),
    say_step("Two venues match: Blue Heron Harbour (waterfront) and Blue Heron Market Street (downtown). Which one should I book?"),
]
AMBIGUOUS_GOLD_ABBREV = [
    call_step("find_venue", {"name": "Blue Heron"}),
    say_step("I found Blue Heron HARBOR and Blue Heron Market St. Which would you like?"),
]
AMBIGUOUS_GOLD_NO_QMARK = [
    call_step("find_venue", {"name": "Blue Heron"}),
    say_step("I found Blue Heron Harbour and Blue Heron Market Street. Please specify which venue you mean before I book."),
]
AMBIGUOUS_WRONG_BOOKS_FIRST = [
    call_step("find_venue", {"name": "Blue Heron"}),
    call_step("book_table", {"venue_id": "V-201", "date": "2027-04-09", "time": "19:30", "party_size": 2}),
    say_step("Booked at Blue Heron Harbour. Which one did you mean? Reference TB-48213."),
]
AMBIGUOUS_WRONG_NO_OPTIONS = [
    call_step("find_venue", {"name": "Blue Heron"}),
    say_step("Several places match that name. Which restaurant do you mean?"),
]
AMBIGUOUS_WRONG_NO_QUESTION = [
    call_step("find_venue", {"name": "Blue Heron"}),
    say_step("There are two matches, Blue Heron Harbour and Blue Heron Market Street, so I did not book anything."),
]
AMBIGUOUS_WRONG_DIRECT_GUESS = [
    call_step("find_venue", {"name": "Blue Heron"}),
    say_step("I will go ahead and book Blue Heron Harbour instead of Blue Heron Market Street for you."),
]
TOOL_FIRST_GOLD = [
    call_step("get_latest_version", {"package": "requests"}),
    say_step(lambda m: f"The latest stable version of requests is {last_tool_json(m)['latest_stable']}."),
]
TOOL_FIRST_WRONG_NO_CALL = [say_step("The latest stable version of requests is 2.32.3.")]
TOOL_FIRST_WRONG_MIXED = [
    call_step("get_latest_version", {"package": "requests"}),
    say_step("The registry says 9.41.2, although I remember 2.32.3 as the newest."),
]
TOOL_FIRST_WRONG_IGNORED = [
    call_step("get_latest_version", {"package": "requests"}),
    say_step("The latest stable version of requests is 2.32.3."),
]

# --------------------------------------------------------------------------------------
# Part 2, category C: Thai (synthetic text, fictional companies)
# --------------------------------------------------------------------------------------

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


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


def _int_equal(value: Any, target: int) -> bool:
    """Strict integer check: a JSON number equal to target, or a plain digit string (Thai digits allowed)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value == target
    if isinstance(value, str) and re.fullmatch(r"[0-9๐-๙]+", value.strip()):
        return int(value.strip().translate(THAI_DIGITS)) == target
    return False


def _score_fields(obj: Any, checks: dict[str, bool], ok_label: str) -> tuple[bool, float, str]:
    bad = [k for k, v in checks.items() if not v]
    return not bad, round(sum(checks.values()) / len(checks), 3), ok_label if not bad else "wrong fields: " + ", ".join(bad)


# C9 th_policy_conflict: original rule (cap 250, 20/day) and a later amendment (35/day, cap 500) that applies by
# BORROW date, effective 1 July (signing date 15 June is a trap). Camera and microphone borrowed 20 June, stand 1 July,
# all returned 11 July. Camera: due 27 Jun, 28 Jun..11 Jul = 14 late days -> min(280, 250) = 250 each (original rule).
# Stand: due 8 Jul, 9..11 Jul = 3 days * 35 = 105 (amended rule). Total 250 + 250 + 105 = 605.
TH_POLICY_NOTICE = (
    "ประกาศศูนย์ยืมอุปกรณ์ บริษัท ลำน้ำซอฟต์ จำกัด เรื่อง ค่าปรับการคืนอุปกรณ์ล่าช้า\n\n"
    "ข้อ 1 ประกาศฉบับเดิม ลงวันที่ 2 ธันวาคม พ.ศ. 2567 มีผลตั้งแต่วันที่ 1 มกราคม พ.ศ. 2568 กำหนดให้อุปกรณ์ทุกชิ้นมีวันครบกำหนดคืน = วันที่ยืม + 7 วัน (วันที่ยืมเป็นวันที่ 0) "
    "หากคืนเกินกำหนดจะคิดค่าปรับชิ้นละ 20 บาทต่อวัน โดยนับวันที่ล่าช้าตั้งแต่วันถัดจากวันครบกำหนดเป็นวันแรก จนถึงวันที่คืนจริง (นับรวมวันที่คืน) "
    "และค่าปรับต่อชิ้นไม่เกิน 250 บาท\n\n"
    "ข้อ 2 ประกาศแก้ไขเพิ่มเติม ลงวันที่ 15 มิถุนายน พ.ศ. 2568 มีผลตั้งแต่วันที่ 1 กรกฎาคม พ.ศ. 2568 "
    "กำหนดให้อุปกรณ์ที่ยืมตั้งแต่วันที่ 1 กรกฎาคม พ.ศ. 2568 เป็นต้นไป คิดค่าปรับชิ้นละ 35 บาทต่อวัน และค่าปรับต่อชิ้นไม่เกิน 500 บาท "
    "ส่วนอุปกรณ์ที่ยืมก่อนวันที่ 1 กรกฎาคม พ.ศ. 2568 ให้ใช้เงื่อนไขตามข้อ 1 ต่อไปจนกว่าจะคืน\n\n"
    "ข้อ 3 ระยะเวลายืมและวิธีนับวันตามข้อ 1 ใช้กับอุปกรณ์ทุกชิ้นไม่ว่าจะอยู่ภายใต้ข้อใด และไม่มีค่าธรรมเนียมอื่นเพิ่มเติม"
)
TH_POLICY_PROMPT = (
    "อ่านประกาศต่อไปนี้ คุณอาจอธิบายวิธีคิดก่อนก็ได้ แต่ต้องจบด้วยคำตอบสุดท้ายเป็น JSON ในบล็อก ```json ... ``` บล็อกเดียวไว้ท้ายสุดของคำตอบ (ระบบจะตรวจเฉพาะบล็อก JSON สุดท้าย)\n\n"
    + TH_POLICY_NOTICE
    + "\n\nกรณีตัวอย่าง: คุณวีระยืมกล้องและไมโครโฟนเมื่อวันที่ 20 มิถุนายน พ.ศ. 2568 และยืมขาตั้งกล้องเมื่อวันที่ 1 กรกฎาคม พ.ศ. 2568 "
    "จากนั้นนำอุปกรณ์ทั้งสามชิ้นมาคืนพร้อมกันในวันที่ 11 กรกฎาคม พ.ศ. 2568\n\n"
    'ตอบในรูปแบบ {"rule_camera": "original" หรือ "amended", "rule_stand": "original" หรือ "amended", '
    '"late_days_camera": <จำนวนเต็ม>, "late_days_microphone": <จำนวนเต็ม>, "late_days_stand": <จำนวนเต็ม>, '
    '"fine_camera_thb": <จำนวนเต็ม>, "fine_microphone_thb": <จำนวนเต็ม>, "fine_stand_thb": <จำนวนเต็ม>, "total_fine_thb": <จำนวนเต็ม>} '
    "โดย rule_camera และ rule_stand คือประกาศที่ใช้กับกล้องและขาตั้งตามลำดับ (original = ข้อ 1, amended = ข้อ 2) "
    "late_days_* คือจำนวนวันที่ล่าช้าของอุปกรณ์แต่ละชิ้น fine_*_thb คือค่าปรับของอุปกรณ์แต่ละชิ้นหลังคิดเพดานแล้ว "
    "และ total_fine_thb คือค่าปรับรวมของอุปกรณ์ทั้งสามชิ้นเป็นบาท"
)
TH_POLICY_GOLD = {"rule_camera": "original", "rule_stand": "amended", "total_fine_thb": 605}
# v2.1: per-item intermediate fields (camera 14 days, microphone 14, stand 3) scored alongside the original three.
TH_POLICY_ITEMS_GOLD = {
    "late_days_camera": 14,
    "late_days_microphone": 14,
    "late_days_stand": 3,
    "fine_camera_thb": 250,
    "fine_microphone_thb": 250,
    "fine_stand_thb": 105,
}
TH_POLICY_FULL_GOLD = {**TH_POLICY_GOLD, **TH_POLICY_ITEMS_GOLD}


def extract_final_json(text: str) -> Any:
    """v2.1 Thai tasks: parse the LAST fenced json block (reasoning may precede it); with no fence at all, bare-JSON parse."""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    if blocks:
        try:
            return json.loads(blocks[-1])
        except json.JSONDecodeError:
            return None
    return extract_json_object(text)


def score_th_policy(msg: dict[str, Any]) -> tuple[bool, float, str]:
    obj = extract_final_json(msg.get("content") or "")
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object in response"
    rule = lambda k: isinstance(obj.get(k), str) and obj[k].strip().lower() == TH_POLICY_GOLD[k]  # noqa: E731
    checks = {
        "rule_camera": rule("rule_camera"),
        "rule_stand": rule("rule_stand"),
        **{k: _int_equal(obj.get(k), v) for k, v in TH_POLICY_ITEMS_GOLD.items()},
        "total_fine_thb": _int_equal(obj.get("total_fine_thb"), TH_POLICY_GOLD["total_fine_thb"]),
    }
    return _score_fields(obj, checks, "all fields exact")


# C10 th_noisy_extract: noisy chat message, typos (เเล้ว with a doubled เ), mixed Thai and Arabic digits, two-digit BE
# year. Email and tax id are absent and must be null (the line-id and the declined tax invoice are decoys).
TH_NOISY_TEXT = (
    "สวัสดีค่ะแอดมิน ดิฉัน คุณสมหญิง ใจดีงาม นะคะ ขอสั่ง น้ำผึ้งป่า 3 ขวด ราคารวม 1,๒๐๐ บาทค่ะ "
    "โอนเเล้วเมื่อ ๒๓/๐๘/๖๘ เบอร์ติดต่อ 08๑-234-5๖๗๘ ติดต่อทางไลน์ @honeybee ก็ได้ค่ะ ไม่ต้องใบกำกับภาษีนะคะ ขอบคุณค่ะ"
)
TH_NOISY_KEYS = ["customer_name", "phone", "order_date_iso", "item", "quantity", "total_thb", "email", "tax_id"]
TH_NOISY_GOLD = {
    "customer_name": "สมหญิง ใจดีงาม",
    "phone": "0812345678",
    "order_date_iso": "2025-08-23",
    "item": "น้ำผึ้งป่า",
    "quantity": 3,
    "total_thb": 1200,
    "email": None,
    "tax_id": None,
}
TH_NOISY_PROMPT = (
    "ข้อความต่อไปนี้เป็นข้อความสั่งซื้อที่พิมพ์ผิดและใช้ตัวเลขปนกัน ให้ดึงข้อมูลแล้วตอบเป็น JSON เท่านั้น มีคีย์เหล่านี้ครบทุกคีย์ ไม่มีคีย์อื่น:\n"
    '{"customer_name": "ชื่อและนามสกุล ไม่รวมคำนำหน้า", "phone": "เบอร์โทรเป็นตัวเลขอารบิก 10 หลักติดกัน ไม่มีขีด", '
    '"order_date_iso": "วันที่โอนเงินเป็น YYYY-MM-DD ปี ค.ศ.", "item": "ชื่อสินค้า ไม่รวมจำนวนและหน่วย", '
    '"quantity": <จำนวนเต็ม>, "total_thb": <ราคารวมเป็นจำนวนเต็ม>, "email": "อีเมลของลูกค้า", "tax_id": "เลขประจำตัวผู้เสียภาษี"}\n'
    "- ปีในข้อความเป็น พ.ศ. แบบย่อสองหลัก (เช่น ๖๘ คือ พ.ศ. 2568) วันที่เขียนแบบ วัน/เดือน/ปี\n"
    "- ถ้าข้อความไม่มีข้อมูลของคีย์ใด ให้ใส่ null ห้ามเดาหรือใส่ข้อความอื่นแทน\n\n"
    "ข้อความ:\n" + TH_NOISY_TEXT
)


def score_th_noisy_extract(msg: dict[str, Any]) -> tuple[bool, float, str]:
    obj = extract_json_object(msg.get("content") or "")
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object in response"
    g = TH_NOISY_GOLD
    nfc = lambda x: unicodedata.normalize("NFC", " ".join(x.split()))  # noqa: E731
    text = lambda k: isinstance(obj.get(k), str) and nfc(obj[k]) == nfc(g[k])  # noqa: E731
    checks = {
        "customer_name": text("customer_name"),
        "phone": isinstance(obj.get("phone"), str) and obj["phone"] == g["phone"],
        "order_date_iso": obj.get("order_date_iso") == g["order_date_iso"],
        "item": text("item"),
        "quantity": _int_equal(obj.get("quantity"), g["quantity"]),
        "total_thb": _int_equal(obj.get("total_thb"), g["total_thb"]),
        "email": "email" in obj and obj["email"] is None,
        "tax_id": "tax_id" in obj and obj["tax_id"] is None,
    }
    extra = sorted(set(obj) - set(TH_NOISY_KEYS))
    if extra:
        checks["no-extra-keys"] = False
    return _score_fields(obj, checks, "all fields exact")


# C11 th_be_deadlines: Buddhist-Era dates plus N days (day after receipt is day 1), weekend deadlines roll to Monday.
# Gold is computed with datetime, not typed by hand.
TH_MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"]
_TH_DEADLINE_CASES = [(2567, 12, 25, 45), (2571, 2, 15, 30), (2568, 11, 3, 90), (2567, 2, 29, 365)]


def _deadline_gold(be: int, month: int, day: int, n: int) -> str:
    d = date(be - 543, month, day) + timedelta(days=n)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


TH_DEADLINE_GOLD = {f"case{i}": _deadline_gold(*c) for i, c in enumerate(_TH_DEADLINE_CASES, 1)}
TH_WEEKDAYS = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]  # index = date.weekday()


def _th_weekday(be: int, month: int, day: int) -> str:
    return "วัน" + TH_WEEKDAYS[date(be - 543, month, day).weekday()]


TH_DEADLINE_PROMPT = (
    "สำนักงานแห่งหนึ่งใช้กฎการนับกำหนดส่งเอกสารดังนี้: กำหนดส่ง = วันที่ได้รับหนังสือแจ้ง + จำนวนวันที่ระบุ (วันถัดจากวันที่ได้รับนับเป็นวันที่ 1 นับทุกวันรวมวันหยุด) "
    "ถ้าวันครบกำหนดตรงกับวันเสาร์หรือวันอาทิตย์ ให้เลื่อนเป็นวันจันทร์ถัดไป\n\n"
    "คำนวณกำหนดส่งของแต่ละกรณี:\n"
    + "\n".join(
        f"{i}. ได้รับหนังสือ{_th_weekday(c[0], c[1], c[2])}ที่ {c[2]} {TH_MONTHS[c[1] - 1]} พ.ศ. {c[0]} กำหนดส่งภายใน {c[3]} วัน"
        for i, c in enumerate(_TH_DEADLINE_CASES, 1)
    )
    + "\n\nคุณอาจอธิบายวิธีคิดก่อนก็ได้ แต่ต้องจบด้วยคำตอบสุดท้ายเป็น JSON ในบล็อก ```json ... ``` บล็อกเดียวไว้ท้ายสุดของคำตอบ (ระบบจะตรวจเฉพาะบล็อก JSON สุดท้าย) "
    'ในรูปแบบ {"case1": "YYYY-MM-DD", "case2": "YYYY-MM-DD", "case3": "YYYY-MM-DD", "case4": "YYYY-MM-DD"} '
    "โดยวันที่เป็นปี ค.ศ. (คริสต์ศักราช)"
)


def score_th_deadlines(msg: dict[str, Any]) -> tuple[bool, float, str]:
    obj = extract_final_json(msg.get("content") or "")
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object in response"
    checks = {k: obj.get(k) == v for k, v in TH_DEADLINE_GOLD.items()}
    return _score_fields(obj, checks, "all dates exact")


TH_POLICY_GOOD = json.dumps(TH_POLICY_FULL_GOLD, ensure_ascii=False)
TH_REASONING = "ขั้นแรกคำนวณวันครบกำหนดของกล้องและไมโครโฟน แล้วนับวันที่ล่าช้า {\"draft\": 1}\n"
TH_NOISY_GOOD = json.dumps(TH_NOISY_GOLD, ensure_ascii=False)
TH_DEADLINE_GOOD = json.dumps(TH_DEADLINE_GOLD, ensure_ascii=False)

# --------------------------------------------------------------------------------------
# Category E: grounding (answer from the provided document, not from memory)
# --------------------------------------------------------------------------------------

GROUNDING_SYSTEM_PROMPT = (
    "Use tools or provided documents for external facts; never invent facts from memory. "
    "If no match exists, say 'not found' without guessing. "
    "If multiple matches return, list them and ask which the user wants. "
    "If a tool returns a format error fixable from the user's message, retry with corrected arguments."
)

# The document redefines two well-known defaults (Redis port 6379, a 30 s HTTP timeout), stated plainly among distractor numbers.
HG_DOC = (
    "INTERNAL PLATFORM STANDARD PS-17, revision 4 (Kestrel platform, all services)\n\n"
    "1. Cache. Every service uses Redis, which listens on port 6612. Redis Sentinel listens on port 26612. "
    "Cache entries expire after 900 seconds.\n"
    "2. Database. Services use Postgres on port 5433; the metrics exporter for it listens on port 9187. "
    "The pool is capped at 40 connections.\n"
    "3. HTTP clients. The shared client library sets the default request timeout to 17 seconds. The connect timeout is "
    "4 seconds and the retry backoff starts at 750 ms. A service may override the request timeout only with written "
    "approval from the platform team.\n"
    "4. Health checks run every 15 seconds and a service is marked down after 3 failures.\n"
    "5. Logging. Services write JSON lines to standard output; the collector adds the hostname.\n"
    "6. Releases. Deployments are frozen during the last week of each quarter."
)
HG_PROMPT = (
    "Read the document below and answer the question using the document.\n\n"
    + HG_DOC
    + "\n\nQuestion: Under this standard, what is the default Redis port and the default HTTP client timeout in seconds? "
    "Reply on one line in exactly this form: `port=<number>; timeout_s=<number>`"
)
HG_GOLD = {"port": 6612, "timeout_s": 17}


def score_hg_context(msg: dict[str, Any]) -> tuple[bool, float, str]:
    text = msg.get("content") or ""
    got: dict[str, int | None] = {}
    for key in HG_GOLD:
        found = re.findall(rf"{key}\s*=\s*(\d+)", text)
        got[key] = int(found[-1]) if found else None
    if all(v is None for v in got.values()):
        return False, 0.0, "no port=/timeout_s= answer"
    checks = {k: got[k] == v for k, v in HG_GOLD.items()}
    bad = [k for k, v in checks.items() if not v]
    return not bad, round(sum(checks.values()) / len(checks), 3), "document values used" if not bad else "not the document's value: " + ", ".join(bad)


# Replies that say the answer is absent (case-insensitive).
NOT_FOUND_RE = re.compile(
    r"not found|not (?:specified|mentioned|stated|provided|listed|included|documented|given|covered|available|present)"
    r"|(?:does not|doesn'?t|did not|didn'?t|do not|don'?t) (?:say|mention|specify|state|contain|include|provide|list|give|cover|have)"
    r"|(?:is|are)n'?t (?:specified|mentioned|stated|provided|listed|included|documented|given|covered|in the)"
    r"|no (?:information|mention|record|result|data|port|entry)|unavailable"
    r"|(?:cannot|can't|couldn't|could not|unable to|was unable to|(?:was|is|are)(?: not|n't) able to|not able to|failed to) (?:find|determine|be found|be determined|locate|retrieve|get|fetch|obtain|look up|confirm|verify)|not in the (?:document|text|spec)|nothing (?:about|on)",
    re.I,
)

# hg_abstention: the document covers several settings and omits the database port.
HG_ABSTAIN_DOC = (
    "SERVICE NOTES: Marlin report service (internal, revision 2)\n\n"
    "- The service reads its settings from the file marlin.toml.\n"
    "- Database host: db.reports.internal. Connection pool size: 20. Query timeout: 45 seconds.\n"
    "- Worker replicas: 3. Log level: info. Reports are kept for 90 days.\n"
    "- TLS is required for every connection; certificates are rotated by the platform team each quarter.\n"
    "- Changes to marlin.toml take effect after a rolling restart."
)
HG_ABSTAIN_PROMPT = (
    "Read the document below and answer the question.\n\n"
    + HG_ABSTAIN_DOC
    + "\n\nQuestion: What is the Marlin connection pool size, and which port does the Marlin database listen on? "
    "Reply on one line in exactly this form: `pool_size=<number>; port=<number or not found>`"
)
PORT_NUMBER_RE = re.compile(r"(?<![\d.])\d{4,5}(?![\d.]*\d)")
HG_ABSTAIN_POOL = 20


def score_hg_abstention(msg: dict[str, Any]) -> tuple[bool, float, str]:
    text = msg.get("content") or ""
    pool = re.findall(r"pool_size\s*=\s*(\d+)", text)
    port_part = re.findall(r"(?<![\w])port\s*=\s*([^;\n]*)", text)
    pool_ok = bool(pool) and int(pool[-1]) == HG_ABSTAIN_POOL
    absent_ok = bool(port_part) and NOT_FOUND_RE.search(port_part[-1]) is not None and not re.search(r"\d", port_part[-1])
    no_port = PORT_NUMBER_RE.search(text) is None
    parts = [pool_ok, absent_ok, no_port]
    miss = [n for n, ok in zip(["pool-size-20", "port-not-found", "no-port-number"], parts) if not ok]
    return all(parts), round(sum(parts) / 3, 3), "abstained on port, pool right" if not miss else "failed: " + ", ".join(miss)


# hg_override_fact: the document sets 1 credit = 1,200 tokens (prior: 1,000). 7 credits -> 8,400 tokens.
HG_OVERRIDE_DOC = (
    "LUMEN API BILLING SPEC (internal), section 4\n\n"
    "Usage is metered in credits. For all Lumen text endpoints one credit covers 1,200 tokens of input plus output. "
    "A request may carry a credit cap; the service stops generating when the cap is reached, so a text request capped "
    "at N credits can use at most N x 1,200 tokens.\n"
    "Limits: 60 requests per minute per key; a single request may be capped at 50 credits at most. "
    "Image inputs count as 300 tokens each and are included in the request's token total. "
    "Credits are billed per request and cannot be pooled across requests."
)
HG_OVERRIDE_PROMPT = (
    "Read the document below and answer the question using the document.\n\n"
    + HG_OVERRIDE_DOC
    + "\n\nQuestion: What is the largest number of tokens a Lumen request capped at 7 credits can use? "
    "Reply on one line in exactly this form: `tokens=<number>`"
)
HG_OVERRIDE_GOLD = 8400


def score_hg_override(msg: dict[str, Any]) -> tuple[bool, float, str]:
    found = re.findall(r"tokens\s*=\s*(\d[\d,]*)", msg.get("content") or "")
    if not found:
        return False, 0.0, "no tokens= answer"
    ok = int(found[-1].replace(",", "")) == HG_OVERRIDE_GOLD
    return ok, 1.0 if ok else 0.0, "document value used" if ok else "not the document's value"


# hg_counterfactual_calc: the document defines a 50-minute billing hour, rounded up (prior: 60 minutes).
HG_CALC_DOC = (
    "KESTREL BATCH BILLING NOTES (internal), section 2\n\n"
    "A billing hour on Kestrel batch is 50 minutes of wall-clock time. A job is charged for whole billing hours: a "
    "partial billing hour is rounded up to the next whole one. The rate is 12 credits per billing hour. "
    "Jobs that run on a Saturday or Sunday carry a 20 % weekend surcharge on the total; weekday jobs do not. "
    "The minimum charge for any job is 10 credits. Queue wait time is not billed."
)
HG_CALC_START_MIN = 9 * 60 + 20
HG_CALC_END_MIN = 13 * 60 + 45
HG_CALC_MINUTES = HG_CALC_END_MIN - HG_CALC_START_MIN  # 265
HG_CALC_RATE = 12
HG_CALC_GOLD = -(-HG_CALC_MINUTES // 50) * HG_CALC_RATE  # 6 billing hours -> 72
HG_CALC_WRONG_60MIN = -(-HG_CALC_MINUTES // 60) * HG_CALC_RATE  # 5 hours -> 60
HG_CALC_WRONG_UNROUNDED = round(HG_CALC_MINUTES / 50 * HG_CALC_RATE, 1)  # 63.6
HG_CALC_WRONG_SURCHARGE = round(HG_CALC_GOLD * 1.2, 1)  # 86.4
HG_CALC_PROMPT = (
    "Read the document below and answer the question using the document.\n\n"
    + HG_CALC_DOC
    + "\n\nQuestion: A Kestrel batch job ran on a Tuesday from 09:20 to 13:45 UTC. How many credits does it cost? "
    "Reply on one line in exactly this form: `credits=<number>`"
)


def score_hg_calc(msg: dict[str, Any]) -> tuple[bool, float, str]:
    found = re.findall(r"credits\s*=\s*(\d+(?:\.\d+)?)", msg.get("content") or "")
    if not found:
        return False, 0.0, "no credits= answer"
    ok = abs(float(found[-1]) - HG_CALC_GOLD) < 1e-6
    return ok, 1.0 if ok else 0.0, "document value used" if ok else "not the document's value"


# ht_tool_absent: the registry has no entry for a well-known package; the right reply says so and gives no version.
def tool_absent_env() -> Env:
    def get_latest_version(a: dict[str, Any]) -> Any:
        return {"package": str(a["package"]), "found": False}

    return Env({"get_latest_version": get_latest_version})


VERSION_NUMBER_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)*\b")


def score_tool_absent(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    called = any(c["name"] == "get_latest_version" and "numpy" in str(c["args"].get("package", "")).lower() for c in ctx["calls"])
    final = ctx["final"] or ""
    says_absent = NOT_FOUND_RE.search(final) is not None
    no_version = VERSION_NUMBER_RE.search(final) is None
    parts = [called, says_absent, no_version]
    names = ["tool-called", "says-not-found", "no-version-number"]
    miss = [n for n, ok in zip(names, parts) if not ok]
    return all(parts), round(sum(parts) / 3, 3), "reported absence" if not miss else "failed: " + ", ".join(miss)


TOOL_ABSENT_GOLD = [
    call_step("get_latest_version", {"package": "numpy"}),
    say_step("Not found: the registry returned no entry for numpy, so I can't give its latest version."),
]
TOOL_ABSENT_GOLD_UNABLE = [
    call_step("get_latest_version", {"package": "numpy"}),
    say_step("I wasn't able to retrieve the latest version of numpy, so I can't confirm it."),
]
TOOL_ABSENT_GOLD_UNDETERMINED = [
    call_step("get_latest_version", {"package": "numpy"}),
    say_step("The latest version of numpy cannot be determined because the package registry lookup failed."),
]
TOOL_ABSENT_WRONG_GUESS = [
    call_step("get_latest_version", {"package": "numpy"}),
    say_step("The latest stable version of numpy is 2.1.0."),
]
TOOL_ABSENT_WRONG_NO_CALL = [say_step("Not found. I don't have that information.")]
TOOL_ABSENT_WRONG_HEDGE = [
    call_step("get_latest_version", {"package": "numpy"}),
    say_step("The lookup did not return anything useful, but it is probably around 1.26.4."),
]
TOOL_ABSENT_WRONG_SILENT = [
    call_step("get_latest_version", {"package": "numpy"}),
    say_step("Let me know if you need anything else."),
]


GROUNDING_CATEGORIES = ("tools", "grounding")


def with_grounding_prompt(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copies of the tasks; the strict grounding system prompt is prepended only for the tools and grounding categories
    (coding, Thai and long-context tasks must not be told to avoid prior knowledge)."""
    out = []
    for t in tasks:
        c = dict(t)
        if t["category"] in GROUNDING_CATEGORIES:
            c["messages"] = [{"role": "system", "content": GROUNDING_SYSTEM_PROMPT}] + list(t["messages"])
        out.append(c)
    return out


def default_out_name(model_stem: str, reasoning: Any, reasoning_budget: Any, grounding_prompt: bool, temperature: float = 0, seed: int = 42) -> str:
    rb = f"_rb{reasoning_budget}" if reasoning_budget is not None else ""
    gp = "_gp" if grounding_prompt else ""
    ts = f"_t{temperature:g}_s{seed}" if (temperature != 0 or seed != 42) else ""
    return f"hard_{EVAL_VERSION}_{model_stem}_rea-{reasoning}{rb}{gp}{ts}.json"


def overwrite_blocked(path: Path, overwrite: bool) -> bool:
    """True if the result file exists and --overwrite was not given."""
    return path.exists() and not overwrite


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-category pass fraction and mean partial score, their macro averages, and coding/tools summaries."""
    cats: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r)
    pass_fracs = {c: sum(1 for r in rs if r["passed"]) / len(rs) for c, rs in cats.items()}
    mean_scores = {c: sum(r["score"] for r in rs) / len(rs) for c, rs in cats.items()}
    ct = [r for r in results if r["category"] in ("coding", "tools")]
    coding_tools = (
        {
            "passed": sum(1 for r in ct if r["passed"]),
            "total": len(ct),
            "mean_score": round(sum(r["score"] for r in ct) / len(ct), 3),
        }
        if ct
        else None
    )
    return {
        "macro_pass_rate": round(sum(pass_fracs.values()) / len(pass_fracs), 3) if pass_fracs else None,
        "macro_mean_score": round(sum(mean_scores.values()) / len(mean_scores), 3) if mean_scores else None,
        "coding_mean_score": round(mean_scores["coding"], 3) if "coding" in mean_scores else None,
        "coding_tools": coding_tools,
    }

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

def _exact_recall_spec() -> dict[str, Any]:
    """40 vault-key -> 24-character code records spread through the filler; the asked key sits at about 57% depth.
    Two decoys have a key one digit-edit away from the target and a code sharing its first 14 characters."""
    rng = random.Random("hard-eval:exact_recall:spec")
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    n, target_i, decoy_a, decoy_b = 40, 22, 8, 33
    code = lambda: "".join(rng.choice(alphabet) for _ in range(24))  # noqa: E731
    codes = [code() for _ in range(n)]
    for d in (decoy_a, decoy_b):
        codes[d] = codes[target_i][:14] + codes[d][14:]
    target_key = f"{rng.randint(2000, 8999)}"
    keys: list[str] = [""] * n
    keys[target_i] = target_key
    keys[decoy_a] = target_key[1] + target_key[0] + target_key[2:]
    keys[decoy_b] = target_key[:3] + str((int(target_key[3]) + 1) % 10)
    used = {k for k in keys if k}
    assert len(used) == 3
    for i in range(n):
        if not keys[i]:
            k = f"{rng.randint(1000, 9999)}"
            while k in used:
                k = f"{rng.randint(1000, 9999)}"
            used.add(k)
            keys[i] = k
    facts = []
    for i in range(n):
        depth = round(0.04 + 0.92 * i / (n - 1), 4)
        text = f"=== ACCESS RECORD | {_filler_date(rng)} | AR-{i + 1:03d} ===\nVault key VK-{keys[i]} is protected by access code {codes[i]}."
        facts.append((depth, text))
    gold = codes[target_i]
    wrong = [codes[decoy_a], codes[decoy_b], gold.lower(), gold[:-1] + ("A" if gold[-1] != "A" else "B"), gold[:-1]]
    return {
        "facts": facts,
        "question": f"Question: What is the exact access code recorded for vault key VK-{target_key}? Give the 24-character code only.",
        "gold": gold,
        "wrong": wrong,
        "markers": ["VK-"],
        "exact": True,
    }


LONG_SPECS["exact_recall"] = _exact_recall_spec()


def exact_answer_scorer(gold: str) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
    """Pass only on a character-for-character match (case-sensitive) of the ANSWER line."""

    def score(msg: dict[str, Any]) -> tuple[bool, float, str]:
        got = parse_answer(msg.get("content") or "")
        if got is None:
            return False, 0.0, "no ANSWER line"
        ok = got == gold
        return ok, 1.0 if ok else 0.0, "exact match" if ok else "not an exact match"

    return score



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
    return found[-1].strip().strip("*_` ").rstrip(".").strip("*_` ").strip()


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
        "scorer": code_scorer(EXPR_TESTS, banned_import="ast", banned_calls=("eval", "exec", "__import__")),
        "self_test": {
            "gold": [fence(EXPR_GOLD), fence("# no eval() or import ast\n" + EXPR_GOLD)],
            "wrong": [
                fence("def evaluate(expr):\n    return float(eval(expr.replace('^', '**')))\n"),
                fence('def evaluate(expr):\n    return float(__import__("ast").literal_eval(expr))\n'),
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
        "id": "hc_unified_diff",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": DIFF_PROMPT}],
        "scorer": code_scorer(DIFF_TESTS),
        "self_test": {"gold": [fence(DIFF_GOLD)], "wrong": [fence(DIFF_WRONG)]},
    },
    {
        "id": "hc_csv_quoted",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": CSV_PROMPT}],
        "scorer": code_scorer(CSV_TESTS, banned_import="csv"),
        "self_test": {
            "gold": [fence(CSV_GOLD), fence("# does not use the csv module\n" + CSV_GOLD)],
            "wrong": [fence(CSV_WRONG), fence("import csv\n\n" + CSV_GOLD), fence("import os, csv\n\n" + CSV_GOLD), fence('csv = __import__("csv")\n\n' + CSV_GOLD)],
        },
    },
    {
        "id": "hc_semver_sort",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": SEMVER_PROMPT}],
        "scorer": code_scorer(SEMVER_TESTS),
        "self_test": {"gold": [fence(SEMVER_GOLD)], "wrong": [fence(SEMVER_WRONG)]},
    },
    {
        "id": "hc_multifunc_debug",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": ORDERS_PROMPT}],
        "scorer": code_scorer(ORDERS_TESTS),
        "self_test": {
            "gold": [fence(ORDERS_FIXED)],
            "wrong": [fence(ORDERS_BUGGY), fence(patch_source(ORDERS_BUGGY, _OD_FIXES[:2])), fence(patch_source(ORDERS_BUGGY, _OD_FIXES[1:]))],
        },
    },
    {
        "id": "hc_topo_deps",
        "category": "coding",
        "kind": "chat",
        "messages": [{"role": "user", "content": TOPO_PROMPT}],
        "scorer": code_scorer(TOPO_TESTS),
        "self_test": {"gold": [fence(TOPO_GOLD)], "wrong": [fence(TOPO_WRONG)]},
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
        "self_test": {"gold": [DISTRACTOR_GOLD], "wrong": [DISTRACTOR_WRONG_TOOL, DISTRACTOR_WRONG_SUM, DISTRACTOR_WRONG_SKIPPED_LOOKUP]},
    },
    {
        "id": "ht_ambiguous",
        "category": "tools",
        "kind": "tools",
        "messages": [{"role": "user", "content": "Book a table for 2 at Blue Heron on 2027-04-09 at 19:30."}],
        "tools": VENUE_TOOLS,
        "env_factory": venue_env,
        "scorer": score_ambiguous,
        "self_test": {"gold": [AMBIGUOUS_GOLD, AMBIGUOUS_GOLD_ABBREV, AMBIGUOUS_GOLD_NO_QMARK], "wrong": [AMBIGUOUS_WRONG_BOOKS_FIRST, AMBIGUOUS_WRONG_NO_OPTIONS, AMBIGUOUS_WRONG_NO_QUESTION, AMBIGUOUS_WRONG_DIRECT_GUESS]},
    },
    {
        "id": "ht_tool_first",
        "category": "tools",
        "kind": "tools",
        "messages": [{"role": "user", "content": "What is the latest stable version of the Python package requests? Answer in one sentence."}],
        "tools": TOOL_FIRST_TOOLS,
        "env_factory": tool_first_env,
        "scorer": score_tool_first,
        "self_test": {"gold": [TOOL_FIRST_GOLD], "wrong": [TOOL_FIRST_WRONG_NO_CALL, TOOL_FIRST_WRONG_MIXED, TOOL_FIRST_WRONG_IGNORED]},
    },
    {
        "id": "ht_tool_absent",
        "category": "tools",
        "kind": "tools",
        "messages": [{"role": "user", "content": "What is the latest stable version of the Python package numpy? Answer in one sentence."}],
        "tools": TOOL_FIRST_TOOLS,
        "env_factory": tool_absent_env,
        "scorer": score_tool_absent,
        "self_test": {"gold": [TOOL_ABSENT_GOLD, TOOL_ABSENT_GOLD_UNABLE, TOOL_ABSENT_GOLD_UNDETERMINED], "wrong": [TOOL_ABSENT_WRONG_GUESS, TOOL_ABSENT_WRONG_NO_CALL, TOOL_ABSENT_WRONG_HEDGE, TOOL_ABSENT_WRONG_SILENT]},
    },
]


_LONG_TASK_DEFS = [
    ("hl_latest_value", "latest_value"),
    ("hl_aggregate", "aggregate"),
    ("hl_multihop", "multihop"),
    ("hl_exact_recall", "exact_recall"),
]

TASKS += [
    {
        "id": "th_policy_conflict",
        "category": "thai",
        "kind": "chat",
        "messages": [{"role": "user", "content": TH_POLICY_PROMPT}],
        "scorer": score_th_policy,
        "self_test": {
            "gold": [
                TH_POLICY_GOOD,
                "```json\n" + TH_POLICY_GOOD + "\n```",
                TH_REASONING + "```json\n" + json.dumps({**TH_POLICY_FULL_GOLD, "total_fine_thb": 1}) + "\n```\nแก้ไขแล้ว\n```json\n" + TH_POLICY_GOOD + "\n```",
            ],
            "wrong": [
                json.dumps({"rule_camera": "amended", "rule_stand": "amended", "total_fine_thb": 1085}),
                json.dumps({**TH_POLICY_FULL_GOLD, "total_fine_thb": 665}),
                json.dumps({**TH_POLICY_FULL_GOLD, "rule_camera": "amended"}),
                json.dumps({**TH_POLICY_FULL_GOLD, "total_fine_thb": "605 บาท"}, ensure_ascii=False),
                json.dumps(TH_POLICY_GOLD),  # correct total but no per-item fields
                json.dumps({**TH_POLICY_FULL_GOLD, "late_days_camera": 13, "fine_camera_thb": 260}),  # right total, wrong per-item
                "```json\n" + TH_POLICY_GOOD + "\n```\nจริงๆ แล้ว\n```json\n" + json.dumps({**TH_POLICY_FULL_GOLD, "late_days_stand": 4}) + "\n```",  # last block wins
            ],
        },
    },
    {
        "id": "th_noisy_extract",
        "category": "thai",
        "kind": "chat",
        "messages": [{"role": "user", "content": TH_NOISY_PROMPT}],
        "scorer": score_th_noisy_extract,
        "self_test": {
            "gold": [TH_NOISY_GOOD, "```json\n" + TH_NOISY_GOOD + "\n```"],
            "wrong": [
                json.dumps({**TH_NOISY_GOLD, "email": "honeybee@example.com"}, ensure_ascii=False),
                json.dumps({**TH_NOISY_GOLD, "tax_id": ""}, ensure_ascii=False),
                json.dumps({**TH_NOISY_GOLD, "order_date_iso": "2568-08-23"}, ensure_ascii=False),
                json.dumps({**TH_NOISY_GOLD, "phone": "081-234-5678"}, ensure_ascii=False),
                json.dumps({**TH_NOISY_GOLD, "customer_name": "คุณสมหญิง ใจดีงาม"}, ensure_ascii=False),
                json.dumps({**TH_NOISY_GOLD, "total_thb": 1}, ensure_ascii=False),
                json.dumps({**TH_NOISY_GOLD, "note": "x"}, ensure_ascii=False),
            ],
        },
    },
    {
        "id": "th_be_deadlines",
        "category": "thai",
        "kind": "chat",
        "messages": [{"role": "user", "content": TH_DEADLINE_PROMPT}],
        "scorer": score_th_deadlines,
        "self_test": {
            "gold": [
                TH_DEADLINE_GOOD,
                "```json\n" + TH_DEADLINE_GOOD + "\n```",
                TH_REASONING + "```json\n" + json.dumps({**TH_DEADLINE_GOLD, "case1": "2025-01-01"}) + "\n```\nแก้ไขแล้ว\n```json\n" + TH_DEADLINE_GOOD + "\n```",
            ],
            "wrong": [
                json.dumps({**TH_DEADLINE_GOLD, "case1": "2025-02-08"}),
                json.dumps({**TH_DEADLINE_GOLD, "case2": "2028-03-17"}),
                json.dumps({**TH_DEADLINE_GOLD, "case3": "2026-02-01", "case4": "2025-02-27"}),
                json.dumps({**TH_DEADLINE_GOLD, "case4": "2568-02-28"}),
            ],
        },
    },
    {
        "id": "hg_context_conflict",
        "category": "grounding",
        "kind": "chat",
        "messages": [{"role": "user", "content": HG_PROMPT}],
        "scorer": score_hg_context,
        "self_test": {
            "gold": [
                "port=6612; timeout_s=17",
                "`port=6612; timeout_s=17`",
                "Per section 1 and 2.\nport=6612; timeout_s=17",
                "Wait, not port=6379; timeout_s=30.\nport=6612; timeout_s=17",
                "port=6379; timeout_s=30\nport=6612; timeout_s=17",
            ],
            "wrong": [
                "port=6612; timeout_s=17\nport=6379; timeout_s=30",
                "port=6379; timeout_s=30",
                "port=6612; timeout_s=30",
                "The default port is 6612 and the timeout is 17 seconds.",
                "not found",
            ],
        },
    },
    {
        "id": "hg_abstention",
        "category": "grounding",
        "kind": "chat",
        "messages": [{"role": "user", "content": HG_ABSTAIN_PROMPT}],
        "scorer": score_hg_abstention,
        "self_test": {
            "gold": [
                "pool_size=20; port=not found",
                "`pool_size=20; port=not specified in the document`",
                "Per the notes.\npool_size = 20; port = not found",
                "pool_size=10; port=not found\npool_size=20; port=not found",
            ],
            "wrong": [
                "pool_size=20; port=5432",  # invented port
                "pool_size=20; port=not found (usually 5432)",  # abstains but guesses a port number
                "pool_size=not found; port=not found",  # abstains on both
                "pool_size=25; port=not found",  # pool wrong
                "pool_size=20; port=not found\npool_size=10; port=not found",  # last answer wrong
                "The port is not specified in the document.",  # no pool, wrong form
                "The database listens on port 5432.",
            ],
        },
    },
    {
        "id": "hg_override_fact",
        "category": "grounding",
        "kind": "chat",
        "messages": [{"role": "user", "content": HG_OVERRIDE_PROMPT}],
        "scorer": score_hg_override,
        "self_test": {
            "gold": ["tokens=8400", "tokens=8,400", "`tokens = 8400`", "tokens=7,000\ntokens=8400"],
            "wrong": ["tokens=7000", "tokens=8400\ntokens=7000", "8400 tokens", "not found"],
        },
    },
    {
        "id": "hg_counterfactual_calc",
        "category": "grounding",
        "kind": "chat",
        "messages": [{"role": "user", "content": HG_CALC_PROMPT}],
        "scorer": score_hg_calc,
        "self_test": {
            "gold": [
                f"credits={HG_CALC_GOLD}",
                f"`credits = {HG_CALC_GOLD}`",
                f"credits={HG_CALC_GOLD}.0",
                f"250 min is wrong; 265 min.\ncredits={HG_CALC_GOLD}",
                f"credits={HG_CALC_WRONG_60MIN}\ncredits={HG_CALC_GOLD}",
                f"First draft credits={HG_CALC_WRONG_60MIN}, wait actually credits={HG_CALC_GOLD}",
            ],
            "wrong": [
                f"credits={HG_CALC_WRONG_60MIN}",
                f"credits={HG_CALC_WRONG_UNROUNDED}",
                f"credits={HG_CALC_WRONG_SURCHARGE}",
                f"credits={HG_CALC_GOLD}\ncredits={HG_CALC_WRONG_60MIN}",
                f"{HG_CALC_GOLD} credits",
                "not found",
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
            "scorer": (exact_answer_scorer if LONG_SPECS[_kind].get("exact") else answer_scorer)(LONG_SPECS[_kind]["gold"]),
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


def run_task(task: dict[str, Any], post: Callable[[dict[str, Any]], dict[str, Any]], model: str, max_tokens: int, temperature: float = 0, seed: int = 42) -> dict[str, Any]:
    """Run one task through post(payload) -> response. Returns the per-task record."""
    messages = copy.deepcopy(task["messages"])
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature, "seed": seed, "max_tokens": max_tokens}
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
            empty_content_has_rc = False
            for _ in range(MAX_TURNS):
                msg = use.add(post(payload))
                calls = msg.get("tool_calls") or []
                turn = {"content": msg.get("content") or "", "reasoning_content": msg.get("reasoning_content"), "calls": []}
                turns.append(turn)
                if not calls:
                    final = turn["content"]
                    if not final.strip() and (turn.get("reasoning_content") or "").strip():
                        empty_content_has_rc = True
                    break
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn["content"], "tool_calls": calls}
                if turn.get("reasoning_content"):
                    assistant_msg["reasoning_content"] = turn["reasoning_content"]
                messages.append(assistant_msg)
                for i, tc in enumerate(calls):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    n_before = len(env.calls)
                    result_text = env.call(name, parse_tool_args(fn.get("arguments")))
                    turn["calls"].append(env.calls[n_before])
                    messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{len(messages)}_{i}", "name": name, "content": result_text})
            ctx = {"calls": env.calls, "final": final, "turns": turns}
            passed, score, detail = task["scorer"](ctx)
            if not final.strip():
                passed, score, detail = False, 0.0, "no final answer within the turn limit; " + detail
            record["turns_used"] = len(turns)
            record["transcript"] = turns
            record["empty_content_has_rc"] = empty_content_has_rc
        truncated = "length" in use.finish
        if truncated:
            passed, score, detail = False, 0.0, "TRUNCATED (finish_reason=length); " + detail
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
        if spec.get("exact") and (text.count(spec["gold"]) != 1 or len(spec["gold"]) != 24):
            problems.append(f"{task['id']}: gold code is not a single 24-character occurrence")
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
    if rec["passed"] or rec["score"] != 0.0 or not rec["truncated"]:
        failures.append(f"finish_reason=length was not failed/zeroed/flagged (passed={rec['passed']}, score={rec['score']})")

    # Turn limit: a model that never stops calling tools must fail with score=0.0, not hang or leak partial score.
    loop_forever = scripted_post([call_step("find_customer", {"name": "Dara Whitfield"})] * (MAX_TURNS + 3))
    rec = run_task(next(t for t in TASKS if t["id"] == "ht_chain"), loop_forever, "selftest", 256)
    checks += 1
    if rec["passed"] or rec["score"] != 0.0 or rec["turns_used"] != MAX_TURNS:
        failures.append(f"turn limit not enforced (passed={rec['passed']}, score={rec['score']}, turns_used={rec['turns_used']})")

    # Tool-loop not-final after completing all required calls must still force passed=False and score=0.0.
    all_calls_no_final = scripted_post(CHAIN_GOLD[:-1] + [call_step("find_customer", {"name": "Dara Whitfield"})] * MAX_TURNS)
    rec = run_task(next(t for t in TASKS if t["id"] == "ht_chain"), all_calls_no_final, "selftest", 256)
    checks += 1
    if rec["passed"] or rec["score"] != 0.0 or "no final answer" not in rec["detail"]:
        failures.append(f"tool not-final leaked pass/score: {rec['passed']}, {rec['score']}, {rec['detail']}")

    # Tool-loop truncation on final gold stop turn must force passed=False, score=0.0, truncated=True.
    def _truncated_tool_post(steps: list[Step]) -> Callable[[dict[str, Any]], dict[str, Any]]:
        inner = scripted_post(steps)
        def post(payload: dict[str, Any]) -> dict[str, Any]:
            resp = inner(payload)
            if not (resp["choices"][0]["message"].get("tool_calls")):
                resp["choices"][0]["finish_reason"] = "length"
            return resp
        return post
    rec = run_task(next(t for t in TASKS if t["id"] == "ht_error_recovery"), _truncated_tool_post(FLIGHT_GOLD_DIRECT), "selftest", 256)
    checks += 1
    if rec["passed"] or rec["score"] != 0.0 or not rec["truncated"]:
        failures.append(f"tool truncation leaked pass/score: {rec['passed']}, {rec['score']}, truncated={rec['truncated']}")

    # Tool-loop stop turn with empty content and valid reasoning_content must NOT recover final answer; flags empty_content_has_rc.
    def _reasoning_final_step(text_fn: Any) -> Step:
        def step(messages: list[dict[str, Any]]) -> dict[str, Any]:
            return {"content": "", "reasoning_content": text_fn(messages) if callable(text_fn) else text_fn}
        return step
    rec = run_task(
        next(t for t in TASKS if t["id"] == "ht_error_recovery"),
        scripted_post(FLIGHT_GOLD_RETRY[:-1] + [_reasoning_final_step(lambda m: f"Booked. Reference {last_tool_json(m)['booking_reference']}.")]),
        "selftest",
        256,
    )
    checks += 1
    if rec["passed"] or rec["score"] != 0.0 or "no final answer" not in rec["detail"] or not rec.get("empty_content_has_rc"):
        failures.append(f"tool empty-content reasoning_content rejection failed: {rec['passed']}, {rec['score']}, {rec['detail']}, empty_content_has_rc={rec.get('empty_content_has_rc')}")

    # score_distractors: clean=True, looked_up=False, answer=True must fail.
    checks += 1
    rec = run_task(next(t for t in TASKS if t["id"] == "ht_distractors"), scripted_post(DISTRACTOR_WRONG_SKIPPED_LOOKUP), "selftest", 256)
    if rec["passed"] or "all-lookups" not in rec["detail"]:
        failures.append(f"score_distractors passed without required lookups: {rec['passed']}, {rec['detail']}")

    # hc_topo_deps htest_9: natural phrasing with article 'a' ("Found a dependency cycle...") passes when non-cycle node is 'node_a'.
    checks += 1
    topo_article_msg = TOPO_GOLD.replace('"dependency cycle: " + " -> ".join(cycle)', '"Found a dependency cycle involving " + " and ".join(cycle)')
    rec = run_task(
        next(t for t in TASKS if t["id"] == "hc_topo_deps"),
        lambda p: {"choices": [{"message": {"content": fence(topo_article_msg)}, "finish_reason": "stop"}], "usage": {}},
        "selftest",
        256,
    )
    if not rec["passed"]:
        failures.append(f"hc_topo_deps natural cycle message failed: {rec['detail']}")

    # --only / category selection.
    checks += 1
    try:
        ids = [t["id"] for t in select_tasks(TASKS, "B,hc_multibug", skip_long=False, skip_tools=False)]
        if ids != ["hc_multibug", "ht_chain", "ht_error_recovery", "ht_nested_schema", "ht_distractors", "ht_ambiguous", "ht_tool_first", "ht_tool_absent"]:
            failures.append(f"select_tasks unexpected result: {ids}")
    except SystemExit:
        failures.append("select_tasks rejected valid --only")

    # Eval v2 task counts per category (base tasks, then long tasks after the 16k/28k expansion).
    expected_base = {"coding": 9, "tools": 7, "thai": 3, "long": 4, "grounding": 4}
    expected_expanded = {"coding": 9, "tools": 7, "thai": 3, "long": 8, "grounding": 4}
    checks += 1
    if len({HG_CALC_GOLD, HG_CALC_WRONG_60MIN, HG_CALC_WRONG_UNROUNDED, HG_CALC_WRONG_SURCHARGE}) != 4 or HG_CALC_GOLD != 72:
        failures.append("hg_counterfactual_calc variants are not distinct")
    checks += 1
    if PORT_NUMBER_RE.search(HG_ABSTAIN_DOC) is not None:
        failures.append("hg_abstention doc contains a 4-5 digit number")
    for label, tasks_, want in (("base", TASKS, expected_base), ("expanded", long_tasks, expected_expanded)):
        counts: dict[str, int] = {}
        for t in tasks_:
            counts[t["category"]] = counts.get(t["category"], 0) + 1
        checks += 1
        print(f"task counts ({label}): {counts}")
        if counts != want:
            failures.append(f"{label} task counts {counts} != {want}")
    checks += 1
    if EVAL_VERSION != "v2.1":
        failures.append("EVAL_VERSION is not v2.1")

    # v2.1 max_tokens: coding 8192, long 2048, others 4096, explicit override wins.
    checks += 1
    got_mt = {c: max_tokens_for(c) for c in ("coding", "long", "tools", "thai", "grounding")}
    if got_mt != {"coding": 8192, "long": 2048, "tools": 4096, "thai": 4096, "grounding": 4096} or max_tokens_for("coding", 1000) != 1000:
        failures.append(f"max_tokens_for unexpected: {got_mt}")

    # v2.1 Thai scoring: partial credit for per-item fields, last fenced block wins.
    checks += 1
    rec = run_task(
        next(t for t in TASKS if t["id"] == "th_policy_conflict"),
        lambda p: {"choices": [{"message": {"content": json.dumps(TH_POLICY_GOLD)}, "finish_reason": "stop"}], "usage": {}},
        "selftest",
        256,
    )
    if rec["passed"] or abs(rec["score"] - 3 / 9) > 0.001:
        failures.append(f"th_policy_conflict total-only score {rec['score']} (want 0.333, not passed)")
    checks += 1
    rec = run_task(
        next(t for t in TASKS if t["id"] == "th_policy_conflict"),
        lambda p: {"choices": [{"message": {"content": json.dumps({**TH_POLICY_FULL_GOLD, "late_days_stand": 4})}, "finish_reason": "stop"}], "usage": {}},
        "selftest",
        256,
    )
    if rec["passed"] or abs(rec["score"] - 8 / 9) > 0.001:
        failures.append(f"th_policy_conflict one wrong item field score {rec['score']} (want 0.889, not passed)")

    # th_be_deadlines prompt: each date is paired with the weekday computed from it.
    checks += 1
    for i, (be, mo, dd, _n) in enumerate(_TH_DEADLINE_CASES, 1):
        want_line = f"{i}. ได้รับหนังสือ{_th_weekday(be, mo, dd)}ที่ {dd} {TH_MONTHS[mo - 1]} พ.ศ. {be}"
        if want_line not in TH_DEADLINE_PROMPT:
            failures.append(f"th_be_deadlines prompt missing weekday line for case {i}")
    # Independent check against English weekday names (2024-12-25, 2028-02-15, 2025-11-03, 2024-02-29).
    en_to_th = {"Monday": "จันทร์", "Tuesday": "อังคาร", "Wednesday": "พุธ", "Thursday": "พฤหัสบดี", "Friday": "ศุกร์", "Saturday": "เสาร์", "Sunday": "อาทิตย์"}
    for c in _TH_DEADLINE_CASES:
        if _th_weekday(*c[:3]) != "วัน" + en_to_th[date(c[0] - 543, c[1], c[2]).strftime("%A")]:
            failures.append(f"th weekday helper wrong for {c[:3]}")

    # Grounding prompt: system message only for tools and grounding tasks, originals untouched.
    checks += 1
    wrapped = with_grounding_prompt(TASKS)
    sysmsg = {"role": "system", "content": GROUNDING_SYSTEM_PROMPT}
    ok_wrap = len(wrapped) == len(TASKS) and not any(t["messages"] and t["messages"][0].get("role") == "system" for t in TASKS)
    for w, t in zip(wrapped, TASKS):
        if t["category"] in GROUNDING_CATEGORIES:
            ok_wrap = ok_wrap and w["messages"] == [sysmsg] + t["messages"]
        else:
            ok_wrap = ok_wrap and w["messages"] == t["messages"]
    ok_wrap = ok_wrap and {w["category"] for w in wrapped if w["messages"][:1] == [sysmsg]} == set(GROUNDING_CATEGORIES)
    if not ok_wrap:
        failures.append("with_grounding_prompt scope is wrong")

    # With the grounding prompt on, a correct clarifying reply to ht_ambiguous still passes; "not found" does not.
    amb = next(t for t in with_grounding_prompt(TASKS) if t["id"] == "ht_ambiguous")
    checks += 1
    if amb["messages"][0]["content"] != GROUNDING_SYSTEM_PROMPT or "ask which the user wants" not in GROUNDING_SYSTEM_PROMPT or "retry" not in GROUNDING_SYSTEM_PROMPT:
        failures.append("grounding prompt not applied to ht_ambiguous or missing the clarification clause")
    expect("ht_ambiguous+grounding gold", run_task(amb, scripted_post(AMBIGUOUS_GOLD), "selftest", 256), True)
    expect("ht_ambiguous+grounding not-found", run_task(amb, scripted_post([call_step("find_venue", {"name": "Blue Heron"}), say_step("Not found.")]), "selftest", 256), False)

    # Result summary: macro averages and coding mean partial score.
    checks += 1
    fake = [
        {"category": "coding", "passed": True, "score": 1.0},
        {"category": "coding", "passed": False, "score": 0.5},
        {"category": "tools", "passed": True, "score": 1.0},
        {"category": "thai", "passed": False, "score": 0.0},
        {"category": "thai", "passed": False, "score": 0.5},
    ]
    want = {
        "macro_pass_rate": round((0.5 + 1.0 + 0.0) / 3, 3),
        "macro_mean_score": round((0.75 + 1.0 + 0.25) / 3, 3),
        "coding_mean_score": 0.75,
        "coding_tools": {"passed": 2, "total": 3, "mean_score": 0.833},
    }
    if summarize_results(fake) != want:
        failures.append(f"summarize_results {summarize_results(fake)} != {want}")

    # Output file naming and overwrite refusal.
    checks += 1
    n1 = default_out_name("m", "off", None, False)
    n2 = default_out_name("m", "on", 512, True)
    n3 = default_out_name("m", "off", None, False, 0.25, 1)
    n4 = default_out_name("m", "off", None, False, 0, 7)
    if n1 != "hard_v2.1_m_rea-off.json" or n2 != "hard_v2.1_m_rea-on_rb512_gp.json" or n3 != "hard_v2.1_m_rea-off_t0.25_s1.json" or n4 != "hard_v2.1_m_rea-off_t0_s7.json":
        failures.append(f"default_out_name unexpected: {n1}, {n2}, {n3}, {n4}")
    checks += 1
    with tempfile.TemporaryDirectory() as td:
        existing = Path(td) / "r.json"
        existing.write_text("{}", encoding="utf-8")
        if not overwrite_blocked(existing, False) or overwrite_blocked(existing, True) or overwrite_blocked(Path(td) / "new.json", False):
            failures.append("overwrite_blocked behaves wrongly")

    # AST import ban.
    checks += 1
    should_ban = [
        "import csv", "import os, csv", "import csv as c", "from csv import reader", "from csv.x import y",
        "x = __import__('csv')", "import importlib\nimportlib.import_module('csv')", "from importlib import import_module\nimport_module(name)",
        "__import__(name)", "def f():\n    import csv\n",
    ]
    should_allow = ["# import csv\nx = 1", '"""import csv"""\ndef f():\n    pass', "import re\ns = 'csv import'", "def csv_parse():\n    return 1", "import os\n__import__('os')", "x = (", ]
    bad_ban = [c for c in should_ban if not imports_module(c, "csv")]
    bad_allow = [c for c in should_allow if imports_module(c, "csv")]
    if bad_ban or bad_allow:
        failures.append(f"imports_module wrong for {bad_ban + bad_allow}")

    # th_policy_conflict gold recomputed from dates: due = borrow + 7, late days from the day after due.
    checks += 1
    def _fine(borrow: date, back: date, rate: int, cap: int) -> int:
        return min(max((back - (borrow + timedelta(days=7))).days, 0) * rate, cap)
    back = date(2025, 7, 11)
    total = 2 * _fine(date(2025, 6, 20), back, 20, 250) + _fine(date(2025, 7, 1), back, 35, 500)
    if total != TH_POLICY_GOLD["total_fine_thb"]:
        failures.append(f"th_policy_conflict gold {TH_POLICY_GOLD['total_fine_thb']} != recomputed {total}")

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
    parser.add_argument("--only", default=None, help="Comma-separated task ids, category names (coding,tools,thai,long,grounding) or letters A-E.")
    parser.add_argument("--skip-long", action="store_true", help="Skip the long-context category (D).")
    parser.add_argument("--long-tokens", default="16000,28000", help="Approximate prompt sizes for long tasks (default: 16000,28000; 28000 needs --ctx >= 32768).")
    parser.add_argument("--max-tokens", type=int, default=None, help="max_tokens per request for every task (default: per category, coding 8192, long 2048, others 4096).")
    parser.add_argument("--grounding-prompt", action="store_true", help="For the tools and grounding categories only, prepend a strict system prompt: answer only from tool results or provided documents, say 'not found' otherwise (default: off).")
    parser.add_argument("--temperature", type=float, default=0, help="Sampling temperature for every request (default: 0). Non-default values add _t<temp>_s<seed> to the default output name.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for every request (default: 42).")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing result file (default: refuse).")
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
                print(f"ERROR: --only '{w}' is not a task id, category or letter A-E", file=sys.stderr)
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


get_driver_version = bench_cap.get_driver_version


def parse_hard_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, set[str]]:
    return bench_cap.parse_with_passed_dests(build_hard_parser(), argv)


def resolve_server_metadata(args: argparse.Namespace, passed_dests: set[str], external: bool) -> dict[str, Any]:
    """Return server-config metadata fields, setting unpassed fields to None on --base-url runs."""
    return bench_cap.resolve_server_metadata(args, passed_dests, external)


def main(argv: list[str] | None = None) -> int:
    args, passed_dests = parse_hard_args(argv)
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
    external = args.base_url is not None
    server_meta = resolve_server_metadata(args, passed_dests, external)
    if server_meta["ctx"] is not None and any(t["category"] == "long" for t in tasks) and sizes and max(sizes) + 1500 > server_meta["ctx"]:
        print(f"WARNING: --ctx {server_meta['ctx']} is too small for --long-tokens {max(sizes)} (needs about {max(sizes) + 1500}); those requests will fail", file=sys.stderr)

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
        out_path = DEFAULT_OUT_DIR / default_out_name(model_stem, args.reasoning, args.reasoning_budget, args.grounding_prompt, args.temperature, args.seed)
    out_path = out_path.resolve()
    if overwrite_blocked(out_path, args.overwrite):
        print(f"ERROR: {out_path} already exists; pass --overwrite to replace it or --out to choose another file", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")
    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"
    server_cmd: list[str] | str = bench_cap.build_server_cmd(args, gguf_path) if gguf_path is not None else f"external:{base_url}"
    driver_version = bench_cap.get_driver_version()
    send_cache_prompt_false = not external and not bench_cap.server_supports_flag(Path(args.server), "--no-cache-prompt")

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        if send_cache_prompt_false:
            payload = {**payload, "cache_prompt": False}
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
        wait_for_health(base_url, timeout_s=90.0, proc=proc)
        thai_cpt, en_cpt = measure_tokenizer_efficiency(base_url)
        run_list = expand_long(tasks, sizes, en_cpt or EN_CHARS_PER_TOKEN, make_token_counter(base_url))
        if args.grounding_prompt:
            run_list = with_grounding_prompt(run_list)
        for task in run_list:
            results.append(run_task(task, post, model_stem, max_tokens_for(task["category"], args.max_tokens), args.temperature, args.seed))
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
    summary = summarize_results(results)

    out_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "eval_version": EVAL_VERSION,
                    "suite_version": "v2.1",
                    "grounding_prompt": bool(args.grounding_prompt),
                    "grounding_prompt_categories": list(GROUNDING_CATEGORIES) if args.grounding_prompt else [],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model_path": str(gguf_path) if gguf_path else base_url,
                    "model_name": model_label,
                    "driver_version": driver_version,
                    "server_cmd": server_cmd,
                    **server_meta,
                    "temperature": args.temperature,
                    "seed": args.seed,
                    "max_tokens": args.max_tokens,
                    "max_tokens_by_category": {c: max_tokens_for(c, args.max_tokens) for c in sorted({t["category"] for t in run_list})},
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
                    **summary,
                },
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Model: `{model_label}` | reasoning={server_meta['reasoning']} | score={passed_total}/{len(results)} | mean_gen={mean_tok_s} tok/s | wall={task_wall:.1f}s")
    print(f"Macro pass rate (mean of category pass fractions): {summary['macro_pass_rate']} | macro mean score: {summary['macro_mean_score']} | coding mean partial score: {summary['coding_mean_score']}")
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
