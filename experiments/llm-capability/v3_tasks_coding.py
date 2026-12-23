#!/usr/bin/env python3
"""v3 single-shot coding tasks for bench_v3 (stdlib + Node only, synthetic content).

Exports TASKS: six coding tasks with self-contained prompts, hidden-test scorers and
self_test gold/wrong responses. Run `python v3_tasks_coding.py` for the self-test.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from bench_cap import _strip_think_outside_fences, extract_python_code
from bench_hard import code_scorer, fence, patch_source, run_hidden_tests


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def fence_ts(code: str) -> str:
    return "Here is the code:\n\n```typescript\n" + code + "```\n"


def _node_version() -> tuple[int, int] | None:
    node = shutil.which("node")
    if not node:
        return None
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=5, check=False).stdout.strip()
    except Exception:
        return None
    m = re.match(r"v?(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def extract_ts_code(text: str, required_symbol: str | None = None) -> str:
    """Extract TypeScript/JavaScript code from fenced blocks, preferring ts/typescript fences."""
    cleaned = _strip_think_outside_fences(text)
    patterns = (
        (r"```(?:typescript|ts|mts)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE),
        (r"```(?:javascript|js|mjs)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE),
        (r"```(?:[a-zA-Z0-9_-]*)\s*\n(.*?)```", re.DOTALL),
        (r"```(?:typescript|ts|mts)\s*\n(.*)\Z", re.DOTALL | re.IGNORECASE),
        (r"```(?:[a-zA-Z0-9_-]*)\s*\n(.*)\Z", re.DOTALL),
    )
    for pattern, flags in patterns:
        matches = [m.strip() for m in re.findall(pattern, cleaned, flags=flags) if m.strip()]
        if not matches:
            continue
        if required_symbol:
            with_sym = [m for m in matches if required_symbol in m]
            if with_sym:
                return with_sym[-1]
        return matches[-1]
    return cleaned.strip()


def run_ts_tests(code: str, test_js: str) -> tuple[bool, float, str]:
    """Run erasable TypeScript code + appended JS tests with Node's native type stripping.

    Node 22.6-22.x needs --experimental-strip-types; Node >=23.6 strips by default.
    Older Node falls back to tsx when installed. Returns (passed, fraction, detail).
    """
    node = shutil.which("node")
    if node is None:
        return False, 0.0, "node not found on PATH"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        path = Path(td) / "candidate.mts"
        path.write_text(code + "\n\n" + test_js + "\n", encoding="utf-8")

        def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            try:
                return subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False, cwd=td)
            except subprocess.TimeoutExpired:
                return subprocess.CompletedProcess(cmd, 124, "", "timeout")
            except OSError as exc:
                return subprocess.CompletedProcess(cmd, 127, "", f"{type(exc).__name__}: {exc}")

        ver = _node_version() or (0, 0)
        attempts: list[list[str]] = []
        if ver >= (23, 6):
            attempts.append([node, str(path)])
        elif ver >= (22, 6):
            attempts.append([node, "--experimental-strip-types", str(path)])
        else:
            attempts.append([node, str(path)])
            attempts.append([node, "--experimental-strip-types", str(path)])
        tsx = shutil.which("tsx")
        if tsx:
            if os.name == "nt" and Path(tsx).suffix.lower() in (".cmd", ".bat"):
                attempts.append(["cmd", "/c", tsx, str(path)])
            else:
                attempts.append([tsx, str(path)])

        proc: subprocess.CompletedProcess[str] | None = None
        raw = ""
        for cmd in attempts:
            proc = run(cmd)
            raw = (proc.stderr or "") + "\n" + (proc.stdout or "")
            ran = "TS_RESULT" in (proc.stdout or "") or "TS_TESTS_PASSED" in (proc.stdout or "")
            if ran:
                break
            # Only try another runner when this one could not execute the TypeScript at all.
            if not re.search(r"Unknown file extension|strip-types|ERR_UNKNOWN_FILE_EXTENSION|SyntaxError", raw, re.I):
                break
        assert proc is not None
        m = re.search(r"TS_RESULT\s+(\d+)\s+(\d+)", proc.stdout or "")
        if proc.returncode == 0 and "TS_TESTS_PASSED" in (proc.stdout or ""):
            return True, 1.0, "all hidden tests passed"
        if m:
            total, failed = int(m.group(1)), int(m.group(2))
            return False, round((total - failed) / total, 3) if total else 0.0, f"{total - failed}/{total} hidden tests passed"
        tail = [ln for ln in raw.strip().splitlines() if ln.strip()]
        return False, 0.0, f"ts code did not run: {(tail[-1] if tail else 'failed')[:120]}"


# ======================================================================================
# 1. vc_regex_escape -- glob-to-regex compiler + linear-time matcher
# ======================================================================================

GLOB_BUGGY = r'''"""Glob to regex compiler and path matcher (buggy starter)."""
import re


def glob_to_regex(pattern: str) -> str:
    out = ["^"]
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "*":
            out.append(".*")
            i += 1
        elif ch == "?":
            out.append(".")
            i += 1
        elif ch == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                out.append(r"\[")
                i += 1
            else:
                inner = pattern[i + 1:j]
                if inner.startswith("!"):
                    out.append("[^" + inner[1:] + "]")
                else:
                    out.append("[" + inner + "]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    return "".join(out)


def match_path(pattern: str, path: str) -> bool:
    return re.fullmatch(glob_to_regex(pattern), path) is not None
'''

GLOB_GOLD = r'''"""Glob to regex compiler and linear-time path matcher."""
import re


def _parse_class(seg: str, i: int):
    """Parse a glob character class starting at seg[i] == '['.

    Returns ((negated, items), next_index) or (None, i) if it is not a closed class.
    A ']' immediately after '[' or '[!' is a literal member of the class.
    """
    n = len(seg)
    j = i + 1
    neg = j < n and seg[j] == "!"
    if neg:
        j += 1
    items = []
    if j < n and seg[j] == "]":
        items.append(("char", "]"))
        j += 1
    closed = False
    while j < n:
        ch = seg[j]
        if ch == "\\" and j + 1 < n:
            items.append(("char", seg[j + 1]))
            j += 2
            continue
        if ch == "]":
            closed = True
            j += 1
            break
        if j + 2 < n and seg[j + 1] == "-" and seg[j + 2] != "]":
            items.append(("range", ch, seg[j + 2]))
            j += 3
            continue
        items.append(("char", ch))
        j += 1
    if not closed or not items:
        return None, i
    return (neg, items), j


def _tokenize_segment(seg: str):
    tokens = []
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        if ch == "\\":
            if i + 1 < n:
                tokens.append(("lit", seg[i + 1]))
                i += 2
            else:
                tokens.append(("lit", "\\"))
                i += 1
        elif ch == "*":
            tokens.append(("star", None))
            i += 1
        elif ch == "?":
            tokens.append(("one", None))
            i += 1
        elif ch == "[":
            spec, ni = _parse_class(seg, i)
            if spec is None:
                tokens.append(("lit", "["))
                i += 1
            else:
                tokens.append(("class", spec))
                i = ni
        else:
            tokens.append(("lit", ch))
            i += 1
    return tokens


def _escape_class_char(ch: str) -> str:
    if ch in "\\]^-[":
        return "\\" + ch
    return ch


def _class_regex(spec) -> str:
    neg, items = spec
    body = []
    for item in items:
        if item[0] == "char":
            body.append(_escape_class_char(item[1]))
        else:
            body.append(_escape_class_char(item[1]) + "-" + _escape_class_char(item[2]))
    # A path separator never belongs to a character class, positive or negated.
    return "(?!/)" + ("[^" if neg else "[") + "".join(body) + "]"


def _translate_segment(seg: str) -> str:
    out = []
    for tok in _tokenize_segment(seg):
        kind = tok[0]
        if kind == "lit":
            out.append(re.escape(tok[1]))
        elif kind == "star":
            out.append("[^/]*")
        elif kind == "one":
            out.append("[^/]")
        else:
            out.append(_class_regex(tok[1]))
    return "".join(out)


def _split_segments(pattern: str):
    """Split on unescaped '/', keeping escapes intact inside each segment."""
    segs = []
    cur = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            if i + 1 < len(pattern):
                cur.append(pattern[i:i + 2])
                i += 2
            else:
                cur.append("\\")
                i += 1
        elif ch == "/":
            segs.append("".join(cur))
            cur = []
            i += 1
        else:
            cur.append(ch)
            i += 1
    segs.append("".join(cur))
    return segs


def glob_to_regex(pattern: str) -> str:
    segs = _split_segments(pattern)
    n = len(segs)
    parts = []
    i = 0
    while i < n:
        seg = segs[i]
        if seg == "**":
            if n == 1:
                parts.append(".*")
                i += 1
            elif i == 0:
                parts.append("(?:[^/]+/)*")
                i += 1
            elif i == n - 1:
                parts.append("(?:/.*)?")
                i += 1
            else:
                parts.append("(?:/[^/]+)*")
                i += 1
                if i < n:
                    parts.append("/" + _translate_segment(segs[i]))
                    i += 1
        else:
            piece = _translate_segment(seg)
            if i == 0:
                parts.append(piece)
            elif i == 1 and segs[0] == "**":
                parts.append(piece)
            else:
                parts.append("/" + piece)
            i += 1
    return "\\A" + "".join(parts) + "\\Z"


def _class_matches(spec, ch: str) -> bool:
    neg, items = spec
    hit = False
    for item in items:
        if item[0] == "char":
            if ch == item[1]:
                hit = True
                break
        elif item[1] <= ch <= item[2]:
            hit = True
            break
    return (not hit) if neg else hit


def _match_tokens(tokens, text: str) -> bool:
    dp = [False] * (len(text) + 1)
    dp[0] = True
    for tok in tokens:
        kind = tok[0]
        if kind == "star":
            new = [False] * (len(text) + 1)
            seen = False
            for j in range(len(text) + 1):
                if dp[j]:
                    seen = True
                new[j] = seen
            dp = new
            continue
        new = [False] * (len(text) + 1)
        for j in range(len(text)):
            if not dp[j]:
                continue
            if kind == "one":
                ok = True
            elif kind == "lit":
                ok = text[j] == tok[1]
            else:
                ok = _class_matches(tok[1], text[j])
            if ok:
                new[j + 1] = True
        dp = new
    return dp[len(text)]


def match_path(pattern: str, path: str) -> bool:
    psegs = _split_segments(pattern)
    tsegs = path.split("/")
    m, n = len(psegs), len(tsegs)
    dp = [[False] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = True
    for i in range(1, m + 1):
        seg = psegs[i - 1]
        if seg == "**":
            for j in range(n + 1):
                if dp[i - 1][j]:
                    dp[i][j] = True
                elif j > 0 and dp[i][j - 1]:
                    dp[i][j] = True
        else:
            tokens = _tokenize_segment(seg)
            for j in range(1, n + 1):
                if dp[i - 1][j - 1] and _match_tokens(tokens, tsegs[j - 1]):
                    dp[i][j] = True
    return dp[m][n]
'''

GLOB_TESTS = r'''
import re
import time


def htest_1():
    assert match_path(r"file\*.txt", "file*.txt")
    assert not match_path(r"file\*.txt", "fileA.txt")
    assert match_path(r"a\?b", "a?b") and not match_path(r"a\?b", "axb")
    assert match_path(r"a\[b\]", "a[b]") and not match_path(r"a\[b\]", "ab")
    assert match_path(r"a\\b", "a\\b") and not match_path(r"a\\b", "ab")


def htest_2():
    assert match_path("src/*.py", "src/a.py")
    assert not match_path("src/*.py", "src/a/b.py")
    assert match_path("src/?.py", "src/a.py")
    assert not match_path("src/?.py", "src/ab.py")
    assert not match_path("src/?.py", "src//.py")


def htest_3():
    assert match_path("v[0-9].txt", "v7.txt")
    assert not match_path("v[0-9].txt", "va.txt")
    assert match_path("v[!0-9].txt", "va.txt")
    assert not match_path("v[!0-9].txt", "v7.txt")
    assert match_path("f[]a].txt", "f].txt")
    assert match_path("f[]a].txt", "fa.txt")
    assert re.fullmatch(glob_to_regex("x[!a-z]y"), "x/y") is None
    assert re.fullmatch(glob_to_regex("x[a-z]y"), "x/y") is None


def htest_4():
    assert match_path("a/**/b", "a/b")
    assert match_path("a/**/b", "a/x/b")
    assert match_path("a/**/b", "a/x/y/b")
    assert not match_path("a/**/b", "a/xb")
    assert match_path("src/**/*.py", "src/a.py")
    assert match_path("src/**/*.py", "src/x/y/a.py")
    assert match_path("**/x", "x") and match_path("**/x", "a/b/x")
    assert match_path("a/**", "a") and match_path("a/**", "a/b/c")


def htest_5():
    assert not match_path("a.c", "abc")
    assert not match_path("src/*.py", "x/src/a.py")
    assert match_path("src/*.py", "src/a.py")
    assert not match_path("a/b", "a/b/c")


def htest_6():
    # Many stars followed by literals must not blow up (ReDoS guard).
    pat = "*a" * 6 + "b"
    path = "a" * 28
    t0 = time.monotonic()
    assert not match_path(pat, path)
    assert time.monotonic() - t0 < 0.2
'''

GLOB_PROMPT = (
    "Fix the bugs in this Python module. Keep the public API `glob_to_regex(pattern: str) -> str` and "
    "`match_path(pattern: str, path: str) -> bool`. Return the complete fixed module in one fenced code block.\n\n"
    "Semantics:\n"
    "- A backslash escapes the next character, making it literal: `\\*`, `\\?`, `\\[`, `\\]`, `\\\\`.\n"
    "- `/` separates path segments. A single `*` matches any sequence (including empty) of non-`/` characters "
    "inside one segment; `?` matches one non-`/` character. Neither crosses `/`.\n"
    "- A whole segment consisting of `**` matches zero or more segments: leading `**/x`, middle `a/**/b`, "
    "and trailing `a/**`.\n"
    "- `[a-z]` is a character class; `[!a-z]` is a negated class. A `]` immediately after `[` or `[!` is a "
    "literal member of the class (e.g. `[]a]`, `[!]]`). A class never matches `/`. An unclosed `[` is literal.\n"
    "- Matching is anchored to the full path. `match_path` must run in safe polynomial/linear time with no "
    "catastrophic regex backtracking. Keep `glob_to_regex` producing an anchored regex for the same language.\n\n"
    "Buggy starter:\n```python\n" + GLOB_BUGGY + "```\n"
)

_GLOB_PARTIAL = patch_source(
    GLOB_BUGGY,
    [
        ('        if ch == "*":\n            out.append(".*")\n', '        if ch == "*":\n            out.append("[^/]*")\n'),
    ],
)


# ======================================================================================
# TASKS table (filled after all task definitions at the bottom)
# ======================================================================================


# ======================================================================================
# 2. vc_sql_ledger -- SQLite reconciliation + atomic credit transfer
# ======================================================================================

SQL_SCHEMA = '''CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    total_cents INTEGER NOT NULL
);
CREATE TABLE order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    sku TEXT NOT NULL,
    qty INTEGER NOT NULL,
    price_cents INTEGER NOT NULL
);
CREATE TABLE payments (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    order_id INTEGER,
    amount_cents INTEGER NOT NULL,
    paid_at TEXT NOT NULL
);
CREATE TABLE customer_credits (
    customer_id INTEGER PRIMARY KEY,
    balance_cents INTEGER NOT NULL DEFAULT 0
);
'''

SQL_BUGGY = r'''"""Customer reconciliation and credit transfer (buggy starter)."""
import sqlite3


def reconcile_customers(conn, start_date, end_date):
    end_ts = end_date + "T23:59:59Z"
    rows = conn.execute(
        """
        SELECT c.id, c.name,
               COUNT(DISTINCT o.id) AS order_count,
               COALESCE(SUM(oi.qty * oi.price_cents), 0) AS order_total_cents,
               COALESCE(SUM(p.amount_cents), 0) AS paid_cents
        FROM customers c
        JOIN orders o ON o.customer_id = c.id
        JOIN order_items oi ON oi.order_id = o.id
        JOIN payments p ON p.customer_id = c.id
        WHERE o.created_at >= ? AND o.created_at <= ?
          AND p.paid_at >= ? AND p.paid_at <= ?
        GROUP BY c.id, c.name
        ORDER BY c.id
        """,
        (start_date, end_ts, start_date, end_ts),
    ).fetchall()
    return [
        {
            "customer_id": r[0],
            "name": r[1],
            "order_count": r[2],
            "order_total_cents": r[3],
            "paid_cents": r[4],
            "balance_cents": r[4] - r[3],
        }
        for r in rows
    ]


def transfer_credit(conn, from_id, to_id, amount):
    conn.execute(
        "UPDATE customer_credits SET balance_cents = balance_cents - ? WHERE customer_id = ?",
        (amount, from_id),
    )
    src = conn.execute(
        "SELECT balance_cents FROM customer_credits WHERE customer_id = ?", (from_id,)
    ).fetchone()
    if src is None:
        raise ValueError("unknown customer")
    if src[0] < 0:
        raise ValueError("insufficient balance")
    dst = conn.execute(
        "SELECT balance_cents FROM customer_credits WHERE customer_id = ?", (to_id,)
    ).fetchone()
    if dst is None:
        raise ValueError("unknown customer")
    conn.execute(
        "UPDATE customer_credits SET balance_cents = balance_cents + ? WHERE customer_id = ?",
        (amount, to_id),
    )
    conn.commit()
    return src[0], dst[0] + amount
'''

SQL_GOLD = r'''"""Customer reconciliation and atomic credit transfer."""
import sqlite3


def reconcile_customers(conn, start_date, end_date):
    start_ts = start_date + "T00:00:00Z"
    end_ts = end_date + "T00:00:00Z"
    rows = conn.execute(
        """
        WITH order_counts AS (
            SELECT customer_id, COUNT(*) AS order_count
            FROM orders
            WHERE created_at >= ? AND created_at < ?
            GROUP BY customer_id
        ),
        order_totals AS (
            SELECT o.customer_id AS customer_id,
                   COALESCE(SUM(oi.qty * oi.price_cents), 0) AS order_total_cents
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            WHERE o.created_at >= ? AND o.created_at < ?
            GROUP BY o.customer_id
        ),
        paid AS (
            SELECT customer_id, COALESCE(SUM(amount_cents), 0) AS paid_cents
            FROM payments
            WHERE paid_at >= ? AND paid_at < ?
            GROUP BY customer_id
        )
        SELECT c.id AS customer_id,
               c.name AS name,
               COALESCE(oc.order_count, 0) AS order_count,
               COALESCE(ot.order_total_cents, 0) AS order_total_cents,
               COALESCE(pd.paid_cents, 0) AS paid_cents,
               COALESCE(pd.paid_cents, 0) - COALESCE(ot.order_total_cents, 0) AS balance_cents
        FROM customers c
        LEFT JOIN order_counts oc ON oc.customer_id = c.id
        LEFT JOIN order_totals ot ON ot.customer_id = c.id
        LEFT JOIN paid pd ON pd.customer_id = c.id
        ORDER BY c.id
        """,
        (start_ts, end_ts, start_ts, end_ts, start_ts, end_ts),
    ).fetchall()
    return [
        {
            "customer_id": r[0],
            "name": r[1],
            "order_count": r[2],
            "order_total_cents": r[3],
            "paid_cents": r[4],
            "balance_cents": r[5],
        }
        for r in rows
    ]


def transfer_credit(conn, from_id, to_id, amount):
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        raise ValueError("amount must be a positive integer")
    if from_id == to_id:
        raise ValueError("from_id and to_id must differ")
    conn.execute("SAVEPOINT transfer_credit")
    try:
        src = conn.execute(
            "SELECT balance_cents FROM customer_credits WHERE customer_id = ?", (from_id,)
        ).fetchone()
        dst = conn.execute(
            "SELECT balance_cents FROM customer_credits WHERE customer_id = ?", (to_id,)
        ).fetchone()
        if src is None or dst is None:
            raise ValueError("unknown customer")
        if src[0] < amount:
            raise ValueError("insufficient balance")
        conn.execute(
            "UPDATE customer_credits SET balance_cents = balance_cents - ? WHERE customer_id = ?",
            (amount, from_id),
        )
        conn.execute(
            "UPDATE customer_credits SET balance_cents = balance_cents + ? WHERE customer_id = ?",
            (amount, to_id),
        )
        conn.execute("RELEASE SAVEPOINT transfer_credit")
        return src[0] - amount, dst[0] + amount
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT transfer_credit")
        conn.execute("RELEASE SAVEPOINT transfer_credit")
        raise
'''

SQL_TESTS = r'''
import sqlite3

SCHEMA = ''' + repr(SQL_SCHEMA) + r'''


def _conn():
    c = sqlite3.connect(":memory:")
    c.executescript(SCHEMA)
    return c


def _seed(c):
    c.executescript("""
        INSERT INTO customers (id, name) VALUES
          (1, 'Alice'), (2, 'Bob'), (3, 'Cara'), (4, 'Dan'), (5, 'Eve');
        INSERT INTO orders (id, customer_id, created_at, status, total_cents) VALUES
          (10, 1, '2026-01-05T10:00:00Z', 'paid', 1250),
          (11, 1, '2026-01-20T09:00:00Z', 'paid', 300),
          (12, 3, '2026-01-15T12:00:00Z', 'open', 400),
          (14, 5, '2026-01-31T23:59:59Z', 'paid', 100),
          (15, 2, '2026-02-01T00:00:00Z', 'paid', 999),
          (16, 4, '2025-12-31T23:59:59Z', 'paid', 999),
          (18, 1, '2026-02-01T00:00:00Z', 'paid', 99999);
        INSERT INTO order_items (id, order_id, sku, qty, price_cents) VALUES
          (100, 10, 'a', 2, 500),
          (101, 10, 'b', 1, 250),
          (102, 11, 'c', 3, 100),
          (103, 12, 'd', 1, 400),
          (104, 14, 'e', 1, 100),
          (105, 15, 'f', 1, 999),
          (106, 16, 'g', 1, 999),
          (107, 18, 'h', 1, 99999);
        INSERT INTO payments (id, customer_id, order_id, amount_cents, paid_at) VALUES
          (200, 1, 10, 1000, '2026-01-06T10:00:00Z'),
          (201, 1, 11, 300, '2026-01-21T10:00:00Z'),
          (202, 1, 10, 250, '2026-01-25T10:00:00Z'),
          (203, 2, NULL, 700, '2026-01-10T10:00:00Z'),
          (204, 5, 14, 100, '2026-01-31T23:59:59Z'),
          (205, 3, 12, 400, '2026-02-01T00:00:00Z'),
          (206, 1, 18, 99999, '2026-02-01T00:00:00Z'),
          (207, 4, 16, 999, '2025-12-31T23:59:59Z');
        INSERT INTO customer_credits (customer_id, balance_cents) VALUES
          (1, 1000), (2, 50), (3, 0), (4, 0), (5, 0);
    """)


def htest_1():
    c = _conn()
    _seed(c)
    got = reconcile_customers(c, "2026-01-01", "2026-02-01")
    want = [
        {"customer_id": 1, "name": "Alice", "order_count": 2, "order_total_cents": 1550, "paid_cents": 1550, "balance_cents": 0},
        {"customer_id": 2, "name": "Bob", "order_count": 0, "order_total_cents": 0, "paid_cents": 700, "balance_cents": 700},
        {"customer_id": 3, "name": "Cara", "order_count": 1, "order_total_cents": 400, "paid_cents": 0, "balance_cents": -400},
        {"customer_id": 4, "name": "Dan", "order_count": 0, "order_total_cents": 0, "paid_cents": 0, "balance_cents": 0},
        {"customer_id": 5, "name": "Eve", "order_count": 1, "order_total_cents": 100, "paid_cents": 100, "balance_cents": 0},
    ]
    assert got == want, got


def htest_2():
    c = _conn()
    c.executescript("""
        INSERT INTO customers (id, name) VALUES (1, 'Boundary');
        INSERT INTO orders (id, customer_id, created_at, status, total_cents) VALUES
          (1, 1, '2026-03-01T00:00:00Z', 'paid', 100),
          (2, 1, '2026-03-31T23:59:59Z', 'paid', 200),
          (3, 1, '2026-04-01T00:00:00Z', 'paid', 400),
          (4, 1, '2026-02-28T23:59:59Z', 'paid', 800);
        INSERT INTO order_items (id, order_id, sku, qty, price_cents) VALUES
          (1, 1, 'a', 1, 100), (2, 2, 'a', 1, 200),
          (3, 3, 'a', 1, 400), (4, 4, 'a', 1, 800);
        INSERT INTO payments (id, customer_id, order_id, amount_cents, paid_at) VALUES
          (1, 1, 1, 100, '2026-03-01T00:00:00Z'),
          (2, 1, 2, 200, '2026-03-31T23:59:59Z'),
          (3, 1, 3, 400, '2026-04-01T00:00:00Z'),
          (4, 1, 4, 800, '2026-02-28T23:59:59Z');
    """)
    c.commit()
    got = reconcile_customers(c, "2026-03-01", "2026-04-01")
    assert got == [{"customer_id": 1, "name": "Boundary", "order_count": 2, "order_total_cents": 300, "paid_cents": 300, "balance_cents": 0}], got


def htest_3():
    c = _conn()
    c.executescript("""
        INSERT INTO customers (id, name) VALUES (1, 'A'), (2, 'B'), (3, 'C');
        INSERT INTO customer_credits (customer_id, balance_cents) VALUES (1, 1000), (2, 50), (3, 0);
    """)
    c.commit()
    assert transfer_credit(c, 1, 2, 300) == (700, 350)
    assert transfer_credit(c, 1, 3, 700) == (0, 700)
    bal = lambda: dict(c.execute("SELECT customer_id, balance_cents FROM customer_credits").fetchall())
    assert bal() == {1: 0, 2: 350, 3: 700}
    try:
        transfer_credit(c, 2, 3, 351)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert bal() == {1: 0, 2: 350, 3: 700}
    for args in [(1, 1, 1), (1, 2, 0), (1, 2, -5), (1, 2, True), (99, 2, 10), (1, 99, 10)]:
        try:
            transfer_credit(c, *args)
            raise AssertionError(f"expected ValueError for {args}")
        except ValueError:
            pass
    assert bal() == {1: 0, 2: 350, 3: 700}
    assert transfer_credit(c, 2, 3, 50) == (300, 750)
    assert bal() == {1: 0, 2: 300, 3: 750}
'''

SQL_PROMPT = (
    "Fix the bugs in this Python module. Keep `reconcile_customers(conn, start_date, end_date)` and "
    "`transfer_credit(conn, from_id, to_id, amount)`. Return the complete fixed module in one fenced code block.\n\n"
    "Schema (tuples may also be accessed via row indexing):\n```sql\n" + SQL_SCHEMA + "```\n"
    "Rules:\n"
    "- `start_date` and `end_date` are ISO dates (`YYYY-MM-DD`); all timestamps are ISO-8601 UTC "
    "(`YYYY-MM-DDTHH:MM:SSZ`). Both aggregates use the half-open interval `[start_date, end_date)`.\n"
    "- `reconcile_customers` returns one dict per customer in `customers`, ordered by `customer_id`, with keys "
    "`customer_id`, `name`, `order_count` (orders in range), `order_total_cents` (sum of `qty * price_cents` "
    "for items of orders in range), `paid_cents` (sum of payments in range), and `balance_cents` "
    "(`paid_cents - order_total_cents`). Customers with no orders or no payments must still appear with zeros. "
    "An order with zero items still counts; multiple items and multiple payments must not multiply each other.\n"
    "- `transfer_credit` validates a positive integer `amount` (rejecting `bool` values like `True`), distinct existing customers, and sufficient "
    "balance (otherwise raise `ValueError`). It atomically moves the amount between `customer_credits` rows, "
    "leaving balances unchanged on any `ValueError`, and returns `(new_from_balance, new_to_balance)`.\n\n"
    "Buggy starter:\n```python\n" + SQL_BUGGY + "```\n"
)

_SQL_PARTIAL = patch_source(
    SQL_GOLD,
    [
        (
            "        LEFT JOIN order_counts oc ON oc.customer_id = c.id\n",
            "        JOIN order_counts oc ON oc.customer_id = c.id\n",
        ),
    ],
)


# ======================================================================================
# 3. vc_async_limiter -- keyed asyncio concurrency limiter with selective retries
# ======================================================================================

ASYNC_BUGGY = r'''"""Keyed async job runner (buggy starter)."""
import asyncio


async def run_keyed_jobs(jobs, handler, max_concurrency, retries=2):
    sem = asyncio.Semaphore(max_concurrency)
    results = []

    async def run_one(job):
        key, payload = job
        await sem.acquire()
        for attempt in range(retries + 1):
            try:
                value = await handler(key, payload)
                results.append(
                    {"key": key, "ok": True, "value": value, "attempts": attempt + 1}
                )
                return
            except Exception as exc:
                if attempt == retries:
                    results.append(
                        {
                            "key": key,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "attempts": attempt + 1,
                        }
                    )
                    return
        sem.release()

    await asyncio.gather(*(asyncio.create_task(run_one(j)) for j in jobs))
    return results
'''

ASYNC_GOLD = r'''"""Keyed async job runner with global/per-key limits and selective retries."""
import asyncio


async def run_keyed_jobs(jobs, handler, max_concurrency, retries=2):
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a non-negative integer")

    sem = asyncio.Semaphore(max_concurrency)
    key_locks = {}
    results = [None] * len(jobs)

    async def run_one(index, key, payload):
        lock = key_locks.setdefault(key, asyncio.Lock())
        attempts = 0
        async with lock:
            while True:
                attempts += 1
                try:
                    async with sem:
                        value = await handler(key, payload)
                    results[index] = {
                        "key": key,
                        "ok": True,
                        "value": value,
                        "attempts": attempts,
                    }
                    return
                except (TimeoutError, ConnectionError) as exc:
                    if attempts > retries:
                        results[index] = {
                            "key": key,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "attempts": attempts,
                        }
                        return
                except Exception as exc:
                    results[index] = {
                        "key": key,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "attempts": attempts,
                    }
                    return

    await asyncio.gather(
        *(run_one(i, key, payload) for i, (key, payload) in enumerate(jobs))
    )
    return results
'''

ASYNC_TESTS = r'''
import asyncio


def _run(coro, timeout=0.3):
    async def wrapped():
        return await asyncio.wait_for(coro, timeout)
    return asyncio.run(wrapped())


def htest_1():
    async def main():
        async def handler(key, payload):
            await asyncio.sleep(0.03 if payload == 1 else 0.005)
            return (key, payload)
        return await run_keyed_jobs([("a", 1), ("b", 2), ("a", 3)], handler, 2)

    res = _run(main())
    assert [r["key"] for r in res] == ["a", "b", "a"], res
    assert [r["value"] for r in res] == [("a", 1), ("b", 2), ("a", 3)], res
    assert all(r["ok"] and r["attempts"] == 1 for r in res), res


def htest_2():
    state = {"active": 0, "peak": 0}

    async def main():
        async def handler(key, payload):
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await asyncio.sleep(0.01)
            state["active"] -= 1
            return payload
        jobs = [(f"k{i}", i) for i in range(8)]
        return await run_keyed_jobs(jobs, handler, 2)

    res = _run(main())
    assert all(r["ok"] and r["value"] == i for i, r in enumerate(res)), res
    assert state["peak"] == 2, state


def htest_3():
    active = {}
    violations = []

    async def main():
        async def handler(key, payload):
            active[key] = active.get(key, 0) + 1
            if active[key] > 1:
                violations.append(key)
            await asyncio.sleep(0.01)
            active[key] -= 1
            return payload
        jobs = [("same", i) for i in range(4)] + [("other", i) for i in range(2)]
        return await run_keyed_jobs(jobs, handler, 4)

    res = _run(main())
    assert not violations, violations
    assert [r["key"] for r in res] == ["same"] * 4 + ["other"] * 2, res
    assert all(r["ok"] for r in res), res


def htest_4():
    calls = {"timeout": 0, "conn": 0, "value": 0}

    async def main():
        async def handler(key, payload):
            calls[key] += 1
            if key == "timeout":
                if calls[key] < 3:
                    raise TimeoutError("slow")
                return "ok"
            if key == "conn":
                raise ConnectionError("refused")
            raise ValueError("bad input")
        jobs = [("timeout", 1), ("conn", 2), ("value", 3)]
        return await run_keyed_jobs(jobs, handler, 2, retries=2)

    res = _run(main())
    assert res[0] == {"key": "timeout", "ok": True, "value": "ok", "attempts": 3}, res[0]
    assert res[1]["ok"] is False and res[1]["attempts"] == 3, res[1]
    assert res[1]["error"].startswith("ConnectionError"), res[1]
    assert res[2]["ok"] is False and res[2]["attempts"] == 1, res[2]
    assert res[2]["error"].startswith("ValueError"), res[2]
    assert calls == {"timeout": 3, "conn": 3, "value": 1}, calls


def htest_5():
    async def main():
        async def handler(key, payload):
            if key == "fail_val":
                raise ValueError("boom")
            if key == "fail_to":
                raise TimeoutError("slow")
            await asyncio.sleep(0.005)
            return payload
        jobs = [("fail_val", 1), ("fail_to", 2), ("ok1", 3), ("ok2", 4), ("ok1", 5)]
        return await run_keyed_jobs(jobs, handler, 1, retries=1)

    res = _run(main(), timeout=0.25)
    assert res[0]["ok"] is False and res[0]["attempts"] == 1, res[0]
    assert res[1]["ok"] is False and res[1]["attempts"] == 2, res[1]
    assert [r["ok"] for r in res[2:]] == [True, True, True], res[2:]
    assert [r["value"] for r in res[2:]] == [3, 4, 5], res[2:]


def htest_6():
    async def handler(key, payload):
        return payload

    async def main():
        assert await run_keyed_jobs([], handler, 2) == []
        for bad in [(0, 2), (-1, 2)]:
            try:
                await run_keyed_jobs([], handler, *bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {bad}")
        try:
            await run_keyed_jobs([], handler, 1, retries=-1)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for retries=-1")

    _run(main())
'''

ASYNC_PROMPT = (
    "Fix the bugs in this Python module. Keep `async def run_keyed_jobs(jobs, handler, max_concurrency, "
    "retries=2)`. Return the complete fixed module in one fenced code block. `jobs` is a list of "
    "`(key, payload)` pairs.\n\n"
    "Requirements:\n"
    "- Return a list in the SAME order as `jobs`. Each item is a dict: on success "
    "`{\"key\": key, \"ok\": True, \"value\": value, \"attempts\": attempts}`; on final failure "
    "`{\"key\": key, \"ok\": False, \"error\": \"<ExceptionClassName>: <message>\", \"attempts\": attempts}`.\n"
    "- Call `value = await handler(key, payload)`. `attempts` counts total handler calls for that job.\n"
    "- Retry ONLY `TimeoutError` and `ConnectionError` (builtin exceptions), up to `retries` extra attempts "
    "(so at most `retries + 1` attempts), retrying immediately without artificial sleep/backoff. Any other exception fails immediately with `attempts == 1`.\n"
    "- Enforce global `max_concurrency` (no more than that many handlers running at once) AND per-key mutual "
    "exclusion (same `key` never runs concurrently, including retries). Always release semaphore permits and "
    "key locks when a handler raises.\n"
    "- Validate `max_concurrency >= 1` and `retries >= 0` (raise `ValueError` for invalid values).\n\n"
    "Buggy starter:\n```python\n" + ASYNC_BUGGY + "```\n"
)

_ASYNC_PARTIAL = patch_source(
    ASYNC_GOLD,
    [
        ("        lock = key_locks.setdefault(key, asyncio.Lock())\n", "        lock = key_locks.setdefault('all', asyncio.Lock())\n"),
    ],
)


# ======================================================================================
# 4. vc_patch_apply -- strict atomic multi-file unified diff applier
# ======================================================================================

PATCH_BUGGY = r'''"""Unified diff applier (buggy starter)."""


def apply_unified_diff(files, diff_text):
    lines = diff_text.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].startswith("--- "):
            i += 1
            continue
        path = lines[i + 1][4:].strip()
        if path.startswith("b/"):
            path = path[2:]
        i += 2
        content = files.get(path, "").split("\n")
        while i < len(lines) and lines[i].startswith("@@"):
            parts = lines[i].split()
            old_start = int(parts[1][1:].split(",")[0])
            i += 1
            hunk = []
            while i < len(lines) and not lines[i].startswith("@@") and not lines[i].startswith("--- "):
                hunk.append(lines[i])
                i += 1
            new_lines = []
            old_seen = 0
            for line in hunk:
                if line.startswith(" "):
                    new_lines.append(line[1:])
                    old_seen += 1
                elif line.startswith("-"):
                    old_seen += 1
                elif line.startswith("+"):
                    new_lines.append(line[1:])
            pos = old_start - 1
            content[pos:pos + old_seen] = new_lines
        files[path] = "\n".join(content)
    return files
'''

PATCH_GOLD = r'''"""Strict, atomic, multi-file unified diff applier."""
import re

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_path(raw):
    p = raw.strip()
    if "\t" in p:
        p = p.split("\t", 1)[0]
    if p == "/dev/null":
        return None
    if p.startswith("a/") or p.startswith("b/"):
        return p[2:]
    return p


def _split_lines(text):
    if text == "":
        return [], False
    if text.endswith("\n"):
        return text[:-1].split("\n"), True
    return text.split("\n"), False


def _join_lines(lines, final_nl):
    if not lines:
        return ""
    return "\n".join(lines) + ("\n" if final_nl else "")


def _parse_diff(diff_text):
    raw = diff_text.splitlines()
    i = 0
    n = len(raw)
    sections = []
    while i < n:
        line = raw[i]
        if line.startswith("--- "):
            if i + 1 >= n or not raw[i + 1].startswith("+++ "):
                raise ValueError("malformed file header")
            old_raw = line[4:]
            new_raw = raw[i + 1][4:]
            i += 2
            hunks = []
            while i < n and raw[i].startswith("@@"):
                m = _HUNK_RE.match(raw[i])
                if not m:
                    raise ValueError("malformed hunk header")
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                i += 1
                body = []
                old_seen = 0
                new_seen = 0
                old_no_nl = False
                new_no_nl = False
                prev_tag = None
                while (
                    old_seen < old_count
                    or new_seen < new_count
                    or (i < n and raw[i].startswith("\\"))
                ):
                    if i >= n:
                        raise ValueError("truncated hunk")
                    cur = raw[i]
                    if cur.startswith("\\"):
                        if prev_tag is None:
                            raise ValueError("no-newline marker without a line")
                        if prev_tag in (" ", "-"):
                            old_no_nl = True
                        if prev_tag in (" ", "+"):
                            new_no_nl = True
                        i += 1
                        continue
                    if not cur or cur[0] not in " +-":
                        raise ValueError("bad hunk line")
                    tag = cur[0]
                    text = cur[1:]
                    if tag in (" ", "-"):
                        if old_seen >= old_count:
                            raise ValueError("too many old lines in hunk")
                        old_seen += 1
                    if tag in (" ", "+"):
                        if new_seen >= new_count:
                            raise ValueError("too many new lines in hunk")
                        new_seen += 1
                    body.append((tag, text))
                    prev_tag = tag
                    i += 1
                if old_seen != old_count or new_seen != new_count:
                    raise ValueError("hunk line counts do not match header")
                hunks.append((old_start, old_count, new_count, body, old_no_nl, new_no_nl))
            if not hunks:
                raise ValueError("file section has no hunks")
            sections.append((_parse_path(old_raw), _parse_path(new_raw), hunks))
        elif line.startswith("+++ ") or line.startswith("@@"):
            raise ValueError("unexpected diff header")
        else:
            # Metadata lines (diff --git, index, mode changes, blank lines) are ignored.
            i += 1
    if not sections:
        raise ValueError("no file sections in diff")
    return sections


def apply_unified_diff(files, diff_text):
    if not diff_text.strip():
        return dict(files)
    sections = _parse_diff(diff_text)
    working = dict(files)
    for old_path, new_path, hunks in sections:
        if old_path is None and new_path is None:
            raise ValueError("both paths are /dev/null")
        if old_path is None:
            if new_path in working:
                raise ValueError("file already exists: " + new_path)
            base_text = ""
            target = new_path
            is_deletion = False
        elif new_path is None:
            if old_path not in working:
                raise ValueError("missing file: " + old_path)
            base_text = working[old_path]
            target = old_path
            is_deletion = True
        else:
            if old_path not in working:
                raise ValueError("missing file: " + old_path)
            base_text = working[old_path]
            target = new_path
            is_deletion = False

        lines, final_nl = _split_lines(base_text)
        offset = 0
        prev_range = None
        for old_start, old_count, new_count, body, old_no_nl, new_no_nl in hunks:
            old_side = [text for tag, text in body if tag in (" ", "-")]
            new_side = [text for tag, text in body if tag in (" ", "+")]
            if len(old_side) != old_count or len(new_side) != new_count:
                raise ValueError("hunk counts mismatch")
            if old_count > 0:
                start0 = old_start - 1
                if start0 < 0:
                    raise ValueError("invalid hunk start")
                end0 = start0 + old_count
                range_empty = False
            else:
                start0 = old_start
                end0 = old_start
                range_empty = True
            if prev_range is not None:
                p_start, p_end, p_empty = prev_range
                if range_empty:
                    bad = (not p_empty and p_start < start0 < p_end) or (
                        p_empty and start0 == p_start
                    )
                    if bad or start0 < p_start:
                        raise ValueError("overlapping or out-of-order hunks")
                else:
                    if start0 < p_end or (p_empty and start0 == p_start):
                        raise ValueError("overlapping or out-of-order hunks")
            prev_range = (start0, end0, range_empty)

            pos = start0 + offset
            if pos < 0 or pos + old_count > len(lines):
                raise ValueError("hunk out of range")
            if lines[pos:pos + old_count] != old_side:
                raise ValueError("hunk context mismatch")
            at_eof = pos + old_count == len(lines)
            if (old_no_nl or new_no_nl) and not at_eof:
                raise ValueError("no-newline marker not at end of file")
            if at_eof and old_count > 0 and final_nl == old_no_nl:
                raise ValueError("newline marker mismatch")
            new_final_nl = final_nl
            if at_eof:
                if new_side:
                    new_final_nl = not new_no_nl
                else:
                    new_final_nl = bool(lines[:pos])
            lines[pos:pos + old_count] = new_side
            final_nl = new_final_nl
            offset += new_count - old_count

        text = _join_lines(lines, final_nl)
        if is_deletion:
            if text != "":
                raise ValueError("deletion left content")
            del working[old_path]
        else:
            if old_path is not None and old_path != target and old_path in working:
                del working[old_path]
            working[target] = text
    return working
'''

PATCH_TESTS = r'''
def htest_1():
    base = "a\nb\nc\nd\ne\nf\ng\nh\n"
    diff = (
        "--- a/file.txt\n+++ b/file.txt\n"
        "@@ -2,2 +2,3 @@\n"
        " b\n-c\n+C\n+C2\n"
        "@@ -6,2 +7,2 @@\n"
        "-f\n+F\n g\n"
    )
    files = {"file.txt": base}
    out = apply_unified_diff(files, diff)
    assert out == {"file.txt": "a\nb\nC\nC2\nd\ne\nF\ng\nh\n"}, out
    assert files == {"file.txt": base}, "caller dict was mutated"


def htest_2():
    files = {"old.txt": "bye", "keep.txt": "x\n"}
    diff = (
        "--- /dev/null\n+++ b/new.txt\n"
        "@@ -0,0 +1,2 @@\n"
        "+hello\n+world\n"
        "\\ No newline at end of file\n"
        "--- a/old.txt\n+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n"
        "-bye\n"
        "\\ No newline at end of file\n"
    )
    out = apply_unified_diff(files, diff)
    assert out == {"new.txt": "hello\nworld", "keep.txt": "x\n"}, out
    assert files == {"old.txt": "bye", "keep.txt": "x\n"}
    try:
        apply_unified_diff(out, "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,1 @@\n+x\n")
        raise AssertionError("expected ValueError creating existing file")
    except ValueError:
        pass


def htest_3():
    base = "one\ntwo\nthree"
    diff = (
        "--- a/f\n+++ b/f\n"
        "@@ -1,3 +1,3 @@\n"
        " one\n-two\n+TWO\n three\n"
        "\\ No newline at end of file\n"
    )
    assert apply_unified_diff({"f": base}, diff) == {"f": "one\nTWO\nthree"}
    diff2 = (
        "--- a/f\n+++ b/f\n"
        "@@ -2,2 +2,2 @@\n"
        " two\n-three\n"
        "\\ No newline at end of file\n"
        "+three\n"
    )
    assert apply_unified_diff({"f": base}, diff2) == {"f": "one\ntwo\nthree\n"}


def htest_4():
    files = {"f.txt": "a\n", "g.txt": "z\n"}
    original = dict(files)
    diff = (
        "--- a/f.txt\n+++ b/f.txt\n"
        "@@ -1,1 +1,1 @@\n-a\n+A\n"
        "--- a/g.txt\n+++ b/g.txt\n"
        "@@ -1,1 +1,1 @@\n-Z\n+Z2\n"
    )
    try:
        apply_unified_diff(files, diff)
        raise AssertionError("expected ValueError on context mismatch")
    except ValueError:
        pass
    assert files == original, "caller dict changed on failure"


def htest_5():
    files = {"f": "a\nb\nc\n"}
    original = dict(files)
    diff = (
        "--- a/f\n+++ b/f\n"
        "@@ -1,2 +1,2 @@\n-a\n-b\n+A\n+B\n"
        "@@ -2,2 +2,2 @@\n-b\n-c\n+B2\n+C\n"
    )
    try:
        apply_unified_diff(files, diff)
        raise AssertionError("expected ValueError on overlapping hunks")
    except ValueError:
        pass
    assert files == original
    bad_count = "--- a/f\n+++ b/f\n@@ -1,2 +1,1 @@\n-a\n+A\n"
    try:
        apply_unified_diff(files, bad_count)
        raise AssertionError("expected ValueError on bad hunk count")
    except ValueError:
        pass
    assert files == original


def htest_6():
    # Omitted count means 1; a missing no-newline marker on a no-newline file is rejected.
    files_newline = {"f": "a\nb\n"}
    out = apply_unified_diff(files_newline, "--- a/f\n+++ b/f\n@@ -2 +2 @@\n-b\n+B\n")
    assert out == {"f": "a\nB\n"}, out
    files = {"f": "a\nb"}
    bad_newline = "--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n a\n-b\n+B\n"
    try:
        apply_unified_diff(files, bad_newline)
        raise AssertionError("expected ValueError on missing no-newline marker")
    except ValueError:
        pass
    assert files == {"f": "a\nb"}
'''

PATCH_PROMPT = (
    "Implement/fix `apply_unified_diff(files: dict[str, str], diff_text: str) -> dict[str, str]` in Python "
    "using only the standard library. Return the complete module in one fenced code block.\n\n"
    "Rules:\n"
    "- `files` maps relative paths to full file strings; do not mutate the caller's dict or its contents. "
    "Return a new dict. The operation is atomic: on ANY mismatch or malformed diff, raise `ValueError` and "
    "leave the caller's dict untouched (no partial result is returned).\n"
    "- Process multiple file sections (`--- a/path` followed by `+++ b/path`); strip one leading `a/` or `b/` "
    "prefix from paths. Ignore metadata lines (`diff --git`, `index`, mode lines) and blank lines outside hunks. "
    "Support creation with `--- /dev/null` (target must not already exist), deletion with `+++ /dev/null`, "
    "and rename `a/old` -> `b/new`.\n"
    "- Hunks: `@@ -l[,s] +l[,s] @@` (omitted count means 1); counts must match the body exactly. Body lines start "
    "with `' '` (context), `'-'`, `'+'`, or `'\\'` for `\\ No newline at end of file` (applies to the immediately "
    "preceding body line and is only valid at end of file). Blank context lines are a single space.\n"
    "- Strict fuzz=0: old-side lines (context + deleted) must match the exact existing lines at the computed "
    "position. Track the cumulative line offset across multiple hunks in the same file (hunk headers use original "
    "file line numbers); reject overlapping or out-of-order hunks. Preserve whether the resulting file ends "
    "with a newline according to the `\\ No newline at end of file` markers; if a hunk touches the last line "
    "of an existing file that lacks a trailing newline, the old side must include `\\ No newline at end of file` "
    "(otherwise raise `ValueError`).\n\n"
    "Buggy starter:\n```python\n" + PATCH_BUGGY + "```\n"
)

_PATCH_PARTIAL = patch_source(
    PATCH_BUGGY,
    [
        ("    lines = diff_text.splitlines()\n", "    files = dict(files)\n    lines = diff_text.splitlines()\n"),
    ],
)


# ======================================================================================
# 5. vc_ts_state_machine -- event-sourced order state machine (TypeScript on Node)
# ======================================================================================

TS_BUGGY = r'''export type OrderEvent =
  | { type: "created"; eventId: string; seq: number; orderId: string; customerId: string }
  | { type: "item_added"; eventId: string; seq: number; sku: string; qty: number; priceCents: number }
  | { type: "item_removed"; eventId: string; seq: number; sku: string; qty: number }
  | { type: "submitted"; eventId: string; seq: number; submittedAt: string }
  | { type: "cancelled"; eventId: string; seq: number; reason: string };

export interface OrderItem {
  qty: number;
  priceCents: number;
}

export interface OrderState {
  orderId: string;
  customerId: string;
  status: "open" | "submitted" | "cancelled";
  items: Record<string, OrderItem>;
  totalCents: number;
  submittedAt: string | null;
  cancelReason: string | null;
  appliedEventIds: string[];
  lastSeq: number;
}

export function applyEvents(events: OrderEvent[]): OrderState {
  const state: OrderState = {
    orderId: "",
    customerId: "",
    status: "open",
    items: {},
    totalCents: 0,
    submittedAt: null,
    cancelReason: null,
    appliedEventIds: [],
    lastSeq: 0,
  };
  for (const ev of events) {
    state.lastSeq = ev.seq;
    if (ev.type === "created") {
      state.orderId = ev.orderId;
      state.customerId = ev.customerId;
    } else if (ev.type === "item_added") {
      state.items[ev.sku] = { qty: ev.qty, priceCents: ev.priceCents };
      state.totalCents += ev.qty * ev.priceCents;
    } else if (ev.type === "item_removed") {
      if (state.items[ev.sku]) {
        state.items[ev.sku].qty -= ev.qty;
        state.totalCents -= ev.qty * state.items[ev.sku].priceCents;
      }
    } else if (ev.type === "submitted") {
      state.status = "submitted";
      state.submittedAt = ev.submittedAt;
    } else if (ev.type === "cancelled") {
      state.status = "cancelled";
      state.cancelReason = ev.reason;
    }
    state.appliedEventIds.push(ev.eventId);
  }
  return state;
}
'''

TS_GOLD = r'''export type OrderEvent =
  | { type: "created"; eventId: string; seq: number; orderId: string; customerId: string }
  | { type: "item_added"; eventId: string; seq: number; sku: string; qty: number; priceCents: number }
  | { type: "item_removed"; eventId: string; seq: number; sku: string; qty: number }
  | { type: "submitted"; eventId: string; seq: number; submittedAt: string }
  | { type: "cancelled"; eventId: string; seq: number; reason: string };

export interface OrderItem {
  qty: number;
  priceCents: number;
}

export interface OrderState {
  orderId: string;
  customerId: string;
  status: "open" | "submitted" | "cancelled";
  items: Record<string, OrderItem>;
  totalCents: number;
  submittedAt: string | null;
  cancelReason: string | null;
  appliedEventIds: string[];
  lastSeq: number;
}

function emptyState(): OrderState {
  return {
    orderId: "",
    customerId: "",
    status: "open",
    items: {},
    totalCents: 0,
    submittedAt: null,
    cancelReason: null,
    appliedEventIds: [],
    lastSeq: 0,
  };
}

function cloneItems(items: Record<string, OrderItem>): Record<string, OrderItem> {
  const out: Record<string, OrderItem> = {};
  for (const sku of Object.keys(items)) {
    out[sku] = { qty: items[sku].qty, priceCents: items[sku].priceCents };
  }
  return out;
}

function calcTotal(items: Record<string, OrderItem>): number {
  let total = 0;
  for (const sku of Object.keys(items)) {
    total += items[sku].qty * items[sku].priceCents;
  }
  return total;
}

function isPositiveInt(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v > 0;
}

function isNonNegativeInt(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 0;
}

export function applyEvents(events: OrderEvent[]): OrderState {
  const seen = new Set<string>();
  const unique: OrderEvent[] = [];
  for (const ev of events) {
    if (seen.has(ev.eventId)) continue;
    seen.add(ev.eventId);
    unique.push(ev);
  }
  unique.sort((a, b) => a.seq - b.seq);

  let state = emptyState();
  for (const ev of unique) {
    if (typeof ev.eventId !== "string" || ev.eventId === "") {
      throw new Error("invalid eventId");
    }
    if (!isNonNegativeInt(ev.seq)) {
      throw new Error("invalid seq");
    }
    if (ev.type === "created") {
      if (state.orderId !== "" || state.appliedEventIds.length > 0) {
        throw new Error("order already created");
      }
      if (typeof ev.orderId !== "string" || ev.orderId === "") {
        throw new Error("invalid orderId");
      }
      if (typeof ev.customerId !== "string" || ev.customerId === "") {
        throw new Error("invalid customerId");
      }
      state = {
        ...state,
        orderId: ev.orderId,
        customerId: ev.customerId,
        appliedEventIds: [...state.appliedEventIds, ev.eventId],
        lastSeq: ev.seq,
      };
      continue;
    }
    if (state.orderId === "") {
      throw new Error("event before created");
    }
    if (ev.type === "item_added") {
      if (state.status !== "open") {
        throw new Error("cannot add item after " + state.status);
      }
      if (!isPositiveInt(ev.qty)) {
        throw new Error("qty must be a positive integer");
      }
      if (!isNonNegativeInt(ev.priceCents)) {
        throw new Error("priceCents must be a non-negative integer");
      }
      if (typeof ev.sku !== "string" || ev.sku === "") {
        throw new Error("invalid sku");
      }
      const items = cloneItems(state.items);
      const existing = items[ev.sku];
      if (existing) {
        items[ev.sku] = { qty: existing.qty + ev.qty, priceCents: ev.priceCents };
      } else {
        items[ev.sku] = { qty: ev.qty, priceCents: ev.priceCents };
      }
      state = {
        ...state,
        items,
        totalCents: calcTotal(items),
        appliedEventIds: [...state.appliedEventIds, ev.eventId],
        lastSeq: ev.seq,
      };
    } else if (ev.type === "item_removed") {
      if (state.status !== "open") {
        throw new Error("cannot remove item after " + state.status);
      }
      if (!isPositiveInt(ev.qty)) {
        throw new Error("qty must be a positive integer");
      }
      const existing = state.items[ev.sku];
      if (!existing) {
        throw new Error("unknown sku");
      }
      if (ev.qty > existing.qty) {
        throw new Error("cannot remove more than present");
      }
      const items = cloneItems(state.items);
      if (ev.qty === existing.qty) {
        delete items[ev.sku];
      } else {
        items[ev.sku] = { qty: existing.qty - ev.qty, priceCents: existing.priceCents };
      }
      state = {
        ...state,
        items,
        totalCents: calcTotal(items),
        appliedEventIds: [...state.appliedEventIds, ev.eventId],
        lastSeq: ev.seq,
      };
    } else if (ev.type === "submitted") {
      if (state.status !== "open") {
        throw new Error("cannot submit after " + state.status);
      }
      if (Object.keys(state.items).length === 0) {
        throw new Error("cannot submit empty order");
      }
      if (typeof ev.submittedAt !== "string" || ev.submittedAt === "") {
        throw new Error("invalid submittedAt");
      }
      state = {
        ...state,
        status: "submitted",
        totalCents: calcTotal(state.items),
        submittedAt: ev.submittedAt,
        appliedEventIds: [...state.appliedEventIds, ev.eventId],
        lastSeq: ev.seq,
      };
    } else if (ev.type === "cancelled") {
      if (state.status === "cancelled") {
        throw new Error("order already cancelled");
      }
      if (typeof ev.reason !== "string") {
        throw new Error("invalid reason");
      }
      state = {
        ...state,
        status: "cancelled",
        cancelReason: ev.reason,
        appliedEventIds: [...state.appliedEventIds, ev.eventId],
        lastSeq: ev.seq,
      };
    } else {
      throw new Error("unknown event type");
    }
  }
  return state;
}
'''

TS_TESTS = r'''
let _tsTotal = 0;
let _tsFailed = 0;

function _norm(v) {
  if (Array.isArray(v)) return v.map(_norm);
  if (v && typeof v === "object") {
    const out = {};
    for (const k of Object.keys(v).sort()) out[k] = _norm(v[k]);
    return out;
  }
  return v;
}

function _eq(actual, expected, msg) {
  if (JSON.stringify(_norm(actual)) !== JSON.stringify(_norm(expected))) {
    throw new Error((msg || "not equal") + ": expected " + JSON.stringify(expected) + " got " + JSON.stringify(actual));
  }
}

function _throws(fn, msg) {
  let threw = false;
  try {
    fn();
  } catch (e) {
    threw = true;
  }
  if (!threw) throw new Error(msg || "expected an exception");
}

function _test(name, fn) {
  _tsTotal++;
  try {
    fn();
  } catch (e) {
    _tsFailed++;
    console.error("FAIL", name, e && e.message ? e.message : String(e));
  }
}

_test("basic lifecycle", () => {
  const events = [
    { type: "created", eventId: "e1", seq: 1, orderId: "o1", customerId: "c1" },
    { type: "item_added", eventId: "e2", seq: 2, sku: "a", qty: 2, priceCents: 500 },
    { type: "item_added", eventId: "e3", seq: 3, sku: "b", qty: 1, priceCents: 250 },
    { type: "submitted", eventId: "e4", seq: 4, submittedAt: "2026-01-02T00:00:00Z" },
  ];
  const snap = JSON.stringify(events);
  const st = applyEvents(events);
  _eq(st.orderId, "o1");
  _eq(st.customerId, "c1");
  _eq(st.status, "submitted");
  _eq(st.items, { a: { qty: 2, priceCents: 500 }, b: { qty: 1, priceCents: 250 } });
  _eq(st.totalCents, 1250);
  _eq(st.submittedAt, "2026-01-02T00:00:00Z");
  _eq(st.cancelReason, null);
  _eq(st.appliedEventIds, ["e1", "e2", "e3", "e4"]);
  _eq(st.lastSeq, 4);
  _eq(JSON.stringify(events), snap, "input mutated");
  const st2 = applyEvents(events);
  _eq(st2, st);
  if (st.items === st2.items) throw new Error("state items object was reused across calls");
});

_test("sorts by seq before folding", () => {
  const events = [
    { type: "submitted", eventId: "e5", seq: 5, submittedAt: "2026-01-03T00:00:00Z" },
    { type: "item_added", eventId: "e2", seq: 2, sku: "b", qty: 2, priceCents: 300 },
    { type: "created", eventId: "e1", seq: 1, orderId: "o2", customerId: "c2" },
    { type: "item_added", eventId: "e4", seq: 4, sku: "a", qty: 1, priceCents: 100 },
    { type: "item_added", eventId: "e3", seq: 3, sku: "a", qty: 2, priceCents: 100 },
  ];
  const st = applyEvents(events);
  _eq(st.status, "submitted");
  _eq(st.items, { a: { qty: 3, priceCents: 100 }, b: { qty: 2, priceCents: 300 } });
  _eq(st.totalCents, 900);
  _eq(st.appliedEventIds, ["e1", "e2", "e3", "e4", "e5"]);
  _eq(st.lastSeq, 5);
});

_test("deduplicates by eventId", () => {
  const created = { type: "created", eventId: "e1", seq: 1, orderId: "o3", customerId: "c3" };
  const added = { type: "item_added", eventId: "e2", seq: 2, sku: "a", qty: 1, priceCents: 100 };
  const submitted = { type: "submitted", eventId: "e5", seq: 5, submittedAt: "2026-01-04T00:00:00Z" };
  const st = applyEvents([created, added, created, added, submitted, submitted]);
  _eq(st.items, { a: { qty: 1, priceCents: 100 } });
  _eq(st.totalCents, 100);
  _eq(st.appliedEventIds, ["e1", "e2", "e5"]);
  _eq(st.status, "submitted");
  // A duplicate delivered out of order is still ignored.
  const st2 = applyEvents([submitted, added, created, submitted]);
  _eq(st2.totalCents, 100);
  _eq(st2.appliedEventIds.length, 3);
});

_test("transition guards", () => {
  const created = { type: "created", eventId: "g1", seq: 1, orderId: "o4", customerId: "c4" };
  const added = { type: "item_added", eventId: "g2", seq: 2, sku: "x", qty: 1, priceCents: 100 };
  const submitted = { type: "submitted", eventId: "g3", seq: 3, submittedAt: "2026-01-05T00:00:00Z" };
  const cancelled = { type: "cancelled", eventId: "g4", seq: 4, reason: "fraud" };
  _throws(() => applyEvents([added]), "event before created");
  _throws(() => applyEvents([created, submitted]), "submit empty cart");
  _throws(() => applyEvents([created, added, submitted, { type: "item_added", eventId: "g5", seq: 5, sku: "y", qty: 1, priceCents: 1 }]), "add after submitted");
  _throws(() => applyEvents([created, added, submitted, { type: "item_removed", eventId: "g5", seq: 5, sku: "x", qty: 1 }]), "remove after submitted");
  _throws(() => applyEvents([created, added, cancelled, { type: "item_added", eventId: "g5", seq: 5, sku: "y", qty: 1, priceCents: 1 }]), "add after cancelled");
  _throws(() => applyEvents([created, cancelled, { type: "cancelled", eventId: "g5", seq: 5, reason: "again" }]), "cancel twice");
  _throws(() => applyEvents([created, { type: "created", eventId: "g5", seq: 5, orderId: "o4", customerId: "c4" }]), "created twice");
  _throws(() => applyEvents([created, { type: "item_added", eventId: "g5", seq: 5, sku: "x", qty: 0, priceCents: 100 }]), "zero qty");
  _throws(() => applyEvents([created, added, { type: "item_removed", eventId: "g5", seq: 5, sku: "x", qty: 2 }]), "remove too many");
  _throws(() => applyEvents([created, { type: "item_removed", eventId: "g5", seq: 5, sku: "nope", qty: 1 }]), "remove missing");
  const st = applyEvents([created, added, submitted, cancelled]);
  _eq(st.status, "cancelled");
  _eq(st.cancelReason, "fraud");
  _eq(st.submittedAt, "2026-01-05T00:00:00Z");
  _eq(st.totalCents, 100);
});

_test("merge and remove items", () => {
  const created = { type: "created", eventId: "r1", seq: 1, orderId: "o5", customerId: "c5" };
  const add1 = { type: "item_added", eventId: "r2", seq: 2, sku: "a", qty: 2, priceCents: 100 };
  const add2 = { type: "item_added", eventId: "r3", seq: 3, sku: "a", qty: 1, priceCents: 120 };
  const rm1 = { type: "item_removed", eventId: "r4", seq: 4, sku: "a", qty: 2 };
  const rm2 = { type: "item_removed", eventId: "r5", seq: 5, sku: "a", qty: 1 };
  const st = applyEvents([created, add1, add2]);
  _eq(st.items, { a: { qty: 3, priceCents: 120 } });
  _eq(st.totalCents, 360);
  const st2 = applyEvents([created, add1, add2, rm1]);
  _eq(st2.items, { a: { qty: 1, priceCents: 120 } });
  _eq(st2.totalCents, 120);
  const st3 = applyEvents([created, add1, add2, rm1, rm2]);
  _eq(st3.items, {});
  _eq(st3.totalCents, 0);
});

_test("frozen input and fresh output", () => {
  const events = [
    { type: "created", eventId: "f1", seq: 1, orderId: "o6", customerId: "c6" },
    { type: "item_added", eventId: "f2", seq: 2, sku: "a", qty: 1, priceCents: 100 },
  ];
  const snap = JSON.stringify(events);
  Object.freeze(events[0]);
  Object.freeze(events[1]);
  Object.freeze(events);
  const st = applyEvents(events);
  _eq(JSON.stringify(events), snap, "input mutated");
  _eq(st.totalCents, 100);
  st.items.a.qty = 999;
  st.appliedEventIds.push("zzz");
  const st2 = applyEvents(events);
  _eq(st2.totalCents, 100);
  _eq(st2.items, { a: { qty: 1, priceCents: 100 } });
  _eq(st2.appliedEventIds, ["f1", "f2"]);
});

_test("empty input and invalid seq", () => {
  _eq(applyEvents([]), {
    orderId: "",
    customerId: "",
    status: "open",
    items: {},
    totalCents: 0,
    submittedAt: null,
    cancelReason: null,
    appliedEventIds: [],
    lastSeq: 0,
  });
  _throws(() => applyEvents([{ type: "created", eventId: "z1", seq: -1, orderId: "o", customerId: "c" }]), "negative seq");
});

console.log("TS_RESULT", _tsTotal, _tsFailed);
if (_tsFailed === 0) {
  console.log("TS_TESTS_PASSED");
  process.exitCode = 0;
} else {
  process.exitCode = 1;
}
'''

TS_PROMPT = (
    "Fix the bugs in this TypeScript module implementing an event-sourced order state machine. "
    "Return the complete fixed module in one ```typescript fenced code block. It must be erasable TypeScript "
    "(interfaces/type aliases/generics are fine; NO `enum`, `namespace`, or constructor parameter properties) "
    "and export `applyEvents(events: OrderEvent[]): OrderState`. The code is executed directly by Node.\n\n"
    "Event types are the discriminated union shown below:\n"
    "- `created`: `{ type, eventId, seq, orderId, customerId }`\n"
    "- `item_added`: `{ type, eventId, seq, sku, qty, priceCents }`\n"
    "- `item_removed`: `{ type, eventId, seq, sku, qty }`\n"
    "- `submitted`: `{ type, eventId, seq, submittedAt }`\n"
    "- `cancelled`: `{ type, eventId, seq, reason }`\n\n"
    "Rules:\n"
    "- Deduplicate by `eventId` (first occurrence wins) and sort remaining events by ascending `seq` before "
    "folding. Do not mutate the input array or its event objects. Return fresh state/items on every call.\n"
    "- `seq` must be a non-negative integer; `eventId` a non-empty string. Throw an `Error` for invalid input, "
    "unknown event types, or invalid transitions.\n"
    "- State shape: `{ orderId, customerId, status: \"open\"|\"submitted\"|\"cancelled\", items: Record<sku, "
    "{ qty, priceCents }>, totalCents, submittedAt: string|null, cancelReason: string|null, appliedEventIds: "
    "string[], lastSeq }`. Empty input returns the initial state with empty strings/objects, `status: \"open\"`, "
    "`totalCents: 0`, `submittedAt: null`, `cancelReason: null`, `appliedEventIds: []`, `lastSeq: 0`.\n"
    "- The first non-duplicate event must be `created` (only once). `item_added`/`item_removed`/`submitted` are "
    "only valid while `open`; `cancelled` is valid while `open` or `submitted`, but not twice. `qty` must be a "
    "positive integer, `priceCents` a non-negative integer; adding an existing SKU increases its qty and updates "
    "its unit priceCents to the new event's priceCents; removing more than present or an unknown SKU throws; "
    "removing the full qty deletes the SKU; submitting an empty order throws; after `submitted`/`cancelled`, "
    "adding/removing/submitting throws. `totalCents` is always the sum of `qty * priceCents` over current items. "
    "`appliedEventIds` lists applied unique event IDs in fold (seq) order and `lastSeq` is the last applied seq.\n\n"
    "Buggy starter:\n```typescript\n" + TS_BUGGY + "```\n"
)

_TS_PARTIAL = patch_source(
    TS_GOLD,
    [
        ("  unique.sort((a, b) => a.seq - b.seq);\n", ""),
    ],
)


# ======================================================================================
# 6. vc_log_parser_stream -- streaming logfmt parser and route latency stats
# ======================================================================================

LOG_BUGGY = r'''"""Streaming logfmt parser and route stats (buggy starter)."""


def parse_logfmt_line(line):
    text = line.strip()
    if not text:
        return None
    out = {}
    for token in text.split():
        if "=" not in token:
            return None
        key, value = token.split("=", 1)
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            value = value[1:-1]
        out[key] = value
    return out


def summarize_logs(lines):
    if len(lines) == 0:
        return {"routes": {}, "malformed": 0}
    routes = {}
    malformed = 0
    for line in lines:
        rec = parse_logfmt_line(line)
        if rec is None or "route" not in rec or "status" not in rec or "latency_ms" not in rec:
            continue
        try:
            status = int(rec["status"])
            latency = float(rec["latency_ms"])
        except ValueError:
            continue
        bucket = routes.setdefault(rec["route"], {"count": 0, "errors": 0, "latencies": []})
        bucket["count"] += 1
        if status >= 500:
            bucket["errors"] += 1
        bucket["latencies"].append(latency)
    out = {}
    for route, bucket in routes.items():
        lats = sorted(bucket["latencies"])
        out[route] = {
            "count": bucket["count"],
            "error_rate": bucket["errors"] / bucket["count"],
            "p50": lats[len(lats) // 2],
            "p95": lats[-1],
        }
    return {"routes": out, "malformed": malformed}
'''

LOG_GOLD = r'''"""Streaming logfmt parser and per-route latency stats."""
import math


def parse_logfmt_line(line):
    """Parse one logfmt line. Returns a dict of string values, or None if malformed."""
    if not isinstance(line, str):
        return None
    s = line.strip()
    if not s:
        return None
    out = {}
    i = 0
    n = len(s)
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        key_start = i
        while i < n and not s[i].isspace() and s[i] not in ('=', '"'):
            i += 1
        if i == key_start:
            return None
        key = s[key_start:i]
        if i >= n or s[i] != "=":
            return None
        i += 1
        if i < n and s[i] == '"':
            i += 1
            chars = []
            closed = False
            while i < n:
                ch = s[i]
                if ch == "\\":
                    if i + 1 >= n:
                        return None
                    nxt = s[i + 1]
                    if nxt not in ('"', "\\"):
                        return None
                    chars.append(nxt)
                    i += 2
                elif ch == '"':
                    i += 1
                    closed = True
                    break
                else:
                    chars.append(ch)
                    i += 1
            if not closed:
                return None
            if i < n and not s[i].isspace():
                return None
            value = "".join(chars)
        else:
            vstart = i
            while i < n and not s[i].isspace():
                if s[i] == '"':
                    return None
                i += 1
            if i == vstart:
                return None
            value = s[vstart:i]
        out[key] = value
    return out if out else None


def _parse_status(text):
    if not text or not text.isdigit():
        return None
    value = int(text)
    if value < 100 or value > 599:
        return None
    return value


def _parse_latency(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _nearest_rank(sorted_values, pct):
    n = len(sorted_values)
    rank = (pct * n + 99) // 100
    if rank < 1:
        rank = 1
    return float(sorted_values[rank - 1])


def summarize_logs(lines):
    """Single-pass summary of an iterable/iterator of logfmt lines."""
    routes = {}
    malformed = 0
    for line in lines:
        rec = parse_logfmt_line(line)
        if rec is None:
            malformed += 1
            continue
        route = rec.get("route")
        status_text = rec.get("status")
        latency_text = rec.get("latency_ms")
        if not route or status_text is None or latency_text is None:
            malformed += 1
            continue
        status = _parse_status(status_text)
        latency = _parse_latency(latency_text)
        if status is None or latency is None:
            malformed += 1
            continue
        bucket = routes.setdefault(route, {"latencies": [], "errors": 0})
        bucket["latencies"].append(latency)
        if status >= 500:
            bucket["errors"] += 1
    out = {}
    for route in sorted(routes):
        bucket = routes[route]
        lats = sorted(bucket["latencies"])
        n = len(lats)
        out[route] = {
            "count": n,
            "error_rate": bucket["errors"] / n,
            "p50": _nearest_rank(lats, 50),
            "p95": _nearest_rank(lats, 95),
        }
    return {"routes": out, "malformed": malformed}
'''

LOG_TESTS = r'''
def htest_1():
    assert parse_logfmt_line("level=info route=/api/users status=200 latency_ms=12") == {
        "level": "info", "route": "/api/users", "status": "200", "latency_ms": "12"
    }
    line = 'msg="hello world" path="/a?x=1&y=2" note="say \\"hi\\" and \\\\"'
    assert parse_logfmt_line(line) == {
        "msg": "hello world", "path": "/a?x=1&y=2", "note": 'say "hi" and \\'
    }
    assert parse_logfmt_line('  a=1\tb=""   a=2  ') == {"a": "2", "b": ""}
    assert parse_logfmt_line("k=a=b") == {"k": "a=b"}


def htest_2():
    bad_lines = [
        "", "   ", "bare", "=x", "a=", 'a="unterminated', 'a="x"b=1',
        'a="bad\\q"', 'a="trailing\\', 'a= "x"', 'a="x" b',
    ]
    for bad in bad_lines:
        assert parse_logfmt_line(bad) is None, repr(bad)


def htest_3():
    lines = []
    for i in range(1, 21):
        status = 500 if i <= 5 else 200
        route = '"/a"' if i == 1 else "/a"
        lines.append(f'route={route} status={status} latency_ms={i}')
    lines.extend([
        "route=/b status=200 latency_ms=40",
        'route=/b status=500 latency_ms=10',
        "route=/b status=404 latency_ms=30",
        "route=/b status=503 latency_ms=20",
        'route="/c" status=500 latency_ms=0',
        "not logfmt",
        "route=/a status=abc latency_ms=5",
        "route=/a latency_ms=5",
        "status=200 latency_ms=5",
        "route= status=200 latency_ms=5",
        "route=/a status=999 latency_ms=5",
        "route=/a status=200 latency_ms=-1",
        "route=/a status=200 latency_ms=nan",
        "route=/a status=200 latency_ms=abc",
        "route=/a status=200 latency_ms=5 extra",
        'route=/a status=200 latency_ms=5 msg="unterminated',
        'route="" status=200 latency_ms=5',
    ])
    gen = (ln for ln in lines)
    got = summarize_logs(gen)
    want = {
        "routes": {
            "/a": {"count": 20, "error_rate": 0.25, "p50": 10.0, "p95": 19.0},
            "/b": {"count": 4, "error_rate": 0.5, "p50": 20.0, "p95": 40.0},
            "/c": {"count": 1, "error_rate": 1.0, "p50": 0.0, "p95": 0.0},
        },
        "malformed": 12,
    }
    assert got == want, got
    assert summarize_logs(iter([])) == {"routes": {}, "malformed": 0}
    assert summarize_logs(iter(["bad", "also bad"])) == {"routes": {}, "malformed": 2}


def htest_4():
    class OnePass:
        def __init__(self, items):
            self._items = items
            self._started = False

        def __iter__(self):
            if self._started:
                raise AssertionError("iterated more than once")
            self._started = True
            return iter(self._items)

    src = OnePass(["route=/x status=500 latency_ms=5", "route=/x status=200 latency_ms=15"])
    got = summarize_logs(src)
    assert got == {
        "routes": {"/x": {"count": 2, "error_rate": 0.5, "p50": 5.0, "p95": 15.0}},
        "malformed": 0,
    }, got
'''

LOG_PROMPT = (
    "Fix the bugs in this Python module. Keep `parse_logfmt_line(line)` and `summarize_logs(lines)`. "
    "Return the complete fixed module in one fenced code block, standard library only.\n\n"
    "logfmt rules:\n"
    "- A line is whitespace-separated `key=value` pairs (spaces/tabs, leading/trailing whitespace allowed).\n"
    "- An unquoted value is non-empty and contains no whitespace or `\"` (it may contain `=`). A double-quoted "
    "value may contain spaces, `=`, and the escapes `\\\"` (quote) and `\\\\` (backslash); any other backslash "
    "escape, unterminated quote, or text immediately after the closing quote makes the line malformed.\n"
    "- Keys are non-empty. Missing `=`, empty key, empty unquoted value, bare tokens, or blank lines are malformed. "
    "`parse_logfmt_line` returns a `dict[str, str]` (last duplicate key wins) or `None` for malformed input; "
    "it must never raise on arbitrary input.\n\n"
    "`summarize_logs(lines)` must accept any iterable/iterator/generator in a SINGLE pass (do not call `len`, "
    "index, or iterate twice). Skip and count every malformed line. A line is valid only if it parses and has a "
    "non-empty `route`, integer `status` in 100..599, and finite non-negative numeric `latency_ms`; otherwise "
    "it is malformed. Return exactly:\n"
    "`{\"routes\": {route: {\"count\": int, \"error_rate\": float, \"p50\": float, \"p95\": float}}, "
    "\"malformed\": int}`\n"
    "with route keys sorted. `error_rate` is the fraction of that route's requests with `status >= 500`. "
    "`p50` and `p95` are nearest-rank percentiles over sorted latencies (1-indexed rank = ceil(p/100 * n)).\n\n"
    "Buggy starter:\n```python\n" + LOG_BUGGY + "```\n"
)

_LOG_PARTIAL = patch_source(
    LOG_BUGGY,
    [
        ("    if len(lines) == 0:\n", "    if not lines:\n"),
    ],
)


# ======================================================================================
# Task table + self-test
# ======================================================================================


def score_ts_state_machine(msg: dict[str, Any]) -> tuple[bool, float, str]:
    code = extract_ts_code(msg.get("content") or "", required_symbol="applyEvents")
    if not code.strip():
        return False, 0.0, "no code in response"
    return run_ts_tests(code, TS_TESTS)


def _chat_task(task_id: str, prompt: str, scorer, gold: str, wrong: list[str]) -> dict[str, Any]:
    return {
        "id": task_id,
        "category": "coding",
        "subcat": "single_shot",
        "kind": "chat",
        "messages": [{"role": "user", "content": prompt}],
        "scorer": scorer,
        "self_test": {"gold": gold, "wrong": wrong},
    }


TASKS: list[dict[str, Any]] = [
    _chat_task(
        "vc_regex_escape",
        GLOB_PROMPT,
        code_scorer(GLOB_TESTS),
        [fence(GLOB_GOLD)],
        [fence(GLOB_BUGGY), fence(_GLOB_PARTIAL)],
    ),
    _chat_task(
        "vc_sql_ledger",
        SQL_PROMPT,
        code_scorer(SQL_TESTS),
        [fence(SQL_GOLD)],
        [fence(SQL_BUGGY), fence(_SQL_PARTIAL)],
    ),
    _chat_task(
        "vc_async_limiter",
        ASYNC_PROMPT,
        code_scorer(ASYNC_TESTS),
        [fence(ASYNC_GOLD)],
        [fence(ASYNC_BUGGY), fence(_ASYNC_PARTIAL)],
    ),
    _chat_task(
        "vc_patch_apply",
        PATCH_PROMPT,
        code_scorer(PATCH_TESTS),
        [fence(PATCH_GOLD)],
        [fence(PATCH_BUGGY), fence(_PATCH_PARTIAL)],
    ),
    _chat_task(
        "vc_ts_state_machine",
        TS_PROMPT,
        score_ts_state_machine,
        [fence_ts(TS_GOLD)],
        [fence_ts(TS_BUGGY), fence_ts(_TS_PARTIAL)],
    ),
    _chat_task(
        "vc_log_parser_stream",
        LOG_PROMPT,
        code_scorer(LOG_TESTS),
        [fence(LOG_GOLD)],
        [fence(LOG_BUGGY), fence(_LOG_PARTIAL)],
    ),
]


def self_test() -> int:
    checks = 0
    failures: list[str] = []
    print(f"self-test: {len(TASKS)} tasks")
    for task in TASKS:
        required = {"id", "category", "subcat", "kind", "messages", "scorer", "self_test"}
        missing = required - set(task)
        if missing:
            failures.append(f"{task.get('id', '?')}: missing keys {sorted(missing)}")
            continue
        st = task["self_test"]
        if not st.get("gold") or len(st.get("wrong", [])) < 2:
            failures.append(f"{task['id']}: needs >=1 gold and >=2 wrong self_test cases")
            continue
        task_checks = 0
        task_failures = 0
        for kind, want in (("gold", True), ("wrong", False)):
            for i, text in enumerate(st[kind]):
                checks += 1
                task_checks += 1
                msg = {"role": "assistant", "content": text}
                try:
                    passed, score, detail = task["scorer"](msg)
                except Exception as exc:  # noqa: BLE001 - report, keep running
                    passed, score, detail = False, 0.0, f"scorer raised {type(exc).__name__}: {exc}"
                if passed != want:
                    task_failures += 1
                    failures.append(
                        f"{task['id']} {kind}#{i}: expected pass={want}, got pass={passed} "
                        f"(score={score}, {detail})"
                    )
        status = "ok  " if task_failures == 0 else "FAIL"
        print(f"{status} {task['id']:<22} {task_checks} cases")
    if failures:
        print(f"FAILED: {len(failures)} of {checks} checks")
        for line in failures:
            print("  -", line)
        return 1
    print(f"PASSED: all {checks} checks ({len(TASKS)} tasks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(self_test())
