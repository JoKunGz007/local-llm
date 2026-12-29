#!/usr/bin/env python3
"""Self-contained stdlib-only local-docs grounding MCP server (stdio JSON-RPC 2.0).

Indexes allowed text files under --root into SQLite FTS5 and exposes four tools:
  search_docs, read_doc, list_docs, verify_quote

Usage:
  python tools/grounding-mcp/local_docs_mcp.py --root <dir> [--extensions .md,.txt,.py]
      [--db <path_or_:memory:>] [--max-file-bytes 1048576]

Stdout is reserved for newline-delimited JSON-RPC messages; logs go to stderr.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "local-docs-grounding-mcp"
SERVER_VERSION = "0.1.0"

DEFAULT_EXTENSIONS = (".md", ".txt", ".py")
FORBIDDEN_DIRS = frozenset({
    "data", "out", ".tmp", ".git", "node_modules", ".venv",
    "models", "packs", "bin",
})
CHUNK_LINES = 40
CHUNK_OVERLAP = 5
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
DEFAULT_MAX_FILE_BYTES = 1024 * 1024

STRICT_GROUNDING_PROMPT = (
    "You are a strictly grounded assistant. For any factual or documentation question, "
    "call the provided tools (search_docs, read_doc, list_docs, verify_quote) and answer "
    "only from their returned content; never invent facts from memory. Cite every factual "
    "claim as path:start-end (for example docs/setup.md:12-18). If the retrieved sources "
    "do not contain the fact, say plainly that the fact was not found in the retrieved "
    "sources and do not guess. If multiple retrieved passages match, list them and ask "
    "which the user means. If a tool returns an argument or format error that can be fixed "
    "from the user's message, retry once with corrected arguments."
)


class DocError(Exception):
    """A user-facing tool error (bad path, bad arguments, missing file)."""


# --------------------------------------------------------------------------------------
# Path safety
# --------------------------------------------------------------------------------------
def _validate_resolved_file(root: Path, resolved: Path, extensions: set[str]) -> str:
    """Validate that `resolved` is an allowed file under `root`, returning its relative path.

    Shared by explicit path requests and directory indexing so both apply the same policy:
    strictly under root, no dot-prefixed or forbidden components, allowed extension, and an
    existing regular file.
    """
    root = root.resolve()
    try:
        rel_res = resolved.relative_to(root)
    except ValueError:
        raise DocError(f"path resolves outside the configured root: {resolved}") from None
    if not rel_res.parts:
        raise DocError(f"path does not name a file: {resolved}")
    for part in rel_res.parts:
        if part.startswith("."):
            raise DocError(f"path contains an ignored component: {rel_res.as_posix()!r}")
        if part.lower() in FORBIDDEN_DIRS:
            raise DocError(f"path is inside an ignored directory: {rel_res.as_posix()!r}")
    if resolved.suffix.lower() not in extensions:
        raise DocError(f"file extension is not allowed: {rel_res.as_posix()!r}")
    if not resolved.exists() or not resolved.is_file():
        raise DocError(f"file not found under root: {rel_res.as_posix()!r}")
    return rel_res.as_posix()


def resolve_doc_path(
    root: Path, rel: str, extensions: set[str]
) -> tuple[Path, str]:
    """Resolve a requested relative path under root, rejecting traversal and symlink escapes."""
    if not isinstance(rel, str) or not rel.strip():
        raise DocError("path is required")
    raw = rel.strip()
    if ":" in raw:
        raise DocError(f"NTFS alternate data streams are not allowed: {rel!r}")
    p = Path(raw)
    if p.is_absolute() or p.anchor or raw.startswith(("/", "\\")):
        raise DocError(f"absolute paths are not allowed: {rel!r}")
    if any(part == ".." for part in p.parts):
        raise DocError(f"path traversal ('..') is not allowed: {rel!r}")
    root = root.resolve()
    candidate = (root / p).resolve()
    rel_res = _validate_resolved_file(root, candidate, extensions)
    return candidate, rel_res


def is_ignored_dir(name: str) -> bool:
    return name.startswith(".") or name.lower() in FORBIDDEN_DIRS


def read_text_file(path: Path, max_bytes: int) -> str | None:
    """Read a text file, returning None for binary or oversized files."""
    try:
        size = path.stat().st_size
        if size > max_bytes:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------------------
def chunk_text(rel_path: str, text: str) -> list[tuple[str, str, int, int, str]]:
    """Split text into heading-aware or fixed-line chunks with overlap."""
    lines = text.splitlines()
    if not lines:
        return []
    sections: list[tuple[str, list[tuple[int, str]]]] = []
    if Path(rel_path).suffix.lower() == ".md":
        cur_sec = ""
        cur: list[tuple[int, str]] = []
        for i, line in enumerate(lines, 1):
            m = HEADING_RE.match(line)
            if m:
                if cur:
                    sections.append((cur_sec, cur))
                cur_sec = m.group(2).strip()
                cur = [(i, line)]
            else:
                cur.append((i, line))
        if cur:
            sections.append((cur_sec, cur))
    else:
        sections = [("", list(enumerate(lines, 1)))]

    chunks: list[tuple[str, str, int, int, str]] = []
    step = CHUNK_LINES - CHUNK_OVERLAP
    for sec, items in sections:
        if not items:
            continue
        start = 0
        while start < len(items):
            end = min(start + CHUNK_LINES, len(items))
            window = items[start:end]
            content = "\n".join(t for _, t in window)
            chunks.append((rel_path, sec, window[0][0], window[-1][0], content))
            if end >= len(items):
                break
            start += step
    return chunks


def build_fts_query(query: str) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression (or '' if empty)."""
    terms = TOKEN_RE.findall(query or "")
    # Deduplicate while keeping order.
    seen: set[str] = set()
    uniq: list[str] = []
    for t in terms:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(t.replace('"', '""'))
    if not uniq:
        return ""
    return " OR ".join(f'"{t}"' for t in uniq)


# --------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------
class LocalDocsIndex:
    def __init__(
        self,
        root: str | Path,
        extensions: Iterable[str] = DEFAULT_EXTENSIONS,
        db_path: str = ":memory:",
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise DocError(f"--root is not a directory: {self.root}")
        exts = [e.strip().lower() for e in extensions if e.strip()]
        if not exts:
            exts = list(DEFAULT_EXTENSIONS)
        self.extensions = {e if e.startswith(".") else "." + e for e in exts}
        self.db_path = db_path or ":memory:"
        self.max_file_bytes = max(1, int(max_file_bytes))
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self.indexed_files = 0
        self.indexed_chunks = 0
        self.build()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute("DROP TABLE IF EXISTS chunks")
        cur.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5("
            "doc_path, section, start_line UNINDEXED, end_line UNINDEXED, content, "
            "tokenize='unicode61')"
        )
        self.conn.commit()

    def _iter_allowed_files(self) -> list[tuple[str, Path]]:
        found: list[tuple[str, Path]] = []
        seen_dirs: set[Path] = {self.root.resolve()}
        seen_files: set[Path] = set()
        stack = [self.root]
        while stack:
            d = stack.pop()
            try:
                entries = sorted(d.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for entry in entries:
                name = entry.name
                if name.startswith("."):
                    continue
                try:
                    is_link = entry.is_symlink()
                    is_junction = bool(
                        hasattr(entry, "is_junction") and entry.is_junction()
                    )
                    if entry.is_dir():
                        # Never follow directory symlinks/junctions (cycle + escape risk).
                        if is_link or is_junction or is_ignored_dir(name):
                            continue
                        resolved_dir = entry.resolve()
                        if resolved_dir in seen_dirs:
                            continue
                        seen_dirs.add(resolved_dir)
                        stack.append(entry)
                        continue
                    if not entry.is_file():
                        continue
                    resolved = entry.resolve()
                    rel = _validate_resolved_file(
                        self.root, resolved, self.extensions
                    )
                except (OSError, DocError):
                    continue
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                found.append((rel, resolved))
        found.sort(key=lambda item: item[0])
        return found

    def build(self) -> None:
        rows: list[tuple[str, str, int, int, str]] = []
        files = 0
        for rel, path in self._iter_allowed_files():
            text = read_text_file(path, self.max_file_bytes)
            if text is None:
                continue
            chunks = chunk_text(rel, text)
            if not chunks:
                continue
            files += 1
            for doc_path, section, start_line, end_line, content in chunks:
                rows.append((doc_path, section, start_line, end_line, content))
        with self.conn:
            self.conn.executemany(
                "INSERT INTO chunks(doc_path, section, start_line, end_line, content) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
        self.indexed_files = files
        self.indexed_chunks = len(rows)
        print(
            f"[local-docs-mcp] indexed {files} files, {len(rows)} chunks from {self.root}",
            file=sys.stderr,
        )

    # --- Tools -------------------------------------------------------------------------
    def search_docs(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not isinstance(query, str):
            raise DocError("query must be a string")
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = 5
        limit = max(1, min(limit, 50))
        expr = build_fts_query(query)
        if not expr:
            return []
        sql = (
            "SELECT doc_path, section, start_line, end_line, "
            "snippet(chunks, 4, '[', ']', '...', 16) AS snippet, "
            "bm25(chunks) AS rank "
            "FROM chunks WHERE chunks MATCH ? ORDER BY rank LIMIT ?"
        )
        try:
            cur = self.conn.execute(sql, (expr, limit))
            rows = cur.fetchall()
        except sqlite3.OperationalError as exc:
            print(f"[local-docs-mcp] search error for {query!r}: {exc}", file=sys.stderr)
            return []
        return [
            {
                "doc_path": r["doc_path"],
                "section": r["section"],
                "start_line": int(r["start_line"]),
                "end_line": int(r["end_line"]),
                "snippet": r["snippet"],
                "score": round(-float(r["rank"]), 6),
            }
            for r in rows
        ]

    def read_doc(self, path: str, start_line: int = 1, end_line: int = 120) -> dict[str, Any]:
        resolved, rel = resolve_doc_path(self.root, path, self.extensions)
        text = read_text_file(resolved, self.max_file_bytes)
        if text is None:
            raise DocError(
                f"file is binary or exceeds {self.max_file_bytes} bytes: {path!r}"
            )
        lines = text.splitlines()
        total = len(lines)
        try:
            start = int(start_line)
            end = int(end_line)
        except (TypeError, ValueError):
            raise DocError("start_line and end_line must be integers") from None
        if total == 0:
            return {
                "path": rel, "start_line": 1, "end_line": 0,
                "total_lines": 0, "content": "",
            }
        start = max(1, min(start, total))
        end = max(start, min(end, total))
        slice_lines = lines[start - 1:end]
        numbered = "\n".join(f"{n}: {line}" for n, line in enumerate(slice_lines, start))
        return {
            "path": rel,
            "start_line": start,
            "end_line": end,
            "total_lines": total,
            "content": numbered,
        }

    def list_docs(self, prefix: str = "") -> dict[str, Any]:
        if prefix is None:
            prefix = ""
        if not isinstance(prefix, str):
            raise DocError("prefix must be a string")
        norm_prefix = prefix.replace("\\", "/")
        files: list[dict[str, Any]] = []
        for rel, path in self._iter_allowed_files():
            if norm_prefix and not rel.startswith(norm_prefix):
                continue
            text = read_text_file(path, self.max_file_bytes)
            if text is None:
                # Skip binary/oversized files so list_docs matches what is indexed.
                continue
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            files.append({"path": rel, "lines": len(text.splitlines()), "bytes": size})
        return {"files": files}

    def verify_quote(self, path: str, quote: str) -> dict[str, Any]:
        if not isinstance(quote, str) or not quote.strip():
            raise DocError("quote must be a non-empty string")
        resolved, rel = resolve_doc_path(self.root, path, self.extensions)
        text = read_text_file(resolved, self.max_file_bytes)
        if text is None:
            raise DocError(
                f"file is binary or exceeds {self.max_file_bytes} bytes: {path!r}"
            )

        line_starts = [0]
        for m in re.finditer("\n", text):
            line_starts.append(m.end())

        def line_of(pos: int) -> int:
            return bisect.bisect_right(line_starts, pos)

        idx = text.find(quote)
        if idx != -1:
            return {
                "path": rel,
                "found": True,
                "match_type": "exact",
                "start_line": line_of(idx),
                "end_line": line_of(idx + len(quote) - 1),
            }

        norm_chars: list[str] = []
        norm_pos: list[int] = []
        in_space = False
        for i, ch in enumerate(text):
            if ch.isspace():
                if not in_space and norm_chars:
                    norm_chars.append(" ")
                    norm_pos.append(i)
                in_space = True
            else:
                norm_chars.append(ch)
                norm_pos.append(i)
                in_space = False
        norm_text = "".join(norm_chars)
        norm_quote = re.sub(r"\s+", " ", quote).strip()
        lead_ws = bool(quote) and quote[0].isspace()
        trail_ws = bool(quote) and quote[-1].isspace()
        nidx = -1
        if norm_quote:
            search_from = 0
            while True:
                cand = norm_text.find(norm_quote, search_from)
                if cand == -1:
                    break
                ok = True
                if lead_ws and cand > 0 and norm_text[cand - 1] != " ":
                    ok = False
                end_after = cand + len(norm_quote)
                if trail_ws and end_after < len(norm_text) and norm_text[end_after] != " ":
                    ok = False
                if ok:
                    nidx = cand
                    break
                search_from = cand + 1
        if nidx != -1 and nidx + len(norm_quote) <= len(norm_pos):
            start_pos = norm_pos[nidx]
            end_pos = norm_pos[nidx + len(norm_quote) - 1]
            return {
                "path": rel,
                "found": True,
                "match_type": "normalized",
                "start_line": line_of(start_pos),
                "end_line": line_of(end_pos),
            }
        return {
            "path": rel,
            "found": False,
            "match_type": "none",
            "start_line": None,
            "end_line": None,
        }

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self) -> "LocalDocsIndex":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# --------------------------------------------------------------------------------------
# MCP tool schemas
# --------------------------------------------------------------------------------------
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_docs",
        "description": (
            "Search indexed local documents with BM25 ranking. Returns ranked chunks with "
            "doc_path, section, start_line, end_line, snippet and score."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text"},
                "limit": {
                    "type": "integer",
                    "description": "Max chunks to return (default 5)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_doc",
        "description": (
            "Read a line-numbered slice of a document under the configured root. "
            "Rejects '..', absolute paths and symlinks escaping the root."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to --root"},
                "start_line": {"type": "integer", "default": 1},
                "end_line": {"type": "integer", "default": 120},
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_docs",
        "description": "List indexed documents (path, lines, bytes), optionally filtered by prefix.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prefix": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "verify_quote",
        "description": (
            "Verify that a quote appears in a document. Returns found, match_type "
            "(exact|normalized|none), and start_line/end_line."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to --root"},
                "quote": {"type": "string", "description": "Quote to verify"},
            },
            "required": ["path", "quote"],
        },
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}


def call_tool(index: LocalDocsIndex, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "search_docs":
        return index.search_docs(
            arguments.get("query", ""), arguments.get("limit", 5)
        )
    if name == "read_doc":
        return index.read_doc(
            arguments.get("path", ""),
            arguments.get("start_line", 1),
            arguments.get("end_line", 120),
        )
    if name == "list_docs":
        return index.list_docs(arguments.get("prefix", ""))
    if name == "verify_quote":
        return index.verify_quote(arguments.get("path", ""), arguments.get("quote", ""))
    raise DocError(f"unknown tool: {name}")


# --------------------------------------------------------------------------------------
# JSON-RPC / MCP stdio transport
# --------------------------------------------------------------------------------------
def make_response(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def make_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class McpServer:
    def __init__(self, index: LocalDocsIndex) -> None:
        self.index = index
        self.tools = TOOLS

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return make_error(None, -32600, "Invalid Request")
        method = msg.get("method")
        req_id = msg.get("id", None)
        is_notification = "id" not in msg
        raw_params = msg.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif not isinstance(raw_params, dict):
            return None if is_notification else make_error(req_id, -32602, "Invalid params")
        else:
            params = raw_params

        if not isinstance(method, str):
            if is_notification:
                return None
            return make_error(req_id, -32600, "Invalid Request")

        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
            return None if is_notification else make_response(req_id, result)

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None

        if method == "ping":
            return None if is_notification else make_response(req_id, {})

        if method == "tools/list":
            if is_notification:
                return None
            return make_response(req_id, {"tools": self.tools})

        if method == "tools/call":
            if is_notification:
                return None
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(name, str) or name not in TOOL_NAMES:
                return make_error(req_id, -32602, f"Unknown tool: {name!r}")
            if not isinstance(arguments, dict):
                return make_response(req_id, {
                    "content": [{"type": "text", "text": "arguments must be an object"}],
                    "isError": True,
                })
            try:
                result = call_tool(self.index, name, arguments)
            except DocError as exc:
                return make_response(req_id, {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                })
            except Exception as exc:  # defensive: never crash the server loop
                print(f"[local-docs-mcp] tool {name} failed: {exc!r}", file=sys.stderr)
                return make_response(req_id, {
                    "content": [{"type": "text", "text": f"Internal error: {exc}"}],
                    "isError": True,
                })
            return make_response(req_id, {
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                "isError": False,
            })

        if is_notification:
            return None
        return make_error(req_id, -32601, f"Method not found: {method}")

    # --- Transport ---------------------------------------------------------------------
    def _read_message(self, stream) -> tuple[Any, bool] | None:
        """Read one message from a binary stream.

        Returns (payload, is_framed) or None on EOF. Supports both newline-delimited JSON
        and LSP/MCP Content-Length framing.
        """
        first = stream.readline()
        while first and first.strip() == b"":
            first = stream.readline()
        if not first:
            return None
        line = first.strip()
        # Header-style framing: read headers until the blank line, grab Content-Length.
        if b":" in line and not line.startswith(b"{"):
            headers: dict[str, str] = {}
            cur = line
            while cur:
                if b":" in cur:
                    k, v = cur.split(b":", 1)
                    headers[k.strip().lower().decode("ascii", "ignore")] = v.strip().decode(
                        "ascii", "ignore"
                    )
                nxt = stream.readline()
                if not nxt:
                    break
                cur = nxt.strip()
            cl = headers.get("content-length")
            if cl is None:
                return {"__parse_error__": True}, True
            try:
                length = int(cl)
            except ValueError:
                return {"__parse_error__": True}, True
            if length <= 0:
                return {"__parse_error__": True}, True
            body = b""
            while len(body) < length:
                chunk = stream.read(length - len(body))
                if not chunk:
                    break
                body += chunk
            try:
                return json.loads(body.decode("utf-8")), True
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {"__parse_error__": True}, True
        try:
            return json.loads(line.decode("utf-8")), False
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"__parse_error__": True}, False

    def serve_forever(self, stdin=None, stdout=None) -> None:
        in_stream = stdin if stdin is not None else sys.stdin.buffer
        out_stream = stdout if stdout is not None else sys.stdout.buffer
        while True:
            try:
                item = self._read_message(in_stream)
            except (KeyboardInterrupt, EOFError):
                break
            if item is None:
                break
            msg, framed = item
            if isinstance(msg, dict) and msg.get("__parse_error__"):
                resp: dict[str, Any] | None = make_error(None, -32700, "Parse error")
            else:
                resp = self.handle_message(msg)
            if resp is not None:
                payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                if framed:
                    header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                    out_stream.write(header + payload)
                else:
                    out_stream.write(payload + b"\n")
                out_stream.flush()


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_extensions(value: str) -> list[str]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts or list(DEFAULT_EXTENSIONS)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Local-docs grounding MCP server (stdio JSON-RPC 2.0, stdlib only)."
    )
    p.add_argument("--root", required=True, help="Directory to index and serve")
    p.add_argument(
        "--extensions",
        default=".md,.txt,.py",
        help="Comma-separated file extensions to index (default: .md,.txt,.py)",
    )
    p.add_argument(
        "--db",
        default=":memory:",
        help="SQLite DB path (default: :memory:)",
    )
    p.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help="Skip files larger than this many bytes (default: 1048576)",
    )
    p.add_argument(
        "--index-only",
        action="store_true",
        help="Build the index and print a JSON summary, then exit",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        index = LocalDocsIndex(
            root=args.root,
            extensions=parse_extensions(args.extensions),
            db_path=args.db,
            max_file_bytes=args.max_file_bytes,
        )
    except DocError as exc:
        print(f"[local-docs-mcp] error: {exc}", file=sys.stderr)
        return 2
    if args.index_only:
        print(json.dumps({
            "root": str(index.root),
            "files": index.indexed_files,
            "chunks": index.indexed_chunks,
        }))
        index.close()
        return 0
    server = McpServer(index)
    try:
        server.serve_forever()
    finally:
        index.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
