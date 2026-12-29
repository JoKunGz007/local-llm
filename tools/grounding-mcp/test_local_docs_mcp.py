"""Unit + stdio tests for tools/grounding-mcp/local_docs_mcp.py.

Run: python -m unittest discover -s tools/grounding-mcp -p "test_*.py" -v
"""
from __future__ import annotations

import io
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import local_docs_mcp as ldm  # noqa: E402

SCRIPT = HERE / "local_docs_mcp.py"

GUIDE_MD = """# Stormglass Guide

Intro paragraph about the stormglass harness.

## Quantization Pipeline

The quantization pipeline converts weights into compact blocks.
Calibration runs on a held-out set before export.

### Details

Export produces a `.gguf` artifact with metadata headers.
The solver retries transient failures three times.

## Operations

Use the pipeline runner to rebuild cached shards.
"""

NOTES_TXT = """alpha bravo charlie
second line mentions stormglass details
third line delta echo foxtrot
"""

SECRET_MD = "# Secret\n\nThis data file must never be indexed: uniquesecretdata\n"
GIT_CONFIG_MD = "# Git\n\ngit internal thing uniquegitdata\n"


class TempRootCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "root"
        self.outside = base / "outside"
        self.root.mkdir()
        self.outside.mkdir()

        (self.root / "guide.md").write_text(GUIDE_MD, encoding="utf-8", newline="\n")
        (self.root / "notes.txt").write_text(NOTES_TXT, encoding="utf-8")
        (self.root / "data").mkdir()
        (self.root / "data" / "secret.md").write_text(SECRET_MD, encoding="utf-8")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config.md").write_text(GIT_CONFIG_MD, encoding="utf-8")
        (self.root / "out").mkdir()
        (self.root / "out" / "generated.md").write_text("# Generated\n\noutdirtext\n", encoding="utf-8")
        (self.root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "nested.txt").write_text("nested file content here\n", encoding="utf-8")
        self.outside_secret = self.outside / "secret.txt"
        self.outside_secret.write_text("top secret outside content\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_index(self) -> ldm.LocalDocsIndex:
        idx = ldm.LocalDocsIndex(
            root=self.root, extensions=[".md", ".txt"], db_path=":memory:"
        )
        self.addCleanup(idx.close)
        return idx


class TestIndexing(TempRootCase):
    def test_indexes_only_allowed_files(self) -> None:
        idx = self.make_index()
        files = {f["path"] for f in idx.list_docs()["files"]}
        self.assertIn("guide.md", files)
        self.assertIn("notes.txt", files)
        self.assertIn("sub/nested.txt", files)
        for f in files:
            self.assertFalse(f.startswith("data/"), f"data/ leaked: {f}")
            self.assertFalse(f.startswith(".git/"), f".git/ leaked: {f}")
            self.assertFalse(f.startswith("out/"), f"out/ leaked: {f}")
        self.assertNotIn("image.png", files)
        self.assertEqual(idx.indexed_files, 3)

        results = idx.search_docs("uniquesecretdata")
        self.assertEqual(results, [])
        results = idx.search_docs("uniquegitdata")
        self.assertEqual(results, [])
        results = idx.search_docs("outdirtext")
        self.assertEqual(results, [])

    def test_search_docs_relevance_and_sanitization(self) -> None:
        idx = self.make_index()
        hits = idx.search_docs("quantization pipeline", limit=5)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["doc_path"], "guide.md")
        self.assertEqual(hits[0]["section"], "Quantization Pipeline")
        for key in ("doc_path", "section", "start_line", "end_line", "snippet", "score"):
            self.assertIn(key, hits[0])
        self.assertIn("[", hits[0]["snippet"])

        # Punctuation / FTS operator characters must not raise or match blindly.
        for bad in ['"a-b/c:d*()"', "foo-bar", "a/b", "C++", 'AND OR NOT "', "* ( ) : ^"]:
            res = idx.search_docs(bad)
            self.assertIsInstance(res, list)

        # Empty / whitespace / pure punctuation queries return empty results.
        self.assertEqual(idx.search_docs(""), [])
        self.assertEqual(idx.search_docs("   "), [])
        self.assertEqual(idx.search_docs("*** () :"), [])

    def test_list_docs_prefix(self) -> None:
        idx = self.make_index()
        files = idx.list_docs("sub/")["files"]
        self.assertEqual([f["path"] for f in files], ["sub/nested.txt"])
        self.assertGreater(files[0]["lines"], 0)
        self.assertGreater(files[0]["bytes"], 0)


class TestReadDoc(TempRootCase):
    def test_read_doc_slice_and_clamping(self) -> None:
        idx = self.make_index()
        res = idx.read_doc("guide.md", 2, 4)
        self.assertEqual(res["path"], "guide.md")
        self.assertEqual(res["start_line"], 2)
        self.assertEqual(res["end_line"], 4)
        total = len(GUIDE_MD.splitlines())
        self.assertEqual(res["total_lines"], total)
        lines = res["content"].splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], f"2: {GUIDE_MD.splitlines()[1]}")
        self.assertEqual(lines[2], f"4: {GUIDE_MD.splitlines()[3]}")

        # Out-of-range end clamps to total.
        res = idx.read_doc("guide.md", 1, 99999)
        self.assertEqual(res["end_line"], total)
        # Out-of-range start clamps to last line.
        res = idx.read_doc("guide.md", 99999, 99999)
        self.assertEqual(res["start_line"], total)
        self.assertEqual(res["end_line"], total)
        self.assertEqual(res["content"], f"{total}: {GUIDE_MD.splitlines()[-1]}")
        # Negative start clamps to 1.
        res = idx.read_doc("guide.md", -5, 2)
        self.assertEqual(res["start_line"], 1)
        self.assertEqual(res["end_line"], 2)
        # Reversed range stays safe.
        res = idx.read_doc("guide.md", 5, 2)
        self.assertEqual(res["start_line"], 5)
        self.assertEqual(res["end_line"], 5)


class TestPathTraversal(TempRootCase):
    def _symlink_escape(self) -> Path | None:
        link = self.root / "escape.txt"
        try:
            os.symlink(self.outside_secret, link)
        except (OSError, NotImplementedError):
            return None
        return link

    def test_traversal_rejected_for_read_and_verify(self) -> None:
        idx = self.make_index()
        bad_paths = [
            "../outside/secret.txt",
            "..\\outside\\secret.txt",
            str(self.outside_secret),
            str(self.root / "guide.md"),
            "sub/../../outside/secret.txt",
            "data/secret.md",
            ".git/config.md",
            "",
            "does-not-exist.md",
        ]
        for bad in bad_paths:
            with self.subTest(path=bad):
                with self.assertRaises(ldm.DocError):
                    idx.read_doc(bad)
                with self.assertRaises(ldm.DocError):
                    idx.verify_quote(bad, "top secret")

    def test_symlink_escape_rejected(self) -> None:
        idx = self.make_index()
        link = self._symlink_escape()
        if link is None:
            self.skipTest("symlink creation not permitted on this platform")
        with self.assertRaises(ldm.DocError):
            idx.read_doc("escape.txt")
        with self.assertRaises(ldm.DocError):
            idx.verify_quote("escape.txt", "top secret")
        # Confirm the target itself is unreadable through the API.
        self.assertEqual(idx.search_docs("secret"), [])


class TestIndexBoundaries(TempRootCase):
    def test_symlink_to_data_not_indexed_or_readable(self) -> None:
        link = self.root / "alias.md"
        try:
            os.symlink(self.root / "data" / "secret.md", link)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted on this platform")
        idx = self.make_index()
        files = {f["path"] for f in idx.list_docs()["files"]}
        self.assertNotIn("alias.md", files)
        self.assertNotIn("data/secret.md", files)
        self.assertEqual(idx.search_docs("uniquesecretdata"), [])
        with self.assertRaises(ldm.DocError):
            idx.read_doc("alias.md")
        with self.assertRaises(ldm.DocError):
            idx.verify_quote("alias.md", "uniquesecretdata")

    def test_dotfile_disallowed_extension_and_oversized_are_rejected(self) -> None:
        (self.root / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (self.root / "notes.json").write_text('{"a": 1}\n', encoding="utf-8")
        (self.root / "oversized.md").write_bytes(b"oversized " * 200)
        idx = ldm.LocalDocsIndex(
            root=self.root,
            extensions=[".md", ".txt"],
            db_path=":memory:",
            max_file_bytes=1024,
        )
        self.addCleanup(idx.close)
        files = {f["path"] for f in idx.list_docs()["files"]}
        self.assertIn("guide.md", files)
        self.assertNotIn(".env", files)
        self.assertNotIn("notes.json", files)
        self.assertNotIn("oversized.md", files)
        self.assertEqual(idx.search_docs("oversized"), [])
        for bad in (".env", "notes.json", "oversized.md"):
            with self.subTest(path=bad):
                with self.assertRaises(ldm.DocError):
                    idx.read_doc(bad)
                with self.assertRaises(ldm.DocError):
                    idx.verify_quote(bad, "oversized")

    def test_ntfs_alternate_data_stream_rejected(self) -> None:
        with self.assertRaises(ldm.DocError):
            ldm.resolve_doc_path(
                self.root.resolve(), "guide.md:hidden", {".md", ".txt"}
            )


class TestVerifyQuote(TempRootCase):
    def test_exact_quote(self) -> None:
        idx = self.make_index()
        quote = "The solver retries transient failures three times."
        res = idx.verify_quote("guide.md", quote)
        self.assertTrue(res["found"])
        self.assertEqual(res["match_type"], "exact")
        expected_line = GUIDE_MD.splitlines().index(quote) + 1
        self.assertEqual(res["start_line"], expected_line)
        self.assertEqual(res["end_line"], expected_line)

    def test_exact_multiline_quote(self) -> None:
        idx = self.make_index()
        quote = "The quantization pipeline converts weights into compact blocks.\nCalibration runs on a held-out set before export."
        res = idx.verify_quote("guide.md", quote)
        self.assertTrue(res["found"])
        self.assertEqual(res["match_type"], "exact")
        lines = GUIDE_MD.splitlines()
        self.assertEqual(res["start_line"], lines.index(quote.splitlines()[0]) + 1)
        self.assertEqual(res["end_line"], lines.index(quote.splitlines()[1]) + 1)

    def test_normalized_whitespace_quote(self) -> None:
        idx = self.make_index()
        quote = "  The quantization   pipeline\n\tconverts weights into compact blocks.  "
        res = idx.verify_quote("guide.md", quote)
        self.assertTrue(res["found"])
        self.assertEqual(res["match_type"], "normalized")
        lines = GUIDE_MD.splitlines()
        expected = lines.index("The quantization pipeline converts weights into compact blocks.") + 1
        self.assertEqual(res["start_line"], expected)
        self.assertEqual(res["end_line"], expected)

    def test_crlf_file_lf_multiline_quote(self) -> None:
        (self.root / "crlf.md").write_bytes(
            b"# Title\r\n\r\nAlpha line one.\r\nBeta line two.\r\nGamma line three.\r\n"
        )
        idx = self.make_index()
        res = idx.verify_quote("crlf.md", "Alpha line one.\nBeta line two.")
        self.assertTrue(res["found"])
        self.assertEqual(res["start_line"], 3)
        self.assertEqual(res["end_line"], 4)

    def test_fabricated_quote(self) -> None:
        idx = self.make_index()
        res = idx.verify_quote("guide.md", "This sentence was never written anywhere.")
        self.assertFalse(res["found"])
        self.assertEqual(res["match_type"], "none")
        self.assertIsNone(res["start_line"])
        self.assertIsNone(res["end_line"])


class TestMcpStdio(TempRootCase):
    def test_content_length_framed_roundtrip(self) -> None:
        idx = self.make_index()
        server = ldm.McpServer(idx)
        req = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
        stdin = io.BytesIO(
            f"Content-Length: {len(req)}\r\n\r\n".encode("ascii") + req
        )
        stdout = io.BytesIO()
        server.serve_forever(stdin=stdin, stdout=stdout)
        out = stdout.getvalue()
        header, sep, body = out.partition(b"\r\n\r\n")
        self.assertEqual(sep, b"\r\n\r\n")
        self.assertTrue(header.startswith(b"Content-Length: "), header)
        length = int(header.split(b":", 1)[1].strip())
        self.assertEqual(length, len(body))
        resp = json.loads(body.decode("utf-8"))
        self.assertEqual(resp["id"], 7)
        self.assertEqual(resp["result"], {})

    def test_non_dict_params_returns_invalid_params(self) -> None:
        idx = self.make_index()
        server = ldm.McpServer(idx)
        for bad_params in ([], "x", 3, True):
            with self.subTest(params=bad_params):
                resp = server.handle_message({
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "ping",
                    "params": bad_params,
                })
                self.assertIn("error", resp)
                self.assertEqual(resp["error"]["code"], -32602)

    def test_end_to_end_jsonrpc(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, str(SCRIPT), "--root", str(self.root), "--db", ":memory:"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.outside),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.stdin is not None and proc.stdout is not None
        q: "queue.Queue[str]" = queue.Queue()

        def reader() -> None:
            for raw in proc.stdout:  # type: ignore[union-attr]
                q.put(raw.decode("utf-8", errors="replace").strip())

        t = threading.Thread(target=reader, daemon=True)
        t.start()

        def send(obj: dict) -> None:
            proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            proc.stdin.flush()

        def recv(timeout: float = 15.0) -> dict:
            line = q.get(timeout=timeout)
            return json.loads(line)

        try:
            send({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            })
            init = recv()
            self.assertEqual(init["id"], 1)
            result = init["result"]
            self.assertEqual(result["protocolVersion"], "2024-11-05")
            self.assertEqual(result["serverInfo"]["name"], "local-docs-grounding-mcp")
            self.assertEqual(result["capabilities"], {"tools": {}})

            # Notification: must produce no reply; next reply is for ping.
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            send({"jsonrpc": "2.0", "id": 2, "method": "ping"})
            pong = recv()
            self.assertEqual(pong["id"], 2)
            self.assertEqual(pong["result"], {})

            send({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
            listing = recv()
            names = {t["name"] for t in listing["result"]["tools"]}
            self.assertEqual(names, {"search_docs", "read_doc", "list_docs", "verify_quote"})

            send({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "search_docs", "arguments": {"query": "quantization pipeline"}},
            })
            search_resp = recv()
            self.assertFalse(search_resp["result"].get("isError"))
            chunks = json.loads(search_resp["result"]["content"][0]["text"])
            self.assertTrue(chunks)
            self.assertEqual(chunks[0]["doc_path"], "guide.md")

            send({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "read_doc", "arguments": {"path": "guide.md", "start_line": 1, "end_line": 3}},
            })
            read_resp = recv()
            self.assertFalse(read_resp["result"].get("isError"))
            doc = json.loads(read_resp["result"]["content"][0]["text"])
            self.assertEqual(doc["path"], "guide.md")
            self.assertEqual(doc["start_line"], 1)
            self.assertEqual(doc["end_line"], 3)
            self.assertTrue(doc["content"].startswith("1: # Stormglass Guide"))

            send({
                "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": {
                    "name": "verify_quote",
                    "arguments": {
                        "path": "guide.md",
                        "quote": "The solver retries transient failures three times.",
                    },
                },
            })
            verify_resp = recv()
            self.assertFalse(verify_resp["result"].get("isError"))
            verdict = json.loads(verify_resp["result"]["content"][0]["text"])
            self.assertTrue(verdict["found"])
            self.assertEqual(verdict["match_type"], "exact")

            send({
                "jsonrpc": "2.0", "id": 7, "method": "tools/call",
                "params": {"name": "no_such_tool", "arguments": {}},
            })
            unknown = recv()
            is_rpc_error = "error" in unknown
            is_tool_error = (
                "result" in unknown and bool(unknown["result"].get("isError"))
            )
            self.assertTrue(
                is_rpc_error or is_tool_error,
                f"unknown tool must return JSON-RPC or tool error: {unknown}",
            )

            send({
                "jsonrpc": "2.0", "id": 8, "method": "tools/call",
                "params": {"name": "read_doc", "arguments": {"path": "../outside/secret.txt"}},
            })
            traversal = recv()
            self.assertTrue(traversal["result"].get("isError"))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
