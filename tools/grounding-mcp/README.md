# Grounding MCP servers

Status: current, checked 2026-12-29

Self-contained stdlib tools for grounding local models (`llama-server`, Basalt, PolyStrata
WebUI, any MCP client) against (a) local repo/docs and (b) offline Kiwix Wikipedia ZIMs.

Files:

| File | Purpose |
|---|---|
| `local_docs_mcp.py` | Stdlib-only Python 3.11+ MCP server over stdio (SQLite FTS5 BM25). |
| `test_local_docs_mcp.py` | `unittest`/pytest-compatible unit + stdio JSON-RPC tests. |
| `start-grounding-mcp.ps1` | PowerShell 5.1 launcher (`local` or `kiwix`, optional `-Bridge`). |
| `polystrata-mcp-config.json` | Native `PolyStrata --mcp-config` wiring both `local-docs` and `wikipedia-offline` over stdio (no `supergateway`). |
| `README.md` | This guide. |

## 1. Local docs grounding MCP (`local_docs_mcp.py`)

No pip dependencies (uses `sqlite3` FTS5 + `bm25()`, `json`, `pathlib`, `argparse`, `re`).

```powershell
# Index + serve on stdio
python tools/grounding-mcp/local_docs_mcp.py --root . --extensions .md,.txt,.py --db :memory: --max-file-bytes 1048576

# Index-only sanity check (prints JSON summary, exits)
python tools/grounding-mcp/local_docs_mcp.py --root . --index-only

# Run tests
python -m unittest discover -s tools/grounding-mcp -p "test_*.py" -v
```

Notes:

- `--root` is resolved to a canonical path; indexing skips `.git/`, `data/`, `out/`, `.tmp/`,
  `node_modules/`, `.venv/`, `models/`, `packs/`, `bin/`, all hidden dot-dirs, files over
  `--max-file-bytes` (default 1 MiB) and binary files.
- `read_doc` / `verify_quote` reject `..`, absolute paths and symlinks resolving outside
  `--root`.
- Files are chunked heading-aware (Markdown) or into ~40-line windows with 5-line overlap.
- Query text is tokenized and quoted so FTS5 operators/punctuation (`C++`, `a-b/c:d*()`) or
  empty queries never throw.

Tools exposed:

| Tool | Arguments | Returns |
|---|---|---|
| `search_docs` | `query`, `limit=5` | ranked `{doc_path, section, start_line, end_line, snippet, score}` |
| `read_doc` | `path`, `start_line=1`, `end_line=120` | `{path, start_line, end_line, total_lines, content}` (line-numbered) |
| `list_docs` | `prefix=""` | `{files: [{path, lines, bytes}]}` |
| `verify_quote` | `path`, `quote` | `{path, found, match_type: exact\|normalized\|none, start_line, end_line}` |

`local_docs_mcp.py` also exports `STRICT_GROUNDING_PROMPT` (require tool lookup before
answering factual/doc questions, cite `path:start-end`, say when a fact is not in the
retrieved sources) — prepend it to the model's system prompt.

### stdio (MCP client launches it)

MCP JSON-RPC 2.0 is newline-delimited JSON on stdin/stdout (logs on stderr).

```json
{
  "mcpServers": {
    "local-docs": {
      "command": "python",
      "args": ["tools/grounding-mcp/local_docs_mcp.py", "--root", "."]
    }
  }
}
```

Or via launcher: `start-grounding-mcp.ps1 -Mode local -Root .`

### HTTP bridge for llama-server / Basalt / PolyStrata WebUI

Those clients often expect a streamable-HTTP MCP endpoint. Wrap the stdio server with
[`supergateway`](https://github.com/supercorp-ai/supergateway) (needs Node/npx):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\grounding-mcp\start-grounding-mcp.ps1 -Mode local -Root . -Bridge -Port 8765
# equivalent:
npx -y supergateway --stdio "python tools/grounding-mcp/local_docs_mcp.py --root ." --port 8765 --outputTransport streamableHttp
```

Point the client at `http://127.0.0.1:8765/mcp`.

## 2. Offline Kiwix Wikipedia stack (`openzim-mcp`)

Serves `wikipedia_en_top_nopic` / `wikipedia_th_top_nopic` content from local ZIM files via the
unified `zim_query` MCP tool, with no internet (`openzim-mcp` 3.5+ includes native streamable
HTTP transport, so `supergateway` is not needed).

### Pick and download a ZIM

| ZIM | Size | Use |
|---|---|---|
| `wikipedia_en_top_nopic` | ~3.2–3.5 GB | starter English Wikipedia (top articles, no images) |
| `wikipedia_th_top_nopic` | ~650 MB | starter Thai Wikipedia (top articles, no images) |
| `wikipedia_en_all_nopic` | ~49–56 GB | full English text, no images |

Download directly from the Wikimedia mirror (`https://dumps.wikimedia.org/kiwix/zim/wikipedia/`)
with `fetchbox` (resumable, SHA-256 verified; do not use `curl`/`Invoke-WebRequest`, and avoid
`download.kiwix.org` URLs directly because they return small `.meta4` XML Metalink descriptors
instead of the raw `.zim` binary):

```powershell
New-Item -ItemType Directory -Force D:\zims | Out-Null
fetchbox add https://dumps.wikimedia.org/kiwix/zim/wikipedia/wikipedia_en_top_nopic_2026-12.zim D:\zims\wikipedia_en_top_nopic_2026-12.zim
fetchbox add https://dumps.wikimedia.org/kiwix/zim/wikipedia/wikipedia_th_top_nopic_2026-07.zim D:\zims\wikipedia_th_top_nopic_2026-07.zim
fetchbox run --quiet   # check progress: fetchbox status --json
```

(Check the current dated filenames and `.sha256` checksums under `https://dumps.wikimedia.org/kiwix/zim/wikipedia/` first.)

### Run `openzim-mcp` (stdio)

```powershell
uvx openzim-mcp D:\zims
```

Launcher: `start-grounding-mcp.ps1 -Mode kiwix -ZimDir D:\zims` (validates `ZimDir`,
`*.zim`, `uvx`).

### Run `openzim-mcp` (native streamable HTTP)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\grounding-mcp\start-grounding-mcp.ps1 -Mode kiwix -ZimDir D:\zims -Bridge -Port 8765
# equivalent:
uvx openzim-mcp --transport http --host 127.0.0.1 --port 8765 D:\zims
```

Endpoint: `http://127.0.0.1:8765/mcp` (exposes the `zim_query` tool; verified live E2E against
local `Qwen4` on `Basalt-Ampere v0.11 --kv k8v4` across EN, TH, and absent-topic queries).

### Optional: human web UI with `kiwix-serve`

`kiwix-serve` is only for browsing the ZIM in a browser; MCP clients do not need it.

```powershell
kiwix-serve --port 8080 D:\zims\*.zim
# browse http://127.0.0.1:8080
```

Pair either MCP endpoint with a strict grounding prompt (`STRICT_GROUNDING_PROMPT` in
`local_docs_mcp.py`, or the `--grounding-prompt` style text from `bench_v3.py`) so the model
cites retrieved passages and says when a fact was not found.

## 3. Native `PolyStrata` stdio integration (`--mcp-config`)

`PolyStrata` (`serve.server`) natively launches and supervises stdio MCP servers without
Node/`supergateway`. Pass [polystrata-mcp-config.json](polystrata-mcp-config.json) directly:

```powershell
.venv\polystrata\Scripts\python.exe -m serve.server --engine strata --config <model-cfg.json> --mcp-config d:\Projects\local-llm\tools\grounding-mcp\polystrata-mcp-config.json
```

Requests to `/v1/chat/completions` stay untouched unless they opt in with `"strata_mcp": true`
(both `local-docs` and `wikipedia-offline` also appear in PolyStrata's WebUI Monitor tab).
