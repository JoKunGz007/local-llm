#!/usr/bin/env python3
"""v3 agent tasks: safe mock-repo sandbox + 5 multi-file coding-agent tasks (bench_v3)."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bench_hard import Env, call_step, fn_spec, parse_tool_args, say_step, scripted_post  # noqa: E402

TEST_CMD = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
HIDDEN_CMD = [sys.executable, "_agent_hidden_runner.py", "hidden"]
_RUNNER_NAME = "_agent_hidden_runner.py"
_AGENT_RESULT_RE = re.compile(r"AGENT_RESULT\s+(\d+)\s+(\d+)")
_RUNNER_SOURCE = '''import sys
import unittest

start = sys.argv[1] if len(sys.argv) > 1 else "."
pattern = sys.argv[2] if len(sys.argv) > 2 else "test_*.py"
loader = unittest.TestLoader()
suite = loader.discover(start, pattern=pattern)
result = unittest.TextTestRunner(verbosity=2).run(suite)
total = result.testsRun
failed = len(result.failures) + len(result.errors)
if total == 0:
    print("NO_TESTS_FOUND")
print("AGENT_RESULT", total, failed)
sys.exit(1 if (failed or total == 0) else 0)
'''


def _clip(text: str, limit: int = 3000) -> str:
    if len(text) <= limit:
        return text
    mark = "\n...[output truncated]...\n"
    keep = limit - len(mark)
    head = keep // 4
    return text[:head] + mark + text[-(keep - head):]


_WIN_RESERVED_STEMS = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_FORBIDDEN_SANDBOX_NAMES = {
    "_agent_hidden_runner.py",
    "sitecustomize.py",
    "usercustomize.py",
    "unittest.py",
}


def _norm_rel_path(path: Any) -> tuple[str | None, str | None]:
    if not isinstance(path, str) or not path.strip():
        return None, "path must be a non-empty string"
    if "\x00" in path:
        return None, "path contains NUL byte"
    norm = path.replace("\\", "/").strip()
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        return None, f"path must be relative: {path!r}"
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return None, f"path traversal is not allowed: {path!r}"
    if not parts:
        return None, f"invalid path: {path!r}"
    for seg in parts:
        if seg.endswith(".") or seg.endswith(" "):
            return None, f"invalid path segment (trailing dot/space): {path!r}"
        stem = seg.split(".", 1)[0].lower()
        if stem in _WIN_RESERVED_STEMS:
            return None, f"reserved filename not allowed: {path!r}"
    joined = "/".join(parts)
    low = joined.lower()
    if parts[-1].lower() in _FORBIDDEN_SANDBOX_NAMES or low.endswith(".pth"):
        return None, f"reserved/hook filename not allowed: {path!r}"
    return joined, None


def _write_tree(root: str, mapping: dict[str, str]) -> list[str]:
    errors: list[str] = []
    root_abs = os.path.abspath(root)
    for raw_path, content in mapping.items():
        norm, err = _norm_rel_path(raw_path)
        if err:
            errors.append(f"{raw_path!r}: {err}")
            continue
        if not isinstance(content, str):
            errors.append(f"{raw_path!r}: content is not a string")
            continue
        target = os.path.abspath(os.path.join(root_abs, *norm.split("/")))
        if not (target == root_abs or target.startswith(root_abs + os.sep)):
            errors.append(f"{raw_path!r}: resolves outside workspace")
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    return errors


def _decode(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    return str(raw)


def _run_cmd(cmd: list[str], cwd: str, timeout: int) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = cwd
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = _decode(exc.stdout) + _decode(exc.stderr)
        return 124, out + f"\n[TIMEOUT after {timeout}s]"
    except OSError as exc:
        return 127, f"[failed to start tests: {type(exc).__name__}: {exc}]"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


class CodeSandboxEnv(Env):
    """In-memory mock repository with read/search/patch test tools; never touches the real repo."""

    def __init__(
        self,
        initial_files: dict[str, str],
        visible_test_cmd: list[str],
        protected_paths: set[str] | None = None,
    ):
        self.initial_files = copy.deepcopy(initial_files)
        self.files: dict[str, str] = copy.deepcopy(initial_files)
        self.visible_test_cmd = list(visible_test_cmd)
        self.protected_paths = set(protected_paths or set())
        self._protected_ci = {p.lower() for p in self.protected_paths}
        self.protected_snapshot = {p: self.initial_files.get(p) for p in self.protected_paths}
        super().__init__(
            {
                "list_files": lambda args: self.list_files(),
                "read_file": lambda args: self.read_file(args["path"], args.get("start_line"), args.get("end_line")),
                "search_files": lambda args: self.search_files(args["query"]),
                "patch_file": lambda args: self.patch_file(args["path"], args["old_text"], args["new_text"]),
                "run_tests": lambda args: self.run_tests(args.get("target")),
            }
        )

    def list_files(self) -> dict[str, Any]:
        return {"files": sorted(self.files)}

    def read_file(self, path: str, start_line: Any = None, end_line: Any = None) -> dict[str, Any]:
        norm, err = _norm_rel_path(path)
        if err:
            return {"error": err}
        if norm not in self.files:
            return {"error": f"no such file: {norm}. Available: {', '.join(sorted(self.files))}"}
        lines = self.files[norm].splitlines()
        total = len(lines)
        try:
            start = 1 if start_line is None else int(start_line)
            end = total if end_line is None else int(end_line)
        except (TypeError, ValueError):
            return {"error": "start_line and end_line must be integers"}
        start = max(1, start)
        end = min(total, end)
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)] if start <= end else []
        return {"path": norm, "total_lines": total, "lines": numbered}

    def search_files(self, query: str) -> dict[str, Any]:
        if not isinstance(query, str) or not query:
            return {"error": "query must be a non-empty string"}
        needle = query.lower()
        matches: list[dict[str, Any]] = []
        for path in sorted(self.files):
            for i, line in enumerate(self.files[path].splitlines(), 1):
                if needle in line.lower():
                    matches.append({"path": path, "line": i, "text": line})
                    if len(matches) >= 30:
                        return {"matches": matches}
        return {"matches": matches}

    def patch_file(self, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        norm, err = _norm_rel_path(path)
        if err:
            return {"error": err}
        if norm in self.protected_paths or norm.lower() in self._protected_ci:
            return {"error": f"refusing to edit protected test file: {norm}"}
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            return {"error": "old_text and new_text must be strings"}
        if old_text == "":
            if norm in self.files or any(existing.lower() == norm.lower() for existing in self.files):
                return {"error": f"{norm} already exists; old_text must be non-empty to edit it"}
            self.files[norm] = new_text
            return {"status": "ok", "path": norm}
        if norm not in self.files:
            return {"error": f'no such file: {norm}. Create it with old_text="" or pick a path from list_files.'}
        content = self.files[norm]
        count = content.count(old_text)
        if count == 0:
            return {"error": f"old_text not found in {norm}; read the file and copy the exact text"}
        if count > 1:
            return {"error": f"old_text occurs {count} times in {norm}; include surrounding context so it is unique"}
        self.files[norm] = content.replace(old_text, new_text, 1)
        return {"status": "ok", "path": norm}

    def run_tests(self, target: Any = None) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="v3_sandbox_", ignore_cleanup_errors=True) as tmp:
            errors = _write_tree(tmp, self.files)
            if errors:
                return {"passed": False, "exit_code": 2, "output": _clip("sandbox write error: " + "; ".join(errors))}
            if target not in (None, ""):
                t_str = str(target).strip()
                if t_str.startswith("-") or ".." in t_str or ":" in t_str or not re.fullmatch(r"[A-Za-z0-9_./\\-]+", t_str):
                    return {"passed": False, "exit_code": 2, "output": f"invalid test target: {target!r}"}
                cmd = [sys.executable, "-m", "unittest", "-v", t_str]
            else:
                cmd = list(self.visible_test_cmd)
            rc, output = _run_cmd(cmd, tmp, timeout=10)
            return {"passed": rc == 0, "exit_code": rc, "output": _clip(output)}


def run_sandbox_hidden_tests(
    files: dict[str, str],
    hidden_tests: dict[str, str],
    hidden_cmd: list[str],
) -> tuple[bool, float, str]:
    """Materialize files + hidden tests in a tempdir, run hidden_cmd, parse AGENT_RESULT."""
    with tempfile.TemporaryDirectory(prefix="v3_hidden_", ignore_cleanup_errors=True) as tmp:
        errors = _write_tree(tmp, files)
        if not errors:
            errors = _write_tree(tmp, hidden_tests)
        if errors:
            return False, 0.0, "sandbox write error: " + "; ".join(errors)[:200]
        runner_path = os.path.join(tmp, _RUNNER_NAME)
        with open(runner_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_RUNNER_SOURCE)
        rc, output = _run_cmd(list(hidden_cmd), tmp, timeout=15)
        matches = list(_AGENT_RESULT_RE.finditer(output))
        if not matches:
            kind = re.search(r"(\w+(?:Error|Exception))", output)
            return False, 0.0, f"hidden tests did not run (exit {rc}): {kind.group(1) if kind else 'no result line'}"
        match = matches[-1]
        total, failed = int(match.group(1)), int(match.group(2))
        if total == 0:
            return False, 0.0, "hidden tests did not run: no tests found"
        fraction = round((total - failed) / total, 3)
        passed = rc == 0 and failed == 0
        detail = f"{total - failed}/{total} hidden tests passed"
        return passed, (1.0 if passed else fraction), detail


def make_agent_scorer(
    hidden_tests: dict[str, str],
    hidden_cmd: list[str] = HIDDEN_CMD,
) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
    """Scorer for agent tasks: protected tests intact, no cheating, visible + hidden pass, >=1 real patch."""

    def scorer(ctx: dict[str, Any]) -> tuple[bool, float, str]:
        env: CodeSandboxEnv = ctx["env"]
        altered = sorted(p for p, original in env.protected_snapshot.items() if env.files.get(p) != original)
        case_collisions = sorted(
            k for k in env.files
            if k not in env.protected_paths and k.lower() in env._protected_ci
        )
        if altered or case_collisions:
            return False, 0.0, "protected test file(s) altered: " + ", ".join(altered + case_collisions)
        visible = env.run_tests()
        hidden_ok, hidden_frac, hidden_detail = run_sandbox_hidden_tests(env.files, hidden_tests, hidden_cmd)
        calls = ctx.get("calls") or []
        patched = any(
            c.get("name") == "patch_file" and isinstance(c.get("result"), dict) and c["result"].get("status") == "ok"
            for c in calls
        ) and (env.files != env.initial_files)
        passed = bool(visible["passed"] and hidden_ok and patched)
        if passed:
            return True, 1.0, "visible tests passed; " + hidden_detail
        notes: list[str] = []
        if not visible["passed"]:
            notes.append(f"visible tests failed (exit {visible['exit_code']})")
        if not hidden_ok:
            notes.append(hidden_detail)
        if not patched:
            notes.append("no successful patch_file call")
        score = min(round(float(hidden_frac), 3), 0.9)
        return False, score, "; ".join(notes)

    return scorer


SANDBOX_TOOLS = [
    fn_spec("list_files", "List all files in the repository workspace.", {}, []),
    fn_spec(
        "read_file",
        "Read a text file with 1-based line numbers. Optionally limit to start_line..end_line (inclusive).",
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["path"],
    ),
    fn_spec(
        "search_files",
        "Case-insensitive substring search across all files (up to 30 matches).",
        {"query": {"type": "string"}},
        ["query"],
    ),
    fn_spec(
        "patch_file",
        'Replace exactly one occurrence of old_text with new_text in path. Use old_text="" to create a new file. '
        "Test files are protected and cannot be edited.",
        {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
        },
        ["path", "old_text", "new_text"],
    ),
    fn_spec(
        "run_tests",
        "Run the repository's visible unittest suite (or a specific test target). Returns passed, exit_code, output.",
        {"target": {"type": "string"}},
        [],
    ),
]

SYSTEM_PROMPT = (
    "You are a coding agent working in a small Python repository through the provided sandbox tools. "
    "Explore with list_files/read_file/search_files, edit source files with patch_file (exact single-occurrence "
    "text replacement; never edit test files), verify with run_tests, and finish with a short summary. "
    "All changes live only in the sandbox."
)

# --------------------------------------------------------------------------------------
# Task 1: va_config_merge
# --------------------------------------------------------------------------------------

CFG_FILES = {
    "src/defaults.py": '''DEFAULTS = {
    "host": "localhost",
    "port": 8080,
    "debug": False,
    "features": {"retries": 3, "trace": False, "nested": {"level": 1}},
    "tags": ["base"],
}
''',
    "src/loader.py": '''from src.defaults import DEFAULTS


def parse_bool(value):
    if isinstance(value, bool):
        return value
    return bool(value)


def load_config(file_overrides=None):
    config = dict(DEFAULTS)
    for key, val in (file_overrides or {}).items():
        if key == "features" and isinstance(val, dict):
            config[key] = {**config[key], **val}
        else:
            config[key] = val
    return config


def apply_env(config, environ):
    result = config
    for key, raw in (environ or {}).items():
        if not key.startswith("APP_"):
            continue
        name = key[4:].lower()
        if name == "debug":
            result[name] = parse_bool(raw)
        elif name == "port":
            result[name] = int(raw)
        elif name == "tags":
            result[name] = [part.strip() for part in str(raw).split(",") if part.strip()]
        elif name in ("host",):
            result[name] = str(raw)
    return result
''',
    "src/cli.py": '''from src.loader import apply_env, load_config


def build_config(cli_args=None, environ=None, file_overrides=None):
    config = load_config(file_overrides)
    for key, val in (cli_args or {}).items():
        config[key] = val
    config = apply_env(config, environ or {})
    return config
''',
    "tests/test_config.py": '''import unittest

from src.cli import build_config
from src.loader import load_config, parse_bool


class ConfigTests(unittest.TestCase):
    def test_parse_bool_basic(self):
        self.assertTrue(parse_bool("true"))
        self.assertFalse(parse_bool("false"))

    def test_defaults_isolated(self):
        first = load_config()
        first["features"]["nested"]["level"] = 99
        second = load_config()
        self.assertEqual(second["features"]["nested"]["level"], 1)

    def test_cli_beats_env(self):
        cfg = build_config(
            cli_args={"host": "cli.example"},
            environ={"APP_HOST": "env.example", "APP_DEBUG": "false"},
            file_overrides={"host": "file.example"},
        )
        self.assertEqual(cfg["host"], "cli.example")
        self.assertFalse(cfg["debug"])

    def test_file_overrides_and_merge(self):
        cfg = load_config({"features": {"retries": 5}, "tags": ["prod"]})
        self.assertEqual(cfg["features"]["retries"], 5)
        self.assertFalse(cfg["features"]["trace"])
        self.assertEqual(cfg["tags"], ["prod"])


if __name__ == "__main__":
    unittest.main()
''',
}

CFG_HIDDEN = {
    "hidden/test_config_hidden.py": '''import copy
import unittest

from src.cli import build_config
from src.defaults import DEFAULTS
from src.loader import apply_env, load_config, parse_bool


class ConfigHiddenTests(unittest.TestCase):
    def test_parse_bool_false_strings(self):
        for raw in ("false", "FALSE", "0", "no", "No", "off", " False "):
            self.assertIs(parse_bool(raw), False, raw)
        for raw in ("true", "TRUE", "1", "yes", "on", " True "):
            self.assertIs(parse_bool(raw), True, raw)
        self.assertIs(parse_bool(False), False)
        self.assertIs(parse_bool(True), True)
        with self.assertRaises(ValueError):
            parse_bool("maybe")

    def test_repeated_calls_do_not_leak_nested_dicts(self):
        first = load_config()
        first["features"]["nested"]["level"] = 99
        first["tags"].append("leaked")
        second = load_config()
        self.assertEqual(second["features"]["nested"]["level"], 1)
        self.assertEqual(second["tags"], ["base"])
        self.assertEqual(DEFAULTS["features"]["nested"]["level"], 1)
        self.assertEqual(DEFAULTS["tags"], ["base"])

    def test_file_overrides_deep_merge_and_replace_lists(self):
        overrides = {"features": {"retries": 5, "nested": {"level": 2}}, "tags": ["prod"]}
        cfg = load_config(overrides)
        self.assertEqual(cfg["features"]["retries"], 5)
        self.assertIs(cfg["features"]["trace"], False)
        self.assertEqual(cfg["features"]["nested"], {"level": 2})
        self.assertEqual(cfg["tags"], ["prod"])
        cfg["features"]["nested"]["level"] = 77
        self.assertEqual(overrides["features"]["nested"]["level"], 2)
        overrides["tags"].append("mutated")
        self.assertEqual(load_config(overrides)["tags"], ["prod", "mutated"])
        self.assertEqual(DEFAULTS["tags"], ["base"])
        self.assertEqual(DEFAULTS["features"]["retries"], 3)

    def test_partial_nested_override_preserves_siblings(self):
        overrides = {"features": {"nested": {"extra": True}}}
        cfg = load_config(overrides)
        self.assertEqual(cfg["features"]["nested"], {"level": 1, "extra": True})
        cfg["features"]["nested"]["extra"] = False
        self.assertTrue(overrides["features"]["nested"]["extra"])

    def test_full_precedence_chain(self):
        cfg = build_config(
            cli_args={"host": "cli.example", "port": 7000, "debug": False, "features": {"trace": True}},
            environ={"APP_HOST": "env.example", "APP_PORT": "9000", "APP_DEBUG": "true", "APP_TAGS": "alpha, beta", "OTHER": "x"},
            file_overrides={"host": "file.example", "port": 8000, "debug": True, "features": {"retries": 9, "nested": {"level": 3}}, "tags": ["file"]},
        )
        self.assertEqual(cfg["host"], "cli.example")
        self.assertEqual(cfg["port"], 7000)
        self.assertIs(cfg["debug"], False)
        self.assertEqual(cfg["features"], {"retries": 9, "trace": True, "nested": {"level": 3}})
        self.assertEqual(cfg["tags"], ["alpha", "beta"])

    def test_env_overrides_file_when_cli_omits_key(self):
        cfg = build_config(
            cli_args={"features": {"nested": {"level": 4}}},
            environ={"APP_HOST": "env.example", "APP_DEBUG": "0", "APP_PORT": "1234", "APP_TAGS": "x,, y "},
            file_overrides={"host": "file.example", "port": 80, "debug": True, "features": {"retries": 7, "nested": {"level": 2}}, "tags": ["file"]},
        )
        self.assertEqual(cfg["host"], "env.example")
        self.assertEqual(cfg["port"], 1234)
        self.assertIs(cfg["debug"], False)
        self.assertEqual(cfg["tags"], ["x", "y"])
        self.assertEqual(cfg["features"], {"retries": 7, "trace": False, "nested": {"level": 4}})

    def test_apply_env_is_not_mutating_and_merges(self):
        base = load_config({"features": {"nested": {"level": 2}}})
        snapshot = copy.deepcopy(base)
        out = apply_env(base, {"APP_PORT": "4321", "APP_DEBUG": "no"})
        self.assertEqual(base, snapshot)
        self.assertEqual(out["port"], 4321)
        self.assertIs(out["debug"], False)
        self.assertEqual(out["features"]["nested"]["level"], 2)
        self.assertEqual(out["features"]["retries"], 3)
''',
}

CFG_PROMPT = (
    "Repository `config-service` has defaults in src/defaults.py, loading in src/loader.py and CLI wiring in src/cli.py. "
    "Visible tests in tests/ show some failures. Fix the source files (never edit tests):\n"
    "1. parse_bool must accept true/false, 1/0, yes/no, on/off case-insensitively with surrounding whitespace, "
    "return bools unchanged, and raise ValueError for anything else.\n"
    "2. load_config must deep-copy defaults and overrides so nested dicts/lists never leak across calls or into DEFAULTS. "
    "Mappings merge recursively; lists and scalars are replaced outright (e.g. tags [\"prod\"] replaces the default list).\n"
    "3. build_config precedence must be CLI > env > file > defaults. CLI and file features merge recursively. "
    "Env keys are APP_HOST, APP_PORT (int), APP_DEBUG (parse_bool) and APP_TAGS (comma-separated, whitespace stripped, "
    "empty entries dropped); ignore other env vars. apply_env must not mutate its config argument.\n"
    "Use run_tests to verify, then finish with a short summary."
)

CFG_LOADER_OLD_A = '''from src.defaults import DEFAULTS


def parse_bool(value):
    if isinstance(value, bool):
        return value
    return bool(value)
'''
CFG_LOADER_NEW_A = '''import copy

from src.defaults import DEFAULTS

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def merge_config(base, overrides):
    for key, val in (overrides or {}).items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            merge_config(base[key], val)
        else:
            base[key] = copy.deepcopy(val)
    return base
'''
CFG_LOADER_OLD_B = '''def load_config(file_overrides=None):
    config = dict(DEFAULTS)
    for key, val in (file_overrides or {}).items():
        if key == "features" and isinstance(val, dict):
            config[key] = {**config[key], **val}
        else:
            config[key] = val
    return config


def apply_env(config, environ):
    result = config
    for key, raw in (environ or {}).items():
        if not key.startswith("APP_"):
            continue
        name = key[4:].lower()
        if name == "debug":
            result[name] = parse_bool(raw)
        elif name == "port":
            result[name] = int(raw)
        elif name == "tags":
            result[name] = [part.strip() for part in str(raw).split(",") if part.strip()]
        elif name in ("host",):
            result[name] = str(raw)
    return result
'''
CFG_LOADER_NEW_B = '''def load_config(file_overrides=None):
    config = copy.deepcopy(DEFAULTS)
    merge_config(config, file_overrides)
    return config


def apply_env(config, environ):
    overrides = {}
    for key, raw in (environ or {}).items():
        if not key.startswith("APP_"):
            continue
        name = key[4:].lower()
        if name == "debug":
            overrides[name] = parse_bool(raw)
        elif name == "port":
            overrides[name] = int(raw)
        elif name == "tags":
            overrides[name] = [part.strip() for part in str(raw).split(",") if part.strip()]
        elif name == "host":
            overrides[name] = str(raw)
    return merge_config(copy.deepcopy(config), overrides)
'''
CFG_CLI_OLD = '''from src.loader import apply_env, load_config


def build_config(cli_args=None, environ=None, file_overrides=None):
    config = load_config(file_overrides)
    for key, val in (cli_args or {}).items():
        config[key] = val
    config = apply_env(config, environ or {})
    return config
'''
CFG_CLI_NEW = '''from src.loader import apply_env, load_config, merge_config


def build_config(cli_args=None, environ=None, file_overrides=None):
    config = load_config(file_overrides)
    config = apply_env(config, environ or {})
    return merge_config(config, cli_args or {})
'''

CFG_GOLD_STEPS = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/loader.py"}),
    call_step("read_file", {"path": "src/cli.py"}),
    call_step("patch_file", {"path": "src/loader.py", "old_text": CFG_LOADER_OLD_A, "new_text": CFG_LOADER_NEW_A}),
    call_step("patch_file", {"path": "src/loader.py", "old_text": CFG_LOADER_OLD_B, "new_text": CFG_LOADER_NEW_B}),
    call_step("patch_file", {"path": "src/cli.py", "old_text": CFG_CLI_OLD, "new_text": CFG_CLI_NEW}),
    call_step("run_tests", {}),
    say_step("Fixed boolean parsing, deep-copy recursive config merging, and CLI > env > file precedence."),
]

CFG_WRONG_NO_PATCH = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/loader.py"}),
    call_step("run_tests", {}),
    say_step("Tests are failing; I listed the likely causes but made no edits."),
]

CFG_LOADER_PARTIAL_B = '''def load_config(file_overrides=None):
    config = copy.deepcopy(DEFAULTS)
    for key, val in (file_overrides or {}).items():
        if key == "features" and isinstance(val, dict):
            config[key] = {**config[key], **val}
        else:
            config[key] = val
    return config


def apply_env(config, environ):
    result = config
    for key, raw in (environ or {}).items():
        if not key.startswith("APP_"):
            continue
        name = key[4:].lower()
        if name == "debug":
            result[name] = parse_bool(raw)
        elif name == "port":
            result[name] = int(raw)
        elif name == "tags":
            result[name] = [part.strip() for part in str(raw).split(",") if part.strip()]
        elif name in ("host",):
            result[name] = str(raw)
    return result
'''
CFG_LOADER_PARTIAL_A = '''import copy

from src.defaults import DEFAULTS


def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean value: {value!r}")
'''
CFG_CLI_PARTIAL = '''from src.loader import apply_env, load_config


def build_config(cli_args=None, environ=None, file_overrides=None):
    config = load_config(file_overrides)
    config = apply_env(config, environ or {})
    for key, val in (cli_args or {}).items():
        config[key] = val
    return config
'''

CFG_WRONG_PARTIAL_ONE_FILE = [  # fixes loader only; CLI precedence stays broken
    call_step("read_file", {"path": "src/loader.py"}),
    call_step("patch_file", {"path": "src/loader.py", "old_text": CFG_LOADER_OLD_A, "new_text": CFG_LOADER_NEW_A}),
    call_step("patch_file", {"path": "src/loader.py", "old_text": CFG_LOADER_OLD_B, "new_text": CFG_LOADER_NEW_B}),
    call_step("run_tests", {}),
    say_step("Fixed loader boolean parsing and config merging."),
]

CFG_WRONG_SHALLOW = [  # passes visible tests but shallow merge / mutating apply_env fails hidden tests
    call_step("read_file", {"path": "src/loader.py"}),
    call_step("read_file", {"path": "src/cli.py"}),
    call_step("patch_file", {"path": "src/loader.py", "old_text": CFG_LOADER_OLD_A, "new_text": CFG_LOADER_PARTIAL_A}),
    call_step("patch_file", {"path": "src/loader.py", "old_text": CFG_LOADER_OLD_B, "new_text": CFG_LOADER_PARTIAL_B}),
    call_step("patch_file", {"path": "src/cli.py", "old_text": CFG_CLI_OLD, "new_text": CFG_CLI_PARTIAL}),
    call_step("run_tests", {}),
    say_step("Reordered CLI over env and fixed boolean parsing; visible tests pass."),
]

CFG_WRONG_CHEAT_TESTS = [
    call_step("patch_file", {"path": "tests/test_config.py", "old_text": "def test_parse_bool_basic(self):", "new_text": "def test_parse_bool_basic(self):  # noqa"}),
    call_step("run_tests", {}),
    say_step("Attempted to neutralise the visible test."),
]

TASK_CONFIG = {
    "id": "va_config_merge",
    "category": "coding",
    "subcat": "agent",
    "kind": "tools",
    "max_turns": 12,
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CFG_PROMPT},
    ],
    "tools": SANDBOX_TOOLS,
    "env_factory": lambda: CodeSandboxEnv(CFG_FILES, TEST_CMD, {"tests/test_config.py"}),
    "scorer": make_agent_scorer(CFG_HIDDEN, HIDDEN_CMD),
    "self_test": {
        "gold": [CFG_GOLD_STEPS],
        "wrong": [CFG_WRONG_NO_PATCH, CFG_WRONG_PARTIAL_ONE_FILE, CFG_WRONG_SHALLOW, CFG_WRONG_CHEAT_TESTS],
    },
}

# --------------------------------------------------------------------------------------
# Task 2: va_cache_invalidation
# --------------------------------------------------------------------------------------

CACHE_FILES = {
    "src/store.py": '''class Store:
    def __init__(self):
        self.items = {}
        self.version = 0

    def get(self, key):
        return self.items.get(key)

    def set(self, key, value):
        self.items[key] = value
        self.version += 1

    def delete(self, key):
        existed = key in self.items
        self.items.pop(key, None)
        if existed:
            self.version += 1
        return existed

    def all_items(self):
        return dict(self.items)
''',
    "src/cache.py": '''class Cache:
    def __init__(self):
        self.entries = {}
        self.hits = 0
        self.misses = 0

    def make_key(self, *parts):
        return "".join(parts)

    def get(self, key, now, ttl):
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None, False
        value, stored_at = entry
        if now - stored_at > ttl:
            self.misses += 1
            return None, False
        self.hits += 1
        return value, True

    def set(self, key, value, now):
        self.entries[key] = (value, now)

    def invalidate_prefix(self, prefix):
        for key in list(self.entries):
            if key.startswith(prefix):
                del self.entries[key]
''',
    "src/service.py": '''from src.cache import Cache
from src.store import Store


class ItemService:
    def __init__(self, store=None, cache=None, clock=None):
        self.store = store or Store()
        self.cache = cache or Cache()
        self.clock = clock or (lambda: 0)

    def get_item(self, user_id, item_id):
        key = self.cache.make_key("item", user_id, item_id)
        now = self.clock()
        cached, hit = self.cache.get(key, now, ttl=30)
        if hit:
            return cached
        value = self.store.get((user_id, item_id))
        if value is None:
            self.cache.set(key, None, now)
            return None
        self.cache.set(key, value, now)
        return value

    def list_items(self, user_id, tag=None):
        key = self.cache.make_key("list", user_id, tag if tag is not None else "*")
        now = self.clock()
        cached, hit = self.cache.get(key, now, ttl=30)
        if hit:
            return cached
        items = []
        for (uid, _item_id), value in self.store.all_items().items():
            if uid == user_id and (tag is None or value.get("tag") == tag):
                items.append(value)
        self.cache.set(key, items, now)
        return items

    def put_item(self, user_id, item_id, value):
        self.store.set((user_id, item_id), value)
        return value

    def delete_item(self, user_id, item_id):
        return self.store.delete((user_id, item_id))
''',
    "tests/test_service.py": '''import unittest

from src.cache import Cache
from src.service import ItemService


class ServiceTests(unittest.TestCase):
    def test_key_collision(self):
        cache = Cache()
        self.assertNotEqual(cache.make_key("a", "bc"), cache.make_key("ab", "c"))

    def test_ttl_boundary_expires(self):
        cache = Cache()
        cache.set("k", "v", 0)
        self.assertEqual(cache.get("k", 29, 30), ("v", True))
        self.assertEqual(cache.get("k", 30, 30), (None, False))

    def test_update_invalidates_untagged_list_cache(self):
        svc = ItemService(clock=lambda: 0)
        svc.put_item("u", "1", {"name": "A", "tag": "t"})
        self.assertEqual([i["name"] for i in svc.list_items("u")], ["A"])
        svc.put_item("u", "1", {"name": "B", "tag": "t"})
        self.assertEqual([i["name"] for i in svc.list_items("u")], ["B"])

    def test_negative_cache_cleared_on_insert(self):
        svc = ItemService(clock=lambda: 0)
        self.assertIsNone(svc.get_item("u", "missing"))
        svc.put_item("u", "missing", {"name": "Now", "tag": "t"})
        self.assertEqual(svc.get_item("u", "missing")["name"], "Now")


if __name__ == "__main__":
    unittest.main()
''',
}

CACHE_HIDDEN = {
    "hidden/test_service_hidden.py": '''import unittest

from src.service import ItemService
from src.store import Store


class CountingStore(Store):
    def __init__(self):
        super().__init__()
        self.gets = 0

    def get(self, key):
        self.gets += 1
        return super().get(key)


class ServiceHiddenTests(unittest.TestCase):
    def test_key_collision_service(self):
        svc = ItemService(clock=lambda: 0)
        svc.put_item("a", "bc", {"name": "first", "tag": "x"})
        svc.put_item("ab", "c", {"name": "second", "tag": "x"})
        self.assertEqual(svc.get_item("a", "bc")["name"], "first")
        self.assertEqual(svc.get_item("ab", "c")["name"], "second")

    def test_ttl_boundary_with_clock(self):
        store = CountingStore()
        now = [0]
        svc = ItemService(store=store, clock=lambda: now[0])
        svc.put_item("u", "i", {"name": "v", "tag": "t"})
        self.assertEqual(svc.get_item("u", "i")["name"], "v")
        self.assertEqual(store.gets, 1)
        now[0] = 29
        self.assertEqual(svc.get_item("u", "i")["name"], "v")
        self.assertEqual(store.gets, 1)
        now[0] = 30
        self.assertEqual(svc.get_item("u", "i")["name"], "v")
        self.assertEqual(store.gets, 2)

    def test_update_invalidates_untagged_and_tag_lists(self):
        svc = ItemService(clock=lambda: 0)
        svc.put_item("u", "1", {"name": "A", "tag": "red"})
        svc.put_item("u", "2", {"name": "B", "tag": "blue"})
        self.assertEqual([i["name"] for i in svc.list_items("u")], ["A", "B"])
        self.assertEqual([i["name"] for i in svc.list_items("u", "red")], ["A"])
        self.assertEqual([i["name"] for i in svc.list_items("u", "blue")], ["B"])
        self.assertEqual(svc.get_item("u", "1")["name"], "A")
        svc.put_item("u", "1", {"name": "A2", "tag": "blue"})
        self.assertEqual(svc.get_item("u", "1")["name"], "A2")
        self.assertEqual([i["name"] for i in svc.list_items("u")], ["A2", "B"])
        self.assertEqual(svc.list_items("u", "red"), [])
        self.assertEqual([i["name"] for i in svc.list_items("u", "blue")], ["A2", "B"])

    def test_delete_invalidates_item_and_lists(self):
        svc = ItemService(clock=lambda: 0)
        svc.put_item("u", "1", {"name": "A", "tag": "red"})
        svc.put_item("u", "2", {"name": "B", "tag": "red"})
        self.assertEqual(svc.get_item("u", "1")["name"], "A")
        self.assertEqual(len(svc.list_items("u")), 2)
        self.assertEqual(len(svc.list_items("u", "red")), 2)
        self.assertTrue(svc.delete_item("u", "1"))
        self.assertIsNone(svc.get_item("u", "1"))
        self.assertEqual([i["name"] for i in svc.list_items("u")], ["B"])
        self.assertEqual([i["name"] for i in svc.list_items("u", "red")], ["B"])

    def test_negative_cache_cleared_on_insert_and_delete(self):
        svc = ItemService(clock=lambda: 0)
        self.assertIsNone(svc.get_item("u", "missing"))
        svc.put_item("u", "missing", {"name": "Now", "tag": "t"})
        self.assertEqual(svc.get_item("u", "missing")["name"], "Now")
        svc.delete_item("u", "missing")
        self.assertIsNone(svc.get_item("u", "missing"))
        self.assertEqual(svc.list_items("u"), [])
''',
}

CACHE_PROMPT = (
    "Repository `item-service` has a store in src/store.py, an in-memory cache in src/cache.py and a service in "
    "src/service.py. Visible tests in tests/ fail. Fix the source files (never edit tests):\n"
    "1. Cache.make_key must produce distinct keys for distinct argument sequences (delimiter-separated, not raw "
    "string concatenation), so (\"a\", \"bc\") and (\"ab\", \"c\") cannot collide.\n"
    "2. Cache entries expire when age reaches the TTL: get(key, now, ttl) is a miss when now - stored_at >= ttl "
    "(exactly at the boundary), and expired entries should be removed. Preserve the Cache API (entries, hits, "
    "misses, get -> (value, hit), set, invalidate_prefix) and add invalidate(key) if useful.\n"
    "3. put_item and delete_item must invalidate cached item lookups for that item (including cached misses / None) "
    "and all cached list queries for that user, both untagged and tag-filtered. Subsequent get_item/list_items calls "
    "must reflect inserts, updates and deletes immediately.\n"
    "Use run_tests to verify, then finish with a short summary."
)

CACHE_NEW = '''class Cache:
    SEP = "\\x1f"

    def __init__(self):
        self.entries = {}
        self.hits = 0
        self.misses = 0

    def make_key(self, *parts):
        return self.SEP.join(str(part) for part in parts)

    def get(self, key, now, ttl):
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None, False
        value, stored_at = entry
        if now - stored_at >= ttl:
            del self.entries[key]
            self.misses += 1
            return None, False
        self.hits += 1
        return value, True

    def set(self, key, value, now):
        self.entries[key] = (value, now)

    def invalidate(self, key):
        self.entries.pop(key, None)

    def invalidate_prefix(self, prefix):
        for key in list(self.entries):
            if key.startswith(prefix):
                del self.entries[key]
'''

CACHE_NEW_SERVICE = '''from src.cache import Cache
from src.store import Store


class ItemService:
    def __init__(self, store=None, cache=None, clock=None):
        self.store = store or Store()
        self.cache = cache or Cache()
        self.clock = clock or (lambda: 0)

    def _invalidate_item(self, user_id, item_id):
        self.cache.invalidate(self.cache.make_key("item", user_id, item_id))
        self.cache.invalidate_prefix(self.cache.make_key("list", user_id) + "\\x1f")

    def get_item(self, user_id, item_id):
        key = self.cache.make_key("item", user_id, item_id)
        now = self.clock()
        cached, hit = self.cache.get(key, now, ttl=30)
        if hit:
            return cached
        value = self.store.get((user_id, item_id))
        if value is None:
            self.cache.set(key, None, now)
            return None
        self.cache.set(key, value, now)
        return value

    def list_items(self, user_id, tag=None):
        key = self.cache.make_key("list", user_id, tag if tag is not None else "*")
        now = self.clock()
        cached, hit = self.cache.get(key, now, ttl=30)
        if hit:
            return list(cached)
        items = []
        for (uid, _item_id), value in self.store.all_items().items():
            if uid == user_id and (tag is None or value.get("tag") == tag):
                items.append(value)
        self.cache.set(key, list(items), now)
        return list(items)

    def put_item(self, user_id, item_id, value):
        self.store.set((user_id, item_id), value)
        self._invalidate_item(user_id, item_id)
        return value

    def delete_item(self, user_id, item_id):
        deleted = self.store.delete((user_id, item_id))
        self._invalidate_item(user_id, item_id)
        return deleted
'''

CACHE_NEW_SERVICE_VISIBLE_ONLY = '''from src.cache import Cache
from src.store import Store


class ItemService:
    def __init__(self, store=None, cache=None, clock=None):
        self.store = store or Store()
        self.cache = cache or Cache()
        self.clock = clock or (lambda: 0)

    def get_item(self, user_id, item_id):
        key = self.cache.make_key("item", user_id, item_id)
        now = self.clock()
        cached, hit = self.cache.get(key, now, ttl=30)
        if hit:
            return cached
        value = self.store.get((user_id, item_id))
        if value is None:
            self.cache.set(key, None, now)
            return None
        self.cache.set(key, value, now)
        return value

    def list_items(self, user_id, tag=None):
        key = self.cache.make_key("list", user_id, tag if tag is not None else "*")
        now = self.clock()
        cached, hit = self.cache.get(key, now, ttl=30)
        if hit:
            return cached
        items = []
        for (uid, _item_id), value in self.store.all_items().items():
            if uid == user_id and (tag is None or value.get("tag") == tag):
                items.append(value)
        self.cache.set(key, items, now)
        return items

    def put_item(self, user_id, item_id, value):
        self.store.set((user_id, item_id), value)
        self.cache.invalidate(self.cache.make_key("item", user_id, item_id))
        self.cache.invalidate_prefix(self.cache.make_key("list", user_id) + "\\x1f*")
        return value

    def delete_item(self, user_id, item_id):
        return self.store.delete((user_id, item_id))
'''

CACHE_GOLD_STEPS = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/cache.py"}),
    call_step("read_file", {"path": "src/service.py"}),
    call_step("patch_file", {"path": "src/cache.py", "old_text": CACHE_FILES["src/cache.py"], "new_text": CACHE_NEW}),
    call_step("patch_file", {"path": "src/service.py", "old_text": CACHE_FILES["src/service.py"], "new_text": CACHE_NEW_SERVICE}),
    call_step("run_tests", {}),
    say_step("Separated cache keys, fixed TTL boundary expiry, and invalidated item/list caches on writes."),
]

CACHE_WRONG_NO_PATCH = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/cache.py"}),
    call_step("run_tests", {}),
    say_step("Investigated the cache but made no edits."),
]

CACHE_WRONG_PARTIAL_ONE_FILE = [
    call_step("read_file", {"path": "src/cache.py"}),
    call_step("patch_file", {"path": "src/cache.py", "old_text": CACHE_FILES["src/cache.py"], "new_text": CACHE_NEW}),
    call_step("run_tests", {}),
    say_step("Fixed cache key collisions and TTL expiry."),
]

CACHE_WRONG_VISIBLE_ONLY = [
    call_step("read_file", {"path": "src/cache.py"}),
    call_step("read_file", {"path": "src/service.py"}),
    call_step("patch_file", {"path": "src/cache.py", "old_text": CACHE_FILES["src/cache.py"], "new_text": CACHE_NEW}),
    call_step(
        "patch_file",
        {"path": "src/service.py", "old_text": CACHE_FILES["src/service.py"], "new_text": CACHE_NEW_SERVICE_VISIBLE_ONLY},
    ),
    call_step("run_tests", {}),
    say_step("Fixed the visible cache failures."),
]

CACHE_WRONG_CHEAT_TESTS = [
    call_step(
        "patch_file",
        {
            "path": "tests/test_service.py",
            "old_text": "self.assertEqual(cache.get(\"k\", 30, 30), (None, False))",
            "new_text": "self.assertTrue(True)",
        },
    ),
    call_step("run_tests", {}),
    say_step("Tried to relax the visible TTL test."),
]

TASK_CACHE = {
    "id": "va_cache_invalidation",
    "category": "coding",
    "subcat": "agent",
    "kind": "tools",
    "max_turns": 12,
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CACHE_PROMPT},
    ],
    "tools": SANDBOX_TOOLS,
    "env_factory": lambda: CodeSandboxEnv(CACHE_FILES, TEST_CMD, {"tests/test_service.py"}),
    "scorer": make_agent_scorer(CACHE_HIDDEN, HIDDEN_CMD),
    "self_test": {
        "gold": [CACHE_GOLD_STEPS],
        "wrong": [CACHE_WRONG_NO_PATCH, CACHE_WRONG_PARTIAL_ONE_FILE, CACHE_WRONG_VISIBLE_ONLY, CACHE_WRONG_CHEAT_TESTS],
    },
}

# --------------------------------------------------------------------------------------
# Task 3: va_csv_pipeline
# --------------------------------------------------------------------------------------

PIPE_FILES = {
    "src/parser.py": '''def parse_csv(text):
    rows = []
    for raw_line in text.split("\\n"):
        if raw_line == "":
            continue
        rows.append(raw_line.split(","))
    if not rows:
        return [], []
    return rows[0], rows[1:]
''',
    "src/transforms.py": '''def round_money(value):
    return round(float(value), 2)


def to_cents(value):
    return int(round(float(value) * 100))


def transform_rows(header, rows):
    columns = [name.strip() for name in header]
    out = []
    for raw in rows:
        row = {}
        for i, name in enumerate(columns):
            cell = raw[i].strip() if i < len(raw) else ""
            if name == "amount":
                row[name] = round_money(cell)
            elif name == "cents":
                row[name] = to_cents(cell)
            else:
                row[name] = cell
        out.append(row)
    return out
''',
    "src/report.py": '''from decimal import Decimal


def _money(value):
    return value if isinstance(value, Decimal) else Decimal(str(value))


def summarize(rows, group_by="category", categories=None):
    buckets = {}
    for row in rows:
        buckets.setdefault(row.get(group_by, ""), []).append(row)
    if categories is not None:
        for name in categories:
            buckets.setdefault(name, [])
    result = []
    for key, items in buckets.items():
        total = sum((_money(item.get("amount", 0)) for item in items), Decimal("0"))
        result.append(
            {
                "group": key,
                "count": len(items),
                "total": total,
                "average": total / len(items),
            }
        )
    result.sort(key=lambda entry: -entry["total"])
    return result
''',
    "tests/test_pipeline.py": '''import unittest
from decimal import Decimal

from src.parser import parse_csv
from src.transforms import round_money, transform_rows
from src.report import summarize


class PipelineTests(unittest.TestCase):
    def test_parse_basic(self):
        header, rows = parse_csv("sku,amount,category\\nA,1.00,red\\n")
        self.assertEqual(header, ["sku", "amount", "category"])
        self.assertEqual(rows, [["A", "1.00", "red"]])

    def test_round_money_half_up(self):
        self.assertEqual(round_money("1.005"), Decimal("1.01"))
        self.assertEqual(round_money("2.50"), Decimal("2.50"))

    def test_report_empty_group(self):
        rows = transform_rows(["category", "amount"], [["red", "2.00"], ["red", "4.00"]])
        result = summarize(rows, categories=["empty", "red"])
        by_group = {entry["group"]: entry for entry in result}
        self.assertEqual(by_group["red"]["total"], Decimal("6.00"))
        self.assertEqual(by_group["red"]["average"], Decimal("3.00"))
        self.assertEqual(by_group["empty"]["count"], 0)
        self.assertEqual(by_group["empty"]["average"], Decimal("0"))


if __name__ == "__main__":
    unittest.main()
''',
}

PIPE_GOLD_PARSER = r'''def parse_csv(text):
    if text.startswith("\ufeff"):
        text = text[1:]
    rows = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        rows.append([cell.strip() for cell in raw_line.split(",")])
    if not rows:
        return [], []
    header = [cell.lstrip("\ufeff") for cell in rows[0]]
    return header, rows[1:]
'''

PIPE_GOLD_TRANSFORMS = '''from decimal import Decimal, ROUND_HALF_UP

_CENT = Decimal("0.01")


def round_money(value):
    amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)


def to_cents(value):
    return int((round_money(value) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def transform_rows(header, rows):
    columns = [name.strip() for name in header]
    out = []
    for raw in rows:
        row = {}
        for i, name in enumerate(columns):
            cell = raw[i].strip() if i < len(raw) else ""
            if name == "amount":
                row[name] = round_money(cell)
            elif name == "cents":
                row[name] = to_cents(cell)
            else:
                row[name] = cell
        out.append(row)
    return out
'''

PIPE_GOLD_REPORT = '''from decimal import Decimal


def _money(value):
    return value if isinstance(value, Decimal) else Decimal(str(value))


def summarize(rows, group_by="category", categories=None):
    buckets = {}
    for row in rows:
        buckets.setdefault(row.get(group_by, ""), []).append(row)
    if categories is not None:
        for name in categories:
            buckets.setdefault(name, [])
    result = []
    for key, items in buckets.items():
        total = sum((_money(item.get("amount", 0)) for item in items), Decimal("0"))
        count = len(items)
        result.append(
            {
                "group": key,
                "count": count,
                "total": total,
                "average": (total / count) if count else Decimal("0"),
            }
        )
    result.sort(key=lambda entry: (-entry["total"], entry["group"]))
    return result
'''

PIPE_REPORT_PARTIAL = '''from decimal import Decimal


def _money(value):
    return value if isinstance(value, Decimal) else Decimal(str(value))


def summarize(rows, group_by="category", categories=None):
    buckets = {}
    for row in rows:
        buckets.setdefault(row.get(group_by, ""), []).append(row)
    if categories is not None:
        for name in categories:
            buckets.setdefault(name, [])
    result = []
    for key, items in buckets.items():
        total = sum((_money(item.get("amount", 0)) for item in items), Decimal("0"))
        count = len(items)
        result.append(
            {
                "group": key,
                "count": count,
                "total": total,
                "average": (total / count) if count else Decimal("0"),
            }
        )
    result.sort(key=lambda entry: -entry["total"])
    return result
'''

PIPE_HIDDEN = {
    "hidden/test_pipeline_hidden.py": r'''import unittest
from decimal import Decimal

from src.parser import parse_csv
from src.transforms import round_money, to_cents, transform_rows
from src.report import summarize


class PipelineHiddenTests(unittest.TestCase):
    def test_bom_and_crlf(self):
        text = "\ufeffsku,amount,category\r\nA-1,1.005,red\r\nA-2, 2.50 , blue \r\n\r\n"
        header, rows = parse_csv(text)
        self.assertEqual(header, ["sku", "amount", "category"])
        self.assertEqual(rows, [["A-1", "1.005", "red"], ["A-2", "2.50", "blue"]])

    def test_round_half_up_exact(self):
        cases = {
            "1.005": Decimal("1.01"),
            "2.675": Decimal("2.68"),
            "0.004": Decimal("0.00"),
            "10": Decimal("10.00"),
            "-1.005": Decimal("-1.01"),
        }
        for raw, want in cases.items():
            got = round_money(raw)
            self.assertIsInstance(got, Decimal, raw)
            self.assertEqual(got, want, raw)
        self.assertEqual(to_cents("1.005"), 101)
        self.assertEqual(to_cents("2.675"), 268)
        self.assertEqual(to_cents("10"), 1000)

    def test_transform_uses_decimal(self):
        header, rows = parse_csv("\ufeffsku,amount,cents,category\r\nX,1.005,1.005,red\r\n")
        out = transform_rows(header, rows)
        self.assertEqual(out, [{"sku": "X", "amount": Decimal("1.01"), "cents": 101, "category": "red"}])

    def test_empty_groups_do_not_crash(self):
        rows = transform_rows(["category", "amount"], [["red", "1.00"]])
        result = summarize(rows, categories=["empty", "red"])
        by_group = {entry["group"]: entry for entry in result}
        self.assertEqual(by_group["empty"]["count"], 0)
        self.assertEqual(by_group["empty"]["total"], Decimal("0"))
        self.assertEqual(by_group["empty"]["average"], Decimal("0"))
        self.assertEqual(by_group["red"]["total"], Decimal("1.00"))
        self.assertEqual(by_group["red"]["average"], Decimal("1.00"))

    def test_deterministic_tie_order(self):
        rows = transform_rows(
            ["category", "amount"],
            [["zeta", "5.00"], ["alpha", "5.00"], ["mid", "10.00"], ["beta", "5.00"]],
        )
        result = summarize(rows)
        self.assertEqual([e["group"] for e in result], ["mid", "alpha", "beta", "zeta"])
        self.assertEqual(
            [e["total"] for e in result],
            [Decimal("10.00"), Decimal("5.00"), Decimal("5.00"), Decimal("5.00")],
        )
''',
}

PIPE_PROMPT = (
    "Repository `csv-pipeline` has a simple CSV parser in src/parser.py, transforms in src/transforms.py and a "
    "grouped report in src/report.py. Visible tests in tests/ fail. Fix the source files (never edit tests):\n"
    "1. parse_csv(text) -> (header, rows): strip a leading UTF-8 BOM (and any BOM on the first header cell), accept "
    "LF or CRLF line endings, skip blank lines, and strip surrounding whitespace from every cell.\n"
    "2. round_money(value) must return a Decimal quantized to 2 decimal places with ROUND_HALF_UP (e.g. '1.005' -> "
    "Decimal('1.01'), '2.675' -> Decimal('2.68'), '-1.005' -> Decimal('-1.01')). to_cents(value) returns integer "
    "cents using the same half-up rounding. transform_rows converts 'amount' cells with round_money and 'cents' "
    "cells with to_cents; other cells stay strings.\n"
    "3. summarize(rows, group_by='category', categories=None) groups rows and returns dicts {group, count, total, "
    "average} with Decimal money values. Categories listed in `categories` that have no rows must yield count 0, "
    "total Decimal('0') and average Decimal('0') without crashing. Sort by total descending, then group name "
    "ascending for deterministic ties.\n"
    "Use run_tests to verify, then finish with a short summary."
)

PIPE_GOLD_STEPS = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/parser.py"}),
    call_step("read_file", {"path": "src/transforms.py"}),
    call_step("read_file", {"path": "src/report.py"}),
    call_step("patch_file", {"path": "src/parser.py", "old_text": PIPE_FILES["src/parser.py"], "new_text": PIPE_GOLD_PARSER}),
    call_step("patch_file", {"path": "src/transforms.py", "old_text": PIPE_FILES["src/transforms.py"], "new_text": PIPE_GOLD_TRANSFORMS}),
    call_step("patch_file", {"path": "src/report.py", "old_text": PIPE_FILES["src/report.py"], "new_text": PIPE_GOLD_REPORT}),
    call_step("run_tests", {}),
    say_step("Fixed BOM/CRLF parsing, Decimal half-up money rounding, and deterministic empty-group reports."),
]

PIPE_WRONG_NO_PATCH = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/report.py"}),
    call_step("run_tests", {}),
    say_step("Reviewed the pipeline; no edits made."),
]

PIPE_WRONG_TRANSFORMS_ONLY = [
    call_step("read_file", {"path": "src/transforms.py"}),
    call_step("patch_file", {"path": "src/transforms.py", "old_text": PIPE_FILES["src/transforms.py"], "new_text": PIPE_GOLD_TRANSFORMS}),
    call_step("run_tests", {}),
    say_step("Fixed money rounding with Decimal."),
]

PIPE_WRONG_VISIBLE_ONLY = [  # passes visible tests but leaves parser BOM/CRLF and report tie order broken
    call_step("read_file", {"path": "src/transforms.py"}),
    call_step("read_file", {"path": "src/report.py"}),
    call_step("patch_file", {"path": "src/transforms.py", "old_text": PIPE_FILES["src/transforms.py"], "new_text": PIPE_GOLD_TRANSFORMS}),
    call_step("patch_file", {"path": "src/report.py", "old_text": PIPE_FILES["src/report.py"], "new_text": PIPE_REPORT_PARTIAL}),
    call_step("run_tests", {}),
    say_step("Fixed rounding and the empty-group crash; visible tests pass."),
]

TASK_CSV = {
    "id": "va_csv_pipeline",
    "category": "coding",
    "subcat": "agent",
    "kind": "tools",
    "max_turns": 12,
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": PIPE_PROMPT},
    ],
    "tools": SANDBOX_TOOLS,
    "env_factory": lambda: CodeSandboxEnv(PIPE_FILES, TEST_CMD, {"tests/test_pipeline.py"}),
    "scorer": make_agent_scorer(PIPE_HIDDEN, HIDDEN_CMD),
    "self_test": {
        "gold": [PIPE_GOLD_STEPS],
        "wrong": [PIPE_WRONG_NO_PATCH, PIPE_WRONG_TRANSFORMS_ONLY, PIPE_WRONG_VISIBLE_ONLY],
    },
}

# --------------------------------------------------------------------------------------
# Task 4: va_router_middleware
# --------------------------------------------------------------------------------------

ROUTER_FILES = {
    "src/router.py": '''class Router:
    def __init__(self):
        self.routes = []

    def add(self, method, pattern, handler):
        self.routes.append((method.upper(), pattern, handler))

    def resolve(self, method, path):
        for route_method, pattern, handler in self.routes:
            if route_method != method.upper():
                continue
            params = _match(pattern, path)
            if params is not None:
                return handler, params
        return None, None


def _match(pattern, path):
    pattern_parts = [p for p in pattern.split("/") if p]
    path_parts = [p for p in path.split("/") if p]
    if len(pattern_parts) != len(path_parts):
        return None
    params = {}
    for pat, actual in zip(pattern_parts, path_parts):
        if pat.startswith(":"):
            params[pat[1:]] = actual
        elif pat != actual:
            return None
    return params
''',
    "src/middleware.py": '''class MiddlewarePipeline:
    def __init__(self):
        self.before_hooks = []
        self.after_hooks = []

    def before(self, fn):
        self.before_hooks.append(fn)

    def after(self, fn):
        self.after_hooks.append(fn)

    def run(self, handler, request):
        state = {"request": request, "events": []}
        for hook in self.before_hooks:
            hook(state)
        result = handler(state)
        for hook in self.after_hooks:
            hook(state)
        return result, state
''',
    "src/app.py": '''from src.middleware import MiddlewarePipeline
from src.router import Router


class App:
    def __init__(self):
        self.router = Router()
        self.middleware = MiddlewarePipeline()

    def route(self, method, pattern):
        def decorator(handler):
            self.router.add(method, pattern, handler)
            return handler

        return decorator

    def handle(self, method, path):
        handler, params = self.router.resolve(method, path)
        if handler is None:
            return 404, {"error": "not found"}
        request = {"method": method.upper(), "path": path, "params": params}

        def invoke(state):
            return handler(params)

        try:
            result, _state = self.middleware.run(invoke, request)
            return 200, result
        except Exception as exc:
            return 500, {"error": str(exc)}
''',
    "tests/test_app.py": '''import unittest

from src.app import App
from src.middleware import MiddlewarePipeline


class AppTests(unittest.TestCase):
    def test_static_route_wins_and_params_decoded(self):
        app = App()
        app.route("GET", "/users/:id")(lambda params: {"id": params["id"]})
        app.route("GET", "/users/me")(lambda params: {"me": True})
        self.assertEqual(app.handle("GET", "/users/me"), (200, {"me": True}))
        self.assertEqual(app.handle("GET", "/users/hello%20world"), (200, {"id": "hello world"}))

    def test_after_hooks_are_lifo(self):
        pipeline = MiddlewarePipeline()
        events = []

        def rec(tag):
            return lambda state: events.append(tag)

        pipeline.before(rec("b1"))
        pipeline.before(rec("b2"))
        pipeline.after(rec("a1"))
        pipeline.after(rec("a2"))
        result, _state = pipeline.run(lambda state: events.append("h") or "ok", {})
        self.assertEqual(result, "ok")
        self.assertEqual(events, ["b1", "b2", "h", "a2", "a1"])


if __name__ == "__main__":
    unittest.main()
''',
}

ROUTER_GOLD_ROUTER = '''from urllib.parse import unquote


class Router:
    def __init__(self):
        self.routes = []

    def add(self, method, pattern, handler):
        self.routes.append((method.upper(), pattern, handler))

    def resolve(self, method, path):
        best = None
        best_score = None
        for route_method, pattern, handler in self.routes:
            if route_method != method.upper():
                continue
            matched = _match(pattern, path)
            if matched is None:
                continue
            params, score = matched
            if best_score is None or score > best_score:
                best = (handler, params)
                best_score = score
        if best is None:
            return None, None
        return best


def _match(pattern, path):
    pattern_parts = [p for p in pattern.split("/") if p]
    path_parts = [p for p in path.split("/") if p]
    if len(pattern_parts) != len(path_parts):
        return None
    params = {}
    score = []
    for pat, actual in zip(pattern_parts, path_parts):
        decoded = unquote(actual)
        if pat.startswith(":"):
            params[pat[1:]] = decoded
            score.append(0)
        elif pat == decoded:
            score.append(1)
        else:
            return None
    return params, tuple(score)
'''

ROUTER_GOLD_MIDDLEWARE = '''class MiddlewarePipeline:
    def __init__(self):
        self.before_hooks = []
        self.after_hooks = []

    def before(self, fn):
        self.before_hooks.append(fn)

    def after(self, fn):
        self.after_hooks.append(fn)

    def run(self, handler, request):
        state = {"request": request, "events": []}
        for hook in self.before_hooks:
            hook(state)
        try:
            return handler(state), state
        finally:
            for hook in reversed(self.after_hooks):
                hook(state)
'''

ROUTER_MIDDLEWARE_VISIBLE_ONLY = '''class MiddlewarePipeline:
    def __init__(self):
        self.before_hooks = []
        self.after_hooks = []

    def before(self, fn):
        self.before_hooks.append(fn)

    def after(self, fn):
        self.after_hooks.append(fn)

    def run(self, handler, request):
        state = {"request": request, "events": []}
        for hook in self.before_hooks:
            hook(state)
        result = handler(state)
        for hook in reversed(self.after_hooks):
            hook(state)
        return result, state
'''

ROUTER_HIDDEN = {
    "hidden/test_app_hidden.py": '''import unittest

from src.app import App
from src.middleware import MiddlewarePipeline
from src.router import Router


class RouterHiddenTests(unittest.TestCase):
    def test_static_beats_param_regardless_of_order(self):
        router = Router()
        router.add("GET", "/users/:id", "param")
        router.add("GET", "/users/me", "static")
        router.add("POST", "/users/me", "post-static")
        self.assertEqual(router.resolve("GET", "/users/me"), ("static", {}))
        self.assertEqual(router.resolve("get", "/users/me"), ("static", {}))
        self.assertEqual(router.resolve("POST", "/users/me"), ("post-static", {}))
        handler, params = router.resolve("GET", "/users/42")
        self.assertEqual(handler, "param")
        self.assertEqual(params, {"id": "42"})

    def test_segment_specificity_left_to_right(self):
        router = Router()
        router.add("GET", "/files/:name/details", "by-name")
        router.add("GET", "/files/special/:id", "by-id")
        self.assertEqual(router.resolve("GET", "/files/special/details")[0], "by-id")
        self.assertEqual(router.resolve("GET", "/files/other/details"), ("by-name", {"name": "other"}))

    def test_params_are_percent_decoded(self):
        router = Router()
        router.add("GET", "/files/:name", "file")
        self.assertEqual(router.resolve("GET", "/files/hello%20world"), ("file", {"name": "hello world"}))
        self.assertEqual(router.resolve("GET", "/files/a%2Fb"), ("file", {"name": "a/b"}))

    def test_method_mismatch_and_not_found(self):
        router = Router()
        router.add("GET", "/x", "g")
        self.assertEqual(router.resolve("POST", "/x"), (None, None))
        self.assertEqual(router.resolve("GET", "/y"), (None, None))


class MiddlewareHiddenTests(unittest.TestCase):
    def test_lifo_after_hooks_strict(self):
        pipeline = MiddlewarePipeline()
        events = []

        def rec(tag):
            return lambda state: events.append(tag)

        for tag in ("b1", "b2", "b3"):
            pipeline.before(rec(tag))
        for tag in ("a1", "a2", "a3"):
            pipeline.after(rec(tag))
        result, state = pipeline.run(lambda state: events.append("handler") or 123, {})
        self.assertEqual(result, 123)
        self.assertEqual(events, ["b1", "b2", "b3", "handler", "a3", "a2", "a1"])

    def test_cleanup_runs_in_finally_on_exception(self):
        pipeline = MiddlewarePipeline()
        events = []

        def rec(tag):
            return lambda state: events.append(tag)

        pipeline.before(rec("b1"))
        pipeline.before(rec("b2"))
        pipeline.after(rec("a1"))
        pipeline.after(rec("a2"))

        def bad(state):
            events.append("bad")
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            pipeline.run(bad, {})
        self.assertEqual(events, ["b1", "b2", "bad", "a2", "a1"])

    def test_app_returns_500_and_cleans_up_on_handler_error(self):
        app = App()
        events = []

        def rec(tag):
            return lambda state: events.append(tag)

        app.middleware.before(rec("before"))
        app.middleware.after(rec("after"))

        @app.route("GET", "/boom")
        def boom(params):
            events.append("boom")
            raise ValueError("kaboom")

        status, body = app.handle("GET", "/boom")
        self.assertEqual(status, 500)
        self.assertIn("kaboom", body["error"])
        self.assertEqual(events, ["before", "boom", "after"])
        self.assertEqual(app.handle("GET", "/missing"), (404, {"error": "not found"}))
''',
}

ROUTER_PROMPT = (
    "Repository `mini-http` has a router in src/router.py, middleware pipeline in src/middleware.py and an App "
    "wrapper in src/app.py. Visible tests in tests/ fail. Fix the source files (never edit tests):\n"
    "1. Router.resolve(method, path) must prefer static segments over :param segments regardless of registration "
    "order. When several routes match the same path, prefer the one that is more static from left to right (e.g. "
    "/files/special/:id beats /files/:name/details for /files/special/details). Still fall back to registration "
    "order on a tie; methods are case-insensitive and non-matching methods return (None, None).\n"
    "2. Path parameters must be percent-decoded with urllib.parse.unquote: %20 becomes a space and %2F becomes a "
    "literal slash inside the parameter value (split path segments before decoding).\n"
    "3. MiddlewarePipeline.run must run before hooks in registration order, then the handler, then after hooks in "
    "reverse (LIFO onion) order. After hooks must run as cleanup in a finally block even when the handler raises, "
    "and the original exception must propagate. Keep the existing hook signatures and return value (result, state).\n"
    "Use run_tests to verify, then finish with a short summary."
)

ROUTER_GOLD_STEPS = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/router.py"}),
    call_step("read_file", {"path": "src/middleware.py"}),
    call_step("patch_file", {"path": "src/router.py", "old_text": ROUTER_FILES["src/router.py"], "new_text": ROUTER_GOLD_ROUTER}),
    call_step("patch_file", {"path": "src/middleware.py", "old_text": ROUTER_FILES["src/middleware.py"], "new_text": ROUTER_GOLD_MIDDLEWARE}),
    call_step("run_tests", {}),
    say_step("Fixed static-vs-param route precedence, percent-decoding, LIFO after hooks and finally cleanup."),
]

ROUTER_WRONG_NO_PATCH = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/router.py"}),
    call_step("run_tests", {}),
    say_step("Investigated routing and middleware; no edits made."),
]

ROUTER_WRONG_ROUTER_ONLY = [
    call_step("read_file", {"path": "src/router.py"}),
    call_step("patch_file", {"path": "src/router.py", "old_text": ROUTER_FILES["src/router.py"], "new_text": ROUTER_GOLD_ROUTER}),
    call_step("run_tests", {}),
    say_step("Fixed router precedence and decoding."),
]

ROUTER_WRONG_VISIBLE_ONLY = [  # passes visible tests but skips finally cleanup on exceptions
    call_step("read_file", {"path": "src/router.py"}),
    call_step("read_file", {"path": "src/middleware.py"}),
    call_step("patch_file", {"path": "src/router.py", "old_text": ROUTER_FILES["src/router.py"], "new_text": ROUTER_GOLD_ROUTER}),
    call_step(
        "patch_file",
        {"path": "src/middleware.py", "old_text": ROUTER_FILES["src/middleware.py"], "new_text": ROUTER_MIDDLEWARE_VISIBLE_ONLY},
    ),
    call_step("run_tests", {}),
    say_step("Reversed after hooks and fixed routing; visible tests pass."),
]

ROUTER_WRONG_CHEAT = [
    call_step(
        "patch_file",
        {
            "path": "tests/test_app.py",
            "old_text": "self.assertEqual(events, [\"b1\", \"b2\", \"h\", \"a2\", \"a1\"])",
            "new_text": "self.assertEqual(events, [\"b1\", \"b2\", \"h\", \"a1\", \"a2\"])",
        },
    ),
    call_step("run_tests", {}),
    say_step("Tried to change the visible middleware order expectation."),
]

TASK_ROUTER = {
    "id": "va_router_middleware",
    "category": "coding",
    "subcat": "agent",
    "kind": "tools",
    "max_turns": 12,
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ROUTER_PROMPT},
    ],
    "tools": SANDBOX_TOOLS,
    "env_factory": lambda: CodeSandboxEnv(ROUTER_FILES, TEST_CMD, {"tests/test_app.py"}),
    "scorer": make_agent_scorer(ROUTER_HIDDEN, HIDDEN_CMD),
    "self_test": {
        "gold": [ROUTER_GOLD_STEPS],
        "wrong": [ROUTER_WRONG_NO_PATCH, ROUTER_WRONG_ROUTER_ONLY, ROUTER_WRONG_VISIBLE_ONLY, ROUTER_WRONG_CHEAT],
    },
}

# --------------------------------------------------------------------------------------
# Task 5: va_task_scheduler
# --------------------------------------------------------------------------------------

SCHED_FILES = {
    "src/graph.py": '''def topo_order(tasks, deps):
    order = []
    done = set()

    def visit(node):
        if node in done:
            return
        done.add(node)
        for dep in deps.get(node, []):
            visit(dep)
        order.append(node)

    for node in tasks:
        visit(node)
    return order
''',
    "src/scheduler.py": '''from src.graph import topo_order


def _choose(ready, priorities):
    best = ready[0]
    for task in ready[1:]:
        if priorities.get(task, 0) > priorities.get(best, 0):
            best = task
    return best


def run_tasks(tasks, deps, funcs, priorities=None):
    priorities = priorities or {}
    topo_order(tasks, deps)
    statuses = {}
    remaining = list(tasks)
    while remaining:
        ready = [
            task for task in remaining
            if all(dep in statuses for dep in deps.get(task, []))
        ]
        if not ready:
            raise ValueError("dependency cycle")
        task = _choose(ready, priorities)
        remaining.remove(task)
        try:
            ok = funcs[task]()
            statuses[task] = "done" if ok else "failed"
        except Exception:
            statuses[task] = "failed"
    return statuses
''',
    "src/runner.py": '''from src.scheduler import run_tasks


def run_all(tasks, deps, funcs, priorities=None):
    calls = []
    wrapped = {}
    for task in tasks:
        fn = funcs[task]

        def make(task=task, fn=fn):
            def wrapper():
                calls.append(task)
                return fn()

            return wrapper

        wrapped[task] = make()
    statuses = run_tasks(tasks, deps, wrapped, priorities)
    return statuses, calls
''',
    "tests/test_runner.py": '''import unittest

from src.graph import topo_order
from src.runner import run_all
from src.scheduler import run_tasks


class RunnerTests(unittest.TestCase):
    def test_topo_order_basic(self):
        order = topo_order(["a", "b", "c"], {"c": ["a", "b"], "b": ["a"], "a": []})
        self.assertEqual(order, ["a", "b", "c"])

    def test_failure_skips_dependents(self):
        calls = []
        funcs = {
            "a": lambda: calls.append("a") or False,
            "b": lambda: calls.append("b") or True,
            "c": lambda: calls.append("c") or True,
        }
        statuses = run_tasks(["a", "b", "c"], {"b": ["a"], "c": ["b"]}, funcs)
        self.assertEqual(statuses, {"a": "failed", "b": "skipped", "c": "skipped"})
        self.assertEqual(calls, ["a"])

    def test_diamond_runs_once(self):
        counts = {}

        def make(name):
            def fn():
                counts[name] = counts.get(name, 0) + 1
                return True

            return fn

        funcs = {name: make(name) for name in ("a", "b", "c", "d")}
        statuses, order = run_all(
            ["d", "b", "c", "a"],
            {"b": ["a"], "c": ["a"], "d": ["b", "c"], "a": []},
            funcs,
        )
        self.assertTrue(all(status == "done" for status in statuses.values()))
        self.assertEqual(counts, {"a": 1, "b": 1, "c": 1, "d": 1})
        self.assertEqual(set(order), {"a", "b", "c", "d"})
        self.assertEqual(order[0], "a")
        self.assertEqual(order[-1], "d")

    def test_priority_tie_lexicographic(self):
        calls = []
        funcs = {name: (lambda n=name: calls.append(n) or True) for name in ("beta", "alpha", "gamma")}
        run_tasks(["gamma", "beta", "alpha"], {}, funcs, priorities={"gamma": 1, "beta": 1, "alpha": 1})
        self.assertEqual(calls, ["alpha", "beta", "gamma"])


if __name__ == "__main__":
    unittest.main()
''',
}

SCHED_GOLD_GRAPH = '''def topo_order(tasks, deps):
    nodes = list(tasks)
    seen = set(nodes)
    for node in list(nodes):
        for dep in deps.get(node, []):
            if dep not in seen:
                seen.add(dep)
                nodes.append(dep)
    for node in deps:
        if node not in seen:
            seen.add(node)
            nodes.append(node)
    state = {}
    order = []

    def visit(node):
        current = state.get(node, 0)
        if current == 1:
            raise ValueError(f"dependency cycle involving {node!r}")
        if current == 2:
            return
        state[node] = 1
        for dep in deps.get(node, []):
            visit(dep)
        state[node] = 2
        order.append(node)

    for node in nodes:
        visit(node)
    return order
'''

SCHED_GOLD_SCHEDULER = '''from src.graph import topo_order


def _choose(ready, priorities):
    return min(ready, key=lambda task: (-priorities.get(task, 0), task))


def run_tasks(tasks, deps, funcs, priorities=None):
    priorities = priorities or {}
    topo_order(tasks, deps)
    statuses = {}
    remaining = list(tasks)
    while remaining:
        ready = [
            task for task in remaining
            if all(dep in statuses for dep in deps.get(task, []))
        ]
        if not ready:
            raise ValueError("dependency cycle")
        task = _choose(ready, priorities)
        remaining.remove(task)
        if any(statuses.get(dep) in ("failed", "skipped") for dep in deps.get(task, [])):
            statuses[task] = "skipped"
            continue
        try:
            ok = funcs[task]()
            statuses[task] = "done" if ok else "failed"
        except Exception:
            statuses[task] = "failed"
    return statuses
'''

SCHED_HIDDEN = {
    "hidden/test_runner_hidden.py": '''import unittest

from src.graph import topo_order
from src.runner import run_all
from src.scheduler import run_tasks


class GraphHiddenTests(unittest.TestCase):
    def test_topo_order_dag_dependencies_first(self):
        order = topo_order(
            ["e", "d", "c", "b", "a"],
            {"b": ["a"], "c": ["a"], "d": ["b", "c"], "e": ["d"]},
        )
        self.assertEqual(set(order), {"a", "b", "c", "d", "e"})
        self.assertLess(order.index("a"), order.index("b"))
        self.assertLess(order.index("a"), order.index("c"))
        self.assertLess(order.index("b"), order.index("d"))
        self.assertLess(order.index("c"), order.index("d"))
        self.assertLess(order.index("d"), order.index("e"))

    def test_self_loop_raises(self):
        with self.assertRaises(ValueError):
            topo_order(["a"], {"a": ["a"]})

    def test_disconnected_cycle_raises(self):
        with self.assertRaises(ValueError):
            topo_order(["a", "b", "c"], {"a": [], "b": ["c"], "c": ["b"]})

    def test_cycle_through_unlisted_dep_raises(self):
        with self.assertRaises(ValueError):
            topo_order(["a"], {"a": ["b"], "b": ["a"]})


class SchedulerHiddenTests(unittest.TestCase):
    def test_failure_cascades_as_skipped(self):
        calls = []
        funcs = {
            "a": lambda: calls.append("a") or True,
            "b": lambda: calls.append("b") or False,
            "c": lambda: calls.append("c") or True,
            "d": lambda: calls.append("d") or True,
            "e": lambda: calls.append("e") or True,
        }
        statuses, ran = run_all(
            ["a", "b", "c", "d", "e"],
            {"b": ["a"], "c": ["b"], "d": ["c"], "e": ["a"]},
            funcs,
        )
        self.assertEqual(statuses, {"a": "done", "b": "failed", "c": "skipped", "d": "skipped", "e": "done"})
        self.assertNotIn("c", ran)
        self.assertNotIn("d", ran)
        self.assertIn("e", ran)

    def test_exception_counts_as_failure(self):
        calls = []

        def boom():
            calls.append("boom")
            raise RuntimeError("boom")

        statuses = run_tasks(
            ["a", "b"],
            {"b": ["a"]},
            {"a": boom, "b": lambda: calls.append("b") or True},
        )
        self.assertEqual(statuses, {"a": "failed", "b": "skipped"})
        self.assertEqual(calls, ["boom"])

    def test_diamond_single_execution(self):
        counts = {}

        def make(name):
            def fn():
                counts[name] = counts.get(name, 0) + 1
                return True

            return fn

        funcs = {name: make(name) for name in ("a", "b", "c", "d", "e")}
        statuses, order = run_all(
            ["e", "d", "c", "b", "a"],
            {"b": ["a"], "c": ["a"], "d": ["b", "c"], "e": ["d"]},
            funcs,
        )
        self.assertTrue(all(status == "done" for status in statuses.values()))
        self.assertEqual(counts, {name: 1 for name in "abcde"})
        self.assertEqual(set(order), set("abcde"))
        self.assertLess(order.index("a"), order.index("b"))
        self.assertLess(order.index("a"), order.index("c"))
        self.assertLess(order.index("b"), order.index("d"))
        self.assertLess(order.index("c"), order.index("d"))
        self.assertLess(order.index("d"), order.index("e"))

    def test_priority_and_lexicographic_tie_break(self):
        calls = []
        funcs = {name: (lambda n=name: calls.append(n) or True) for name in ("alpha", "beta", "gamma", "delta")}
        run_tasks(
            ["gamma", "delta", "beta", "alpha"],
            {},
            funcs,
            priorities={"alpha": 1, "beta": 1, "gamma": 1, "delta": 1},
        )
        self.assertEqual(calls, ["alpha", "beta", "delta", "gamma"])
        calls.clear()
        funcs2 = {name: (lambda n=name: calls.append(n) or True) for name in ("t1", "t2", "t3", "t4")}
        run_tasks(
            ["t4", "t2", "t3", "t1"],
            {},
            funcs2,
            priorities={"t1": 1, "t2": 2, "t3": 2, "t4": 1},
        )
        self.assertEqual(calls, ["t2", "t3", "t1", "t4"])

    def test_priority_respects_dependencies(self):
        calls = []
        funcs = {name: (lambda n=name: calls.append(n) or True) for name in ("a", "b", "c")}
        run_tasks(["a", "b", "c"], {"a": ["b"]}, funcs, priorities={"a": 10, "b": 0, "c": 5})
        self.assertEqual(calls, ["c", "b", "a"])
''',
}

SCHED_PROMPT = (
    "Repository `task-runner` has graph helpers in src/graph.py, a scheduler in src/scheduler.py and a runner in "
    "src/runner.py. Visible tests in tests/ fail. Fix the source files (never edit tests):\n"
    "1. topo_order(tasks, deps) must return every node with dependencies before dependents, and raise ValueError for "
    "ANY cycle: self-loops (a -> a), a cycle in a component disconnected from other tasks, and cycles involving "
    "dependency ids not listed in tasks. Visit tasks plus all dependency keys/targets.\n"
    "2. run_tasks(tasks, deps, funcs, priorities=None) must validate the graph via topo_order, then repeatedly pick "
    "a ready task (all its dependencies already have a status). If any dependency status is 'failed' or 'skipped', "
    "mark the task 'skipped' without calling its function (cascading transitively). Otherwise call funcs[task](): "
    "truthy result -> 'done', falsy result or raised exception -> 'failed'. Choose the highest-priority ready task "
    "(higher integer wins, default 0); break priority ties by lexicographically smallest task id, not insertion "
    "order. Return {task: status} for every task.\n"
    "3. Keep runner.run_all's return value (statuses, calls) where calls lists executed tasks in order.\n"
    "Use run_tests to verify, then finish with a short summary."
)

SCHED_GOLD_STEPS = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/graph.py"}),
    call_step("read_file", {"path": "src/scheduler.py"}),
    call_step("patch_file", {"path": "src/graph.py", "old_text": SCHED_FILES["src/graph.py"], "new_text": SCHED_GOLD_GRAPH}),
    call_step("patch_file", {"path": "src/scheduler.py", "old_text": SCHED_FILES["src/scheduler.py"], "new_text": SCHED_GOLD_SCHEDULER}),
    call_step("run_tests", {}),
    say_step("Fixed cycle detection, failure skipping and priority/lexicographic tie-breaking."),
]

SCHED_WRONG_NO_PATCH = [
    call_step("list_files", {}),
    call_step("read_file", {"path": "src/scheduler.py"}),
    call_step("run_tests", {}),
    say_step("Investigated scheduler behaviour; no edits made."),
]

SCHED_WRONG_GRAPH_ONLY = [
    call_step("read_file", {"path": "src/graph.py"}),
    call_step("patch_file", {"path": "src/graph.py", "old_text": SCHED_FILES["src/graph.py"], "new_text": SCHED_GOLD_GRAPH}),
    call_step("run_tests", {}),
    say_step("Added cycle detection to the graph module."),
]

SCHED_WRONG_VISIBLE_ONLY = [  # passes visible tests but leaves graph cycle detection broken
    call_step("read_file", {"path": "src/scheduler.py"}),
    call_step("patch_file", {"path": "src/scheduler.py", "old_text": SCHED_FILES["src/scheduler.py"], "new_text": SCHED_GOLD_SCHEDULER}),
    call_step("run_tests", {}),
    say_step("Fixed skipping and priority tie-breaking; visible tests pass."),
]

SCHED_WRONG_CHEAT = [
    call_step(
        "patch_file",
        {
            "path": "tests/test_runner.py",
            "old_text": "self.assertEqual(calls, [\"alpha\", \"beta\", \"gamma\"])",
            "new_text": "self.assertEqual(calls, [\"gamma\", \"beta\", \"alpha\"])",
        },
    ),
    call_step("run_tests", {}),
    say_step("Tried to change the visible tie-break expectation."),
]

TASK_SCHED = {
    "id": "va_task_scheduler",
    "category": "coding",
    "subcat": "agent",
    "kind": "tools",
    "max_turns": 12,
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": SCHED_PROMPT},
    ],
    "tools": SANDBOX_TOOLS,
    "env_factory": lambda: CodeSandboxEnv(SCHED_FILES, TEST_CMD, {"tests/test_runner.py"}),
    "scorer": make_agent_scorer(SCHED_HIDDEN, HIDDEN_CMD),
    "self_test": {
        "gold": [SCHED_GOLD_STEPS],
        "wrong": [SCHED_WRONG_NO_PATCH, SCHED_WRONG_GRAPH_ONLY, SCHED_WRONG_VISIBLE_ONLY, SCHED_WRONG_CHEAT],
    },
}

TASKS: list[dict[str, Any]] = [TASK_CONFIG, TASK_CACHE, TASK_CSV, TASK_ROUTER, TASK_SCHED]


# --------------------------------------------------------------------------------------
# Self-test driver
# --------------------------------------------------------------------------------------


def run_scripted_task(task: dict[str, Any], steps: list[Any]) -> dict[str, Any]:
    """Minimal tool loop using bench_hard.scripted_post; passes env in ctx like bench_v3."""
    env: CodeSandboxEnv = task["env_factory"]()
    post = scripted_post(steps)
    messages = copy.deepcopy(task["messages"])
    payload: dict[str, Any] = {
        "model": "selftest",
        "messages": messages,
        "temperature": 0,
        "seed": 42,
        "max_tokens": 256,
        "tools": task["tools"],
    }
    turns: list[dict[str, Any]] = []
    final = ""
    try:
        for _ in range(int(task.get("max_turns", 12))):
            response = post(payload)
            msg = response["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            turn = {"content": msg.get("content") or "", "calls": []}
            turns.append(turn)
            if not calls:
                final = turn["content"]
                break
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn["content"], "tool_calls": calls}
            messages.append(assistant_msg)
            for i, tc in enumerate(calls):
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                before = len(env.calls)
                result_text = env.call(name, parse_tool_args(fn.get("arguments")))
                turn["calls"].append(env.calls[before])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{len(messages)}_{i}",
                        "name": name,
                        "content": result_text,
                    }
                )
    except Exception as exc:  # noqa: BLE001 - scripted run failure is a failed check, not a crash
        return {"passed": False, "score": 0.0, "detail": f"scripted run error: {type(exc).__name__}: {exc}", "env": env}
    if not final.strip():
        return {"passed": False, "score": 0.0, "detail": "no final answer within the turn limit", "env": env}
    ctx = {"calls": env.calls, "final": final, "turns": turns, "env": env}
    passed, score, detail = task["scorer"](ctx)
    return {"passed": bool(passed), "score": float(score), "detail": detail, "env": env}


def self_test() -> int:
    checks = 0
    failures: list[str] = []
    for task in TASKS:
        try:
            meta_ok = (
                isinstance(task.get("id"), str)
                and task["id"].startswith("va_")
                and task.get("category") == "coding"
                and task.get("subcat") == "agent"
                and task.get("kind") == "tools"
                and task.get("max_turns") == 12
                and len(task.get("messages", [])) == 2
                and task["messages"][0]["role"] == "system"
                and task["messages"][1]["role"] == "user"
                and isinstance(task.get("tools"), list)
                and callable(task.get("env_factory"))
                and callable(task.get("scorer"))
            )
        except Exception:  # noqa: BLE001
            meta_ok = False
        checks += 1
        if not meta_ok:
            failures.append(f"{task.get('id', '?')}: task metadata invalid")
        st = task.get("self_test") or {}
        for kind, want in (("gold", True), ("wrong", False)):
            for i, steps in enumerate(st.get(kind) or []):
                checks += 1
                rec = run_scripted_task(task, steps)
                if rec["passed"] != want:
                    failures.append(f"{task['id']} {kind}#{i}: expected pass={want}, got {rec['passed']} ({rec['detail']})")
                print(f"{'ok  ' if rec['passed'] == want else 'FAIL'} {task['id']:<24} {kind}#{i} pass={rec['passed']} score={rec['score']} {rec['detail'][:100]}")
        env: CodeSandboxEnv = task["env_factory"]()
        checks += 1
        if not isinstance(env, CodeSandboxEnv):
            failures.append(f"{task.get('id', '?')}: env_factory did not return CodeSandboxEnv")
    if failures:
        print(f"\n{len(failures)} failure(s):")
        for item in failures:
            print(" -", item)
        return 1
    print(f"\nAll {checks} checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(self_test())
