"""Tests for tools/start-local-llm.ps1 (PowerShell 5.1 launcher, dry-run mode).

Run: python -m unittest tools/test_start_local_llm.py -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve().parent / "start-local-llm.ps1"


def run_launcher(*args: str) -> subprocess.CompletedProcess[str]:
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(SCRIPT),
        *args,
    ]
    return subprocess.run(
        cmd,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def arg_value(args: list[str], flag: str) -> str:
    if flag not in args:
        raise AssertionError(f"flag {flag!r} not found in {args!r}")
    idx = args.index(flag)
    if idx + 1 >= len(args):
        raise AssertionError(f"flag {flag!r} has no value in {args!r}")
    return args[idx + 1]


class StartLocalLlmDryRunTests(unittest.TestCase):
    def toggle_dry_run(self, *args: str) -> tuple[int, dict, str]:
        proc = run_launcher(*args, "-DryRun")
        self.assertEqual(
            proc.returncode,
            0,
            f"rc={proc.returncode}\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}",
        )
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            self.fail(f"stdout is not valid JSON: {exc}\nstdout:\n{proc.stdout}")
        return proc.returncode, payload, proc.stderr

    def test_qwen4_preset(self) -> None:
        _, data, _ = self.toggle_dry_run("-Preset", "qwen4")
        self.assertEqual(data["preset"], "qwen4")
        self.assertTrue(
            data["exe"].lower().endswith(r"bin\polystrata-sm86\strata-poly.exe"),
            data["exe"],
        )
        self.assertEqual(data["env"]["STRATA_POLY_BELL"], "0")
        self.assertEqual(data["env"]["STRATA_PLE_THREADS"], "11")
        args = data["config"]["args"]
        self.assertEqual(arg_value(args, "--kv"), "q8_0")
        self.assertEqual(arg_value(args, "--expert-swaps"), "16")
        self.assertEqual(arg_value(args, "--conversation-cache-min-free-mib"), "1024")
        self.assertEqual(data["config"]["reasoning_effort"], "low")
        self.assertEqual(data["config"]["reasoning_budget_tokens"], 3072)
        self.assertNotIn("--mcp-config", data["server_cmd"])
        self.assertNotIn("--mcp-config", args)

    def test_gemma4_preset_with_mcp(self) -> None:
        _, data, _ = self.toggle_dry_run(
            "-Preset", "gemma4", "-Mcp", "-Port", "18099"
        )
        self.assertEqual(data["preset"], "gemma4")
        self.assertEqual(data["env"]["STRATA_POLY_MOE_FUSED"], "1")
        args = data["config"]["args"]
        self.assertEqual(arg_value(args, "--kv"), "int8")
        self.assertEqual(arg_value(args, "--ram-experts-mib"), "5120")
        self.assertEqual(arg_value(args, "--expert-swaps"), "32")
        draft = arg_value(args, "--draft-model")
        self.assertTrue(draft.lower().endswith("mtp-gemma-4-26b-a4b-it-q8_0.gguf"), draft)
        self.assertEqual(data["config"]["reasoning_effort"], "medium")
        self.assertEqual(data["config"]["reasoning_budget_tokens"], 3072)
        server_cmd = data["server_cmd"]
        mcp = arg_value(server_cmd, "--mcp-config")
        self.assertTrue(
            mcp.lower().endswith(r"tools\grounding-mcp\polystrata-mcp-config.json"), mcp
        )
        self.assertEqual(arg_value(server_cmd, "--port"), "18099")

    def test_qwen4_fast_large_ctx(self) -> None:
        _, data, _ = self.toggle_dry_run("-Preset", "qwen4-fast", "-Ctx", "131072")
        args = data["config"]["args"]
        self.assertEqual(arg_value(args, "--kv"), "nvfp4")
        self.assertEqual(arg_value(args, "--ram-experts-mib"), "3072")
        self.assertEqual(arg_value(args, "--kv-block-cache"), "4096")
        self.assertEqual(arg_value(args, "--max-context"), "131072")
        self.assertEqual(data["config"]["reasoning_effort"], "none")

    def test_qwen4_no_reasoning(self) -> None:
        _, data, _ = self.toggle_dry_run("-Preset", "qwen4", "-NoReasoning")
        self.assertEqual(data["config"]["reasoning_effort"], "none")
        self.assertEqual(data["config"]["reasoning_budget_tokens"], 0)

    def test_gemma4_reasoning_budget_override(self) -> None:
        _, data, _ = self.toggle_dry_run("-Preset", "gemma4", "-ReasoningBudget", "2048")
        self.assertEqual(data["config"]["reasoning_effort"], "medium")
        self.assertEqual(data["config"]["reasoning_budget_tokens"], 2048)

    def test_gemma4_reasoning_budget_zero_disables_effort(self) -> None:
        _, data, _ = self.toggle_dry_run("-Preset", "gemma4", "-ReasoningBudget", "0")
        self.assertEqual(data["config"]["reasoning_effort"], "none")
        self.assertEqual(data["config"]["reasoning_budget_tokens"], 0)

    def test_cu13_venv_lib_dir_first(self) -> None:
        _, data, _ = self.toggle_dry_run("-Preset", "gemma4")
        lib_dirs = data["config"]["lib_dirs"]
        self.assertTrue(len(lib_dirs) >= 1)
        self.assertTrue(
            lib_dirs[0].lower().endswith(r"nvidia\cu13\bin\x86_64"),
            f"expected venv cu13 x86_64 first, got {lib_dirs!r}",
        )

    def test_qwen4_fast_short_and_64k_boundaries(self) -> None:
        _, d32, _ = self.toggle_dry_run("-Preset", "qwen4-fast", "-Ctx", "32768")
        self.assertEqual(arg_value(d32["config"]["args"], "--ram-experts-mib"), "4608")
        self.assertNotIn("--kv-block-cache", d32["config"]["args"])
        _, d64, _ = self.toggle_dry_run("-Preset", "qwen4-fast", "-Ctx", "65536")
        self.assertEqual(arg_value(d64["config"]["args"], "--ram-experts-mib"), "3072")
        self.assertNotIn("--kv-block-cache", d64["config"]["args"])

    def test_relative_config_out_resolved_absolute(self) -> None:
        _, data, _ = self.toggle_dry_run("-Preset", "qwen4", "-ConfigOut", "logs/rel.cfg.json")
        self.assertTrue(Path(data["config_path"]).is_absolute(), data["config_path"])
        self.assertEqual(Path(data["config_path"]), (REPO / "logs" / "rel.cfg.json").resolve())

    def test_missing_mcp_config_fails(self) -> None:
        proc = run_launcher(
            "-Preset", "qwen4", "-McpConfig", "nonexistent_mcp.json", "-DryRun"
        )
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("nonexistent_mcp.json", proc.stderr)
        self.assertIn("missing file", proc.stderr.lower())

    def test_dry_run_does_not_write_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "should-not-exist.cfg.json"
            self.assertFalse(cfg.exists())
            proc = run_launcher(
                "-Preset", "qwen4", "-DryRun", "-ConfigOut", str(cfg)
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(Path(data["config_path"]), cfg)
            self.assertFalse(cfg.exists(), "DryRun must not create ConfigOut")


if __name__ == "__main__":
    unittest.main()
