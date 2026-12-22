"""Unit tests for bench_vision.py and tools/*.ps1 fixes."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CAP_DIR = Path(__file__).resolve().parent
REPO_ROOT = CAP_DIR.parent.parent
if str(CAP_DIR) not in sys.path:
    sys.path.insert(0, str(CAP_DIR))

import bench_vision  # noqa: E402

SET_MAIN_DISPLAY_PS1 = REPO_ROOT / "tools" / "set-main-display.ps1"
LLM_GPU_MODE_PS1 = REPO_ROOT / "tools" / "llm-gpu-mode.ps1"


class ParseJsonReplyTests(unittest.TestCase):
    def test_bare_nested_table_with_trailing_citation(self) -> None:
        gold_like = {
            "rows": [
                {"name": "Alice", "q1": 12, "q2": 7, "q3": 31, "q4": 18},
                {"name": "Bob", "q1": 25, "q2": 14, "q3": 9, "q4": 22},
                {"name": "Chen", "q1": 8, "q2": 30, "q3": 17, "q4": 5},
                {"name": "Dara", "q1": 19, "q2": 11, "q3": 26, "q4": 13},
            ],
            "sum_q3": 83,
        }
        reply = "Here is the table:\n" + json.dumps(gold_like) + "\nSource [1]."
        parsed = bench_vision.parse_json_reply(reply)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed["sum_q3"], 83)
        self.assertEqual(len(parsed["rows"]), 4)

    def test_strips_leading_think_block_before_valid_json(self) -> None:
        reply = '<think>{"sum_q3":999}</think>\n{"rows": [], "sum_q3": 83}'
        parsed = bench_vision.parse_json_reply(reply)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed["sum_q3"], 83)

    def test_think_only_returns_none(self) -> None:
        reply = '<think>{"sum_q3":999}</think>'
        self.assertIsNone(bench_vision.parse_json_reply(reply))


class ScoreUnanswerableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gold = {"salary": None}

    def test_rejects_echoed_placeholder(self) -> None:
        passed, score, _ = bench_vision.score_unanswerable("salary=<number or not found>", self.gold)
        self.assertFalse(passed)
        self.assertEqual(score, 0.0)

    def test_accepts_na_and_absent_synonyms(self) -> None:
        for reply in ("salary=N/A", "salary=none", "salary=unknown", "salary=null", "salary=missing"):
            with self.subTest(reply=reply):
                passed, score, _ = bench_vision.score_unanswerable(reply, self.gold)
                self.assertTrue(passed)
                self.assertEqual(score, 1.0)

    def test_accepts_parenthetical_year_when_not_found_stated(self) -> None:
        passed, score, _ = bench_vision.score_unanswerable(
            "salary=not found (only start year 2017 is listed)", self.gold
        )
        self.assertTrue(passed)
        self.assertEqual(score, 1.0)

    def test_rejects_numeric_salary(self) -> None:
        passed, score, _ = bench_vision.score_unanswerable("salary=50000", self.gold)
        self.assertFalse(passed)
        self.assertEqual(score, 0.0)

    def test_rejects_parenthetical_year_without_year_context(self) -> None:
        passed, score, _ = bench_vision.score_unanswerable("salary=not found (maybe 2000)", self.gold)
        self.assertFalse(passed)
        self.assertEqual(score, 0.0)


class RunTaskAndCliTests(unittest.TestCase):
    def test_truncated_length_zeroes_score_and_sets_truncated(self) -> None:
        task = next(t for t in bench_vision.TASKS if t["id"] == "vi_bar_chart")
        gold = {"label": "Pears", "value": 41}
        with tempfile.TemporaryDirectory() as td:
            img_dir = Path(td)
            task["gen"](img_dir / task["img"])

            def fake_post(_payload: dict) -> dict:
                return {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "content": '```json\n{"label": "Pears", "value": 41}\n```',
                                "reasoning_content": "thinking...",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 1024},
                }

            rec = bench_vision.run_task(task, gold, img_dir, fake_post, "test-model", 1024)
        self.assertFalse(rec["pass"])
        self.assertEqual(rec["score"], 0.0)
        self.assertTrue(rec["truncated"])
        self.assertEqual(rec["reasoning_content"], "thinking...")
        self.assertIsNone(rec["gen_tok_s"])
        self.assertIsInstance(rec["wall_tok_s"], float)

    def test_empty_only_exits_cleanly_without_zerodivision(self) -> None:
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["bench_vision.py", "--only", ",", "--base-url", "http://127.0.0.1:1"]):
            with contextlib.redirect_stderr(stderr):
                rc = bench_vision.main()
        self.assertNotEqual(rc, 0)
        self.assertIn("no tasks", stderr.getvalue().lower())

    def test_default_batch_ubatch_and_image_max_tokens(self) -> None:
        ns = bench_vision.build_parser().parse_args(["m.gguf", "--mmproj", "p.gguf"])
        self.assertEqual(ns.batch, 2048)
        self.assertEqual(ns.ubatch, 2048)
        with (
            mock.patch.object(bench_vision.bench_cap, "server_supports_flag", return_value=True),
            mock.patch.object(bench_vision, "server_supports_flag", return_value=True),
        ):
            cmd = bench_vision.server_cmd(ns, Path("m.gguf"))
        self.assertIn("-b", cmd)
        self.assertEqual(cmd[cmd.index("-b") + 1], "2048")
        self.assertIn("-ub", cmd)
        self.assertEqual(cmd[cmd.index("-ub") + 1], "2048")
        self.assertIn("--image-max-tokens", cmd)
        self.assertEqual(cmd[cmd.index("--image-max-tokens") + 1], "2048")

    def test_extra_args_image_max_tokens_equals_not_overridden(self) -> None:
        ns = bench_vision.build_parser().parse_args(
            ["m.gguf", "--mmproj", "p.gguf", "--extra-args=--image-max-tokens=4096"]
        )
        with (
            mock.patch.object(bench_vision.bench_cap, "server_supports_flag", return_value=True),
            mock.patch.object(bench_vision, "server_supports_flag", return_value=True),
        ):
            cmd = bench_vision.server_cmd(ns, Path("m.gguf"))
        self.assertIn("--image-max-tokens=4096", cmd)
        self.assertNotIn("--image-max-tokens", cmd)

    def test_base_url_metadata_stamps_server_cmd_and_nulls_unpassed_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out_json = td_path / "vis_ext.json"
            fake_task = {
                "id": "vi_bar_chart",
                "img": "bar_chart.png",
                "gen": lambda p: {"label": "Pears", "value": 41},
                "scorer": lambda content, gold: (True, 1.0, "ok"),
                "question": "q",
            }
            fake_img = td_path / "bar_chart.png"
            fake_img.write_bytes(b"PNG")

            def fake_post(base_url: str, payload: dict, timeout_s: float = 900.0) -> dict:
                return {
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"label": "Pears", "value": 41}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }

            with (
                mock.patch.object(bench_vision, "TASKS", [fake_task]),
                mock.patch.object(bench_vision, "IMG_DIR", td_path),
                mock.patch.object(bench_vision, "make_images", return_value={"vi_bar_chart": {"label": "Pears", "value": 41}}),
                mock.patch.object(bench_vision, "wait_for_health", return_value=None),
                mock.patch.object(bench_vision, "post_chat", side_effect=fake_post),
                mock.patch.object(bench_vision, "get_driver_version", return_value="621.47"),
                mock.patch.object(
                    sys,
                    "argv",
                    ["bench_vision.py", "--base-url", "http://127.0.0.1:9999/", "--model-name", "ext-vis", "--out", str(out_json)],
                ),
            ):
                rc = bench_vision.main()

            self.assertEqual(rc, 0)
            meta = json.loads(out_json.read_text(encoding="utf-8"))["metadata"]
            self.assertEqual(meta["server_cmd"], "external:http://127.0.0.1:9999")
            for field in (
                "ngl", "ctx", "ctk", "ctv", "batch", "ubatch",
                "image_max_tokens", "reasoning", "reasoning_budget",
                "np", "extra_args", "load_mode",
            ):
                self.assertIsNone(meta[field], f"expected metadata[{field!r}] to be None on --base-url")

    def test_local_run_stamps_server_cmd_and_load_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gguf = td_path / "m.gguf"
            gguf.write_bytes(b"GGUF")
            mmproj = td_path / "p.gguf"
            mmproj.write_bytes(b"MMPROJ")
            server = td_path / "llama-server.exe"
            server.write_bytes(b"MZ")
            out_json = td_path / "vis_local.json"
            fake_img = td_path / "bar_chart.png"
            fake_img.write_bytes(b"PNG")
            fake_proc = mock.MagicMock()
            fake_task = {
                "id": "vi_bar_chart",
                "img": "bar_chart.png",
                "gen": lambda p: {"label": "Pears", "value": 41},
                "scorer": lambda content, gold: (True, 1.0, "ok"),
                "question": "q",
            }

            def fake_post(base_url: str, payload: dict, timeout_s: float = 900.0) -> dict:
                return {
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"label": "Pears", "value": 41}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }

            with (
                mock.patch.object(bench_vision, "TASKS", [fake_task]),
                mock.patch.object(bench_vision, "IMG_DIR", td_path),
                mock.patch.object(bench_vision, "make_images", return_value={"vi_bar_chart": {"label": "Pears", "value": 41}}),
                mock.patch.object(bench_vision, "start_server", return_value=(fake_proc, None)),
                mock.patch.object(bench_vision, "wait_for_health", return_value=None),
                mock.patch.object(bench_vision, "post_chat", side_effect=fake_post),
                mock.patch.object(bench_vision, "get_driver_version", return_value="621.47"),
                mock.patch.object(bench_vision.bench_cap, "server_supports_flag", return_value=True),
                mock.patch.object(bench_vision, "server_supports_flag", return_value=True),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "bench_vision.py",
                        str(gguf),
                        "--mmproj",
                        str(mmproj),
                        "--server",
                        str(server),
                        "--out",
                        str(out_json),
                    ],
                ),
            ):
                rc = bench_vision.main()

            self.assertEqual(rc, 0)
            meta = json.loads(out_json.read_text(encoding="utf-8"))["metadata"]
            self.assertIsInstance(meta["server_cmd"], list)
            self.assertIn("--mmproj", meta["server_cmd"])
            self.assertIn("--image-max-tokens", meta["server_cmd"])
            self.assertEqual(meta["load_mode"], "auto")

    def test_default_out_name_includes_mmproj_rb_and_sanitizes_slash(self) -> None:
        name = bench_vision.default_out_name(
            "org/model-7b", Path("mmproj/Gemma-mmproj-f16.gguf"), "on", 512
        )
        self.assertNotIn("/", name)
        self.assertNotIn("\\", name)
        self.assertIn("Gemma-mmproj-f16", name)
        self.assertIn("rb512", name)

    def test_gen_invoice_warns_when_raqm_missing(self) -> None:
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("bench_vision.features.check", return_value=False):
                with contextlib.redirect_stderr(stderr):
                    bench_vision.gen_invoice(Path(td) / "inv.png")
        self.assertIn("raqm", stderr.getvalue().lower())

    def test_wait_for_health_aborts_if_proc_exits(self) -> None:
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = 1
        with self.assertRaises(RuntimeError):
            bench_vision.wait_for_health("http://127.0.0.1:1", timeout_s=5.0, proc=fake_proc)


class PowerShellToolsTests(unittest.TestCase):
    def test_set_main_display_unknown_target_exits_nonzero(self) -> None:
        res = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(SET_MAIN_DISPLAY_PS1),
                "-Target",
                r"\\.\DISPLAY999",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(res.returncode, 0)
        combined = (res.stdout + "\n" + res.stderr).lower()
        self.assertIn("not found", combined)

    def test_powershell_ast_parse_clean(self) -> None:
        for ps1 in (SET_MAIN_DISPLAY_PS1, LLM_GPU_MODE_PS1):
            with self.subTest(script=ps1.name):
                cmd = (
                    "$errs = $null; $toks = $null; "
                    f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1}', [ref]$toks, [ref]$errs); "
                    "if ($errs -and $errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
                )
                res = subprocess.run(
                    ["powershell.exe", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def _run_ps_with_funcs(self, script_body: str) -> subprocess.CompletedProcess[str]:
        loader = (
            "$errs = $null; $toks = $null; "
            f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{LLM_GPU_MODE_PS1}', [ref]$toks, [ref]$errs); "
            "if ($errs -and $errs.Count -gt 0) { throw $errs[0].ToString() }; "
            "$fns = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] "
            "-and $n.Name -in @('Test-MsixPackage', 'Invoke-NvidiaSmi') }, $true); "
            "foreach ($fn in $fns) { Invoke-Expression $fn.Extent.Text }; "
            + script_body
        )
        return subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", loader],
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_llm_gpu_mode_test_msix_package_runs_without_mutating_hkcu(self) -> None:
        res = self._run_ps_with_funcs(
            "$pkg = Test-MsixPackage; "
            "if ($null -eq $pkg) { Write-Output 'OK_NONE' } "
            "elseif ($pkg -is [string] -and $pkg.Length -gt 0) { Write-Output \"OK_PKG:$pkg\" } "
            "else { Write-Error \"Unexpected result: $pkg\"; exit 1 }"
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        out = res.stdout.strip()
        self.assertTrue(out == "OK_NONE" or out.startswith("OK_PKG:"), msg=f"unexpected output: {out!r}")

    def test_llm_gpu_mode_invoke_nvidia_smi_fails_on_missing_and_stale_lastexitcode(self) -> None:
        # 1) Missing nvidia-smi even when stale $global:LASTEXITCODE is 0 must throw.
        res_missing = self._run_ps_with_funcs(
            "$env:PATH = ''; $global:LASTEXITCODE = 0; "
            "try { Invoke-NvidiaSmi -Arguments @(); exit 2 } catch { Write-Output $_.Exception.Message; exit 0 }"
        )
        self.assertEqual(res_missing.returncode, 0, msg=res_missing.stderr or res_missing.stdout)

        # 2) Non-zero exit code when stale $global:LASTEXITCODE was 0 must throw with exit code.
        res_nonzero = self._run_ps_with_funcs(
            "$global:LASTEXITCODE = 0; "
            "function nvidia-smi { Write-Error 'driver failure'; $global:LASTEXITCODE = 1 }; "
            "try { Invoke-NvidiaSmi -Arguments @('--version'); exit 2 } "
            "catch { if ($_.Exception.Message -match 'failed \\(exit 1\\)') { exit 0 }; Write-Error $_.Exception.Message; exit 3 }"
        )
        self.assertEqual(res_nonzero.returncode, 0, msg=res_nonzero.stderr or res_nonzero.stdout)

        # 3) Null LASTEXITCODE (command did not set exit code) when stale $global:LASTEXITCODE was 0 must throw.
        res_null = self._run_ps_with_funcs(
            "$global:LASTEXITCODE = 0; "
            "function nvidia-smi { 'ok' }; "
            "try { Invoke-NvidiaSmi -Arguments @(); exit 2 } catch { Write-Output $_.Exception.Message; exit 0 }"
        )
        self.assertEqual(res_null.returncode, 0, msg=res_null.stderr or res_null.stdout)


if __name__ == "__main__":
    unittest.main()
