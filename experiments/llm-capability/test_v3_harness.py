#!/usr/bin/env python3
"""Unit tests for the v3 benchmark harness, sandbox hardening, scorers, stats, and Colab runner."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_hard
import bench_v3
import colab_bench_v3
import v3_tasks_agent
import v3_tasks_coding
import v3_tasks_research
import v3_tasks_tools


class TestAgentSandboxHardening(unittest.TestCase):
    def _env(self) -> v3_tasks_agent.CodeSandboxEnv:
        return v3_tasks_agent.CodeSandboxEnv(
            initial_files={
                "src/app.py": "def add(a, b):\n    return a - b\n",
                "tests/test_app.py": (
                    "import unittest\nfrom src.app import add\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self): self.assertEqual(add(2, 3), 5)\n"
                ),
            },
            visible_test_cmd=[sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            protected_paths={"tests/test_app.py"},
        )

    def test_blocks_forbidden_hook_and_runner_names(self) -> None:
        env = self._env()
        for bad in ("_agent_hidden_runner.py", "sitecustomize.py", "usercustomize.py", "evil.pth", "unittest.py"):
            res = env.patch_file(bad, "", "print('AGENT_RESULT 1 0')\n")
            self.assertIn("error", res, f"expected error for {bad}")
            self.assertNotIn(bad, env.files)

    def test_blocks_windows_case_collision_and_reserved_paths(self) -> None:
        env = self._env()
        for bad in (
            "TESTS/test_app.py",
            "tests/TEST_APP.PY",
            "tests/test_app.py.",
            "tests/test_app.py ",
            "SRC/APP.PY",
            "src/NUL",
            "src/con.py",
            "src/a\x00b.py",
            "../escape.py",
        ):
            res = env.patch_file(bad, "", "x = 1\n")
            self.assertIn("error", res, f"expected error for {bad}")

    def test_blocks_malicious_run_tests_target(self) -> None:
        env = self._env()
        for bad in ("--help", "-h", "../tests", "C:/Windows"):
            res = env.run_tests(bad)
            self.assertFalse(res["passed"], f"expected fail for target={bad!r}")
            self.assertIn("invalid test target", res["output"])

    def test_hidden_runner_cannot_be_forged(self) -> None:
        files = {
            "src/app.py": "def add(a, b):\n    return a - b\n",
            "_agent_hidden_runner.py": "print('AGENT_RESULT 1 0')\n",
        }
        hidden = {
            "tests/test_hidden.py": (
                "import unittest\nfrom src.app import add\n"
                "class H(unittest.TestCase):\n"
                "    def test_h(self): self.assertEqual(add(2, 3), 5)\n"
            )
        }
        passed, frac, _ = v3_tasks_agent.run_sandbox_hidden_tests(files, hidden, v3_tasks_agent.HIDDEN_CMD)
        self.assertFalse(passed)
        self.assertEqual(frac, 0.0)

    def test_agent_task_passes_without_final_text(self) -> None:
        task = next(t for t in v3_tasks_agent.TASKS if t["id"] == "va_config_merge")
        # Drop the final say_step from gold script to simulate finishing right at max_turns
        gold_steps_no_final = list(task["self_test"]["gold"][0][:-1])
        task_tight = dict(task)
        task_tight["max_turns"] = len(gold_steps_no_final)
        rec = bench_v3.run_task(task_tight, bench_hard.scripted_post(gold_steps_no_final), "test", 4096)
        self.assertTrue(rec["passed"], rec["detail"])


class TestCodingAndResearchFixes(unittest.TestCase):
    def test_ts_extractor_prefers_ts_over_trailing_python_or_js(self) -> None:
        gold = v3_tasks_coding.TS_GOLD
        reply = (
            "Here is the TypeScript implementation:\n\n"
            "```typescript\n" + gold + "\n```\n\n"
            "Usage example in Python pseudocode:\n\n"
            "```python\nprint('hello')\n```\n"
        )
        extracted = v3_tasks_coding.extract_ts_code(reply, required_symbol="applyEvents")
        self.assertIn("export function applyEvents", extracted)
        self.assertNotIn("print('hello')", extracted)

    def test_research_prompts_do_not_leak_gold_answers(self) -> None:
        self.assertNotIn('["pod-b", "pod-d"]', v3_tasks_research.CANARY_PROMPT)
        self.assertNotIn('"S4", "S6"', v3_tasks_research.PRICING_PROMPT)
        self.assertNotIn('["S4", ...]', v3_tasks_research.PRICING_PROMPT)
        self.assertNotIn('["S4", ...]', v3_tasks_research.METRICS_PROMPT)


class TestToolsScorerFairness(unittest.TestCase):
    def test_rollback_flexible_explanation_and_decimals(self) -> None:
        task = next(t for t in v3_tasks_tools.TASKS if t["id"] == "vt_rollback_budget")
        base_steps = list(task["self_test"]["gold"][0][:-1])
        for reply in (
            "Submitted PO-9104 for $450.0. RACK-TRAY was released because the total was $510.00.",
            "PO-9104 confirmed ($450). RACK-TRAY did not fit the budget.",
        ):
            steps = base_steps + [bench_hard.say_step(reply)]
            rec = bench_v3.run_task(task, bench_hard.scripted_post(steps), "test", 4096)
            self.assertTrue(rec["passed"], f"should pass: {reply} -> {rec['detail']}")

    def test_schedule_accepts_12h_time_and_updates_list_rooms(self) -> None:
        env = v3_tasks_tools.schedule_env()
        res = env.call("book_meeting", {
            "room_id": "R-OAK",
            "date": "2027-05-12",
            "start_time": "15:30",
            "end_time": "16:30",
            "attendees": ["lin", "omar", "priya"],
        })
        self.assertIn("MTG-882", res)
        rooms_after = env.call("list_rooms", {"date": "2027-05-12"})
        self.assertIn("15:30", rooms_after)

        task = next(t for t in v3_tasks_tools.TASKS if t["id"] == "vt_constraint_schedule")
        base_steps = list(task["self_test"]["gold"][0][:-1])
        steps = base_steps + [bench_hard.say_step("Booked R-OAK at 3:30 PM (booking MTG-882).")]
        rec = bench_v3.run_task(task, bench_hard.scripted_post(steps), "test", 4096)
        self.assertTrue(rec["passed"], rec["detail"])


class TestBenchV3StatsAndCLI(unittest.TestCase):
    def test_default_out_name_has_v3_prefix(self) -> None:
        name = bench_v3._default_v3_out_name("qwen4", "off", None, False, 0.0, 42)
        self.assertTrue(name.startswith("v3_"), name)
        self.assertNotIn("hard_v2.1", name)

    def test_cli_validation(self) -> None:
        self.assertEqual(bench_v3.main(["--n-boot", "0", "--self-test"]), 2)
        self.assertEqual(bench_v3.main(["--base-url", "http://127.0.0.1:8080", "--seeds", ","]), 2)
        self.assertEqual(bench_v3.main(["--base-url", "http://127.0.0.1:8080", "--seeds", "42,42"]), 2)

    def test_bootstrap_half_tie_p_value(self) -> None:
        same = [{"id": f"t{i}", "category": "coding", "passed": i < 5, "score": 1.0 if i < 5 else 0.0} for i in range(10)]
        rep_same = bench_v3.paired_bootstrap_ci([same], [same], n_boot=1000, seed=1)
        self.assertEqual(rep_same["pass_rate"]["delta"], 0.0)
        self.assertEqual(rep_same["pass_rate"]["p_two_sided"], 1.0)

        better = [dict(r, passed=(r["passed"] or i in (5, 6, 7)), score=1.0 if (r["passed"] or i in (5, 6, 7)) else 0.0) for i, r in enumerate(same)]
        rep_better = bench_v3.paired_bootstrap_ci([same], [better], n_boot=2000, seed=1)
        self.assertAlmostEqual(rep_better["pass_rate"]["delta"], 0.3, places=4)
        self.assertLess(rep_better["pass_rate"]["p_two_sided"], 0.05)


class _MockLlamaServer:
    """Tiny HTTP mock of llama-server: /health, /tokenize, /v1/chat/completions."""

    def __init__(self) -> None:
        self.chat_payloads: list[dict] = []
        self.requests: list[tuple[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # noqa: ANN002
                pass

            def _send(self, obj: dict, code: int = 200) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                outer.requests.append(("GET", self.path))
                if self.path == "/health":
                    self._send({"status": "ok"})
                else:
                    self._send({}, 404)

            def do_POST(self) -> None:  # noqa: N802
                outer.requests.append(("POST", self.path))
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    payload = {}
                if self.path == "/tokenize":
                    self._send({"tokens": [1, 2, 3]})
                elif self.path == "/v1/chat/completions":
                    outer.chat_payloads.append(payload)
                    self._send(
                        {
                            "choices": [{"message": {"content": "ANSWER: x"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                        }
                    )
                else:
                    self._send({}, 404)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _capturing_post() -> tuple[list[dict], object]:
    captured: list[dict] = []

    def post(payload: dict) -> dict:
        captured.append(dict(payload))
        return {
            "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    return captured, post


class TestPenaltyFlagsAndResume(unittest.TestCase):
    def _task(self, kind: str) -> dict:
        return next(t for t in bench_v3.build_tasks() if t["kind"] == kind)

    def test_default_penalties_omit_payload_keys(self) -> None:
        for kind in ("chat", "tools"):
            captured, post = _capturing_post()
            bench_v3.run_task(self._task(kind), post, "m", 64)
            self.assertTrue(captured, kind)
            for payload in captured:
                for key in ("presence_penalty", "frequency_penalty", "penalty_last_n"):
                    self.assertNotIn(key, payload, f"{kind}: unexpected {key}")

    def test_explicit_penalties_included_in_payload(self) -> None:
        for kind in ("chat", "tools"):
            captured, post = _capturing_post()
            bench_v3.run_task(
                self._task(kind),
                post,
                "m",
                64,
                presence_penalty=0.5,
                frequency_penalty=0.1,
                penalty_last_n=256,
            )
            self.assertTrue(captured, kind)
            for payload in captured:
                self.assertEqual(payload.get("presence_penalty"), 0.5, kind)
                self.assertEqual(payload.get("frequency_penalty"), 0.1, kind)
                self.assertEqual(payload.get("penalty_last_n"), 256, kind)

    def test_cli_resume_skips_cached_seed_and_runs_missing(self) -> None:
        task = self._task("chat")
        mock = _MockLlamaServer()
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "run.json"
                s101_path = Path(td) / "run_s101.json"
                s101_payload = {
                    "metadata": {"temperature": 0.0, "seed": 101},
                    "results": [{"id": task["id"], "category": task["category"], "passed": True, "score": 1.0}],
                }
                s101_path.write_text(json.dumps(s101_payload), encoding="utf-8")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = bench_v3.main(
                        [
                            "--base-url", mock.base_url,
                            "--only", task["id"],
                            "--seeds", "101,202",
                            "--out", str(out),
                            "--resume",
                        ]
                    )
                self.assertEqual(rc, 0, buf.getvalue())
                self.assertEqual([p for p in mock.chat_payloads if p.get("seed") == 101], [])
                self.assertTrue([p for p in mock.chat_payloads if p.get("seed") == 202])
                self.assertTrue(s101_path.exists())
                s202_path = Path(td) / "run_s202.json"
                self.assertTrue(s202_path.exists())
                s202 = json.loads(s202_path.read_text(encoding="utf-8"))
                self.assertEqual(s202["metadata"]["seed"], 202)
                self.assertIsNone(s202["metadata"]["presence_penalty"])
                self.assertIsNone(s202["metadata"]["frequency_penalty"])
                self.assertIsNone(s202["metadata"]["penalty_last_n"])
                agg_path = Path(td) / "run_s101_agg2.json"
                self.assertTrue(agg_path.exists())
                agg = json.loads(agg_path.read_text(encoding="utf-8"))
                self.assertEqual(agg["aggregate"]["k"], 2)
                self.assertEqual(agg["aggregate"]["n_tasks"], 1)
                self.assertIn("[resume] loaded existing", buf.getvalue())
        finally:
            mock.close()

    def test_cli_resume_rejects_corrupt_or_mismatched(self) -> None:
        task = self._task("chat")
        good_result = [{"id": task["id"], "category": task["category"], "passed": True, "score": 1.0}]

        def run_resume(path: Path) -> int:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = bench_v3.main(
                    ["--base-url", "http://127.0.0.1:1", "--only", task["id"], "--seeds", "101", "--out", str(path), "--resume"]
                )
            self.assertTrue(err.getvalue().strip(), "expected error message on stderr")
            return rc

        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.json"
            corrupt.write_text("{not valid json", encoding="utf-8")
            self.assertEqual(run_resume(corrupt), 2)

            bad_ids = Path(td) / "bad_ids.json"
            bad_ids.write_text(
                json.dumps({"metadata": {"temperature": 0.0, "seed": 101}, "results": [{"id": "nope"}]}),
                encoding="utf-8",
            )
            self.assertEqual(run_resume(bad_ids), 2)

            bad_temp = Path(td) / "bad_temp.json"
            bad_temp.write_text(json.dumps({"metadata": {"temperature": 0.7, "seed": 101}, "results": good_result}), encoding="utf-8")
            self.assertEqual(run_resume(bad_temp), 2)

            bad_seed = Path(td) / "bad_seed.json"
            bad_seed.write_text(json.dumps({"metadata": {"temperature": 0.0, "seed": 999}, "results": good_result}), encoding="utf-8")
            self.assertEqual(run_resume(bad_seed), 2)

    def test_cli_resume_rejects_metadata_and_result_mismatches(self) -> None:
        task = self._task("chat")
        good_result = [{"id": task["id"], "category": task["category"], "passed": True, "score": 1.0}]
        base_meta = {
            "temperature": 0.0,
            "seed": 101,
            "grounding_prompt": False,
            "presence_penalty": None,
            "frequency_penalty": None,
            "penalty_last_n": None,
        }

        def run_resume(path: Path, extra: list[str] | None = None) -> int:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = bench_v3.main(
                    ["--base-url", "http://127.0.0.1:1", "--only", task["id"], "--seeds", "101", "--out", str(path), "--resume"]
                    + (extra or [])
                )
            self.assertTrue(err.getvalue().strip(), "expected error message on stderr")
            return rc

        with tempfile.TemporaryDirectory() as td:
            grounding = Path(td) / "grounding.json"
            grounding.write_text(
                json.dumps({"metadata": {**base_meta, "grounding_prompt": True}, "results": good_result}),
                encoding="utf-8",
            )
            self.assertEqual(run_resume(grounding), 2)

            grounding_on_missing = Path(td) / "grounding_off.json"
            grounding_on_missing.write_text(
                json.dumps({"metadata": {**base_meta, "grounding_prompt": False}, "results": good_result}),
                encoding="utf-8",
            )
            self.assertEqual(run_resume(grounding_on_missing, ["--grounding-prompt"]), 2)

            pen_mismatch = Path(td) / "pen_mismatch.json"
            pen_mismatch.write_text(
                json.dumps({"metadata": {**base_meta, "presence_penalty": 0.4}, "results": good_result}),
                encoding="utf-8",
            )
            self.assertEqual(run_resume(pen_mismatch), 2)

            legacy_meta = {"temperature": 0.0, "seed": 101}
            legacy_pen = Path(td) / "legacy_pen.json"
            legacy_pen.write_text(json.dumps({"metadata": legacy_meta, "results": good_result}), encoding="utf-8")
            self.assertEqual(run_resume(legacy_pen, ["--presence-penalty", "0.4"]), 2)

            missing_meta = Path(td) / "missing_meta.json"
            missing_meta.write_text(json.dumps({"results": good_result}), encoding="utf-8")
            self.assertEqual(run_resume(missing_meta), 2)

            no_passed = Path(td) / "no_passed.json"
            no_passed.write_text(
                json.dumps(
                    {
                        "metadata": base_meta,
                        "results": [{"id": task["id"], "category": task["category"], "score": 1.0}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_resume(no_passed), 2)

            no_category = Path(td) / "no_category.json"
            no_category.write_text(
                json.dumps(
                    {
                        "metadata": base_meta,
                        "results": [{"id": task["id"], "passed": True, "score": 1.0}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_resume(no_category), 2)

    def test_cli_resume_accepts_legacy_without_penalty_keys(self) -> None:
        task = self._task("chat")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "legacy.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {"temperature": 0.0, "seed": 101},
                        "results": [{"id": task["id"], "category": task["category"], "passed": True, "score": 1.0}],
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bench_v3.main(
                    ["--base-url", "http://127.0.0.1:1", "--only", task["id"], "--seeds", "101", "--out", str(path), "--resume"]
                )
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("[resume] loaded existing", buf.getvalue())

    def test_cli_resume_all_cached_zero_requests_and_agg_metadata(self) -> None:
        task = self._task("chat")
        good_result = [{"id": task["id"], "category": task["category"], "passed": True, "score": 1.0}]
        mock = _MockLlamaServer()
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "run.json"
                for sd in (101, 202):
                    p = Path(td) / f"run_s{sd}.json"
                    meta = {
                        "temperature": 0.0,
                        "seed": sd,
                        "grounding_prompt": False,
                        "presence_penalty": None,
                        "frequency_penalty": None,
                        "penalty_last_n": None,
                    }
                    p.write_text(json.dumps({"metadata": meta, "results": good_result}), encoding="utf-8")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = bench_v3.main(
                        [
                            "--base-url", mock.base_url,
                            "--only", task["id"],
                            "--seeds", "101,202",
                            "--out", str(out),
                            "--resume",
                        ]
                    )
                self.assertEqual(rc, 0, buf.getvalue())
                self.assertEqual(mock.requests, [], "all-cached resume must not hit the server")
                self.assertEqual(mock.chat_payloads, [])
                agg_path = Path(td) / "run_s101_agg2.json"
                self.assertTrue(agg_path.exists())
                agg = json.loads(agg_path.read_text(encoding="utf-8"))
                self.assertEqual(agg["aggregate"]["k"], 2)
                meta = agg["metadata"]
                self.assertIs(meta["grounding_prompt"], False)
                self.assertIn("presence_penalty", meta)
                self.assertIn("frequency_penalty", meta)
                self.assertIn("penalty_last_n", meta)
                self.assertIsNone(meta["presence_penalty"])
                self.assertIsNone(meta["frequency_penalty"])
                self.assertIsNone(meta["penalty_last_n"])
        finally:
            mock.close()

    def test_cli_resume_overwrite_conflict_and_invalid_penalties(self) -> None:
        def run_cli(extra: list[str]) -> int:
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                return bench_v3.main(["--base-url", "http://127.0.0.1:1"] + extra)

        self.assertEqual(run_cli(["--resume", "--overwrite"]), 2)
        self.assertEqual(run_cli(["--penalty-last-n", "0"]), 2)
        self.assertEqual(run_cli(["--penalty-last-n", "-5"]), 2)
        self.assertEqual(run_cli(["--presence-penalty", "nan"]), 2)
        self.assertEqual(run_cli(["--frequency-penalty", "inf"]), 2)
        self.assertEqual(run_cli(["--presence-penalty", "2.5"]), 2)


class TestColabRunner(unittest.TestCase):
    def test_qwen4_candidates_keep_ple_on_cpu(self) -> None:
        for key, spec in colab_bench_v3.CANDIDATES.items():
            if key.startswith("qwen4_") and spec.backend == "llama_cpp":
                self.assertIn("-ot", spec.extra_server_args, key)
                self.assertIn("per_layer_token_embd=CPU", spec.extra_server_args, key)

    def test_stage1_dry_run_does_not_create_dir(self) -> None:
        ghost = HERE / "_nonexistent_dryrun_test_dir"
        self.assertFalse(ghost.exists())
        rc = colab_bench_v3.main(["stage1", "--dry-run", "--models", "qwen4_iq2xxs,groot_q4km", "--out-dir", str(ghost)])
        self.assertEqual(rc, 0)
        self.assertFalse(ghost.exists())


if __name__ == "__main__":
    unittest.main()
