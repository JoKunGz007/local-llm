#!/usr/bin/env python3
"""Unit tests for the v3 benchmark harness, sandbox hardening, scorers, stats, and Colab runner."""
from __future__ import annotations

import sys
import unittest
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
