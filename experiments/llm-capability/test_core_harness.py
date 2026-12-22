"""Reproducing unit tests for audited harness fixes in bench_cap.py and bench_hard.py."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HARNESS_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import bench_cap  # noqa: E402
import bench_hard  # noqa: E402


class TestBuildServerCmd(unittest.TestCase):
    def test_defaults_emit_jinja_auto_batch_ubatch_and_no_cache_prompt(self) -> None:
        args = bench_cap.build_parser().parse_args(["model.gguf"])
        with mock.patch.object(bench_cap, "server_supports_flag", return_value=True):
            cmd = bench_cap.build_server_cmd(args, Path("model.gguf"))
        self.assertIn("--jinja", cmd)
        lm_idx = cmd.index("-lm")
        self.assertEqual(cmd[lm_idx + 1], "auto")
        b_idx = cmd.index("-b")
        self.assertEqual(cmd[b_idx + 1], "2048")
        ub_idx = cmd.index("-ub")
        self.assertEqual(cmd[ub_idx + 1], "512")
        self.assertIn("--no-cache-prompt", cmd)

    def test_explicit_batch_and_ubatch_emit_both(self) -> None:
        args = bench_cap.build_parser().parse_args(["model.gguf", "--batch", "2048", "--ubatch", "2048"])
        cmd = bench_cap.build_server_cmd(args, Path("model.gguf"))
        b_idx = cmd.index("-b")
        self.assertEqual(cmd[b_idx + 1], "2048")
        ub_idx = cmd.index("-ub")
        self.assertEqual(cmd[ub_idx + 1], "2048")

    def test_quoted_extra_args_strips_outer_double_quotes(self) -> None:
        args = bench_cap.build_parser().parse_args(
            [
                "model.gguf",
                "--extra-args",
                '--chat-template-file "dir with spaces/tpl.jinja" -ot "per_layer_token_embd=CPU"',
            ]
        )
        cmd = bench_cap.build_server_cmd(args, Path("model.gguf"))
        self.assertIn("dir with spaces/tpl.jinja", cmd)
        self.assertIn("per_layer_token_embd=CPU", cmd)
        self.assertNotIn('"dir with spaces/tpl.jinja"', cmd)
        self.assertNotIn('"per_layer_token_embd=CPU"', cmd)

    def test_no_cache_prompt_omitted_when_server_missing(self) -> None:
        args = bench_cap.build_parser().parse_args(["model.gguf", "--server", "nonexistent-server.exe"])
        cmd = bench_cap.build_server_cmd(args, Path("model.gguf"))
        self.assertNotIn("--no-cache-prompt", cmd)

    def test_parse_extra_args_cases(self) -> None:
        self.assertEqual(bench_cap.parse_extra_args('"-ncmoe 24 -ot a=b"'), ["-ncmoe", "24", "-ot", "a=b"])
        self.assertEqual(
            bench_cap.parse_extra_args('"dir with spaces/a.jinja" "b.jinja"'),
            ["dir with spaces/a.jinja", "b.jinja"],
        )
        self.assertEqual(bench_cap.parse_extra_args('-ot "foo=CPU"'), ["-ot", "foo=CPU"])
        self.assertEqual(bench_cap.parse_extra_args('"dir with spaces/a.jinja"'), ["dir with spaces/a.jinja"])

        args = bench_cap.build_parser().parse_args(["model.gguf", "--extra-args", '"-ncmoe 24 -ot a=b"'])
        cmd = bench_cap.build_server_cmd(args, Path("model.gguf"))
        self.assertEqual(cmd[-4:], ["-ncmoe", "24", "-ot", "a=b"])


class TestExtractPythonCode(unittest.TestCase):
    def test_keeps_code_with_closing_think_comment(self) -> None:
        text = "```python\n# </think>\ndef f():\n    return 1\n```"
        extracted = bench_cap.extract_python_code(text)
        self.assertEqual(extracted, "# </think>\ndef f():\n    return 1")

    def test_strips_leading_think_fence_only(self) -> None:
        text = (
            "<think>drafting\n```python\ndef wrong():\n    return 0\n```\n</think>\n"
            "```python\n# </think>\ndef f():\n    return 1\n```"
        )
        extracted = bench_cap.extract_python_code(text)
        self.assertEqual(extracted, "# </think>\ndef f():\n    return 1")

    def test_parses_unclosed_python_fence_and_keeps_last_block(self) -> None:
        unclosed = "```python\ndef f(): return 1"
        self.assertEqual(bench_cap.extract_python_code(unclosed), "def f(): return 1")

        multi = "```python\ndef first(): return 0\n```\nCorrection:\n```python\ndef f(): return 1\n```"
        self.assertEqual(bench_cap.extract_python_code(multi), "def f(): return 1")

    def test_prefers_closed_fence_over_unclosed_trailing_fence(self) -> None:
        text = "```python\ndef first(): return 0\n```\nCorrection:\n```python\ndef f(): return 1"
        self.assertEqual(bench_cap.extract_python_code(text), "def first(): return 0")

        generic = "```\ndef first(): return 0\n```\nTrailing:\n```\ndef f(): return 1"
        self.assertEqual(bench_cap.extract_python_code(generic), "def first(): return 0")

    def test_strips_repeated_and_orphan_closing_think_outside_fences(self) -> None:
        repeated = "<think>first</think>\n<think>second</think>\n```python\n# </think>\ndef f():\n    return 1\n```"
        self.assertEqual(bench_cap.extract_python_code(repeated), "# </think>\ndef f():\n    return 1")

        orphan_fenced = (
            "drafting\n```python\ndef wrong(): return 0\n```\n</think>\n"
            "```python\n# </think>\ndef f():\n    return 1\n```"
        )
        self.assertEqual(bench_cap.extract_python_code(orphan_fenced), "# </think>\ndef f():\n    return 1")

        orphan_bare = "thinking step 1\n</think>\nthinking step 2\n</think>\ndef f():\n    return 1"
        self.assertEqual(bench_cap.extract_python_code(orphan_bare), "def f():\n    return 1")


class TestBenchCapRunnerAndMetadata(unittest.TestCase):
    def test_length_finish_reason_marks_truncated_failed_zero_score_and_stamps_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gguf = td_path / "dummy.gguf"
            gguf.write_bytes(b"GGUF")
            server = td_path / "llama-server.exe"
            server.write_bytes(b"MZ")
            out_json = td_path / "out.json"

            fake_proc = mock.MagicMock()
            fake_task = {
                "id": "t1",
                "category": "coding",
                "messages": [{"role": "user", "content": "hi"}],
                "scorer": lambda msg: (True, "ok"),
            }

            def fake_post(base_url: str, payload: dict, timeout_s: float = 180.0) -> dict:
                return {
                    "choices": [{"message": {"content": "done"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }

            with (
                mock.patch.object(bench_cap, "TASKS", [fake_task]),
                mock.patch.object(bench_cap, "start_server", return_value=(fake_proc, None)),
                mock.patch.object(bench_cap, "wait_for_health", return_value=None) as mock_wait,
                mock.patch.object(bench_cap, "measure_tokenizer_efficiency", return_value=(3.5, 4.5)),
                mock.patch.object(bench_cap, "post_chat", side_effect=fake_post),
                mock.patch.object(bench_cap, "get_driver_version", return_value="621.47"),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "bench_cap.py",
                        str(gguf),
                        "--server",
                        str(server),
                        "--batch",
                        "1024",
                        "--ubatch",
                        "256",
                        "--np",
                        "2",
                        "--extra-args",
                        '-ot "foo=CPU"',
                        "--out",
                        str(out_json),
                    ],
                ),
            ):
                rc = bench_cap.main()

            self.assertEqual(rc, 0)
            self.assertIs(mock_wait.call_args.kwargs.get("proc"), fake_proc)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            res = data["results"][0]
            self.assertTrue(res["truncated"])
            self.assertFalse(res["passed"])
            self.assertEqual(res["score"], 0.0)

            meta = data["metadata"]
            self.assertIsInstance(meta["server_cmd"], list)
            self.assertEqual(meta["load_mode"], "auto")
            self.assertEqual(meta["driver_version"], "621.47")
            self.assertEqual(meta["temperature"], 0)
            self.assertEqual(meta["seed"], 42)
            self.assertEqual(meta["batch"], 1024)
            self.assertEqual(meta["ubatch"], 256)
            self.assertEqual(meta["np"], 2)
            self.assertEqual(meta["extra_args"], '-ot "foo=CPU"')

    def test_wait_for_health_aborts_if_proc_exits(self) -> None:
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = 1
        with self.assertRaises(RuntimeError):
            bench_cap.wait_for_health("http://127.0.0.1:1", timeout_s=5.0, proc=fake_proc)

    def test_multiturn_preserves_reasoning_content_and_sends_cache_prompt_false(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gguf = td_path / "dummy.gguf"
            gguf.write_bytes(b"GGUF")
            server = td_path / "llama-server.exe"
            server.write_bytes(b"MZ")
            out_json = td_path / "cap_multi.json"
            fake_proc = mock.MagicMock()

            fake_task = {
                "id": "tool_weather",
                "category": "tools",
                "multiturn": True,
                "tools": bench_cap.TOOLS_SPEC,
                "messages": [{"role": "user", "content": "Weather in Chiang Mai?"}],
                "scorer": lambda msg: ("24" in (msg.get("content") or ""), "checked"),
            }
            seen_payloads: list[dict] = []
            steps = [
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": "Need weather tool for Chiang Mai.",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": '{"city": "Chiang Mai"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
                {
                    "choices": [
                        {"message": {"content": "It is 24C and raining."}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 6},
                },
            ]

            def fake_post(base_url: str, payload: dict, timeout_s: float = 180.0) -> dict:
                seen_payloads.append(json.loads(json.dumps(payload)))
                return steps.pop(0)

            with (
                mock.patch.object(bench_cap, "TASKS", [fake_task]),
                mock.patch.object(bench_cap, "start_server", return_value=(fake_proc, None)),
                mock.patch.object(bench_cap, "wait_for_health", return_value=None),
                mock.patch.object(bench_cap, "measure_tokenizer_efficiency", return_value=(3.5, 4.5)),
                mock.patch.object(bench_cap, "server_supports_flag", return_value=False),
                mock.patch.object(bench_cap, "post_chat", side_effect=fake_post),
                mock.patch.object(bench_cap, "get_driver_version", return_value="621.47"),
                mock.patch.object(sys, "argv", ["bench_cap.py", str(gguf), "--server", str(server), "--out", str(out_json)]),
            ):
                rc = bench_cap.main()

            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_payloads), 2)
            self.assertIs(seen_payloads[0].get("cache_prompt"), False)
            self.assertIs(seen_payloads[1].get("cache_prompt"), False)
            assistant_msgs = [m for m in seen_payloads[1]["messages"] if m["role"] == "assistant"]
            self.assertEqual(len(assistant_msgs), 1)
            self.assertEqual(assistant_msgs[0].get("reasoning_content"), "Need weather tool for Chiang Mai.")

    def test_base_url_metadata_nulls_unpassed_fields_and_skips_cache_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "ext.json"
            fake_task = {
                "id": "t1",
                "category": "coding",
                "messages": [{"role": "user", "content": "hi"}],
                "scorer": lambda msg: (True, "ok"),
            }
            seen_payloads: list[dict] = []

            def fake_post(base_url: str, payload: dict, timeout_s: float = 180.0) -> dict:
                seen_payloads.append(payload)
                return {
                    "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }

            with (
                mock.patch.object(bench_cap, "TASKS", [fake_task]),
                mock.patch.object(bench_cap, "wait_for_health", return_value=None),
                mock.patch.object(bench_cap, "measure_tokenizer_efficiency", return_value=(None, None)),
                mock.patch.object(bench_cap, "post_chat", side_effect=fake_post),
                mock.patch.object(bench_cap, "get_driver_version", return_value="621.47"),
                mock.patch.object(
                    sys,
                    "argv",
                    ["bench_cap.py", "--base-url", "http://127.0.0.1:9999/", "--model-name", "ext-model", "--out", str(out_json)],
                ),
            ):
                rc = bench_cap.main()

            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            meta = data["metadata"]
            self.assertEqual(meta["server_cmd"], "external:http://127.0.0.1:9999")
            for field in ("ngl", "ctx", "ctk", "ctv", "reasoning", "reasoning_budget", "batch", "ubatch", "load_mode", "np", "extra_args"):
                self.assertIsNone(meta[field], f"expected metadata[{field!r}] to be None on --base-url")
            self.assertNotIn("cache_prompt", seen_payloads[0])


class TestBenchHardBaseUrlMetadataAndCachePrompt(unittest.TestCase):
    def test_base_url_metadata_sets_unpassed_server_fields_to_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "ext.json"
            fake_task = {
                "id": "hg_context_conflict",
                "category": "grounding",
                "kind": "chat",
                "messages": [{"role": "user", "content": "q"}],
                "scorer": lambda msg: (True, 1.0, "ok"),
            }
            seen_payloads: list[dict] = []

            def fake_post(base_url: str, payload: dict, timeout_s: float = 900.0) -> dict:
                seen_payloads.append(payload)
                return {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }

            with (
                mock.patch.object(bench_hard, "TASKS", [fake_task]),
                mock.patch.object(bench_hard, "wait_for_health", return_value=None) as mock_wait,
                mock.patch.object(bench_hard, "measure_tokenizer_efficiency", return_value=(None, None)),
                mock.patch.object(bench_hard, "post_chat", side_effect=fake_post),
                mock.patch.object(bench_cap, "get_driver_version", return_value="621.47"),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "bench_hard.py",
                        "--base-url",
                        "http://127.0.0.1:9999/",
                        "--model-name",
                        "ext-model",
                        "--skip-long",
                        "--out",
                        str(out_json),
                    ],
                ),
            ):
                rc = bench_hard.main()

            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            meta = data["metadata"]
            self.assertEqual(meta["server_cmd"], "external:http://127.0.0.1:9999")
            for field in ("ctx", "ctk", "ctv", "reasoning", "reasoning_budget", "batch", "ubatch", "ngl", "load_mode"):
                self.assertIsNone(meta[field], f"expected metadata[{field!r}] to be None on --base-url")
            self.assertIn("max_tokens", meta)
            self.assertIn("long_tokens", meta)
            self.assertNotIn("cache_prompt", seen_payloads[0])

    def test_local_run_sends_cache_prompt_false_when_no_cache_prompt_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gguf = td_path / "dummy.gguf"
            gguf.write_bytes(b"GGUF")
            server = td_path / "llama-server.exe"
            server.write_bytes(b"MZ")
            out_json = td_path / "local.json"
            fake_proc = mock.MagicMock()
            fake_task = {
                "id": "hg_context_conflict",
                "category": "grounding",
                "kind": "chat",
                "messages": [{"role": "user", "content": "q"}],
                "scorer": lambda msg: (True, 1.0, "ok"),
            }
            seen_payloads: list[dict] = []

            def fake_post(base_url: str, payload: dict, timeout_s: float = 900.0) -> dict:
                seen_payloads.append(payload)
                return {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }

            with (
                mock.patch.object(bench_hard, "TASKS", [fake_task]),
                mock.patch.object(bench_hard, "start_server", return_value=(fake_proc, None)),
                mock.patch.object(bench_hard, "wait_for_health", return_value=None) as mock_wait,
                mock.patch.object(bench_hard, "measure_tokenizer_efficiency", return_value=(3.5, 4.5)),
                mock.patch.object(bench_hard, "post_chat", side_effect=fake_post),
                mock.patch.object(bench_cap, "server_supports_flag", return_value=False),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "bench_hard.py",
                        str(gguf),
                        "--server",
                        str(server),
                        "--skip-long",
                        "--out",
                        str(out_json),
                    ],
                ),
            ):
                rc = bench_hard.main()

            self.assertEqual(rc, 0)
            self.assertIs(mock_wait.call_args.kwargs.get("proc"), fake_proc)
            self.assertIs(seen_payloads[0].get("cache_prompt"), False)


class TestBenchHardScorersAndParsing(unittest.TestCase):
    def test_grounding_scorers_use_last_answer_for_self_correction(self) -> None:
        ok, score, _ = bench_hard.score_hg_context({"content": "port=6379; timeout_s=30\nport=6612; timeout_s=17"})
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, _ = bench_hard.score_hg_context({"content": "port=6612; timeout_s=17\nport=6379; timeout_s=30"})
        self.assertFalse(ok)

        ok, score, _ = bench_hard.score_hg_abstention({"content": "pool_size=10; port=not found\npool_size=20; port=not found"})
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, _ = bench_hard.score_hg_abstention({"content": "pool_size=20; port=not found\npool_size=10; port=not found"})
        self.assertFalse(ok)

        ok, score, _ = bench_hard.score_hg_override({"content": "tokens=7,000\ntokens=8400"})
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, _ = bench_hard.score_hg_override({"content": "tokens=8400\ntokens=7000"})
        self.assertFalse(ok)

    def test_hc_expr_eval_ast_ban_allows_comment_and_blocks_eval_or_ast_import(self) -> None:
        task = next(t for t in bench_hard.TASKS if t["id"] == "hc_expr_eval")
        scorer = task["scorer"]

        ok, score, detail = scorer({"content": bench_hard.fence("# no eval() or import ast\n" + bench_hard.EXPR_GOLD)})
        self.assertTrue(ok, detail)
        self.assertEqual(score, 1.0)

        ok_eval, _, _ = scorer({"content": bench_hard.fence("def evaluate(expr):\n    return float(eval(expr.replace('^', '**')))\n")})
        self.assertFalse(ok_eval)

        ok_imp, _, _ = scorer({"content": bench_hard.fence('def evaluate(expr):\n    return float(__import__("ast").literal_eval(expr))\n')})
        self.assertFalse(ok_imp)

    def test_parse_answer_strips_trailing_period_and_backticks(self) -> None:
        self.assertEqual(bench_hard.parse_answer("ANSWER: `Gdansk`."), "Gdansk")
        self.assertEqual(bench_hard.parse_answer("ANSWER: `Gdansk.`"), "Gdansk")
        self.assertEqual(bench_hard.parse_answer("ANSWER: **Gdansk**."), "Gdansk")

    def test_multiturn_loop_preserves_reasoning_content_and_rejects_empty_content_rc(self) -> None:
        task = next(t for t in bench_hard.TASKS if t["id"] == "ht_error_recovery")
        seen_histories: list[list[dict]] = []
        steps = [
            lambda msgs: {
                "content": "",
                "reasoning_content": "Need to book the flight.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "book_flight", "arguments": '{"from":"Bangkok","to":"Chiang Mai","date":"2027-03-14"}'}}
                ],
            },
            lambda msgs: {
                "content": "",
                "reasoning_content": f"Booked. Reference {bench_hard.last_tool_json(msgs)['booking_reference']}.",
            },
        ]

        def post(payload: dict) -> dict:
            seen_histories.append([dict(m) for m in payload["messages"]])
            msg = steps.pop(0)(payload["messages"])
            reason = "tool_calls" if msg.get("tool_calls") else "stop"
            return {"choices": [{"message": msg, "finish_reason": reason}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

        rec = bench_hard.run_task(task, post, "selftest", 256)
        assistant_hist = [m for m in seen_histories[1] if m["role"] == "assistant"]
        self.assertEqual(len(assistant_hist), 1)
        self.assertEqual(assistant_hist[0].get("reasoning_content"), "Need to book the flight.")
        self.assertFalse(rec["passed"])
        self.assertEqual(rec["score"], 0.0)
        self.assertIn("no final answer", rec["detail"])
        self.assertTrue(rec.get("empty_content_has_rc"))

    def test_summarize_results_includes_coding_tools(self) -> None:
        fake = [
            {"category": "coding", "passed": True, "score": 1.0},
            {"category": "coding", "passed": False, "score": 0.5},
            {"category": "tools", "passed": True, "score": 1.0},
            {"category": "thai", "passed": False, "score": 0.0},
        ]
        summary = bench_hard.summarize_results(fake)
        self.assertEqual(summary["coding_tools"], {"passed": 2, "total": 3, "mean_score": 0.833})
        self.assertIsNone(bench_hard.summarize_results([{"category": "thai", "passed": True, "score": 1.0}])["coding_tools"])


if __name__ == "__main__":
    unittest.main()
