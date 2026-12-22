#!/usr/bin/env python3
"""Unit tests for bench_speed.py, compare.py, bench_niah.py, and bench_hw.py."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

CAP_DIR = Path(__file__).resolve().parent
if str(CAP_DIR) not in sys.path:
    sys.path.insert(0, str(CAP_DIR))

import bench_hw  # noqa: E402
import bench_niah  # noqa: E402
import bench_speed  # noqa: E402
import compare  # noqa: E402


MIB = 1024 * 1024


def _make_tp_cols(amd_dedic: float, amd_shared: float, nv_dedic: float, nv_shared: float,
                  disk_bps: float = 0.0, avail_ram_mb: float = 4000.0) -> dict[str, float]:
    return {
        r"\\HOST\GPU Adapter Memory(luid_amd_phys_0)\Dedicated Usage": amd_dedic * MIB,
        r"\\HOST\GPU Adapter Memory(luid_amd_phys_0)\Shared Usage": amd_shared * MIB,
        r"\\HOST\GPU Adapter Memory(luid_nv_phys_0)\Dedicated Usage": nv_dedic * MIB,
        r"\\HOST\GPU Adapter Memory(luid_nv_phys_0)\Shared Usage": nv_shared * MIB,
        r"\\HOST\PhysicalDisk(_Total)\Disk Read Bytes/sec": disk_bps,
        r"\\HOST\Memory\Available MBytes": avail_ram_mb,
    }


class TestBenchSpeed(unittest.TestCase):
    def test_adapter_matcher_never_matches_igpu_at_idle(self) -> None:
        sampler = bench_speed.Sampler(nvidia_luid=None)
        idle_cols = _make_tp_cols(amd_dedic=405, amd_shared=1015, nv_dedic=20, nv_shared=40)
        load_cols = _make_tp_cols(amd_dedic=405, amd_shared=1015, nv_dedic=6200, nv_shared=180)

        # Idle dGPU at 0 MiB (and also 360 MiB where AMD 405 is numerically closer than NV 20)
        s0 = sampler._record_sample(0.0, {"t": 1.0, "cols": idle_cols}, t_sample=1.0)
        self.assertNotEqual(s0["shared_mib"], 1015.0)
        s1 = sampler._record_sample(360.0, {"t": 2.0, "cols": idle_cols}, t_sample=2.0)
        self.assertNotEqual(s1["shared_mib"], 1015.0)

        # Model loads (>1500 MiB): locks onto NVIDIA adapter
        s2 = sampler._record_sample(6200.0, {"t": 3.0, "cols": load_cols}, t_sample=3.0)
        self.assertAlmostEqual(s2["shared_mib"], 180.0, places=3)

        # Shutdown drops dGPU back to 0 MiB: remains locked onto NVIDIA, never AMD 1015 MiB
        s3 = sampler._record_sample(0.0, {"t": 4.0, "cols": idle_cols}, t_sample=4.0)
        self.assertAlmostEqual(s3["shared_mib"], 40.0, places=3)

    def test_adapter_matcher_deterministic_luid(self) -> None:
        sampler = bench_speed.Sampler(nvidia_luid="luid_nv")
        idle_cols = _make_tp_cols(amd_dedic=405, amd_shared=1015, nv_dedic=20, nv_shared=40)
        s0 = sampler._record_sample(0.0, {"t": 1.0, "cols": idle_cols}, t_sample=1.0)
        self.assertAlmostEqual(s0["shared_mib"], 40.0, places=3)

    def test_disk_integrator_deduplicates_latest_tp_using_tp_t(self) -> None:
        sampler = bench_speed.Sampler(nvidia_luid="luid_nv")
        tp0 = {"t": 100.0, "cols": _make_tp_cols(405, 1015, 6200, 180, disk_bps=10_000_000.0, avail_ram_mb=4000.0)}
        tp1 = {"t": 102.0, "cols": _make_tp_cols(405, 1015, 6200, 180, disk_bps=20_000_000.0, avail_ram_mb=1500.0)}
        tp2 = {"t": 103.0, "cols": _make_tp_cols(405, 1015, 6200, 180, disk_bps=30_000_000.0, avail_ram_mb=2000.0)}

        sampler._record_sample(6200.0, tp0, t_sample=100.4)
        sampler._record_sample(6200.0, tp0, t_sample=101.4)  # duplicate _latest_tp row
        sampler._record_sample(6200.0, tp1, t_sample=102.3)
        sampler._record_sample(6200.0, tp2, t_sample=103.8)

        win = sampler.window(100.0, 103.0)
        # (102.0 - 100.0) * 20e6 + (103.0 - 102.0) * 30e6 = 70e6 B = 70.0 MB
        self.assertAlmostEqual(win["disk_read_mb"], 70.0, places=3)
        self.assertAlmostEqual(win["min_avail_ram_mb"], 1500.0, places=3)

    def test_build_filler_handles_empty_tokenize(self) -> None:
        with mock.patch.object(bench_speed, "count_tokens", return_value=0):
            text = bench_speed.build_filler("http://127.0.0.1:18081", 16384)
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 100)
        self.assertLess(len(text), 200_000)

    def test_missing_shared_usage_returns_none_not_zero(self) -> None:
        sampler = bench_speed.Sampler(nvidia_luid="luid_nv")
        cols = {
            r"\\HOST\GPU Adapter Memory(luid_nv_phys_0)\Dedicated Usage": 6200 * MIB,
            r"\\HOST\PhysicalDisk(_Total)\Disk Read Bytes/sec": 0.0,
            r"\\HOST\Memory\Available MBytes": 4000.0,
        }
        s0 = sampler._record_sample(6200.0, {"t": 1.0, "cols": cols}, t_sample=1.0)
        self.assertIsNone(s0["shared_mib"])

    def test_typeperf_csv_timestamp_parsing_and_fallback(self) -> None:
        sampler = bench_speed.Sampler(nvidia_luid="luid_nv")
        csv_text = (
            '"(PDH-CSV 4.0)","\\\\HOST\\\\PhysicalDisk(_Total)\\\\Disk Read Bytes/sec","\\\\HOST\\\\Memory\\\\Available MBytes"\n'
            '"12/22/2026 10:00:00.500","10000000.0","4000.0"\n'
            '"12/22/2026 10:00:02.500","25000000.0","3500.0"\n'
            '"not-a-timestamp","5000000.0","3400.0"\n'
        )
        fake_tp = mock.MagicMock()
        fake_tp.stdout = io.StringIO(csv_text)
        sampler._tp = fake_tp
        with mock.patch.object(bench_speed.time, "time", return_value=1999999999.0):
            sampler._read_typeperf()

        t0 = datetime(2026, 12, 22, 10, 0, 0, 500000).timestamp()
        t1 = datetime(2026, 12, 22, 10, 0, 2, 500000).timestamp()
        self.assertEqual(len(sampler._tp_samples), 3)
        self.assertAlmostEqual(sampler._tp_samples[0]["t"], t0, places=3)
        self.assertAlmostEqual(sampler._tp_samples[1]["t"], t1, places=3)
        self.assertAlmostEqual(sampler._tp_samples[2]["t"], 1999999999.0, places=3)

        win = sampler.window(t0, t1)
        # (t1 - t0) = 2.0s * 25,000,000 B/s = 50.0 MB
        self.assertAlmostEqual(win["disk_read_mb"], 50.0, places=3)

    def test_main_emits_ubatch_to_build_server_cmd_and_stamps_terminated(self) -> None:
        class FakeSampler:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def window(self, t0: float, t1: float) -> dict:
                return {
                    "peak_vram_mib": 7100.0,
                    "peak_shared_mib": 150.0,
                    "min_avail_ram_mb": 4000.0,
                    "disk_read_mb": 10.0,
                }

        def run_case(extra_argv: list[str], tag: str) -> tuple[dict, list[str]]:
            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td)
                fake_proc = mock.MagicMock()
                fake_proc.poll.return_value = None
                fake_proc.returncode = 1
                fake_log = mock.MagicMock()

                def fake_post(url: str, payload: dict, timeout: float) -> dict:
                    if url.endswith("/tokenize"):
                        return {"tokens": [1, 2, 3]}
                    return {
                        "timings": {"prompt_n": 10, "prompt_per_second": 100.0, "predicted_n": 8, "predicted_per_second": 40.0, "prompt_ms": 100.0, "predicted_ms": 200.0},
                        "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                    }

                with (
                    mock.patch.object(bench_speed, "OUT_DIR", out_dir),
                    mock.patch.object(bench_speed, "Sampler", FakeSampler),
                    mock.patch.object(bench_speed, "start_server", return_value=(fake_proc, fake_log)),
                    mock.patch.object(bench_speed, "wait_for_health", return_value=None),
                    mock.patch.object(bench_speed, "post_json", side_effect=fake_post),
                    mock.patch.object(bench_speed, "get_avail_ram_mb", return_value=8000.0),
                    mock.patch.object(bench_speed.bench_cap, "get_driver_version", return_value="621.47"),
                    mock.patch.object(bench_speed.bench_cap, "build_server_cmd", wraps=bench_speed.bench_cap.build_server_cmd) as spy_cmd,
                    mock.patch.object(bench_speed.subprocess, "run", side_effect=RuntimeError("no nvidia-smi")),
                    mock.patch.object(sys, "argv", ["bench_speed.py", "model.gguf", "--tag", tag, "--depths", "0", "--reps", "1", *extra_argv]),
                ):
                    rc = bench_speed.main()
                self.assertEqual(rc, 0)
                data = json.loads((out_dir / f"speed_{tag}.json").read_text(encoding="utf-8"))
                return data, spy_cmd.call_args.args[0]

        res_default, ns_default = run_case(["--batch", "2048"], "ub_default")
        self.assertEqual(ns_default.ubatch, 2048)
        self.assertEqual(res_default["ubatch"], 2048)
        self.assertTrue(res_default["server_terminated"])
        self.assertIn("-ub", res_default["cmd"])
        self.assertEqual(res_default["cmd"][res_default["cmd"].index("-ub") + 1], "2048")

        res_explicit, ns_explicit = run_case(["--batch", "2048", "--ubatch", "512"], "ub_explicit")
        self.assertEqual(ns_explicit.ubatch, 512)
        self.assertEqual(res_explicit["ubatch"], 512)
        self.assertEqual(res_explicit["cmd"][res_explicit["cmd"].index("-b") + 1], "2048")
        self.assertEqual(res_explicit["cmd"][res_explicit["cmd"].index("-ub") + 1], "512")


class TestCompare(unittest.TestCase):
    def test_parse_cmd_flags_expanded_and_negative_ngl(self) -> None:
        cmd = [
            "llama-server.exe",
            "-m", r"models\a.gguf",
            "--ngl", "-1",
            "--ctx-size", "32768",
            "-ot", "per_layer_token_embd=CPU",
            "--batch-size", "2048",
            "--ubatch-size", "512",
            "--cache-type-k", "q4_0",
            "--cache-type-v", "q4_0",
            "-t", "8",
            "-tb", "8",
            "-cram", "0",
            "-np", "1",
            "-fa", "on",
            "--spec-draft-n-max", "4",
            "--spec-draft-p-min", "0.5",
        ]
        flags = compare._parse_cmd_flags(cmd)
        self.assertEqual(flags.get("-m"), r"models\a.gguf")
        self.assertEqual(flags.get("-ngl"), "-1")
        self.assertEqual(flags.get("-c"), "32768")
        self.assertEqual(flags.get("-ot"), "per_layer_token_embd=CPU")
        self.assertEqual(flags.get("-b"), "2048")
        self.assertEqual(flags.get("-ub"), "512")
        self.assertEqual(flags.get("-ctk"), "q4_0")
        self.assertEqual(flags.get("-ctv"), "q4_0")
        self.assertEqual(flags.get("-t"), "8")
        self.assertEqual(flags.get("-tb"), "8")
        self.assertEqual(flags.get("-cram"), "0")
        self.assertEqual(flags.get("-np"), "1")
        self.assertEqual(flags.get("-fa"), "on")
        self.assertEqual(flags.get("--spec-draft-n-max"), "4")
        self.assertEqual(flags.get("--spec-draft-p-min"), "0.5")

    def test_compare_speed_flags_m_error_draft_accept_and_disk_thrash(self) -> None:
        base = {
            "cmd": ["llama-server.exe", "-m", "base.gguf", "-ngl", "999"],
            "ctx": 32768, "batch": 512, "gen": 256, "reps": 3, "driver_version": "621.47",
            "load_peak": {"disk_read_mb": 1000.0, "min_avail_ram_mb": 2000.0},
            "depths": {
                "0": {"pp_mean": 100.0, "tg_mean": 40.0, "peak_vram_mib": 7000.0, "peak_shared_mib": 100.0, "disk_read_mb": 50.0},
                "16384": {"pp_mean": 1500.0, "tg_mean": 38.0, "peak_vram_mib": 7200.0, "peak_shared_mib": 100.0, "disk_read_mb": 50.0},
            },
            "error": None, "server_exit": 0,
        }
        cand = {
            "cmd": ["llama-server.exe", "-m", "cand.gguf", "-ngl", "999"],
            "ctx": 32768, "batch": 512, "gen": 256, "reps": 3, "driver_version": "621.47",
            "load_peak": {"disk_read_mb": 4000.0, "min_avail_ram_mb": 200.0},
            "depths": {
                "0": {"pp_mean": 90.0, "tg_mean": 39.0, "peak_vram_mib": 7000.0, "peak_shared_mib": 100.0, "disk_read_mb": 60.0},
                "16384": {"pp_mean": 1400.0, "tg_mean": 35.0, "peak_vram_mib": 7200.0, "peak_shared_mib": 100.0, "disk_read_mb": 1000.0, "draft_accept_mean": 0.4},
            },
            "error": "RuntimeError: boom", "server_exit": 1, "peak_shared_mib": 300.0,
        }
        res = compare.compare_speed(base, cand)
        confs = res["confounders"]
        rfs = res["red_flags"]
        self.assertTrue(any("-m:" in c for c in confs), confs)
        self.assertTrue(any("error" in f.lower() for f in rfs), rfs)
        self.assertTrue(any("server_exit" in f for f in rfs), rfs)
        self.assertTrue(any("16384" in f and "draft_accept_mean=0.400 < 0.5" in f for f in rfs), rfs)
        self.assertTrue(any("disk_read_mb" in f and "16384" in f for f in rfs), rfs)
        self.assertTrue(any("load_peak.disk_read_mb" in f for f in rfs), rfs)
        self.assertTrue(any("min_avail_ram_mb" in f for f in rfs), rfs)
        self.assertTrue(any("startup/shutdown iGPU adapter-matching race" in f for f in rfs), rfs)

        # None / empty depths check
        empty_run = dict(base, depths={})
        rfs_empty = compare.compare_speed(base, empty_run)["red_flags"]
        self.assertTrue(any("depths" in f.lower() for f in rfs_empty), rfs_empty)

    def test_compare_speed_clean_windows_server_exit_and_no_cache_prompt(self) -> None:
        def make_run(**overrides):
            run = {
                "cmd": ["llama-server.exe", "-m", "m.gguf", "-ngl", "999", "--no-cache-prompt"],
                "ctx": 32768,
                "batch": 2048,
                "gen": 256,
                "reps": 3,
                "driver_version": "621.47",
                "load_peak": {"disk_read_mb": 500.0, "min_avail_ram_mb": 2000.0},
                "depths": {
                    "0": {"pp_mean": 100.0, "tg_mean": 40.0, "peak_vram_mib": 7000.0, "peak_shared_mib": 100.0, "disk_read_mb": 50.0},
                    "16384": {"pp_mean": 1500.0, "tg_mean": 38.0, "peak_vram_mib": 7200.0, "peak_shared_mib": 100.0, "disk_read_mb": 50.0},
                },
                "error": None,
                "server_exit": 1,
            }
            run.update(overrides)
            return run

        # Historical clean Windows proc.terminate() run: server_exit=1, error=None, valid depths -> NOT flagged
        clean_res = compare.compare_speed(make_run(), make_run())
        self.assertFalse(any("server_exit" in f for f in clean_res["red_flags"]), clean_res["red_flags"])

        # server_terminated=True also suppresses non-zero server_exit
        terminated_res = compare.compare_speed(
            make_run(server_exit=2, server_terminated=True),
            make_run(),
        )
        self.assertFalse(any("server_exit" in f for f in terminated_res["red_flags"]), terminated_res["red_flags"])

        # Still flag when error != None
        err_res = compare.compare_speed(make_run(), make_run(error="TimeoutError: hung"))
        self.assertTrue(any("server_exit" in f for f in err_res["red_flags"]), err_res["red_flags"])
        self.assertTrue(any("error:" in f for f in err_res["red_flags"]), err_res["red_flags"])

        # Still flag when server_exit == 2 without server_terminated
        exit2_res = compare.compare_speed(make_run(), make_run(server_exit=2))
        self.assertTrue(any("server_exit=2 != 0" in f for f in exit2_res["red_flags"]), exit2_res["red_flags"])

        # Still flag when a depth entry has tg_mean=None or depths is empty
        null_depth_res = compare.compare_speed(
            make_run(),
            make_run(depths={"0": {"pp_mean": 100.0, "tg_mean": None}}),
        )
        self.assertTrue(any("server_exit=1 != 0" in f for f in null_depth_res["red_flags"]), null_depth_res["red_flags"])

        # --no-cache-prompt flag difference surfaced as confounder
        ncp_res = compare.compare_speed(
            make_run(),
            make_run(cmd=["llama-server.exe", "-m", "m.gguf", "-ngl", "999"]),
        )
        self.assertTrue(any("--no-cache-prompt" in c for c in ncp_res["confounders"]), ncp_res["confounders"])

    def test_disk_thrash_ratio_threshold_and_inf_formatting(self) -> None:
        self.assertIsNone(compare._disk_thrash_ratio(0.5, 2.0))
        self.assertIsNone(compare._disk_thrash_ratio(0.0, 50.0))
        ratio = compare._disk_thrash_ratio(0.0, 200.0)
        self.assertIsNotNone(ratio)
        self.assertTrue(math.isinf(ratio))

        base = {
            "cmd": ["llama-server.exe", "-m", "m.gguf"],
            "ctx": 32768, "batch": 512, "gen": 256, "reps": 3, "driver_version": "621.47",
            "load_peak": {"disk_read_mb": 0.0, "min_avail_ram_mb": 2000.0},
            "depths": {"0": {"pp_mean": 100.0, "tg_mean": 40.0, "disk_read_mb": 0.0}},
            "error": None, "server_exit": 0,
        }
        cand = {
            "cmd": ["llama-server.exe", "-m", "m.gguf"],
            "ctx": 32768, "batch": 512, "gen": 256, "reps": 3, "driver_version": "621.47",
            "load_peak": {"disk_read_mb": 200.0, "min_avail_ram_mb": 2000.0},
            "depths": {"0": {"pp_mean": 100.0, "tg_mean": 40.0, "disk_read_mb": 200.0}},
            "error": None, "server_exit": 0,
        }
        rfs = compare.compare_speed(base, cand)["red_flags"]
        disk_flags = [f for f in rfs if "disk_read_mb" in f]
        self.assertEqual(len(disk_flags), 2, rfs)
        for df in disk_flags:
            self.assertNotIn("infx", df.lower())
            self.assertIn("0 -> 200", df)

    def test_hard_red_flags_empty_content_has_rc_and_transcript_rc_leak(self) -> None:
        data = {
            "metadata": {
                "reasoning": "off",
                "en_chars_per_token": 4.5,
                "driver_version": "621.47",
                "server_cmd": ["llama-server.exe", "--no-cache-prompt"],
            },
            "results": [
                {
                    "id": "ht_book",
                    "turns_used": 2,
                    "prompt_tokens": 500,
                    "completion_tokens": 120,
                    "empty_content_has_rc": True,
                    "transcript": [
                        {"content": "", "reasoning_content": "hidden tool thought", "calls": [{"name": "book"}]},
                        {"content": "", "reasoning_content": "final answer in rc", "calls": []},
                    ],
                    "passed": False,
                    "score": 0.0,
                }
            ],
        }
        rfs = compare._hard_red_flags("cand", data)
        self.assertTrue(any("empty_content_has_rc" in f or "empty content while reasoning_content" in f for f in rfs), rfs)
        self.assertTrue(any("transcript" in f and "reasoning_content" in f and "reasoning=off" in f for f in rfs), rfs)

    def test_compare_hard_flags_ngl_max_tokens_task_mismatch_and_model_drift(self) -> None:
        base = {
            "metadata": {
                "eval_version": "v2.1", "model_name": "model_a", "ngl": 99, "ctx": 32768,
                "ctk": "q4_0", "ctv": "q4_0", "reasoning": "off", "max_tokens": None,
                "max_tokens_by_category": {"coding": 8192}, "long_tokens": [16000],
                "en_chars_per_token": 5.9, "driver_version": "621.47",
                "server_cmd": ["llama-server.exe", "-b", "512", "-ub", "512", "-lm", "mmap"],
                "mean_gen_tok_s": 40.0, "passed": 2, "total": 2, "categories": {},
            },
            "results": [
                {"id": f"t_{i}", "turns_used": 1, "prompt_tokens": 500 + i, "completion_tokens": 100, "content": "ok", "passed": True, "score": 1.0}
                for i in range(23)
            ],
        }
        cand = {
            "metadata": {
                "eval_version": "v2.1", "model_name": "model_b", "ngl": 28, "ctx": 32768,
                "ctk": "q4_0", "ctv": "q4_0", "reasoning": "off", "max_tokens": 1024,
                "max_tokens_by_category": {"coding": 1024}, "long_tokens": [8000],
                "en_chars_per_token": 4.1, "driver_version": "621.47",
                "server_cmd": ["llama-server.exe", "-b", "2048", "-ub", "2048", "-lm", "none"],
                "mean_gen_tok_s": 20.0, "passed": 1, "total": 2, "categories": {},
            },
            "results": [
                {"id": f"t_{i}", "turns_used": 1, "prompt_tokens": 600 + i, "completion_tokens": 100,
                 "content": "ok", "reasoning_content": "leaked", "passed": True, "score": 1.0}
                for i in range(22)
            ] + [
                {"id": "extra_task", "turns_used": 1, "prompt_tokens": 600, "completion_tokens": 100,
                 "content": "ok", "truncated": True, "finish_reason": "length", "passed": False, "score": 0.0}
            ],
        }
        res = compare.compare_hard(base, cand)
        confs = res["confounders"]
        rfs = res["red_flags"]
        self.assertTrue(any("ngl" in c for c in confs), confs)
        self.assertTrue(any("max_tokens" in c for c in confs), confs)
        self.assertTrue(any("max_tokens_by_category" in c for c in confs), confs)
        self.assertTrue(any("long_tokens" in c for c in confs), confs)
        self.assertTrue(any("-b" in c for c in confs), confs)
        self.assertTrue(any("-ub" in c for c in confs), confs)
        self.assertTrue(any("-lm" in c for c in confs), confs)
        self.assertTrue(any("task" in c.lower() and "mismatch" in c.lower() for c in confs), confs)
        self.assertTrue(any("mean_gen_tok_s" in c for c in confs), confs)
        self.assertTrue(any("truncated" in f for f in rfs), rfs)
        self.assertTrue(any("reasoning_content" in f and "reasoning=off" in f for f in rfs), rfs)
        drift_lines = [f for f in rfs if "single-turn prompt_tokens drift" in f]
        mismatch_lines = [f for f in rfs if "model/tokenizer mismatch" in f.lower()]
        self.assertEqual(len(drift_lines), 0, drift_lines)
        self.assertEqual(len(mismatch_lines), 1, mismatch_lines)


class TestBenchNiah(unittest.TestCase):
    def test_score_response_strict_6_digits_and_finish_reason(self) -> None:
        self.assertFalse(bench_niah.score_response("123456 or 482917", "482917", "stop"))
        self.assertFalse(bench_niah.score_response("14829170", "482917", "stop"))
        self.assertFalse(bench_niah.score_response("482917", "482917", "length"))
        self.assertTrue(bench_niah.score_response("482917", "482917", "stop"))

    def test_wait_for_health_aborts_when_proc_exits(self) -> None:
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = 1
        fake_proc.returncode = 1
        with self.assertRaises(RuntimeError):
            bench_niah.wait_for_health("http://127.0.0.1:19999", timeout_s=5.0, proc=fake_proc)

    def test_strip_outer_quotes_extra_args(self) -> None:
        self.assertEqual(bench_niah.parse_extra_args('"-ncmoe 24 -ot a=b"'), ["-ncmoe", "24", "-ot", "a=b"])
        self.assertEqual(bench_niah.parse_extra_args("'-ncmoe 24'"), ["-ncmoe", "24"])

    def test_cli_flags_defaults_and_server_cmd_and_metadata(self) -> None:
        with mock.patch.object(sys, "argv", ["bench_niah.py", "model.gguf"]):
            args = bench_niah.parse_args()
        self.assertEqual(args.load_mode, "auto")
        self.assertEqual(args.batch, 2048)
        self.assertEqual(args.ubatch, 512)

        with mock.patch.object(bench_niah, "server_supports_flag", return_value=True):
            cmd = bench_niah.build_server_cmd(args, Path("model.gguf"))
        self.assertIn("--jinja", cmd)
        self.assertEqual(cmd[cmd.index("-lm") + 1], "auto")
        self.assertEqual(cmd[cmd.index("-b") + 1], "2048")
        self.assertEqual(cmd[cmd.index("-ub") + 1], "512")
        self.assertIn("--no-cache-prompt", cmd)

        with mock.patch.object(sys, "argv", ["bench_niah.py", "model.gguf", "--load-mode", "skip"]):
            skip_args = bench_niah.parse_args()
        with mock.patch.object(bench_niah, "server_supports_flag", return_value=False):
            skip_cmd = bench_niah.build_server_cmd(skip_args, Path("model.gguf"))
        self.assertNotIn("-lm", skip_cmd)

    def test_cache_prompt_and_metadata_local_vs_base_url(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gguf = td_path / "dummy.gguf"
            gguf.write_bytes(b"GGUF")
            server = td_path / "llama-server.exe"
            server.write_bytes(b"MZ")
            out_local = td_path / "local.json"
            out_ext = td_path / "ext.json"

            fake_proc = mock.MagicMock()
            seen_local: list[dict] = []
            seen_ext: list[dict] = []

            def make_post(sink: list[dict]):
                def fake_post(url: str, payload: dict, timeout_s: float = 240.0) -> dict:
                    if url.endswith("/tokenize"):
                        return {"tokens": list(range(100))}
                    sink.append(payload)
                    return {
                        "choices": [{"message": {"content": "482917"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 100},
                        "timings": {"prompt_per_second": 500.0, "predicted_per_second": 40.0},
                    }
                return fake_post

            with (
                mock.patch.object(bench_niah.subprocess, "Popen", return_value=fake_proc),
                mock.patch.object(bench_niah, "wait_for_health", return_value=None),
                mock.patch.object(bench_niah, "server_supports_flag", return_value=True),
                mock.patch.object(bench_niah, "get_driver_version", return_value="621.47"),
                mock.patch.object(bench_niah, "post_json", side_effect=make_post(seen_local)),
                mock.patch.object(
                    sys, "argv",
                    ["bench_niah.py", str(gguf), "--server", str(server), "--lengths", "512", "--depths", "50", "--extra-args", "-ncmoe 24", "--out", str(out_local)],
                ),
            ):
                rc = bench_niah.main()
            self.assertEqual(rc, 0)
            self.assertIs(seen_local[0].get("cache_prompt"), False)
            local_meta = json.loads(out_local.read_text(encoding="utf-8"))["metadata"]
            self.assertEqual(local_meta["driver_version"], "621.47")
            self.assertIsInstance(local_meta["server_cmd"], list)
            self.assertIn("--jinja", local_meta["server_cmd"])
            self.assertEqual(local_meta["load_mode"], "auto")
            self.assertEqual(local_meta["batch"], 2048)
            self.assertEqual(local_meta["ubatch"], 512)
            self.assertEqual(local_meta["extra_args"], "-ncmoe 24")

            with (
                mock.patch.object(bench_niah, "wait_for_external", return_value=None),
                mock.patch.object(bench_niah, "get_driver_version", return_value="621.47"),
                mock.patch.object(bench_niah, "post_json", side_effect=make_post(seen_ext)),
                mock.patch.object(
                    sys, "argv",
                    ["bench_niah.py", "--base-url", "http://127.0.0.1:9999", "--model-name", "ext", "--lengths", "512", "--depths", "50", "--out", str(out_ext)],
                ),
            ):
                rc_ext = bench_niah.main()
            self.assertEqual(rc_ext, 0)
            self.assertNotIn("cache_prompt", seen_ext[0])
            ext_meta = json.loads(out_ext.read_text(encoding="utf-8"))["metadata"]
            self.assertEqual(ext_meta["server_cmd"], "external:http://127.0.0.1:9999")
            self.assertEqual(ext_meta["driver_version"], "621.47")


class TestBenchHw(unittest.TestCase):
    def test_defaults_and_batch_ubatch_and_extra_args(self) -> None:
        with mock.patch.object(sys, "argv", ["bench_hw.py", "model.gguf", "--batch", "2048", "--ubatch", "512", "--extra-args", '"-ncmoe 24"']):
            args = bench_hw.parse_args()
        self.assertEqual(args.load_mode, "auto")
        self.assertEqual(args.batch, 2048)
        self.assertEqual(args.ubatch, 512)
        self.assertEqual(bench_hw.parse_extra_args(args.extra_args), ["-ncmoe", "24"])


if __name__ == "__main__":
    unittest.main()
