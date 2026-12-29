#!/usr/bin/env python3
"""v3 Capability Eval Suite: coding (single-shot + multi-turn agent), research & synthesis, and tools.

45 deterministic, code-scored tasks (zero LLM judge, 100% synthetic):
- Coding (20): 9 v2 `hc_*` + 6 v3 single-shot `vc_*` + 5 multi-turn coding-agent `va_*`
- Research & Synthesis (15): 5 multi-hop search `vr_hop_*` + 4 conflicting-source `vr_conflict_*`
  + 4 cross-log pattern `vr_pattern_*` + 2 partial-evidence abstention `vr_abstain_*`
- Tools (10): 7 v2 `ht_*` + 3 v3 parallel/multi-constraint `vt_*`

Scoring upgrades over v2.1:
- pass^k (e.g. pass^3) multi-seed consistency reporting (--seeds / --aggregate)
- Paired bootstrap 95% CI comparison (--compare-bootstrap)
- Turn count & completion tokens per solved task
- finish_reason=length truncation tracking
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import bench_cap
import bench_hard
import v3_tasks_agent
import v3_tasks_coding
import v3_tasks_research
import v3_tasks_tools

EVAL_VERSION = "v3.0"
DEFAULT_MAX_TURNS = 6
REQUEST_TIMEOUT_S = 900.0
CATEGORY_LETTERS = {"C": "coding", "R": "research", "T": "tools"}
MAX_TOKENS_DEFAULT = 4096
MAX_TOKENS_SINGLE_SHOT_CODING = 8192
GROUNDING_CATEGORIES = ("tools", "research")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def build_tasks() -> list[dict[str, Any]]:
    """Assemble the 45 v3 tasks without mutating bench_hard.TASKS."""
    tasks: list[dict[str, Any]] = []

    for t in bench_hard.TASKS:
        if t["category"] == "coding":
            tc = dict(t)
            tc["subcat"] = "v2_single_shot"
            tasks.append(tc)

    tasks.extend(dict(t) for t in v3_tasks_coding.TASKS)
    tasks.extend(dict(t) for t in v3_tasks_agent.TASKS)
    tasks.extend(dict(t) for t in v3_tasks_research.TASKS)

    for t in bench_hard.TASKS:
        if t["category"] == "tools":
            tc = dict(t)
            tc["subcat"] = "v2"
            tasks.append(tc)

    tasks.extend(dict(t) for t in v3_tasks_tools.TASKS)
    return tasks


def max_tokens_for(task: dict[str, Any], override: int | None = None) -> int:
    if override is not None:
        return override
    if task["category"] == "coding" and task["kind"] == "chat":
        return MAX_TOKENS_SINGLE_SHOT_CODING
    return MAX_TOKENS_DEFAULT


def with_v3_grounding_prompt(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepend strict grounding system prompt to tools and research tasks."""
    out: list[dict[str, Any]] = []
    for t in tasks:
        if t["category"] in GROUNDING_CATEGORIES:
            copy_t = dict(t)
            msgs = copy.deepcopy(t["messages"])
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["content"] = bench_hard.GROUNDING_SYSTEM_PROMPT + "\n\n" + msgs[0]["content"]
            else:
                msgs = [{"role": "system", "content": bench_hard.GROUNDING_SYSTEM_PROMPT}] + msgs
            copy_t["messages"] = msgs
            out.append(copy_t)
        else:
            out.append(t)
    return out


# --------------------------------------------------------------------------------------
# Task execution
# --------------------------------------------------------------------------------------


def run_task(
    task: dict[str, Any],
    post: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    penalty_last_n: int | None = None,
) -> dict[str, Any]:
    """Run one v3 task through post(payload) -> response and return a per-task record."""
    messages = copy.deepcopy(task["messages"])
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if penalty_last_n is not None:
        payload["penalty_last_n"] = penalty_last_n
    if task["kind"] == "tools":
        payload["tools"] = task["tools"]
    use = bench_hard.Usage()
    record: dict[str, Any] = {
        "id": task["id"],
        "category": task["category"],
        "subcat": task.get("subcat", "default"),
        "kind": task["kind"],
    }
    max_turns = int(task.get("max_turns", DEFAULT_MAX_TURNS))
    t0 = time.monotonic()
    try:
        if task["kind"] == "chat":
            msg = use.add(post(payload))
            passed, score, detail = task["scorer"](msg)
            record["content"] = msg.get("content")
            record["reasoning_content"] = msg.get("reasoning_content")
            record["turns_used"] = 1
            record["tool_calls_count"] = 0
        else:
            env = task["env_factory"]()
            turns: list[dict[str, Any]] = []
            final = ""
            empty_content_has_rc = False
            for _ in range(max_turns):
                msg = use.add(post(payload))
                calls = msg.get("tool_calls") or []
                turn = {
                    "content": msg.get("content") or "",
                    "reasoning_content": msg.get("reasoning_content"),
                    "calls": [],
                }
                turns.append(turn)
                if not calls:
                    final = turn["content"]
                    if not final.strip() and (turn.get("reasoning_content") or "").strip():
                        empty_content_has_rc = True
                    break
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": turn["content"],
                    "tool_calls": calls,
                }
                if turn.get("reasoning_content"):
                    assistant_msg["reasoning_content"] = turn["reasoning_content"]
                messages.append(assistant_msg)
                for i, tc in enumerate(calls):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    n_before = len(env.calls)
                    result_text = env.call(name, bench_hard.parse_tool_args(fn.get("arguments")))
                    turn["calls"].append(env.calls[n_before])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{len(messages)}_{i}",
                            "name": name,
                            "content": result_text,
                        }
                    )
            ctx = {"calls": env.calls, "final": final, "turns": turns, "env": env}
            passed, score, detail = task["scorer"](ctx)
            require_final = task.get("require_final_text", task.get("subcat") != "agent")
            if require_final and not final.strip():
                passed, score, detail = False, 0.0, "no final answer within the turn limit; " + detail
            record["turns_used"] = len(turns)
            record["tool_calls_count"] = len(env.calls)
            record["transcript"] = turns
            record["empty_content_has_rc"] = empty_content_has_rc
        truncated = "length" in use.finish
        if truncated:
            passed, score, detail = False, 0.0, "TRUNCATED (finish_reason=length); " + detail
        record["truncated"] = truncated
        error = False
    except Exception as exc:  # noqa: BLE001
        passed, score, detail, error = False, 0.0, f"request error: {type(exc).__name__}", True
        record["error"] = str(exc)[:300]
        record["truncated"] = False
        record.setdefault("turns_used", 0)
        record.setdefault("tool_calls_count", 0)

    wall = time.monotonic() - t0
    record.update(
        {
            "passed": bool(passed),
            "score": round(float(score), 3),
            "detail": detail,
            "finish_reason": "error" if error else (use.finish[-1] if use.finish else None),
            "finish_reasons": use.finish,
            "wall_s": round(wall, 2),
            "prompt_tokens": use.prompt or None,
            "completion_tokens": use.completion or None,
            "reasoning_tokens": use.reasoning,
            "gen_tok_s": use.gen_tok_s(wall),
        }
    )
    return record


# --------------------------------------------------------------------------------------
# Scoring, efficiency, pass^k, and paired bootstrap CI
# --------------------------------------------------------------------------------------


def _safe_mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarize_v3_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute v3 run metrics: macro/micro pass & score, subcats, turns/tokens per solved, truncations."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    by_subcat: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)
        sk = f"{r['category']}:{r.get('subcat', 'default')}"
        by_subcat.setdefault(sk, []).append(r)

    categories: dict[str, dict[str, Any]] = {}
    cat_pass_rates: list[float] = []
    cat_mean_scores: list[float] = []
    for cat, items in by_cat.items():
        n = len(items)
        p = sum(1 for r in items if r["passed"])
        pr = p / n if n else 0.0
        ms = sum(float(r.get("score", 0.0)) for r in items) / n if n else 0.0
        cat_pass_rates.append(pr)
        cat_mean_scores.append(ms)
        solved_items = [r for r in items if r["passed"]]
        solved_turns = [r["turns_used"] for r in solved_items if isinstance(r.get("turns_used"), (int, float))]
        solved_toks = [r["completion_tokens"] for r in solved_items if isinstance(r.get("completion_tokens"), (int, float))]
        categories[cat] = {
            "passed": p,
            "total": n,
            "pass_rate": round(pr, 4),
            "mean_score": round(ms, 4),
            "wall_s": round(sum(float(r.get("wall_s", 0.0)) for r in items), 2),
            "turns_per_solved": _safe_mean(solved_turns),
            "completion_tokens_per_solved": _safe_mean(solved_toks),
            "truncated": sum(1 for r in items if r.get("truncated")),
        }

    subcategories: dict[str, dict[str, Any]] = {}
    for sk, items in sorted(by_subcat.items()):
        n = len(items)
        p = sum(1 for r in items if r["passed"])
        solved_items = [r for r in items if r["passed"]]
        solved_turns = [r["turns_used"] for r in solved_items if isinstance(r.get("turns_used"), (int, float))]
        solved_toks = [r["completion_tokens"] for r in solved_items if isinstance(r.get("completion_tokens"), (int, float))]
        subcategories[sk] = {
            "passed": p,
            "total": n,
            "pass_rate": round(p / n, 4) if n else 0.0,
            "mean_score": round(sum(float(r.get("score", 0.0)) for r in items) / n, 4) if n else 0.0,
            "turns_per_solved": _safe_mean(solved_turns),
            "completion_tokens_per_solved": _safe_mean(solved_toks),
            "truncated": sum(1 for r in items if r.get("truncated")),
        }

    solved = [r for r in results if r["passed"]]
    solved_turns = [r["turns_used"] for r in solved if isinstance(r.get("turns_used"), (int, float))]
    solved_comp_toks = [r["completion_tokens"] for r in solved if isinstance(r.get("completion_tokens"), (int, float))]
    all_comp_toks = [r["completion_tokens"] for r in results if isinstance(r.get("completion_tokens"), (int, float))]
    truncated_ids = [r["id"] for r in results if r.get("truncated")]

    total = len(results)
    passed_total = len(solved)
    return {
        "passed": passed_total,
        "total": total,
        "pass_rate": round(passed_total / total, 4) if total else 0.0,
        "mean_score": round(sum(float(r.get("score", 0.0)) for r in results) / total, 4) if total else 0.0,
        "macro_pass_rate": round(sum(cat_pass_rates) / len(cat_pass_rates), 4) if cat_pass_rates else 0.0,
        "macro_mean_score": round(sum(cat_mean_scores) / len(cat_mean_scores), 4) if cat_mean_scores else 0.0,
        "turns_per_solved": _safe_mean(solved_turns),
        "completion_tokens_per_solved": _safe_mean(solved_comp_toks),
        "total_completion_tokens_per_solved": round(sum(all_comp_toks) / passed_total, 2) if (all_comp_toks and passed_total) else None,
        "truncated_count": len(truncated_ids),
        "truncated_ids": truncated_ids,
        "categories": categories,
        "subcategories": subcategories,
    }


def compute_pass_pow_k(runs: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute pass^k (passes all k runs), pass@1 mean ± sd, pass@k empirical, and efficiency across k runs."""
    if not runs:
        raise ValueError("runs must be non-empty")
    k = len(runs)
    run_maps = [{r["id"]: r for r in run} for run in runs]
    common_ids = [r["id"] for r in runs[0] if all(r["id"] in m for m in run_maps[1:])]
    if not common_ids:
        raise ValueError("no common task ids across runs")

    per_run_passed = [sum(1 for tid in common_ids if m[tid]["passed"]) for m in run_maps]
    per_run_rates = [p / len(common_ids) for p in per_run_passed]
    mean_passed = sum(per_run_passed) / k
    mean_rate = sum(per_run_rates) / k
    sd_passed = math.sqrt(sum((p - mean_passed) ** 2 for p in per_run_passed) / (k - 1)) if k > 1 else 0.0
    sd_rate = math.sqrt(sum((r - mean_rate) ** 2 for r in per_run_rates) / (k - 1)) if k > 1 else 0.0

    pass_all_ids: list[str] = []
    pass_any_ids: list[str] = []
    flaky_ids: list[str] = []
    cat_of: dict[str, str] = {}
    for tid in common_ids:
        cat_of[tid] = run_maps[0][tid]["category"]
        n_pass = sum(1 for m in run_maps if m[tid]["passed"])
        if n_pass == k:
            pass_all_ids.append(tid)
        if n_pass > 0:
            pass_any_ids.append(tid)
        if 0 < n_pass < k:
            flaky_ids.append(tid)

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted(set(cat_of.values())):
        cids = [tid for tid in common_ids if cat_of[tid] == cat]
        c_all = sum(1 for tid in cids if tid in pass_all_ids)
        c_any = sum(1 for tid in cids if tid in pass_any_ids)
        c_mean_rate = sum(sum(1 for tid in cids if m[tid]["passed"]) / len(cids) for m in run_maps) / k
        by_cat[cat] = {
            "total": len(cids),
            "pass_at_1_mean": round(c_mean_rate, 4),
            f"pass_pow_{k}_count": c_all,
            f"pass_pow_{k}_rate": round(c_all / len(cids), 4),
            "pass_any_count": c_any,
            "pass_any_rate": round(c_any / len(cids), 4),
        }

    all_records = [m[tid] for m in run_maps for tid in common_ids]
    solved_records = [r for r in all_records if r["passed"]]
    turns = [r["turns_used"] for r in solved_records if isinstance(r.get("turns_used"), (int, float))]
    toks = [r["completion_tokens"] for r in solved_records if isinstance(r.get("completion_tokens"), (int, float))]
    trunc_n = sum(1 for r in all_records if r.get("truncated"))

    return {
        "k": k,
        "n_tasks": len(common_ids),
        "per_run_passed": per_run_passed,
        "mean_passed": round(mean_passed, 2),
        "sd_passed": round(sd_passed, 2),
        "pass_at_1_mean": round(mean_rate, 4),
        "pass_at_1_sd": round(sd_rate, 4),
        "pass_pow_k_count": len(pass_all_ids),
        "pass_pow_k_rate": round(len(pass_all_ids) / len(common_ids), 4),
        f"pass_pow_{k}_count": len(pass_all_ids),
        f"pass_pow_{k}_rate": round(len(pass_all_ids) / len(common_ids), 4),
        "pass_any_count": len(pass_any_ids),
        "pass_any_rate": round(len(pass_any_ids) / len(common_ids), 4),
        "flaky_count": len(flaky_ids),
        "flaky_ids": flaky_ids,
        "turns_per_solved": _safe_mean(turns),
        "completion_tokens_per_solved": _safe_mean(toks),
        "truncated_count": trunc_n,
        "truncated_rate": round(trunc_n / len(all_records), 4) if all_records else 0.0,
        "categories": by_cat,
    }


def _bootstrap_delta(
    base_vals: list[float],
    cand_vals: list[float],
    n_boot: int,
    ci: float,
    rng: random.Random,
) -> dict[str, Any]:
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must be strictly between 0 and 1")
    n = len(base_vals)
    if n == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}
    diffs = [c - b for b, c in zip(base_vals, cand_vals)]
    obs = sum(diffs) / n
    samples: list[float] = []
    gt0 = 0
    lt0 = 0
    eq0 = 0
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        m = s / n
        samples.append(m)
        if m > 0.0:
            gt0 += 1
        elif m < 0.0:
            lt0 += 1
        else:
            eq0 += 1
    samples.sort()
    alpha = (1.0 - ci) / 2.0
    lo_idx = max(0, min(n_boot - 1, int(math.floor(alpha * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha) * n_boot)) - 1))
    p_pos = (gt0 + 0.5 * eq0) / n_boot
    p_neg = (lt0 + 0.5 * eq0) / n_boot
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "delta": round(obs, 4),
        "ci_low": round(samples[lo_idx], 4),
        "ci_high": round(samples[hi_idx], 4),
        "p_two_sided": round(p_two, 4),
    }


def paired_bootstrap_ci(
    base_runs: list[list[dict[str, Any]]],
    cand_runs: list[list[dict[str, Any]]],
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI comparing candidate vs baseline over shared task IDs.

    When multiple runs (seeds) are supplied per model, each task's value is its mean pass rate
    (and mean score) across that model's runs, resampled with replacement as paired task units.
    """
    if not base_runs or not cand_runs:
        raise ValueError("base_runs and cand_runs must be non-empty")
    b_maps = [{r["id"]: r for r in run} for run in base_runs]
    c_maps = [{r["id"]: r for r in run} for run in cand_runs]
    common_ids = [
        r["id"]
        for r in base_runs[0]
        if all(r["id"] in m for m in b_maps[1:]) and all(r["id"] in m for m in c_maps)
    ]
    if not common_ids:
        raise ValueError("no common task ids between base and candidate runs")

    b_pass = [sum(1.0 if m[tid]["passed"] else 0.0 for m in b_maps) / len(b_maps) for tid in common_ids]
    c_pass = [sum(1.0 if m[tid]["passed"] else 0.0 for m in c_maps) / len(c_maps) for tid in common_ids]
    b_score = [sum(float(m[tid].get("score", 0.0)) for m in b_maps) / len(b_maps) for tid in common_ids]
    c_score = [sum(float(m[tid].get("score", 0.0)) for m in c_maps) / len(c_maps) for tid in common_ids]

    rng = random.Random(seed)
    pass_ci = _bootstrap_delta(b_pass, c_pass, n_boot, ci, rng)
    score_ci = _bootstrap_delta(b_score, c_score, n_boot, ci, rng)

    wins: list[str] = []
    losses: list[str] = []
    ties: list[str] = []
    cat_of: dict[str, str] = {}
    for tid, bp, cp in zip(common_ids, b_pass, c_pass):
        cat_of[tid] = b_maps[0][tid]["category"]
        if cp > bp + 1e-9:
            wins.append(tid)
        elif cp < bp - 1e-9:
            losses.append(tid)
        else:
            ties.append(tid)

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted(set(cat_of.values())):
        idxs = [i for i, tid in enumerate(common_ids) if cat_of[tid] == cat]
        cb = [b_pass[i] for i in idxs]
        cc = [c_pass[i] for i in idxs]
        by_cat[cat] = {
            "n_tasks": len(idxs),
            "base_pass_rate": round(sum(cb) / len(cb), 4),
            "cand_pass_rate": round(sum(cc) / len(cc), 4),
            **_bootstrap_delta(cb, cc, n_boot, ci, rng),
        }

    return {
        "n_tasks": len(common_ids),
        "n_base_runs": len(base_runs),
        "n_cand_runs": len(cand_runs),
        "n_boot": n_boot,
        "ci": ci,
        "base_pass_rate": round(sum(b_pass) / len(b_pass), 4),
        "cand_pass_rate": round(sum(c_pass) / len(c_pass), 4),
        "pass_rate": pass_ci,
        "base_mean_score": round(sum(b_score) / len(b_score), 4),
        "cand_mean_score": round(sum(c_score) / len(c_score), 4),
        "score": score_ci,
        "wins": wins,
        "losses": losses,
        "ties_count": len(ties),
        "categories": by_cat,
    }


# --------------------------------------------------------------------------------------
# Selection, self-test, CLI
# --------------------------------------------------------------------------------------


def select_tasks(tasks: list[dict[str, Any]], only: str | None, skip_tools: bool) -> list[dict[str, Any]]:
    chosen = tasks
    if only:
        wanted = [w.strip() for w in only.split(",") if w.strip()]
        ids = {t["id"] for t in tasks}
        cats = {t["category"] for t in tasks}
        subcats = {t.get("subcat", "") for t in tasks}
        for w in wanted:
            if w not in ids and w.lower() not in cats and w.lower() not in subcats and w.upper() not in CATEGORY_LETTERS:
                print(f"ERROR: --only '{w}' is not a task id, category, subcat, or letter C/R/T", file=sys.stderr)
                raise SystemExit(2)

        def keep(t: dict[str, Any]) -> bool:
            return any(
                w == t["id"]
                or w.lower() == t["category"]
                or w.lower() == str(t.get("subcat", "")).lower()
                or CATEGORY_LETTERS.get(w.upper()) == t["category"]
                for w in wanted
            )

        chosen = [t for t in tasks if keep(t)]
    if skip_tools:
        chosen = [t for t in chosen if t["kind"] != "tools"]
    return chosen


def _self_test_stats() -> list[str]:
    errs: list[str] = []
    r1 = [
        {"id": "t1", "category": "coding", "subcat": "single_shot", "passed": True, "score": 1.0, "turns_used": 1, "completion_tokens": 100, "truncated": False, "wall_s": 1.0},
        {"id": "t2", "category": "coding", "subcat": "agent", "passed": True, "score": 1.0, "turns_used": 4, "completion_tokens": 400, "truncated": False, "wall_s": 2.0},
        {"id": "t3", "category": "research", "subcat": "multi_hop", "passed": False, "score": 0.5, "turns_used": 6, "completion_tokens": 600, "truncated": True, "wall_s": 3.0},
        {"id": "t4", "category": "tools", "subcat": "v3", "passed": False, "score": 0.0, "turns_used": 2, "completion_tokens": 200, "truncated": False, "wall_s": 1.0},
    ]
    r2 = copy.deepcopy(r1)
    r2[1]["passed"] = False
    r2[1]["score"] = 0.25
    r3 = copy.deepcopy(r1)
    r3[3]["passed"] = True
    r3[3]["score"] = 1.0

    summ = summarize_v3_results(r1)
    if summ["passed"] != 2 or summ["truncated_count"] != 1 or summ["truncated_ids"] != ["t3"]:
        errs.append(f"summarize_v3_results mismatch: {summ}")
    if summ["turns_per_solved"] != 2.5 or summ["completion_tokens_per_solved"] != 250.0:
        errs.append(f"efficiency metrics mismatch: {summ}")

    pk = compute_pass_pow_k([r1, r2, r3])
    if pk["pass_pow_3_count"] != 1 or pk["pass_any_count"] != 3 or set(pk["flaky_ids"]) != {"t2", "t4"}:
        errs.append(f"compute_pass_pow_k mismatch: {pk}")

    # Candidate strictly better on all 4 tasks
    cand = copy.deepcopy(r1)
    for item in cand:
        item["passed"] = True
        item["score"] = 1.0
    boot = paired_bootstrap_ci([r1], [cand], n_boot=2000, seed=123)
    if abs(boot["pass_rate"]["delta"] - 0.5) > 1e-6 or boot["pass_rate"]["ci_low"] < 0.0 or boot["wins"] != ["t3", "t4"]:
        errs.append(f"paired_bootstrap_ci mismatch: {boot}")
    return errs


def self_test() -> int:
    tasks = build_tasks()
    checks = 0
    failures: list[str] = []

    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["category"]] = counts.get(t["category"], 0) + 1
    expected_counts = {"coding": 20, "research": 15, "tools": 10}
    if counts != expected_counts:
        failures.append(f"task count mismatch: got {counts}, expected {expected_counts}")
    if len({t["id"] for t in tasks}) != len(tasks):
        failures.append("duplicate task IDs detected")

    def expect(label: str, rec: dict[str, Any], want: bool) -> None:
        nonlocal checks
        checks += 1
        if rec["passed"] != want:
            failures.append(f"{label}: expected pass={want}, got pass={rec['passed']} ({rec['detail']})")

    for task in tasks:
        st = task.get("self_test")
        if not st:
            failures.append(f"{task['id']}: missing self_test")
            continue
        n0, f0 = checks, len(failures)
        if task["kind"] == "chat":
            for i, text in enumerate(st["gold"]):
                post = lambda _p, t=text: {
                    "choices": [{"message": {"content": t}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                }
                expect(f"{task['id']}:gold[{i}]", run_task(task, post, "self-test", 4096), True)
            for i, text in enumerate(st["wrong"]):
                post = lambda _p, t=text: {
                    "choices": [{"message": {"content": t}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                }
                expect(f"{task['id']}:wrong[{i}]", run_task(task, post, "self-test", 4096), False)
        else:
            for i, steps in enumerate(st["gold"]):
                expect(f"{task['id']}:gold[{i}]", run_task(task, bench_hard.scripted_post(steps), "self-test", 4096), True)
            for i, steps in enumerate(st["wrong"]):
                expect(f"{task['id']}:wrong[{i}]", run_task(task, bench_hard.scripted_post(steps), "self-test", 4096), False)
        mark = "ok" if len(failures) == f0 else "FAIL"
        print(f"  {task['id']:26s} [{task['category']}:{task.get('subcat', '')}] {checks - n0:2d} checks {mark}")

    # Test finish_reason=length rejection explicitly on a passing gold answer
    first_chat = next(t for t in tasks if t["kind"] == "chat")
    trunc_post = lambda _p, t=first_chat["self_test"]["gold"][0]: {
        "choices": [{"message": {"content": t}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }
    rec_trunc = run_task(first_chat, trunc_post, "self-test", 4096)
    checks += 1
    if rec_trunc["passed"] or not rec_trunc["truncated"]:
        failures.append(f"truncation check failed: {rec_trunc}")

    # Test stats helpers
    stat_errs = _self_test_stats()
    checks += 3
    failures.extend(stat_errs)

    if failures:
        print(f"\nSELF-TEST FAILED ({len(failures)}/{checks}):", file=sys.stderr)
        for line in failures:
            print("  -", line, file=sys.stderr)
        return 1
    print(f"\nSELF-TEST OK ({checks} checks across {len(tasks)} tasks: {counts}).")
    return 0


def _load_runs(paths: list[str]) -> list[list[dict[str, Any]]]:
    runs: list[list[dict[str, Any]]] = []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if "results" not in data:
            raise ValueError(f"{p}: missing 'results' key")
        runs.append(data["results"])
    return runs


def print_aggregate_report(paths: list[str]) -> int:
    runs = _load_runs(paths)
    agg = compute_pass_pow_k(runs)
    k = agg["k"]
    print(f"## Aggregate ({k} runs, {agg['n_tasks']} tasks)")
    print(f"- Mean passed: **{agg['mean_passed']} ± {agg['sd_passed']} / {agg['n_tasks']}** (`pass@1` = `{agg['pass_at_1_mean']*100:.1f}%`)")
    print(f"- **`pass^{k}` (all {k} runs):** **{agg['pass_pow_k_count']}/{agg['n_tasks']}** (`{agg['pass_pow_k_rate']*100:.1f}%`)")
    print(f"- `pass@{k}` (any run): **{agg['pass_any_count']}/{agg['n_tasks']}** (`{agg['pass_any_rate']*100:.1f}%`), flaky: {agg['flaky_count']}")
    print(f"- Efficiency: turns/solved=`{agg['turns_per_solved']}`, completion_toks/solved=`{agg['completion_tokens_per_solved']}`, truncated=`{agg['truncated_count']}` ({agg['truncated_rate']*100:.1f}%)")
    print("\n| Category | Total | pass@1 | pass^k | pass@k |")
    print("|---|---:|---:|---:|---:|")
    for cat, c in agg["categories"].items():
        print(f"| {cat} | {c['total']} | {c['pass_at_1_mean']*100:.1f}% | {c[f'pass_pow_{k}_count']}/{c['total']} ({c[f'pass_pow_{k}_rate']*100:.1f}%) | {c['pass_any_count']}/{c['total']} |")
    if agg["flaky_ids"]:
        print(f"\nFlaky tasks: {', '.join(agg['flaky_ids'])}")
    return 0


def print_bootstrap_report(base_arg: str, cand_arg: str, n_boot: int) -> int:
    base_paths = [p.strip() for p in base_arg.split(",") if p.strip()]
    cand_paths = [p.strip() for p in cand_arg.split(",") if p.strip()]
    rep = paired_bootstrap_ci(_load_runs(base_paths), _load_runs(cand_paths), n_boot=n_boot)
    pr = rep["pass_rate"]
    sc = rep["score"]
    print(f"## Paired Bootstrap Comparison ({rep['n_tasks']} shared tasks, {n_boot} resamples)")
    print(f"- Pass rate: base `{rep['base_pass_rate']*100:.1f}%` vs cand `{rep['cand_pass_rate']*100:.1f}%` | delta **{pr['delta']*100:+.1f} pp** (95% CI `[{pr['ci_low']*100:+.1f}, {pr['ci_high']*100:+.1f}] pp`, p={pr['p_two_sided']:.4f})")
    print(f"- Mean score: base `{rep['base_mean_score']:.3f}` vs cand `{rep['cand_mean_score']:.3f}` | delta **{sc['delta']:+.3f}** (95% CI `[{sc['ci_low']:+.3f}, {sc['ci_high']:+.3f}]`)")
    print(f"- Task flips: +{len(rep['wins'])} wins, -{len(rep['losses'])} losses, {rep['ties_count']} ties")
    print("\n| Category | Tasks | Base | Cand | Delta (pp) | 95% CI (pp) |")
    print("|---|---:|---:|---:|---:|---|")
    for cat, c in rep["categories"].items():
        print(f"| {cat} | {c['n_tasks']} | {c['base_pass_rate']*100:.1f}% | {c['cand_pass_rate']*100:.1f}% | {c['delta']*100:+.1f} | [{c['ci_low']*100:+.1f}, {c['ci_high']*100:+.1f}] |")
    if rep["wins"]:
        print(f"\nWins: {', '.join(rep['wins'])}")
    if rep["losses"]:
        print(f"Losses: {', '.join(rep['losses'])}")
    return 0


def build_v3_parser() -> argparse.ArgumentParser:
    parser = bench_cap.build_parser()
    parser.description = "v3 Capability Eval: coding (single-shot + agent), research & synthesis, and tools."
    parser.add_argument("--only", default=None, help="Comma-separated task ids, categories (coding,research,tools), subcats (agent,single_shot,multi_hop,conflict,pattern,abstention), or letters C/R/T.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens per request (default: 8192 single-shot coding, 4096 others).")
    parser.add_argument("--grounding-prompt", action="store_true", help="Prepend strict grounding system prompt to tools and research tasks.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42).")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds (e.g. 42,101,202) to run multiple seeds and emit a pass^k aggregate.")
    parser.add_argument("--presence-penalty", type=float, default=None, help="Sampling presence_penalty in [-2.0, 2.0] (default: omit from request).")
    parser.add_argument("--frequency-penalty", type=float, default=None, help="Sampling frequency_penalty in [-2.0, 2.0] (default: omit from request).")
    parser.add_argument("--penalty-last-n", type=int, default=None, help="Sampling penalty_last_n (positive integer; default: omit from request).")
    parser.add_argument("--resume", action="store_true", help="Reuse valid existing per-seed output JSON files and run only missing seeds.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSON file(s).")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test on all 45 tasks + statistical helpers.")
    parser.add_argument("--aggregate", nargs="+", default=None, help="Aggregate saved v3 JSON files and print pass^k report.")
    parser.add_argument("--compare-bootstrap", nargs=2, metavar=("BASE_FILES", "CAND_FILES"), default=None, help="Compare comma-separated base and candidate v3 JSON files with paired bootstrap 95%% CI.")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples for --compare-bootstrap (default: 10000).")
    return parser


def _default_v3_out_name(model_stem: str, reasoning: str, budget: int | None, grounding: bool, temp: float, seed: int) -> str:
    base = bench_hard.default_out_name(model_stem, reasoning, budget, grounding, temp, seed)
    prefix = f"hard_{bench_hard.EVAL_VERSION}_"
    if base.startswith(prefix):
        return f"v3_{base[len(prefix):]}"
    return base.replace("_hard_", "_v3_", 1) if "_hard_" in base else f"v3_{base}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = build_v3_parser()
    args, passed_dests = bench_cap.parse_with_passed_dests(parser, argv)
    if args.n_boot < 1:
        print("ERROR: --n-boot must be >= 1", file=sys.stderr)
        return 2
    if args.resume and args.overwrite:
        print("ERROR: --resume and --overwrite are mutually exclusive", file=sys.stderr)
        return 2
    if args.penalty_last_n is not None and args.penalty_last_n <= 0:
        print("ERROR: --penalty-last-n must be > 0", file=sys.stderr)
        return 2
    for _flag, _val in (("--presence-penalty", args.presence_penalty), ("--frequency-penalty", args.frequency_penalty)):
        if _val is not None and (not math.isfinite(_val) or _val < -2.0 or _val > 2.0):
            print(f"ERROR: {_flag} must be a finite float in [-2.0, 2.0]", file=sys.stderr)
            return 2
    if args.self_test:
        return self_test()
    if args.aggregate:
        return print_aggregate_report(args.aggregate)
    if args.compare_bootstrap:
        return print_bootstrap_report(args.compare_bootstrap[0], args.compare_bootstrap[1], args.n_boot)

    tasks = select_tasks(build_tasks(), args.only, args.skip_tools)
    if not tasks:
        print("ERROR: no tasks selected", file=sys.stderr)
        return 2

    if args.seeds is not None:
        try:
            seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        except ValueError:
            print("ERROR: --seeds must be comma-separated integers", file=sys.stderr)
            return 2
        if not seed_list:
            print("ERROR: --seeds must contain at least one integer", file=sys.stderr)
            return 2
        if len(set(seed_list)) != len(seed_list):
            print("ERROR: --seeds must not contain duplicates", file=sys.stderr)
            return 2
    else:
        seed_list = [args.seed]

    external = args.base_url is not None
    server_meta = bench_cap.resolve_server_metadata(args, passed_dests, external)

    gguf_path: Path | None = None
    if not external:
        if not args.server.is_file():
            print(f"ERROR: llama-server.exe not found at {args.server}", file=sys.stderr)
            return 1
        if not args.gguf_path:
            print("ERROR: gguf_path is required unless --base-url is set", file=sys.stderr)
            return 1
        gguf_path = Path(args.gguf_path).resolve()
        if not gguf_path.is_file():
            print(f"ERROR: GGUF file not found: {gguf_path}", file=sys.stderr)
            return 1

    model_label = args.model_name or (gguf_path.name if gguf_path else "external")
    model_stem = args.model_name or (gguf_path.stem if gguf_path else "external")
    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"

    out_paths: list[Path] = []
    for sd in seed_list:
        if args.out is not None:
            p = Path(args.out).resolve()
            if len(seed_list) > 1:
                p = p.with_name(f"{p.stem}_s{sd}{p.suffix}")
        else:
            p = (bench_cap.DEFAULT_OUT_DIR / _default_v3_out_name(model_stem, args.reasoning, args.reasoning_budget, args.grounding_prompt, args.temperature, sd)).resolve()
        if not args.resume and bench_hard.overwrite_blocked(p, args.overwrite):
            print(f"ERROR: {p} already exists; pass --overwrite or choose another --out", file=sys.stderr)
            return 2
        p.parent.mkdir(parents=True, exist_ok=True)
        out_paths.append(p)

    selected_ids = [t["id"] for t in tasks]
    selected_cats = {t["id"]: t["category"] for t in tasks}
    all_runs: list[list[dict[str, Any]] | None] = [None] * len(seed_list)
    cached_idx: dict[int, list[dict[str, Any]]] = {}
    if args.resume:
        for idx, (sd, p) in enumerate(zip(seed_list, out_paths)):
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR: --resume cannot parse {p}: {exc}", file=sys.stderr)
                return 2
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                print(f"ERROR: --resume: {p} is not a valid v3 output (missing 'results' list)", file=sys.stderr)
                return 2
            results = data["results"]
            got_ids = [r.get("id") if isinstance(r, dict) else None for r in results]
            if got_ids != selected_ids:
                print(f"ERROR: --resume: {p} task IDs do not match the selected tasks", file=sys.stderr)
                return 2
            meta = data.get("metadata")
            if not isinstance(meta, dict):
                print(f"ERROR: --resume: {p} metadata is missing or not an object", file=sys.stderr)
                return 2
            if "eval_version" in meta and meta["eval_version"] != EVAL_VERSION:
                print(f"ERROR: --resume: {p} eval_version {meta['eval_version']!r} != {EVAL_VERSION!r}", file=sys.stderr)
                return 2
            if "model_name" in meta and meta["model_name"] != model_label:
                print(f"ERROR: --resume: {p} model_name {meta['model_name']!r} != {model_label!r}", file=sys.stderr)
                return 2
            if "max_tokens" in meta:
                mt = meta["max_tokens"]
                if isinstance(mt, bool) or mt != args.max_tokens:
                    print(f"ERROR: --resume: {p} max_tokens {mt!r} != {args.max_tokens!r}", file=sys.stderr)
                    return 2
            temp_v = meta.get("temperature")
            if "temperature" not in meta or isinstance(temp_v, bool) or not isinstance(temp_v, (int, float)) or temp_v != args.temperature:
                print(f"ERROR: --resume: {p} temperature {temp_v!r} != {args.temperature!r}", file=sys.stderr)
                return 2
            seed_v = meta.get("seed")
            if "seed" not in meta or isinstance(seed_v, bool) or not isinstance(seed_v, int) or seed_v != sd:
                print(f"ERROR: --resume: {p} seed {seed_v!r} != {sd!r}", file=sys.stderr)
                return 2
            gp_v = meta.get("grounding_prompt", False)
            if not isinstance(gp_v, bool) or gp_v != bool(args.grounding_prompt):
                print(
                    f"ERROR: --resume: {p} grounding_prompt {gp_v!r} != {bool(args.grounding_prompt)!r}",
                    file=sys.stderr,
                )
                return 2
            for _key, _want in (
                ("presence_penalty", args.presence_penalty),
                ("frequency_penalty", args.frequency_penalty),
                ("penalty_last_n", args.penalty_last_n),
            ):
                _got = meta.get(_key)
                if isinstance(_got, bool) or _got != _want:
                    print(f"ERROR: --resume: {p} {_key} {_got!r} != {_want!r}", file=sys.stderr)
                    return 2
            for r in results:
                if (
                    not isinstance(r, dict)
                    or "id" not in r
                    or r.get("category") != selected_cats.get(r.get("id"))
                    or not isinstance(r.get("passed"), bool)
                    or isinstance(r.get("score"), bool)
                    or not isinstance(r.get("score"), (int, float))
                ):
                    print(
                        f"ERROR: --resume: {p} has an invalid result entry (need dict with matching id/category, bool passed, numeric score)",
                        file=sys.stderr,
                    )
                    return 2
            print(f"[resume] loaded existing {p}")
            cached_idx[idx] = results
            all_runs[idx] = results

    run_list = with_v3_grounding_prompt(tasks) if args.grounding_prompt else tasks
    pending = [i for i in range(len(seed_list)) if i not in cached_idx]

    if pending:
        server_cmd: list[str] | str = bench_cap.build_server_cmd(args, gguf_path) if gguf_path is not None else f"external:{base_url}"
        driver_version = bench_cap.get_driver_version()
        send_cache_prompt_false = not external and not bench_cap.server_supports_flag(Path(args.server), "--no-cache-prompt")

        def post(payload: dict[str, Any]) -> dict[str, Any]:
            if send_cache_prompt_false:
                payload = {**payload, "cache_prompt": False}
            return bench_cap.post_chat(base_url, payload, timeout_s=REQUEST_TIMEOUT_S)

        log_path = out_paths[pending[0]].with_suffix(".server.log")
        proc: subprocess.Popen[str] | None = None
        log_file = None
        thai_cpt = en_cpt = None

        try:
            if not external:
                assert gguf_path is not None
                proc, log_file = bench_cap.start_server(args, gguf_path, log_path)
            bench_cap.wait_for_health(base_url, timeout_s=120.0, proc=proc)
            thai_cpt, en_cpt = bench_cap.measure_tokenizer_efficiency(base_url)

            for idx in pending:
                sd = seed_list[idx]
                out_path = out_paths[idx]
                t_start = time.monotonic()
                results: list[dict[str, Any]] = []
                for task in run_list:
                    rec = run_task(
                        task,
                        post,
                        model_stem,
                        max_tokens_for(task, args.max_tokens),
                        args.temperature,
                        sd,
                        presence_penalty=args.presence_penalty,
                        frequency_penalty=args.frequency_penalty,
                        penalty_last_n=args.penalty_last_n,
                    )
                    results.append(rec)
                total_wall = round(time.monotonic() - t_start, 2)
                task_wall = round(sum(r["wall_s"] for r in results), 2)
                speeds = [r["gen_tok_s"] for r in results if isinstance(r["gen_tok_s"], (int, float))]
                mean_tok_s = round(sum(speeds) / len(speeds), 2) if speeds else None
                summary = summarize_v3_results(results)

                payload_out = {
                    "metadata": {
                        "eval_version": EVAL_VERSION,
                        "suite_version": EVAL_VERSION,
                        "grounding_prompt": bool(args.grounding_prompt),
                        "grounding_prompt_categories": list(GROUNDING_CATEGORIES) if args.grounding_prompt else [],
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "model_path": str(gguf_path) if gguf_path else base_url,
                        "model_name": model_label,
                        "driver_version": driver_version,
                        "server_cmd": server_cmd,
                        **server_meta,
                        "temperature": args.temperature,
                        "seed": sd,
                        "presence_penalty": args.presence_penalty,
                        "frequency_penalty": args.frequency_penalty,
                        "penalty_last_n": args.penalty_last_n,
                        "max_tokens": args.max_tokens,
                        "max_tokens_by_category": {
                            c: max(max_tokens_for(t, args.max_tokens) for t in run_list if t["category"] == c)
                            for c in sorted({t["category"] for t in run_list})
                        },
                        "only": args.only,
                        "thai_chars_per_token": thai_cpt,
                        "en_chars_per_token": en_cpt,
                        "total_wall_s": total_wall,
                        "task_wall_s": task_wall,
                        "mean_gen_tok_s": mean_tok_s,
                        **summary,
                    },
                    "results": results,
                }
                _atomic_write_json(out_path, payload_out)
                all_runs[idx] = results

                print(
                    f"Model: `{model_label}` | seed={sd} | t={args.temperature} | "
                    f"score={summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.1f}%) | "
                    f"macro={summary['macro_pass_rate']*100:.1f}% | mean_gen={mean_tok_s} tok/s | "
                    f"turns/solved={summary['turns_per_solved']} | toks/solved={summary['completion_tokens_per_solved']} | "
                    f"trunc={summary['truncated_count']} | wall={task_wall:.1f}s"
                )
                print(f"Saved: {out_path}\n")
                print("| Category | Passed | Total | Pass % | Turns/Solved | Toks/Solved | Trunc | Wall s |")
                print("|---|---:|---:|---:|---:|---:|---:|---:|")
                for cat, c in summary["categories"].items():
                    print(
                        f"| {cat} | {c['passed']} | {c['total']} | {c['pass_rate']*100:.1f}% | "
                        f"{c['turns_per_solved']} | {c['completion_tokens_per_solved']} | {c['truncated']} | {c['wall_s']:.1f} |"
                    )
                print()
                print("| Subcategory | Passed | Total | Pass % | Turns/Solved | Trunc |")
                print("|---|---:|---:|---:|---:|---:|")
                for sk, c in summary["subcategories"].items():
                    print(f"| {sk} | {c['passed']} | {c['total']} | {c['pass_rate']*100:.1f}% | {c['turns_per_solved']} | {c['truncated']} |")
                print()
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if log_file is not None:
                log_file.close()

    if len(all_runs) > 1 and all(r is not None for r in all_runs):
        runs_filled = [r for r in all_runs if r is not None]
        agg = compute_pass_pow_k(runs_filled)
        agg_path = out_paths[0].with_name(f"{out_paths[0].stem}_agg{len(runs_filled)}.json")
        agg_payload = {
            "metadata": {
                "eval_version": EVAL_VERSION,
                "model_name": model_label,
                "seeds": seed_list,
                "temperature": args.temperature,
                "grounding_prompt": bool(args.grounding_prompt),
                "presence_penalty": args.presence_penalty,
                "frequency_penalty": args.frequency_penalty,
                "penalty_last_n": args.penalty_last_n,
            },
            "aggregate": agg,
        }
        _atomic_write_json(agg_path, agg_payload)
        print(f"Aggregate pass^{len(runs_filled)}: {agg['pass_pow_k_count']}/{agg['n_tasks']} ({agg['pass_pow_k_rate']*100:.1f}%) | saved: {agg_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
