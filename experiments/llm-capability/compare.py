#!/usr/bin/env python3
"""Compare two bench_hard.py or bench_speed.py JSON runs and surface confounders and red flags."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HARD_DIFF_KEYS = (
    "eval_version",
    "ctx",
    "ctk",
    "ctv",
    "reasoning",
    "reasoning_budget",
    "temperature",
    "seed",
    "grounding_prompt",
    "only",
    "en_chars_per_token",
    "driver_version",
    "server_cmd",
)

SPEED_FLAG_KEYS = (
    "-ncmoe",
    "--n-cpu-moe",
    "-b",
    "-ub",
    "--spec-type",
    "-ctk",
    "-ctv",
    "--ple",
    "--moe-cache-mib",
    "--moe-cache-cpu-share",
    "-lm",
    "--load-mode",
    "-lzm",
    "--lazy-mode",
    "--fit",
    "-ngl",
)


def detect_kind(data: dict[str, Any]) -> str:
    """Return 'hard' or 'speed' based on top-level JSON schema."""
    if "results" in data and "metadata" in data:
        return "hard"
    if "depths" in data and "cmd" in data:
        return "speed"
    raise ValueError("Unrecognized JSON schema (expected bench_hard or bench_speed output)")


def _date_prefix(ts: Any) -> str | None:
    if not isinstance(ts, str) or len(ts) < 10:
        return None
    return ts[:10]


def _parse_cmd_flags(cmd: list[str] | None, extra_args: str | None = None) -> dict[str, str]:
    """Extract normalized flag->value map from a server cmd list (plus extra_args fallback)."""
    tokens: list[str] = list(cmd or [])
    if not tokens and extra_args:
        tokens = extra_args.split()
    flags: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("-"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                flags[k] = v
                i += 1
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                flags[tok] = tokens[i + 1]
                i += 2
            else:
                flags[tok] = "<set>"
                i += 1
        else:
            i += 1
    aliases = {"--n-cpu-moe": "-ncmoe", "--load-mode": "-lm", "--lazy-mode": "-lzm"}
    normalized: dict[str, str] = {}
    for k, v in flags.items():
        canon = aliases.get(k, k)
        if k in SPEED_FLAG_KEYS or canon in SPEED_FLAG_KEYS:
            normalized[canon] = v
    return normalized


def _hard_red_flags(label: str, data: dict[str, Any]) -> list[str]:
    """Collect per-run red flags from a bench_hard JSON."""
    flags: list[str] = []
    meta = data.get("metadata", {})
    reasoning_off = meta.get("reasoning") == "off"
    if meta.get("en_chars_per_token") is None:
        flags.append(f"[{label}] en_chars_per_token is null (missing /tokenize -> prompt-length drift risk)")
    if "driver_version" not in meta or "server_cmd" not in meta:
        missing = [k for k in ("driver_version", "server_cmd") if k not in meta]
        flags.append(f"[{label}] metadata lacks {', '.join(missing)} (unverified against driver/flag drift)")

    for r in data.get("results", []):
        tid = r.get("id", "<unknown>")
        pt = r.get("prompt_tokens")
        ct = r.get("completion_tokens") or 0
        content = r.get("content") or ""
        rc = r.get("reasoning_content")
        truncated = bool(r.get("truncated")) or r.get("finish_reason") == "length"

        if isinstance(pt, (int, float)):
            if tid.endswith("_16k") and pt > 18500:
                flags.append(f"[{label}] {tid}: prompt_tokens={pt} > 18500 (16K prompt overshoot)")
            elif tid.endswith("_28k") and pt > 31000:
                flags.append(f"[{label}] {tid}: prompt_tokens={pt} > 31000 (28K prompt overshoot)")

        if reasoning_off:
            if "<think>" in content or "</think>" in content:
                flags.append(f"[{label}] {tid}: <think>/</think> tag leaked into content with reasoning=off")
            if ct > 2500:
                flags.append(f"[{label}] {tid}: completion_tokens={ct} > 2500 with reasoning=off (possible uncapped thinking/loop)")

        if truncated:
            flags.append(f"[{label}] {tid}: truncated (finish_reason={r.get('finish_reason')}, score={r.get('score')})")

        score = r.get("score")
        if r.get("passed") is False and isinstance(score, (int, float)) and score >= 0.999:
            flags.append(f"[{label}] {tid}: passed=False with score={score} (scorer/harness inconsistency)")

        if not content.strip() and isinstance(rc, str) and rc.strip():
            flags.append(f"[{label}] {tid}: empty content while reasoning_content is non-empty ({len(rc)} chars)")

    return flags


def compare_hard(
    base: dict[str, Any],
    cand: dict[str, Any],
    base_label: str = "base",
    cand_label: str = "cand",
) -> dict[str, Any]:
    """Compare two bench_hard JSONs and return structured confounders, red flags, and flips."""
    bm = base.get("metadata", {})
    cm = cand.get("metadata", {})
    confounders: list[str] = []

    for key in HARD_DIFF_KEYS:
        bv = bm.get(key, "<missing>")
        cv = cm.get(key, "<missing>")
        if bv != cv:
            confounders.append(f"metadata.{key}: {bv!r} -> {cv!r}")

    bd = _date_prefix(bm.get("timestamp"))
    cd = _date_prefix(cm.get("timestamp"))
    if bd and cd and bd != cd:
        confounders.append(f"timestamp date differs ({bd} vs {cd}): verify driver/env/RAM state")

    red_flags = _hard_red_flags(base_label, base) + _hard_red_flags(cand_label, cand)

    b_res = {r["id"]: r for r in base.get("results", []) if "id" in r}
    c_res = {r["id"]: r for r in cand.get("results", []) if "id" in r}
    shared_ids = [tid for tid in b_res if tid in c_res]

    for tid in shared_ids:
        br, cr = b_res[tid], c_res[tid]
        if br.get("turns_used") == 1 and cr.get("turns_used") == 1:
            bpt, cpt = br.get("prompt_tokens"), cr.get("prompt_tokens")
            if isinstance(bpt, int) and isinstance(cpt, int) and bpt != cpt:
                delta = cpt - bpt
                red_flags.append(f"[cross] {tid}: single-turn prompt_tokens drift {bpt} -> {cpt} ({delta:+d})")

    pass_to_fail: list[dict[str, Any]] = []
    fail_to_pass: list[dict[str, Any]] = []
    for tid in shared_ids:
        br, cr = b_res[tid], c_res[tid]
        bp, cp = bool(br.get("passed")), bool(cr.get("passed"))
        entry = {
            "id": tid,
            "base_score": br.get("score"),
            "cand_score": cr.get("score"),
            "base_detail": br.get("detail"),
            "cand_detail": cr.get("detail"),
        }
        if bp and not cp:
            pass_to_fail.append(entry)
        elif not bp and cp:
            fail_to_pass.append(entry)

    return {
        "kind": "hard",
        "base_label": base_label,
        "cand_label": cand_label,
        "confounders": confounders,
        "red_flags": red_flags,
        "base_meta": bm,
        "cand_meta": cm,
        "pass_to_fail": pass_to_fail,
        "fail_to_pass": fail_to_pass,
    }


def _speed_red_flags(label: str, data: dict[str, Any]) -> list[str]:
    """Collect per-run red flags from a bench_speed JSON."""
    flags: list[str] = []
    if "driver_version" not in data:
        flags.append(f"[{label}] missing driver_version (unverified against driver changes)")

    phase_shared: list[float] = []
    depths = data.get("depths", {})
    for depth_key, dv in depths.items():
        sh = dv.get("peak_shared_mib")
        if isinstance(sh, (int, float)):
            phase_shared.append(float(sh))
            if sh >= 250.0:
                flags.append(f"[{label}] depth={depth_key}: peak_shared_mib={sh:.1f} >= 250 (WDDM shared-VRAM spill)")
        acc = dv.get("draft_accept_mean")
        if depth_key == "0" and isinstance(acc, (int, float)) and acc < 0.5:
            flags.append(f"[{label}] depth=0: draft_accept_mean={acc:.3f} < 0.5 (raw-/completion MTP artefact)")

    top_sh = data.get("peak_shared_mib")
    if isinstance(top_sh, (int, float)) and phase_shared:
        max_phase_sh = max(phase_shared)
        if top_sh > max_phase_sh + 50.0:
            flags.append(
                f"[{label}] top-level peak_shared_mib={top_sh:.1f} > max in-phase ({max_phase_sh:.1f}) + 50 "
                "(shutdown iGPU adapter-matching race)"
            )
    return flags


def compare_speed(
    base: dict[str, Any],
    cand: dict[str, Any],
    base_label: str = "base",
    cand_label: str = "cand",
) -> dict[str, Any]:
    """Compare two bench_speed JSONs and return structured confounders, red flags, and metrics."""
    confounders: list[str] = []
    bf = _parse_cmd_flags(base.get("cmd"), base.get("extra_args"))
    cf = _parse_cmd_flags(cand.get("cmd"), cand.get("extra_args"))
    for key in sorted(set(bf) | set(cf)):
        bv = bf.get(key, "<unset>")
        cv = cf.get(key, "<unset>")
        if bv != cv:
            confounders.append(f"flag {key}: {bv} -> {cv}")

    for meta_key in ("ctx", "batch", "gen", "reps", "driver_version"):
        bv = base.get(meta_key, "<missing>")
        cv = cand.get(meta_key, "<missing>")
        if bv != cv:
            confounders.append(f"{meta_key}: {bv!r} -> {cv!r}")

    bsv, csv = base.get("start_vram_mib"), cand.get("start_vram_mib")
    if isinstance(bsv, (int, float)) and isinstance(csv, (int, float)) and abs(csv - bsv) > 150.0:
        confounders.append(f"start_vram_mib differs by {csv - bsv:+.1f} MiB ({bsv:.1f} -> {csv:.1f})")

    red_flags = _speed_red_flags(base_label, base) + _speed_red_flags(cand_label, cand)

    b_depths = base.get("depths", {})
    c_depths = cand.get("depths", {})
    depth_keys = sorted(set(b_depths) | set(c_depths), key=lambda x: int(x) if x.isdigit() else 999999)
    metrics: list[dict[str, Any]] = []
    for dk in depth_keys:
        bd = b_depths.get(dk, {})
        cd = c_depths.get(dk, {})
        metrics.append(
            {
                "depth": dk,
                "base_pp": bd.get("pp_mean"),
                "cand_pp": cd.get("pp_mean"),
                "base_tg": bd.get("tg_mean"),
                "cand_tg": cd.get("tg_mean"),
                "base_vram": bd.get("peak_vram_mib"),
                "cand_vram": cd.get("peak_vram_mib"),
                "base_shared": bd.get("peak_shared_mib"),
                "cand_shared": cd.get("peak_shared_mib"),
                "base_disk": bd.get("disk_read_mb"),
                "cand_disk": cd.get("disk_read_mb"),
            }
        )

    return {
        "kind": "speed",
        "base_label": base_label,
        "cand_label": cand_label,
        "confounders": confounders,
        "red_flags": red_flags,
        "metrics": metrics,
    }


def _fmt_num(val: Any, dec: int = 1) -> str:
    return f"{val:.{dec}f}" if isinstance(val, (int, float)) else "n/a"


def format_report(res: dict[str, Any]) -> str:
    """Render comparison report to plain UTF-8 text."""
    lines: list[str] = []
    lines.append(f"=== COMPARE ({res['kind']}): {res['base_label']} vs {res['cand_label']} ===")

    lines.append("\nCONFOUNDERS:")
    if res["confounders"]:
        for c in res["confounders"]:
            lines.append(f"  - {c}")
    else:
        lines.append("  (none detected)")

    lines.append("\nRED FLAGS:")
    if res["red_flags"]:
        for rf in res["red_flags"]:
            lines.append(f"  - {rf}")
    else:
        lines.append("  (none detected)")

    if res["kind"] == "hard":
        bm, cm = res["base_meta"], res["cand_meta"]
        lines.append("\nSCORE & FLIPS:")
        lines.append(
            f"  Total: {bm.get('passed')}/{bm.get('total')} ({_fmt_num(bm.get('mean_gen_tok_s'), 2)} tok/s) -> "
            f"{cm.get('passed')}/{cm.get('total')} ({_fmt_num(cm.get('mean_gen_tok_s'), 2)} tok/s)"
        )
        bcats = bm.get("categories", {})
        ccats = cm.get("categories", {})
        for cat in sorted(set(bcats) | set(ccats)):
            bc = bcats.get(cat, {})
            cc = ccats.get(cat, {})
            lines.append(
                f"  {cat}: {bc.get('passed', 'n/a')}/{bc.get('total', 'n/a')} -> "
                f"{cc.get('passed', 'n/a')}/{cc.get('total', 'n/a')}"
            )
        lines.append(f"  Pass -> Fail ({len(res['pass_to_fail'])}):")
        for f in res["pass_to_fail"]:
            lines.append(
                f"    - {f['id']}: {f['base_score']} -> {f['cand_score']} "
                f"(base={f['base_detail']!r}, cand={f['cand_detail']!r})"
            )
        lines.append(f"  Fail -> Pass ({len(res['fail_to_pass'])}):")
        for f in res["fail_to_pass"]:
            lines.append(
                f"    - {f['id']}: {f['base_score']} -> {f['cand_score']} "
                f"(base={f['base_detail']!r}, cand={f['cand_detail']!r})"
            )
    else:
        lines.append("\nMETRICS:")
        for m in res["metrics"]:
            lines.append(
                f"  depth={m['depth']}: "
                f"pp {_fmt_num(m['base_pp'])} -> {_fmt_num(m['cand_pp'])} | "
                f"tg {_fmt_num(m['base_tg'])} -> {_fmt_num(m['cand_tg'])} | "
                f"vram {_fmt_num(m['base_vram'], 0)} -> {_fmt_num(m['cand_vram'], 0)} MiB | "
                f"shared {_fmt_num(m['base_shared'])} -> {_fmt_num(m['cand_shared'])} MiB | "
                f"disk {_fmt_num(m['base_disk'], 0)} -> {_fmt_num(m['cand_disk'], 0)} MB"
            )

    return "\n".join(lines)


def run_self_test() -> int:
    """Run synthetic unit tests covering all confounder and red-flag detectors."""
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Hard mode synthetic test
    base_hard = {
        "metadata": {
            "eval_version": "v2.1",
            "ctx": 32768,
            "ctk": "q4_0",
            "ctv": "q4_0",
            "reasoning": "off",
            "reasoning_budget": None,
            "temperature": 0.0,
            "seed": 42,
            "grounding_prompt": False,
            "only": "coding,long",
            "en_chars_per_token": 5.942,
            "timestamp": "2026-12-14T10:00:00+00:00",
            "passed": 2,
            "total": 4,
            "mean_gen_tok_s": 38.0,
            "categories": {"coding": {"passed": 1, "total": 2}, "long": {"passed": 1, "total": 2}},
        },
        "results": [
            {"id": "hc_a", "turns_used": 1, "prompt_tokens": 500, "completion_tokens": 200, "content": "ok", "passed": True, "score": 1.0, "detail": "ok"},
            {"id": "hc_b", "turns_used": 1, "prompt_tokens": 500, "completion_tokens": 200, "content": "bad", "passed": False, "score": 0.0, "detail": "err"},
            {"id": "hl_foo_16k", "turns_used": 1, "prompt_tokens": 16200, "completion_tokens": 100, "content": "ok", "passed": True, "score": 1.0, "detail": "ok"},
            {"id": "hl_bar_28k", "turns_used": 1, "prompt_tokens": 28100, "completion_tokens": 100, "content": "err", "passed": False, "score": 0.0, "detail": "err"},
        ],
    }
    cand_hard = {
        "metadata": {
            "eval_version": "v2.1",
            "ctx": 8192,
            "ctk": "q8_0",
            "ctv": "q8_0",
            "reasoning": "off",
            "reasoning_budget": None,
            "temperature": 0.0,
            "seed": 42,
            "grounding_prompt": True,
            "only": "coding,long",
            "en_chars_per_token": None,
            "timestamp": "2026-12-15T10:00:00+00:00",
            "passed": 2,
            "total": 4,
            "mean_gen_tok_s": 35.0,
            "categories": {"coding": {"passed": 1, "total": 2}, "long": {"passed": 1, "total": 2}},
        },
        "results": [
            {"id": "hc_a", "turns_used": 1, "prompt_tokens": 485, "completion_tokens": 2600, "content": "<think>x</think>", "passed": False, "score": 1.0, "detail": "no final", "truncated": True, "finish_reason": "length"},
            {"id": "hc_b", "turns_used": 2, "prompt_tokens": 500, "completion_tokens": 100, "content": "", "reasoning_content": "answer=42", "passed": True, "score": 1.0, "detail": "ok"},
            {"id": "hl_foo_16k", "turns_used": 1, "prompt_tokens": 22700, "completion_tokens": 100, "content": "ok", "passed": True, "score": 1.0, "detail": "ok"},
            {"id": "hl_bar_28k", "turns_used": 1, "prompt_tokens": 39500, "completion_tokens": 100, "content": "err", "passed": False, "score": 0.0, "detail": "err"},
        ],
    }

    h_res = compare_hard(base_hard, cand_hard)
    h_text = format_report(h_res)
    check(any("metadata.ctx" in c for c in h_res["confounders"]), "hard ctx confounder")
    check(any("metadata.en_chars_per_token" in c for c in h_res["confounders"]), "hard en_chars confounder")
    check(any("timestamp date differs" in c for c in h_res["confounders"]), "hard date confounder")
    check(any("en_chars_per_token is null" in f for f in h_res["red_flags"]), "hard null en_chars flag")
    check(any("metadata lacks driver_version" in f for f in h_res["red_flags"]), "hard missing driver_version flag")
    check(any("16K prompt overshoot" in f for f in h_res["red_flags"]), "hard 16k overshoot")
    check(any("28K prompt overshoot" in f for f in h_res["red_flags"]), "hard 28k overshoot")
    check(any("leaked into content" in f for f in h_res["red_flags"]), "hard think leak")
    check(any("completion_tokens=2600 > 2500" in f for f in h_res["red_flags"]), "hard ct > 2500")
    check(any("truncated" in f for f in h_res["red_flags"]), "hard truncated")
    check(any("passed=False with score=1.0" in f for f in h_res["red_flags"]), "hard score=1.0 fail")
    check(any("empty content while reasoning_content is non-empty" in f for f in h_res["red_flags"]), "hard empty content rc")
    check(any("prompt_tokens drift 500 -> 485 (-15)" in f for f in h_res["red_flags"]), "hard prompt drift")
    check(len(h_res["pass_to_fail"]) == 1 and h_res["pass_to_fail"][0]["id"] == "hc_a", "hard pass_to_fail")
    check(len(h_res["fail_to_pass"]) == 1 and h_res["fail_to_pass"][0]["id"] == "hc_b", "hard fail_to_pass")
    check("SCORE & FLIPS:" in h_text, "hard format output")

    # 2. Speed mode synthetic test
    base_speed = {
        "cmd": ["llama-server.exe", "-ncmoe", "24", "-b", "512", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0"],
        "ctx": 32768,
        "batch": 512,
        "gen": 256,
        "reps": 3,
        "start_vram_mib": 360.0,
        "peak_shared_mib": 220.0,
        "depths": {
            "0": {"pp_mean": 78.0, "tg_mean": 43.0, "peak_vram_mib": 7140.0, "peak_shared_mib": 220.0, "disk_read_mb": 4000.0},
            "16384": {"pp_mean": 1800.0, "tg_mean": 40.0, "peak_vram_mib": 7300.0, "peak_shared_mib": 222.0, "disk_read_mb": 1500.0},
        },
    }
    cand_speed = {
        "cmd": ["llama-server.exe", "-ncmoe", "28", "-b", "2048", "-ub", "2048", "--spec-type", "draft-mtp", "-ctk", "q4_0", "-ctv", "q4_0"],
        "ctx": 32768,
        "batch": 2048,
        "gen": 256,
        "reps": 3,
        "start_vram_mib": 800.0,
        "peak_shared_mib": 349.0,
        "depths": {
            "0": {"pp_mean": 60.0, "tg_mean": 28.0, "peak_vram_mib": 7400.0, "peak_shared_mib": 210.0, "disk_read_mb": 4300.0, "draft_accept_mean": 0.35},
            "16384": {"pp_mean": 1700.0, "tg_mean": 36.0, "peak_vram_mib": 7290.0, "peak_shared_mib": 283.0, "disk_read_mb": 1600.0},
        },
    }

    s_res = compare_speed(base_speed, cand_speed)
    s_text = format_report(s_res)
    check(any("flag -ncmoe: 24 -> 28" in c for c in s_res["confounders"]), "speed ncmoe confounder")
    check(any("flag --spec-type: <unset> -> draft-mtp" in c for c in s_res["confounders"]), "speed spec-type confounder")
    check(any("start_vram_mib differs" in c for c in s_res["confounders"]), "speed start_vram confounder")
    check(any("WDDM shared-VRAM spill" in f for f in s_res["red_flags"]), "speed shared spill")
    check(any("shutdown iGPU adapter-matching race" in f for f in s_res["red_flags"]), "speed shutdown race")
    check(any("draft_accept_mean=0.350 < 0.5" in f for f in s_res["red_flags"]), "speed draft accept")
    check("METRICS:" in s_text, "speed format output")

    # 3. Schema mismatch error test
    try:
        compare_pair(base_hard, base_speed, "a", "b")
        failures.append("expected ValueError on hard vs speed mismatch")
    except ValueError:
        pass

    if failures:
        print(f"SELF-TEST FAILED ({len(failures)} failures):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("SELF-TEST PASSED (all checks green)")
    return 0


def compare_pair(
    base: dict[str, Any],
    cand: dict[str, Any],
    base_label: str,
    cand_label: str,
) -> dict[str, Any]:
    """Dispatch comparison after verifying both inputs share the same schema."""
    bk = detect_kind(base)
    ck = detect_kind(cand)
    if bk != ck:
        raise ValueError(f"Schema mismatch: {base_label} is {bk}, {cand_label} is {ck}")
    if bk == "hard":
        return compare_hard(base, cand, base_label, cand_label)
    return compare_speed(base, cand, base_label, cand_label)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two bench_hard or bench_speed JSON runs for confounders and red flags.")
    parser.add_argument("files", nargs="*", help="<base.json> <cand.json>")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic self-tests and exit.")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if len(args.files) != 2:
        parser.error("Provide exactly 2 JSON files (<base.json> <cand.json>) or --self-test")

    p1, p2 = Path(args.files[0]), Path(args.files[1])
    with p1.open("r", encoding="utf-8") as f:
        d1 = json.load(f)
    with p2.open("r", encoding="utf-8") as f:
        d2 = json.load(f)

    res = compare_pair(d1, d2, p1.name, p2.name)
    print(format_report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
