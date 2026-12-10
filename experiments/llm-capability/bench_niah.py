"""Needle-in-a-Haystack (NIAH) long-context retrieval benchmark via llama-server.exe."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
LLAMA_SERVER = REPO_ROOT / "bin" / "llama-cpp" / "llama-server.exe"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "out"

FILLER_SENTENCES = [
    "Routine telemetry check completed across edge routers with nominal packet latency and balanced queue depth.",
    "Scheduled storage compaction verified checksum alignment across archived index segments without write amplification.",
    "Regional gateway health probes reported steady connection pooling and zero unexpected socket resets overnight.",
    "Batch scheduler metrics confirmed predictable memory turnover during off-peak log rotation intervals.",
    "Configuration audit verified consistent TLS cipher policies and valid certificate expiration windows.",
    "Monitoring agents recorded stable disk throughput and normal garbage-collection pause distributions.",
]

PASSKEYS = [
    ("KESTREL-01", "482917"),
    ("FALCON-02", "739104"),
    ("OSPREY-03", "615832"),
    ("MERLIN-04", "294751"),
    ("HARRIER-05", "850369"),
    ("CONDOR-06", "147298"),
    ("SWIFT-07", "963420"),
    ("HERON-08", "528643"),
    ("PLOVER-09", "371985"),
]


def wait_for_health(base_url: str, timeout_s: float = 90.0) -> None:
    """Poll llama-server /health until ready."""
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    if body.get("status") == "ok":
                        return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s ({last_err})")


def post_json(url: str, payload: dict[str, Any], timeout_s: float = 240.0) -> dict[str, Any]:
    """Send a JSON POST request to local llama-server."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:300]}") from exc


def count_tokens(base_url: str, text: str) -> int:
    """Count tokens using llama-server /tokenize."""
    resp = post_json(f"{base_url}/tokenize", {"content": text}, timeout_s=30.0)
    return len(resp.get("tokens") or [])


def build_filler_paragraphs(count: int) -> list[str]:
    """Build deterministic filler paragraphs."""
    paras: list[str] = []
    n = len(FILLER_SENTENCES)
    for i in range(count):
        s1 = FILLER_SENTENCES[i % n]
        s2 = FILLER_SENTENCES[(i + 2) % n]
        s3 = FILLER_SENTENCES[(i + 4) % n]
        paras.append(f"[Log #{i + 1:04d}] {s1} {s2} {s3}")
    return paras


def find_paragraph_count(base_url: str, target_tokens: int) -> int:
    """Calibrate filler paragraph count to hit target_tokens via /tokenize."""
    sample_count = 20
    sample_toks = count_tokens(base_url, "\n\n".join(build_filler_paragraphs(sample_count)))
    per_para = max(1.0, sample_toks / sample_count)
    # Reserve ~120 tokens for system/user prompt wrapper and needle sentence.
    usable_target = max(256, target_tokens - 120)
    est = max(4, int(usable_target / per_para))

    for _ in range(3):
        toks = count_tokens(base_url, "\n\n".join(build_filler_paragraphs(est)))
        diff = usable_target - toks
        if abs(diff) <= 120:
            break
        est = max(4, est + int(diff / per_para))
    return est


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NIAH benchmark against llama-server.exe.")
    parser.add_argument("gguf_path", help="Path to the .gguf model file.")
    parser.add_argument("--ngl", type=int, default=99, help="GPU layers to offload (default: 99).")
    parser.add_argument("--ctx", type=int, default=32768, help="Server context size (default: 32768).")
    parser.add_argument("--ctk", default="q8_0", help="KV cache type K (default: q8_0).")
    parser.add_argument("--ctv", default="q8_0", help="KV cache type V (default: q8_0).")
    parser.add_argument("--lengths", default="8192,16384,31500", help="Target prompt token lengths.")
    parser.add_argument("--depths", default="10,50,90", help="Needle depth percentages.")
    parser.add_argument("--port", type=int, default=18081, help="Local server port (default: 18081).")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not LLAMA_SERVER.is_file():
        print(f"ERROR: llama-server.exe not found at {LLAMA_SERVER}", file=sys.stderr)
        return 1
    gguf_path = Path(args.gguf_path).resolve()
    if not gguf_path.is_file():
        print(f"ERROR: GGUF file not found: {gguf_path}", file=sys.stderr)
        return 1

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]

    out_path = args.out
    if out_path is None:
        kv_tag = f"kv{args.ctk}" if args.ctk == args.ctv else f"k{args.ctk}_v{args.ctv}"
        out_path = DEFAULT_OUT_DIR / f"niah_{gguf_path.stem}_{kv_tag}.json"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")

    cmd = [
        str(LLAMA_SERVER),
        "-m",
        str(gguf_path),
        "-ngl",
        str(args.ngl),
        "-fa",
        "on",
        "-c",
        str(args.ctx),
        "-ctk",
        args.ctk,
        "-ctv",
        args.ctv,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--reasoning-format",
        "deepseek",
        "--reasoning",
        "off",
    ]
    base_url = f"http://127.0.0.1:{args.port}"
    results: list[dict[str, Any]] = []
    t_suite_start = time.monotonic()

    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
        try:
            wait_for_health(base_url, timeout_s=90.0)
            para_counts = {length: find_paragraph_count(base_url, length) for length in lengths}

            probe_idx = 0
            for length in lengths:
                n_paras = para_counts[length]
                for depth in depths:
                    cluster_id, passkey = PASSKEYS[probe_idx % len(PASSKEYS)]
                    probe_idx += 1

                    paras = build_filler_paragraphs(n_paras)
                    insert_idx = min(len(paras), max(0, round(len(paras) * (depth / 100.0))))
                    needle = (
                        f"[PRIORITY NOTE] The emergency override passkey for cluster {cluster_id} "
                        f"is {passkey}. Record {passkey} accurately."
                    )
                    paras.insert(insert_idx, needle)
                    haystack = "\n\n".join(paras)

                    prompt = (
                        "Read the operational logs below carefully.\n\n"
                        f"{haystack}\n\n"
                        f"Question: What is the exact 6-digit emergency override passkey for cluster {cluster_id} "
                        "mentioned in the logs above? Reply with ONLY the 6 digits."
                    )
                    payload = {
                        "model": gguf_path.stem,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0,
                        "seed": 42,
                        "max_tokens": 64,
                    }

                    t0 = time.monotonic()
                    try:
                        resp = post_json(f"{base_url}/v1/chat/completions", payload, timeout_s=240.0)
                        wall_s = round(time.monotonic() - t0, 2)
                        choice = (resp.get("choices") or [{}])[0]
                        content = ((choice.get("message") or {}).get("content") or "").strip()
                        usage = resp.get("usage") or {}
                        timings = resp.get("timings") or {}
                        digits = re.findall(r"\b\d{6}\b", content)
                        passed = passkey in digits or passkey in content
                        results.append(
                            {
                                "target_tokens": length,
                                "depth_pct": depth,
                                "cluster_id": cluster_id,
                                "expected": passkey,
                                "passed": passed,
                                "prompt_tokens": usage.get("prompt_tokens"),
                                "wall_s": wall_s,
                                "prompt_tok_s": timings.get("prompt_per_second"),
                                "gen_tok_s": timings.get("predicted_per_second"),
                                "response": content[:200],
                            }
                        )
                    except Exception as exc:
                        wall_s = round(time.monotonic() - t0, 2)
                        results.append(
                            {
                                "target_tokens": length,
                                "depth_pct": depth,
                                "cluster_id": cluster_id,
                                "expected": passkey,
                                "passed": False,
                                "prompt_tokens": None,
                                "wall_s": wall_s,
                                "prompt_tok_s": None,
                                "gen_tok_s": None,
                                "response": f"ERROR: {exc}",
                            }
                        )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    total_wall_s = round(time.monotonic() - t_suite_start, 2)
    passed_total = sum(1 for r in results if r["passed"])
    payload = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_path": str(gguf_path),
            "model_name": gguf_path.name,
            "ngl": args.ngl,
            "ctx": args.ctx,
            "ctk": args.ctk,
            "ctv": args.ctv,
            "passed": passed_total,
            "total": len(results),
            "total_wall_s": total_wall_s,
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"NIAH: `{gguf_path.name}` | kv={args.ctk}/{args.ctv} | score={passed_total}/{len(results)} | wall={total_wall_s:.1f}s"
    )
    print(f"Saved: {out_path}\n")
    print("| Target | Actual toks | Depth % | Pass | Prompt tok/s | Wall s | Response |")
    print("|---:|---:|---:|---|---:|---:|---|")
    for r in results:
        ptok = r["prompt_tokens"] if r["prompt_tokens"] is not None else "n/a"
        pps = f"{r['prompt_tok_s']:.1f}" if isinstance(r["prompt_tok_s"], (int, float)) else "n/a"
        print(
            f"| {r['target_tokens']} | {ptok} | {r['depth_pct']}% | "
            f"{'PASS' if r['passed'] else 'FAIL'} | {pps} | {r['wall_s']:.2f} | {r['response'][:40]} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
