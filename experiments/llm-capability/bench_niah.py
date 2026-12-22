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

from bench_cap import get_driver_version, parse_extra_args, server_supports_flag, wait_for_health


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


def score_response(content: str, passkey: str, finish_reason: str | None = None) -> bool:
    """Require an exact single 6-digit match and non-length finish_reason."""
    if finish_reason == "length":
        return False
    digits = re.findall(r"\b\d{6}\b", content)
    return digits == [passkey]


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


def count_tokens(base_url: str, text: str, chars_per_tok: float = 4.0) -> int:
    """Count tokens using llama-server /tokenize, falling back to ~chars_per_tok."""
    try:
        resp = post_json(f"{base_url}/tokenize", {"content": text}, timeout_s=30.0)
        toks = resp.get("tokens") or []
        if toks:
            return len(toks)
    except Exception:
        pass
    return max(1, int(len(text) / max(0.5, chars_per_tok)))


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


def find_paragraph_count(base_url: str, target_tokens: int, chars_per_tok: float = 4.0) -> int:
    """Calibrate filler paragraph count to hit target_tokens via /tokenize."""
    sample_count = 20
    sample_toks = count_tokens(base_url, "\n\n".join(build_filler_paragraphs(sample_count)), chars_per_tok)
    per_para = max(1.0, sample_toks / sample_count)
    # Reserve ~120 tokens for system/user prompt wrapper and needle sentence.
    usable_target = max(256, target_tokens - 120)
    est = max(4, int(usable_target / per_para))

    for _ in range(3):
        toks = count_tokens(base_url, "\n\n".join(build_filler_paragraphs(est)), chars_per_tok)
        diff = usable_target - toks
        if abs(diff) <= 120:
            break
        est = max(4, est + int(diff / per_para))
    return est


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NIAH benchmark against llama-server.exe or --base-url.")
    parser.add_argument("gguf_path", nargs="?", default=None, help="Path to the .gguf model file.")
    parser.add_argument("--ngl", type=int, default=99, help="GPU layers to offload (default: 99).")
    parser.add_argument("--ctx", type=int, default=32768, help="Server context size (default: 32768).")
    parser.add_argument("--ctk", default="q8_0", help="KV cache type K (default: q8_0).")
    parser.add_argument("--ctv", default="q8_0", help="KV cache type V (default: q8_0).")
    parser.add_argument("--np", type=int, default=1, help="Parallel slot count for -np (default: 1).")
    parser.add_argument("--batch", type=int, default=2048, help="Batch size for -b (default: 2048).")
    parser.add_argument("--ubatch", type=int, default=512, help="Physical micro-batch size for -ub (default: 512).")
    parser.add_argument("--load-mode", default="auto", help="Model loading mode for -lm (default: auto; skip = omit -lm).")
    parser.add_argument("--extra-args", default="", help="Extra flags passed through to the llama.cpp binary, as one quoted string (e.g. \"-ot per_layer_token_embd=CPU -ncmoe 30 -lzm on\").")
    parser.add_argument("--server", type=Path, default=LLAMA_SERVER, help="Path to llama-server.exe.")
    parser.add_argument("--device", default=None, help="Optional -dev device filter (e.g. Vulkan0).")
    parser.add_argument("--base-url", default=None, help="External server base URL (skips spawning).")
    parser.add_argument("--model-name", default=None, help="Model name/id when using --base-url.")
    parser.add_argument("--lengths", default="8192,16384,31500", help="Target prompt token lengths.")
    parser.add_argument("--chars-per-tok", type=float, default=4.0, help="Fallback chars/token estimate when /tokenize is unavailable (default: 4.0).")
    parser.add_argument("--depths", default="10,50,90", help="Needle depth percentages.")
    parser.add_argument("--port", type=int, default=18081, help="Local server port (default: 18081).")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path.")
    return parser.parse_args()


def build_server_cmd(args: argparse.Namespace, gguf_path: Path) -> list[str]:
    """Build the llama-server command line for NIAH."""
    cmd = [
        str(args.server),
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
        "--jinja",
        "--reasoning-format",
        "deepseek",
        "--reasoning",
        "off",
    ]
    load_mode = args.load_mode if args.load_mode is not None else "auto"
    if load_mode != "skip":
        cmd.extend(["-lm", load_mode])
    if server_supports_flag(Path(args.server), "--no-cache-prompt"):
        cmd.append("--no-cache-prompt")
    if args.np is not None:
        cmd.extend(["-np", str(args.np)])
    if args.batch is not None:
        cmd.extend(["-b", str(args.batch)])
    if args.ubatch is not None:
        cmd.extend(["-ub", str(args.ubatch)])
    if args.device:
        cmd.extend(["-dev", args.device])
    if args.extra_args:
        cmd.extend(parse_extra_args(args.extra_args))
    return cmd


def wait_for_external(base_url: str, timeout_s: float = 30.0) -> None:
    """Verify an external OpenAI-compatible server responds on /health or /v1/models."""
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"{base_url}{path}", timeout=2) as resp:
                    if resp.status == 200:
                        return
            except Exception as exc:
                last_err = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"External server at {base_url} did not respond within {timeout_s}s ({last_err})")


def main() -> int:
    args = parse_args()
    external = args.base_url is not None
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

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]

    out_path = args.out
    if out_path is None:
        kv_tag = f"kv{args.ctk}" if args.ctk == args.ctv else f"k{args.ctk}_v{args.ctv}"
        out_path = DEFAULT_OUT_DIR / f"niah_{model_stem}_{kv_tag}.json"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")

    base_url = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"
    load_mode = args.load_mode if args.load_mode is not None else "auto"
    server_cmd: list[str] | str = build_server_cmd(args, gguf_path) if gguf_path is not None else f"external:{base_url}"
    driver_version = get_driver_version()
    results: list[dict[str, Any]] = []
    has_error = False
    t_suite_start = time.monotonic()

    proc: subprocess.Popen[str] | None = None
    log_file = None
    try:
        if external:
            wait_for_external(base_url, timeout_s=30.0)
        else:
            assert isinstance(server_cmd, list)
            log_file = log_path.open("w", encoding="utf-8", errors="replace")
            proc = subprocess.Popen(server_cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
            wait_for_health(base_url, timeout_s=90.0, proc=proc)

        para_counts = {length: find_paragraph_count(base_url, length, args.chars_per_tok) for length in lengths}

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
                payload: dict[str, Any] = {
                    "model": model_stem,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": 64,
                }
                if not external:
                    payload["cache_prompt"] = False

                t0 = time.monotonic()
                try:
                    resp = post_json(f"{base_url}/v1/chat/completions", payload, timeout_s=240.0)
                    wall_s = round(time.monotonic() - t0, 2)
                    choice = (resp.get("choices") or [{}])[0]
                    finish_reason = choice.get("finish_reason")
                    content = ((choice.get("message") or {}).get("content") or "").strip()
                    usage = resp.get("usage") or {}
                    timings = resp.get("timings") or {}
                    passed = score_response(content, passkey, finish_reason)
                    results.append(
                        {
                            "target_tokens": length,
                            "depth_pct": depth,
                            "cluster_id": cluster_id,
                            "expected": passkey,
                            "passed": passed,
                            "finish_reason": finish_reason,
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "wall_s": wall_s,
                            "prompt_tok_s": timings.get("prompt_per_second"),
                            "gen_tok_s": timings.get("predicted_per_second"),
                            "response": content[:200],
                        }
                    )
                except Exception as exc:
                    has_error = True
                    wall_s = round(time.monotonic() - t0, 2)
                    results.append(
                        {
                            "target_tokens": length,
                            "depth_pct": depth,
                            "cluster_id": cluster_id,
                            "expected": passkey,
                            "passed": False,
                            "finish_reason": "error",
                            "prompt_tokens": None,
                            "wall_s": wall_s,
                            "prompt_tok_s": None,
                            "gen_tok_s": None,
                            "response": f"ERROR: {exc}",
                        }
                    )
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

    total_wall_s = round(time.monotonic() - t_suite_start, 2)
    passed_total = sum(1 for r in results if r["passed"])
    payload = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_path": str(gguf_path) if gguf_path else base_url,
            "model_name": model_label,
            "driver_version": driver_version,
            "server_cmd": server_cmd,
            "ngl": args.ngl,
            "ctx": args.ctx,
            "ctk": args.ctk,
            "ctv": args.ctv,
            "np": args.np,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "load_mode": load_mode,
            "extra_args": args.extra_args,
            "device": args.device,
            "chars_per_tok": args.chars_per_tok,
            "lengths": lengths,
            "passed": passed_total,
            "total": len(results),
            "total_wall_s": total_wall_s,
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"NIAH: `{model_label}` | kv={args.ctk}/{args.ctv} | score={passed_total}/{len(results)} | wall={total_wall_s:.1f}s"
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
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
