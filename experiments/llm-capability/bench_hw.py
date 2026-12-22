"""Phase 1 hardware benchmark runner for llama-bench.exe + nvidia-smi VRAM polling."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from bench_cap import get_driver_version, parse_extra_args


REPO_ROOT = Path(__file__).resolve().parents[2]
LLAMA_BENCH = REPO_ROOT / "bin" / "llama-cpp" / "llama-bench.exe"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "out"


def query_vram_mib() -> int | None:
    """Return current GPU memory.used in MiB via nvidia-smi, or None on failure."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        first_line = res.stdout.strip().splitlines()[0].strip()
        return int(first_line)
    except Exception:
        return None


def poll_vram(stop_event: threading.Event, samples: list[int], interval_s: float = 0.25) -> None:
    """Poll GPU VRAM usage until stop_event is set."""
    while not stop_event.is_set():
        val = query_vram_mib()
        if val is not None:
            samples.append(val)
        stop_event.wait(interval_s)


def format_test_label(row: dict) -> str:
    """Build a concise pp/tg test label from a llama-bench JSON row."""
    n_prompt = int(row.get("n_prompt") or 0)
    n_gen = int(row.get("n_gen") or 0)
    if n_prompt > 0 and n_gen == 0:
        return f"pp{n_prompt}"
    if n_gen > 0 and n_prompt == 0:
        return f"tg{n_gen}"
    return f"pp{n_prompt}+tg{n_gen}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run llama-bench.exe with nvidia-smi VRAM polling and save structured results."
    )
    parser.add_argument("gguf_path", help="Path to the .gguf model file.")
    parser.add_argument("--ngl", type=int, default=99, help="GPU layers to offload (default: 99).")
    parser.add_argument(
        "--depths",
        default="0,2048,4096,8192",
        help="Comma-separated context depths for -d (default: 0,2048,4096,8192).",
    )
    parser.add_argument("--ctk", default=None, help="KV cache type for K (-ctk), e.g. q8_0.")
    parser.add_argument("--ctv", default=None, help="KV cache type for V (-ctv), e.g. q8_0.")
    parser.add_argument("--bench", type=Path, default=LLAMA_BENCH, help="Path to llama-bench.exe.")
    parser.add_argument("--device", default=None, help="Optional -dev device filter (e.g. Vulkan0).")
    parser.add_argument("--load-mode", default="auto", help="Model loading mode for -lm (default: auto).")
    parser.add_argument("--batch", type=int, default=None, help="Batch size for -b (optional).")
    parser.add_argument("--ubatch", type=int, default=None, help="Micro-batch size for -ub (optional).")
    parser.add_argument("--extra-args", default="", help="Extra flags passed through to the llama.cpp binary, as one quoted string (e.g. \"-ot per_layer_token_embd=CPU -ncmoe 30 -lzm on\").")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: experiments/llm-capability/out/<model_stem>_ngl<ngl>[_kv...].json).",
    )
    return parser.parse_args()


def main() -> int:
    # Console code page (cp874 on this machine) cannot print "\u00b1"; JSON is saved before the table.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()

    if not args.bench.is_file():
        print(f"ERROR: llama-bench.exe not found at {args.bench}", file=sys.stderr)
        return 1

    gguf_path = Path(args.gguf_path).resolve()
    if not gguf_path.is_file():
        print(f"ERROR: GGUF file not found: {gguf_path}", file=sys.stderr)
        return 1

    out_path = args.out
    if out_path is None:
        kv_suffix = ""
        if args.ctk and args.ctv:
            kv_suffix = f"_kv{args.ctk}" if args.ctk == args.ctv else f"_k{args.ctk}_v{args.ctv}"
        elif args.ctk:
            kv_suffix = f"_k{args.ctk}"
        elif args.ctv:
            kv_suffix = f"_v{args.ctv}"
        out_path = DEFAULT_OUT_DIR / f"{gguf_path.stem}_ngl{args.ngl}{kv_suffix}.json"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    baseline_vram = query_vram_mib()
    vram_samples: list[int] = []
    if baseline_vram is not None:
        vram_samples.append(baseline_vram)

    stop_event = threading.Event()
    poller = threading.Thread(target=poll_vram, args=(stop_event, vram_samples), daemon=True)

    cmd = [
        str(args.bench),
        "-m",
        str(gguf_path),
        "-ngl",
        str(args.ngl),
        "-fa",
        "1",
        "-p",
        "512,2048",
        "-n",
        "128",
        "-d",
        args.depths,
        "-r",
        "3",
        "-o",
        "json",
    ]
    load_mode = args.load_mode
    cmd.extend(["-lm", load_mode])
    if args.batch is not None:
        cmd.extend(["-b", str(args.batch)])
    if args.ubatch is not None:
        cmd.extend(["-ub", str(args.ubatch)])
    if args.ctk:
        cmd.extend(["-ctk", args.ctk])
    if args.ctv:
        cmd.extend(["-ctv", args.ctv])
    if args.device:
        cmd.extend(["-dev", args.device])
    if args.extra_args:
        cmd.extend(parse_extra_args(args.extra_args))

    t0 = time.monotonic()
    poller.start()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        stop_event.set()
        poller.join(timeout=2)
    elapsed_s = round(time.monotonic() - t0, 2)

    if proc.returncode != 0:
        print(f"ERROR: llama-bench exited with {proc.returncode}", file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.strip(), file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.strip(), file=sys.stderr)
        return proc.returncode

    try:
        bench_rows = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print(f"ERROR: Failed to parse llama-bench JSON output: {exc}", file=sys.stderr)
        print(proc.stdout[:1000], file=sys.stderr)
        return 1

    peak_vram = max(vram_samples) if vram_samples else None
    vram_delta = (
        peak_vram - baseline_vram
        if peak_vram is not None and baseline_vram is not None
        else None
    )

    payload = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_path": str(gguf_path),
            "model_name": gguf_path.name,
            "model_size_gb": round(gguf_path.stat().st_size / (1024**3), 3),
            "ngl": args.ngl,
            "depths": args.depths,
            "ctk": args.ctk,
            "ctv": args.ctv,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "load_mode": load_mode,
            "extra_args": args.extra_args,
            "driver_version": get_driver_version(),
            "cmd": cmd,
            "elapsed_s": elapsed_s,
        },
        "vram": {
            "baseline_mib": baseline_vram,
            "peak_mib": peak_vram,
            "delta_mib": vram_delta,
            "sample_count": len(vram_samples),
        },
        "results": bench_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Model: `{gguf_path.name}` ({payload['metadata']['model_size_gb']:.2f} GB) | "
        f"ngl={args.ngl} | elapsed={elapsed_s:.1f}s | "
        f"VRAM: baseline={baseline_vram} MiB, peak={peak_vram} MiB (delta={vram_delta} MiB)"
    )
    print(f"Saved: {out_path}\n")
    print("| Test | Depth | Avg tok/s | Stddev | Baseline VRAM | Peak VRAM |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in bench_rows:
        label = format_test_label(row)
        depth = row.get("n_depth", 0)
        avg_ts = float(row.get("avg_ts") or 0.0)
        std_ts = float(row.get("stddev_ts") or 0.0)
        base_str = f"{baseline_vram} MiB" if baseline_vram is not None else "n/a"
        peak_str = f"{peak_vram} MiB" if peak_vram is not None else "n/a"
        print(f"| {label} | {depth} | {avg_ts:.2f} | ± {std_ts:.2f} | {base_str} | {peak_str} |")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
