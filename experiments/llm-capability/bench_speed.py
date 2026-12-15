#!/usr/bin/env python
"""Speed probe through llama-server (llama-bench lacks --moe-cache-mib in b13099).

Per depth: synthetic filler prompt (~depth tokens, generic prose built in code), `reps`
completions of `gen` tokens at temperature 0. Samples VRAM, shared GPU memory and disk
reads once a second. Writes out/speed_<TAG>.json and prints one summary line.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from statistics import mean

import bench_cap
from bench_cap import LLAMA_SERVER, start_server, wait_for_health

OUT_DIR = Path(__file__).resolve().parent / "out"
PORT = 18081
SENTENCES = [
    "The river wound slowly through the valley while the farmers brought in the late harvest.",
    "A small workshop at the edge of town repaired clocks, radios and bicycles for anyone who asked.",
    "Travelers often stopped at the old bridge to rest before climbing the long road to the hills.",
    "In spring the market filled with fresh bread, bundled herbs and baskets of ripe fruit.",
    "The teacher explained how weather patterns form when warm air rises above cooler layers.",
    "Engineers measured the load on each beam and recorded the numbers in a thick paper ledger.",
    "Children chased one another across the square while pigeons scattered over the fountain.",
    "A quiet library on the corner kept maps, journals and letters from several centuries.",
]


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(base: str, text: str) -> int:
    return len(post_json(f"{base}/tokenize", {"content": text}, 120).get("tokens") or [])


def build_filler(base: str, depth: int) -> str:
    """Prose tokenized to ~depth tokens (leaves room for the trailing instruction)."""
    target = max(depth - 40, 1)
    n_sent = max(int(target / 18), 1)
    text = " ".join(SENTENCES[i % len(SENTENCES)] + (f" (note {i // len(SENTENCES)})" if i >= len(SENTENCES) else "")
                    for i in range(n_sent))
    for _ in range(4):  # rescale until within 2% of target
        n = count_tokens(base, text)
        if abs(n - target) <= 0.02 * target:
            break
        n_sent = max(int(n_sent * target / max(n, 1)), 1)
        text = " ".join(SENTENCES[i % len(SENTENCES)] + (f" (note {i // len(SENTENCES)})" if i >= len(SENTENCES) else "")
                        for i in range(n_sent))
    return text


class Sampler:
    """1 Hz sampler: nvidia-smi dedicated MiB, shared/dedicated GPU adapter counters, disk read B/s."""

    def __init__(self) -> None:
        self.samples: list[dict] = []  # {t, smi_mib, shared_mib, disk_bps}
        self._stop = threading.Event()
        self._tp: subprocess.Popen | None = None
        self._tp_cols: list[str] = []
        self._latest_tp: dict = {}
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        counters = [r"\GPU Adapter Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Dedicated Usage",
                    r"\PhysicalDisk(_Total)\Disk Read Bytes/sec"]
        self._tp = subprocess.Popen(["typeperf", *counters, "-si", "1"], stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, text=True)
        for fn in (self._read_typeperf, self._poll_smi):
            th = threading.Thread(target=fn, daemon=True)
            th.start()
            self._threads.append(th)

    def _read_typeperf(self) -> None:
        assert self._tp is not None and self._tp.stdout is not None
        header: list[str] | None = None
        for row in csv.reader(self._tp.stdout):
            if not row:
                continue
            if header is None:
                header = row
                continue
            if len(row) != len(header):
                continue
            d = {}
            for name, val in zip(header[1:], row[1:]):
                try:
                    d[name] = float(val)
                except ValueError:
                    pass
            with self._lock:
                self._latest_tp = {"cols": d, "t": time.time()}

    def _poll_smi(self) -> None:
        while not self._stop.is_set():
            t0 = time.time()
            mib = None
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                mib = float(out[0])
            except Exception:  # noqa: BLE001
                pass
            with self._lock:
                tp = dict(self._latest_tp)
            cols = tp.get("cols", {})
            shared = {k: v for k, v in cols.items() if "Shared Usage" in k}
            dedic = {k: v for k, v in cols.items() if "Dedicated Usage" in k}
            disk = next((v for k, v in cols.items() if "Disk Read Bytes/sec" in k), None)
            # NVIDIA adapter = the one whose dedicated usage is closest to nvidia-smi's figure
            shared_mib = None
            if mib is not None and dedic:
                best = min(dedic, key=lambda k: abs(dedic[k] / 1048576 - mib))
                shared_mib = shared.get(best.replace("Dedicated Usage", "Shared Usage"), 0.0) / 1048576
            self.samples.append({"t": t0, "smi_mib": mib, "shared_mib": shared_mib, "disk_bps": disk})
            self._stop.wait(max(0.0, 1.0 - (time.time() - t0)))

    def stop(self) -> None:
        self._stop.set()
        if self._tp is not None:
            self._tp.kill()  # by PID via Popen
            self._tp.wait(timeout=5)
        for th in self._threads:
            th.join(timeout=5)

    def window(self, t0: float, t1: float) -> dict:
        s = [x for x in self.samples if t0 <= x["t"] <= t1]
        smi = [x["smi_mib"] for x in s if x["smi_mib"] is not None]
        sh = [x["shared_mib"] for x in s if x["shared_mib"] is not None]
        disk = [x["disk_bps"] for x in s if x["disk_bps"] is not None]
        return {
            "peak_vram_mib": max(smi) if smi else None,
            "peak_shared_mib": max(sh) if sh else None,
            "disk_read_mb": (sum(disk) / 1e6) if disk else None,  # ~1 s per sample
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extra-args", default="", help="Extra llama-server flags as one quoted string.")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--depths", default="0,16384")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=900.0, help="Per-request timeout (s).")
    ap.add_argument("--batch", type=int, default=512, help="-b and -ub (default: 512).")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"speed_{args.tag}.json"
    log_path = OUT_DIR / f"speed_{args.tag}_server.log"
    fixed = "-lzm on -ot per_layer_token_embd=CPU --fit off"
    # Same Namespace fields bench_hard passes to start_server (build_server_cmd adds -fa on, -b/-ub from --batch).
    ns = argparse.Namespace(
        server=LLAMA_SERVER, ngl=999, ctx=args.ctx, ctk="q4_0", ctv="q4_0", port=PORT,
        reasoning="off", reasoning_budget=None, load_mode="mmap", np=1, batch=args.batch, device=None,
        extra_args=f"{fixed} {args.extra_args}".strip(),
    )
    cmd = bench_cap.build_server_cmd(ns, Path(args.model))
    result: dict = {"tag": args.tag, "cmd": cmd, "extra_args": args.extra_args, "ctx": args.ctx, "batch": args.batch,
                    "gen": args.gen, "reps": args.reps, "depths": {}, "error": None}
    try:
        smi0 = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        result["start_vram_mib"] = float(smi0)
    except Exception:  # noqa: BLE001
        result["start_vram_mib"] = None

    base = f"http://127.0.0.1:{PORT}"
    sampler = Sampler()
    proc = log_file = None
    rc = 0
    try:
        sampler.start()
        proc, log_file = start_server(ns, Path(args.model), log_path)
        t_load = time.time()
        while True:  # health with early exit detection
            if proc.poll() is not None:
                raise RuntimeError(f"server exited during startup, code {proc.returncode}")
            try:
                wait_for_health(base, timeout_s=5.0)
                break
            except TimeoutError:
                if time.time() - t_load > 900:
                    raise
        result["load_s"] = round(time.time() - t_load, 1)
        result["load_peak"] = sampler.window(t_load, time.time())
        for depth in [int(x) for x in args.depths.split(",") if x.strip()]:
            if depth == 0:
                prompt = "Write a very long, detailed essay about the history of bridges, covering many eras and regions."
            else:
                prompt = build_filler(base, depth) + "\n\nWrite a very long, detailed essay continuing the themes above."
            n_prompt = count_tokens(base, prompt)
            reps = []
            t_phase0 = time.time()
            for _ in range(args.reps):
                r = post_json(f"{base}/completion", {
                    "prompt": prompt, "n_predict": args.gen, "temperature": 0, "cache_prompt": False,
                    "ignore_eos": True, "stream": False}, args.timeout)
                tm = r.get("timings", {})
                reps.append({
                    "prompt_n": tm.get("prompt_n"), "pp": tm.get("prompt_per_second"),
                    "tg": tm.get("predicted_per_second"), "predicted_n": tm.get("predicted_n"),
                    "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                })
            t_phase1 = time.time()
            used = reps[1:] if len(reps) >= 2 else reps
            win = sampler.window(t_phase0, t_phase1)
            gen_total = sum(x["predicted_n"] or 0 for x in reps)
            acc = [x["draft_n_accepted"] / x["draft_n"] for x in used if x["draft_n"]]
            result["depths"][str(depth)] = {
                "prompt_tokens": n_prompt, "reps": reps,
                "pp_mean": mean(x["pp"] for x in used if x["pp"] is not None) if any(x["pp"] for x in used) else None,
                "tg_mean": mean(x["tg"] for x in used if x["tg"] is not None) if any(x["tg"] for x in used) else None,
                "draft_accept_mean": mean(acc) if acc else None,
                "phase_wall_s": round(t_phase1 - t_phase0, 1), "generated_tokens": gen_total,
                **win,
                "mb_per_100tok": (win["disk_read_mb"] / gen_total * 100) if win["disk_read_mb"] is not None and gen_total else None,
            }
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        rc = 1
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            result["server_exit"] = proc.returncode
        if log_file is not None:
            log_file.close()
        sampler.stop()
    allw = sampler.window(0, time.time() + 1)
    result["peak_vram_mib"] = allw["peak_vram_mib"]
    result["peak_shared_mib"] = allw["peak_shared_mib"]
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    d0, d16 = result["depths"].get("0", {}), result["depths"].get("16384", {})
    f = lambda v: "n/a" if v is None else f"{v:.1f}"  # noqa: E731
    mbs = [d["mb_per_100tok"] for d in result["depths"].values() if d.get("mb_per_100tok") is not None]
    print(f"{args.tag} tg@0={f(d0.get('tg_mean'))} tg@16K={f(d16.get('tg_mean'))} pp@16K={f(d16.get('pp_mean'))} "
          f"peakVRAM={f(result['peak_vram_mib'])}MiB peakShared={f(result['peak_shared_mib'])}MiB "
          f"MB/100tok={f(max(mbs) if mbs else None)} error={result['error']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
