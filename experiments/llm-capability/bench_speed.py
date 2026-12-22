#!/usr/bin/env python
"""Speed probe through llama-server (llama-bench lacks --moe-cache-mib in b13099).

Per depth: realistic chat prompt (~depth tokens, filler + technical prompt), `reps`
completions of `gen` tokens at temperature 0 via /v1/chat/completions. Samples VRAM,
shared GPU memory and disk reads (~1 Hz, integrated by actual dt). Writes
out/speed_<TAG>.json and prints one summary line.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from statistics import mean

import bench_cap
from bench_cap import LLAMA_SERVER, get_driver_version, start_server, wait_for_health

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
DEPTH0_PROMPTS = [
    (
        "Explain how a thread-safe LRU cache with TTL expiration works in Python, "
        "then provide a complete implementation using only the standard library and "
        "walk through its time complexity, concurrency guarantees, and edge cases."
    ),
    (
        "Design a bounded lock-free or coarse-locked ring buffer in Python for telemetry batching, "
        "show how backpressure and drop-oldest policies differ, and implement both policies cleanly."
    ),
    (
        "Walk through implementing a token-bucket rate limiter with monotonic clock refill and "
        "per-tenant quotas, covering burst handling, clock drift safety, and unit tests."
    ),
    (
        "Describe how write-ahead logging and segment compaction work in an append-only key-value store, "
        "then write a minimal crash-safe Python prototype with checksum verification."
    ),
]
TRAIL_INSTRUCTIONS = [
    (
        "\n\nBased on the notes above, provide a detailed technical summary covering "
        "the key themes, operational trade-offs, and concrete examples across four sections."
    ),
    (
        "\n\nSynthesize the log entries above into an operational risk assessment, highlighting "
        "failure modes, bottleneck indicators, and recommended mitigations."
    ),
    (
        "\n\nUsing only facts present in the text above, extract a structured timeline of events, "
        "key actors, and measurable capacity constraints."
    ),
    (
        "\n\nSummarize the patterns across the passages above and contrast short-term symptoms "
        "against long-term maintenance priorities in three concise sections."
    ),
]
_UNSET = object()


def resolve_nvidia_luid() -> str | None:
    """Resolve the NVIDIA dGPU WDDM LUID string via DXGI on Windows, or None."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes.wintypes as w

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", w.DWORD), ("Data2", w.WORD), ("Data3", w.WORD), ("Data4", w.BYTE * 8)]

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", w.DWORD), ("HighPart", w.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", w.WCHAR * 128),
                ("VendorId", w.UINT), ("DeviceId", w.UINT), ("SubSysId", w.UINT), ("Revision", w.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID), ("Flags", w.UINT),
            ]

        dxgi = ctypes.WinDLL("dxgi")
        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (w.BYTE * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        fac = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(fac)) != 0 or not fac.value:
            return None
        vt = ctypes.cast(fac, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        enum_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, w.UINT, ctypes.POINTER(ctypes.c_void_p))(vt[12])
        fac_rel = ctypes.WINFUNCTYPE(w.ULONG, ctypes.c_void_p)(vt[2])
        try:
            best_vram = -1
            best_luid: str | None = None
            idx = 0
            while True:
                ad = ctypes.c_void_p()
                if enum_fn(fac, idx, ctypes.byref(ad)) != 0 or not ad.value:
                    break
                avt = ctypes.cast(ad, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                desc_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(avt[10])
                ad_rel = ctypes.WINFUNCTYPE(w.ULONG, ctypes.c_void_p)(avt[2])
                try:
                    desc = DXGI_ADAPTER_DESC1()
                    if (
                        desc_fn(ad, ctypes.byref(desc)) == 0
                        and desc.VendorId == 0x10DE
                        and not (desc.Flags & 2)  # skip DXGI_ADAPTER_FLAG_SOFTWARE
                        and desc.DedicatedVideoMemory > best_vram
                    ):
                        best_vram = desc.DedicatedVideoMemory
                        best_luid = f"luid_0x{desc.AdapterLuid.HighPart & 0xFFFFFFFF:08X}_0x{desc.AdapterLuid.LowPart:08X}"
                finally:
                    ad_rel(ad)
                idx += 1
            return best_luid
        finally:
            fac_rel(fac)
    except Exception:  # noqa: BLE001
        return None
    return None


def get_avail_ram_mb() -> float | None:
    """Return available physical RAM in MiB via GlobalMemoryStatusEx, or None."""
    if sys.platform != "win32":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return round(mem.ullAvailPhys / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001
        return None
    return None


def _parse_typeperf_ts(raw: str) -> float:
    """Parse typeperf CSV timestamp (%m/%d/%Y %H:%M:%S.%f) with fallback to time.time()."""
    try:
        return datetime.strptime(raw.strip(), "%m/%d/%Y %H:%M:%S.%f").timestamp()
    except Exception:  # noqa: BLE001
        return time.time()


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(base: str, text: str) -> int:
    return len(post_json(f"{base}/tokenize", {"content": text}, 120).get("tokens") or [])


def build_filler(base: str, depth: int, offset: int = 0) -> str:
    """Prose tokenized to ~depth tokens (leaves room for the trailing instruction)."""
    target = max(depth - 40, 1)
    n_sent = max(int(target / 18), 1)

    def _compose(count: int) -> str:
        return " ".join(
            SENTENCES[(i + offset) % len(SENTENCES)] + (f" (note {i // len(SENTENCES)})" if i >= len(SENTENCES) else "")
            for i in range(count)
        )

    text = _compose(n_sent)
    for _ in range(4):  # rescale until within 2% of target
        n = count_tokens(base, text)
        if n <= 0 or abs(n - target) <= 0.02 * target:
            break
        n_sent = max(int(n_sent * target / n), 1)
        text = _compose(n_sent)
    return text


class Sampler:
    """1 Hz sampler: nvidia-smi dedicated MiB, shared/dedicated GPU adapter counters, disk read B/s, avail RAM."""

    def __init__(self, nvidia_luid: str | None | object = _UNSET) -> None:
        self.samples: list[dict] = []  # {t, tp_t, smi_mib, shared_mib, disk_bps, avail_ram_mb}
        self._stop = threading.Event()
        self._tp: subprocess.Popen | None = None
        self._tp_cols: list[str] = []
        self._latest_tp: dict = {}
        self._tp_samples: list[dict] = []
        self._seen_tp_t: set[float] = set()
        self._last_read_tp_t: float = 0.0
        self._nvidia_luid: str | None = resolve_nvidia_luid() if nvidia_luid is _UNSET else nvidia_luid  # type: ignore[assignment]
        self._locked_dedic_key: str | None = None
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        counters = [
            r"\GPU Adapter Memory(*)\Shared Usage",
            r"\GPU Adapter Memory(*)\Dedicated Usage",
            r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
            r"\Memory\Available MBytes",
        ]
        self._tp = subprocess.Popen(["typeperf", *counters, "-si", "1"], stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, text=True)
        for fn in (self._read_typeperf, self._poll_smi):
            th = threading.Thread(target=fn, daemon=True)
            th.start()
            self._threads.append(th)

    def _ingest_tp_locked(self, tp_t: float | None, disk_bps: float | None, avail_ram_mb: float | None) -> None:
        if tp_t is not None and tp_t not in self._seen_tp_t:
            self._seen_tp_t.add(tp_t)
            self._tp_samples.append({"t": tp_t, "disk_bps": disk_bps, "avail_ram_mb": avail_ram_mb})

    def _match_shared_mib(self, mib: float | None, cols: dict[str, float]) -> float | None:
        shared = {k: v for k, v in cols.items() if "Shared Usage" in k}
        dedic = {k: v for k, v in cols.items() if "Dedicated Usage" in k}

        def _shared_mib(dedic_key: str) -> float | None:
            val = shared.get(dedic_key.replace("Dedicated Usage", "Shared Usage"))
            return (val / 1048576) if val is not None else None

        if self._locked_dedic_key is not None:
            return _shared_mib(self._locked_dedic_key) if (dedic or shared) else None
        if not dedic:
            return None
        if self._nvidia_luid:
            needle = self._nvidia_luid.lower()
            for key in dedic:
                if needle in key.lower():
                    self._locked_dedic_key = key
                    return _shared_mib(key)
        # Only infer by proximity once model VRAM is loaded (>1500 MiB) so idle dGPU never matches iGPU.
        if mib is not None and mib > 1500.0:
            best = min(dedic, key=lambda k: abs(dedic[k] / 1048576 - mib))
            self._locked_dedic_key = best
            return _shared_mib(best)
        return None

    def _record_sample(self, mib: float | None, tp: dict, t_sample: float) -> dict:
        cols = tp.get("cols", {})
        tp_t = tp.get("t")
        disk = next((v for k, v in cols.items() if "Disk Read Bytes/sec" in k), None)
        avail_ram = next((v for k, v in cols.items() if "Available MBytes" in k), None)
        with self._lock:
            shared_mib = self._match_shared_mib(mib, cols)
            self._ingest_tp_locked(tp_t, disk, avail_ram)
            sample = {
                "t": t_sample,
                "tp_t": tp_t,
                "smi_mib": mib,
                "shared_mib": shared_mib,
                "disk_bps": disk,
                "avail_ram_mb": avail_ram,
            }
            self.samples.append(sample)
        return sample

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
            t_tp = _parse_typeperf_ts(row[0])
            disk = next((v for k, v in d.items() if "Disk Read Bytes/sec" in k), None)
            avail_ram = next((v for k, v in d.items() if "Available MBytes" in k), None)
            with self._lock:
                if t_tp <= self._last_read_tp_t:
                    t_tp = self._last_read_tp_t + 1e-6
                self._last_read_tp_t = t_tp
                self._latest_tp = {"cols": d, "t": t_tp}
                self._ingest_tp_locked(t_tp, disk, avail_ram)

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
            self._record_sample(mib, tp, time.time())
            self._stop.wait(max(0.0, 1.0 - (time.time() - t0)))

    def stop(self) -> None:
        self._stop.set()
        if self._tp is not None:
            if self._tp.poll() is None:
                self._tp.kill()  # by PID via Popen
            self._tp.wait(timeout=5)
        for th in self._threads:
            th.join(timeout=5)

    def window(self, t0: float, t1: float) -> dict:
        with self._lock:
            ordered = sorted(self.samples, key=lambda x: x["t"])
            tp_ordered = sorted(self._tp_samples, key=lambda x: x["t"])
        if not tp_ordered and ordered:
            seen_t: set[float] = set()
            for x in ordered:
                tp_t = x.get("tp_t") if x.get("tp_t") is not None else x["t"]
                if tp_t not in seen_t:
                    seen_t.add(tp_t)
                    tp_ordered.append({
                        "t": tp_t,
                        "disk_bps": x.get("disk_bps"),
                        "avail_ram_mb": x.get("avail_ram_mb"),
                    })
            tp_ordered.sort(key=lambda x: x["t"])

        s = [x for x in ordered if t0 <= x["t"] <= t1]
        tp_win = [x for x in tp_ordered if t0 <= x["t"] <= t1]
        smi = [x["smi_mib"] for x in s if x["smi_mib"] is not None]
        sh = [x["shared_mib"] for x in s if x["shared_mib"] is not None]
        ram = [x["avail_ram_mb"] for x in tp_win if x.get("avail_ram_mb") is not None]

        total_bytes = 0.0
        has_disk = False
        for prev, cur in zip(tp_ordered, tp_ordered[1:]):
            overlap = min(cur["t"], t1) - max(prev["t"], t0)
            if overlap > 0 and cur.get("disk_bps") is not None:
                total_bytes += cur["disk_bps"] * overlap
                has_disk = True

        return {
            "peak_vram_mib": max(smi) if smi else None,
            "peak_shared_mib": max(sh) if sh else None,
            "min_avail_ram_mb": min(ram) if ram else None,
            "disk_read_mb": (total_bytes / 1e6) if has_disk else None,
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
    ap.add_argument("--batch", type=int, default=512, help="Logical batch size -b (default: 512).")
    ap.add_argument("--ubatch", type=int, default=None, help="Physical micro-batch size -ub (default: same as --batch).")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"speed_{args.tag}.json"
    log_path = OUT_DIR / f"speed_{args.tag}_server.log"
    fixed = "-lzm on -ot per_layer_token_embd=CPU --fit off"
    ubatch = args.ubatch if args.ubatch is not None else args.batch
    # Same Namespace fields bench_hard passes to start_server (build_server_cmd adds -fa on, -b, and -ub).
    ns = argparse.Namespace(
        server=LLAMA_SERVER, ngl=999, ctx=args.ctx, ctk="q4_0", ctv="q4_0", port=PORT,
        reasoning="off", reasoning_budget=None, load_mode="mmap", np=1, batch=args.batch, ubatch=ubatch,
        device=None, extra_args=f"{fixed} {args.extra_args}".strip(),
    )
    model_path = Path(args.model).resolve()
    cmd = bench_cap.build_server_cmd(ns, Path(args.model))
    result: dict = {"tag": args.tag, "model_path": str(model_path), "cmd": cmd, "extra_args": args.extra_args,
                    "ctx": args.ctx, "batch": args.batch, "ubatch": ubatch, "gen": args.gen, "reps": args.reps,
                    "driver_version": get_driver_version(), "start_avail_ram_mb": get_avail_ram_mb(),
                    "depths": {}, "error": None}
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
                prompts = [DEPTH0_PROMPTS[idx % len(DEPTH0_PROMPTS)] for idx in range(args.reps)]
            else:
                prompts = [
                    build_filler(base, depth, offset=idx) + TRAIL_INSTRUCTIONS[idx % len(TRAIL_INSTRUCTIONS)]
                    for idx in range(args.reps)
                ]
            n_prompt = count_tokens(base, prompts[0]) if prompts else 0
            reps = []
            rep_windows = []
            t_phase0 = time.time()
            t_warm_end = t_phase0
            for idx in range(args.reps):
                prompt = prompts[idx]
                t_req0 = time.time()
                r = post_json(f"{base}/v1/chat/completions", {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": args.gen,
                    "temperature": 0,
                    "cache_prompt": False,
                    "stream": False,
                }, args.timeout)
                t_req1 = time.time()
                tm = r.get("timings", {})
                usage = r.get("usage", {})
                prompt_ms = tm.get("prompt_ms")
                predicted_ms = tm.get("predicted_ms")
                if prompt_ms is not None and predicted_ms is not None and (prompt_ms + predicted_ms) > 0:
                    t_prefill_end = t_req0 + (t_req1 - t_req0) * (prompt_ms / (prompt_ms + predicted_ms))
                else:
                    t_prefill_end = None
                reps.append({
                    "prompt_n": tm.get("prompt_n") or usage.get("prompt_tokens"),
                    "pp": tm.get("prompt_per_second"),
                    "tg": tm.get("predicted_per_second"),
                    "predicted_n": tm.get("predicted_n") or usage.get("completion_tokens"),
                    "prompt_ms": prompt_ms,
                    "predicted_ms": predicted_ms,
                    "draft_n": tm.get("draft_n"),
                    "draft_n_accepted": tm.get("draft_n_accepted"),
                })
                rep_windows.append((t_req0, t_prefill_end, t_req1))
                if idx == 0 and args.reps >= 2:
                    t_warm_end = t_req1
            t_phase1 = time.time()
            used_slice = slice(1, None) if len(reps) >= 2 else slice(0, None)
            used = reps[used_slice]
            used_wins = rep_windows[used_slice]
            peak_win = sampler.window(t_warm_end, t_phase1)
            prefill_vals = [
                v for t0, tp, _ in used_wins if tp is not None
                if (v := sampler.window(t0, tp)["disk_read_mb"]) is not None
            ]
            decode_vals = [
                v for _, tp, t1 in used_wins if tp is not None
                if (v := sampler.window(tp, t1)["disk_read_mb"]) is not None
            ]
            prefill_read_mb = sum(prefill_vals) if prefill_vals else None
            decode_read_mb = sum(decode_vals) if decode_vals else None
            used_gen_total = sum(x["predicted_n"] or 0 for x in used)
            used_prompt_total = sum(x["prompt_n"] or 0 for x in used)
            decode_mb_per_100tok = (decode_read_mb / used_gen_total * 100) if decode_read_mb is not None and used_gen_total else None
            prefill_mb_per_100tok = (prefill_read_mb / used_prompt_total * 100) if prefill_read_mb is not None and used_prompt_total else None
            disk_read_mb = peak_win["disk_read_mb"]
            mb_per_100tok = (
                decode_mb_per_100tok if decode_mb_per_100tok is not None
                else (disk_read_mb / used_gen_total * 100 if disk_read_mb is not None and used_gen_total else None)
            )
            acc = [x["draft_n_accepted"] / x["draft_n"] for x in used if x["draft_n"]]
            result["depths"][str(depth)] = {
                "prompt_tokens": (reps[0].get("prompt_n") if reps and reps[0].get("prompt_n") is not None else n_prompt),
                "raw_prompt_tokens": n_prompt,
                "reps": reps,
                "pp_mean": mean(x["pp"] for x in used if x["pp"] is not None) if any(x["pp"] is not None for x in used) else None,
                "tg_mean": mean(x["tg"] for x in used if x["tg"] is not None) if any(x["tg"] is not None for x in used) else None,
                "draft_accept_mean": mean(acc) if acc else None,
                "phase_wall_s": round(t_phase1 - t_phase0, 1),
                "generated_tokens": used_gen_total,
                "peak_vram_mib": peak_win["peak_vram_mib"],
                "peak_shared_mib": peak_win["peak_shared_mib"],
                "min_avail_ram_mb": peak_win["min_avail_ram_mb"],
                "disk_read_mb": disk_read_mb,
                "prefill_read_mb": prefill_read_mb,
                "decode_read_mb": decode_read_mb,
                "prefill_mb_per_100tok": prefill_mb_per_100tok,
                "decode_mb_per_100tok": decode_mb_per_100tok,
                "mb_per_100tok": mb_per_100tok,
            }
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        rc = 1
    finally:
        sampler.stop()
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                result["server_terminated"] = True
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            else:
                result["server_terminated"] = False
            result["server_exit"] = proc.returncode
        if log_file is not None:
            log_file.close()
    allw = sampler.window(0, time.time() + 1)
    result["peak_vram_mib"] = allw["peak_vram_mib"]
    result["peak_shared_mib"] = allw["peak_shared_mib"]
    result["min_avail_ram_mb"] = allw["min_avail_ram_mb"]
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
