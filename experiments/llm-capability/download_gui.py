"""Standalone Tkinter download manager for GGUF models using aria2c + SHA-256 verification."""

from __future__ import annotations

import ctypes
import hashlib
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import scrolledtext, ttk


REPO_ROOT = Path(__file__).resolve().parents[2]
DEST_DIR = REPO_ROOT / "models" / "gguf"

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

PROGRESS_PCT_RE = re.compile(r"\((\d+(?:\.\d+)?)%\)")
PROGRESS_BYTES_RE = re.compile(r"(\d+(?:\.\d+)?(?:[KMGT]i?B|B))/(\d+(?:\.\d+)?(?:[KMGT]i?B|B))")
PROGRESS_DL_RE = re.compile(r"DL:([^\s\]]+)")
PROGRESS_ETA_RE = re.compile(r"ETA:([^\s\]]+)")


@dataclass(frozen=True)
class ModelEntry:
    name: str
    url: str
    size_bytes: int
    sha256: str
    default_selected: bool
    note: str


MODELS: list[ModelEntry] = [
    ModelEntry(
        name="Qwen3.5-9B-UD-Q4_K_XL.gguf",
        url="https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-UD-Q4_K_XL.gguf",
        size_bytes=5966095584,
        sha256="6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293",
        default_selected=True,
        note="5.56 GB — 8 GB VRAM sweet spot (coding, tools, Thai)",
    ),
    ModelEntry(
        name="gemma-4-12b-it-IQ4_XS.gguf",
        url="https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/main/gemma-4-12b-it-IQ4_XS.gguf",
        size_bytes=6375734080,
        sha256="b0037d0e0de0290177045ca214b2a0fb1079d18bde57842b3ca32f5b0cd76774",
        default_selected=True,
        note="5.94 GB — 12B push to 8 GB VRAM ceiling",
    ),
    ModelEntry(
        name="Qwen3-14B-Q3_K_M.gguf",
        url="https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q3_K_M.gguf",
        size_bytes=7321313664,
        sha256="9694f1db203d5a18bea6f19a36be01b2d2c79bf9b7f8df553a4cc5cff870b47e",
        default_selected=False,
        note="6.82 GB — optional CPU-offload cliff test",
    ),
]


def find_aria2c() -> str | None:
    """Locate aria2c.exe on PATH or in WinGet installation folders."""
    on_path = shutil.which("aria2c")
    if on_path:
        return on_path

    local_app_data = Path(os.environ.get("LOCALAPPDATA", ""))
    if not str(local_app_data):
        return None

    winget_link = local_app_data / "Microsoft" / "WinGet" / "Links" / "aria2c.exe"
    if winget_link.is_file():
        return str(winget_link)

    packages_dir = local_app_data / "Microsoft" / "WinGet" / "Packages"
    if packages_dir.is_dir():
        for pkg in packages_dir.glob("aria2.aria2*"):
            for exe in pkg.rglob("aria2c.exe"):
                if exe.is_file():
                    return str(exe)

    return None


def set_keep_awake(enabled: bool) -> None:
    """Prevent or allow Windows idle system sleep while downloading."""
    if sys.platform != "win32":
        return
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if enabled else ES_CONTINUOUS
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def format_gb(size_bytes: int) -> str:
    return f"{size_bytes / (1024**3):.2f} GB"


def compute_sha256(path: Path, cancel_check=None) -> str | None:
    """Compute SHA-256 of a file in 4 MiB chunks; returns None if cancelled."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            if cancel_check and cancel_check():
                return None
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class DownloadGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("local-llm GGUF Downloader (aria2c + SHA-256)")
        self.root.geometry("820x560")
        self.root.minsize(720, 480)

        DEST_DIR.mkdir(parents=True, exist_ok=True)
        self.aria2c_path = find_aria2c()

        self.msg_queue: queue.Queue[tuple] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.current_proc: subprocess.Popen | None = None
        self.pause_event = threading.Event()
        self.close_event = threading.Event()
        self.is_running = False

        self.selected_vars: dict[str, tk.BooleanVar] = {}
        self.status_vars: dict[str, tk.StringVar] = {}
        self.verified_cache: set[str] = set()

        self.keep_awake_var = tk.BooleanVar(value=True)
        self.progress_var = tk.DoubleVar(value=0.0)
        self.stats_var = tk.StringVar(value="Idle. Select models and click Start / Resume.")

        self._build_ui()
        self._refresh_statuses()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_queue)

        if self.aria2c_path:
            self._append_log(f"Using aria2c: {self.aria2c_path}")
        else:
            self._append_log("WARNING: aria2c.exe not found. Install via: winget install aria2.aria2")

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 6}

        header = ttk.Frame(self.root)
        header.pack(fill="x", **pad)
        ttk.Label(header, text=f"Destination: {DEST_DIR}", font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Checkbutton(
            header,
            text="Keep laptop awake while downloading",
            variable=self.keep_awake_var,
            command=self._on_keep_awake_toggle,
        ).pack(side="right")

        list_frame = ttk.LabelFrame(self.root, text="Models")
        list_frame.pack(fill="x", **pad)

        for idx, model in enumerate(MODELS):
            var = tk.BooleanVar(value=model.default_selected)
            status = tk.StringVar(value="Checking...")
            self.selected_vars[model.name] = var
            self.status_vars[model.name] = status

            row = ttk.Frame(list_frame)
            row.pack(fill="x", padx=8, pady=4)
            ttk.Checkbutton(row, variable=var).pack(side="left")
            ttk.Label(row, text=model.name, width=30, font=("Consolas", 9, "bold")).pack(side="left", padx=(4, 8))
            ttk.Label(row, text=format_gb(model.size_bytes), width=9).pack(side="left")
            ttk.Label(row, text=model.note, foreground="#555").pack(side="left", padx=(4, 8))
            ttk.Label(row, textvariable=status, width=22, anchor="e", font=("Segoe UI", 9, "bold")).pack(side="right")

            if idx < len(MODELS) - 1:
                ttk.Separator(list_frame, orient="horizontal").pack(fill="x", padx=8)

        prog_frame = ttk.LabelFrame(self.root, text="Current Transfer")
        prog_frame.pack(fill="x", **pad)
        ttk.Label(prog_frame, textvariable=self.stats_var, font=("Consolas", 9)).pack(fill="x", padx=8, pady=(6, 2))
        ttk.Progressbar(prog_frame, variable=self.progress_var, maximum=100.0).pack(fill="x", padx=8, pady=(2, 8))

        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", **pad)
        self.start_btn = ttk.Button(btn_frame, text="Start / Resume", command=self.start_downloads)
        self.start_btn.pack(side="left", padx=(0, 6))
        self.pause_btn = ttk.Button(btn_frame, text="Pause", command=self.pause_downloads, state="disabled")
        self.pause_btn.pack(side="left", padx=(0, 6))
        self.verify_btn = ttk.Button(btn_frame, text="Verify SHA-256", command=self.verify_all)
        self.verify_btn.pack(side="left", padx=(0, 6))
        ttk.Button(btn_frame, text="Open Folder", command=self.open_folder).pack(side="right")

        log_frame = ttk.LabelFrame(self.root, text="Log")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_box = scrolledtext.ScrolledText(log_frame, height=12, font=("Consolas", 8.5), state="disabled")
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

    def _append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"[{ts}] {line}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _compute_initial_status(self, model: ModelEntry) -> str:
        dest = DEST_DIR / model.name
        aria_meta = DEST_DIR / f"{model.name}.aria2"
        if not dest.exists():
            return "Not downloaded"
        size = dest.stat().st_size
        if not aria_meta.exists() and size == model.size_bytes:
            return "Verified ✓" if model.name in self.verified_cache else "Downloaded (unverified)"
        pct = min(99.9, (size / model.size_bytes) * 100.0) if model.size_bytes else 0.0
        return f"Partial ({pct:.1f}%)"

    def _refresh_statuses(self) -> None:
        for m in MODELS:
            self.status_vars[m.name].set(self._compute_initial_status(m))

    def _set_controls(self, running: bool) -> None:
        self.is_running = running
        self.start_btn.configure(state="disabled" if running else "normal")
        self.verify_btn.configure(state="disabled" if running else "normal")
        self.pause_btn.configure(state="normal" if running else "disabled")
        set_keep_awake(running and self.keep_awake_var.get())

    def _on_keep_awake_toggle(self) -> None:
        if self.is_running:
            set_keep_awake(self.keep_awake_var.get())

    def open_folder(self) -> None:
        DEST_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(DEST_DIR))

    def start_downloads(self) -> None:
        if self.is_running:
            return
        self.aria2c_path = self.aria2c_path or find_aria2c()
        if not self.aria2c_path:
            self._append_log("ERROR: aria2c.exe not found. Run: winget install aria2.aria2")
            return

        targets = [m for m in MODELS if self.selected_vars[m.name].get()]
        if not targets:
            self._append_log("No models selected.")
            return

        self.pause_event.clear()
        self._set_controls(True)
        self.worker_thread = threading.Thread(target=self._download_worker, args=(targets,), daemon=True)
        self.worker_thread.start()

    def pause_downloads(self) -> None:
        if not self.is_running:
            return
        self.pause_event.set()
        self._append_log("Pausing download (saving .aria2 resume state)...")
        proc = self.current_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def verify_all(self) -> None:
        if self.is_running:
            return
        targets = [m for m in MODELS if self.selected_vars[m.name].get() and (DEST_DIR / m.name).is_file()]
        if not targets:
            self._append_log("No downloaded selected files to verify.")
            return
        self.pause_event.clear()
        self._set_controls(True)
        self.worker_thread = threading.Thread(target=self._verify_worker, args=(targets,), daemon=True)
        self.worker_thread.start()

    def _verify_worker(self, targets: list[ModelEntry]) -> None:
        try:
            for model in targets:
                if self.pause_event.is_set() or self.close_event.is_set():
                    break
                dest = DEST_DIR / model.name
                aria_meta = DEST_DIR / f"{model.name}.aria2"
                if aria_meta.exists() or dest.stat().st_size != model.size_bytes:
                    self.msg_queue.put(("status", model.name, self._compute_initial_status(model)))
                    self.msg_queue.put(("log", f"{model.name}: incomplete file, skipping SHA-256."))
                    continue
                self.msg_queue.put(("status", model.name, "Verifying SHA-256..."))
                self.msg_queue.put(("stats", f"Verifying SHA-256: {model.name}...", 0.0))
                digest = compute_sha256(dest, lambda: self.pause_event.is_set() or self.close_event.is_set())
                if digest is None:
                    self.msg_queue.put(("status", model.name, "Downloaded (unverified)"))
                    break
                if digest.lower() == model.sha256.lower():
                    self.verified_cache.add(model.name)
                    self.msg_queue.put(("status", model.name, "Verified ✓"))
                    self.msg_queue.put(("log", f"SHA-256 OK: {model.name}"))
                else:
                    self.msg_queue.put(("status", model.name, "Corrupt ✗"))
                    self.msg_queue.put(("log", f"SHA-256 MISMATCH for {model.name}: got {digest}, expected {model.sha256}"))
        finally:
            self.msg_queue.put(("done", "Verification finished." if not self.pause_event.is_set() else "Paused."))

    def _download_worker(self, targets: list[ModelEntry]) -> None:
        try:
            for model in targets:
                if self.pause_event.is_set() or self.close_event.is_set():
                    break

                dest = DEST_DIR / model.name
                aria_meta = DEST_DIR / f"{model.name}.aria2"

                if dest.is_file() and not aria_meta.exists() and dest.stat().st_size == model.size_bytes:
                    if model.name in self.verified_cache:
                        self.msg_queue.put(("status", model.name, "Verified ✓"))
                        continue
                    self.msg_queue.put(("status", model.name, "Verifying SHA-256..."))
                    self.msg_queue.put(("stats", f"Verifying existing {model.name}...", 100.0))
                    digest = compute_sha256(dest, lambda: self.pause_event.is_set() or self.close_event.is_set())
                    if digest and digest.lower() == model.sha256.lower():
                        self.verified_cache.add(model.name)
                        self.msg_queue.put(("status", model.name, "Verified ✓"))
                        self.msg_queue.put(("log", f"Already present & verified: {model.name}"))
                        continue
                    elif digest is None:
                        self.msg_queue.put(("status", model.name, "Paused"))
                        break
                    else:
                        self.msg_queue.put(("status", model.name, "Corrupt ✗"))
                        self.msg_queue.put(("log", f"Existing {model.name} failed SHA-256; delete it to re-download."))
                        continue

                self.msg_queue.put(("status", model.name, "Downloading"))
                self.msg_queue.put(("stats", f"Starting {model.name}...", 0.0))
                self.msg_queue.put(("log", f"Downloading {model.name} ({format_gb(model.size_bytes)})..."))

                cmd = [
                    self.aria2c_path,
                    f"--dir={DEST_DIR}",
                    f"--out={model.name}",
                    "-x", "4",
                    "-s", "4",
                    "-k", "4M",
                    "--continue=true",
                    "--file-allocation=none",
                    "--max-tries=0",
                    "--retry-wait=5",
                    "--connect-timeout=30",
                    "--timeout=60",
                    f"--checksum=sha-256={model.sha256}",
                    "--check-integrity=true",
                    "--summary-interval=1",
                    "--console-log-level=notice",
                    "--show-console-readout=true",
                    "--enable-color=false",
                    model.url,
                ]

                creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                    creationflags=creation_flags,
                )
                self.current_proc = proc

                buf = bytearray()
                assert proc.stdout is not None
                while True:
                    ch = proc.stdout.read(1)
                    if not ch:
                        if buf:
                            self._handle_aria_line(model, buf.decode("utf-8", errors="replace").strip())
                            buf.clear()
                        break
                    if ch in (b"\r", b"\n"):
                        if buf:
                            self._handle_aria_line(model, buf.decode("utf-8", errors="replace").strip())
                            buf.clear()
                    else:
                        buf.extend(ch)

                rc = proc.wait()
                self.current_proc = None

                if self.pause_event.is_set() or self.close_event.is_set():
                    self.msg_queue.put(("status", model.name, "Paused"))
                    self.msg_queue.put(("log", f"Paused {model.name}."))
                    break

                if rc == 0 and dest.is_file() and dest.stat().st_size == model.size_bytes:
                    self.msg_queue.put(("status", model.name, "Verifying SHA-256..."))
                    self.msg_queue.put(("stats", f"Verifying SHA-256: {model.name}...", 100.0))
                    digest = compute_sha256(dest, lambda: self.pause_event.is_set() or self.close_event.is_set())
                    if digest and digest.lower() == model.sha256.lower():
                        self.verified_cache.add(model.name)
                        self.msg_queue.put(("status", model.name, "Verified ✓"))
                        self.msg_queue.put(("log", f"Completed & SHA-256 verified: {model.name}"))
                    else:
                        self.msg_queue.put(("status", model.name, "Corrupt ✗"))
                        self.msg_queue.put(("log", f"SHA-256 mismatch after download for {model.name}!"))
                else:
                    self.msg_queue.put(("status", model.name, "Error"))
                    self.msg_queue.put(("log", f"aria2c exited with code {rc} for {model.name}."))
                    break
        finally:
            self.current_proc = None
            status_msg = "Paused." if self.pause_event.is_set() else "Queue finished."
            self.msg_queue.put(("done", status_msg))

    def _handle_aria_line(self, model: ModelEntry, line: str) -> None:
        if not line:
            return
        if line.startswith("[#"):
            pct_m = PROGRESS_PCT_RE.search(line)
            bytes_m = PROGRESS_BYTES_RE.search(line)
            dl_m = PROGRESS_DL_RE.search(line)
            eta_m = PROGRESS_ETA_RE.search(line)

            pct = float(pct_m.group(1)) if pct_m else 0.0
            size_part = f"{bytes_m.group(1)} / {bytes_m.group(2)}" if bytes_m else ""
            dl_part = f" | {dl_m.group(1)}/s" if dl_m else ""
            eta_part = f" | ETA {eta_m.group(1)}" if eta_m else ""
            self.msg_queue.put(("stats", f"{model.name}: {pct:.1f}% ({size_part}){dl_part}{eta_part}", pct))
        elif "Checksum" in line or "ERROR" in line or "Download complete" in line or "Verification" in line:
            self.msg_queue.put(("log", line))

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self.msg_queue.get_nowait()
                kind = item[0]
                if kind == "status":
                    _, name, text = item
                    if name in self.status_vars:
                        self.status_vars[name].set(text)
                elif kind == "stats":
                    _, text, pct = item
                    self.stats_var.set(text)
                    self.progress_var.set(pct)
                elif kind == "log":
                    _, text = item
                    self._append_log(text)
                elif kind == "done":
                    _, text = item
                    self.stats_var.set(text)
                    self._set_controls(False)
                    if self.pause_event.is_set():
                        self._refresh_statuses()
        except queue.Empty:
            pass
        if not self.close_event.is_set():
            self.root.after(100, self._poll_queue)

    def _on_close(self) -> None:
        self.close_event.set()
        self.pause_event.set()
        set_keep_awake(False)
        proc = self.current_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.root.destroy()


def main() -> int:
    root = tk.Tk()
    DownloadGUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
