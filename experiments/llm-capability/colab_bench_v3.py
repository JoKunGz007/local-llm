#!/usr/bin/env python3
"""Two-stage Colab benchmark funnel for bench_v3 (45 tasks) + bench_hard long (16K/28K).

Designed for Google Colab (L4 24 GB / A100 40–80 GB) to screen candidate models & quants
before downloading anything over slow home internet (~717 KB/s).

Stage 1 (Greedy Screen):
  - Runs all 45 bench_v3 tasks at temperature=0, seed=42 on the candidate shortlist.
  - Saves each JSON + server log immediately to --out-dir (e.g. Google Drive) and supports --resume.
  - Optionally deletes downloaded model weights after each candidate (--cleanup-models) to stay within Colab disk.
  - Emits a Stage 1 leaderboard + paired bootstrap 95% CI vs baseline (`qwen4_iq2xxs`).

Stage 2 (Finalist Deep-Dive):
  - Runs 3 sampled seeds (temperature=0.25, seeds=101,202,303) for exact `pass^3` consistency
    (combined with Stage 1's t=0 run -> 4-seed coverage).
  - Runs `bench_hard.py --only long --long-tokens 16000,28000` (16K/28K long-context check).
  - Emits final pass^3 + paired bootstrap 95% CI + long-context summary table.

Usage examples:
  python colab_bench_v3.py --list-candidates
  python colab_bench_v3.py stage1 --dry-run --out-dir /content/drive/MyDrive/local-llm-v3
  python colab_bench_v3.py stage1 --llama-server /content/llama.cpp/build/bin/llama-server --out-dir /content/drive/MyDrive/local-llm-v3 --cleanup-models
  python colab_bench_v3.py stage2 --models qwen4_iq2xxs,groot_q4km,tiel_iq3xxs --llama-server /content/llama.cpp/build/bin/llama-server --out-dir /content/drive/MyDrive/local-llm-v3
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_cap
import bench_v3


@dataclass(frozen=True)
class ModelFileSpec:
    repo_id: str
    filename: str
    revision: str | None = None
    local_name: str | None = None  # optional rename/symlink name inside candidate folder


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    label: str
    group: str  # baseline | qwen4_upgrade | coding_agent | research | wildcard
    backend: str  # llama_cpp | basalt
    files: tuple[ModelFileSpec, ...]
    primary_file: str  # filename inside candidate dir passed to server
    est_download_gb: float
    local_ram_note: str
    extra_server_args: tuple[str, ...] = ()
    default_stage1: bool = True
    notes: str = ""


UNSLOTH_QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
UNSLOTH_QWEN4_REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
UNSLOTH_QWEN4_UD35_REV = "b068eeccbecff93347583944ec4d42bca763b8ce"
ORA_QWEN4_REPO = "oracomputing/Qwen4-35B-A3B-Ora-GGUF"
ORA_QWEN4_REV = "9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b"
ISTA_QWEN4_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_QWEN4_REV = "5ad37d0645bfce69cab202c1077fad1243e25bed"
UNSLOTH_IQ4NL_PLE = ModelFileSpec(
    repo_id=UNSLOTH_QWEN4_REPO,
    filename="UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf",
    revision=UNSLOTH_QWEN4_REV,
)

CANDIDATES: dict[str, CandidateSpec] = {
    "qwen4_iq2xxs": CandidateSpec(
        key="qwen4_iq2xxs",
        label="Qwen4-35B-A3B-UD-IQ2_XXS (baseline)",
        group="baseline",
        backend="llama_cpp",
        files=(
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", UNSLOTH_QWEN4_REV, "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", UNSLOTH_QWEN4_REV, "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"),
        ),
        primary_file="Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        est_download_gb=23.4,
        local_ram_note="Current daily driver (11.06 GiB shard1 + 10.73 GiB IQ4_NL PLE)",
        extra_server_args=("-ot", "per_layer_token_embd=CPU"),
    ),
    "qwen4_iq2xs": CandidateSpec(
        key="qwen4_iq2xs",
        label="Qwen4-35B-A3B-UD-IQ2_XS",
        group="qwen4_upgrade",
        backend="llama_cpp",
        files=(
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", UNSLOTH_QWEN4_REV, "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"),
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf", UNSLOTH_QWEN4_REV, "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"),
        ),
        primary_file="Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        est_download_gb=24.5,
        local_ram_note="12.45 GB shard1 (reuses existing 10.73 GiB IQ4_NL PLE on laptop)",
        extra_server_args=("-ot", "per_layer_token_embd=CPU"),
    ),
    "qwen4_gsq_iq2s": CandidateSpec(
        key="qwen4_gsq_iq2s",
        label="Qwen4-35B-A3B-GSQ-RCO-IQ2_S (IQ4_NL PLE)",
        group="qwen4_upgrade",
        backend="llama_cpp",
        files=(
            ModelFileSpec(ISTA_QWEN4_REPO, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", ISTA_QWEN4_REV, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
            # Pair with Unsloth IQ4_NL PLE shard2 (11.52 GB) to match local 15.2 GB laptop fit;
            # switch to ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf (21.76 GB) if testing default ISTA PLE.
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf", UNSLOTH_QWEN4_REV, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"),
        ),
        primary_file="Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        est_download_gb=24.9,
        local_ram_note="13.39 GB shard1 + IQ4_NL PLE reuse test (verify GGUF shard pairing)",
        extra_server_args=("-ot", "per_layer_token_embd=CPU"),
        notes="Pairs ISTA-DASLab IQ2_S shard 1 with Unsloth IQ4_NL PLE shard 2. If llama.cpp rejects mismatched split metadata, fall back to qwen4_gsq_iq2s_q8ple.",
    ),
    "qwen4_gsq_iq2s_q8ple": CandidateSpec(
        key="qwen4_gsq_iq2s_q8ple",
        label="Qwen4-35B-A3B-GSQ-RCO-IQ2_S (Q8_0 PLE)",
        group="qwen4_upgrade",
        backend="llama_cpp",
        files=(
            ModelFileSpec(ISTA_QWEN4_REPO, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", ISTA_QWEN4_REV, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
            ModelFileSpec(ISTA_QWEN4_REPO, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", ISTA_QWEN4_REV, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"),
        ),
        primary_file="Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        est_download_gb=35.1,
        local_ram_note="13.39 GB shard1 + 21.76 GB Q8_0 PLE (needs --ple-direct on laptop)",
        extra_server_args=("-ot", "per_layer_token_embd=CPU"),
        default_stage1=False,
    ),
    "qwen4_stq_250": CandidateSpec(
        key="qwen4_stq_250",
        label="Qwen4-35B-A3B-STQ-2.500bpw-8GB (Basalt)",
        group="qwen4_upgrade",
        backend="basalt",
        files=(
            ModelFileSpec("florian862-art/Qwen4-35B-A3B-STQ-Basalt", "Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt", None, "Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt"),
        ),
        primary_file="Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt",
        est_download_gb=26.5,
        local_ram_note="9.52 GiB experts / 24.68 GiB total; Basalt-only (requires --basalt-bin on L4/Ampere)",
        default_stage1=False,
        notes="Enable via --models including qwen4_stq_250 when --basalt-bin is built/available on Colab.",
    ),
    "qwen4_ora_260": CandidateSpec(
        key="qwen4_ora_260",
        label="Qwen4-35B-A3B-Ora-2.6bpw (GGUF)",
        group="qwen4_upgrade",
        backend="llama_cpp",
        files=(
            ModelFileSpec(ORA_QWEN4_REPO, "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf", ORA_QWEN4_REV, "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf"),
            ModelFileSpec(ORA_QWEN4_REPO, "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf", ORA_QWEN4_REV, "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf"),
        ),
        primary_file="Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf",
        est_download_gb=23.4,
        local_ram_note="11.05 GiB shard1 + identical 10.73 GiB IQ4_NL PLE shard2; standard llama.cpp b13045+ w/ MTP",
        extra_server_args=("-ot", "per_layer_token_embd=CPU"),
        default_stage1=False,
    ),
    "qwen4_ud35_iq2xxs": CandidateSpec(
        key="qwen4_ud35_iq2xxs",
        label="Qwen4-35B-A3B-UD3.5-IQ2_XXS (2026-12-28)",
        group="qwen4_upgrade",
        backend="llama_cpp",
        files=(
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", UNSLOTH_QWEN4_UD35_REV, "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", UNSLOTH_QWEN4_UD35_REV, "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"),
        ),
        primary_file="Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        est_download_gb=23.9,
        local_ram_note="11.55 GiB shard1 (+0.49 GiB vs Dec 10) + identical 10.73 GiB IQ4_NL PLE shard2",
        extra_server_args=("-ot", "per_layer_token_embd=CPU"),
        default_stage1=False,
    ),
    "qwen4_ud35_iq2xs": CandidateSpec(
        key="qwen4_ud35_iq2xs",
        label="Qwen4-35B-A3B-UD3.5-IQ2_XS (2026-12-28)",
        group="qwen4_upgrade",
        backend="llama_cpp",
        files=(
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", UNSLOTH_QWEN4_UD35_REV, "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"),
            ModelFileSpec(UNSLOTH_QWEN4_REPO, "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf", UNSLOTH_QWEN4_UD35_REV, "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"),
        ),
        primary_file="Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        est_download_gb=24.5,
        local_ram_note="12.11 GiB shard1 + identical 10.73 GiB IQ4_NL PLE shard2",
        extra_server_args=("-ot", "per_layer_token_embd=CPU"),
        default_stage1=False,
    ),
    "bonsai25_q2_0_mtp": CandidateSpec(
        key="bonsai25_q2_0_mtp",
        label="Ternary-Bonsai-2.5-27B-Q2_0-mtp (wildcard)",
        group="wildcard",
        backend="llama_cpp",
        files=(
            ModelFileSpec("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf", "28a7093cc25bc151cc2b284c5570f12ce343fdcf", "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"),
        ),
        primary_file="Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        est_download_gb=7.9,
        local_ram_note="7.37 GiB single-file (Qwen3.8-27B hybrid-attn + MTP, fits 8 GB VRAM); verify --reasoning off",
        default_stage1=False,
    ),
    "qwen4_stq_250_v3": CandidateSpec(
        key="qwen4_stq_250_v3",
        label="Qwen4-35B-A3B-STQ-2.500bpw-8GB v3 (Basalt)",
        group="qwen4_upgrade",
        backend="basalt",
        files=(
            ModelFileSpec("florian862-art/Qwen4-35B-A3B-STQ-Basalt", "Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt", "58b1cbd6553fa2e92d0413e93529b7b99fc0d3e2", "Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt"),
        ),
        primary_file="Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt",
        est_download_gb=26.5,
        local_ram_note="9.52 GiB experts / 24.68 GiB total; Basalt STQ PAIR1 v8 (DFlash-2/MTP + Vision)",
        default_stage1=False,
    ),
    "qwen4_stq_225_xylo": CandidateSpec(
        key="qwen4_stq_225_xylo",
        label="Qwen4-35B-A3B-STQ-2.25bpw Xylolabs (Basalt)",
        group="qwen4_upgrade",
        backend="basalt",
        files=(
            ModelFileSpec("Xylolabs/Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-STQ-2.25bpw.basalt", "31636224eddd90305d76d54d3021daf33f98c610", "Qwen4-35B-A3B-STQ-2.25bpw.basalt"),
        ),
        primary_file="Qwen4-35B-A3B-STQ-2.25bpw.basalt",
        est_download_gb=25.4,
        local_ram_note="23.61 GiB total (0.1307 mean KL); Basalt STQ PAIR1 v8",
        default_stage1=False,
    ),
    "tiel_iq3xxs": CandidateSpec(
        key="tiel_iq3xxs",
        label="Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS",
        group="coding_agent",
        backend="llama_cpp",
        files=(
            ModelFileSpec("peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP", "Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf", "bbe9e566f39e4fc9652ac66b71968289a03c520a", "Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf"),
        ),
        primary_file="Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf",
        est_download_gb=14.0,
        local_ram_note="14 GB single-file (zero PLE); ~18 GB RAM est. -> needs --ram-experts-mib / --cold-q2-lut locally",
    ),
    "groot_q4km": CandidateSpec(
        key="groot_q4km",
        label="Groot-19B-A3B-261023-Q4_K_M",
        group="coding_agent",
        backend="llama_cpp",
        files=(
            ModelFileSpec("bartowski/GrootTeam_Groot-19B-A3B-261023-GGUF", "GrootTeam_Groot-19B-A3B-261023-Q4_K_M.gguf", "0025df0d03fb385344394f4e5afd73ce47da0680", "GrootTeam_Groot-19B-A3B-261023-Q4_K_M.gguf"),
        ),
        primary_file="GrootTeam_Groot-19B-A3B-261023-Q4_K_M.gguf",
        est_download_gb=12.5,
        local_ram_note="12.48 GB single-file (9.94 GB experts, zero PLE); tight ~17 GB RAM est.",
    ),
    "groot_iq3xs": CandidateSpec(
        key="groot_iq3xs",
        label="Groot-19B-A3B-261023-IQ3_XS",
        group="coding_agent",
        backend="llama_cpp",
        files=(
            ModelFileSpec("bartowski/GrootTeam_Groot-19B-A3B-261023-GGUF", "GrootTeam_Groot-19B-A3B-261023-IQ3_XS.gguf", "0025df0d03fb385344394f4e5afd73ce47da0680", "GrootTeam_Groot-19B-A3B-261023-IQ3_XS.gguf"),
        ),
        primary_file="GrootTeam_Groot-19B-A3B-261023-IQ3_XS.gguf",
        est_download_gb=9.4,
        local_ram_note="~9.4 GB single-file; comfortable 15.2 GB laptop RAM fit",
    ),
    "gemma4_26b_q2kxl": CandidateSpec(
        key="gemma4_26b_q2kxl",
        label="Gemma-4-26B-A4B-it-UD-Q2_K_XL",
        group="research",
        backend="llama_cpp",
        files=(
            ModelFileSpec("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf", "c099eb48e663fd284577b04978a94ffccb261841", "gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf"),
        ),
        primary_file="gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf",
        est_download_gb=11.0,
        local_ram_note="11 GB single-file; fits 15.2 GB laptop RAM cleanly",
    ),
    "gemma4_26b_q3km": CandidateSpec(
        key="gemma4_26b_q3km",
        label="Gemma-4-26B-A4B-it-UD-Q3_K_M",
        group="research",
        backend="llama_cpp",
        files=(
            ModelFileSpec("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", "c099eb48e663fd284577b04978a94ffccb261841", "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf"),
        ),
        primary_file="gemma-4-26B-A4B-it-UD-Q3_K_M.gguf",
        est_download_gb=13.0,
        local_ram_note="13 GB single-file; tight ~18 GB RAM est.",
    ),
    "gemma4_26b_iq4xs": CandidateSpec(
        key="gemma4_26b_iq4xs",
        label="Gemma-4-26B-A4B-it-UD-IQ4_XS",
        group="research",
        backend="llama_cpp",
        files=(
            ModelFileSpec("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", None, "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"),
        ),
        primary_file="gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
        est_download_gb=13.6,
        local_ram_note="12.66 GiB single-file; tight ~18 GB RAM est.",
        default_stage1=False,
    ),
    "inkling2_iq3xxs": CandidateSpec(
        key="inkling2_iq3xxs",
        label="Inkling-2-Mini-UD-IQ3_XXS (wildcard)",
        group="wildcard",
        backend="llama_cpp",
        files=(
            ModelFileSpec("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-IQ3_XXS.gguf", None, "Inkling-2-Mini-UD-IQ3_XXS.gguf"),
        ),
        primary_file="Inkling-2-Mini-UD-IQ3_XXS.gguf",
        est_download_gb=11.7,
        local_ram_note="10.86 GiB single-file; Basalt-Ampere compatible (ignores --reasoning off on llama.cpp)",
        default_stage1=False,
    ),
    "inkling2_q2kxl": CandidateSpec(
        key="inkling2_q2kxl",
        label="Inkling-2-Mini-UD-Q2_K_XL (wildcard)",
        group="wildcard",
        backend="llama_cpp",
        files=(
            ModelFileSpec("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q2_K_XL.gguf", None, "Inkling-2-Mini-UD-Q2_K_XL.gguf"),
        ),
        primary_file="Inkling-2-Mini-UD-Q2_K_XL.gguf",
        est_download_gb=9.1,
        local_ram_note="8.51 GiB single-file; Basalt-Ampere compatible",
        default_stage1=False,
    ),
}


def resolve_candidates(models_arg: str | None, include_optional: bool = False) -> list[CandidateSpec]:
    if models_arg:
        keys = [k.strip() for k in models_arg.split(",") if k.strip()]
        unknown = [k for k in keys if k not in CANDIDATES]
        if unknown:
            raise ValueError(f"Unknown candidate key(s): {', '.join(unknown)}. Valid: {', '.join(CANDIDATES)}")
        return [CANDIDATES[k] for k in keys]
    return [c for c in CANDIDATES.values() if include_optional or c.default_stage1]


def download_candidate(spec: CandidateSpec, models_dir: Path, dry_run: bool = False) -> Path:
    """Download all files for `spec` into `models_dir/<key>/` and return the primary model path."""
    cand_dir = models_dir / spec.key
    primary_path = cand_dir / spec.primary_file
    if dry_run:
        print(f"[dry-run] download {spec.key} (~{spec.est_download_gb:.1f} GB) -> {primary_path}")
        for f in spec.files:
            print(f"          hf://{f.repo_id}@{f.revision or 'main'}/{f.filename} -> {cand_dir / (f.local_name or Path(f.filename).name)}")
        return primary_path

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub first: pip install -q huggingface_hub") from exc

    cand_dir.mkdir(parents=True, exist_ok=True)
    for f in spec.files:
        dest = cand_dir / (f.local_name or Path(f.filename).name)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[cache hit] {dest}")
            continue
        print(f"[download] {f.repo_id}/{f.filename} ...")
        cached = Path(
            hf_hub_download(
                repo_id=f.repo_id,
                filename=f.filename,
                revision=f.revision,
            )
        )
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        try:
            dest.symlink_to(cached)
        except OSError:
            shutil.copy2(cached, dest)
    return primary_path


def cleanup_candidate(spec: CandidateSpec, models_dir: Path) -> None:
    cand_dir = models_dir / spec.key
    if cand_dir.exists():
        # Remove linked targets inside HF cache too only if requested? Keep it safe: remove cand_dir
        # and wipe HF hub cache blob if large to reclaim Colab disk space.
        shutil.rmtree(cand_dir, ignore_errors=True)
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if hf_cache.exists():
        for f in spec.files:
            repo_dir = hf_cache / f"models--{f.repo_id.replace('/', '--')}"
            if repo_dir.exists():
                shutil.rmtree(repo_dir, ignore_errors=True)


def build_server_command(
    spec: CandidateSpec,
    model_path: Path,
    port: int,
    ctx: int,
    llama_server: str,
    basalt_bin: str | None,
    reasoning: str = "off",
) -> list[str]:
    if spec.backend == "basalt":
        if not basalt_bin:
            raise ValueError(f"Candidate {spec.key} requires --basalt-bin")
        cmd = [
            basalt_bin,
            "serve",
            str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--health-loading", "503",
            "--max-context", str(ctx),
            "--kv", "k8v4",
            "--ple-io", "direct",
            "--prompt-cache", "0",
            "--conversation-cache-mib", "0",
            "--spec", "0",
        ]
        if reasoning == "off":
            cmd.extend(["--reasoning-effort", "none"])
        cmd.extend(spec.extra_server_args)
        return cmd
    cmd = [
        llama_server,
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx),
        "-ngl", "99",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-np", "1",
        "--jinja",
        "--reasoning", reasoning,
        "--no-cache-prompt",
        *spec.extra_server_args,
    ]
    return cmd


def start_managed_server(cmd: list[str], log_path: Path, base_url: str, timeout_s: float = 240.0) -> tuple[subprocess.Popen[str], Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    try:
        bench_cap.wait_for_health(base_url, timeout_s=timeout_s, proc=proc)
    except Exception:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_f.close()
        raise
    return proc, log_f


def stop_managed_server(proc: subprocess.Popen[str] | None, log_f: Any) -> None:
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if log_f is not None:
        log_f.close()


def run_stage1(args: argparse.Namespace) -> int:
    specs = resolve_candidates(args.models, include_optional=args.include_optional)
    out_dir = Path(args.out_dir).resolve()
    models_dir = Path(args.models_dir).resolve()
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{args.port}"

    completed_paths: dict[str, Path] = {}
    for spec in specs:
        out_json = out_dir / f"stage1_{spec.key}_t0_s42.json"
        if out_json.exists() and args.resume and not args.overwrite:
            print(f"[resume skip] {spec.key} already completed -> {out_json}")
            completed_paths[spec.key] = out_json
            continue

        model_path = download_candidate(spec, models_dir, dry_run=args.dry_run)
        srv_cmd = build_server_command(spec, model_path, args.port, args.ctx, args.llama_server, args.basalt_bin, args.reasoning)
        bench_cmd = [
            sys.executable,
            str(HERE / "bench_v3.py"),
            "--base-url", base_url,
            "--model-name", spec.key,
            "--temperature", "0",
            "--seed", "42",
            "--out", str(out_json),
            *(["--overwrite"] if args.overwrite else []),
            *(["--only", args.only] if args.only else []),
            *(["--grounding-prompt"] if args.grounding_prompt else []),
        ]
        if args.dry_run:
            print(f"[dry-run] server: {' '.join(srv_cmd)}")
            print(f"[dry-run] bench : {' '.join(bench_cmd)}\n")
            continue

        log_path = out_json.with_suffix(".server.log")
        proc = log_f = None
        try:
            print(f"\n=== Stage 1: {spec.label} ({spec.key}) ===")
            proc, log_f = start_managed_server(srv_cmd, log_path, base_url, timeout_s=args.startup_timeout)
            res = subprocess.run(bench_cmd, check=False)
            if res.returncode != 0:
                print(f"ERROR: bench_v3 failed for {spec.key} (exit {res.returncode}); continuing.", file=sys.stderr)
            else:
                completed_paths[spec.key] = out_json
        except Exception as exc:
            print(f"ERROR: {spec.key} server failed: {exc}; see {log_path}", file=sys.stderr)
        finally:
            stop_managed_server(proc, log_f)
            if args.cleanup_models:
                cleanup_candidate(spec, models_dir)

    if args.dry_run or not completed_paths:
        return 0

    _write_stage1_report(completed_paths, out_dir, baseline_key=args.baseline)
    return 0


def _write_stage1_report(completed_paths: dict[str, Path], out_dir: Path, baseline_key: str) -> None:
    rows: list[dict[str, Any]] = []
    loaded: dict[str, list[dict[str, Any]]] = {}
    for key, path in completed_paths.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data["metadata"]
        loaded[key] = data["results"]
        cats = meta.get("categories", {})
        rows.append(
            {
                "key": key,
                "passed": meta["passed"],
                "total": meta["total"],
                "pass_rate": meta["pass_rate"],
                "coding": f"{cats.get('coding', {}).get('passed', 0)}/{cats.get('coding', {}).get('total', 0)}",
                "research": f"{cats.get('research', {}).get('passed', 0)}/{cats.get('research', {}).get('total', 0)}",
                "tools": f"{cats.get('tools', {}).get('passed', 0)}/{cats.get('tools', {}).get('total', 0)}",
                "turns": meta.get("turns_per_solved"),
                "toks": meta.get("completion_tokens_per_solved"),
                "trunc": meta.get("truncated_count", 0),
                "tok_s": meta.get("mean_gen_tok_s"),
            }
        )
    rows.sort(key=lambda r: (-r["pass_rate"], r["trunc"], r["key"]))

    lines = [
        "# Stage 1 Leaderboard (bench_v3, greedy t=0, seed=42)",
        "",
        "| Model | Total | Pass % | Coding | Research | Tools | Turns/Solved | Toks/Solved | Trunc | Gen tok/s | vs Baseline (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    base_results = loaded.get(baseline_key)
    for r in rows:
        delta_str = "baseline"
        if base_results is not None and r["key"] != baseline_key:
            boot = bench_v3.paired_bootstrap_ci([base_results], [loaded[r["key"]]], n_boot=5000)
            pr = boot["pass_rate"]
            delta_str = f"{pr['delta']*100:+.1f} pp [{pr['ci_low']*100:+.1f}, {pr['ci_high']*100:+.1f}]"
        elif base_results is None:
            delta_str = "n/a"
        lines.append(
            f"| `{r['key']}` | {r['passed']}/{r['total']} | {r['pass_rate']*100:.1f}% | "
            f"{r['coding']} | {r['research']} | {r['tools']} | {r['turns']} | {r['toks']} | "
            f"{r['trunc']} | {r['tok_s']} | {delta_str} |"
        )
    report = "\n".join(lines) + "\n"
    report_path = out_dir / "stage1_leaderboard.md"
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved Stage 1 leaderboard: {report_path}")


def run_stage2(args: argparse.Namespace) -> int:
    if not args.models:
        print("ERROR: stage2 requires --models <comma-separated finalists, e.g. qwen4_iq2xxs,groot_q4km,tiel_iq3xxs>", file=sys.stderr)
        return 2
    specs = resolve_candidates(args.models, include_optional=True)
    out_dir = Path(args.out_dir).resolve()
    models_dir = Path(args.models_dir).resolve()
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{args.port}"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    summary_lines = [
        "# Stage 2 Finalist Report (pass^3 sampled + 16K/28K long)",
        "",
        "| Model | Sampled pass@1 | pass^3 | pass@3 | Flaky | Turns/Solved | Trunc | Long 16K/28K |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    model_sampled_runs: dict[str, list[list[dict[str, Any]]]] = {}

    for spec in specs:
        v3_base_out = out_dir / f"stage2_{spec.key}_t{args.temperature}.json"
        seed_paths = [v3_base_out.with_name(f"{v3_base_out.stem}_s{sd}.json") for sd in seeds]
        long_out = out_dir / f"stage2_{spec.key}_long_16k_28k.json"
        need_v3 = any(not p.exists() for p in seed_paths) or args.overwrite
        need_long = (not args.skip_long) and ((not long_out.exists()) or args.overwrite)

        if not need_v3 and not need_long and args.resume:
            print(f"[resume skip] stage2 {spec.key} already completed")
        else:
            model_path = download_candidate(spec, models_dir, dry_run=args.dry_run)
            srv_cmd = build_server_command(spec, model_path, args.port, args.ctx, args.llama_server, args.basalt_bin, args.reasoning)
            v3_cmd = [
                sys.executable,
                str(HERE / "bench_v3.py"),
                "--base-url", base_url,
                "--model-name", spec.key,
                "--temperature", str(args.temperature),
                "--seeds", ",".join(str(s) for s in seeds),
                "--out", str(v3_base_out),
                *(["--overwrite"] if args.overwrite else []),
                *(["--grounding-prompt"] if args.grounding_prompt else []),
            ]
            long_cmd = [
                sys.executable,
                str(HERE / "bench_hard.py"),
                "--base-url", base_url,
                "--model-name", spec.key,
                "--only", "long",
                "--long-tokens", args.long_tokens,
                "--temperature", "0",
                "--seed", "42",
                "--out", str(long_out),
                *(["--overwrite"] if args.overwrite else []),
            ]
            if args.dry_run:
                print(f"[dry-run] stage2 server: {' '.join(srv_cmd)}")
                print(f"[dry-run] stage2 v3    : {' '.join(v3_cmd)}")
                if not args.skip_long:
                    print(f"[dry-run] stage2 long  : {' '.join(long_cmd)}\n")
                continue

            log_path = out_dir / f"stage2_{spec.key}.server.log"
            proc = log_f = None
            try:
                print(f"\n=== Stage 2: {spec.label} ({spec.key}) ===")
                proc, log_f = start_managed_server(srv_cmd, log_path, base_url, timeout_s=args.startup_timeout)
                if need_v3:
                    subprocess.run(v3_cmd, check=False)
                if need_long:
                    subprocess.run(long_cmd, check=False)
            except Exception as exc:
                print(f"ERROR: stage2 {spec.key} failed: {exc}", file=sys.stderr)
            finally:
                stop_managed_server(proc, log_f)
                if args.cleanup_models:
                    cleanup_candidate(spec, models_dir)

        if args.dry_run:
            continue

        existing_seed_runs = [json.loads(p.read_text(encoding="utf-8"))["results"] for p in seed_paths if p.exists()]
        if existing_seed_runs:
            model_sampled_runs[spec.key] = existing_seed_runs
            agg = bench_v3.compute_pass_pow_k(existing_seed_runs)
            long_str = "skipped"
            if long_out.exists():
                lm = json.loads(long_out.read_text(encoding="utf-8"))["metadata"]
                long_str = f"{lm['passed']}/{lm['total']}"
            summary_lines.append(
                f"| `{spec.key}` | {agg['pass_at_1_mean']*100:.1f}% ± {agg['pass_at_1_sd']*100:.1f}% | "
                f"{agg['pass_pow_k_count']}/{agg['n_tasks']} ({agg['pass_pow_k_rate']*100:.1f}%) | "
                f"{agg['pass_any_count']}/{agg['n_tasks']} | {agg['flaky_count']} | "
                f"{agg['turns_per_solved']} | {agg['truncated_count']} | {long_str} |"
            )

    if args.dry_run or not model_sampled_runs:
        return 0

    if args.baseline in model_sampled_runs:
        summary_lines.extend(["", f"## Paired Bootstrap 95% CI vs `{args.baseline}` (sampled seeds)", ""])
        for key, runs in model_sampled_runs.items():
            if key == args.baseline:
                continue
            boot = bench_v3.paired_bootstrap_ci(model_sampled_runs[args.baseline], runs, n_boot=10000)
            pr = boot["pass_rate"]
            summary_lines.append(
                f"- **`{key}` vs `{args.baseline}`:** delta `{pr['delta']*100:+.1f} pp` "
                f"(95% CI `[{pr['ci_low']*100:+.1f}, {pr['ci_high']*100:+.1f}] pp`, p={pr['p_two_sided']:.4f}; "
                f"+{len(boot['wins'])} wins / -{len(boot['losses'])} losses)"
            )

    report = "\n".join(summary_lines) + "\n"
    report_path = out_dir / "stage2_finalists.md"
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved Stage 2 report: {report_path}")
    return 0


def list_candidates() -> int:
    print("| Key | Group | Backend | Default S1 | Est GB | Local Laptop Note |")
    print("|---|---|---|---:|---:|---|")
    for spec in CANDIDATES.values():
        print(
            f"| `{spec.key}` | {spec.group} | {spec.backend} | "
            f"{'yes' if spec.default_stage1 else 'opt'} | {spec.est_download_gb:.1f} | {spec.local_ram_note} |"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Two-stage Colab benchmark funnel for bench_v3 + bench_hard long.")
    p.add_argument("--list-candidates", action="store_true", help="Print the verified candidate shortlist and exit.")
    sub = p.add_subparsers(dest="stage")

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--models", default=None, help="Comma-separated candidate keys (see --list-candidates).")
        sp.add_argument("--out-dir", default="/content/drive/MyDrive/local-llm-v3", help="Directory to persist JSONs and reports.")
        sp.add_argument("--models-dir", default="/content/models", help="Local scratch dir for downloaded GGUF/basalt weights.")
        sp.add_argument("--llama-server", default="llama-server", help="Path to llama-server binary.")
        sp.add_argument("--basalt-bin", default=None, help="Path to basalt binary (required only for qwen4_stq_250).")
        sp.add_argument("--port", type=int, default=18080, help="Local server port (default: 18080; Colab occupies 8080).")
        sp.add_argument("--ctx", type=int, default=32768, help="Server context size (default: 32768).")
        sp.add_argument("--reasoning", default="off", choices=("off", "on"), help="Server reasoning mode (default: off).")
        sp.add_argument("--grounding-prompt", action="store_true", help="Pass --grounding-prompt to bench_v3.")
        sp.add_argument("--baseline", default="qwen4_iq2xxs", help="Baseline candidate key for paired bootstrap CI.")
        sp.add_argument("--startup-timeout", type=float, default=240.0, help="Seconds to wait for server health.")
        sp.add_argument("--cleanup-models", action="store_true", help="Delete downloaded model files + HF cache after each candidate.")
        sp.add_argument("--resume", action="store_true", default=True, help="Skip candidates with existing output files (default: on).")
        sp.add_argument("--overwrite", action="store_true", help="Re-run and overwrite existing output files.")
        sp.add_argument("--dry-run", action="store_true", help="Print planned downloads and commands without executing.")

    s1 = sub.add_parser("stage1", help="Stage 1: greedy t=0 screen across all 45 bench_v3 tasks.")
    add_common(s1)
    s1.add_argument("--include-optional", action="store_true", help="Include optional candidates (qwen4_gsq_iq2s_q8ple, qwen4_stq_250, inkling2_q2kxl).")
    s1.add_argument("--only", default=None, help="Optional --only filter forwarded to bench_v3.py.")

    s2 = sub.add_parser("stage2", help="Stage 2: 3-seed sampled pass^3 + 16K/28K long context on finalists.")
    add_common(s2)
    s2.add_argument("--temperature", type=float, default=0.25, help="Sampling temperature for Stage 2 (default: 0.25).")
    s2.add_argument("--seeds", default="101,202,303", help="Comma-separated sampled seeds for pass^3 (default: 101,202,303).")
    s2.add_argument("--long-tokens", default="16000,28000", help="Long context sizes for bench_hard.py (default: 16000,28000).")
    s2.add_argument("--skip-long", action="store_true", help="Skip bench_hard.py long-context tasks.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_candidates:
        return list_candidates()
    if args.stage == "stage1":
        return run_stage1(args)
    if args.stage == "stage2":
        return run_stage2(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
