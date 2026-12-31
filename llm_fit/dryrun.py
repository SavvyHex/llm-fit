"""Synthetic runs for exercising the pipeline without llama.cpp.

This exists so the store, the aggregation and the page can be tested and
demonstrated on a machine with no models and no llama.cpp build. The numbers it
produces come from a toy performance model, not from a measurement, and every
row it writes is flagged ``synthetic=1`` so the page can say so.

The toy model: generation throughput falls with parameter count and rises with
core count; prompt processing does the same but with a flatter curve; longer
contexts are slower; a model whose working set exceeds usable RAM is not
recorded at all, because on a real machine it would have failed to load.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Optional

from . import bench
from .hardware import Hardware
from .models import ModelMeta
from .store import RunResult

# (name, params_b, file size GiB at this quant, quant)
CATALOGUE: tuple[tuple[str, float, float, str], ...] = (
    ("Qwen2.5-0.5B-Instruct", 0.49, 0.40, "Q4_K_M"),
    ("Llama-3.2-1B-Instruct", 1.24, 0.81, "Q4_K_M"),
    ("Qwen2.5-3B-Instruct", 3.09, 1.93, "Q4_K_M"),
    ("Mistral-7B-Instruct-v0.3", 7.25, 4.37, "Q4_K_M"),
    ("Llama-3.1-8B-Instruct", 8.03, 4.92, "Q4_K_M"),
    ("Qwen2.5-14B-Instruct", 14.7, 8.99, "Q4_K_M"),
    ("Llama-3.2-1B-Instruct", 1.24, 1.32, "Q8_0"),
    ("Qwen2.5-3B-Instruct", 3.09, 3.28, "Q8_0"),
)

DEFAULT_CONTEXTS = (2048, 4096)


@dataclass(frozen=True)
class Profile:
    """A synthetic machine. Only used by --dry-run."""

    hardware: Hardware
    per_core: float  # relative single-core throughput vs the Pi 5 baseline


PROFILES: tuple[Profile, ...] = (
    Profile(
        hardware=Hardware(
            cpu_model="Intel Core i5-1240P", physical_cores=6, logical_cores=12,
            total_ram_gb=7.6, available_ram_gb=5.1, machine_kind="laptop",
            device_model=None, gpu=None, gpu_vram_gb=None,
            os_name="Linux 6.8.0", arch="x86_64",
        ),
        per_core=1.8,
    ),
    Profile(
        hardware=Hardware(
            cpu_model="AMD Ryzen 7 7840U", physical_cores=8, logical_cores=16,
            total_ram_gb=15.5, available_ram_gb=11.2, machine_kind="laptop",
            device_model=None, gpu=None, gpu_vram_gb=None,
            os_name="Linux 6.8.0", arch="x86_64",
        ),
        per_core=1.8,
    ),
    Profile(
        hardware=Hardware(
            cpu_model="Cortex-A76", physical_cores=4, logical_cores=4,
            total_ram_gb=7.9, available_ram_gb=6.6, machine_kind="sbc",
            device_model="Raspberry Pi 5 Model B Rev 1.0", gpu=None, gpu_vram_gb=None,
            os_name="Linux 6.6.31+rpt-rpi-2712", arch="aarch64",
        ),
        per_core=1.0,
    ),
    Profile(
        hardware=Hardware(
            cpu_model="AMD Ryzen 9 7900X", physical_cores=12, logical_cores=24,
            total_ram_gb=31.3, available_ram_gb=26.0, machine_kind="desktop",
            device_model=None, gpu=None, gpu_vram_gb=None,
            os_name="Linux 6.8.0", arch="x86_64",
        ),
        per_core=2.2,
    ),
)


def _jitter(seed: str, spread: float = 0.04) -> float:
    """Deterministic pseudo-random multiplier in [1-spread, 1+spread]."""
    digest = hashlib.sha256(seed.encode()).digest()
    unit = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return 1.0 + (unit - 0.5) * 2 * spread


def _context_penalty(context_len: int) -> float:
    """Longer contexts mean more KV cache traffic; log2 keeps it gentle."""
    if context_len <= 2048:
        return 1.0
    return 1.0 / (1.0 + 0.06 * (context_len / 2048 - 1) * 2)


def kv_cache_gib(params_b: float, context_len: int) -> float:
    """Rough KV cache size: GQA models land near 0.02 GiB per billion params per 2k."""
    return round(0.02 * params_b * (context_len / 2048), 3)


def quant_factor(params_b: float, file_size_gb: float) -> float:
    """Bigger weights mean more bytes to read per token, so a slower model.

    Generation is bandwidth-bound, so a Q8_0 file of the same model is measurably
    slower than its Q4_K_M sibling. The reference is roughly Q4_K_M at 0.61 GiB
    per billion parameters.
    """
    reference = 0.61 * params_b
    return (reference / file_size_gb) ** 0.4


def synthetic_output(
    profile: Profile,
    params_b: float,
    file_size_gb: float,
    context_len: int,
    seed: str,
) -> bench.BenchOutput:
    cores = max(profile.hardware.physical_cores, 1)
    cores_factor = cores ** 0.9
    penalty = _context_penalty(context_len)
    noise = _jitter(seed)
    quant = quant_factor(params_b, file_size_gb)

    tg = (cores_factor * 2.68 * profile.per_core / (params_b ** 0.70)) * penalty * quant * noise
    pp = (cores_factor * 25.0 * profile.per_core / (params_b ** 0.60)) * penalty * quant * noise

    ram_peak = file_size_gb * 1.08 + 0.35 + kv_cache_gib(params_b, context_len)
    return bench.BenchOutput(
        pp_tok_s=round(pp, 1),
        tg_tok_s=round(tg, 1),
        tool="synthetic",
        tool_version="dry-run",
        file_size_gb=file_size_gb,
        ram_peak_gb=round(ram_peak, 2),
        wall_time_s=round(6.0 + file_size_gb * 1.5, 1),
    )


def fits_in_ram(ram_peak_gb: float, total_ram_gb: float, headroom_gb: float = 0.9) -> bool:
    """A run is only recorded if the working set leaves the OS some room."""
    return ram_peak_gb <= total_ram_gb - headroom_gb


def runs_for_profile(
    profile: Profile, contexts: tuple[int, ...] = DEFAULT_CONTEXTS
) -> list[RunResult]:
    """Synthetic runs for one machine, through the same make_run path as real runs."""
    machine = profile.hardware
    runs: list[RunResult] = []
    for name, params_b, file_size_gb, quant in CATALOGUE:
        meta = ModelMeta(name=name, params_b=params_b, quant=quant)
        for context_len in contexts:
            output = synthetic_output(
                profile, params_b, file_size_gb, context_len, seed=f"{name}-{quant}-{context_len}"
            )
            if not fits_in_ram(output.ram_peak_gb or 0.0, machine.total_ram_gb):
                continue
            run = bench.make_run(machine, meta, context_len, output, threads=machine.physical_cores)
            run.synthetic = True
            run.run_id = f"synthetic-{machine.hardware_class}-{name}-{quant}-{context_len}"
            runs.append(run)
    return runs


def runs_for_hardware(
    machine: Hardware, contexts: tuple[int, ...] = DEFAULT_CONTEXTS
) -> list[RunResult]:
    """Synthetic runs for the machine we are actually on."""
    profile = next(
        (p for p in PROFILES if p.hardware.hardware_class == machine.hardware_class), None
    )
    if profile is None:
        # Unknown class: assume the closest laptop profile so the pipeline still runs.
        fallback = PROFILES[1]
        profile = Profile(hardware=machine, per_core=fallback.per_core)
    else:
        # Keep the detected machine's own numbers, borrow the throughput model.
        profile = Profile(hardware=machine, per_core=profile.per_core)
    return runs_for_profile(profile, contexts=contexts)


def all_runs(contexts: tuple[int, ...] = DEFAULT_CONTEXTS) -> list[RunResult]:
    """Synthetic runs for every profile in the catalogue."""
    runs: list[RunResult] = []
    for profile in PROFILES:
        runs.extend(runs_for_profile(profile, contexts=contexts))
    return runs
