"""Hardware detection.

Everything here is pure-stdlib and degrades gracefully: on a machine where a
source is missing (no /proc, no nvidia-smi, no device tree) the field is left
empty rather than guessed. Parsing is split into small functions that take the
raw text so the tests can feed in fixture files from real machines.
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Optional

# RAM buckets, in GiB. A machine is reported as the smallest bucket that is at
# least as large as its usable RAM, so a 15.5 GiB laptop is a "16GB" machine.
RAM_BUCKETS = (4, 8, 16, 24, 32, 48, 64, 96, 128)

_MEMINFO_LINE = re.compile(r"^(\w+):\s+(\d+)(?:\s+kB)?\s*$", re.MULTILINE)
_CPU_MODEL_LINE = re.compile(r"^(?:model name|Model|Hardware)\s*:\s*(.+)$", re.MULTILINE)


@dataclass
class Hardware:
    """What the benchmark needs to know about the machine it is running on."""

    cpu_model: str
    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    machine_kind: str  # laptop | desktop | sbc | server | unknown
    device_model: Optional[str]
    gpu: Optional[str]
    gpu_vram_gb: Optional[float]
    os_name: str
    arch: str

    @property
    def ram_bucket_gb(self) -> int:
        for bucket in RAM_BUCKETS:
            if self.total_ram_gb <= bucket:
                return bucket
        return RAM_BUCKETS[-1]

    @property
    def hardware_class(self) -> str:
        """Short stable string used to group leaderboard rows."""
        return hardware_class_for(
            machine_kind=self.machine_kind,
            ram_bucket_gb=self.ram_bucket_gb,
            device_model=self.device_model,
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["ram_bucket_gb"] = self.ram_bucket_gb
        data["hardware_class"] = self.hardware_class
        return data


def hardware_class_for(
    machine_kind: str, ram_bucket_gb: int, device_model: Optional[str] = None
) -> str:
    """Build the grouping key. Kept separate from detection so it is testable."""
    model = (device_model or "").lower()
    if "raspberry pi 5" in model:
        return f"raspberry-pi-5-{ram_bucket_gb}gb"
    if "raspberry pi 4" in model:
        return f"raspberry-pi-4-{ram_bucket_gb}gb"
    kind = machine_kind if machine_kind in ("laptop", "desktop", "sbc", "server") else "machine"
    return f"{kind}-{ram_bucket_gb}gb"


def parse_meminfo(text: str) -> tuple[float, float]:
    """Return (total_gb, available_gb) from /proc/meminfo contents."""
    fields = {name: int(value) for name, value in _MEMINFO_LINE.findall(text)}
    if "MemTotal" not in fields:
        raise ValueError("no MemTotal in meminfo")
    total = fields["MemTotal"] / 1024 / 1024
    available = fields.get("MemAvailable", fields.get("MemFree", 0)) / 1024 / 1024
    return round(total, 2), round(available, 2)


def parse_cpuinfo(text: str) -> tuple[str, int]:
    """Return (model name, logical core count) from /proc/cpuinfo contents."""
    processors = len(re.findall(r"^processor\s*:", text, re.MULTILINE))
    match = _CPU_MODEL_LINE.search(text)
    model = match.group(1).strip() if match else ""
    # ARM kernels often leave model name out of cpuinfo and only carry it in
    # the device tree; an empty string is honest, "unknown" is filled in later.
    return model, processors or 1


def parse_device_tree_model(text: str) -> Optional[str]:
    """Return the board model from /proc/device-tree/model (NUL-terminated)."""
    cleaned = text.replace("\x00", "").strip()
    return cleaned or None


def detect_machine_kind(
    has_battery: bool, device_model: Optional[str], cpu_model: str
) -> str:
    if device_model and "raspberry pi" in device_model.lower():
        return "sbc"
    if has_battery:
        return "laptop"
    if re.search(r"xeon|epyc|threadripper", cpu_model, re.IGNORECASE):
        return "server"
    return "desktop"


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def _has_battery() -> bool:
    for supply in glob.glob("/sys/class/power_supply/*"):
        if _read(os.path.join(supply, "type")) == "Battery\n":
            return True
    return False


def _physical_cores() -> int:
    text = _read("/proc/cpuinfo") or ""
    cores = set()
    for block in text.split("\n\n"):
        physical = re.search(r"physical id\s*:\s*(\d+)", block)
        core = re.search(r"core id\s*:\s*(\d+)", block)
        if physical and core:
            cores.add((physical.group(1), core.group(1)))
    return len(cores)


def _nvidia_gpu() -> tuple[Optional[str], Optional[float]]:
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if out.returncode != 0 or not out.stdout.strip():
        return None, None
    first = out.stdout.strip().splitlines()[0]
    name, _, memory = first.rpartition(",")
    try:
        vram = round(float(memory.strip()) / 1024, 1)
    except ValueError:
        vram = None
    return name.strip() or None, vram


def detect() -> Hardware:
    """Detect the machine we are on."""
    meminfo = _read("/proc/meminfo")
    if meminfo:
        total_ram, available_ram = parse_meminfo(meminfo)
    else:  # pragma: no cover - non-Linux fallback, exercised by hand only
        total_ram, available_ram = _macos_memory()

    cpuinfo = _read("/proc/cpuinfo")
    if cpuinfo:
        cpu_model, logical_cores = parse_cpuinfo(cpuinfo)
    else:  # pragma: no cover
        cpu_model, logical_cores = platform.processor(), os.cpu_count() or 1

    device_model = None
    device_tree = _read("/proc/device-tree/model")
    if device_tree:
        device_model = parse_device_tree_model(device_tree)

    gpu, vram = _nvidia_gpu()
    machine_kind = detect_machine_kind(_has_battery(), device_model, cpu_model)

    return Hardware(
        cpu_model=cpu_model or (device_model or "unknown CPU"),
        physical_cores=_physical_cores() or logical_cores,
        logical_cores=logical_cores,
        total_ram_gb=total_ram,
        available_ram_gb=available_ram,
        machine_kind=machine_kind,
        device_model=device_model,
        gpu=gpu,
        gpu_vram_gb=vram,
        os_name=f"{platform.system()} {platform.release()}".strip(),
        arch=platform.machine(),
    )


def _macos_memory() -> tuple[float, float]:  # pragma: no cover - macOS only
    try:
        total = int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10
            ).stdout.strip()
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0, 0.0
    gb = round(total / 1024**3, 2)
    return gb, gb
