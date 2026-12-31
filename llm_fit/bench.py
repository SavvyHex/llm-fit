"""Drive llama.cpp and turn what it reports into run records.

Two backends, in order of preference:

* ``llama-bench``: the bundled micro-benchmark. It reports prompt-processing and
  generation throughput directly, which is exactly what we want.
* ``llama-server`` plus a timed ``/completion`` call: a fallback for machines
  where only the server binary is installed. Throughput comes from the server's
  own timings block.

Nothing here estimates anything. If a number is not reported by llama.cpp it is
left as None and shows up as a dash in the leaderboard.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

from . import hardware as hw
from .models import ModelMeta, infer
from .store import RunResult

PROMPT_TOKENS = 512
GEN_TOKENS = 128
DEFAULT_REPEATS = 3
DEFAULT_CONTEXTS = (2048, 4096)
SAMPLE_INTERVAL_S = 0.2


class LlamaCppMissing(RuntimeError):
    """Neither llama-bench nor llama-server could be found."""


@dataclass
class BenchOutput:
    pp_tok_s: Optional[float]
    tg_tok_s: Optional[float]
    tool: str
    tool_version: Optional[str] = None
    file_size_gb: Optional[float] = None
    ram_peak_gb: Optional[float] = None
    wall_time_s: Optional[float] = None


def find_binary(name: str, env_var: str) -> Optional[str]:
    """Locate a llama.cpp binary: env override, PATH, then common build dirs."""
    override = os.environ.get(env_var)
    if override:
        if os.path.isfile(override) and os.access(override, os.X_OK):
            return override
        found = shutil.which(override)
        if found:
            return found
        raise FileNotFoundError(f"{env_var}={override} is not an executable")
    found = shutil.which(name)
    if found:
        return found
    for prefix in ("/usr/local/bin", "/usr/bin", os.path.expanduser("~/llama.cpp/build/bin")):
        candidate = os.path.join(prefix, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


class PeakRSS:
    """Poll a process's high-water RSS while it runs, in GiB.

    Reads VmHWM from /proc, which the kernel keeps as the peak for the process
    lifetime, so a 200 ms sample still catches short spikes. On systems without
    /proc this silently reports nothing rather than inventing a number.
    """

    def __init__(self, pid: int, interval: float = SAMPLE_INTERVAL_S) -> None:
        self.pid = pid
        self.interval = interval
        self.peak_kb = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _read(self) -> int:
        try:
            with open(f"/proc/{self.pid}/status", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1])
        except (OSError, ValueError, IndexError):
            return 0
        return 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_kb = max(self.peak_kb, self._read())
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakRSS":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.peak_kb = max(self.peak_kb, self._read())

    @property
    def gib(self) -> Optional[float]:
        return round(self.peak_kb / 1024 / 1024, 3) if self.peak_kb else None


def parse_llama_bench(payload: str) -> dict:
    """Pull prompt/generation throughput out of `llama-bench -o json`."""
    data = json.loads(payload)
    if isinstance(data, dict):
        data = [data]
    out: dict = {"pp_tok_s": None, "tg_tok_s": None, "tool_version": None, "file_size_gb": None}
    for entry in data:
        test = str(entry.get("test", ""))
        avg = entry.get("avg_ts")
        if avg is None:
            continue
        if test.startswith("pp"):
            out["pp_tok_s"] = round(float(avg), 2)
        elif test.startswith("tg"):
            out["tg_tok_s"] = round(float(avg), 2)
        commit = entry.get("build_commit") or entry.get("build_number")
        if commit and not out["tool_version"]:
            out["tool_version"] = str(commit)
        size = entry.get("model_size")
        if size and not out["file_size_gb"]:
            out["file_size_gb"] = round(float(size) / 1024**3, 3)
    return out


def run_llama_bench(
    model_path: str,
    context_len: int,
    threads: Optional[int] = None,
    repeats: int = DEFAULT_REPEATS,
    timeout: int = 1800,
) -> BenchOutput:
    binary = find_binary("llama-bench", "LLM_FIT_LLAMA_BENCH")
    if not binary:
        raise LlamaCppMissing("llama-bench not found; set LLM_FIT_LLAMA_BENCH or install llama.cpp")
    cmd = [
        binary, "-m", model_path,
        "-p", str(PROMPT_TOKENS), "-n", str(GEN_TOKENS),
        "-r", str(repeats), "-c", str(context_len), "-o", "json",
    ]
    if threads:
        cmd += ["-t", str(threads)]

    started = time.monotonic()
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    with PeakRSS(process.pid) as monitor:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
            raise TimeoutError(f"llama-bench timed out after {timeout}s on {model_path}")
    wall = round(time.monotonic() - started, 2)
    if process.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({process.returncode}): {stderr.strip()[:500]}")

    parsed = parse_llama_bench(stdout)
    if parsed["tg_tok_s"] is None:
        raise RuntimeError(f"llama-bench produced no generation timing: {stdout[:300]}")
    return BenchOutput(
        pp_tok_s=parsed["pp_tok_s"],
        tg_tok_s=parsed["tg_tok_s"],
        tool="llama-bench",
        tool_version=parsed["tool_version"],
        file_size_gb=parsed["file_size_gb"],
        ram_peak_gb=monitor.gib,
        wall_time_s=wall,
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(port: int, process: subprocess.Popen, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("llama-server exited before becoming ready")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


def run_llama_server(
    model_path: str,
    context_len: int,
    threads: Optional[int] = None,
    n_predict: int = GEN_TOKENS,
    timeout: int = 1800,
) -> BenchOutput:
    binary = find_binary("llama-server", "LLM_FIT_LLAMA_SERVER")
    if not binary:
        raise LlamaCppMissing("llama-server not found; set LLM_FIT_LLAMA_SERVER or install llama.cpp")
    port = _free_port()
    cmd = [binary, "-m", model_path, "-c", str(context_len), "--port", str(port)]
    if threads:
        cmd += ["-t", str(threads)]

    started = time.monotonic()
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        with PeakRSS(process.pid) as monitor:
            _wait_for_server(port, process)
            body = json.dumps(
                {"prompt": "The quick brown fox", "n_predict": n_predict, "temperature": 0}
            ).encode()
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode())
        wall = round(time.monotonic() - started, 2)
        timings = payload.get("timings") or {}
        tg = timings.get("predicted_per_second")
        pp = timings.get("prompt_per_second")
        if tg is None:
            raise RuntimeError("llama-server returned no generation timing")
        return BenchOutput(
            pp_tok_s=round(float(pp), 2) if pp else None,
            tg_tok_s=round(float(tg), 2),
            tool="llama-server",
            tool_version=_server_version(binary),
            file_size_gb=round(os.path.getsize(model_path) / 1024**3, 3),
            ram_peak_gb=monitor.gib,
            wall_time_s=wall,
        )
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()


def _server_version(binary: str) -> Optional[str]:
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(b\d{3,})", out.stdout + out.stderr)
    return match.group(1) if match else None


def available_backend() -> Optional[str]:
    if find_binary("llama-bench", "LLM_FIT_LLAMA_BENCH"):
        return "llama-bench"
    if find_binary("llama-server", "LLM_FIT_LLAMA_SERVER"):
        return "llama-server"
    return None


def measure(
    model_path: str,
    context_len: int,
    threads: Optional[int] = None,
    repeats: int = DEFAULT_REPEATS,
    backend: str = "auto",
    timeout: int = 1800,
) -> BenchOutput:
    """Measure one model at one context length, using the best available backend."""
    if backend in ("auto", "llama-bench"):
        if backend == "llama-bench" or find_binary("llama-bench", "LLM_FIT_LLAMA_BENCH"):
            return run_llama_bench(model_path, context_len, threads, repeats, timeout)
    return run_llama_server(model_path, context_len, threads, timeout=timeout)


def make_run(
    machine: hw.Hardware,
    model: ModelMeta,
    context_len: int,
    result: BenchOutput,
    threads: Optional[int] = None,
) -> RunResult:
    return RunResult(
        hardware_class=machine.hardware_class,
        cpu_model=machine.cpu_model,
        physical_cores=machine.physical_cores,
        logical_cores=machine.logical_cores,
        total_ram_gb=machine.total_ram_gb,
        model_name=model.name,
        params_b=model.params_b,
        quant=model.quant,
        context_len=context_len,
        tool=result.tool,
        tool_version=result.tool_version,
        device_model=machine.device_model,
        gpu=machine.gpu,
        gpu_vram_gb=machine.gpu_vram_gb,
        os_name=machine.os_name,
        file_size_gb=result.file_size_gb,
        threads=threads,
        pp_tok_s=result.pp_tok_s,
        tg_tok_s=result.tg_tok_s,
        ram_peak_gb=result.ram_peak_gb,
        wall_time_s=result.wall_time_s,
        synthetic=False,
    )


def bench_model(
    machine: hw.Hardware,
    model_path: str,
    contexts: tuple[int, ...] = DEFAULT_CONTEXTS,
    threads: Optional[int] = None,
    repeats: int = DEFAULT_REPEATS,
    backend: str = "auto",
    params_b: Optional[float] = None,
    quant: Optional[str] = None,
) -> list[RunResult]:
    """Benchmark one model across context lengths and return run records."""
    meta = infer(model_path, params_b=params_b, quant=quant)
    runs = []
    for context_len in contexts:
        output = measure(model_path, context_len, threads, repeats, backend)
        runs.append(make_run(machine, meta, context_len, output, threads))
    return runs
