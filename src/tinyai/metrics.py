from __future__ import annotations
from dataclasses import asdict, dataclass
import os
import platform
import resource
import subprocess
import sys
import time

_GIT_TIMEOUT_SECONDS = 2.0

@dataclass(frozen=True)
class Timing:
    elapsed_seconds: float

    @property
    def milliseconds(self) -> float:
        return self.elapsed_seconds * 1000.0

class Timer:
    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_args: object) -> None:
        self.elapsed_seconds = time.perf_counter() - self._start

def cpu_count() -> int:
    return os.cpu_count() or 1

def peak_rss_bytes() -> int:
    """Peak resident set size of this process, in bytes.

    ``ru_maxrss`` is reported in bytes on macOS and in kilobytes on Linux.
    The value is a process-wide high-water mark: it never decreases, so a
    difference between two calls is a lower bound on what happened in between.
    """
    usage = resource.getrusage(resource.RUSAGE_SELF)
    scale = 1 if sys.platform == "darwin" else 1024
    return int(usage.ru_maxrss) * scale

@dataclass(frozen=True)
class RuntimeInfo:
    """Hardware and runtime description recorded with every benchmark."""

    platform: str
    machine: str
    processor: str
    cpu_model: str | None
    cpu_count: int
    total_ram_bytes: int | None
    python_version: str
    numpy_version: str | None
    tinyai_version: str
    git_commit: str | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

def runtime_info() -> RuntimeInfo:
    return RuntimeInfo(
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        cpu_model=_cpu_model(),
        cpu_count=cpu_count(),
        total_ram_bytes=total_ram_bytes(),
        python_version=platform.python_version(),
        numpy_version=_numpy_version(),
        tinyai_version=_tinyai_version(),
        git_commit=git_commit(),
    )

def total_ram_bytes() -> int | None:
    """Total physical memory in bytes, or None if it cannot be determined."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        pass
    if sys.platform == "darwin":
        value = _run(["sysctl", "-n", "hw.memsize"])
        if value is not None and value.isdigit():
            return int(value)
    return None

def git_commit(repo_path: str | None = None) -> str | None:
    """Current git commit hash, or None outside a working repository."""
    root = repo_path or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return _run(["git", "rev-parse", "HEAD"], cwd=root)

def _cpu_model() -> str | None:
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None

def _numpy_version() -> str | None:
    try:
        import numpy
    except ImportError:
        return None
    return str(numpy.__version__)

def _tinyai_version() -> str:
    try:
        from importlib.metadata import version
        return version("tinyai-runtime")
    except Exception:
        return "unknown"

def _run(command: list[str], *, cwd: str | None = None) -> str | None:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None
