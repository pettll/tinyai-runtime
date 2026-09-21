from __future__ import annotations
from dataclasses import dataclass
import os
import time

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
