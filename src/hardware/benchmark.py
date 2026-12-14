"""Bounded local CPU microbenchmark; results are never persisted or transmitted."""
from __future__ import annotations
import hashlib
import os
import platform
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Any

@dataclass(frozen=True)
class BenchmarkResult:
    workload: str
    iterations: int
    elapsed_seconds: float
    operations_per_second: float
    preset: str
    cpu_count: int
    python_version: str
    platform: str
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

def preset_from_benchmark(operations_per_second: float) -> str:
    if operations_per_second < 2500: return "economy"
    if operations_per_second < 10000: return "balanced"
    if operations_per_second < 30000: return "performance"
    return "maximum"

def benchmark_hardware(duration_seconds: float = 0.20, max_iterations: int = 500000,
                       clock: Callable[[], float] = time.perf_counter) -> BenchmarkResult:
    if duration_seconds <= 0: raise ValueError("duration_seconds must be positive")
    if max_iterations < 1: raise ValueError("max_iterations must be at least 1")
    duration = min(float(duration_seconds), 2.0)
    digest, count = b"heavenzfire-agent-53", 0
    start = clock()
    deadline = start + duration
    while count < max_iterations and clock() < deadline:
        digest = hashlib.sha256(digest + count.to_bytes(8, "big")).digest()
        count += 1
    elapsed = max(clock() - start, 1e-12)
    if not digest: raise RuntimeError("benchmark digest unexpectedly empty")
    rate = count / elapsed
    return BenchmarkResult("sha256_chain_cpu_proxy", count, round(elapsed, 6),
        round(rate, 2), preset_from_benchmark(rate), os.cpu_count() or 1,
        platform.python_version(), platform.system())
