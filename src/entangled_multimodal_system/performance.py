"""Dependency-free, privacy-preserving performance measurements for Unified Field.

Measurements are local to this process. The event envelope contains only an
allow-listed aggregate schema; callers cannot attach arbitrary request/user data.
"""
from __future__ import annotations

import math
import platform
import re
import statistics
import sys
import time
import tracemalloc
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional


_TOP_LEVEL_METRICS = {
    "iterations", "warmups", "latency_ms", "throughput_ops_per_second",
    "tracemalloc_peak_bytes", "runtime", "measurement",
}
_LATENCY_KEYS = {"min", "mean", "p50", "p95", "p99", "max"}
_RUNTIME_KEYS = {"python", "implementation", "platform"}
_SOURCE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")


MAX_WARMUPS = 10_000
MAX_ITERATIONS = 100_000


def _percentile(samples: list[float], percentile: float) -> float:
    """Return the nearest-rank percentile (1..100) for non-empty samples."""
    if not samples:
        raise ValueError("samples must not be empty")
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)) or not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(samples)
    rank = max(1, math.ceil((percentile / 100.0) * len(ordered)))
    return ordered[rank - 1]


def _validate_aggregate_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Copy only known aggregate fields and reject arbitrary nested payloads."""
    unknown = set(metrics) - _TOP_LEVEL_METRICS
    if unknown:
        raise ValueError(f"unsupported performance metric fields: {sorted(unknown)}")
    clean = dict(metrics)
    for key in ("iterations", "warmups", "tracemalloc_peak_bytes"):
        if key in clean and (isinstance(clean[key], bool) or not isinstance(clean[key], int) or clean[key] < 0):
            raise ValueError(f"{key} must be a non-negative integer")
    if "throughput_ops_per_second" in clean:
        value = clean["throughput_ops_per_second"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("throughput_ops_per_second must be finite and non-negative")
    if "latency_ms" in clean:
        latency = clean["latency_ms"]
        if not isinstance(latency, dict) or set(latency) - _LATENCY_KEYS:
            raise ValueError("latency_ms must contain only recognized aggregate fields")
        for key, value in latency.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"latency_ms.{key} must be finite and non-negative")
        clean["latency_ms"] = dict(latency)
    if "runtime" in clean:
        runtime = clean["runtime"]
        if not isinstance(runtime, dict) or set(runtime) - _RUNTIME_KEYS:
            raise ValueError("runtime must contain only recognized runtime fields")
        if any(not isinstance(value, str) or len(value) > 160 for value in runtime.values()):
            raise ValueError("runtime fields must be bounded strings")
        clean["runtime"] = dict(runtime)
    if "measurement" in clean and clean["measurement"] != "process-local; warmups excluded; no external telemetry":
        raise ValueError("unsupported measurement descriptor")
    # Events intentionally omit runtime strings and descriptive text. Only
    # numeric aggregates cross the event boundary.
    return {key: value for key, value in clean.items() if key not in {"runtime", "measurement"}}


def build_performance_event(metrics: Dict[str, Any], *, source: str = "uf-19-performance") -> Dict[str, Any]:
    """Build a versioned aggregate-only event; never include benchmark input data."""
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")
    if not isinstance(source, str) or not _SOURCE_RE.fullmatch(source):
        raise ValueError("source must be a short identifier (letters, digits, dot, underscore, hyphen)")
    safe_metrics = _validate_aggregate_metrics(metrics)
    return {
        "schema": "heavenzfire.event.v1",
        "event_id": str(uuid.uuid4()),
        "event_type": "performance.sample.completed",
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "payload": {"metrics": safe_metrics},
    }


def benchmark_callable(
    operation: Callable[[], Any],
    *,
    warmups: int = 3,
    iterations: int = 30,
    validator: Optional[Callable[[Any], bool]] = None,
    source: str = "uf-19-performance",
) -> Dict[str, Any]:
    """Run a bounded benchmark and return aggregate latency, throughput and memory.

    Warmups are excluded from timing. A validator can enforce correctness on every
    measured result; a false result fails closed. Exceptions are intentionally raised.
    Existing process-wide tracemalloc sessions are preserved and are never stopped here.
    """
    if not callable(operation):
        raise TypeError("operation must be callable")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or not 0 <= warmups <= MAX_WARMUPS:
        raise ValueError(f"warmups must be an integer in [0, {MAX_WARMUPS}]")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= MAX_ITERATIONS:
        raise ValueError(f"iterations must be an integer in [1, {MAX_ITERATIONS}]")
    if validator is not None and not callable(validator):
        raise TypeError("validator must be callable")
    if not isinstance(source, str) or not _SOURCE_RE.fullmatch(source):
        raise ValueError("source must be a short identifier (letters, digits, dot, underscore, hyphen)")

    for _ in range(warmups):
        result = operation()
        if validator is not None and validator(result) is not True:
            raise AssertionError("warmup result failed validation")

    samples_ms = []
    owns_tracemalloc = not tracemalloc.is_tracing()
    if owns_tracemalloc:
        tracemalloc.start()
    try:
        _, baseline_peak = tracemalloc.get_traced_memory()
        for _ in range(iterations):
            started = time.perf_counter_ns()
            result = operation()
            elapsed_ns = time.perf_counter_ns() - started
            if validator is not None and validator(result) is not True:
                raise AssertionError("measured result failed validation")
            samples_ms.append(elapsed_ns / 1_000_000.0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if owns_tracemalloc:
            tracemalloc.stop()

    total_seconds = sum(samples_ms) / 1000.0
    metrics = {
        "iterations": iterations,
        "warmups": warmups,
        "latency_ms": {
            "min": min(samples_ms),
            "mean": statistics.fmean(samples_ms),
            "p50": _percentile(samples_ms, 50),
            "p95": _percentile(samples_ms, 95),
            "p99": _percentile(samples_ms, 99),
            "max": max(samples_ms),
        },
        "throughput_ops_per_second": iterations / total_seconds if total_seconds else 0.0,
        "tracemalloc_peak_bytes": max(0, peak - baseline_peak),
        "runtime": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "measurement": "process-local; warmups excluded; no external telemetry",
    }
    return {"metrics": metrics, "event": build_performance_event(metrics, source=source)}
