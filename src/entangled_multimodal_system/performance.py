"""Dependency-free, privacy-preserving performance measurements for Unified Field.

This module measures callable latency and process-local allocation peaks. It does not
send telemetry or serialize benchmark inputs/results beyond aggregate measurements.
"""
from __future__ import annotations

import platform
import statistics
import sys
import time
import tracemalloc
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional


def _percentile(samples: list[float], percentile: float) -> float:
    """Return the nearest-rank percentile (1..100) for non-empty samples."""
    if not samples:
        raise ValueError("samples must not be empty")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(samples)
    rank = max(1, int((percentile / 100.0) * len(ordered) + 0.999999))
    return ordered[rank - 1]


def build_performance_event(metrics: Dict[str, Any], *, source: str = "uf-19-performance") -> Dict[str, Any]:
    """Build a versioned aggregate-only event; never include benchmark input data."""
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")
    return {
        "schema": "heavenzfire.event.v1",
        "event_id": str(uuid.uuid4()),
        "event_type": "performance.sample.completed",
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "payload": {"metrics": dict(metrics)},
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
    """
    if not callable(operation):
        raise TypeError("operation must be callable")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be a non-negative integer")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if validator is not None and not callable(validator):
        raise TypeError("validator must be callable")

    for _ in range(warmups):
        result = operation()
        if validator is not None and validator(result) is not True:
            raise AssertionError("warmup result failed validation")

    samples_ms = []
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
