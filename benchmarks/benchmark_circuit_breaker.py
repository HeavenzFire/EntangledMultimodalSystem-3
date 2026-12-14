"""Small reproducible microbenchmark for OPT#18.

Attribution: Zachary Dakota Hulse.
Run: python benchmarks/benchmark_circuit_breaker.py
Reports direct-call baseline, closed-breaker overhead, and open-state rejection.
"""
import json
import time

from src.core.routing.circuit_breaker import CircuitBreaker


def identity(value):
    return value + 1


def measure(iterations=100_000):
    start = time.perf_counter_ns()
    for index in range(iterations):
        identity(index)
    direct_ns = (time.perf_counter_ns() - start) / iterations

    breaker = CircuitBreaker(failure_threshold=1)
    start = time.perf_counter_ns()
    for index in range(iterations):
        breaker.call(identity, index)
    guarded_ns = (time.perf_counter_ns() - start) / iterations

    failing = CircuitBreaker(failure_threshold=1)
    try:
        failing.call(lambda: (_ for _ in ()).throw(RuntimeError("synthetic failure")))
    except RuntimeError:
        pass
    start = time.perf_counter_ns()
    rejected = 0
    for _ in range(iterations):
        try:
            failing.call(identity, 1)
        except RuntimeError:
            rejected += 1
    rejected_ns = (time.perf_counter_ns() - start) / iterations

    return {
        "iterations": iterations,
        "direct_ns_per_call": round(direct_ns, 1),
        "closed_breaker_ns_per_call": round(guarded_ns, 1),
        "closed_overhead_ns": round(guarded_ns - direct_ns, 1),
        "closed_overhead_percent": round((guarded_ns / direct_ns - 1) * 100, 1),
        "open_rejection_ns_per_call": round(rejected_ns, 1),
        "open_rejections": rejected,
        "note": "Microbenchmark only; compare on the same host/runtime.",
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, sort_keys=True))
