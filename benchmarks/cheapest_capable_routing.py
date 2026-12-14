"""Deterministic microbenchmark: priority-first baseline vs cost-first selector."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

# Make repository-root imports work when invoked as a script from any cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frankenstein.cheapest_capable import CheapestCapableRouter, PricedSeat, SelectionRequest


def build_seats(count: int = 128):
    return [
        PricedSeat(
            seat_id=f"seat-{i:03d}", provider="bench", model=f"model-{i:03d}",
            adapter_key=f"adapter-{i:03d}", local=True,
            tasks=frozenset({"general"}), capabilities=frozenset({"text", "json"}),
            input_microusd_per_1k=(i % 17) + 1,
            output_microusd_per_1k=(i % 23) + 1, priority=i,
        )
        for i in range(count)
    ]


def priority_first(seats, request):
    eligible = [
        s for s in seats
        if s.enabled and request.task_type in s.tasks
        and request.required_capabilities.issubset(s.capabilities)
        and s.input_microusd_per_1k is not None
        and s.output_microusd_per_1k is not None
    ]
    return min(eligible, key=lambda s: (s.priority, s.seat_id)).seat_id


def sample(fn, iterations: int = 5000):
    values = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        fn()
        values.append(time.perf_counter_ns() - start)
    values.sort()
    return {
        "iterations": iterations,
        "median_ns": int(statistics.median(values)),
        "p95_ns": int(values[int(len(values) * 0.95) - 1]),
    }


def main():
    seats = build_seats()
    request = SelectionRequest(required_capabilities=frozenset({"text", "json"}))
    router = CheapestCapableRouter(seats)
    before = sample(lambda: priority_first(seats, request))
    after = sample(lambda: router.select(request))
    print(json.dumps({
        "benchmark": "cheapest-capable-routing",
        "scope": "in-process selection only; synthetic registry",
        "seat_count": len(seats),
        "baseline_priority_first": before,
        "cost_first": after,
        "selected_cost_first_seat": router.select(request).seat_id,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
