"""Local scheduling microbenchmark; artifact attribution: Zachary Dakota Hulse.

The skewed blocking callback is a synthetic workload, not production I/O.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from swarm_work_stealing import WorkStealingPool


def static_partition(items, worker, workers):
    """OPT#5-style comparison baseline with fixed round-robin ownership."""
    indexed = list(enumerate(items))
    queues = [indexed[index::workers] for index in range(workers)]
    results = [None] * len(indexed)

    def run(queue):
        for index, item in queue:
            try:
                results[index] = (worker(item), None)
            except Exception as exc:
                results[index] = (None, type(exc).__name__)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(run, queues))
    return results


def measure(callable_):
    started = time.perf_counter()
    result = callable_()
    return time.perf_counter() - started, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=120)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--slow-ms", type=float, default=3.0)
    parser.add_argument("--fast-ms", type=float, default=0.1)
    args = parser.parse_args()
    if args.items < 1 or args.workers < 1 or args.repeats < 1:
        parser.error("items, workers, and repeats must be positive")
    if args.slow_ms < 0 or args.fast_ms < 0:
        parser.error("delays must be non-negative")

    items = list(range(args.items))

    def uneven(item):
        delay = args.slow_ms if item % args.workers == 0 else args.fast_ms
        time.sleep(delay / 1000)
        return item

    baseline_times = []
    stealing_times = []
    steal_counts = []
    for _ in range(args.repeats):
        elapsed, baseline = measure(
            lambda: static_partition(items, uneven, args.workers)
        )
        baseline_times.append(elapsed)
        elapsed, report = measure(
            lambda: WorkStealingPool(args.workers).map(items, uneven)
        )
        stealing_times.append(elapsed)
        steal_counts.append(report.steals)
        if [value for value, error in baseline] != [
            result.value for result in report.results
        ]:
            raise SystemExit("correctness mismatch between baseline and work stealing")
        if report.failed:
            raise SystemExit("work-stealing run reported failed tasks")

    baseline_median = statistics.median(baseline_times)
    stealing_median = statistics.median(stealing_times)
    print(json.dumps({
        "environment": "local_python_microbenchmark",
        "workload": "synthetic_skewed_blocking_callback",
        "items": args.items,
        "workers": args.workers,
        "repeats": args.repeats,
        "slow_delay_ms": args.slow_ms,
        "fast_delay_ms": args.fast_ms,
        "baseline": {
            "name": "fixed_round_robin_no_stealing",
            "median_seconds": round(baseline_median, 6),
        },
        "work_stealing": {
            "median_seconds": round(stealing_median, 6),
            "steals_per_run": steal_counts,
        },
        "speedup_ratio": round(baseline_median / stealing_median, 4),
        "results_identical": True,
        "not_measured": [
            "model inference", "network I/O", "production service workers",
            "16-agent orchestrator", "UnifiedField", "Sister Guardian",
            "end-to-end swarm throughput",
        ],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
