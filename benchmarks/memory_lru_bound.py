"""Compare unbounded dictionary growth with the byte-bounded route cache.

Run: python benchmarks/memory_lru_bound.py --entries 10000 --max-bytes 65536
The byte count is a deterministic repr-based estimate, not process RSS.
"""
import argparse
import json
import time

from src.latency_routing import RouteCache


def estimate(key, value):
    return len(repr(key).encode("utf-8")) + len(repr(value).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entries", type=int, default=10000)
    parser.add_argument("--max-bytes", type=int, default=65536)
    args = parser.parse_args()
    if args.entries < 1 or args.max_bytes < 1:
        parser.error("--entries and --max-bytes must be positive")

    unbounded = {}
    started = time.perf_counter_ns()
    for index in range(args.entries):
        key, value = ("route", index), "worker-" + str(index % 32)
        unbounded[key] = value
    unbounded_elapsed = time.perf_counter_ns() - started
    unbounded_bytes = sum(estimate(key, value) for key, value in unbounded.items())

    bounded = RouteCache(max_entries=args.entries, max_bytes=args.max_bytes, ttl_seconds=60)
    started = time.perf_counter_ns()
    for index in range(args.entries):
        key, value = ("route", index), "worker-" + str(index % 32)
        bounded.put(key, value)
    bounded_elapsed = time.perf_counter_ns() - started
    stats = bounded.stats()

    print(json.dumps({
        "workload_entries": args.entries,
        "baseline_unbounded": {
            "entries_retained": len(unbounded),
            "estimated_bytes": unbounded_bytes,
            "elapsed_ns": unbounded_elapsed,
        },
        "optimized_bounded": {
            "entries_retained": stats.size,
            "estimated_bytes": stats.estimated_bytes,
            "max_bytes": stats.max_bytes,
            "evictions": stats.evictions,
            "rejected_oversize": stats.rejected_oversize,
            "elapsed_ns": bounded_elapsed,
        },
        "scope": "repr-based key/value byte estimate; excludes Python object overhead and process RSS",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
