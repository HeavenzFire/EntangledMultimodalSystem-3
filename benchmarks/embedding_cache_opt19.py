"""Reproducible local microbenchmark for OPT#19. Author: Zachary Dakota Hulse.

This measures cache lookup overhead against an intentionally uncached callback.
It does not measure model inference, semantic quality, or production throughput.
Run: python benchmarks/embedding_cache_opt19.py
"""

import statistics
import time

from src.utils.embedding_cache import EmbeddingCache


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def main():
    iterations = 20000
    cache = EmbeddingCache(max_entries=16, ttl_seconds=3600)
    vector = tuple(float(index) / 128 for index in range(128))
    cache.set("benchmark-model", "revision-1", "same normalized input", vector)

    baseline = []
    cached = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        tuple(float(index) / 128 for index in range(128))
        baseline.append(time.perf_counter_ns() - start)

        start = time.perf_counter_ns()
        cache.get_or_compute(
            "benchmark-model", "revision-1", "same normalized input",
            lambda: tuple(float(index) / 128 for index in range(128)),
        )
        cached.append(time.perf_counter_ns() - start)

    before = statistics.median(baseline)
    after = statistics.median(cached)
    stats = cache.stats()
    print("OPT#19 local synthetic lookup benchmark")
    print("iterations:", iterations)
    print("baseline median ns:", int(before))
    print("cache-hit median ns:", int(after))
    print("median delta percent:", round((after - before) / before * 100, 2))
    print("p95 baseline ns:", percentile(baseline, 0.95))
    print("p95 cache-hit ns:", percentile(cached, 0.95))
    print("cache stats:", stats)


if __name__ == "__main__":
    main()
