"""Reproducible microbenchmark: uncached selector vs bounded route cache.

Run: python benchmarks/latency_routing_cache.py --iterations 20000
This measures in-process decision overhead only, not network/model latency.
"""
import argparse
import json
import statistics
import time

from src.latency_routing import RouteCache, RouteCandidate, RouteSelector


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=20000)
    args = parser.parse_args()
    candidates = [RouteCandidate(f"worker-{i:02d}", frozenset({"text", "json"}), i) for i in range(16)]
    uncached = RouteSelector(candidates, cache=RouteCache(max_entries=32))
    cached = RouteSelector(candidates, cache=RouteCache(max_entries=32))
    # Warm only optimized cache; both execute identical routing metadata and candidates.
    cached.select("completion", ("text",), ("json",))
    samples = {"baseline_uncached": [], "optimized_cached": []}
    for label, selector in (("baseline_uncached", uncached), ("optimized_cached", cached)):
        for _ in range(args.iterations):
            start = time.perf_counter_ns()
            (selector.select_uncached("completion", ("text",), ("json",)) if label == "baseline_uncached" else selector.select("completion", ("text",), ("json",)))
            samples[label].append(time.perf_counter_ns() - start)
    report = {}
    for label, values in samples.items():
        report[label] = {"p50_ns": int(statistics.median(values)),
                         "p95_ns": int(percentile(values, .95)),
                         "mean_ns": int(statistics.mean(values)),
                         "ops_per_second": round(1e9 / statistics.mean(values), 1)}
    report["iterations_per_mode"] = args.iterations
    report["cache_stats"] = cached.cache.stats().__dict__
    report["scope"] = "in-process route decision microbenchmark; excludes network/model execution"
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__": main()
