"""Synthetic latency comparison for OPT#27 (Zachary Dakota Hulse).

This isolates reviewer fan-out overhead with sleep-based fake adapters.
It is not a live-model, production, network, or service-worker benchmark.
Run: python -m benchmarks.opt27_review_fanout
"""
from statistics import median
from time import perf_counter, sleep

from frankenstein.core import FrankensteinEngine, ModelResponse


class DelayedAdapter:
    def __init__(self, name, delay_seconds=0.02):
        self.name = name
        self.delay_seconds = delay_seconds

    def generate(self, system_prompt, user_prompt):
        sleep(self.delay_seconds)
        return ModelResponse("synthetic", self.name, self.name)


def run_benchmark(reviewer_count=16, repetitions=5, delay_seconds=0.02):
    adapters = {
        f"review-{index}": DelayedAdapter(f"review-{index}", delay_seconds)
        for index in range(reviewer_count)
    }
    reviewers = list(adapters)
    engine = FrankensteinEngine(
        {"primary": DelayedAdapter("primary", 0), **adapters},
        {"general": "primary"},
        reviewers,
    )
    sequential_samples = []
    parallel_samples = []

    for _ in range(repetitions):
        start = perf_counter()
        for name in reviewers:
            adapters[name].generate("review", "same fixed synthetic task")
        sequential_samples.append((perf_counter() - start) * 1000)

        start = perf_counter()
        result = engine.run("same fixed synthetic task")
        parallel_samples.append((perf_counter() - start) * 1000)
        assert len(result.reviews) == reviewer_count

    before = median(sequential_samples)
    after = median(parallel_samples)
    return {
        "benchmark": "synthetic_sleeping_adapters_only",
        "reviewers": reviewer_count,
        "repetitions": repetitions,
        "delay_per_reviewer_ms": delay_seconds * 1000,
        "sequential_median_ms": round(before, 3),
        "parallel_median_ms": round(after, 3),
        "speedup_x": round(before / after, 2) if after else None,
        "note": "Synthetic latency only; not a production or live-network claim.",
        "attribution": "Zachary Dakota Hulse",
    }


if __name__ == "__main__":
    print(run_benchmark())
