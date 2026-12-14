"""Synthetic repeat-check benchmark; run with: python benchmark.py

Zachary Dakota Hulse — OPT#29. Results are local microbenchmark observations,
not console, browser, service-worker, internet, or production measurements.
"""
from statistics import median
from time import perf_counter

from readiness_gate import DEFAULT_WORKERS, ReadinessGate, Vote, evaluate_readiness


def sample(fn, rounds=1000):
    timings = []
    for _ in range(rounds):
        start = perf_counter()
        fn()
        timings.append(perf_counter() - start)
    return median(timings)


def main():
    votes = {worker: Vote.ALLOW for worker in DEFAULT_WORKERS}
    gate = ReadinessGate()
    gate.evaluate(votes)  # warm the one-entry snapshot cache
    baseline = sample(lambda: evaluate_readiness(votes))
    cached = sample(lambda: gate.evaluate(votes))
    print(f"rounds=1000 workers=16")
    print(f"uncached_median_ms={baseline * 1000:.6f}")
    print(f"cached_median_ms={cached * 1000:.6f}")
    if cached > 0:
        print(f"observed_ratio_uncached_over_cached={baseline / cached:.3f}x")
    print("qualification=synthetic local microbenchmark; not production evidence")


if __name__ == "__main__":
    main()
