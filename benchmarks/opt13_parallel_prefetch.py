"""Run a local sequential-vs-parallel latency comparison.

Example:
    python benchmarks/opt13_parallel_prefetch.py --items 16 --latency-ms 20 --concurrency 8

This is a synthetic harness. Its output measures the current machine/run only;
it is not a production-service latency claim.
"""
import argparse
import asyncio
import json
import time

from heavenzfire.optimization.parallel_prefetch import parallel_prefetch


async def main(items: int, latency_ms: float, concurrency: int) -> dict:
    async def fetch(item: int) -> int:
        await asyncio.sleep(latency_ms / 1000.0)
        return item

    values = list(range(items))

    started = time.perf_counter()
    sequential = [await fetch(item) for item in values]
    sequential_seconds = time.perf_counter() - started

    started = time.perf_counter()
    parallel = await parallel_prefetch(values, fetch, max_concurrency=concurrency)
    parallel_seconds = time.perf_counter() - started

    if sequential != parallel:
        raise AssertionError("sequential and parallel outputs differ")

    return {
        "items": items,
        "simulated_per_item_latency_ms": latency_ms,
        "max_concurrency": concurrency,
        "sequential_elapsed_ms": round(sequential_seconds * 1000, 3),
        "parallel_elapsed_ms": round(parallel_seconds * 1000, 3),
        "speedup": round(sequential_seconds / parallel_seconds, 3)
        if parallel_seconds else None,
        "outputs_match": True,
        "environment": "synthetic asyncio.sleep benchmark; not production telemetry",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=16)
    parser.add_argument("--latency-ms", type=float, default=20.0)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    if args.items < 0 or args.latency_ms < 0 or args.concurrency < 1:
        parser.error("items/latency-ms must be non-negative and concurrency >= 1")
    print(json.dumps(asyncio.run(main(args.items, args.latency_ms, args.concurrency)), indent=2))
