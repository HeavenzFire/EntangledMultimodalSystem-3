"""Compare sequential and bounded dispatch on local CPU and blocking-I/O stubs.

Neither workload calls a model, network, or production service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

from swarm_dispatch import dispatch_batched


def cpu_work(item: int, payload_bytes: int) -> str:
    payload = item.to_bytes(8, "big") + (b"x" * payload_bytes)
    return hashlib.sha256(payload).hexdigest()


def blocking_work(item: int, delay_seconds: float) -> str:
    if delay_seconds:
        time.sleep(delay_seconds)
    return hashlib.sha256(item.to_bytes(8, "big")).hexdigest()


def measure(callable_):
    start = time.perf_counter()
    result = callable_()
    return result, time.perf_counter() - start


def compare(name, inputs, worker, args):
    sequential, sequential_s = measure(lambda: [worker(item) for item in inputs])
    report, batched_s = measure(lambda: dispatch_batched(
        inputs, worker, max_workers=args.workers, batch_size=args.batch_size
    ))
    batched = [item.value for item in report.results]
    if sequential != batched or report.failed:
        raise SystemExit(f"{name}: correctness check failed")
    return {
        "workload": name,
        "items": len(inputs),
        "sequential_seconds": round(sequential_s, 6),
        "batched_seconds": round(batched_s, 6),
        "sequential_items_per_second": round(len(inputs) / sequential_s, 2),
        "batched_items_per_second": round(len(inputs) / batched_s, 2),
        "throughput_ratio_batched_over_sequential": round(sequential_s / batched_s, 4),
        "batch_count": report.batch_count,
        "max_in_flight": report.max_in_flight,
        "results_identical": True,
        "failures": report.failed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=1000)
    parser.add_argument("--payload-bytes", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--delay-ms", type=float, default=1.0)
    args = parser.parse_args()
    if args.items < 1 or args.payload_bytes < 0 or args.delay_ms < 0:
        parser.error("items must be positive; payload-bytes and delay-ms must be non-negative")

    inputs = list(range(args.items))
    cpu = compare("cpu_sha256_stub", inputs,
                  lambda item: cpu_work(item, args.payload_bytes), args)
    blocking = compare("synthetic_blocking_wait_stub", inputs,
                       lambda item: blocking_work(item, args.delay_ms / 1000), args)
    print(json.dumps({
        "environment": "local_python_microbenchmark",
        "not_measured": ["model inference", "network I/O", "production swarm", "end_to_end latency"],
        "workers": args.workers,
        "batch_size": args.batch_size,
        "payload_bytes": args.payload_bytes,
        "synthetic_delay_ms": args.delay_ms,
        "comparisons": [cpu, blocking],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
