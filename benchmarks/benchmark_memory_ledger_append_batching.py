"""Reproducible microbenchmark for MemoryLedger append transaction batching.

Run from repository root:
  python benchmarks/benchmark_memory_ledger_append_batching.py --records 1000 --repeats 5

This compares the public single-record API (one commit per record) with append_many
(one commit per batch). It reports observations; it deliberately enforces no speed
threshold because filesystem, SQLite, CPU, and storage durability differ by host.
"""
from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from src.heavenzfire.memory_ledger import MemoryLedger


def workload(ledger: MemoryLedger, count: int, batch_size: int) -> float:
    records = [
        {"subject_ref": "bench:opt6", "memory_type": "benchmark",
         "payload": {"ordinal": index, "value": "x" * 96}}
        for index in range(count)
    ]
    started = time.perf_counter()
    if batch_size == 1:
        for record in records:
            ledger.append(**record)
    else:
        for offset in range(0, count, batch_size):
            ledger.append_many(records[offset:offset + batch_size])
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128])
    args = parser.parse_args()
    if args.records < 1 or args.repeats < 1 or any(size < 1 for size in args.batch_sizes):
        parser.error("records, repeats, and batch sizes must be positive")

    print("mode,batch_size,records,repeats,median_seconds,records_per_second")
    for batch_size in args.batch_sizes:
        samples = []
        for _ in range(args.repeats):
            with tempfile.TemporaryDirectory() as directory:
                ledger = MemoryLedger(Path(directory) / "ledger.sqlite3")
                elapsed = workload(ledger, args.records, batch_size)
                if ledger.verify()["entries"] != args.records:
                    raise RuntimeError("verification count mismatch")
                samples.append(elapsed)
        median = statistics.median(samples)
        rate = args.records / median if median else float("inf")
        print(f"{'single' if batch_size == 1 else 'batched'},{batch_size},"
              f"{args.records},{args.repeats},{median:.6f},{rate:.2f}")


if __name__ == "__main__":
    main()
