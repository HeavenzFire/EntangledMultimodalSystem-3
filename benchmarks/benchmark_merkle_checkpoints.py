"""OPT#17 before/after microbenchmark; observations only, no speed threshold.

Run from repository root:
  python benchmarks/benchmark_merkle_checkpoints.py --records 1000 --repeats 5

Before = UF-02 append_many without checkpoint creation.
After = the same append_many batches with a Merkle checkpoint after each batch.
"""
from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from src.heavenzfire.memory_ledger import MemoryLedger
from src.heavenzfire.merkle_checkpoints import MerkleCheckpointStore


def run_case(records_count: int, batch_size: int, with_checkpoints: bool):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ledger.sqlite3"
        ledger = MemoryLedger(path)
        store = MerkleCheckpointStore(path) if with_checkpoints else None
        records = [
            {"subject_ref": "bench:opt17", "memory_type": "event",
             "payload": {"ordinal": index, "body": "x" * 96}}
            for index in range(records_count)
        ]
        append_seconds = 0.0
        checkpoint_seconds = 0.0
        for offset in range(0, records_count, batch_size):
            batch = records[offset:offset + batch_size]
            started = time.perf_counter()
            ledger.append_many(batch)
            append_seconds += time.perf_counter() - started
            if store is not None:
                started = time.perf_counter()
                store.create_checkpoint()
                checkpoint_seconds += time.perf_counter() - started

        started = time.perf_counter()
        if store is None:
            verification = ledger.verify()
        else:
            verification = store.verify()
        verify_seconds = time.perf_counter() - started
        if verification.get("entries", verification.get("ledger_entries")) != records_count:
            raise RuntimeError("verification count mismatch")
        return append_seconds, checkpoint_seconds, verify_seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.records < 1 or args.repeats < 1 or args.batch_size < 1:
        parser.error("records, repeats, and batch size must be positive")

    samples = {"before": [], "after": []}
    for _ in range(args.repeats):
        for label, enabled in (("before", False), ("after", True)):
            samples[label].append(run_case(args.records, args.batch_size, enabled))

    medians = {}
    for label in ("before", "after"):
        append = statistics.median(sample[0] for sample in samples[label])
        checkpoint = statistics.median(sample[1] for sample in samples[label])
        verify = statistics.median(sample[2] for sample in samples[label])
        medians[label] = (append, checkpoint, verify)
        total = append + checkpoint
        print(f"{label},records={args.records},batch_size={args.batch_size},"
              f"repeats={args.repeats},append_median_seconds={append:.6f},"
              f"checkpoint_median_seconds={checkpoint:.6f},"
              f"verify_median_seconds={verify:.6f},"
              f"append_records_per_second={args.records / append:.2f},"
              f"end_to_end_records_per_second={args.records / total:.2f}")

    before_total = medians["before"][0]
    after_total = medians["after"][0] + medians["after"][1]
    overhead = ((after_total / before_total) - 1.0) * 100.0 if before_total else 0.0
    print(f"checkpoint_write_overhead_percent={overhead:.2f}")


if __name__ == "__main__":
    main()
