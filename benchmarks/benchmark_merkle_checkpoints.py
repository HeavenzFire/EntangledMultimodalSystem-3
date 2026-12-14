"""OPT#17 local microbenchmark; observations only, no speed threshold.

Run from repository root:
  python benchmarks/benchmark_merkle_checkpoints.py --records 1000 --repeats 5
"""
from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from src.heavenzfire.memory_ledger import MemoryLedger
from src.heavenzfire.merkle_checkpoints import MerkleCheckpointStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.records < 1 or args.repeats < 1:
        parser.error("records and repeats must be positive")

    append_samples = []
    checkpoint_samples = []
    verify_samples = []
    for _ in range(args.repeats):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.sqlite3"
            ledger = MemoryLedger(path)
            records = [
                {"subject_ref": "bench:opt17", "memory_type": "event",
                 "payload": {"ordinal": index, "body": "x" * 96}}
                for index in range(args.records)
            ]
            started = time.perf_counter()
            ledger.append_many(records)
            append_samples.append(time.perf_counter() - started)

            store = MerkleCheckpointStore(path)
            started = time.perf_counter()
            store.create_checkpoint()
            checkpoint_samples.append(time.perf_counter() - started)

            started = time.perf_counter()
            result = store.verify()
            verify_samples.append(time.perf_counter() - started)
            if result["ledger_entries"] != args.records or result["checkpoints"] != 1:
                raise RuntimeError("checkpoint verification count mismatch")

    for name, samples in (
        ("append_many", append_samples),
        ("checkpoint_create", checkpoint_samples),
        ("checkpoint_verify", verify_samples),
    ):
        median = statistics.median(samples)
        print(f"{name},records={args.records},repeats={args.repeats},"
              f"median_seconds={median:.6f}")


if __name__ == "__main__":
    main()
