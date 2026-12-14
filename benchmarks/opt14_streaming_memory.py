"""Reproducible peak-memory and elapsed-time comparison for OPT#14.

Run from the repository root:
    python benchmarks/opt14_streaming_memory.py --records 20000 --chunk-bytes 4096
Numbers are observational; no performance claim is encoded as a test.
"""
from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimizations.opt14_streaming_memory import parse_chunks


def chunks(payload: bytes, chunk_bytes: int):
    for start in range(0, len(payload), chunk_bytes):
        yield memoryview(payload)[start : start + chunk_bytes]


def measure(label, operation):
    tracemalloc.start()
    started = time.perf_counter()
    count = operation()
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"mode": label, "records": count, "seconds": elapsed, "peak_bytes": peak}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=20000)
    parser.add_argument("--chunk-bytes", type=int, default=4096)
    args = parser.parse_args()
    if args.records < 1 or args.chunk_bytes < 1:
        parser.error("records and chunk-bytes must be positive")

    payload = b"".join(
        (json.dumps({"id": i, "value": "x" * 64}, separators=(",", ":")) + "\n").encode()
        for i in range(args.records)
    )

    baseline = measure(
        "materialize-all",
        lambda: len([json.loads(line) for line in payload.splitlines()]),
    )
    streaming = measure(
        "bounded-stream",
        lambda: sum(1 for _ in parse_chunks(chunks(payload, args.chunk_bytes))),
    )
    print(json.dumps({
        "input_bytes": len(payload),
        "record_limit_bytes": 1_048_576,
        "results": [baseline, streaming],
        "peak_memory_ratio_baseline_over_streaming": (
            baseline["peak_bytes"] / streaming["peak_bytes"]
            if streaming["peak_bytes"] else None
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
