"""Reproducible microbenchmark for full vs incremental ledger verification."""
from __future__ import annotations
import argparse
import statistics
import tempfile
import time
from pathlib import Path
from heavenzfire_memory_ledger import MemoryLedger
from heavenzfire_incremental_verify import verify_incremental

def median_seconds(call, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples)

def run(events: int, repeats: int) -> dict[str, float | int]:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "benchmark.jsonl"
        ledger = MemoryLedger(path)
        for number in range(events):
            ledger.append(actor="benchmark", event_type="benchmark.recorded",
                payload={"n": number, "label": "x" * 64}, event_id=f"event-{number}",
                timestamp="2026-12-14T00:00:00Z")
        full = median_seconds(ledger.verify, repeats)
        verify_incremental(path, force_full=True)
        cached = median_seconds(lambda: verify_incremental(path), repeats)
        old_size = path.stat().st_size
        ledger.append(actor="benchmark", event_type="benchmark.recorded",
            payload={"n": events, "label": "suffix"}, event_id=f"event-{events}",
            timestamp="2026-12-14T00:00:01Z")
        suffix = median_seconds(lambda: verify_incremental(path), repeats)
        return {"events": events, "file_bytes_before_append": old_size,
            "full_median_seconds": full, "cached_median_seconds": cached,
            "incremental_suffix_median_seconds": suffix,
            "cached_speedup_x": (full / cached) if cached else 0.0}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(run(args.events, args.repeats))
