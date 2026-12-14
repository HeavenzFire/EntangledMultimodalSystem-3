"""Reproducible microbenchmark for full vs incremental ledger verification."""
from __future__ import annotations
import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from heavenzfire_memory_ledger import GENESIS, SCHEMA, MemoryLedger
from heavenzfire_incremental_verify import verify_incremental

def canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")

def create_fixture(path: Path, events: int) -> None:
    previous = GENESIS
    with open(path, "wb") as stream:
        for number in range(events):
            event = {"schema": SCHEMA, "event_id": f"event-{number}",
                "sequence": number + 1, "timestamp": "2026-12-14T00:00:00Z",
                "actor": "benchmark", "event_type": "benchmark.recorded",
                "payload": {"n": number, "label": "x" * 64}, "evidence": [],
                "prev_hash": previous}
            event["hash"] = hashlib.sha256(canonical(event)).hexdigest()
            stream.write(canonical(event) + b"\n")
            previous = event["hash"]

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
        create_fixture(path, events)
        ledger = MemoryLedger(path)
        file_bytes = path.stat().st_size
        full = median_seconds(ledger.verify, repeats)
        verify_incremental(path, force_full=True)
        cached = median_seconds(lambda: verify_incremental(path), repeats)
        suffix_samples = []
        suffix_bytes = []
        for number in range(repeats):
            ledger.append(actor="benchmark", event_type="benchmark.recorded",
                payload={"n": events + number, "label": "suffix"},
                event_id=f"event-{events + number}",
                timestamp="2026-12-14T00:00:01Z")
            started = time.perf_counter()
            result = verify_incremental(path)
            suffix_samples.append(time.perf_counter() - started)
            suffix_bytes.append(result["bytes_rechecked"])
        return {"events": events, "file_bytes_before_append": file_bytes,
            "full_median_seconds": full, "cached_median_seconds": cached,
            "incremental_suffix_median_seconds": statistics.median(suffix_samples),
            "incremental_suffix_bytes_median": int(statistics.median(suffix_bytes)),
            "cached_speedup_x": (full / cached) if cached else 0.0}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(run(args.events, args.repeats))
