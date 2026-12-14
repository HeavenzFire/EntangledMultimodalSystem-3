"""Reproducible sequential-vs-parallel OPT#15 microbenchmark.

Run: python benchmarks/opt15_parallel_shards.py
The same immutable payloads and verifier set are used in both runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

from heavenzfire.optimization.parallel_shards import verify_shards


def _digest_matches_primary(payload: bytes) -> bool:
    # Independent implementation A: hashlib.sha256.
    if len(payload) < 32:
        return False
    return payload[:32] == hashlib.sha256(payload[32:]).digest()


def _digest_matches_secondary(payload: bytes) -> bool:
    # Independent implementation B: hashlib.new.
    if len(payload) < 32:
        return False
    return payload[:32] == hashlib.new("sha256", payload[32:]).digest()


def run(shard_count: int, shard_bytes: int, workers: int) -> None:
    payloads = []
    for index in range(shard_count):
        body = ("shard-%08d-" % index).encode("ascii") + b"x" * shard_bytes
        payloads.append(hashlib.sha256(body).digest() + body)
    verifiers = [_digest_matches_primary, _digest_matches_secondary]

    started = time.perf_counter()
    baseline = verify_shards(payloads, verifiers, max_workers=1)
    baseline_seconds = time.perf_counter() - started

    started = time.perf_counter()
    parallel = verify_shards(payloads, verifiers, max_workers=workers)
    parallel_seconds = time.perf_counter() - started

    equivalent = (
        baseline.consensus == parallel.consensus
        and [item.sha256 for item in baseline.shards]
        == [item.sha256 for item in parallel.shards]
        and [item.verdicts for item in baseline.shards]
        == [item.verdicts for item in parallel.shards]
    )
    if not equivalent:
        raise SystemExit("FAIL: sequential and parallel verification differ")

    print(json.dumps({
        "shards": shard_count,
        "bytes_per_shard_payload": shard_bytes,
        "verifiers_per_shard": len(verifiers),
        "workers": workers,
        "total_bytes": parallel.total_bytes,
        "baseline_seconds": round(baseline_seconds, 6),
        "parallel_seconds": round(parallel_seconds, 6),
        "speedup": round(baseline_seconds / parallel_seconds, 4)
        if parallel_seconds else None,
        "equivalent": equivalent,
        "consensus": int(parallel.consensus),
        "note": "single-run microbenchmark; repeat and report distributions",
    }, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=128)
    parser.add_argument("--bytes-per-shard", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.shards, args.bytes_per_shard, args.workers) < 1:
        parser.error("all numeric arguments must be positive")
    run(args.shards, args.bytes_per_shard, args.workers)
