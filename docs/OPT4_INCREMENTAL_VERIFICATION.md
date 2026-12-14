# OPT#4 — Incremental verification index

## Scope

This optimization targets the append-only JSONL ledger introduced by PR #303. It does not change the canonical heavenzfire.event.v1 event format, SHA-256 event hashes, or the reference MemoryLedger.verify() implementation.

## Verification modes

- Full: runs the reference verifier over every record and rebuilds a local index.
- Incremental: verifies only complete records appended after a previously verified byte offset, checking sequence, event ID uniqueness, previous-hash linkage, schema, and each new SHA-256 digest.
- Cached: returns the last verified state without rereading ledger bytes when device, inode, size, mtime_ns, and ctime_ns exactly match the indexed snapshot.
- Forced full: verify_incremental(path, force_full=True) bypasses the index.

The SQLite index is a local performance hint, not authoritative evidence. An attacker who can modify the ledger and preserve/forge filesystem metadata, or modify both ledger and index, may defeat the fast path. Use full verification at trust boundaries, after copying/restoring files, or whenever the writer is not controlled. A signed external checkpoint is still required for hostile-admin resistance.

## OPT cross-references

- OPT#3 memory/LRU: cross-reference branch fractal/opt3-memory-lru-bound-20261214. OPT#4 avoids an unbounded in-process ID set: a local SQLite sidecar stores event IDs in a disk-backed primary-key index for exact duplicate detection. RAM use does not grow with the number of IDs, while sidecar disk use does. OPT#3's branch-specific implementation was not merged into or imported by this patch; this is an explicit interface-level alignment, not a claim of shared runtime integration.
- OPT#2 routing cache (PR #324): cache invalidation is explicit. Device/inode changes, same-size metadata changes, truncation, and malformed indexes trigger full verification; append-only growth verifies only the suffix. This is separate from routing-result caching and must not reuse routing cache keys.

## Measurement protocol

Run:

    python -m unittest discover -s tests -p "test_heavenzfire_memory_ledger.py" -v
    python -m unittest discover -s tests -p "test_heavenzfire_incremental_verify.py" -v
    python benchmarks/benchmark_incremental_verify.py

The benchmark reports median full-scan time, cached-check time, append-suffix time, file bytes, and computed speedup. Timing is informational and not a CI pass/fail threshold. Compare identical ledger bytes and Python/runtime conditions.

## Privacy and durability

The SQLite sidecar contains event IDs, the verified head, sequence, file metadata, and offsets; it contains no event payloads. Keep the index beside the local ledger outside source control. The verify-index.sqlite3 file and short-lived temporary database are runtime artifacts. The index is rebuilt atomically after a full scan. This feature does not delete or rewrite ledger records. Index writes use atomic replacement and fsync before replacement.

## Review boundary

Branch-only patch stacked on PR #303's head. No merge, deployment, or main-branch write is authorized. Builder/tester/adversary/documenter are review passes in one execution context, not claims of independent human approval.
