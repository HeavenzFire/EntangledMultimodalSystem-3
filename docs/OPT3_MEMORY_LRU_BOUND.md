# OPT#3 — Memory / LRU-bound cache (branch-only)

## Branch and relationship
- Branch: `fractal/opt3-memory-lru-bound-20261214`
- Base: `fractal/opt2-latency-routing-cache-20261214`
- OPT#2 remains the route-selection baseline. OPT#3 adds an optional byte-estimate budget to its existing TTL/LRU cache.
- This is a standalone mini-component; it is not wired into the production orchestrator, UnifiedField, or sister-guardian runtime.

## Changes
- Preserve the existing hard `max_entries` limit and add optional `max_bytes`.
- Estimate retained key/value size as UTF-8 bytes of `repr(key)` + `repr(value)`.
- Evict least-recently-used entries until both bounds hold.
- Reject a single oversize item without flushing useful cached entries.
- Reclaim expired entries during insertion or via explicit `prune_expired()`.
- Expose estimated bytes, budget, eviction, expiration, and oversize-rejection counters.
- The byte estimate is not Python heap usage or process RSS; allocator/object overhead is excluded.

## Privacy and durability
- Cache only allowlisted route metadata and route names; never prompts, payloads, credentials, identities, or response bodies.
- Cache eviction/invalidation affects volatile cache entries only. It never deletes files, SQLite ledger records, or append-only evidence.
- The durable `MemoryLedger` on `feat/uf-02-memory-ledger` remains separate and unchanged. Do not apply LRU eviction to ledger history.
- No network, telemetry, external cache, or cloud dependency.

## Verification
- Unit tests cover TTL, LRU, byte budget, oversize rejection, expiration reclamation, route health, versioning, and fallback.
- Run: `python -m unittest tests.test_latency_routing_cache`
- Run memory measurement: `python benchmarks/memory_lru_bound.py --entries 10000 --max-bytes 65536`
- Run latency comparison: `python benchmarks/latency_routing_cache.py --iterations 20000`
- The memory benchmark compares unbounded dictionary retention with the bounded cache using the same key/value workload. It reports deterministic repr-based size estimates and insertion elapsed time, not RSS.
- The latency benchmark compares the uncached reference selector with the warmed cached selector; it reports route-decision overhead only, not end-to-end model/network latency.

## Integration status
No production integration is claimed. The existing OPT#2 docs explicitly note that the authoritative orchestrator routing call site and invalidation lifecycle have not been identified. UnifiedField/sister-guardian wiring remains pending that evidence.

## Evidence discipline
Record the exact branch, commit, CI run, test output, benchmark parameters, and raw JSON results. Do not describe a test or benchmark as run until its output is available.
