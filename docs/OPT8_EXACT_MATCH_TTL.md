# OPT#8 — Exact-match TTL cache

## Scope
Standalone, opt-in cache primitive. This patch does not rewire an existing service route.
The caller authenticates/authorizes and checks safety before every lookup; the cache does
not perform those checks itself.

## Key and admission contract
- Exact canonical JSON equality only; no embeddings, fuzzy similarity, or prefix hits.
- SHA-256 key includes request, selected route fingerprint, policy version, and schema version.
- Monotonic-clock TTL, bounded LRU capacity, thread-safe access, defensive JSON copies.
- Ternary admission: -1 DENY, 0 ABSTAIN, +1 ALLOW.
- Only deterministic, side-effect-free, non-sensitive, independently verified results are stored.
- Auth/safety failure and sensitive/effectful results are denied; nondeterministic or unverified
  results abstain. A hit never substitutes for authorization or safety evaluation.
- No persistence, telemetry, external network, background worker, or implicit cache clearing.

## OPT#7 routing cross-reference
OPT#7 is the cheapest-capable routing workstream. Its branch was not present in the repository
branch search during this patch, so this change does not invent or hard-code its API. The cache
key requires a caller-supplied route fingerprint. Integration must include selected provider,
model, and route capability revision so routing changes cannot reuse stale results.

## Sister-guardian and replication handoff
A worker may copy this primitive only when the destination supports the same key, TTL, and
admission contract. Each destination must run its own tests and record distinct evidence.
Any failed or missing gate stops that copy. This patch does not claim access to UnifiedField,
service workers, or Zachary's 16-agent orchestrator; propagation requires an authenticated
integration endpoint and per-agent execution evidence.

## Validation and measurement
Run pytest on tests/cache/test_exact_match_ttl.py and the benchmark at
benchmarks/benchmark_exact_match_ttl.py. The benchmark is a deterministic CPU-bound synthetic
handler, not a production model, network, or end-to-end service measurement. Record host,
Python version, workload, repeats, median, and hit count across environments. No speed
threshold is asserted because workload and host characteristics vary.
