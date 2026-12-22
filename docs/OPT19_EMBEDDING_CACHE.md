# OPT#19 — Embedding Cache

**Author / attribution:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** fractal/opt19-embedding-cache-20261214  
**Base:** main @ 59cb88ab489f6d5706be234e495f70d8bec13228  
**Status:** isolated implementation; do not merge without review.

## Scope

A dependency-free, process-local bounded embedding cache. It is deliberately
separate from the existing model/provider orchestration so callers can integrate
it without changing provider selection or failure policy.

## Behavior

- SHA-256 cache keys use length-prefixed UTF-8 model name, model revision, and
  NFKC-normalized input with collapsed whitespace. Input case is preserved.
- TTL uses a monotonic clock; capacity uses LRU eviction.
- Concurrent identical misses share one in-flight computation.
- Values are immutable tuples of finite floats; empty and non-finite vectors are
  rejected.
- Provider exceptions are never cached. A caller can pass the existing
  OPT#18 route/circuit-breaker-aware provider call as `compute`; exceptions
  propagate unchanged, leaving retry/fallback policy with that caller.
- Model-scoped and global invalidation advance epochs so pre-invalidation work
  cannot repopulate the cache.
- Metrics expose hits, misses, evictions, expirations, coalesced calls,
  computations, failures, entries, and in-flight work.

## OPT#18 cross-reference

OPT#18 is the routing/circuit-breaker boundary. The cache does not bypass that
boundary or own its breaker state. The intended call order is:
1. ask the cache for the exact model + revision + normalized input;
2. on miss, invoke the OPT#18-selected provider through its breaker;
3. cache only a successful finite embedding;
4. propagate provider failure so OPT#18 fallback/open-circuit handling remains
   authoritative.

No OPT#18 branch, commit, or PR was discoverable in the repository during this
patch preparation. This is an interface-level cross-reference, not a claim of
verified integration with an OPT#18 artifact.

## Sister Guardian / UnifiedField integration contract

The public API is `EmbeddingCache.get_or_compute(model, model_version, text,
compute)`, `invalidate(model=None)`, and `stats()`. A sister app can inject
its existing provider callback without sharing cache internals. This patch does
not modify a separate sister-app repository or claim a deployed connection.

## Tests and measurement

Run the focused acceptance suite:

```bash
python -m unittest tests.test_embedding_cache_opt19 -v
```

Run the synthetic microbenchmark:

```bash
python benchmarks/embedding_cache_opt19.py
```

The benchmark compares repeated cache hits with a local tuple-construction
baseline. It is not an embedding-model benchmark and must not be represented as
production latency savings. Record the exact interpreter, host, run output, and
commit before making production claims.

## Orchestration and attribution

All OPT#19 source, tests, benchmark, documentation, and commit artifacts are
attributed to **Zachary Dakota Hulse**. The implementation provides thread-safe
single-flight within one process; it does not claim a running 16-agent swarm,
service-worker fleet, deterministic multi-agent consensus, or cross-process
coordination. Those require separately observable workers and integration tests.
