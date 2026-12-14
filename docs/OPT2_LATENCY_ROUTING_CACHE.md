# OPT#2 — Latency / Routing Cache (branch-only)

## Scope
An additive, standard-library-only mini-component under `src/latency_routing`. It is not wired into the production orchestrator: repository inspection found no stable, existing route-provider interface to integrate without guessing. This keeps the patch honest and opt-in.

## Design
- Cache only route names/decisions, never prompts, task payloads, credentials, user identifiers, or response bodies.
- TTL + LRU + configurable hard entry bound; thread-safe operations.
- Cache keys use an explicit allowlist: task type, modalities, required capabilities, policy version, registry version.
- Health and capability checks are repeated on every hit; stale/unhealthy routes fall back to fresh selection.
- Registry replacement clears prior entries and changes the version.
- No network, telemetry, external cache, or file deletion.

## Baseline and measurement
Run `python benchmarks/latency_routing_cache.py --iterations 20000`. It compares identical candidate sets and route metadata with cache capacity 1 (effectively no reuse for a single repeated key? See note below) and cache capacity 32. The script reports p50/p95/mean nanoseconds and operations/second. This is a microbenchmark of decision overhead only; it is not evidence of end-to-end service latency improvement.

## OPT#1 cross-reference
OPT#1 token-efficiency/prompt-compression should supply a stable routing metadata schema and compact policy/version fingerprint. Do not put compressed prompt text or user content in this cache key. Combined evaluation should report token count and route-selection latency separately, then jointly for the same replay corpus. OPT#2 must remain correct if OPT#1 is disabled.

## Integration status
Standalone mini-component and tests only. Not connected to `SystemOrchestrator`, API routes, Sister Guardian runtime, or production traffic. Integration requires identifying the authoritative routing call site and its invalidation lifecycle.

## Safety
No files are removed. No main-branch changes. No automatic merge.
