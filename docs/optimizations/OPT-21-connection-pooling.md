# OPT#21 — Performance / Connection Pooling

**Attribution:** Zachary Dakota Hulse — orchestrator, service workers, sister app, and OPT#21 artifacts.  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** opt/21-connection-pooling  
**Status:** implementation proposed; CI and target-system performance are not yet verified.

## Scope

Adds a stdlib-only, bounded HTTP/1.1 connection pool at `src/performance/connection_pool.py`.
It is intentionally an opt-in primitive: existing call sites are not silently redirected,
and no existing files or data are deleted or rewritten.

## OPT#20 cross-reference

OPT#20 is the schema-validation/error-boundary predecessor. This pool independently
validates URL scheme, hostname, port, and embedded credentials before acquiring a socket.
It does not import or claim integration with OPT#20 because no merged OPT#20 API/commit
was discoverable in the repository during this patch. A later integration should pass only
schema-validated request configuration into this pool.

## Safety and lifecycle

- Per-origin maximum open connections; bounded idle connections.
- Acquisition timeout prevents unbounded waiting.
- Idle expiry discards stale sockets.
- Full response bodies are consumed before reuse.
- Any request/response exception discards the connection.
- Context-manager close is idempotent; active sockets are closed when returned after shutdown.
- HTTP and HTTPS only; no URL-embedded credentials.
- No telemetry, cloud calls, background workers, or new dependencies.

## Verification minis

- `tests/performance/test_connection_pool.py`: reuse, URL validation, shutdown, and limit validation.
- `benchmarks/connection_pool_mini.py`: 40-request loopback comparison of fresh connections vs pooled reuse.
- `.github/workflows/opt21-connection-pooling.yml`: 16 independent CI matrix workers run compile, tests, and the mini benchmark.

## Measurement protocol

Record baseline and pooled medians, total elapsed time, created/reused/discarded socket counts.
The benchmark is a loopback microbenchmark, not a production workload. Do not claim a speedup
until CI output and representative target-environment measurements are reviewed. The
benchmark intentionally prints raw measured values rather than a hard-coded improvement.

## Acceptance gates

1. Every matrix worker compiles the module and benchmark.
2. Every matrix worker passes the focused pytest suite.
3. Every matrix worker completes the mini benchmark.
4. No main-branch changes, merges, or deletions are part of this patch.

## Agent/orchestrator boundary

The GitHub workflow provides a 16-worker validation fan-out. It does not claim that
Zachary's external 16-agent orchestrator or service-worker deployment was invoked.
Those systems require their own connected runtime and must independently attest
copy/test/repeat and deterministic ternary cross-verification before promotion.
