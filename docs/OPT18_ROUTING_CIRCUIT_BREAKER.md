# OPT#18 — Routing / Circuit Breaker

Attribution: **Zachary Dakota Hulse** — orchestrator, service workers, sister-app integration artifacts, and this optimization artifact.

## Scope

Add a transport-agnostic, thread-safe circuit breaker primitive for route/provider calls. It has CLOSED, OPEN, and HALF_OPEN states; a configurable consecutive-failure threshold; a reset timeout; fail-fast rejection while OPEN; and a single concurrent HALF_OPEN probe. The original provider result and exception are preserved.

This is an additive primitive. It is not wired into a production route selector, service-worker fleet, or the UnifiedField sister app in this patch; those integration points must be verified before claiming end-to-end routing protection.

## Cross-reference

OPT#17 is the sibling ledger/Merkle-checkpoints optimization. Its exact branch/commit was not discoverable from the repository state queried for this patch, so no dependency or SHA is asserted. The circuit-breaker state is intentionally independent of the append-only ledger/checkpoint work.

## Verification

- Local isolated acceptance suite: **7/7 passed** using Python 3.13.5.
- No repository-wide CI, browser, service-worker, sister-app, or 16-agent orchestration run is claimed.
- No files were deleted.

## Before/after microbenchmark

Same Python 3.13.5 Linux x86_64 runtime; 100,000 iterations; direct identity function versus the new CLOSED breaker path. These are local microbenchmark observations, not production latency claims.

| Measurement | Before: direct call | After: CLOSED breaker |
|---|---:|---:|
| Mean time per call | 71.7 ns | 486.8 ns |
| Added guard overhead | — | 415.1 ns |
| Relative overhead | — | 579.1% |

Additional OPEN-state check: **100,000/100,000** calls were rejected, at **1,018.5 ns/rejection**. The benchmark script is committed for repeatable measurements on the target host.

The overhead is material for extremely cheap in-process calls. Apply the breaker around network/provider boundaries, not around tiny local functions. Re-run the benchmark under the deployed runtime and workload before tuning or claiming a performance win.

## Follow-on integration gates

1. Add route-policy mapping from provider identity to breaker instance.
2. Define whether timeouts, transport failures, rate limits, and application errors count as failures.
3. Wire and test UnifiedField/Sister Guardian and service-worker lifecycle integration.
4. Have the 16-agent orchestrator copy/test/repeat workflow execute with deterministic ternary pre-pass and per-copy gates; this execution was not available from this ChatGPT GitHub connection.
5. Run CI and a multi-threaded half-open probe contention test before production rollout.
