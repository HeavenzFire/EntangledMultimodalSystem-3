# OPT#25 — Reclaim expired idle connections across the full LIFO queue

**Attribution:** Zachary Dakota Hulse — orchestrator workstream, console/service-worker handoff, and all OPT#25 artifacts.  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** opt/25-idle-expiry-reclaim-20261214  
**Parent:** opt/22-fast-boot-preconnect-20261214  
**Status:** additive, branch-only optimization; do not merge to main.

## Small aligned change

OPT#21 introduced bounded per-origin connection pooling and OPT#22 added explicit startup preconnect. OPT#25 tightens the same pool lifecycle: every acquire now checks the entire idle deque for expired or disconnected sockets before selecting the newest reusable socket.

The old LIFO-only scan could repeatedly select a fresh newest socket while leaving older expired sockets buried. Those stale sockets continued consuming the per-origin connection budget. The new scan closes and accounts for every stale entry, then preserves LIFO reuse among the remaining fresh entries.

## Scope and safety

- No new transport, dependency, thread, network destination, telemetry, or background task.
- No default pool limits or preconnect behavior changed.
- Expired sockets are closed and decremented from the existing per-origin open count.
- Fresh idle sockets retain their original order; the newest reusable connection is still selected.
- No payloads, credentials, or request contents are stored.
- No files deleted; no changes to `main`.

The Python pool is not directly importable by a browser service worker. A browser-native service-worker integration still requires a separate browser implementation/host bridge and is not claimed by this patch. Console/service startup can continue to use the existing explicit `preconnect` API.

## Before / after measurement

The deterministic fixture places one expired connection behind one newer, fresh LIFO entry.

| Measure after one acquire | Previous LIFO-only scan | OPT#25 full-queue scan |
|---|---:|---:|
| Expired idle sockets still parked | 1 | 0 |
| Expired sockets reclaimed | 0 | 1 |
| Fresh connection reuse | 1 | 1 |

The benchmark repeats this scenario 25 times against a loopback HTTP/1.1 server and reports the request median separately. The expected resource result is 1 stale socket retained before vs 0 after. This is a resource-reclamation improvement, not a claim of faster HTTP request latency or faster internet startup.

## Quality gates

- Focused regression test seeds two real loopback sockets, marks the older idle entry expired, then verifies that one request reclaims the stale socket while reusing the fresh one.
- Benchmark repeats the deterministic scenario 25 times.
- GitHub Actions runs 16 independent validation jobs (compile, focused pytest, benchmark).
- The 16-job CI matrix is not evidence that an external 16-agent orchestrator ran. External agent copy/test/repeat and deterministic ternary consensus require independent runtime evidence; they are not claimed here.

## Verification record

Fill this section only from observed CI/runtime output. Do not infer a pass from workflow creation or dispatch.
