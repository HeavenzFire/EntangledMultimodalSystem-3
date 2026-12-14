# OPT#22 — Fast boot / instant-connect prewarming

**Attribution:** Zachary Dakota Hulse — orchestrator, service-worker workstream, Sister Guardian/UnifiedField handoff, and all OPT#22 artifacts.  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** opt/22-fast-boot-preconnect-20261214  
**Parent:** opt/21-connection-pooling  
**Status:** additive patch; measurements and CI status are reported only after observation.

## Small aligned change

Adds an explicit `ConnectionPool.preconnect(url)` startup hint on top of OPT#21's bounded HTTP pool. It establishes DNS/TCP (and TLS for HTTPS) and parks one socket in the existing bounded idle pool. The first later request can reuse that socket, avoiding connection establishment on the request's critical path.

The method:
- Validates the URL through OPT#21's existing origin parser before socket acquisition.
- Uses the existing per-origin connection and idle limits, timeout, and shutdown behavior.
- Sends no HTTP request and stores no request/response payload.
- Discards the socket if connection setup fails.
- Is explicit and synchronous; callers choose when startup prewarming is worth the cost.

No default behavior or existing call sites are changed. No network is contacted unless a caller explicitly invokes `preconnect`.

## Console / service-worker / sister-app boundary

A console or application startup coordinator may call `preconnect` for a configured, approved service origin before its first user action. A browser service worker cannot directly import this Python module; it needs a host-side bridge or its own browser-native fetch/preload strategy. No browser service worker, console application, deployed service, or UnifiedField/Sister Guardian runtime was available to execute from this repository connector session, so no live integration is claimed.

The 16-job GitHub Actions matrix is the repeatable repository-side validation fan-out. It is not Zachary's external 16-agent orchestrator and does not prove agent-to-agent consensus. That external runtime must independently run copy/test/repeat and record its ternary result before promotion.

## OPT#21 cross-reference

This is intentionally stacked on `opt/21-connection-pooling` and uses the same `ConnectionPool` API. It adds no second pool, no unbounded worker, and no speculative auto-prefetch. Existing response-drain, URL validation, per-origin limits, and shutdown semantics remain authoritative.

## Before / after protocol

- Before: create a fresh HTTP connection and measure the first request end-to-end.
- After: call `preconnect`, measure setup separately, then measure the first request and combined setup + request.
- Repeat 25 times against a local HTTP/1.1 server.
- Report medians; do not claim total improvement unless combined setup + request beats the cold baseline on a representative target.
- Loopback is a harness check, not an internet or production measurement.

## Verification

- Focused acceptance tests cover preconnect reuse, zero idle capacity, URL rejection before socket creation, and existing pool behavior.
- `benchmarks/fast_boot_preconnect_mini.py` reports cold request, warm setup, warm request, and combined medians.
- `.github/workflows/opt22-fast-boot.yml` runs 16 independent CI jobs with compile, focused tests, and benchmark.
- Actual benchmark values and CI result must be filled from observed output; no speedup is assumed.

## Safety / non-goals

No background network activity, telemetry, cloud dependency, credential storage, service-worker code injection, browser permissions, data extraction, or file deletion. No changes to `main`.

## Local measurement observed in this session

Python 3.13.5, loopback HTTP/1.1, 25 repetitions, isolated harness implementing the committed preconnect flow:

| Metric | Median |
|---|---:|
| Cold first request (new connection) | 0.825 ms |
| Preconnect setup | 0.145 ms |
| First request after preconnect | 0.481 ms |
| Preconnect + first request combined | 0.635 ms |

The combined path was 0.190 ms (23.0%) lower than the cold first-request median in this synthetic loopback run. The request phase alone was 0.344 ms lower, with setup performed beforehand. The final run observed one created connection, one reuse, one request, zero discards.

**Important qualification:** these figures came from a session-local isolated harness implementing the same preconnect lifecycle, not from executing the committed benchmark file or the GitHub Actions workflow. They are not internet, console, service-worker, or production measurements. The committed benchmark and repository CI remain unobserved; repeat them in the target runtime before promoting a performance claim.
