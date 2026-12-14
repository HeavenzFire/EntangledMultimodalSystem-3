# OPT#23 — Fast startup readiness

**Author / attribution:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** opt/23-fast-boot-readiness-20261214

## Change

- Runs independent startup probes concurrently, capped at 16 in flight by default.
- Applies a per-probe timeout so a stalled dependency cannot hold startup indefinitely.
- Returns results in stable name order, regardless of completion order.
- Uses the deterministic ternary gate: DENY (-1) dominates; otherwise ABSTAIN (0) dominates; ALLOW (+1) requires every probe to succeed.
- Does not retry automatically; retry storms can worsen a network or dependency outage.
- Registers a same-origin service worker from the existing frontend page.
- The worker uses stale-while-revalidate for the application shell and allowlisted same-origin static assets. API-like paths and third-party CDN requests are bypassed; no telemetry or external requests are introduced by the worker.

## Integration and boundaries

The Python readiness helper is opt-in at the application's existing startup boundary: call `run_startup_checks({ "local-model": probe_model, "api": probe_api })` with small, side-effect-free probes.

The browser worker is registered from `src/ide_system/frontend/ide_interface.html`. It caches only that local shell and same-origin static assets. It does not cache API responses, cross-origin CDN assets, credentials, or user data. First-visit startup still requires the network; subsequent shell loads can be served from cache while the browser refreshes in the background. This improves repeat app-shell startup, not raw internet throughput.

## Verification

Run from the repository root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_startup_readiness.py' -v
PYTHONPATH=src python benchmarks/opt23_startup_benchmark.py
node --check src/ide_system/frontend/service-worker.js
```

- **7/7 Python unit tests passed locally**, including a 16-probe barrier test, bounded fan-out, timeout/exception abstention, and ternary precedence.
- **Service-worker JavaScript syntax check passed** with Node.js v22.16.0.
- **Synthetic before/after measurement:** 16 independent probes, 10 ms artificial I/O delay, 7 repetitions, median:
  - Sequential baseline: **163.75 ms**
  - Concurrent implementation: **10.66 ms**
  - Synthetic speedup: **15.36×**
- This is a controlled async scheduling microbenchmark, **not** a production application boot or real internet latency result.
- Browser load/offline smoke testing has not been run; a browser runtime is required to verify installation, activation, cache hits, and offline navigation end-to-end.
- GitHub Actions reported no push workflow runs for the branch head; connector status contained no check runs. Local checks above are the executed verification evidence.
