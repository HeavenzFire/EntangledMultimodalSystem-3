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
- Performs no implicit network requests, telemetry, service-worker registration, or background work.

## Integration

Call `run_startup_checks({ "local-model": probe_model, "api": probe_api })` from the application's existing startup boundary. Keep probes small and side-effect-free. A browser service worker should only be registered by the actual browser entry point after its asset list and cache policy are known; this repository snapshot does not identify that entry point, so this patch deliberately does not register one globally.

## Verification

Run from the repository root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_startup_readiness.py' -v
```

The 16-probe barrier test verifies parallel fan-out without relying on noisy wall-clock speed thresholds. No before/after production latency is claimed: a representative application boot trace and runtime are required for that measurement.
