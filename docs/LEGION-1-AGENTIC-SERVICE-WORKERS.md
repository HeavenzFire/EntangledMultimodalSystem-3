# Legion 1 — Agentic Service Worker Foundation

**Owner / maintainer attribution:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** `legion/1-agentic-service-workers`  
**Status:** additive prototype patch; not a deployed service.

## Scope

Legion 1 introduces a bounded, opt-in 16-worker execution primitive, isolated input copies, bounded retry/repeat behavior, caller-supplied quality gates, and deterministic ternary vote aggregation.

- `-1`: DENY
- `0`: ABSTAIN (including no quorum or unresolved conflict)
- `+1`: ALLOW
- Default quorum: 9 of 16; duplicate agent identities are rejected.
- Worker results retain order relative to submitted payloads.
- Each task attempt receives a deep copy of its payload.
- A failed task or gate is reported; it is not silently treated as success.

## Safety and operational boundary

This patch does **not** install or launch OS service workers, persist background processes, alter boot/network/security settings, make network calls, run shell commands, or mutate repository settings. The pool exists only for the duration of `run_batch`. Task functions and quality gates are supplied by the caller and should be trusted, bounded, and side-effect-aware. Deep-copy isolation is not a security sandbox.

## Copy / test / repeat and quality gates

The caller supplies the task, payloads, gates, and retry limit. Each worker retries a failed task or rejected output up to the bounded attempt count. Gate exceptions are surfaced as worker failure. No automatic source-code copying or self-modifying behavior is performed.

## Cross-verification and sibling references

This module provides vote aggregation, not a claim that 16 independent AI agents are running. A future integration can map sibling modules to explicit reviewer identities and feed their signed/traceable votes into `deterministic_consensus`. Cross-reference candidates already present in the repository include `src/entangled_multimodal_system/benchmarks/quantum_benchmark.py` (measurement conventions), `src/quantum/cryptography/qkd_protocol.py` (security-sensitive protocol boundary), and the existing CI workflow at `.github/workflows/ci.yml`. No sibling module is modified by this patch.

## Verification

Run from the repository root after installing the project test dependencies:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_legion1.py" -v
```

The tests cover quorum behavior, ALLOW/DENY/ABSTAIN outcomes, duplicate identities, input-copy isolation, bounded retries, fixed worker capacity, ordering, and gate rejection. CI has not yet run for this branch; no performance improvement is claimed.

---
Maintainer attribution: Zachary Dakota Hulse.
