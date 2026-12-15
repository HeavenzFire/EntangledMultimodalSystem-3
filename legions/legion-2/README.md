# Legion 2 — Agentic Service Worker Orchestrator

**Owner / attribution:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** `legion/2-agentic-service-workers-20261214`  
**Sibling:** Legion 1 — `legion/1-agentic-service-workers`

## Scope

Legion 2 adds an injectable, bounded 16-worker orchestration primitive. Each worker receives its own deep copy of the task and executes twice. A stable canonical JSON/SHA-256 fingerprint is required for repeat agreement. Repeat mismatch, exceptions, and missing votes become ABSTAIN. An explicit DENY vetoes the entire run. ALLOW requires at least 12 of the captured 16 workers.

## Ternary contract

| Value | Decision | Meaning |
|---:|---|---|
| -1 | DENY | Veto; quality gate fails |
| 0 | ABSTAIN | Missing, failed, or inconsistent evidence |
| +1 | ALLOW | Repeat-consistent worker result |

Consensus is deterministic for a fixed ordered vote set. It is a local policy gate, not Byzantine-fault-tolerant distributed consensus, cryptographic worker identity, or proof of independent agent execution.

## Validation

Run from this directory:

```bash
python -m unittest -v
```

Acceptance coverage includes fixed roster size, 12/16 quorum, DENY veto, insufficient quorum, duplicate votes, task-copy isolation, repeated execution, mismatch handling, exception handling, and stable evidence fingerprints.

## Integration boundary

- Worker callbacks are injected by the host; this module does not create browser Service Workers, remote agents, or network connections.
- The 16 threads are local execution slots, not 16 separate machines or independently authenticated agents.
- No settings, secrets, telemetry, cloud calls, or background networking are added.
- No existing files are removed or replaced.
- This branch is based on Legion 1 and is intended for review only; no merge or deployment is authorized by this work.

## Cross-reference / handoff

Legion 1 supplies the sibling service-worker workstream. Legion 2 adds a deterministic worker fan-out and evidence gate without claiming that the host service-worker adapter is already wired. The next integration step is to inject independently implemented Legion 1 worker adapters and verify the complete host composition in CI.
