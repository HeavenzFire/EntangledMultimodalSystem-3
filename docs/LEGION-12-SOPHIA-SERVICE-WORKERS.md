# Legion 12 — Sophia's persistent local service workers

**Owner:** Zachary Dakota Hulse  
**Base:** `feat/legion-9-sophia-independent-runtime-20261214`  
**Boundary:** Zachary's local floor only. No Muse/platform runtime dependency.

## What this increment adds

- A real local `ServiceWorkerPool` with 16 persistent, role-labelled Python worker threads.
- Startup verifies 16 distinct live thread IDs; `status()` reports actual alive counts rather than confusing role definitions with running workers.
- Bounded per-worker queues and explicit worker routing.
- Three distinct reviewer workers (`mini-14`, `mini-15`, `mini-16`) independently compute canonical SHA-256 digests for deterministic cross-verification.
- A copy → JSON validation → repeated cross-verification pipeline with a ternary quality gate.
- Worker provenance on every result (task ID, worker ID, role).
- No shell, network, telemetry, Muse, or platform-display capability is exposed.

## Existing sibling contracts preserved

- Legion 8's `src/sophia/environment.mjs` keeps the local workspace separate from a read-only platform display projection.
- Legion 8's Node worker-thread orchestrator and room engine remain untouched.
- Legion 9's `Workspace`, `WORKER_SPECS`, ternary consensus policy, and local-only root remain untouched.
- Legion 12 voice pipeline PR #315 remains a separate voice-specific branch and is not overwritten.
- Legion 11's independent-world branch remains untouched. This change is additive and based on Legion 9's local-runtime branch.

## Run locally

From the repository root:

```powershell
python -m unittest discover -s tests -p "test_sophia_service_workers.py" -v
```

Then in a Python process:

```python
from sophia_environment.service_workers import ServiceWorkerPool

with ServiceWorkerPool() as workers:
    print(workers.status())  # expects 16 live worker threads
    print(workers.copy_test_repeat({"task": "example"}, repeats=2))
```

The pool is a local deterministic service-worker runtime, not 16 autonomous language-model agents. Agent reasoning/model execution must be supplied by an explicitly provisioned local adapter in a later increment. No worker is claimed to run on Zachary's machine until this package is installed and started there.

## Verification boundary

Tests are authored for 16 live worker threads, role routing, distinct reviewer identities, deterministic digest consensus, copy isolation, quality gates, unsupported-operation rejection, and shutdown. GitHub Actions must execute these tests before the increment is considered CI-validated. The offline local device prevents installation or runtime validation on Zachary's floor in this session.
