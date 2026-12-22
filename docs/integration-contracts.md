# Integration contracts and acceptance boundary

Every adapter exposes a stable ComponentSpec and implements asynchronous start,
stop, health, and invoke(operation, payload). The spec declares a unique ID,
version, required component IDs, provided operation names, and a positive
per-call timeout.

The runtime resolves a deterministic topological startup order, validates
missing dependencies and cycles before side effects, checks readiness after
each start, and unwinds successfully started components in reverse order if
startup fails. Shutdown is reverse-order and attempts every component even if
one stop operation fails. Invocation is denied unless the component is READY
and the requested operation is declared in provides.

## Module contracts

| Module | Contract |
|---|---|
| Room engine | Provides scene lifecycle, frame tick and scene-state snapshot operations. |
| Avatar controller | Requires room engine; provides animation-state transition and pose snapshot operations. |
| Webcam pipeline | Requires room engine; provides permission status, device selection and stream status operations. It must not record or upload frames. |
| Ledger | Provides append/verify operations; consumers receive immutable transition evidence. |
| Orchestrator | Requires registered worker adapters; provides bounded task dispatch and result collection. |
| Integration runtime | Owns dependency validation, lifecycle order, readiness and capability gates. |

Adapters remain independently testable. No module may silently acquire camera
permission, persist media, or add telemetry as a side effect of registration.

## Acceptance

Install pytest, then run:
python -m pytest tests/test_integration_contracts.py -q --junitxml=evidence/integration-junit.xml

The suite covers dependency ordering, missing dependencies, cycles, duplicate
IDs, capability denial, invocation-before-ready, readiness failure, rollback,
reverse shutdown and health snapshots. CI uploads the JUnit report as an
artifact. A green CI run is evidence for these contracts only; it is not proof
that every external subsystem adapter or browser device works end-to-end.
