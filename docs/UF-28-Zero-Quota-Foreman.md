# UF-28 — Zero-Quota Foreman

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Contract

UF-28 provides a standard-library-only, local-first task admission and execution
coordinator. "Zero quota" means the foreman does not depend on paid or metered
provider/API quota. It is not an unlimited-compute promise: local work is bounded
by explicit integer resource reservations.

The four initial worker roles are `builder`, `tester`, `adversary`, and
`documenter`. The foreman accepts an injected executor; this keeps model/runtime
selection outside the scheduler and permits offline/local adapters.

## Safety and accounting

- Gate decisions are deterministic: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`.
  Only explicit ALLOW admits a task; ABSTAIN never silently becomes ALLOW.
- Tasks are FIFO, require unique IDs, supported worker roles, local/offline mode,
  and sufficient resource reservations.
- The executor's reported actual usage cannot exceed its reservation. On success,
  actual usage is charged and unused reservation is released. On exception or
  overrun, the task fails closed and the full reservation is released.
- Events use schema `heavenzfire.event.v1`, canonical JSON, sequence numbers,
  previous hashes, and SHA-256 event hashes. `Ledger.verify()` detects mutation.
- The in-memory ledger is not durable storage. The host must persist/export JSONL
  to its own protected storage and define retention, encryption, and backup.
- No network calls, provider SDKs, telemetry, advertising, or background workers
  are introduced by this module.

## Use

```python
from src.heavenzfire.zero_quota_foreman import TaskRequest, ZeroQuotaForeman

foreman = ZeroQuotaForeman(
    capacity={"cpu_units": 100, "memory_mb": 512},
    executor=my_local_executor,
)
admission = foreman.submit(TaskRequest(
    task_id="build-001",
    worker_role="builder",
    payload={"target": "local"},
    estimate={"cpu_units": 10, "memory_mb": 64},
))
if admission.decision.value == 1:
    outcome = foreman.run_next()
```

## Explicit limitations

This is a bounded orchestration primitive, not a finished sovereign desktop
workspace, model aggregator, child-protection detector, emergency-response
system, or financial reallocation authority. It does not validate the truth or
safety of executor output. Human review and application-specific policy remain
required for consequential actions.

## Test coverage

The focused suite in `tests/test_zero_quota_foreman.py` exercises admission,
budget reservation, explicit DENY/ABSTAIN handling, policy exceptions, duplicate
IDs, invalid roles and budgets, online-mode rejection, executor failures,
reservation overruns, FIFO worker order, and hash-chain tamper detection.

Run it from the repository root:

```sh
python -m pytest -q tests/test_zero_quota_foreman.py
```
