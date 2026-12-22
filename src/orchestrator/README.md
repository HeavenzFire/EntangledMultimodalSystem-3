# HeavenzFire Task Orchestrator

SQLite-backed durable task queue: atomic claims, worker/job heartbeats, expiring leases,
watchdog recovery, priority aging, bounded exponential retries, dead-letter inspection and
requeue, enqueue idempotency keys, and append-only JSON audit events. Python standard
library only; SQLite WAL is enabled.

```python
from orchestrator import TaskOrchestrator
q = TaskOrchestrator("state/tasks.sqlite3", lease_seconds=45)
q.register_worker("worker-01", {"role": "builder"})
jid = q.enqueue({"operation": "compile"}, priority=10, max_attempts=4,
                idempotency_key="compile-release")
job = q.claim("worker-01")
if job:
    try:
        # Execute job.payload; call heartbeat_job periodically for long tasks.
        q.complete(job.job_id, job.attempt_id, {"exit_code": 0})
    except Exception as exc:
        q.fail(job.job_id, job.attempt_id, repr(exc))
```

## Delivery and operations contract

- **At-least-once delivery**, not exactly-once. A worker can perform an external side effect
  and crash before acknowledgement. Handlers must be idempotent (use job_id as their key).
- attempt_id is a fencing token: acknowledgements and heartbeats require the current
  attempt and a live lease, so stale workers cannot mutate queue state.
- A worker that loses its lease must stop. Reconnection does not restore ownership.
- Schedule watchdog() periodically. It marks stale workers offline and recovers expired work.
- Priority aging adds one effective priority point per aging_interval seconds waiting.
- SQLite is for a single host. Multi-host workers need a transactional server database with
  equivalent claim/lease semantics.
- Audit events are append-only through this API, not cryptographically tamper-proof against
  a database administrator. Restrict write access and export backups for stronger evidence.

## API
enqueue, register_worker, heartbeat_worker, claim, heartbeat_job, complete, fail, watchdog,
cancel, dead_letters, requeue_dead_letter, get_job, audit, worker_status.
