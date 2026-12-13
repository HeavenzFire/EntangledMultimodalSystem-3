# Agent 41 — Attention and Notifications

A transport-independent policy layer that decides whether an event should
interrupt, enter a digest, or be suppressed. It does not send notifications,
contact a service, collect telemetry, or start background workers.

## Policy order

1. **Spam guard:** source-scoped deduplication and rolling burst cap.
2. **Quiet hours:** timezone-aware local wall-clock windows, including windows
   that cross midnight. Critical events can be configured to bypass quiet hours.
3. **Priority routing:** LOW and BULK events batch by default.
4. **Interruption budget:** direct interruptions reserve weighted cost against
   a UTC-day budget. Exhausted budgets route to the digest, never silently drop.

The order is deliberate: spam is rejected before consuming attention budget;
quiet-hours and priority batching do not spend interruption units. CRITICAL has
zero default cost but remains subject to the spam guard.

## Minimal integration

```python
from datetime import time
from src.notifications import AttentionManager, Notification, NotificationPriority, QuietHours

policy = AttentionManager(
    quiet_hours=QuietHours(time(22), time(7), "America/Chicago"),
)
result = policy.submit(Notification(
    notification_id="deploy-842",
    source="deployment",
    title="Production deployment completed",
    priority=NotificationPriority.NORMAL,
    dedupe_key="deploy-842",
))
print(result.decision.status, result.decision.reason)
```

A host scheduler calls `flush_digest()` or `digest.flush_if_due(now)` and hands
the returned immutable batch to its chosen delivery adapter. Scheduling and
delivery are intentionally outside this module so policy remains testable and
side-effect free.

## Cost model

Default units: CRITICAL 0, HIGH 1, NORMAL 2, LOW 3, BULK 4. Override the map or
set `Notification.cost_units` for a specific event. The ledger resets on UTC
calendar-day boundaries. It records reserved costs, not proof of human attention;
delivery adapters should separately measure actual delivery and acknowledgement.

## Security and operational notes

- Use opaque `dedupe_key` values; do not put message bodies or personal data in
  identifiers or metadata.
- All policy timestamps must be timezone-aware. Quiet-hour evaluation uses
  IANA `zoneinfo`; install system timezone data on platforms that omit it.
- The implementation is in-memory. Restarting the process resets dedupe history,
  digest contents, and budget accounting. Durable deployments should persist
  these structures transactionally in the host application.
- Locks protect each primitive's state. The manager's full multi-stage submit
  is not a distributed transaction; use a single manager instance per process
  or serialize submissions at the integration boundary.
- No claims are made about delivery latency, OS notification behavior, or
  user-perceived interruption reduction until measured in the target adapter.

## Tests

Run from repository root:

```bash
python -m unittest discover -s tests -p "test_notifications.py" -v
```
