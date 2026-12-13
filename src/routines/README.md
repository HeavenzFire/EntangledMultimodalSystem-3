# Agent 38 — Routines & Schedule

Persistence-backed in-room routine scheduler. It stores local wall-clock schedules and an IANA timezone, then resolves each occurrence to UTC. No cloud service, telemetry, or third-party scheduler is required.

## Capabilities
- One-time, daily, and weekday-selected weekly schedules.
- DST handling: nonexistent wall times advance to the first valid minute; ambiguous fall-back times choose the earlier occurrence (fold=0).
- Quiet-hour suppression, including windows crossing midnight; reminders defer to the next quiet-window end in the routine timezone.
- Restart recovery: latest missed occurrence is coalesced and recovered once by default, subject to `misfire_grace_seconds`; `catch_up="skip"` records it as skipped. This avoids replay storms.
- SQLite persistence and unique occurrence keys make repeated polling/restarts idempotent.
- Explicit acknowledgement via `mark_completed`; `due_reminders` exposes reminders ready for delivery. Notification adapters remain outside the deterministic scheduler.

## Runtime and tests
Requires Python 3.9+ (stdlib `zoneinfo`; minimal systems need the OS IANA tzdata package).

```bash
python -m unittest discover -s tests -p 'test_routines.py' -v
```

## Example
```python
from datetime import time, datetime, timezone
from src.routines import Routine, Schedule, RoutineEngine, SQLiteRoutineStore

store = SQLiteRoutineStore("data/routines.sqlite3")
store.upsert(Routine(
    id="morning-review", name="Morning review", timezone="America/Chicago",
    schedule=Schedule(local_time=time(8, 30), frequency="weekly", weekdays=(0,1,2,3,4)),
    quiet_start=time(22), quiet_end=time(7), catch_up="latest",
))
engine = RoutineEngine(store)
engine.materialize_due(datetime.now(timezone.utc))
for reminder in engine.due_reminders(datetime.now(timezone.utc)):
    print(reminder.routine_id, reminder.deliver_at, reminder.reason)
```

The scheduler accepts only timezone-aware `now` values. Persisted instants are UTC; recurrence intent remains local wall time, so DST changes do not shift the chosen clock time.
