# Seegool Sovereign Calendar

**Created by Zachary Dakota Hulse · Worker W07 — Calendar**

Phase 1 establishes the privacy-first domain core and architectural contracts for Seegool Calendar.

## Current scope
- Local wall-clock event model with IANA timezone identifiers.
- Explicit handling of ambiguous daylight-saving fall-back times.
- Rejection of nonexistent spring-forward wall times.
- Cross-worker contracts, architecture, and ternary review rules.

## Development
Requires Python 3.10 or newer.

From this directory:

```bash
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

The domain core has no network access, telemetry, or third-party runtime dependencies.

## Planned phases
1. Domain model, time-zone invariants, architecture, interfaces, and verification rules.
2. SQLite persistence, migrations, append-only local change journal, and recovery.
3. Reminder scheduling and recurrence expansion.
4. CalDAV/iCalendar import-export and conditional synchronization.
5. Shared calendars, capabilities, conflict resolution, and cross-worker integration.

No production-readiness claim is made for Phase 1.
