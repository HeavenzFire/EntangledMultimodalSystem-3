# Seegool Sovereign Calendar — Phase 1 Architecture

**Creator and credit:** Zachary Dakota Hulse  
**Worker:** W07 — Calendar  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** seegool/w07-calendar-zachary-dakota-hulse

## Mission
Provide a privacy-preserving, local-first calendar with events, reminders, shared calendars, CalDAV interoperability, correct time-zone behavior, and reliable restoration. No behavioral profiling, advertising, telemetry, hidden pipelines, or mandatory cloud service.

## Component boundaries
1. **Domain core** — event/calendar identity, validation, recurrence metadata, time-zone semantics, invitation state, and permission policy. No network or UI dependencies.
2. **Persistence** — transactional local database, schema migrations, encrypted-at-rest integration boundary, and append-only change journal.
3. **Reminder scheduler** — local scheduling from event instants; re-computes after timezone/database changes; never sends event content to analytics.
4. **Sync engine** — explicit peers/accounts, per-object versions, idempotent change application, conflict records, retry/backoff, and checkpointed recovery.
5. **CalDAV adapter** — RFC 4791 collection operations and iCalendar (RFC 5545) serialization. Network access is opt-in and endpoint-scoped.
6. **Sharing and access** — least-privilege capabilities, revocation, expiry, and audit records stored locally. No public-by-default calendars.
7. **UI/API** — day/week/month/agenda views and stable APIs consumed by other Seegool workers.

## Time model
- Persist local wall-clock start/end values, an IANA timezone identifier, and explicit fold values for ambiguous fall-back times.
- Reject nonexistent local times (spring-forward gaps) instead of silently shifting them.
- Derive UTC instants only at scheduling, transport, and comparison boundaries.
- Preserve the original timezone identifier during iCalendar import/export.
- Recurrence expansion must occur in the event's timezone, not by adding fixed UTC durations.
- Use a maintained IANA timezone database supplied by the host/runtime; record its version when available.

## Storage and synchronization
- Local database is authoritative while offline.
- Each mutation receives a stable operation ID, object ID, actor/capability context, base version, and monotonic local sequence.
- Sync is idempotent and checkpointed. A failed sync must not discard local changes.
- Concurrent edits produce explicit conflict objects. Do not silently apply last-write-wins to event time, recurrence, attendee, or permission fields.
- Conflict resolution is a user-visible operation with a retained before/after record.
- Deletion uses tombstones until all authorized replicas acknowledge or the retention policy expires.

## CalDAV / iCalendar
- Implement RFC 5545 VEVENT serialization and parsing before broad server-specific extensions.
- Implement RFC 4791 collection discovery, querying, create/update/delete, ETag/conditional writes, and sync-token support where offered.
- Treat remote server content as untrusted input; validate size, recurrence complexity, URLs, and property values.
- Never transmit a calendar to a server unless the user explicitly configured that account and collection.

## Initial non-goals
- Behavioral recommendations or inferred scheduling.
- Contact harvesting or automatic attendee discovery.
- Advertising, analytics, telemetry, or third-party tracking.
- Mandatory cloud accounts.
- Autonomous sharing or invitations without user confirmation.
