# W07 Calendar — Cross-Worker Interfaces

**Creator and credit:** Zachary Dakota Hulse

All interfaces are versioned, typed, permission-scoped, and transport-neutral. Workers exchange only the minimum fields required for the requested operation. No worker receives unrestricted calendar database access.

| Worker | Calendar interface | Boundary |
|---|---|---|
| W01 Search | CalendarSearchProvider | Search only calendars/events the caller may read; no indexing of private fields by default |
| Mail | InvitationInbox / InvitationSender | Parse invitation proposals; sending/accepting requires user authorization |
| Drive / Files | CalendarAttachmentResolver | Resolve explicitly attached files using scoped references; no bulk file crawl |
| Docs | DocumentEventLink | Link a document to an event with user-approved access |
| Maps | EventLocationResolver | Resolve/display event locations on demand; no background location profiling |
| Video | MeetingLinkProvider | Create or retrieve meeting links only after explicit request |
| Identity | ActorIdentityProvider | Verify actor and capability; Calendar stores stable opaque subject IDs, not identity dossiers |
| Sophia AI | CalendarAssistantContext | Minimum necessary context; read-only by default; proposed changes require confirmation |
| Browser | CalDavAccountAuthorization | User-authorized endpoint and credential scope; no ambient browser-cookie access |
| App Store | CalendarExtensionManifest | Extensions declare capabilities; no unrestricted event export |
| Privacy | PrivacyPolicyEvaluator | Evaluate data minimization, retention, consent, and access policy |
| Local/Hybrid | CalendarReplicaTransport | Explicit trusted peers, authenticated encrypted transport, resumable sync |
| Continuity | CalendarRestoreProvider | Export, backup, restore, integrity checks, and recovery checkpoints |

## Stable core contracts
- CalendarEvent: event ID, calendar ID, title, local start/end, IANA timezone, fold, recurrence metadata, visibility, version.
- CalendarMutation: operation ID, target ID, base version, actor ID, requested operation, timestamp.
- CalendarConflict: object ID, base/local/remote versions, conflicting fields, resolution status.
- CalendarCapability: subject, calendar scope, allowed actions, expiry, revocation state.
- CalendarSyncCheckpoint: peer/account ID, collection ID, sync token, last acknowledged sequence.

## Cross-worker rules
1. Authenticate the actor and authorize the specific action before reading or mutating.
2. Never use event content for profiling, ranking, ads, or unrelated model training.
3. Do not expose event titles, descriptions, attendees, or locations in generic logs.
4. Keep all network egress disabled unless a user configured the relevant connector.
5. Use stable opaque IDs across workers; do not leak local filesystem paths or database keys.
6. A downstream worker may request a scoped operation, never direct database access.
7. Record evidence for cross-worker verification without copying private event payloads.
