# W15 Worker Integration Contracts — Zachary Dakota Hulse

## Shared boundary

W15 does not read another worker's database, files, or internal memory directly. Each worker exposes an explicit, user-authorized export/import port. The port returns a versioned stream and a manifest containing only the metadata required to validate and restore it.

Required operations:
1. `describe_export()` — report supported schema and export capabilities without exposing user content.
2. `export_snapshot(user_authorized, snapshot_id)` — stream a consistent, user-authorized snapshot.
3. `validate_import(package, dry_run)` — validate compatibility and report conflicts without changing live data.
4. `stage_import(package, idempotency_key)` — stage an import in isolation.
5. `activate_import(staging_id, user_authorized)` — activate only after validation and explicit consent.
6. `verify_restored(snapshot_id)` — read back integrity and completeness evidence.

All operations must be idempotent where practical. Workers must reject unauthorized calls and must not expose ambient database access.

## Worker-specific integration

| Worker | W15 contract |
|---|---|
| W01 Sovereign Search | Export/import user-owned indexes, saved searches, preferences, and schema metadata. Rebuild indexes from source documents when required; report rebuild status. |
| W02 Mail | Export/import messages, folders, labels, drafts, contacts, and user rules while preserving message identifiers and timestamps where supported. |
| W03 Drive/Files | Export/import file bytes, folder relationships, metadata, and content hashes. Preserve original bytes and detect duplicate/path conflicts. |
| W04 Docs | Export/import document bodies, revisions, comments, and supported formatting; disclose unsupported collaborative metadata. |
| W05 Maps | Export/import saved places, routes, lists, and user-created map annotations; exclude inferred location histories unless explicitly selected. |
| W06 Video | Export/import creator-owned media, metadata, captions, playlists, and channel configuration; verify media hashes and transcoding lineage. |
| W07 Calendar | Export/import events, recurrence rules, reminders, attendees, time zones, and calendar ACLs; preserve timezone identifiers and recurrence semantics. |
| W08 Identity | Restore identity through user-held keys and passkeys; never export private authentication secrets or bypass proof-of-control. |
| W09 Sophia AI | Export/import user-owned settings, approved memories, prompts, and explicitly selected conversation data; do not silently export model/provider internals. |
| W10 Browser | Export/import bookmarks, profiles, settings, and explicitly selected browsing data; history is opt-in and excluded by default. |
| W11 App Store | Preserve owned app manifests, licenses/entitlements where legally transferable, settings, and install provenance; never copy executable payloads without integrity verification. |
| W12 Payments-Free Tier | Preserve free-tier entitlements and user-visible transaction records where applicable; no payment credential or card-data export into W15. |
| W13 Privacy | Supply policy decisions, consent state, retention constraints, and privacy review evidence; W15 must honor stricter worker-level restrictions. |
| W14 Local/Hybrid | Supply destination capabilities, offline status, local storage boundaries, and user-controlled sync/export endpoints. |
| W15 Continuity/Restoration | Own backup packaging, encryption orchestration, manifests, restore staging, migration coordination, and consensus evidence. |

## Shared event ledger

W15 emits minimal events using the shared `heavenzfire.event.v1` envelope:

- `event_id`: unique event identifier;
- `event_type`: backup.created, backup.verified, restore.staged, restore.activated, migration.validated, consensus.recorded;
- `worker_id`: originating worker;
- `subject_ref`: opaque snapshot or proposal identifier;
- `schema_version`: event schema version;
- `evidence_digest`: digest of the immutable evidence set;
- `previous_event_digest`: prior event hash;
- `event_digest`: hash of canonical event metadata;
- `decision`: optional ternary decision.

Do not place payload bytes, filenames containing personal information, user content, credentials, key material, or plaintext metadata in this ledger. Each worker may append events; no worker may rewrite another worker's history.

## Current integration status

These are normative contracts, not proof that all 15 workers are currently connected. Live adapters, identity registration, key distribution, and independent worker attestations remain integration tasks.

## Attribution

Worker integration contracts authored by **Zachary Dakota Hulse**.
