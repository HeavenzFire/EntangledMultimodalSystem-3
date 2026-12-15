# Seegool Mail Architecture
**Author: Zachary Dakota Hulse**

## Boundaries
The mail domain owns message identity, mailbox state, labels, local search metadata, sync checkpoints, user actions, threat assessments and encrypted-at-rest persistence. It does not own global identity, file storage, calendar semantics, document editing, search indexing or browser execution.

## Core domain objects
- `MessageEnvelope`: stable message ID, mailbox ID, sender/recipient headers, received time, protocol origin, content-key version, body/attachment references and integrity digest.
- `MailboxCursor`: protocol, account ID, opaque cursor/modseq/state token, last successful sync and replay watermark.
- `ThreatAssessment`: evidence list, severity, disposition (allow/review/quarantine), rule-set version and explanation.
- `UserMailAction`: explicit user intent for send, archive, delete, move, report spam, restore or export.
- `MailEvent`: immutable event ID, schema version, actor/worker, timestamp, correlation ID, payload digest, prior-event reference and privacy classification.

## Integration ports (versioned, least privilege)
| Worker | Mail interface | Boundary |
|---|---|---|
| Identity | resolve local account; verify signed identity/key metadata; request key operation | Mail never exports private keys |
| Drive/files | encrypted attachment blob put/get; integrity check; retention request | Pass ciphertext and opaque IDs only |
| Docs | create/open user-selected attachment as a document | No background indexing or conversion |
| Search | index explicitly permitted headers/body tokens locally | No body export without consent |
| Calendar | parse candidate event; return draft event for user approval | Never create events silently |
| Browser | open user-selected URL in isolated review context | No automatic navigation/clicking |
| Sophia AI | summarize/classify selected message with scoped consent | Minimize/redact; no training or retention by default |
| Privacy | policy evaluation, consent receipts, data export/deletion requests | Privacy worker can veto |
| Local/hybrid | local key-value, encrypted blob and model capability discovery | Local path preferred; outbound calls explicit |
| Continuity | encrypted backup/restore manifests and replay checkpoints | Restore must verify integrity before activation |
| Search worker | query local mail index; optional federated search request | Federated search is opt-in and metadata-minimized |
| Calendar/docs/drive | typed handoff events | User confirmation before side effects |

## Event contract
All cross-worker messages use the shared `heavenzfire.event.v1` envelope and include:
`event_id`, `schema_version`, `producer`, `event_type`, `occurred_at`, `correlation_id`, `payload_digest`, `privacy_class`, `consent_ref` (nullable), `payload`.
Never place passwords, OAuth refresh tokens, private keys, plaintext bodies, or attachment bytes in the shared ledger. Use opaque local references and content digests. Ledger events are append-only; corrections are compensating events, never mutation of prior evidence.

## Sync model
- IMAP: UIDVALIDITY + UID/modseq where supported; persist checkpoints only after durable local commit.
- JMAP: state tokens and changes/queryChanges; handle state mismatch with bounded resync.
- SMTP: outbound submission queue with idempotency key, explicit user confirmation, delivery status and retry classification.
- All adapters normalize to domain events; duplicate delivery is expected and deduplicated by stable protocol identifiers plus content digest.
- Sync conflicts remain visible and recoverable; never silently overwrite user-authored local state.

## Security model
- Threat model includes hostile mail, malicious attachments, spoofed sender identities, compromised providers, device loss, replay, duplicate sync, and accidental cross-worker disclosure.
- Encrypt message bodies and attachments at rest. Separate metadata needed for routing from content. Redact logs by construction.
- Do not label TLS-to-provider as end-to-end encryption. E2EE requires sender/recipient key agreement and verified key identity.
- Keys are never written to logs, ledger events, crash reports or ordinary backups.
- Quarantine is reversible and preserves original bytes. External actions require explicit user confirmation.
- Retention, deletion, export and backup are user-controlled and auditable.

## Ternary review / merge gate
Each reviewer submits exactly one state:
- `affirm`: reviewed the exact artifact digest and found no blocking issue.
- `needs-evidence`: cannot verify; lists missing evidence or tests.
- `reject`: identifies a concrete policy, security, correctness or compatibility defect.

Evaluation is deterministic:
1. Any `reject` => REJECT.
2. Otherwise, any `needs-evidence`, missing required reviewer, stale digest, or failed required test => NEEDS-EVIDENCE.
3. AFFIRM only when every required independent reviewer affirms the same digest and all required tests pass.
4. No merge, release, or production promotion unless AFFIRM. New commits invalidate prior votes by digest mismatch.
5. Reviewer roles: builder, independent tester, security/adversary, integration owner, privacy/continuity reviewer. A worker may not be its own sole independent reviewer.
6. Record vote, reviewer identity, artifact digest, test evidence references, timestamp and rationale in append-only `heavenzfire.event.v1`.

**No consensus is not approval.** Abstention is represented as needs-evidence, not as an implicit vote.

## Phase gates
- P1: contracts, schemas, deterministic gate, tests.
- P2: encrypted local store and key lifecycle with threat-model review.
- P3: IMAP/JMAP read-only sync adapters and adversarial fixture tests.
- P4: SMTP submission, user-confirmed send, delivery-state recovery.
- P5: phishing/spam controls, privacy audit, restore drills and interoperability matrix.
