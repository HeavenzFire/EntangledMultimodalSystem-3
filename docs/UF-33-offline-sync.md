# UF-33 — Offline Sync

Repository: **HeavenzFire/EntangledMultimodalSystem-3**

## Scope

A local-first, transport-agnostic event synchronization primitive for the Unified
Field / Muse sister-app workspace. The shared event contract is
`heavenzfire.event.v1`. The implementation uses only the Python standard library
(SQLite, JSON, SHA-256, and threading); it does not open sockets, call cloud APIs,
collect telemetry, or require a hosted service.

## Contract and behavior

- Every event has a stable SHA-256 ID over canonical JSON, an aggregate ID, sequence,
  predecessor ID, actor, timestamp, kind, and object payload.
- The portable envelope is `heavenzfire.sync-envelope.v1` with a digest over the
  complete envelope body.
- Import is transactional: malformed, tampered, duplicate-ID, missing-parent, or
  invalid-chain input leaves the local store unchanged.
- Repeated delivery is idempotent. Existing identical events count as duplicates.
- Concurrent offline edits are retained as sibling events and surfaced by
  `conflicts()`; the system does not silently apply last-write-wins.
- Import accepts out-of-order events when their dependencies are present in the
  same envelope.

## Minimal use

```python
from heavenzfire_sync import OfflineSyncStore

with OfflineSyncStore("device-a.sqlite3") as local:
    local.append("workspace-1", "device-a", "note.created", {"text": "draft"})
    portable = local.export_envelope()
    # Transfer portable via an operator-approved USB, LAN, or online channel.
    # On the receiving device:
    # result = remote.import_envelope(portable)
```

## Security and operational limits

- SHA-256 detects accidental or unauthorized content changes relative to the
  envelope digest; it is **not authentication**. A malicious sender can construct
  a new valid digest. Production peer identity requires an independently managed
  signing key, key rotation/revocation, and authenticated transport or signed
  removable-media workflow.
- The event log is append-only through this API, but SQLite files are not tamper-proof
  against a user or process with filesystem write access.
- Payloads are not encrypted by this library. Protect the database and transfer media
  with OS permissions and disk encryption; add application-level encryption before
  storing sensitive family, child-safety, or case data.
- No automatic conflict resolution is performed. Human- or policy-authorized review
  is required before merging consequential records.
- Do not use this module as an emergency alert channel or as a sole source of truth
  for immediate child-safety or crisis response.

## Verification

Run the focused tests with:

```bash
python -m pytest tests/test_offline_sync.py -q
```

Test cases cover round-trip, idempotence, concurrent branches, tamper detection,
atomic rollback on missing dependencies, and out-of-order delivery.

## Mini-worker responsibilities

- **Builder:** implemented the SQLite-backed local event store and portable envelope.
- **Tester:** authored focused tests; execution remains pending because the linked ZDH
  Desktop Commander device was offline and no GitHub Actions run was available for
  this branch at verification time.
- **Adversary:** added cases for tampered content, missing predecessors, replay,
  concurrent sibling edits, and out-of-order delivery; SHA-256 is integrity checking,
  not sender authentication.
- **Documenter:** recorded the contract, limits, run command, and evidence status here
  and in `UF-33-offline-sync-ledger.json`.
