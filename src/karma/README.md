# KARMA Records

KARMA is a local-first, standard-library evidence ledger for accountability cases. It provides append-only JSONL records with SHA-256 hash chaining, content-addressed exhibit blobs, custody events, role-gated operations, redacted read projections, and integrity-checked audit exports.

## Security and evidentiary boundaries

- Hashes detect changes; they do **not** prove truth, origin, date, or legal admissibility.
- The hash chain is not digitally signed. An attacker able to rewrite the entire ledger can recompute it. Anchor exported head hashes in an independently controlled system for stronger non-repudiation.
- Exhibit files and metadata are not encrypted at rest. Protect the storage volume and backups with OS-level access controls and encryption.
- Built-in locking is process-local. Use a single-writer service or an OS-level lock when multiple processes may write.
- Redaction is a presentation/export projection. It never alters source ledger records or original exhibit bytes.
- The module does not make legal determinations or automatically establish chain-of-custody admissibility.

## API

```python
from src.karma import KarmaLedger, Role, RedactionPolicy

ledger = KarmaLedger("./private-karma-store")
ledger.create_case(
    case_id="CASE-2026-001", title="Review", actor="alice",
    role=Role.INVESTIGATOR, classification="restricted",
)
ledger.add_exhibit(
    case_id="CASE-2026-001", exhibit_id="EX-001", data=b"original bytes",
    filename="record.bin", media_type="application/octet-stream",
    actor="alice", role=Role.INVESTIGATOR,
)
ledger.record_event(
    case_id="CASE-2026-001", event="custody.transferred",
    payload={"from": "alice", "to": "bob"}, actor="alice",
    role=Role.INVESTIGATOR,
)
print(ledger.verify(role=Role.AUDITOR))
ledger.export_audit(
    "./audit-export.json", role=Role.AUDITOR, redaction=RedactionPolicy(),
)
```

Roles: `viewer` reads redacted projections; `investigator` creates cases, exhibits and events and reads full records; `auditor` verifies and exports; `admin` has all capabilities. Role strings are trusted application inputs, not authenticated identities. Production deployments must bind roles to verified principals and enforce authorization at the service boundary.

## Tests

From repository root:

```bash
python -m unittest discover -s tests -p 'test_karma_ledger.py' -v
```
