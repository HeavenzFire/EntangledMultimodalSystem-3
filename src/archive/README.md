# Memorial of the Unremembered — archive core

A local-first Python archive primitive for preserving names, histories, testimony,
cultures, and lives with dignity, consent, accuracy, attribution, and accountability.

## Guarantees

- Python standard library + local SQLite. No ads, telemetry, network calls, remote
  search, or third-party service dependency.
- New records default to unknown consent and private scope. Public access requires
  explicit granted consent; consent alone does not grant publication permission.
- Evidence classes distinguish documented history, first-person testimony,
  interpretation, mythology, unknown information, and contested claims.
- Documented-history claims require a provenance source attached to the same record.
- Corrections are proposals; a different reviewer must accept/reject them.
  Accepted changes preserve the superseded revision and increment the version.
- Withdrawal purges active narrative, claims, sources, revisions, and correction
  content, leaving a minimal tombstone.
- A SHA-256 event chain detects event edits and broken links while the full chain
  is retained. It is not a signature and cannot defeat an administrator who rewrites
  the database and recomputes the chain; without an externally retained checkpoint,
  truncating the final events is also not detectable.
- Consent denial and withdrawal both purge active content and leave minimal
  tombstones; neither state can be reopened on the original record.
- Public record views omit internal source custodians and access notes; source citations
  included in a public record must themselves be safe to disclose.
- Search is offline literal-substring search. Readers discover only public records.

## Security boundaries

This is not a complete application security system. Caller-supplied roles are
policy inputs, not authenticated identities. The host application must authenticate
users and enforce session/CSRF controls. SQLite secure_delete is enabled, but does
not guarantee forensic erasure from SSD wear-leveling, filesystem snapshots, WAL
copies, backups, or previously exported copies. Use full-disk encryption, encrypted
backups, controlled key custody, and a documented retention/erasure process. The
built-in SQLite backup snapshot is consistent and integrity-checked, but is not
itself encrypted; store it only on an encrypted local volume and test recovery.
Use opaque actor identifiers and keep personal details out of audit metadata.

Unknown and disputed information must remain labeled. Never silently convert
testimony into documented fact, mythology into history, or absence of evidence into
evidence of absence. Public release remains a separate human editorial decision.

## Quick start

```python
from src.archive import ArchiveStore

with ArchiveStore("./data/memorial.sqlite3") as archive:
    record_id = archive.create_record(
        title="A life remembered",
        body="A narrative preserved with permission.",
        actor="archivist:local-session",
        consent_state="granted",
        publication_scope="private",
    )
    source_id = archive.add_source(
        record_id, source_type="oral-history-interview",
        citation="Interview transcript, collection 2026-01.",
        actor="archivist:local-session",
    )
    archive.add_claim(
        record_id, statement="The date is corroborated by the cited record.",
        evidence_class="documented_history", source_id=source_id,
        actor="archivist:local-session",
    )
```

## API

- create_record, set_consent, add_source, add_claim
- submit_correction, review_correction, withdraw_consent
- get_record, search, export_record, backup_to, integrity_check, verify_event_chain

All timestamps are UTC ISO-8601; IDs are random UUIDs.

## Tests

```bash
python -m unittest discover -s tests -v
```
