# UF-16 — Codex Archive

**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Contract:** `heavenzfire.event.v1` (schema version 1)  
**Status:** implementation branch; storage adapter and cross-service integration remain explicit follow-up work.

## Purpose

Provide a small, dependency-free archive primitive for preserving Codex entries and system evidence. The archive is append-only at the API boundary and tamper-evident through a SHA-256 hash chain. It does not claim that a hash chain is a digital signature, trusted timestamp, encryption, or durable storage.

## Components

- `src/quantum/cosmic/codex_archive.py`: frozen-dataclass record envelope, canonical JSON hashing, validation, append-only in-memory chain, verification, JSONL export.
- `schemas/heavenzfire.event.v1.codex-record.schema.json`: machine-readable envelope schema.
- `tests/test_codex_archive.py`: contract, integrity, chain, duplicate-ID, credential-key and export tests.

## Record contract

Required fields: `event_type`, `schema_version`, `record_id`, `created_at`, `kind`, `source`, `payload`, `previous_hash`, `record_hash`.

- `event_type` is exactly `heavenzfire.event.v1`.
- `created_at` must be ISO-8601 with an explicit timezone.
- `record_hash` is SHA-256 over UTF-8 canonical JSON of every field except `record_hash`; keys are sorted and separators compact.
- First record has `previous_hash: null`; each subsequent record points to the prior record's `record_hash`.
- IDs are unique within one archive instance.
- Credential-shaped payload keys (password, secret, token, api_key, access_key, private_key) are rejected. Do not archive personal data or credentials; redact/minimize at the source.

## Minimal use

```python
from src.quantum.cosmic.codex_archive import CodexArchive, CodexRecord

archive = CodexArchive()
first = CodexRecord.create(
    record_id="codex-0001",
    kind="codex.entry.created",
    source="codex-service",
    payload={"title": "Safety principles", "classification": "public"},
)
archive.append(first)
jsonl = archive.export_jsonl()
assert archive.verify()
```

To append a second record, pass `previous_hash=archive.head_hash` to `CodexRecord.create`.

## Operational boundaries / adversarial review

- **No persistence claim:** `CodexArchive` is in-memory. A production adapter must use atomic append, durable fsync/transaction semantics, access controls, backups, and recovery tests.
- **No authenticity claim:** anyone able to rewrite the entire chain can recompute hashes. For provenance, sign checkpoints with managed keys and independently anchor checkpoint hashes.
- **No confidentiality claim:** JSONL is plaintext. Encrypt at rest/in transit in the adapter; keep keys outside the repository.
- **Replay/concurrency:** the adapter must serialize writers or use compare-and-swap on the expected head hash.
- **Privacy:** the current guard rejects common credential field names, not arbitrary secrets or personal data. Apply data classification, consent, minimization, and redaction before calling the API.
- **Availability:** verify chain on load and before export; fail closed on corruption. Do not silently repair or skip records.

## Verification

Run:

```bash
python -m unittest discover -s tests -p 'test_codex_archive.py' -v
```

The tests are authored but have not been executed in this hosted repository-editing session. CI evidence must be attached after a runner executes them.
