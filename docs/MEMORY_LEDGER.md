# HeavenzFire Memory Ledger

A dependency-free, append-only JSONL event ledger using the shared `heavenzfire.event.v1` envelope.

## Guarantees and limits

- Canonical JSON + SHA-256 links each event to the previous event.
- Sequence, event IDs, schema, timestamps, evidence references, and hashes are validated.
- Appends are serialized with a cross-platform advisory lock; writes are flushed and fsynced.
- Repeated event IDs are idempotent: a retry returns the original event.
- Credential-like payload keys are rejected.
- Verification detects altered records, broken links, duplicate IDs, malformed records, and truncated final lines.
- **Not a signature or external timestamp authority.** A party able to rewrite the entire file can recompute the chain. Publish signed checkpoints to an independently controlled location for stronger tamper evidence.

## Event envelope

Required fields: `schema`, `event_id`, `sequence`, `timestamp`, `actor`, `event_type`, `payload`, `evidence`, `prev_hash`, `hash`.

Evidence items require a human-readable `source`; optional `sha256` must be 64 lowercase hexadecimal characters. Store source references and digests, not private source contents.

## Run

```bash
python -m unittest discover -s tests -p "test_heavenzfire_memory_ledger.py" -v
python heavenzfire_memory_ledger.py --ledger ./data/memory.jsonl verify
python heavenzfire_memory_ledger.py --ledger ./data/memory.jsonl append --actor legion-2 --type claim.recorded --payload '{"claim":"example","status":"unverified"}'
```

The ledger file and its `.lock` sidecar are runtime data and should be stored outside source control. Add both to local ignore rules before using real records. Do not put credentials, secrets, or unredacted sensitive personal data in payloads. Distinguish observations, claims, hypotheses, decisions, and independently verified outcomes in `event_type` and `payload.status`.

## Review protocol

- Builder: implements the format and append/verify operations.
- Tester: runs the test suite independently and reports exact output.
- Adversary: attempts tampering, truncation, duplicate IDs, malformed evidence, and credential leakage.
- Documenter: records guarantees, limitations, and reproducible commands.

No model or author can self-certify a claim as verified. A separate reviewer must attach an evidence-backed review event.
