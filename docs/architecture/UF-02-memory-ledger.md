# UF-02 — Memory Ledger

**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `feat/uf-02-memory-ledger`  
**Contract:** `heavenzfire.event.v1`

## Role in the Unified Field

The ledger is the durable memory-record store for the hybrid system. It persists locally in SQLite and can construct versioned event envelopes for a separately configured online event transport. Local append, retrieval, verification, correction, and export continue to work offline. This branch does not claim that a remote bus, peer replication, or online delivery has been connected.

## Guarantees

- SQLite append transactions are serialized with `BEGIN IMMEDIATE`.
- Canonical JSON and SHA-256 create a sequential integrity chain.
- Database triggers reject ordinary UPDATE and DELETE operations.
- Verification checks SQLite page integrity, sequence continuity, previous-hash links, and recomputed entry hashes.
- Retrieval by ID and pseudonymous subject reference.
- Corrections append a new record that points to the superseded record; history is not overwritten.
- Canonical JSON export includes a verification summary and all records.
- A file-backed database survives process restart; in-memory databases are rejected.

## Event integration

`to_event()` creates a `heavenzfire.event.v1` `memory.recorded` envelope. It does not publish, replicate, or guarantee delivery. Online integration must use an authenticated transport with TLS, producer identity, replay/deduplication, bounded retries, and explicit delivery receipts. Consumers must validate the shared JSON Schema and independently verify the chain. Do not silently merge divergent histories.

## Privacy and security boundary

This is an integrity primitive, not encryption, authorization, identity, signed audit, secure deletion, or distributed consensus. Deploy on encrypted storage, restrict file and backup permissions, use pseudonymous subject references, minimize payloads, and define consent, retention, export, and deletion/cryptographic-erasure policies. Do not store credentials, access tokens, government identifiers, or unnecessary sensitive data. Hash chaining does not protect against a privileged attacker who can rewrite the database and recompute the chain; use independently held signed checkpoints for that threat model.

Append-only is not a mandate to retain personal data forever. A production deployment must implement its approved retention and erasure policy without claiming that SQLite triggers alone satisfy it.

## Validation

Run:

```bash
python -m pytest tests/test_memory_ledger.py -q
```

Coverage includes append/verify, invalid input rejection, UPDATE/DELETE guards, tamper detection, versioned event construction, retrieval, append-only correction, deterministic export, and restart persistence. CI is the execution authority; a branch commit or test file is not evidence of a passing run.

## Role-based review passes

- **Builder:** SQLite append-only store, hash chain, query, correction, export, and event-envelope interface.
- **Tester:** adversarial tamper, invalid input, append-only, restart, and contract tests.
- **Adversary:** identified privileged database rewrite, lack of encryption/authorization/signatures, and missing remote transport/delivery semantics as residual risks.
- **Documenter:** recorded guarantees, non-guarantees, privacy requirements, and validation instructions.

These are role-based review passes, not independent agents or external attestations.
