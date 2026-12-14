# UF-02 — Memory Ledger

**Status:** implementation proposal on branch feat/uf-02-memory-ledger.  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3.

## Guarantees and non-guarantees

The implementation provides a local SQLite append-only table, transaction-serialized appends, SHA-256 hash chaining, and a verifier that detects altered payloads, broken links, and sequence gaps. SQLite triggers reject ordinary UPDATE and DELETE statements.

It is not a distributed ledger, encrypted store, authenticated identity system, access-control layer, signed audit log, backup system, or event-bus connection. A privileged actor able to rewrite the database and recompute the chain can defeat an unsigned hash chain. Deploy on an encrypted volume, restrict filesystem/database access, keep protected backups, and use signed checkpoints or an independently held HMAC/signing key if hostile-admin tampering is in scope.

## Data minimization and safety

- Store references and the minimum facts needed; avoid raw conversations, credentials, tokens, government identifiers, and unnecessary sensitive data.
- subject_ref should be a pseudonymous application-owned reference, not a person's name or contact details.
- Define consent, purpose, retention, deletion/cryptographic-erasure, export, and access policy before production use.
- Append-only is an integrity property, not a reason to retain information forever. A production deployment needs a documented retention mechanism and corresponding audit evidence.
- Never use memory alone to authorize safety-critical actions. Re-check current evidence and require human review for consequential decisions.

## heavenzfire.event.v1 envelope

A memory append can be represented as this transport-neutral event. to_event() constructs the envelope but does not publish it or claim other instances received it.

```json
{
  "schema": "heavenzfire.event.v1",
  "event_id": "UUID",
  "event_type": "memory.recorded",
  "occurred_at": "RFC3339 UTC timestamp",
  "producer": "service identifier",
  "subject_ref": "pseudonymous subject reference",
  "data": {
    "entry_id": "UUID",
    "sequence": 1,
    "memory_type": "preference | decision | observation | ...",
    "payload": {},
    "previous_hash": "64 lowercase hex characters",
    "entry_hash": "64 lowercase hex characters"
  }
}
```

Consumers must validate the schema/version, deduplicate by event_id and entry_id, validate hash formats, and independently verify chain continuity before trusting imported records. Delivery semantics, authentication, replay protection, ordering across producers, and conflict resolution belong to a separately specified transport.

## Local validation

From repository root:

```bash
python -m pytest tests/test_memory_ledger.py -q
```

Tests cover append/verify, hash linkage, invalid inputs, ordinary mutation rejection, tamper detection after bypassing SQLite triggers, and event-envelope construction. They do not prove encryption, authorization, multi-process deployment hardening, crash recovery across every filesystem, or distributed replication.

## Mini-worker review record

- Builder: implement local SQLite append-only ledger and event envelope.
- Tester: add unit tests for chain, validation, mutation guards, tamper detection, and event serialization.
- Adversary: identify unsigned-chain recomputation, privileged database rewrite, payload privacy, retention/deletion, and unauthenticated event delivery as residual risks; these are explicitly documented, not claimed solved.
- Documenter: document contract, guarantees, limitations, deployment controls, and test command.

These are role-based review passes within this task, not independent agents or external attestations.
