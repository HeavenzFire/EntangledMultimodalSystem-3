# UF-17 Karma Records

## Purpose
Karma Records is an evidence ledger for accountable actions, remediation, and verified outcomes. It is **not** a moral scoring system, a people-ranking system, a predictive-risk system, or a child/family surveillance tool.

## Contract
Every exported event uses `heavenzfire.event.v1` and event type `karma.recorded`.

Required payload:
- `actor_ref`: opaque pseudonymous actor reference
- `subject_ref`: opaque case/resource reference (never a person's name)
- `action_type`: lowercase action identifier
- `outcome`: `observed | reported | verified | corrected | resolved`
- `consent_basis`: `consented | authorized_duty | public_record | not_applicable`
- `evidence_refs`: up to 32 opaque evidence identifiers
- `related_event_ids`: up to 32 UUID event references

Envelope fields: `schema`, `event_type`, `event_id`, `recorded_at`, `previous_hash`, `payload`; `record_hash` is the SHA-256 digest of the canonical envelope excluding the digest itself.

## Storage and hybrid operation
- SQLite WAL + FULL synchronous commits provide durable local/offline writes.
- `pending_events()` exposes unsynchronized immutable envelopes.
- An online transport adapter may deliver pending events to the shared ledger, then call `acknowledge()` only for IDs accepted by the remote service.
- No network client, credentials, telemetry, or cloud dependency is embedded in this component. Transport is an explicit integration boundary.
- SQLite serializes concurrent writers using `BEGIN IMMEDIATE`; remote multi-node acceptance still requires server-side idempotency on `event_id` and an authoritative append/CAS policy.

## Safety and privacy boundaries
- No free-form narrative, names, contact details, addresses, precise locations, health data, or raw child/family records are accepted in the payload.
- Evidence must live in a separately access-controlled store; only opaque evidence references belong here.
- `reported` is not proof; `verified` requires a separate verifier and attributable evidence.
- Hash chaining is tamper-evident, not tamper-proof: a privileged attacker able to rewrite the entire database can recompute hashes. For stronger assurance, periodically anchor signed head hashes in an independently controlled append-only service.
- Corrections are new events referencing prior event IDs; do not rewrite historical event payloads.
- Retention, access, deletion, consent, and safeguarding rules must be defined by the responsible organization and applicable law before production use.

## Run
From this directory:
```sh
python -m unittest -v
```

## Integration
```python
from karma_records import KarmaLedger

ledger = KarmaLedger("data/karma.sqlite3")
event = ledger.append({
    "actor_ref": "actor:service-01",
    "subject_ref": "case:opaque-001",
    "action_type": "safeguard.reviewed",
    "outcome": "verified",
    "consent_basis": "authorized_duty",
    "evidence_refs": ["evidence:sha256-abc"],
    "related_event_ids": [],
})
assert ledger.verify()["valid"]
# Deliver ledger.pending_events() via the authorized online adapter.
# Acknowledge only event IDs confirmed accepted by the remote ledger.
```
