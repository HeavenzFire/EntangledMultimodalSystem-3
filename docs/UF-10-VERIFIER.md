# UF-10 Verifier — implementation and evidence contract

Repository: `HeavenzFire/EntangledMultimodalSystem-3`  
Shared event contract: `heavenzfire.event.v1`  
Canonical schema: `contracts/event-envelope-v1.schema.json`

## Scope

The verifier is a deterministic, transport-agnostic assurance component. It runs with
the same standard-library implementation in a local process, an offline deployment,
or an online-connected deployment. It does not require a cloud service and does not
open sockets, read credentials, or collect telemetry.

## Verified invariants

- Exact event envelope version and allowlisted top-level/nested fields.
- UUID identity fields, bounded strings/arrays/objects, strict integer checks
  (booleans are not integers), event type syntax and classification.
- Evidence SHA-256 digest syntax and bounded metadata.
- Contiguous per-stream sequence numbers and per-node logical-clock monotonicity.
- Canonical JSON SHA-256 event digest and previous-hash continuity.
- Duplicate event IDs and tampered payloads are rejected.

The genesis event omits `previous_hash`; every later event must point to the
immediately preceding verified digest. Wall-clock timestamps are informational
and never used to establish ordering.

## API

```python
from unified_field.verifier import verify_event, verify_stream

single = verify_event(event)
ledger = verify_stream(events)
if not ledger.accepted:
    raise ValueError("; ".join(ledger.errors))
```

`VerificationResult` is immutable and exposes `accepted`, `errors`,
`event_count`, and `head_hash`.

## Run tests

From repository root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_unified_field_verifier.py' -v
```

## Trust boundary / explicit non-claims

A valid digest proves consistency with the supplied bytes, not who authored them.
A producer label is not authentication. This verifier does not validate signatures,
establish key trust, fetch remote evidence, prove that a locator exists, or provide
distributed consensus. Those checks belong to authenticated identity, evidence
custody, and transport adapters. A caller must not treat a successful hash-chain
check as producer authentication or safety approval.

The implementation is deliberately transport-neutral: local/offline/online
connectors submit the same event objects and must not bypass this verifier. Online
connectivity never becomes a prerequisite for local verification.
