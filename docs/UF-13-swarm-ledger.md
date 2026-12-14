# UF-13 — Swarm Ledger Integration

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

Contract: `heavenzfire.event.v1`

## Scope

`swarm_ledger.py` provides a durable, transport-neutral event ledger using
Python's standard-library SQLite and SHA-256. It supports disconnected local
operation, deterministic replay, and replication of per-source event chains.
Online transports can forward the same envelopes; transport authentication and
authorization remain the responsibility of the adapter and are not implied by
a valid hash.

## Event envelope

Each event contains exactly:

- `schema`: `heavenzfire.event.v1`
- `event_id`: globally unique safe identifier
- `event_type`: namespaced event type
- `source`: stable worker/node identifier
- `sequence`: contiguous positive sequence within that source
- `occurred_at`: timezone-aware ISO-8601 timestamp
- `payload`: JSON object
- `previous_hash`: previous event hash for this source (64 zeroes at genesis)
- `event_hash`: SHA-256 of canonical JSON for all preceding fields

Canonical JSON sorts object keys, uses compact separators, UTF-8, and rejects
NaN/Infinity. Payloads are limited to 1 MiB. Each source has an independent hash chain.

## Guarantees and boundaries

- SQLite transactions, WAL mode, and FULL synchronous mode provide durable
  commits and serialization of concurrent writers.
- Event IDs are idempotent: retrying the same envelope is safe; reusing an ID
  with different content is rejected.
- Replication rejects gaps, sequence collisions, and broken previous hashes.
- Replay verifies the complete source chain before returning events.
- Existing source history is verified before appends and replication writes; corrupted history fails closed.
- Hashes detect changes against a trusted checkpoint, but an attacker with direct database write access can rewrite an entire chain. Periodically export and independently sign or publish chain-head checkpoints for stronger tamper evidence.
- Hashes do not authenticate the event's sender.
- A hash chain is not a consensus protocol. Conflicting source histories require
  explicit operator resolution; this implementation fails closed.
- No network listener, cloud dependency, telemetry, or automatic data export is
  introduced by this component.

## Use

```python
from swarm_ledger import SwarmEventLedger

with SwarmEventLedger("state/swarm-ledger.sqlite3") as ledger:
    event = ledger.append(
        "worker.completed",
        {"worker": "builder", "task_id": "UF-13"},
        source="worker-builder",
    )
    verified_history = ledger.replay(source="worker-builder")
    report = ledger.verify()
```

A receiving peer calls `ingest(envelope)` for each source event in sequence.
Persist/export envelopes through an authenticated, encrypted transport when
online, or an explicitly transferred file when offline. Do not treat a valid
SHA-256 chain as proof of peer identity.

## Tests

Run:

```bash
python -m pytest tests/test_swarm_ledger.py -q
```

Tests cover persistence, deterministic replay, idempotency, conflicting IDs,
tampering, replication, sequence gaps, forks, independent sources, and input
validation.
