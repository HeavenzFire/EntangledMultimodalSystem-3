# UF-18 — Oasis Bridge

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Scope

Oasis is a transport-agnostic interoperability boundary for the Unified Field.
The implementation uses the shared event schema identifier
`heavenzfire.event.v1` and supports hybrid, offline, and online routing modes.

## Safety and routing contract

- Every event is validated before routing.
- Every publish requires an explicit authorization callback.
- Local authorization is checked before local delivery.
- Hybrid mode writes to the local transport (when configured) and local
  hash-chain evidence ledger before attempting any remote delivery.
- Remote delivery requires both `allow_remote=True`, a fresh positive
  authorization decision for the remote destination, and `classification=public`.
- Internal and restricted events are never sent to the remote transport.
- Remote transport failures are surfaced as `DeliveryError` and queued for
  explicit retry; retry checks remote authorization again.
- Duplicate event IDs are rejected within the lifetime of one bridge instance.
- Payloads must be JSON-serializable and the complete event is limited to 65,536 bytes. The bridge does not log payload contents.

## Event shape

`OasisEvent` carries:

| Field | Meaning |
|---|---|
| `event_id` | Caller-supplied idempotency key |
| `event_type` | Namespaced event name |
| `payload` | JSON-safe mapping; minimize personal data |
| `source` | Originating component |
| `classification` | `public`, `internal`, or `restricted` |
| `schema` | `heavenzfire.event.v1` |
| `occurred_at` | UTC ISO-8601 timestamp by default |

## Minimal integration

```python
from integrations.oasis_bridge import (
    DataClass,
    OasisBridge,
    OasisEvent,
)

bridge = OasisBridge(mode="hybrid", allow_remote=False)

def authorize(event, destination):
    # Replace with the application's authenticated policy decision.
    return destination == "local" and event.source == "trusted-component"

event = OasisEvent(
    event_id="support-0001",
    event_type="family.support.requested",
    source="trusted-component",
    classification=DataClass.INTERNAL,
    payload={"request_state": "opened"},
)
bridge.publish(event, authorize)
assert bridge.ledger.verify()
```

## Evidence and limitations

The hash-chain ledger stores event IDs, event digests, predecessor hashes,
and chain hashes; it does not store event payloads. `verify()` recomputes the
chain relation and detects altered digest/hash records.

**Important:** the current ledger and retry queue are in-memory process state.
They are not durable across restarts, distributed consensus, encrypted storage,
or a production-grade shared ledger. A durable adapter, authenticated identity
provider, persistent idempotency store, key management, retention policy, and
transport-specific integration tests remain required before production use.
The bridge does not claim to detect or redact arbitrary personal information;
callers must minimize payloads and classify data correctly.

## Test command

From the repository root:

```bash
python -m pytest tests/integrations/test_oasis_bridge.py -q
```

The tests cover schema rejection, authorization denial, local-only/offline
routing, internal/restricted-data isolation, duplicate IDs, retry behavior, local
transport failure recovery, and ledger tamper detection.
