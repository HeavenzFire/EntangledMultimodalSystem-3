# UF-03 State Replay

## Scope

This implementation adds deterministic, fail-closed replay for the versioned
`heavenzfire.event.v1` event envelope. It is standard-library-only and does not
execute event-supplied code.

## Event envelope

Each event has exactly these fields:

- `contract_version`: `heavenzfire.event.v1`
- `event_id`: stable, non-empty producer-assigned identifier
- `event_type`: one of `state.set`, `state.delete`, `state.increment`
- `sequence`: contiguous positive integer, beginning at checkpoint sequence + 1
- `timestamp`: ISO-8601 timestamp with an explicit UTC offset
- `payload`: operation object
- `prev_hash`: SHA-256 hash of the preceding event, or checkpoint anchor
- `event_hash`: SHA-256 of canonical UTF-8 JSON for every preceding field

Canonical JSON uses sorted keys, compact separators, UTF-8, and rejects NaN/Infinity.
The genesis anchor is SHA-256 of the literal
`heavenzfire.event.v1:genesis`.

## Supported operations

- `state.set`: `{"path":["a","b"],"value":...}`
- `state.delete`: `{"path":["a","b"]}`
- `state.increment`: `{"path":["a","count"],"amount":1}`

Paths are non-empty lists of object keys. Missing intermediate objects are rejected;
increment initializes a missing leaf to zero. There are no arbitrary reducers,
imports, callbacks, shell commands, or dynamic execution.

## Checkpoints and replay

A checkpoint contains exactly `checkpoint_version`, `sequence`, `state`,
`last_event_hash`, and `checksum`. The checksum covers the first four fields
using the same canonical JSON encoding. Replay accepts an ordered suffix only:
it does not sort, skip, or deduplicate events silently. Every event must have the
next sequence, a unique ID within the suffix, the correct predecessor hash, a
valid timestamp, an exact schema, and a matching event hash.

A replay error aborts the operation. The input checkpoint and input event objects
are not mutated. The caller must persist the returned state and anchor atomically;
this module intentionally does not pretend to provide a durable database or
cross-process transaction.

## Usage

```python
from heavenzfire.state_replay import make_checkpoint, make_event, replay

checkpoint = make_checkpoint({"counter": 0})
event = make_event(
    event_id="producer-unique-1",
    sequence=1,
    event_type="state.increment",
    payload={"path": ["counter"], "amount": 1},
    prev_hash=checkpoint["last_event_hash"],
)
result = replay(checkpoint, [event])
assert result.state["counter"] == 1
```

## Validation

Run the focused suite with:

```bash
python -m pytest -q tests/test_state_replay.py
```

The tests cover deterministic replay, checkpoint resume equivalence, set/delete/
increment, tampering, chain forks, gaps, reorder, duplicate IDs, checkpoint
corruption, invalid timestamps, unsupported operations, schema mismatch, and
empty suffix behavior.

## Operational limits / next integration gate

- SHA-256 detects accidental or malicious modification only when the trusted
  checkpoint anchor is protected; it is not a digital signature or identity proof.
- Event producer authentication, durable append, atomic checkpoint storage,
  retention, multi-writer ordering, and ledger transport are intentionally outside
  this pure replay core and require separately authenticated infrastructure.
- A shared ledger/event bus was not available to this implementation session.
  This component defines and tests the event contract but does not claim live
  cross-instance synchronization.
