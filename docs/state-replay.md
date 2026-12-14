# UF-03 State Replay

## Canonical event contract

The replay engine consumes the shared `heavenzfire.event.v1` envelope used by
`src/events/contracts.mjs` (Instance 9 / PR #302), not a private replay-only
envelope. Required fields include `schema`, `event_id`, `stream_id`,
`sequence`, `logical_clock`, `occurred_at`, `session_id`, `producer`,
`type`, `aggregate`, `correlation_id`, `classification`, `payload`,
`previous_hash`, and `event_hash`. Optional contract fields include
`causation_id`, `trace`, `consent_refs`, `capability_refs`, and
`evidence_refs`. Identifiers are UUIDs; sequence and node logical-clock
counters are positive integers; timestamps include an explicit UTC offset.

## Replay operation vocabulary

The state projection recognizes only three dotted event types:

- `state.set`: `{"path":["a","b"],"value":...}`
- `state.delete`: `{"path":["a","b"]}`
- `state.increment`: `{"path":["a","count"],"amount":1}`

The event envelope remains extensible at the contract level; unknown event types
are rejected by this state projection. Paths are non-empty lists of object keys.
Missing intermediate objects are rejected; increment initializes a missing leaf
to zero. No arbitrary reducers, imports, callbacks, shell commands, or dynamic
execution are allowed.

## Hashing and checkpoints

This component hashes the canonical event object excluding `event_hash`, using
SHA-256 over compact, sorted-key UTF-8 JSON. The first event links to the
checkpoint's trusted `last_event_hash`; a sequence-zero checkpoint uses SHA-256
of `heavenzfire.event.v1:genesis`. Events must be supplied in order with no
sequence gaps, duplicate IDs, or broken predecessor links. The checkpoint
checksum covers its version, sequence, state, and last event hash.

**Cross-language hashing is an integration gate:** the PR #302 envelope
validator currently checks hash-field syntax, not the hash algorithm. The Python
profile here must be agreed with the event-bus and ledger implementations before
events produced by other runtimes are accepted as cryptographically verified.
Do not assume equivalent hashes for floating-point values without a shared
canonicalization specification (prefer RFC 8785/JCS or an explicitly restricted
JSON value profile).

## Safety and durability boundaries

Replay fails closed and does not mutate caller-owned event or checkpoint objects.
It is a pure in-memory projection: it does not claim durable storage, atomic
checkpoint writes, producer authentication, signatures, cross-process locking,
multi-writer consensus, or live shared-ledger transport. SHA-256 detects
modification only when the checkpoint anchor is independently trusted.

## Validation

Run `python -m pytest -q tests/test_state_replay.py`.
The suite covers deterministic replay, checkpoint resume equivalence, state
operations, event tampering, predecessor mismatch, sequence gaps/reordering,
duplicate IDs, checkpoint corruption, invalid timestamps, unknown operations,
non-finite numbers, schema mismatch, and empty suffix behavior.

## Cross-instance coordination

- Event contract reference: PR #302.
- Parallel state replay hardening: PR #300 (Node.js ledger implementation).
- Memory ledger work: PR #306.
- This component is a Python state projection over the shared event envelope;
  it is not a replacement for the append-only event bus or the Node.js durable
  ledger. Integrate only after independent contract and hash-profile agreement.
