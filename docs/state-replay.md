# UF-03 State Replay

## Contract alignment

The Python replay projection mirrors the proposed `heavenzfire.event.v1`
envelope in Instance 9's PR #302. PR #302 is still an open, unmerged branch;
this implementation does not import its files. Required fields include
`schema`, UUID `event_id`, `stream_id`, positive `sequence`,
node-scoped `logical_clock`, timezone-aware `occurred_at`, UUID
`session_id`, `producer`, dotted `type`, `aggregate`, UUID
`correlation_id`, `classification`, object `payload`, `previous_hash`,
and `event_hash`. Optional envelope fields are `causation_id`, `trace`,
`consent_refs`, `capability_refs`, and `evidence_refs`.

## State projection

Only three event types mutate this projection:

- `state.set`: `{"path":["a","b"],"value":...}`
- `state.delete`: `{"path":["a","b"]}`
- `state.increment`: `{"path":["a","count"],"amount":1}`

Unknown event types fail closed. Paths are non-empty lists of object keys.
Missing intermediate objects are rejected; increment initializes a missing
leaf to zero. No arbitrary reducers, imports, callbacks, shell commands, or
dynamic execution are permitted.

## Checkpoints and replay guarantees

A checkpoint contains a version, sequence, projected state, last event hash,
stream ID, per-node logical-clock high-water marks, and checksum. A sequence-zero
checkpoint must use the genesis anchor. A nonzero checkpoint must carry a
non-genesis SHA-256 anchor and logical-clock high-water marks.

Replay requires a contiguous ordered suffix from exactly one stream. It rejects
duplicate event IDs, sequence gaps/reordering, stream mismatch, logical-clock
regression, malformed envelope fields, unsupported operations, predecessor
mismatch, event-hash mismatch, and checkpoint-checksum mismatch. It does not
mutate caller-owned checkpoint or event objects. Resume tests compare a replay
split at a checkpoint with a full replay from the initial checkpoint.

## Hash interoperability — unresolved integration gate

This implementation computes SHA-256 over compact, sorted-key UTF-8 JSON for
the event object excluding `event_hash`. The PR #302 envelope validator checks
hash-field syntax but does not yet specify the canonical hash algorithm. The
parallel Node.js ledger in PR #300 currently uses a different event envelope
and hash field naming. Therefore cross-runtime hash compatibility is **not
verified**. Before connecting producers, consumers, or durable ledgers, agree
one canonicalization profile (prefer RFC 8785/JCS or a rigorously restricted
JSON value profile), genesis anchor, field names, and chain semantics, then add
cross-language golden-vector tests.

## Operational limits

This is an in-memory deterministic projection, not a durable ledger. It does
not implement producer authentication, signatures, atomic persistence, storage
recovery, cross-process locking, multi-writer consensus, or live shared-ledger
transport. SHA-256 only detects modification relative to an independently
trusted checkpoint. The caller must atomically persist the returned state and
checkpoint. The component's handoff event is a local evidence artifact; it was
not appended to an authoritative shared ledger because no accepted shared
append route was available during this work.

## Validation

Run `python -m pytest -q tests/test_state_replay.py`. Tests cover canonical
envelope construction, deterministic replay, checkpoint resume equivalence,
set/delete/increment, event tampering, wrong predecessor, sequence gaps,
reordering, duplicate IDs, checkpoint corruption, invalid timestamps,
unsupported operations, non-finite values, schema mismatch, logical-clock
regression, stream mismatch, and empty suffix behavior.

## Cross-instance review

- PR #302: proposed event contract registry and in-process bus; envelope shape
  reviewed, hash algorithm remains unspecified.
- PR #300: parallel Node.js state replay and atomic restore; logic reviewed,
  but its current event schema is not wire-compatible with this Python envelope.
- PR #306: memory-ledger work; shared append route remains unverified.
