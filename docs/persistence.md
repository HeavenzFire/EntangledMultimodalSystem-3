# Agent 12 — Persistence

The src/persistence package stores versioned JSON snapshots for a HeavenzFire room and Sophia state.

## Contract

- Schema v2 groups room and Sophia state and records a logical clock, revision, event sequence, participants, and Sophia verification history.
- Schema v1 snapshots migrate deterministically to v2; newer unknown schemas are rejected.
- SHA-256 over canonical JSON detects content modification. It is not a digital signature and does not prevent an attacker who can rewrite both the payload and digest.
- Writes use a same-directory temporary file, file fsync, atomic os.replace, and best-effort directory fsync.
- expected_revision provides in-process optimistic compare-and-swap. The lock is process-local; multi-process deployments require a single-writer owner or transactional backend.
- Secret-like field names (token, secret, password, credential, private_key, api_key) are rejected recursively. Encryption/key management is not implemented or claimed.

## Example

    from persistence import SnapshotStore, create_snapshot

    store = SnapshotStore("state/room-alpha.json")
    snapshot = create_snapshot(
        "room-alpha", {"active_task": "verify"}, {"focus": "wisdom"},
        participants=["builder", "verifier"], event_sequence=12,
        logical_clock=88,
    )
    digest = store.save(snapshot)
    restored = store.load()

Run focused tests with PYTHONPATH=src pytest -q -o addopts='' tests/test_persistence.py.
