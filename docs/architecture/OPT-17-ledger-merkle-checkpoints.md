# OPT#17 — Ledger Merkle checkpoints

**Author / artifact attribution:** Zachary Dakota Hulse  
**Project:** HeavenzFire / UnifiedField / Sister Guardian  
**Implementation branch:** `fractal/opt17-ledger-merkle-checkpoints-20261214`

## Scope

OPT#17 extends the UF-02 SQLite memory ledger, including the OPT#6 atomic
`append_many` path. It adds an append-only checkpoint table in the same SQLite
database; it does not rewrite, compact, prune, or delete ledger records.

Each checkpoint commits the SHA-256 Merkle root of the contiguous entries appended
since the preceding checkpoint. Leaves and internal nodes use domain separation:
`SHA256(0x00 || entry_hash)` and `SHA256(0x01 || left || right)`. Odd-width levels
duplicate the final node. Checkpoint metadata is itself SHA-256 hashed and chained to
the preceding checkpoint.

Checkpoint creation uses `BEGIN IMMEDIATE`, verifies the complete ledger chain, and
writes one immutable checkpoint atomically. UPDATE and DELETE triggers protect the
checkpoint table. Inclusion proofs can be generated for entries inside a checkpoint
and verified independently against the supplied root.

## Cross-references and integration boundaries

- **OPT#6 — append batching:** the checkpoint layer consumes durable ledger entries
  after `append_many`; it does not change batch ordering, sequence assignment, or
  acknowledgement semantics.
- **OPT#16 — swarm/work-stealing:** the intended integration point is after a worker
  batch has been durably committed. OPT#17 does not dispatch work, schedule workers,
  or claim that an OPT#16 implementation has been verified. The OPT#16 branch/commit
  was not discoverable during this implementation pass; add its exact ref once
  available rather than guessing.
- **UnifiedField / Sister Guardian:** local library API only. No service worker,
  browser, network, cloud, telemetry, or remote replication behavior is introduced.

## API

```python
from src.heavenzfire.merkle_checkpoints import MerkleCheckpointStore

store = MerkleCheckpointStore("path/to/memory.sqlite3")
checkpoint = store.create_checkpoint()
status = store.verify()
proof = store.inclusion_proof(entry_sequence=1)
assert store.verify_inclusion_proof(proof)
```

A checkpoint can only be created when at least one new ledger entry exists.
Subsequent checkpoints cover only the new contiguous range.

## Verification

```sh
python -m unittest tests.test_memory_ledger tests.test_memory_ledger_batching tests.test_merkle_checkpoints -v
python benchmarks/benchmark_merkle_checkpoints.py --records 1000 --repeats 5
```

The benchmark measures ledger append throughput and checkpoint construction/verification
separately, and reports medians without hardware-independent performance claims.

## Security and durability limits

- Merkle roots provide tamper evidence and compact inclusion proofs.
- A root stored only beside the ledger is not an external trust anchor.
- This implementation does not sign roots, provide trusted timestamps, or protect
  against an attacker who can rewrite the database and all local checkpoints.
- SQLite `synchronous=FULL`, the existing ledger append-only triggers, and existing
  record hashes remain unchanged.
- Checkpoint rows are append-only; no deletion or mutation path is added.
- No new dependency is required.
