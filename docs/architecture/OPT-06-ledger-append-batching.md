# OPT#6 — Ledger append batching

## Scope

This change extends the existing UF-02 SQLite memory ledger; it does not introduce a
second ledger or change the `heavenzfire.event.v1` envelope. `append_many(records)`
validates every record before writing, then appends the ordered batch in one
`BEGIN IMMEDIATE` transaction. The existing `synchronous=FULL` setting, append-only
UPDATE/DELETE triggers, canonical JSON encoding, and SHA-256 predecessor chain remain
in force. A failed transaction rolls back the entire batch.

The single-record `append(...)` API remains source-compatible and delegates to the
same batch implementation with a one-record batch.

## OPT#5 cross-reference

OPT#5 branch: `fractal/opt5-swarm-batch-dispatch-20261214`.
OPT#6 is based on the UF-02 ledger implementation branch and provides the durable
write primitive that a swarm dispatcher can call after collecting an ordered batch.
A dispatcher must not acknowledge work until `append_many` returns successfully.
The ledger owns sequence assignment; workers must not allocate sequence numbers.

## Validation

Run:
```sh
python -m unittest discover -s tests -p "test_memory_ledger*.py" -v
python benchmarks/benchmark_memory_ledger_append_batching.py --records 1000 --repeats 5
```

The benchmark compares one-commit-per-record calls with batch sizes 8, 32, and 128
(defaults). It verifies the final chain after each run and reports medians and
throughput. It has no hardware-independent pass threshold.

## Guarantees and limits

- Ordered, atomic batch append within one SQLite database.
- Cross-process writer serialization through SQLite `BEGIN IMMEDIATE` and busy timeout.
- `synchronous=FULL` is retained; batching amortizes transaction/commit overhead,
  not the durability cost of a single commit.
- Hash chaining is tamper-evident, not a digital signature or externally anchored
  checkpoint.
- No network, telemetry, cloud replication, encryption, identity, or distributed
  consensus is added.
- No record deletion, mutation, retention policy, or schema migration is performed.
