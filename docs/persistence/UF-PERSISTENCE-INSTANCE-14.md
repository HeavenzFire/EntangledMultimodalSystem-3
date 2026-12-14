# UF Persistence — Instance 14

## Scope
Durable local append-only persistence for the heavenzfire.event.v1 envelope, using Python standard-library SQLite. This is not a distributed ledger, encrypted vault, consensus system, or post-quantum cryptosystem.

## Contract
- SQLite WAL journal, synchronous=FULL, 10-second busy timeout, serialized BEGIN IMMEDIATE append transactions.
- Canonical JSON payloads reject NaN/Infinity and non-JSON objects.
- Each event carries UUID, UTC timestamp, schema marker, sequence, previous SHA-256 hash, and current SHA-256 hash.
- Identical UUID/type/payload retries are idempotent; UUID reuse with different content is rejected.
- verify() recomputes sequence, schema, link, and event hashes.
- Database file permissions are best-effort 0600 on POSIX. Windows ACLs remain host-managed.

## Adversarial limits
- SHA-256 chaining detects partial modification, but an attacker able to rewrite the whole database can recompute the chain. External signed checkpoints are needed for stronger tamper evidence.
- No encryption at rest, key management, authentication, remote replication, event bus, cross-instance merge semantics, or multi-node consensus.
- WAL sidecar permissions, directory ACLs, backups, disk-full and power-loss behavior require deployment-level validation.
- Existing src/core/ethical_dao.py uses process-randomized Python hash() as a placeholder and keeps blocks in memory; it is not quantum-resistant or durable.
- Existing watcher_simulation.py creates JSON snapshots but its literal fake timestamp proofs and simulated signatures are not cryptographic evidence.

## Verification command
Run from repository root:
    python -m pytest -q tests/persistence/test_sqlite_event_store.py

Tests cover restart durability, ordering/linkage, canonical payloads, idempotent retry, conflicting IDs, invalid inputs, schema versioning, and tamper detection. CI execution is required before release; no test pass is claimed without runner output.

## Role verdicts (static review; not separate agents)
- Builder: PASS — module and focused tests authored.
- Tester: NOT RUN — test suite is committed but has not been executed in this session.
- Adversary: CONDITIONAL — integrity chain is not authenticity; full rewrite, host compromise, rollback, and backup threats remain.
- Documenter: PASS — contract, limitations, run command, and handoff included.

## Handoff packet
- packet schema: heavenzfire.packet.v1
- instance: 14; token: HF-SOPHIA-ROOM-20261213-V1
- component: persistence; branch: instance-14/persistence; base: main
- event envelope: heavenzfire.event.v1
- status: implementation committed; tests authored, not executed; no merge requested.
- next: run CI; verify SQLite durability and ACLs on Windows; add signed external checkpoints and backup/restore tests before production-grade claims.
- merge authority: Zach only.
