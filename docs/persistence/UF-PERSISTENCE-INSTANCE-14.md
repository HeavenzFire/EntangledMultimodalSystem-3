# UF Persistence — Instance 14

Repository: HeavenzFire/EntangledMultimodalSystem-3
Branch: instance-14/persistence
Base: main
Token: HF-SOPHIA-ROOM-20261213-V1

## Scope
File-backed, local append-only SQLite persistence interoperable with UF-33's shared heavenzfire.event.v1 event contract and heavenzfire.sync-envelope.v1 transfer envelope. This is not a distributed consensus service, encrypted vault, or post-quantum cryptosystem.

## Verified sibling contract
UF-33 branch feat/uf-33-offline-sync-20261214 was inspected at commit 2a0544c17cc43cab2200ce3356d9b48cba8c4e8c. Its compare against baseline 59cb88ab489f6d5706be234e495f70d8bec13228 reports four commits ahead and zero behind. The sibling event has exactly these fields: schema, aggregate_id, sequence, predecessor_id, occurred_at, actor_id, kind, payload, event_id. Event identity is SHA-256 over canonical JSON excluding event_id. Its sync envelope contains schema, events, digest.

Instance 14 was revised to match those exact event fields, deterministic identity rule, envelope name, canonicalization, digest rule, predecessor validation, idempotent import, and sibling-fork visibility. This is a source-level contract comparison; no runtime cross-import test has been executed.

## Persistence contract
- File-backed SQLite only; no ephemeral in-memory mode is accepted for a persistence claim.
- WAL journal, synchronous=FULL, 10-second busy timeout, serialized append/import transactions.
- Event IDs are deterministic SHA-256 hashes over the canonical event body.
- Import is atomic, idempotent, accepts out-of-order events when parents are present, and rejects missing parents, tampering, malformed data, and identity collisions.
- Concurrent siblings are retained and reported; append is blocked for aggregates with unresolved forks.
- verify() validates event identity, root sequence, predecessor existence, aggregate identity, and sequence continuity.
- Database file permissions are best-effort 0600 on POSIX. Windows ACLs remain host-managed.

## Adversarial limits
- SHA-256 IDs and envelope digests are integrity checks, not sender authentication. A malicious sender can construct a different valid event and digest.
- SQLite files remain editable by principals with filesystem access. A signed external checkpoint is needed to anchor history against whole-file rewrite or rollback.
- No encryption at rest, key management, peer authentication, remote transport, consensus, or policy-based conflict resolution is included.
- WAL sidecar permissions, directory ACLs, backups, disk-full behavior, power-loss behavior, and Windows durability need deployment-level validation.
- The older src/core/ethical_dao.py uses process-randomized Python hash() as a placeholder and keeps blocks in memory; it is not durable or quantum-resistant.
- watcher_simulation.py's literal fake timestamp proofs and simulated signatures are not cryptographic evidence.

## Verification command
Run from repository root:
    python -m pytest -q tests/persistence/test_sqlite_event_store.py

Tests cover restart durability, exact event shape, deterministic IDs, envelope round-trip, idempotent import, concurrent sibling detection, append blocking during unresolved forks, out-of-order imports, tamper detection, invalid input, and atomic rejection.

No test execution or CI pass is claimed. The repository returned no GitHub Actions push run for the latest branch commit when checked.

## Role verdicts (static review; not separate agents)
- Builder: PASS — file-backed store and shared-schema event/envelope operations committed.
- Tester: NOT RUN — tests authored; execution pending.
- Adversary: CONDITIONAL — integrity is not authentication; full rewrite, rollback, host compromise, and backup threats remain.
- Documenter: PASS — contract, limits, verification command, and handoff recorded.

## Handoff packet
- packet schema: heavenzfire.packet.v1
- instance: 14; component: persistence
- event schema: heavenzfire.event.v1
- sibling: UF-33 Offline Sync, branch feat/uf-33-offline-sync-20261214
- interoperability status: source-level schema and canonical identity alignment; runtime interoperability not executed
- merge authority: Zach only; no merge requested.
- next: run focused tests; perform actual two-store cross-import against UF-33; add signed external checkpoints, backup/restore and Windows crash-recovery tests.
