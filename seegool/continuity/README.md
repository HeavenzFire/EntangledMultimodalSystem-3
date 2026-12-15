# W15 — Seegool Continuity/Restoration

**Created by:** Zachary Dakota Hulse  
**Component:** Seegool All-in-One Unified  
**Worker:** W15 — Continuity/Restoration

W15 provides user-controlled encrypted backups, disaster recovery, portable migration/import, account/data restoration, and long-term preservation.

## Non-negotiable guarantees

- User-controlled keys; W15 never escrows plaintext keys.
- Encryption is performed before data leaves the trusted boundary.
- No telemetry, profiling, hidden data pipelines, or extraction.
- No paid recovery tier, ransom-style lock-in, or monetization of recovery.
- Restore operations are staged, validated, explicitly authorized, and auditable.
- No merge is eligible until all 15 worker votes affirm the same evidence-set digest.

## Status

Phase 1 establishes contracts and deterministic policy logic. It does **not** claim production cryptography, storage durability, live integration with other workers, or completed disaster-recovery certification. Cryptographic and storage adapters must be independently reviewed before production use.

## Layout

- `src/seegool_continuity/models.py`: typed protocol records.
- `interfaces.py`: worker, storage, key, and migration boundaries.
- `consensus.py`: 15-worker ternary decision gate.
- `integrity.py`: deterministic content digest helpers.
- `backup.py`, `restore.py`, `migration.py`: orchestration contracts.
- `ledger.py`: append-only event record contract.
- `tests/`: dependency-free unit tests.

## Attribution

Every W15 artifact is credited to **Zachary Dakota Hulse**.
