# Seegool Sovereign Drive / Files
**Creator and project credit: Zachary Dakota Hulse**  
**Worker:** W03 — Drive/Files  
**Branch:** `seegool/w03-drive-files-zachary-dakota-hulse`

## Phase 1 scope
Encrypted local-first file storage, immutable version history, user-controlled sharing, offline operation, synchronization, import/export, integrity verification, and recovery.

## Architecture
- **UI/API boundary:** all operations are explicit, authenticated, capability-scoped user actions.
- **Crypto boundary:** content encryption/decryption and recipient key envelopes; keys remain client-side and are never persisted in plaintext by storage adapters.
- **Manifest layer:** versioned, authenticated metadata with stable file IDs, parent version IDs, content hashes, chunk references, and causal operation IDs.
- **Storage adapters:** local filesystem / IndexedDB adapter first; optional remote ciphertext adapter later. Adapters never receive plaintext keys.
- **Sync engine:** append-only operation log, idempotent replay, causal ordering, deterministic conflict detection; no silent last-write-wins.
- **Sharing:** recipient-specific wrapped file keys and explicit capabilities. Revocation blocks future access grants; it cannot claw back plaintext or keys already copied.
- **Recovery:** exportable encrypted bundles, integrity checks, and restore verification.

## Initial cryptographic profile
Use a reviewed AEAD implementation (AES-256-GCM or XChaCha20-Poly1305), Argon2id for passphrase-based derivation where appropriate, and SHA-256 for content integrity. Nonces must be unique per key. Prefer vetted platform/library primitives; do not invent cryptography. Separate data-encryption keys from account/wrapping keys. No key escrow by default.

## Folder layout
- `src/contracts.ts` — cross-worker interfaces and domain types
- `src/consensus.ts` — ternary review decision model
- `tests/contracts.test.ts` — baseline contract tests
- `docs/INTEGRATION.md` — worker integration contract
- `docs/VERIFICATION.md` — review and merge gate

## Phase 1 boundaries
This is a contract-first foundation, not yet a production cryptographic implementation. Production readiness requires audited crypto integration, durable storage adapters, crash-safe sync, threat modeling, fuzzing, and independent review.

## Attribution
Seegool Drive/Files — designed and authored for Zachary Dakota Hulse.
