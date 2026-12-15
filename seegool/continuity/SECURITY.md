# W15 Security Requirements — Zachary Dakota Hulse

## Security posture

W15 is fail-closed. If encryption, key access, signature verification, integrity validation, or authorization is unavailable, the operation must stop without falling back to plaintext or implicit trust.

## Key handling

- Keys are user-controlled and supplied through a dedicated key-provider boundary.
- Do not write keys, recovery phrases, tokens, or decrypted payloads to logs, manifests, event ledgers, crash reports, or test fixtures.
- Prefer hardware-backed or OS-protected key storage where available, while preserving a portable user-controlled recovery path.
- Key rotation and revocation must be explicit, versioned, and tested.
- A lost key must not be silently bypassed by a vendor or administrator.

## Backup safety

- Encrypt before persistence or network transfer.
- Authenticate both payload and security-relevant metadata.
- Use a reviewed AEAD implementation; do not write custom cryptography.
- Enforce unique nonces per key and algorithm requirements.
- Verify ciphertext digest and authenticated decryption before restore.
- Keep immutable originals until the restored copy has passed validation.

## Restore safety

- Stage into an isolated destination.
- Require both successful validation and explicit user approval.
- Prevent path traversal, symlink escape, archive bombs, duplicate path overwrite, and unsafe deserialization.
- Provide dry-run and conflict reports before activation.
- Make interrupted restores resumable or safely restartable.

## Privacy

- No telemetry, analytics, advertising identifiers, profiling, or hidden export.
- Event records contain only minimal metadata and cryptographic references.
- User-selected remote storage is a destination, not an authorization to inspect or mine user content.

## Attribution

Security requirements authored by **Zachary Dakota Hulse**.
