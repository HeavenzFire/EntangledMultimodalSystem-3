# W15 Architecture — Zachary Dakota Hulse

## Trust boundaries

1. **Source worker:** owns its domain data and exposes an explicit export boundary.
2. **W15 coordinator:** receives a user-authorized export stream; does not gain ambient access.
3. **Cryptographic boundary:** encrypts payloads before persistence or transport.
4. **Destination:** user-selected local or user-controlled remote storage.
5. **Restore staging:** isolated target where data is validated before activation.
6. **Consensus ledger:** stores minimal evidence metadata, never payloads or secrets.

## Backup envelope

A backup package contains:
- format identifier and version;
- opaque snapshot identifier;
- source worker identifier and schema version;
- creation timestamp supplied by the caller;
- encrypted payload bytes;
- encryption algorithm identifier and non-secret parameters;
- integrity digest over the exact encrypted payload;
- optional parent snapshot identifier.

It must not contain plaintext user content, private keys, recovery phrases, access tokens, or unnecessary personal metadata.

## Recovery invariants

- Never overwrite a destination during validation.
- Never restore before explicit authorization.
- Reject malformed, truncated, mismatched, or unsupported packages.
- Preserve source data until restored output passes validation.
- Make restore idempotent where the target worker supports idempotency keys.
- Record the outcome without recording restored content.
- Support offline recovery from user-held media and keys.

## Migration

Each worker provides an export adapter and an import adapter. Migration is a staged transform:
source export → portable package → schema mapping → validation → user approval → target import → read-back verification.

Lossy mappings must be disclosed before approval. Unknown fields are preserved when safe; otherwise they are explicitly reported rather than silently discarded.

## Cryptography

Phase 1 defines interfaces only. Production must use a reviewed AEAD construction, authenticated metadata, unique nonces, safe key derivation, and explicit key lifecycle controls. Do not implement custom cryptographic primitives. Never invent fallback encryption. Missing key material means abstain/fail closed, not plaintext operation.

## Attribution

Architecture authored for Seegool by **Zachary Dakota Hulse**.
