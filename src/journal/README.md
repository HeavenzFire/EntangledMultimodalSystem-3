# Agent 54 — Sophia Reflection Journal

A local-first, consent-gated reflection journal. This module stores encrypted
content envelopes in an append-only JSONL ledger; it does not encrypt plaintext
itself and does not ship a key-management implementation.

## Security model

- **Explicit consent:** write, read, and export are separate scopes. Consent is
  purpose-bound, optionally expires, and can be revoked. Revocation immediately
  blocks reads and new writes under that consent.
- **No plaintext persistence:** callers must encrypt reflections before calling
  `record_reflection`. Only AES-256-GCM envelopes with a 12-byte nonce and
  authentication-tag-bearing ciphertext are accepted.
- **Narrow retraction:** every entry must have a unique data-encryption key (DEK).
  A retraction request is reviewed by a different principal. Approval calls the
  injected vault's irreversible `destroy_key`; a receipt is appended to the
  journal. Rejection is also recorded.
- **Append-only integrity:** canonical JSON, monotonically increasing sequence,
  previous-event SHA-256, fsync after each append, and verification on open.
- **Least privilege:** export requires its own explicit consent scope. Journal
  files are created with owner-only permissions where supported.

## Integration contract

Implement `KeyVault.decrypt(key_id, envelope)` and
`KeyVault.destroy_key(key_id)` using a vetted cryptographic library and a
durable key manager. Generate a cryptographically random DEK and nonce per
reflection. Never reuse a nonce with the same key. Persist only the envelope.
The key vault must enforce principal authorization and produce a verifiable
destruction receipt; a test fake is not a production vault.

Authenticate `actor` and `reviewer` outside this module. The strings passed
here are audit labels, not proof of identity. Place the journal directory on a
private local volume, back up encrypted data and keys separately, and define a
retention policy for backups. A hash chain detects edits but does not provide
writer authentication or non-repudiation; add a hardware-backed signature layer
if those guarantees are required.

## Retraction semantics and limitations

The ledger remains append-only: it retains that a reflection existed and that a
request was approved/rejected. The encrypted payload remains as ciphertext in
historical records. Destroying its unique DEK makes that payload cryptographically
unrecoverable only if every key copy, cache, export, and backup is also destroyed.
The module cannot prove external backup deletion. Do not describe this as physical
erasure. For maximum privacy, avoid sensitive labels and keep the ledger itself
access-controlled. Consent revocation blocks application reads; it is not a
substitute for key destruction.

## Tests

From repository root:

```bash
python -m unittest tests.test_journal -v
```
