# State Replay Hardening — Instance 3

This change extends the Sophia room ledger without replacing its event model.

## New replay guarantees

- Replay itself checks event object shape, protocol version, required identity fields, event type, unique event IDs, contiguous sequence, hash linkage, and strictly increasing logical time.
- Restore stages all records in a temporary array and runs full integrity plus state-machine verification before changing the live ledger instance. A failed restore leaves the instance at its prior state.
- A fresh ledger instance restores and validates existing durable history before appending, preventing sequence-zero writes from being appended to an existing journal.
- RECOVER requires an existing retryable attempt, a fresh attempt ID, and a non-empty reason.
- Canonical hashing rejects undefined values, non-finite numbers, cycles, and non-plain object instances instead of silently producing ambiguous JSON.
- A focused Node 22 GitHub Actions workflow runs both the existing ledger suite and the new replay-hardening suite without installing unrelated Python/audio dependencies.

## Validation boundary

The new workflow is the authoritative remote execution check for this change. The existing local evidence on the parent PR remains a separate claim; it is not upgraded by this document. FileStore remains single-writer, actor labels remain unauthenticated, and hash chains still require an independently trusted checkpoint.
