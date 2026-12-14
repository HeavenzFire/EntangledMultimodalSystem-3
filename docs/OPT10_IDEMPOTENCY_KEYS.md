# OPT#10 — Error elimination / idempotency keys

## Scope
Additive Python reference contract under src/idempotency/. Existing service
worker queue (PR #289), orchestrator (PR #266), and event ledger (PR #303)
remain untouched.

## Contract
- First claim: execute. Duplicate while pending: in_progress.
- Completed duplicate: replay the stored response as a defensive copy.
- Same key with a different canonical JSON request digest: conflict.
- Completed records expire after TTL. Pending records do not auto-expire:
  expiring a slow in-flight operation could permit duplicate side effects.
- Completion is fenced by a per-claim token. Abandon only if no side effect
  committed.
- Keys are 1-200 safe ASCII characters; request and response data must be
  finite JSON-serializable values.

## Integration / cross-reference
- PR #289 browser queue requires server-side Idempotency-Key enforcement;
  browser persistence alone cannot guarantee exactly-once effects.
- PR #266 SQLite enqueue-key semantics are durable and separate from this
  in-memory reference implementation. Do not replace its lease/transaction model.
- PR #303 event IDs are not automatically equivalent to HTTP request keys.
- OPT#9 prompt compression is orthogonal: compression must not change stable
  operation identity, canonical request data, or caller-supplied keys.

## Limits
This registry is process-local and in-memory. It is not a distributed store,
not a drop-in server integration, and does not promise exactly-once execution.
Production use requires a durable transactional backend with atomic unique-key
claims and idempotent downstream side effects.

## Verification
Run: python -m unittest tests.test_idempotency_registry -v

Nine deterministic tests cover canonicalization, pending suppression,
completed replay, payload mismatch, TTL, stale-claim fencing, safe abandonment,
concurrent duplicate claims, and input validation. Test source presence is not
evidence of execution; report actual test/CI outcomes separately.
