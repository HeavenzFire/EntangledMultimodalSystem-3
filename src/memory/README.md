# HeavenzFire Memory Bridge

Local-first, append-only continuity ledger. Uses only Node.js built-ins; no network, telemetry, cloud dependency, or persistence side effects.

## Guarantees and boundaries

- SHA-256 hash chain over canonical JSON bodies; each record commits to its predecessor.
- Per-ledger sequence numbers and monotonic logical clocks reject gaps, reordering, and stale clocks.
- Ed25519 detached attestations bind a signer to a record hash.
- Signed continuity tokens bind ledger identity, sequence, head hash, and logical clock.
- Vector-clock causal dominance resolves ordered updates. Concurrent updates remain as both candidates; neither is silently discarded.
- Export/import uses portable JSON-compatible bundles supplied by the caller.
- Replay validates records on import and invokes a caller-supplied handler without mutating the ledger.

## API

- `new MemoryLedger({ ledgerId, actorId, records? })`
- `append({ type, payload, eventId?, timestamp?, vectorClock? })`
- `attest(recordOrEventId, privateKey, keyId?)` / `verifyAttestation(attestation, publicKey)`
- `exportBundle({ attestations? })` / `importBundle(bundle)`
- `createContinuityToken(privateKey, keyId?)` / `MemoryLedger.verifyContinuityToken(token, publicKey)`
- `verifyBundleContinuity(bundle, token, publicKey)` rejects valid-prefix truncation against a trusted signed checkpoint
- `MemoryLedger.resolveConflict(left, right)`
- `replay(handler, { fromSequence? })`

## Run tests

```bash
node --test test/memory/memory-ledger.test.js
```

## Threat model

A hash chain detects changes relative to a trusted checkpoint; it does not identify the author. Ed25519 signatures authenticate only when the public key is obtained through a trusted channel. An attacker who can replace an unsigned bundle and its claimed head can construct a different internally consistent chain. This module does not provide encryption-at-rest, key custody, durable filesystem writes, multi-device consensus, or protection from a compromised signing key. Those require separately reviewed adapters and operational policy.
