# HeavenzFire Ledger Protocol v1

Dependency-free Node.js ESM append-only hash-chained state-transition ledger. Separates invariant proposal, independent verifier attestation, adversarial challenge, and coordinator commit.

## Packet lifecycle

| Packet | Actor | Required binding | Result |
|---|---|---|---|
| PROPOSE | invariant generator | invariant, evidence, proposal digest | Creates PROPOSED attempt |
| ATTEST | verifier other than proposer | exact invariant and proposal digest | Creates ATTESTED state |
| CHALLENGE | adversary / challenger | reason and optional evidence digest | Blocks commit; CHALLENGED |
| COMMIT | coordinator distinct from proposer and verifier | proposal, attestation, state digests | Commits matching attested proposal |
| RECOVER | recovery coordinator | failed attempt, reason, fresh attempt ID | Creates retry lineage without mutating failed attempt |

A recovered ID is marked RECOVERED and can be used by exactly one new PROPOSE. Attempt IDs cannot otherwise be reused. A challenged attempt cannot commit; retry with a new ID and obtain a new attestation.

## Packet envelope and clock

Every event carries version, eventId, type, attemptId, actor, logicalTime, sequence, previousHash, payload, and hash. Hash is SHA-256 over canonical JSON excluding hash. Object keys are sorted. Sequence begins at zero; genesis hash is 64 zeroes. Logical time is max(previous + 1, observedTime).

## Durability / replay

- FileStore appends one JSONL event and calls FileHandle.sync before returning.
- Torn final records fail closed as TORN_TAIL; they are preserved, not silently repaired.
- load() checks chain integrity and state-machine semantics.
- verifyLedger() checks unique event IDs, contiguous sequence, monotonic logical clock, previous-hash linkage, hashes, and state transitions.
- replayEvents() deterministically reconstructs state.
- Candidate transitions are replay-validated before durable append.

## Run

Node.js 20+:
`node --test tests/ledger.test.mjs`

## Security boundaries

Actor strings are labels, not authenticated identities. Production must bind actors to cryptographic identities and signed packets (e.g. Ed25519). Hash chaining detects edits relative to a trusted head but cannot prevent full-ledger rewrite if the attacker can also replace the trusted head; anchor it independently. FileStore is single-writer and does not implement locking, replication, quorum consensus, or cross-device transactions. Evidence digests do not prove the underlying tests were honestly executed. This module does not claim production certification or distributed consensus.
