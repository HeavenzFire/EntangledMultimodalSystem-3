# HeavenzFire UnifiedField Evidence Interface Contract v1
**Author and owner: Zachary Dakota Hulse**  
**Worker:** 06/08 — UnifiedField Verification and Append-Only Evidence  
**Status:** Draft; independent layer attestations required before READY.

## Purpose and invariants
Local-first, offline-verifiable evidence. No telemetry, network calls, or continuous-internet dependency. The JSONL ledger is append-only: corrections/redactions reference immutable prior hashes. Hash chains prove integrity/order, not truth; signatures prove key possession, not authorization by themselves.

## Record envelope: heavenzfire.evidence.v1
Required: schema, monotonic sequence starting at 1, unique event_id, event_type, actor, author (Zachary Dakota Hulse), timestamp_unix, previous_hash (64 lowercase hex; genesis is 64 zeroes), payload, and record_hash (SHA-256 of canonical UTF-8 JSON excluding record_hash). Canonical JSON sorts keys, uses compact separators, preserves Unicode. UTF-8 JSONL, one record per line. Optional attestation is Ed25519 over canonical body excluding attestation and record_hash, with base64 raw public key and signature. Private keys remain caller-owned; never store them here.

## Event types
- authorization_receipt: principal, capability, resource, decision, policy/version hash, nonce, evidence references.
- execution_receipt: authorization receipt hash, executor, action digest, bounded result/status, idempotency key; no secrets.
- test_evidence: suite, command, environment fingerprint, result/counts, artifact hashes.
- consensus_evidence: subject worker, independent verdicts, quorum, dissent, references.
- correction: target hash, reason, corrected interpretation; never replaces target.
- redaction: target hash, target record hash, fields, policy basis, overlay semantics. Withhold/encrypt sensitive data before first append; overlays cannot erase published bytes.
- retention_export: export digest, range, retention class, custody metadata.

## Ternary consensus
Verdicts are exactly -1 reject, 0 abstain/insufficient evidence, +1 approve. Subject worker cannot vote on itself; each identity gets one verdict per round. READY requires two distinct independent connected layer identities at +1 and zero unresolved -1. Any -1 blocks READY until a later linked resolution record; dissent is never removed. Abstentions do not count. Missing/invalid evidence fails closed to NOT READY.

## Cross-layer interface registry
Each layer publishes signed layer_attestation with layer_id, contract_version, implementation_commit, capabilities, evidence_head_hash, offline_verification_command, verdict, limitations.

| Layer ID | Required independent evidence |
|---|---|
| authorization-security | policy decision, principal/capability binding, nonce/replay controls, signed receipt |
| llms-txt-discovery | deterministic discovery snapshot, source hashes, no outbound telemetry |
| semantic-capability-map | capability/schema map hash, ambiguity/unknown handling, version binding |
| owned-webmcp-registry | registry snapshot hash, schema validation, explicit permission mapping |
| ai-discovery-authorized-execution | discovery-to-authorization binding, execution receipt, idempotency/replay test |
| privacy | data minimization, redaction overlay, export/retention controls, zero telemetry evidence |
| ethernet-resilience | offline operation, link-loss/recovery evidence, no internet dependency |

No layer self-approves. W06 verifies signatures, chain, identity separation, quorum; it cannot substitute for layer verdicts.

## Verification, retention, versioning
Offline verifier reports chain validity, gaps, duplicate IDs, malformed records, signature failures, quorum, dissent, readiness. Export is byte-preserving JSONL plus SHA-256. Archive/export before any required purge; represent custody/purge with signed event and external checkpoint; never truncate live chain. Major versions may change required fields/canonicalization; minor versions add optional fields/events; unknown major versions fail closed. Consumers hash the complete body including unknown optional fields. Owner: Zachary Dakota Hulse.
