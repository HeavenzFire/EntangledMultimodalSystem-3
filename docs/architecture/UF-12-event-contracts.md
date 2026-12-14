# UF-12 — Event Contracts

Protocol: heavenzfire.event.v1. Scope: shared event boundary for local/offline and online components.

## Envelope
Required fields: contract, event_id (canonical UUID), event_type, occurred_at (timezone-aware UTC ISO-8601), producer, and object-valued payload. Optional fields: correlation_id, causation_id (UUIDs), and idempotency_key. Unknown envelope keys fail closed. Payload shape is controlled by an explicitly registered EventContract; unregistered event types are rejected.

## Safety and integrity
- Strict JSON parsing rejects duplicate keys, NaN/Infinity, malformed and oversized envelopes.
- Canonical JSON uses sorted keys, compact separators, UTF-8 and finite numbers.
- Required/allowed payload fields and optional deterministic validators are enforced.
- Local JSONL ledger chains sequence, previous SHA-256 and record hash; append flushes and fsyncs.
- Verification detects malformed/truncated records, sequence breaks, tampering, duplicate event IDs and invalid contracts.
- Event ID and idempotency-key replay are rejected.
- Standard-library only; no networking, telemetry or payload logging.

## Hybrid boundary
Offline producers validate and append locally. Online transport adapters may replicate canonical records but must revalidate on receipt and preserve contract version, IDs, UTC time and hash provenance. No silent downgrade or reinterpretation is permitted. This package does not implement network replication, distributed consensus, encryption, or cross-process locking. SHA-256 chaining is not a digital signature. The lock is process-local; use one writer process per ledger file.

## Mini-worker review
- Builder: strict envelope, parser, allowlist registry and append-only hash-chain ledger.
- Tester: pytest cases cover shape, timestamps, UUIDs, strict JSON, allowlist, validators, replay, tampering and truncation.
- Adversary: documented single-process writer assumption and absence of cryptographic authenticity/network replication.
- Documenter: protocol and hybrid adapter boundary documented here.

## Verification
Code and tests are on the UF-12 feature branch. Run pytest -q tests/test_heavenzfire_event_contracts.py in the repository environment/CI before considering production verification. No live hybrid replication test is claimed.
