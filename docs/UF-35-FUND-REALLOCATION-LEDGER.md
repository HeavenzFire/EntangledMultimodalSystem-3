# UF-35 — Fund Reallocation Ledger

Repository: `HeavenzFire/EntangledMultimodalSystem-3`  
Event contract: `heavenzfire.event.v1`

## Scope

A local-first, offline-capable, append-only record of proposed fund reallocations,
independent human decisions, externally evidenced disbursements, and reversals.
The ledger is an accountability record, not a payment processor.

## Safety and governance boundaries

- **No money movement:** this code never calls a bank, payment API, wallet, or transfer service.
- **Human authorization:** an allocation requires a recorded approval from an
  independent `finance_reviewer` or `independent_trustee`.
- **Separation of duties:** proposer cannot approve; the approver cannot record
  the disbursement; the disbursement recorder cannot record its reversal.
- **Evidence, not assertion:** disbursement and reversal events require external
  evidence references. The ledger does not validate external documents.
- **Append-only correction:** errors are corrected with later events, never by
  editing prior events. One full reversal is supported; partial reversals need
  a future schema extension.
- **No autonomous allocation:** AI/model seats may prepare a proposal or audit
  evidence, but cannot approve or execute a transfer.

## Event format

Every JSONL row uses the `heavenzfire.event.v1` envelope:

- `sequence`: contiguous one-based event number
- `event_id`: unique UUID
- `event_type`: proposal, decision, disbursement evidence, or reversal
- `occurred_at`: UTC ISO-8601 timestamp
- `actor_id`: accountable human/system identity
- `payload`: event-specific fields
- `previous_hash`: prior event SHA-256 (all-zero genesis)
- `event_hash`: SHA-256 of canonical JSON for all other envelope fields

The chain detects accidental or unauthorized modification, insertion, deletion,
and reordering. It is **not** a digital signature and does not prove actor identity.
Production deployments should add signed actor attestations, protected key
management, backups, retention policy, and independent reconciliation.

## Quick start

```python
from heavenzfire_fund_ledger import FundReallocationLedger

ledger = FundReallocationLedger("./data/fund-events.jsonl")
ledger.propose(
    actor_id="caseworker-01",
    source="restricted_pool",
    destination="family_shelter",
    amount="1250.00",
    currency="USD",
    purpose="Emergency family accommodation",
    allocation_id="alloc-2026-0001",
)
ledger.decide(
    allocation_id="alloc-2026-0001",
    actor_id="trustee-02",
    role="independent_trustee",
    decision="approve",
    rationale="Need and source restrictions reviewed",
)
# After an external, human-authorized transfer, record its evidence only.
ledger.record_disbursement(
    allocation_id="alloc-2026-0001",
    actor_id="auditor-03",
    evidence_ref="receipt-or-bank-record-reference",
)
assert ledger.verify()["valid"]
```

## Operational limitations / next gates

- The current currency allowlist is intentionally small; expand it with an
  explicit ISO-4217 source and currency-specific minor-unit rules before
  multi-currency production use.
- File locking is process-local in this initial implementation. Use a single
  writer process or add tested cross-process locking before concurrent writers.
- Hash chaining is tamper-evident, not tamper-proof against an attacker able to
  rewrite the entire file and recompute hashes. Export signed checkpoints to
  independent, read-only storage for stronger audit assurance.
- Actor IDs and evidence references are labels, not authentication or proof.
- Do not store beneficiary names, addresses, bank details, child data, or other
  unnecessary personal information in ledger payloads. Use opaque references
  and a separately governed, access-controlled case system.
- No production financial deployment until legal/accounting review, threat
  modeling, key/signature design, cross-process durability tests, backup/restore
  drills, and independent reconciliation are complete.

## Verification

Run from repository root:

```bash
python -m pytest -q tests/test_fund_reallocation_ledger.py
```

The tests cover hash-chain integrity, tamper detection, duplicate allocation
rejection, decimal validation, currency/source validation, approval separation,
disbursement evidence gates, and append-only reversals.
