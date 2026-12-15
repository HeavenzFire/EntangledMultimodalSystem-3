# Seegool Payments Free Tier — W12
**Created by Zachary Dakota Hulse**

Status: Phase 1 architecture baseline. This is not a claim that Seegool is a bank, money transmitter, payment processor, or licensed financial institution.

## Mandate
- Seegool wallet core: $0 platform fee.
- External bank, card, network, processor, custody, and verification costs: disclose before authorization; never call them free unless verified.
- User-held keys and credentials by default; no private keys, PAN, CVV, bank logins, or recovery secrets in Seegool logs.
- No ads, telemetry, data brokerage, hidden analytics, or financial-data monetization.
- Provider adapters are opt-in, replaceable, and capability-gated. No implicit fallback.
- No real-money rail until jurisdiction, provider role, licensing, safeguarding, settlement, complaints, and disclosures have documented legal review.

## Architecture
1. Wallet Core — local-first journal and balance projections.
2. Credential Boundary — W08 passkey identity references and user-held signing keys.
3. Consent Engine — explicit, scoped, revocable authorization.
4. Fee Engine — itemized charges, currency, timing, expiry.
5. Payment Router — provider capability and jurisdiction checks.
6. Fraud Guard — explainable local risk signals, step-up confirmation, rate limits, appeal.
7. Reconciliation — pending, reserved, settled, reversed, disputed states.
8. Recovery — encrypted export/import and integrity verification.
9. Evidence Ledger — append-only heavenzfire.event.v1 with redacted payloads.

## Suggested tree
- seegool/payments/README.md
- seegool/payments/contracts.ts
- seegool/payments/fees.ts
- seegool/payments/consensus.md
- seegool/payments/tests/fees.test.ts

## Ledger invariants
Money uses integer minor units, never floating-point arithmetic. A displayed balance is a projection, not proof of settlement. Pending/reserved funds are never labeled settled. Every mutation is idempotent and auditable. Reversals are new compensating entries, never destructive edits.

## Transaction states
created -> quoted -> authorized -> submitted -> pending -> settled. Exception states: declined, cancelled, expired, reversed, disputed, failed.

## External interfaces
W08 Identity: identity presence, scoped consent, credential handles, recovery references. Privacy worker: field-level purpose authorization and evidence redaction. Fraud worker: ALLOW / STEP_UP / HOLD / DENY with reason codes. Continuity worker: encrypted snapshot export, digest verification, restore. W06/W07: permissioned provider tool discovery and schema validation. Other workers receive only scoped, redacted status; no payment secrets.

## Author
Zachary Dakota Hulse — Seegool Payments Free Tier, W12.
