# UF-23 Pediatric Shield

## Purpose and boundary

Pediatric Shield is a narrow, privacy-first decision-support gate for family
safety resources and human review. It is not a monitoring product, clinical
diagnostic system, abuse classifier, emergency dispatcher, or autonomous
reporting/enforcement agent. It must never replace a child's trusted adult,
qualified professional, emergency service, or applicable safeguarding process.

## Non-negotiable controls

- Deny by default; only two actions are allow-listed: display public safety
  resources and create a human-review task.
- No continuous tracking, message scanning, biometric collection, profiling,
  automated risk inference, or automated contact/reporting.
- Accept policy codes only. Names, birth dates, addresses, precise locations,
  phone numbers, narratives, media, health records, and identifiers are out of
  scope and rejected from event payloads.
- Consent is purpose-bound, time-limited, revocable, and requires an out-of-band
  verified guardian assertion. Child assent is required by default. This code
  does not verify identities, ages, legal authority, or legal sufficiency.
- Consequential or sensitive work requires human review. Missing review returns
  ESCALATE, not ALLOW.
- Missing or failed audit storage returns DENY. No cloud fallback is performed.
- Audit events use the shared `heavenzfire.event.v1` envelope and contain only
  a generated event UUID, timestamp, source/type, decision, reason code, and
  policy version. There is no subject identifier or free-text field.

## Event ledger

`schemas/heavenzfire.event.v1.pediatric.schema.json` defines the strict event
shape. `HashChainLedger` is a local reference sink that writes JSONL records
with a SHA-256 hash chain and exposes `verify()`. It is not a production
shared-ledger service. A production adapter must implement the same
`append(event)` contract, enforce append-only access, authenticate writers,
protect keys/storage, and prove durability/availability before deployment.

## Human safeguarding

When there is a concern that a child may be in immediate danger, this component
must not delay contacting local emergency services or the appropriate child
protection professional. The software does not assess whether a report is
legally required. That decision belongs to trained humans following local law
and organizational safeguarding policy.

## Verification

Run the focused suite from the repository root:

```bash
python -m pytest tests/test_pediatric_shield.py -q
```

The tests cover allow-list enforcement, consent expiry/revocation/purpose,
child assent, human review, ledger outage fail-closed behavior, payload
minimization, tamper detection, and rejection of extra sensitive fields.

## Deployment blockers

This is a policy-core reference implementation, not a deployed pediatric
service. Before any real-world use: obtain child-safeguarding/legal/privacy
review; define jurisdiction-specific guardian authority and assent rules;
conduct threat modeling and independent penetration testing; validate the
shared ledger adapter, key management, retention/deletion policy, incident
response, accessibility, and human escalation staffing; and complete a formal
safety case. Do not use for real child records until those gates pass.
