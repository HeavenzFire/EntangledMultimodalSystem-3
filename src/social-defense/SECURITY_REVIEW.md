# Agent 56 security review notes

## Review invariants
- Sender claims are assertions, not authentication.
- Registry identity must match exactly one enabled principal.
- A registered principal must have an approved channel; an absent or mismatched channel is never silently accepted.
- Contradicted authority claims always require human escalation.
- Risk scoring is explainable triage, not a verdict of intent.
- Ledger entries contain redacted summaries only; the hash chain is tamper-evident, not cryptographically signed.

## Adversarial cases covered by the unit suite
- Correct registry identity, sender address, and approved channel.
- Claimed executive identity not present in the registry.
- Sender-address mismatch combined with credential solicitation.
- Unapproved communication channel.
- Duplicate/ambiguous registry entries.
- Benign low-signal message.
- Score bounding and finding explanations.
- Ledger append/verification, tampering detection, and oversized-summary rejection.

## Evidence status
The test suite and a Python 3.11/3.12/3.13 GitHub Actions matrix are committed. A workflow run was observed queued for an earlier branch commit; no passing result is claimed here. Confirm the latest branch-head workflow result before treating this component as release-ready.
