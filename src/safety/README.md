# Agent 43: Safety and Consent

Deterministic safety primitives, not a complete security boundary by themselves.

## Invariants

1. No matching allow rule means ABSTAIN; explicit DENY rules dominate.
2. Rules can require authenticated identity, human approval, and complete evidence.
3. Consent is scoped to subject + capability + resource, expires, and can be revoked; only issuers in the registry's trusted-issuer allowlist may grant it.
4. Refusals, escalations, consent and injection events can be recorded in a SHA-256 chain.
5. Prompt-injection screening is heuristic defense-in-depth. External text is data, never authority; tool execution independently consults policy and consent.
6. SafetyGate authorizes only when policy returns ALLOW, active explicit consent exists, and audit append succeeds.

## Deployment limits

ConsentRegistry and DecisionLedger are in-memory implementations. They are suitable for deterministic tests and local integration, not multi-process production authorization or durable audit retention. Production requires transactional durable storage, authenticated principals, a trusted issuer allowlist configured outside agent control, reliable clocks, tamper-evident remote replication, key management, and OS/tool-level enforcement. A detected injection should quarantine its source and trigger review; a clean scan never proves content safe.

Run focused tests with pytest tests/test_agent43_safety.py.
