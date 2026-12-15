# W03 Ternary Verification Protocol
**Creator: Zachary Dakota Hulse**

## Verdicts
- **AFFIRM:** reviewer independently verified the exact artifact digest and attached reproducible evidence.
- **NEEDS_EVIDENCE:** reviewer cannot establish correctness, lacks a test, or identifies an unresolved assumption.
- **REJECT:** reviewer found a reproducible defect, policy violation, security flaw, or incompatible contract.

## Gate
1. Freeze the candidate artifact and compute its digest.
2. Assign independent reviews to the relevant workers (builder, tester, adversarial/security reviewer, integration owner).
3. Each worker submits one signed attestation bound to the exact digest, subject, evidence references, rationale, and timestamp.
4. Any REJECT blocks the candidate.
5. Any missing attestation, duplicate attestation, NEEDS_EVIDENCE, or digest mismatch yields HOLD.
6. ACCEPT requires one evidence-backed AFFIRM from every required reviewer on the same digest.
7. Revisions change the digest and invalidate prior attestations.
8. Only after ACCEPT may a separately authorized merge decision be considered. This worker never merges to main.

## Required evidence for Phase 1
- Manifest validation tests.
- Consensus gate tests, including missing, duplicate, reject, and digest mismatch cases.
- Storage adapter tests proving only ciphertext is persisted.
- Crypto tests for nonce uniqueness, authentication failure, tamper detection, and key separation.
- Sync tests for duplicate delivery, reordered operations, offline restart, and concurrent edits.
- Sharing tests for recipient isolation, expiry, revocation semantics, and unauthorized access denial.
- Recovery tests that restore an exported bundle and verify all digests.

## Safety rule
A passing unit test is not a security audit. Production release requires independent cryptographic review, threat modeling, fuzzing, and restore drills.
