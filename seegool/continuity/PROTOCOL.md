# W15 Cross-Worker Verification Protocol — Zachary Dakota Hulse

## Worker set

The gate has 15 fixed worker slots: W01 Sovereign Search; W02 Mail; W03 Drive/Files; W04 Docs; W05 Maps; W06 Video; W07 Calendar; W08 Identity; W09 Sophia AI; W10 Browser; W11 App Store; W12 Payments-Free Tier; W13 Privacy; W14 Local/Hybrid; W15 Continuity/Restoration. Worker display names and public keys are registered separately. An unknown identity cannot vote. Every vote must pass cryptographic verification against that worker's registered public key; a non-empty signature string alone is never sufficient.

## Evidence statement

Every proposal is evaluated against one immutable evidence-set digest. A vote binds:
- proposal identifier;
- proposal version;
- evidence-set digest;
- worker identifier;
- decision: `affirm`, `needs-evidence`, or `reject`;
- concise rationale code;
- evidence references (content hashes or stable repository references);
- signer identity and signature envelope supplied by the worker adapter.

No vote may be reused for a different digest or proposal version.

## Ternary semantics

- **AFFIRM:** worker independently verified the exact evidence set and accepts the change.
- **NEEDS-EVIDENCE:** evidence is missing, ambiguous, untested, or not independently reproducible.
- **REJECT:** worker found a concrete safety, correctness, privacy, compatibility, or charter violation.

## Decision rule

- Any valid REJECT → overall REJECT.
- Exactly 15 distinct, valid AFFIRM votes for the same proposal/version/evidence digest → AFFIRM / merge eligible.
- Any missing vote, NEEDS-EVIDENCE vote, invalid signature, duplicate identity, or digest mismatch → NEEDS-EVIDENCE. The verifier must fail closed when a key is missing, revoked, or unavailable.
- No majority override. No silent timeout-to-affirm. No merge on partial consensus.

Merge eligibility is not merge authorization. A repository owner must still authorize the merge under repository policy.

## Evidence ledger

Events are append-only and hash-linked. Corrections are new events that supersede earlier events; prior records are not rewritten. The ledger stores hashes and minimal metadata only, never backup payloads, plaintext keys, or personal content.

## Attribution

Protocol authored for Seegool by **Zachary Dakota Hulse**.
