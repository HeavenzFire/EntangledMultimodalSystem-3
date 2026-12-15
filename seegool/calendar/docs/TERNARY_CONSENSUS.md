# W07 Calendar — Ternary Consensus Protocol

**Creator and credit:** Zachary Dakota Hulse  
**Decision values:** AFFIRM / NEEDS-EVIDENCE / REJECT

## Evidence record
Every proposal or cross-worker change is evaluated against a versioned evidence packet containing:
- proposal ID and immutable revision/hash;
- affected components, interfaces, migrations, and threat boundaries;
- reproducible test commands and results;
- privacy/egress review;
- time-zone, recurrence, and sync correctness evidence where relevant;
- independent reviewer identity/worker and rationale;
- unresolved risks and rollback plan.

Evidence must avoid private calendar payloads. Synthetic fixtures are preferred.

## Decision semantics
- **AFFIRM** — evidence supports correctness, compatibility, privacy, and the stated scope.
- **NEEDS-EVIDENCE** — evidence is incomplete, tests are missing, or a dependency/claim is unverified. This blocks merge.
- **REJECT** — a demonstrated defect, policy violation, unsafe permission expansion, data-loss risk, or incompatible contract exists. This blocks merge.

## Merge gate
A change is merge-eligible only when:
1. W07 author verification is complete;
2. at least one independent relevant worker has reviewed the change;
3. all required reviewers return AFFIRM on the same immutable revision;
4. CI and deterministic tests pass;
5. privacy and data-loss checks pass;
6. no NEEDS-EVIDENCE or REJECT remains open;
7. the user/maintainer authorizes the actual merge.

Silence is not consent. Votes on different revisions do not combine. A changed commit invalidates prior approval for affected files. No direct merge to main is performed by this worker.

## Shared append-only ledger
Use the global heavenzfire.event.v1 ledger when its schema and write path are available. Until then, keep a branch-local evidence record under seegool/calendar/evidence/. Each record references hashes and test artifacts, not private event contents.
