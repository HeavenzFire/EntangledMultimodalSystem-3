# W06 Cross-Worker Consensus Protocol

**Protocol owner:** Zachary Dakota Hulse — Seegool Video W06  
**Ledger:** heavenzfire.event.v1  
**Branch:** seegool/w06-video-zachary-dakota-hulse

## Required event envelope

Every review event is append-only and carries:
- protocol: heavenzfire.event.v1
- event_id: globally unique immutable identifier
- occurred_at: UTC timestamp supplied by the trusted local event writer
- repository, branch, commit_sha, and changed_paths
- producer_worker and reviewer_worker
- review_scope and policy_version
- verdict: affirm | needs-evidence | reject
- evidence_refs: immutable commit, test, artifact, or reproducible-log references
- reason: mandatory for needs-evidence and reject
- supersedes: optional prior event ID; never edits prior history

Do not place private video bytes, credentials, personal data, or secret URLs in the ledger. Store evidence references and cryptographic digests, not content.

## Decision rules

1. Identify the required reviewers before implementation. At minimum: W06 Video, W07 MCP Registry, MCP Adapter, Identity, Privacy, Drive/Files, and Continuity. Add Search, Browser, Sophia AI, or device workers when their interfaces are touched.
2. Each reviewer independently inspects the exact commit SHA and changed paths.
3. AFFIRM requires reproducible evidence references. A verbal approval without evidence is not an affirmative vote.
4. NEEDS-EVIDENCE means the review is incomplete. It blocks merge and must include the missing proof.
5. REJECT means a concrete policy, correctness, privacy, or security failure. It blocks merge and requires a corrective commit plus a fresh review.
6. A missing vote is not consent. Duplicate reviewer votes are invalid for one review round.
7. Merge is permitted only when every required reviewer has an AFFIRM for the same candidate commit SHA and no unresolved REJECT exists.
8. Any code change after approval creates a new candidate SHA and invalidates prior approvals for changed paths.
9. The ledger is append-only. Corrections are new events that reference the event being superseded.
10. Never merge to main from this worker. Only the repository owner-controlled merge process may merge after consensus.

## Review checklist

- Privacy: no telemetry, ad tracking, covert analytics, or undeclared retention.
- Authorization: creator ownership enforced; no cross-owner reads/writes.
- Storage: integrity hashes, resumability, atomic publication, deletion propagation.
- Processing: codec sandboxing, resource ceilings, no ambient network access.
- Federation: explicit opt-in, revocable grants, no silent replication.
- Continuity: interrupted operations resume or roll back deterministically.
- Portability: creator can export original and derived assets with metadata.
- Tests: deterministic, reproducible, and linked to the reviewed commit.
