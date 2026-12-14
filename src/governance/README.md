# Agent 58 — Governance

Local-first proposal and voting state machine with explicit quorum, immutable
votes, preserved dissent, hash-chained event history, and coordinator commit
receipts.

## Policy semantics

- Electorate is captured and sorted when the proposal is created.
- Proposer voting is disabled by default.
- One immutable vote per eligible member: approve, reject, or abstain.
- Abstentions count toward participation but not the decisive-vote approval ratio.
- Finalization waits for all eligible votes or proposal expiry.
- Default policy: 50% participation, 60% approval among decisive votes,
  minimum one approval.
- Every event is appended to JSONL with SHA-256 chain verification.
- Commit requires an approved decision and binds coordinator, decision hash,
  artifact SHA-256, and timestamp in a verifiable receipt.

## Quick start

~~~python
from src.governance import EventLedger, GovernanceEngine, QuorumPolicy

engine = GovernanceEngine(EventLedger("data/governance/events.jsonl"))
proposal = engine.create_proposal(
    "Adopt release gate", "Independent review required.",
    "zach", ["zach", "sophia", "lucifer", "reviewer"],
    QuorumPolicy(1.0, 0.6, 2),
)
engine.cast_vote(proposal.proposal_id, "sophia", "approve", "Evidence reviewed.")
engine.cast_vote(proposal.proposal_id, "lucifer", "approve", "Adversarial checks passed.")
engine.cast_vote(proposal.proposal_id, "reviewer", "abstain", "Follow-up required.")
~~~

After all eligible votes or expiry, call finalize. If approved, call
commit(proposal_id, coordinator, artifact_sha256_hex), then verify the receipt.

## Security boundary

The hash chain detects edits relative to a trusted prior head/checkpoint. It is
not a digital signature, identity provider, distributed consensus protocol, or
protection against an attacker who can rewrite the entire ledger and recompute
all hashes. The JSONL adapter serializes threads within one process only.
Production requires signed member identities, transactional storage, role-based
coordinator authorization, trusted checkpoint publication, and multi-process
concurrency testing. A recorded vote does not prove that a named human or AI
agent independently performed the review.
