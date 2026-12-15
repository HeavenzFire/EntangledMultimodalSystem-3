"""Fail-closed 15-worker ternary consensus — Zachary Dakota Hulse."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

from .models import ConsensusResult, Decision, WorkerVote

EXPECTED_WORKERS = tuple(f"W{i:02d}" for i in range(1, 16))


def evaluate_consensus(
    votes: Iterable[WorkerVote],
    *,
    proposal_id: str,
    proposal_version: str,
    evidence_digest: str,
    expected_workers: Sequence[str] = EXPECTED_WORKERS,
) -> ConsensusResult:
    """Evaluate one exact evidence set. Signature verification is adapter-owned.

    Votes without a signature are not accepted. Duplicate, unknown, or mismatched
    votes cannot contribute to an affirmative consensus.
    """
    expected = tuple(expected_workers)
    if len(set(expected)) != len(expected):
        raise ValueError("expected worker identities must be unique")

    accepted: dict[str, WorkerVote] = {}
    invalid_seen = False
    for vote in votes:
        if (
            vote.worker_id not in expected
            or vote.worker_id in accepted
            or vote.proposal_id != proposal_id
            or vote.proposal_version != proposal_version
            or vote.evidence_digest != evidence_digest
            or not vote.signature.strip()
        ):
            invalid_seen = True
            continue
        accepted[vote.worker_id] = vote

    counts = Counter(v.decision for v in accepted.values())
    missing = tuple(w for w in expected if w not in accepted)
    affirm = counts[Decision.AFFIRM]
    needs = counts[Decision.NEEDS_EVIDENCE]
    reject = counts[Decision.REJECT]

    if reject:
        decision, reason = Decision.REJECT, "at least one worker rejected the evidence set"
    elif missing or needs or invalid_seen:
        decision, reason = Decision.NEEDS_EVIDENCE, "consensus incomplete or invalid evidence/votes present"
    elif affirm == len(expected):
        decision, reason = Decision.AFFIRM, "all expected workers affirmed the identical evidence set"
    else:
        decision, reason = Decision.NEEDS_EVIDENCE, "affirmative consensus not established"

    return ConsensusResult(decision, affirm, needs, reject, missing, reason)
