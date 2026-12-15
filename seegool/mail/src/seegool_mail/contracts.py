"""Protocol-neutral contracts for Seegool Mail by Zachary Dakota Hulse."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class ReviewState(str, Enum):
    AFFIRM = "affirm"
    NEEDS_EVIDENCE = "needs-evidence"
    REJECT = "reject"


@dataclass(frozen=True, slots=True)
class ReviewVote:
    reviewer: str
    artifact_digest: str
    state: ReviewState
    rationale: str

    def __post_init__(self) -> None:
        if not self.reviewer.strip():
            raise ValueError("reviewer must be non-empty")
        if not self.artifact_digest.strip():
            raise ValueError("artifact_digest must be non-empty")
        if not self.rationale.strip():
            raise ValueError("rationale must be non-empty")


@dataclass(frozen=True, slots=True)
class ConsensusResult:
    state: ReviewState
    artifact_digest: str
    missing_reviewers: tuple[str, ...]
    reasons: tuple[str, ...]


def evaluate_consensus(
    *,
    artifact_digest: str,
    required_reviewers: Iterable[str],
    votes: Iterable[ReviewVote],
    required_tests_passed: bool,
) -> ConsensusResult:
    """Evaluate a fixed artifact; stale or incomplete reviews cannot approve it."""
    if not artifact_digest.strip():
        raise ValueError("artifact_digest must be non-empty")

    required = tuple(sorted(set(required_reviewers)))
    if not required or any(not name.strip() for name in required):
        raise ValueError("required_reviewers must contain non-empty reviewer IDs")

    vote_list = tuple(votes)
    reasons: list[str] = []
    missing = set(required)
    seen: set[str] = set()

    for vote in vote_list:
        if vote.reviewer in seen:
            reasons.append(f"duplicate vote from {vote.reviewer}")
            continue
        seen.add(vote.reviewer)
        missing.discard(vote.reviewer)
        if vote.artifact_digest != artifact_digest:
            reasons.append(f"stale artifact digest from {vote.reviewer}")
        if vote.state is ReviewState.REJECT:
            reasons.append(f"rejected by {vote.reviewer}: {vote.rationale}")
        elif vote.state is ReviewState.NEEDS_EVIDENCE:
            reasons.append(f"evidence required by {vote.reviewer}: {vote.rationale}")
        elif vote.reviewer not in required:
            reasons.append(f"unrecognized reviewer: {vote.reviewer}")

    if missing:
        reasons.append("missing required reviewers: " + ", ".join(sorted(missing)))
    if not required_tests_passed:
        reasons.append("required tests did not pass")

    if any(v.state is ReviewState.REJECT for v in vote_list):
        state = ReviewState.REJECT
    elif reasons:
        state = ReviewState.NEEDS_EVIDENCE
    elif all(v.state is ReviewState.AFFIRM for v in vote_list):
        state = ReviewState.AFFIRM
    else:
        state = ReviewState.NEEDS_EVIDENCE

    return ConsensusResult(
        state=state,
        artifact_digest=artifact_digest,
        missing_reviewers=tuple(sorted(missing)),
        reasons=tuple(reasons),
    )
