"""Deterministic 16-slot review protocol for Legion 4.

Owner: Zachary Dakota Hulse
This module coordinates supplied votes; it does not instantiate 16 LLMs.
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable


class Verdict(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


@dataclass(frozen=True)
class WorkerVote:
    worker_id: str
    verdict: Verdict
    evidence_ref: str = ""


@dataclass(frozen=True)
class Consensus:
    verdict: Verdict
    votes_received: int
    required_votes: int
    reason: str


REVIEWER_ROLES = (
    "scope", "privacy", "security", "correctness",
    "tests", "regression", "provenance", "reproducibility",
    "resource_budget", "data_boundary", "policy", "failure_modes",
    "maintainability", "interface_contract", "independent_review", "release_gate",
)


def review_round(votes: Iterable[WorkerVote]) -> Consensus:
    """Require exactly one valid vote from each of 16 named reviewer slots."""
    received = list(votes)
    by_id: dict[str, WorkerVote] = {}
    for vote in received:
        if (vote.worker_id not in REVIEWER_ROLES
                or vote.worker_id in by_id
                or not isinstance(vote.verdict, Verdict)):
            return Consensus(Verdict.ABSTAIN, len(received), 16, "invalid or duplicate reviewer slot")
        by_id[vote.worker_id] = vote
    if len(by_id) != 16:
        return Consensus(Verdict.ABSTAIN, len(by_id), 16, "incomplete review round")
    verdicts = [by_id[role].verdict for role in REVIEWER_ROLES]
    if Verdict.DENY in verdicts:
        return Consensus(Verdict.DENY, 16, 16, "at least one reviewer denied")
    if Verdict.ABSTAIN in verdicts:
        return Consensus(Verdict.ABSTAIN, 16, 16, "one or more reviewers abstained")
    return Consensus(Verdict.ALLOW, 16, 16, "all 16 reviewer slots allowed")
