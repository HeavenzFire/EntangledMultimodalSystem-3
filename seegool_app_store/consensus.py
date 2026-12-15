"""Deterministic ternary review consensus for W11.

Created by Zachary Dakota Hulse.
No vote is silently converted into approval.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Tuple

class Decision(str, Enum):
    AFFIRM = "affirm"
    NEEDS_EVIDENCE = "needs-evidence"
    REJECT = "reject"

class ConsensusState(str, Enum):
    ACCEPT = "accept"
    NEEDS_EVIDENCE = "needs-evidence"
    REJECT = "reject"

@dataclass(frozen=True)
class Vote:
    worker_id: str
    decision: Decision
    evidence_digest: str
    rationale: str = ""

    def __post_init__(self) -> None:
        if not self.worker_id.strip():
            raise ValueError("worker_id is required")
        if len(self.evidence_digest) != 64 or any(c not in "0123456789abcdef" for c in self.evidence_digest):
            raise ValueError("evidence_digest must be a SHA-256 hex digest")

@dataclass(frozen=True)
class ConsensusResult:
    state: ConsensusState
    votes: Tuple[Vote, ...]
    missing_workers: Tuple[str, ...]
    reason: str

def evaluate_consensus(required_workers: Iterable[str], votes: Iterable[Vote]) -> ConsensusResult:
    """Require one unambiguous affirmative vote from every required worker."""
    required = tuple(sorted(set(required_workers)))
    submitted = tuple(votes)
    ids = [v.worker_id for v in submitted]
    if len(ids) != len(set(ids)):
        return ConsensusResult(ConsensusState.NEEDS_EVIDENCE, submitted, (), "duplicate worker votes")
    unexpected = sorted(set(ids) - set(required))
    if unexpected:
        return ConsensusResult(ConsensusState.NEEDS_EVIDENCE, submitted, (), "unexpected worker votes: " + ", ".join(unexpected))
    by_worker = {v.worker_id: v for v in submitted}
    missing = tuple(w for w in required if w not in by_worker)
    if any(v.decision is Decision.REJECT for v in submitted):
        return ConsensusResult(ConsensusState.REJECT, submitted, missing, "at least one worker rejected the change")
    if missing:
        return ConsensusResult(ConsensusState.NEEDS_EVIDENCE, submitted, missing, "required worker votes are missing")
    if any(v.decision is Decision.NEEDS_EVIDENCE for v in submitted):
        return ConsensusResult(ConsensusState.NEEDS_EVIDENCE, submitted, (), "one or more workers require additional evidence")
    if not required:
        return ConsensusResult(ConsensusState.NEEDS_EVIDENCE, submitted, (), "empty reviewer set cannot authorize a change")
    return ConsensusResult(ConsensusState.ACCEPT, submitted, (), "all required workers affirmed with evidence")
