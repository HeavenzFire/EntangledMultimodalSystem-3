"""Immutable value records for Agent 58 governance."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

class VoteChoice(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    ABSTAIN = "abstain"

class ProposalStatus(str, Enum):
    OPEN = "open"
    APPROVED = "approved"
    REJECTED = "rejected"
    COMMITTED = "committed"
    EXPIRED = "expired"

@dataclass(frozen=True)
class QuorumPolicy:
    minimum_participation: float = 0.5
    approval_threshold: float = 0.6
    minimum_approvals: int = 1
    allow_proposer_vote: bool = False
    def __post_init__(self):
        if not 0 < self.minimum_participation <= 1:
            raise ValueError("minimum_participation must be in (0, 1]")
        if not 0 < self.approval_threshold <= 1:
            raise ValueError("approval_threshold must be in (0, 1]")
        if self.minimum_approvals < 1:
            raise ValueError("minimum_approvals must be >= 1")

@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    title: str
    description: str
    proposer: str
    electorate: tuple[str, ...]
    policy: QuorumPolicy
    created_at: str = field(default_factory=utc_now)
    expires_at: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    @classmethod
    def create(cls, title, description, proposer, electorate, policy=None,
               expires_at=None, metadata=None):
        members = tuple(sorted(set(electorate)))
        if not title.strip() or not description.strip() or not proposer.strip():
            raise ValueError("title, description, and proposer are required")
        if not members or any(not m.strip() for m in members):
            raise ValueError("electorate must contain non-empty member IDs")
        if proposer not in members:
            raise ValueError("proposer must belong to the electorate")
        return cls(str(uuid4()), title.strip(), description.strip(), proposer,
                   members, policy or QuorumPolicy(), expires_at=expires_at,
                   metadata=dict(metadata or {}))

@dataclass(frozen=True)
class Vote:
    proposal_id: str
    voter: str
    choice: VoteChoice
    rationale: str
    cast_at: str = field(default_factory=utc_now)
    vote_id: str = field(default_factory=lambda: str(uuid4()))

@dataclass(frozen=True)
class Tally:
    eligible: int
    participation: int
    approvals: int
    rejections: int
    abstentions: int
    participation_ratio: float
    approval_ratio: float
    quorum_met: bool
    passed: bool
    dissent: tuple[dict[str, str], ...]

@dataclass(frozen=True)
class CommitReceipt:
    proposal_id: str
    decision_event_hash: str
    coordinator: str
    artifact_digest: str
    committed_at: str
    receipt_hash: str
    def to_dict(self):
        from dataclasses import asdict
        return asdict(self)
