"""Dependency-free Phase 1 contracts for Seegool Video.

Created by Zachary Dakota Hulse.
No network, telemetry, filesystem, or codec operations occur in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, Optional, Tuple


class Visibility(str, Enum):
    PRIVATE = "private"
    UNLISTED = "unlisted"
    PUBLIC = "public"


class UploadState(str, Enum):
    CREATED = "created"
    RECEIVING = "receiving"
    VERIFYING = "verifying"
    COMPLETE = "complete"
    ABORTED = "aborted"


class Verdict(str, Enum):
    AFFIRM = "affirm"
    NEEDS_EVIDENCE = "needs-evidence"
    REJECT = "reject"


@dataclass(frozen=True)
class VideoAsset:
    asset_id: str
    owner_id: str
    title: str
    source_digest: Optional[str] = None
    visibility: Visibility = Visibility.PRIVATE
    author: str = "Zachary Dakota Hulse"

    def __post_init__(self) -> None:
        if not self.asset_id.strip() or not self.owner_id.strip():
            raise ValueError("asset_id and owner_id are required")
        if not self.title.strip():
            raise ValueError("title is required")
        if not isinstance(self.visibility, Visibility):
            raise ValueError("visibility must be a Visibility value")


@dataclass(frozen=True)
class UploadSession:
    session_id: str
    owner_id: str
    expected_size: int
    chunk_size: int
    received_chunks: FrozenSet[int] = field(default_factory=frozenset)
    state: UploadState = UploadState.CREATED

    def __post_init__(self) -> None:
        if not self.session_id.strip() or not self.owner_id.strip():
            raise ValueError("session_id and owner_id are required")
        if self.expected_size <= 0 or self.chunk_size <= 0:
            raise ValueError("expected_size and chunk_size must be positive")
        if any(i < 0 or i >= self.chunk_count for i in self.received_chunks):
            raise ValueError("received chunk index is outside the upload")

    @property
    def chunk_count(self) -> int:
        return (self.expected_size + self.chunk_size - 1) // self.chunk_size

    def expected_chunk_length(self, index: int) -> int:
        if index < 0 or index >= self.chunk_count:
            raise ValueError("chunk index is outside the upload")
        if index == self.chunk_count - 1:
            return self.expected_size - index * self.chunk_size
        return self.chunk_size

    def record_chunk(self, index: int, byte_length: int) -> "UploadSession":
        if self.state in (UploadState.COMPLETE, UploadState.ABORTED):
            raise ValueError("upload session is terminal")
        expected = self.expected_chunk_length(index)
        if byte_length != expected:
            raise ValueError(f"chunk length must be exactly {expected}")
        updated = self.received_chunks | {index}
        state = UploadState.COMPLETE if len(updated) == self.chunk_count else UploadState.RECEIVING
        return UploadSession(
            session_id=self.session_id,
            owner_id=self.owner_id,
            expected_size=self.expected_size,
            chunk_size=self.chunk_size,
            received_chunks=frozenset(updated),
            state=state,
        )

    def abort(self, requester_id: str) -> "UploadSession":
        if requester_id != self.owner_id:
            raise PermissionError("only the upload owner may abort this session")
        if self.state is UploadState.COMPLETE:
            raise ValueError("completed upload cannot be aborted")
        return UploadSession(
            session_id=self.session_id,
            owner_id=self.owner_id,
            expected_size=self.expected_size,
            chunk_size=self.chunk_size,
            received_chunks=self.received_chunks,
            state=UploadState.ABORTED,
        )


@dataclass(frozen=True)
class WorkerVote:
    worker_id: str
    verdict: Verdict
    evidence_refs: Tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.worker_id.strip():
            raise ValueError("worker_id is required")
        if self.verdict is Verdict.AFFIRM and not self.evidence_refs:
            raise ValueError("AFFIRM requires at least one evidence reference")
        if self.verdict is Verdict.NEEDS_EVIDENCE and not self.reason.strip():
            raise ValueError("NEEDS_EVIDENCE requires a reason")
        if self.verdict is Verdict.REJECT and not self.reason.strip():
            raise ValueError("REJECT requires a reason")


@dataclass(frozen=True)
class ConsensusResult:
    verdict: Verdict
    votes: Tuple[WorkerVote, ...]
    required_workers: FrozenSet[str]

    @property
    def merge_allowed(self) -> bool:
        if not self.required_workers:
            return False
        by_worker = {vote.worker_id: vote for vote in self.votes}
        return (
            self.required_workers.issubset(by_worker)
            and all(by_worker[w].verdict is Verdict.AFFIRM for w in self.required_workers)
            and self.verdict is Verdict.AFFIRM
        )


def evaluate_consensus(
    votes: Tuple[WorkerVote, ...], required_workers: FrozenSet[str]
) -> ConsensusResult:
    """Evaluate a closed review set; missing votes abstain and block merging."""
    if len({vote.worker_id for vote in votes}) != len(votes):
        raise ValueError("duplicate worker votes are not allowed")
    relevant = [vote for vote in votes if vote.worker_id in required_workers]
    if any(v.verdict is Verdict.REJECT for v in relevant):
        verdict = Verdict.REJECT
    elif required_workers and required_workers.issubset({v.worker_id for v in relevant}) and all(
        v.verdict is Verdict.AFFIRM for v in relevant
    ):
        verdict = Verdict.AFFIRM
    else:
        verdict = Verdict.NEEDS_EVIDENCE
    return ConsensusResult(verdict=verdict, votes=votes, required_workers=required_workers)
