"""Deterministic startup-readiness gate for a bounded worker cohort.

Zachary Dakota Hulse — OPT#29.
No networking, process creation, telemetry, or credential handling.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
from typing import Mapping


class Vote(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


DEFAULT_WORKERS = tuple(f"worker-{n:02d}" for n in range(1, 17))


@dataclass(frozen=True)
class ReadinessResult:
    decision: Vote
    allow_count: int
    deny_count: int
    abstain_count: int
    missing_workers: tuple[str, ...]
    snapshot_sha256: str


def _canonical_snapshot(
    votes: Mapping[str, Vote | int], worker_ids: tuple[str, ...]
) -> tuple[dict[str, int], str]:
    if len(set(worker_ids)) != len(worker_ids) or not worker_ids:
        raise ValueError("worker_ids must be non-empty and unique")
    unknown = set(votes) - set(worker_ids)
    if unknown:
        raise ValueError(f"unknown workers: {', '.join(sorted(unknown))}")
    normalized: dict[str, int] = {}
    for worker in worker_ids:
        try:
            normalized[worker] = int(Vote(votes.get(worker, Vote.ABSTAIN)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid vote for {worker}") from exc
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    return normalized, hashlib.sha256(encoded).hexdigest()


def evaluate_readiness(
    votes: Mapping[str, Vote | int],
    *,
    worker_ids: tuple[str, ...] = DEFAULT_WORKERS,
    quorum: int = 12,
) -> ReadinessResult:
    """Evaluate a cohort: any DENY vetoes; quorum ALLOW passes; otherwise abstain."""
    if not 1 <= quorum <= len(worker_ids):
        raise ValueError("quorum must be between 1 and worker count")
    snapshot, digest = _canonical_snapshot(votes, worker_ids)
    allow = sum(value == Vote.ALLOW for value in snapshot.values())
    deny = sum(value == Vote.DENY for value in snapshot.values())
    abstain = len(snapshot) - allow - deny
    missing = tuple(worker for worker in worker_ids if worker not in votes)

    if deny:
        decision = Vote.DENY
    elif allow >= quorum:
        decision = Vote.ALLOW
    else:
        decision = Vote.ABSTAIN

    return ReadinessResult(decision, allow, deny, abstain, missing, digest)


def cross_verify_repeated(
    votes: Mapping[str, Vote | int],
    *,
    repeats: int = 3,
    worker_ids: tuple[str, ...] = DEFAULT_WORKERS,
    quorum: int = 12,
) -> ReadinessResult:
    """Repeat the pure evaluation and require byte-identical deterministic results."""
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    results = [
        evaluate_readiness(votes, worker_ids=worker_ids, quorum=quorum)
        for _ in range(repeats)
    ]
    if any(result != results[0] for result in results[1:]):
        raise RuntimeError("readiness consensus was not deterministic")
    return results[0]


class ReadinessGate:
    """One-entry snapshot cache for repeated console readiness checks."""

    def __init__(
        self,
        *,
        worker_ids: tuple[str, ...] = DEFAULT_WORKERS,
        quorum: int = 12,
    ) -> None:
        if not 1 <= quorum <= len(worker_ids):
            raise ValueError("quorum must be between 1 and worker count")
        self._worker_ids = worker_ids
        self._quorum = quorum
        self._last_digest: str | None = None
        self._last_result: ReadinessResult | None = None

    def evaluate(self, votes: Mapping[str, Vote | int]) -> ReadinessResult:
        snapshot, digest = _canonical_snapshot(votes, self._worker_ids)
        if digest == self._last_digest and self._last_result is not None:
            return self._last_result
        # Use the normalized snapshot so evaluation and cache identity share one input.
        result = evaluate_readiness(
            snapshot, worker_ids=self._worker_ids, quorum=self._quorum
        )
        self._last_digest = digest
        self._last_result = result
        return result
