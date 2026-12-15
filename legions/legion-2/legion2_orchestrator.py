"""Legion 2 deterministic 16-worker orchestration primitives.

Owner: Zachary Dakota Hulse
Sibling: Legion 1 (legion/1-agentic-service-workers)

This module supplies an injectable worker boundary. It does not launch browser
Service Workers, provision remote agents, or perform network activity.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
from typing import Any, Callable, Iterable

MAX_WORKERS = 16
ALLOW_QUORUM = 12


class Decision(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


@dataclass(frozen=True)
class WorkerResponse:
    decision: Decision = Decision.ALLOW
    result: Any = None


@dataclass(frozen=True)
class Worker:
    worker_id: str
    run: Callable[[Any], Any]


@dataclass(frozen=True)
class WorkerVote:
    worker_id: str
    decision: Decision
    evidence_sha256: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class OrchestrationReport:
    decision: Decision
    votes: tuple[WorkerVote, ...]
    evidence_sha256: str
    results: tuple[tuple[str, Any], ...]


def _canonical(value: Any) -> bytes:
    """Canonical JSON; reject non-JSON outputs instead of hashing repr()."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def evaluate_consensus(
    votes: Iterable[WorkerVote],
    expected_workers: int = MAX_WORKERS,
    quorum: int = ALLOW_QUORUM,
) -> Decision:
    """DENY vetoes; missing/abstaining votes never count as ALLOW."""
    if expected_workers != MAX_WORKERS or quorum != ALLOW_QUORUM:
        raise ValueError("Legion 2 policy is fixed at 16 workers / 12 ALLOW")
    items = tuple(votes)
    ids = [vote.worker_id for vote in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate worker vote")
    if len(items) > expected_workers:
        raise ValueError("more votes than the captured 16-worker roster")
    if any(not isinstance(vote.decision, Decision) for vote in items):
        raise ValueError("invalid ternary decision")
    if any(vote.decision is Decision.DENY for vote in items):
        return Decision.DENY
    if sum(v.decision is Decision.ALLOW for v in items) >= quorum:
        return Decision.ALLOW
    return Decision.ABSTAIN


class Legion2Orchestrator:
    """Run 16 injected workers on isolated copies, twice, with fail-closed gates."""

    def __init__(self, workers: Iterable[Worker]):
        self.workers = tuple(workers)
        ids = [worker.worker_id for worker in self.workers]
        if len(self.workers) != MAX_WORKERS:
            raise ValueError("exactly 16 workers are required")
        if any(not worker_id for worker_id in ids) or len(ids) != len(set(ids)):
            raise ValueError("worker IDs must be non-empty and unique")
        if any(not callable(worker.run) for worker in self.workers):
            raise ValueError("every worker requires a callable")

    @staticmethod
    def _run_twice(worker: Worker, task: Any) -> tuple[WorkerVote, Any]:
        try:
            first = worker.run(deepcopy(task))
            second = worker.run(deepcopy(task))
            first_response = first if isinstance(first, WorkerResponse) else WorkerResponse(result=first)
            second_response = second if isinstance(second, WorkerResponse) else WorkerResponse(result=second)
            first_wire = {
                "decision": int(first_response.decision),
                "result": first_response.result,
            }
            second_wire = {
                "decision": int(second_response.decision),
                "result": second_response.result,
            }
            first_hash = _digest(first_wire)
            second_hash = _digest(second_wire)
            if first_hash != second_hash:
                return WorkerVote(worker.worker_id, Decision.ABSTAIN, reason="repeat_mismatch"), None
            return (
                WorkerVote(worker.worker_id, first_response.decision, first_hash),
                first_response.result,
            )
        except Exception:
            return WorkerVote(worker.worker_id, Decision.ABSTAIN, reason="worker_error"), None

    def execute(self, task: Any) -> OrchestrationReport:
        """Execute workers concurrently; return deterministic, ordered evidence."""
        outcomes: dict[str, tuple[WorkerVote, Any]] = {}
        with ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="legion2") as pool:
            futures = {
                pool.submit(self._run_twice, worker, task): worker.worker_id
                for worker in self.workers
            }
            for future in as_completed(futures):
                worker_id = futures[future]
                try:
                    outcomes[worker_id] = future.result()
                except Exception:
                    outcomes[worker_id] = (
                        WorkerVote(worker_id, Decision.ABSTAIN, reason="executor_error"),
                        None,
                    )

        ordered = tuple(outcomes[w.worker_id] for w in self.workers)
        votes = tuple(pair[0] for pair in ordered)
        decision = evaluate_consensus(votes)
        accepted = tuple(
            (self.workers[index].worker_id, pair[1])
            for index, pair in enumerate(ordered)
            if pair[0].decision is Decision.ALLOW
        )
        evidence = {
            "policy": "legion2-16/12-ternary-v1",
            "votes": [
                {
                    "worker_id": v.worker_id,
                    "decision": int(v.decision),
                    "evidence_sha256": v.evidence_sha256,
                    "reason": v.reason,
                }
                for v in votes
            ],
            "decision": int(decision),
        }
        return OrchestrationReport(decision, votes, _digest(evidence), accepted)
