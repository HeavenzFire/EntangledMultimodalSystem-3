"""Legion 1 deterministic worker primitives.

Maintainer attribution: Zachary Dakota Hulse.
This module is opt-in orchestration only: it does not start background services,
change host settings, access the network, or execute shell commands.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple


class TernaryDecision(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


@dataclass(frozen=True)
class AgentVote:
    agent_id: str
    decision: TernaryDecision
    evidence: str = ""


@dataclass(frozen=True)
class ConsensusResult:
    decision: TernaryDecision
    allow_count: int
    deny_count: int
    abstain_count: int
    quorum: int
    reached: bool


def deterministic_consensus(
    votes: Iterable[AgentVote], quorum: int = 9
) -> ConsensusResult:
    """Resolve votes deterministically; ties, duplicate agents, and no quorum abstain."""
    unique = {}
    for vote in votes:
        if vote.agent_id in unique:
            raise ValueError("agent_id values must be unique")
        unique[vote.agent_id] = vote
    if quorum < 1 or quorum > len(unique):
        raise ValueError("quorum must be between 1 and the number of unique agents")

    allow = sum(v.decision == TernaryDecision.ALLOW for v in unique.values())
    deny = sum(v.decision == TernaryDecision.DENY for v in unique.values())
    abstain = len(unique) - allow - deny
    if allow >= quorum and allow > deny:
        decision = TernaryDecision.ALLOW
        reached = True
    elif deny >= quorum and deny > allow:
        decision = TernaryDecision.DENY
        reached = True
    else:
        decision = TernaryDecision.ABSTAIN
        reached = False
    return ConsensusResult(decision, allow, deny, abstain, quorum, reached)


@dataclass(frozen=True)
class WorkerResult:
    worker_id: str
    attempts: int
    value: Any
    passed: bool
    error: Optional[str] = None


class ServiceWorker:
    """Runs a caller-supplied task on a private copy, with bounded retries."""

    def __init__(self, worker_id: str) -> None:
        if not worker_id:
            raise ValueError("worker_id must be non-empty")
        self.worker_id = worker_id

    def execute(
        self,
        task: Callable[[Any], Any],
        payload: Any,
        quality_gates: Sequence[Callable[[Any], bool]] = (),
        attempts: int = 1,
    ) -> WorkerResult:
        if attempts < 1:
            raise ValueError("attempts must be at least one")
        last_error = None
        for attempt in range(1, attempts + 1):
            try:
                value = task(deepcopy(payload))
                passed = all(gate(deepcopy(value)) for gate in quality_gates)
                if passed:
                    return WorkerResult(self.worker_id, attempt, value, True)
                last_error = "quality gate rejected output"
            except Exception as exc:  # task boundary: report failure, do not hide it
                last_error = "{}: {}".format(type(exc).__name__, exc)
        return WorkerResult(self.worker_id, attempts, None, False, last_error)


class Legion1Orchestrator:
    """A bounded, explicit 16-worker pool; no persistent/background workers."""

    def __init__(self, worker_count: int = 16) -> None:
        if worker_count != 16:
            raise ValueError("Legion 1 is defined as exactly 16 workers")
        self.workers: Tuple[ServiceWorker, ...] = tuple(
            ServiceWorker("legion1-worker-{:02d}".format(i))
            for i in range(1, worker_count + 1)
        )

    def run_batch(
        self,
        task: Callable[[Any], Any],
        payloads: Sequence[Any],
        quality_gates: Sequence[Callable[[Any], bool]] = (),
        attempts: int = 2,
    ) -> List[WorkerResult]:
        """Run payloads concurrently; each receives its own worker and input copy."""
        if len(payloads) > len(self.workers):
            raise ValueError("batch exceeds the 16-worker capacity")
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [
                pool.submit(
                    self.workers[index].execute,
                    task,
                    payload,
                    quality_gates,
                    attempts,
                )
                for index, payload in enumerate(payloads)
            ]
            return [future.result() for future in futures]
