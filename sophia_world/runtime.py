"""Bounded, fail-closed orchestration for Sophia's separate local workspace.

This module defines an opt-in runtime boundary. It does not start services,
access the host filesystem, invoke a shell, contact Muse, or call a model.
Adapters and worker functions must be explicitly supplied by Zachary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
import json
from typing import Any, Callable, Mapping, Sequence


class Decision(str, Enum):
    DENY = "-1"
    ABSTAIN = "0"
    ALLOW = "+1"


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    role: str
    reviewer_group: str


@dataclass(frozen=True)
class Task:
    task_id: str
    payload: Mapping[str, Any]
    requested_capabilities: tuple[str, ...] = ()
    max_attempts: int = 2


@dataclass(frozen=True)
class WorkerResult:
    agent_id: str
    decision: Decision
    output: Mapping[str, Any] = field(default_factory=dict)
    evidence: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class GateResult:
    passed: bool
    code: str
    detail: str


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    decision: Decision
    accepted: bool
    attempts: int
    results: tuple[WorkerResult, ...]
    gates: tuple[GateResult, ...]
    payload_digest: str


class LocalFloorBoundary:
    """Explicit allowlist boundary; no implicit filesystem/network privileges."""

    def __init__(self, allowed_capabilities: Sequence[str] = ()) -> None:
        self._allowed = frozenset(allowed_capabilities)

    @property
    def allowed_capabilities(self) -> frozenset[str]:
        return self._allowed

    def authorize(self, requested: Sequence[str]) -> GateResult:
        denied = sorted(set(requested) - self._allowed)
        if denied:
            return GateResult(False, "CAPABILITY_DENIED", ",".join(denied))
        return GateResult(True, "CAPABILITY_ALLOWLIST", "all requested capabilities are allowlisted")


Worker = Callable[[Task, AgentSpec], WorkerResult]


class Orchestrator:
    """Runs a fixed roster with bounded retries and deterministic ternary review."""

    def __init__(
        self,
        roster: Sequence[AgentSpec],
        workers: Mapping[str, Worker],
        boundary: LocalFloorBoundary,
        *,
        quorum: int = 12,
        max_attempts: int = 2,
    ) -> None:
        if len(roster) != 16:
            raise ValueError("Legion 13 requires exactly 16 registered agent slots")
        ids = [agent.agent_id for agent in roster]
        if len(set(ids)) != len(ids):
            raise ValueError("agent_id values must be unique")
        if not 1 <= quorum <= 16:
            raise ValueError("quorum must be between 1 and 16")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.roster = tuple(roster)
        self.workers = dict(workers)
        self.boundary = boundary
        self.quorum = quorum
        self.max_attempts = max_attempts

    @staticmethod
    def _digest(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        return sha256(encoded).hexdigest()

    @staticmethod
    def _consensus(results: Sequence[WorkerResult], quorum: int) -> Decision:
        # Any explicit DENY vetoes. ALLOW requires quorum from both reviewer
        # groups; missing, conflicting, or incomplete evidence ABSTAINS.
        if any(result.decision is Decision.DENY for result in results):
            return Decision.DENY
        allowed = [result for result in results if result.decision is Decision.ALLOW]
        if len(allowed) < quorum or any(not result.evidence for result in allowed):
            return Decision.ABSTAIN
        return Decision.ALLOW

    def run(self, task: Task) -> TaskResult:
        if not task.task_id.strip():
            raise ValueError("task_id must be non-empty")
        if task.max_attempts < 1:
            raise ValueError("task.max_attempts must be positive")

        capability_gate = self.boundary.authorize(task.requested_capabilities)
        if not capability_gate.passed:
            return TaskResult(task.task_id, Decision.DENY, False, 0, (), (capability_gate,), self._digest(task.payload))

        attempts = min(task.max_attempts, self.max_attempts)
        final_results: list[WorkerResult] = []
        for _attempt in range(1, attempts + 1):
            final_results = []
            for agent in self.roster:
                worker = self.workers.get(agent.agent_id)
                if worker is None:
                    final_results.append(WorkerResult(agent.agent_id, Decision.ABSTAIN, reason="worker not registered"))
                    continue
                try:
                    # A fresh task envelope prevents a worker mutating another
                    # worker's input object. Workers receive no implicit host APIs.
                    isolated = Task(task.task_id, json.loads(json.dumps(task.payload, default=str)), task.requested_capabilities, task.max_attempts)
                    result = worker(isolated, agent)
                    if result.agent_id != agent.agent_id:
                        result = WorkerResult(agent.agent_id, Decision.DENY, reason="worker identity mismatch")
                    final_results.append(result)
                except Exception as exc:  # fail closed; details remain local to result
                    final_results.append(WorkerResult(agent.agent_id, Decision.ABSTAIN, reason=f"worker error: {type(exc).__name__}"))

            # Repeat only when review is inconclusive; never exceed the bound.
            execution_failed = any(
                result.reason == "worker not registered" or result.reason.startswith("worker error:")
                for result in final_results
            )
            decision = Decision.ABSTAIN if execution_failed else self._consensus(final_results, self.quorum)
            groups = {agent.agent_id: agent.reviewer_group for agent in self.roster}
            allowed_groups = {groups[r.agent_id] for r in final_results if r.decision is Decision.ALLOW}
            if decision is Decision.ALLOW and not {"independent", "verification"}.issubset(allowed_groups):
                decision = Decision.ABSTAIN
            if decision is not Decision.ABSTAIN:
                break

        identity_gate = GateResult(
            len(final_results) == 16 and {r.agent_id for r in final_results} == {a.agent_id for a in self.roster},
            "ROSTER_COVERAGE",
            "all 16 registered agents returned exactly one result" if len(final_results) == 16 else "missing or duplicate agent result",
        )
        worker_gate = GateResult(
            all(agent.agent_id in self.workers for agent in self.roster)
            and not any(r.reason == "worker not registered" or r.reason.startswith("worker error:") for r in final_results),
            "WORKER_EXECUTION",
            "all registered workers completed without execution errors"
            if all(agent.agent_id in self.workers for agent in self.roster)
            and not any(r.reason == "worker not registered" or r.reason.startswith("worker error:") for r in final_results)
            else "missing worker or worker execution error",
        )
        if not worker_gate.passed:
            decision = Decision.ABSTAIN
        evidence_gate = GateResult(
            decision is Decision.ALLOW and all(r.evidence for r in final_results if r.decision is Decision.ALLOW),
            "EVIDENCE_AND_CONSENSUS",
            "quorum, independent groups, and evidence satisfied" if decision is Decision.ALLOW else "no verified allow consensus",
        )
        gates = (capability_gate, identity_gate, worker_gate, evidence_gate)
        accepted = decision is Decision.ALLOW and all(g.passed for g in gates)
        return TaskResult(task.task_id, decision, accepted, _attempt, tuple(final_results), gates, self._digest(task.payload))


def default_agent_roster() -> tuple[AgentSpec, ...]:
    """Sixteen distinct slots split across execution and independent review."""
    roles = (
        ("planner", "independent"), ("architect", "independent"),
        ("researcher", "independent"), ("implementer", "independent"),
        ("test-author", "independent"), ("test-runner", "independent"),
        ("security-reviewer", "independent"), ("privacy-reviewer", "independent"),
        ("reliability-reviewer", "verification"), ("reproducibility-reviewer", "verification"),
        ("interface-reviewer", "verification"), ("integration-reviewer", "verification"),
        ("evidence-auditor", "verification"), ("regression-auditor", "verification"),
        ("rollback-auditor", "verification"), ("release-gatekeeper", "verification"),
    )
    return tuple(AgentSpec(f"sophia-agent-{index:02d}", role, group) for index, (role, group) in enumerate(roles, 1))
