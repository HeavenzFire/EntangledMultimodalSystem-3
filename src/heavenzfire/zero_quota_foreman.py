"""Zero-quota, local-first task foreman for the HeavenzFire Unified Field.

"Zero quota" means no dependency on metered provider/API quota. It does not mean
unbounded local resource use: every task must reserve a finite resource budget.
This module uses only the Python standard library and never contacts a network.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional


EVENT_SCHEMA = "heavenzfire.event.v1"
WORKER_ROLES = frozenset(("builder", "tester", "adversary", "documenter"))


class GateDecision(int, Enum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


class TaskState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"
    ABSTAINED = "abstained"


@dataclass(frozen=True)
class TaskRequest:
    task_id: str
    worker_role: str
    payload: Mapping[str, Any]
    estimate: Mapping[str, int]
    execution_mode: str = "local"
    risk_level: str = "normal"


@dataclass(frozen=True)
class Admission:
    decision: GateDecision
    state: TaskState
    reason: str


@dataclass
class Ledger:
    """Append-only in-memory hash-chain ledger; persist/export is caller-owned."""

    events: List[Dict[str, Any]] = field(default_factory=list)

    def append(
        self, event_type: str, task_id: str, details: Mapping[str, Any]
    ) -> Dict[str, Any]:
        body = {
            "schema": EVENT_SCHEMA,
            "sequence": len(self.events) + 1,
            "event_type": event_type,
            "task_id": task_id,
            "details": _json_safe(details),
            "previous_hash": self.events[-1]["event_hash"] if self.events else "0" * 64,
        }
        digest = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
        event = dict(body, event_hash=digest)
        self.events.append(event)
        return dict(event)

    def verify(self) -> bool:
        previous = "0" * 64
        for index, event in enumerate(self.events, start=1):
            body = {key: value for key, value in event.items() if key != "event_hash"}
            if body.get("schema") != EVENT_SCHEMA:
                return False
            if body.get("sequence") != index or body.get("previous_hash") != previous:
                return False
            expected = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
            if event.get("event_hash") != expected:
                return False
            previous = expected
        return True

    def export_jsonl(self) -> str:
        return "".join(_canonical_json(event) + "\n" for event in self.events)


class ZeroQuotaForeman:
    """Deterministic FIFO admission and execution coordinator.

    The foreman never performs network access, calls model providers, or silently
    upgrades an ABSTAIN to ALLOW. Executors are injected by the host application.
    """

    def __init__(
        self,
        capacity: Mapping[str, int],
        executor: Callable[[TaskRequest], Any],
        policy: Optional[Callable[[TaskRequest], GateDecision]] = None,
        ledger: Optional[Ledger] = None,
    ) -> None:
        self._capacity = _validated_resources(capacity)
        self._available = dict(self._capacity)
        self._executor = executor
        self._policy = policy or (lambda _task: GateDecision.ALLOW)
        self.ledger = ledger or Ledger()
        self._queue: List[TaskRequest] = []
        self._states: Dict[str, TaskState] = {}
        self._lock = threading.RLock()

    @property
    def available(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._available)

    @property
    def states(self) -> Dict[str, TaskState]:
        with self._lock:
            return dict(self._states)

    def submit(self, task: TaskRequest) -> Admission:
        with self._lock:
            if not isinstance(task.task_id, str) or not task.task_id.strip():
                return Admission(
                    GateDecision.DENY, TaskState.DENIED, "task_id must be non-empty text"
                )
            if task.task_id in self._states:
                return Admission(
                    GateDecision.DENY, TaskState.DENIED, "duplicate task_id"
                )
            if not isinstance(task.worker_role, str) or task.worker_role not in WORKER_ROLES:
                return self._reject(task, "unsupported worker role")
            if not isinstance(task.execution_mode, str) or task.execution_mode not in (
                "local", "offline"
            ):
                return self._reject(task, "unsupported execution mode")
            try:
                estimate = _validated_resources(task.estimate)
            except (TypeError, ValueError) as exc:
                return self._reject(task, str(exc))
            if set(estimate) - set(self._capacity):
                return self._reject(task, "estimate contains an unknown resource")
            if any(amount > self._available[name] for name, amount in estimate.items()):
                return self._reject(task, "insufficient local resource budget")
            try:
                raw_decision = self._policy(task)
                if isinstance(raw_decision, bool) or not isinstance(raw_decision, int):
                    decision = GateDecision.ABSTAIN
                else:
                    decision = GateDecision(raw_decision)
            except Exception:
                decision = GateDecision.ABSTAIN
            if decision is not GateDecision.ALLOW:
                state = (
                    TaskState.DENIED
                    if decision is GateDecision.DENY
                    else TaskState.ABSTAINED
                )
                self._states[task.task_id] = state
                self.ledger.append("task.admission_blocked", task.task_id, {
                    "decision": int(decision), "state": state.value,
                })
                return Admission(decision, state, "policy did not explicitly allow")
            for name, amount in estimate.items():
                self._available[name] -= amount
            self._states[task.task_id] = TaskState.QUEUED
            self._queue.append(task)
            self.ledger.append("task.admitted", task.task_id, {
                "worker_role": task.worker_role, "reserved": estimate,
                "execution_mode": task.execution_mode, "risk_level": task.risk_level,
            })
            return Admission(decision, TaskState.QUEUED, "local budget reserved")

    def _reject(self, task: TaskRequest, reason: str) -> Admission:
        self._states[task.task_id] = TaskState.DENIED
        self.ledger.append("task.denied", task.task_id, {"reason": reason})
        return Admission(GateDecision.DENY, TaskState.DENIED, reason)

    def run_next(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._queue:
                return None
            task = self._queue.pop(0)
            self._states[task.task_id] = TaskState.RUNNING
            self.ledger.append(
                "task.started", task.task_id, {"worker_role": task.worker_role}
            )
        reserved = _validated_resources(task.estimate)
        try:
            result = self._executor(task)
            actual = result.get("usage", {}) if isinstance(result, Mapping) else {}
            actual = _validated_resources(actual)
            if set(actual) - set(reserved) or any(
                actual.get(key, 0) > amount for key, amount in reserved.items()
            ):
                raise ValueError("executor usage exceeded its reservation")
            with self._lock:
                self._release_reservation(reserved, actual)
                self._states[task.task_id] = TaskState.SUCCEEDED
                self.ledger.append("task.succeeded", task.task_id, {
                    "actual_usage": actual, "released": {
                        key: reserved[key] - actual.get(key, 0) for key in reserved
                    },
                })
            return {
                "task_id": task.task_id,
                "state": TaskState.SUCCEEDED.value,
                "result": result,
            }
        except Exception as exc:
            with self._lock:
                self._release_reservation(reserved, {})
                self._states[task.task_id] = TaskState.FAILED
                self.ledger.append("task.failed", task.task_id, {
                    "error_type": type(exc).__name__, "reason": str(exc)[:500],
                    "released": reserved,
                })
            return {"task_id": task.task_id, "state": TaskState.FAILED.value,
                    "error": type(exc).__name__}

    def _release_reservation(
        self, reserved: Mapping[str, int], actual: Mapping[str, int]
    ) -> None:
        # Actual use is charged against capacity; unused reservation is returned.
        for name, amount in reserved.items():
            self._available[name] += amount - actual.get(name, 0)
            if (
                self._available[name] < 0
                or self._available[name] > self._capacity[name]
            ):
                raise RuntimeError("resource accounting invariant violated")


def _validated_resources(values: Mapping[str, int]) -> Dict[str, int]:
    if not isinstance(values, Mapping):
        raise TypeError("resource budget must be a mapping")
    cleaned: Dict[str, int] = {}
    for name, amount in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError("resource names must be non-empty strings")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ValueError("resource amounts must be non-negative integers")
        cleaned[name] = amount
    return cleaned


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _json_safe(value: Any) -> Any:
    # Event details are deliberately restricted to JSON-compatible primitives.
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False))
