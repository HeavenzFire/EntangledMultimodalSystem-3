"""Bounded, repeatable local worker dispatch with fail-closed quality gates.

OPT#28 — Zachary Dakota Hulse. This module schedules caller-supplied work;
it does not register browser service workers or initiate network activity.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Generic, Mapping, TypeVar

from .ternary_consensus import ABSTAIN, ALLOW, DENY, ternary_consensus

MAX_WORKERS = 16

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class AttemptResult(Generic[R]):
    attempt: int
    output: R | None
    vote: int
    error: str | None = None


@dataclass(frozen=True)
class TaskResult(Generic[R]):
    task_id: str
    attempts: tuple[AttemptResult[R], ...]
    decision: int


@dataclass(frozen=True)
class BatchResult(Generic[R]):
    tasks: tuple[TaskResult[R], ...]
    max_workers: int
    repeats: int

    @property
    def allowed(self) -> bool:
        return bool(self.tasks) and all(item.decision == ALLOW for item in self.tasks)


def run_worker_batch(
    tasks: Mapping[str, T],
    worker: Callable[[str, T, int], R],
    quality_gate: Callable[[str, T, R], int],
    *,
    max_workers: int = 16,
    repeats: int = 3,
    min_decisive_votes: int = 2,
    event_sink: Callable[[str], None] | None = None,
) -> BatchResult[R]:
    """Copy each task per attempt, execute bounded parallel work, and gate it.

    Results preserve input-task and attempt order, independent of completion
    order. Worker or gate exceptions fail closed as DENY. A malformed gate vote
    also fails closed. The optional event sink enables console logging without
    forcing stdout, telemetry, or background network activity on callers.
    """
    if (isinstance(max_workers, bool) or not isinstance(max_workers, int)
            or not 1 <= max_workers <= MAX_WORKERS):
        raise ValueError("max_workers must be between 1 and 16")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if isinstance(min_decisive_votes, bool) or not isinstance(min_decisive_votes, int):
        raise ValueError("min_decisive_votes must be an integer")
    if min_decisive_votes < 1 or min_decisive_votes > repeats:
        raise ValueError("min_decisive_votes must be between 1 and repeats")
    if not isinstance(tasks, Mapping):
        raise ValueError("tasks must be a mapping of stable task IDs to payloads")
    if any(not isinstance(task_id, str) or not task_id for task_id in tasks):
        raise ValueError("task IDs must be non-empty strings")

    def emit(message: str) -> None:
        if event_sink is not None:
            try:
                event_sink(message)
            except Exception:
                # Diagnostics must not alter worker decisions.
                pass

    ordered_ids = tuple(tasks.keys())
    task_snapshots = {task_id: deepcopy(tasks[task_id]) for task_id in ordered_ids}
    attempts: dict[tuple[str, int], AttemptResult[R]] = {}

    def execute(task_id: str, attempt: int) -> AttemptResult[R]:
        payload = deepcopy(task_snapshots[task_id])
        try:
            output = worker(task_id, payload, attempt)
            try:
                vote = quality_gate(task_id, deepcopy(payload), output)
                if isinstance(vote, bool) or not isinstance(vote, int) or vote not in (DENY, ABSTAIN, ALLOW):
                    vote = DENY
                    error = "invalid_quality_gate_vote"
                else:
                    error = None
            except Exception as exc:  # quality gate failures must never allow work
                vote, error = DENY, f"quality_gate:{type(exc).__name__}"
            return AttemptResult(attempt=attempt, output=output, vote=vote, error=error)
        except Exception as exc:  # failed work contributes a deny vote
            return AttemptResult(
                attempt=attempt, output=None, vote=DENY,
                error=f"worker:{type(exc).__name__}",
            )

    emit(f"OPT28 batch_start tasks={len(ordered_ids)} repeats={repeats} workers={max_workers}")

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="hf-worker") as pool:
        futures = {
            pool.submit(execute, task_id, attempt): (task_id, attempt)
            for task_id in ordered_ids
            for attempt in range(repeats)
        }
        for future in as_completed(futures):
            task_id, attempt = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # defensive guard around executor boundary
                result = AttemptResult(attempt, None, DENY, f"executor:{type(exc).__name__}")
            attempts[(task_id, attempt)] = result
            emit(f"OPT28 attempt task={task_id} repeat={attempt + 1} vote={result.vote}")

    task_results = []
    for task_id in ordered_ids:
        ordered_attempts = tuple(attempts[(task_id, index)] for index in range(repeats))
        decision = ternary_consensus(
            (item.vote for item in ordered_attempts),
            min_decisive_votes=min_decisive_votes,
        )
        task_results.append(TaskResult(task_id, ordered_attempts, decision))
        emit(f"OPT28 task_complete task={task_id} decision={decision}")

    emit(f"OPT28 batch_complete allowed={all(x.decision == ALLOW for x in task_results)}")
    return BatchResult(tuple(task_results), max_workers, repeats)
