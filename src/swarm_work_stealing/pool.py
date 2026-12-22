"""Bounded local-deque work stealing.

Artifact attribution: Zachary Dakota Hulse.

Workers pop newest work from their own deque (LIFO) and steal oldest work
from another worker's deque (FIFO). This module owns scheduling only: it
does not authorize tasks, select routes, retry side effects, persist state,
or access networks, files, credentials, or model endpoints.
"""

from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Generic, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class WorkItemResult(Generic[T, R]):
    """Result for one input, retained in original input order."""

    index: int
    item: T
    value: R | None = None
    error_type: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error_type is None


@dataclass(frozen=True)
class WorkStealingReport(Generic[T, R]):
    """Immutable results and scheduling counters for one map operation."""

    results: tuple[WorkItemResult[T, R], ...]
    worker_count: int
    steals: int
    max_queue_depth: int

    @property
    def succeeded(self) -> int:
        return sum(result.succeeded for result in self.results)

    @property
    def failed(self) -> int:
        return len(self.results) - self.succeeded


class WorkStealingPool:
    """Execute a finite iterable using per-worker deques and cooperative steals.

    Inputs are enumerated and distributed round-robin before workers start.
    Each worker takes from the right of its own deque; idle workers scan
    peers in a deterministic ring and take from the left. Results are stored
    by input index, independent of completion order.

    The pool is per-call and has no persistent worker threads. Exceptions
    derived from Exception are isolated per item and represented by class
    name only. No automatic retries occur because callbacks may have
    non-idempotent side effects.
    """

    def __init__(self, workers: int = 4) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        self.workers = workers

    def map(
        self, items: Iterable[T], worker: Callable[[T], R]
    ) -> WorkStealingReport[T, R]:
        indexed = list(enumerate(items))
        queues = [deque() for _ in range(self.workers)]
        for offset, task in enumerate(indexed):
            queues[offset % self.workers].append(task)

        results: list[WorkItemResult[T, R] | None] = [None] * len(indexed)
        condition = threading.Condition()
        completed = 0
        steals = 0
        max_queue_depth = max((len(queue) for queue in queues), default=0)

        def claim(worker_id: int) -> tuple[int, T] | None:
            nonlocal steals
            with condition:
                if queues[worker_id]:
                    return queues[worker_id].pop()
                for step in range(1, self.workers):
                    victim = (worker_id + step) % self.workers
                    if queues[victim]:
                        steals += 1
                        return queues[victim].popleft()
                return None

        def worker_loop(worker_id: int) -> None:
            nonlocal completed
            while True:
                task = claim(worker_id)
                if task is None:
                    with condition:
                        if completed == len(indexed):
                            return
                        condition.wait_for(
                            lambda: completed == len(indexed) or any(queues),
                            timeout=0.05,
                        )
                    continue

                index, item = task
                try:
                    result = WorkItemResult(index=index, item=item, value=worker(item))
                except Exception as exc:
                    result = WorkItemResult(
                        index=index, item=item, error_type=type(exc).__name__
                    )

                with condition:
                    results[index] = result
                    completed += 1
                    condition.notify_all()

        if indexed:
            with ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="hf-steal"
            ) as executor:
                futures = [
                    executor.submit(worker_loop, worker_id)
                    for worker_id in range(self.workers)
                ]
                for future in futures:
                    future.result()

        # Every indexed item is completed before the worker futures return.
        ordered = tuple(result for result in results if result is not None)
        return WorkStealingReport(
            results=ordered,
            worker_count=self.workers if indexed else 0,
            steals=steals,
            max_queue_depth=max_queue_depth,
        )
