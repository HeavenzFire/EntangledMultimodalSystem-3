"""Bounded concurrent batch dispatch with stable ordering and isolated failures.

This module deliberately does not own retries, persistence, routing policy, or
network access. Callers supply a worker and retain authority over side effects.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import islice
from typing import Callable, Generic, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class BatchItemResult(Generic[T, R]):
    index: int
    item: T
    value: R | None = None
    error_type: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error_type is None


@dataclass(frozen=True)
class BatchReport(Generic[T, R]):
    results: tuple[BatchItemResult[T, R], ...]
    batch_count: int
    max_in_flight: int

    @property
    def succeeded(self) -> int:
        return sum(result.succeeded for result in self.results)

    @property
    def failed(self) -> int:
        return len(self.results) - self.succeeded


def dispatch_batched(
    items: Iterable[T],
    worker: Callable[[T], R],
    *,
    max_workers: int = 4,
    batch_size: int = 16,
) -> BatchReport[T, R]:
    """Dispatch finite batches concurrently; return results in input order.

    At most ``min(max_workers, batch_size)`` calls are in flight. Exceptions
    are isolated per item and represented by exception class only; exception
    messages are intentionally omitted to avoid accidental secret leakage.
    No retries occur because workers may have non-idempotent side effects.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    source = iter(items)
    window = min(max_workers, batch_size)
    ordered: list[BatchItemResult[T, R]] = []
    batch_count = 0
    next_index = 0
    with ThreadPoolExecutor(max_workers=window, thread_name_prefix="hf-batch") as pool:
        while True:
            batch = list(islice(source, batch_size))
            if not batch:
                break
            batch_count += 1
            futures = {pool.submit(worker, item): (next_index + offset, item)
                       for offset, item in enumerate(batch)}
            completed: dict[int, BatchItemResult[T, R]] = {}
            for future in as_completed(futures):
                index, item = futures[future]
                try:
                    completed[index] = BatchItemResult(index=index, item=item, value=future.result())
                except Exception as exc:
                    completed[index] = BatchItemResult(
                        index=index, item=item, error_type=type(exc).__name__
                    )
            ordered.extend(completed[index] for index in range(next_index, next_index + len(batch)))
            next_index += len(batch)

    return BatchReport(
        results=tuple(ordered),
        batch_count=batch_count,
        max_in_flight=window if batch_count else 0,
    )
