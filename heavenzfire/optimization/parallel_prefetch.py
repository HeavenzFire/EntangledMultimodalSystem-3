"""Bounded asynchronous prefetch with an optional fail-closed ternary gate.

This module is intentionally framework-agnostic. It does not perform network I/O,
create background workers, or mutate shared application state by itself.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

DENY = -1
ABSTAIN = 0
ALLOW = 1


class PrefetchGateError(RuntimeError):
    """Raised when prefetched values do not pass deterministic verification."""

    def __init__(self, decision: int, message: str) -> None:
        super().__init__(message)
        self.decision = decision


def ternary_consensus(votes: Sequence[int]) -> int:
    """Return DENY if any verifier denies, ALLOW only if all allow, else ABSTAIN."""
    if not votes:
        raise ValueError("at least one verifier vote is required")
    if any(vote not in (DENY, ABSTAIN, ALLOW) for vote in votes):
        raise ValueError("verifier votes must be -1, 0, or +1")
    if DENY in votes:
        return DENY
    if all(vote == ALLOW for vote in votes):
        return ALLOW
    return ABSTAIN


async def parallel_prefetch(
    items: Iterable[T],
    fetcher: Callable[[T], Awaitable[R]],
    *,
    max_concurrency: int = 8,
    validators: Sequence[Callable[[R], int]] = (),
) -> list[R]:
    """Fetch items concurrently with a hard concurrency bound and stable ordering.

    If validators are supplied, every result must receive unanimous ALLOW (+1).
    DENY (-1), ABSTAIN (0), malformed votes, and validator exceptions fail closed.
    Fetcher failures cancel and await sibling tasks before propagating.
    """
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")

    materialized = list(items)
    if not materialized:
        return []

    semaphore = asyncio.Semaphore(max_concurrency)

    async def bounded_fetch(item: T) -> R:
        async with semaphore:
            return await fetcher(item)

    tasks = [asyncio.create_task(bounded_fetch(item)) for item in materialized]
    try:
        results = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    for index, result in enumerate(results):
        if validators:
            try:
                votes = [validator(result) for validator in validators]
                decision = ternary_consensus(votes)
            except Exception as exc:
                raise PrefetchGateError(
                    DENY, f"verification failed for result {index}: {exc}"
                ) from exc
            if decision != ALLOW:
                label = "DENY" if decision == DENY else "ABSTAIN"
                raise PrefetchGateError(
                    decision, f"result {index} did not pass consensus: {label}"
                )

    return results
