"""Fast, bounded startup readiness checks for Entangled Multimodal System.

Author: Zachary Dakota Hulse
OPT#23: run independent startup probes concurrently and aggregate them with a
deterministic ternary gate. This module performs no network requests itself.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import IntEnum
from time import monotonic
from typing import Awaitable, Callable, Mapping


class Gate(IntEnum):
    """Deterministic gate values: DENY=-1, ABSTAIN=0, ALLOW=+1."""

    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


@dataclass(frozen=True)
class ProbeResult:
    name: str
    gate: Gate
    elapsed_s: float
    detail: str = ""


@dataclass(frozen=True)
class StartupReport:
    gate: Gate
    probes: tuple[ProbeResult, ...]
    elapsed_s: float

    @property
    def ready(self) -> bool:
        return self.gate is Gate.ALLOW


Probe = Callable[[], Awaitable[bool]]


async def _run_one(
    name: str,
    probe: Probe,
    timeout_s: float,
    semaphore: asyncio.Semaphore,
) -> ProbeResult:
    started = monotonic()
    try:
        async with semaphore:
            available = await asyncio.wait_for(probe(), timeout=timeout_s)
        gate = Gate.ALLOW if available else Gate.DENY
        detail = ""
    except asyncio.TimeoutError:
        gate, detail = Gate.ABSTAIN, "probe timed out"
    except Exception as exc:  # A failed probe is unknown, not proof of unavailability.
        gate, detail = Gate.ABSTAIN, type(exc).__name__
    return ProbeResult(name, gate, monotonic() - started, detail)


def aggregate_gate(results: tuple[ProbeResult, ...]) -> Gate:
    """DENY dominates; otherwise any uncertainty abstains; all-ready allows."""
    if not results:
        return Gate.ABSTAIN
    if any(result.gate is Gate.DENY for result in results):
        return Gate.DENY
    if any(result.gate is Gate.ABSTAIN for result in results):
        return Gate.ABSTAIN
    return Gate.ALLOW


async def run_startup_checks(
    checks: Mapping[str, Probe],
    *,
    timeout_s: float = 2.0,
    max_concurrency: int = 16,
) -> StartupReport:
    """Run independent readiness probes concurrently with bounded fan-out.

    Results are returned in sorted-name order, independent of completion order.
    No probe is retried automatically: retries during boot can amplify outages.
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    if not checks:
        return StartupReport(Gate.ABSTAIN, (), 0.0)

    started = monotonic()
    semaphore = asyncio.Semaphore(max_concurrency)
    names = sorted(checks)
    results = await asyncio.gather(
        *(
            _run_one(name, checks[name], timeout_s, semaphore)
            for name in names
        )
    )
    ordered = tuple(results)
    return StartupReport(
        gate=aggregate_gate(ordered),
        probes=ordered,
        elapsed_s=monotonic() - started,
    )
