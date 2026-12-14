"""Lightweight, dependency-free startup probes for HeavenzFire.

Author: Zachary Dakota Hulse
OPT#24: bounded parallel readiness checks with deterministic ternary consensus.
OPT#31: inline fast path for one probe to avoid thread-pool startup overhead.
This module does not change network bandwidth or start application services itself.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
from typing import Callable, Dict, Iterable, Optional, Any

ALLOW = 1
ABSTAIN = 0
DENY = -1
MAX_WORKERS = 16


def ternary_consensus(decisions: Iterable[int]) -> int:
    """Fail closed: DENY dominates, then ABSTAIN; empty input abstains."""
    values = tuple(decisions)
    if not values:
        return ABSTAIN
    if any(value == DENY for value in values):
        return DENY
    if any(value != ALLOW for value in values):
        return ABSTAIN
    return ALLOW


class StartupReadiness:
    """Run independent health probes and report measured latency."""

    def __init__(self, max_workers: int = MAX_WORKERS) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.max_workers = min(max_workers, MAX_WORKERS)

    @staticmethod
    def _run_probe(probe: Callable[[], Any]) -> Dict[str, Any]:
        started = perf_counter()
        try:
            value = probe()
            decision = ALLOW if value is True else DENY if value is False else ABSTAIN
            return {
                "decision": decision,
                "status": "healthy" if decision == ALLOW else
                          "unhealthy" if decision == DENY else "unknown",
                "duration_ms": round((perf_counter() - started) * 1000, 3),
            }
        except Exception as exc:
            return {
                "decision": DENY,
                "status": "error",
                "error": type(exc).__name__,
                "duration_ms": round((perf_counter() - started) * 1000, 3),
            }

    def run(self, probes: Dict[str, Callable[[], Any]]) -> Dict[str, Any]:
        """Run named probes; preserve sorted output and deterministic consensus.

        One probe runs inline: constructing a worker pool would add startup work
        without providing concurrency. Two or more probes retain the bounded
        16-worker pool introduced by OPT#24.
        """
        started = perf_counter()
        if not probes:
            return {
                "decision": ABSTAIN,
                "status": "no_probes",
                "duration_ms": round((perf_counter() - started) * 1000, 3),
                "results": {},
                "worker_limit": self.max_workers,
                "execution_mode": "none",
            }

        names = sorted(probes)
        if len(names) == 1:
            name = names[0]
            ordered = {name: self._run_probe(probes[name])}
            execution_mode = "inline"
        else:
            results: Dict[str, Dict[str, Any]] = {}
            with ThreadPoolExecutor(
                max_workers=min(self.max_workers, len(probes)),
                thread_name_prefix="hf-startup",
            ) as executor:
                futures = {
                    executor.submit(self._run_probe, probe): name
                    for name, probe in probes.items()
                }
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
            ordered = {name: results[name] for name in sorted(results)}
            execution_mode = "thread_pool"

        decision = ternary_consensus(
            item["decision"] for item in ordered.values()
        )
        status = {ALLOW: "ready", ABSTAIN: "indeterminate", DENY: "blocked"}[decision]
        return {
            "decision": decision,
            "status": status,
            "duration_ms": round((perf_counter() - started) * 1000, 3),
            "results": ordered,
            "worker_limit": self.max_workers,
            "execution_mode": execution_mode,
        }

    def repeat(self, probes: Dict[str, Callable[[], Any]], rounds: int = 3) -> Dict[str, Any]:
        """Repeat the same non-mutating probes for stability evidence."""
        if rounds < 1:
            raise ValueError("rounds must be at least 1")
        measurements = [self.run(probes) for _ in range(rounds)]
        decisions = [item["decision"] for item in measurements]
        return {
            "rounds": measurements,
            "stable": len(set(decisions)) == 1,
            "consensus": ternary_consensus(decisions),
        }
