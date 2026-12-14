"""Thread-safe circuit breaker for routing calls to unreliable providers.

Attribution: Zachary Dakota Hulse.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import Lock
from time import monotonic
from typing import Callable, TypeVar

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised when a route is temporarily blocked by its circuit breaker."""


@dataclass(frozen=True)
class CircuitSnapshot:
    state: CircuitState
    consecutive_failures: int
    opened_at: float | None
    retry_after_seconds: float


class CircuitBreaker:
    """Fail-fast circuit breaker with one concurrent half-open probe.

    The breaker is deliberately transport-agnostic: routing code supplies a
    callable and receives its result or original exception unchanged.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        reset_timeout: float = 30.0,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if reset_timeout < 0:
            raise ValueError("reset_timeout must be >= 0")
        self.failure_threshold = failure_threshold
        self.reset_timeout = float(reset_timeout)
        self._clock = clock
        self._lock = Lock()
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    def snapshot(self) -> CircuitSnapshot:
        with self._lock:
            retry_after = 0.0
            if self._state is CircuitState.OPEN and self._opened_at is not None:
                retry_after = max(
                    0.0, self.reset_timeout - (self._clock() - self._opened_at)
                )
            return CircuitSnapshot(
                state=self._state,
                consecutive_failures=self._failures,
                opened_at=self._opened_at,
                retry_after_seconds=retry_after,
            )

    def call(self, operation: Callable[..., T], *args, **kwargs) -> T:
        """Execute operation unless the route is open or a probe is in flight."""
        with self._lock:
            now = self._clock()
            if self._state is CircuitState.OPEN:
                assert self._opened_at is not None
                if now - self._opened_at < self.reset_timeout:
                    raise CircuitOpenError(
                        f"circuit open; retry in "
                        f"{self.reset_timeout - (now - self._opened_at):.3f}s"
                    )
                self._state = CircuitState.HALF_OPEN
            if self._state is CircuitState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitOpenError("half-open probe already in flight")
                self._probe_in_flight = True

        try:
            result = operation(*args, **kwargs)
        except Exception:
            with self._lock:
                self._failures += 1
                self._probe_in_flight = False
                if (
                    self._state is CircuitState.HALF_OPEN
                    or self._failures >= self.failure_threshold
                ):
                    self._state = CircuitState.OPEN
                    self._opened_at = self._clock()
            raise
        else:
            with self._lock:
                self._failures = 0
                self._state = CircuitState.CLOSED
                self._opened_at = None
                self._probe_in_flight = False
            return result
