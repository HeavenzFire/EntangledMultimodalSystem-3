"""Acceptance tests for the routing circuit breaker.

Attribution: Zachary Dakota Hulse.
"""
import threading
import unittest

from src.core.routing.circuit_breaker import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class CircuitBreakerTests(unittest.TestCase):
    def test_stays_closed_below_threshold(self):
        breaker = CircuitBreaker(failure_threshold=2)
        with self.assertRaises(ValueError):
            breaker.call(lambda: (_ for _ in ()).throw(ValueError("down")))
        self.assertEqual(breaker.snapshot().state, CircuitState.CLOSED)

    def test_opens_at_threshold_and_fails_fast(self):
        breaker = CircuitBreaker(failure_threshold=2)
        for _ in range(2):
            with self.assertRaises(ValueError):
                breaker.call(lambda: (_ for _ in ()).throw(ValueError("down")))
        self.assertEqual(breaker.snapshot().state, CircuitState.OPEN)
        with self.assertRaises(CircuitOpenError):
            breaker.call(lambda: "must not execute")

    def test_half_open_success_closes_and_resets_failures(self):
        clock = FakeClock()
        breaker = CircuitBreaker(1, 5, clock=clock)
        with self.assertRaises(ValueError):
            breaker.call(lambda: (_ for _ in ()).throw(ValueError("down")))
        clock.advance(5)
        self.assertEqual(breaker.call(lambda: "healthy"), "healthy")
        snapshot = breaker.snapshot()
        self.assertEqual(snapshot.state, CircuitState.CLOSED)
        self.assertEqual(snapshot.consecutive_failures, 0)

    def test_half_open_failure_reopens(self):
        clock = FakeClock()
        breaker = CircuitBreaker(1, 5, clock=clock)
        with self.assertRaises(ValueError):
            breaker.call(lambda: (_ for _ in ()).throw(ValueError("down")))
        clock.advance(5)
        with self.assertRaises(ValueError):
            breaker.call(lambda: (_ for _ in ()).throw(ValueError("still down")))
        self.assertEqual(breaker.snapshot().state, CircuitState.OPEN)

    def test_only_one_half_open_probe_runs_at_a_time(self):
        clock = FakeClock()
        breaker = CircuitBreaker(1, 5, clock=clock)
        with self.assertRaises(ValueError):
            breaker.call(lambda: (_ for _ in ()).throw(ValueError("down")))
        clock.advance(5)
        entered = threading.Event()
        release = threading.Event()
        outcomes = []

        def probe():
            entered.set()
            release.wait(timeout=2)
            return "recovered"

        worker = threading.Thread(target=lambda: outcomes.append(breaker.call(probe)))
        worker.start()
        self.assertTrue(entered.wait(timeout=2))
        with self.assertRaises(CircuitOpenError):
            breaker.call(lambda: "second probe must not run")
        release.set()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(outcomes, ["recovered"])
        self.assertEqual(breaker.snapshot().state, CircuitState.CLOSED)

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            CircuitBreaker(0)
        with self.assertRaises(ValueError):
            CircuitBreaker(1, -1)

    def test_passes_arguments_and_preserves_return(self):
        breaker = CircuitBreaker()
        self.assertEqual(breaker.call(lambda a, b=0: a + b, 3, b=4), 7)


if __name__ == "__main__":
    unittest.main()
