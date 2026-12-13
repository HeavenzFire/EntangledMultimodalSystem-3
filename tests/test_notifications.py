"""Behavioral and adversarial tests for Agent 41 notification policy."""
import unittest
from datetime import datetime, time, timedelta, timezone

from src.notifications import (
    AttentionManager,
    DigestQueue,
    InterruptionLedger,
    Notification,
    NotificationPriority as P,
    NotificationStatus as S,
    QuietHours,
    SpamGuard,
)

UTC = timezone.utc


def at(hour, minute=0, day=13):
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def note(n, priority=P.NORMAL, *, source="build", key=None, cost=None):
    return Notification(
        notification_id=str(n), source=source, title=f"event {n}",
        priority=priority, created_at=at(12), dedupe_key=key, cost_units=cost,
    )


class QuietHoursTests(unittest.TestCase):
    def test_overnight_window_and_exclusive_end(self):
        q = QuietHours(time(22), time(7), "UTC")
        self.assertTrue(q.contains(at(23)))
        self.assertTrue(q.contains(at(6, 59)))
        self.assertFalse(q.contains(at(7)))
        self.assertFalse(q.contains(at(12)))

    def test_timezone_conversion(self):
        q = QuietHours(time(22), time(7), "America/Chicago")
        self.assertTrue(q.contains(at(4)))  # 22:00 Central previous evening

    def test_equal_boundaries_disable_interval(self):
        q = QuietHours(time(8), time(8))
        self.assertFalse(q.contains(at(8)))

    def test_naive_datetimes_rejected(self):
        q = QuietHours(time(22), time(7))
        with self.assertRaises(ValueError):
            q.contains(datetime(2026, 12, 13, 23))


class PriorityAndBudgetTests(unittest.TestCase):
    def test_low_priority_batches_without_spending_budget(self):
        manager = AttentionManager()
        result = manager.submit(note(1, P.LOW), at(12))
        self.assertEqual(result.decision.status, S.DIGEST)
        self.assertEqual(manager.ledger.spent, 0)

    def test_budget_exhaustion_routes_to_digest(self):
        manager = AttentionManager(ledger=InterruptionLedger(daily_budget=2))
        first = manager.submit(note(1, P.NORMAL), at(12))
        second = manager.submit(note(2, P.NORMAL), at(12, 1))
        self.assertEqual(first.decision.status, S.INTERRUPT)
        self.assertEqual(second.decision.reason, "interruption_budget_exhausted")
        self.assertEqual(len(manager.digest), 1)

    def test_critical_is_zero_cost_and_survives_quiet_hours(self):
        manager = AttentionManager(
            quiet_hours=QuietHours(time(22), time(7), "UTC", allow_critical=True)
        )
        result = manager.submit(note(1, P.CRITICAL), at(23))
        self.assertEqual(result.decision.status, S.INTERRUPT)
        self.assertEqual(manager.ledger.spent, 0)

    def test_critical_can_be_held_during_quiet_hours(self):
        manager = AttentionManager(
            quiet_hours=QuietHours(time(22), time(7), "UTC", allow_critical=False)
        )
        result = manager.submit(note(1, P.CRITICAL), at(23))
        self.assertEqual(result.decision.reason, "quiet_hours")


class DigestTests(unittest.TestCase):
    def test_interval_flush_is_atomic_and_ordered(self):
        queue = DigestQueue(interval=timedelta(minutes=30), max_items=3)
        queue.add(note(1), at(10))
        queue.add(note(2), at(10, 1))
        self.assertIsNone(queue.flush_if_due(at(10, 29)))
        batch = queue.flush_if_due(at(10, 30))
        self.assertEqual([x.notification_id for x in batch.items], ["1", "2"])
        self.assertEqual(len(queue), 0)

    def test_capacity_flush(self):
        queue = DigestQueue(max_items=2)
        self.assertIsNone(queue.add(note(1), at(10)))
        batch = queue.add(note(2), at(10, 1))
        self.assertEqual(batch.count, 2)
        self.assertEqual(len(queue), 0)

    def test_empty_flush_is_none(self):
        self.assertIsNone(DigestQueue().flush(at(10)))


class SpamDefenseTests(unittest.TestCase):
    def test_duplicate_key_suppressed_within_cooldown(self):
        manager = AttentionManager()
        one = manager.submit(note(1, key="same"), at(12))
        two = manager.submit(note(2, key="same"), at(12, 1))
        self.assertEqual(one.decision.status, S.INTERRUPT)
        self.assertEqual(two.decision.reason, "duplicate_cooldown")

    def test_dedupe_is_namespaced_by_source(self):
        manager = AttentionManager()
        manager.submit(note(1, key="same", source="a"), at(12))
        result = manager.submit(note(2, key="same", source="b"), at(12, 1))
        self.assertEqual(result.decision.status, S.INTERRUPT)

    def test_burst_limit_stops_flood(self):
        guard = SpamGuard(burst_limit=3, burst_window=timedelta(minutes=5))
        manager = AttentionManager(spam_guard=guard)
        results = [manager.submit(note(i), at(12, i)) for i in range(1, 5)]
        self.assertEqual(
            [r.decision.status for r in results],
            [S.INTERRUPT, S.INTERRUPT, S.INTERRUPT, S.SUPPRESSED],
        )
        self.assertEqual(results[-1].decision.reason, "source_burst_limit")

    def test_burst_window_expires(self):
        guard = SpamGuard(burst_limit=1, burst_window=timedelta(minutes=5))
        manager = AttentionManager(spam_guard=guard)
        manager.submit(note(1), at(12))
        result = manager.submit(note(2), at(12, 6))
        self.assertEqual(result.decision.status, S.INTERRUPT)


class ValidationAndConcurrencyTests(unittest.TestCase):
    def test_invalid_cost_and_naive_creation_rejected(self):
        with self.assertRaises(ValueError):
            note(1, cost=-1)
        with self.assertRaises(ValueError):
            Notification("x", "s", "t", created_at=datetime(2026, 1, 1))

    def test_daily_budget_rolls_at_utc_midnight(self):
        ledger = InterruptionLedger(daily_budget=2)
        ledger.reserve(note(1), at(23, 59))
        ledger.reserve(note(2), at(23, 59))
        self.assertEqual(ledger.spent, 2)
        ledger.reserve(note(3), at(0, day=14))
        self.assertEqual(ledger.spent, 2)

    def test_partial_cost_override_preserves_other_defaults(self):
        ledger = InterruptionLedger(
            daily_budget=10, costs={P.HIGH: 0.5}
        )
        high = ledger.reserve(note(1, P.HIGH), at(12))
        normal = ledger.reserve(note(2, P.NORMAL), at(12))
        self.assertEqual(high.interruption_cost, 0.5)
        self.assertEqual(normal.interruption_cost, 2.0)

    def test_non_finite_costs_and_budgets_rejected(self):
        with self.assertRaises(ValueError):
            note(1, cost=float("nan"))
        with self.assertRaises(ValueError):
            InterruptionLedger(daily_budget=float("inf"))
        with self.assertRaises(ValueError):
            InterruptionLedger(costs={P.HIGH: float("nan")})

    def test_concurrent_submissions_never_overspend(self):
        from concurrent.futures import ThreadPoolExecutor
        ledger = InterruptionLedger(daily_budget=20)
        items = [note(i, P.HIGH) for i in range(40)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            decisions = list(pool.map(lambda item: ledger.reserve(item, at(12)), items))
        self.assertEqual(sum(d.status == S.INTERRUPT for d in decisions), 20)
        self.assertEqual(ledger.spent, 20)


if __name__ == "__main__":
    unittest.main()
