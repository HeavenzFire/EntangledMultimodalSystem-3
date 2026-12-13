import threading
import unittest

from src.budget import AgentBudget, BudgetLedger, DegradationLevel, FairShareAllocator, ResourceCost


class BudgetLedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = BudgetLedger({
            "builder": AgentBudget(ResourceCost(100, 80)),
            "tester": AgentBudget(ResourceCost(60, 50)),
        })

    def test_reserve_settle_releases_unused_capacity(self):
        decision = self.ledger.reserve("builder", ResourceCost(40, 30))
        self.assertTrue(decision.allowed)
        self.assertEqual(self.ledger.snapshot("builder").reserved, ResourceCost(40, 30))
        snap = self.ledger.settle(decision.reservation_id, ResourceCost(25, 10))
        self.assertEqual(snap.consumed, ResourceCost(25, 10))
        self.assertEqual(snap.reserved, ResourceCost())
        self.assertEqual(snap.remaining, ResourceCost(75, 70))

    def test_denial_is_atomic_and_accounted(self):
        decision = self.ledger.reserve("tester", ResourceCost(61, 1))
        self.assertFalse(decision.allowed)
        snap = self.ledger.snapshot("tester")
        self.assertEqual(snap.reserved, ResourceCost())
        self.assertEqual(snap.denied_requests, 1)

    def test_release_and_duplicate_finalize_guard(self):
        decision = self.ledger.reserve("builder", ResourceCost(10, 10))
        self.ledger.release(decision.reservation_id)
        with self.assertRaises(KeyError):
            self.ledger.release(decision.reservation_id)

    def test_actual_usage_cannot_exceed_reservation(self):
        decision = self.ledger.reserve("builder", ResourceCost(10, 10))
        with self.assertRaises(ValueError):
            self.ledger.settle(decision.reservation_id, ResourceCost(11, 10))
        self.assertEqual(self.ledger.snapshot("builder").reserved, ResourceCost(10, 10))

    def test_unknown_agent_and_negative_cost(self):
        self.assertEqual(self.ledger.reserve("ghost", ResourceCost(1, 1)).reason, "unknown_agent")
        with self.assertRaises(ValueError):
            ResourceCost(-1, 0)

    def test_concurrent_reservations_never_overcommit(self):
        ledger = BudgetLedger({"a": AgentBudget(ResourceCost(100, 100))})
        outcomes = []
        barrier = threading.Barrier(20)
        def worker():
            barrier.wait()
            outcomes.append(ledger.reserve("a", ResourceCost(10, 10)).allowed)
        threads = [threading.Thread(target=worker) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(outcomes), 10)
        self.assertEqual(ledger.snapshot("a").reserved, ResourceCost(100, 100))

    def test_degradation_levels(self):
        ledger = BudgetLedger({"a": AgentBudget(ResourceCost(100, 100))})
        full = ledger.reserve("a", ResourceCost(10, 10))
        self.assertEqual(full.degradation, DegradationLevel.FULL)
        ledger.settle(full.reservation_id, ResourceCost(85, 85))
        minimal = ledger.reserve("a", ResourceCost(1, 1))
        self.assertEqual(minimal.degradation, DegradationLevel.MINIMAL)


class FairShareTests(unittest.TestCase):
    def test_equal_share_and_saturation(self):
        self.assertEqual(FairShareAllocator.allocate(100, {"a": 100, "b": 100}), {"a": 50, "b": 50})
        self.assertEqual(FairShareAllocator.allocate(100, {"a": 10, "b": 100}), {"a": 10, "b": 90})

    def test_weighted_share_is_order_independent(self):
        expected = {"a": 25, "b": 75}
        self.assertEqual(FairShareAllocator.allocate(100, {"a": 100, "b": 100}, {"a": 1, "b": 3}), expected)
        self.assertEqual(FairShareAllocator.allocate(100, {"b": 100, "a": 100}, {"b": 3, "a": 1}), expected)

    def test_token_and_compute_pools_are_independent(self):
        result = FairShareAllocator.allocate_resources(
            ResourceCost(100, 60),
            {"a": ResourceCost(100, 20), "b": ResourceCost(100, 100)},
        )
        self.assertEqual(result["a"], ResourceCost(50, 20))
        self.assertEqual(result["b"], ResourceCost(50, 40))

    def test_invalid_allocator_inputs(self):
        with self.assertRaises(ValueError):
            FairShareAllocator.allocate(-1, {})
        with self.assertRaises(ValueError):
            FairShareAllocator.allocate(10, {"a": 2}, {"a": 0})


if __name__ == "__main__":
    unittest.main()
