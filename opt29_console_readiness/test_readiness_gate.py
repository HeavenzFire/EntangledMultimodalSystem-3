"""Acceptance tests for OPT#29 — Zachary Dakota Hulse."""
import unittest

from readiness_gate import (
    DEFAULT_WORKERS,
    ReadinessGate,
    Vote,
    cross_verify_repeated,
    evaluate_readiness,
)


class ReadinessGateTests(unittest.TestCase):
    def test_sixteen_allows_pass(self):
        result = evaluate_readiness({w: Vote.ALLOW for w in DEFAULT_WORKERS})
        self.assertEqual(result.decision, Vote.ALLOW)
        self.assertEqual(result.allow_count, 16)

    def test_twelve_allows_meets_quorum(self):
        votes = {w: Vote.ALLOW for w in DEFAULT_WORKERS[:12]}
        result = evaluate_readiness(votes)
        self.assertEqual(result.decision, Vote.ALLOW)
        self.assertEqual(result.abstain_count, 4)

    def test_deny_vetoes_even_with_quorum(self):
        votes = {w: Vote.ALLOW for w in DEFAULT_WORKERS}
        votes[DEFAULT_WORKERS[-1]] = Vote.DENY
        self.assertEqual(evaluate_readiness(votes).decision, Vote.DENY)

    def test_insufficient_quorum_abstains(self):
        votes = {w: Vote.ALLOW for w in DEFAULT_WORKERS[:11]}
        self.assertEqual(evaluate_readiness(votes).decision, Vote.ABSTAIN)

    def test_missing_workers_are_abstentions(self):
        result = evaluate_readiness({})
        self.assertEqual(result.decision, Vote.ABSTAIN)
        self.assertEqual(len(result.missing_workers), 16)
        self.assertEqual(result.abstain_count, 16)

    def test_unknown_worker_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_readiness({"worker-17": Vote.ALLOW})

    def test_repeated_consensus_is_identical(self):
        votes = {w: Vote.ALLOW for w in DEFAULT_WORKERS}
        first = cross_verify_repeated(votes, repeats=5)
        second = cross_verify_repeated(votes, repeats=5)
        self.assertEqual(first, second)

    def test_gate_reuses_identical_snapshot_and_invalidates_on_change(self):
        gate = ReadinessGate()
        votes = {w: Vote.ALLOW for w in DEFAULT_WORKERS}
        first = gate.evaluate(votes)
        self.assertIs(first, gate.evaluate(dict(votes)))
        votes[DEFAULT_WORKERS[0]] = Vote.ABSTAIN
        changed = gate.evaluate(votes)
        self.assertIsNot(first, changed)
        self.assertEqual(changed.decision, Vote.ALLOW)

    def test_cached_missing_workers_remain_visible(self):
        gate = ReadinessGate()
        first = gate.evaluate({})
        second = gate.evaluate({})
        self.assertIs(first, second)
        self.assertEqual(len(second.missing_workers), 16)
        self.assertEqual(second.abstain_count, 16)

    def test_invalid_quorum_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_readiness({}, quorum=17)


if __name__ == "__main__":
    unittest.main()
