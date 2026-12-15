"""Tests for Legion 1. Maintainer attribution: Zachary Dakota Hulse."""
import unittest

from entangled_multimodal_system.legion1 import (
    AgentVote,
    Legion1Orchestrator,
    ServiceWorker,
    TernaryDecision,
    deterministic_consensus,
)


class Legion1Tests(unittest.TestCase):
    def test_consensus_requires_quorum(self):
        votes = [
            AgentVote("a{}".format(i), TernaryDecision.ALLOW if i < 8 else TernaryDecision.ABSTAIN)
            for i in range(16)
        ]
        result = deterministic_consensus(votes, quorum=9)
        self.assertEqual(result.decision, TernaryDecision.ABSTAIN)
        self.assertFalse(result.reached)

    def test_consensus_allow_and_deny(self):
        allow = [AgentVote(str(i), TernaryDecision.ALLOW) for i in range(9)]
        allow += [AgentVote(str(i), TernaryDecision.ABSTAIN) for i in range(9, 16)]
        self.assertEqual(deterministic_consensus(allow).decision, TernaryDecision.ALLOW)
        deny = [AgentVote(str(i), TernaryDecision.DENY) for i in range(9)]
        deny += [AgentVote(str(i), TernaryDecision.ABSTAIN) for i in range(9, 16)]
        self.assertEqual(deterministic_consensus(deny).decision, TernaryDecision.DENY)

    def test_duplicate_agent_rejected(self):
        votes = [AgentVote("same", TernaryDecision.ALLOW), AgentVote("same", TernaryDecision.DENY)]
        with self.assertRaises(ValueError):
            deterministic_consensus(votes, quorum=1)

    def test_worker_copies_input_and_repeats_until_gate_passes(self):
        worker = ServiceWorker("test-worker")
        source = {"items": [1]}
        calls = {"count": 0}

        def task(value):
            calls["count"] += 1
            value["items"].append(2)
            return value

        result = worker.execute(
            task, source,
            quality_gates=(lambda value: calls["count"] > 1,),
            attempts=2,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(source, {"items": [1]})

    def test_orchestrator_is_fixed_at_sixteen_and_preserves_order(self):
        orchestrator = Legion1Orchestrator()
        results = orchestrator.run_batch(lambda value: value * 2, [1, 2, 3])
        self.assertEqual(len(orchestrator.workers), 16)
        self.assertEqual([item.value for item in results], [2, 4, 6])
        with self.assertRaises(ValueError):
            orchestrator.run_batch(lambda value: value, list(range(17)))

    def test_quality_gate_failure_is_reported(self):
        result = ServiceWorker("gate-test").execute(
            lambda value: value, "payload", quality_gates=(lambda value: False,), attempts=2
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.error, "quality gate rejected output")


if __name__ == "__main__":
    unittest.main()
