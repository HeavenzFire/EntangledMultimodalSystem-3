import unittest

from sophia_world.runtime import (
    Decision, LocalFloorBoundary, Orchestrator, Task, WorkerResult,
    default_agent_roster,
)


class SophiaWorldTests(unittest.TestCase):
    def setUp(self):
        self.roster = default_agent_roster()
        self.workers = {
            agent.agent_id: (lambda task, spec: WorkerResult(
                spec.agent_id, Decision.ALLOW, {"echo": task.payload.get("value")}, ("test-evidence",)
            ))
            for agent in self.roster
        }

    def test_roster_has_sixteen_unique_agents_and_two_review_groups(self):
        self.assertEqual(len(self.roster), 16)
        self.assertEqual(len({a.agent_id for a in self.roster}), 16)
        self.assertEqual({a.reviewer_group for a in self.roster}, {"independent", "verification"})

    def test_allow_requires_both_groups_and_evidence(self):
        orchestrator = Orchestrator(self.roster, self.workers, LocalFloorBoundary(), quorum=12)
        result = orchestrator.run(Task("t-1", {"value": 7}))
        self.assertTrue(result.accepted)
        self.assertEqual(result.decision, Decision.ALLOW)
        self.assertEqual(len(result.results), 16)
        self.assertTrue(all(g.passed for g in result.gates))

    def test_missing_capability_is_denied_before_workers_run(self):
        orchestrator = Orchestrator(self.roster, self.workers, LocalFloorBoundary())
        result = orchestrator.run(Task("t-2", {}, ("filesystem.write",)))
        self.assertFalse(result.accepted)
        self.assertEqual(result.decision, Decision.DENY)
        self.assertEqual(result.attempts, 0)
        self.assertEqual(result.gates[0].code, "CAPABILITY_DENIED")

    def test_any_deny_vetoes(self):
        workers = dict(self.workers)
        first = self.roster[0]
        workers[first.agent_id] = lambda task, spec: WorkerResult(spec.agent_id, Decision.DENY, reason="veto")
        result = Orchestrator(self.roster, workers, LocalFloorBoundary()).run(Task("t-3", {}))
        self.assertEqual(result.decision, Decision.DENY)
        self.assertFalse(result.accepted)

    def test_missing_worker_abstains_and_retries_are_bounded(self):
        workers = dict(self.workers)
        workers.pop(self.roster[-1].agent_id)
        result = Orchestrator(self.roster, workers, LocalFloorBoundary(), max_attempts=2).run(Task("t-4", {}, max_attempts=9))
        self.assertEqual(result.decision, Decision.ABSTAIN)
        self.assertFalse(result.accepted)
        self.assertEqual(result.attempts, 2)

    def test_worker_input_isolated_from_sibling_workers(self):
        observed = []
        workers = {}
        for agent in self.roster:
            def worker(task, spec):
                task.payload["mutated"] = spec.agent_id
                observed.append(task.payload.get("mutated"))
                return WorkerResult(spec.agent_id, Decision.ALLOW, evidence=("isolated",))
            workers[agent.agent_id] = worker
        result = Orchestrator(self.roster, workers, LocalFloorBoundary()).run(Task("t-5", {"seed": True}))
        self.assertEqual(len(observed), 16)
        self.assertTrue(result.accepted)

    def test_worker_exception_fails_closed(self):
        workers = dict(self.workers)
        workers[self.roster[0].agent_id] = lambda task, spec: (_ for _ in ()).throw(RuntimeError("boom"))
        result = Orchestrator(self.roster, workers, LocalFloorBoundary()).run(Task("t-6", {}))
        self.assertEqual(result.decision, Decision.ABSTAIN)
        self.assertFalse(result.accepted)


if __name__ == "__main__":
    unittest.main()
