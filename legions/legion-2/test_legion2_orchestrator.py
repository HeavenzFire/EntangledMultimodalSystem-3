"""Acceptance tests for Legion 2. Owner: Zachary Dakota Hulse."""
import unittest

from legion2_orchestrator import (
    ALLOW_QUORUM, MAX_WORKERS, Decision, Legion2Orchestrator,
    Worker, WorkerResponse, WorkerVote, evaluate_consensus,
)


def roster(fn):
    return [Worker(f"worker-{i:02d}", fn) for i in range(MAX_WORKERS)]


class Legion2Tests(unittest.TestCase):
    def test_fixed_roster_and_quorum(self):
        self.assertEqual(len(roster(lambda task: task)), 16)
        with self.assertRaises(ValueError):
            Legion2Orchestrator(roster(lambda task: task)[:15])

    def test_all_allow(self):
        votes = [WorkerVote(str(i), Decision.ALLOW) for i in range(16)]
        self.assertIs(evaluate_consensus(votes), Decision.ALLOW)

    def test_twelve_allow_four_abstain(self):
        votes = [WorkerVote(str(i), Decision.ALLOW if i < 12 else Decision.ABSTAIN) for i in range(16)]
        self.assertIs(evaluate_consensus(votes), Decision.ALLOW)

    def test_deny_vetoes_quorum(self):
        votes = [WorkerVote(str(i), Decision.ALLOW) for i in range(15)]
        votes.append(WorkerVote("veto", Decision.DENY))
        self.assertIs(evaluate_consensus(votes), Decision.DENY)

    def test_insufficient_quorum_abstains(self):
        votes = [WorkerVote(str(i), Decision.ALLOW) for i in range(11)]
        self.assertIs(evaluate_consensus(votes), Decision.ABSTAIN)

    def test_duplicate_votes_rejected(self):
        votes = [WorkerVote("same", Decision.ALLOW), WorkerVote("same", Decision.ALLOW)]
        with self.assertRaises(ValueError):
            evaluate_consensus(votes)

    def test_task_copy_isolation_and_repeat(self):
        seen = []
        def worker(task):
            task["items"].append("local")
            seen.append(len(task["items"]))
            return {"count": len(task["items"])}
        task = {"items": []}
        report = Legion2Orchestrator(roster(worker)).execute(task)
        self.assertEqual(task, {"items": []})
        self.assertTrue(all(value == 1 for value in seen))
        self.assertIs(report.decision, Decision.ALLOW)

    def test_repeat_mismatch_abstains(self):
        calls = {"n": 0}
        def unstable(task):
            calls["n"] += 1
            return calls["n"]
        report = Legion2Orchestrator(roster(unstable)).execute({})
        self.assertIs(report.decision, Decision.ABSTAIN)
        self.assertTrue(all(v.reason == "repeat_mismatch" for v in report.votes))

    def test_worker_exception_abstains(self):
        def broken(task):
            raise RuntimeError("synthetic failure")
        report = Legion2Orchestrator(roster(broken)).execute({})
        self.assertIs(report.decision, Decision.ABSTAIN)
        self.assertTrue(all(v.reason == "worker_error" for v in report.votes))

    def test_explicit_deny_vetoes(self):
        def one_veto(task):
            return WorkerResponse(Decision.DENY, {"safe": False}) if task["veto"] else {"ok": True}
        workers = [
            Worker(f"worker-{i:02d}", one_veto)
            for i in range(MAX_WORKERS)
        ]
        task = {"veto": False}
        # Make one worker deterministically return DENY without shared mutable state.
        workers[0] = Worker("worker-00", lambda task: WorkerResponse(Decision.DENY, {"safe": False}))
        report = Legion2Orchestrator(workers).execute(task)
        self.assertIs(report.decision, Decision.DENY)

    def test_evidence_is_stable(self):
        first = Legion2Orchestrator(roster(lambda task: {"ok": True})).execute({"x": 1})
        second = Legion2Orchestrator(roster(lambda task: {"ok": True})).execute({"x": 1})
        self.assertEqual(first.evidence_sha256, second.evidence_sha256)
        self.assertEqual(len(first.evidence_sha256), 64)


if __name__ == "__main__":
    unittest.main()
