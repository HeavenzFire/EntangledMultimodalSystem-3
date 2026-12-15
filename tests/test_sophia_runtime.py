import tempfile
import unittest
from pathlib import Path

from sophia_environment.runtime import (
    AgentOrchestrator, ConsensusPolicy, Gate, Vote, WORKER_SPECS, Workspace,
)


class SophiaRuntimeTests(unittest.TestCase):
    def test_sixteen_worker_slots_are_defined_not_claimed_running(self):
        self.assertEqual(len(WORKER_SPECS), 16)
        self.assertEqual(len({w.worker_id for w in WORKER_SPECS}), 16)

    def test_workspace_is_explicit_and_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "sophia"
            workspace = Workspace(root)
            self.assertFalse(root.exists())
            workspace.provision()
            status = workspace.status()
            self.assertTrue(status["provisioned"])
            self.assertFalse(status["platform_preview_connected"])
            self.assertEqual(status["workers_running"], 0)
            self.assertTrue((root / "room").is_dir())

    def test_workspace_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = Workspace(Path(temp) / "sophia")
            with self.assertRaises(ValueError):
                workspace.resolve("../outside.txt")

    def test_ternary_allow_requires_quorum(self):
        result = ConsensusPolicy().resolve([
            Vote("review-a", Gate.ALLOW),
            Vote("review-b", Gate.ALLOW),
            Vote("review-c", Gate.ABSTAIN),
        ])
        self.assertEqual(result.decision, Gate.ALLOW)

    def test_ternary_deny_vetoes(self):
        result = ConsensusPolicy().resolve([
            Vote("review-a", Gate.ALLOW),
            Vote("review-b", Gate.ALLOW),
            Vote("review-c", Gate.DENY),
        ])
        self.assertEqual(result.decision, Gate.DENY)

    def test_insufficient_reviewers_abstain(self):
        result = ConsensusPolicy().resolve([
            Vote("review-a", Gate.ALLOW),
            Vote("review-b", Gate.ALLOW),
        ])
        self.assertEqual(result.decision, Gate.ABSTAIN)

    def test_duplicate_reviewer_is_rejected(self):
        with self.assertRaises(ValueError):
            ConsensusPolicy().resolve([
                Vote("same", Gate.ALLOW), Vote("same", Gate.ALLOW),
                Vote("third", Gate.ALLOW),
            ])

    def test_copy_test_repeat_pipeline_accepts_on_second_attempt(self):
        calls = []
        def handler(payload):
            calls.append(payload)
            payload["nested"]["value"] += 1
            return payload
        runner = AgentOrchestrator({"work": handler}, max_attempts=2)
        checks = iter([False, True])
        votes = lambda _: [
            Vote("review-a", Gate.ALLOW),
            Vote("review-b", Gate.ALLOW),
            Vote("review-c", Gate.ABSTAIN),
        ]
        result = runner.run(
            "job-9", "work", {"nested": {"value": 1}},
            lambda _: next(checks), votes,
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(calls[0]["nested"]["value"], 2)
        self.assertEqual(calls[1]["nested"]["value"], 2)
        self.assertEqual(result.output["nested"]["value"], 2)

    def test_abstention_fails_closed_after_retries(self):
        runner = AgentOrchestrator({"work": lambda p: {"ok": True}}, max_attempts=1)
        result = runner.run(
            "job-abstain", "work", {}, lambda _: True,
            lambda _: [Vote("a", Gate.ABSTAIN), Vote("b", Gate.ABSTAIN),
                       Vote("c", Gate.ABSTAIN)],
        )
        self.assertEqual(result.status, "rejected")
        self.assertEqual(result.consensus["decision"], "ABSTAIN")

    def test_unknown_handler_is_not_silently_created(self):
        runner = AgentOrchestrator()
        with self.assertRaises(KeyError):
            runner.run("x", "missing", {}, lambda _: True, lambda _: [])


if __name__ == "__main__":
    unittest.main()
