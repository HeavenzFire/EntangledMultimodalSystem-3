"""Tests for Job 6/8 — Author: Zachary Dakota Hulse."""
import tempfile
import unittest
from pathlib import Path

from heavenzfire_orchestrator.quality_gates import (
    AgentResult, CrossReview, DispatchLedger, Evidence,
    SixteenAgentOrchestrator, Verdict,
)


def evidence(label):
    return (Evidence("evidence-" + label, "Deterministic test evidence for " + label),)


def passing_batch():
    agents = SixteenAgentOrchestrator.AGENTS
    results = [AgentResult(agent, Verdict.PASS, evidence(agent)) for agent in agents]
    reviews = [
        CrossReview(subject, agents[(index + 1) % 16], Verdict.PASS, evidence("review-" + subject))
        for index, subject in enumerate(agents)
    ]
    return results, reviews


class SixteenAgentQualityGateTests(unittest.TestCase):
    def test_all_sixteen_with_independent_evidence_authorizes_merge_and_deploy(self):
        results, reviews = passing_batch()
        merge = SixteenAgentOrchestrator.evaluate(results, reviews, "merge")
        deploy = SixteenAgentOrchestrator.evaluate(results, reviews, "deploy")
        self.assertEqual(merge.verdict, Verdict.PASS)
        self.assertTrue(merge.authorized)
        self.assertEqual(merge.accepted_agents, 16)
        self.assertEqual(merge.accepted_reviews, 16)
        self.assertEqual(deploy.verdict, Verdict.PASS)
        self.assertTrue(deploy.authorized)

    def test_missing_agent_or_review_is_unknown_and_blocks(self):
        results, reviews = passing_batch()
        decision = SixteenAgentOrchestrator.evaluate(results[:-1], reviews[:-1])
        self.assertEqual(decision.verdict, Verdict.UNKNOWN)
        self.assertFalse(decision.authorized)

    def test_fail_dominates_unknown(self):
        results, reviews = passing_batch()
        results[0] = AgentResult(results[0].agent_id, Verdict.FAIL, evidence("failed-agent"))
        decision = SixteenAgentOrchestrator.evaluate(results, reviews[:-1])
        self.assertEqual(decision.verdict, Verdict.FAIL)
        self.assertFalse(decision.authorized)

    def test_fail_vote_is_not_hidden_by_duplicate_agent_records(self):
        results, reviews = passing_batch()
        results.append(AgentResult(results[0].agent_id, Verdict.FAIL, evidence("duplicate-fail")))
        decision = SixteenAgentOrchestrator.evaluate(results, reviews)
        self.assertEqual(decision.verdict, Verdict.FAIL)
        self.assertFalse(decision.authorized)

    def test_unrecognized_vote_is_unknown(self):
        results, reviews = passing_batch()
        results[0] = AgentResult(results[0].agent_id, "maybe", evidence("invalid-vote"))
        decision = SixteenAgentOrchestrator.evaluate(results, reviews)
        self.assertEqual(decision.verdict, Verdict.UNKNOWN)
        self.assertFalse(decision.authorized)

    def test_missing_evidence_is_unknown_even_when_vote_says_pass(self):
        results, reviews = passing_batch()
        results[0] = AgentResult(results[0].agent_id, Verdict.PASS, ())
        decision = SixteenAgentOrchestrator.evaluate(results, reviews)
        self.assertEqual(decision.verdict, Verdict.UNKNOWN)
        self.assertFalse(decision.authorized)

    def test_self_review_is_not_independent(self):
        results, reviews = passing_batch()
        subject = results[0].agent_id
        reviews[0] = CrossReview(subject, subject, Verdict.PASS, evidence("self-review"))
        decision = SixteenAgentOrchestrator.evaluate(results, reviews)
        self.assertEqual(decision.verdict, Verdict.UNKNOWN)
        self.assertFalse(decision.authorized)

    def test_duplicate_agent_result_blocks_gate(self):
        results, reviews = passing_batch()
        results.append(results[0])
        decision = SixteenAgentOrchestrator.evaluate(results, reviews)
        self.assertEqual(decision.verdict, Verdict.UNKNOWN)
        self.assertFalse(decision.authorized)
        self.assertTrue(any("duplicate agent results" in item for item in decision.blockers))

    def test_dispatch_batch_is_atomic_idempotent_and_survives_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.sqlite3"
            ledger = DispatchLedger(path)
            orchestrator = SixteenAgentOrchestrator(ledger)
            first = orchestrator.dispatch("run-001", b"same-input")
            self.assertEqual(len(first), 16)
            self.assertEqual(ledger.dispatch_count("run-001"), 16)
            self.assertEqual(orchestrator.dispatch("run-001", b"same-input"), ())
            reopened = DispatchLedger(path)
            self.assertEqual(reopened.dispatch_count("run-001"), 16)
            self.assertEqual(len(reopened.audit_events()), 1)

    def test_reused_run_id_with_changed_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = DispatchLedger(Path(folder) / "ledger.sqlite3")
            ledger.dispatch_sixteen("run-002", b"original")
            with self.assertRaises(ValueError):
                ledger.dispatch_sixteen("run-002", b"changed")

    def test_single_dispatch_is_idempotent_and_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = DispatchLedger(Path(folder) / "ledger.sqlite3")
            self.assertTrue(ledger.dispatch_once("run-003", "agent-01", b"payload"))
            self.assertFalse(ledger.dispatch_once("run-003", "agent-01", b"payload"))
            with self.assertRaises(ValueError):
                ledger.dispatch_once("run-003", "agent-01", b"different")

    def test_audit_events_are_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = DispatchLedger(Path(folder) / "ledger.sqlite3")
            ledger.dispatch_once("run-004", "agent-01", b"payload")
            with ledger._connect() as db:
                with self.assertRaises(Exception):
                    db.execute("DELETE FROM audit_events")
            self.assertEqual(len(ledger.audit_events()), 1)

    def test_merge_decision_and_evidence_are_written_to_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = DispatchLedger(Path(folder) / "ledger.sqlite3")
            orchestrator = SixteenAgentOrchestrator(ledger)
            results, reviews = passing_batch()
            decision = orchestrator.authorize_merge(results, reviews)
            self.assertTrue(decision.authorized)
            events = ledger.audit_events()
            self.assertEqual(events[-1]["event_type"], "quality_gate_decision")
            self.assertEqual(events[-1]["event"]["decision"]["verdict"], "pass")
            self.assertEqual(len(events[-1]["event"]["agent_results"]), 16)
            self.assertEqual(len(events[-1]["event"]["cross_reviews"]), 16)

    def test_invalid_gate_name_is_rejected(self):
        with self.assertRaises(ValueError):
            SixteenAgentOrchestrator.evaluate([], [], "release")


if __name__ == "__main__":
    unittest.main()
