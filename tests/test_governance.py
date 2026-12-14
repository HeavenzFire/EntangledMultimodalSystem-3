import json
import tempfile
import unittest
from pathlib import Path
from src.governance import (EventLedger, GovernanceEngine, GovernanceError,
                            LedgerIntegrityError, ProposalStatus, QuorumPolicy)

class GovernanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "ledger.jsonl"
        self.ledger = EventLedger(self.path)
        self.engine = GovernanceEngine(self.ledger)
        self.proposal = self.engine.create_proposal(
            "Release gate", "Independent review before release.", "zach",
            ["zach", "sophia", "lucifer", "reviewer"],
            QuorumPolicy(1.0, 0.6, 2))
        self.pid = self.proposal.proposal_id

    def tearDown(self):
        self.tmp.cleanup()

    def test_proposer_cannot_vote_by_default(self):
        with self.assertRaisesRegex(GovernanceError, "proposer voting"):
            self.engine.cast_vote(self.pid, "zach", "approve")

    def test_outsider_rejected(self):
        with self.assertRaisesRegex(GovernanceError, "electorate"):
            self.engine.cast_vote(self.pid, "intruder", "approve")

    def test_duplicate_vote_preserves_original(self):
        self.engine.cast_vote(self.pid, "sophia", "approve", "measured pass")
        with self.assertRaisesRegex(GovernanceError, "duplicate"):
            self.engine.cast_vote(self.pid, "sophia", "reject", "overwrite")
        self.assertEqual(self.engine.votes(self.pid)[0].rationale, "measured pass")

    def test_abstention_counts_for_participation_not_approval(self):
        self.engine.cast_vote(self.pid, "sophia", "approve")
        self.engine.cast_vote(self.pid, "lucifer", "abstain", "uncertain")
        self.engine.cast_vote(self.pid, "reviewer", "reject", "risk open")
        tally = self.engine.tally(self.pid)
        self.assertEqual((tally.approvals, tally.rejections, tally.abstentions), (1, 1, 1))
        self.assertFalse(tally.passed)
        self.assertEqual(len(tally.dissent), 2)

    def test_early_finalize_blocked(self):
        self.engine.cast_vote(self.pid, "sophia", "approve")
        with self.assertRaisesRegex(GovernanceError, "all eligible"):
            self.engine.finalize(self.pid)

    def test_approval_commit_receipt_and_replay(self):
        self.engine.cast_vote(self.pid, "sophia", "approve", "test evidence")
        self.engine.cast_vote(self.pid, "lucifer", "approve", "adversarial review")
        self.engine.cast_vote(self.pid, "reviewer", "reject", "preserved dissent")
        self.assertTrue(self.engine.tally(self.pid).passed)
        self.engine.finalize(self.pid)
        receipt = self.engine.commit(self.pid, "zach", "a" * 64)
        self.assertTrue(self.engine.verify_commit_receipt(receipt))
        restored = GovernanceEngine(EventLedger(self.path))
        self.assertEqual(restored.status(self.pid), ProposalStatus.COMMITTED)
        self.assertTrue(restored.verify_commit_receipt(receipt))

    def test_rejected_proposal_cannot_commit(self):
        for voter, choice in [("sophia", "reject"), ("lucifer", "reject"),
                              ("reviewer", "approve")]:
            self.engine.cast_vote(self.pid, voter, choice)
        self.engine.finalize(self.pid)
        with self.assertRaisesRegex(GovernanceError, "only approved"):
            self.engine.commit(self.pid, "zach", "b" * 64)

    def test_tampering_detected(self):
        self.engine.cast_vote(self.pid, "sophia", "approve", "original")
        lines = self.path.read_text(encoding="utf-8").splitlines()
        event = json.loads(lines[1])
        event["payload"]["rationale"] = "tampered"
        lines[1] = json.dumps(event)
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(LedgerIntegrityError):
            self.ledger.verify()

    def test_expired_proposal_can_be_finalized(self):
        from datetime import datetime, timedelta, timezone
        expired = self.engine.create_proposal(
            "Expired proposal", "No vote window remains.", "zach",
            ["zach", "sophia", "lucifer"], QuorumPolicy(0.5, 0.6, 1),
            expires_at=(datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat())
        tally = self.engine.finalize(expired.proposal_id)
        self.assertFalse(tally.quorum_met)
        self.assertEqual(self.engine.status(expired.proposal_id), ProposalStatus.REJECTED)

    def test_policy_validation(self):
        with self.assertRaises(ValueError):
            QuorumPolicy(minimum_participation=0)
        with self.assertRaises(ValueError):
            QuorumPolicy(approval_threshold=1.1)

if __name__ == "__main__":
    unittest.main()
