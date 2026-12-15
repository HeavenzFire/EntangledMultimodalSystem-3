"""W11 ternary consensus tests — Zachary Dakota Hulse."""
import unittest
from seegool_app_store.consensus import ConsensusState, Decision, Vote, evaluate_consensus

DIGEST = "a" * 64
OTHER_DIGEST = "b" * 64

class ConsensusTests(unittest.TestCase):
    def vote(self, worker, decision, change_digest=DIGEST):
        return Vote(worker, decision, change_digest, DIGEST, "test evidence")

    def test_all_required_workers_must_affirm_same_change(self):
        result = evaluate_consensus(["W01", "W07", "W11"], [
            self.vote("W01", Decision.AFFIRM),
            self.vote("W07", Decision.AFFIRM),
            self.vote("W11", Decision.AFFIRM)])
        self.assertEqual(result.state, ConsensusState.ACCEPT)

    def test_missing_vote_abstains_from_acceptance(self):
        result = evaluate_consensus(["W01", "W11"], [self.vote("W01", Decision.AFFIRM)])
        self.assertEqual(result.state, ConsensusState.NEEDS_EVIDENCE)
        self.assertEqual(result.missing_workers, ("W11",))

    def test_needs_evidence_blocks_acceptance(self):
        result = evaluate_consensus(["W11"], [self.vote("W11", Decision.NEEDS_EVIDENCE)])
        self.assertEqual(result.state, ConsensusState.NEEDS_EVIDENCE)

    def test_reject_blocks_change(self):
        result = evaluate_consensus(["W01", "W11"], [
            self.vote("W01", Decision.AFFIRM),
            self.vote("W11", Decision.REJECT)])
        self.assertEqual(result.state, ConsensusState.REJECT)

    def test_duplicate_votes_are_integrity_conflict(self):
        vote = self.vote("W11", Decision.AFFIRM)
        result = evaluate_consensus(["W11"], [vote, vote])
        self.assertEqual(result.state, ConsensusState.NEEDS_EVIDENCE)

    def test_unexpected_worker_cannot_supply_consensus(self):
        result = evaluate_consensus(["W11"], [self.vote("W99", Decision.AFFIRM)])
        self.assertEqual(result.state, ConsensusState.NEEDS_EVIDENCE)

    def test_votes_for_different_changes_cannot_form_consensus(self):
        result = evaluate_consensus(["W01", "W11"], [
            self.vote("W01", Decision.AFFIRM, DIGEST),
            self.vote("W11", Decision.AFFIRM, OTHER_DIGEST)])
        self.assertEqual(result.state, ConsensusState.NEEDS_EVIDENCE)

if __name__ == "__main__":
    unittest.main()
