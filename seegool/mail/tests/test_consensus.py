"""Consensus gate tests for Seegool Mail by Zachary Dakota Hulse."""

import unittest

from seegool_mail.contracts import ReviewState, ReviewVote, evaluate_consensus


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.required = ("builder", "tester", "security")
        self.digest = "sha256:abc123"

    def vote(self, reviewer, state=ReviewState.AFFIRM, digest=None):
        return ReviewVote(reviewer, digest or self.digest, state, "reviewed evidence")

    def test_all_required_affirmations_approve(self):
        result = evaluate_consensus(
            artifact_digest=self.digest,
            required_reviewers=self.required,
            votes=[self.vote(name) for name in self.required],
            required_tests_passed=True,
        )
        self.assertEqual(result.state, ReviewState.AFFIRM)

    def test_reject_has_precedence(self):
        result = evaluate_consensus(
            artifact_digest=self.digest,
            required_reviewers=self.required,
            votes=[
                self.vote("builder"),
                self.vote("tester", ReviewState.REJECT),
                self.vote("security"),
            ],
            required_tests_passed=True,
        )
        self.assertEqual(result.state, ReviewState.REJECT)

    def test_missing_vote_blocks_approval(self):
        result = evaluate_consensus(
            artifact_digest=self.digest,
            required_reviewers=self.required,
            votes=[self.vote("builder"), self.vote("tester")],
            required_tests_passed=True,
        )
        self.assertEqual(result.state, ReviewState.NEEDS_EVIDENCE)
        self.assertEqual(result.missing_reviewers, ("security",))

    def test_stale_digest_blocks_approval(self):
        result = evaluate_consensus(
            artifact_digest=self.digest,
            required_reviewers=self.required,
            votes=[
                self.vote("builder", digest="sha256:old"),
                self.vote("tester"),
                self.vote("security"),
            ],
            required_tests_passed=True,
        )
        self.assertEqual(result.state, ReviewState.NEEDS_EVIDENCE)

    def test_failed_tests_block_approval(self):
        result = evaluate_consensus(
            artifact_digest=self.digest,
            required_reviewers=self.required,
            votes=[self.vote(name) for name in self.required],
            required_tests_passed=False,
        )
        self.assertEqual(result.state, ReviewState.NEEDS_EVIDENCE)

    def test_duplicate_vote_blocks_approval(self):
        result = evaluate_consensus(
            artifact_digest=self.digest,
            required_reviewers=self.required,
            votes=[self.vote("builder"), self.vote("builder"),
                   self.vote("tester"), self.vote("security")],
            required_tests_passed=True,
        )
        self.assertEqual(result.state, ReviewState.NEEDS_EVIDENCE)


if __name__ == "__main__":
    unittest.main()
