"""OPT#26 tests for deterministic, fail-closed ternary consensus.

Author: Zachary Dakota Hulse
"""
import unittest

from core.ternary_consensus import ALLOW, ABSTAIN, DENY, ternary_consensus


class TestTernaryConsensus(unittest.TestCase):
    def test_sixteen_agent_unanimous_allow(self):
        self.assertEqual(ternary_consensus([ALLOW] * 16), ALLOW)

    def test_sixteen_agent_unanimous_deny(self):
        self.assertEqual(ternary_consensus([DENY] * 16), DENY)

    def test_abstentions_do_not_count_toward_quorum(self):
        self.assertEqual(ternary_consensus([ALLOW] * 7 + [ABSTAIN] * 9), ABSTAIN)

    def test_strict_majority_wins(self):
        self.assertEqual(ternary_consensus([ALLOW] * 9 + [DENY] * 7), ALLOW)
        self.assertEqual(ternary_consensus([DENY] * 9 + [ALLOW] * 7), DENY)

    def test_tie_fails_closed(self):
        self.assertEqual(ternary_consensus([ALLOW] * 8 + [DENY] * 8), ABSTAIN)

    def test_quorum_is_configurable(self):
        self.assertEqual(ternary_consensus([ALLOW] * 3, min_decisive_votes=3), ALLOW)
        self.assertEqual(ternary_consensus([ALLOW] * 2, min_decisive_votes=3), ABSTAIN)

    def test_generator_is_consumed_once(self):
        self.assertEqual(ternary_consensus(v for v in [ALLOW] * 9 + [DENY] * 7), ALLOW)

    def test_invalid_vote_rejected(self):
        for invalid in (2, -2, True, "1", None):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    ternary_consensus([ALLOW, invalid])

    def test_invalid_quorum_rejected(self):
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    ternary_consensus([ALLOW], min_decisive_votes=invalid)


if __name__ == "__main__":
    unittest.main()
