"""Tests for Sophia's local floor and Legion 4 consensus.

Owner: Zachary Dakota Hulse
"""
import json
from pathlib import Path
import tempfile
import unittest

from heavenzfire.sophia_floor import (
    FloorBoundaryError, SophiaFloor, Verdict, WorkerVote, review_round,
)
from heavenzfire.sophia_floor.workers import REVIEWER_ROLES


class SophiaFloorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.floor = SophiaFloor(Path(self.temp.name) / "floor")
        self.floor.initialize()

    def tearDown(self):
        self.temp.cleanup()

    def test_isolated_persistent_areas(self):
        self.floor.write_workspace_file("notes/first.md", "hello")
        self.floor.deliver_host_message("host-1", {"text": "inert input"})
        self.floor.stage_outgoing_message("draft-1", {"text": "not sent"})
        status = self.floor.status()
        self.assertEqual(status.workspace_files, 1)
        self.assertEqual(status.inbox_items, 1)
        self.assertEqual(status.outbox_items, 1)
        self.assertEqual(status.owner, "Zachary Dakota Hulse")

    def test_path_traversal_rejected(self):
        with self.assertRaises(FloorBoundaryError):
            self.floor.write_workspace_file("../outside.txt", "no")

    def test_display_is_status_only(self):
        self.floor.write_workspace_file("private.txt", "secret body")
        path = self.floor.publish_display_status()
        projection = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("secret body", json.dumps(projection))
        self.assertEqual(projection["source_of_truth"], "local-floor")

    def test_outbox_is_not_sent(self):
        path = self.floor.stage_outgoing_message("draft", {"hello": "world"})
        self.assertTrue(path.exists())
        self.assertEqual(json.loads(path.read_text())["hello"], "world")

    def test_consensus_allows_only_unanimity(self):
        votes = [WorkerVote(role, Verdict.ALLOW) for role in REVIEWER_ROLES]
        self.assertEqual(review_round(votes).verdict, Verdict.ALLOW)
        votes[-1] = WorkerVote(REVIEWER_ROLES[-1], Verdict.ABSTAIN)
        self.assertEqual(review_round(votes).verdict, Verdict.ABSTAIN)
        votes[-1] = WorkerVote(REVIEWER_ROLES[-1], Verdict.DENY)
        self.assertEqual(review_round(votes).verdict, Verdict.DENY)

    def test_incomplete_or_duplicate_votes_abstain(self):
        votes = [WorkerVote(role, Verdict.ALLOW) for role in REVIEWER_ROLES[:-1]]
        self.assertEqual(review_round(votes).verdict, Verdict.ABSTAIN)
        votes.append(WorkerVote(REVIEWER_ROLES[0], Verdict.ALLOW))
        self.assertEqual(review_round(votes).verdict, Verdict.ABSTAIN)


if __name__ == "__main__":
    unittest.main()
