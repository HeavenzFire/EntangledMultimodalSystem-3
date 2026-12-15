"""Tests for Seegool Video Phase 1 contracts.

Created by Zachary Dakota Hulse.
Run: PYTHONPATH=src python -m unittest discover -s tests -v
"""
import unittest

from seegool_video.contracts import (
    UploadSession, UploadState, VideoAsset, Visibility, Verdict, WorkerVote,
    evaluate_consensus,
)


class VideoAssetTests(unittest.TestCase):
    def test_visibility_defaults_to_private(self):
        asset = VideoAsset(asset_id="v1", owner_id="creator-1", title="My video")
        self.assertIs(asset.visibility, Visibility.PRIVATE)

    def test_required_identity_and_title(self):
        with self.assertRaises(ValueError):
            VideoAsset(asset_id="", owner_id="creator-1", title="Title")
        with self.assertRaises(ValueError):
            VideoAsset(asset_id="v1", owner_id="creator-1", title=" ")


class UploadSessionTests(unittest.TestCase):
    def test_chunk_count_and_final_partial_chunk(self):
        session = UploadSession("u1", "creator-1", expected_size=10, chunk_size=4)
        self.assertEqual(session.chunk_count, 3)
        self.assertEqual(session.expected_chunk_length(2), 2)

    def test_chunks_complete_only_after_all_ranges_arrive(self):
        session = UploadSession("u1", "creator-1", 10, 4)
        session = session.record_chunk(2, 2)
        self.assertIs(session.state, UploadState.RECEIVING)
        session = session.record_chunk(0, 4)
        self.assertIs(session.state, UploadState.RECEIVING)
        session = session.record_chunk(1, 4)
        self.assertIs(session.state, UploadState.COMPLETE)

    def test_wrong_chunk_length_rejected(self):
        session = UploadSession("u1", "creator-1", 10, 4)
        with self.assertRaises(ValueError):
            session.record_chunk(0, 3)

    def test_owner_only_abort(self):
        session = UploadSession("u1", "creator-1", 10, 4)
        with self.assertRaises(PermissionError):
            session.abort("intruder")
        self.assertIs(session.abort("creator-1").state, UploadState.ABORTED)

    def test_terminal_upload_cannot_accept_chunks(self):
        session = UploadSession("u1", "creator-1", 4, 4).record_chunk(0, 4)
        with self.assertRaises(ValueError):
            session.record_chunk(0, 4)


class ConsensusTests(unittest.TestCase):
    def test_all_required_affirm_with_evidence_allows_merge(self):
        required = frozenset({"W01", "W07"})
        votes = (
            WorkerVote("W01", Verdict.AFFIRM, ("sha256:abc",)),
            WorkerVote("W07", Verdict.AFFIRM, ("schema:v1",)),
        )
        result = evaluate_consensus(votes, required)
        self.assertIs(result.verdict, Verdict.AFFIRM)
        self.assertTrue(result.merge_allowed)

    def test_missing_vote_blocks_merge(self):
        result = evaluate_consensus(
            (WorkerVote("W01", Verdict.AFFIRM, ("proof:1",)),),
            frozenset({"W01", "W07"}),
        )
        self.assertIs(result.verdict, Verdict.NEEDS_EVIDENCE)
        self.assertFalse(result.merge_allowed)

    def test_reject_blocks_merge(self):
        votes = (
            WorkerVote("W01", Verdict.AFFIRM, ("proof:1",)),
            WorkerVote("W07", Verdict.REJECT, reason="authorization leak"),
        )
        result = evaluate_consensus(votes, frozenset({"W01", "W07"}))
        self.assertIs(result.verdict, Verdict.REJECT)
        self.assertFalse(result.merge_allowed)

    def test_affirm_requires_evidence(self):
        with self.assertRaises(ValueError):
            WorkerVote("W01", Verdict.AFFIRM)


if __name__ == "__main__":
    unittest.main()
