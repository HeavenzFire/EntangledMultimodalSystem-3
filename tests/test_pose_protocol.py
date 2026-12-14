"""Adversarial and contract tests for the UF-08 pose protocol."""
import json
import tempfile
import unittest
from pathlib import Path

from unified_field.pose_protocol import (
    HybridPoseBridge, Landmark, PoseEventLedger, PoseFrame, PoseProtocolError, SCHEMA,
)


def frame(sequence=0, **overrides):
    values = dict(
        actor_id="participant-1", session_id="session-1", frame_id=f"frame-{sequence}",
        sequence=sequence, captured_at="2026-12-14T08:00:00Z",
        landmarks=(Landmark("nose", 0.5, 0.25, 0.99),), consent_granted=True,
    )
    values.update(overrides)
    return PoseFrame(**values)


class Publisher:
    def __init__(self, fail=False):
        self.fail = fail
        self.events = []

    def publish(self, event):
        if self.fail:
            raise ConnectionError("offline")
        self.events.append(dict(event))


class PoseProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "pose.jsonl"

    def test_local_event_uses_shared_contract_and_contains_landmarks_only(self):
        bridge = HybridPoseBridge(PoseEventLedger(self.path))
        result = bridge.emit(frame())
        event = json.loads(self.path.read_text().splitlines()[0])["event"]
        self.assertEqual(event["schema"], SCHEMA)
        self.assertEqual(event["event_type"], "pose.frame")
        self.assertEqual(event["data"]["landmarks"][0]["name"], "nose")
        self.assertNotIn("image", event)
        self.assertEqual(result["delivery"], "queued_offline")

    def test_explicit_consent_is_required(self):
        with self.assertRaises(PoseProtocolError):
            frame(consent_granted=False).validate()

    def test_rejects_non_finite_and_out_of_range_coordinates(self):
        for point in (Landmark("nose", float("nan"), 0.2, 0.8),
                      Landmark("nose", 1.1, 0.2, 0.8),
                      Landmark("nose", 0.2, 0.2, 1.1)):
            with self.assertRaises(PoseProtocolError):
                frame(landmarks=(point,)).validate()

    def test_rejects_duplicate_landmarks_and_oversized_payload(self):
        with self.assertRaises(PoseProtocolError):
            frame(landmarks=(Landmark("nose", .1, .2, .8), Landmark("nose", .2, .3, .9))).validate()
        many = tuple(Landmark(f"p{i}", .1, .2, .8) for i in range(129))
        with self.assertRaises(PoseProtocolError):
            frame(landmarks=many).validate()

    def test_rejects_naive_timestamp_and_unknown_purpose(self):
        with self.assertRaises(PoseProtocolError):
            frame(captured_at="2026-12-14T08:00:00").validate()
        with self.assertRaises(PoseProtocolError):
            frame(purpose="identity_inference").validate()

    def test_rejects_sequence_replay(self):
        bridge = HybridPoseBridge(PoseEventLedger(self.path))
        bridge.emit(frame(2))
        with self.assertRaises(PoseProtocolError):
            bridge.emit(frame(2))
        with self.assertRaises(PoseProtocolError):
            bridge.emit(frame(1))

    def test_remote_failure_preserves_local_event_and_durable_retry_queue(self):
        publisher = Publisher(fail=True)
        bridge = HybridPoseBridge(PoseEventLedger(self.path), publisher)
        self.assertEqual(bridge.emit(frame())["delivery"], "queued_after_remote_failure")
        self.assertEqual(len(self.path.read_text().splitlines()), 1)
        publisher.fail = False
        self.assertEqual(bridge.flush_pending(), 1)
        self.assertEqual(len(publisher.events), 1)
        self.assertFalse(bridge.pending_path.exists())

    def test_sequence_replay_is_rejected_after_process_restart(self):
        first = HybridPoseBridge(PoseEventLedger(self.path))
        first.emit(frame(4))
        restarted = HybridPoseBridge(PoseEventLedger(self.path))
        with self.assertRaises(PoseProtocolError):
            restarted.emit(frame(4))
        with self.assertRaises(PoseProtocolError):
            restarted.emit(frame(3))

    def test_online_delivery_and_offline_replay(self):
        publisher = Publisher()
        bridge = HybridPoseBridge(PoseEventLedger(self.path), publisher)
        self.assertEqual(bridge.emit(frame())["delivery"], "replicated")
        self.assertEqual(len(publisher.events), 1)
        self.assertEqual(bridge.flush_pending(), 0)

    def test_ledger_detects_tampering(self):
        ledger = PoseEventLedger(self.path)
        bridge = HybridPoseBridge(ledger)
        bridge.emit(frame())
        rows = self.path.read_text().splitlines()
        row = json.loads(rows[0])
        row["event"]["actor_id"] = "tampered"
        self.path.write_text(json.dumps(row) + "\n")
        with self.assertRaises(PoseProtocolError):
            PoseEventLedger(self.path)

    def test_ledger_reopens_and_preserves_hash_chain(self):
        bridge = HybridPoseBridge(PoseEventLedger(self.path))
        bridge.emit(frame())
        reopened = PoseEventLedger(self.path)
        self.assertEqual(len(reopened._event_ids), 1)


if __name__ == "__main__":
    unittest.main()
