import json
import tempfile
import unittest
from pathlib import Path

from continuity.continuity_thread import (
    ApprovalRequired, ContinuityLedger, LedgerError,
    authorize_external_action,
)


class ContinuityLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ledger = ContinuityLedger(Path(self.temp.name) / "events.jsonl")

    def tearDown(self):
        self.temp.cleanup()

    def test_empty_ledger_verifies(self):
        self.assertEqual(self.ledger.verify()["count"], 0)

    def test_append_and_checkpoint_round_trip(self):
        self.ledger.append("task.updated", {"task": "UF-25", "status": "active"})
        state = {"workspace": "Unified Field", "mode": "offline", "cursor": 25}
        self.ledger.checkpoint(state)
        self.assertEqual(self.ledger.latest_checkpoint(), state)
        self.assertTrue(self.ledger.verify()["valid"])
        self.assertEqual(self.ledger.verify()["count"], 2)

    def test_tampering_is_detected(self):
        self.ledger.append("task.updated", {"status": "safe"})
        rows = self.ledger.path.read_text(encoding="utf-8").splitlines()
        event = json.loads(rows[0])
        event["payload"]["status"] = "tampered"
        self.ledger.path.write_text(json.dumps(event) + "\n", encoding="utf-8")
        with self.assertRaises(LedgerError):
            self.ledger.verify()

    def test_unknown_event_type_rejected(self):
        with self.assertRaises(LedgerError):
            self.ledger.append("arbitrary.execute", {})

    def test_non_json_and_nan_rejected(self):
        with self.assertRaises(LedgerError):
            self.ledger.append("task.updated", {"bad": float("nan")})

    def test_external_action_requires_human_approval(self):
        with self.assertRaises(ApprovalRequired):
            authorize_external_action(approved_by_human=False, action="send data")
        authorize_external_action(approved_by_human=True, action="send approved data")

    def test_no_checkpoint_returns_none(self):
        self.assertIsNone(self.ledger.latest_checkpoint())


if __name__ == "__main__":
    unittest.main()
