import json
import tempfile
import unittest
from pathlib import Path

from heavenzfire_memory_ledger import LedgerError, MemoryLedger, GENESIS


class MemoryLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "memory.jsonl"
        self.ledger = MemoryLedger(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_empty_ledger_is_valid(self):
        self.assertEqual(self.ledger.verify(), {"valid": True, "events": 0, "head": GENESIS})

    def test_append_and_verify_chain(self):
        first = self.ledger.append(actor="instance-2", event_type="claim.recorded",
                                   payload={"claim": "test", "status": "unverified"})
        second = self.ledger.append(actor="instance-2", event_type="claim.reviewed",
                                    payload={"verdict": "needs evidence"})
        state = self.ledger.verify()
        self.assertEqual(state["events"], 2)
        self.assertEqual(second["sequence"], 2)
        self.assertEqual(second["prev_hash"], first["hash"])
        self.assertTrue(state["valid"])

    def test_idempotent_event_id(self):
        first = self.ledger.append(actor="a", event_type="x", payload={"v": 1}, event_id="stable-id")
        retry = self.ledger.append(actor="a", event_type="x", payload={"v": 2}, event_id="stable-id")
        self.assertEqual(first, retry)
        self.assertEqual(self.ledger.verify()["events"], 1)

    def test_detects_payload_tampering(self):
        self.ledger.append(actor="a", event_type="x", payload={"claim": "original"})
        raw = self.path.read_text(encoding="utf-8").replace("original", "tampered")
        self.path.write_text(raw, encoding="utf-8")
        with self.assertRaisesRegex(LedgerError, "event hash mismatch"):
            self.ledger.verify()

    def test_detects_truncated_final_record(self):
        self.ledger.append(actor="a", event_type="x", payload={"v": 1})
        self.path.write_bytes(self.path.read_bytes().rstrip(b"\n"))
        with self.assertRaisesRegex(LedgerError, "incomplete final record"):
            self.ledger.verify()

    def test_rejects_credentials(self):
        with self.assertRaisesRegex(LedgerError, "credential-like"):
            self.ledger.append(actor="a", event_type="x", payload={"api_key": "do-not-store"})

    def test_rejects_naive_timestamp(self):
        with self.assertRaisesRegex(LedgerError, "timezone"):
            self.ledger.append(actor="a", event_type="x", payload={"v": 1},
                               timestamp="2026-12-14T00:00:00")

    def test_evidence_digest_format(self):
        with self.assertRaisesRegex(LedgerError, "evidence sha256"):
            self.ledger.append(actor="a", event_type="x", payload={},
                               evidence=[{"source": "report", "sha256": "bad"}])


if __name__ == "__main__":
    unittest.main()
