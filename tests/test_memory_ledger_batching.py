import tempfile
import unittest
from pathlib import Path

from src.heavenzfire.memory_ledger import GENESIS_HASH, MemoryLedger


class MemoryLedgerBatchingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "batch.sqlite3"
        self.ledger = MemoryLedger(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_batch_preserves_order_and_hash_chain(self):
        records = [
            {"subject_ref": "worker:alpha", "memory_type": "task", "payload": {"n": n},
             "created_at": f"2026-12-14T16:00:{n:02d}Z"}
            for n in range(1, 51)
        ]
        written = self.ledger.append_many(records)
        self.assertEqual(len(written), 50)
        self.assertEqual([item["sequence"] for item in written], list(range(1, 51)))
        self.assertEqual(written[0]["previous_hash"], GENESIS_HASH)
        for previous, current in zip(written, written[1:]):
            self.assertEqual(current["previous_hash"], previous["entry_hash"])
        self.assertEqual(self.ledger.verify()["entries"], 50)

    def test_single_append_remains_compatible(self):
        one = self.ledger.append(
            subject_ref="worker:alpha", memory_type="task", payload={"n": 1}
        )
        two = self.ledger.append_many([
            {"subject_ref": "worker:alpha", "memory_type": "task", "payload": {"n": 2}}
        ])[0]
        self.assertEqual(two["sequence"], one["sequence"] + 1)
        self.assertEqual(two["previous_hash"], one["entry_hash"])
        self.assertTrue(self.ledger.verify()["valid"])

    def test_invalid_member_rejects_entire_batch_before_write(self):
        with self.assertRaises(ValueError):
            self.ledger.append_many([
                {"subject_ref": "ok", "memory_type": "task", "payload": {"n": 1}},
                {"subject_ref": " ", "memory_type": "task", "payload": {"n": 2}},
            ])
        self.assertEqual(self.ledger.verify()["entries"], 0)

    def test_empty_batch_is_a_noop(self):
        self.assertEqual(self.ledger.append_many([]), [])
        self.assertEqual(self.ledger.verify()["entries"], 0)

    def test_batch_rejects_non_list(self):
        with self.assertRaises(ValueError):
            self.ledger.append_many(None)


if __name__ == "__main__":
    unittest.main()
