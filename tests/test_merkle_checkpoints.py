import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.heavenzfire.memory_ledger import LedgerIntegrityError, MemoryLedger
from src.heavenzfire.merkle_checkpoints import MerkleCheckpointStore


class MerkleCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "memory.sqlite3"
        self.ledger = MemoryLedger(self.path)
        self.checkpoints = MerkleCheckpointStore(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def append_records(self, count):
        return self.ledger.append_many([
            {"subject_ref": "test:merkle", "memory_type": "event", "payload": {"n": n}}
            for n in range(count)
        ])

    def test_checkpoint_and_inclusion_proof_for_odd_leaf_count(self):
        entries = self.append_records(5)
        checkpoint = self.checkpoints.create_checkpoint()
        self.assertEqual(checkpoint["leaf_count"], 5)
        self.assertTrue(self.checkpoints.verify()["valid"])
        for entry in entries:
            proof = self.checkpoints.inclusion_proof(entry["sequence"])
            self.assertTrue(MerkleCheckpointStore.verify_inclusion_proof(proof))

    def test_checkpoint_batches_are_contiguous_and_incremental(self):
        self.append_records(3)
        first = self.checkpoints.create_checkpoint()
        self.append_records(2)
        second = self.checkpoints.create_checkpoint()
        self.assertEqual((first["start_sequence"], first["end_sequence"]), (1, 3))
        self.assertEqual((second["start_sequence"], second["end_sequence"]), (4, 5))
        self.assertEqual(second["previous_checkpoint_hash"], first["checkpoint_hash"])
        self.assertEqual(self.checkpoints.verify()["checkpoints"], 2)

    def test_no_new_entries_is_a_noop_error(self):
        with self.assertRaises(ValueError):
            self.checkpoints.create_checkpoint()
        self.append_records(1)
        self.checkpoints.create_checkpoint()
        with self.assertRaises(ValueError):
            self.checkpoints.create_checkpoint()

    def test_checkpoint_rows_are_append_only(self):
        self.append_records(2)
        checkpoint = self.checkpoints.create_checkpoint()
        with sqlite3.connect(self.path) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(
                    "UPDATE memory_checkpoints SET root_hash=? WHERE checkpoint_sequence=?",
                    ("f" * 64, checkpoint["checkpoint_sequence"]),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(
                    "DELETE FROM memory_checkpoints WHERE checkpoint_sequence=?",
                    (checkpoint["checkpoint_sequence"],),
                )

    def test_tampered_entry_invalidates_checkpoint_verification(self):
        self.append_records(2)
        self.checkpoints.create_checkpoint()
        with sqlite3.connect(self.path) as db:
            db.execute("DROP TRIGGER memory_entries_no_update")
            db.execute("UPDATE memory_entries SET payload_json=? WHERE sequence=1", ('{"n":99}',))
        with self.assertRaises(LedgerIntegrityError):
            self.checkpoints.verify()

    def test_proof_rejects_tampered_entry_hash(self):
        self.append_records(4)
        self.checkpoints.create_checkpoint()
        proof = self.checkpoints.inclusion_proof(2)
        proof["entry_hash"] = "0" * 64
        self.assertFalse(MerkleCheckpointStore.verify_inclusion_proof(proof))


if __name__ == "__main__":
    unittest.main()
