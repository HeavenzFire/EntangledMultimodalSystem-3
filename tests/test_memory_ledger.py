import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from src.heavenzfire.memory_ledger import EVENT_SCHEMA, GENESIS_HASH, LedgerIntegrityError, MemoryLedger

class MemoryLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "memory.sqlite3"
        self.ledger = MemoryLedger(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_append_and_verify_chain(self):
        first = self.ledger.append(subject_ref="case:alpha", memory_type="preference",
                                   payload={"theme": "dark"}, created_at="2026-01-01T00:00:00Z")
        second = self.ledger.append(subject_ref="case:alpha", memory_type="decision",
                                    payload={"approved": False}, created_at="2026-01-02T00:00:00Z")
        self.assertEqual(first["previous_hash"], GENESIS_HASH)
        self.assertEqual(second["previous_hash"], first["entry_hash"])
        self.assertEqual(self.ledger.verify()["entries"], 2)

    def test_rejects_invalid_inputs_and_non_json_numbers(self):
        with self.assertRaises(ValueError):
            self.ledger.append(subject_ref=" ", memory_type="note", payload={})
        with self.assertRaises(ValueError):
            self.ledger.append(subject_ref="x", memory_type="note", payload={"bad": float("nan")})

    def test_update_and_delete_are_blocked(self):
        self.ledger.append(subject_ref="x", memory_type="note", payload={"v": 1})
        with sqlite3.connect(self.path) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE memory_entries SET subject_ref='changed' WHERE sequence=1")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("DELETE FROM memory_entries WHERE sequence=1")

    def test_detects_tampering_if_triggers_are_bypassed(self):
        self.ledger.append(subject_ref="x", memory_type="note", payload={"v": 1})
        with sqlite3.connect(self.path) as db:
            db.execute("DROP TRIGGER memory_entries_no_update")
            db.execute("UPDATE memory_entries SET payload_json=? WHERE sequence=1", (json.dumps({"v": 2}),))
        with self.assertRaises(LedgerIntegrityError):
            self.ledger.verify()

    def test_event_envelope_uses_versioned_contract(self):
        entry = self.ledger.append(subject_ref="x", memory_type="note", payload={"v": 1})
        event = self.ledger.to_event(entry, producer="uf-02")
        self.assertEqual(event["schema"], EVENT_SCHEMA)
        self.assertEqual(event["event_type"], "memory.recorded")
        self.assertEqual(event["data"]["entry_hash"], entry["entry_hash"])

if __name__ == "__main__":
    unittest.main()
