import json
import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path

from src.heavenzfire.memory_ledger import (
    EVENT_SCHEMA, GENESIS_HASH, LedgerIntegrityError, MemoryLedger,
)


class MemoryLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "memory.sqlite3"
        self.ledger = MemoryLedger(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_append_and_verify_chain(self):
        first = self.ledger.append(
            subject_ref="case:alpha", memory_type="preference",
            payload={"theme": "dark"}, created_at="2026-01-01T00:00:00Z",
        )
        second = self.ledger.append(
            subject_ref="case:alpha", memory_type="decision",
            payload={"approved": False}, created_at="2026-01-02T00:00:00Z",
        )
        self.assertEqual(first["previous_hash"], GENESIS_HASH)
        self.assertEqual(second["previous_hash"], first["entry_hash"])
        self.assertEqual(self.ledger.verify()["entries"], 2)

    def test_rejects_invalid_inputs_and_non_json_numbers(self):
        with self.assertRaises(ValueError):
            self.ledger.append(subject_ref=" ", memory_type="note", payload={})
        with self.assertRaises(ValueError):
            self.ledger.append(subject_ref="x", memory_type="note", payload={"bad": float("nan")})
        with self.assertRaises(ValueError):
            self.ledger.append(subject_ref="x", memory_type="note", payload={}, created_at="no-time")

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
        event_id = str(uuid.uuid4())
        event = self.ledger.to_event(entry, producer="uf-02", event_id=event_id)
        self.assertEqual(event["schema"], EVENT_SCHEMA)
        self.assertEqual(event["event_type"], "memory.recorded")
        self.assertEqual(event["data"]["entry_hash"], entry["entry_hash"])
        self.assertEqual(event["event_id"], event_id)

    def test_read_by_id_and_subject_filter(self):
        first = self.ledger.append(subject_ref="case:a", memory_type="note", payload={"n": 1})
        self.ledger.append(subject_ref="case:b", memory_type="note", payload={"n": 2})
        self.assertEqual(self.ledger.get(first["entry_id"])["payload"], {"n": 1})
        self.assertEqual(len(self.ledger.entries(subject_ref="case:a")), 1)
        self.assertIsNone(self.ledger.get(str(uuid.uuid4())))

    def test_correction_is_a_new_linked_record(self):
        original = self.ledger.append(subject_ref="case:a", memory_type="note", payload={"v": 1})
        correction = self.ledger.correct(
            entry_id=original["entry_id"], payload={"v": 2}, reason="source corrected"
        )
        self.assertEqual(correction["memory_type"], "correction")
        self.assertEqual(correction["payload"]["supersedes_entry_id"], original["entry_id"])
        self.assertEqual(self.ledger.get(original["entry_id"])["payload"], {"v": 1})
        self.assertTrue(self.ledger.verify()["valid"])

    def test_export_is_self_verifying_and_restart_safe(self):
        self.ledger.append(subject_ref="case:a", memory_type="note", payload={"v": 1})
        exported = self.ledger.export_json()
        parsed = json.loads(exported)
        self.assertEqual(parsed["schema"], "heavenzfire.memory-export.v1")
        reopened = MemoryLedger(self.path)
        self.assertEqual(reopened.verify()["entries"], 1)
        self.assertEqual(json.loads(reopened.export_json()), parsed)

    def test_memory_only_database_is_rejected_as_not_restart_safe(self):
        with self.assertRaises(ValueError):
            MemoryLedger(":memory:")


if __name__ == "__main__":
    unittest.main()
