import json
import tempfile
import unittest
from pathlib import Path
from heavenzfire_memory_ledger import LedgerError, MemoryLedger, _digest
from heavenzfire_incremental_verify import verify_incremental

class IncrementalVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "events.jsonl"
        self.ledger = MemoryLedger(self.path)

    def append(self, event_id):
        return self.ledger.append(actor="test", event_type="test.recorded",
            payload={"value": event_id}, event_id=event_id,
            timestamp="2026-12-14T00:00:00Z")

    def test_first_scan_matches_reference(self):
        self.append("one"); self.append("two")
        result = verify_incremental(self.path)
        reference = self.ledger.verify()
        self.assertEqual(result["mode"], "full")
        self.assertEqual((result["events"], result["head"]), (reference["events"], reference["head"]))

    def test_unchanged_file_is_zero_byte_cache_hit(self):
        self.append("one"); verify_incremental(self.path)
        result = verify_incremental(self.path)
        self.assertEqual((result["mode"], result["bytes_rechecked"]), ("cached", 0))

    def test_append_verifies_only_suffix(self):
        self.append("one"); verify_incremental(self.path)
        old_size = self.path.stat().st_size
        self.append("two")
        result = verify_incremental(self.path)
        self.assertEqual(result["mode"], "incremental")
        self.assertEqual(result["bytes_rechecked"], self.path.stat().st_size - old_size)
        self.assertEqual(result["head"], self.ledger.verify()["head"])

    def test_force_full_bypasses_index(self):
        self.append("one"); verify_incremental(self.path)
        result = verify_incremental(self.path, force_full=True)
        self.assertEqual(result["mode"], "full")
        self.assertEqual(result["bytes_rechecked"], self.path.stat().st_size)

    def test_same_size_tamper_invalidates_index(self):
        self.append("one"); verify_incremental(self.path)
        raw = self.path.read_bytes()
        self.path.write_bytes(raw.replace(b'"value":"one"', b'"value":"two"'))
        with self.assertRaises(LedgerError):
            verify_incremental(self.path)

    def test_truncation_falls_back_to_full(self):
        self.append("one"); self.append("two"); verify_incremental(self.path)
        first = self.path.read_bytes().splitlines(keepends=True)[0]
        self.path.write_bytes(first)
        result = verify_incremental(self.path)
        self.assertEqual((result["mode"], result["events"]), ("full", 1))

    def test_duplicate_id_in_appended_suffix_is_rejected(self):
        first = self.append("same"); verify_incremental(self.path)
        duplicate = dict(first)
        duplicate["sequence"] = 2
        duplicate["prev_hash"] = first["hash"]
        duplicate["hash"] = _digest({k:v for k,v in duplicate.items() if k != "hash"})
        with open(self.path, "ab") as stream:
            stream.write(json.dumps(duplicate, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        with self.assertRaises(LedgerError):
            verify_incremental(self.path)

    def test_corrupt_suffix_is_rejected(self):
        self.append("one"); verify_incremental(self.path)
        with open(self.path, "ab") as stream:
            stream.write(b'{"broken":true}\n')
        with self.assertRaises(LedgerError):
            verify_incremental(self.path)

    def test_empty_ledger(self):
        result = verify_incremental(self.path)
        self.assertTrue(result["valid"])
        self.assertEqual(result["events"], 0)

    def test_corrupt_index_falls_back_to_full(self):
        self.append("one"); verify_incremental(self.path)
        index = self.path.with_name(self.path.name + ".verify-index.sqlite3")
        index.write_text("not-json", encoding="utf-8")
        result = verify_incremental(self.path)
        self.assertEqual((result["mode"], result["events"]), ("full", 1))

if __name__ == "__main__":
    unittest.main()
