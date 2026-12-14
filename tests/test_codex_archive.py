import json
import unittest

from src.quantum.cosmic.codex_archive import (
    ArchiveValidationError, CodexArchive, CodexRecord, EVENT_TYPE,
)


class CodexArchiveTests(unittest.TestCase):
    def make_record(self, record_id="r1", previous_hash=None, payload=None):
        return CodexRecord.create(
            record_id=record_id,
            kind="codex.entry.created",
            source="unit-test",
            payload=payload or {"title": "Safety principles", "tags": ["care", "privacy"]},
            previous_hash=previous_hash,
            created_at="2026-12-14T00:00:00Z",
        )

    def test_record_contract_and_hash(self):
        record = self.make_record()
        self.assertEqual(record.event_type, EVENT_TYPE)
        self.assertEqual(record.schema_version, 1)
        self.assertTrue(record.verify())
        self.assertEqual(len(record.record_hash), 64)

    def test_append_and_chain_verification(self):
        archive = CodexArchive()
        first = self.make_record()
        archive.append(first)
        second = self.make_record("r2", first.record_hash)
        archive.append(second)
        self.assertTrue(archive.verify())
        self.assertEqual(len(archive.records), 2)
        self.assertEqual(archive.head_hash, second.record_hash)

    def test_rejects_broken_link(self):
        archive = CodexArchive()
        archive.append(self.make_record())
        with self.assertRaises(ArchiveValidationError):
            archive.append(self.make_record("r2", "0" * 64))

    def test_rejects_duplicate_id(self):
        archive = CodexArchive()
        first = self.make_record()
        archive.append(first)
        with self.assertRaises(ArchiveValidationError):
            archive.append(self.make_record("r1", first.record_hash))

    def test_rejects_credential_fields(self):
        with self.assertRaises(ArchiveValidationError):
            self.make_record(payload={"api_key": "do-not-store"})

    def test_rejects_naive_timestamp(self):
        with self.assertRaises(ArchiveValidationError):
            self.make_record()
            CodexRecord.create(record_id="bad", kind="x", source="test", payload={}, created_at="2026-12-14T00:00:00")

    def test_mutated_payload_fails_integrity_check(self):
        record = self.make_record()
        record.payload["title"] = "tampered"
        self.assertFalse(record.verify())

    def test_jsonl_export_is_canonical_and_verifiable(self):
        archive = CodexArchive()
        archive.append(self.make_record())
        exported = archive.export_jsonl()
        decoded = json.loads(exported)
        self.assertEqual(decoded["record_hash"], archive.records[0].record_hash)
        self.assertTrue(exported.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
