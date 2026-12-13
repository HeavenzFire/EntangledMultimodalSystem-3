import json
import tempfile
import unittest
from pathlib import Path

from src.archive import ArchiveStore, AuthorizationError, ValidationError


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.archive = ArchiveStore(Path(self.temp.name) / "archive.sqlite3")

    def tearDown(self):
        self.archive.close()
        self.temp.cleanup()

    def record(self, **kwargs):
        return self.archive.create_record(
            title="Remembered life", body="A community history.", actor="archivist:test", **kwargs
        )

    def test_unknown_consent_is_private_by_default(self):
        rid = self.record()
        with self.assertRaises(AuthorizationError):
            self.archive.get_record(rid, role="reader")
        self.assertEqual([], self.archive.search("community", role="reader"))
        self.assertEqual(1, len(self.archive.search("community", role="archivist")))

    def test_public_requires_explicit_consent(self):
        with self.assertRaises(ValidationError):
            self.record(publication_scope="public")
        rid = self.record(consent_state="granted", publication_scope="public")
        self.assertEqual(rid, self.archive.search("community", role="reader")[0]["id"])

    def test_documented_history_requires_same_record_source(self):
        rid = self.record()
        with self.assertRaises(ValidationError):
            self.archive.add_claim(rid, statement="A date", evidence_class="documented_history", actor="a")
        sid = self.archive.add_source(rid, source_type="archive", citation="Box 4/folder 2", actor="a")
        self.assertTrue(self.archive.add_claim(
            rid, statement="Corroborated date", evidence_class="documented_history",
            source_id=sid, actor="a"))

    def test_evidence_classes_are_distinct(self):
        rid = self.record()
        classes = {"first_person_testimony", "interpretation", "mythology", "unknown", "contested"}
        for kind in classes:
            self.archive.add_claim(rid, statement=kind, evidence_class=kind, actor="a")
        result = self.archive.get_record(rid, role="archivist")
        self.assertEqual(classes, {c["evidence_class"] for c in result["claims"]})

    def test_correction_requires_independent_review_and_preserves_revision(self):
        rid = self.record()
        cid = self.archive.submit_correction(
            rid, rationale="Verified spelling", submitted_by="archivist:one",
            proposed_title="Remembered life, corrected")
        with self.assertRaises(AuthorizationError):
            self.archive.review_correction(cid, decision="accepted", reviewer="archivist:one", review_note="self")
        self.archive.review_correction(cid, decision="accepted", reviewer="reviewer:two", review_note="checked")
        current = self.archive.get_record(rid, role="archivist")
        self.assertEqual(("Remembered life, corrected", 2), (current["title"], current["version"]))
        revision = self.archive._db.execute(
            "SELECT title,version FROM revisions WHERE record_id=?", (rid,)).fetchone()
        self.assertEqual(("Remembered life", 1), tuple(revision))

    def test_rejected_correction_does_not_change_record(self):
        rid = self.record()
        cid = self.archive.submit_correction(
            rid, rationale="Unsupported", submitted_by="one", proposed_body="Replacement")
        self.archive.review_correction(cid, decision="rejected", reviewer="two", review_note="no source")
        self.assertEqual("A community history.", self.archive.get_record(rid, role="archivist")["body"])

    def test_withdrawal_purges_active_content(self):
        rid = self.record(consent_state="granted")
        sid = self.archive.add_source(rid, source_type="interview", citation="Private transcript", actor="a")
        self.archive.add_claim(rid, statement="distinctive testimony", evidence_class="first_person_testimony", actor="a")
        self.archive.withdraw_consent(rid, actor="reviewer:two", authority_note="Contributor withdrew")
        with self.assertRaises(ValidationError):
            self.archive.get_record(rid, role="archivist")
        self.assertEqual([], self.archive.search("distinctive testimony", role="archivist"))
        tombstone = self.archive._db.execute(
            "SELECT title,body,consent_state,withdrawn FROM records WHERE id=?", (rid,)).fetchone()
        self.assertEqual(("[WITHDRAWN]", "", "withdrawn", 1), tuple(tombstone))
        self.assertEqual(0, self.archive._db.execute(
            "SELECT COUNT(*) FROM sources WHERE id=?", (sid,)).fetchone()[0])

    def test_event_chain_detects_mutation(self):
        self.record()
        self.assertTrue(self.archive.verify_event_chain()["valid"])
        self.archive._db.execute("UPDATE events SET action='tampered' WHERE sequence=1")
        self.assertFalse(self.archive.verify_event_chain()["valid"])

    def test_export_contains_provenance_and_is_json(self):
        rid = self.record(consent_state="granted")
        self.archive.add_source(rid, source_type="document", citation="Collection A/item 3", actor="a")
        data = json.loads(self.archive.export_record(rid, role="archivist"))
        self.assertEqual("Collection A/item 3", data["sources"][0]["citation"])

    def test_reader_cannot_change_consent_or_add_sources(self):
        rid = self.record()
        with self.assertRaises(AuthorizationError):
            self.archive.set_consent(rid, consent_state="granted", publication_scope="public",
                                     actor="reader", authority_note="no", role="reader")
        with self.assertRaises(AuthorizationError):
            self.archive.add_source(rid, source_type="web", citation="x", actor="reader", role="reader")

    def test_denied_consent_purges_content_and_cannot_be_reopened(self):
        rid = self.record()
        sid = self.archive.add_source(rid, source_type="interview", citation="Private source", actor="a")
        self.archive.add_claim(rid, statement="private testimony", evidence_class="first_person_testimony", actor="a")
        self.archive.set_consent(rid, consent_state="denied", publication_scope="private",
                                 actor="reviewer:two", authority_note="Consent declined")
        with self.assertRaises(ValidationError):
            self.archive.get_record(rid, role="archivist")
        self.assertEqual(0, self.archive._db.execute(
            "SELECT COUNT(*) FROM sources WHERE id=?", (sid,)).fetchone()[0])
        tombstone = self.archive._db.execute(
            "SELECT title,body,consent_state,withdrawn FROM records WHERE id=?", (rid,)).fetchone()
        self.assertEqual(("[CONSENT DENIED]", "", "denied", 1), tuple(tombstone))
        with self.assertRaises(ValidationError):
            self.archive.set_consent(rid, consent_state="granted", publication_scope="public",
                                     actor="reviewer:two", authority_note="Attempted reopen")

    def test_sources_cannot_be_attached_across_records(self):
        first, second = self.record(), self.record()
        source = self.archive.add_source(first, source_type="document", citation="Source A", actor="a")
        with self.assertRaises(ValidationError):
            self.archive.add_claim(second, statement="Cross-linked claim",
                                   evidence_class="documented_history", source_id=source, actor="a")

    def test_search_treats_sql_injection_text_as_literal(self):
        self.record(consent_state="granted", publication_scope="public")
        self.assertEqual([], self.archive.search("' OR 1=1 --", role="reader"))

    def test_failed_create_rolls_back_record_and_event(self):
        with self.assertRaises(ValidationError):
            self.archive.create_record(title="Must rollback", body="No actor", actor="")
        self.assertEqual([], self.archive.search("Must rollback", role="archivist"))
        self.assertEqual(0, self.archive.verify_event_chain()["events_checked"])

    def test_consent_authority_note_is_not_written_to_audit_metadata(self):
        rid = self.record()
        self.archive.set_consent(rid, consent_state="pending", publication_scope="private",
                                 actor="reviewer", authority_note="SENSITIVE AUTHORITY DETAIL")
        metadata = self.archive._db.execute(
            "SELECT metadata FROM events ORDER BY sequence DESC LIMIT 1").fetchone()[0]
        self.assertNotIn("SENSITIVE AUTHORITY DETAIL", metadata)

    def test_public_view_redacts_internal_source_metadata(self):
        rid = self.record(consent_state="granted", publication_scope="public")
        self.archive.add_source(rid, source_type="oral-history", citation="Public collection reference",
                                creator="Private custodian", access_note="Restricted reading-room location",
                                actor="archivist")
        public = self.archive.get_record(rid, role="reader")
        self.assertEqual("Public collection reference", public["sources"][0]["citation"])
        self.assertNotIn("creator", public["sources"][0])
        self.assertNotIn("access_note", public["sources"][0])
        private = self.archive.get_record(rid, role="archivist")
        self.assertEqual("Private custodian", private["sources"][0]["creator"])

    def test_consistent_backup_reopens_with_records_and_valid_chain(self):
        rid = self.record(consent_state="granted", publication_scope="public")
        backup = Path(self.temp.name) / "snapshots" / "archive-copy.sqlite3"
        self.archive.backup_to(backup)
        restored = ArchiveStore(backup)
        try:
            self.assertEqual(rid, restored.get_record(rid, role="reader")["id"])
            self.assertTrue(restored.integrity_check()["valid"])
        finally:
            restored.close()

    def test_backup_refuses_to_overwrite_existing_file(self):
        backup = Path(self.temp.name) / "archive-copy.sqlite3"
        self.archive.backup_to(backup)
        with self.assertRaises(ValidationError):
            self.archive.backup_to(backup)

    def test_integrity_check_reports_valid_fresh_database(self):
        self.assertTrue(self.archive.integrity_check()["valid"])

    def test_search_limit_is_bounded(self):
        with self.assertRaises(ValidationError):
            self.archive.search("x", role="archivist", limit=1000)


if __name__ == "__main__":
    unittest.main()
