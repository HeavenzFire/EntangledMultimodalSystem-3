"""Adversarial and behavioral tests for KarmaLedger; stdlib unittest only."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from karma_records import KarmaLedger, KarmaRecordError, SCHEMA


def sample(**overrides):
    value = {
        "actor_ref": "actor:worker-01",
        "subject_ref": "case:opaque-001",
        "action_type": "safeguard.reviewed",
        "outcome": "verified",
        "consent_basis": "authorized_duty",
        "evidence_refs": ["evidence:sha256-abc"],
        "related_event_ids": [],
    }
    value.update(overrides)
    return value


class KarmaLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = Path(self.temp.name) / "karma.sqlite3"
        self.ledger = KarmaLedger(self.database)

    def tearDown(self):
        self.temp.cleanup()

    def test_append_and_verify_chain(self):
        first = self.ledger.append(sample())
        second = self.ledger.append(sample(action_type="safeguard.corrected",
                                           outcome="corrected"))
        self.assertEqual(first["record_hash"], second["previous_hash"])
        self.assertEqual(self.ledger.verify()["checked"], 2)
        self.assertTrue(self.ledger.verify()["valid"])

    def test_event_contract_and_minimization(self):
        event = self.ledger.append(sample())
        self.assertEqual(event["schema"], SCHEMA)
        self.assertEqual(event["event_type"], "karma.recorded")
        self.assertEqual(set(event["payload"]), {
            "actor_ref", "subject_ref", "action_type", "outcome",
            "consent_basis", "evidence_refs", "related_event_ids"
        })
        self.assertNotIn("narrative", event["payload"])

    def test_rejects_free_text_and_unknown_fields(self):
        with self.assertRaises(KarmaRecordError):
            self.ledger.append(sample(notes="private child information"))
        with self.assertRaises(KarmaRecordError):
            self.ledger.append(sample(subject_ref="A Person <person@example.com>"))

    def test_rejects_unsupported_or_malformed_values(self):
        for outcome in ("guilty", [], {}):
            with self.subTest(outcome=outcome), self.assertRaises(KarmaRecordError):
                self.ledger.append(sample(outcome=outcome))
        for consent in ("unknown", [], {}):
            with self.subTest(consent=consent), self.assertRaises(KarmaRecordError):
                self.ledger.append(sample(consent_basis=consent))
        record = sample()
        del record["consent_basis"]
        with self.assertRaises(KarmaRecordError):
            self.ledger.append(record)

    def test_pending_acknowledgement_does_not_change_chain(self):
        event = self.ledger.append(sample())
        self.assertEqual(len(self.ledger.pending_events()), 1)
        self.assertEqual(self.ledger.acknowledge([event["event_id"]]), 1)
        self.assertEqual(self.ledger.pending_events(), [])
        self.assertTrue(self.ledger.verify()["valid"])

    def test_export_is_json_lines(self):
        self.ledger.append(sample())
        lines = self.ledger.export_jsonl().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["schema"], SCHEMA)

    def test_hash_detects_out_of_band_content_tampering(self):
        event = self.ledger.append(sample())
        # Drop the immutability trigger to model a privileged/offline DB attacker.
        with self.ledger._session() as connection:
            connection.execute("DROP TRIGGER karma_events_immutable")
            altered = json.loads(connection.execute(
                "SELECT event_json FROM karma_events WHERE event_id = ?",
                (event["event_id"],)
            ).fetchone()["event_json"])
            altered["payload"]["outcome"] = "resolved"
            connection.execute(
                "UPDATE karma_events SET event_json = ? WHERE event_id = ?",
                (json.dumps(altered), event["event_id"])
            )
        result = self.ledger.verify()
        self.assertFalse(result["valid"])
        self.assertEqual(result["error"], "digest_mismatch")

    def test_database_rejects_event_mutation_and_deletion(self):
        event = self.ledger.append(sample())
        with self.ledger._session() as connection:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE karma_events SET event_json = '{}' WHERE event_id = ?",
                    (event["event_id"],)
                )
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "DELETE FROM karma_events WHERE event_id = ?", (event["event_id"],)
                )

    def test_link_tampering_is_detected(self):
        self.ledger.append(sample())
        self.ledger.append(sample(action_type="safeguard.checked"))
        with self.ledger._session() as connection:
            connection.execute("DROP TRIGGER karma_events_immutable")
            connection.execute(
                "UPDATE karma_events SET previous_hash = ? WHERE sequence = 2",
                ("f" * 64,)
            )
        self.assertEqual(self.ledger.verify()["error"], "index_link_mismatch")

    def test_invalid_sync_limits_and_ids(self):
        with self.assertRaises(KarmaRecordError):
            self.ledger.pending_events(0)
        with self.assertRaises(KarmaRecordError):
            self.ledger.acknowledge(["not-a-uuid"])

    def test_reopen_persists_offline_records(self):
        event = self.ledger.append(sample())
        reopened = KarmaLedger(self.database)
        self.assertEqual(reopened.pending_events()[0]["event_id"], event["event_id"])
        self.assertTrue(reopened.verify()["valid"])


if __name__ == "__main__":
    unittest.main()
