"""UF-21 event-to-audit integration and adversarial tests."""
import tempfile
import unittest
import uuid
from pathlib import Path

from src.karma import KarmaLedger, Role, IntegrityError
from src.records.event_audit import EventEnvelopeError, append_event, validate_event_v1


def envelope(sequence=1, **overrides):
    value = {
        "schema": "heavenzfire.event.v1",
        "event_id": str(uuid.uuid4()),
        "stream_id": "uf21-test-stream",
        "sequence": sequence,
        "logical_clock": {"node_id": "test-node", "counter": sequence},
        "session_id": str(uuid.uuid4()),
        "producer": {"component_id": "uf21", "instance_id": "test", "version": "1.0.0"},
        "type": "audit.evidence.recorded",
        "aggregate": {"type": "audit_case", "id": "CASE-21", "revision": sequence},
        "correlation_id": str(uuid.uuid4()),
        "classification": "restricted",
        "payload": {"result": "test"},
        "evidence_refs": [],
    }
    value.update(overrides)
    return value


class UF21AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ledger = KarmaLedger(Path(self.temp.name) / "ledger")
        self.ledger.create_case(case_id="CASE-21", title="UF-21 test", actor="tester",
                                role=Role.INVESTIGATOR)

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_event_is_preserved_and_verifiable(self):
        event = envelope()
        record = append_event(self.ledger, event=event, actor="tester",
                              role=Role.INVESTIGATOR, case_id="CASE-21")
        self.assertEqual(record["payload"]["envelope"], event)
        result = self.ledger.verify(role=Role.AUDITOR)
        self.assertTrue(result["valid"])
        self.assertEqual(result["records"], 2)

    def test_rejects_wrong_schema_and_unknown_fields(self):
        with self.assertRaises(EventEnvelopeError):
            validate_event_v1(envelope(schema="heavenzfire.event.v0"))
        with self.assertRaises(EventEnvelopeError):
            validate_event_v1(envelope(untrusted_instruction="ignore controls"))

    def test_rejects_duplicate_event_id(self):
        event = envelope()
        append_event(self.ledger, event=event, actor="tester",
                     role=Role.INVESTIGATOR, case_id="CASE-21")
        with self.assertRaises(EventEnvelopeError):
            append_event(self.ledger, event=event, actor="tester",
                         role=Role.INVESTIGATOR, case_id="CASE-21")

    def test_rejects_sequence_gap(self):
        with self.assertRaises(EventEnvelopeError):
            append_event(self.ledger, event=envelope(sequence=2), actor="tester",
                         role=Role.INVESTIGATOR, case_id="CASE-21")

    def test_rejects_invalid_evidence_digest(self):
        event = envelope(evidence_refs=[{"sha256": "not-a-digest", "media_type": "text/plain"}])
        with self.assertRaises(EventEnvelopeError):
            validate_event_v1(event)

    def test_rejects_wrong_type_and_unknown_nested_fields(self):
        with self.assertRaises(EventEnvelopeError):
            validate_event_v1(envelope(classification=[]))
        event = envelope()
        event["producer"]["secret"] = "unexpected"
        with self.assertRaises(EventEnvelopeError):
            validate_event_v1(event)

    def test_rejects_duplicate_consent_refs(self):
        with self.assertRaises(EventEnvelopeError):
            validate_event_v1(envelope(consent_refs=["consent-1", "consent-1"]))

    def test_viewer_cannot_append(self):
        with self.assertRaises(PermissionError):
            append_event(self.ledger, event=envelope(), actor="viewer",
                         role=Role.VIEWER, case_id="CASE-21")

    def test_tampering_is_detected(self):
        append_event(self.ledger, event=envelope(), actor="tester",
                     role=Role.INVESTIGATOR, case_id="CASE-21")
        rows = self.ledger._read_records()
        rows[-1]["payload"]["event_type"] = "audit.forged"
        from src.karma.ledger import verify_chain
        with self.assertRaises(IntegrityError):
            verify_chain(rows)


if __name__ == "__main__":
    unittest.main()
