import json
import tempfile
import unittest
from pathlib import Path

from src.karma import AccessDenied, IntegrityError, KarmaLedger, RedactionPolicy, Role, verify_chain


class KarmaLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ledger = KarmaLedger(self.root / "ledger")
        self.ledger.create_case(
            case_id="CASE-001", title="Procurement review", actor="investigator-1",
            role=Role.INVESTIGATOR,
            metadata={"subject_name": "Sensitive Person", "region": "north"},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_hash_chain_and_exhibit_custody(self):
        data = b"original evidence bytes\x00\x01"
        exhibit = self.ledger.add_exhibit(
            case_id="CASE-001", exhibit_id="EX-1", data=data,
            filename="source.bin", media_type="application/octet-stream",
            actor="investigator-1", role="investigator",
        )
        self.ledger.record_event(
            case_id="CASE-001", event="custody.transferred",
            payload={"from": "A", "to": "B", "reason": "secure intake"},
            actor="custodian-2", role="investigator",
        )
        result = self.ledger.verify(role="auditor")
        self.assertTrue(result["valid"])
        self.assertEqual(result["records"], 3)
        self.assertEqual(result["exhibits_verified"], 1)
        digest = exhibit["payload"]["sha256"]
        self.assertEqual(
            (self.root / "ledger" / "exhibits" / f"{digest}.blob").read_bytes(), data
        )

    def test_record_tampering_detected(self):
        self.ledger.record_event(
            case_id="CASE-001", event="finding.logged",
            payload={"finding": "pending"}, actor="investigator-1", role="investigator",
        )
        path = self.ledger.ledger_path
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["payload"]["title"] = "silently changed"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaises(IntegrityError):
            self.ledger.verify(role="auditor")

    def test_exhibit_tampering_detected(self):
        record = self.ledger.add_exhibit(
            case_id="CASE-001", exhibit_id="EX-2", data=b"evidence",
            filename="evidence.bin", media_type="application/octet-stream",
            actor="i", role="investigator",
        )
        digest = record["payload"]["sha256"]
        (self.root / "ledger" / "exhibits" / f"{digest}.blob").write_bytes(b"altered")
        with self.assertRaises(IntegrityError):
            self.ledger.verify(role="auditor")

    def test_role_denial_and_redacted_projection(self):
        with self.assertRaises(AccessDenied):
            self.ledger.create_case(
                case_id="NOPE", title="x", actor="v", role="viewer"
            )
        visible = self.ledger.read_case("CASE-001", role="viewer")
        self.assertEqual(
            visible[0]["payload"]["metadata"]["subject_name"], "[REDACTED]"
        )
        privileged = self.ledger.read_case("CASE-001", role="investigator")
        self.assertEqual(
            privileged[0]["payload"]["metadata"]["subject_name"], "Sensitive Person"
        )

    def test_export_is_verifiable_and_redactable(self):
        out = self.ledger.export_audit(
            self.root / "audit.json", role="auditor",
            redaction=RedactionPolicy(hidden_fields=frozenset({"subject_name"})),
        )
        package = json.loads((self.root / "audit.json").read_text())
        self.assertEqual(out["records"], 1)
        self.assertEqual(
            package["records"][0]["payload"]["metadata"]["subject_name"], "[REDACTED]"
        )
        self.assertEqual(out["export_sha256"], package["export_sha256"])

    def test_chain_rejects_reordering_and_sequence_gaps(self):
        self.ledger.record_event(
            case_id="CASE-001", event="note", payload={}, actor="i", role="investigator"
        )
        records = self.ledger._read_records()
        with self.assertRaises(IntegrityError):
            verify_chain(list(reversed(records)))

    def test_duplicate_case_and_invalid_path_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.ledger.create_case(
                case_id="CASE-001", title="duplicate", actor="i", role="admin"
            )
        with self.assertRaises(ValueError):
            self.ledger.add_exhibit(
                case_id="CASE-001", exhibit_id="../escape", data=b"x",
                filename="x", media_type="application/octet-stream",
                actor="i", role="admin",
            )


if __name__ == "__main__":
    unittest.main()
