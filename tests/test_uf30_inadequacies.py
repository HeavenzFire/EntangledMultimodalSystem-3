"""Structural regression tests for the UF-30 evidence register.

These tests validate the integrity and conservative status semantics of the
register; they do not claim that the product controls described in it exist.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "docs" / "uf30_inadequacies.json"
REPORT = ROOT / "docs" / "UF-30_INADEQUACIES.md"


class UF30RegisterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(REGISTER.read_text(encoding="utf-8"))

    def test_required_artifacts_exist(self):
        self.assertTrue(REGISTER.is_file())
        self.assertTrue(REPORT.is_file())

    def test_register_identity_and_schema(self):
        self.assertEqual(self.data["schema"], "heavenzfire.uf30.inadequacies.v1")
        self.assertEqual(self.data["repository"], "HeavenzFire/EntangledMultimodalSystem-3")
        self.assertEqual(self.data["branch"], "feat/uf-30-inadequacies-20261214")
        self.assertEqual(self.data["status"], "OPEN")

    def test_findings_are_unique_and_complete(self):
        findings = self.data["findings"]
        ids = [item["id"] for item in findings]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(findings), 20)
        for item in findings:
            with self.subTest(finding=item["id"]):
                self.assertIn(item["priority"], {"P0", "P1", "P2"})
                self.assertEqual(item["status"], "OPEN")
                self.assertTrue(item["area"])
                self.assertTrue(item["inadequacy"])
                self.assertGreaterEqual(len(item["acceptance_criteria"]), 3)
                self.assertTrue(item["owner_role"])
                self.assertIn("independent reviewer", item["closure_requires"])

    def test_safety_privacy_and_ledger_blockers_are_present(self):
        by_id = {item["id"]: item for item in self.data["findings"]}
        for finding_id in (
            "UF30-001", "UF30-002", "UF30-003", "UF30-004",
            "UF30-005", "UF30-006", "UF30-007"
        ):
            self.assertIn(finding_id, by_id)
            self.assertEqual(by_id[finding_id]["priority"], "P0")

    def test_no_finding_is_closed_without_evidence(self):
        for item in self.data["findings"]:
            self.assertNotEqual(item["status"], "CLOSED")
            self.assertIn("Reproducible artifact", item["closure_requires"])

    def test_report_mentions_release_gates_and_event_contract(self):
        report = REPORT.read_text(encoding="utf-8")
        for phrase in (
            "heavenzfire.event.v1", "Mini-worker review protocol",
            "Release gates", "NOT RELEASE-READY", "P0"
        ):
            self.assertIn(phrase, report)


if __name__ == "__main__":
    unittest.main()
