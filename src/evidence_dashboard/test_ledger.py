"""Contract and adversarial tests for the evidence ledger."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

from .ledger import EvidenceLedger, EvidenceRecord, Verdict, evaluate


def sample(measured: Optional[float] = 10.0, **extra: Any) -> EvidenceRecord:
    values: Dict[str, Any] = {
        "component_id": "router",
        "component_name": "Router",
        "metric": "latency",
        "claimed": 10.0,
        "measured": measured,
        "unit": "ms",
        "tolerance": 0.5,
        "test_id": "test-17",
        "environment": "python-unittest",
        "source": "local://test",
        "raw": {"samples": [9.9, 10.1]},
    }
    values.update(extra)
    return EvidenceRecord(**values)


class EvaluationTests(unittest.TestCase):
    def test_tolerance_boundary_passes(self) -> None:
        self.assertEqual(evaluate(sample(10.5))[0], Verdict.PASS)

    def test_outside_tolerance_fails(self) -> None:
        verdict, delta, _ = evaluate(sample(11.0))
        self.assertEqual(verdict, Verdict.FAIL)
        self.assertEqual(delta, 1.0)

    def test_missing_measurement_abstains(self) -> None:
        self.assertEqual(evaluate(sample(None))[0], Verdict.ABSTAIN)

    def test_directional_comparisons(self) -> None:
        self.assertEqual(evaluate(sample(9.4, direction="higher"))[0], Verdict.FAIL)
        self.assertEqual(evaluate(sample(10.4, direction="lower"))[0], Verdict.PASS)

    def test_reject_nonfinite_and_negative_tolerance(self) -> None:
        with self.assertRaises(ValueError):
            EvidenceLedger._validate(sample(float("nan")))
        with self.assertRaises(ValueError):
            EvidenceLedger._validate(sample(1, tolerance=-1))


class LedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "evidence.sqlite3"
        self.ledger = EvidenceLedger(self.path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_history_and_raw_payload(self) -> None:
        first = self.ledger.append(sample(10))
        second = self.ledger.append(sample(12))
        self.assertEqual(first["verdict"], "PASS")
        self.assertEqual(second["verdict"], "FAIL")
        self.assertEqual(self.ledger.components()[0]["observations"], 2)
        raw = self.ledger.get_evidence(first["evidence_id"])["payload"]["raw"]
        self.assertEqual(raw["samples"], [9.9, 10.1])
        self.assertEqual(len(self.ledger.history("router")), 2)

    def test_hash_chain_detects_tampering(self) -> None:
        self.ledger.append(sample())
        self.assertTrue(self.ledger.verify_chain()["valid"])

        db = sqlite3.connect(self.path)
        try:
            with db:
                db.execute("DROP TRIGGER evidence_no_update")
                db.execute("UPDATE evidence SET payload_json='{}' WHERE evidence_id=1")
        finally:
            db.close()

        result = self.ledger.verify_chain()
        self.assertFalse(result["valid"])
        self.assertEqual(result["broken_at"], 1)

    def test_append_only_triggers(self) -> None:
        self.ledger.append(sample())
        db = sqlite3.connect(self.path)
        try:
            with db:
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute(
                        "UPDATE evidence SET payload_json='{}' " "WHERE evidence_id=1"
                    )
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute("DELETE FROM verdicts WHERE verdict_id=1")
        finally:
            db.close()

    def test_hash_chain_detects_verdict_tampering(self) -> None:
        self.ledger.append(sample())
        db = sqlite3.connect(self.path)
        try:
            with db:
                db.execute("DROP TRIGGER verdict_no_update")
                db.execute(
                    "UPDATE verdicts SET verdict='FAIL', discrepancy=999 "
                    "WHERE verdict_id=1"
                )
        finally:
            db.close()

        result = self.ledger.verify_chain()
        self.assertFalse(result["valid"])
        self.assertEqual(result["broken_at"], 1)

    def test_invalid_input_is_not_persisted(self) -> None:
        with self.assertRaises(ValueError):
            self.ledger.append(sample(float("inf")))
        self.assertEqual(self.ledger.verify_chain()["checked"], 0)

    def test_empty_ledger_is_valid(self) -> None:
        self.assertEqual(self.ledger.components(), [])
        self.assertTrue(self.ledger.verify_chain()["valid"])

    def test_registered_component_without_measurements(self) -> None:
        self.ledger.register_component("scheduler", "Task Scheduler")
        component = self.ledger.components()[0]
        self.assertEqual(component["component_id"], "scheduler")
        self.assertEqual(component["observations"], 0)
        self.assertIsNone(component["latest_verdict"])


if __name__ == "__main__":
    unittest.main()
