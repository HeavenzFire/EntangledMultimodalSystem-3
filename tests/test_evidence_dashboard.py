"""Evidence ledger tests included in the repository's standard pytest suite."""

import sqlite3
from typing import Any, Dict

from src.evidence_dashboard.ledger import (
    EvidenceLedger,
    EvidenceRecord,
    Verdict,
    evaluate,
)


def record(measured=10.0, **overrides):
    fields: Dict[str, Any] = dict(
        component_id="router",
        component_name="Router",
        metric="latency",
        claimed=10.0,
        measured=measured,
        unit="ms",
        tolerance=0.5,
        test_id="ci-test",
        environment="pytest",
        source="test-fixture",
        raw={"samples": [9.9, 10.1]},
    )
    fields.update(overrides)
    return EvidenceRecord(**fields)


def test_claimed_measured_tolerance_and_abstention():
    assert evaluate(record(10.5))[0] == Verdict.PASS
    assert evaluate(record(11.0))[0] == Verdict.FAIL
    assert evaluate(record(None))[0] == Verdict.ABSTAIN


def test_directional_metrics():
    assert evaluate(record(9.4, direction="higher"))[0] == Verdict.FAIL
    assert evaluate(record(10.4, direction="lower"))[0] == Verdict.PASS


def test_reject_nonfinite_values_and_negative_tolerance():
    try:
        EvidenceLedger._validate(record(float("nan")))
        assert False, "NaN must be rejected"
    except ValueError:
        pass
    try:
        EvidenceLedger._validate(record(10, tolerance=-1))
        assert False, "negative tolerance must be rejected"
    except ValueError:
        pass


def test_append_history_raw_payload_and_hash_chain(tmp_path):
    ledger = EvidenceLedger(tmp_path / "evidence.sqlite3")
    first = ledger.append(record(10))
    second = ledger.append(record(12))
    assert first["verdict"] == "PASS"
    assert second["verdict"] == "FAIL"
    assert ledger.components()[0]["observations"] == 2
    assert ledger.get_evidence(first["evidence_id"])["payload"]["raw"]["samples"] == [
        9.9,
        10.1,
    ]
    assert len(ledger.history("router")) == 2
    assert ledger.verify_chain()["valid"] is True


def test_append_only_and_tamper_detection(tmp_path):
    path = tmp_path / "evidence.sqlite3"
    ledger = EvidenceLedger(path)
    ledger.append(record())
    with sqlite3.connect(path) as db:
        try:
            db.execute("UPDATE evidence SET payload_json='{}' WHERE evidence_id=1")
            assert False, "append-only trigger should reject update"
        except sqlite3.IntegrityError:
            pass
        db.execute("DROP TRIGGER evidence_no_update")
        db.execute("UPDATE evidence SET payload_json='{}' WHERE evidence_id=1")
    assert ledger.verify_chain()["valid"] is False
    assert ledger.verify_chain()["broken_at"] == 1


def test_verdict_tampering_breaks_chain(tmp_path):
    path = tmp_path / "evidence.sqlite3"
    ledger = EvidenceLedger(path)
    ledger.append(record())
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("DROP TRIGGER verdict_no_update")
            db.execute("UPDATE verdicts SET verdict='FAIL' WHERE verdict_id=1")
    finally:
        db.close()
    assert ledger.verify_chain()["valid"] is False


def test_empty_ledger_is_valid(tmp_path):
    ledger = EvidenceLedger(tmp_path / "empty.sqlite3")
    assert ledger.components() == []
    assert ledger.verify_chain()["valid"] is True


def test_registry_includes_unmeasured_components_as_abstentions(tmp_path):
    ledger = EvidenceLedger(tmp_path / "registry.sqlite3")
    ledger.register_component("scheduler", "Task Scheduler")
    component = ledger.components()[0]
    assert component["component_id"] == "scheduler"
    assert component["observations"] == 0
    assert component["latest_verdict"] is None
