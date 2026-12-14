import json
from decimal import Decimal

import pytest

from heavenzfire_fund_ledger import FundReallocationLedger, LedgerError, SCHEMA


def setup_ledger(tmp_path):
    ledger = FundReallocationLedger(tmp_path / "funds.jsonl")
    event = ledger.propose(actor_id="caseworker-1", source="restricted_pool",
                           destination="family_shelter", amount="1250.00",
                           currency="USD", purpose="Emergency family accommodation",
                           allocation_id="alloc-001")
    return ledger, event


def test_proposal_and_chain_verify(tmp_path):
    ledger, event = setup_ledger(tmp_path)
    assert event["schema"] == SCHEMA
    assert ledger.verify()["valid"] is True
    assert ledger.verify()["event_count"] == 1
    assert ledger.allocation_summary("alloc-001")["status"] == "pending"


def test_rejects_self_approval_and_unapproved_disbursement(tmp_path):
    ledger, _ = setup_ledger(tmp_path)
    with pytest.raises(LedgerError, match="proposer cannot approve"):
        ledger.decide(allocation_id="alloc-001", actor_id="caseworker-1",
                      role="finance_reviewer", decision="approve", rationale="same person")
    with pytest.raises(LedgerError, match="approval is required"):
        ledger.record_disbursement(allocation_id="alloc-001", actor_id="treasurer-2",
                                   evidence_ref="receipt:123")


def test_approval_requires_independent_recorder_and_disbursement_evidence(tmp_path):
    ledger, _ = setup_ledger(tmp_path)
    ledger.decide(allocation_id="alloc-001", actor_id="trustee-2",
                  role="independent_trustee", decision="approve", rationale="verified need")
    with pytest.raises(LedgerError, match="independent"):
        ledger.record_disbursement(allocation_id="alloc-001", actor_id="trustee-2",
                                   evidence_ref="receipt:123")
    event = ledger.record_disbursement(allocation_id="alloc-001", actor_id="auditor-3",
                                       evidence_ref="receipt:123")
    assert event["event_type"] == "disbursement.evidenced"
    assert "no funds were moved" in event["payload"]["note"]
    assert ledger.allocation_summary("alloc-001")["status"] == "evidenced"


def test_rejects_duplicate_allocation_and_wrong_amount(tmp_path):
    ledger, _ = setup_ledger(tmp_path)
    with pytest.raises(LedgerError, match="already exists"):
        ledger.propose(actor_id="x", source="a", destination="b", amount=1,
                       currency="USD", purpose="duplicate", allocation_id="alloc-001")
    ledger.decide(allocation_id="alloc-001", actor_id="trustee",
                  role="independent_trustee", decision="approve", rationale="ok")
    with pytest.raises(LedgerError, match="equal"):
        ledger.record_disbursement(allocation_id="alloc-001", actor_id="auditor",
                                   evidence_ref="receipt:1", amount="1249.99")


def test_reversal_is_append_only_and_requires_independent_evidence(tmp_path):
    ledger, _ = setup_ledger(tmp_path)
    ledger.decide(allocation_id="alloc-001", actor_id="trustee",
                  role="independent_trustee", decision="approve", rationale="ok")
    ledger.record_disbursement(allocation_id="alloc-001", actor_id="auditor",
                               evidence_ref="receipt:1")
    ledger.reverse_disbursement(allocation_id="alloc-001", actor_id="reviewer",
                                reason="payment returned", evidence_ref="bank-record:2")
    assert ledger.allocation_summary("alloc-001")["status"] == "reversed"
    assert [e["event_type"] for e in ledger.events()] == [
        "allocation.proposed", "allocation.decision",
        "disbursement.evidenced", "disbursement.reversed"
    ]
    assert ledger.verify()["event_count"] == 4


def test_tampering_is_detected(tmp_path):
    ledger, _ = setup_ledger(tmp_path)
    data = json.loads(ledger.path.read_text(encoding="utf-8"))
    data["payload"]["amount"] = "999999.00"
    ledger.path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    with pytest.raises(LedgerError, match="hash mismatch"):
        ledger.verify()


@pytest.mark.parametrize("amount", ["0", "-1", "NaN", "Infinity", "1.001", "bad"])
def test_invalid_money_is_rejected(tmp_path, amount):
    ledger = FundReallocationLedger(tmp_path / "funds.jsonl")
    with pytest.raises(LedgerError):
        ledger.propose(actor_id="a", source="x", destination="y", amount=amount,
                       currency="USD", purpose="test")


def test_currency_and_source_validation(tmp_path):
    ledger = FundReallocationLedger(tmp_path / "funds.jsonl")
    with pytest.raises(LedgerError, match="currency"):
        ledger.propose(actor_id="a", source="x", destination="y", amount="1",
                       currency="XYZ", purpose="test")
    with pytest.raises(LedgerError, match="distinct"):
        ledger.propose(actor_id="a", source="x", destination="x", amount="1",
                       currency="USD", purpose="test")
