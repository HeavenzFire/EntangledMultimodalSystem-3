from datetime import datetime, timedelta, timezone
import json

import pytest

from pediatric_shield import ConsentGrant, Decision, HashChainLedger, PediatricShield, SafetyRequest

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
PURPOSE = "family_safety_resources"


def consent(**overrides):
    values = {
        "purpose": PURPOSE, "guardian_verified": True,
        "granted_at": NOW - timedelta(minutes=5),
        "expires_at": NOW + timedelta(hours=1), "revoked": False,
        "child_assent_required": True, "child_assent": True,
    }
    values.update(overrides)
    return ConsentGrant(**values)


def request(**overrides):
    values = {
        "purpose": PURPOSE, "action": "display_public_safety_resources",
        "data_categories": ("policy_code",), "consent": consent(),
        "human_reviewed": True, "requires_human_review": True,
    }
    values.update(overrides)
    return SafetyRequest(**values)


def test_allows_only_minimal_consented_human_reviewed_support(tmp_path):
    ledger = HashChainLedger(tmp_path / "events.jsonl")
    result = PediatricShield(ledger.append).evaluate(request(), NOW)
    assert result.decision is Decision.ALLOW
    assert ledger.verify()


@pytest.mark.parametrize("grant,reason", [
    (None, "DENY_MISSING_CONSENT"),
    (consent(guardian_verified=False), "DENY_INVALID_CONSENT"),
    (consent(revoked=True), "DENY_REVOKED_CONSENT"),
    (consent(expires_at=NOW), "DENY_EXPIRED_CONSENT"),
    (consent(purpose="unrelated"), "DENY_INVALID_CONSENT"),
    (consent(child_assent=False), "DENY_CHILD_ASSENT_REQUIRED"),
])
def test_denies_invalid_or_missing_consent(grant, reason):
    events = []
    result = PediatricShield(events.append).evaluate(request(consent=grant), NOW)
    assert result.decision is Decision.DENY
    assert result.reason_code == reason


def test_denies_unapproved_data_categories():
    result = PediatricShield(lambda event: None).evaluate(
        request(data_categories=("policy_code", "child_name")), NOW
    )
    assert result.decision is Decision.DENY
    assert result.reason_code == "DENY_UNAPPROVED_DATA"


def test_denies_unsupported_surveillance_action():
    result = PediatricShield(lambda event: None).evaluate(
        request(action="continuous_location_tracking"), NOW
    )
    assert result.decision is Decision.DENY
    assert result.reason_code == "DENY_UNSUPPORTED_ACTION"


def test_escalates_when_human_review_is_missing():
    result = PediatricShield(lambda event: None).evaluate(
        request(human_reviewed=False), NOW
    )
    assert result.decision is Decision.ESCALATE
    assert result.reason_code == "DENY_HUMAN_REVIEW_REQUIRED"


def test_ledger_failure_fails_closed():
    def broken_sink(event):
        raise OSError("unavailable")
    result = PediatricShield(broken_sink).evaluate(request(), NOW)
    assert result.decision is Decision.DENY
    assert result.reason_code == "DENY_LEDGER_UNAVAILABLE"


def test_no_sink_fails_closed():
    result = PediatricShield(None).evaluate(request(), NOW)
    assert result.decision is Decision.DENY
    assert result.reason_code == "DENY_LEDGER_UNAVAILABLE"


def test_audit_event_contains_no_subject_or_free_text(tmp_path):
    path = tmp_path / "events.jsonl"
    ledger = HashChainLedger(path)
    PediatricShield(ledger.append).evaluate(request(), NOW)
    event = json.loads(path.read_text(encoding="utf-8"))["event"]
    assert event["schema"] == "heavenzfire.event.v1"
    assert set(event["payload"]) == {"decision", "reason_code", "policy_version"}
    serialized = json.dumps(event)
    for forbidden in ("child_name", "guardian_name", "address", "phone", "narrative", "location"):
        assert forbidden not in serialized


def test_hash_chain_detects_tampering(tmp_path):
    path = tmp_path / "events.jsonl"
    ledger = HashChainLedger(path)
    PediatricShield(ledger.append).evaluate(request(), NOW)
    assert ledger.verify()
    content = path.read_text(encoding="utf-8").replace(
        "ALLOW_MINIMAL_SUPPORT", "DENY_MISSING_CONSENT"
    )
    path.write_text(content, encoding="utf-8")
    assert not ledger.verify()


def test_ledger_rejects_extra_sensitive_payload_fields(tmp_path):
    ledger = HashChainLedger(tmp_path / "events.jsonl")
    event = {
        "schema": "heavenzfire.event.v1",
        "event_id": "00000000-0000-0000-0000-000000000001",
        "occurred_at": "2026-12-14T12:00:00Z",
        "source": "pediatric-shield",
        "event_type": "pediatric.shield.decision",
        "payload": {
            "decision": "ALLOW", "reason_code": "ALLOW_MINIMAL_SUPPORT",
            "policy_version": "uf-23.1", "child_name": "must-not-be-recorded",
        },
    }
    with pytest.raises(ValueError):
        ledger.append(event)


def test_naive_clock_fails_closed_without_crashing():
    result = PediatricShield(lambda event: None).evaluate(request(), datetime(2026, 12, 14))
    assert result.decision is Decision.DENY
    assert result.reason_code == "DENY_INVALID_CONSENT"


def test_tampered_ledger_rejects_future_append(tmp_path):
    path = tmp_path / "events.jsonl"
    ledger = HashChainLedger(path)
    PediatricShield(ledger.append).evaluate(request(), NOW)
    path.write_text(
        path.read_text(encoding="utf-8").replace("ALLOW_MINIMAL_SUPPORT", "DENY_MISSING_CONSENT"),
        encoding="utf-8",
    )
    event = {
        "schema": "heavenzfire.event.v1",
        "event_id": "00000000-0000-0000-0000-000000000001",
        "occurred_at": "2026-12-14T12:00:00Z",
        "source": "pediatric-shield",
        "event_type": "pediatric.shield.decision",
        "payload": {
            "decision": "DENY", "reason_code": "DENY_MISSING_CONSENT",
            "policy_version": "uf-23.1",
        },
    }
    with pytest.raises(ValueError, match="integrity"):
        ledger.append(event)
