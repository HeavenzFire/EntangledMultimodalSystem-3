import json
import uuid
import pytest
from heavenzfire_events import CONTRACT_VERSION, EventContract, EventContractError, EventLedger, EventRegistry, parse_event_json, validate_envelope

def make_event(**changes):
    value = {"contract": CONTRACT_VERSION, "event_id": str(uuid.UUID(int=1)), "event_type": "safety.alert.raised", "occurred_at": "2026-12-14T08:00:00Z", "producer": "uf-12-tests", "payload": {"severity": "critical", "subject_ref": "case-7"}}
    value.update(changes)
    return value

def make_registry():
    registry = EventRegistry()
    registry.register(EventContract("safety.alert.raised", frozenset({"severity", "subject_ref"}), frozenset({"severity", "subject_ref"}), validator=lambda p: p["severity"] in {"low", "high", "critical"}))
    return registry

def test_valid_envelope():
    assert validate_envelope(make_event())["event_type"] == "safety.alert.raised"
@pytest.mark.parametrize("field", ["contract", "event_id", "event_type", "occurred_at", "producer", "payload"])
def test_missing_field_rejected(field):
    value = make_event(); del value[field]
    with pytest.raises(EventContractError): validate_envelope(value)
def test_unknown_envelope_field_rejected():
    with pytest.raises(EventContractError, match="unknown envelope"): validate_envelope(make_event(extra=True))
@pytest.mark.parametrize("timestamp", ["2026-12-14T08:00:00", "bad", "2026-12-14T03:00:00-05:00"])
def test_bad_timestamp_rejected(timestamp):
    with pytest.raises(EventContractError): validate_envelope(make_event(occurred_at=timestamp))
def test_invalid_uuid_rejected():
    with pytest.raises(EventContractError): validate_envelope(make_event(event_id="bad"))
def test_wrong_version_rejected():
    with pytest.raises(EventContractError, match="unsupported"): validate_envelope(make_event(contract="v2"))
def test_duplicate_json_key_rejected():
    with pytest.raises(EventContractError, match="duplicate"): parse_event_json('{"a":1,"a":2}')
@pytest.mark.parametrize("raw", ['{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'])
def test_nonfinite_json_rejected(raw):
    with pytest.raises(EventContractError): parse_event_json(raw)
def test_unknown_event_type_fails_closed():
    with pytest.raises(EventContractError, match="unregistered"): make_registry().validate(make_event(event_type="unknown.command"))
def test_unknown_payload_field_rejected():
    with pytest.raises(EventContractError, match="unknown payload"): make_registry().validate(make_event(payload={"severity":"critical","subject_ref":"x","secret":"x"}))
def test_payload_validator_rejects():
    with pytest.raises(EventContractError): make_registry().validate(make_event(payload={"severity":"unsafe","subject_ref":"x"}))
def test_ledger_append_verify_and_duplicate_replay(tmp_path):
    ledger = EventLedger(tmp_path / "events.jsonl", make_registry())
    assert ledger.append(make_event())["sequence"] == 1
    assert ledger.verify()["records"] == 1
    with pytest.raises(EventContractError, match="duplicate event_id"): ledger.append(make_event())
def test_idempotency_replay_rejected(tmp_path):
    ledger = EventLedger(tmp_path / "events.jsonl", make_registry())
    ledger.append(make_event(idempotency_key="once"))
    with pytest.raises(EventContractError, match="idempotency_key"): ledger.append(make_event(event_id=str(uuid.UUID(int=2)), idempotency_key="once"))
def test_tampering_detected(tmp_path):
    path = tmp_path / "events.jsonl"; ledger = EventLedger(path, make_registry()); ledger.append(make_event())
    record = json.loads(path.read_text()); record["event"]["payload"]["severity"] = "low"
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(EventContractError, match="hash mismatch"): ledger.verify()
def test_truncated_ledger_detected(tmp_path):
    path = tmp_path / "events.jsonl"; path.write_text('{"partial":')
    with pytest.raises(EventContractError, match="corruption"): EventLedger(path, make_registry()).verify()
def test_bad_correlation_id_rejected():
    with pytest.raises(EventContractError, match="correlation_id"): validate_envelope(make_event(correlation_id="bad"))
def test_payload_must_be_object():
    with pytest.raises(EventContractError, match="payload must"): validate_envelope(make_event(payload=[]))
