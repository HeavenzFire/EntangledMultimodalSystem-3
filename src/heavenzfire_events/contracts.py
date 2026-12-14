"""Strict heavenzfire.event.v1 contracts and local tamper-evident ledger."""
import hashlib
import json
import math
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

CONTRACT_VERSION = "heavenzfire.event.v1"
GENESIS = "0" * 64
MAX_ENVELOPE = 1_048_576
MAX_PAYLOAD = 262_144
REQUIRED = {"contract", "event_id", "event_type", "occurred_at", "producer", "payload"}
OPTIONAL = {"correlation_id", "causation_id", "idempotency_key"}

class EventContractError(ValueError):
    """Raised whenever an event violates its contract."""

def _constant(value):
    raise EventContractError("non-finite JSON number: " + value)

def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise EventContractError("duplicate JSON key: " + key)
        result[key] = value
    return result

def _json_safe(value, path="value"):
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EventContractError(path + " must be finite")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _json_safe(item, "%s[%d]" % (path, i))
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise EventContractError(path + " keys must be strings")
            _json_safe(item, path + "." + key)
        return
    raise EventContractError(path + " has unsupported type " + type(value).__name__)

def canonical_event_bytes(value):
    _json_safe(dict(value))
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise EventContractError("cannot encode canonical JSON") from exc

def _check_uuid(value, name):
    if not isinstance(value, str):
        raise EventContractError(name + " must be a UUID")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, TypeError, AttributeError) as exc:
        raise EventContractError(name + " must be a valid UUID") from exc
    if str(parsed) != value.lower():
        raise EventContractError(name + " must use canonical UUID form")

def validate_envelope(event, max_bytes=MAX_ENVELOPE):
    if not isinstance(event, dict):
        raise EventContractError("event envelope must be an object")
    missing, unknown = REQUIRED - set(event), set(event) - REQUIRED - OPTIONAL
    if missing:
        raise EventContractError("missing envelope fields: " + ", ".join(sorted(missing)))
    if unknown:
        raise EventContractError("unknown envelope fields: " + ", ".join(sorted(unknown)))
    if event["contract"] != CONTRACT_VERSION:
        raise EventContractError("unsupported contract version")
    _check_uuid(event["event_id"], "event_id")
    for name in ("correlation_id", "causation_id"):
        if name in event and event[name] is not None:
            _check_uuid(event[name], name)
    for name in ("event_type", "producer"):
        value = event[name]
        if not isinstance(value, str) or not value.strip() or len(value) > 200:
            raise EventContractError(name + " must be a non-empty string of at most 200 chars")
    if "idempotency_key" in event:
        key = event["idempotency_key"]
        if not isinstance(key, str) or not key.strip() or len(key) > 256:
            raise EventContractError("idempotency_key must be 1..256 chars")
    timestamp = event["occurred_at"]
    if not isinstance(timestamp, str):
        raise EventContractError("occurred_at must be ISO-8601")
    try:
        parsed = datetime.fromisoformat(timestamp[:-1] + "+00:00" if timestamp.endswith("Z") else timestamp)
    except ValueError as exc:
        raise EventContractError("occurred_at must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise EventContractError("occurred_at must include UTC timezone")
    if not isinstance(event["payload"], dict):
        raise EventContractError("payload must be a JSON object")
    if len(canonical_event_bytes(event["payload"])) > MAX_PAYLOAD:
        raise EventContractError("payload exceeds maximum size")
    if len(canonical_event_bytes(event)) > max_bytes:
        raise EventContractError("envelope exceeds maximum size")
    return dict(event)

def parse_event_json(raw, max_bytes=MAX_ENVELOPE):
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > max_bytes:
        raise EventContractError("raw event must be text within size limit")
    try:
        value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except EventContractError:
        raise
    except (json.JSONDecodeError, UnicodeError, TypeError) as exc:
        raise EventContractError("malformed event JSON") from exc
    return validate_envelope(value, max_bytes)

@dataclass(frozen=True)
class EventContract:
    event_type: str
    required_fields: frozenset = field(default_factory=frozenset)
    allowed_fields: object = None
    max_payload_bytes: int = MAX_PAYLOAD
    validator: object = None

    def validate(self, payload):
        if not isinstance(payload, dict):
            raise EventContractError("payload must be an object")
        missing = set(self.required_fields) - set(payload)
        if missing:
            raise EventContractError("missing payload fields: " + ", ".join(sorted(missing)))
        if self.allowed_fields is not None:
            unknown = set(payload) - set(self.allowed_fields)
            if unknown:
                raise EventContractError("unknown payload fields: " + ", ".join(sorted(unknown)))
        if self.max_payload_bytes <= 0 or len(canonical_event_bytes(payload)) > self.max_payload_bytes:
            raise EventContractError("payload exceeds event-specific size limit")
        if self.validator is not None:
            try:
                accepted = self.validator(payload)
            except Exception as exc:
                raise EventContractError("payload validator failed closed") from exc
            if accepted is not True:
                raise EventContractError("payload validator rejected event")

class EventRegistry:
    def __init__(self):
        self._contracts = {}

    def register(self, contract):
        if not isinstance(contract, EventContract) or not isinstance(contract.event_type, str) or not contract.event_type.strip():
            raise EventContractError("valid named EventContract required")
        if contract.event_type in self._contracts:
            raise EventContractError("event contract already registered")
        if contract.max_payload_bytes <= 0 or contract.max_payload_bytes > MAX_PAYLOAD:
            raise EventContractError("event payload limit out of bounds")
        self._contracts[contract.event_type] = contract

    def validate(self, event):
        value = validate_envelope(event)
        contract = self._contracts.get(value["event_type"])
        if contract is None:
            raise EventContractError("unregistered event type: " + value["event_type"])
        contract.validate(value["payload"])
        return value

class EventLedger:
    """Append-only JSONL SHA-256 chain. One writer process per file is required."""
    def __init__(self, path, registry):
        self.path = Path(path)
        self.registry = registry
        self._lock = threading.Lock()

    def _records(self):
        if not self.path.exists():
            return []
        records = []
        with self.path.open("r", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line, object_pairs_hook=_pairs)
                except (json.JSONDecodeError, EventContractError) as exc:
                    raise EventContractError("ledger corruption at line %d" % number) from exc
                if not isinstance(record, dict):
                    raise EventContractError("ledger record must be object")
                records.append(record)
        return records

    def verify(self):
        previous, seen, count = GENESIS, set(), 0
        for index, record in enumerate(self._records(), 1):
            if set(record) != {"sequence", "previous_hash", "event", "record_hash"}:
                raise EventContractError("invalid ledger record shape")
            if record["sequence"] != index or record["previous_hash"] != previous:
                raise EventContractError("ledger sequence/hash-chain break")
            event = self.registry.validate(record["event"])
            if event["event_id"] in seen:
                raise EventContractError("duplicate event_id in ledger")
            seen.add(event["event_id"])
            body = {"sequence": index, "previous_hash": previous, "event": event}
            digest = hashlib.sha256(canonical_event_bytes(body)).hexdigest()
            if record["record_hash"] != digest:
                raise EventContractError("ledger hash mismatch")
            previous, count = digest, count + 1
        return {"valid": True, "records": count, "head_hash": previous}

    def append(self, event):
        value = self.registry.validate(event)
        with self._lock:
            state = self.verify()
            for prior_record in self._records():
                prior = prior_record["event"]
                if prior["event_id"] == value["event_id"]:
                    raise EventContractError("duplicate event_id; append rejected")
                key = value.get("idempotency_key")
                if key is not None and prior.get("idempotency_key") == key:
                    raise EventContractError("duplicate idempotency_key; append rejected")
            sequence = state["records"] + 1
            body = {"sequence": sequence, "previous_hash": state["head_hash"], "event": value}
            digest = hashlib.sha256(canonical_event_bytes(body)).hexdigest()
            record = dict(body, record_hash=digest)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(canonical_event_bytes(record).decode("utf-8") + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            return {"sequence": sequence, "record_hash": digest}
