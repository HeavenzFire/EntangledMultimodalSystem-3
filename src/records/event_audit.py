"""Bridge heavenzfire.event.v1 envelopes into the append-only KARMA audit ledger.

The ledger hash chain detects tampering relative to a trusted head. It does not
authenticate a producer, establish the truth of a claim, or prevent a full rewrite.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any, Mapping

from src.karma import KarmaLedger, Role

_EVENT_TYPE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){1,5}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_CLASSIFICATIONS = {"public", "internal", "private", "restricted"}


class EventEnvelopeError(ValueError):
    """An event cannot safely enter the audit ledger."""


def validate_event_v1(event: Mapping[str, Any]) -> None:
    """Validate the security-relevant v1 envelope subset without dependencies."""
    if not isinstance(event, Mapping):
        raise EventEnvelopeError("event must be an object")
    required = {
        "schema", "event_id", "stream_id", "sequence", "logical_clock",
        "session_id", "producer", "type", "aggregate", "correlation_id",
        "classification", "payload",
    }
    missing = required.difference(event)
    if missing:
        raise EventEnvelopeError("missing required fields: " + ", ".join(sorted(missing)))
    allowed = required | {
        "occurred_at", "causation_id", "trace", "consent_refs",
        "capability_refs", "evidence_refs", "previous_hash", "event_hash",
    }
    unknown = set(event).difference(allowed)
    if unknown:
        raise EventEnvelopeError("unknown envelope fields: " + ", ".join(sorted(unknown)))
    if event["schema"] != "heavenzfire.event.v1":
        raise EventEnvelopeError("schema must be heavenzfire.event.v1")
    for key in ("event_id", "session_id", "correlation_id"):
        try:
            uuid.UUID(str(event[key]))
        except (ValueError, TypeError, AttributeError) as exc:
            raise EventEnvelopeError(key + " must be a UUID") from exc
    if "causation_id" in event:
        try:
            uuid.UUID(str(event["causation_id"]))
        except (ValueError, TypeError, AttributeError) as exc:
            raise EventEnvelopeError("causation_id must be a UUID") from exc
    if not isinstance(event["stream_id"], str) or not 1 <= len(event["stream_id"]) <= 128:
        raise EventEnvelopeError("stream_id must be 1..128 characters")
    if type(event["sequence"]) is not int or event["sequence"] < 1:
        raise EventEnvelopeError("sequence must be a positive integer")
    if not isinstance(event["type"], str) or len(event["type"]) > 160 or not _EVENT_TYPE.fullmatch(event["type"]):
        raise EventEnvelopeError("type must be a bounded dotted event type")
    if not isinstance(event["classification"], str) or event["classification"] not in _CLASSIFICATIONS:
        raise EventEnvelopeError("unsupported classification")
    if not isinstance(event["payload"], Mapping) or len(event["payload"]) > 128:
        raise EventEnvelopeError("payload must be an object with at most 128 properties")
    nested_allowed = {
        "logical_clock": {"node_id", "counter"},
        "producer": {"component_id", "instance_id", "version", "principal_id"},
        "aggregate": {"type", "id", "revision"},
    }
    for key, fields in (
        ("logical_clock", {"node_id", "counter"}),
        ("producer", {"component_id", "instance_id", "version"}),
        ("aggregate", {"type", "id", "revision"}),
    ):
        value = event[key]
        if not isinstance(value, Mapping) or not fields.issubset(value):
            raise EventEnvelopeError(key + " is missing required properties")
        if set(value).difference(nested_allowed[key]):
            raise EventEnvelopeError(key + " contains unknown properties")
    if "trace" in event:
        trace = event["trace"]
        if (not isinstance(trace, Mapping) or "trace_id" not in trace
                or set(trace).difference({"trace_id", "span_id", "parent_span_id"})):
            raise EventEnvelopeError("invalid trace object")
        if not isinstance(trace["trace_id"], str) or not 16 <= len(trace["trace_id"]) <= 64:
            raise EventEnvelopeError("trace.trace_id must be 16..64 characters")
        for key in ("span_id", "parent_span_id"):
            if key in trace and (not isinstance(trace[key], str) or not 8 <= len(trace[key]) <= 32):
                raise EventEnvelopeError("trace." + key + " must be 8..32 characters")
    for key in ("consent_refs", "capability_refs"):
        if key in event:
            refs = event[key]
            if (not isinstance(refs, list) or len(refs) > 32
                    or any(not isinstance(item, str) or len(item) > 256 for item in refs)
                    or len(set(refs)) != len(refs)):
                raise EventEnvelopeError(key + " must contain unique bounded strings")
    clock = event["logical_clock"]
    if not isinstance(clock["node_id"], str) or not clock["node_id"] or type(clock["counter"]) is not int or clock["counter"] < 1:
        raise EventEnvelopeError("invalid logical_clock")
    producer = event["producer"]
    for key in ("component_id", "instance_id", "version"):
        if not isinstance(producer[key], str) or not producer[key]:
            raise EventEnvelopeError("producer." + key + " must be non-empty")
    aggregate = event["aggregate"]
    if not isinstance(aggregate["type"], str) or not aggregate["type"] or not isinstance(aggregate["id"], str) or not aggregate["id"] or type(aggregate["revision"]) is not int or aggregate["revision"] < 0:
        raise EventEnvelopeError("invalid aggregate")
    if "occurred_at" in event:
        if not isinstance(event["occurred_at"], str):
            raise EventEnvelopeError("occurred_at must be an ISO date-time")
        try:
            datetime.fromisoformat(event["occurred_at"].replace("Z", "+00:00"))
        except ValueError as exc:
            raise EventEnvelopeError("occurred_at must be an ISO date-time") from exc
    for key in ("previous_hash", "event_hash"):
        if key in event and (not isinstance(event[key], str) or not _SHA256.fullmatch(event[key])):
            raise EventEnvelopeError(key + " must be a lowercase SHA-256 digest")
    refs = event.get("evidence_refs", [])
    if not isinstance(refs, list) or len(refs) > 64:
        raise EventEnvelopeError("evidence_refs must be an array of at most 64 items")
    for ref in refs:
        if (not isinstance(ref, Mapping)
                or set(ref).difference({"sha256", "media_type", "byte_length", "locator"})
                or not _SHA256.fullmatch(str(ref.get("sha256", "")))):
            raise EventEnvelopeError("each evidence_ref requires a SHA-256 digest and known fields")
        if not isinstance(ref.get("media_type"), str) or not ref["media_type"]:
            raise EventEnvelopeError("each evidence_ref requires a media_type")


def append_event(
    ledger: KarmaLedger,
    *,
    event: Mapping[str, Any],
    actor: str,
    role: Role | str,
    case_id: str,
) -> dict[str, Any]:
    """Validate and append an event envelope; duplicate/gap checks are per stream."""
    validate_event_v1(event)
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("actor is required; bind it to an authenticated principal at the service boundary")
    existing = ledger.read_case(case_id, role=Role.ADMIN)
    stream_records = [
        record for record in existing
        if record.get("event") == "event.accepted"
        and record.get("payload", {}).get("stream_id") == event["stream_id"]
    ]
    if any(record.get("payload", {}).get("event_id") == event["event_id"] for record in existing):
        raise EventEnvelopeError("duplicate event_id")
    last_sequence = max(
        (record["payload"]["sequence"] for record in stream_records), default=0
    )
    if event["sequence"] != last_sequence + 1:
        raise EventEnvelopeError(
            f"stream sequence conflict: expected {last_sequence + 1}, got {event['sequence']}"
        )
    # Preserve the complete envelope as evidence. The enclosing KARMA record supplies
    # the durable sequence, timestamp, actor label, predecessor hash and record hash.
    return ledger.record_event(
        case_id=case_id,
        event="event.accepted",
        payload={"event_id": event["event_id"], "stream_id": event["stream_id"],
                 "sequence": event["sequence"], "event_type": event["type"],
                 "classification": event["classification"], "envelope": dict(event)},
        actor=actor,
        role=role,
    )
