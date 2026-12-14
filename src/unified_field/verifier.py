"""Deterministic, transport-agnostic verifier for heavenzfire.event.v1.

This module uses only the Python standard library so the same checks run online,
offline, and in an isolated local process. It verifies structure, identity,
ordering, evidence digests, and the event hash chain; it does not authenticate
the producer or claim that a remote artifact was fetched.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import re
from typing import Any, Iterable, Mapping, Optional
from uuid import UUID

SCHEMA_ID = "heavenzfire.event.v1"
_EVENT_TYPE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){1,5}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_ALLOWED_CLASSIFICATIONS = {"public", "internal", "private", "restricted"}
_TOP_LEVEL_REQUIRED = {
    "schema", "event_id", "stream_id", "sequence", "logical_clock",
    "session_id", "producer", "type", "aggregate", "correlation_id",
    "classification", "payload",
}
_TOP_LEVEL_OPTIONAL = {
    "occurred_at", "causation_id", "trace", "consent_refs",
    "capability_refs", "evidence_refs", "previous_hash", "event_hash",
}


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    errors: tuple[str, ...]
    event_count: int = 0
    head_hash: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "errors": list(self.errors),
            "event_count": self.event_count,
            "head_hash": self.head_hash,
        }


def canonical_event_bytes(event: Mapping[str, Any]) -> bytes:
    """Canonical UTF-8 JSON for hashing; event_hash itself is excluded."""
    body = {key: value for key, value in event.items() if key != "event_hash"}
    return json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def calculate_event_hash(event: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_event_bytes(event)).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty_string(value: Any, maximum: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= maximum


def _valid_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        UUID(value)
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def _validate_event_shape(event: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(event, Mapping):
        return ["event must be a JSON object"]

    if any(not isinstance(key, str) for key in event):
        return ["event object keys must be strings"]
    keys = set(event)
    missing = _TOP_LEVEL_REQUIRED - keys
    extra = keys - _TOP_LEVEL_REQUIRED - _TOP_LEVEL_OPTIONAL
    if missing:
        errors.append("missing required fields: " + ", ".join(sorted(missing)))
    if extra:
        errors.append("unknown fields: " + ", ".join(sorted(extra)))
    if event.get("schema") != SCHEMA_ID:
        errors.append("schema must equal heavenzfire.event.v1")

    for field in ("event_id", "session_id", "correlation_id"):
        if field in event and not _valid_uuid(event[field]):
            errors.append(field + " must be a UUID")
    if "causation_id" in event and not _valid_uuid(event["causation_id"]):
        errors.append("causation_id must be a UUID")

    if "stream_id" in event and not _nonempty_string(event["stream_id"], 128):
        errors.append("stream_id must be a non-empty string of at most 128 characters")
    if "sequence" in event and (not _is_int(event["sequence"]) or event["sequence"] < 1):
        errors.append("sequence must be an integer >= 1")
    if "type" in event and (
        not isinstance(event["type"], str) or len(event["type"]) > 160
        or not _EVENT_TYPE.fullmatch(event["type"])
    ):
        errors.append("type must match the heavenzfire event-name pattern")

    clock = event.get("logical_clock")
    if "logical_clock" in event:
        if not isinstance(clock, Mapping) or set(clock) != {"node_id", "counter"}:
            errors.append("logical_clock must contain only node_id and counter")
        else:
            if not _nonempty_string(clock["node_id"], 128):
                errors.append("logical_clock.node_id must be a non-empty string <= 128")
            if not _is_int(clock["counter"]) or clock["counter"] < 1:
                errors.append("logical_clock.counter must be an integer >= 1")

    producer = event.get("producer")
    if "producer" in event:
        required = {"component_id", "instance_id", "version"}
        optional = {"principal_id"}
        if not isinstance(producer, Mapping) or not required.issubset(producer) or set(producer) - required - optional:
            errors.append("producer must contain component_id, instance_id, version and optional principal_id only")
        else:
            for field, maximum in (("component_id", 128), ("instance_id", 128), ("version", 64)):
                if not _nonempty_string(producer[field], maximum):
                    errors.append("producer." + field + " is invalid")
            if "principal_id" in producer and (
                not isinstance(producer["principal_id"], str) or len(producer["principal_id"]) > 256
            ):
                errors.append("producer.principal_id is invalid")

    aggregate = event.get("aggregate")
    if "aggregate" in event:
        if not isinstance(aggregate, Mapping) or set(aggregate) != {"type", "id", "revision"}:
            errors.append("aggregate must contain only type, id and revision")
        else:
            if not _nonempty_string(aggregate["type"], 96):
                errors.append("aggregate.type is invalid")
            if not _nonempty_string(aggregate["id"], 256):
                errors.append("aggregate.id is invalid")
            if not _is_int(aggregate["revision"]) or aggregate["revision"] < 0:
                errors.append("aggregate.revision must be an integer >= 0")

    if "classification" in event and (
        not isinstance(event["classification"], str)
        or event["classification"] not in _ALLOWED_CLASSIFICATIONS
    ):
        errors.append("classification is not an allowed data class")
    if "payload" in event and (
        not isinstance(event["payload"], Mapping) or len(event["payload"]) > 128
    ):
        errors.append("payload must be an object with at most 128 properties")

    for field in ("consent_refs", "capability_refs"):
        if field in event:
            values = event[field]
            if (not isinstance(values, list) or len(values) > 32
                or any(not isinstance(v, str) or len(v) > 256 for v in values)
                or len(values) != len(set(values))):
                errors.append(field + " must be a unique array of at most 32 strings (<=256 chars)")

    if "trace" in event:
        trace = event["trace"]
        if not isinstance(trace, Mapping) or "trace_id" not in trace or set(trace) - {"trace_id", "span_id", "parent_span_id"}:
            errors.append("trace must contain trace_id and optional span identifiers only")
        else:
            if not isinstance(trace["trace_id"], str) or not 16 <= len(trace["trace_id"]) <= 64:
                errors.append("trace.trace_id length must be 16..64")
            for field in ("span_id", "parent_span_id"):
                if field in trace and (
                    not isinstance(trace[field], str) or not 8 <= len(trace[field]) <= 32
                ):
                    errors.append("trace." + field + " length must be 8..32")

    if "occurred_at" in event:
        stamp = event["occurred_at"]
        if not isinstance(stamp, str):
            errors.append("occurred_at must be an ISO-8601 date-time string")
        else:
            try:
                datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            except ValueError:
                errors.append("occurred_at must be an ISO-8601 date-time string")

    if "evidence_refs" in event:
        refs = event["evidence_refs"]
        if not isinstance(refs, list) or len(refs) > 64:
            errors.append("evidence_refs must be an array of at most 64 items")
        else:
            for index, ref in enumerate(refs):
                if not isinstance(ref, Mapping) or not {"sha256", "media_type"}.issubset(ref) or set(ref) - {"sha256", "media_type", "byte_length", "locator"}:
                    errors.append(f"evidence_refs[{index}] has an invalid shape")
                    continue
                if not isinstance(ref["sha256"], str) or not _SHA256.fullmatch(ref["sha256"]):
                    errors.append(f"evidence_refs[{index}].sha256 is invalid")
                if not isinstance(ref["media_type"], str) or len(ref["media_type"]) > 128:
                    errors.append(f"evidence_refs[{index}].media_type is invalid")
                if "byte_length" in ref and (
                    not _is_int(ref["byte_length"]) or ref["byte_length"] < 0
                ):
                    errors.append(f"evidence_refs[{index}].byte_length is invalid")
                if "locator" in ref and (
                    not isinstance(ref["locator"], str) or len(ref["locator"]) > 512
                ):
                    errors.append(f"evidence_refs[{index}].locator is invalid")

    for field in ("previous_hash", "event_hash"):
        if field in event and (
            not isinstance(event[field], str) or not _SHA256.fullmatch(event[field])
        ):
            errors.append(field + " must be a lowercase SHA-256 hex digest")
    return errors


def verify_stream(events: Iterable[Mapping[str, Any]]) -> VerificationResult:
    """Verify one ordered ledger stream; reject gaps, duplicates and tampering.

    The first event has no previous_hash. Each subsequent event must point to
    the immediately preceding verified event hash. Wall-clock time is ignored
    for ordering; sequence and per-node logical-clock monotonicity are used.
    """
    errors: list[str] = []
    seen_ids: set[str] = set()
    previous_hash: Optional[str] = None
    previous_sequence = 0
    stream_id: Optional[str] = None
    clocks: dict[str, int] = {}
    count = 0

    for index, event in enumerate(events):
        count += 1
        prefix = f"event[{index}]"
        shape_errors = _validate_event_shape(event)
        if shape_errors:
            errors.extend(prefix + ": " + item for item in shape_errors)
            continue

        if stream_id is None:
            stream_id = event["stream_id"]
        elif event["stream_id"] != stream_id:
            errors.append(prefix + ": stream_id changed within one verification stream")

        event_id = event["event_id"]
        if event_id in seen_ids:
            errors.append(prefix + ": duplicate event_id")
        else:
            seen_ids.add(event_id)

        expected_sequence = previous_sequence + 1
        if event["sequence"] != expected_sequence:
            errors.append(
                f"{prefix}: sequence must be contiguous; expected {expected_sequence}"
            )

        node_id = event["logical_clock"]["node_id"]
        counter = event["logical_clock"]["counter"]
        if node_id in clocks and counter <= clocks[node_id]:
            errors.append(prefix + ": logical clock must increase for each node")
        clocks[node_id] = max(counter, clocks.get(node_id, 0))

        if previous_hash is None:
            if "previous_hash" in event:
                errors.append(prefix + ": genesis event must omit previous_hash")
        elif event.get("previous_hash") != previous_hash:
            errors.append(prefix + ": previous_hash does not match verified chain head")

        supplied_hash = event.get("event_hash")
        if supplied_hash is None:
            errors.append(prefix + ": event_hash is required for ledger verification")
            computed_hash = None
        else:
            try:
                computed_hash = calculate_event_hash(event)
            except (TypeError, ValueError):
                errors.append(prefix + ": event cannot be canonically serialized")
                computed_hash = None
            if computed_hash is not None and supplied_hash != computed_hash:
                errors.append(prefix + ": event_hash mismatch")

        if computed_hash is not None and supplied_hash == computed_hash:
            previous_hash = computed_hash
        else:
            # Never advance a chain after an invalid record.
            previous_hash = None
        previous_sequence = event["sequence"]

    return VerificationResult(
        accepted=not errors,
        errors=tuple(errors),
        event_count=count,
        head_hash=previous_hash if not errors else None,
    )


def verify_event(event: Mapping[str, Any]) -> VerificationResult:
    """Verify a single, standalone genesis event."""
    return verify_stream([event])
