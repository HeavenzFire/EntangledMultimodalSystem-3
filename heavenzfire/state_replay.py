"""Deterministic state replay for the canonical heavenzfire.event.v1 envelope.

This module is standard-library-only. It applies a closed state-mutation vocabulary;
it never executes event-supplied code or callbacks.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

CONTRACT = "heavenzfire.event.v1"
CHECKPOINT_VERSION = 1
GENESIS_HASH = hashlib.sha256(b"heavenzfire.event.v1:genesis").hexdigest()
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", re.I)
_HASH = re.compile(r"^[a-f0-9]{64}$")
_REQUIRED = {
    "schema", "event_id", "stream_id", "sequence", "logical_clock",
    "occurred_at", "session_id", "producer", "type", "aggregate",
    "correlation_id", "classification", "payload", "previous_hash", "event_hash",
}
_OPTIONAL = {"causation_id", "trace", "consent_refs", "capability_refs", "evidence_refs"}
_TOP_FIELDS = _REQUIRED | _OPTIONAL


class StateReplayError(ValueError):
    """Raised when an event stream or checkpoint cannot be trusted."""


def _canonical(value: Any) -> bytes:
    """Canonical compact JSON for the replay contract; non-finite values are forbidden."""
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise StateReplayError(f"non-canonical JSON value: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _validate_timestamp(value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise StateReplayError("occurred_at must be a non-empty ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise StateReplayError("occurred_at must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise StateReplayError("occurred_at must include an explicit timezone")


def _validate_event(event: Mapping[str, Any]) -> None:
    if not isinstance(event, Mapping):
        raise StateReplayError("event must be an object")
    keys = set(event)
    if not _REQUIRED.issubset(keys) or not keys.issubset(_TOP_FIELDS):
        raise StateReplayError("event fields do not match heavenzfire.event.v1")
    if event["schema"] != CONTRACT:
        raise StateReplayError("unsupported event schema")
    for key in ("event_id", "session_id", "correlation_id"):
        if not isinstance(event[key], str) or not _UUID.fullmatch(event[key]):
            raise StateReplayError(f"{key} must be a UUID")
    if "causation_id" in event and (
        not isinstance(event["causation_id"], str) or not _UUID.fullmatch(event["causation_id"])
    ):
        raise StateReplayError("causation_id must be a UUID")
    if not isinstance(event["stream_id"], str) or not 1 <= len(event["stream_id"]) <= 128:
        raise StateReplayError("stream_id must be a bounded non-empty string")
    sequence = event["sequence"]
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise StateReplayError("event sequence must be a positive integer")
    if not isinstance(event["type"], str) or not re.fullmatch(
        r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,5}", event["type"]
    ):
        raise StateReplayError("type must be a bounded dotted event type")
    _validate_timestamp(event["occurred_at"])
    clock = event["logical_clock"]
    if not isinstance(clock, Mapping) or set(clock) != {"node_id", "counter"}:
        raise StateReplayError("logical_clock must contain node_id and counter")
    if not isinstance(clock["node_id"], str) or not clock["node_id"]:
        raise StateReplayError("logical_clock.node_id must be non-empty")
    if isinstance(clock["counter"], bool) or not isinstance(clock["counter"], int) or clock["counter"] < 1:
        raise StateReplayError("logical_clock.counter must be a positive integer")
    producer = event["producer"]
    if not isinstance(producer, Mapping) or not {
        "component_id", "instance_id", "version"
    }.issubset(producer) or not set(producer).issubset({
        "component_id", "instance_id", "version", "principal_id"
    }):
        raise StateReplayError("producer metadata does not match event contract")
    for key in ("component_id", "instance_id", "version"):
        if not isinstance(producer[key], str) or not producer[key]:
            raise StateReplayError(f"producer.{key} must be non-empty")
    aggregate = event["aggregate"]
    if not isinstance(aggregate, Mapping) or set(aggregate) != {"type", "id", "revision"}:
        raise StateReplayError("aggregate must contain type, id and revision")
    if not isinstance(aggregate["type"], str) or not aggregate["type"]:
        raise StateReplayError("aggregate.type must be non-empty")
    if not isinstance(aggregate["id"], str) or not aggregate["id"]:
        raise StateReplayError("aggregate.id must be non-empty")
    revision = aggregate["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise StateReplayError("aggregate.revision must be a non-negative integer")
    if not isinstance(event["classification"], str) or event["classification"] not in {"public", "internal", "private", "restricted"}:
        raise StateReplayError("unsupported classification")
    if not isinstance(event["payload"], Mapping) or len(event["payload"]) > 128:
        raise StateReplayError("payload must be an object with at most 128 properties")
    for key in ("previous_hash", "event_hash"):
        if not isinstance(event[key], str) or not _HASH.fullmatch(event[key]):
            raise StateReplayError(f"{key} must be a lowercase SHA-256 digest")
    for key in ("consent_refs", "capability_refs"):
        if key in event and (
            not isinstance(event[key], list) or len(event[key]) > 32
            or any(not isinstance(item, str) or len(item) > 256 for item in event[key])
            or len(set(event[key])) != len(event[key])
        ):
            raise StateReplayError(f"{key} must be a unique bounded string array")
    if "evidence_refs" in event:
        refs = event["evidence_refs"]
        if not isinstance(refs, list) or len(refs) > 64:
            raise StateReplayError("evidence_refs must be an array of at most 64 items")
        for ref in refs:
            if not isinstance(ref, Mapping) or not {"sha256", "media_type"}.issubset(ref):
                raise StateReplayError("each evidence_ref requires sha256 and media_type")
            digest = ref["sha256"]
            if not isinstance(digest, str) or not _HASH.fullmatch(digest):
                raise StateReplayError("evidence_ref sha256 must be a lowercase digest")
            if not isinstance(ref["media_type"], str) or not ref["media_type"]:
                raise StateReplayError("evidence_ref media_type must be non-empty")
            if not set(ref).issubset({"sha256", "media_type", "byte_length", "locator"}):
                raise StateReplayError("evidence_ref contains unknown fields")
    _canonical(event)


def _validate_path(path: Any) -> Sequence[str]:
    if not isinstance(path, list) or not path:
        raise StateReplayError("payload.path must be a non-empty list of keys")
    if any(not isinstance(part, str) or not part or part in {".", ".."} for part in path):
        raise StateReplayError("payload.path keys must be non-empty safe strings")
    return path


def _parent_for(state: Dict[str, Any], path: Sequence[str]) -> Tuple[Dict[str, Any], str]:
    node: Any = state
    for part in path[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise StateReplayError(f"state path does not exist: {'.'.join(path)}")
        node = node[part]
    if not isinstance(node, dict):
        raise StateReplayError(f"state path parent is not an object: {'.'.join(path)}")
    return node, path[-1]


def _apply(state: Dict[str, Any], event_type: str, payload: Mapping[str, Any]) -> None:
    path = _validate_path(payload.get("path"))
    parent, leaf = _parent_for(state, path)
    if event_type == "state.set":
        if set(payload) != {"path", "value"}:
            raise StateReplayError("state.set requires exactly path and value")
        _canonical(payload["value"])
        parent[leaf] = copy.deepcopy(payload["value"])
    elif event_type == "state.delete":
        if set(payload) != {"path"}:
            raise StateReplayError("state.delete requires exactly path")
        if leaf not in parent:
            raise StateReplayError(f"cannot delete missing state path: {'.'.join(path)}")
        del parent[leaf]
    elif event_type == "state.increment":
        if set(payload) != {"path", "amount"}:
            raise StateReplayError("state.increment requires exactly path and amount")
        amount = payload["amount"]
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise StateReplayError("state.increment amount must be numeric")
        if not math.isfinite(float(amount)):
            raise StateReplayError("state.increment amount must be finite")
        current = parent.get(leaf, 0)
        if isinstance(current, bool) or not isinstance(current, (int, float)):
            raise StateReplayError("state.increment target must be numeric")
        updated = current + amount
        if isinstance(updated, float) and not math.isfinite(updated):
            raise StateReplayError("state.increment result must be finite")
        parent[leaf] = updated
    else:
        raise StateReplayError(f"unsupported state event type: {event_type!r}")


def event_hash_body(event: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in event.items() if key != "event_hash"}


def make_event(
    *, sequence: int, event_type: str, payload: Mapping[str, Any],
    event_id: Optional[str] = None, prev_hash: str = GENESIS_HASH,
    timestamp: Optional[str] = None, stream_id: str = "state-replay",
    session_id: Optional[str] = None, correlation_id: Optional[str] = None,
    producer: Optional[Mapping[str, str]] = None,
    aggregate: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the canonical event envelope; persist the returned immutable-by-convention value."""
    occurred_at = datetime.now().astimezone().isoformat() if timestamp is None else timestamp
    event: Dict[str, Any] = {
        "schema": CONTRACT,
        "event_id": event_id or str(uuid.uuid4()),
        "stream_id": stream_id,
        "sequence": sequence,
        "logical_clock": {"node_id": "state-replay", "counter": sequence},
        "occurred_at": occurred_at,
        "session_id": session_id or str(uuid.uuid4()),
        "producer": dict(producer or {
            "component_id": "state-replay", "instance_id": "python", "version": "1.0.0"
        }),
        "type": event_type,
        "aggregate": dict(aggregate or {
            "type": "state", "id": stream_id, "revision": sequence - 1
        }),
        "correlation_id": correlation_id or str(uuid.uuid4()),
        "classification": "internal",
        "payload": copy.deepcopy(dict(payload)),
        "previous_hash": prev_hash,
    }
    event["event_hash"] = _digest(event)
    return event


@dataclass(frozen=True)
class ReplayResult:
    state: Dict[str, Any]
    sequence: int
    last_event_hash: str
    stream_id: str
    logical_clocks: Dict[str, int]
    applied_event_ids: Tuple[str, ...]


def make_checkpoint(state: Mapping[str, Any], sequence: int = 0,
                    last_event_hash: Optional[str] = None,
                    stream_id: str = "state-replay",
                    logical_clocks: Optional[Mapping[str, int]] = None) -> Dict[str, Any]:
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise StateReplayError("checkpoint sequence must be a non-negative integer")
    _canonical(state)
    if sequence == 0 and last_event_hash not in (None, GENESIS_HASH):
        raise StateReplayError("sequence-zero checkpoint must use the genesis hash")
    if sequence > 0 and (not last_event_hash or last_event_hash == GENESIS_HASH):
        raise StateReplayError("nonzero checkpoint requires a non-genesis event hash")
    anchor = last_event_hash or GENESIS_HASH
    if not isinstance(anchor, str) or not _HASH.fullmatch(anchor):
        raise StateReplayError("checkpoint anchor must be a lowercase SHA-256 digest")
    if not isinstance(stream_id, str) or not stream_id:
        raise StateReplayError("checkpoint stream_id must be non-empty")
    clocks = dict(logical_clocks or {})
    for node, counter in clocks.items():
        if not isinstance(node, str) or not node or isinstance(counter, bool) or not isinstance(counter, int) or counter < 1:
            raise StateReplayError("checkpoint logical_clocks entries must be positive integer counters")
    if sequence > 0 and not clocks:
        raise StateReplayError("nonzero checkpoint requires logical-clock high-water marks")
    core = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "sequence": sequence,
        "state": copy.deepcopy(dict(state)),
        "last_event_hash": anchor,
        "stream_id": stream_id,
        "logical_clocks": clocks,
    }
    return {**core, "checksum": _digest(core)}


def _verify_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    required = {"checkpoint_version", "sequence", "state", "last_event_hash",
                "stream_id", "logical_clocks", "checksum"}
    if not isinstance(checkpoint, Mapping) or set(checkpoint) != required:
        raise StateReplayError("checkpoint fields do not match the versioned schema")
    version = checkpoint["checkpoint_version"]
    if isinstance(version, bool) or version != CHECKPOINT_VERSION:
        raise StateReplayError("unsupported checkpoint_version")
    seq = checkpoint["sequence"]
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise StateReplayError("checkpoint sequence must be a non-negative integer")
    if not isinstance(checkpoint["state"], Mapping):
        raise StateReplayError("checkpoint state must be an object")
    if not isinstance(checkpoint["last_event_hash"], str) or not _HASH.fullmatch(checkpoint["last_event_hash"]):
        raise StateReplayError("checkpoint last_event_hash must be a SHA-256 digest")
    if seq == 0 and checkpoint["last_event_hash"] != GENESIS_HASH:
        raise StateReplayError("sequence-zero checkpoint must use the genesis hash")
    if seq > 0 and checkpoint["last_event_hash"] == GENESIS_HASH:
        raise StateReplayError("nonzero checkpoint requires a non-genesis event hash")
    if not isinstance(checkpoint["stream_id"], str) or not checkpoint["stream_id"]:
        raise StateReplayError("checkpoint stream_id must be non-empty")
    clocks = checkpoint["logical_clocks"]
    if not isinstance(clocks, Mapping):
        raise StateReplayError("checkpoint logical_clocks must be an object")
    for node, counter in clocks.items():
        if not isinstance(node, str) or not node or isinstance(counter, bool) or not isinstance(counter, int) or counter < 1:
            raise StateReplayError("checkpoint logical_clocks entries must be positive integer counters")
    if seq > 0 and not clocks:
        raise StateReplayError("nonzero checkpoint requires logical-clock high-water marks")
    core = {key: checkpoint[key] for key in required if key != "checksum"}
    if not isinstance(checkpoint["checksum"], str) or _digest(core) != checkpoint["checksum"]:
        raise StateReplayError("checkpoint checksum mismatch")


def replay(checkpoint: Mapping[str, Any], events: Iterable[Mapping[str, Any]]) -> ReplayResult:
    """Replay an ordered suffix; reject gaps, forks, duplicates and invalid envelopes."""
    _verify_checkpoint(checkpoint)
    state = copy.deepcopy(dict(checkpoint["state"]))
    sequence = checkpoint["sequence"]
    last_hash = checkpoint["last_event_hash"]
    stream_id = checkpoint["stream_id"]
    logical_clocks = dict(checkpoint["logical_clocks"])
    seen_ids = set()
    applied = []
    for event in events:
        _validate_event(event)
        event_id = event["event_id"]
        if event_id in seen_ids:
            raise StateReplayError(f"duplicate event_id: {event_id}")
        seen_ids.add(event_id)
        if event["stream_id"] != stream_id:
            raise StateReplayError("event stream_id does not match checkpoint")
        node_id = event["logical_clock"]["node_id"]
        clock_counter = event["logical_clock"]["counter"]
        if clock_counter <= logical_clocks.get(node_id, 0):
            raise StateReplayError("logical clock must increase monotonically per node")
        if event["sequence"] != sequence + 1:
            raise StateReplayError(f"sequence gap or reorder: expected {sequence + 1}, got {event['sequence']}")
        if event["previous_hash"] != last_hash:
            raise StateReplayError("event hash-chain predecessor mismatch")
        if _digest(event_hash_body(event)) != event["event_hash"]:
            raise StateReplayError("event hash mismatch")
        _apply(state, event["type"], event["payload"])
        sequence = event["sequence"]
        last_hash = event["event_hash"]
        logical_clocks[node_id] = clock_counter
        applied.append(event_id)
    return ReplayResult(state, sequence, last_hash, stream_id, logical_clocks, tuple(applied))
