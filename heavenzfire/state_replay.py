"""Deterministic, fail-closed replay for the heavenzfire.event.v1 contract.

This module is deliberately standard-library-only. It replays a small, explicit
state-mutation vocabulary; it never imports code or executes callbacks from events.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

CONTRACT = "heavenzfire.event.v1"
CHECKPOINT_VERSION = 1
GENESIS_HASH = hashlib.sha256(b"heavenzfire.event.v1:genesis").hexdigest()
_REQUIRED_EVENT_FIELDS = {
    "contract_version", "event_id", "event_type", "sequence", "timestamp",
    "payload", "prev_hash", "event_hash",
}


class StateReplayError(ValueError):
    """Raised when an event stream or checkpoint cannot be trusted."""


def _canonical(value: Any) -> bytes:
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
        raise StateReplayError("timestamp must be a non-empty ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise StateReplayError("timestamp must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise StateReplayError("timestamp must include an explicit timezone")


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
        if "value" not in payload:
            raise StateReplayError("state.set requires payload.value")
        _canonical(payload["value"])
        parent[leaf] = copy.deepcopy(payload["value"])
    elif event_type == "state.delete":
        if "value" in payload:
            raise StateReplayError("state.delete does not accept payload.value")
        if leaf not in parent:
            raise StateReplayError(f"cannot delete missing state path: {'.'.join(path)}")
        del parent[leaf]
    elif event_type == "state.increment":
        amount = payload.get("amount")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise StateReplayError("state.increment requires a numeric payload.amount")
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
        raise StateReplayError(f"unsupported event_type: {event_type!r}")


def event_hash_body(event: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in event.items() if key != "event_hash"}


def make_event(
    *, event_id: str, sequence: int, event_type: str,
    payload: Mapping[str, Any], prev_hash: str = GENESIS_HASH,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a correctly hashed event; callers persist the returned envelope."""
    timestamp = datetime.now().astimezone().isoformat() if timestamp is None else timestamp
    event: Dict[str, Any] = {
        "contract_version": CONTRACT,
        "event_id": event_id,
        "event_type": event_type,
        "sequence": sequence,
        "timestamp": timestamp,
        "payload": copy.deepcopy(dict(payload)),
        "prev_hash": prev_hash,
    }
    event["event_hash"] = _digest(event)
    return event


@dataclass(frozen=True)
class ReplayResult:
    state: Dict[str, Any]
    sequence: int
    last_event_hash: str
    applied_event_ids: Tuple[str, ...]


def make_checkpoint(state: Mapping[str, Any], sequence: int = 0,
                    last_event_hash: Optional[str] = None) -> Dict[str, Any]:
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise StateReplayError("checkpoint sequence must be a non-negative integer")
    _canonical(state)
    if sequence == 0 and last_event_hash not in (None, GENESIS_HASH):
        raise StateReplayError("sequence-zero checkpoint must use the genesis hash")
    core = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "sequence": sequence,
        "state": copy.deepcopy(dict(state)),
        "last_event_hash": last_event_hash or GENESIS_HASH,
    }
    return {**core, "checksum": _digest(core)}


def _verify_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    required = {"checkpoint_version", "sequence", "state", "last_event_hash", "checksum"}
    if not isinstance(checkpoint, Mapping) or set(checkpoint) != required:
        raise StateReplayError("checkpoint fields do not match the versioned schema")
    if isinstance(checkpoint["checkpoint_version"], bool) or checkpoint["checkpoint_version"] != CHECKPOINT_VERSION:
        raise StateReplayError("unsupported checkpoint_version")
    seq = checkpoint["sequence"]
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise StateReplayError("checkpoint sequence must be a non-negative integer")
    if not isinstance(checkpoint["state"], Mapping):
        raise StateReplayError("checkpoint state must be an object")
    if not isinstance(checkpoint["last_event_hash"], str) or len(checkpoint["last_event_hash"]) != 64:
        raise StateReplayError("checkpoint last_event_hash must be a SHA-256 hex digest")
    try:
        int(checkpoint["last_event_hash"], 16)
    except ValueError as exc:
        raise StateReplayError("checkpoint last_event_hash is not hexadecimal") from exc
    if seq == 0 and checkpoint["last_event_hash"] != GENESIS_HASH:
        raise StateReplayError("sequence-zero checkpoint must use the genesis hash")
    core = {key: checkpoint[key] for key in required if key != "checksum"}
    if not isinstance(checkpoint["checksum"], str) or _digest(core) != checkpoint["checksum"]:
        raise StateReplayError("checkpoint checksum mismatch")


def replay(
    checkpoint: Mapping[str, Any],
    events: Iterable[Mapping[str, Any]],
) -> ReplayResult:
    """Replay an ordered suffix after checkpoint; reject gaps, forks and duplicates."""
    _verify_checkpoint(checkpoint)
    state = copy.deepcopy(dict(checkpoint["state"]))
    sequence = checkpoint["sequence"]
    last_hash = checkpoint["last_event_hash"]
    seen_ids = set()
    applied = []

    for event in events:
        if not isinstance(event, Mapping) or set(event) != _REQUIRED_EVENT_FIELDS:
            raise StateReplayError("event fields do not match heavenzfire.event.v1")
        if event["contract_version"] != CONTRACT:
            raise StateReplayError("unsupported event contract_version")
        event_id = event["event_id"]
        if not isinstance(event_id, str) or not event_id.strip():
            raise StateReplayError("event_id must be a non-empty string")
        if event_id in seen_ids:
            raise StateReplayError(f"duplicate event_id: {event_id}")
        seen_ids.add(event_id)
        next_sequence = event["sequence"]
        if isinstance(next_sequence, bool) or not isinstance(next_sequence, int):
            raise StateReplayError("event sequence must be an integer")
        if next_sequence != sequence + 1:
            raise StateReplayError(
                f"sequence gap or reorder: expected {sequence + 1}, got {next_sequence}"
            )
        _validate_timestamp(event["timestamp"])
        if event["prev_hash"] != last_hash:
            raise StateReplayError("event hash-chain predecessor mismatch")
        if not isinstance(event["payload"], Mapping):
            raise StateReplayError("event payload must be an object")
        expected_hash = _digest(event_hash_body(event))
        if not isinstance(event["event_hash"], str) or expected_hash != event["event_hash"]:
            raise StateReplayError("event hash mismatch")
        _apply(state, event["event_type"], event["payload"])
        sequence = next_sequence
        last_hash = event["event_hash"]
        applied.append(event_id)

    return ReplayResult(state, sequence, last_hash, tuple(applied))
