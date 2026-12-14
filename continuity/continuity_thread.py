"""Local-first continuity ledger for the HeavenzFire Unified Field.

This module is deliberately transport-free: it never contacts a model provider,
Muse, or any network endpoint. One writer process should own a ledger file.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "heavenzfire.event.v1"
GENESIS = "0" * 64
_ALLOWED_EVENT_TYPES = {
    "continuity.checkpoint", "continuity.restore", "guardian.decision",
    "model.seat.registered", "human.approval.recorded", "task.updated",
}
_LOCK = threading.RLock()


class LedgerError(ValueError):
    """Raised when ledger input or persisted evidence is invalid."""


class ApprovalRequired(PermissionError):
    """Raised when a consequential external action lacks explicit approval."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LedgerError("event data must be finite, JSON-serializable data") from exc


def _digest(event: dict[str, Any]) -> str:
    body = {k: v for k, v in event.items() if k != "event_hash"}
    return hashlib.sha256(_canonical(body)).hexdigest()


class ContinuityLedger:
    """Append-only SHA-256 hash-chained JSONL event ledger."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = []
        with self.path.open("r", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LedgerError(f"invalid JSON at line {number}") from exc
                if not isinstance(item, dict):
                    raise LedgerError(f"event at line {number} must be an object")
                events.append(item)
        return events

    def verify(self) -> dict[str, Any]:
        previous = GENESIS
        seen: set[str] = set()
        events = self._read()
        for number, event in enumerate(events, 1):
            required = {"schema", "event_id", "event_type", "occurred_at",
                        "source", "payload", "prev_hash", "event_hash"}
            if set(event) != required:
                raise LedgerError(f"unexpected event fields at line {number}")
            if event["schema"] != SCHEMA:
                raise LedgerError(f"unsupported schema at line {number}")
            if not isinstance(event["event_id"], str) or not event["event_id"]:
                raise LedgerError(f"event_id must be a non-empty string at line {number}")
            if not isinstance(event["event_type"], str) or event["event_type"] not in _ALLOWED_EVENT_TYPES:
                raise LedgerError(f"unknown event_type at line {number}")
            if not isinstance(event["source"], str) or not event["source"].strip():
                raise LedgerError(f"source must be a non-empty string at line {number}")
            if not isinstance(event["prev_hash"], str) or not isinstance(event["event_hash"], str):
                raise LedgerError(f"hash fields must be strings at line {number}")
            if event["event_id"] in seen:
                raise LedgerError(f"duplicate event_id at line {number}")
            if event["prev_hash"] != previous:
                raise LedgerError(f"broken hash chain at line {number}")
            if event["event_hash"] != _digest(event):
                raise LedgerError(f"event hash mismatch at line {number}")
            if not isinstance(event["payload"], dict):
                raise LedgerError(f"payload must be an object at line {number}")
            seen.add(event["event_id"])
            previous = event["event_hash"]
        return {"valid": True, "count": len(events), "head": previous,
                "schema": SCHEMA}

    def append(self, event_type: str, payload: dict[str, Any], *,
               source: str = "continuity.local") -> dict[str, Any]:
        if not isinstance(event_type, str) or event_type not in _ALLOWED_EVENT_TYPES:
            raise LedgerError("event_type is not in the allowlist")
        if not isinstance(payload, dict) or not isinstance(source, str) or not source.strip():
            raise LedgerError("payload must be an object and source must be non-empty")
        # Validate caller data before opening the ledger for append.
        _canonical(payload)
        with _LOCK:
            report = self.verify()
            event = {
                "schema": SCHEMA,
                "event_id": str(uuid.uuid4()),
                "event_type": event_type,
                "occurred_at": datetime.now(timezone.utc).isoformat(),
                "source": source,
                "payload": payload,
                "prev_hash": report["head"],
            }
            event["event_hash"] = _digest(event)
            encoded = _canonical(event) + b"\n"
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                written = os.write(fd, encoded)
                if written != len(encoded):
                    raise OSError("short ledger write")
                os.fsync(fd)
            finally:
                os.close(fd)
            return event

    def checkpoint(self, state: dict[str, Any], *, source: str = "continuity.local") -> dict[str, Any]:
        if not isinstance(state, dict):
            raise LedgerError("checkpoint state must be an object")
        state_hash = hashlib.sha256(_canonical(state)).hexdigest()
        return self.append("continuity.checkpoint",
                           {"state": state, "state_hash": state_hash}, source=source)

    def latest_checkpoint(self) -> dict[str, Any] | None:
        self.verify()
        for event in reversed(self._read()):
            if event["event_type"] == "continuity.checkpoint":
                payload = event["payload"]
                actual = hashlib.sha256(_canonical(payload.get("state"))).hexdigest()
                if actual != payload.get("state_hash"):
                    raise LedgerError("checkpoint state hash mismatch")
                return payload["state"]
        return None


def authorize_external_action(*, approved_by_human: bool, action: str) -> None:
    """Fail closed: model output or model consensus is never human approval."""
    if not isinstance(action, str) or not action.strip():
        raise LedgerError("action must be a non-empty description")
    if approved_by_human is not True:
        raise ApprovalRequired("explicit human approval is required")
