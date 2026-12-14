"""Offline-first event synchronization with deterministic IDs and fork visibility.

The store is deliberately transport-agnostic: peers exchange JSON envelopes using
USB, LAN, or an approved online transport. Import is atomic and idempotent. Concurrent
writes are retained as sibling events and reported as conflicts; they are never silently
last-write-wins merged.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EVENT_SCHEMA = "heavenzfire.event.v1"
ENVELOPE_SCHEMA = "heavenzfire.sync-envelope.v1"


class EventValidationError(ValueError):
    """Raised when an event or sync envelope fails validation."""


@dataclass(frozen=True)
class SyncConflict:
    aggregate_id: str
    predecessor_id: Optional[str]
    event_ids: Tuple[str, ...]


@dataclass(frozen=True)
class SyncImportResult:
    imported: int
    duplicates: int
    conflicts: Tuple[SyncConflict, ...]


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _event_id(event: Dict[str, Any]) -> str:
    identity = {k: v for k, v in event.items() if k != "event_id"}
    return hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()


def _validate_event(event: Any) -> Dict[str, Any]:
    if not isinstance(event, dict):
        raise EventValidationError("event must be an object")
    required = {
        "schema", "aggregate_id", "sequence", "predecessor_id",
        "occurred_at", "actor_id", "kind", "payload", "event_id",
    }
    if set(event) != required:
        raise EventValidationError("event fields do not match heavenzfire.event.v1")
    if event["schema"] != EVENT_SCHEMA:
        raise EventValidationError("unsupported event schema")
    for field in ("aggregate_id", "actor_id", "kind", "event_id"):
        if not isinstance(event[field], str) or not event[field].strip():
            raise EventValidationError(field + " must be a non-empty string")
    if not isinstance(event["sequence"], int) or isinstance(event["sequence"], bool) or event["sequence"] < 1:
        raise EventValidationError("sequence must be a positive integer")
    predecessor = event["predecessor_id"]
    if predecessor is not None and (not isinstance(predecessor, str) or len(predecessor) != 64):
        raise EventValidationError("predecessor_id must be null or a SHA-256 event id")
    if not isinstance(event["payload"], dict):
        raise EventValidationError("payload must be an object")
    if not isinstance(event["occurred_at"], str):
        raise EventValidationError("occurred_at must be an ISO-8601 string")
    try:
        datetime.fromisoformat(event["occurred_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise EventValidationError("occurred_at must be ISO-8601") from exc
    if _event_id(event) != event["event_id"]:
        raise EventValidationError("event_id does not match canonical event content")
    return event


class OfflineSyncStore:
    """Durable local event store; no network, telemetry, or cloud dependency."""

    def __init__(self, database: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._db = sqlite3.connect(database, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                aggregate_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                predecessor_id TEXT,
                event_json TEXT NOT NULL,
                imported_at TEXT NOT NULL
            )
        """)
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_aggregate ON events(aggregate_id, sequence)"
        )
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def append(
        self,
        aggregate_id: str,
        actor_id: str,
        kind: str,
        payload: Dict[str, Any],
        occurred_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Append to the current local head for an aggregate."""
        if not aggregate_id or not actor_id or not kind or not isinstance(payload, dict):
            raise EventValidationError("aggregate_id, actor_id, kind, and object payload are required")
        with self._lock, self._db:
            if any(conflict.aggregate_id == aggregate_id for conflict in self.conflicts()):
                raise EventValidationError("aggregate has unresolved concurrent events; reconcile before appending")
            head = self._db.execute(
                "SELECT event_id, sequence FROM events WHERE aggregate_id=? "
                "ORDER BY sequence DESC, event_id DESC LIMIT 1", (aggregate_id,)
            ).fetchone()
            event = {
                "schema": EVENT_SCHEMA,
                "aggregate_id": aggregate_id,
                "sequence": (head["sequence"] + 1) if head else 1,
                "predecessor_id": head["event_id"] if head else None,
                "occurred_at": occurred_at or datetime.now(timezone.utc).isoformat(),
                "actor_id": actor_id,
                "kind": kind,
                "payload": payload,
            }
            event["event_id"] = _event_id(event)
            _validate_event(event)
            self._insert(event)
            return event

    def _insert(self, event: Dict[str, Any]) -> None:
        self._db.execute(
            "INSERT INTO events(event_id, aggregate_id, sequence, predecessor_id, event_json, imported_at) "
            "VALUES(?,?,?,?,?,?)",
            (event["event_id"], event["aggregate_id"], event["sequence"],
             event["predecessor_id"], _canonical(event),
             datetime.now(timezone.utc).isoformat()),
        )

    def events(self, aggregate_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if aggregate_id is None:
                rows = self._db.execute(
                    "SELECT event_json FROM events ORDER BY aggregate_id, sequence, event_id"
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT event_json FROM events WHERE aggregate_id=? ORDER BY sequence, event_id",
                    (aggregate_id,),
                ).fetchall()
            return [json.loads(row["event_json"]) for row in rows]

    def export_envelope(self) -> Dict[str, Any]:
        """Return a portable, deterministic envelope suitable for offline transfer."""
        events = self.events()
        body = {"schema": ENVELOPE_SCHEMA, "events": events}
        body["digest"] = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
        return body

    def import_envelope(self, envelope: Any) -> SyncImportResult:
        """Atomically import events; duplicate delivery is safe; forks remain visible."""
        if not isinstance(envelope, dict) or set(envelope) != {"schema", "events", "digest"}:
            raise EventValidationError("invalid sync envelope shape")
        if envelope["schema"] != ENVELOPE_SCHEMA or not isinstance(envelope["events"], list):
            raise EventValidationError("unsupported sync envelope")
        unsigned = {"schema": envelope["schema"], "events": envelope["events"]}
        expected = hashlib.sha256(_canonical(unsigned).encode("utf-8")).hexdigest()
        if envelope["digest"] != expected:
            raise EventValidationError("sync envelope digest mismatch")
        validated = [_validate_event(item) for item in envelope["events"]]
        ids = [item["event_id"] for item in validated]
        if len(ids) != len(set(ids)):
            raise EventValidationError("duplicate event ids inside envelope")

        with self._lock:
            imported = 0
            duplicates = 0
            pending = {item["event_id"]: item for item in validated}
            try:
                with self._db:
                    while pending:
                        progressed = False
                        for event_id, event in list(pending.items()):
                            existing = self._db.execute(
                                "SELECT event_json FROM events WHERE event_id=?", (event_id,)
                            ).fetchone()
                            if existing:
                                if existing["event_json"] != _canonical(event):
                                    raise EventValidationError("event id collision")
                                duplicates += 1
                                del pending[event_id]
                                progressed = True
                                continue
                            parent_id = event["predecessor_id"]
                            if parent_id is not None:
                                parent = self._db.execute(
                                    "SELECT aggregate_id, sequence FROM events WHERE event_id=?",
                                    (parent_id,),
                                ).fetchone()
                                if parent is None:
                                    if parent_id in pending:
                                        continue
                                    raise EventValidationError("missing predecessor: " + parent_id)
                                if parent["aggregate_id"] != event["aggregate_id"] or parent["sequence"] + 1 != event["sequence"]:
                                    raise EventValidationError("predecessor aggregate or sequence mismatch")
                            elif event["sequence"] != 1:
                                raise EventValidationError("root event must have sequence 1")
                            self._insert(event)
                            imported += 1
                            del pending[event_id]
                            progressed = True
                        if not progressed:
                            raise EventValidationError("cyclic or unresolved event dependencies")
            except sqlite3.IntegrityError as exc:
                raise EventValidationError("event import violated ledger constraints") from exc

            return SyncImportResult(imported, duplicates, self.conflicts())

    def conflicts(self) -> Tuple[SyncConflict, ...]:
        """Report concurrent sibling events; do not choose a winner."""
        with self._lock:
            rows = self._db.execute(
                "SELECT aggregate_id, predecessor_id, GROUP_CONCAT(event_id) AS ids, COUNT(*) AS n "
                "FROM events GROUP BY aggregate_id, predecessor_id HAVING COUNT(*) > 1"
            ).fetchall()
            return tuple(
                SyncConflict(row["aggregate_id"], row["predecessor_id"],
                             tuple(sorted(row["ids"].split(","))))
                for row in rows
            )

    def __enter__(self) -> "OfflineSyncStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
