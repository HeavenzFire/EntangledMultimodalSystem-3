"""Durable SQLite persistence interoperable with UF-33's event contract.

This is local storage, not a distributed consensus service. SHA-256 event IDs and
envelope digests provide content integrity, not sender authentication or encryption.
"""
from __future__ import annotations
import hashlib
import json
import os
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

EVENT_SCHEMA = "heavenzfire.event.v1"
ENVELOPE_SCHEMA = "heavenzfire.sync-envelope.v1"


class PersistenceError(RuntimeError):
    """Raised when persistence, event validation, or verification fails."""


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PersistenceError("Value must be finite canonical JSON") from exc


def _event_id(event: Dict[str, Any]) -> str:
    identity = {key: value for key, value in event.items() if key != "event_id"}
    return hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()


def _validate_event(event: Any) -> Dict[str, Any]:
    required = {"schema", "aggregate_id", "sequence", "predecessor_id",
                "occurred_at", "actor_id", "kind", "payload", "event_id"}
    if not isinstance(event, dict) or set(event) != required:
        raise PersistenceError("Event fields do not match heavenzfire.event.v1")
    if event["schema"] != EVENT_SCHEMA:
        raise PersistenceError("Unsupported event schema")
    for key in ("aggregate_id", "actor_id", "kind", "event_id"):
        if not isinstance(event[key], str) or not event[key].strip():
            raise PersistenceError(key + " must be a non-empty string")
    if not isinstance(event["sequence"], int) or isinstance(event["sequence"], bool) or event["sequence"] < 1:
        raise PersistenceError("sequence must be a positive integer")
    parent = event["predecessor_id"]
    if parent is not None and (not isinstance(parent, str) or len(parent) != 64):
        raise PersistenceError("predecessor_id must be null or a SHA-256 event ID")
    if not isinstance(event["payload"], dict):
        raise PersistenceError("payload must be an object")
    if not isinstance(event["occurred_at"], str):
        raise PersistenceError("occurred_at must be ISO-8601")
    try:
        datetime.fromisoformat(event["occurred_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise PersistenceError("occurred_at must be ISO-8601") from exc
    if _event_id(event) != event["event_id"]:
        raise PersistenceError("event_id does not match canonical event content")
    return event


class SQLiteEventStore:
    """Durable, append-only local event storage using UF-33's shared schema."""

    def __init__(self, database: Union[os.PathLike, str]):
        self.database = str(database)
        if self.database == ":memory:":
            raise PersistenceError("Use a file-backed database for restart-safe persistence")
        path = Path(self.database).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.database = str(path)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=10.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 10000")
        db.execute("PRAGMA synchronous = FULL")
        return db

    def _initialize(self) -> None:
        try:
            with closing(self._connect()) as db:
                db.execute("PRAGMA journal_mode = WAL")
                db.execute("""CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    aggregate_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    predecessor_id TEXT,
                    event_json TEXT NOT NULL,
                    imported_at TEXT NOT NULL
                )""")
                db.execute("CREATE INDEX IF NOT EXISTS idx_events_aggregate ON events(aggregate_id, sequence)")
            try:
                os.chmod(self.database, 0o600)
            except OSError:
                pass  # Windows ACLs remain host-managed.
        except sqlite3.Error as exc:
            raise PersistenceError("Could not initialize event database") from exc

    def _insert(self, db: sqlite3.Connection, event: Dict[str, Any]) -> None:
        db.execute("""INSERT INTO events
            (event_id, aggregate_id, sequence, predecessor_id, event_json, imported_at)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (event["event_id"], event["aggregate_id"], event["sequence"],
             event["predecessor_id"], _canonical(event),
             datetime.now(timezone.utc).isoformat()))

    def append(self, aggregate_id: str, actor_id: str, kind: str,
               payload: Dict[str, Any], occurred_at: Optional[str] = None) -> Dict[str, Any]:
        if not aggregate_id or not actor_id or not kind or not isinstance(payload, dict):
            raise PersistenceError("aggregate_id, actor_id, kind, and object payload are required")
        with self._lock, closing(self._connect()) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                if any(c.aggregate_id == aggregate_id for c in self.conflicts()):
                    raise PersistenceError("Aggregate has unresolved concurrent events")
                head = db.execute("""SELECT event_id, sequence FROM events
                    WHERE aggregate_id=? ORDER BY sequence DESC, event_id DESC LIMIT 1""",
                    (aggregate_id,)).fetchone()
                event = {
                    "schema": EVENT_SCHEMA,
                    "aggregate_id": aggregate_id,
                    "sequence": head["sequence"] + 1 if head else 1,
                    "predecessor_id": head["event_id"] if head else None,
                    "occurred_at": occurred_at or datetime.now(timezone.utc).isoformat(),
                    "actor_id": actor_id,
                    "kind": kind,
                    "payload": payload,
                }
                event["event_id"] = _event_id(event)
                _validate_event(event)
                self._insert(db, event)
                db.execute("COMMIT")
                return event
            except Exception:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def events(self, aggregate_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as db:
            if aggregate_id is None:
                rows = db.execute("SELECT event_json FROM events ORDER BY aggregate_id, sequence, event_id").fetchall()
            else:
                rows = db.execute("SELECT event_json FROM events WHERE aggregate_id=? ORDER BY sequence, event_id",
                                  (aggregate_id,)).fetchall()
            return [json.loads(row["event_json"]) for row in rows]

    def export_envelope(self) -> Dict[str, Any]:
        body = {"schema": ENVELOPE_SCHEMA, "events": self.events()}
        body["digest"] = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
        return body

    def import_envelope(self, envelope: Any) -> Dict[str, Any]:
        if not isinstance(envelope, dict) or set(envelope) != {"schema", "events", "digest"}:
            raise PersistenceError("Invalid sync envelope shape")
        if envelope["schema"] != ENVELOPE_SCHEMA or not isinstance(envelope["events"], list):
            raise PersistenceError("Unsupported sync envelope")
        body = {"schema": envelope["schema"], "events": envelope["events"]}
        if envelope["digest"] != hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest():
            raise PersistenceError("Sync envelope digest mismatch")
        validated = [_validate_event(item) for item in envelope["events"]]
        ids = [item["event_id"] for item in validated]
        if len(ids) != len(set(ids)):
            raise PersistenceError("Duplicate event IDs inside envelope")
        imported = duplicates = 0
        with self._lock, closing(self._connect()) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                pending = {item["event_id"]: item for item in validated}
                while pending:
                    progressed = False
                    for event_id, event in list(pending.items()):
                        existing = db.execute("SELECT event_json FROM events WHERE event_id=?",
                                              (event_id,)).fetchone()
                        if existing:
                            if existing["event_json"] != _canonical(event):
                                raise PersistenceError("Event ID collision")
                            duplicates += 1
                            del pending[event_id]
                            progressed = True
                            continue
                        parent_id = event["predecessor_id"]
                        if parent_id is not None:
                            parent = db.execute("SELECT aggregate_id, sequence FROM events WHERE event_id=?",
                                                (parent_id,)).fetchone()
                            if parent is None:
                                if parent_id in pending:
                                    continue
                                raise PersistenceError("Missing predecessor: " + parent_id)
                            if parent["aggregate_id"] != event["aggregate_id"] or parent["sequence"] + 1 != event["sequence"]:
                                raise PersistenceError("Predecessor aggregate or sequence mismatch")
                        elif event["sequence"] != 1:
                            raise PersistenceError("Root event must have sequence 1")
                        self._insert(db, event)
                        imported += 1
                        del pending[event_id]
                        progressed = True
                    if not progressed:
                        raise PersistenceError("Cyclic or unresolved event dependencies")
                db.execute("COMMIT")
            except Exception:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return {"imported": imported, "duplicates": duplicates,
                "conflicts": self.conflicts()}

    def conflicts(self) -> Tuple[Any, ...]:
        # Tuples intentionally keep this dependency-free and easy to serialize.
        with self._lock, closing(self._connect()) as db:
            rows = db.execute("""SELECT aggregate_id, predecessor_id,
                GROUP_CONCAT(event_id) AS ids FROM events
                GROUP BY aggregate_id, predecessor_id HAVING COUNT(*) > 1""").fetchall()
            return tuple((row["aggregate_id"], row["predecessor_id"],
                          tuple(sorted(row["ids"].split(",")))) for row in rows)

    def verify(self) -> Dict[str, Any]:
        events = self.events()
        by_id = {event["event_id"]: event for event in events}
        for event in events:
            try:
                _validate_event(event)
            except PersistenceError:
                return {"valid": False, "reason": "event_validation_failed",
                        "event_id": event.get("event_id")}
            parent_id = event["predecessor_id"]
            if parent_id is None:
                if event["sequence"] != 1:
                    return {"valid": False, "reason": "invalid_root_sequence",
                            "event_id": event["event_id"]}
            else:
                parent = by_id.get(parent_id)
                if parent is None:
                    return {"valid": False, "reason": "missing_predecessor",
                            "event_id": event["event_id"]}
                if parent["aggregate_id"] != event["aggregate_id"] or parent["sequence"] + 1 != event["sequence"]:
                    return {"valid": False, "reason": "predecessor_mismatch",
                            "event_id": event["event_id"]}
        conflicts = self.conflicts()
        return {"valid": True, "event_count": len(events),
                "conflict_count": len(conflicts)}

