"""Durable, tamper-evident local event persistence for HeavenzFire.

Standard-library SQLite implementation. SHA-256 chaining is integrity evidence,
not encryption, identity, non-repudiation, or post-quantum security.
"""
from __future__ import annotations
import hashlib, json, os, sqlite3, uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

EVENT_SCHEMA = "heavenzfire.event.v1"
GENESIS_HASH = "0" * 64

class PersistenceError(RuntimeError):
    """Raised when durable event persistence or verification fails."""

def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PersistenceError("Event payload must be finite JSON data") from exc

def _event_hash(sequence: int, event_id: str, occurred_at: str,
                event_type: str, payload_json: str, previous_hash: str) -> str:
    body = _canonical_json({
        "schema": EVENT_SCHEMA, "sequence": sequence, "event_id": event_id,
        "occurred_at": occurred_at, "event_type": event_type,
        "payload": json.loads(payload_json), "previous_hash": previous_hash,
    })
    return hashlib.sha256(body.encode("utf-8")).hexdigest()

class SQLiteEventStore:
    """Append-only local event log with SQLite transactions and hash chaining."""
    def __init__(self, database: os.PathLike[str] | str):
        self.database = str(database)
        if self.database == ":memory:":
            raise PersistenceError("Use a file-backed database for restart-safe persistence")
        path = Path(self.database).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.database = str(path)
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
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE, schema TEXT NOT NULL,
                    occurred_at TEXT NOT NULL, event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL, previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)")
            try: os.chmod(self.database, 0o600)
            except OSError: pass  # Windows ACLs remain host-managed.
        except sqlite3.Error as exc:
            raise PersistenceError("Could not initialize event database") from exc

    def append(self, event_type: str, payload: Any,
               event_id: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(event_type, str) or not event_type.strip():
            raise PersistenceError("event_type must be a non-empty string")
        event_id = event_id or str(uuid.uuid4())
        try: uuid.UUID(event_id)
        except (ValueError, AttributeError) as exc:
            raise PersistenceError("event_id must be a UUID") from exc
        payload_json = _canonical_json(payload)
        occurred_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        try:
            with closing(self._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                prior = db.execute("SELECT * FROM events WHERE event_id=?",
                                   (event_id,)).fetchone()
                if prior is not None:
                    if prior["event_type"] != event_type or prior["payload_json"] != payload_json:
                        raise PersistenceError("event_id already exists with different content")
                    db.execute("COMMIT")
                    return self._row_to_event(prior)
                last = db.execute("SELECT sequence,event_hash FROM events ORDER BY sequence DESC LIMIT 1").fetchone()
                sequence = last["sequence"] + 1 if last else 1
                previous_hash = last["event_hash"] if last else GENESIS_HASH
                digest = _event_hash(sequence, event_id, occurred_at, event_type,
                                     payload_json, previous_hash)
                db.execute("""INSERT INTO events
                    (event_id,schema,occurred_at,event_type,payload_json,previous_hash,event_hash)
                    VALUES (?,?,?,?,?,?,?)""",
                    (event_id, EVENT_SCHEMA, occurred_at, event_type, payload_json,
                     previous_hash, digest))
                row = db.execute("SELECT * FROM events WHERE sequence=?",
                                 (sequence,)).fetchone()
                db.execute("COMMIT")
                return self._row_to_event(row)
        except PersistenceError: raise
        except sqlite3.Error as exc:
            raise PersistenceError("Event append transaction failed") from exc

    def read_all(self) -> List[Dict[str, Any]]:
        try:
            with self._connect() as db:
                rows = db.execute("SELECT * FROM events ORDER BY sequence").fetchall()
            return [self._row_to_event(row) for row in rows]
        except (sqlite3.Error, ValueError, TypeError) as exc:
            raise PersistenceError("Could not read event log") from exc

    def verify(self) -> Dict[str, Any]:
        events = self.read_all()
        previous_hash = GENESIS_HASH
        for expected, event in enumerate(events, start=1):
            if event["sequence"] != expected:
                return {"valid": False, "checked": expected-1, "reason": "sequence_gap"}
            if event["schema"] != EVENT_SCHEMA:
                return {"valid": False, "checked": expected-1, "reason": "unsupported_schema"}
            if event["previous_hash"] != previous_hash:
                return {"valid": False, "checked": expected-1, "reason": "previous_hash_mismatch"}
            digest = _event_hash(event["sequence"], event["event_id"],
                event["occurred_at"], event["event_type"],
                _canonical_json(event["payload"]), previous_hash)
            if event["event_hash"] != digest:
                return {"valid": False, "checked": expected-1, "reason": "event_hash_mismatch"}
            previous_hash = event["event_hash"]
        return {"valid": True, "checked": len(events), "head_hash": previous_hash}

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Dict[str, Any]:
        return {"sequence": row["sequence"], "event_id": row["event_id"],
            "schema": row["schema"], "occurred_at": row["occurred_at"],
            "event_type": row["event_type"], "payload": json.loads(row["payload_json"]),
            "previous_hash": row["previous_hash"], "event_hash": row["event_hash"]}
