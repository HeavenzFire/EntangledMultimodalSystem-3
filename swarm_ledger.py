"""Durable, replayable event ledger for the HeavenzFire swarm.

The ledger is transport-neutral: offline peers can exchange envelopes as files,
while online adapters can forward the same envelopes over an authenticated
transport. This module deliberately does not implement network transport or
claim sender authentication; transports must authenticate peers separately.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

EVENT_SCHEMA = "heavenzfire.event.v1"
ZERO_HASH = "0" * 64
MAX_EVENT_BYTES = 1_048_576
_EVENT_KEYS = {
    "schema", "event_id", "event_type", "source", "sequence",
    "occurred_at", "payload", "previous_hash", "event_hash",
}
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


class LedgerError(ValueError):
    """Base class for invalid, conflicting, or unverifiable ledger events."""


class EventValidationError(LedgerError):
    """An event does not satisfy the v1 contract."""


class EventConflictError(LedgerError):
    """An event ID or source sequence conflicts with committed history."""


class EventGapError(LedgerError):
    """An incoming event is not the next event in its source chain."""


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EventValidationError("event contains non-JSON or non-finite data") from exc


def _digest(unsigned_event: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(unsigned_event).encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _validate_name(value: Any, field: str) -> None:
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
        raise EventValidationError(f"{field} must be a 1-128 character safe identifier")


def _validate_envelope(event: Any) -> Dict[str, Any]:
    if not isinstance(event, dict) or set(event) != _EVENT_KEYS:
        raise EventValidationError("event must contain exactly the heavenzfire.event.v1 fields")
    if event["schema"] != EVENT_SCHEMA:
        raise EventValidationError(f"unsupported event schema: {event['schema']!r}")
    _validate_name(event["event_id"], "event_id")
    _validate_name(event["event_type"], "event_type")
    _validate_name(event["source"], "source")
    sequence = event["sequence"]
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise EventValidationError("sequence must be a positive integer")
    if not isinstance(event["payload"], dict):
        raise EventValidationError("payload must be a JSON object")
    if len(_canonical_json(event["payload"]).encode("utf-8")) > MAX_EVENT_BYTES:
        raise EventValidationError("payload exceeds the 1 MiB event limit")
    timestamp = event["occurred_at"]
    if not isinstance(timestamp, str):
        raise EventValidationError("occurred_at must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EventValidationError("occurred_at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise EventValidationError("occurred_at must include a timezone")
    for field in ("previous_hash", "event_hash"):
        value = event[field]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise EventValidationError(f"{field} must be a lowercase SHA-256 hex digest")
    unsigned = {key: value for key, value in event.items() if key != "event_hash"}
    if _digest(unsigned) != event["event_hash"]:
        raise EventValidationError("event hash does not match canonical event contents")
    return event


class SwarmEventLedger:
    """SQLite-backed append-only event store with one hash chain per source.

    SQLite transactions, a unique event ID, and a unique (source, sequence)
    constraint provide durable idempotency and concurrent-writer serialization.
    A chain is verified before replay; gaps and forks fail closed.
    """

    def __init__(self, database: str | Path = "heavenzfire-swarm-ledger.sqlite3"):
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.database, timeout=30, isolation_level=None,
                                   check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA synchronous=FULL")
            if self.database != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS swarm_events (
                    source TEXT NOT NULL,
                    sequence INTEGER NOT NULL CHECK(sequence > 0),
                    event_id TEXT NOT NULL UNIQUE,
                    event_type TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL,
                    schema_name TEXT NOT NULL,
                    PRIMARY KEY(source, sequence)
                )
            """)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> "SwarmEventLedger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _last(self, source: str) -> Optional[sqlite3.Row]:
        return self._db.execute(
            "SELECT sequence, event_hash FROM swarm_events WHERE source=? "
            "ORDER BY sequence DESC LIMIT 1", (source,)
        ).fetchone()

    def append(
        self, event_type: str, payload: Dict[str, Any], source: str,
        event_id: Optional[str] = None, occurred_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Append locally; repeated identical event IDs are idempotent."""
        _validate_name(source, "source")
        _validate_name(event_type, "event_type")
        if not isinstance(payload, dict):
            raise EventValidationError("payload must be a JSON object")
        if len(_canonical_json(payload).encode("utf-8")) > MAX_EVENT_BYTES:
            raise EventValidationError("payload exceeds the 1 MiB event limit")
        event_id = event_id or str(uuid.uuid4())
        _validate_name(event_id, "event_id")
        timestamp_was_supplied = occurred_at is not None
        occurred_at = occurred_at or _utc_now()
        if not isinstance(occurred_at, str):
            raise EventValidationError("occurred_at must be an ISO-8601 timestamp")
        try:
            parsed_time = datetime.fromisoformat(occurred_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise EventValidationError("occurred_at must be an ISO-8601 timestamp") from exc
        if parsed_time.tzinfo is None or parsed_time.utcoffset() is None:
            raise EventValidationError("occurred_at must include a timezone")
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                existing = self._db.execute(
                    "SELECT * FROM swarm_events WHERE event_id=?", (event_id,)
                ).fetchone()
                if existing:
                    prior = self._row_to_event(existing)
                    _validate_envelope(prior)
                    self.verify(prior["source"])
                    same_identity = (
                        prior["event_type"] == event_type
                        and prior["source"] == source
                        and prior["payload"] == payload
                        and (not timestamp_was_supplied or prior["occurred_at"] == occurred_at)
                    )
                    if not same_identity:
                        raise EventConflictError("event_id already exists with different contents")
                    self._db.execute("COMMIT")
                    return prior
                self.verify(source)
                last = self._last(source)
                sequence = 1 if last is None else int(last["sequence"]) + 1
                previous_hash = ZERO_HASH if last is None else str(last["event_hash"])
                event = self._make_event(
                    event_type, payload, source, sequence, occurred_at,
                    previous_hash, event_id,
                )
                self._insert(event)
                self._db.execute("COMMIT")
                return event
            except Exception:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise

    @staticmethod
    def _make_event(
        event_type: str, payload: Dict[str, Any], source: str, sequence: int,
        occurred_at: str, previous_hash: str, event_id: str,
    ) -> Dict[str, Any]:
        unsigned = {
            "schema": EVENT_SCHEMA, "event_id": event_id,
            "event_type": event_type, "source": source, "sequence": sequence,
            "occurred_at": occurred_at, "payload": payload,
            "previous_hash": previous_hash,
        }
        return {**unsigned, "event_hash": _digest(unsigned)}

    def _insert(self, event: Dict[str, Any]) -> None:
        self._db.execute(
            "INSERT INTO swarm_events "
            "(source,sequence,event_id,event_type,occurred_at,payload_json,"
            "previous_hash,event_hash,schema_name) VALUES (?,?,?,?,?,?,?,?,?)",
            (event["source"], event["sequence"], event["event_id"],
             event["event_type"], event["occurred_at"], _canonical_json(event["payload"]),
             event["previous_hash"], event["event_hash"], event["schema"]),
        )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "schema": row["schema_name"], "event_id": row["event_id"],
            "event_type": row["event_type"], "source": row["source"],
            "sequence": row["sequence"], "occurred_at": row["occurred_at"],
            "payload": json.loads(row["payload_json"]),
            "previous_hash": row["previous_hash"], "event_hash": row["event_hash"],
        }

    def ingest(self, envelope: Dict[str, Any]) -> Dict[str, Any]:
        """Replicate one source-chain envelope; duplicates are safe to retry."""
        event = _validate_envelope(envelope)
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self.verify(event["source"])
                by_id = self._db.execute(
                    "SELECT * FROM swarm_events WHERE event_id=?", (event["event_id"],)
                ).fetchone()
                if by_id:
                    prior = self._row_to_event(by_id)
                    if prior["event_hash"] != event["event_hash"]:
                        raise EventConflictError("event_id collision with different event hash")
                    self._db.execute("COMMIT")
                    return prior
                by_seq = self._db.execute(
                    "SELECT * FROM swarm_events WHERE source=? AND sequence=?",
                    (event["source"], event["sequence"]),
                ).fetchone()
                if by_seq:
                    raise EventConflictError("source sequence already committed by another event")
                last = self._last(event["source"])
                expected_sequence = 1 if last is None else int(last["sequence"]) + 1
                expected_previous = ZERO_HASH if last is None else str(last["event_hash"])
                if event["sequence"] != expected_sequence:
                    raise EventGapError(
                        f"expected {event['source']} sequence {expected_sequence}, "
                        f"received {event['sequence']}"
                    )
                if event["previous_hash"] != expected_previous:
                    raise EventConflictError("previous_hash does not extend the source chain")
                self._insert(event)
                self._db.execute("COMMIT")
                return dict(event)
            except Exception:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise

    def replay(self, source: Optional[str] = None, after_sequence: int = 0) -> List[Dict[str, Any]]:
        """Return verified events in deterministic source/sequence order."""
        if isinstance(after_sequence, bool) or not isinstance(after_sequence, int) or after_sequence < 0:
            raise EventValidationError("after_sequence must be a non-negative integer")
        with self._lock:
            query = "SELECT * FROM swarm_events WHERE sequence > ?"
            params: List[Any] = [after_sequence]
            if source is not None:
                _validate_name(source, "source")
                query += " AND source=?"
                params.append(source)
            query += " ORDER BY source ASC, sequence ASC"
            rows = self._db.execute(query, params).fetchall()
            events = [self._row_to_event(row) for row in rows]
        # Verify each returned source segment against its predecessor.
        for event in events:
            _validate_envelope(event)
        if source is not None:
            self.verify(source)
        else:
            for name in sorted({event["source"] for event in events}):
                self.verify(name)
        return events

    def verify(self, source: Optional[str] = None) -> Dict[str, Any]:
        """Verify complete source chains, including sequence continuity."""
        with self._lock:
            if source is None:
                names = [r[0] for r in self._db.execute(
                    "SELECT DISTINCT source FROM swarm_events ORDER BY source"
                ).fetchall()]
            else:
                _validate_name(source, "source")
                names = [source]
            verified = 0
            for name in names:
                rows = self._db.execute(
                    "SELECT * FROM swarm_events WHERE source=? ORDER BY sequence", (name,)
                ).fetchall()
                previous = ZERO_HASH
                for expected, row in enumerate(rows, start=1):
                    event = self._row_to_event(row)
                    _validate_envelope(event)
                    if event["sequence"] != expected:
                        raise EventGapError(f"broken sequence for {name}: expected {expected}")
                    if event["previous_hash"] != previous:
                        raise EventConflictError(f"broken hash chain for {name} at {expected}")
                    previous = event["event_hash"]
                    verified += 1
            return {"valid": True, "sources": len(names), "events": verified}
