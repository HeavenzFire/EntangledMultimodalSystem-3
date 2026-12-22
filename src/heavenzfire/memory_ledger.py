"""Append-only, hash-chained local memory ledger.

This module provides local persistence and transport-neutral events. It does not
provide encryption, authorization, identity, remote replication, or consensus.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

GENESIS_HASH = "0" * 64
EVENT_SCHEMA = "heavenzfire.event.v1"


class LedgerError(Exception):
    """Base exception for ledger failures."""


class LedgerIntegrityError(LedgerError):
    """Raised when stored records do not match the hash chain."""


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _entry_hash(entry: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(entry).encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _validate_timestamp(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("created_at must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("created_at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("created_at must include a timezone")
    return value


class MemoryLedger:
    """SQLite-backed append-only ledger with a verifiable SHA-256 hash chain."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = str(path)
        if self.path == ":memory:":
            raise ValueError("use a file-backed SQLite database for restart-safe memory")
        Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_entries (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    subject_ref TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL UNIQUE
                );
                CREATE TRIGGER IF NOT EXISTS memory_entries_no_update
                BEFORE UPDATE ON memory_entries
                BEGIN SELECT RAISE(ABORT, 'memory ledger is append-only'); END;
                CREATE TRIGGER IF NOT EXISTS memory_entries_no_delete
                BEFORE DELETE ON memory_entries
                BEGIN SELECT RAISE(ABORT, 'memory ledger is append-only'); END;
                """
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open and always close a connection; serialize writes with BEGIN IMMEDIATE."""
        db = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA busy_timeout = 10000")
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA synchronous = FULL")
            yield db
        finally:
            db.close()

    @staticmethod
    def _decode(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def append(
        self,
        *,
        subject_ref: str,
        memory_type: str,
        payload: Dict[str, Any],
        created_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Append one record using the same transaction path as append_many."""
        return self.append_many([{
            "subject_ref": subject_ref,
            "memory_type": memory_type,
            "payload": payload,
            "created_at": created_at,
        }])[0]

    def append_many(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Append an ordered batch in one SQLite transaction.

        All records are validated and canonicalized before the transaction starts.
        The batch is atomic: either every row commits or none does. A single
        BEGIN IMMEDIATE/COMMIT amortizes transaction and durability overhead while
        retaining the existing FULL synchronous setting and hash-chain ordering.
        """
        if not isinstance(records, list):
            raise ValueError("records must be a list")
        if not records:
            return []

        prepared: List[Dict[str, Any]] = []
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"record {index} must be an object")
            subject_ref = record.get("subject_ref")
            memory_type = record.get("memory_type")
            payload = record.get("payload")
            created_at = record.get("created_at")
            if not isinstance(subject_ref, str) or not subject_ref.strip():
                raise ValueError(f"record {index}: subject_ref must be a non-empty string")
            if not isinstance(memory_type, str) or not memory_type.strip():
                raise ValueError(f"record {index}: memory_type must be a non-empty string")
            if not isinstance(payload, dict):
                raise ValueError(f"record {index}: payload must be a JSON object")
            payload_json = _canonical_json(payload)
            timestamp = _validate_timestamp(created_at or _utc_now())
            prepared.append({
                "entry_id": str(uuid.uuid4()),
                "created_at": timestamp,
                "subject_ref": subject_ref.strip(),
                "memory_type": memory_type.strip(),
                "payload_json": payload_json,
            })

        appended: List[Dict[str, Any]] = []
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    "SELECT sequence, entry_hash FROM memory_entries "
                    "ORDER BY sequence DESC LIMIT 1"
                ).fetchone()
                previous_hash = row["entry_hash"] if row else GENESIS_HASH
                next_sequence = (row["sequence"] + 1) if row else 1
                for item in prepared:
                    material = {
                        **item,
                        "previous_hash": previous_hash,
                    }
                    digest = _entry_hash(material)
                    cursor = db.execute(
                        """INSERT INTO memory_entries
                        (entry_id, created_at, subject_ref, memory_type, payload_json,
                         previous_hash, entry_hash)
                        VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            item["entry_id"], item["created_at"], item["subject_ref"],
                            item["memory_type"], item["payload_json"], previous_hash, digest,
                        ),
                    )
                    appended.append({
                        "sequence": cursor.lastrowid or next_sequence,
                        **material,
                        "payload": json.loads(item["payload_json"]),
                        "entry_hash": digest,
                    })
                    previous_hash = digest
                    next_sequence += 1
                db.commit()
            except Exception:
                db.rollback()
                raise
        return appended

    def entries(
        self, *, subject_ref: Optional[str] = None, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if limit is not None and (not isinstance(limit, int) or limit < 1):
            raise ValueError("limit must be a positive integer")
        query = "SELECT * FROM memory_entries"
        params: List[Any] = []
        if subject_ref is not None:
            if not isinstance(subject_ref, str) or not subject_ref.strip():
                raise ValueError("subject_ref must be a non-empty string")
            query += " WHERE subject_ref = ?"
            params.append(subject_ref.strip())
        query += " ORDER BY sequence"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [self._decode(row) for row in rows]

    def get(self, entry_id: str) -> Optional[Dict[str, Any]]:
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError("entry_id must be a non-empty string")
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM memory_entries WHERE entry_id = ?", (entry_id.strip(),)
            ).fetchone()
        return self._decode(row) if row else None

    def correct(
        self, *, entry_id: str, payload: Dict[str, Any], reason: str
    ) -> Dict[str, Any]:
        """Record a correction as a new fact; never rewrite the original entry."""
        original = self.get(entry_id)
        if original is None:
            raise KeyError(entry_id)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        return self.append(
            subject_ref=original["subject_ref"],
            memory_type="correction",
            payload={
                "supersedes_entry_id": original["entry_id"],
                "supersedes_entry_hash": original["entry_hash"],
                "reason": reason.strip(),
                "replacement": payload,
            },
        )

    def verify(self) -> Dict[str, Any]:
        with self._connection() as db:
            integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
            rows = db.execute("SELECT * FROM memory_entries ORDER BY sequence").fetchall()
        if integrity != "ok":
            raise LedgerIntegrityError(f"SQLite integrity_check failed: {integrity}")
        previous = GENESIS_HASH
        for expected, row in enumerate(rows, start=1):
            record = self._decode(row)
            if record["sequence"] != expected:
                raise LedgerIntegrityError(f"sequence gap at {expected}")
            if record["previous_hash"] != previous:
                raise LedgerIntegrityError(f"previous_hash mismatch at sequence {expected}")
            material = {
                "entry_id": record["entry_id"],
                "created_at": record["created_at"],
                "subject_ref": record["subject_ref"],
                "memory_type": record["memory_type"],
                "payload_json": _canonical_json(record["payload"]),
                "previous_hash": record["previous_hash"],
            }
            actual = _entry_hash(material)
            if actual != record["entry_hash"]:
                raise LedgerIntegrityError(f"entry hash mismatch at sequence {expected}")
            previous = actual
        return {"valid": True, "entries": len(rows), "head_hash": previous}

    def export_json(self) -> str:
        """Return a canonical, self-verifying export without network or filesystem writes."""
        verification = self.verify()
        return _canonical_json(
            {"schema": "heavenzfire.memory-export.v1", "verification": verification,
             "entries": self.entries()}
        )

    def to_event(
        self, entry: Dict[str, Any], *, producer: str, event_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Build a heavenzfire.event.v1 envelope; this does not publish it."""
        if not isinstance(producer, str) or not producer.strip():
            raise ValueError("producer must be a non-empty string")
        if event_id is not None:
            try:
                event_id = str(uuid.UUID(event_id))
            except (ValueError, AttributeError) as exc:
                raise ValueError("event_id must be a UUID") from exc
        return {
            "schema": EVENT_SCHEMA,
            "event_id": event_id or str(uuid.uuid4()),
            "event_type": "memory.recorded",
            "occurred_at": entry["created_at"],
            "producer": producer.strip(),
            "subject_ref": entry["subject_ref"],
            "data": {
                "entry_id": entry["entry_id"],
                "sequence": entry["sequence"],
                "memory_type": entry["memory_type"],
                "payload": entry["payload"],
                "previous_hash": entry["previous_hash"],
                "entry_hash": entry["entry_hash"],
            },
        }
