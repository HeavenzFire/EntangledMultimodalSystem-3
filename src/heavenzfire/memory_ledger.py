"""Append-only, hash-chained local memory ledger.

Integrity checks are not encryption, identity, authorization, replication, or
distributed consensus. Use encrypted storage and deployment-level access controls.
Do not store credentials or unnecessary sensitive data in payloads.
"""
from __future__ import annotations
import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

GENESIS_HASH = "0" * 64
EVENT_SCHEMA = "heavenzfire.event.v1"

class LedgerError(Exception):
    """Base exception for ledger failures."""

class LedgerIntegrityError(LedgerError):
    """Raised when stored records do not match the hash chain."""

def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

def _entry_hash(entry: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(entry).encode("utf-8")).hexdigest()

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")

class MemoryLedger:
    """SQLite-backed append-only ledger with a verifiable SHA-256 hash chain."""
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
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
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout = 10000")
        if self.path != ":memory:":
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = FULL")
        return db

    def append(self, *, subject_ref: str, memory_type: str, payload: Dict[str, Any],
               created_at: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(subject_ref, str) or not subject_ref.strip():
            raise ValueError("subject_ref must be a non-empty string")
        if not isinstance(memory_type, str) or not memory_type.strip():
            raise ValueError("memory_type must be a non-empty string")
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        payload_json = _canonical_json(payload)
        timestamp = created_at or _utc_now()
        entry_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT entry_hash FROM memory_entries ORDER BY sequence DESC LIMIT 1").fetchone()
                previous_hash = row["entry_hash"] if row else GENESIS_HASH
                material = {
                    "entry_id": entry_id, "created_at": timestamp, "subject_ref": subject_ref,
                    "memory_type": memory_type, "payload_json": payload_json, "previous_hash": previous_hash,
                }
                digest = _entry_hash(material)
                cursor = db.execute(
                    """INSERT INTO memory_entries
                    (entry_id, created_at, subject_ref, memory_type, payload_json, previous_hash, entry_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (entry_id, timestamp, subject_ref, memory_type, payload_json, previous_hash, digest),
                )
                sequence = cursor.lastrowid
                db.commit()
            except Exception:
                db.rollback()
                raise
        return {"sequence": sequence, **material, "payload": json.loads(payload_json), "entry_hash": digest}

    def entries(self) -> List[Dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM memory_entries ORDER BY sequence").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            result.append(item)
        return result

    def verify(self) -> dict[str, Any]:
        records = self.entries()
        previous = GENESIS_HASH
        for expected, record in enumerate(records, start=1):
            if record["sequence"] != expected:
                raise LedgerIntegrityError(f"sequence gap at {expected}")
            if record["previous_hash"] != previous:
                raise LedgerIntegrityError(f"previous_hash mismatch at sequence {expected}")
            material = {
                "entry_id": record["entry_id"], "created_at": record["created_at"],
                "subject_ref": record["subject_ref"], "memory_type": record["memory_type"],
                "payload_json": _canonical_json(record["payload"]), "previous_hash": record["previous_hash"],
            }
            actual = _entry_hash(material)
            if actual != record["entry_hash"]:
                raise LedgerIntegrityError(f"entry hash mismatch at sequence {expected}")
            previous = actual
        return {"valid": True, "entries": len(records), "head_hash": previous}

    def to_event(self, entry: Dict[str, Any], *, producer: str) -> Dict[str, Any]:
        """Build an event envelope; this method does not publish it."""
        if not isinstance(producer, str) or not producer.strip():
            raise ValueError("producer must be a non-empty string")
        return {
            "schema": EVENT_SCHEMA, "event_id": str(uuid.uuid4()),
            "event_type": "memory.recorded", "occurred_at": entry["created_at"],
            "producer": producer, "subject_ref": entry["subject_ref"],
            "data": {
                "entry_id": entry["entry_id"], "sequence": entry["sequence"],
                "memory_type": entry["memory_type"], "payload": entry["payload"],
                "previous_hash": entry["previous_hash"], "entry_hash": entry["entry_hash"],
            },
        }
