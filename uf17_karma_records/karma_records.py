"""Privacy-preserving, append-only Karma Records ledger.

Records describe accountable actions and evidence; they never score people.
SQLite provides durable offline writes. Exported envelopes use heavenzfire.event.v1.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

GENESIS_HASH = "0" * 64
SCHEMA = "heavenzfire.event.v1"
ALLOWED_OUTCOMES = {"observed", "reported", "verified", "corrected", "resolved"}
ALLOWED_CONSENT = {"consented", "authorized_duty", "public_record", "not_applicable"}
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_ACTION_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
_REQUIRED = {"actor_ref", "subject_ref", "action_type", "outcome", "consent_basis"}
_OPTIONAL = {"evidence_refs", "related_event_ids"}
_RECORD_KEYS = _REQUIRED | _OPTIONAL


class KarmaRecordError(ValueError):
    """Raised when a record violates the public event contract."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _digest(envelope: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(envelope)).hexdigest()


def _validate_ref(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _REF_RE.fullmatch(value):
        raise KarmaRecordError(f"{field} must be an opaque reference (1-128 safe characters)")
    return value


def validate_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a minimal, non-narrative record payload."""
    if not isinstance(record, dict):
        raise KarmaRecordError("record must be an object")
    unknown = set(record) - _RECORD_KEYS
    missing = _REQUIRED - set(record)
    if unknown:
        raise KarmaRecordError(f"unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise KarmaRecordError(f"missing fields: {', '.join(sorted(missing))}")

    actor = _validate_ref(record["actor_ref"], "actor_ref")
    subject = _validate_ref(record["subject_ref"], "subject_ref")
    action = record["action_type"]
    if not isinstance(action, str) or not _ACTION_RE.fullmatch(action):
        raise KarmaRecordError("action_type must be a lowercase action identifier")
    outcome = record["outcome"]
    if not isinstance(outcome, str) or outcome not in ALLOWED_OUTCOMES:
        raise KarmaRecordError("outcome must be one of the documented evidence states")
    consent = record["consent_basis"]
    if not isinstance(consent, str) or consent not in ALLOWED_CONSENT:
        raise KarmaRecordError("consent_basis is not an allowed basis")

    evidence = record.get("evidence_refs", [])
    related = record.get("related_event_ids", [])
    if not isinstance(evidence, list) or len(evidence) > 32:
        raise KarmaRecordError("evidence_refs must be a list of at most 32 opaque references")
    if not isinstance(related, list) or len(related) > 32:
        raise KarmaRecordError("related_event_ids must be a list of at most 32 event IDs")
    evidence_refs = sorted({_validate_ref(v, "evidence_refs item") for v in evidence})
    related_ids = sorted({_validate_ref(v, "related_event_ids item") for v in related})
    return {
        "actor_ref": actor,
        "subject_ref": subject,
        "action_type": action,
        "outcome": outcome,
        "consent_basis": consent,
        "evidence_refs": evidence_refs,
        "related_event_ids": related_ids,
    }


class KarmaLedger:
    """SQLite-backed ledger with transactional appends and hash verification.

    Multiple processes may append safely through SQLite's BEGIN IMMEDIATE lock.
    Replication is transport-agnostic: an authorized adapter sends pending_events()
    and acknowledges only event IDs accepted by the remote ledger.
    """

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        if self.database == ":memory:":
            raise KarmaRecordError("use a file-backed SQLite database for durable ledger semantics")
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._session() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS karma_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    event_json TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL UNIQUE,
                    synced INTEGER NOT NULL DEFAULT 0 CHECK (synced IN (0, 1))
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS karma_events_unsynced
                ON karma_events(synced, sequence)
            """)
            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS karma_events_immutable
                BEFORE UPDATE OF sequence, event_id, event_json, previous_hash, record_hash
                ON karma_events
                BEGIN
                    SELECT RAISE(ABORT, 'karma event content is immutable');
                END
            """)
            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS karma_events_no_delete
                BEFORE DELETE ON karma_events
                BEGIN
                    SELECT RAISE(ABORT, 'karma events cannot be deleted');
                END
            """)

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=15, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 15000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def append(self, record: Dict[str, Any]) -> Dict[str, Any]:
        payload = validate_record(record)
        with self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                latest = connection.execute(
                    "SELECT record_hash FROM karma_events ORDER BY sequence DESC LIMIT 1"
                ).fetchone()
                previous_hash = latest["record_hash"] if latest else GENESIS_HASH
                envelope = {
                    "schema": SCHEMA,
                    "event_type": "karma.recorded",
                    "event_id": str(uuid.uuid4()),
                    "recorded_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                    "previous_hash": previous_hash,
                    "payload": payload,
                }
                record_hash = _digest(envelope)
                connection.execute(
                    """INSERT INTO karma_events
                       (event_id, event_json, previous_hash, record_hash)
                       VALUES (?, ?, ?, ?)""",
                    (envelope["event_id"], _canonical(envelope).decode("utf-8"),
                     previous_hash, record_hash),
                )
                connection.commit()
                return {**envelope, "record_hash": record_hash}
            except Exception:
                connection.rollback()
                raise

    def verify(self) -> Dict[str, Any]:
        """Verify every stored envelope, digest, sequence link, and schema."""
        with self._session() as connection:
            rows = connection.execute(
                "SELECT sequence, event_json, previous_hash, record_hash "
                "FROM karma_events ORDER BY sequence"
            ).fetchall()
        expected_previous = GENESIS_HASH
        for expected_sequence, row in enumerate(rows, start=1):
            try:
                envelope = json.loads(row["event_json"])
                stored_hash = row["record_hash"]
                if row["sequence"] != expected_sequence:
                    return {"valid": False, "checked": expected_sequence - 1, "error": "sequence_gap"}
                if envelope.get("schema") != SCHEMA:
                    return {"valid": False, "checked": expected_sequence - 1, "error": "schema_mismatch"}
                if envelope.get("previous_hash") != expected_previous:
                    return {"valid": False, "checked": expected_sequence - 1, "error": "chain_link_mismatch"}
                if row["previous_hash"] != expected_previous:
                    return {"valid": False, "checked": expected_sequence - 1, "error": "index_link_mismatch"}
                if _digest(envelope) != stored_hash:
                    return {"valid": False, "checked": expected_sequence - 1, "error": "digest_mismatch"}
                expected_previous = stored_hash
            except (ValueError, TypeError, KeyError):
                return {"valid": False, "checked": expected_sequence - 1, "error": "malformed_event"}
        return {"valid": True, "checked": len(rows), "head_hash": expected_previous}

    def pending_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return immutable event envelopes awaiting online synchronization."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise KarmaRecordError("limit must be an integer from 1 to 1000")
        with self._session() as connection:
            rows = connection.execute(
                "SELECT event_json, record_hash FROM karma_events "
                "WHERE synced = 0 ORDER BY sequence LIMIT ?", (limit,)
            ).fetchall()
        return [{**json.loads(row["event_json"]), "record_hash": row["record_hash"]}
                for row in rows]

    def acknowledge(self, event_ids: Iterable[str]) -> int:
        """Mark server-accepted IDs as synchronized; event content remains immutable."""
        ids = list(event_ids)
        if len(ids) > 1000:
            raise KarmaRecordError("at most 1000 event IDs may be acknowledged")
        for event_id in ids:
            try:
                uuid.UUID(event_id)
            except (ValueError, TypeError, AttributeError) as exc:
                raise KarmaRecordError("event_ids must contain UUIDs") from exc
        if not ids:
            return 0
        with self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                placeholders = ",".join("?" for _ in ids)
                cursor = connection.execute(
                    f"UPDATE karma_events SET synced = 1 "
                    f"WHERE event_id IN ({placeholders}) AND synced = 0", ids
                )
                connection.commit()
                return cursor.rowcount
            except Exception:
                connection.rollback()
                raise

    def export_jsonl(self) -> str:
        """Export the full ledger as one canonical envelope per line."""
        with self._session() as connection:
            rows = connection.execute(
                "SELECT event_json, record_hash FROM karma_events ORDER BY sequence"
            ).fetchall()
        return "".join(
            _canonical({**json.loads(row["event_json"]),
                        "record_hash": row["record_hash"]}).decode("utf-8") + "\n"
            for row in rows
        )
