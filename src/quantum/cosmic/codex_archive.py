"""Tamper-evident, dependency-free Codex archive primitives.

The archive is an append-only hash chain over canonical JSON records. Persistence
and transport are adapters; this module never silently writes to disk or network.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any, Iterable, Mapping

EVENT_TYPE = "heavenzfire.event.v1"
SCHEMA_VERSION = 1
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_FORBIDDEN_KEYS = {"password", "passwd", "secret", "token", "api_key", "access_key", "private_key"}


class ArchiveValidationError(ValueError):
    """Raised when a record or chain violates the archive contract."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _check_payload(value: Any, path: str = "payload") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ArchiveValidationError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_payload(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArchiveValidationError(f"{path} keys must be strings")
            if key.lower() in _FORBIDDEN_KEYS:
                raise ArchiveValidationError(f"{path}.{key} is a credential field; redact it before archiving")
            _check_payload(item, f"{path}.{key}")
        return
    raise ArchiveValidationError(f"{path} contains unsupported type: {type(value).__name__}")


def _digest(unsigned_record: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(dict(unsigned_record)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CodexRecord:
    event_type: str
    schema_version: int
    record_id: str
    created_at: str
    kind: str
    source: str
    payload: dict[str, Any]
    previous_hash: str | None
    record_hash: str

    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "event_type": self.event_type,
            "kind": self.kind,
            "payload": self.payload,
            "previous_hash": self.previous_hash,
            "record_id": self.record_id,
            "schema_version": self.schema_version,
            "source": self.source,
        }

    def to_dict(self) -> dict[str, Any]:
        result = self.unsigned_dict()
        result["record_hash"] = self.record_hash
        return result

    @classmethod
    def create(
        cls,
        *,
        record_id: str,
        kind: str,
        source: str,
        payload: Mapping[str, Any],
        previous_hash: str | None = None,
        created_at: str | None = None,
    ) -> "CodexRecord":
        if not isinstance(record_id, str) or not _ID_RE.fullmatch(record_id):
            raise ArchiveValidationError("record_id must be 1-128 safe identifier characters")
        if not isinstance(kind, str) or not kind.strip():
            raise ArchiveValidationError("kind must be a non-empty string")
        if not isinstance(source, str) or not source.strip():
            raise ArchiveValidationError("source must be a non-empty string")
        if previous_hash is not None and not re.fullmatch(r"[0-9a-f]{64}", previous_hash):
            raise ArchiveValidationError("previous_hash must be a lowercase SHA-256 hex digest")
        payload_copy = dict(payload)
        _check_payload(payload_copy)
        timestamp = created_at or datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
        if not isinstance(timestamp, str):
            raise ArchiveValidationError("created_at must be an ISO-8601 timestamp string")
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ArchiveValidationError("created_at must be an ISO-8601 timestamp") from exc
        if parsed.tzinfo is None:
            raise ArchiveValidationError("created_at must include a timezone")
        unsigned = {
            "created_at": timestamp,
            "event_type": EVENT_TYPE,
            "kind": kind,
            "payload": payload_copy,
            "previous_hash": previous_hash,
            "record_id": record_id,
            "schema_version": SCHEMA_VERSION,
            "source": source,
        }
        return cls(EVENT_TYPE, SCHEMA_VERSION, record_id, timestamp, kind, source,
                   payload_copy, previous_hash, _digest(unsigned))

    def verify(self) -> bool:
        if self.event_type != EVENT_TYPE or self.schema_version != SCHEMA_VERSION:
            return False
        try:
            _check_payload(self.payload)
            return self.record_hash == _digest(self.unsigned_dict())
        except (ArchiveValidationError, TypeError, ValueError):
            return False


class CodexArchive:
    """In-memory append-only chain; callers provide durable storage adapters."""

    def __init__(self, records: Iterable[CodexRecord] = ()):
        self._records: list[CodexRecord] = []
        for record in records:
            self.append(record)

    @property
    def records(self) -> tuple[CodexRecord, ...]:
        return tuple(self._records)

    @property
    def head_hash(self) -> str | None:
        return self._records[-1].record_hash if self._records else None

    def append(self, record: CodexRecord) -> None:
        if not isinstance(record, CodexRecord) or not record.verify():
            raise ArchiveValidationError("record is invalid or its hash does not verify")
        expected_previous = self.head_hash
        if record.previous_hash != expected_previous:
            raise ArchiveValidationError("record does not extend the current archive head")
        if any(existing.record_id == record.record_id for existing in self._records):
            raise ArchiveValidationError("record_id must be unique within an archive")
        self._records.append(record)

    def verify(self) -> bool:
        previous = None
        seen: set[str] = set()
        for record in self._records:
            if not record.verify() or record.previous_hash != previous or record.record_id in seen:
                return False
            previous = record.record_hash
            seen.add(record.record_id)
        return True

    def export_jsonl(self) -> str:
        if not self.verify():
            raise ArchiveValidationError("cannot export an invalid archive")
        return "".join(_canonical_json(record.to_dict()) + "\n" for record in self._records)
