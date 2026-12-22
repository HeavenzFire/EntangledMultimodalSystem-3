"""Append-only, hash-chained evidence ledger using only the Python standard library.

Integrity hashes do not establish truth, provenance, legal admissibility, or encryption.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

GENESIS = "0" * 64
_HEX = re.compile(r"^[0-9a-f]{64}$")
_LOCAL_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


class IntegrityError(RuntimeError):
    """Persisted ledger or exhibit failed integrity verification."""


class AccessDenied(PermissionError):
    """Caller role does not authorize the operation."""


class Role(str, Enum):
    VIEWER = "viewer"
    INVESTIGATOR = "investigator"
    AUDITOR = "auditor"
    ADMIN = "admin"


@dataclass(frozen=True)
class RedactionPolicy:
    """Field-level projection; original ledger records are never modified."""
    hidden_fields: frozenset[str] = frozenset(
        {"subject_name", "contact", "address", "private_notes"}
    )
    replacement: str = "[REDACTED]"

    def apply(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(k): self.replacement if str(k) in self.hidden_fields else self.apply(v)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.apply(v) for v in value]
        return value


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _role(value: Role | str) -> Role:
    try:
        return value if isinstance(value, Role) else Role(value)
    except ValueError as exc:
        raise AccessDenied(f"Unknown role: {value!r}") from exc


def _require(role: Role | str, allowed: Iterable[Role]) -> Role:
    actual = _role(role)
    if actual not in set(allowed):
        raise AccessDenied(f"Role {actual.value!r} is not authorized")
    return actual


def verify_chain(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify sequence, predecessor links, and canonical record hashes."""
    previous = GENESIS
    count = 0
    for expected_seq, record in enumerate(records, 1):
        if record.get("seq") != expected_seq:
            raise IntegrityError(f"sequence mismatch at record {expected_seq}")
        if record.get("prev_hash") != previous:
            raise IntegrityError(f"predecessor mismatch at record {expected_seq}")
        claimed = record.get("record_hash")
        if not isinstance(claimed, str) or not _HEX.fullmatch(claimed):
            raise IntegrityError(f"invalid record hash at record {expected_seq}")
        body = {k: v for k, v in record.items() if k != "record_hash"}
        actual = _sha(_canonical(body))
        if not hmac.compare_digest(claimed, actual):
            raise IntegrityError(f"record hash mismatch at record {expected_seq}")
        previous = claimed
        count += 1
    return {"valid": True, "records": count, "head": previous}


class KarmaLedger:
    """Filesystem-backed ledger with immutable, content-addressed exhibit blobs.

    Roles: investigator creates records; auditor verifies/exports; viewer reads
    redacted projections; admin has all capabilities. Locking is process-local:
    use a single-writer service or OS-level file lock for multiple processes.
    """
    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).expanduser().resolve()
        self.exhibits = self.root / "exhibits"
        self.ledger_path = self.root / "ledger.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)
        self.exhibits.mkdir(parents=True, exist_ok=True)
        key = str(self.ledger_path)
        with _LOCKS_GUARD:
            self._lock = _LOCAL_LOCKS.setdefault(key, threading.RLock())

    def _read_records(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        records = []
        with self.ledger_path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    raise IntegrityError(f"blank ledger line at {line_no}")
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise IntegrityError(f"invalid JSON at line {line_no}") from exc
                if not isinstance(record, dict):
                    raise IntegrityError(f"record at line {line_no} is not an object")
                records.append(record)
        return records

    def _append(self, event: str, case_id: str, actor: str,
                payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            records = self._read_records()
            state = verify_chain(records)
            body = {
                "schema": "heavenzfire.karma.record.v1",
                "seq": len(records) + 1,
                "record_id": str(uuid.uuid4()),
                "timestamp": _utc_now(),
                "event": event,
                "case_id": case_id,
                "actor": actor,
                "prev_hash": state["head"],
                "payload": dict(payload),
            }
            record = {**body, "record_hash": _sha(_canonical(body))}
            encoded = _canonical(record) + b"\n"
            fd = os.open(self.ledger_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                written = os.write(fd, encoded)
                if written != len(encoded):
                    raise OSError("short append while writing ledger record")
                os.fsync(fd)
            finally:
                os.close(fd)
            return record

    def create_case(self, *, case_id: str, title: str, actor: str,
                    role: Role | str, classification: str = "restricted",
                    metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        _require(role, {Role.INVESTIGATOR, Role.ADMIN})
        self._validate_id(case_id)
        if not title.strip() or not actor.strip():
            raise ValueError("title and actor are required")
        if classification not in {"public", "internal", "restricted", "sealed"}:
            raise ValueError("invalid classification")
        with self._lock:
            if any(r["event"] == "case.created" and r["case_id"] == case_id
                   for r in self._read_records()):
                raise ValueError(f"case already exists: {case_id}")
            return self._append("case.created", case_id, actor, {
                "title": title.strip(), "classification": classification,
                "metadata": dict(metadata or {}),
            })

    def add_exhibit(self, *, case_id: str, exhibit_id: str, data: bytes,
                    filename: str, media_type: str, actor: str,
                    role: Role | str, description: str = "") -> dict[str, Any]:
        _require(role, {Role.INVESTIGATOR, Role.ADMIN})
        self._validate_id(case_id)
        self._validate_id(exhibit_id)
        if not isinstance(data, bytes) or not data:
            raise ValueError("exhibit data must be non-empty bytes")
        if not filename or Path(filename).name != filename or "\x00" in filename:
            raise ValueError("filename must be a plain basename")
        if not media_type or "/" not in media_type:
            raise ValueError("media_type must be a MIME type")
        with self._lock:
            self._require_case(case_id)
            digest = _sha(data)
            target = self.exhibits / f"{digest}.blob"
            if target.exists():
                if _sha(target.read_bytes()) != digest:
                    raise IntegrityError("existing content-addressed exhibit is corrupt")
            else:
                temp = self.exhibits / f".{uuid.uuid4().hex}.tmp"
                fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temp, target)
                finally:
                    if temp.exists():
                        temp.unlink()
            return self._append("exhibit.added", case_id, actor, {
                "exhibit_id": exhibit_id, "sha256": digest, "size": len(data),
                "filename": filename, "media_type": media_type, "description": description,
            })

    def record_event(self, *, case_id: str, event: str, payload: Mapping[str, Any],
                     actor: str, role: Role | str) -> dict[str, Any]:
        _require(role, {Role.INVESTIGATOR, Role.ADMIN})
        self._validate_id(case_id)
        if not event or event in {"case.created", "exhibit.added"}:
            raise ValueError("event must be a non-reserved event name")
        with self._lock:
            self._require_case(case_id)
            return self._append(event, case_id, actor, payload)

    def _require_case(self, case_id: str) -> None:
        if not any(r["event"] == "case.created" and r["case_id"] == case_id
                   for r in self._read_records()):
            raise KeyError(f"unknown case: {case_id}")

    @staticmethod
    def _validate_id(value: str) -> None:
        if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value
        ):
            raise ValueError("IDs must be 1-128 safe ASCII characters")

    def verify(self, *, role: Role | str) -> dict[str, Any]:
        _require(role, {Role.AUDITOR, Role.ADMIN})
        with self._lock:
            records = self._read_records()
            result = verify_chain(records)
            exhibit_count = 0
            for record in records:
                if record["event"] == "exhibit.added":
                    digest = record["payload"].get("sha256", "")
                    if not isinstance(digest, str) or not _HEX.fullmatch(digest):
                        raise IntegrityError("invalid exhibit digest in ledger")
                    path = self.exhibits / f"{digest}.blob"
                    if not path.is_file() or _sha(path.read_bytes()) != digest:
                        raise IntegrityError(f"exhibit missing or altered: {digest}")
                    exhibit_count += 1
            return {**result, "exhibits_verified": exhibit_count}

    def read_case(self, case_id: str, *, role: Role | str,
                  redaction: RedactionPolicy | None = None) -> list[dict[str, Any]]:
        actual = _role(role)
        self._validate_id(case_id)
        with self._lock:
            records = [r for r in self._read_records() if r["case_id"] == case_id]
            if not records:
                raise KeyError(f"unknown case: {case_id}")
            if actual in {Role.INVESTIGATOR, Role.AUDITOR, Role.ADMIN}:
                return records
            policy = redaction or RedactionPolicy()
            return [policy.apply(r) for r in records]

    def export_audit(self, destination: str | os.PathLike[str], *,
                     role: Role | str, case_id: str | None = None,
                     redaction: RedactionPolicy | None = None) -> dict[str, Any]:
        actual = _require(role, {Role.AUDITOR, Role.ADMIN})
        with self._lock:
            verification = self.verify(role=actual)
            records = self._read_records()
            if case_id is not None:
                self._validate_id(case_id)
                records = [r for r in records if r["case_id"] == case_id]
            if redaction:
                records = [redaction.apply(r) for r in records]
            package = {
                "format": "heavenzfire.karma.audit-export.v1",
                "exported_at": _utc_now(),
                "verification": verification,
                "records": records,
                "export_sha256": _sha(_canonical(records)),
            }
            target = Path(destination).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
            try:
                with temp.open("xb") as stream:
                    stream.write(_canonical(package) + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, target)
            finally:
                if temp.exists():
                    temp.unlink()
            return {
                "path": str(target), "records": len(records),
                "export_sha256": package["export_sha256"],
                "verification": verification,
            }
