"""Append-only SHA-256 event ledger using the heavenzfire.event.v1 envelope."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union


SCHEMA = "heavenzfire.event.v1"
_ALLOWED_DETAIL_KEYS = frozenset({"action", "decision", "mode", "model_id", "reason", "subsystem", "result"})
_SECRET_KEY = re.compile(r"(token|secret|password|credential|api[_-]?key|email|phone|address|prompt|message|content)", re.I)


class LedgerIntegrityError(ValueError):
    pass


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _safe_details(details: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    safe: Dict[str, Any] = {}
    if not details:
        return safe
    for key, value in details.items():
        if not isinstance(key, str) or _SECRET_KEY.search(key) or key not in _ALLOWED_DETAIL_KEYS:
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
    return safe



@contextmanager
def _exclusive_lock(path: Path):
    lock_path = Path(str(path) + ".lock")
    if lock_path.is_symlink():
        raise LedgerIntegrityError("ledger lock path must not be a symbolic link")
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(lock_path), flags, stat.S_IRUSR | stat.S_IWUSR)
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0")
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class EventLedger:
    def __init__(self, path: Union[os.PathLike, str]) -> None:
        self.path = Path(path)

    def _read(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        if self.path.is_symlink():
            raise LedgerIntegrityError("ledger path must not be a symbolic link")
        events = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LedgerIntegrityError("invalid JSON at line " + str(line_number)) from exc
                if not isinstance(event, dict):
                    raise LedgerIntegrityError("event must be an object")
                events.append(event)
        return events

    def append(
        self,
        event_type: str,
        *,
        actor: str = "workspace",
        outcome: str = "recorded",
        details: Optional[Mapping[str, Any]] = None,
        occurred_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type is required")
        if not isinstance(actor, str) or not actor.strip() or not isinstance(outcome, str):
            raise ValueError("actor and outcome must be strings")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise LedgerIntegrityError("ledger path must not be a symbolic link")
        with _exclusive_lock(self.path):
            prior = self._read()
            self.verify(prior)
            previous_hash = prior[-1]["hash"] if prior else "0" * 64
            timestamp = occurred_at or datetime.now(timezone.utc).isoformat()
            body = {
                "schema": SCHEMA,
                "sequence": len(prior) + 1,
                "occurred_at": timestamp,
                "event_type": event_type.strip(),
                "actor": actor.strip(),
                "outcome": outcome,
                "details": _safe_details(details),
                "previous_hash": previous_hash,
            }
            event = dict(body)
            event["hash"] = hashlib.sha256(_canonical(body)).hexdigest()
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(str(self.path), flags, stat.S_IRUSR | stat.S_IWUSR)
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
                remaining = memoryview(_canonical(event) + b"\\n")
                while remaining:
                    written = os.write(fd, remaining)
                    if written <= 0:
                        raise OSError("ledger append made no forward progress")
                    remaining = remaining[written:]
            finally:
                os.close(fd)
        return event

    @staticmethod
    def verify(events: Iterable[Mapping[str, Any]]) -> bool:
        previous_hash = "0" * 64
        expected_sequence = 1
        for event in events:
            if event.get("schema") != SCHEMA:
                raise LedgerIntegrityError("unsupported event schema")
            if event.get("sequence") != expected_sequence:
                raise LedgerIntegrityError("event sequence discontinuity")
            if event.get("previous_hash") != previous_hash:
                raise LedgerIntegrityError("previous hash mismatch")
            body = {key: value for key, value in event.items() if key != "hash"}
            expected_hash = hashlib.sha256(_canonical(body)).hexdigest()
            if event.get("hash") != expected_hash:
                raise LedgerIntegrityError("event hash mismatch")
            previous_hash = expected_hash
            expected_sequence += 1
        return True

    def verify_file(self) -> bool:
        return self.verify(self._read())

    def events(self) -> List[Dict[str, Any]]:
        events = self._read()
        self.verify(events)
        return events
