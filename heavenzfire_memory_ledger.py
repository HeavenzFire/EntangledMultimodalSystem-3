"""Append-only, hash-chained event ledger for HeavenzFire.

The chain detects accidental or partial tampering; it is not a digital signature.
For stronger guarantees, publish signed checkpoints to an independently controlled
system. Never store credentials or unredacted sensitive personal data here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "heavenzfire.event.v1"
GENESIS = "0" * 64
HEX64 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED = {"schema", "event_id", "sequence", "timestamp", "actor",
            "event_type", "payload", "evidence", "prev_hash", "hash"}
FORBIDDEN_KEYS = {"password", "passwd", "secret", "token", "api_key",
                  "apikey", "private_key", "ssn", "social_security_number"}


class LedgerError(ValueError):
    """Invalid ledger input or integrity failure."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(record_without_hash: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(record_without_hash)).hexdigest()


def _check_sensitive_keys(value: Any, path: str = "payload") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = re.sub(r"[^a-z0-9_]", "", str(key).lower())
            if normalized in FORBIDDEN_KEYS:
                raise LedgerError(f"credential-like field prohibited at {path}.{key}")
            _check_sensitive_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _check_sensitive_keys(child, f"{path}[{index}]")


def _validate_event(event: dict[str, Any]) -> None:
    if not isinstance(event, dict):
        raise LedgerError("event must be a JSON object")
    missing = REQUIRED - event.keys()
    extra = event.keys() - REQUIRED
    if missing or extra:
        raise LedgerError(f"invalid event keys; missing={sorted(missing)}, extra={sorted(extra)}")
    if event["schema"] != SCHEMA:
        raise LedgerError(f"unsupported schema: {event['schema']!r}")
    if not isinstance(event["event_id"], str) or not event["event_id"].strip():
        raise LedgerError("event_id must be a non-empty string")
    if not isinstance(event["sequence"], int) or isinstance(event["sequence"], bool) or event["sequence"] < 1:
        raise LedgerError("sequence must be a positive integer")
    if not isinstance(event["actor"], str) or not event["actor"].strip():
        raise LedgerError("actor must be a non-empty string")
    if not isinstance(event["event_type"], str) or not event["event_type"].strip():
        raise LedgerError("event_type must be a non-empty string")
    if not isinstance(event["payload"], dict):
        raise LedgerError("payload must be an object")
    if not isinstance(event["evidence"], list):
        raise LedgerError("evidence must be a list")
    for item in event["evidence"]:
        if not isinstance(item, dict) or not isinstance(item.get("source"), str) or not item["source"].strip():
            raise LedgerError("each evidence item must contain a non-empty source")
        digest = item.get("sha256")
        if digest is not None and (not isinstance(digest, str) or not HEX64.fullmatch(digest)):
            raise LedgerError("evidence sha256 must be 64 lowercase hex characters")
    try:
        parsed = dt.datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        raise LedgerError("timestamp must be ISO-8601") from None
    if parsed.tzinfo is None:
        raise LedgerError("timestamp must include a timezone")
    if not isinstance(event["prev_hash"], str) or not HEX64.fullmatch(event["prev_hash"]):
        raise LedgerError("prev_hash must be 64 lowercase hex characters")
    if not isinstance(event["hash"], str) or not HEX64.fullmatch(event["hash"]):
        raise LedgerError("hash must be 64 lowercase hex characters")
    _check_sensitive_keys(event["payload"])


class _FileLock:
    """Small cross-platform advisory lock on a stable sidecar file."""
    def __init__(self, path: Path, timeout: float = 10.0):
        self.path, self.timeout, self.handle = path, timeout, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+b")
        if os.name == "nt":
            import msvcrt
            self.handle.seek(0, os.SEEK_END)
            if self.handle.tell() == 0:
                self.handle.write(b"0")
                self.handle.flush()
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    self.handle.seek(0)
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        self.handle.close()
                        raise TimeoutError("timed out acquiring ledger lock")
                    time.sleep(0.05)
        else:
            import fcntl
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        self.handle.close()
                        raise TimeoutError("timed out acquiring ledger lock")
                    time.sleep(0.05)
        return self

    def __exit__(self, *_):
        if self.handle is not None:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()


class MemoryLedger:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    def verify(self) -> dict[str, Any]:
        previous, expected_sequence, ids = GENESIS, 1, set()
        if not self.path.exists():
            return {"valid": True, "events": 0, "head": GENESIS}
        with open(self.path, "rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                if not raw.endswith(b"\n"):
                    raise LedgerError(f"line {line_number}: incomplete final record")
                try:
                    event = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise LedgerError(f"line {line_number}: invalid JSON") from None
                _validate_event(event)
                if event["sequence"] != expected_sequence:
                    raise LedgerError(f"line {line_number}: sequence discontinuity")
                if event["event_id"] in ids:
                    raise LedgerError(f"line {line_number}: duplicate event_id")
                if event["prev_hash"] != previous:
                    raise LedgerError(f"line {line_number}: previous hash mismatch")
                unsigned = {key: value for key, value in event.items() if key != "hash"}
                if _digest(unsigned) != event["hash"]:
                    raise LedgerError(f"line {line_number}: event hash mismatch")
                ids.add(event["event_id"])
                previous, expected_sequence = event["hash"], expected_sequence + 1
        return {"valid": True, "events": expected_sequence - 1, "head": previous}

    def append(self, *, actor: str, event_type: str, payload: dict[str, Any],
               evidence: list[dict[str, Any]] | None = None,
               event_id: str | None = None, timestamp: str | None = None) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise LedgerError("payload must be an object")
        _check_sensitive_keys(payload)
        event_id = event_id or str(uuid.uuid4())
        timestamp = timestamp or dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        with _FileLock(self.lock_path):
            state = self.verify()
            # Idempotent retry: same ID returns the already committed event.
            if self.path.exists():
                with open(self.path, "r", encoding="utf-8") as stream:
                    for line in stream:
                        existing = json.loads(line)
                        if existing["event_id"] == event_id:
                            return existing
            event = {
                "schema": SCHEMA,
                "event_id": event_id,
                "sequence": state["events"] + 1,
                "timestamp": timestamp,
                "actor": actor,
                "event_type": event_type,
                "payload": payload,
                "evidence": evidence or [],
                "prev_hash": state["head"],
            }
            event["hash"] = _digest(event)
            _validate_event(event)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab") as stream:
                stream.write(_canonical(event) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            return event


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HeavenzFire append-only memory ledger")
    parser.add_argument("--ledger", default="heavenzfire-memory.jsonl")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="verify every record and the complete hash chain")
    add = sub.add_parser("append", help="append one structured event")
    add.add_argument("--actor", required=True)
    add.add_argument("--type", dest="event_type", required=True)
    add.add_argument("--payload", required=True, help="JSON object")
    add.add_argument("--evidence", default="[]", help="JSON array of evidence objects")
    add.add_argument("--event-id")
    args = parser.parse_args(argv)
    ledger = MemoryLedger(args.ledger)
    try:
        if args.command == "verify":
            result = ledger.verify()
        else:
            payload, evidence = json.loads(args.payload), json.loads(args.evidence)
            result = ledger.append(actor=args.actor, event_type=args.event_type,
                                   payload=payload, evidence=evidence, event_id=args.event_id)
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0
    except (LedgerError, OSError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"ledger error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
