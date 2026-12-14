"""Opt-in stat-assisted incremental verification for the HeavenzFire JSONL ledger."""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any
from heavenzfire_memory_ledger import GENESIS, LedgerError, MemoryLedger, _FileLock, _digest, _validate_event

INDEX_SCHEMA = "heavenzfire.verify-index.v1"

def _signature(st: os.stat_result) -> dict[str, int]:
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}

def _load_index(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (not isinstance(value, dict) or value.get("schema") != INDEX_SCHEMA
            or not isinstance(value.get("event_ids"), list)
            or not isinstance(value.get("events"), int) or value["events"] < 0
            or not isinstance(value.get("offset"), int) or value["offset"] < 0
            or not isinstance(value.get("head"), str) or len(value["head"]) != 64):
        return None
    return value

def _store_index(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def _scan_suffix(path: Path, offset: int, events: int, head: str,
                 event_ids: list[str]) -> tuple[int, str, list[str], int]:
    known_ids = set(event_ids)
    with open(path, "rb") as stream:
        stream.seek(offset)
        for line_number, raw in enumerate(stream, events + 1):
            if not raw.endswith(b"\n"):
                raise LedgerError(f"line {line_number}: incomplete final record")
            try:
                event = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise LedgerError(f"line {line_number}: invalid JSON") from None
            _validate_event(event)
            if event["sequence"] != events + 1:
                raise LedgerError(f"line {line_number}: sequence discontinuity")
            if event["event_id"] in known_ids:
                raise LedgerError(f"line {line_number}: duplicate event_id")
            if event["prev_hash"] != head:
                raise LedgerError(f"line {line_number}: previous hash mismatch")
            unsigned = {key: value for key, value in event.items() if key != "hash"}
            if _digest(unsigned) != event["hash"]:
                raise LedgerError(f"line {line_number}: event hash mismatch")
            known_ids.add(event["event_id"])
            event_ids.append(event["event_id"])
            events += 1
            head = event["hash"]
        return events, head, event_ids, stream.tell()

def _full_scan(path: Path) -> tuple[int, str, list[str], int]:
    state = MemoryLedger(path).verify()
    ids: list[str] = []
    if path.exists():
        with open(path, "rb") as stream:
            for raw in stream:
                ids.append(json.loads(raw.decode("utf-8"))["event_id"])
            offset = stream.tell()
    else:
        offset = 0
    return state["events"], state["head"], ids, offset

def verify_incremental(ledger_path: str | os.PathLike[str], *,
                       force_full: bool = False,
                       index_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Use a local metadata index; force_full bypasses all cached trust."""
    path = Path(ledger_path)
    index = Path(index_path) if index_path is not None else path.with_name(path.name + ".verify-index.json")
    with _FileLock(path.with_name(path.name + ".lock")):
        if not path.exists():
            return {"valid": True, "events": 0, "head": GENESIS, "mode": "full", "bytes_rechecked": 0}
        current = path.stat()
        signature = _signature(current)
        cached = None if force_full else _load_index(index)
        if cached is not None:
            old = cached.get("signature", {})
            same_file = (old.get("device"), old.get("inode")) == (current.st_dev, current.st_ino)
            offset = cached["offset"]
            if same_file and current.st_size == offset and old == signature:
                return {"valid": True, "events": cached["events"], "head": cached["head"],
                        "mode": "cached", "bytes_rechecked": 0}
            if same_file and current.st_size > offset and offset == old.get("size"):
                events, head, ids, end = _scan_suffix(path, offset, cached["events"],
                                                      cached["head"], list(cached["event_ids"]))
                latest = path.stat()
                if _signature(latest)["size"] != end:
                    raise LedgerError("ledger changed during incremental verification")
                _store_index(index, {"schema": INDEX_SCHEMA, "signature": _signature(latest),
                                     "offset": end, "events": events, "head": head, "event_ids": ids})
                return {"valid": True, "events": events, "head": head, "mode": "incremental",
                        "bytes_rechecked": end - offset}
        events, head, ids, end = _full_scan(path)
        latest = path.stat()
        if _signature(latest)["size"] != end:
            raise LedgerError("ledger changed during full verification")
        _store_index(index, {"schema": INDEX_SCHEMA, "signature": _signature(latest),
                             "offset": end, "events": events, "head": head, "event_ids": ids})
        return {"valid": True, "events": events, "head": head, "mode": "full",
                "bytes_rechecked": end}
