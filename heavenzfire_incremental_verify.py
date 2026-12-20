"""Opt-in incremental verification for the HeavenzFire JSONL ledger.

The canonical MemoryLedger.verify() remains the full cryptographic scan. This
module adds a local SQLite index for trusted append-only workflows. The index
is a performance hint, not a signature or an externally trusted checkpoint.
"""
from __future__ import annotations
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any
from heavenzfire_memory_ledger import GENESIS, LedgerError, MemoryLedger, _FileLock, _digest, _validate_event

INDEX_SCHEMA = "heavenzfire.verify-index.v1"

def _signature(st: os.stat_result) -> dict[str, int]:
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}

def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), schema TEXT NOT NULL, device INTEGER NOT NULL, inode INTEGER NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, ctime_ns INTEGER NOT NULL, offset INTEGER NOT NULL, events INTEGER NOT NULL, head TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS event_ids (event_id TEXT PRIMARY KEY)")
    return connection

def _meta(connection: sqlite3.Connection) -> dict[str, Any] | None:
    row = connection.execute("SELECT schema, device, inode, size, mtime_ns, ctime_ns, offset, events, head FROM meta WHERE id=1").fetchone()
    if row is None:
        return None
    keys = ("schema", "device", "inode", "size", "mtime_ns", "ctime_ns", "offset", "events", "head")
    return dict(zip(keys, row))

def _save_meta(connection: sqlite3.Connection, signature: dict[str, int],
               offset: int, events: int, head: str) -> None:
    connection.execute("INSERT OR REPLACE INTO meta VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (INDEX_SCHEMA, signature["device"], signature["inode"], signature["size"],
         signature["mtime_ns"], signature["ctime_ns"], offset, events, head))

def _scan_suffix(path: Path, connection: sqlite3.Connection, offset: int,
                 events: int, head: str) -> tuple[int, str, int]:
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
            exists = connection.execute("SELECT 1 FROM event_ids WHERE event_id=?",
                                        (event["event_id"],)).fetchone()
            if exists:
                raise LedgerError(f"line {line_number}: duplicate event_id")
            if event["prev_hash"] != head:
                raise LedgerError(f"line {line_number}: previous hash mismatch")
            unsigned = {key: value for key, value in event.items() if key != "hash"}
            if _digest(unsigned) != event["hash"]:
                raise LedgerError(f"line {line_number}: event hash mismatch")
            connection.execute("INSERT INTO event_ids(event_id) VALUES (?)", (event["event_id"],))
            events += 1
            head = event["hash"]
        return events, head, stream.tell()

def _full_scan(path: Path) -> tuple[int, str, int]:
    state = MemoryLedger(path).verify()
    return state["events"], state["head"], path.stat().st_size

def _rebuild_index(index: Path, ledger_path: Path, signature: dict[str, int],
                   events: int, head: str, offset: int) -> None:
    index.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=index.name + ".", suffix=".tmp", dir=index.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        connection = _connect(temporary)
        with connection:
            with open(ledger_path, "rb") as stream:
                def event_ids():
                    for raw in stream:
                        yield (json.loads(raw.decode("utf-8"))["event_id"],)
                connection.executemany("INSERT INTO event_ids(event_id) VALUES (?)", event_ids())
            _save_meta(connection, signature, offset, events, head)
        connection.close()
        os.replace(temporary, index)
    except Exception:
        try:
            connection.close()
        except (UnboundLocalError, sqlite3.Error):
            pass
        raise

def verify_incremental(ledger_path: str | os.PathLike[str], *,
                       force_full: bool = False,
                       index_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Verify fully, verify an appended suffix, or use an exact metadata cache hit.

    Fast-path integrity assumes a trusted local writer and filesystem metadata.
    Use force_full=True at trust boundaries or after restoring/copying the ledger.
    """
    path = Path(ledger_path)
    index = Path(index_path) if index_path is not None else path.with_name(path.name + ".verify-index.sqlite3")
    with _FileLock(path.with_name(path.name + ".lock")):
        if not path.exists():
            return {"valid": True, "events": 0, "head": GENESIS, "mode": "full", "bytes_rechecked": 0}
        current = path.stat()
        signature = _signature(current)
        connection = None
        if not force_full:
            try:
                connection = _connect(index)
                old = _meta(connection)
                if old is not None and old["schema"] == INDEX_SCHEMA:
                    same_file = (old["device"], old["inode"]) == (current.st_dev, current.st_ino)
                    offset = old["offset"]
                    if same_file and current.st_size == offset and old == {
                        "schema": INDEX_SCHEMA, "device": signature["device"], "inode": signature["inode"],
                        "size": signature["size"], "mtime_ns": signature["mtime_ns"],
                        "ctime_ns": signature["ctime_ns"], "offset": offset,
                        "events": old["events"], "head": old["head"]}:
                        connection.close()
                        return {"valid": True, "events": old["events"], "head": old["head"],
                                "mode": "cached", "bytes_rechecked": 0}
                    if same_file and current.st_size > offset and offset == old["size"]:
                        connection.execute("BEGIN IMMEDIATE")
                        try:
                            events, head, end = _scan_suffix(path, connection, offset, old["events"], old["head"])
                            latest = path.stat()
                            if _signature(latest) != signature or end != current.st_size:
                                raise LedgerError("ledger changed during incremental verification")
                            _save_meta(connection, _signature(latest), end, events, head)
                            connection.commit()
                            if _signature(path.stat()) != signature:
                                raise LedgerError("ledger changed after incremental verification")
                        except Exception:
                            connection.rollback()
                            connection.close()
                            raise
                        connection.close()
                        return {"valid": True, "events": events, "head": head,
                                "mode": "incremental", "bytes_rechecked": end - offset}
                connection.close()
                connection = None
            except sqlite3.DatabaseError:
                if connection is not None:
                    connection.close()
                connection = None
        events, head, end = _full_scan(path)
        latest = path.stat()
        if _signature(latest) != signature or end != current.st_size:
            raise LedgerError("ledger changed during full verification")
        _rebuild_index(index, path, _signature(latest), events, head, end)
        if _signature(path.stat()) != signature:
            raise LedgerError("ledger changed while rebuilding verification index")
        return {"valid": True, "events": events, "head": head,
                "mode": "full", "bytes_rechecked": end}
