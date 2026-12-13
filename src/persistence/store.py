"""Atomic JSON snapshot store with checksums and optimistic concurrency."""
import hashlib, json, math, os, re, tempfile, threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
from uuid import uuid4
from .migrations import CURRENT_SCHEMA_VERSION, MigrationError, migrate_payload

_FORMAT = "heavenzfire.room-snapshot"
_SECRET_KEY = re.compile(r"(token|secret|password|credential|private.?key|api.?key)", re.I)
_LOCKS_GUARD = threading.Lock()
_LOCKS: Dict[str, threading.RLock] = {}

class PersistenceError(RuntimeError): pass
class SnapshotIntegrityError(PersistenceError): pass
class RevisionConflictError(PersistenceError): pass

def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")

def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or isinstance(value, (str, bool, int)): return
    if isinstance(value, float):
        if not math.isfinite(value): raise ValueError("non-finite number at %s" % path)
        return
    if isinstance(value, list):
        for i, item in enumerate(value): _validate_json(item, "%s[%d]" % (path, i))
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str): raise ValueError("object keys must be strings at %s" % path)
            if _SECRET_KEY.search(key): raise ValueError("secret-like field is not persistable: %s.%s" % (path, key))
            _validate_json(item, "%s.%s" % (path, key))
        return
    raise ValueError("unsupported value type at %s: %s" % (path, type(value).__name__))

def _file_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD: return _LOCKS.setdefault(key, threading.RLock())

def create_snapshot(room_id: str, room_state: Mapping[str, Any], sophia_state: Mapping[str, Any], *, participants=None, event_sequence: int = 0, verification_history=None, revision: int = 1, logical_clock: int = 0, parent_snapshot_sha256: Optional[str] = None) -> Dict[str, Any]:
    if not isinstance(room_id, str) or not room_id.strip(): raise ValueError("room_id must be a non-empty string")
    for name, value, minimum in (("revision", revision, 1), ("event_sequence", event_sequence, 0), ("logical_clock", logical_clock, 0)):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum: raise ValueError("%s must be an integer >= %d" % (name, minimum))
    snapshot = {"schema_version": CURRENT_SCHEMA_VERSION, "snapshot_id": str(uuid4()), "created_at": datetime.now(timezone.utc).isoformat(), "revision": revision,
      "room": {"room_id": room_id, "state": deepcopy(dict(room_state)), "participants": list(participants or []), "event_sequence": event_sequence},
      "sophia": {"agent_id": "Sophia", "state": deepcopy(dict(sophia_state)), "verification_history": deepcopy(list(verification_history or []))},
      "metadata": {"logical_clock": logical_clock, "parent_snapshot_sha256": parent_snapshot_sha256}}
    _validate_json(snapshot)
    return snapshot

class SnapshotStore:
    """Atomic single-file snapshots; thread-safe only within this process."""
    def __init__(self, path: os.PathLike):
        self.path = Path(path); self._lock = _file_lock(self.path)

    def save(self, payload: Mapping[str, Any], *, expected_revision: Optional[int] = None) -> str:
        migrated = migrate_payload(dict(payload)); _validate_json(migrated); self._validate_snapshot(migrated)
        with self._lock:
            current = self._read_revision_if_present()
            if expected_revision is not None and current != expected_revision: raise RevisionConflictError("expected revision %s, found %s" % (expected_revision, current))
            if current is not None and migrated["revision"] <= current: raise RevisionConflictError("new revision must be greater than current revision")
            digest = hashlib.sha256(_canonical(migrated)).hexdigest()
            encoded = _canonical({"format": _FORMAT, "schema_version": CURRENT_SCHEMA_VERSION, "payload": migrated, "sha256": digest}) + b"\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=".%s." % self.path.name, suffix=".tmp", dir=str(self.path.parent))
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
                os.replace(temp_name, self.path)
                try:
                    dfd = os.open(str(self.path.parent), getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY)
                    try: os.fsync(dfd)
                    finally: os.close(dfd)
                except (AttributeError, OSError): pass
            except Exception:
                try: os.unlink(temp_name)
                except FileNotFoundError: pass
                raise
            return digest

    def load(self) -> Dict[str, Any]:
        with self._lock:
            try: raw = json.loads(self.path.read_text(encoding="utf-8"))
            except FileNotFoundError: raise
            except (OSError, UnicodeError, json.JSONDecodeError) as exc: raise SnapshotIntegrityError("snapshot file is unreadable or invalid JSON") from exc
            if not isinstance(raw, dict) or raw.get("format") != _FORMAT: raise SnapshotIntegrityError("unrecognized snapshot envelope")
            payload = raw.get("payload")
            if not isinstance(payload, dict): raise SnapshotIntegrityError("snapshot payload is missing or invalid")
            try: actual = hashlib.sha256(_canonical(payload)).hexdigest()
            except (TypeError, ValueError) as exc: raise SnapshotIntegrityError("snapshot payload is not canonical JSON") from exc
            if not isinstance(raw.get("sha256"), str) or actual != raw["sha256"]: raise SnapshotIntegrityError("snapshot checksum mismatch")
            try:
                migrated = migrate_payload(payload); _validate_json(migrated); self._validate_snapshot(migrated)
            except (ValueError, MigrationError) as exc: raise SnapshotIntegrityError("snapshot schema validation failed: %s" % exc) from exc
            return migrated

    def _read_revision_if_present(self) -> Optional[int]:
        return self.load()["revision"] if self.path.exists() else None

    @staticmethod
    def _validate_snapshot(p):
        required = {"schema_version", "snapshot_id", "created_at", "revision", "room", "sophia", "metadata"}
        missing = required.difference(p)
        if missing: raise ValueError("missing snapshot fields: %s" % ", ".join(sorted(missing)))
        if p["schema_version"] != CURRENT_SCHEMA_VERSION: raise ValueError("snapshot was not migrated to current schema")
        if not isinstance(p["revision"], int) or isinstance(p["revision"], bool) or p["revision"] < 1: raise ValueError("revision must be a positive integer")
        room, sophia, meta = p["room"], p["sophia"], p["metadata"]
        if not isinstance(room, dict) or not isinstance(room.get("room_id"), str) or not isinstance(room.get("state"), dict): raise ValueError("room must contain room_id and object state")
        if not isinstance(room.get("participants"), list) or not isinstance(room.get("event_sequence"), int) or isinstance(room.get("event_sequence"), bool) or room["event_sequence"] < 0: raise ValueError("room participants/event_sequence are invalid")
        if not isinstance(sophia, dict) or not isinstance(sophia.get("state"), dict) or not isinstance(sophia.get("verification_history"), list): raise ValueError("Sophia state or verification_history is invalid")
        if not isinstance(meta, dict) or not isinstance(meta.get("logical_clock"), int) or isinstance(meta.get("logical_clock"), bool) or meta["logical_clock"] < 0: raise ValueError("metadata.logical_clock is invalid")
