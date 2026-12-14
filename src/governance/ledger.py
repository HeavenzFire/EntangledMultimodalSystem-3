"""Append-only JSONL ledger with per-event SHA-256 hash chaining."""
import hashlib
import json
import os
import threading
from pathlib import Path

GENESIS = "0" * 64

def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

class LedgerIntegrityError(RuntimeError):
    pass

class EventLedger:
    """Serializes writers using this ledger instance's thread lock; not a distributed store."""
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read_events(self):
        if not self.path.exists():
            return []
        events = []
        with self.path.open("r", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise LedgerIntegrityError(f"invalid JSON at line {number}") from exc
        return events

    def verify(self):
        previous = GENESIS
        for sequence, event in enumerate(self.read_events(), 1):
            body = {k: v for k, v in event.items() if k != "event_hash"}
            if event.get("sequence") != sequence:
                raise LedgerIntegrityError(f"sequence mismatch at event {sequence}")
            if event.get("previous_hash") != previous:
                raise LedgerIntegrityError(f"broken chain at event {sequence}")
            expected = sha256_text(canonical_json(body))
            if event.get("event_hash") != expected:
                raise LedgerIntegrityError(f"hash mismatch at event {sequence}")
            previous = expected
        return True

    def append(self, event_type, payload):
        if not event_type.strip():
            raise ValueError("event_type is required")
        with self._lock:
            self.verify()
            events = self.read_events()
            previous = events[-1]["event_hash"] if events else GENESIS
            body = {"sequence": len(events) + 1, "event_type": event_type,
                    "payload": payload, "previous_hash": previous}
            event = {**body, "event_hash": sha256_text(canonical_json(body))}
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(canonical_json(event) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            return event

    def find(self, event_type, proposal_id):
        return [e for e in self.read_events()
                if e.get("event_type") == event_type
                and e.get("payload", {}).get("proposal_id") == proposal_id]
