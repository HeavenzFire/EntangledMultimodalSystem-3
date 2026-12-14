"""Consent-gated, hybrid pose events for the Unified Field.

The protocol transports derived landmarks only; camera frames and raw imagery are
never accepted or written. Local append-only persistence is authoritative.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Protocol

SCHEMA = "heavenzfire.event.v1"
POSE_EVENT_TYPE = "pose.frame"
MAX_LANDMARKS = 128
MAX_ACTOR_ID = 128
MAX_FRAME_ID = 128


class PoseProtocolError(ValueError):
    """Invalid, unsafe, or out-of-order pose input."""


@dataclass(frozen=True)
class Landmark:
    name: str
    x: float
    y: float
    confidence: float
    z: Optional[float] = None

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name or len(self.name) > 64:
            raise PoseProtocolError("landmark name must be 1..64 characters")
        for key, value in (("x", self.x), ("y", self.y), ("confidence", self.confidence)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise PoseProtocolError(f"{key} must be a finite number")
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise PoseProtocolError("x and y must be normalized to [0, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise PoseProtocolError("confidence must be in [0, 1]")
        if self.z is not None and (
            isinstance(self.z, bool) or not isinstance(self.z, (int, float)) or not math.isfinite(self.z)
        ):
            raise PoseProtocolError("z must be finite when supplied")


@dataclass(frozen=True)
class PoseFrame:
    actor_id: str
    session_id: str
    frame_id: str
    sequence: int
    captured_at: str
    landmarks: tuple[Landmark, ...]
    consent_granted: bool = False
    purpose: str = "avatar_animation"

    def validate(self) -> None:
        for key, value, limit in (
            ("actor_id", self.actor_id, MAX_ACTOR_ID),
            ("session_id", self.session_id, MAX_ACTOR_ID),
            ("frame_id", self.frame_id, MAX_FRAME_ID),
        ):
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise PoseProtocolError(f"{key} must be a non-empty string of at most {limit} characters")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise PoseProtocolError("sequence must be a non-negative integer")
        if self.consent_granted is not True:
            raise PoseProtocolError("explicit consent is required")
        if self.purpose != "avatar_animation":
            raise PoseProtocolError("purpose is not allowlisted")
        if not isinstance(self.captured_at, str):
            raise PoseProtocolError("captured_at must be an ISO-8601 UTC timestamp")
        try:
            timestamp = datetime.fromisoformat(self.captured_at.replace("Z", "+00:00"))
        except ValueError:
            raise PoseProtocolError("captured_at must be an ISO-8601 UTC timestamp") from None
        if timestamp.tzinfo is None or timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
            raise PoseProtocolError("captured_at must include UTC timezone")
        if not isinstance(self.landmarks, tuple) or not self.landmarks or len(self.landmarks) > MAX_LANDMARKS:
            raise PoseProtocolError(f"landmarks must contain 1..{MAX_LANDMARKS} entries")
        names = set()
        for landmark in self.landmarks:
            if not isinstance(landmark, Landmark):
                raise PoseProtocolError("landmarks must be Landmark values")
            landmark.validate()
            if landmark.name in names:
                raise PoseProtocolError("landmark names must be unique")
            names.add(landmark.name)


class EventPublisher(Protocol):
    """Online adapter; implementations must treat event_id as an idempotency key."""
    def publish(self, event: Mapping[str, object]) -> None: ...


class PoseEventLedger:
    """Append-only local JSONL ledger with a SHA-256 hash chain."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = "0" * 64
        self._event_ids: set[str] = set()
        if self.path.exists():
            for row in self.path.read_text(encoding="utf-8").splitlines():
                record = json.loads(row)
                supplied = record.pop("record_hash", None)
                canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                expected = hashlib.sha256((record["previous_hash"] + canonical).encode("utf-8")).hexdigest()
                if supplied != expected or record["previous_hash"] != self._last_hash:
                    raise PoseProtocolError("ledger integrity or ordering check failed")
                event_id = str(record["event"]["event_id"])
                if event_id in self._event_ids:
                    raise PoseProtocolError("duplicate event_id in local ledger")
                self._event_ids.add(event_id)
                self._last_hash = supplied

    def iter_events(self):
        if not self.path.exists():
            return
        for row in self.path.read_text(encoding="utf-8").splitlines():
            yield json.loads(row)["event"]

    def append(self, event: Mapping[str, object]) -> bool:
        event_id = str(event["event_id"])
        if event_id in self._event_ids:
            return False
        record = {"previous_hash": self._last_hash, "event": dict(event)}
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        record["record_hash"] = hashlib.sha256((self._last_hash + canonical).encode("utf-8")).hexdigest()
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            raise
        self._event_ids.add(event_id)
        self._last_hash = record["record_hash"]
        return True


class HybridPoseBridge:
    """Local-first pose event bridge; remote failure never blocks local capture."""

    def __init__(
        self,
        ledger: PoseEventLedger,
        publisher: Optional[EventPublisher] = None,
        pending_path: Optional[str | Path] = None,
    ):
        self.ledger = ledger
        self.publisher = publisher
        self.pending_path = Path(pending_path) if pending_path else ledger.path.with_suffix(".pending.jsonl")
        self._last_sequence: dict[tuple[str, str], int] = {}
        # Rebuild replay guards from the durable ledger after process restart.
        for event in self.ledger.iter_events():
            key = (str(event["actor_id"]), str(event["session_id"]))
            self._last_sequence[key] = max(
                self._last_sequence.get(key, -1), int(event["sequence"])
            )

    def _queue(self, event: Mapping[str, object]) -> None:
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.pending_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event), sort_keys=True, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def emit(self, frame: PoseFrame) -> dict[str, str]:
        frame.validate()
        key = (frame.actor_id, frame.session_id)
        previous = self._last_sequence.get(key, -1)
        if frame.sequence <= previous:
            raise PoseProtocolError("replayed or out-of-order frame sequence")
        body = {
            "schema": SCHEMA,
            "event_type": POSE_EVENT_TYPE,
            "actor_id": frame.actor_id,
            "session_id": frame.session_id,
            "frame_id": frame.frame_id,
            "sequence": frame.sequence,
            "captured_at": frame.captured_at,
            "purpose": frame.purpose,
            "consent": {"granted": True},
            "data": {"landmarks": [asdict(point) for point in frame.landmarks]},
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        event = {**body, "event_id": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}
        self.ledger.append(event)
        self._last_sequence[key] = frame.sequence
        if self.publisher is None:
            self._queue(event)
            return {"event_id": event["event_id"], "delivery": "queued_offline"}
        try:
            self.publisher.publish(event)
            return {"event_id": event["event_id"], "delivery": "replicated"}
        except Exception:
            self._queue(event)
            return {"event_id": event["event_id"], "delivery": "queued_after_remote_failure"}

    def flush_pending(self) -> int:
        if self.publisher is None or not self.pending_path.exists():
            return 0
        lines = self.pending_path.read_text(encoding="utf-8").splitlines()
        remaining = []
        sent = 0
        for line in lines:
            event = json.loads(line)
            try:
                self.publisher.publish(event)
                sent += 1
            except Exception:
                remaining.append(line)
        if remaining:
            fd, temp_name = tempfile.mkstemp(prefix=self.pending_path.name, dir=str(self.pending_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write("\n".join(remaining) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_name, self.pending_path)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
        else:
            self.pending_path.unlink(missing_ok=True)
        return sent
