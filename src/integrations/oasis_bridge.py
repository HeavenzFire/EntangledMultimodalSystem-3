"""Oasis Bridge: consent-gated local/online interoperability.

The bridge is deliberately transport-agnostic and uses only the Python standard
library. In hybrid mode events are recorded locally first; remote delivery is
opt-in, independently authorized, and limited to explicitly public events.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol


EVENT_SCHEMA = "heavenzfire.event.v1"
MAX_EVENT_BYTES = 65_536


class BridgeError(Exception):
    """Base exception for bridge failures."""


class AuthorizationError(BridgeError):
    """Raised when an operation is not explicitly authorized."""


class EventValidationError(BridgeError):
    """Raised when an event violates the shared event contract."""


class DeliveryError(BridgeError):
    """Raised when a transport cannot accept an event."""


class BridgeMode(str, Enum):
    HYBRID = "hybrid"
    OFFLINE = "offline"
    ONLINE = "online"


class DataClass(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    RESTRICTED = "restricted"


@dataclass(frozen=True)
class OasisEvent:
    event_id: str
    event_type: str
    payload: Mapping[str, Any]
    source: str
    classification: DataClass = DataClass.INTERNAL
    schema: str = EVENT_SCHEMA
    occurred_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def canonical_bytes(self) -> bytes:
        """Return stable UTF-8 JSON for hashing and transport."""
        return json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")


class EventTransport(Protocol):
    def send(self, event: OasisEvent) -> None:
        """Deliver one event or raise an exception."""


Authorization = Callable[[OasisEvent, str], bool]


class HashChainLedger:
    """Append-only in-memory evidence ledger; not a durable database."""

    def __init__(self) -> None:
        self._records: List[Dict[str, str]] = []
        self._lock = threading.Lock()

    def append(self, event: OasisEvent) -> str:
        with self._lock:
            previous = self._records[-1]["hash"] if self._records else "0" * 64
            event_digest = hashlib.sha256(event.canonical_bytes()).hexdigest()
            digest = hashlib.sha256(
                previous.encode() + event_digest.encode()
            ).hexdigest()
            self._records.append({
                "event_id": event.event_id,
                "event_digest": event_digest,
                "previous_hash": previous,
                "hash": digest,
            })
            return digest

    def verify(self) -> bool:
        with self._lock:
            previous = "0" * 64
            for record in self._records:
                if record["previous_hash"] != previous:
                    return False
                expected = hashlib.sha256(
                    previous.encode() + record["event_digest"].encode()
                ).hexdigest()
                if record["hash"] != expected:
                    return False
                previous = record["hash"]
            return True

    def snapshot(self) -> List[Dict[str, str]]:
        with self._lock:
            return [dict(record) for record in self._records]


class OasisBridge:
    """Consent-gated bridge between local and optional online systems.

    Hybrid mode always records locally before attempting remote delivery.
    Remote delivery requires both allow_remote=True and a positive authorization
    decision for the specific event and destination. Internal and restricted data are local-only.
    Failed remote sends remain queued in memory for explicit retry.
    """

    def __init__(
        self,
        *,
        mode: BridgeMode = BridgeMode.HYBRID,
        local_transport: Optional[EventTransport] = None,
        remote_transport: Optional[EventTransport] = None,
        allow_remote: bool = False,
    ) -> None:
        self.mode = BridgeMode(mode)
        self.local_transport = local_transport
        self.remote_transport = remote_transport
        self.allow_remote = bool(allow_remote)
        self.ledger = HashChainLedger()
        self._seen: set[str] = set()
        self._pending: List[OasisEvent] = []
        self._lock = threading.RLock()

    @staticmethod
    def validate(event: OasisEvent) -> None:
        if not isinstance(event, OasisEvent):
            raise EventValidationError("event must be an OasisEvent")
        if event.schema != EVENT_SCHEMA:
            raise EventValidationError("unsupported event schema")
        for name, value in (
            ("event_id", event.event_id),
            ("event_type", event.event_type),
            ("source", event.source),
        ):
            if not isinstance(value, str) or not value.strip():
                raise EventValidationError(name + " must be a non-empty string")
            if len(value) > 200:
                raise EventValidationError(name + " exceeds 200 characters")
        if not isinstance(event.payload, Mapping):
            raise EventValidationError("payload must be a mapping")
        if not isinstance(event.classification, DataClass):
            raise EventValidationError("classification must be a DataClass")
        if not isinstance(event.occurred_at, str) or not event.occurred_at.strip():
            raise EventValidationError("occurred_at must be a non-empty string")
        try:
            encoded = event.canonical_bytes()
        except (TypeError, ValueError) as exc:
            raise EventValidationError("payload must contain JSON-safe values") from exc
        if len(encoded) > MAX_EVENT_BYTES:
            raise EventValidationError("event exceeds the 65536-byte limit")

    def publish(self, event: OasisEvent, authorize: Authorization) -> str:
        """Validate, authorize, record locally, then optionally deliver remotely."""
        self.validate(event)
        if not callable(authorize):
            raise AuthorizationError("an authorization callback is required")
        with self._lock:
            if event.event_id in self._seen:
                raise EventValidationError("duplicate event_id")
            if not authorize(event, "local"):
                raise AuthorizationError("local publication denied")

            if self.mode in (BridgeMode.HYBRID, BridgeMode.OFFLINE):
                # Complete local delivery before committing ledger/idempotency state.
                # A local transport failure is therefore safe to retry.
                if self.local_transport is not None:
                    self.local_transport.send(event)
                self.ledger.append(event)

            remote_requested = self.mode in (BridgeMode.HYBRID, BridgeMode.ONLINE)
            if remote_requested:
                if (
                    self.allow_remote
                    and self.remote_transport is not None
                    and event.classification == DataClass.PUBLIC
                    and authorize(event, "remote")
                ):
                    try:
                        self.remote_transport.send(event)
                    except Exception as exc:
                        self._pending.append(event)
                        self._seen.add(event.event_id)
                        raise DeliveryError("remote delivery failed; event queued") from exc
                elif self.mode == BridgeMode.ONLINE:
                    raise AuthorizationError("online delivery is not enabled or authorized")
            self._seen.add(event.event_id)
            return event.event_id

    def flush(self, authorize: Authorization) -> int:
        """Retry queued remote events; denied events remain queued."""
        if not callable(authorize):
            raise AuthorizationError("an authorization callback is required")
        if not self.allow_remote or self.remote_transport is None:
            return 0
        delivered = 0
        with self._lock:
            remaining: List[OasisEvent] = []
            for event in self._pending:
                if event.classification != DataClass.PUBLIC:
                    continue
                if not authorize(event, "remote"):
                    remaining.append(event)
                    continue
                try:
                    self.remote_transport.send(event)
                    delivered += 1
                except Exception:
                    remaining.append(event)
            self._pending = remaining
        return delivered

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def seen_count(self) -> int:
        with self._lock:
            return len(self._seen)
