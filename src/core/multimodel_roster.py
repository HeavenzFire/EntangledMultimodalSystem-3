"""Provider-neutral, fail-closed multi-model roster for HeavenzFire.

This module selects model seats; it does not grant models guardian authority.
Provider adapters are injected by the host and are never created implicitly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import re
import threading
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


EVENT_SCHEMA = "heavenzfire.event.v1"
_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")
_LOCALITIES = frozenset(("local", "offline", "online"))
_CLASSIFICATIONS = frozenset(("public", "internal", "restricted", "child_sensitive"))
_TRUST_STATES = frozenset(("verified", "unverified", "quarantined"))
_PRIVACY_TIERS = frozenset(("local_only", "no_training", "standard"))


class RosterError(ValueError):
    """Base error for invalid roster operations."""


class NoEligibleModel(RosterError):
    """Raised when policy leaves no eligible model seat."""


class ProviderExecutionError(RuntimeError):
    """Raised when an injected provider adapter fails."""


@dataclass(frozen=True)
class ModelSeat:
    """Declarative model metadata. No credentials or prompts belong here."""

    seat_id: str
    provider: str
    model: str
    locality: str
    capabilities: Tuple[str, ...] = ()
    modalities: Tuple[str, ...] = ("text",)
    trust_state: str = "unverified"
    privacy_tier: str = "standard"
    enabled: bool = True
    max_context_tokens: int = 0
    tags: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, value in (("seat_id", self.seat_id), ("provider", self.provider),
                            ("model", self.model)):
            if not isinstance(value, str) or not _ID_RE.fullmatch(value):
                raise RosterError("invalid " + name)
        if self.locality not in _LOCALITIES:
            raise RosterError("locality must be local, offline, or online")
        if self.trust_state not in _TRUST_STATES:
            raise RosterError("invalid trust_state")
        if self.privacy_tier not in _PRIVACY_TIERS:
            raise RosterError("invalid privacy_tier")
        if self.max_context_tokens < 0:
            raise RosterError("max_context_tokens cannot be negative")
        for collection_name, values in (("capabilities", self.capabilities),
                                        ("modalities", self.modalities),
                                        ("tags", self.tags)):
            if not isinstance(values, tuple) or any(
                not isinstance(v, str) or not v or len(v) > 64 for v in values
            ):
                raise RosterError(collection_name + " must be a tuple of non-empty strings")


@dataclass(frozen=True)
class RoutingRequest:
    """Minimum metadata required to select a model without exposing task content."""

    required_capabilities: Tuple[str, ...] = ()
    required_modalities: Tuple[str, ...] = ("text",)
    locality: str = "any"
    classification: str = "internal"
    allow_remote: bool = False
    require_verified: bool = True

    def __post_init__(self) -> None:
        if self.locality not in ("any",) + tuple(_LOCALITIES):
            raise RosterError("invalid requested locality")
        if self.classification not in _CLASSIFICATIONS:
            raise RosterError("invalid classification")
        if any(not isinstance(x, str) or not x for x in
               self.required_capabilities + self.required_modalities):
            raise RosterError("requested capabilities and modalities must be non-empty strings")


@dataclass(frozen=True)
class EventRecord:
    schema: str
    event_id: str
    event_type: str
    occurred_at: str
    actor: str
    subject: str
    outcome: str
    details: Mapping[str, Any]
    previous_hash: str
    record_hash: str


class EventLedger:
    """Append-only, hash-chained event ledger; stores metadata, never prompt bodies."""

    def __init__(self) -> None:
        self._records: List[EventRecord] = []
        self._lock = threading.RLock()

    @staticmethod
    def _canonical(value: Mapping[str, Any]) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False)

    def append(self, event_type: str, actor: str, subject: str,
               outcome: str, details: Optional[Mapping[str, Any]] = None) -> EventRecord:
        for label, value in (("event_type", event_type), ("actor", actor),
                             ("subject", subject), ("outcome", outcome)):
            if not isinstance(value, str) or not value or len(value) > 128:
                raise RosterError("invalid " + label)
        safe_details = dict(details or {})
        # The ledger accepts JSON-compatible metadata only. Callers must not pass
        # prompts, completions, credentials, or personal data.
        try:
            canonical_details = json.loads(self._canonical(safe_details))
        except (TypeError, ValueError) as exc:
            raise RosterError("event details must be finite JSON data") from exc
        with self._lock:
            previous = self._records[-1].record_hash if self._records else "0" * 64
            occurred_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            event_id = hashlib.sha256(
                (previous + occurred_at + event_type + subject).encode("utf-8")
            ).hexdigest()
            payload = {
                "schema": EVENT_SCHEMA, "event_id": event_id,
                "event_type": event_type, "occurred_at": occurred_at,
                "actor": actor, "subject": subject, "outcome": outcome,
                "details": canonical_details, "previous_hash": previous,
            }
            record_hash = hashlib.sha256(self._canonical(payload).encode("utf-8")).hexdigest()
            record = EventRecord(record_hash=record_hash, **payload)
            self._records.append(record)
            return record

    def snapshot(self) -> Tuple[EventRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def verify(self) -> bool:
        with self._lock:
            previous = "0" * 64
            for record in self._records:
                if record.schema != EVENT_SCHEMA or record.previous_hash != previous:
                    return False
                payload = asdict(record)
                payload.pop("record_hash")
                expected = hashlib.sha256(self._canonical(payload).encode("utf-8")).hexdigest()
                if not hmac.compare_digest(expected, record.record_hash):
                    return False
                previous = record.record_hash
            return True


@dataclass(frozen=True)
class Selection:
    seat_id: str
    provider: str
    model: str
    reason: str


class MultiModelRoster:
    """Deterministic, policy-gated registry for local/offline/online model seats."""

    def __init__(self, ledger: Optional[EventLedger] = None) -> None:
        self.ledger = ledger or EventLedger()
        self._seats: Dict[str, ModelSeat] = {}
        self._adapters: Dict[str, Callable[[Any], Any]] = {}
        self._lock = threading.RLock()

    def register(self, seat: ModelSeat,
                 adapter: Optional[Callable[[Any], Any]] = None) -> None:
        if adapter is not None and not callable(adapter):
            raise RosterError("adapter must be callable")
        with self._lock:
            if seat.seat_id in self._seats:
                raise RosterError("seat already exists: " + seat.seat_id)
            self._seats[seat.seat_id] = seat
            if adapter is not None:
                self._adapters[seat.seat_id] = adapter
            self.ledger.append("roster.seat_registered", "roster", seat.seat_id,
                               "accepted", {"provider": seat.provider,
                                            "locality": seat.locality,
                                            "trust_state": seat.trust_state})

    def set_enabled(self, seat_id: str, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise RosterError("enabled must be boolean")
        with self._lock:
            seat = self._seats.get(seat_id)
            if seat is None:
                raise RosterError("unknown seat: " + str(seat_id))
            self._seats[seat_id] = ModelSeat(**{**asdict(seat), "enabled": enabled})
            self.ledger.append("roster.seat_status_changed", "guardian", seat_id,
                               "enabled" if enabled else "disabled")

    def quarantine(self, seat_id: str, reason_code: str) -> None:
        if not isinstance(reason_code, str) or not _ID_RE.fullmatch(reason_code):
            raise RosterError("reason_code must be a non-sensitive identifier")
        with self._lock:
            seat = self._seats.get(seat_id)
            if seat is None:
                raise RosterError("unknown seat: " + str(seat_id))
            self._seats[seat_id] = ModelSeat(**{
                **asdict(seat), "trust_state": "quarantined", "enabled": False
            })
            self.ledger.append("roster.seat_quarantined", "guardian", seat_id,
                               "blocked", {"reason_code": reason_code})

    def list_seats(self) -> Tuple[ModelSeat, ...]:
        with self._lock:
            return tuple(self._seats[key] for key in sorted(self._seats))

    @staticmethod
    def _eligible(seat: ModelSeat, request: RoutingRequest) -> bool:
        if not seat.enabled or seat.trust_state == "quarantined":
            return False
        if request.require_verified and seat.trust_state != "verified":
            return False
        if not set(request.required_capabilities).issubset(seat.capabilities):
            return False
        if not set(request.required_modalities).issubset(seat.modalities):
            return False
        if request.locality != "any" and seat.locality != request.locality:
            return False
        if seat.locality == "online" and not request.allow_remote:
            return False
        if request.classification in ("restricted", "child_sensitive"):
            if seat.locality == "online" or seat.privacy_tier != "local_only":
                return False
        if request.classification == "internal" and seat.locality == "online":
            if seat.privacy_tier == "standard":
                return False
        return True

    def select(self, request: RoutingRequest) -> Selection:
        with self._lock:
            candidates = [seat for seat in self._seats.values()
                          if self._eligible(seat, request)]
            if not candidates:
                self.ledger.append("roster.selection_denied", "guardian", "roster",
                                   "no_eligible_seat", {
                                       "classification": request.classification,
                                       "locality": request.locality,
                                       "required_capabilities": list(request.required_capabilities),
                                   })
                raise NoEligibleModel("no model seat satisfies guardian policy")
            # Stable order: prefer offline, then local, then online; then seat ID.
            rank = {"offline": 0, "local": 1, "online": 2}
            candidates.sort(key=lambda seat: (rank[seat.locality], seat.seat_id))
            chosen = candidates[0]
            self.ledger.append("roster.selection_made", "guardian", chosen.seat_id,
                               "selected", {"locality": chosen.locality,
                                            "classification": request.classification})
            return Selection(chosen.seat_id, chosen.provider, chosen.model,
                             "eligible under current guardian policy; deterministic priority")

    def invoke(self, request: RoutingRequest, payload: Any) -> Any:
        """Invoke an explicitly injected adapter; never logs payload or model output."""
        selection = self.select(request)
        with self._lock:
            adapter = self._adapters.get(selection.seat_id)
        if adapter is None:
            self.ledger.append("roster.invocation_denied", "guardian",
                               selection.seat_id, "adapter_missing")
            raise NoEligibleModel("selected seat has no configured provider adapter")
        try:
            result = adapter(payload)
        except Exception as exc:
            self.ledger.append("roster.invocation_failed", "provider_adapter",
                               selection.seat_id, "error",
                               {"error_type": type(exc).__name__})
            raise ProviderExecutionError("provider adapter failed") from exc
        self.ledger.append("roster.invocation_completed", "provider_adapter",
                           selection.seat_id, "returned")
        return result
