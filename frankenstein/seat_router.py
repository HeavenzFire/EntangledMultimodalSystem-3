"""Policy-first, deterministic model-seat selection for Frankenstein.

Routing is selection only: it never silently retries another seat after a model
call fails. Remote execution requires explicit request-level authorization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Mapping, Sequence


EVENT_SCHEMA = "heavenzfire.event.v1"


class ExecutionMode(str, Enum):
    OFFLINE = "offline"
    HYBRID = "hybrid"
    ONLINE = "online"


class DataClassification(str, Enum):
    PUBLIC = "public"
    PRIVATE = "private"
    RESTRICTED = "restricted"


class RouteDenied(RuntimeError):
    """Raised when policy or capability constraints leave no eligible seat."""


@dataclass(frozen=True)
class ModelSeat:
    """A named model endpoint and the capabilities it advertises."""

    seat_id: str
    provider: str
    model: str
    adapter_key: str
    local: bool
    tasks: frozenset[str] = frozenset({"general"})
    capabilities: frozenset[str] = frozenset({"text"})
    cost_tier: int = 0
    priority: int = 100
    enabled: bool = True


@dataclass(frozen=True)
class RouteRequest:
    task_type: str = "general"
    required_capabilities: frozenset[str] = frozenset({"text"})
    mode: ExecutionMode = ExecutionMode.OFFLINE
    data_classification: DataClassification = DataClassification.PRIVATE
    allow_remote: bool = False
    remote_data_consent: bool = False
    max_cost_tier: int = 0
    preferred_seat: str | None = None


@dataclass(frozen=True)
class RouteDecision:
    allowed: bool
    seat_id: str | None
    provider: str | None
    model: str | None
    mode: str
    reason: str
    event: Mapping[str, object]


@dataclass
class EventLedger:
    """In-memory event sink; callers may supply a durable append-only sink."""

    events: list[dict] = field(default_factory=list)

    def append(self, event: Mapping[str, object]) -> None:
        self.events.append(dict(event))


def _event(event_type: str, request: RouteRequest, **fields: object) -> dict:
    return {
        "schema": EVENT_SCHEMA,
        "event_type": event_type,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "task_type": request.task_type,
        "mode": request.mode.value,
        "data_classification": request.data_classification.value,
        **fields,
    }


class ModelSeatRouter:
    """Deterministic, deny-by-default routing with explicit remote consent.

    No prompt, response, credential, or endpoint URL is written to the ledger.
    The optional event sink receives routing metadata only.
    """

    def __init__(
        self,
        seats: Sequence[ModelSeat],
        adapters: Mapping[str, object] | None = None,
        event_sink: Callable[[Mapping[str, object]], None] | None = None,
    ) -> None:
        if not seats:
            raise ValueError("at least one model seat is required")
        ids = [seat.seat_id for seat in seats]
        if len(ids) != len(set(ids)):
            raise ValueError("seat_id values must be unique")
        if any(not seat.seat_id.strip() or not seat.model.strip() for seat in seats):
            raise ValueError("seat_id and model must be non-empty")
        if any(seat.cost_tier < 0 or seat.priority < 0 for seat in seats):
            raise ValueError("cost_tier and priority must be non-negative")
        self.seats = tuple(seats)
        self.adapters_supplied = adapters is not None
        self.adapters = dict(adapters or {})
        self.ledger = EventLedger()
        self.event_sink = event_sink

    def _record(self, event: dict) -> None:
        self.ledger.append(event)
        if self.event_sink is not None:
            self.event_sink(dict(event))

    def route(self, request: RouteRequest) -> RouteDecision:
        if not isinstance(request.mode, ExecutionMode):
            raise ValueError("mode must be an ExecutionMode")
        if not isinstance(request.data_classification, DataClassification):
            raise ValueError("data_classification must be a DataClassification")
        if request.max_cost_tier < 0:
            raise ValueError("max_cost_tier must be non-negative")

        candidates = []
        for seat in self.seats:
            if not seat.enabled or request.task_type not in seat.tasks:
                continue
            if not request.required_capabilities.issubset(seat.capabilities):
                continue
            if seat.cost_tier > request.max_cost_tier:
                continue
            if request.mode == ExecutionMode.OFFLINE and not seat.local:
                continue
            if request.mode == ExecutionMode.ONLINE and seat.local:
                continue
            if request.mode == ExecutionMode.HYBRID and not seat.local:
                if not request.allow_remote:
                    continue
            if not seat.local:
                if not request.allow_remote:
                    continue
                if request.data_classification != DataClassification.PUBLIC:
                    if not request.remote_data_consent:
                        continue
            if self.adapters_supplied and seat.adapter_key not in self.adapters:
                continue
            candidates.append(seat)

        if not candidates:
            reason = "no_seat_satisfies_policy_capability_and_availability"
            event = _event(
                "model.seat.route_denied",
                request,
                decision="DENY",
                reason=reason,
                eligible_count=0,
            )
            self._record(event)
            raise RouteDenied(reason)

        preferred = [seat for seat in candidates if seat.seat_id == request.preferred_seat]
        pool = preferred or candidates
        selected = min(
            pool,
            key=lambda seat: (
                seat.priority,
                0 if request.mode == ExecutionMode.HYBRID and seat.local else 1,
                seat.cost_tier,
                seat.seat_id,
            ),
        )
        reason = "preferred_eligible_seat" if preferred else "lowest_priority_eligible_seat"
        event = _event(
            "model.seat.routed",
            request,
            decision="ALLOW",
            reason=reason,
            seat_id=selected.seat_id,
            provider=selected.provider,
            model=selected.model,
            adapter_key=selected.adapter_key,
            local=selected.local,
            cost_tier=selected.cost_tier,
            eligible_count=len(candidates),
        )
        self._record(event)
        return RouteDecision(
            allowed=True,
            seat_id=selected.seat_id,
            provider=selected.provider,
            model=selected.model,
            mode=request.mode.value,
            reason=reason,
            event=event,
        )

    def get_adapter(self, decision: RouteDecision) -> object:
        """Resolve only the adapter selected by a prior allowed decision."""
        if not decision.allowed or decision.seat_id is None:
            raise RouteDenied("cannot resolve an adapter for a denied route")
        seat = next((item for item in self.seats if item.seat_id == decision.seat_id), None)
        if seat is None or seat.adapter_key not in self.adapters:
            raise RouteDenied("selected adapter is not registered")
        return self.adapters[seat.adapter_key]
