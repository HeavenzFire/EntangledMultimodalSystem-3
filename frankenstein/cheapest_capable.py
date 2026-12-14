"""Cost-first, capability-safe model-seat selection.

This module selects a seat only. It never executes a model or retries another
seat after a failure. Prices are explicit registry inputs in micro-USD per
1,000 tokens; unknown prices are excluded rather than treated as free.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Mapping, Sequence


EVENT_SCHEMA = "heavenzfire.event.v1"


class Mode(str, Enum):
    OFFLINE = "offline"
    HYBRID = "hybrid"
    ONLINE = "online"


class Classification(str, Enum):
    PUBLIC = "public"
    PRIVATE = "private"
    RESTRICTED = "restricted"


class NoEligibleSeat(RuntimeError):
    """No seat satisfies capability, cost, availability, and consent policy."""


@dataclass(frozen=True)
class PricedSeat:
    seat_id: str
    provider: str
    model: str
    adapter_key: str
    local: bool
    tasks: frozenset[str]
    capabilities: frozenset[str]
    input_microusd_per_1k: int | None
    output_microusd_per_1k: int | None
    enabled: bool = True
    priority: int = 100


@dataclass(frozen=True)
class SelectionRequest:
    task_type: str = "general"
    required_capabilities: frozenset[str] = frozenset({"text"})
    mode: Mode = Mode.OFFLINE
    classification: Classification = Classification.PRIVATE
    allow_remote: bool = False
    remote_data_consent: bool = False
    estimated_input_tokens: int = 1000
    estimated_output_tokens: int = 500
    max_estimated_cost_microusd: int | None = None
    preferred_seat: str | None = None


@dataclass(frozen=True)
class Selection:
    seat_id: str
    provider: str
    model: str
    estimated_cost_microusd: int
    eligible_count: int
    event: Mapping[str, object]


def _projected_cost(seat: PricedSeat, request: SelectionRequest) -> int | None:
    if seat.input_microusd_per_1k is None or seat.output_microusd_per_1k is None:
        return None
    # Integer ceiling of token-weighted micro-USD; no floating-point ordering.
    numerator = (
        request.estimated_input_tokens * seat.input_microusd_per_1k
        + request.estimated_output_tokens * seat.output_microusd_per_1k
    )
    return (numerator + 999) // 1000


class CheapestCapableRouter:
    """Choose the lowest estimated-cost eligible seat with deterministic ties."""

    def __init__(
        self,
        seats: Sequence[PricedSeat],
        adapters: Mapping[str, object] | None = None,
        event_sink: Callable[[Mapping[str, object]], None] | None = None,
    ) -> None:
        ids = [s.seat_id for s in seats]
        if not seats or len(ids) != len(set(ids)):
            raise ValueError("seats must be non-empty and seat_id values unique")
        for seat in seats:
            if not seat.seat_id.strip() or not seat.model.strip():
                raise ValueError("seat_id and model must be non-empty")
            if seat.priority < 0:
                raise ValueError("priority must be non-negative")
            for rate in (seat.input_microusd_per_1k, seat.output_microusd_per_1k):
                if rate is not None and rate < 0:
                    raise ValueError("prices must be non-negative")
        self.seats = tuple(seats)
        self.adapters_supplied = adapters is not None
        self.adapters = dict(adapters or {})
        self.event_sink = event_sink
        self.events: list[dict[str, object]] = []

    def _record(self, request: SelectionRequest, decision: str, **fields: object) -> dict:
        event = {
            "schema": EVENT_SCHEMA,
            "event_type": "model.seat.cost_route",
            "occurred_at": datetime.now(timezone.utc).isoformat(),
            "task_type": request.task_type,
            "mode": request.mode.value,
            "classification": request.classification.value,
            "decision": decision,
            **fields,
        }
        self.events.append(event)
        if self.event_sink is not None:
            self.event_sink(dict(event))
        return event

    def select(self, request: SelectionRequest) -> Selection:
        if not isinstance(request.mode, Mode) or not isinstance(request.classification, Classification):
            raise ValueError("mode and classification must use their enum types")
        if request.estimated_input_tokens < 0 or request.estimated_output_tokens < 0:
            raise ValueError("estimated token counts must be non-negative")
        if request.max_estimated_cost_microusd is not None and request.max_estimated_cost_microusd < 0:
            raise ValueError("maximum estimated cost must be non-negative")

        eligible: list[tuple[PricedSeat, int]] = []
        for seat in self.seats:
            if not seat.enabled or request.task_type not in seat.tasks:
                continue
            if not request.required_capabilities.issubset(seat.capabilities):
                continue
            if request.mode == Mode.OFFLINE and not seat.local:
                continue
            if request.mode == Mode.ONLINE and seat.local:
                continue
            if not seat.local:
                if not request.allow_remote:
                    continue
                if request.classification != Classification.PUBLIC and not request.remote_data_consent:
                    continue
            if self.adapters_supplied and seat.adapter_key not in self.adapters:
                continue
            cost = _projected_cost(seat, request)
            if cost is None:
                continue
            if request.max_estimated_cost_microusd is not None and cost > request.max_estimated_cost_microusd:
                continue
            eligible.append((seat, cost))

        if not eligible:
            self._record(request, "DENY", reason="no_priced_seat_satisfies_policy_capability_and_availability",
                         eligible_count=0)
            raise NoEligibleSeat("no priced seat satisfies policy, capability, and availability")

        preferred = [item for item in eligible if item[0].seat_id == request.preferred_seat]
        pool = preferred or eligible
        seat, cost = min(
            pool,
            key=lambda item: (
                item[1],
                0 if request.mode == Mode.HYBRID and item[0].local else 1,
                item[0].priority,
                item[0].seat_id,
            ),
        )
        event = self._record(
            request, "ALLOW", reason="preferred_eligible_seat" if preferred else "lowest_estimated_cost",
            seat_id=seat.seat_id, provider=seat.provider, model=seat.model,
            local=seat.local, estimated_cost_microusd=cost, eligible_count=len(eligible),
        )
        return Selection(seat.seat_id, seat.provider, seat.model, cost, len(eligible), event)

    def get_adapter(self, selection: Selection) -> object:
        """Resolve the selected adapter; no alternate-seat retry is performed."""
        seat = next((s for s in self.seats if s.seat_id == selection.seat_id), None)
        if seat is None or not self.adapters_supplied or seat.adapter_key not in self.adapters:
            raise NoEligibleSeat("selected adapter is not registered")
        return self.adapters[seat.adapter_key]
