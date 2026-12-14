"""Policy-first workspace runtime. No network or process execution is performed here."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable, Mapping, Optional, Sequence, Tuple


class Decision(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


@dataclass(frozen=True)
class WorkspaceConfig:
    name: str = "HeavenzFire Sovereign Workspace"
    mode: str = "offline"
    data_root: str = "./.heavenzfire"
    telemetry_enabled: bool = False
    advertisements_enabled: bool = False
    data_extraction_enabled: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"offline", "local", "online"}:
            raise ValueError("mode must be offline, local, or online")
        if self.telemetry_enabled or self.advertisements_enabled or self.data_extraction_enabled:
            raise ValueError("sovereign defaults prohibit telemetry, advertisements, and data extraction")


@dataclass(frozen=True)
class ModelSeat:
    seat_id: str
    provider: str
    model: str
    locality: str = "local"
    capabilities: Tuple[str, ...] = ()
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.seat_id.strip() or not self.provider.strip() or not self.model.strip():
            raise ValueError("seat_id, provider, and model are required")
        if self.locality not in {"local", "remote"}:
            raise ValueError("locality must be local or remote")


class ModelRoster:
    """A registry, not a model executor. Adapters must be separately permissioned."""

    def __init__(self, seats: Iterable[ModelSeat] = ()) -> None:
        self._seats = {}
        for seat in seats:
            self.register(seat)

    def register(self, seat: ModelSeat) -> None:
        if seat.seat_id in self._seats:
            raise ValueError("duplicate model seat: " + seat.seat_id)
        self._seats[seat.seat_id] = seat

    def list_seats(self) -> Tuple[ModelSeat, ...]:
        return tuple(self._seats[key] for key in sorted(self._seats))

    def select(self, capability: Optional[str], mode: str, remote_consent: bool = False) -> Tuple[ModelSeat, ...]:
        if mode not in {"offline", "local", "online"}:
            raise ValueError("invalid workspace mode")
        selected = []
        for seat in self.list_seats():
            if not seat.enabled:
                continue
            if capability and capability not in seat.capabilities:
                continue
            if mode == "offline" and seat.locality != "local":
                continue
            if seat.locality == "remote" and (mode != "online" or not remote_consent):
                continue
            selected.append(seat)
        return tuple(selected)


class PolicyEngine:
    """Fail-closed policy gate. Unknown actions abstain; remote and high-impact actions need consent."""

    SAFE_LOCAL_ACTIONS = frozenset({"workspace.status", "models.list", "ledger.verify", "workspace.help"})

    def evaluate(
        self,
        action: str,
        *,
        mode: str = "offline",
        remote: bool = False,
        explicit_consent: bool = False,
        high_impact: bool = False,
        human_approval: bool = False,
    ) -> Decision:
        if mode not in {"offline", "local", "online"}:
            return Decision.DENY
        if not action or not isinstance(action, str):
            return Decision.DENY
        if remote and (mode != "online" or not explicit_consent):
            return Decision.DENY
        if high_impact and not human_approval:
            return Decision.ABSTAIN
        if action in self.SAFE_LOCAL_ACTIONS and not remote and not high_impact:
            return Decision.ALLOW
        return Decision.ABSTAIN


@dataclass
class WorkspaceRuntime:
    config: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    roster: ModelRoster = field(default_factory=ModelRoster)
    policy: PolicyEngine = field(default_factory=PolicyEngine)

    def status(self) -> Mapping[str, object]:
        return {
            "name": self.config.name,
            "mode": self.config.mode,
            "model_seats": len(self.roster.list_seats()),
            "telemetry": False,
            "advertisements": False,
            "data_extraction": False,
        }

    def available_models(self, capability: Optional[str] = None, remote_consent: bool = False) -> Sequence[ModelSeat]:
        return self.roster.select(capability, self.config.mode, remote_consent)
