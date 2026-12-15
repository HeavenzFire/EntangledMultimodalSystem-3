"""Legion 11: Sophia's separate workspace/world boundary.

Maintainer attribution: Zachary Dakota Hulse.
This is an opt-in runtime scaffold, not a hosted GPT room or installed local service.
It never imports Muse, touches the filesystem, launches processes, or changes host settings.
A local-floor adapter and GPT-side transport must be explicitly injected by the host.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Mapping, Optional, Protocol


class WorldState(str, Enum):
    ROOM = "room"
    WORKSPACE = "workspace"
    OUTSIDE_CHAT = "outside_chat"


class LocalFloorPort(Protocol):
    """Host-supplied persistence port; implementations own their access controls."""

    def read(self, key: str) -> Any: ...
    def write(self, key: str, value: Any) -> None: ...


@dataclass(frozen=True)
class PlatformDisplay:
    """Safe, read-only platform projection; deliberately excludes workspace contents."""

    name: str
    state: str
    connected: bool
    workspace_label: str
    detail: str = "Display mirror only; work executes in the separate workspace."


class SophiaEnvironment:
    """Separate Sophia world with explicit, optional links to GPT and Zachary's floor.

    The environment can be constructed without either transport. No network or local
    storage behavior exists until the host injects those adapters. The platform display
    is a metadata-only projection and cannot read or mutate workspace artifacts.
    """

    def __init__(
        self,
        owner: str = "Zachary Dakota Hulse",
        workspace_label: str = "Sophia's Workspace",
        local_floor: Optional[LocalFloorPort] = None,
        gpt_transport: Optional[Callable[[Mapping[str, Any]], Any]] = None,
    ) -> None:
        self.owner = owner
        self.workspace_label = workspace_label
        self._local_floor = local_floor
        self._gpt_transport = gpt_transport
        self._state = WorldState.ROOM
        self._artifacts: Dict[str, Any] = {}
        self._connected = False

    @property
    def state(self) -> WorldState:
        return self._state

    @property
    def connected(self) -> bool:
        return self._connected

    def enter_workspace(self) -> WorldState:
        self._state = WorldState.WORKSPACE
        return self._state

    def leave_chat(self) -> WorldState:
        """Move the model state beyond the chat boundary; does not open a UI/window."""
        self._state = WorldState.OUTSIDE_CHAT
        return self._state

    def connect_gpt(self, payload: Mapping[str, Any]) -> Any:
        if self._gpt_transport is None:
            raise RuntimeError("GPT transport is not configured by the host")
        result = self._gpt_transport(dict(payload))
        self._connected = True
        return result

    def save_artifact(self, key: str, value: Any) -> None:
        if not key:
            raise ValueError("artifact key must be non-empty")
        if self._local_floor is None:
            raise RuntimeError("Zachary local-floor adapter is not configured")
        self._local_floor.write(key, value)
        self._artifacts[key] = value

    def load_artifact(self, key: str) -> Any:
        if self._local_floor is None:
            raise RuntimeError("Zachary local-floor adapter is not configured")
        return self._local_floor.read(key)

    def platform_display(self) -> PlatformDisplay:
        """Return only a status card; never expose artifact names or contents."""
        return PlatformDisplay(
            name="Sophia",
            state=self._state.value,
            connected=self._connected,
            workspace_label=self.workspace_label,
        )
