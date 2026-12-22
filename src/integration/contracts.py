"""Stable, dependency-light contracts for composing HeavenzFire subsystems."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, runtime_checkable

class ComponentState(str, Enum):
    REGISTERED = "registered"
    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    FAILED = "failed"
    STOPPED = "stopped"

@dataclass(frozen=True)
class ComponentHealth:
    healthy: bool
    detail: str = ""
    checks: Mapping[str, bool] = field(default_factory=dict)

@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    version: str
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        if not self.component_id or self.component_id.strip() != self.component_id:
            raise ValueError("component_id must be a non-empty trimmed string")
        if not self.version:
            raise ValueError("version is required")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if len(set(self.requires)) != len(self.requires):
            raise ValueError("requires contains duplicates")
        if len(set(self.provides)) != len(self.provides):
            raise ValueError("provides contains duplicates")

@runtime_checkable
class Component(Protocol):
    spec: ComponentSpec
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def health(self) -> ComponentHealth: ...
    async def invoke(self, operation: str, payload: Mapping[str, Any]) -> Any: ...

class IntegrationError(RuntimeError): pass
class DependencyError(IntegrationError): pass
class CapabilityError(IntegrationError): pass
class LifecycleError(IntegrationError): pass
