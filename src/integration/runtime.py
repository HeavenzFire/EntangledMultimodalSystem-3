"""Deterministic component registry and transactional async lifecycle manager."""
from __future__ import annotations
import asyncio
from dataclasses import dataclass
from typing import Any, Mapping
from .contracts import (CapabilityError, Component, ComponentHealth, ComponentState,
                        DependencyError, LifecycleError)

@dataclass(frozen=True)
class ComponentSnapshot:
    component_id: str
    state: ComponentState
    healthy: bool | None
    detail: str = ""

class IntegrationRuntime:
    """Owns component wiring; failed startup rolls back already-started peers."""
    def __init__(self) -> None:
        self._components: dict[str, Component] = {}
        self._states: dict[str, ComponentState] = {}
        self._start_order: list[str] = []
        self._lock = asyncio.Lock()

    def register(self, component: Component) -> None:
        key = component.spec.component_id
        if key in self._components:
            raise DependencyError(f"duplicate component: {key}")
        self._components[key] = component
        self._states[key] = ComponentState.REGISTERED

    def plan(self) -> tuple[str, ...]:
        for component in self._components.values():
            missing = set(component.spec.requires) - self._components.keys()
            if missing:
                raise DependencyError(f"{component.spec.component_id} requires missing components: {', '.join(sorted(missing))}")
        pending = {key: set(c.spec.requires) for key, c in self._components.items()}
        ordered: list[str] = []
        while pending:
            ready = sorted(key for key, deps in pending.items() if not deps)
            if not ready:
                raise DependencyError(f"dependency cycle detected among: {', '.join(sorted(pending))}")
            for key in ready:
                ordered.append(key)
                pending.pop(key)
            for deps in pending.values():
                deps.difference_update(ready)
        return tuple(ordered)

    async def start(self) -> tuple[str, ...]:
        async with self._lock:
            if self._start_order:
                return tuple(self._start_order)
            order = self.plan()
            started: list[str] = []
            current: str | None = None
            try:
                for current in order:
                    component = self._components[current]
                    self._states[current] = ComponentState.STARTING
                    await asyncio.wait_for(component.start(), component.spec.timeout_seconds)
                    health = await asyncio.wait_for(component.health(), component.spec.timeout_seconds)
                    if not health.healthy:
                        raise LifecycleError(f"{current} failed readiness: {health.detail}")
                    self._states[current] = ComponentState.READY
                    started.append(current)
                self._start_order = started
                return tuple(started)
            except BaseException:
                if current is not None:
                    self._states[current] = ComponentState.FAILED
                    # A start call may have partially acquired resources before failing.
                    if current not in started:
                        try:
                            await self._components[current].stop()
                            self._states[current] = ComponentState.STOPPED
                        except Exception:
                            pass
                for key in reversed(started):
                    try:
                        await self._components[key].stop()
                        self._states[key] = ComponentState.STOPPED
                    except Exception:
                        self._states[key] = ComponentState.FAILED
                self._start_order = []
                raise

    async def stop(self) -> tuple[str, ...]:
        async with self._lock:
            stopped: list[str] = []
            errors: list[str] = []
            for key in reversed(self._start_order):
                try:
                    await asyncio.wait_for(self._components[key].stop(), self._components[key].spec.timeout_seconds)
                    self._states[key] = ComponentState.STOPPED
                    stopped.append(key)
                except Exception as exc:
                    self._states[key] = ComponentState.FAILED
                    errors.append(f"{key}: {type(exc).__name__}: {exc}")
            self._start_order = []
            if errors:
                raise LifecycleError("shutdown incomplete: " + "; ".join(errors))
            return tuple(stopped)

    async def invoke(self, component_id: str, operation: str, payload: Mapping[str, Any]) -> Any:
        component = self._components.get(component_id)
        if component is None:
            raise DependencyError(f"unknown component: {component_id}")
        if self._states[component_id] != ComponentState.READY:
            raise LifecycleError(f"component is not ready: {component_id}")
        if operation not in component.spec.provides:
            raise CapabilityError(f"{component_id} does not provide operation {operation!r}")
        return await asyncio.wait_for(component.invoke(operation, payload), component.spec.timeout_seconds)

    async def health(self) -> tuple[ComponentSnapshot, ...]:
        snapshots: list[ComponentSnapshot] = []
        for key in sorted(self._components):
            state = self._states[key]
            if state == ComponentState.READY:
                try:
                    result: ComponentHealth = await asyncio.wait_for(self._components[key].health(), self._components[key].spec.timeout_seconds)
                    snapshots.append(ComponentSnapshot(key, state, result.healthy, result.detail))
                except Exception as exc:
                    snapshots.append(ComponentSnapshot(key, ComponentState.DEGRADED, False, f"{type(exc).__name__}: {exc}"))
            else:
                snapshots.append(ComponentSnapshot(key, state, None))
        return tuple(snapshots)
