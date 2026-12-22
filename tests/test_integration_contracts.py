"""Acceptance tests for component wiring and lifecycle failure modes."""
from __future__ import annotations
import asyncio
from typing import Any, Mapping
import pytest
from src.integration import (CapabilityError, ComponentHealth, ComponentSpec,
                             ComponentState, DependencyError, IntegrationRuntime,
                             LifecycleError)

class FakeComponent:
    def __init__(self, name: str, requires: tuple[str, ...] = (),
                 provides: tuple[str, ...] = (), fail_start: bool = False,
                 unhealthy: bool = False) -> None:
        self.spec = ComponentSpec(name, "1.0.0", requires, provides, 0.5)
        self.fail_start, self.unhealthy = fail_start, unhealthy
        self.events: list[str] = []
    async def start(self) -> None:
        self.events.append("start")
        if self.fail_start:
            raise RuntimeError("injected startup fault")
    async def stop(self) -> None:
        self.events.append("stop")
    async def health(self) -> ComponentHealth:
        return ComponentHealth(not self.unhealthy, "injected health state")
    async def invoke(self, operation: str, payload: Mapping[str, Any]) -> Any:
        return {"operation": operation, "payload": dict(payload)}

def run(coro: Any) -> Any:
    return asyncio.run(coro)

def test_dependency_order_is_stable_and_enforced() -> None:
    runtime = IntegrationRuntime()
    runtime.register(FakeComponent("renderer", ("engine",)))
    runtime.register(FakeComponent("engine"))
    runtime.register(FakeComponent("webcam", ("engine",)))
    assert runtime.plan() == ("engine", "renderer", "webcam")

def test_missing_dependency_and_cycle_fail_closed() -> None:
    missing = IntegrationRuntime()
    missing.register(FakeComponent("renderer", ("engine",)))
    with pytest.raises(DependencyError, match="missing"):
        missing.plan()
    cyclic = IntegrationRuntime()
    cyclic.register(FakeComponent("a", ("b",)))
    cyclic.register(FakeComponent("b", ("a",)))
    with pytest.raises(DependencyError, match="cycle"):
        cyclic.plan()

def test_duplicate_component_rejected() -> None:
    runtime = IntegrationRuntime()
    runtime.register(FakeComponent("engine"))
    with pytest.raises(DependencyError, match="duplicate"):
        runtime.register(FakeComponent("engine"))

def test_start_in_order_invoke_by_capability_and_stop_reverse() -> None:
    runtime = IntegrationRuntime()
    engine = FakeComponent("engine", provides=("render",))
    renderer = FakeComponent("renderer", ("engine",), ("draw",))
    runtime.register(renderer)
    runtime.register(engine)
    assert run(runtime.start()) == ("engine", "renderer")
    assert run(runtime.invoke("engine", "render", {"frame": 7})) == {"operation": "render", "payload": {"frame": 7}}
    with pytest.raises(CapabilityError):
        run(runtime.invoke("engine", "delete_everything", {}))
    assert run(runtime.stop()) == ("renderer", "engine")
    assert engine.events == ["start", "stop"]
    assert renderer.events == ["start", "stop"]

def test_failed_start_rolls_back_started_components() -> None:
    runtime = IntegrationRuntime()
    first, second = FakeComponent("first"), FakeComponent("second", ("first",), fail_start=True)
    runtime.register(first)
    runtime.register(second)
    with pytest.raises(RuntimeError, match="injected"):
        run(runtime.start())
    assert first.events == ["start", "stop"]
    assert second.events == ["start", "stop"]
    assert runtime._states["first"] == ComponentState.STOPPED
    assert runtime._states["second"] == ComponentState.STOPPED

def test_unhealthy_component_prevents_readiness_and_rolls_back() -> None:
    runtime = IntegrationRuntime()
    unhealthy = FakeComponent("unhealthy", unhealthy=True)
    runtime.register(unhealthy)
    with pytest.raises(LifecycleError, match="readiness"):
        run(runtime.start())
    assert unhealthy.events == ["start", "stop"]
    assert runtime._states["unhealthy"] == ComponentState.STOPPED

def test_health_snapshot_reports_live_component_state() -> None:
    runtime = IntegrationRuntime()
    runtime.register(FakeComponent("engine"))
    run(runtime.start())
    snapshots = run(runtime.health())
    assert len(snapshots) == 1
    assert snapshots[0].component_id == "engine"
    assert snapshots[0].state == ComponentState.READY
    assert snapshots[0].healthy is True
    run(runtime.stop())

def test_invocation_rejected_before_start() -> None:
    runtime = IntegrationRuntime()
    runtime.register(FakeComponent("engine", provides=("render",)))
    with pytest.raises(LifecycleError, match="not ready"):
        run(runtime.invoke("engine", "render", {}))
