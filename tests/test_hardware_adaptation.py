"""Deterministic tests for Agent 53 hardware adaptation."""
from dataclasses import replace
import pytest
from src.hardware import benchmark_hardware, decide_quality, detect_hardware, preset_from_benchmark
from src.hardware.detector import HardwareSnapshot

def snapshot(**changes):
    base = HardwareSnapshot("TestOS", "x86_64", "test-cpu", 8, 4,
        16 * 1024**3, 8 * 1024**3, True, "test-gpu", 8 * 1024**3,
        6 * 1024**3, "cuda", 55.0, 58.0, 100.0, True, "ac")
    return replace(base, **changes)

def test_detection_returns_schema_without_gpu_assumptions():
    result = detect_hardware()
    assert result.logical_cpu_count >= 1 and result.platform
    assert isinstance(result.gpu_available, bool)
    assert result.power_source in ("ac", "battery", "unknown")
    assert isinstance(result.to_dict()["probe_errors"], list)

def test_benchmark_is_bounded_and_measured():
    result = benchmark_hardware(0.01, 10000)
    assert 0 < result.iterations <= 10000
    assert result.elapsed_seconds > 0 and result.operations_per_second > 0
    assert result.workload == "sha256_chain_cpu_proxy"

@pytest.mark.parametrize("rate,expected", [(0,"economy"),(2499.9,"economy"),
    (2500,"balanced"),(10000,"performance"),(30000,"maximum")])
def test_benchmark_tier_boundaries(rate, expected):
    assert preset_from_benchmark(rate) == expected

def test_critical_thermal_caps_quality_and_concurrency():
    result = decide_quality(snapshot(cpu_temperature_c=94.0), "maximum")
    assert result.quality_scale <= 0.35 and result.max_concurrency == 1
    assert "thermal_critical" in result.reasons

def test_battery_saver_requires_unplugged_state():
    plugged = decide_quality(snapshot(battery_percent=5.0, battery_plugged=True), "maximum")
    unplugged = decide_quality(snapshot(battery_percent=5.0, battery_plugged=False), "maximum")
    assert "battery_critical" not in plugged.reasons
    assert "battery_critical" in unplugged.reasons
    assert unplugged.quality_scale < plugged.quality_scale

def test_low_memory_forces_single_worker():
    result = decide_quality(snapshot(available_memory_bytes=128 * 1024**2), "maximum")
    assert result.max_concurrency == 1 and "memory_pressure" in result.reasons

def test_unknown_sensors_do_not_trigger_throttling():
    result = decide_quality(snapshot(cpu_temperature_c=None, gpu_temperature_c=None,
        battery_percent=None, battery_plugged=None, available_memory_bytes=None,
        total_memory_bytes=None), "performance")
    assert not any(("thermal" in x or "battery" in x or "memory" in x) for x in result.reasons)

def test_invalid_preset_rejected():
    with pytest.raises(ValueError): decide_quality(snapshot(), "turbo-myth")
