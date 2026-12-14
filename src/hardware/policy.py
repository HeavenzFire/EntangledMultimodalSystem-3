"""Thermal- and battery-aware quality selection with conservative fallbacks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from .detector import HardwareSnapshot

@dataclass(frozen=True)
class AdaptivePolicy:
    thermal_warn_c: float = 80.0
    thermal_critical_c: float = 90.0
    battery_save_percent: float = 25.0
    battery_critical_percent: float = 10.0
    low_memory_fraction: float = 0.12
    minimum_available_memory_bytes: int = 512 * 1024 * 1024

@dataclass(frozen=True)
class QualityDecision:
    preset: str
    quality_scale: float
    max_concurrency: int
    reasons: Tuple[str, ...]
    constraints: Dict[str, Optional[float]]
    def to_dict(self) -> Dict[str, object]:
        return {"preset": self.preset, "quality_scale": self.quality_scale,
                "max_concurrency": self.max_concurrency, "reasons": list(self.reasons),
                "constraints": dict(self.constraints)}

def decide_quality(hardware: HardwareSnapshot, benchmark_preset: str = "balanced",
                   policy: Optional[AdaptivePolicy] = None) -> QualityDecision:
    policy = policy or AdaptivePolicy()
    presets = {"economy": (0.45, 1), "balanced": (0.70, 2),
               "performance": (1.0, 4), "maximum": (1.15, 8)}
    if benchmark_preset not in presets:
        raise ValueError("unknown benchmark preset: " + benchmark_preset)
    scale, concurrency = presets[benchmark_preset]
    reasons = ["benchmark:" + benchmark_preset]
    temps = [v for v in (hardware.cpu_temperature_c, hardware.gpu_temperature_c) if v is not None]
    hottest = max(temps) if temps else None
    if hottest is not None and hottest >= policy.thermal_critical_c:
        scale, concurrency = min(scale, 0.35), 1
        reasons.append("thermal_critical")
    elif hottest is not None and hottest >= policy.thermal_warn_c:
        scale, concurrency = min(scale, 0.60), max(1, concurrency // 2)
        reasons.append("thermal_warning")
    if hardware.battery_plugged is False and hardware.battery_percent is not None:
        if hardware.battery_percent <= policy.battery_critical_percent:
            scale, concurrency = min(scale, 0.30), 1
            reasons.append("battery_critical")
        elif hardware.battery_percent <= policy.battery_save_percent:
            scale, concurrency = min(scale, 0.55), max(1, concurrency // 2)
            reasons.append("battery_saver")
    available, total = hardware.available_memory_bytes, hardware.total_memory_bytes
    if available is not None:
        low_abs = available < policy.minimum_available_memory_bytes
        low_frac = total is not None and total > 0 and available / total < policy.low_memory_fraction
        if low_abs or low_frac:
            scale, concurrency = min(scale, 0.40), 1
            reasons.append("memory_pressure")
    if not hardware.gpu_available and benchmark_preset in ("performance", "maximum"):
        scale = min(scale, 0.85)
        reasons.append("cpu_only_capability")
    preset = "economy" if scale <= 0.45 else "balanced" if scale <= 0.70 else "performance"
    return QualityDecision(preset, round(scale, 3),
        max(1, min(concurrency, hardware.logical_cpu_count)), tuple(reasons),
        {"hottest_temperature_c": hottest, "battery_percent": hardware.battery_percent,
         "available_memory_bytes": float(available) if available is not None else None})

class AdaptivePolicyEngine:
    def __init__(self, policy: Optional[AdaptivePolicy] = None) -> None:
        self.policy = policy or AdaptivePolicy()
        self._last_decision: Optional[QualityDecision] = None
    def evaluate(self, hardware: HardwareSnapshot, benchmark_preset: str = "balanced") -> QualityDecision:
        self._last_decision = decide_quality(hardware, benchmark_preset, self.policy)
        return self._last_decision
    @property
    def last_decision(self) -> Optional[QualityDecision]:
        return self._last_decision
