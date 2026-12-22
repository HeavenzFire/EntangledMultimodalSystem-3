"""Local hardware detection and adaptive quality policy; no telemetry."""
from .benchmark import BenchmarkResult, benchmark_hardware, preset_from_benchmark
from .detector import HardwareSnapshot, detect_hardware
from .policy import AdaptivePolicy, AdaptivePolicyEngine, QualityDecision, decide_quality
__all__ = ["AdaptivePolicy", "AdaptivePolicyEngine", "BenchmarkResult",
           "HardwareSnapshot", "QualityDecision", "benchmark_hardware",
           "decide_quality", "detect_hardware", "preset_from_benchmark"]
