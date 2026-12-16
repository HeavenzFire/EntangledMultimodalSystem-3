# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Local-only quantum operation diagnostics for HeavenzFire UnifiedField.

No exporter, tracer provider, cloud runtime, network call, or telemetry sink is
initialized here. Remote quantum execution must be handled by a separately
authorized integration with explicit user consent and egress policy enforcement.
"""
import logging
from typing import Any, Dict, Mapping, Optional

class QuantumMonitor:
    """Collect only transient, in-process metrics from caller-provided objects."""

    def __init__(self, calibration_metrics: Optional[Mapping[str, Any]] = None):
        self.logger = logging.getLogger(__name__)
        self.calibration_metrics = dict(calibration_metrics or {})

    def track_operation(self, circuit, operation_name: str) -> Dict[str, Any]:
        """Return local circuit metrics; never export, persist, or transmit them."""
        try:
            qubit_metrics = self._log_qubit_utilization(circuit)
            return {
                "operation_name": str(operation_name),
                "qubit_metrics": qubit_metrics,
                "error_metrics": self._visualize_error_rates(),
                "coherence_metrics": self._monitor_coherence_times(),
            }
        except Exception as exc:
            # Do not log exception text, payloads, circuits, or credentials.
            self.logger.error("Local quantum diagnostics failed (%s)", type(exc).__name__)
            raise

    @staticmethod
    def _log_qubit_utilization(circuit) -> Dict[str, Any]:
        num_qubits = int(circuit.num_qubits)
        depth = int(circuit.depth() or 0)
        gate_counts = dict(circuit.count_ops())
        denominator = num_qubits * depth
        return {
            "num_qubits": num_qubits,
            "circuit_depth": depth,
            "gate_counts": gate_counts,
            "utilization_rate": (
                sum(gate_counts.values()) / denominator if denominator else 0.0
            ),
        }

    def _visualize_error_rates(self) -> Dict[str, Any]:
        """Return only caller-supplied local calibration data."""
        return dict(self.calibration_metrics.get("error_metrics", {}))

    def _monitor_coherence_times(self) -> Dict[str, Any]:
        """Return only caller-supplied local coherence data."""
        return dict(self.calibration_metrics.get("coherence_metrics", {}))

    @staticmethod
    def get_telemetry_history() -> list:
        """Telemetry history is intentionally unavailable and never persisted."""
        return []

    @staticmethod
    def export_metrics(format: str = "prometheus"):
        """External metrics export is disabled by the local-first contract."""
        from src.heavenzfire_privacy import PrivacyDenied
        raise PrivacyDenied("External metrics export is disabled by default")
