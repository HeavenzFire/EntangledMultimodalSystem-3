# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Local simulator benchmarks; no cloud runtime or telemetry export."""
import time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from typing import Dict, Any, Optional

class QuantumBenchmark:
    def __init__(self, backend=None):
        self.backend = backend if backend is not None else AerSimulator()
        self.metrics_history = []

    def run_benchmark(self) -> Dict[str, Any]:
        """Run a local benchmark and retain results only in process memory."""
        metrics = {
            "quantum_volume": self._measure_quantum_volume(),
            "gate_fidelity": self._measure_gate_fidelity(),
            "entanglement_quality": self._measure_entanglement(),
            "error_rates": self._measure_error_rates(),
            "coherence_times": self._measure_coherence_times(),
        }
        self.metrics_history.append(metrics)
        return metrics

    def _run_circuit(self, circuit):
        compiled = transpile(circuit, self.backend)
        return self.backend.run(compiled, shots=1000).result()

    def _measure_quantum_volume(self) -> float:
        circuit = QuantumCircuit(5, 5)
        for _ in range(10):
            circuit.h(range(5))
            circuit.cx(0, 1)
            circuit.cx(2, 3)
            circuit.cx(1, 4)
        circuit.measure(range(5), range(5))
        result = self._run_circuit(circuit)
        counts = result.get_counts()
        return max(counts.values()) / sum(counts.values()) if counts else 0.0

    def _measure_gate_fidelity(self) -> Dict[str, float]:
        fidelities = {}
        for gate in ["h", "x", "cx"]:
            circuit = QuantumCircuit(2, 2)
            if gate == "h":
                circuit.h(0)
            elif gate == "x":
                circuit.x(0)
            else:
                circuit.cx(0, 1)
            circuit.measure(range(2), range(2))
            counts = self._run_circuit(circuit).get_counts()
            fidelities[gate] = max(counts.values()) / sum(counts.values()) if counts else 0.0
        return fidelities

    def _measure_entanglement(self) -> float:
        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.measure(range(2), range(2))
        counts = self._run_circuit(circuit).get_counts()
        return sum(v for k, v in counts.items() if k in {"00", "11"}) / max(1, sum(counts.values()))

    def _measure_error_rates(self) -> Dict[str, float]:
        # A simulator has no physical-device calibration service.
        return {}

    def _measure_coherence_times(self) -> Dict[str, float]:
        # Physical T1/T2 data is not fabricated for a local simulator.
        return {}

    def get_metrics_history(self) -> list:
        """Return in-memory local benchmark history."""
        return list(self.metrics_history)

    def plot_metrics_trend(self):
        """Plotting is intentionally left to the local UI."""
        return None
