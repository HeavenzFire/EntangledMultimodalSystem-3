"""Qiskit 2.x adapter for local Aer classical-hardware emulation."""
from __future__ import annotations

from typing import Any

from qiskit import transpile
from qiskit_aer import AerSimulator


class _AerCompat:
    @staticmethod
    def get_backend(name: str = "aer_simulator") -> AerSimulator:
        if name in {"qasm_simulator", "aer_simulator"}:
            return AerSimulator()
        if name in {"statevector_simulator", "aer_simulator_statevector"}:
            return AerSimulator(method="statevector")
        raise ValueError(f"Unsupported local Aer backend: {name}")


Aer = _AerCompat()


class _ExperimentJob:
    """Job-shaped adapter for Qiskit Experiments ExperimentData."""
    def __init__(self, experiment_data: Any):
        self._experiment_data = experiment_data

    def result(self) -> Any:
        return self._experiment_data


def state_tomography_circuits(circuit: Any, physical_qubits: Any = None) -> Any:
    from qiskit_experiments.library import StateTomography
    return StateTomography(circuit, physical_qubits=physical_qubits)


def process_tomography_circuits(circuit: Any, physical_qubits: Any = None) -> Any:
    from qiskit_experiments.library import ProcessTomography
    return ProcessTomography(circuit, physical_qubits=physical_qubits)


class StateTomographyFitter:
    def __init__(self, result: Any, circuits: Any = None):
        self.result = result

    def fit(self) -> Any:
        return self.result.analysis_results("state").value


class ProcessTomographyFitter(StateTomographyFitter):
    pass


def execute(circuits: Any, backend: Any, **kwargs: Any) -> Any:
    """Run circuits or a Qiskit Experiments tomography object on a backend."""
    noise_model = kwargs.pop("noise_model", None)
    if noise_model is not None:
        backend = AerSimulator(noise_model=noise_model)
    if hasattr(circuits, "run") and type(circuits).__module__.startswith("qiskit_experiments"):
        data = circuits.run(backend=backend, **kwargs).block_for_results()
        return _ExperimentJob(data)
    return backend.run(transpile(circuits, backend), **kwargs)
