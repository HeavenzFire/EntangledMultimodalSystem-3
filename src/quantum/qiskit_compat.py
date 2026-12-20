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


def execute(circuits: Any, backend: Any, **kwargs: Any) -> Any:
    """Transpile and submit a circuit or circuit batch with the backend.run API."""
    noise_model = kwargs.pop("noise_model", None)
    if noise_model is not None:
        backend = AerSimulator(noise_model=noise_model)
    return backend.run(transpile(circuits, backend), **kwargs)
