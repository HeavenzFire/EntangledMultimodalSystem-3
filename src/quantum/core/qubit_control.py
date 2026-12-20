"""Compatibility exports for the core qubit-control implementation."""
from core.quantum.qubit_control import (
    QubitState,
    Qubit,
    QuantumGate,
    HadamardGate,
    QubitController,
)

__all__ = ["QubitState", "Qubit", "QuantumGate", "HadamardGate", "QubitController"]
