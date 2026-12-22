"""Quantum error-correction package.

The package exposes the current controller-based implementation and retains
XYZ2Code from the former single-file module for backward compatibility.
"""
from .quantum_error_correction import QuantumErrorCorrection, ErrorCorrectionResult
from ..error_correction_legacy import XYZ2Code

__all__ = ["QuantumErrorCorrection", "ErrorCorrectionResult", "XYZ2Code"]
