# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Local-only quantum service; model and simulator assets must already be on device."""
from typing import Dict, Any
import os
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from dataclasses import dataclass

@dataclass
class QuantumConfig:
    backend: str = "aer_simulator"
    shots: int = 1024
    optimization_level: int = 1
    use_quantum: bool = True
    local_model_path: str = "models/distilbert-base-uncased-finetuned-sst-2-english"

class QuantumService:
    def __init__(self, config: QuantumConfig):
        self.config = config
        self.quantum_backend = self._initialize_quantum_backend()
        self.classical_model = self._initialize_classical_model()

    def _initialize_quantum_backend(self):
        """Use only the on-device simulator; no IBM runtime is initialized."""
        return AerSimulator()

    def _initialize_classical_model(self):
        """Load a pre-provisioned local model without downloading anything."""
        model_path = os.environ.get("HEAVENZFIRE_MODEL_PATH", self.config.local_model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True
        )
        return model, tokenizer

    async def process_data(self, data: Dict[str, Any], domain: str) -> Dict[str, Any]:
        """Process locally; errors disclose no input or provider details."""
        try:
            preprocessed_data = self._preprocess_data(data, domain)
            if self.config.use_quantum:
                quantum_result = await self._quantum_optimize(preprocessed_data)
                preprocessed_data.update(quantum_result)
            return self._postprocess_data(preprocessed_data, domain)
        except Exception as exc:
            return {"error": "local_processing_failed", "error_type": type(exc).__name__}

    def _preprocess_data(self, data: Dict[str, Any], domain: str) -> Dict[str, Any]:
        numerical_data = self._convert_to_numerical(data)
        if domain == "finance":
            return self._preprocess_finance(numerical_data)
        if domain == "health":
            return self._preprocess_health(numerical_data)
        return numerical_data

    async def _quantum_optimize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Run the configured simulator locally."""
        num_qubits = min(4, max(1, len(data)))
        circuit = QuantumCircuit(num_qubits)
        circuit.h(range(num_qubits))
        circuit.measure_all()
        result = self.quantum_backend.run(circuit, shots=self.config.shots).result()
        return {"quantum_counts": result.get_counts()}

    def _postprocess_data(self, data: Dict[str, Any], domain: str) -> Dict[str, Any]:
        if domain == "finance":
            return self._postprocess_finance(data)
        if domain == "health":
            return self._postprocess_health(data)
        return data

    def _convert_to_numerical(self, data: Dict[str, Any]) -> Dict[str, Any]:
        numerical_data = {}
        for key, value in data.items():
            if isinstance(value, (int, float)):
                numerical_data[key] = value
            elif isinstance(value, str):
                inputs = self.classical_model[1](value, return_tensors="pt")
                with torch.no_grad():
                    outputs = self.classical_model[0](**inputs)
                numerical_data[key] = outputs.logits.detach().cpu().numpy()
        return numerical_data

    def _create_cost_hamiltonian(self, data: Dict[str, Any]) -> np.ndarray:
        size = len(data)
        hamiltonian = np.zeros((2 ** size, 2 ** size))
        for i, value in enumerate(data.values()):
            if isinstance(value, (int, float)):
                hamiltonian += value * self._pauli_z(i, size)
        for i in range(size - 1):
            hamiltonian += self._pauli_zz(i, i + 1, size)
        return hamiltonian

    def _pauli_z(self, qubit: int, size: int) -> np.ndarray:
        op = np.array([[1, 0], [0, -1]])
        for i in range(size):
            factor = op if i == qubit else np.eye(2)
            op = factor if i == 0 else np.kron(op, factor)
        return op

    def _pauli_zz(self, qubit1: int, qubit2: int, size: int) -> np.ndarray:
        return self._pauli_z(qubit1, size) @ self._pauli_z(qubit2, size)

    @staticmethod
    def _preprocess_finance(data: Dict[str, Any]) -> Dict[str, Any]:
        return data.copy()

    @staticmethod
    def _preprocess_health(data: Dict[str, Any]) -> Dict[str, Any]:
        return data.copy()

    @staticmethod
    def _postprocess_finance(data: Dict[str, Any]) -> Dict[str, Any]:
        return data.copy()

    @staticmethod
    def _postprocess_health(data: Dict[str, Any]) -> Dict[str, Any]:
        return data.copy()
