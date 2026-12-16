# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Local-first hybrid AutoML; remote execution is not initialized implicitly."""
from typing import Dict, Any, List, Optional
import logging
import numpy as np
import torch
from torch_quantum.auto import QuantumAutoML
from qiskit_aer import AerSimulator
from ..monitoring.quantum_telemetry import QuantumMonitor

class HybridAutoML:
    def __init__(self, search_space: Optional[Dict[str, Any]] = None,
                 metric: str = "quantum_fidelity", backend=None):
        # A caller may inject a locally controlled backend. No cloud provider is created.
        self.backend = backend if backend is not None else AerSimulator()
        self.monitor = QuantumMonitor()
        self.logger = logging.getLogger(__name__)
        self.search_space = search_space or {
            "quantum_layers": [2, 4, 6],
            "entanglement_type": ["linear", "circular"],
            "learning_rate": (0.001, 0.1),
            "num_qubits": [4, 8, 16],
            "ansatz_type": ["efficient_su2", "real_amplitudes"],
        }
        self.optimizer = QuantumAutoML(
            search_space=self.search_space, metric=metric, backend=self.backend
        )

    def optimize(self, dataset: torch.Tensor, max_epochs: int = 100,
                 batch_size: int = 32, validation_split: float = 0.2) -> Dict[str, Any]:
        """Optimize locally and return results to the caller without telemetry export."""
        try:
            train_size = int(len(dataset) * (1 - validation_split))
            train_data, val_data = dataset[:train_size], dataset[train_size:]
            best_config = self.optimizer.search(
                train_data, val_data, max_epochs=max_epochs, batch_size=batch_size
            )
            return {
                "best_config": best_config,
                "validation_accuracy": self.optimizer.best_score,
                "training_time": self.optimizer.training_time,
            }
        except Exception as exc:
            self.logger.error("Local AutoML optimization failed (%s)", type(exc).__name__)
            raise

    def evaluate_model(self, model_config: Dict[str, Any],
                       test_data: torch.Tensor) -> Dict[str, float]:
        """Evaluate locally without tracing, remote logging, or export."""
        try:
            model = self.optimizer.create_model(model_config)
            return self.optimizer.evaluate(model, test_data)
        except Exception as exc:
            self.logger.error("Local model evaluation failed (%s)", type(exc).__name__)
            raise

    def get_search_history(self) -> List[Dict[str, Any]]:
        """Return in-process search history to the local caller."""
        return self.optimizer.search_history

    def plot_optimization_progress(self):
        """Plotting is intentionally left to the local UI."""
        return None
