# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Ensure quantum diagnostics remain local and non-exporting."""
import unittest
from src.entangled_multimodal_system.monitoring.quantum_telemetry import QuantumMonitor
from src.heavenzfire_privacy import PrivacyDenied

class FakeCircuit:
    num_qubits = 2
    def depth(self):
        return 2
    def count_ops(self):
        return {"h": 2, "cx": 1}

class QuantumMonitorPrivacyTests(unittest.TestCase):
    def test_operation_metrics_are_local_values(self):
        result = QuantumMonitor().track_operation(FakeCircuit(), "unit-test")
        self.assertEqual(result["qubit_metrics"]["num_qubits"], 2)
        self.assertEqual(result["qubit_metrics"]["gate_counts"], {"h": 2, "cx": 1})
        self.assertNotIn("tracer", vars(QuantumMonitor()))

    def test_telemetry_history_is_not_persisted(self):
        self.assertEqual(QuantumMonitor.get_telemetry_history(), [])

    def test_external_metric_export_is_denied(self):
        with self.assertRaises(PrivacyDenied):
            QuantumMonitor.export_metrics()

if __name__ == "__main__":
    unittest.main()
