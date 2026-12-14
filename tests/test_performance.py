"""Correctness and adversarial tests for UF-19 performance instrumentation."""
import unittest

from src.entangled_multimodal_system.performance import (
    benchmark_callable,
    build_performance_event,
)


class PerformanceBenchmarkTests(unittest.TestCase):
    def test_reports_bounded_aggregate_metrics_and_versioned_event(self):
        result = benchmark_callable(lambda: 6 * 7, warmups=1, iterations=5,
                                    validator=lambda value: value == 42)
        metrics = result["metrics"]
        self.assertEqual(metrics["iterations"], 5)
        self.assertEqual(metrics["warmups"], 1)
        self.assertLessEqual(metrics["latency_ms"]["p50"], metrics["latency_ms"]["p95"])
        self.assertLessEqual(metrics["latency_ms"]["p95"], metrics["latency_ms"]["p99"])
        self.assertGreaterEqual(metrics["throughput_ops_per_second"], 0)
        self.assertGreaterEqual(metrics["tracemalloc_peak_bytes"], 0)
        self.assertEqual(result["event"]["schema"], "heavenzfire.event.v1")
        self.assertEqual(result["event"]["event_type"], "performance.sample.completed")
        self.assertEqual(result["event"]["payload"]["metrics"], metrics)

    def test_rejects_unbounded_or_malformed_configuration(self):
        for kwargs in ({"iterations": 0}, {"iterations": -1}, {"iterations": True},
                       {"warmups": -1}, {"warmups": 1.5}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    benchmark_callable(lambda: None, **kwargs)

    def test_validator_fails_closed(self):
        with self.assertRaises(AssertionError):
            benchmark_callable(lambda: "bad", warmups=0, iterations=2,
                               validator=lambda value: value == "good")

    def test_operation_exception_is_not_swallowed(self):
        def fail():
            raise RuntimeError("controlled failure")
        with self.assertRaisesRegex(RuntimeError, "controlled failure"):
            benchmark_callable(fail, warmups=0, iterations=1)

    def test_event_contains_aggregates_not_input_payload(self):
        event = build_performance_event({"iterations": 1})
        self.assertEqual(event["schema"], "heavenzfire.event.v1")
        self.assertNotIn("input", event["payload"])
        self.assertTrue(event["event_id"])
        self.assertTrue(event["occurred_at"])

    def test_rejects_invalid_event_metrics(self):
        with self.assertRaises(TypeError):
            build_performance_event(["not", "a", "mapping"])


if __name__ == "__main__":
    unittest.main()
