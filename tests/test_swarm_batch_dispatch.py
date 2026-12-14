import threading
import unittest

from swarm_dispatch import dispatch_batched


class BatchDispatchTests(unittest.TestCase):
    def test_results_preserve_input_order_despite_completion_order(self):
        gate = threading.Barrier(4)
        def worker(value):
            gate.wait(timeout=2)
            return value * 10
        report = dispatch_batched(range(4), worker, max_workers=4, batch_size=4)
        self.assertEqual([item.value for item in report.results], [0, 10, 20, 30])
        self.assertEqual([item.index for item in report.results], [0, 1, 2, 3])

    def test_failure_is_isolated_and_message_is_not_exposed(self):
        def worker(value):
            if value == 2:
                raise RuntimeError("sensitive payload must not escape")
            return value + 1
        report = dispatch_batched(range(5), worker, max_workers=3, batch_size=2)
        self.assertEqual(report.succeeded, 4)
        self.assertEqual(report.failed, 1)
        self.assertEqual(report.results[2].error_type, "RuntimeError")
        self.assertFalse(hasattr(report.results[2], "error"))

    def test_batches_bound_in_flight_and_count(self):
        report = dispatch_batched(range(11), lambda x: x, max_workers=8, batch_size=3)
        self.assertEqual(report.batch_count, 4)
        self.assertEqual(report.max_in_flight, 3)
        self.assertEqual(len(report.results), 11)

    def test_generator_input_is_consumed_incrementally(self):
        consumed = []
        def items():
            for value in range(7):
                consumed.append(value)
                yield value
        report = dispatch_batched(items(), lambda x: x, max_workers=2, batch_size=3)
        self.assertEqual(consumed, list(range(7)))
        self.assertEqual([item.value for item in report.results], list(range(7)))
        self.assertEqual(report.batch_count, 3)

    def test_empty_input(self):
        report = dispatch_batched([], lambda x: x)
        self.assertEqual(report.results, ())
        self.assertEqual(report.batch_count, 0)
        self.assertEqual(report.max_in_flight, 0)

    def test_invalid_limits_rejected(self):
        for kwargs in ({"max_workers": 0}, {"max_workers": True}, {"batch_size": 0}, {"batch_size": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                dispatch_batched([1], lambda x: x, **kwargs)

    def test_single_worker_is_deterministic(self):
        report = dispatch_batched([3, 1, 2], lambda x: x * x, max_workers=1, batch_size=2)
        self.assertEqual([item.value for item in report.results], [9, 1, 4])
        self.assertEqual(report.batch_count, 2)


if __name__ == "__main__":
    unittest.main()
