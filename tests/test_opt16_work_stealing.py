"""Focused OPT#16 tests. Artifact attribution: Zachary Dakota Hulse."""

import time
import unittest

from swarm_work_stealing import WorkStealingPool


class WorkStealingTests(unittest.TestCase):
    """Mini acceptance harness for the OPT#16 scheduling primitive."""

    def test_results_keep_input_order(self):
        report = WorkStealingPool(4).map(range(40), lambda value: value * 3)
        self.assertEqual([item.index for item in report.results], list(range(40)))
        self.assertEqual([item.value for item in report.results],
                         [value * 3 for value in range(40)])
        self.assertEqual(report.failed, 0)

    def test_idle_workers_steal_from_skewed_queue(self):
        def uneven(value):
            time.sleep(0.002 if value % 4 == 0 else 0.0001)
            return value

        report = WorkStealingPool(4).map(range(80), uneven)
        self.assertGreater(report.steals, 0)
        self.assertEqual(report.succeeded, 80)

    def test_failure_isolated_without_exception_message(self):
        def worker(value):
            if value == 2:
                raise RuntimeError("do-not-leak-this-message")
            return value

        report = WorkStealingPool(3).map(range(6), worker)
        failed = report.results[2]
        self.assertEqual(failed.error_type, "RuntimeError")
        self.assertIsNone(failed.value)
        self.assertEqual(report.failed, 1)
        self.assertEqual(report.succeeded, 5)
        self.assertFalse(hasattr(failed, "error_message"))

    def test_empty_input_has_no_workers_or_steals(self):
        report = WorkStealingPool(4).map([], lambda value: value)
        self.assertEqual(report.results, ())
        self.assertEqual(report.worker_count, 0)
        self.assertEqual(report.steals, 0)

    def test_single_worker_is_deterministic(self):
        report = WorkStealingPool(1).map([4, 3, 2], lambda value: value + 1)
        self.assertEqual([item.value for item in report.results], [5, 4, 3])
        self.assertEqual(report.steals, 0)

    def test_worker_count_validation(self):
        for invalid in (0, -1, True, 1.5, "4"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    WorkStealingPool(invalid)

    def test_more_workers_than_items(self):
        report = WorkStealingPool(8).map([1, 2], lambda value: value * 2)
        self.assertEqual([item.value for item in report.results], [2, 4])
        self.assertEqual(report.failed, 0)


if __name__ == "__main__":
    unittest.main()
