"""OPT#24 and OPT#31 tests — author: Zachary Dakota Hulse."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from src.runtime.startup_readiness import (
    ABSTAIN,
    ALLOW,
    DENY,
    StartupReadiness,
    ternary_consensus,
)


class TestTernaryConsensus(unittest.TestCase):
    def test_all_allow(self):
        self.assertEqual(ternary_consensus([ALLOW, ALLOW]), ALLOW)

    def test_deny_dominates_abstain(self):
        self.assertEqual(ternary_consensus([ALLOW, ABSTAIN, DENY]), DENY)

    def test_abstain_prevents_allow(self):
        self.assertEqual(ternary_consensus([ALLOW, ABSTAIN]), ABSTAIN)

    def test_empty_input_abstains(self):
        self.assertEqual(ternary_consensus([]), ABSTAIN)


class TestStartupReadiness(unittest.TestCase):
    def setUp(self):
        self.readiness = StartupReadiness(max_workers=16)

    def test_parallel_probe_report_is_sorted_and_measured(self):
        report = self.readiness.run({
            "z-network": lambda: True,
            "a-local": lambda: True,
        })
        self.assertEqual(report["decision"], ALLOW)
        self.assertEqual(report["status"], "ready")
        self.assertEqual(list(report["results"]), ["a-local", "z-network"])
        self.assertGreaterEqual(report["duration_ms"], 0)
        self.assertIn("duration_ms", report["results"]["a-local"])
        self.assertEqual(report["execution_mode"], "thread_pool")

    def test_false_probe_blocks(self):
        report = self.readiness.run({"local-api": lambda: False})
        self.assertEqual(report["decision"], DENY)
        self.assertEqual(report["status"], "blocked")

    def test_unknown_probe_abstains(self):
        report = self.readiness.run({"optional-service": lambda: None})
        self.assertEqual(report["decision"], ABSTAIN)
        self.assertEqual(report["status"], "indeterminate")

    def test_probe_exception_is_reported_and_blocks(self):
        def broken_probe():
            raise RuntimeError("probe failure")

        report = self.readiness.run({"broken": broken_probe})
        self.assertEqual(report["decision"], DENY)
        self.assertEqual(report["results"]["broken"]["status"], "error")
        self.assertEqual(report["results"]["broken"]["error"], "RuntimeError")

    def test_empty_probes_abstain(self):
        report = self.readiness.run({})
        self.assertEqual(report["decision"], ABSTAIN)
        self.assertEqual(report["status"], "no_probes")
        self.assertEqual(report["execution_mode"], "none")

    def test_repeat_produces_stability_evidence(self):
        repeated = self.readiness.repeat({"local": lambda: True}, rounds=3)
        self.assertEqual(len(repeated["rounds"]), 3)
        self.assertTrue(repeated["stable"])
        self.assertEqual(repeated["consensus"], ALLOW)

    def test_worker_limit_is_bounded(self):
        self.assertEqual(StartupReadiness(max_workers=64).max_workers, 16)
        with self.assertRaises(ValueError):
            StartupReadiness(max_workers=0)

    def test_repeat_requires_positive_rounds(self):
        with self.assertRaises(ValueError):
            self.readiness.repeat({"local": lambda: True}, rounds=0)


class TestOpt31SingleProbeFastPath(unittest.TestCase):
    """Author: Zachary Dakota Hulse — structural before/after regression gates."""

    def setUp(self):
        self.readiness = StartupReadiness(max_workers=16)

    def test_single_probe_skips_executor_construction(self):
        # Before OPT#31: one executor construction per single-probe readiness run.
        # After OPT#31: zero; the probe executes inline.
        with patch.dict(
            StartupReadiness.run.__globals__,
            {"ThreadPoolExecutor": Mock(wraps=ThreadPoolExecutor)},
        ):
            pool = StartupReadiness.run.__globals__["ThreadPoolExecutor"]
            report = self.readiness.run({"local": lambda: True})
        pool.assert_not_called()
        self.assertEqual(report["execution_mode"], "inline")
        self.assertEqual(report["decision"], ALLOW)
        self.assertEqual(list(report["results"]), ["local"])

    def test_multi_probe_still_uses_bounded_sixteen_worker_pool(self):
        probes = {f"worker-{index:02d}": lambda: True for index in range(16)}
        with patch.dict(
            StartupReadiness.run.__globals__,
            {"ThreadPoolExecutor": Mock(wraps=ThreadPoolExecutor)},
        ):
            pool = StartupReadiness.run.__globals__["ThreadPoolExecutor"]
            report = self.readiness.run(probes)
        pool.assert_called_once()
        self.assertEqual(pool.call_args.kwargs["max_workers"], 16)
        self.assertEqual(report["execution_mode"], "thread_pool")
        self.assertEqual(report["decision"], ALLOW)
        self.assertEqual(len(report["results"]), 16)

    def test_single_probe_repeat_is_deterministic(self):
        repeated = self.readiness.repeat({"local": lambda: True}, rounds=5)
        self.assertTrue(repeated["stable"])
        self.assertEqual(repeated["consensus"], ALLOW)
        self.assertTrue(all(
            round_result["execution_mode"] == "inline"
            for round_result in repeated["rounds"]
        ))


if __name__ == "__main__":
    unittest.main()
