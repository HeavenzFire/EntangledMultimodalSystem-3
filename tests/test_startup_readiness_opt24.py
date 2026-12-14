"""OPT#24 tests — author: Zachary Dakota Hulse."""

import importlib.util
import unittest
from pathlib import Path

# Load the focused module directly without initializing the unrelated app.
_MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "runtime" / "startup_readiness.py"
_SPEC = importlib.util.spec_from_file_location("heavenzfire_startup_readiness", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

ABSTAIN = _MODULE.ABSTAIN
ALLOW = _MODULE.ALLOW
DENY = _MODULE.DENY
StartupReadiness = _MODULE.StartupReadiness
format_console_report = _MODULE.format_console_report
ternary_consensus = _MODULE.ternary_consensus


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

    def test_single_probe_fast_path_preserves_report_shape(self):
        report = self.readiness.run({"local": lambda: True})
        self.assertEqual(report["decision"], ALLOW)
        self.assertEqual(report["status"], "ready")
        self.assertEqual(list(report["results"]), ["local"])
        self.assertEqual(report["worker_limit"], 16)
        self.assertGreaterEqual(report["results"]["local"]["duration_ms"], 0)

    def test_console_report_is_sorted_and_repeatable(self):
        report = self.readiness.run({
            "z-network": lambda: True,
            "a-local": lambda: True,
        })
        rendered = format_console_report(report)
        self.assertTrue(rendered.startswith("STARTUP status=ready decision=1 "))
        self.assertLess(rendered.index("name=a-local"), rendered.index("name=z-network"))
        self.assertEqual(rendered, format_console_report(report))


if __name__ == "__main__":
    unittest.main()
