import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sovereign_workspace.core import Decision, ModelRoster, ModelSeat, PolicyEngine, WorkspaceConfig, WorkspaceRuntime
from sovereign_workspace.ledger import EventLedger, LedgerIntegrityError
from sovereign_workspace.shell import WorkspaceShell


class WorkspacePolicyTests(unittest.TestCase):
    def test_sovereign_defaults_are_non_extractive(self):
        config = WorkspaceConfig()
        self.assertEqual(config.mode, "offline")
        self.assertFalse(config.telemetry_enabled)
        self.assertFalse(config.advertisements_enabled)
        self.assertFalse(config.data_extraction_enabled)

    def test_unsafe_config_is_rejected(self):
        with self.assertRaises(ValueError):
            WorkspaceConfig(telemetry_enabled=True)

    def test_offline_roster_excludes_remote_models(self):
        roster = ModelRoster([
            ModelSeat("local-1", "ollama", "qwen", "local", ("chat",)),
            ModelSeat("remote-1", "vendor", "model", "remote", ("chat",)),
        ])
        self.assertEqual([s.seat_id for s in roster.select("chat", "offline", True)], ["local-1"])

    def test_remote_requires_online_mode_and_consent(self):
        roster = ModelRoster([ModelSeat("remote-1", "vendor", "model", "remote", ("chat",))])
        self.assertEqual(roster.select("chat", "online", False), ())
        self.assertEqual(len(roster.select("chat", "online", True)), 1)
        self.assertEqual(roster.select("chat", "local", True), ())

    def test_unknown_actions_abstain_and_remote_without_consent_denies(self):
        policy = PolicyEngine()
        self.assertEqual(policy.evaluate("unknown"), Decision.ABSTAIN)
        self.assertEqual(policy.evaluate("vendor.send", mode="online", remote=True), Decision.DENY)
        self.assertEqual(policy.evaluate("funds.transfer", high_impact=True), Decision.ABSTAIN)
        self.assertEqual(policy.evaluate("funds.transfer", high_impact=True, human_approval=True), Decision.ABSTAIN)

    def test_invalid_mode_denies(self):
        self.assertEqual(PolicyEngine().evaluate("workspace.status", mode="cloud"), Decision.DENY)


class LedgerTests(unittest.TestCase):
    def test_hash_chain_and_privacy_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = EventLedger(Path(directory) / "events.jsonl")
            first = ledger.append("workspace.started", details={
                "mode": "offline", "reason": "unit test",
                "email": "private@example.invalid", "prompt": "do not store",
                "arbitrary": "discard",
            }, occurred_at="2026-12-14T00:00:00+00:00")
            second = ledger.append("model.selected", details={"model_id": "local-qwen"})
            self.assertEqual(first["sequence"], 1)
            self.assertEqual(second["previous_hash"], first["hash"])
            self.assertTrue(ledger.verify_file())
            content = Path(directory, "events.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("private@example.invalid", content)
            self.assertNotIn("do not store", content)
            self.assertNotIn("arbitrary", content)

    def test_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            ledger = EventLedger(path)
            ledger.append("workspace.started", occurred_at="2026-12-14T00:00:00+00:00")
            record = json.loads(path.read_text(encoding="utf-8"))
            record["outcome"] = "tampered"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaises(LedgerIntegrityError):
                ledger.verify_file()

    def test_sequence_discontinuity_is_detected(self):
        with self.assertRaises(LedgerIntegrityError):
            EventLedger.verify([{"schema": "heavenzfire.event.v1", "sequence": 2}])

    def test_concurrent_appends_preserve_a_single_hash_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = EventLedger(Path(directory) / "events.jsonl")
            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(lambda index: ledger.append("worker.completed", details={"subsystem": str(index)}), range(24)))
            events = ledger.events()
            self.assertEqual(len(events), 24)
            self.assertEqual([event["sequence"] for event in events], list(range(1, 25)))
            self.assertTrue(EventLedger.verify(events))


class ShellTests(unittest.TestCase):
    def test_only_allowlisted_commands_run(self):
        shell = WorkspaceShell(WorkspaceRuntime())
        self.assertIn("mode=offline", shell.execute("status"))
        self.assertIn("Commands:", shell.execute("help"))
        self.assertTrue(shell.execute("python -c 'print(1)'").startswith("ABSTAIN:"))
        self.assertEqual(shell.execute("exit"), "EXIT")

    def test_ledger_verify_without_configured_ledger_is_explicit(self):
        self.assertEqual(WorkspaceShell().execute("ledger verify"), "LEDGER_NOT_CONFIGURED")


if __name__ == "__main__":
    unittest.main()
