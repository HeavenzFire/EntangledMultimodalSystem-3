import json
import tempfile
import unittest
from pathlib import Path

from frankenstein.bindings import (
    EVENT_SCHEMA,
    BindingGate,
    BindingRequest,
    BindingRule,
    GateDecision,
    JsonlEventLedger,
)


class BindingGateTests(unittest.TestCase):
    def setUp(self):
        self.rules = {
            "model.primary": BindingRule(frozenset({"inference"}), frozenset({"config:v1"})),
            "tool.readonly": BindingRule(frozenset({"read"}), frozenset({"config:v1", "policy:v1"})),
            "local.cache": BindingRule(frozenset({"read", "write"}), require_provenance=False),
        }

    def test_explicit_binding_capability_and_provenance_allow(self):
        gate = BindingGate(self.rules)
        result = gate.evaluate(
            BindingRequest("model.primary", "inference", "agent-1", "config:v1", {"prompt": "x"})
        )
        self.assertEqual(result.decision, GateDecision.ALLOW)
        self.assertTrue(result.allowed)

    def test_unknown_binding_is_denied(self):
        result = BindingGate(self.rules).evaluate(
            BindingRequest("tool.shell", "execute", "agent-1", "config:v1")
        )
        self.assertEqual(result.decision, GateDecision.DENY)
        self.assertEqual(result.reason, "binding_not_allowlisted")

    def test_capability_escalation_is_denied(self):
        result = BindingGate(self.rules).evaluate(
            BindingRequest("tool.readonly", "write", "agent-1", "config:v1")
        )
        self.assertEqual(result.decision, GateDecision.DENY)
        self.assertEqual(result.reason, "capability_not_allowlisted")

    def test_missing_provenance_abstains(self):
        result = BindingGate(self.rules).evaluate(
            BindingRequest("model.primary", "inference", "agent-1", None)
        )
        self.assertEqual(result.decision, GateDecision.ABSTAIN)
        self.assertFalse(result.allowed)

    def test_untrusted_provenance_source_is_denied(self):
        result = BindingGate(self.rules).evaluate(
            BindingRequest("model.primary", "inference", "agent-1", "user-supplied")
        )
        self.assertEqual(result.decision, GateDecision.DENY)
        self.assertEqual(result.reason, "provenance_not_allowlisted")

    def test_blank_identity_is_denied(self):
        result = BindingGate(self.rules).evaluate(
            BindingRequest("model.primary", "inference", " ", "config:v1")
        )
        self.assertEqual(result.decision, GateDecision.DENY)

    def test_non_json_value_is_denied(self):
        result = BindingGate(self.rules).evaluate(
            BindingRequest("local.cache", "write", "agent-1", None, object())
        )
        self.assertEqual(result.decision, GateDecision.DENY)
        self.assertEqual(result.reason, "non_json_binding_value")

    def test_ledger_is_versioned_chained_and_redacts_value(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            gate = BindingGate(self.rules, JsonlEventLedger(path))
            secret = "do-not-store-this-prompt"
            result = gate.evaluate(
                BindingRequest("model.primary", "inference", "agent-1", "config:v1", secret)
            )
            self.assertEqual(result.decision, GateDecision.ALLOW)
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record["schema"], EVENT_SCHEMA)
            self.assertEqual(record["decision"], 1)
            self.assertEqual(record["previous_hash"], "0" * 64)
            self.assertNotIn(secret, path.read_text(encoding="utf-8"))
            second = gate.evaluate(
                BindingRequest("tool.readonly", "read", "agent-1", "policy:v1")
            )
            self.assertEqual(second.decision, GateDecision.ALLOW)
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(records[1]["previous_hash"], records[0]["event_hash"])

    def test_tampered_ledger_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            ledger = JsonlEventLedger(path)
            gate = BindingGate(self.rules, ledger)
            gate.evaluate(BindingRequest("model.primary", "inference", "agent-1", "config:v1"))
            path.write_text(path.read_text(encoding="utf-8").replace("explicit_rule_match", "forged"), encoding="utf-8")
            result = gate.evaluate(
                BindingRequest("model.primary", "inference", "agent-1", "config:v1")
            )
            self.assertEqual(result.decision, GateDecision.DENY)
            self.assertEqual(result.reason, "audit_unavailable")


if __name__ == "__main__":
    unittest.main()
