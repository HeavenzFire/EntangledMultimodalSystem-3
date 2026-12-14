"""Independent adversarial regressions for UF-29.

These tests are detection probes: they intentionally pass when the current
implementation exhibits the documented defect. A passing detector is NOT a
security pass. Once the defect is fixed, invert/remove the corresponding probe.
"""
import unittest
from dataclasses import asdict
from src.core.multimodel_roster import EventLedger, ModelSeat, MultiModelRoster, RoutingRequest

def local_seat():
    return ModelSeat(
        seat_id="instance16-local", provider="test-provider", model="test-model",
        locality="offline", capabilities=("chat",), modalities=("text",),
        trust_state="verified", privacy_tier="local_only",
    )

class UF29AdversarialDetectionTests(unittest.TestCase):
    def test_reproduces_quarantine_to_invoke_time_of_check_time_of_use_race(self):
        invoked = []
        roster = MultiModelRoster()
        roster.register(local_seat(), adapter=lambda payload: invoked.append(payload) or "ran")
        select_before_quarantine = roster.select

        def select_then_quarantine(request):
            decision = select_before_quarantine(request)
            roster.quarantine(decision.seat_id, "race_detected")
            return decision

        roster.select = select_then_quarantine
        result = roster.invoke(RoutingRequest(required_capabilities=("chat",)), {"probe": "payload"})
        # Detection assertion: current code still invokes after quarantine.
        self.assertEqual(result, "ran")
        self.assertEqual(invoked, [{"probe": "payload"}])
        self.assertEqual(roster.list_seats()[0].trust_state, "quarantined")

    def test_roster_event_envelope_is_not_memory_ledger_event_envelope(self):
        ledger = EventLedger()
        record = ledger.append("probe.event", "instance-16", "probe", "observed", {"safe": True})
        envelope = asdict(record)
        required_by_memory_ledger = {"sequence", "timestamp", "payload", "evidence", "prev_hash", "hash"}
        self.assertTrue(required_by_memory_ledger - set(envelope))
        self.assertEqual(envelope.get("schema"), "heavenzfire.event.v1")

if __name__ == "__main__":
    unittest.main()
