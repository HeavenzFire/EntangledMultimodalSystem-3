import unittest

from src.core.multimodel_roster import (
    EventLedger, ModelSeat, MultiModelRoster, NoEligibleModel,
    ProviderExecutionError, RosterError, RoutingRequest,
)


def seat(seat_id, locality="offline", **kwargs):
    values = dict(
        seat_id=seat_id, provider="local-runtime", model="model-a",
        locality=locality, capabilities=("chat", "summarize"),
        modalities=("text",), trust_state="verified",
        privacy_tier="local_only",
    )
    values.update(kwargs)
    return ModelSeat(**values)


class MultiModelRosterTests(unittest.TestCase):
    def test_registration_and_deterministic_selection(self):
        roster = MultiModelRoster()
        roster.register(seat("z-seat", "local"))
        roster.register(seat("a-seat", "offline"))
        selected = roster.select(RoutingRequest(required_capabilities=("chat",)))
        self.assertEqual(selected.seat_id, "a-seat")

    def test_unverified_seat_is_not_selected_by_default(self):
        roster = MultiModelRoster()
        roster.register(seat("untrusted", trust_state="unverified"))
        with self.assertRaises(NoEligibleModel):
            roster.select(RoutingRequest())

    def test_child_sensitive_request_requires_local_only(self):
        roster = MultiModelRoster()
        roster.register(seat("remote", "online", privacy_tier="local_only"))
        roster.register(seat("local-safe", "local"))
        selected = roster.select(RoutingRequest(
            classification="child_sensitive", allow_remote=True
        ))
        self.assertEqual(selected.seat_id, "local-safe")

    def test_remote_requires_explicit_opt_in(self):
        roster = MultiModelRoster()
        roster.register(seat("remote", "online", privacy_tier="no_training"))
        with self.assertRaises(NoEligibleModel):
            roster.select(RoutingRequest(allow_remote=False))
        selected = roster.select(RoutingRequest(allow_remote=True))
        self.assertEqual(selected.seat_id, "remote")

    def test_quarantine_blocks_seat(self):
        roster = MultiModelRoster()
        roster.register(seat("seat"))
        roster.quarantine("seat", "integrity_check_failed")
        with self.assertRaises(NoEligibleModel):
            roster.select(RoutingRequest())

    def test_duplicate_and_invalid_registration_rejected(self):
        roster = MultiModelRoster()
        roster.register(seat("seat"))
        with self.assertRaises(RosterError):
            roster.register(seat("seat"))
        with self.assertRaises(RosterError):
            seat("../escape")

    def test_capability_and_modality_must_match(self):
        roster = MultiModelRoster()
        roster.register(seat("text-only"))
        with self.assertRaises(NoEligibleModel):
            roster.select(RoutingRequest(required_capabilities=("vision",)))
        with self.assertRaises(NoEligibleModel):
            roster.select(RoutingRequest(required_modalities=("audio",)))

    def test_adapter_invoked_and_payload_not_written_to_ledger(self):
        ledger = EventLedger()
        roster = MultiModelRoster(ledger)
        roster.register(seat("seat"), adapter=lambda value: {"answer": value})
        secret_prompt = "private prompt content"
        self.assertEqual(roster.invoke(RoutingRequest(), secret_prompt),
                         {"answer": secret_prompt})
        serialized = repr(ledger.snapshot())
        self.assertNotIn(secret_prompt, serialized)
        self.assertTrue(ledger.verify())

    def test_missing_adapter_fails_closed(self):
        roster = MultiModelRoster()
        roster.register(seat("seat"))
        with self.assertRaises(NoEligibleModel):
            roster.invoke(RoutingRequest(), "not logged")

    def test_provider_failure_is_redacted_and_recorded(self):
        def broken(_):
            raise RuntimeError("sensitive provider exception detail")
        ledger = EventLedger()
        roster = MultiModelRoster(ledger)
        roster.register(seat("seat"), adapter=broken)
        with self.assertRaises(ProviderExecutionError):
            roster.invoke(RoutingRequest(), "private")
        self.assertNotIn("sensitive provider exception detail", repr(ledger.snapshot()))
        self.assertTrue(ledger.verify())

    def test_ledger_detects_tampering(self):
        ledger = EventLedger()
        ledger.append("test.event", "tester", "subject", "ok", {"count": 1})
        self.assertTrue(ledger.verify())
        ledger._records[0] = ledger._records[0].__class__(
            **{**ledger._records[0].__dict__, "outcome": "tampered"}
        )
        self.assertFalse(ledger.verify())

    def test_non_json_and_non_finite_event_details_rejected(self):
        ledger = EventLedger()
        with self.assertRaises(RosterError):
            ledger.append("event", "actor", "subject", "ok", {"bad": object()})
        with self.assertRaises(RosterError):
            ledger.append("event", "actor", "subject", "ok", {"bad": float("nan")})


if __name__ == "__main__":
    unittest.main()
