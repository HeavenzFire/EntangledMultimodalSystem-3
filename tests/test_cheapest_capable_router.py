import unittest

from frankenstein.cheapest_capable import (
    CheapestCapableRouter, Classification, Mode, NoEligibleSeat,
    PricedSeat, SelectionRequest,
)


def seat(name, *, local=True, caps=frozenset({"text"}), cost_in=0,
         cost_out=0, priority=100, enabled=True, tasks=frozenset({"general"})):
    return PricedSeat(
        seat_id=name, provider="local" if local else "remote", model=name + "-model",
        adapter_key=name, local=local, tasks=tasks, capabilities=caps,
        input_microusd_per_1k=cost_in, output_microusd_per_1k=cost_out,
        priority=priority, enabled=enabled,
    )


class CheapestCapableTests(unittest.TestCase):
    def test_cheapest_capable_wins_over_priority(self):
        router = CheapestCapableRouter([
            seat("fast-expensive", cost_in=900, cost_out=900, priority=0),
            seat("cheap", cost_in=100, cost_out=100, priority=99),
        ])
        result = router.select(SelectionRequest())
        self.assertEqual(result.seat_id, "cheap")
        self.assertEqual(result.estimated_cost_microusd, 150)

    def test_capability_filter_precedes_price(self):
        router = CheapestCapableRouter([
            seat("cheap-text", caps=frozenset({"text"}), cost_in=1, cost_out=1),
            seat("costly-audio", caps=frozenset({"text", "audio"}), cost_in=20, cost_out=20),
        ])
        result = router.select(SelectionRequest(required_capabilities=frozenset({"text", "audio"})))
        self.assertEqual(result.seat_id, "costly-audio")

    def test_unknown_price_is_not_assumed_free(self):
        router = CheapestCapableRouter([seat("unknown", cost_in=None, cost_out=None)])
        with self.assertRaises(NoEligibleSeat):
            router.select(SelectionRequest())

    def test_budget_cap_denies_over_budget(self):
        router = CheapestCapableRouter([seat("pricey", cost_in=1000, cost_out=1000)])
        with self.assertRaises(NoEligibleSeat):
            router.select(SelectionRequest(max_estimated_cost_microusd=10))

    def test_offline_never_routes_remote(self):
        router = CheapestCapableRouter([seat("cloud", local=False, cost_in=0, cost_out=0)])
        with self.assertRaises(NoEligibleSeat):
            router.select(SelectionRequest(mode=Mode.OFFLINE))

    def test_remote_private_requires_two_consents(self):
        router = CheapestCapableRouter([seat("cloud", local=False, cost_in=1, cost_out=1)])
        req = SelectionRequest(mode=Mode.ONLINE, allow_remote=True,
                               classification=Classification.PRIVATE)
        with self.assertRaises(NoEligibleSeat):
            router.select(req)
        allowed = router.select(SelectionRequest(
            mode=Mode.ONLINE, allow_remote=True, remote_data_consent=True,
            classification=Classification.PRIVATE))
        self.assertEqual(allowed.seat_id, "cloud")

    def test_hybrid_equal_cost_prefers_local(self):
        router = CheapestCapableRouter([
            seat("remote", local=False, cost_in=1, cost_out=1),
            seat("local", local=True, cost_in=1, cost_out=1),
        ])
        result = router.select(SelectionRequest(
            mode=Mode.HYBRID, allow_remote=True, classification=Classification.PUBLIC))
        self.assertEqual(result.seat_id, "local")

    def test_preference_only_breaks_equal_cost_tie(self):
        router = CheapestCapableRouter([
            seat("cheap", cost_in=1, cost_out=1),
            seat("preferred-expensive", cost_in=50, cost_out=50),
        ])
        result = router.select(SelectionRequest(preferred_seat="preferred-expensive"))
        self.assertEqual(result.seat_id, "cheap")

    def test_missing_adapter_denies_when_registry_is_supplied(self):
        router = CheapestCapableRouter([seat("local", cost_in=1, cost_out=1)], adapters={})
        with self.assertRaises(NoEligibleSeat):
            router.select(SelectionRequest())

    def test_stable_tie_break_and_metadata_only_event(self):
        router = CheapestCapableRouter([
            seat("zeta", cost_in=1, cost_out=1),
            seat("alpha", cost_in=1, cost_out=1),
        ])
        result = router.select(SelectionRequest())
        self.assertEqual(result.seat_id, "alpha")
        self.assertEqual(result.event["schema"], "heavenzfire.event.v1")
        self.assertNotIn("prompt", result.event)
        self.assertNotIn("response", result.event)
        self.assertNotIn("credential", result.event)

    def test_integer_cost_rounds_up_without_float(self):
        router = CheapestCapableRouter([seat("fraction", cost_in=1, cost_out=1)])
        result = router.select(SelectionRequest(estimated_input_tokens=1, estimated_output_tokens=1))
        self.assertEqual(result.estimated_cost_microusd, 1)


if __name__ == "__main__":
    unittest.main()
