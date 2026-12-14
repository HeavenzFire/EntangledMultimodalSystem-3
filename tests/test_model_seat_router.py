import unittest

from frankenstein.seat_router import (
    DataClassification,
    ExecutionMode,
    ModelSeat,
    ModelSeatRouter,
    RouteDenied,
    RouteRequest,
)


def seat(seat_id, *, local, priority=10, tasks=frozenset({"general"}),
         capabilities=frozenset({"text"}), cost=0, adapter=None, enabled=True):
    return ModelSeat(
        seat_id=seat_id,
        provider="local-provider" if local else "remote-provider",
        model=f"{seat_id}-model",
        adapter_key=adapter or seat_id,
        local=local,
        tasks=tasks,
        capabilities=capabilities,
        cost_tier=cost,
        priority=priority,
        enabled=enabled,
    )


class ModelSeatRouterTests(unittest.TestCase):
    def test_offline_never_selects_remote_or_falls_back_to_cloud(self):
        router = ModelSeatRouter([seat("cloud", local=False)])
        with self.assertRaises(RouteDenied):
            router.route(RouteRequest(mode=ExecutionMode.OFFLINE))
        self.assertEqual(router.ledger.events[-1]["decision"], "DENY")

    def test_hybrid_prefers_local_even_when_cloud_has_better_priority(self):
        router = ModelSeatRouter([
            seat("cloud", local=False, priority=0),
            seat("local", local=True, priority=0),
        ])
        result = router.route(RouteRequest(mode=ExecutionMode.HYBRID))
        self.assertEqual(result.seat_id, "local")

    def test_hybrid_remote_requires_explicit_opt_in(self):
        router = ModelSeatRouter([seat("cloud", local=False)])
        with self.assertRaises(RouteDenied):
            router.route(RouteRequest(mode=ExecutionMode.HYBRID))
        result = router.route(RouteRequest(
            mode=ExecutionMode.HYBRID,
            allow_remote=True,
            data_classification=DataClassification.PUBLIC,
        ))
        self.assertEqual(result.seat_id, "cloud")

    def test_private_remote_requires_separate_data_consent(self):
        router = ModelSeatRouter([seat("cloud", local=False)])
        request = RouteRequest(
            mode=ExecutionMode.ONLINE,
            allow_remote=True,
            data_classification=DataClassification.PRIVATE,
        )
        with self.assertRaises(RouteDenied):
            router.route(request)
        allowed = router.route(RouteRequest(
            mode=ExecutionMode.ONLINE,
            allow_remote=True,
            remote_data_consent=True,
            data_classification=DataClassification.PRIVATE,
        ))
        self.assertEqual(allowed.seat_id, "cloud")

    def test_capability_task_cost_and_disabled_filters(self):
        router = ModelSeatRouter([
            seat("disabled", local=True, enabled=False),
            seat("cheap-text", local=True, cost=0),
            seat("audio", local=True, capabilities=frozenset({"text", "audio"})),
        ])
        result = router.route(RouteRequest(
            required_capabilities=frozenset({"text", "audio"}),
            max_cost_tier=0,
        ))
        self.assertEqual(result.seat_id, "audio")

    def test_preference_only_applies_to_eligible_seats(self):
        router = ModelSeatRouter([
            seat("local", local=True),
            seat("cloud", local=False),
        ])
        result = router.route(RouteRequest(
            mode=ExecutionMode.OFFLINE,
            preferred_seat="cloud",
        ))
        self.assertEqual(result.seat_id, "local")

    def test_stable_tie_breaking(self):
        router = ModelSeatRouter([
            seat("zeta", local=True, priority=5),
            seat("alpha", local=True, priority=5),
        ])
        self.assertEqual(router.route(RouteRequest()).seat_id, "alpha")

    def test_ledger_has_contract_and_never_logs_prompt(self):
        router = ModelSeatRouter([seat("local", local=True)])
        router.route(RouteRequest())
        event = router.ledger.events[-1]
        self.assertEqual(event["schema"], "heavenzfire.event.v1")
        self.assertEqual(event["event_type"], "model.seat.routed")
        self.assertNotIn("prompt", event)
        self.assertNotIn("response", event)
        self.assertNotIn("credential", event)

    def test_event_sink_receives_same_metadata(self):
        seen = []
        router = ModelSeatRouter([seat("local", local=True)], event_sink=seen.append)
        router.route(RouteRequest())
        self.assertEqual(seen, router.ledger.events)

    def test_duplicate_ids_and_invalid_cost_are_rejected(self):
        with self.assertRaises(ValueError):
            ModelSeatRouter([seat("same", local=True), seat("same", local=True)])
        with self.assertRaises(ValueError):
            ModelSeatRouter([seat("bad", local=True, cost=-1)])

    def test_missing_adapter_prevents_route_when_registry_is_supplied(self):
        router = ModelSeatRouter([seat("local", local=True)], adapters={})
        with self.assertRaises(RouteDenied):
            router.route(RouteRequest())


if __name__ == "__main__":
    unittest.main()
