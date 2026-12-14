import unittest

from src.latency_routing import RouteCache, RouteCandidate, RouteSelector


class FakeClock:
    def __init__(self): self.now = 0.0
    def __call__(self): return self.now


class RouteCacheTests(unittest.TestCase):
    def test_hit_and_key_versioning(self):
        selector = RouteSelector([RouteCandidate("local", frozenset({"text"}), 1)])
        first = selector.select("chat", ["text"], ["text"])
        second = selector.select("chat", ["text"], ["text"])
        self.assertEqual(first.name, second.name)
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        selector.policy_version = "2"
        self.assertFalse(selector.select("chat", ["text"], ["text"]).cached)

    def test_ttl_expiration(self):
        clock = FakeClock()
        cache = RouteCache(max_entries=2, ttl_seconds=1, clock=clock)
        cache.put("a", "route-a")
        clock.now = 1.01
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.stats().expirations, 1)

    def test_lru_eviction_is_bounded(self):
        cache = RouteCache(max_entries=2, ttl_seconds=30)
        cache.put("a", 1); cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.put("c", 3)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.stats().size, 2)
        self.assertEqual(cache.stats().evictions, 1)

    def test_unhealthy_cached_route_is_not_executed(self):
        candidate = RouteCandidate("fast", frozenset({"text"}), 10, True)
        selector = RouteSelector([candidate])
        selector.select("chat", ["text"], ["text"])
        selector._candidates = (RouteCandidate("fast", frozenset({"text"}), 10, False),)
        selector._by_name = {"fast": selector._candidates[0]}
        result = selector.select("chat", ["text"], ["text"])
        self.assertEqual(result.name, "local-fallback")
        self.assertFalse(result.cached)

    def test_fallback_when_no_compatible_route(self):
        selector = RouteSelector([RouteCandidate("text-only", frozenset({"text"}))])
        self.assertEqual(selector.select("vision", ["image"], ["gpu"]).name, "local-fallback")

    def test_registry_replacement_invalidates(self):
        selector = RouteSelector([RouteCandidate("a", frozenset({"text"}), 1)])
        selector.select("chat", ["text"], ["text"])
        selector.replace_registry([RouteCandidate("b", frozenset({"text"}), 2)], "2")
        result = selector.select("chat", ["text"], ["text"])
        self.assertEqual(result.name, "b")
        self.assertFalse(result.cached)


if __name__ == "__main__": unittest.main()
