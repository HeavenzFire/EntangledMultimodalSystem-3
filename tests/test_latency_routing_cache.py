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
        self.assertEqual(cache.stats().estimated_bytes, 0)

    def test_lru_eviction_is_bounded(self):
        cache = RouteCache(max_entries=2, ttl_seconds=30)
        cache.put("a", 1); cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.put("c", 3)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.stats().size, 2)
        self.assertEqual(cache.stats().evictions, 1)

    def test_byte_budget_evicts_least_recently_used(self):
        cache = RouteCache(max_entries=10, max_bytes=18, ttl_seconds=30)
        cache.put("a", "one")
        cache.put("b", "two")
        self.assertEqual(cache.get("a"), "one")
        cache.put("c", "three")
        stats = cache.stats()
        self.assertLessEqual(stats.estimated_bytes, stats.max_bytes)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(stats.evictions, 1)

    def test_oversize_entry_is_rejected_without_flushing_cache(self):
        cache = RouteCache(max_entries=4, max_bytes=20, ttl_seconds=30)
        cache.put("a", "ok")
        before = cache.stats().estimated_bytes
        cache.put("oversized-key", "x" * 100)
        self.assertEqual(cache.get("a"), "ok")
        self.assertEqual(cache.stats().estimated_bytes, before)
        self.assertEqual(cache.stats().rejected_oversize, 1)

    def test_prune_expired_reclaims_estimated_budget(self):
        clock = FakeClock()
        cache = RouteCache(max_entries=4, max_bytes=100, ttl_seconds=2, clock=clock)
        cache.put("a", "one")
        cache.put("b", "two")
        clock.now = 2.1
        self.assertEqual(cache.prune_expired(), 2)
        self.assertEqual(cache.stats().estimated_bytes, 0)
        self.assertEqual(cache.stats().expirations, 2)

    def test_invalid_byte_budget_rejected(self):
        with self.assertRaises(ValueError):
            RouteCache(max_bytes=0)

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
