"""OPT#19 acceptance tests. Author: Zachary Dakota Hulse."""

import threading
import time
import unittest

from src.utils.embedding_cache import EmbeddingCache


class FakeClock:
    def __init__(self):
        self.value = 100.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class EmbeddingCacheTests(unittest.TestCase):
    def test_normalization_and_model_version_are_keyed(self):
        cache = EmbeddingCache()
        cache.set("embedder", "v1", "  hello\t world ", [1, 2])
        self.assertEqual(cache.get("embedder", "v1", "hello world"), (1.0, 2.0))
        self.assertIsNone(cache.get("embedder", "v2", "hello world"))
        self.assertIsNone(cache.get("other", "v1", "hello world"))
        self.assertIsNone(cache.get("embedder", "v1", "Hello world"))

    def test_ttl_expiration(self):
        clock = FakeClock()
        cache = EmbeddingCache(ttl_seconds=5, clock=clock)
        cache.set("m", "v1", "x", [0.1])
        clock.advance(5)
        self.assertIsNone(cache.get("m", "v1", "x"))
        self.assertEqual(cache.stats().expirations, 1)

    def test_lru_eviction_is_bounded(self):
        cache = EmbeddingCache(max_entries=2)
        cache.set("m", "v1", "a", [1])
        cache.set("m", "v1", "b", [2])
        self.assertEqual(cache.get("m", "v1", "a"), (1.0,))
        cache.set("m", "v1", "c", [3])
        self.assertIsNone(cache.get("m", "v1", "b"))
        self.assertEqual(cache.stats().evictions, 1)
        self.assertEqual(cache.stats().entries, 2)

    def test_concurrent_miss_is_single_flight(self):
        cache = EmbeddingCache()
        calls = []
        results = []
        start = threading.Barrier(8)

        def compute():
            calls.append(1)
            time.sleep(0.04)
            return [3.0, 4.0]

        def worker():
            start.wait()
            results.append(cache.get_or_compute("m", "v1", "same", compute))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(calls), 1)
        self.assertEqual(results, [(3.0, 4.0)] * 8)
        self.assertEqual(cache.stats().computations, 1)
        self.assertEqual(cache.stats().coalesced, 7)

    def test_model_invalidation_is_scoped(self):
        cache = EmbeddingCache()
        cache.set("m1", "v1", "a", [1])
        cache.set("m2", "v1", "a", [2])
        self.assertEqual(cache.invalidate("m1"), 1)
        self.assertIsNone(cache.get("m1", "v1", "a"))
        self.assertEqual(cache.get("m2", "v1", "a"), (2.0,))

    def test_global_invalidation(self):
        cache = EmbeddingCache()
        cache.set("m", "v1", "a", [1])
        self.assertEqual(cache.invalidate(), 1)
        self.assertIsNone(cache.get("m", "v1", "a"))

    def test_invalidation_detaches_inflight_and_prevents_stale_store(self):
        cache = EmbeddingCache()
        started = threading.Event()
        release = threading.Event()
        old_result = []

        def slow_compute():
            started.set()
            release.wait(timeout=2)
            return [1]

        worker = threading.Thread(
            target=lambda: old_result.append(
                cache.get_or_compute("m", "v1", "x", slow_compute)
            )
        )
        worker.start()
        self.assertTrue(started.wait(timeout=2))
        cache.invalidate("m")
        self.assertEqual(
            cache.get_or_compute("m", "v1", "x", lambda: [2]), (2.0,)
        )
        release.set()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(old_result, [(1.0,)])
        self.assertEqual(cache.get("m", "v1", "x"), (2.0,))

    def test_failed_provider_is_not_cached_and_can_retry(self):
        cache = EmbeddingCache()

        def fail():
            raise RuntimeError("provider unavailable")

        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            cache.get_or_compute("m", "v1", "a", fail)
        self.assertEqual(
            cache.get_or_compute("m", "v1", "a", lambda: [9]),
            (9.0,),
        )
        self.assertEqual(cache.stats().failures, 1)

    def test_rejects_non_finite_and_empty_embeddings(self):
        cache = EmbeddingCache()
        with self.assertRaises(ValueError):
            cache.set("m", "v1", "nan", [float("nan")])
        with self.assertRaises(ValueError):
            cache.set("m", "v1", "empty", [])

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            EmbeddingCache(max_entries=0)
        with self.assertRaises(ValueError):
            EmbeddingCache(ttl_seconds=0)


if __name__ == "__main__":
    unittest.main()
