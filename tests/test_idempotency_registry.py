import threading
import unittest
from src.idempotency import ClaimState, IdempotencyRegistry

class FakeClock:
    def __init__(self): self.value = 0.0
    def __call__(self): return self.value
    def advance(self, seconds): self.value += seconds

class IdempotencyRegistryTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.registry = IdempotencyRegistry(ttl_seconds=10, clock=self.clock)

    def test_first_claim_and_canonical_request(self):
        first = self.registry.begin("order:123", {"amount": 7, "currency": "USD"})
        again = self.registry.begin("order:123", {"currency": "USD", "amount": 7})
        self.assertEqual(first.state, ClaimState.EXECUTE)
        self.assertEqual(again.state, ClaimState.IN_PROGRESS)

    def test_completed_duplicate_replays_defensive_copy(self):
        claim = self.registry.begin("job-1", {"task": "index"})
        self.assertTrue(self.registry.complete(claim, {"accepted": True, "id": 9}))
        replay = self.registry.begin("job-1", {"task": "index"})
        self.assertEqual(replay.state, ClaimState.REPLAY)
        replay.response["id"] = 100
        self.assertEqual(self.registry.begin("job-1", {"task": "index"}).response["id"], 9)

    def test_payload_mismatch_is_conflict(self):
        claim = self.registry.begin("same", {"amount": 1})
        self.registry.complete(claim, {"ok": True})
        self.assertEqual(self.registry.begin("same", {"amount": 2}).state, ClaimState.CONFLICT)

    def test_completed_entry_expires(self):
        claim = self.registry.begin("ttl", {"v": 1})
        self.registry.complete(claim, {"done": True})
        self.clock.advance(10)
        self.assertEqual(self.registry.begin("ttl", {"v": 1}).state, ClaimState.EXECUTE)

    def test_pending_claim_does_not_expire_and_can_be_abandoned(self):
        claim = self.registry.begin("slow", {"v": 1})
        self.clock.advance(1000)
        self.assertEqual(self.registry.begin("slow", {"v": 1}).state, ClaimState.IN_PROGRESS)
        self.assertTrue(self.registry.abandon(claim))
        self.assertEqual(self.registry.begin("slow", {"v": 1}).state, ClaimState.EXECUTE)

    def test_stale_claim_is_fenced(self):
        stale = self.registry.begin("fenced", {"v": 1})
        self.assertTrue(self.registry.abandon(stale))
        current = self.registry.begin("fenced", {"v": 1})
        self.assertFalse(self.registry.complete(stale, {"stale": True}))
        self.assertTrue(self.registry.complete(current, {"current": True}))

    def test_concurrent_duplicate_claim_has_one_executor(self):
        barrier = threading.Barrier(12)
        results = []
        lock = threading.Lock()
        def worker():
            barrier.wait()
            result = self.registry.begin("race", {"payload": "same"}).state
            with lock: results.append(result)
        threads = [threading.Thread(target=worker) for _ in range(12)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=2)
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(results.count(ClaimState.EXECUTE), 1)
        self.assertEqual(results.count(ClaimState.IN_PROGRESS), 11)

    def test_invalid_keys_and_requests_rejected(self):
        for key in ("", "has spaces", "bad/key", "x" * 201):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.registry.begin(key, {})
        with self.assertRaises(ValueError):
            self.registry.begin("nan", {"value": float("nan")})

    def test_invalid_response_does_not_complete_claim(self):
        claim = self.registry.begin("bad-response", {"v": 1})
        with self.assertRaises(ValueError):
            self.registry.complete(claim, {"value": object()})
        self.assertEqual(self.registry.begin("bad-response", {"v": 1}).state,
                         ClaimState.IN_PROGRESS)

if __name__ == "__main__":
    unittest.main()
