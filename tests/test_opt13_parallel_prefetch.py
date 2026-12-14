import asyncio
import unittest

from heavenzfire.optimization.parallel_prefetch import (
    ABSTAIN,
    ALLOW,
    DENY,
    PrefetchGateError,
    parallel_prefetch,
    ternary_consensus,
)


class ParallelPrefetchTests(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_input_order_and_bounds_concurrency(self):
        active = 0
        peak = 0

        async def fetch(value):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01 * (4 - value))
            active -= 1
            return value * 10

        result = await parallel_prefetch(
            [1, 2, 3], fetch, max_concurrency=2
        )
        self.assertEqual(result, [10, 20, 30])
        self.assertLessEqual(peak, 2)
        self.assertEqual(peak, 2)

    async def test_unanimous_allow_returns_results(self):
        async def fetch(value):
            return value

        result = await parallel_prefetch(
            [1, 2], fetch, validators=[lambda value: ALLOW, lambda value: ALLOW]
        )
        self.assertEqual(result, [1, 2])

    async def test_deny_wins_over_allow_and_abstain(self):
        async def fetch(value):
            return value

        with self.assertRaises(PrefetchGateError) as caught:
            await parallel_prefetch(
                [1], fetch,
                validators=[lambda value: ALLOW, lambda value: DENY],
            )
        self.assertEqual(caught.exception.decision, DENY)

    async def test_abstain_fails_closed(self):
        async def fetch(value):
            return value

        with self.assertRaises(PrefetchGateError) as caught:
            await parallel_prefetch([1], fetch, validators=[lambda value: ABSTAIN])
        self.assertEqual(caught.exception.decision, ABSTAIN)

    async def test_fetcher_exception_propagates(self):
        async def fetch(value):
            raise LookupError("upstream unavailable")

        with self.assertRaises(LookupError):
            await parallel_prefetch([1], fetch)

    async def test_fetcher_failure_cancels_sibling_tasks(self):
        sibling_started = asyncio.Event()
        sibling_cancelled = asyncio.Event()

        async def fetch(value):
            if value == 0:
                await sibling_started.wait()
                raise LookupError("failed")
            sibling_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                sibling_cancelled.set()

        with self.assertRaises(LookupError):
            await parallel_prefetch([0, 1], fetch, max_concurrency=2)
        self.assertTrue(sibling_cancelled.is_set())

    async def test_empty_input_does_not_call_fetcher(self):
        async def fetch(value):
            raise AssertionError("must not be called")

        self.assertEqual(await parallel_prefetch([], fetch), [])

    async def test_invalid_concurrency_is_rejected(self):
        async def fetch(value):
            return value

        with self.assertRaises(ValueError):
            await parallel_prefetch([1], fetch, max_concurrency=0)


class TernaryConsensusTests(unittest.TestCase):
    def test_consensus_truth_table(self):
        self.assertEqual(ternary_consensus([ALLOW, ALLOW]), ALLOW)
        self.assertEqual(ternary_consensus([ALLOW, ABSTAIN]), ABSTAIN)
        self.assertEqual(ternary_consensus([DENY, ALLOW]), DENY)

    def test_empty_or_invalid_votes_are_rejected(self):
        with self.assertRaises(ValueError):
            ternary_consensus([])
        with self.assertRaises(ValueError):
            ternary_consensus([2])


if __name__ == "__main__":
    unittest.main()
