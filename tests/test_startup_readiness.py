"""Tests for OPT#23 startup readiness. Author: Zachary Dakota Hulse."""

import asyncio
import unittest

from entangled_multimodal_system.startup_readiness import (
    Gate,
    ProbeResult,
    aggregate_gate,
    run_startup_checks,
)


class StartupReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def test_independent_probes_run_concurrently(self):
        started = 0
        all_started = asyncio.Event()
        lock = asyncio.Lock()

        async def probe():
            nonlocal started
            async with lock:
                started += 1
                if started == 16:
                    all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=0.5)
            return True

        report = await run_startup_checks(
            {f"agent-{index:02d}": probe for index in range(16)},
            timeout_s=1.0,
            max_concurrency=16,
        )
        self.assertEqual(report.gate, Gate.ALLOW)
        self.assertEqual(len(report.probes), 16)
        self.assertEqual([item.name for item in report.probes], sorted(
            item.name for item in report.probes
        ))

    async def test_false_probe_denies_readiness(self):
        async def available():
            return True

        async def unavailable():
            return False

        report = await run_startup_checks(
            {"network": available, "required-service": unavailable}
        )
        self.assertEqual(report.gate, Gate.DENY)
        self.assertFalse(report.ready)

    async def test_exception_abstains_instead_of_allowing(self):
        async def broken():
            raise OSError("probe failed")

        report = await run_startup_checks({"dependency": broken})
        self.assertEqual(report.gate, Gate.ABSTAIN)

    async def test_timeout_abstains(self):
        async def slow():
            await asyncio.sleep(0.05)
            return True

        report = await run_startup_checks(
            {"slow": slow}, timeout_s=0.001
        )
        self.assertEqual(report.gate, Gate.ABSTAIN)

    async def test_empty_checks_abstain(self):
        report = await run_startup_checks({})
        self.assertEqual(report.gate, Gate.ABSTAIN)

    async def test_concurrency_is_bounded_without_deadlock(self):
        async def available():
            await asyncio.sleep(0)
            return True

        report = await run_startup_checks(
            {str(index): available for index in range(32)},
            max_concurrency=4,
        )
        self.assertEqual(report.gate, Gate.ALLOW)
        self.assertEqual(len(report.probes), 32)

    def test_ternary_precedence_is_deterministic(self):
        self.assertEqual(aggregate_gate(()), Gate.ABSTAIN)
        self.assertEqual(
            aggregate_gate((ProbeResult("a", Gate.ABSTAIN, 0.0),)),
            Gate.ABSTAIN,
        )
        self.assertEqual(
            aggregate_gate((
                ProbeResult("a", Gate.ABSTAIN, 0.0),
                ProbeResult("b", Gate.DENY, 0.0),
            )),
            Gate.DENY,
        )
        self.assertEqual(
            aggregate_gate((ProbeResult("a", Gate.ALLOW, 0.0),)),
            Gate.ALLOW,
        )


if __name__ == "__main__":
    unittest.main()
