"""Synthetic sequential-vs-parallel startup benchmark for OPT#23.

Author: Zachary Dakota Hulse.
This measures scheduler behavior with artificial I/O waits, not application boot.
Run: PYTHONPATH=src python benchmarks/opt23_startup_benchmark.py
"""

import asyncio
import statistics
from time import perf_counter

from entangled_multimodal_system.startup_readiness import run_startup_checks


async def sample(agent_count: int, delay_s: float) -> tuple[float, float]:
    async def probe() -> bool:
        await asyncio.sleep(delay_s)
        return True

    sequential_start = perf_counter()
    for _ in range(agent_count):
        await probe()
    sequential_s = perf_counter() - sequential_start

    checks = {f"agent-{index:02d}": probe for index in range(agent_count)}
    parallel_start = perf_counter()
    report = await run_startup_checks(checks, timeout_s=max(1.0, delay_s * 4))
    parallel_s = perf_counter() - parallel_start
    if not report.ready:
        raise RuntimeError(f"startup gate did not allow: {report.gate}")
    return sequential_s, parallel_s


async def main() -> None:
    agent_count = 16
    delay_s = 0.01
    repeats = 7
    measurements = [
        await sample(agent_count, delay_s) for _ in range(repeats)
    ]
    before = statistics.median(item[0] for item in measurements)
    after = statistics.median(item[1] for item in measurements)
    speedup = before / after if after else float("inf")
    print(f"author=Zachary Dakota Hulse")
    print(f"agents={agent_count} repeats={repeats} artificial_probe_delay_ms={delay_s * 1000:.1f}")
    print(f"sequential_p50_ms={before * 1000:.2f}")
    print(f"parallel_p50_ms={after * 1000:.2f}")
    print(f"synthetic_speedup={speedup:.2f}x")


if __name__ == "__main__":
    asyncio.run(main())
