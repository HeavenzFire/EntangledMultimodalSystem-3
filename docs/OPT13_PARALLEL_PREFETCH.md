# OPT#13 — bounded parallel prefetch

## Scope

This branch adds a small, framework-agnostic asynchronous prefetch primitive. It is
not wired into a live UnifiedField service because no runtime adapter or service
contract was verified in the OPT#12 checkpoint.

## Behavior

- Executes independent fetch operations concurrently with a configurable semaphore.
- Preserves input order in returned results.
- Propagates fetcher failures.
- Supports an optional deterministic ternary verification pass per result:
  - `-1`: DENY; any deny rejects the batch.
  - `0`: ABSTAIN; anything other than unanimous allow rejects the batch.
  - `+1`: ALLOW; every validator must allow every result.
- Does not create detached tasks, background workers, persistent caches, or network
  requests. The caller owns fetcher lifecycle and cancellation.

## Verification

Run:

```bash
python -m unittest discover -s tests -p 'test_opt13_parallel_prefetch.py' -v
python benchmarks/opt13_parallel_prefetch.py --items 16 --latency-ms 20 --concurrency 8
```

The benchmark compares sequential and bounded-concurrent synthetic waits on the
machine executing it. Record its emitted values as local measurements only; do not
treat them as production latency or a guaranteed speedup.

## OPT#12 relationship

This branch is based directly on
`opt/12-token-summary-checkpoint-20261214`. OPT#12 files are not edited by this
patch. The integration with UnifiedField/sister-guardian, service workers, and
Zachary's 16-agent orchestrator remains unverified and is deliberately not claimed.
