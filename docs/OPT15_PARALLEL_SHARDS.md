# OPT#15 — Verification / Parallel Shards

## Scope and relationship to OPT#14

OPT#15 adds deterministic cross-verification for already-framed, independent
byte shards. OPT#14 remains the streaming JSONL parser and per-record memory
boundary in `optimizations/opt14_streaming_memory.py`. The parser is not
shared across worker threads: callers must frame complete shards first, then
submit each immutable shard to this verifier. No global parser state is split
or mutated concurrently.

## Contract

- Shards are snapshotted to immutable bytes before dispatch.
- Each shard is checked by every supplied verifier.
- Active verification futures are bounded by `max_in_flight` (default: twice `max_workers`).
- Results are emitted in original shard order, regardless of completion order.
- `True` maps to ALLOW (+1), `False` to DENY (-1), and explicit ABSTAIN
  remains 0.
- A verifier exception maps to ABSTAIN, never ALLOW.
- DENY dominates; otherwise ABSTAIN blocks acceptance; only unanimous ALLOW
  produces ALLOW consensus.
- No verifier is treated as an independent agent unless the caller actually
  supplies a distinct verifier implementation. This library does not spawn
  external agents or claim an orchestrator is connected.

## Validation

Run the focused tests:

```bash
python -m unittest discover -s tests -p 'test_opt15_parallel_shards.py'
```

Run the benchmark:

```bash
python benchmarks/opt15_parallel_shards.py --shards 128 --bytes-per-shard 4096 --workers 4 --repeat 7
```

The benchmark executes the same payloads and verifiers sequentially and in
parallel, checks output equivalence, and prints median elapsed times, sample dispersion, and speedup.
Thread parallelism is not guaranteed to improve CPU-bound Python work because
of interpreter scheduling/GIL effects. Treat a single run as a smoke
measurement; repeat with fixed hardware/runtime and report median and spread
before claiming a performance gain.

## Honest evidence status

- Implementation and tests are committed on the OPT#15 branch only.
- CI results are not implied by local test definitions.
- Before/after performance numbers are not claimed until the benchmark is
  executed in the target runtime.
- UnifiedField / Sister Guardian and the external 16-agent orchestrator are
  integration targets, not verified connections in this patch. The separate
  `agent15/consensus-hardening-20261214` branch contains an evidence-bound
  independent-review protocol; it is not imported or runtime-wired here.
- The implementation uses a bounded local Python thread pool. It is not a
  browser Service Worker and does not claim to launch Zachary's 16-agent
  orchestrator. A caller must supply genuinely independent verifier functions.
- No existing files are modified or deleted by this patch.
