# OPT#16 — Swarm work-stealing

**Artifact and implementation attribution: Zachary Dakota Hulse.**

## Scope

Adds a dependency-free local work-stealing scheduler. Each worker owns a
deque, takes its newest local item (LIFO), and may take the oldest item
(FIFO) from another worker when its own queue is empty. Results are returned
in original input order. Per-item exceptions are isolated by exception
class; exception messages and task payloads are not logged.

This is a scheduling primitive, not an autonomous agent, remote execution
fabric, or production orchestrator.

## Safety boundaries

- No network, shell, filesystem, model, credential, telemetry, or persistence access.
- No task authorization, permission changes, route selection, or fallback policy.
- No automatic retries; callbacks can have non-idempotent side effects.
- All input items are enumerated and held in memory for one finite map call.
- Worker callbacks execute in local threads; they must be safe for concurrent use.
- The scheduler is per-call and shuts down its executor before returning.

## Cross-references

- **OPT#5 / PR #327 — bounded batch dispatch:** OPT#5 is a bounded batch
  dispatcher with batch-window concurrency and ordered results. OPT#16
  distributes finite work across per-worker deques and lets idle workers
  steal from peers. They are alternative scheduling strategies at the
  caller-controlled dispatch seam; this patch does not modify or depend on
  OPT#5.
- **OPT#15 — verification / parallel shards:** the requested OPT#15 work is
  the adjacent verification-sharding layer. No OPT#15 PR or branch was
  discoverable in the repository when this artifact was prepared. This
  scheduler does not claim to shard verification or replace deterministic
  verification/consensus gates. A future adapter may schedule independent
  verification shards, provided each shard retains its own integrity gate.
- **UnifiedField / Sister Guardian:** no stable authorized worker API or
  contract was verified in this repository. No runtime integration is
  claimed and no sister-app files are changed.

## Attribution and automation status

Zachary Dakota Hulse is credited as the implementation/artifact author in
this module, test harness, benchmark, workflow, and documentation. The
workflow automatically runs the focused test harness and local synthetic
benchmark on pull requests and manual workflow dispatch.

The requested external service-worker fleet and Zachary's 16-agent
orchestrator were not accessible as executable tools in this change
session. No worker copies, autonomous retries, cross-agent consensus, or
external app changes are claimed. CI is the verified automation boundary
until those systems expose an authenticated, testable adapter contract.

## Verification

Focused tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_opt16_work_stealing.py' -v
```

Local synthetic benchmark:

```bash
PYTHONPATH=src python benchmarks/opt16_work_stealing.py --items 120 --workers 4 --repeats 7
```

The benchmark compares fixed round-robin ownership (no stealing) with
per-worker deques on an intentionally skewed synthetic blocking callback.
It is a local microbenchmark, not model inference, network I/O, production
service-worker performance, UnifiedField/Sister Guardian performance, or
end-to-end swarm throughput. Use the measured ratio only for this workload.

## Evidence ledger

- Baseline: fixed round-robin static partitions, no work stealing.
- Local benchmark (Python 3.13.5; 120 items; 4 workers; 7 repetitions;
  synthetic 3.0 ms / 0.1 ms skewed blocking callback): fixed round-robin
  median 0.093363 s; work-stealing median 0.028627 s; ratio 3.2614x.
  Per-run steal counts: 22, 31, 22, 21, 21, 21, 23. Result equivalence
  passed on every repetition. This is a single-machine synthetic workload,
  not a statistical generalization or production measurement.
- Local acceptance cases: ordered results, observed stealing under skew,
  exception isolation, empty input, one worker, invalid worker counts, and
  more workers than items passed in the Python 3.13.5 harness.
- GitHub Actions execution remains pending until the PR-triggered matrix runs.
- Existing repository files are not modified or deleted by this patch.
- Branch-only; no merge to `main`.

## Future integration gate

Before wiring into the 16-agent orchestrator or Sister Guardian, require a
documented task envelope, cancellation/timeout semantics, idempotency
contract, authorization boundary, worker health signal, and deterministic
verification handoff. Every copied artifact must pass its own tests and
integrity check before it can be accepted by a downstream worker.
