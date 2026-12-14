# OPT#5 — Bounded swarm batch dispatch

## Scope

A standalone, dependency-free dispatch primitive for callers that already own worker selection and authorization. It accepts an iterable and worker callback, submits finite batches, caps concurrent calls at `min(max_workers, batch_size)`, returns results in input order, and isolates per-item exceptions by class name. It does not log task payloads or exception messages.

## Safety and integration boundaries

- No network, shell, filesystem, model, or credential access is implemented.
- No automatic retries: workers may perform non-idempotent actions.
- No implicit routing, remote fallback, or permission escalation.
- Inputs are consumed batch-by-batch; the dispatcher does not materialize the entire input iterable before starting work. The report retains results so the caller can inspect them in original order.
- This is an adapter seam, not a production integration into Frankenstein, UnifiedField, Sister Guardian, or PeerLink. No stable authorized dispatch contract was established by this change.

## Relationship to other optimizations

- OPT#2 routing cache can reduce route-decision overhead; OPT#5 controls bounded dispatch after a caller has selected an authorized worker. Neither substitutes for the other's policy or health checks.
- OPT#3 LRU byte bounds are separate from OPT#5's in-flight task bound. The dispatcher bounds concurrent work, not the size of caller payloads or retained results.
- OPT#4 (`heavenzfire_incremental_verify.py`) is specifically an opt-in incremental verifier for the append-only JSONL event ledger, with a local SQLite verification index; it is not a general-purpose batch/artifact hashing API. OPT#5 does not depend on or alter OPT#4. If an authorized caller records dispatch lifecycle events in that ledger, the event contract and append/verify policy remain owned by the ledger integration. Full verification remains appropriate at trust boundaries; the OPT#4 index is a performance hint, not a signed checkpoint.

## Verification

Run focused tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_swarm_batch_dispatch.py' -v
```

Run local comparison:

```bash
PYTHONPATH=src python benchmarks/swarm_batch_dispatch.py --items 1000 --workers 4 --batch-size 32 --delay-ms 1
```

The benchmark compares sequential and batched execution for a local SHA-256 CPU stub and a synthetic blocking-wait stub. It is not model inference, network I/O, production swarm throughput, or end-to-end latency. Threading may be slower for CPU-bound Python work; use measured workload-specific results, not a blanket speedup claim.

## Evidence ledger

- Local verification: 7 focused unit tests passed on Python 3.13.5.
- Initial CPU-only run (4,000 items, 256-byte payload, 4 workers, batch 32): sequential 0.004131 s / 968,320.9 items/s; batched 0.068457 s / 58,430.84 items/s; ratio 0.0603x. This run preceded the streaming-input refinement and is retained as a warning, not a final performance claim.
- Final local run (Python 3.13.5; 1,000 items, 256-byte CPU payload, 4 workers, batch 32, 1 ms synthetic blocking delay): CPU stub sequential 0.000762 s / 1,312,022.59 items/s vs batched 0.015188 s / 65,842.26 items/s (0.0502x); blocking stub sequential 1.104915 s / 905.05 items/s vs batched 0.305045 s / 3,278.20 items/s (3.6221x). These are single local microbenchmark runs, not statistical estimates.
- Runtime integration with live model endpoints, UnifiedField, Sister Guardian, and PeerLink remains unverified.
