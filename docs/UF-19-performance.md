# UF-19 Performance

## Scope and safety

The performance harness is dependency-free and opt-in. It measures local callable
latency (min/mean/p50/p95/p99/max), aggregate throughput, and Python-traced peak
allocation. Warmups are excluded. Every measured output can be checked by a validator;
a failed check raises immediately. Operation exceptions are never hidden.

The harness does not send telemetry, persist inputs, or serialize operation outputs.
Its event uses the shared envelope identifier `heavenzfire.event.v1` and a strict
allow-list of aggregate metric keys. Unknown keys, arbitrary nested fields, non-finite
numbers, and unbounded source identifiers are rejected. Event payloads contain numeric
aggregates only; runtime strings and descriptive metadata stay local. The event is returned to the
caller; no network or ledger transport is assumed. The integration owner must publish
it through the approved ledger adapter once that adapter's contract is present.

The runner caps warmups at 10,000 and measured iterations at 100,000, so a caller
cannot accidentally request an unbounded run. Existing process-wide `tracemalloc`
sessions are preserved: this harness does not stop
a tracing session it did not start. When tracing is already active, the peak delta is
process-shared and should be interpreted as an approximation, not isolated attribution.

## Run

```bash
python -m unittest discover -s tests -p "test_performance.py" -v
python benchmarks/run_performance.py --warmups 3 --iterations 30
python benchmarks/run_performance.py --warmups 5 --iterations 100 --output performance.json
```

Run on an otherwise idle machine; record Python version, implementation, platform,
iteration count and warmup count. Compare like-for-like environments. Do not treat
single-run numbers as an SLO or production capacity claim.

## Acceptance and adversarial coverage

- Reject zero/negative/bool iteration counts and malformed warmup counts.
- Reject invalid validators and non-callable operations.
- Fail closed when any warmup or measured result fails validation.
- Propagate operation exceptions; never report a partial success.
- Bound work by explicit caps (10,000 warmups; 100,000 measured iterations).
- Reject arbitrary event fields and nested values that could carry user/request data.
- Keep event payloads numeric-only; runtime strings remain local.
- Preserve caller-owned `tracemalloc` sessions.
- Verify percentile ordering, non-negative memory/throughput, and event schema.

## Interpretation

`tracemalloc_peak_bytes` covers Python-tracked allocations in this process, not total
RSS, native extensions, GPU memory, or system-wide memory. Throughput is computed from
the sum of measured operation durations and excludes warmups. This harness is a
reproducible microbenchmark primitive, not a substitute for end-to-end load, soak,
network-fault, or production profiling.
