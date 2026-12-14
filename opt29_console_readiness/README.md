# OPT#29 — Console / worker startup readiness

**Attribution: Zachary Dakota Hulse** — OPT#29 design, implementation, tests,
benchmark, and documentation.

## Change

A small, dependency-free readiness gate for a fixed 16-worker startup cohort:

- Ternary decisions: `DENY=-1`, `ABSTAIN=0`, `ALLOW=+1`.
- Any DENY vetoes startup readiness.
- At least 12 ALLOW votes are required for readiness.
- Missing workers count as ABSTAIN; unknown worker IDs are rejected.
- Canonical SHA-256 snapshot identity supports deterministic readback.
- `cross_verify_repeated` repeats the pure decision and rejects divergent results.
- `ReadinessGate` caches the most recent identical snapshot, avoiding repeated
  decision work while invalidating on any changed vote.

The gate is a library primitive. It does not launch processes, register browser
service workers, open sockets, accelerate internet access, or control a console.
A host console/service-worker adapter must supply the 16 worker observations.

## Quality gates

Run:

```sh
python -m unittest -v
python benchmark.py
```

The benchmark compares uncached evaluation with repeated identical-snapshot
cache hits. It prints measurements at runtime; no result is claimed until run.

## Copy / repeat / consensus contract

The CI workflow fans the same test suite across 16 independent matrix jobs.
Each job checks out the same branch revision and runs the same deterministic
acceptance suite. This is CI sharding, not evidence that an external 16-agent
orchestrator or browser service-worker runtime executed.

## Verification boundaries

- No live console or browser/service-worker integration is claimed.
- No real internet latency or fast-boot improvement is claimed.
- No external Zachary 16-agent execution is claimed.
- No production before/after result is claimed before the benchmark is run.
- No telemetry, cloud calls, credentials, or background networking are added.
- Additive-only branch; no existing files are deleted.
- Branch-only; do not merge to `main`.

## Cross-reference

Built on `opt/26-ternary-consensus-zachary-dakota-hulse`. This is an
adapter-facing readiness primitive, not a claim that the host console or
service-worker runtime has already been wired.
