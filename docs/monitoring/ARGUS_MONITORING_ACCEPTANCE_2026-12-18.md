# ARGUS Monitoring — Acceptance and Verification Plan

**Owner:** Zachary Dakota Hulse  
**Date:** 2026-12-18  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `seegool/w11-argus-monitoring-zachary-dakota-hulse`  
**Evidence baseline:** `4a0397199c596e72dea35bbc53c1f788353e35f6`

## Status

This is a test-plan and evidence record, not a completion claim. No tests were executed as part of this inspection. No workflow run or commit status was returned for the evidence baseline. Do not mark any test as passed until its output and commit association are captured.

## Verified repository facts

- The remote branch existed and pointed exactly to `4a0397199c596e72dea35bbc53c1f788353e35f6` at inspection.
- That commit changes only `docs/avatar/ARGUS_RIG_INSTALL.md`; its subject is `Clarify ARGUS rig acceptance command`.
- The latest commit is unsigned.
- Branch protection is disabled and no required status checks are configured.
- GitHub returned zero push-event workflow runs, zero pull-request-event workflow runs, and zero combined commit statuses for the baseline SHA.
- The repository has a generic monitor at `src/core/system_monitor.py` with 16 existing test methods in `tests/test_system_monitor.py`.
- The repository has an ARGUS avatar rig at `src/metaphysical/mathematics/core/persona_rig/argus_rig.py` with 10 test methods in `tests/test_argus_avatar_rig.py`. These are rig tests, not monitoring tests.
- The only file under `src/entangled_multimodal_system/monitoring/` is `quantum_telemetry.py`; it has no dedicated test file in the inspected tree. Its constructor configures an OTLP exporter and creates a Qiskit Runtime service/backend. That external telemetry / credential behavior must not be enabled or treated as acceptable under a zero-telemetry, self-hosted design without an explicit local-only redesign and isolation tests.

## CI trigger audit

The existing workflow filters do not match this `seegool/*` branch:

| Workflow | Existing push / PR branch filter | Expected jobs | Matches this branch? |
|---|---|---:|---|
| `.github/workflows/ci.yml` | push: `main`, `feature/*`; PR base: `main` | 6 test matrix + lint + security + docs | No |
| `.github/workflows/automated-testing.yml` | push: `main`, `feature/*`; PR base: `main` | 2 test matrix | No |
| `.github/workflows/test.yml` | push/PR: `main`, `feature/security-enhancements` | 3 test matrix | No |
| `.github/workflows/security-and-test.yml` | push/PR: `main`, `feature/security-enhancements` | 2 test matrix | No |
| `.github/workflows/code-quality.yml` | push/PR: `main` | lint + docs | No |

Consequently, an ordinary push to this branch is not expected to start these workflows. The zero-run result is consistent with the workflow filters; it is not proof that the workflows themselves are broken. No `workflow_dispatch` trigger was established in the inspected CI/test workflows.

## Exact test plan

Run from the repository root on this branch. Capture the command, interpreter version, dependency-install result, exit code, test summary, and resulting commit SHA for every run.

### Gate A — focused existing monitor tests

```bash
python -m pytest tests/test_system_monitor.py -q
```

Inventory: 16 test methods exist in this file. Expected collected count is 16 if collection succeeds; this is an inventory count, not a pass count.

### Gate B — ARGUS rig regression (adjacent scope only)

```bash
python -m unittest discover -s tests -p test_argus_avatar_rig.py -v
```

Inventory: 10 test methods. This protects the ARGUS avatar rig and must not be reported as monitoring coverage.

### Gate C — syntax / import compilation

```bash
python -m compileall -q src tests
```

Record exit code and any emitted diagnostics. This does not replace runtime tests.

### Gate D — complete repository test suite

```bash
python -m pytest tests/ -q
```

Run only after dependencies from the repository's declared test/runtime requirements are installed. Record collection errors, skipped tests, failures, and total duration separately. Do not silently downgrade to a smaller suite if dependency installation or collection fails.

### Gate E — monitoring-specific coverage gap

Before accepting an ARGUS monitoring implementation, identify the intended monitoring module and add focused tests for:
- normal sample ingestion and metric shape;
- threshold boundaries (below, equal to, above);
- malformed, missing, stale, and out-of-order samples;
- bounded history and deterministic reset;
- alert deduplication / repeated threshold crossings;
- exception and timeout handling without swallowing failures;
- concurrency / repeated polling behavior where supported;
- no network egress, no third-party exporter, no secrets or credentials required;
- deterministic offline operation and explicit authorization for any future export.

Current status: zero dedicated tests found for `quantum_telemetry.py`; no distinct ARGUS monitoring implementation was identified by the inspected ARGUS paths. The generic `SystemMonitor` is not evidence that an ARGUS-specific monitoring subsystem exists.

### Gate F — CI proof

A CI run must be tied to the final branch HEAD and must show every required job completed successfully. First correct branch coverage in a branch-only workflow change (or use another explicitly authorized CI mechanism). The current workflow filters exclude this branch. Do not merge or target a write at `main`.

## Acceptance / reporting rules

- Test pass count = only tests actually executed and passed.
- Failure count = tests actually executed and failed.
- Error / collection count = reported separately.
- Skipped / xfailed counts = reported separately.
- CI count = actual runs and jobs returned by GitHub, not anticipated matrix size.
- A green focused suite does not imply the full suite is green.
- A rig test pass does not imply monitoring functionality.
- No CI result means CI status is **UNKNOWN**, not PASS.
- Any missing implementation, untested export path, or untriggered workflow remains a blocker.

## Inspection result at baseline

| Measure | Result |
|---|---:|
| Existing generic monitor test methods | 16 |
| Existing ARGUS rig test methods (adjacent scope) | 10 |
| Dedicated tests for quantum telemetry module | 0 |
| Push workflow runs for baseline SHA | 0 |
| PR workflow runs for baseline SHA | 0 |
| Combined commit statuses for baseline SHA | 0 |
| Tests executed during this inspection | 0 |
| Tests passed / failed | 0 / 0 |
| CI jobs passed / failed | 0 / 0 |
| Merge operations | 0 |

**Blockers:** (1) monitoring-specific implementation scope is not established; (2) dedicated monitoring tests are absent; (3) existing CI workflow filters exclude this branch; (4) there is no returned CI evidence for the baseline SHA; (5) external OTLP/Qiskit telemetry behavior needs an explicit privacy and offline-isolation decision.

**Next action:** establish the exact ARGUS monitoring module / behavior, add tests for that behavior, then wire a branch-scoped CI workflow and execute it. Keep all writes on this branch.
