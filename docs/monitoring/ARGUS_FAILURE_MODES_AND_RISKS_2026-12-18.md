# ARGUS Monitoring — Failure Modes and Risk Register

**Owner:** Zachary Dakota Hulse  
**Date:** 2026-12-18  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `seegool/w11-argus-monitoring-zachary-dakota-hulse`  
**Inspected HEAD before this record:** `1f235f8fe042f8d515b6ab93afb2f3dbfeb35355`  
**Scope:** evidence-led failure analysis; documentation only; no merge or deployment.

## Status and measurement rules

This is a static source and GitHub metadata audit, not a runtime certification. Risk severity is an engineering impact classification, not an empirically estimated probability. No probability, incident rate, latency, reliability, or production readiness is claimed unless measured below.

- Current branch was resolved through GitHub's branch ref API to the inspected HEAD above.
- Current HEAD had **0 push workflow runs**, **0 pull-request workflow runs**, and **0 combined commit statuses** returned by GitHub.
- This audit executed **0 tests** and observed **0 test passes / 0 test failures**. Test inventory is not a test result.
- Repository inventory: **16** test methods in `tests/test_system_monitor.py`; **10** methods in `tests/test_argus_avatar_rig.py`; **0** dedicated tests for `src/entangled_multimodal_system/monitoring/quantum_telemetry.py`.
- The 10 ARGUS rig tests concern the avatar rig and are not monitoring coverage.
- No separate ARGUS monitoring implementation was established in the inspected monitoring paths. The generic `SystemMonitor` and `QuantumMonitor` must not be relabelled as a verified ARGUS monitoring subsystem.

## Failure-mode register

| ID | Severity | Failure mode / evidence | Consequence | Status and required proof |
|---|---|---|---|---|
| FM-01 | Critical | **No identified ARGUS-specific monitoring implementation.** The inspected `src/entangled_multimodal_system/monitoring/` contains only `quantum_telemetry.py`; the other monitor is generic `src/core/system_monitor.py`. | A monitoring product may be represented as existing when only generic or unrelated telemetry code exists. | **OPEN / UNKNOWN.** Establish the intended ARGUS monitoring contract, module boundary, data sources, and owner before claiming functionality. |
| FM-02 | Critical | **External telemetry by default.** `QuantumMonitor.__init__` creates an `OTLPSpanExporter()` and attaches a `BatchSpanProcessor`. | Trace data may leave the host; this conflicts with zero-telemetry/self-hosted requirements unless explicitly redesigned and authorized. | **CONFIRMED IN SOURCE; runtime egress not measured.** Default must be local/no-export. Prove with network-deny integration test and packet/connection observation. |
| FM-03 | Critical | **Cloud quantum service and credentials are mandatory at construction.** `QuantumMonitor.__init__` creates `QiskitRuntimeService()` and resolves backend `ibm_kyiv`. | Offline startup, missing credentials, provider outage, backend retirement, or account restrictions can prevent monitor construction. It also creates an external dependency and potential data boundary. | **CONFIRMED IN SOURCE; failure behavior not executed.** Make remote provider an explicit opt-in adapter; test offline startup with no credentials and no network. |
| FM-04 | High | **Telemetry APIs are unimplemented.** `get_telemetry_history` and `export_metrics` contain `pass`. | Callers receive `None` rather than history/export data; downstream code may fail or silently omit observability. | **CONFIRMED IN SOURCE.** Add contract tests for return type, empty state, serialization, error behavior, and disabled-export behavior. |
| FM-05 | High | **Zero-denominator utilization calculation.** `_log_qubit_utilization` divides gate count by `num_qubits * depth`. | Empty/zero-depth circuits can raise `ZeroDivisionError`; the caller then fails the whole operation. | **CONFIRMED BY EXPRESSION; not executed.** Test zero-qubit, zero-depth, and non-empty circuits; define a valid zero-work result. |
| FM-06 | High | **Plot object treated as error data.** `_visualize_error_rates` calls `plot_error_map(self.backend)` and then reads `readout_error`, `gate_error`, `t1_error`, and `t2_error` from the returned object. | If the plotting API returns a figure rather than a structured error-data object, attribute access fails and monitoring aborts. | **API contract not independently verified in this pass.** Replace plotting as a data source with documented backend properties; test against the pinned Qiskit version. |
| FM-07 | High | **Missing samples become healthy-looking zeros.** Generic monitor component readers use `.get(..., 0.0)` for absent component and metric keys. | Missing sensors, malformed payloads, or provider schema drift can look like zero load and suppress alerts. | **CONFIRMED IN SOURCE.** Distinguish missing/invalid from measured zero; propagate an explicit unknown/stale state and alert on loss of coverage. |
| FM-08 | High | **Metric parsing errors can suppress alerts.** Component readers catch exceptions and return an `{"error": ...}` object; `_generate_alerts` catches downstream exceptions and returns an empty alert list. | A malformed metric may produce no alert, creating a false-negative health signal. | **CONFIRMED IN SOURCE.** Never convert alert-generation failure to an empty-success result; test malformed types, NaN, missing keys, and exceptions. |
| FM-09 | High | **Historical samples alias live metrics.** `monitor_system` stores `self.metrics` directly in each history record; the same top-level dictionary is mutated by later `.update()` calls. | Earlier diagnostic entries can change after they were recorded, invalidating incident timelines and forensic comparisons. | **CONFIRMED BY OBJECT FLOW; not runtime-executed.** Store immutable/deep-copied snapshots; test that later samples cannot mutate earlier history. |
| FM-10 | High | **History limit is not safe for zero.** Trimming uses `self.diagnostic_history[-self.history_length:]`; with a zero length, `[-0:]` is the full list. | Setting history length to zero does not disable or bound history; memory can grow without limit. | **CONFIRMED BY PYTHON SLICE SEMANTICS; not runtime-executed.** Validate positive bounds or define zero as explicit no-retention; test 0, 1, and invalid negative values. |
| FM-11 | High | **Unvalidated timing and thresholds.** Environment values are converted to float/int but no range, finiteness, or semantic validation is visible. | Negative/zero polling interval, negative history, NaN/Infinity thresholds, or out-of-range thresholds can produce undefined or misleading behavior. | **CONFIRMED IN SOURCE.** Validate finite values and documented ranges at construction; fail closed with actionable configuration errors. |
| FM-12 | High | **Concurrent polling/reset is unsynchronized.** Shared `state`, `metrics`, and `diagnostic_history` are mutated without a visible lock. | Concurrent monitor calls, reset, and reads can observe mixed samples, lose increments, or corrupt history ordering. | **No synchronization found in inspected class; concurrency not measured.** Define single-writer or lock discipline; add deterministic concurrent stress tests. |
| FM-13 | Medium | **Public getters expose mutable internals.** `get_state`, `get_metrics`, and `get_diagnostic_history` return internal objects directly. | External callers can mutate internal state or history without validation, making results non-reproducible. | **CONFIRMED IN SOURCE.** Return read-only/copy snapshots; test caller mutation isolation. |
| FM-14 | Medium | **Configured interval has no demonstrated scheduler.** `monitoring_interval` is read during initialization; the inspected `SystemMonitor` does not use it to run a polling loop. | Operators may assume continuous monitoring while only manual calls to `monitor_system` occur. | **CONFIRMED FOR INSPECTED CLASS ONLY.** Define lifecycle/start/stop ownership and prove cadence with a clock-controlled test; do not imply continuous monitoring otherwise. |
| FM-15 | High | **Alert behavior is threshold-only and unqualified.** Generic monitor compares five values using strict `>`; there is no visible stale-data, hysteresis, deduplication, recovery, or alert acknowledgement logic in the inspected method. | Boundary values may not alert; noisy values may flap; repeated polls may inflate counts; recovery and unresolved incidents are unclear. | **CONFIRMED FOR INSPECTED METHOD; end-to-end alerting not established.** Specify threshold equality, hysteresis, dedupe window, recovery, and acknowledgement; test each. |
| FM-16 | Critical | **CI does not currently prove this branch.** Existing workflow filters recorded in the acceptance plan exclude `seegool/*`; current HEAD returned zero push runs, zero PR runs, and zero combined statuses. | Changes can land on this worker branch without automated evidence. | **CURRENT HEAD MEASURED: 0 / 0 / 0.** Add branch-scoped CI on this branch and verify runs against the final HEAD. Zero runs means UNKNOWN, not PASS. |

## Risk priorities and containment

1. **Block release/activation:** FM-01 through FM-03 and FM-16. Do not describe ARGUS monitoring as implemented, do not enable OTLP export, and do not initialize the cloud provider in a default/offline path.
2. **Prevent false health signals:** FM-07, FM-08, FM-10, FM-11, and FM-15. Unknown, malformed, stale, or missing observations must never be reported as healthy zero values.
3. **Preserve evidence integrity:** FM-09 and FM-13. Historical samples and read APIs must not expose mutable internal state.
4. **Prove runtime safety:** FM-04 through FM-06 and FM-12 through FM-14 with deterministic offline tests and pinned dependency contracts.

## Minimum adversarial validation matrix

These are required tests, not tests already run.

| Test group | Inputs / fault injection | Required assertion |
|---|---|---|
| Offline/privacy | no credentials; network egress denied; telemetry exporter disabled | construction and local monitoring work without network calls, secrets, or exported spans |
| Provider outage | provider unavailable, timeout, backend missing | explicit unavailable/unknown state; bounded timeout; no false healthy result |
| Data integrity | missing fields, wrong types, NaN, Infinity, negative values, stale/out-of-order timestamps | reject or mark unknown; preserve last-known sample with age; no silent zero substitution |
| Threshold semantics | threshold - epsilon, exact threshold, threshold + epsilon | documented deterministic boundary behavior |
| Alert lifecycle | repeated crossing, recovery, flapping, alert sink failure | deduplicated transitions, recovery event, bounded retry, no swallowed alert-generation exception |
| History | lengths 0, 1, default, negative; repeated samples; reset | strict bounded retention; snapshots remain immutable; reset is deterministic |
| Concurrency | simultaneous polling, getters, and reset | no lost counters, torn sample, or history corruption |
| Circuit edge cases | zero qubits/depth, ordinary circuit, provider property unavailable | finite deterministic output or explicit typed failure |
| API contracts | history/export methods | documented return types and explicit disabled-export behavior |
| CI | final branch HEAD | all required jobs run and complete; results associated with exact SHA |

## Measured evidence snapshot

| Measure | Value |
|---|---:|
| Generic `SystemMonitor` test-method inventory | 16 |
| ARGUS avatar-rig test-method inventory (not monitoring) | 10 |
| Dedicated `quantum_telemetry.py` tests | 0 |
| Tests executed in this audit | 0 |
| Test passes / failures observed in this audit | 0 / 0 |
| Push workflow runs for inspected HEAD | 0 |
| Pull-request workflow runs for inspected HEAD | 0 |
| Combined commit statuses for inspected HEAD | 0 |
| Runtime fault injections performed | 0 |
| Merge operations performed | 0 |

## Branch record

- Pre-write branch HEAD: `1f235f8fe042f8d515b6ab93afb2f3dbfeb35355`.
- This record is documentation only; no application source, test, workflow, secret, or configuration file was changed.
- Post-write commit SHA: to be recorded after GitHub confirms the commit.
- Post-write branch HEAD and CI status: to be re-read and recorded; until then, this record is not considered independently verified.
- No merge requested or performed.

**Disposition:** monitoring acceptance remains **BLOCKED / UNKNOWN**. This risk register identifies source-level failure paths; it does not prove their runtime frequency or that fixes exist.
