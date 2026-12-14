# OPT#12 — Token / Summary Checkpoint

## Scope
Additive deterministic checkpoint construction. The caller supplies the summary
and pinned facts; this module does not invent summaries or replace application state.

## Guarantees
- Retains pinned facts and a configured number of recent messages verbatim.
- Uses canonical JSON and SHA-256 integrity verification.
- Over-budget checkpoints fail closed; no silent truncation.
- Optional caller tokenizer provides exact token accounting.
- Default ceil(character_count / 4) is labeled an estimate, never exact.

## OPT#11 relationship
The module performs no import-time I/O, network access, persistence, telemetry,
or background work. OPT#11 lazy-loading integration should load this module only
when checkpoint creation or resume is requested and must avoid duplicating ledger/cache layers.

## Measurement
Run focused tests with: python -m unittest tests.test_opt12_token_checkpoint -v
Run benchmark with: python benchmarks/opt12_checkpoint_benchmark.py
The benchmark measures serialization and checkpoint-construction overhead only.
It does not measure inference latency, model billing, or production throughput.
Use the target model tokenizer and representative workloads before claiming savings.

## Governance
Branch-only patch. Existing files are not removed or rewritten. Independent
review and owner approval are required before integration or merge.
