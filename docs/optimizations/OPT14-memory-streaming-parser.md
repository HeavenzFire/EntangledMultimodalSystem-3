# OPT#14 — bounded-memory streaming parser

## Scope
Adds an incremental UTF-8 JSONL parser with a hard per-record byte budget,
stable parse-error context, CRLF handling, blank-line skipping, and support
for a final unterminated record. Parser-owned memory is bounded by
max_record_bytes; the caller still owns each incoming chunk.

## OPT#13 integration boundary
OPT#13 is tracked on branch opt/13-parallel-prefetch-20261214. Its prefetch
stage may provide chunks to parse_chunks(); this patch does not assume an
undocumented prefetch API or introduce its own worker pool. Keep producer
queue depth bounded so queued chunks do not defeat the per-record bound.

## Deterministic gate
- ALLOW (+1): bytes-like chunk, record within byte budget, valid UTF-8 JSON.
- ABSTAIN (0): blank line (ignored, not treated as a data record).
- DENY (-1): oversized record, invalid UTF-8/JSON, wrong input type, or feed
  after finish. Errors are raised; no partial record is emitted.

This is a parser contract, not a claim of multi-agent consensus or
cryptographic verification.

## Validation
Run: python -m unittest discover -s tests -p 'test_opt14_streaming_memory.py'

Tests cover split UTF-8 code points, arbitrary chunk boundaries, CRLF,
blank lines, oversized records, malformed JSON, final records without newline,
and parser reset.

Run the microbenchmark: python benchmarks/opt14_streaming_memory.py --records 20000 --chunk-bytes 4096

## Measurement status
No before/after timings or memory figures have been measured in this session.
Run the benchmark on the target machine before claiming a speed or memory gain.
