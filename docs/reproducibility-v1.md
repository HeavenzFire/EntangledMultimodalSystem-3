# Reproducibility Contract v1

**Scope:** heavenzfire.event.v1 event integrity and repeatable local verification.  
**Status:** Proposed implementation contract; independent execution and cross-runtime conformance are pending.

## 1. Determinism boundary

A reproducible result records the exact source commit, dependency lock state, runtime/tool versions, command, environment assumptions, input artifact digests, raw output, exit code and verifier identity. A test author's statement that a test passed is not an independent verification.

Wall-clock timestamps are informational. Stream sequence and logical clocks define ordering. A hash chain detects modification relative to a trusted head; it does not authenticate the producer, prevent a complete history rewrite, or prove that the original input was truthful.

## 2. Canonical JSON profile

The initial JavaScript verifier uses a restricted JSON value domain:
- null, booleans, strings, finite numbers, arrays and plain objects only;
- object keys are sorted lexicographically before serialization;
- arrays preserve order;
- negative zero serializes as 0;
- undefined values, sparse arrays, circular references, non-finite numbers and non-plain objects are rejected;
- UTF-8 bytes of the resulting compact JSON string are hashed.

This is a constrained implementation profile, not yet a certified RFC 8785 implementation. Before cross-language use, publish canonicalization test vectors and require byte-for-byte agreement from JavaScript and Python implementations. Do not silently assume that generic JSON serializers agree.

## 3. Event digest and chain

For an event object E, calculate the digest over a shallow copy with only event_hash omitted. previous_hash, when present, is included in the digest.

event_hash = lowercase_hex(SHA-256(UTF8(canonical_json(E without event_hash))))

Within each stream_id:
1. The first event has sequence 1 and omits previous_hash.
2. Each following event increments sequence by exactly one.
3. Each following event's previous_hash equals the immediately preceding verified event_hash.
4. Every event_id is unique across the supplied verification set.
5. Every event_hash is recomputed; a supplied digest is never trusted without recalculation.

A verifier must reject malformed/canonicalization-failing events, duplicate IDs, gaps, broken links and digest mismatches. A stream excerpt beginning after sequence 1 requires an explicitly supplied trusted checkpoint; this v1 helper intentionally does not infer one.

## 4. Evidence receipt minimum

For every reproducibility run, retain:
- repository full name, branch, full commit SHA and clean/dirty status;
- exact command and working directory;
- runtime and dependency versions, lockfile digest;
- input fixture hashes and fixture provenance;
- raw stdout/stderr, exit code and run timestamp (timestamp informational);
- test count and per-test outcomes;
- output artifact hashes;
- verifier role/principal distinct from the builder;
- limitations, skipped tests and environmental dependencies.

Never store credentials, private media, or raw personal data in a packet. Redact secrets before hashing/export only when the redaction procedure and original custody are separately documented.

## 5. Required reproducibility tests

- canonical key-order invariance and known SHA-256 vectors;
- rejection of unsupported values and non-finite numbers;
- event digest mutation detection;
- duplicate event ID detection;
- per-stream sequence continuity;
- previous-hash continuity and genesis rules;
- independent replay from a clean checkout;
- cross-runtime canonicalization agreement;
- tampered checkpoint and truncated-stream handling;
- repeated run output equality for deterministic fixtures.

## 6. Known limitations

- This helper does not validate the full JSON Schema, UUID formats, signatures, producer authentication, consent, capability grants or trusted checkpoint signatures.
- A stream's events must be supplied in order; the helper does not sort or repair them.
- The current code is JavaScript-only. Python parity and cross-runtime vectors remain pending.
- No CI result or independent verifier result is implied by the presence of this code or test file.
