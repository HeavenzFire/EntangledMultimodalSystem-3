# OPT-9 — Prompt compression / schema shorthand

## Scope

This patch adds a deterministic, reversible JSON-Schema wire representation.
It shortens frequently repeated schema key names only. It does **not** summarize
natural-language prompts, truncate fields, remove descriptions, or rewrite
unknown extension keys. A versioned envelope makes the encoding explicit.

## Use

```python
from heavenzfire_prompt.schema_shorthand import encode_schema, decode_schema

wire = encode_schema(schema)
restored = decode_schema(wire)
assert restored == schema
```

The caller must negotiate/support envelope version 1 before sending shorthand
to a worker. Unknown versions fail closed. Do not silently pass shorthand to a
consumer expecting ordinary JSON Schema.

## Measurement

Run `python benchmarks/opt9_schema_shorthand.py`. For the fixed benchmark
schema, local execution measured 871 -> 743 UTF-8 bytes: 128 bytes saved
(14.70%). These byte counts are exact for the checked-in fixture.

The lexical tokenizer-independent proxy measured 364 -> 407 units (+11.81%).
That proxy is not a model tokenizer, and its increase is a warning against
claiming token savings. No model tokenizer or live UnifiedField runtime was
available for this run. The benchmark emits both deltas explicitly.

## Quality gates

- Round-trip equality is mandatory.
- Unknown keys, values, descriptions, examples, and nested payloads survive.
- Alias collisions and unsupported versions fail closed.
- No data is deleted and no existing files are rewritten by this patch.

## OPT-8 cross-reference / sister-guardian boundary

OPT-8 is the adjacent exact-match/TTL cache optimization. Its branch, codec,
cache key format, and TTL contract were not available for verification when
this patch was prepared. Therefore this change does not add cache behavior or
assume that encoded and expanded schemas share cache identity. When OPT-8 is
available, cross-test both representations against its exact-match semantics:
canonical expanded schema remains the semantic identity; shorthand is a
transport encoding only. Never let TTL caching return a value for a different
schema or version.

UnifiedField/sister-guardian integration remains an adapter boundary: encode
only at a negotiated worker transport edge, decode before schema validation,
and require the receiver's round-trip/contract gate before forwarding. This
repository patch does not claim a live UnifiedField handshake.

## Evidence status

- Source and six unit tests are committed on the OPT-9 branch only; all six
  passed in a local execution of the same source and tests.
- GitHub Actions status remains pending/unobserved; no CI pass is claimed.
- No 16-agent orchestrator execution is claimed by this commit.
- No deletion, main-branch update, or merge is performed.
