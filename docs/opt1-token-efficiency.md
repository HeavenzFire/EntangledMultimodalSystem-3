# OPT#1 — Token efficiency and prompt compaction

Status: implementation proposal on a feature branch; not merged.

## Scope

Provide an opt-in, conservative transformation for repeated prose in prompts.
The implementation removes exact duplicate prose lines, preserving the first
occurrence and order. It does not rewrite wording, summarize, infer intent,
change priority, or touch structured Markdown and fenced code.

## Measurement contract

The caller supplies the tokenizer for the exact target model. The library does
not substitute word counts or character counts for model tokens. Every result
reports before/after token counts, saved tokens, savings percentage, and
removed-line count. A disabled pass provides the unmodified baseline.

Do not compare counts from different tokenizers or model revisions. Record the
tokenizer/model identifier, prompt fixture hash, and run conditions alongside
any benchmark report. No benchmark numbers in this document are production
measurements.

## Safety and limitations

- Explicit opt-in only; semantic equivalence is not guaranteed by exact-line
  deduplication (repetition can carry emphasis).
- Headings, list items, tables, blank lines, and fenced code are preserved.
- Callers must retain the original prompt and use application-specific
  regression checks before adopting compacted output.
- No network calls, telemetry, model downloads, configuration changes, or
  repository cleanup are performed by this module.

## Local test command

```bash
python -m unittest tests.test_prompt_compaction -v
```

## Mini-worker work packets

- Builder: review API, edge cases, and tokenizer adapter integration.
- Tester: run unit, property/fuzz, and representative-prompt regression tests.
- Adversary: test repeated constraints, quoted content, Unicode, malformed
  fences, whitespace, and prompt-injection-shaped duplicate text.
- Documenter: maintain benchmark fixtures, tokenizer identity, and claimed vs
  measured evidence.

These are assigned work roles, not claims that independent agents were run.

## OPT#2 cross-reference

OPT#2's identity/specification was not discoverable in the inspected repository
branch or prior project context. No coupling is assumed. Integration contract:
OPT#2 may call this module only with its target-model tokenizer and must retain
the original prompt, record tokenizer/model identity, and run its own semantic
and safety regression checks. Replace this section with a concrete cross-link
only after OPT#2's branch, commit, or specification is identified.
