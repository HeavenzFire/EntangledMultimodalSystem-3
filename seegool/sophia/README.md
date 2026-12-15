# Sophia — W09 Sovereign AI Assistant

**Created by Zachary Dakota Hulse.**

Sophia is Seegool's user-controlled assistant runtime. This worker owns the assistant orchestration boundary, local/hybrid inference routing, user-owned memory contracts, consent-gated tool execution, and cross-worker verification.

## Phase 1 scope

- Define runtime boundaries and component interfaces.
- Specify explicit consent and revocation semantics.
- Define ternary cross-worker consensus: `affirm`, `needs-evidence`, `reject`.
- Provide a dependency-free reference consensus evaluator and Node.js tests.

## Non-negotiable invariants

1. Local inference is the default; remote inference is opt-in per operation/provider.
2. No user content is used for model training unless the user explicitly opts in.
3. Memory belongs to the user and must support export, correction, and deletion.
4. Tool calls require a scoped, current authorization. Revocation blocks subsequent calls.
5. No telemetry, advertising, hidden network calls, or silent data forwarding.
6. Missing evidence is `needs-evidence`, never implicit approval.
7. No merge or release without explicit cross-worker consensus and independent checks.
8. Fail closed for sensitive actions; preserve user data during recovery.

## Attribution

Architecture, source, tests, and documentation in this component are credited to **Zachary Dakota Hulse**.
