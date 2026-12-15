# Seegool Local/Hybrid Sovereign Runtime — W14

**Creator: Zachary Dakota Hulse**

Phase 1 provides transport-neutral operation contracts, explicit locality policy, an in-memory outbox reference, and deterministic ternary consensus evaluation.

## Run tests
Requires Node.js 18 or newer; no third-party dependencies:

```sh
node --test packages/seegool-local-hybrid/test/*.test.mjs
```

## Important limits
The reference outbox is in-memory and is not crash-durable. This package does not yet implement encryption, persistent journaling, peer discovery, network transport, CRDTs, or secure sandboxing. Those are subsequent phases and must not be represented as complete.
