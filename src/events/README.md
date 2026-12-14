# HeavenzFire Event Contract Registry and Bus

Implements a dependency-free JavaScript registry and serialized in-process dispatcher for the canonical `heavenzfire.event.v1` envelope.

## Contract

The runtime validates the envelope fields established by the Unified Field architecture: UUID event/session/correlation identifiers; per-stream positive sequence; node-scoped positive logical clock; producer and aggregate metadata; classification; bounded payload; optional consent/capability references and content-addressed evidence references. Event-specific validators are registered by dotted event type.

## Bus semantics

- A producer must pass the injected `authorizeProducer(principal, producer)` gate. Missing authorization is a construction error; a false or non-true result denies publication.
- Publication is serialized within one process. The bus checks duplicate event IDs, contiguous per-stream sequence and increasing per-node logical clocks.
- The immutable event is appended to the injected store before subscriber delivery.
- Subscribers run sequentially in registration order. A subscriber failure is returned as a delivery failure; it does not undo a durable accepted event.
- `close()` drains in-flight publication and then rejects new events.

## Minimal use

```js
import { EventContractRegistry } from "./contracts.mjs";
import { EventBus } from "./event-bus.mjs";
const registry = new EventContractRegistry()
  .register("room.started", payload => typeof payload.mode === "string" ? [] : [{path:"mode",message:"required"}]);
const bus = new EventBus({
  store: { append: async event => { /* durable single-writer adapter */ } },
  registry,
  authorizeProducer: async (principal, producer) =>
    principal.id === producer.principal_id && principal.permissions.includes("events:publish")
});
bus.subscribe("room.started", event => updateReadOnlyProjection(event));
await bus.publish(event, { principal: authenticatedPrincipal });
```

## Deliberate limits

This is an in-process bus, not distributed delivery or consensus. It does not provide durable replay/hydration, cross-process locking, cryptographic producer authentication, signatures, retention, dead-letter persistence, or transactional exactly-once side effects. The authorization callback must be backed by the host's real identity/capability boundary. Store durability and single-writer guarantees belong to the injected adapter. Event hash-chain fields are validated syntactically only; use the ledger's independent chain verifier and trusted checkpoint for integrity. Do not publish raw camera frames, microphone buffers, credentials or secrets.

## Tests

Run with Node.js 20+:

`node --test tests/events.test.mjs`
