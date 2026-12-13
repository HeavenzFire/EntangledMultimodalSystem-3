# Agent 27 — Dialogue Engine

Dependency-free CommonJS runtime for deterministic dialogue orchestration. No network calls, telemetry, or remote transcript export are built in.

## Components

- `DialogueEngine`: user turn -> bounded context -> injected generator -> persona gate -> transcript events.
- `TurnCoordinator`: FIFO serialization; `mode: "interrupt"` aborts the active generation and waits for it to settle before admitting the new turn.
- `ContextWindowManager`: protects system/persona instructions, retains the newest complete turns, reports dropped turn IDs, and tail-truncates only when the newest turn alone exceeds the budget.
- `PersonaConsistencyGuard`: deterministic required-phrase and forbidden-pattern checks. This is a policy gate, not a semantic proof of identity.
- `TranscriptLedger`: serialized append operations, sequence numbers, SHA-256 hash chain, tamper/reorder/gap verification.
- `JsonlTranscriptSink`: optional local JSONL persistence. The sink requests mode `0600` on creation where supported; Windows relies on the parent directory's ACLs. No cloud sink is supplied.

## Example

```js
const { DialogueEngine, JsonlTranscriptSink, TranscriptLedger } = require('./src/dialogue');

const ledger = new TranscriptLedger({
  sink: new JsonlTranscriptSink('./data/dialogue.jsonl')
});
const engine = new DialogueEngine({
  persona: { id: 'sophia', instructions: 'Be precise; distinguish facts from uncertainty.' },
  systemPrompt: 'You are a careful assistant.',
  ledger
});

const result = await engine.respond({
  user: 'Summarize the last decision.',
  mode: 'interrupt', // use when new speech should barge in
  generate: async ({ messages, signal }) => {
    // Connect an approved model adapter here; it must honor AbortSignal.
    return await model.generate({ messages, signal });
  }
});
console.log(result.output);
```

## Contract and limitations

- The engine never starts an inference provider itself; generation is injected.
- Interrupt guarantees cancellation signaling and serialized admission, not that a non-cooperative provider stops consuming compute. The generator must honor `AbortSignal`.
- Token estimates use a deterministic character heuristic by default. Inject the target model's tokenizer for exact budgeting.
- Persona checks are explicit deterministic rules; they do not infer or prove persona identity.
- Ledger hashes detect edits/reordering/gaps but do not provide authenticity if an attacker can rewrite the entire file and recompute the chain. Anchor the final hash in an independently controlled signed checkpoint for stronger tamper evidence.
- Persist only content you are authorized to retain. The default ledger is in-memory; local JSONL persistence is opt-in.

## Tests

Run with Node.js 18+:

```bash
node --test src/dialogue/index.test.js
```
