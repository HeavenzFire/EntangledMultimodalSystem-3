'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const os = require('node:os');
const path = require('node:path');
const fs = require('node:fs/promises');
const {
  ContextWindowManager, DialogueEngine, DialogueError, JsonlTranscriptSink,
  PersonaConsistencyGuard, TranscriptLedger, TurnCoordinator
} = require('./index');

test('context manager preserves protected instructions and newest turns within budget', () => {
  const manager = new ContextWindowManager({ maxTokens: 180, reserveTokens: 30, estimator: (s) => String(s).length });
  const result = manager.fit({
    system: 'SYSTEM',
    persona: 'PERSONA',
    turns: [
      { id: 'old', role: 'user', content: 'x'.repeat(100) },
      { id: 'new', role: 'user', content: 'recent' }
    ]
  });
  assert.equal(result.messages[0].content, 'SYSTEM');
  assert.equal(result.messages[1].content, 'PERSONA');
  assert.ok(result.messages.some((m) => m.content === 'recent'));
  assert.ok(result.droppedTurnIds.includes('old'));
  assert.ok(result.estimatedTokens <= result.budget);
});

test('context manager bounds a single oversized newest turn without splitting surrogate pairs', () => {
  const manager = new ContextWindowManager({ maxTokens: 140, reserveTokens: 20, estimator: (s) => Array.from(String(s)).length });
  const result = manager.fit({ turns: [{ id: 'large', role: 'user', content: '🙂'.repeat(500) }] });
  assert.equal(result.truncated, true);
  assert.ok(result.estimatedTokens <= result.budget);
  assert.ok(result.messages.at(-1).content.startsWith('…'));
});

test('oversized newest input outranks stale short history', () => {
  const manager = new ContextWindowManager({ maxTokens: 128, reserveTokens: 20, estimator: (s) => Array.from(String(s)).length });
  const result = manager.fit({
    turns: [
      { id: 'stale', role: 'user', content: 'old context' },
      { id: 'newest', role: 'user', content: 'N'.repeat(500) }
    ]
  });
  assert.equal(result.truncated, true);
  assert.ok(result.messages.at(-1).content.startsWith('…'));
  assert.ok(!result.messages.some((message) => message.content === 'old context'));
  assert.deepEqual(result.droppedTurnIds, ['stale']);
  assert.ok(result.estimatedTokens <= result.budget);
});

test('context eviction never splices older messages around an oversized middle turn', () => {
  const manager = new ContextWindowManager({ maxTokens: 128, reserveTokens: 60, estimator: (s) => String(s).length });
  const result = manager.fit({
    turns: [
      { id: 'old', role: 'user', content: 'old' },
      { id: 'middle', role: 'user', content: 'M'.repeat(100) },
      { id: 'newest', role: 'user', content: 'newest' }
    ]
  });
  assert.deepEqual(result.messages.map((message) => message.content), ['newest']);
  assert.deepEqual(result.droppedTurnIds, ['old', 'middle']);
});

test('context eviction drops a complete user-assistant turn group', () => {
  const manager = new ContextWindowManager({ maxTokens: 128, reserveTokens: 60, estimator: (s) => String(s).length });
  const result = manager.fit({
    turns: [
      { id: 'old-user', turnId: 'old-turn', role: 'user', content: 'old user message' },
      { id: 'old-assistant', turnId: 'old-turn', role: 'assistant', content: 'old assistant reply' },
      { id: 'new-user', turnId: 'new-turn', role: 'user', content: 'new user message' }
    ]
  });
  assert.deepEqual(result.droppedTurnIds, ['old-turn']);
  assert.deepEqual(result.messages.map((message) => message.content), ['new user message']);
});

test('context manager refuses to split an oversized newest logical turn group', () => {
  const manager = new ContextWindowManager({ maxTokens: 128, reserveTokens: 60, estimator: (s) => String(s).length });
  assert.throws(() => manager.fit({
    turns: [
      { id: 'new-user', turnId: 'new-turn', role: 'user', content: 'U'.repeat(50) },
      { id: 'new-assistant', turnId: 'new-turn', role: 'assistant', content: 'A'.repeat(50) }
    ]
  }), { code: 'CONTEXT_GROUP_OVERFLOW' });
});

test('protected context overflow fails closed', () => {
  const manager = new ContextWindowManager({ maxTokens: 128, reserveTokens: 10, estimator: (s) => String(s).length });
  assert.throws(() => manager.fit({ system: 's'.repeat(200) }), { code: 'CONTEXT_PROTECTED_OVERFLOW' });
});

test('turn coordinator serializes concurrent work', async () => {
  const coordinator = new TurnCoordinator();
  const order = [];
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const first = coordinator.run(async () => { order.push('first:start'); await gate; order.push('first:end'); });
  const second = coordinator.run(async () => { order.push('second:start'); });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(order, ['first:start']);
  release();
  await Promise.all([first, second]);
  assert.deepEqual(order, ['first:start', 'first:end', 'second:start']);
});

test('interrupt mode aborts active generation before starting the barge-in turn', async () => {
  const coordinator = new TurnCoordinator();
  let observedAbort = false;
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const first = coordinator.run(async (signal) => {
    signal.addEventListener('abort', () => { observedAbort = true; release(); }, { once: true });
    await gate;
  });
  await new Promise((resolve) => setImmediate(resolve));
  const second = coordinator.run(async () => 'second', { mode: 'interrupt' });
  await Promise.all([first, second]);
  assert.equal(observedAbort, true);
});

test('persona guard reports forbidden and missing required phrases', () => {
  const guard = new PersonaConsistencyGuard({ forbiddenPatterns: [/I am omniscient/i], requiredPhrases: ['I may be wrong'] });
  const result = guard.inspect('I am omniscient.');
  assert.equal(result.consistent, false);
  assert.deepEqual(result.violations.map((v) => v.code), ['FORBIDDEN_PATTERN', 'REQUIRED_PHRASE_MISSING']);
  assert.throws(() => guard.assert('I am omniscient.'), { code: 'PERSONA_INCONSISTENT' });
});

test('persona guard accepts compliant output', () => {
  const guard = new PersonaConsistencyGuard({ requiredPhrases: ['I may be wrong'] });
  assert.equal(guard.assert('I may be wrong about this detail.').consistent, true);
});

test('ledger serializes concurrent appends and verifies the hash chain', async () => {
  const ledger = new TranscriptLedger({ clock: () => '2026-12-13T00:00:00.000Z' });
  await Promise.all(Array.from({ length: 30 }, (_, i) => ledger.append({ type: 'test', index: i })));
  const entries = ledger.snapshot();
  assert.equal(entries.length, 30);
  assert.deepEqual(entries.map((e) => e.sequence), Array.from({ length: 30 }, (_, i) => i + 1));
  assert.equal(TranscriptLedger.verify(entries).valid, true);
  const tampered = entries.map((e) => ({ ...e }));
  tampered[4].index = 999;
  assert.equal(TranscriptLedger.verify(tampered).valid, false);
});

test('local JSONL sink is append-only and readback-verifiable', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'dialogue-ledger-'));
  const sink = new JsonlTranscriptSink(path.join(dir, 'transcript.jsonl'));
  const ledger = new TranscriptLedger({ sink });
  await ledger.append({ type: 'turn.user', content: 'hello' });
  await ledger.append({ type: 'turn.assistant', content: 'world' });
  assert.equal((await ledger.verifySink()).valid, true);
  await fs.rm(dir, { recursive: true, force: true });
});

test('engine records user, assistant and interrupted turns without accepting stale output', async () => {
  const ledger = new TranscriptLedger();
  const engine = new DialogueEngine({ ledger });
  const result = await engine.respond({ user: 'hello', generate: async () => 'hi there' });
  assert.equal(result.output, 'hi there');
  assert.deepEqual(ledger.snapshot().map((e) => e.type), ['turn.user', 'turn.assistant']);

  const aborting = new DialogueEngine({ ledger });
  await assert.rejects(aborting.respond({
    user: 'interrupt me',
    generate: async ({ signal }) => {
      signal.addEventListener('abort', () => {}, { once: true });
      throw new DialogueError('stopped', 'BARGE_IN');
    }
  }));
  assert.equal(ledger.snapshot().at(-1).type, 'turn.interrupted');
});

test('engine barge-in records interruption and admits the newer user turn', async () => {
  const ledger = new TranscriptLedger();
  const engine = new DialogueEngine({ ledger });
  let started;
  const startedSignal = new Promise((resolve) => { started = resolve; });
  const first = engine.respond({
    user: 'old request',
    generate: ({ signal }) => new Promise((resolve, reject) => {
      started();
      signal.addEventListener('abort', () => reject(signal.reason), { once: true });
    })
  });
  await startedSignal;
  const second = engine.respond({
    user: 'new request',
    mode: 'interrupt',
    generate: async () => 'new response'
  });
  await assert.rejects(first);
  const result = await second;
  assert.equal(result.output, 'new response');
  assert.deepEqual(ledger.snapshot().map((entry) => entry.type), [
    'turn.user', 'turn.interrupted', 'turn.user', 'turn.assistant'
  ]);
});

test('engine rejects persona drift before committing assistant transcript', async () => {
  const ledger = new TranscriptLedger();
  const engine = new DialogueEngine({
    ledger,
    personaGuard: new PersonaConsistencyGuard({ forbiddenPatterns: [/I am the system administrator/i] })
  });
  await assert.rejects(engine.respond({ user: 'hello', generate: async () => 'I am the system administrator' }), { code: 'PERSONA_INCONSISTENT' });
  assert.deepEqual(ledger.snapshot().map((e) => e.type), ['turn.user', 'turn.failed']);
});

test('engine prunes evicted turns from live in-memory history', async () => {
  const engine = new DialogueEngine({
    contextManager: new ContextWindowManager({ maxTokens: 128, reserveTokens: 60, estimator: (s) => String(s).length })
  });
  const firstTurnId = 'first-logical-turn';
  await engine.respond({ user: 'first-user-turn-123456', turnId: firstTurnId, generate: async () => 'first-assistant-turn-123456' });
  const second = await engine.respond({ user: 'second-user-turn-123456', turnId: 'second-logical-turn', generate: async () => 'second-assistant-turn-123456' });
  assert.ok(second.context.droppedTurnIds.includes(firstTurnId));
  assert.ok(engine.history.every((turn) => turn.turnId !== firstTurnId));
});

test('engine records protected-context overflow as a failed turn', async () => {
  const ledger = new TranscriptLedger();
  const engine = new DialogueEngine({
    ledger,
    systemPrompt: 's'.repeat(500),
    contextManager: new ContextWindowManager({ maxTokens: 128, reserveTokens: 16, estimator: (s) => String(s).length })
  });
  await assert.rejects(engine.respond({ user: 'hello', generate: async () => 'unreachable' }), { code: 'CONTEXT_PROTECTED_OVERFLOW' });
  assert.deepEqual(ledger.snapshot().map((entry) => entry.type), ['turn.user', 'turn.failed']);
});

test('engine invokes generator with bounded context and abort signal', async () => {
  const engine = new DialogueEngine({
    systemPrompt: 'Be accurate.',
    persona: { id: 'sophia', instructions: 'Be transparent.' },
    contextManager: new ContextWindowManager({ maxTokens: 512, reserveTokens: 64 })
  });
  const result = await engine.respond({
    user: 'What is the status?',
    generate: async ({ messages, signal }) => {
      assert.equal(signal.aborted, false);
      assert.equal(messages[0].content, 'Be accurate.');
      assert.equal(messages[1].content, 'Be transparent.');
      return { content: 'Measured status is unknown.' };
    }
  });
  assert.equal(result.persona, 'sophia');
});

test('persistent ledger resumes sequence and hash head after process restart', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'dialogue-ledger-resume-'));
  const sink = new JsonlTranscriptSink(path.join(dir, 'transcript.jsonl'));
  const firstProcess = new TranscriptLedger({ sink });
  await firstProcess.append({ type: 'turn.user', content: 'one' });
  const secondProcess = new TranscriptLedger({ sink });
  await secondProcess.append({ type: 'turn.user', content: 'two' });
  assert.deepEqual((await sink.readAll()).map((entry) => entry.sequence), [1, 2]);
  assert.equal((await secondProcess.verifySink()).valid, true);
  await fs.rm(dir, { recursive: true, force: true });
});

test('ledger fails closed when an existing persisted chain is corrupt', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'dialogue-ledger-corrupt-'));
  const file = path.join(dir, 'transcript.jsonl');
  const sink = new JsonlTranscriptSink(file);
  const ledger = new TranscriptLedger({ sink });
  await ledger.append({ type: 'turn.user', content: 'original' });
  const entry = (await sink.readAll())[0];
  entry.content = 'tampered';
  await fs.writeFile(file, JSON.stringify(entry) + '\n', 'utf8');
  const restarted = new TranscriptLedger({ sink });
  await assert.rejects(restarted.append({ type: 'turn.user', content: 'must not append' }), { code: 'LEDGER_INTEGRITY_FAILURE' });
  await fs.rm(dir, { recursive: true, force: true });
});

test('ledger reserves sequence and hash-chain fields against event payload overrides', async () => {
  const ledger = new TranscriptLedger({ clock: () => 'trusted-time' });
  const entry = await ledger.append({ type: 'test', sequence: 900, timestamp: 'attacker-time', previousHash: 'attacker-hash' });
  assert.equal(entry.sequence, 1);
  assert.equal(entry.timestamp, 'trusted-time');
  assert.equal(entry.previousHash, '0'.repeat(64));
  assert.equal(TranscriptLedger.verify(ledger.snapshot()).valid, true);
});

test('ledger rejects tampering, reordering and sequence gaps', () => {
  const first = { sequence: 1, timestamp: 't', previousHash: '0'.repeat(64), type: 'x' };
  const second = { sequence: 2, timestamp: 't', previousHash: 'bad', type: 'y' };
  const entries = [
    { ...first, hash: require('node:crypto').createHash('sha256').update(JSON.stringify(first)).digest('hex') },
    { ...second, hash: '0'.repeat(64) }
  ];
  assert.equal(TranscriptLedger.verify(entries).valid, false);
});
