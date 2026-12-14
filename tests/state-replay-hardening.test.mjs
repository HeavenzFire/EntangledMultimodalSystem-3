import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  FileStore, GENESIS_HASH, HashChainedLedger, LedgerError,
  canonical, makeEvent, replayEvents, sha256, verifyLedger
} from '../src/ledger/index.mjs';

function event(fields) { return makeEvent(fields); }

test('replay independently rejects duplicate event IDs', () => {
  const first = event({
    type: 'PROPOSE', attemptId: 'a', actor: 'builder', logicalTime: 1,
    sequence: 0, previousHash: GENESIS_HASH, eventId: 'same',
    payload: { invariant: 'x', proposalDigest: 'd' }
  });
  const second = event({
    type: 'CHALLENGE', attemptId: 'a', actor: 'adversary', logicalTime: 2,
    sequence: 1, previousHash: first.hash, eventId: 'same',
    payload: { reason: 'counterexample' }
  });
  assert.throws(() => replayEvents([first, second]), { code: 'DUPLICATE_EVENT' });
});

test('replay independently rejects a non-increasing logical clock', () => {
  const first = event({
    type: 'PROPOSE', attemptId: 'a', actor: 'builder', logicalTime: 7,
    sequence: 0, previousHash: GENESIS_HASH, eventId: 'event-1',
    payload: { invariant: 'x', proposalDigest: 'd' }
  });
  const second = event({
    type: 'CHALLENGE', attemptId: 'a', actor: 'adversary', logicalTime: 7,
    sequence: 1, previousHash: first.hash, eventId: 'event-2',
    payload: { reason: 'counterexample' }
  });
  assert.throws(() => replayEvents([first, second]), { code: 'STALE_CLOCK' });
});

test('recovery must name an existing retryable attempt and a reason', () => {
  const orphanRecovery = event({
    type: 'RECOVER', attemptId: 'missing', actor: 'coordinator', logicalTime: 1,
    sequence: 0, previousHash: GENESIS_HASH, eventId: 'recover-1',
    payload: { newAttemptId: 'fresh', reason: 'retry' }
  });
  assert.throws(() => replayEvents([orphanRecovery]), { code: 'MISSING_FAILED_ATTEMPT' });
});

test('failed restore leaves the live ledger completely unchanged', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'hf-replay-atomic-'));
  const path = join(dir, 'events.jsonl');
  try {
    const proposal = event({
      type: 'PROPOSE', attemptId: 'a', actor: 'same-actor', logicalTime: 1,
      sequence: 0, previousHash: GENESIS_HASH, eventId: 'proposal-1',
      payload: { invariant: 'x', proposalDigest: 'digest-x' }
    });
    const selfAttestation = event({
      type: 'ATTEST', attemptId: 'a', actor: 'same-actor', logicalTime: 2,
      sequence: 1, previousHash: proposal.hash, eventId: 'attest-1',
      payload: { invariant: 'x', proposalDigest: 'digest-x', attestationDigest: 'attest-x' }
    });
    await writeFile(path, JSON.stringify(proposal) + '\n' + JSON.stringify(selfAttestation) + '\n');
    const ledger = new HashChainedLedger(new FileStore(path));
    await assert.rejects(() => ledger.load(), { code: 'SELF_APPROVAL' });
    assert.equal(ledger.events.length, 0);
    assert.equal(ledger.head, GENESIS_HASH);
    assert.equal(ledger.logicalTime, 0);
    assert.equal(ledger.eventIds.size, 0);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('replay rejects unsupported event versions even with a valid hash', () => {
  const unsupported = event({
    type: 'PROPOSE', attemptId: 'a', actor: 'builder', logicalTime: 1,
    sequence: 0, previousHash: GENESIS_HASH, eventId: 'version-2',
    payload: { invariant: 'x', proposalDigest: 'd' }
  });
  const altered = { ...unsupported, version: 2 };
  const { hash, ...body } = altered;
  const versionTwo = { ...body, hash: sha256(body) };
  assert.throws(() => replayEvents([versionTwo]), { code: 'UNSUPPORTED_VERSION' });
});

test('canonical hashing rejects values that JSON would silently erase or rewrite', () => {
  assert.throws(() => canonical({ omitted: undefined }), { code: 'NON_CANONICAL_VALUE' });
  assert.throws(() => canonical(Number.NaN), { code: 'NON_CANONICAL_VALUE' });
  assert.throws(() => canonical({ value: Number.POSITIVE_INFINITY }), { code: 'NON_CANONICAL_VALUE' });
  const cyclic = {}; cyclic.self = cyclic;
  assert.throws(() => canonical(cyclic), { code: 'NON_CANONICAL_VALUE' });
});

test('a fresh ledger instance restores durable history before appending', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'hf-replay-restart-'));
  const path = join(dir, 'events.jsonl');
  try {
    const first = new HashChainedLedger(new FileStore(path));
    await first.append({
      type: 'PROPOSE', attemptId: 'a', actor: 'builder',
      payload: { invariant: 'x', proposalDigest: 'digest-x' }
    });
    const restarted = new HashChainedLedger(new FileStore(path));
    await restarted.append({
      type: 'CHALLENGE', attemptId: 'a', actor: 'adversary',
      payload: { reason: 'restart replay check' }
    });
    await restarted.load();
    assert.equal(restarted.events.length, 2);
    assert.equal(verifyLedger(restarted.events).eventCount, 2);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('canonical hashing rejects sparse arrays', () => {
  const sparse = [];
  sparse.length = 1;
  assert.throws(() => canonical(sparse), { code: 'NON_CANONICAL_VALUE' });
});
