import test from 'node:test';
import assert from 'node:assert/strict';
import { HashChainedLedger, LedgerCoordinator, MemoryStore, FileStore, verifyLedger, replayEvents } from '../src/ledger/index.mjs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
async function prepared() {
  const ledger = new HashChainedLedger(new MemoryStore()), c = new LedgerCoordinator(ledger);
  const p = await c.propose({ attemptId:'a1', proposer:'generator', invariant:'state must be monotonic', evidence:{test:'suite-1'} });
  const a = await c.attest({ attemptId:'a1', verifier:'verifier', invariant:'state must be monotonic', proposalDigest:p.payload.proposalDigest });
  return { ledger, c, p, a };
}
test('happy path enforces distinct proposal, verifier, coordinator roles', async () => {
  const {ledger,c,p,a}=await prepared();
  await c.commit({attemptId:'a1',coordinator:'coordinator',proposalDigest:p.payload.proposalDigest,attestationDigest:a.payload.attestationDigest,stateDigest:'state-1'});
  const result=verifyLedger(ledger.events); assert.equal(result.valid,true); assert.equal(result.attempts.a1.status,'COMMITTED');
});
test('duplicate event IDs are rejected', async () => {
  const l=new HashChainedLedger(); await l.append({type:'PROPOSE',attemptId:'x',actor:'g',eventId:'same',payload:{invariant:'i',proposalDigest:'d'}});
  await assert.rejects(()=>l.append({type:'CHALLENGE',attemptId:'x',actor:'c',eventId:'same',payload:{reason:'x'}}),{code:'DUPLICATE_EVENT'});
});
test('stale sequence, missing attestation, and self-approval fail closed', async () => {
  const l=new HashChainedLedger(),c=new LedgerCoordinator(l); await c.propose({attemptId:'x',proposer:'p',invariant:'i',evidence:{}});
  await assert.rejects(()=>c.commit({attemptId:'x',coordinator:'c',proposalDigest:'d',attestationDigest:'a',stateDigest:'s'}),{code:'MISSING_ATTESTATION'});
  await assert.rejects(()=>c.attest({attemptId:'x',verifier:'p',invariant:'i',proposalDigest:l.events[0].payload.proposalDigest}),{code:'SELF_APPROVAL'});
  const altered=l.events.map(e=>({...e,sequence:9})); assert.throws(()=>verifyLedger(altered),{code:'CHAIN_MISMATCH'});
});
test('challenge blocks commit; recovery allocates a fresh retryable attempt ID', async () => {
  const {ledger,c,p,a}=await prepared(); await c.challenge({attemptId:'a1',challenger:'adversary',reason:'counterexample found'});
  await assert.rejects(()=>c.commit({attemptId:'a1',coordinator:'coordinator',proposalDigest:p.payload.proposalDigest,attestationDigest:a.payload.attestationDigest,stateDigest:'s'}),{code:'MISSING_ATTESTATION'});
  await c.recover({failedAttemptId:'a1',newAttemptId:'a2',actor:'coordinator',reason:'retry after counterexample'});
  assert.equal(verifyLedger(ledger.events).attempts.a2.status,'RECOVERED');
  await c.propose({attemptId:'a2',proposer:'generator-2',invariant:'revised invariant',evidence:{retry:1}});
  assert.equal(verifyLedger(ledger.events).attempts.a2.status,'PROPOSED');
  assert.equal(verifyLedger(ledger.events).attempts.a2.recoveredFrom,'a1');
});
test('tamper detection catches payload edits and replay is deterministic', async () => {
  const {ledger,c,p,a}=await prepared();
  await c.commit({attemptId:'a1',coordinator:'coordinator',proposalDigest:p.payload.proposalDigest,attestationDigest:a.payload.attestationDigest,stateDigest:'state-1'});
  const first=verifyLedger(ledger.events),second=verifyLedger(JSON.parse(JSON.stringify(ledger.events)));
  assert.equal(first.headHash,second.headHash); assert.deepEqual(first.attempts,second.attempts);
  const tampered=structuredClone(ledger.events); tampered[0].payload.invariant='silently changed';
  assert.throws(()=>verifyLedger(tampered),{code:'HASH_MISMATCH'}); assert.throws(()=>replayEvents(tampered),{code:'REPLAY_TAMPER'});
});
test('durable file store reloads exact hashes and rejects torn crash tail', async () => {
  const dir=await mkdtemp(join(tmpdir(),'hf-ledger-')),path=join(dir,'ledger.jsonl');
  try {
    const l=new HashChainedLedger(new FileStore(path)); await l.append({type:'PROPOSE',attemptId:'x',actor:'g',payload:{invariant:'i',proposalDigest:'d'}});
    const loaded=await new HashChainedLedger(new FileStore(path)).load(); assert.equal(loaded.head,l.head);
    await writeFile(path,(await readFile(path,'utf8'))+'{torn');
    await assert.rejects(()=>new HashChainedLedger(new FileStore(path)).load(),{code:'TORN_TAIL'});
  } finally { await rm(dir,{recursive:true,force:true}); }
});
test('missing required proposal fields are rejected', () => {
  const c=new LedgerCoordinator(new HashChainedLedger()); assert.throws(()=>c.propose({attemptId:'x',proposer:'p',invariant:'i'}),{code:'MISSING_FIELD'});
});
