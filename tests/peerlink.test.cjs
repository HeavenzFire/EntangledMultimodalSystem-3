'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {webcrypto}=require('node:crypto');
const {createIdentity,createHandshake,establishSecureChannel,PresenceRegistry,PeerLinkTransport}=require('../src/peerlink');

test('pinned peers derive interoperable directional AES-GCM channels',async()=>{
  const alice=await createIdentity(webcrypto),bob=await createIdentity(webcrypto);
  const ah=await createHandshake(alice,webcrypto),bh=await createHandshake(bob,webcrypto);
  const a=await establishSecureChannel(ah,bh.hello,bob.fingerprint,webcrypto);
  const b=await establishSecureChannel(bh,ah.hello,alice.fingerprint,webcrypto);
  const frame=await a.encrypt({kind:'test',value:42});
  assert.deepEqual(await b.decrypt(frame),{kind:'test',value:42});
  await assert.rejects(()=>b.decrypt(frame),/Replay or out-of-order/);
  a.close();b.close();
});
test('wrong identity pin and modified handshake signatures fail closed',async()=>{
  const alice=await createIdentity(webcrypto),bob=await createIdentity(webcrypto);
  const ah=await createHandshake(alice,webcrypto),bh=await createHandshake(bob,webcrypto);
  await assert.rejects(()=>establishSecureChannel(ah,bh.hello,alice.fingerprint,webcrypto),/fingerprint mismatch/);
  await assert.rejects(()=>establishSecureChannel(ah,{...bh.hello,nonce:'tampered'},bob.fingerprint,webcrypto),/signature invalid/);
});
test('presence requires consent, expires leases, and rejects stale sequence',()=>{
  let now=1000;const p=new PresenceRegistry({clock:()=>now,defaultTtlMs:5000});
  assert.throws(()=>p.publish(),/explicit consent/);p.grantConsent();
  p.publish({state:'available',capabilities:['chat'],ttlMs:2000});
  assert.equal(p.snapshotLocal().consent,true);
  assert.equal(p.ingest('peer-a',{state:'busy',capabilities:[],ttlMs:2000},2),true);
  assert.equal(p.ingest('peer-a',{state:'available',capabilities:[],ttlMs:2000},1),false);
  now=4001;assert.equal(p.getPeer('peer-a'),null);p.revokeConsent();
  assert.equal(p.snapshotLocal().state,'offline');
});
test('transport requires authenticated signaling and WebRTC',()=>{
  const identity={fingerprint:'a'.repeat(64),privateKey:{}};
  assert.throws(()=>new PeerLinkTransport({identity,signal:null,RTCPeerConnectionImpl:function(){}}),/authenticated signaling adapter/);
  assert.throws(()=>new PeerLinkTransport({identity,signal:{send(){}},RTCPeerConnectionImpl:null}),/WebRTC is unavailable/);
});
