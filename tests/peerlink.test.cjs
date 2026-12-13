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
  const damaged={...frame,ciphertext:(frame.ciphertext[0]==='A'?'B':'A')+frame.ciphertext.slice(1)};
  await assert.rejects(()=>b.decrypt(damaged));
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
  now=4001;assert.equal(p.getPeer('peer-a'),null);assert.equal(p.snapshotLocal().state,'offline');p.revokeConsent();
  assert.equal(p.snapshotLocal().state,'offline');
});
test('transport requires authenticated signaling and WebRTC',()=>{
  const identity={fingerprint:'a'.repeat(64),privateKey:{}};
  assert.throws(()=>new PeerLinkTransport({identity,signal:null,RTCPeerConnectionImpl:function(){}}),/authenticated signaling adapter/);
  assert.throws(()=>new PeerLinkTransport({identity,signal:{send(){}},RTCPeerConnectionImpl:null}),/WebRTC is unavailable/);
});

test('trickle ICE candidates queue until a remote description exists',async()=>{
  class FakePeerConnection {
    constructor(){this.added=[];this.connectionState='new';}
    async setRemoteDescription(description){this.remoteDescription=description;}
    async addIceCandidate(candidate){this.added.push(candidate);}
    close(){}
  }
  const transport=new PeerLinkTransport({
    identity:{fingerprint:'a'.repeat(64),privateKey:{}},
    signal:{send:async()=>{}},
    RTCPeerConnectionImpl:FakePeerConnection
  });
  const entry=await transport.createConnection('peer-b','b'.repeat(64));
  const candidate={candidate:'candidate:1'};
  await transport.acceptSignal('peer-b',{type:'ice-candidate',candidate});
  assert.equal(entry.pendingCandidates.length,1);
  await transport.acceptSignal('peer-b',{type:'answer',description:{type:'answer',sdp:'v=0'}});
  assert.deepEqual(entry.pc.added,[candidate]);
  assert.equal(entry.pendingCandidates.length,0);
  transport.close();
});

test('plaintext application frames are rejected before secure handshake',async()=>{
  class FakePeerConnection { close(){} }
  const transport=new PeerLinkTransport({
    identity:{fingerprint:'a'.repeat(64),privateKey:{}},
    signal:{send:async()=>{}},
    RTCPeerConnectionImpl:FakePeerConnection
  });
  const entry=await transport.createConnection('peer-c','c'.repeat(64));
  await assert.rejects(
    ()=>transport.receive('peer-c',entry,JSON.stringify({type:'message',body:'not encrypted'})),
    /before authenticated encryption/
  );
  await assert.rejects(()=>transport.send('peer-c',{body:'no'}),/not securely connected/);
  transport.close();
});

test('concurrent sends preserve sequence order on the data channel',async()=>{
  class FakePeerConnection { close(){} }
  const transport=new PeerLinkTransport({
    identity:{fingerprint:'a'.repeat(64),privateKey:{}},
    signal:{send:async()=>{}},
    RTCPeerConnectionImpl:FakePeerConnection
  });
  const entry=await transport.createConnection('peer-d','d'.repeat(64));
  const sent=[];
  entry.ready=true;
  entry.channel={readyState:'open',send:frame=>sent.push(JSON.parse(frame).order),close(){}};
  entry.secure={encrypt:async value=>{
    await new Promise(resolve=>setTimeout(resolve,value.order===1?10:0));
    return {order:value.order};
  },close(){}};
  await Promise.all([transport.send('peer-d',{order:1}),transport.send('peer-d',{order:2})]);
  assert.deepEqual(sent,[1,2]);
  transport.close();
});

test('transport rejects a self-pinned identity to prevent directional key reuse',async()=>{
  class FakePeerConnection { close(){} }
  const fingerprint='e'.repeat(64);
  const transport=new PeerLinkTransport({
    identity:{fingerprint,privateKey:{}},
    signal:{send:async()=>{}},
    RTCPeerConnectionImpl:FakePeerConnection
  });
  await assert.rejects(()=>transport.createConnection('self',fingerprint),/distinct from local identity/);
  transport.close();
});
