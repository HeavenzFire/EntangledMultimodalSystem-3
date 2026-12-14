import test from 'node:test';
import assert from 'node:assert/strict';
import { createPresenceAdapter } from '../src/unified-field/adapters/presence-adapter.mjs';

const session='00000000-0000-4000-8000-000000000099';
const correlation='00000000-0000-4000-8000-000000000020';
const command={actor:{principal_id:'test',component_id:'ui'},correlation_id:correlation,userGesture:true,capability:{consent_ref:'consent-1'}};
function sourceEvent(type,payload,extra={}) {
 return {schema:'heavenzfire.event.v1',event_id:'00000000-0000-4000-8000-000000000030',stream_id:'source:test',sequence:1,
 logical_clock:{node_id:'source',counter:1},session_id:session,
 producer:{component_id:'webcam.adapter',instance_id:'webcam-1',version:'1.0.0'},type,
 aggregate:{type:'media',id:'test',revision:1},correlation_id:correlation,classification:'private',payload,...extra};
}
function fixture(options={}) {
 const events=[],calls=[],visemes=[];let n=1;
 const uid=()=>`00000000-0000-4000-8000-${String(n++).padStart(12,'0')}`;
 const adapter=createPresenceAdapter({
  sessionId:session,nodeId:'test-node',uuid:uid,now:()=> '2026-12-14T08:00:00.000Z',
  authorize:async x=>{calls.push(['authorize',x]);return options.deny?{decision:'DENY',reason:'consent_missing'}:true;},
  verifySource:async()=>options.untrusted!==true,emit:async e=>events.push(e),
  webcam:{request:async x=>{calls.push(['camera.request',x]);return {deviceLabel:'Front camera'};},disconnect:async()=>({allTracksEnded:options.tracksEnded!==false})},
  voice:{listen:async x=>calls.push(['voice.listen',x]),speak:async()=>({speechId:'speech-1',audio:Buffer.from('never-forward-audio')}),interrupt:async x=>calls.push(['voice.interrupt',x])},
  spatialAudio:{stop:async()=>calls.push(['spatial.stop'])},avatar:{setViseme:async(...x)=>visemes.push(x)}
 });
 return {adapter,events,calls,visemes};
}

test('component lifecycle starts unknown, then healthy, without opening devices',async()=>{
 const f=fixture();assert.equal((await f.adapter.health()).status,'unknown');assert.equal(f.calls.length,0);
 await assert.rejects(f.adapter.invoke('camera.request',command),/not_ready/);
 await f.adapter.start({session_id:session});assert.equal((await f.adapter.health()).status,'healthy');
});
test('camera capture requires authorization and a real host gesture assertion',async()=>{
 const f=fixture();await f.adapter.start();
 await assert.rejects(f.adapter.invoke('camera.request',{...command,userGesture:false}),/user_gesture_required/);
 assert.equal(f.calls.some(x=>x[0]==='camera.request'),false);
 assert.deepEqual(await f.adapter.invoke('camera.request',command),{ok:true,state:'active'});
 assert.equal(f.events.at(-1).payload.state,'active');
});
test('consent denial prevents camera and microphone access',async()=>{
 const f=fixture({deny:true});await f.adapter.start();
 await assert.rejects(f.adapter.invoke('camera.request',command),/consent_missing/);
 await assert.rejects(f.adapter.invoke('microphone.listen',command),/consent_missing/);
 assert.equal(f.calls.some(x=>['camera.request','voice.listen'].includes(x[0])),false);
});
test('microphone is gesture-bound and push-to-talk is explicit',async()=>{
 const f=fixture();await f.adapter.start();
 await assert.rejects(f.adapter.invoke('microphone.listen',{...command,userGesture:false}),/user_gesture_required/);
 await f.adapter.invoke('microphone.listen',{...command,mode:'push_to_talk'});
 assert.deepEqual(f.calls.find(x=>x[0]==='voice.listen')[1],{userGesture:true,mode:'push_to_talk'});
});
test('speech adapter receives text and events never receive audio bytes',async()=>{
 const f=fixture();await f.adapter.start();
 assert.deepEqual(await f.adapter.invoke('voice.speak',{...command,payload:{text:'hello'}}),{ok:true,speechId:'speech-1',localOnly:true});
 assert.equal(JSON.stringify(f.events).includes('never-forward-audio'),false);
});
test('speech text is bounded',async()=>{
 const f=fixture();await f.adapter.start();
 await assert.rejects(f.adapter.invoke('voice.speak',{...command,payload:{text:'x'.repeat(4001)}}),/speech_text_invalid/);
});
test('interrupt stops voice and spatial output',async()=>{
 const f=fixture();await f.adapter.start();await f.adapter.invoke('voice.interrupt',command);
 assert.ok(f.calls.some(x=>x[0]==='voice.interrupt'));assert.ok(f.calls.some(x=>x[0]==='spatial.stop'));
});
test('camera source event is causally linked and unknown media fields are stripped',async()=>{
 const f=fixture();await f.adapter.start();const e=sourceEvent('media.camera.state',{state:'active',deviceLabel:'Cam',rawFrame:'secret'});
 const out=await f.adapter.onEvent(e);assert.equal(out.causation_id,e.event_id);assert.equal(out.payload.rawFrame,undefined);
});
test('timed visemes route to avatar while PCM is discarded',async()=>{
 const f=fixture();await f.adapter.start();await f.adapter.onEvent(sourceEvent('voice.viseme',{atMs:42,viseme:'open',speechId:'s1',pcm:'secret'}));
 assert.deepEqual(f.visemes,[['open',42,'s1']]);assert.equal(f.events.at(-1).payload.pcm,undefined);
});
test('malformed and cross-session events are rejected',async()=>{
 const f=fixture();await f.adapter.start();await assert.rejects(f.adapter.onEvent({type:'bad'}),/envelope_invalid/);
 await assert.rejects(f.adapter.onEvent(sourceEvent('media.camera.state',{}, {session_id:'00000000-0000-4000-8000-000000000098'})),/session_mismatch/);
});
test('restricted and untrusted source events are rejected',async()=>{
 const f=fixture();await f.adapter.start();
 await assert.rejects(f.adapter.onEvent(sourceEvent('media.camera.state',{}, {classification:'restricted'})),/restricted_event_rejected/);
 const g=fixture({untrusted:true});await g.adapter.start();
 await assert.rejects(g.adapter.onEvent(sourceEvent('media.camera.state',{state:'active'})),/source_identity_unverified/);
});
test('only declared operations and source event types are accepted',async()=>{
 const f=fixture();await f.adapter.start();await assert.rejects(f.adapter.invoke('camera.enable_shell',command),/operation_not_allowed/);
 await assert.rejects(f.adapter.onEvent(sourceEvent('arbitrary.command',{})),/type_not_allowed/);
});
test('emitted events carry canonical envelope and monotonic sequence/clock',async()=>{
 const f=fixture();await f.adapter.start();await f.adapter.invoke('camera.request',command);
 assert.deepEqual(f.events.map(e=>e.sequence),[1,2]);assert.deepEqual(f.events.map(e=>e.logical_clock.counter),[1,2]);
 assert.ok(f.events.every(e=>e.schema==='heavenzfire.event.v1'&&e.classification==='private'));
});
test('concurrent source events preserve assigned append order',async()=>{
 const written=[];const f=fixture();f.adapter.spec; // retain the same adapter contract
 const g=createPresenceAdapter({sessionId:session,nodeId:'ordered',uuid:(()=>{let n=1;return()=>`00000000-0000-4000-8000-${String(n++).padStart(12,'0')}`;})(),
 authorize:async()=>true,verifySource:async()=>true,now:()=> '2026-12-14T08:00:00.000Z',
 emit:async e=>{await new Promise(r=>setTimeout(r,e.sequence===1?10:0));written.push(e.sequence);}});
 await g.start();await Promise.all([g.onEvent(sourceEvent('media.camera.state',{state:'active'})),g.onEvent(sourceEvent('media.microphone.state',{state:'active'}))]);
 assert.deepEqual(written,[1,2]);
});
test('clean stop attempts all owners and returns STOPPED',async()=>{
 const f=fixture();await f.adapter.start();assert.equal((await f.adapter.stop('rollback')).stopped,true);
 assert.equal((await f.adapter.health()).lifecycle,'STOPPED');
});
test('camera disconnect fails closed without positive track shutdown evidence',async()=>{
 const f=fixture({tracksEnded:false});await f.adapter.start();
 await assert.rejects(f.adapter.invoke('camera.disconnect',command),/tracks_not_confirmed_stopped/);
});
