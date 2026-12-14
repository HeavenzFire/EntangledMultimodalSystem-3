import { randomUUID } from 'node:crypto';

const id = 'presence.adapter', version = '1.0.0', maxText = 4000;
const cameraStates = new Set(['idle','requesting','active','denied','disconnected','failed']);
const micStates = new Set(cameraStates);
const operations = new Set(['camera.request','camera.disconnect','microphone.listen','voice.speak','voice.interrupt','presence.stop']);
const str = (v,n,max=256) => { if(typeof v!=='string'||!v.length||v.length>max) throw new Error(n+'_invalid'); return v; };
const uuid = v => typeof v==='string' && /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(v);
function canonical(e) {
  return !!e && e.schema==='heavenzfire.event.v1' && uuid(e.event_id) && uuid(e.session_id) && uuid(e.correlation_id) &&
    typeof e.stream_id==='string' && Number.isSafeInteger(e.sequence) && e.sequence>0 &&
    !!e.logical_clock && typeof e.logical_clock.node_id==='string' && Number.isSafeInteger(e.logical_clock.counter) && e.logical_clock.counter>0 &&
    !!e.producer && ['component_id','instance_id','version'].every(k=>typeof e.producer[k]==='string') &&
    typeof e.type==='string' && /^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,5}$/.test(e.type) &&
    !!e.aggregate && typeof e.aggregate.type==='string' && typeof e.aggregate.id==='string' && Number.isSafeInteger(e.aggregate.revision) &&
    ['public','internal','private','restricted'].includes(e.classification) && !!e.payload && typeof e.payload==='object' && !Array.isArray(e.payload);
}
function pick(payload, keys) {
  if(!payload || typeof payload!=='object' || Array.isArray(payload)) throw new Error('event_payload_invalid');
  const out={}; for(const k of keys) { const v=payload[k]; if(typeof v==='string') out[k]=v.slice(0,256); else if(typeof v==='boolean'||(typeof v==='number'&&Number.isFinite(v))) out[k]=v; }
  if(Buffer.byteLength(JSON.stringify(out))>16384) throw new Error('presence_event_payload_too_large');
  return out;
}

/** Composition adapter only: device ownership and real user-gesture capture stay in the browser owners. */
export function createPresenceAdapter(d={}) {
  const webcam=d.webcam??{}, voice=d.voice??{}, spatial=d.spatialAudio??{}, avatar=d.avatar??{};
  const authorize=d.authorize, verifySource=d.verifySource, emit=d.emit, now=d.now??(()=>new Date().toISOString()), makeId=d.uuid??randomUUID;
  const nodeId=str(d.nodeId??'local-presence','node_id',128), sessionId=str(d.sessionId??makeId(),'session_id',64);
  for(const [fn,n] of [[authorize,'authorize'],[verifySource,'verifySource'],[emit,'emit'],[now,'now'],[makeId,'uuid']]) if(typeof fn!=='function') throw new TypeError(n+'_must_be_function');
  let lifecycle='STOPPED', camera='idle', microphone='idle', speech='idle', speechId=null, seq=0, clock=0, revision=0, lastError=null, queue=Promise.resolve();
  const spec=Object.freeze({id,version,requires:['security.consent','ledger.append'],provides:['presence.lifecycle','presence.events'],
    consumesEvents:['media.camera.state','media.microphone.state','voice.activity','voice.viseme'],
    emitsEvents:['presence.camera.state','presence.microphone.state','presence.speech.state','presence.viseme'],
    capabilities:['media.camera.capture','media.microphone.capture','media.audio.output'],dataClasses:['private'],timeoutMs:5000});
  async function gate(capability,resource,cmd) {
    const r=await authorize({actor:cmd?.actor,capability,resource,consent_ref:cmd?.capability?.consent_ref,session_id:sessionId,correlation_id:cmd?.correlation_id});
    if(r!==true&&r?.decision!=='ALLOW') throw new Error('presence_'+(r?.reason||'capability_denied'));
  }
  async function publish(type,payload,cmd={}) {
    const e={schema:'heavenzfire.event.v1',event_id:makeId(),stream_id:'presence:'+sessionId,sequence:++seq,
      logical_clock:{node_id:nodeId,counter:++clock},occurred_at:now(),session_id:sessionId,
      producer:{component_id:id,instance_id:nodeId,version},type,aggregate:{type:'presence',id:sessionId,revision:++revision},
      correlation_id:cmd.correlation_id??makeId(),classification:'private',payload};
    if(cmd.causation_id)e.causation_id=cmd.causation_id;
    const refs=cmd.consent_refs??(cmd.capability?.consent_ref?[cmd.capability.consent_ref]:[]);
    if(refs.length)e.consent_refs=[...new Set(refs)].slice(0,32);
    if(cmd.capability_refs?.length)e.capability_refs=[...new Set(cmd.capability_refs)].slice(0,32);
    const write=queue.then(()=>emit(e)); queue=write.catch(()=>{}); await write; return e;
  }
  async function stop(reason='shutdown') {
    const errors=[];
    for(const fn of [()=>voice.interrupt?.('presence_stop'),()=>spatial.stop?.(),()=>webcam.disconnect?.()]) try{await fn();}catch(e){errors.push(String(e?.message??e));}
    camera='disconnected'; microphone='disconnected'; speech='idle'; speechId=null;
    lifecycle=errors.length?'DEGRADED':'STOPPED'; if(errors.length)lastError=errors.join('; ').slice(0,256);
    return {reason,stopped:!errors.length,errors};
  }
  async function invoke(op,cmd={}) {
    if(!operations.has(op))throw new Error('presence_operation_not_allowed');
    if(lifecycle!=='READY'&&op!=='presence.stop')throw new Error('presence_adapter_not_ready');
    if(op==='camera.request') {
      await gate('media.camera.capture','camera:session',cmd);
      if(cmd.userGesture!==true)throw new Error('user_gesture_required');
      if(typeof webcam.request!=='function')throw new Error('webcam_adapter_unavailable');
      camera='requesting'; await publish('presence.camera.state',{state:camera},cmd);
      try { const r=await webcam.request({userGesture:true}); camera='active'; await publish('presence.camera.state',{state:camera,deviceLabel:r?.deviceLabel},cmd); return {ok:true,state:camera}; }
      catch(e){camera='failed';lastError=String(e?.message??e).slice(0,256);await publish('presence.camera.state',{state:camera,error:lastError},cmd);throw e;}
    }
    if(op==='camera.disconnect') {
      if(typeof webcam.disconnect!=='function')throw new Error('webcam_adapter_unavailable');
      const r=await webcam.disconnect(); if(r?.allTracksEnded!==true)throw new Error('camera_tracks_not_confirmed_stopped');
      camera='disconnected'; await publish('presence.camera.state',{state:camera},cmd); return {ok:true,state:camera};
    }
    if(op==='microphone.listen') {
      await gate('media.microphone.capture','microphone:session',cmd);
      if(cmd.userGesture!==true)throw new Error('user_gesture_required');
      if(typeof voice.listen!=='function')throw new Error('voice_adapter_unavailable');
      microphone='requesting'; await publish('presence.microphone.state',{state:microphone},cmd);
      try{await voice.listen({userGesture:true,mode:cmd.mode==='push_to_talk'?'push_to_talk':'single_capture'});microphone='active';await publish('presence.microphone.state',{state:microphone},cmd);return {ok:true,state:microphone};}
      catch(e){microphone='failed';lastError=String(e?.message??e).slice(0,256);await publish('presence.microphone.state',{state:microphone,error:lastError},cmd);throw e;}
    }
    if(op==='voice.speak') {
      await gate('media.audio.output','audio:local-output',cmd);
      const text=str(cmd.payload?.text,'speech_text',maxText); if(typeof voice.speak!=='function')throw new Error('voice_adapter_unavailable');
      const r=await voice.speak(text,{localOnly:true}); speechId=str(r?.speechId??makeId(),'speech_id',128); speech='speaking';
      await publish('presence.speech.state',{state:speech,speechId,localOnly:true},cmd); return {ok:true,speechId,localOnly:true};
    }
    if(op==='voice.interrupt') {
      await voice.interrupt?.('user_interrupt'); await spatial.stop?.(); const prior=speechId; speechId=null; speech='interrupted';
      await publish('presence.speech.state',{state:speech,speechId:prior},cmd); return {ok:true,stopPlayback:true};
    }
    await stop('shutdown'); return {ok:true,state:lifecycle};
  }
  async function onEvent(e) {
    if(!canonical(e))throw new Error('presence_event_envelope_invalid');
    if(e.session_id!==sessionId)throw new Error('presence_session_mismatch');
    if(await verifySource(e.producer,e)!==true)throw new Error('presence_source_identity_unverified');
    if(e.classification==='restricted')throw new Error('presence_restricted_event_rejected');
    const p=e.payload??{};
    if(e.type==='media.camera.state') {const x=pick(p,['state','deviceLabel','error']);if(!cameraStates.has(x.state))throw new Error('camera_state_invalid');camera=x.state;return publish('presence.camera.state',x,{correlation_id:e.correlation_id,causation_id:e.event_id,consent_refs:e.consent_refs});}
    if(e.type==='media.microphone.state') {const x=pick(p,['state','error']);if(!micStates.has(x.state))throw new Error('microphone_state_invalid');microphone=x.state;return publish('presence.microphone.state',x,{correlation_id:e.correlation_id,causation_id:e.event_id,consent_refs:e.consent_refs});}
    if(e.type==='voice.activity') {const x=pick(p,['active','speechId']);if(typeof x.active!=='boolean')throw new Error('voice_activity_invalid');speech=x.active?'speaking':'idle';return publish('presence.speech.state',{state:speech,speechId:x.speechId},{correlation_id:e.correlation_id,causation_id:e.event_id});}
    if(e.type==='voice.viseme') {const x=pick(p,['atMs','viseme','speechId']);if(!Number.isFinite(x.atMs)||x.atMs<0||typeof x.viseme!=='string'||x.viseme.length>32)throw new Error('viseme_payload_invalid');await avatar.setViseme?.(x.viseme,x.atMs,x.speechId);return publish('presence.viseme',x,{correlation_id:e.correlation_id,causation_id:e.event_id});}
    throw new Error('presence_event_type_not_allowed');
  }
  return Object.freeze({spec,
    async start(ctx){if(ctx?.session_id&&ctx.session_id!==sessionId)throw new Error('presence_session_mismatch');lifecycle='READY';lastError=null;},
    async health(){return {status:lifecycle==='READY'?'healthy':lifecycle==='DEGRADED'?'degraded':'unknown',lifecycle,cameraState:camera,microphoneState:microphone,speechState:speech,lastError};},
    invoke,onEvent,async snapshot(){return Object.freeze({sessionId,lifecycle,cameraState:camera,microphoneState:microphone,speechState:speech,activeSpeechId:speechId,sequence:seq,logicalClock:clock,aggregateRevision:revision,lastError});},
    async stop(reason='shutdown'){return stop(reason);}
  });
}
