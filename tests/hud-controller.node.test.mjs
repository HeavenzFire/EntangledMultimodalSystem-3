import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { HudController, cleanText } = require('../src/hud/hud-controller.js');
const ids = ['unified-field','elysium-gateway','aegis','peerlink','pantheon','archive'];
test('all six panels begin UNKNOWN and immutable', () => {
 const hud=new HudController({clock:()=>1000}),s=hud.snapshot();
 assert.deepEqual(s.panels.map(p=>p.id),ids);assert.ok(s.panels.every(p=>p.status==='UNKNOWN'));
 assert.ok(Object.isFrozen(s)&&Object.isFrozen(s.panels)&&Object.isFrozen(s.panels[0]));
});
test('explicit health, revision and ordered notifications',()=>{
 const hud=new HudController({clock:()=>1000}),seen=[];hud.subscribe(s=>seen.push(s.revision));
 hud.update('peerlink',{online:true,headline:'peer ready'});hud.update('aegis',{online:false});
 assert.deepEqual(seen,[1,2]);assert.equal(hud.snapshot().panels.find(p=>p.id==='peerlink').status,'ONLINE');
 assert.equal(hud.snapshot().panels.find(p=>p.id==='aegis').status,'OFFLINE');
});
test('missing health assertion remains UNKNOWN and DEGRADED is explicit',()=>{
 const hud=new HudController({clock:()=>10});hud.update('archive',{headline:'no assertion'});hud.update('aegis',{status:'DEGRADED'});
 assert.equal(hud.snapshot().panels.find(p=>p.id==='archive').status,'UNKNOWN');
 assert.equal(hud.snapshot().panels.find(p=>p.id==='aegis').status,'DEGRADED');
});
test('freshness crosses to STALE strictly after threshold',()=>{
 let now=100;const hud=new HudController({clock:()=>now,staleAfterMs:50});hud.update('archive',{online:true});now=150;
 assert.equal(hud.snapshot().panels.find(p=>p.id==='archive').status,'ONLINE');now=151;
 assert.equal(hud.snapshot().panels.find(p=>p.id==='archive').status,'STALE');
});
test('text strips controls and bidi formatting; metrics are bounded and deeply frozen',()=>{
 const hud=new HudController({clock:()=>10});hud.update('unified-field',{headline:'safe\u202Etxt\u0000',metrics:Array.from({length:8},(_,i)=>({label:`m${i}`,value:`v${i}`}))});
 const p=hud.snapshot().panels.find(x=>x.id==='unified-field');assert.equal(p.headline,'safe txt');assert.equal(p.metrics.length,5);
 assert.ok(Object.isFrozen(p.metrics[0]));assert.equal(cleanText('x\u202Ey'),'x y');
 assert.throws(()=>{p.metrics[0].value='tampered';},TypeError);
});
test('bad panel, payload, clock and timestamp fail closed',()=>{
 const hud=new HudController({clock:()=>10});assert.throws(()=>new HudController({clock:1}),TypeError);
 assert.throws(()=>hud.update('unknown',{online:true}),RangeError);assert.throws(()=>hud.update('aegis',null),TypeError);
 assert.throws(()=>hud.update('aegis',{updatedAt:-1}),TypeError);assert.throws(()=>hud.snapshot(NaN),TypeError);
});
test('subscriber faults are isolated and reported; later listeners still run',()=>{
 const hud=new HudController({clock:()=>10});let called=false;hud.subscribe(()=>{throw new Error('subscriber\u202E fault');});hud.subscribe(()=>{called=true;});
 assert.doesNotThrow(()=>hud.update('peerlink',{online:true}));assert.equal(called,true);
 assert.equal(hud.getNotificationFailures().length,1);assert.equal(hud.getNotificationFailures()[0].message,'subscriber fault');
});
test('clear resets to UNKNOWN and unsubscribe detaches',()=>{
 const hud=new HudController({clock:()=>10});let calls=0;const off=hud.subscribe(()=>calls++);
 hud.update('pantheon',{online:true});off();hud.clear('pantheon');assert.equal(calls,1);
 assert.equal(hud.snapshot().panels.find(p=>p.id==='pantheon').status,'UNKNOWN');
});

test('future-dated telemetry fails closed as STALE under clock skew',()=>{const hud=new HudController({clock:()=>100,staleAfterMs:50});hud.update('peerlink',{online:true,updatedAt:101});assert.equal(hud.snapshot().panels.find(p=>p.id==='peerlink').status,'STALE');});
