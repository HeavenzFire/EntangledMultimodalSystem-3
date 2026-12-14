import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { attachHudEventProjection } from '../src/hud/event-projection.mjs';
const require=createRequire(import.meta.url);const {HudController}=require('../src/hud/hud-controller.js');
function mockBus(){let handler;return {subscribe(type,fn){assert.equal(type,'hud.panel.updated');handler=fn;return()=>{handler=null;};},emit(e){if(handler)handler(e);}};}
test('projects explicit updates from the validated event bus',()=>{
 const bus=mockBus(),hud=new HudController({clock:()=>Date.parse('2026-12-14T00:00:00Z')});const detach=attachHudEventProjection({bus,controller:hud});
 bus.emit({occurred_at:'2026-12-14T00:00:00Z',producer:{component_id:'aegis-adapter'},payload:{panel_id:'aegis',online:false,headline:'policy offline',metrics:[]}});
 const p=hud.snapshot().panels.find(x=>x.id==='aegis');assert.equal(p.status,'OFFLINE');assert.equal(p.headline,'policy offline');
 assert.equal(p.source,'aegis-adapter');detach();
});
test('unknown panel identifiers cannot mutate controller state',()=>{
 const bus=mockBus(),hud=new HudController({clock:()=>1000});attachHudEventProjection({bus,controller:hud});
 assert.throws(()=>bus.emit({payload:{panel_id:'reactor',online:true}}),RangeError);assert.equal(hud.snapshot().revision,0);
});
test('requires a bus and controller',()=>{assert.throws(()=>attachHudEventProjection({bus:{},controller:{}}),TypeError);});
