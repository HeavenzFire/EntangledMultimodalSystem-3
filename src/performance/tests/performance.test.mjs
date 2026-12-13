import test from "node:test";
import assert from "node:assert/strict";
import { FrameBudgetEnforcer } from "../frame-budget.mjs";
import { AdaptiveQualityController } from "../adaptive-quality.mjs";
import { PerformanceProfiler } from "../profiler.mjs";
import { LodStreamer } from "../lod-streamer.mjs";

test("frame governor reports pressure from rolling p95, not a single spike",()=>{
 const g=new FrameBudgetEnforcer({sampleWindow:16,consecutiveFrames:3});
 for(let i=0;i<16;i++)g.record(10); assert.equal(g.snapshot().pressure,"nominal");
 for(let i=0;i<16;i++)g.record(30); assert.equal(g.snapshot().pressure,"high");
 assert.ok(g.snapshot().droppedFrameRatio>0);
});
test("frame governor rejects invalid samples",()=>{const g=new FrameBudgetEnforcer();assert.throws(()=>g.record(-1),RangeError);assert.throws(()=>g.record(NaN),RangeError);});
test("frame governor detects low pressure only after sustained headroom",()=>{const g=new FrameBudgetEnforcer({sampleWindow:8,consecutiveFrames:2});for(let i=0;i<8;i++)g.record(8);assert.equal(g.snapshot().pressure,"low");});
test("adaptive quality degrades and recovers one step with cooldown",()=>{let now=0;const c=new AdaptiveQualityController({initial:"ultra",cooldownMs:1000,now:()=>now});assert.equal(c.update({pressure:"high"},now),"high");now=100;assert.equal(c.update({pressure:"high"},now),"high");now=1100;assert.equal(c.update({pressure:"low"},now),"ultra");});
test("adaptive quality rejects unknown level",()=>{const c=new AdaptiveQualityController();assert.throws(()=>c.set("cinematic"),RangeError);});
test("profiler records CPU timings and async measurements",async()=>{let t=0;const p=new PerformanceProfiler({now:()=>t});const token=p.start("x");t=5;p.end(token);await p.measure("async",async()=>{t+=3;});const r=p.report();assert.equal(r.cpu.x.meanMs,5);assert.equal(r.cpu.async.meanMs,3);p.dispose();});
test("profiler propagates workload exceptions while closing timing",()=>{const p=new PerformanceProfiler();assert.throws(()=>p.measure("bad",()=>{throw Error("boom");}),/boom/);assert.equal(p.report().cpu.bad.count,1);p.dispose();});
test("LOD selection uses thresholds and hysteresis",()=>{const s=new LodStreamer({levels:["near","mid","far"],load:async()=>({})});assert.equal(s.desiredLevel(5,[10,30]),0);assert.equal(s.desiredLevel(20,[10,30]),1);assert.equal(s.desiredLevel(11,[10,30],1),1);s.dispose();});
test("LOD scheduler bounds concurrency and caches ready resources",async()=>{let active=0,max=0,calls=0;const s=new LodStreamer({levels:["low","high"],maxConcurrent:1,load:async({key})=>{calls++;active++;max=Math.max(max,active);await new Promise(r=>setTimeout(r,3));active--;return {key};}});const [a,b]=await Promise.all([s.request("a",0),s.request("b",1)]);assert.equal(max,1);assert.deepEqual(a,{key:"a"});assert.deepEqual(b,{key:"b"});await s.request("a",0);assert.equal(calls,2);s.dispose();});
test("LOD release disposes resident resource",async()=>{let disposed=0;const s=new LodStreamer({levels:["low","high"],load:async()=>({id:1}),dispose:()=>disposed++});await s.request("x",0);assert.equal(s.release("x"),true);assert.equal(disposed,1);s.dispose();});
test("LOD rejects stale work after superseding a key",async()=>{let resolveOld;const s=new LodStreamer({levels:["low","high"],load:({level})=>level==="low"?new Promise(r=>resolveOld=r):Promise.resolve({level})});const old=s.request("same",0);const fresh=s.request("same",1);await Promise.resolve();await Promise.resolve();resolveOld({level:"low"});await assert.rejects(old);assert.deepEqual(await fresh,{level:"high"});s.dispose();});
