import test from "node:test";
import assert from "node:assert/strict";
import {ternaryConsensus,WORKER_ROLES,createLegion18Orchestrator} from "../src/sophia-workspace/legion18-orchestrator.mjs";
test("defines exactly sixteen bounded service roles",()=>{assert.equal(WORKER_ROLES.length,16);assert.equal(new Set(WORKER_ROLES).size,16);});
test("ternary consensus sorts deterministically and requires quorum",()=>{
 const v=[{workerId:"c",decision:1,evidenceRef:"e3"},{workerId:"a",decision:1,evidenceRef:"e1"},{workerId:"b",decision:0,evidenceRef:"e2"}];
 const r=ternaryConsensus(v);assert.equal(r.decision,1);assert.deepEqual(r.verdicts.map(x=>x.workerId),["a","b","c"]);
});
test("any DENY dominates ALLOW and ABSTAIN",()=>{assert.equal(ternaryConsensus([{workerId:"a",decision:1,evidenceRef:"1"},{workerId:"b",decision:-1,evidenceRef:"2"},{workerId:"c",decision:1,evidenceRef:"3"}]).decision,-1);});
test("insufficient ALLOW votes abstain; duplicate voters rejected",()=>{
 assert.equal(ternaryConsensus([{workerId:"a",decision:1,evidenceRef:"1"},{workerId:"b",decision:0,evidenceRef:"2"},{workerId:"c",decision:0,evidenceRef:"3"}]).decision,0);
 assert.throws(()=>ternaryConsensus([{workerId:"a",decision:1,evidenceRef:"1"},{workerId:"a",decision:1,evidenceRef:"2"},{workerId:"c",decision:1,evidenceRef:"3"}]),/DUPLICATE/);
});
test("orchestrator rejects any branch outside Legion 18 namespace",()=>{
 assert.throws(()=>createLegion18Orchestrator({workers:{},branch:"main"}),/BRANCH_SCOPE_REQUIRED/);
});
test("copy/test/repeat orchestration is bounded and only promotes after all gates",async()=>{
 const workers=Object.fromEntries(WORKER_ROLES.map(role=>[role,async()=>({decision:1,role})]));
 let copies=0,tests=0,promotions=0,evidence=0;
 const orchestrator=createLegion18Orchestrator({workers,branch:"feat/legion-18-sophia-independent-world-20261214",maxAttempts:2,
  copyAttempt:async()=>({isolated:true,id:++copies}),applyPatch:async()=>true,
  runTests:async()=>({passed:++tests>1}),collectVerdicts:async()=>[{workerId:"security",decision:1,evidenceRef:"s"},{workerId:"privacy",decision:1,evidenceRef:"p"},{workerId:"evidence",decision:1,evidenceRef:"e"}],
  qualityGate:async()=>({decision:1}),promote:async()=>{promotions++;return {staged:true};},recordEvidence:async()=>{evidence++;}});
 const r=await orchestrator.run({id:"legion18-test"});
 assert.equal(r.status,"ready-for-human-approval");assert.equal(r.attempt,2);assert.equal(copies,2);assert.equal(promotions,1);assert.equal(evidence,2);
});
test("failed quality gates exhaust retry budget without promotion",async()=>{
 const workers=Object.fromEntries(WORKER_ROLES.map(role=>[role,async()=>({decision:1})]));
 let promotions=0;
 const o=createLegion18Orchestrator({workers,branch:"feat/legion-18-sophia-independent-world-20261214",maxAttempts:1,
  copyAttempt:async()=>({isolated:true}),applyPatch:async()=>true,runTests:async()=>({passed:true}),
  collectVerdicts:async()=>[{workerId:"a",decision:0,evidenceRef:"a"},{workerId:"b",decision:0,evidenceRef:"b"},{workerId:"c",decision:0,evidenceRef:"c"}],
  qualityGate:async()=>({decision:0}),promote:async()=>{promotions++;},recordEvidence:async()=>true});
 const r=await o.run({id:"blocked"});assert.equal(r.status,"blocked");assert.equal(promotions,0);
});
