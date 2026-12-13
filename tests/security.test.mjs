import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AuditLedger, EgressPolicy, installFetchGuard, MediaGuardian, EncryptedLocalVault, encryptBytes, decryptBytes, auditObservedResources } from "../src/security/index.mjs";

test("default deny, exact origin and method", () => {
 const p = new EgressPolicy(); assert.equal(p.decide("https://example.com/a").allowed, false);
 p.allow({origin:"https://example.com",methods:["GET"],reason:"test fixture"});
 assert.equal(p.decide("https://example.com/a").allowed,true); assert.equal(p.decide("https://example.com.evil.test/a").allowed,false);
 assert.equal(p.decide("https://example.com/a","POST").allowed,false); assert.equal(p.decide("http://example.com/a").allowed,false);
});
test("fetch guard blocks before transport and restores", async () => {
 let calls=0; const target={fetch:async()=>{calls++;return "ok";}};
 const p=new EgressPolicy({allow:[{origin:"https://safe.test",methods:["GET"],reason:"test"}]}); const restore=installFetchGuard({policy:p,target});
 await assert.rejects(target.fetch("https://evil.test/x"),{code:"HF_EGRESS_DENIED"}); assert.equal(calls,0);
 assert.equal(await target.fetch("https://safe.test/x"),"ok"); assert.equal(calls,1); restore();
 assert.equal(await target.fetch("https://evil.test/x"),"ok");
});
test("audit entries form a verifiable hash chain", async () => {
 const dir=await mkdtemp(join(tmpdir(),"hf-audit-")),path=join(dir,"audit.jsonl");
 try { const ledger=new AuditLedger(path),p=new EgressPolicy({audit:ledger}); p.decide("https://unknown.test/pixel","POST"); p.decide("https://unknown.test/again");
 const lines=(await readFile(path,"utf8")).trim().split("\n").map(JSON.parse);
 assert.equal(lines.length,2); assert.equal(lines[0].previous,"0".repeat(64)); assert.equal(lines[1].previous,lines[0].digest); assert.ok(lines.every(x=>!x.allowed));
 } finally { await rm(dir,{recursive:true,force:true}); }
});
test("media guardian explicitly requests and verifies track shutdown", async () => {
 const tracks=["video","audio"].map(kind=>({kind,readyState:"live",stop(){this.readyState="ended";},addEventListener(){}}));
 let constraints; const g=new MediaGuardian({mediaDevices:{async getUserMedia(c){constraints=c;return {getTracks:()=>tracks};}}});
 await g.start({audio:true,video:true}); assert.deepEqual(constraints,{audio:true,video:true}); assert.equal(g.state,"active");
 assert.deepEqual(await g.disconnect(),{stopped:2,verified:true}); assert.equal(g.activeTracks,0); assert.equal(g.state,"stopped");
});
test("media permission denial is surfaced", async () => {
 const g=new MediaGuardian({mediaDevices:{getUserMedia:async()=>{const e=new Error("denied");e.name="NotAllowedError";throw e;}}});
 await assert.rejects(g.start({video:true}),{name:"NotAllowedError"}); assert.equal(g.state,"denied"); assert.equal(g.activeTracks,0);
});
test("AES-256-GCM rejects tampering and wrong passphrase", async () => {
 const plain=Buffer.from("private local payload"),encrypted=await encryptBytes(plain,"correct horse battery staple");
 assert.equal((await decryptBytes(encrypted,"correct horse battery staple")).toString(),plain.toString());
 const altered=Buffer.from(encrypted);altered[altered.length-1]^=1;
 await assert.rejects(decryptBytes(altered,"correct horse battery staple"));await assert.rejects(decryptBytes(encrypted,"wrong passphrase"));
});
test("vault stores encrypted JSON locally", async () => {
 const dir=await mkdtemp(join(tmpdir(),"hf-vault-")),path=join(dir,"vault.bin");
 try { const v=new EncryptedLocalVault(path),meta=await v.write({room:"sophia",recording:false},"long local-only passphrase");
 assert.equal(meta.algorithm,"AES-256-GCM");assert.deepEqual(await v.read("long local-only passphrase"),{room:"sophia",recording:false});
 assert.equal((await readFile(path)).includes(Buffer.from("sophia")),false);
 } finally { await rm(dir,{recursive:true,force:true}); }
});
test("resource audit reports every observed undeclared origin", () => {
 const p = new EgressPolicy({allow:[{origin:"https://room.local",methods:["GET"],reason:"self-hosted room"}]});
 const result = auditObservedResources({policy:p,performanceRef:{getEntriesByType:()=>[
  {name:"https://room.local/assets/room.js",initiatorType:"script"},
  {name:"https://tracker.invalid/pixel",initiatorType:"img"}
 ]}});
 assert.equal(result.inspected,2); assert.equal(result.undeclared.length,1);
 assert.equal(result.undeclared[0].origin,"https://tracker.invalid");
});
test("fetch guard disables automatic redirects to prevent allowlist escape", async () => {
 let received; const target={fetch:async (_url,init)=>{received=init;return "ok";}};
 const p=new EgressPolicy({allow:[{origin:"https://safe.test",methods:["GET"],reason:"test"}]});
 const restore=installFetchGuard({policy:p,target}); await target.fetch("https://safe.test/start",{redirect:"follow"});
 assert.equal(received.redirect,"manual"); restore();
});
test("URL credentials cannot borrow an allowlisted origin", () => {
 const p=new EgressPolicy({allow:[{origin:"https://safe.test",methods:["GET"],reason:"test"}]});
 assert.equal(p.decide("https://attacker@safe.test/private").allowed,false);
});
test("late camera permission grant after disconnect is immediately stopped", async () => {
 let resolveGrant; const tracks=[{readyState:"live",stop(){this.readyState="ended";},addEventListener(){}}];
 const g=new MediaGuardian({mediaDevices:{getUserMedia:()=>new Promise(resolve=>{resolveGrant=resolve;})}});
 const pending=g.start({video:true});
 assert.deepEqual(await g.disconnect(),{stopped:0,verified:true,cancelledRequest:true});
 resolveGrant({getTracks:()=>tracks}); await assert.rejects(pending,{name:"AbortError"});
 assert.equal(tracks[0].readyState,"ended"); assert.equal(g.state,"stopped");
});
test("media fails closed and stops acquired tracks if audit sink fails", async () => {
 const tracks=[{readyState:"live",stop(){this.readyState="ended";},addEventListener(){}}];
 const g=new MediaGuardian({mediaDevices:{getUserMedia:async()=>({getTracks:()=>tracks})},onAudit:event=>{if(event.state==="active")throw new Error("audit disk unavailable");}});
 await assert.rejects(g.start({video:true}),/security audit sink failed/);
 assert.equal(tracks[0].readyState,"ended"); assert.equal(g.activeTracks,0);
 assert.equal(g.state,"error"); assert.equal(g.auditFailures,1); assert.equal(g.auditHealthy,true);
});

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]