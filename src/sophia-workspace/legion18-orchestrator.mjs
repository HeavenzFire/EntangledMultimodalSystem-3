/**
 * Legion 18 bounded 16-role service orchestrator.
 * All execution adapters are injected by Zachary's local host.
 * No shell, filesystem, network, platform, or Muse access is ambient.
 */
export const LEGION18_OWNER="Zachary Dakota Hulse";
export const WORKER_ROLES=Object.freeze([
 "intake","requirements","sibling-discovery","architecture","planning","implementation",
 "static-analysis","unit-regression-tests","integration-tests","security-review","privacy-review",
 "reliability-review","performance-review","independent-evidence","documentation","release-gate"
]);
const DECISIONS=new Set([-1,0,1]);
function fn(v,n){if(typeof v!=="function")throw new TypeError(n+" must be a function");}
function record(v,n){if(!v||typeof v!=="object"||Array.isArray(v))throw new TypeError(n+" must be a record");return Object.freeze(structuredClone(v));}
export function ternaryConsensus(verdicts,{quorum=2}={}){
 if(!Array.isArray(verdicts)||verdicts.length<3)throw new TypeError("at least three independent verdicts required");
 if(!Number.isInteger(quorum)||quorum<2||quorum>verdicts.length)throw new RangeError("invalid quorum");
 const seen=new Set(),items=verdicts.map(v=>{
  if(!v||typeof v.workerId!=="string"||!DECISIONS.has(v.decision)||typeof v.evidenceRef!=="string"||!v.evidenceRef)throw new TypeError("malformed verifier verdict");
  if(seen.has(v.workerId))throw new Error("DUPLICATE_VERIFIER");seen.add(v.workerId);
  return Object.freeze({workerId:v.workerId,decision:v.decision,evidenceRef:v.evidenceRef});
 }).sort((a,b)=>a.workerId.localeCompare(b.workerId));
 const denies=items.filter(v=>v.decision===-1).length,allows=items.filter(v=>v.decision===1).length;
 const decision=denies>0?-1:allows>=quorum?1:0;
 return Object.freeze({decision,label:decision===1?"ALLOW":decision===-1?"DENY":"ABSTAIN",quorum,allows,denies,abstentions:items.length-allows-denies,verdicts:Object.freeze(items)});
}
export function createLegion18Orchestrator({workers,copyAttempt,applyPatch,runTests,collectVerdicts,qualityGate,promote,recordEvidence,maxAttempts=2,branch}={}){
 if(!workers||typeof workers!=="object")throw new TypeError("workers map required");
 for(const role of WORKER_ROLES)fn(workers[role],`workers.${role}`);
 for(const [name,adapter] of Object.entries({copyAttempt,applyPatch,runTests,collectVerdicts,qualityGate,promote,recordEvidence}))fn(adapter,name);
 if(!Number.isInteger(maxAttempts)||maxAttempts<1||maxAttempts>5)throw new RangeError("maxAttempts must be within 1..5");
 if(typeof branch!=="string"||!branch.startsWith("feat/legion-18-"))throw new Error("BRANCH_SCOPE_REQUIRED");
 let busy=false;
 async function run(task){
  if(busy)throw new Error("ORCHESTRATOR_BUSY");busy=true;
  try{
   const input=record(task,"task");if(typeof input.id!=="string"||!input.id)throw new Error("TASK_ID_REQUIRED");
   const intake=await workers.intake({task:input,owner:LEGION18_OWNER,branch});
   await workers.requirements({task:input,intake});
   await workers["sibling-discovery"]({task:input,branch});
   await workers.architecture({task:input});
   await workers.planning({task:input});
   let lastFailure=null;
   for(let attempt=1;attempt<=maxAttempts;attempt++){
    const isolated=await copyAttempt({task:input,attempt,branch,isolated:true});
    if(!isolated||isolated.isolated!==true)throw new Error("ISOLATED_COPY_NOT_CONFIRMED");
    const patch=await workers.implementation({task:input,attempt,workspace:isolated});
    await applyPatch({workspace:isolated,patch,branch,attempt});
    const checks=await Promise.all([
      workers["static-analysis"]({task:input,workspace:isolated}),
      workers["unit-regression-tests"]({task:input,workspace:isolated}),
      workers["integration-tests"]({task:input,workspace:isolated}),
      workers["reliability-review"]({task:input,workspace:isolated}),
      workers["performance-review"]({task:input,workspace:isolated})
    ]);
    const tests=await runTests({task:input,workspace:isolated,checks,attempt});
    const verdicts=await collectVerdicts({task:input,workspace:isolated,checks,tests,roles:["security-review","privacy-review","independent-evidence"]});
    const consensus=ternaryConsensus(verdicts);
    const gate=await workers["release-gate"]({task:input,workspace:isolated,tests,consensus});
    const quality=await qualityGate({task:input,workspace:isolated,tests,consensus,gate,branch});
    await recordEvidence({taskId:input.id,attempt,branch,tests,consensus,quality});
    if(tests?.passed===true&&consensus.decision===1&&quality?.decision===1&&gate?.decision===1){
      const docs=await workers.documentation({task:input,workspace:isolated,tests,consensus});
      const result=await promote({task:input,workspace:isolated,patch,docs,branch,approvalRequired:true});
      return Object.freeze({owner:LEGION18_OWNER,branch,attempt,status:"ready-for-human-approval",consensus,tests,quality,result});
    }
    lastFailure={attempt,tests,consensus,quality,gate};
   }
   return Object.freeze({owner:LEGION18_OWNER,branch,status:"blocked",attempts:maxAttempts,lastFailure});
  }finally{busy=false;}
 }
 return Object.freeze({owner:LEGION18_OWNER,branch,workerCount:WORKER_ROLES.length,roles:WORKER_ROLES,run});
}
