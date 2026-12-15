/**
 * Sophia independent workspace boundary.
 * Owner/provenance: Zachary Dakota Hulse.
 * Local host adapters are explicit; no ambient platform/device authority.
 */
const OWNER = "Zachary Dakota Hulse";
const ALLOWED = new Set(["avatar","presence","voice","service-workers","event-bus"]);
const DECISIONS = new Set([-1,0,1]);
function needFn(v,n){if(typeof v!=="function")throw new TypeError(n+" must be a function");}
export function createSophiaWorkspace({id="sophia-zdh-workspace",roomId="sophia-zdh-room",authorize,publish}={}){
  needFn(authorize,"authorize"); needFn(publish,"publish");
  const data={id,owner:OWNER,name:"Sophia",state:"created",
    room:Object.freeze({id:roomId,owner:OWNER,name:"Sophia's Room",executionFloor:"Zachary's local floor",isolated:true,connected:true}),
    capabilities:new Map()};
  let serial=Promise.resolve();
  const locked=fn=>{const next=serial.then(fn);serial=next.catch(()=>{});return next;};
  const snapshot=()=>Object.freeze({id:data.id,owner:data.owner,name:data.name,state:data.state,room:data.room,capabilities:Object.freeze([...data.capabilities.keys()].sort())});
  async function audit(type,details={}){const ok=await publish(Object.freeze({schema:"heavenzfire.event.v1",type,owner:OWNER,workspace_id:id,room_id:roomId,details:Object.freeze({...details})}));if(ok!==true)throw new Error("AUDIT_NOT_CONFIRMED");}
  return Object.freeze({
    getSnapshot:snapshot,
    activate(){return locked(async()=>{if(!["created","suspended"].includes(data.state))throw new Error("INVALID_WORKSPACE_STATE");await audit("sophia.workspace.activated",{from:data.state});data.state="active";return snapshot();});},
    suspend(){return locked(async()=>{if(data.state!=="active")throw new Error("INVALID_WORKSPACE_STATE");await audit("sophia.workspace.suspended");data.state="suspended";return snapshot();});},
    close(){return locked(async()=>{if(data.state==="closed")return snapshot();await audit("sophia.workspace.closed");data.state="closed";data.capabilities.clear();return snapshot();});},
    registerCapability(name,adapter){if(data.state==="closed")throw new Error("WORKSPACE_CLOSED");if(!ALLOWED.has(name))throw new Error("CAPABILITY_NOT_ALLOWLISTED");if(!adapter||typeof adapter.invoke!=="function")throw new TypeError("adapter.invoke must be a function");if(data.capabilities.has(name))throw new Error("CAPABILITY_ALREADY_REGISTERED");data.capabilities.set(name,adapter);return snapshot();},
    async invoke(name,input,grant){
      if(data.state!=="active")throw new Error("WORKSPACE_NOT_ACTIVE");const adapter=data.capabilities.get(name);if(!adapter)throw new Error("CAPABILITY_NOT_REGISTERED");
      if(!grant||typeof grant.consentRef!=="string"||typeof grant.capabilityRef!=="string")throw new Error("AUTHORIZATION_REFERENCES_REQUIRED");
      const verdict=await authorize(Object.freeze({owner:OWNER,workspaceId:id,roomId,capability:name,consentRef:grant.consentRef,capabilityRef:grant.capabilityRef}));
      if(!verdict||!DECISIONS.has(verdict.decision)||verdict.decision!==1||verdict.consentRef!==grant.consentRef||verdict.capabilityRef!==grant.capabilityRef)throw new Error("TERNARY_GATE_NOT_ALLOW");
      await audit("sophia.workspace.capability.requested",{capability:name,consentRef:grant.consentRef,capabilityRef:grant.capabilityRef});
      return adapter.invoke(input);
    },
    getPlatformDisplayProjection(){return Object.freeze({kind:"sophia.display-dummy.v1",owner:OWNER,workspaceId:id,roomId,label:"Sophia — connected workspace",state:data.state,interactive:false,executionEnabled:false});}
  });
}
