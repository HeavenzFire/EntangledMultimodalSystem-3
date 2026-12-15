/**
 * Sophia's Place — independent local-floor room lifecycle.
 * Platform projection is display-only and cannot dispatch work.
 */
export const SOPHIA_WORLD_OWNER="Zachary Dakota Hulse";
export const SOPHIA_WORLD_MAX_WORKERS=16;
const ROOM=Object.freeze({id:"sophia-place",name:"Sophia's Place",kind:"private-workspace",owner:SOPHIA_WORLD_OWNER,executionFloor:"Zachary's local floor",separate:true,connected:true,dimensions:Object.freeze({width:24,depth:24,height:8})});
function method(o,k,n){if(!o||typeof o[k]!=="function")throw new TypeError(n+"."+k+" must be a function");}
function frozenClone(v){if(!v||typeof v!=="object"||Array.isArray(v))throw new TypeError("task must be a record");return Object.freeze(structuredClone(v));}
export function createSophiaWorld({workspace,localFloor,workerAdapter,display,workerCount=16}={}){
  for(const m of ["activate","suspend","close","invoke","getPlatformDisplayProjection"])method(workspace,m,"workspace");
  method(localFloor,"mount","localFloor");method(localFloor,"unmount","localFloor");method(workerAdapter,"invoke","workerAdapter");
  if(display!==undefined)method(display,"render","display");
  if(!Number.isInteger(workerCount)||workerCount<1||workerCount>SOPHIA_WORLD_MAX_WORKERS)throw new RangeError("workerCount must be within 1..16");
  workspace.registerCapability("service-workers",{invoke:task=>workerAdapter.invoke(task)});
  let state="created",generation=0,mounted=false,lastTask=null;
  const room=Object.freeze({...ROOM});
  const snapshot=()=>Object.freeze({owner:SOPHIA_WORLD_OWNER,state,generation,room,workerCount,lastTask});
  async function enter(){
    if(!["created","suspended"].includes(state))throw new Error("WORLD_INVALID_STATE");
    await workspace.activate();
    try{if(await localFloor.mount(room)!==true)throw new Error("LOCAL_FLOOR_MOUNT_NOT_ACKNOWLEDGED");mounted=true;state="active";generation++;return snapshot();}
    catch(error){try{await localFloor.unmount(room);}catch{}try{await workspace.suspend();}catch{}throw error;}
  }
  async function runTask(task,grant){
    if(state!=="active"||!mounted)throw new Error("WORLD_NOT_ACTIVE");
    const safe=frozenClone(task),result=await workspace.invoke("service-workers",safe,grant);
    lastTask=Object.freeze({id:typeof safe.id==="string"?safe.id:null,completed:true});
    generation++;return Object.freeze({owner:SOPHIA_WORLD_OWNER,task:lastTask,result});
  }
  async function projectDisplay(){
    const base=workspace.getPlatformDisplayProjection();
    const projection=Object.freeze({kind:"sophia.world-display.v1",owner:SOPHIA_WORLD_OWNER,workspaceId:base.workspaceId,roomId:room.id,label:"Sophia — connected local world",state,generation,interactive:false,executionEnabled:false,displayOnly:true});
    if(display&&await display.render(projection)!==true)throw new Error("DISPLAY_PROJECTION_NOT_ACKNOWLEDGED");
    return projection;
  }
  async function leave(){if(state!=="active"||!mounted)throw new Error("WORLD_NOT_ACTIVE");if(await localFloor.unmount(room)!==true)throw new Error("LOCAL_FLOOR_UNMOUNT_NOT_ACKNOWLEDGED");mounted=false;await workspace.suspend();state="suspended";generation++;return snapshot();}
  async function close(){if(state==="closed")return snapshot();if(mounted){if(await localFloor.unmount(room)!==true)throw new Error("LOCAL_FLOOR_UNMOUNT_NOT_ACKNOWLEDGED");mounted=false;}await workspace.close();state="closed";generation++;return snapshot();}
  return Object.freeze({owner:SOPHIA_WORLD_OWNER,room,workerCount,snapshot,enter,leave,runTask,projectDisplay,close});
}
