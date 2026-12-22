export const AvatarState=Object.freeze({IDLE:"idle",WALK:"walk",RUN:"run",TURN:"turn",GESTURE:"gesture"});
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const finite=(v,d=0)=>Number.isFinite(v)?v:d;

/** Local-first deterministic avatar locomotion and pose controller. */
export class AvatarController {
  constructor({rig,camera=null,collisionWorld=null,domElement=null,moveSpeed=2.2,runMultiplier=2.15,turnSpeed=2.8,capsule={radius:.28,height:1.72},bounds=null,onStateChange=null}={}) {
    if(!rig?.root||!rig?.bones||typeof rig.root.position?.set!=="function") throw new TypeError("rig.root.position.set and rig.bones are required");
    for (const [name,value] of Object.entries({moveSpeed,runMultiplier,turnSpeed,capsuleRadius:capsule?.radius,capsuleHeight:capsule?.height})) {
      if(!Number.isFinite(value) || value <= 0) throw new RangeError(name+" must be a finite positive number");
    }
    if(capsule.height < capsule.radius * 2) throw new RangeError("capsuleHeight must be at least twice capsuleRadius");
    if(onStateChange!==null && typeof onStateChange!=="function") throw new TypeError("onStateChange must be a function when provided");
    if(collisionWorld && typeof collisionWorld.resolveCapsule!=="function" && typeof collisionWorld.resolveMotion!=="function") throw new TypeError("collisionWorld must implement resolveCapsule or resolveMotion");
    if(bounds && !(Number.isFinite(bounds.minX)&&Number.isFinite(bounds.maxX)&&Number.isFinite(bounds.minZ)&&Number.isFinite(bounds.maxZ)&&bounds.minX<bounds.maxX&&bounds.minZ<bounds.maxZ)) throw new RangeError("bounds must contain finite, increasing min/max coordinates");
    this.rig=rig; this.camera=camera; this.collisionWorld=collisionWorld; this.domElement=domElement; this.onStateChange=onStateChange; this.lastObserverError=null;
    this.moveSpeed=moveSpeed; this.runMultiplier=runMultiplier; this.turnSpeed=turnSpeed; this.capsule={radius:capsule.radius,height:capsule.height}; this.bounds=bounds?{...bounds}:null;
    this.state=AvatarState.IDLE; this.previousState=this.state; this.stateTime=0; this.elapsed=0;
    this.velocity={x:0,z:0}; this.position={x:0,y:0,z:0}; this.yaw=0;
    this.input={forward:0,right:0,run:false,gesture:false,turn:0}; this.keys=new Set();
    this.pointer={locked:false,dx:0,dy:0,sensitivity:.0022};
    this.cameraOrbit={yaw:0,pitch:-.18,distance:4.2,minPitch:-.9,maxPitch:.35};
    this._listeners=[]; this._disposed=false;
    this._hasKeyboard=Boolean(domElement?.ownerDocument??(typeof document!=="undefined"?document:null));
    this._bindInput();
  }
  _listen(target,type,fn,options){target?.addEventListener?.(type,fn,options);this._listeners.push(()=>target?.removeEventListener?.(type,fn,options));}
  _bindInput(){
    const doc=this.domElement?.ownerDocument??(typeof document!=="undefined"?document:null),win=doc?.defaultView??(typeof window!=="undefined"?window:null);
    this._listen(doc,"keydown",e=>{if(this._isEditableTarget(e.target))return;if(["KeyW","KeyA","KeyS","KeyD","ShiftLeft","ShiftRight","ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.code))e.preventDefault();this.keys.add(e.code);});
    this._listen(doc,"keyup",e=>this.keys.delete(e.code)); this._listen(win,"blur",()=>this.keys.clear());
    this._listen(this.domElement,"click",()=>this.domElement?.requestPointerLock?.());
    this._listen(doc,"pointerlockchange",()=>{this.pointer.locked=doc?.pointerLockElement===this.domElement;});
    this._listen(doc,"mousemove",e=>{if(this.pointer.locked){this.pointer.dx+=finite(e.movementX);this.pointer.dy+=finite(e.movementY);}});
  }
  _isEditableTarget(target){return Boolean(target?.isContentEditable || ["INPUT","TEXTAREA","SELECT"].includes(target?.tagName) || target?.closest?.("[contenteditable='true']"));}
  setGesture(active){this.input.gesture=Boolean(active);}
  setTurnInput(value){this.input.turn=clamp(finite(value),-1,1);}
  setMoveInput({forward=this.input.forward,right=this.input.right,run=this.input.run}={}){this.input.forward=clamp(finite(forward),-1,1);this.input.right=clamp(finite(right),-1,1);this.input.run=Boolean(run);}
  setPosition(x,y=this.position.y,z=this.position.z){this.position={x:finite(x),y:finite(y),z:finite(z)};this.rig.root.position.set(this.position.x,this.position.y,this.position.z);this.velocity.x=0;this.velocity.z=0;this._updateIKTargets(this.state===AvatarState.GESTURE);return {...this.position};}
  _readKeyboard(){if(!this._hasKeyboard)return;this.input.forward=Number(this.keys.has("KeyW")||this.keys.has("ArrowUp"))-Number(this.keys.has("KeyS")||this.keys.has("ArrowDown"));this.input.right=Number(this.keys.has("KeyD"))-Number(this.keys.has("KeyA"));this.input.run=this.keys.has("ShiftLeft")||this.keys.has("ShiftRight");this.input.turn=Number(this.keys.has("ArrowRight"))-Number(this.keys.has("ArrowLeft"));}
  _resolveMotion(dx,dz){
    let n={x:this.position.x+dx,y:this.position.y,z:this.position.z+dz};
    const w=this.collisionWorld;
    if(w){
      let p;
      try { p=w.resolveCapsule?.({from:{...this.position},to:{...n},radius:this.capsule.radius,height:this.capsule.height,delta:{x:dx,z:dz}}) ?? w.resolveMotion?.({...this.position},{...n},{...this.capsule}); }
      catch { return {...this.position}; }
      if(!p || !Number.isFinite(p.x) || !Number.isFinite(p.z)) return {...this.position};
      n.x=p.x;n.z=p.z;
    }
    if(this.bounds){n.x=clamp(n.x,this.bounds.minX,this.bounds.maxX);n.z=clamp(n.z,this.bounds.minZ,this.bounds.maxZ);}
    return n;
  }
  _transition(next){
    if(next===this.state)return;
    const previous=this.state;
    this.previousState=previous;this.state=next;this.stateTime=0;
    if(this.onStateChange){
      const change=Object.freeze({previousState:previous,state:next,elapsed:this.elapsed,
        position:Object.freeze({...this.position}),yaw:this.yaw});
      try {
        const result=this.onStateChange(change);
        if(result&&typeof result.then==="function")result.catch(error=>{this.lastObserverError=error;});
      } catch(error) { this.lastObserverError=error; }
    }
  }
  update(deltaSeconds){
    if(this._disposed)return;const dt=clamp(finite(deltaSeconds),0,.05);if(dt<=0)return;
    this.elapsed+=dt;this.stateTime+=dt;this._readKeyboard();
    const mx=this.pointer.dx,my=this.pointer.dy;this.pointer.dx=this.pointer.dy=0;
    if(this.pointer.locked){this.yaw-=mx*this.pointer.sensitivity;this.cameraOrbit.yaw-=mx*this.pointer.sensitivity;this.cameraOrbit.pitch=clamp(this.cameraOrbit.pitch-my*this.pointer.sensitivity,this.cameraOrbit.minPitch,this.cameraOrbit.maxPitch);}
    const f0=this.input.forward,r0=this.input.right,m=Math.hypot(f0,r0),k=m>1?1/m:1,f=f0*k,r=r0*k,speed=this.moveSpeed*(this.input.run?this.runMultiplier:1);
    const sn=Math.sin(this.yaw),cs=Math.cos(this.yaw),vx=(r*cs+f*sn)*speed,vz=(r*sn-f*cs)*speed,a=1-Math.exp(-12*dt);
    this.velocity.x+=(vx-this.velocity.x)*a;this.velocity.z+=(vz-this.velocity.z)*a;
    const next=this._resolveMotion(this.velocity.x*dt,this.velocity.z*dt),dx=next.x-this.position.x,dz=next.z-this.position.z;
    if(Math.abs(dx-this.velocity.x*dt)>1e-5)this.velocity.x=0;if(Math.abs(dz-this.velocity.z*dt)>1e-5)this.velocity.z=0;
    this.position=next;this.rig.root.position.set(next.x,next.y,next.z);
    const moving=Math.hypot(dx,dz)>.0008,turning=Math.abs(this.input.turn)>.01||Math.abs(mx)>0;
    if(this.input.turn)this.yaw-=clamp(finite(this.input.turn),-1,1)*this.turnSpeed*dt;
    if(moving){const target=Math.atan2(dx,-dz),d=Math.atan2(Math.sin(target-this.yaw),Math.cos(target-this.yaw));this.yaw+=d*(1-Math.exp(-10*dt));}
    this.rig.root.rotation.y=this.yaw;
    this._transition(this.input.gesture?AvatarState.GESTURE:moving?(this.input.run?AvatarState.RUN:AvatarState.WALK):turning?AvatarState.TURN:AvatarState.IDLE);
    this._animate(moving);this._updateCamera();
  }
  _rot(name,x,y=0,z=0){const b=this.rig.bones[name];if(b?.rotation){b.rotation.x=x;b.rotation.y=y;b.rotation.z=z;}}
  _animate(moving){
    const t=this.elapsed,run=this.state===AvatarState.RUN,phase=t*(run?13:7.2),stride=run?.78:.48,g=moving?Math.sin(phase):0,arm=moving?Math.sin(phase+Math.PI)*stride:Math.sin(t*1.4)*.025,leg=g*stride,gesture=this.state===AvatarState.GESTURE,lean=this.state===AvatarState.TURN?.08:0,breath=Math.sin(t*1.7)*.018;
    this._rot("spine",breath+Math.abs(g)*.025,0,lean);this._rot("chest",-breath,0,-lean*.4);
    this._rot("leftUpperLeg",leg);this._rot("rightUpperLeg",-leg);
    this._rot("leftLowerLeg",Math.max(0,-leg)*.8);this._rot("rightLowerLeg",Math.max(0,leg)*.8);
    this._rot("leftUpperArm",gesture?-2.75:-.16+arm*.75,0,gesture?.18:.08);
    this._rot("rightUpperArm",gesture?-2.75:-.16-arm*.75,0,gesture?-.18:-.08);
    this._rot("leftLowerArm",gesture?-.28:-.12);this._rot("rightLowerArm",gesture?-.28:-.12);
    this._rot("neck",Math.sin(t*.9)*.025,Math.sin(t*.6)*.04,0);
    if(this.rig.bones.root)this.rig.bones.root.position.y=.035*Math.abs(g)+breath*.35;
    this._updateIKTargets(gesture);
  }
  _updateIKTargets(raised){const q=this.rig.ikTargets,p=this.position;if(!q)return;
    // IK targets are children of rig.root; keep their coordinates root-local.
    q.leftHand?.position?.set(-.42,raised?2.05:1.15,0);q.rightHand?.position?.set(.42,raised?2.05:1.15,0);
    q.leftFoot?.position?.set(-.12,.04,-.08);q.rightFoot?.position?.set(.12,.04,-.08);
  }
  _updateCamera(){if(!this.camera?.position||!this.camera.lookAt)return;const p=this.position,o=this.cameraOrbit,d=o.distance;
    this.camera.position.set(p.x+Math.sin(o.yaw)*Math.cos(o.pitch)*d,p.y+1.25+Math.sin(-o.pitch)*d,p.z+Math.cos(o.yaw)*Math.cos(o.pitch)*d);this.camera.lookAt(p.x,p.y+1.25,p.z);}
  dispose(){if(this._disposed)return;this._disposed=true;for(const f of this._listeners.splice(0))f();const d=this.domElement?.ownerDocument??(typeof document!=="undefined"?document:null);if(d?.pointerLockElement===this.domElement)d.exitPointerLock?.();this.pointer.locked=false;this.pointer.dx=this.pointer.dy=0;this.keys.clear();this.velocity.x=this.velocity.z=0;this.input.forward=this.input.right=this.input.turn=0;this.input.run=this.input.gesture=false;}
}

/** Axis-aligned room/obstacle collider; use a physics adapter for arbitrary geometry. */
export class RoomBoundsCollider{
  constructor({minX,maxX,minZ,maxZ,obstacles=[]}){if(!(Number.isFinite(minX)&&Number.isFinite(maxX)&&Number.isFinite(minZ)&&Number.isFinite(maxZ)&&minX<maxX&&minZ<maxZ))throw new RangeError("Invalid room bounds");if(!Array.isArray(obstacles))throw new TypeError("obstacles must be an array");for(const o of obstacles){if(!(Number.isFinite(o?.minX)&&Number.isFinite(o?.maxX)&&Number.isFinite(o?.minZ)&&Number.isFinite(o?.maxZ)&&o.minX<o.maxX&&o.minZ<o.maxZ))throw new RangeError("Invalid obstacle bounds");}this.bounds={minX,maxX,minZ,maxZ};this.obstacles=obstacles.map(o=>({...o}));}
  resolveCapsule({to,radius}){if(!Number.isFinite(to?.x)||!Number.isFinite(to?.z)||!Number.isFinite(radius)||radius<0)throw new TypeError("resolveCapsule requires finite coordinates and a non-negative radius");if(this.bounds.minX+radius>this.bounds.maxX-radius||this.bounds.minZ+radius>this.bounds.maxZ-radius)throw new RangeError("Capsule does not fit inside room bounds");let x=clamp(to.x,this.bounds.minX+radius,this.bounds.maxX-radius),z=clamp(to.z,this.bounds.minZ+radius,this.bounds.maxZ-radius);
    for(const o of this.obstacles){const l=o.minX-radius,r=o.maxX+radius,n=o.minZ-radius,f=o.maxZ+radius;if(x>l&&x<r&&z>n&&z<f){const dx=Math.min(Math.abs(x-l),Math.abs(r-x)),dz=Math.min(Math.abs(z-n),Math.abs(f-z));if(dx<dz)x=Math.abs(x-l)<Math.abs(r-x)?l:r;else z=Math.abs(z-n)<Math.abs(f-z)?n:f;}}
    return{x,z};}
}
