'use strict';
const EPS = 1e-8;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const vec = (x=0,y=0,z=0) => ({x,y,z});
const add = (a,b) => vec(a.x+b.x,a.y+b.y,a.z+b.z);
const sub = (a,b) => vec(a.x-b.x,a.y-b.y,a.z-b.z);
const mul = (a,s) => vec(a.x*s,a.y*s,a.z*s);
const dot = (a,b) => a.x*b.x+a.y*b.y+a.z*b.z;
const len = a => Math.sqrt(dot(a,a));
const norm = a => len(a)>EPS ? mul(a,1/len(a)) : vec();
const finite = a => a && Number.isFinite(a.x)&&Number.isFinite(a.y)&&Number.isFinite(a.z);
const copy = a => vec(a.x,a.y,a.z);
const axes = ['x','y','z'];
function vector(v,n) { if(!finite(v)) throw new TypeError(n+' must be a finite vector'); }
function positive(v,n,zero=false) { if(!Number.isFinite(v)||(zero?v<0:v<=0)) throw new RangeError(n+' must be '+(zero?'non-negative':'positive')+' and finite'); }

class RigidBody {
  constructor({id,position=vec(),halfExtents=vec(.5,.5,.5),velocity=vec(),mass=1,restitution=.05,friction=.65,isStatic=false,isKinematic=false,grabbable=false,collisionGroup=1,collisionMask=0xffffffff}={}) {
    if(typeof id!=='string'||!id) throw new TypeError('RigidBody requires a stable string id');
    vector(position,'position'); vector(halfExtents,'halfExtents'); vector(velocity,'velocity');
    for(const k of axes) positive(halfExtents[k],'halfExtents.'+k);
    positive(mass,'mass');
    if(!Number.isFinite(restitution)||restitution<0||restitution>1) throw new RangeError('restitution must be in [0,1]');
    if(!Number.isFinite(friction)||friction<0||friction>1) throw new RangeError('friction must be in [0,1]');
    Object.assign(this,{id,position:copy(position),previousPosition:copy(position),halfExtents:copy(halfExtents),velocity:copy(velocity),force:vec(),mass,
      inverseMass:isStatic||isKinematic?0:1/mass,restitution,friction,isStatic:!!isStatic,isKinematic:!!isKinematic,grabbable:!!grabbable,
      collisionGroup:collisionGroup>>>0,collisionMask:collisionMask>>>0,sleeping:false});
  }
  applyForce(f) { vector(f,'force'); if(this.inverseMass) this.force=add(this.force,f); }
  boundsAt(p=this.position) { return {min:sub(p,this.halfExtents),max:add(p,this.halfExtents)}; }
}
const GravityMode=Object.freeze({UNIFORM:'uniform',ZERO_G:'zero-g',RADIAL:'radial',CUSTOM:'custom'});
class GravityField {
  constructor({mode=GravityMode.UNIFORM,vector:field=vec(0,-9.81,0),center=vec(),strength=9.81,minimumRadius=.25}={}) { this.set({mode,vector:field,center,strength,minimumRadius}); }
  set({mode=this.mode,vector:field=this.vector||vec(0,-9.81,0),center=this.center||vec(),strength=this.strength??9.81,minimumRadius=this.minimumRadius??.25}) {
    if(!Object.values(GravityMode).includes(mode)) throw new RangeError('Unknown gravity mode: '+mode);
    vector(field,'gravity vector'); vector(center,'gravity center'); positive(strength,'strength',true); positive(minimumRadius,'minimumRadius');
    Object.assign(this,{mode,vector:copy(field),center:copy(center),strength,minimumRadius});
  }
  sample(p) {
    if(this.mode===GravityMode.ZERO_G) return vec();
    if(this.mode===GravityMode.CUSTOM) return copy(this.vector);
    if(this.mode===GravityMode.UNIFORM) return copy(this.vector);
    return mul(norm(sub(this.center,p)),this.strength);
  }
}
function overlap(a,b) {
  const A=a.boundsAt(),B=b.boundsAt(),d=axes.map(k=>Math.min(A.max[k]-B.min[k],B.max[k]-A.min[k]));
  if(d.some(x=>x<=0)) return null;
  let i=0; for(let j=1;j<3;j++) if(d[j]<d[i]) i=j;
  const normal=vec(); normal[axes[i]]=a.position[axes[i]]<b.position[axes[i]]?1:-1;
  return {normal,depth:d[i],axis:axes[i]};
}
class PhysicsWorld {
  constructor({gravity=new GravityField(),fixedTimeStep=1/120,maxSubSteps=8,solverIterations=6,maxLinearSpeed=80}={}) {
    positive(fixedTimeStep,'fixedTimeStep'); positive(maxSubSteps,'maxSubSteps'); positive(solverIterations,'solverIterations'); positive(maxLinearSpeed,'maxLinearSpeed');
    Object.assign(this,{gravity,fixedTimeStep,maxSubSteps,solverIterations,maxLinearSpeed,accumulator:0,droppedTime:0,simulationTime:0});
    this.bodies=new Map(); this.contacts=[];
  }
  addBody(b) { if(!(b instanceof RigidBody)) throw new TypeError('body must be RigidBody'); if(this.bodies.has(b.id)) throw new Error('Duplicate body id: '+b.id); this.bodies.set(b.id,b); return b; }
  removeBody(id) { return this.bodies.delete(id); }
  getBody(id) { return this.bodies.get(id)||null; }
  step(frameDelta) {
    positive(frameDelta,'frameDelta',true);
    const accepted=Math.min(frameDelta,this.fixedTimeStep*this.maxSubSteps);
    this.droppedTime+=frameDelta-accepted; this.accumulator+=accepted;
    let steps=0;
    while(this.accumulator+EPS>=this.fixedTimeStep&&steps<this.maxSubSteps) { this.#tick(this.fixedTimeStep); this.accumulator-=this.fixedTimeStep; steps++; }
    return {steps,alpha:this.accumulator/this.fixedTimeStep,droppedTime:this.droppedTime,contacts:this.contacts.length};
  }
  #tick(dt) {
    const bodies=[...this.bodies.values()].sort((a,b)=>a.id.localeCompare(b.id));
    for(const b of bodies) {
      b.previousPosition=copy(b.position);
      if(!b.inverseMass||b.sleeping) { b.force=vec(); continue; }
      const acceleration=add(this.gravity.sample(b.position),mul(b.force,b.inverseMass));
      b.velocity=add(b.velocity,mul(acceleration,dt));
      const speed=len(b.velocity); if(speed>this.maxLinearSpeed) b.velocity=mul(b.velocity,this.maxLinearSpeed/speed);
      b.force=vec(); b.position=add(b.position,mul(b.velocity,dt));
    }
    this.contacts=[];
    for(let iteration=0;iteration<this.solverIterations;iteration++) {
      for(const [a,b] of this.#pairs(bodies)) {
        if(!(a.collisionMask&b.collisionGroup)||!(b.collisionMask&a.collisionGroup)||(!a.inverseMass&&!b.inverseMass)) continue;
        const hit=overlap(a,b); if(!hit) continue;
        if(iteration===0) this.contacts.push({a:a.id,b:b.id,normal:copy(hit.normal),depth:hit.depth});
        const sum=a.inverseMass+b.inverseMass;
        const correction=Math.max(hit.depth-1e-5,0)*.82/sum;
        if(a.inverseMass) a.position=sub(a.position,mul(hit.normal,correction*a.inverseMass));
        if(b.inverseMass) b.position=add(b.position,mul(hit.normal,correction*b.inverseMass));
        const relative=dot(sub(b.velocity,a.velocity),hit.normal);
        if(relative<0) {
          const impulseMagnitude=-(1+Math.min(a.restitution,b.restitution))*relative/sum;
          const impulse=mul(hit.normal,impulseMagnitude);
          if(a.inverseMass) a.velocity=sub(a.velocity,mul(impulse,a.inverseMass));
          if(b.inverseMass) b.velocity=add(b.velocity,mul(impulse,b.inverseMass));
          const rv=sub(b.velocity,a.velocity),tangent=norm(sub(rv,mul(hit.normal,dot(rv,hit.normal))));
          if(len(tangent)>EPS) {
            const jt=-dot(rv,tangent)/sum,mu=Math.sqrt(a.friction*b.friction);
            const fi=mul(tangent,clamp(jt,-impulseMagnitude*mu,impulseMagnitude*mu));
            if(a.inverseMass) a.velocity=sub(a.velocity,mul(fi,a.inverseMass));
            if(b.inverseMass) b.velocity=add(b.velocity,mul(fi,b.inverseMass));
          }
        }
      }
    }
    this.simulationTime+=dt;
  }
  #pairs(bodies) {
    const s=bodies.slice().sort((a,b)=>(a.position.x-a.halfExtents.x)-(b.position.x-b.halfExtents.x)||a.id.localeCompare(b.id)),pairs=[];
    for(let i=0;i<s.length;i++) {
      const a=s[i],max=a.position.x+a.halfExtents.x;
      for(let j=i+1;j<s.length;j++) {
        const b=s[j]; if(b.position.x-b.halfExtents.x>=max) break;
        const A=a.boundsAt(),B=b.boundsAt();
        if(A.min.y<B.max.y&&A.max.y>B.min.y&&A.min.z<B.max.z&&A.max.z>B.min.z) pairs.push(a.id<b.id?[a,b]:[b,a]);
      }
    }
    return pairs.sort((p,q)=>p[0].id.localeCompare(q[0].id)||p[1].id.localeCompare(q[1].id));
  }
  snapshot() { return {time:this.simulationTime,gravity:this.gravity.mode,bodies:[...this.bodies.values()].sort((a,b)=>a.id.localeCompare(b.id)).map(b=>({id:b.id,position:copy(b.position),velocity:copy(b.velocity),sleeping:b.sleeping})),contacts:this.contacts.map(c=>({...c,normal:copy(c.normal)}))}; }
}
class GrabController {
  constructor(world,{stiffness=900,damping=55,maxForce=2500,breakDistance=2.5}={}) {
    if(!(world instanceof PhysicsWorld)) throw new TypeError('GrabController requires PhysicsWorld');
    positive(stiffness,'stiffness'); positive(damping,'damping',true); positive(maxForce,'maxForce'); positive(breakDistance,'breakDistance');
    Object.assign(this,{world,stiffness,damping,maxForce,breakDistance,grab:null});
  }
  begin(bodyId,target) {
    vector(target,'target'); const body=this.world.getBody(bodyId);
    if(!body||!body.grabbable||!body.inverseMass) return {ok:false,reason:'not-grabbable'};
    this.release(); this.grab={bodyId,target:copy(target),offset:sub(body.position,target)}; return {ok:true,bodyId};
  }
  moveTarget(target) { vector(target,'target'); if(!this.grab) return false; this.grab.target=copy(target); return true; }
  update() {
    if(!this.grab) return {active:false};
    const b=this.world.getBody(this.grab.bodyId);
    if(!b||!b.inverseMass) { this.grab=null; return {active:false,reason:'body-unavailable'}; }
    const error=sub(add(this.grab.target,this.grab.offset),b.position),distance=len(error);
    if(distance>this.breakDistance) { const bodyId=this.grab.bodyId; this.grab=null; return {active:false,reason:'break-distance',bodyId}; }
    const force=sub(mul(error,this.stiffness),mul(b.velocity,this.damping)),magnitude=len(force);
    b.applyForce(magnitude>this.maxForce?mul(force,this.maxForce/magnitude):force);
    return {active:true,bodyId:b.id,error:distance,force:Math.min(magnitude,this.maxForce)};
  }
  release() { const old=this.grab; this.grab=null; return old?old.bodyId:null; }
}
class HingedDoor {
  constructor({id,angle=0,minAngle=-Math.PI/2,maxAngle=Math.PI/2,angularVelocity=0,inertia=1,damping=4,motorStrength=0,motorTarget=null}={}) {
    if(!id) throw new TypeError('Door requires id');
    for(const [k,v] of Object.entries({angle,minAngle,maxAngle,angularVelocity,damping,motorStrength})) if(!Number.isFinite(v)) throw new TypeError(k+' must be finite');
    positive(inertia,'inertia'); positive(damping,'damping',true); positive(motorStrength,'motorStrength',true);
    if(minAngle>=maxAngle) throw new RangeError('minAngle must be less than maxAngle');
    Object.assign(this,{id,angle:clamp(angle,minAngle,maxAngle),minAngle,maxAngle,angularVelocity,inertia,damping,motorStrength,motorTarget,state:'closed'}); this.updateState();
  }
  applyTorque(torque) { if(!Number.isFinite(torque)) throw new TypeError('torque must be finite'); this.angularVelocity+=torque/this.inertia; }
  setMotor(target,strength=this.motorStrength) { if(!Number.isFinite(target)) throw new TypeError('motor target must be finite'); positive(strength,'motor strength',true); this.motorTarget=clamp(target,this.minAngle,this.maxAngle); this.motorStrength=strength; }
  step(dt) {
    positive(dt,'dt'); let torque=-this.damping*this.angularVelocity;
    if(this.motorTarget!==null) torque+=clamp((this.motorTarget-this.angle)*this.motorStrength,-this.motorStrength,this.motorStrength);
    this.angularVelocity+=torque/this.inertia*dt; const next=this.angle+this.angularVelocity*dt;
    if(next<=this.minAngle) { this.angle=this.minAngle; this.angularVelocity=Math.max(0,this.angularVelocity); }
    else if(next>=this.maxAngle) { this.angle=this.maxAngle; this.angularVelocity=Math.min(0,this.angularVelocity); }
    else this.angle=next;
    this.updateState(); return {angle:this.angle,angularVelocity:this.angularVelocity,state:this.state};
  }
  updateState() { const a=Math.abs(this.angle); this.state=a<.035&&Math.abs(this.angularVelocity)<.08?'closed':a>.035&&Math.abs(this.angularVelocity)<.08?'open':'moving'; }
}
module.exports={RigidBody,PhysicsWorld,GravityField,GravityMode,GrabController,HingedDoor,math:{vec,add,sub,mul,dot,len,norm,overlap}};
