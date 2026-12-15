import test from "node:test";
import assert from "node:assert/strict";
import { AvatarController, RoomBoundsCollider } from "../src/avatar/avatar-controller.mjs";

const node=()=>({position:{x:0,y:0,z:0,set(x,y,z){this.x=x;this.y=y;this.z=z;}},rotation:{x:0,y:0,z:0}});
const rig=()=>({root:node(),bones:{},ikTargets:{}});

test("constructor rejects malformed rig, movement tuning and collision adapters",()=>{
  assert.throws(()=>new AvatarController({rig:{root:{},bones:{}}}),/rig.root.position.set/);
  assert.throws(()=>new AvatarController({rig:rig(),moveSpeed:0}),/moveSpeed/);
  assert.throws(()=>new AvatarController({rig:rig(),capsule:{radius:-1,height:1}}),/capsuleRadius/);
  assert.throws(()=>new AvatarController({rig:rig(),collisionWorld:{}}),/collisionWorld/);
  assert.throws(()=>new AvatarController({rig:rig(),bounds:{minX:2,maxX:1,minZ:-1,maxZ:1}}),/bounds/);
});

test("setPosition uses sanitized coordinates and clears stale velocity",()=>{
  const r=rig(),c=new AvatarController({rig:r});
  c.velocity={x:4,z:-3}; c.setPosition(Number.NaN,Number.POSITIVE_INFINITY,4);
  assert.deepEqual(c.position,{x:0,y:0,z:4});
  assert.deepEqual(c.velocity,{x:0,z:0});
  assert.deepEqual(r.root.position,{x:0,y:0,z:4,set:r.root.position.set});
  c.dispose();
});

test("turn input is clamped and available through the public API",()=>{
  const c=new AvatarController({rig:rig(),turnSpeed:1});
  c.setTurnInput(99); c.update(0.05);
  assert.equal(c.input.turn,1); assert.ok(c.yaw<0);
  c.setTurnInput(Number.NaN); assert.equal(c.input.turn,0); c.dispose();
});

test("invalid or throwing collision adapters fail closed",()=>{
  for(const world of [
    {resolveCapsule:()=>({x:Number.NaN,z:0})},
    {resolveCapsule:()=>{throw new Error("collision fault");}}
  ]){
    const c=new AvatarController({rig:rig(),collisionWorld:world});
    c.setMoveInput({forward:1});
    for(let i=0;i<20;i++) c.update(1/60);
    assert.equal(c.position.x,0); assert.equal(c.position.z,0);
    assert.equal(c.velocity.x,0); assert.equal(c.velocity.z,0);
    c.dispose();
  }
});

test("room collider validates bounds, obstacles and runtime arguments",()=>{
  assert.throws(()=>new RoomBoundsCollider({minX:0,maxX:0,minZ:-1,maxZ:1}),/Invalid room bounds/);
  assert.throws(()=>new RoomBoundsCollider({minX:-1,maxX:1,minZ:-1,maxZ:1,obstacles:[{minX:1,maxX:0,minZ:0,maxZ:1}]}),/Invalid obstacle/);
  const w=new RoomBoundsCollider({minX:-2,maxX:2,minZ:-2,maxZ:2});
  assert.throws(()=>w.resolveCapsule({to:{x:0,z:0},radius:-1}),/non-negative radius/);
  assert.throws(()=>w.resolveCapsule({to:{x:Infinity,z:0},radius:.2}),/finite coordinates/);
});

test("keyboard controller ignores editable fields and accepts canvas key events",()=>{
  const handlers={};
  const doc={pointerLockElement:null,defaultView:{addEventListener(){},removeEventListener(){}},
    addEventListener(type,fn){handlers[type]=fn;},removeEventListener(){}};
  const element={ownerDocument:doc,addEventListener(){},removeEventListener(){}};
  const c=new AvatarController({rig:rig(),domElement:element});
  let prevented=0;
  handlers.keydown({code:"KeyW",target:{tagName:"INPUT"},preventDefault(){prevented++;}});
  assert.equal(c.keys.has("KeyW"),false); assert.equal(prevented,0);
  handlers.keydown({code:"KeyW",target:element,preventDefault(){prevented++;}});
  assert.equal(c.keys.has("KeyW"),true); assert.equal(prevented,1);
  c.dispose(); assert.equal(c.keys.size,0); assert.equal(c.pointer.locked,false);
});
