import test from "node:test";
import assert from "node:assert/strict";
import { AvatarController, RoomBoundsCollider } from "../src/avatar/avatar-controller.mjs";

const node = () => ({
  position: { x: 0, y: 0, z: 0, set(x, y, z) { this.x=x; this.y=y; this.z=z; } },
  rotation: { x: 0, y: 0, z: 0 }
});
const makeRig = () => ({
  root: node(),
  bones: Object.fromEntries(["root","spine","chest","neck","leftUpperLeg","rightUpperLeg","leftLowerLeg","rightLowerLeg","leftUpperArm","rightUpperArm","leftLowerArm","rightLowerArm"].map(n=>[n,node()])),
  ikTargets: Object.fromEntries(["leftHand","rightHand","leftFoot","rightFoot"].map(n=>[n,{position:node().position}]))
});

test("rejects non-finite or unsafe movement and capsule configuration", () => {
  assert.throws(() => new AvatarController({rig:makeRig(), moveSpeed:Infinity}), /moveSpeed/);
  assert.throws(() => new AvatarController({rig:makeRig(), runMultiplier:0}), /runMultiplier/);
  assert.throws(() => new AvatarController({rig:makeRig(), turnSpeed:NaN}), /turnSpeed/);
  assert.throws(() => new AvatarController({rig:makeRig(), capsule:{radius:1,height:1.5}}), /capsule/);
  assert.throws(() => new AvatarController({rig:makeRig(), bounds:{minX:2,maxX:1,minZ:-1,maxZ:1}}), /bounds/);
});

test("setPosition sanitizes non-finite coordinates before touching the rig", () => {
  const r=makeRig(), c=new AvatarController({rig:r});
  const p=c.setPosition(NaN,Infinity,-4);
  assert.deepEqual(p,{x:0,y:0,z:-4});
  assert.deepEqual({x:r.root.position.x,y:r.root.position.y,z:r.root.position.z},{x:0,y:0,z:-4});
  c.dispose();
});

test("IK targets stay local when the avatar root is translated", () => {
  const r=makeRig(), c=new AvatarController({rig:r});
  c.setPosition(12,3,-8);
  c.setGesture(true);
  c.update(1/60);
  assert.deepEqual(
    {x:r.ikTargets.leftHand.position.x,y:r.ikTargets.leftHand.position.y,z:r.ikTargets.leftHand.position.z},
    {x:-.42,y:2.05,z:0}
  );
  assert.deepEqual(
    {x:r.ikTargets.rightFoot.position.x,y:r.ikTargets.rightFoot.position.y,z:r.ikTargets.rightFoot.position.z},
    {x:.12,y:.04,z:-.08}
  );
  c.dispose();
});

test("keyboard controls ignore editable fields and remain usable from the document", () => {
  const listeners=new Map();
  const doc={
    pointerLockElement:null,
    addEventListener:(name,fn)=>listeners.set(name,fn),
    removeEventListener:(name)=>listeners.delete(name),
    defaultView:{addEventListener(){},removeEventListener(){}}
  };
  const canvas={ownerDocument:doc,addEventListener(){},removeEventListener(){},requestPointerLock(){}};
  const c=new AvatarController({rig:makeRig(),domElement:canvas});
  let prevented=0;
  listeners.get("keydown")({code:"KeyW",target:{tagName:"INPUT"},cancelable:true,preventDefault(){prevented++;}});
  assert.equal(c.keys.has("KeyW"),false);
  assert.equal(prevented,0);
  listeners.get("keydown")({code:"KeyW",target:{tagName:"BODY"},cancelable:true,preventDefault(){prevented++;}});
  assert.equal(c.keys.has("KeyW"),true);
  assert.equal(prevented,1);
  listeners.get("keyup")({code:"KeyW"});
  assert.equal(c.keys.has("KeyW"),false);
  c.dispose();
  assert.equal(listeners.size,0);
});

test("room collider rejects malformed obstacles, non-finite input and impossible capsule sizes", () => {
  assert.throws(()=>new RoomBoundsCollider({minX:0,maxX:2,minZ:0,maxZ:2,obstacles:[{minX:1,maxX:0,minZ:0,maxZ:1}]}),/obstacle/);
  const w=new RoomBoundsCollider({minX:0,maxX:2,minZ:0,maxZ:2});
  assert.throws(()=>w.resolveCapsule({to:{x:NaN,z:1},radius:.2}),/finite/);
  assert.throws(()=>w.resolveCapsule({to:{x:1,z:1},radius:1.1}),/fit inside/);
  assert.deepEqual(w.resolveCapsule({to:{x:10,z:1},radius:.2}),{x:1.8,z:1});
});

test("collider snapshots obstacle geometry instead of retaining caller-owned objects", () => {
  const obstacle={minX:0,maxX:1,minZ:0,maxZ:1};
  const w=new RoomBoundsCollider({minX:-2,maxX:2,minZ:-2,maxZ:2,obstacles:[obstacle]});
  obstacle.minX=100;
  assert.deepEqual(w.obstacles[0],{minX:0,maxX:1,minZ:0,maxZ:1});
});
