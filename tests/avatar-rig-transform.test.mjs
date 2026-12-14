import test from "node:test";
import assert from "node:assert/strict";
import { AvatarController, RoomBoundsCollider } from "../src/avatar/avatar-controller.mjs";

const node=()=>({position:{x:0,y:0,z:0,set(x,y,z){this.x=x;this.y=y;this.z=z;}},rotation:{x:0,y:0,z:0}});
const makeRig=()=>({
  root:node(),
  bones:Object.fromEntries(["root","spine","chest","neck","leftUpperLeg","rightUpperLeg","leftLowerLeg","rightLowerLeg","leftUpperArm","rightUpperArm","leftLowerArm","rightLowerArm"].map(n=>[n,node()])),
  ikTargets:Object.fromEntries(["leftHand","rightHand","leftFoot","rightFoot"].map(n=>[n,{position:node().position}]))
});

test("IK targets remain root-local after translating the avatar",()=>{
  const rig=makeRig(),controller=new AvatarController({rig});
  controller.setPosition(12,3,-8);
  controller.setGesture(true);
  controller.update(1/60);
  assert.deepEqual(
    {x:rig.ikTargets.leftHand.position.x,y:rig.ikTargets.leftHand.position.y,z:rig.ikTargets.leftHand.position.z},
    {x:-.42,y:2.05,z:0}
  );
  assert.deepEqual(
    {x:rig.ikTargets.rightFoot.position.x,y:rig.ikTargets.rightFoot.position.y,z:rig.ikTargets.rightFoot.position.z},
    {x:.12,y:.04,z:-.08}
  );
  controller.dispose();
});

test("setPosition sanitizes coordinates, resets stale velocity and refreshes local targets",()=>{
  const rig=makeRig(),controller=new AvatarController({rig});
  controller.velocity.x=4;controller.velocity.z=-3;
  const position=controller.setPosition(NaN,Infinity,-4);
  assert.deepEqual(position,{x:0,y:0,z:-4});
  assert.deepEqual({x:rig.root.position.x,y:rig.root.position.y,z:rig.root.position.z},{x:0,y:0,z:-4});
  assert.deepEqual(controller.velocity,{x:0,z:0});
  assert.equal(rig.ikTargets.leftHand.position.x,-.42);
  controller.dispose();
});

test("rejects capsules taller than their diameter constraint and impossible room fits",()=>{
  assert.throws(()=>new AvatarController({rig:makeRig(),capsule:{radius:1,height:1.5}}),/twice/);
  const room=new RoomBoundsCollider({minX:0,maxX:2,minZ:0,maxZ:2});
  assert.throws(()=>room.resolveCapsule({to:{x:1,z:1},radius:1.1}),/does not fit/);
});

test("room collider snapshots obstacle coordinates against external mutation",()=>{
  const obstacle={minX:0,maxX:1,minZ:0,maxZ:1};
  const room=new RoomBoundsCollider({minX:-2,maxX:2,minZ:-2,maxZ:2,obstacles:[obstacle]});
  obstacle.minX=100;
  assert.deepEqual(room.obstacles[0],{minX:0,maxX:1,minZ:0,maxZ:1});
});

test("state observer emits immutable local transition snapshots without owning event envelopes",()=>{
  const seen=[],rig=makeRig();
  const controller=new AvatarController({rig,onStateChange:change=>seen.push(change)});
  controller.setPosition(4,0,9);
  controller.setMoveInput({forward:1});
  controller.update(1/30);
  assert.equal(seen.length,1);
  assert.equal(seen[0].previousState,"idle");
  assert.equal(seen[0].state,"walk");
  assert.equal(Number.isFinite(seen[0].position.x),true);
  assert.equal(seen[0].position.y,0);
  assert.ok(seen[0].position.z<9);
  assert.equal(Object.isFrozen(seen[0]),true);
  assert.equal(Object.isFrozen(seen[0].position),true);
  assert.throws(()=>{seen[0].position.x=100;},TypeError);
  controller.dispose();
});

test("observer faults do not interrupt avatar locomotion",()=>{
  const controller=new AvatarController({rig:makeRig(),onStateChange:()=>{throw new Error("ledger adapter unavailable");}});
  controller.setMoveInput({forward:1});
  assert.doesNotThrow(()=>controller.update(1/30));
  assert.equal(controller.state,"walk");
  assert.match(controller.lastObserverError.message,/ledger adapter unavailable/);
  controller.dispose();
});

import { AVATAR_STATE_EVENT_TYPE, registerAvatarEventContract, validateAvatarStatePayload } from "../src/avatar/event-contract.mjs";

test("avatar state payload validates and registers with the shared event contract registry",()=>{
  const payload={previousState:"idle",state:"walk",elapsed:1.25,position:{x:1,y:0,z:-2},yaw:.4};
  assert.deepEqual(validateAvatarStatePayload(payload),[]);
  let registration;
  const registry={register(type,validator){registration={type,validator};return this;}};
  assert.equal(registerAvatarEventContract(registry),registry);
  assert.equal(registration.type,AVATAR_STATE_EVENT_TYPE);
  assert.deepEqual(registration.validator(payload),[]);
});

test("avatar state payload rejects unknown fields, invalid states and non-finite values",()=>{
  assert.ok(validateAvatarStatePayload({previousState:"unknown",state:"walk",elapsed:Infinity,position:{x:0,y:NaN,z:0},yaw:NaN,secret:"x"}).length>=5);
  assert.throws(()=>registerAvatarEventContract({}),/registry/);
});
