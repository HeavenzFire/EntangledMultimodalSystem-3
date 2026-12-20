'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const {RigidBody,PhysicsWorld,GravityField,GravityMode,GrabController,HingedDoor,math}=require('../src/physics');
test('gravity modes are explicit and switchable',()=>{
 const g=new GravityField(); assert.deepEqual(g.sample(math.vec()),math.vec(0,-9.81,0));
 g.set({mode:GravityMode.ZERO_G}); assert.deepEqual(g.sample(math.vec()),math.vec());
 g.set({mode:GravityMode.CUSTOM,vector:math.vec(1,2,3)}); assert.deepEqual(g.sample(math.vec()),math.vec(1,2,3));
 g.set({mode:GravityMode.RADIAL,center:math.vec(),strength:10}); assert.ok(Math.abs(g.sample(math.vec(0,4,0)).y+10)<1e-9);
 assert.throws(()=>g.set({mode:'unknown'}),/Unknown gravity/);
});
test('AABB contact solver separates bodies and preserves static geometry',()=>{
 const w=new PhysicsWorld({gravity:new GravityField({mode:GravityMode.ZERO_G})});
 const wall=w.addBody(new RigidBody({id:'wall',halfExtents:math.vec(.5,1,1),isStatic:true}));
 const box=w.addBody(new RigidBody({id:'box',position:math.vec(.75,0,0)})); w.step(1/60);
 assert.ok(box.position.x>.99); assert.deepEqual(wall.position,math.vec()); assert.equal(w.contacts.length,1);
});
test('fixed-step accumulator is reproducible and clamps resume spikes',()=>{
 const make=()=>{const w=new PhysicsWorld();w.addBody(new RigidBody({id:'b'}));return w;},a=make(),b=make();
 for(let i=0;i<60;i++){a.step(1/60);b.step(1/60);} assert.deepEqual(a.snapshot(),b.snapshot());
 const r=a.step(5); assert.ok(r.droppedTime>4.8); assert.equal(r.steps,8);
});
test('grab lifecycle bounds force, rejects static objects and releases cleanly',()=>{
 const w=new PhysicsWorld({gravity:new GravityField({mode:GravityMode.ZERO_G})});
 w.addBody(new RigidBody({id:'fixed',isStatic:true,grabbable:true}));
 const cube=w.addBody(new RigidBody({id:'cube',grabbable:true})),g=new GrabController(w,{maxForce:100});
 assert.deepEqual(g.begin('fixed',math.vec()),{ok:false,reason:'not-grabbable'});
 assert.equal(g.begin('cube',math.vec(1,0,0)).ok,true); assert.ok(g.update().force<=100);
 g.moveTarget(math.vec(2,0,0)); assert.equal(g.release(),'cube'); assert.equal(g.update().active,false); assert.deepEqual(cube.force,math.vec());
});
test('grab breaks on excessive reach',()=>{
 const w=new PhysicsWorld({gravity:new GravityField({mode:GravityMode.ZERO_G})});w.addBody(new RigidBody({id:'cube',grabbable:true}));
 const g=new GrabController(w,{breakDistance:1});g.begin('cube',math.vec());g.moveTarget(math.vec(3,0,0));
 assert.equal(g.update().reason,'break-distance');assert.equal(g.grab,null);
});
test('hinged door motor and hard stops remain bounded',()=>{
 const d=new HingedDoor({id:'door',minAngle:0,maxAngle:1.2,damping:2});d.applyTorque(20);
 for(let i=0;i<1000;i++)d.step(1/120);assert.ok(d.angle>=0&&d.angle<=1.2);
 d.setMotor(0,8);for(let i=0;i<2000;i++)d.step(1/120);assert.ok(d.angle>=0&&d.angle<=1.2);assert.ok(Number.isFinite(d.angularVelocity));
});
test('invalid dimensions, deltas and door limits fail closed',()=>{
 assert.throws(()=>new RigidBody({id:'bad',halfExtents:math.vec(1,0,1)}),/positive/);
 assert.throws(()=>new PhysicsWorld().step(NaN),/frameDelta/);
 assert.throws(()=>new HingedDoor({id:'bad',minAngle:2,maxAngle:1}),/minAngle/);
});
test('collision masks suppress filtered pairs',()=>{
 const w=new PhysicsWorld({gravity:new GravityField({mode:GravityMode.ZERO_G})});
 w.addBody(new RigidBody({id:'a',collisionGroup:1,collisionMask:1}));
 const b=w.addBody(new RigidBody({id:'b',position:math.vec(.5,0,0),collisionGroup:2,collisionMask:2}));
 w.step(1/120);assert.equal(w.contacts.length,0);assert.equal(b.position.x,.5);
});
