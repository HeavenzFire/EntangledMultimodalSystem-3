import test from "node:test";
import assert from "node:assert/strict";
import { EventContractRegistry, ContractError } from "../src/events/contracts.mjs";
import { EventBus, EventBusError } from "../src/events/event-bus.mjs";
const makeEvent=(overrides={})=>({
  schema:"heavenzfire.event.v1",event_id:"123e4567-e89b-42d3-a456-426614174000",
  stream_id:"session-1",sequence:1,logical_clock:{node_id:"node-a",counter:1},
  session_id:"123e4567-e89b-42d3-a456-426614174001",
  producer:{component_id:"room",instance_id:"room-1",version:"1.0.0",principal_id:"host-room"},
  type:"room.started",aggregate:{type:"session",id:"session-1",revision:0},
  correlation_id:"123e4567-e89b-42d3-a456-426614174002",
  classification:"internal",payload:{mode:"local"},...overrides
});
function setup() {
  const records=[],registry=new EventContractRegistry().register("room.started",p=>typeof p.mode==="string"?[]:[{path:"mode",message:"required string"}]);
  const bus=new EventBus({store:{append:async e=>records.push(e)},registry,authorizeProducer:async(principal,producer)=>principal==="host-room"&&producer.principal_id===principal});
  return {bus,records,registry};
}
test("registry validates envelope and event-specific payload",()=>{
  const {registry}=setup(); assert.equal(registry.validate(makeEvent()),true);
  assert.throws(()=>registry.validate(makeEvent({type:"unknown.event"})),{code:"UNREGISTERED_EVENT"});
  assert.throws(()=>registry.validate(makeEvent({payload:{}})),{code:"INVALID_PAYLOAD"});
  assert.throws(()=>registry.validate(makeEvent({sequence:0})),{code:"INVALID_ENVELOPE"});
});
test("publish durably appends before ordered immutable delivery",async()=>{
  const {bus,records}=setup(),seen=[]; bus.subscribe("room.started",async e=>seen.push(e.sequence));
  const result=await bus.publish(makeEvent(),{principal:"host-room"});
  assert.equal(records.length,1); assert.deepEqual(seen,[1]); assert.equal(result.accepted,true);
  assert.equal(Object.isFrozen(result.event.payload),true);
});
test("producer authorization fails closed and writes nothing",async()=>{
  const {bus,records}=setup();
  await assert.rejects(()=>bus.publish(makeEvent(),{principal:"spoofed"}),{code:"PRODUCER_DENIED"});
  assert.equal(records.length,0);
});
test("duplicate IDs, sequence gaps and clock regressions are rejected",async()=>{
  const {bus}=setup(); await bus.publish(makeEvent(),{principal:"host-room"});
  await assert.rejects(()=>bus.publish(makeEvent({sequence:2}),{principal:"host-room"}),{code:"DUPLICATE_EVENT"});
  await assert.rejects(()=>bus.publish(makeEvent({event_id:"123e4567-e89b-42d3-a456-426614174003",sequence:3}),{principal:"host-room"}),{code:"SEQUENCE_CONFLICT"});
  await assert.rejects(()=>bus.publish(makeEvent({event_id:"123e4567-e89b-42d3-a456-426614174004",sequence:2}),{principal:"host-room"}),{code:"CLOCK_REGRESSION"});
});
test("subscriber failures are reported without rolling back accepted event",async()=>{
  const {bus,records}=setup(); bus.subscribe("room.started",()=>{throw new Error("consumer fault")});
  const result=await bus.publish(makeEvent(),{principal:"host-room"});
  assert.equal(records.length,1); assert.equal(result.failures.length,1); assert.equal(result.accepted,true);
});
test("publishes serialize concurrent callers and close drains then rejects",async()=>{
  const {bus,records}=setup();
  const second=makeEvent({event_id:"123e4567-e89b-42d3-a456-426614174003",sequence:2,logical_clock:{node_id:"node-a",counter:2}});
  await Promise.all([bus.publish(makeEvent(),{principal:"host-room"}),bus.publish(second,{principal:"host-room"})]);
  assert.deepEqual(records.map(e=>e.sequence),[1,2]); await bus.close();
  await assert.rejects(()=>bus.publish(makeEvent({event_id:"123e4567-e89b-42d3-a456-426614174004"}),{principal:"host-room"}),{code:"BUS_CLOSED"});
});
test("duplicate contract registration is rejected",()=>{
  const r=new EventContractRegistry().register("room.started");
  assert.throws(()=>r.register("room.started"),{code:"DUPLICATE_CONTRACT"});
});

test("subscriber may await a causally nested publish without deadlocking",async()=>{
  const {bus,records}=setup(); let nested=false;
  bus.subscribe("room.started",async e=>{
    if(e.sequence===1&&!nested){
      nested=true;
      const child=makeEvent({event_id:"123e4567-e89b-42d3-a456-426614174003",sequence:2,logical_clock:{node_id:"node-a",counter:2},payload:{mode:"nested"}});
      await bus.publish(child,{principal:"host-room"});
    }
  });
  const result=await bus.publish(makeEvent(),{principal:"host-room"});
  assert.equal(result.accepted,true);
  assert.deepEqual(records.map(e=>e.sequence),[1,2]);
});
