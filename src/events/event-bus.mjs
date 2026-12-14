import { AsyncLocalStorage } from "node:async_hooks";
import { EventContractRegistry } from "./contracts.mjs";
const freezeDeep = value => {
  if (value && typeof value==="object" && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value)) freezeDeep(child);
  }
  return value;
};
export class EventBusError extends Error {
  constructor(code,message) { super(message); this.name="EventBusError"; this.code=code; }
}
// Store must implement append(event). Producer authorization must bind producer IDs
// to an authenticated host principal; labels in the event are not authentication.
export class EventBus {
  #store; #authorize; #registry; #subscriptions=new Map(); #eventIds=new Set();
  #streams=new Map(); #clocks=new Map(); #tail=Promise.resolve(); #closed=false; #context=new AsyncLocalStorage();
  constructor({store,registry=new EventContractRegistry(),authorizeProducer}) {
    if (!store || typeof store.append!=="function") throw new TypeError("store.append(event) is required");
    if (typeof authorizeProducer!=="function") throw new TypeError("authorizeProducer(principal, producer) is required; default-deny");
    this.#store=store; this.#registry=registry; this.#authorize=authorizeProducer;
  }
  get registry() { return this.#registry; }
  subscribe(type, handler) {
    if (typeof type!=="string" || typeof handler!=="function") throw new TypeError("type and handler are required");
    if (!this.#registry.has(type)) throw new EventBusError("UNREGISTERED_EVENT","Register event contract before subscribing");
    const id=Symbol(type), bucket=this.#subscriptions.get(type)??new Map();
    bucket.set(id,handler); this.#subscriptions.set(type,bucket);
    return () => { bucket.delete(id); if (!bucket.size) this.#subscriptions.delete(type); };
  }
  publish(event,{principal}={}) {
    if (this.#context.getStore()===this) return this.#publishSerial(event,principal);
    const run=()=>this.#publishSerial(event,principal);
    const result=this.#tail.then(run);
    this.#tail=result.catch(()=>{});
    return result;
  }
  async #publishSerial(event,principal) {
    if (this.#closed) throw new EventBusError("BUS_CLOSED","Event bus is closed");
    this.#registry.validate(event);
    if (this.#eventIds.has(event.event_id)) throw new EventBusError("DUPLICATE_EVENT","Event ID has already been accepted");
    const authorized=await this.#authorize(principal,event.producer);
    if (authorized!==true) throw new EventBusError("PRODUCER_DENIED","Producer identity was not authorized");
    const stream=this.#streams.get(event.stream_id)??{sequence:0};
    if (event.sequence!==stream.sequence+1) throw new EventBusError("SEQUENCE_CONFLICT","Expected sequence "+(stream.sequence+1)+" for stream "+event.stream_id);
    const clockKey=event.logical_clock.node_id, lastClock=this.#clocks.get(clockKey)??0;
    if (event.logical_clock.counter<=lastClock) throw new EventBusError("CLOCK_REGRESSION","Logical clock must increase for node "+clockKey);
    const immutable=freezeDeep(structuredClone(event));
    await this.#store.append(immutable);
    this.#eventIds.add(event.event_id);
    this.#streams.set(event.stream_id,{sequence:event.sequence});
    this.#clocks.set(clockKey,event.logical_clock.counter);
    const failures=[];
    for (const [id,handler] of this.#subscriptions.get(event.type)??[]) {
      try { await this.#context.run(this,()=>handler(immutable)); }
      catch (error) { failures.push(Object.freeze({subscription:String(id),message:String(error?.message??error)})); }
    }
    return Object.freeze({accepted:true,event:immutable,delivered:(this.#subscriptions.get(event.type)?.size??0)-failures.length,failures:Object.freeze(failures)});
  }
  async drain() { await this.#tail; }
  async close() { await this.drain(); this.#closed=true; this.#subscriptions.clear(); }
}
