// Dependency-free runtime validation for the canonical heavenzfire.event.v1 envelope.
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const HASH = /^[a-f0-9]{64}$/;
const TYPE = /^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*){1,5}$/;
const TOP = new Set(["schema","event_id","stream_id","sequence","logical_clock","occurred_at","session_id","producer","type","aggregate","correlation_id","causation_id","trace","classification","consent_refs","capability_refs","payload","evidence_refs","previous_hash","event_hash"]);
const isObject = v => v !== null && typeof v === "object" && !Array.isArray(v);
const fail = (path, message) => ({ path, message });
function exactKeys(value, allowed, path, errors) {
  for (const key of Object.keys(value)) if (!allowed.has(key)) errors.push(fail(path + "." + key, "unknown property"));
}
function string(value, path, errors, min=1, max=256) {
  if (typeof value !== "string" || value.length < min || value.length > max) errors.push(fail(path, `must be a string of length ${min}..${max}`));
}
function integer(value, path, errors, min=0) {
  if (!Number.isSafeInteger(value) || value < min) errors.push(fail(path, `must be a safe integer >= ${min}`));
}
export function validateEventEnvelope(event) {
  const errors=[];
  if (!isObject(event)) return [fail("$","must be an object")];
  exactKeys(event, TOP, "$", errors);
  for (const key of ["schema","event_id","stream_id","sequence","logical_clock","session_id","producer","type","aggregate","correlation_id","classification","payload"]) {
    if (!(key in event)) errors.push(fail("$."+key,"required property missing"));
  }
  if (event.schema !== "heavenzfire.event.v1") errors.push(fail("$.schema","must equal heavenzfire.event.v1"));
  for (const key of ["event_id","session_id","correlation_id"]) if (key in event && (typeof event[key] !== "string" || !UUID.test(event[key]))) errors.push(fail("$."+key,"must be a UUID"));
  if ("causation_id" in event && (typeof event.causation_id !== "string" || !UUID.test(event.causation_id))) errors.push(fail("$.causation_id","must be a UUID"));
  if ("stream_id" in event) string(event.stream_id,"$.stream_id",errors,1,128);
  if ("sequence" in event) integer(event.sequence,"$.sequence",errors,1);
  if ("type" in event && (typeof event.type !== "string" || event.type.length>160 || !TYPE.test(event.type))) errors.push(fail("$.type","must be a bounded dotted event type"));
  if ("occurred_at" in event && (typeof event.occurred_at !== "string" || Number.isNaN(Date.parse(event.occurred_at)))) errors.push(fail("$.occurred_at","must be an ISO-compatible date-time"));
  if ("logical_clock" in event) {
    const v=event.logical_clock;
    if (!isObject(v)) errors.push(fail("$.logical_clock","must be an object"));
    else {
      exactKeys(v,new Set(["node_id","counter"]),"$.logical_clock",errors);
      string(v.node_id,"$.logical_clock.node_id",errors,1,128); integer(v.counter,"$.logical_clock.counter",errors,1);
    }
  }
  if ("producer" in event) {
    const v=event.producer;
    if (!isObject(v)) errors.push(fail("$.producer","must be an object"));
    else {
      exactKeys(v,new Set(["component_id","instance_id","version","principal_id"]),"$.producer",errors);
      string(v.component_id,"$.producer.component_id",errors,1,128);
      string(v.instance_id,"$.producer.instance_id",errors,1,128);
      string(v.version,"$.producer.version",errors,1,64);
      if ("principal_id" in v) string(v.principal_id,"$.producer.principal_id",errors,1,256);
    }
  }
  if ("aggregate" in event) {
    const v=event.aggregate;
    if (!isObject(v)) errors.push(fail("$.aggregate","must be an object"));
    else {
      exactKeys(v,new Set(["type","id","revision"]),"$.aggregate",errors);
      string(v.type,"$.aggregate.type",errors,1,96); string(v.id,"$.aggregate.id",errors,1,256); integer(v.revision,"$.aggregate.revision",errors,0);
    }
  }
  if ("trace" in event) {
    const v=event.trace;
    if (!isObject(v)) errors.push(fail("$.trace","must be an object"));
    else {
      exactKeys(v,new Set(["trace_id","span_id","parent_span_id"]),"$.trace",errors);
      string(v.trace_id,"$.trace.trace_id",errors,16,64);
      for (const k of ["span_id","parent_span_id"]) if (k in v) string(v[k],"$.trace."+k,errors,8,32);
    }
  }
  if ("classification" in event && !["public","internal","private","restricted"].includes(event.classification)) errors.push(fail("$.classification","unsupported classification"));
  for (const key of ["consent_refs","capability_refs"]) if (key in event) {
    const a=event[key];
    if (!Array.isArray(a) || a.length>32 || a.some(x=>typeof x!=="string" || x.length>256) || new Set(a).size!==a.length) errors.push(fail("$."+key,"must be a unique array of at most 32 bounded strings"));
  }
  if ("payload" in event && (!isObject(event.payload) || Object.keys(event.payload).length>128)) errors.push(fail("$.payload","must be an object with at most 128 properties"));
  if ("evidence_refs" in event) {
    const a=event.evidence_refs;
    if (!Array.isArray(a) || a.length>64) errors.push(fail("$.evidence_refs","must be an array of at most 64 items"));
    else a.forEach((v,i)=>{
      const p="$.evidence_refs["+i+"]";
      if (!isObject(v)) { errors.push(fail(p,"must be an object")); return; }
      exactKeys(v,new Set(["sha256","media_type","byte_length","locator"]),p,errors);
      if (typeof v.sha256!=="string" || !HASH.test(v.sha256)) errors.push(fail(p+".sha256","must be a lowercase SHA-256 digest"));
      string(v.media_type,p+".media_type",errors,1,128);
      if ("byte_length" in v) integer(v.byte_length,p+".byte_length",errors,0);
      if ("locator" in v) string(v.locator,p+".locator",errors,1,512);
    });
  }
  for (const key of ["previous_hash","event_hash"]) if (key in event && (typeof event[key]!=="string" || !HASH.test(event[key]))) errors.push(fail("$."+key,"must be a lowercase SHA-256 digest"));
  return errors;
}
export class ContractError extends Error {
  constructor(code,message,details=[]) { super(message); this.name="ContractError"; this.code=code; this.details=details; }
}
export class EventContractRegistry {
  #contracts=new Map();
  register(type, validator=()=>[]) {
    if (typeof type!=="string" || !TYPE.test(type)) throw new ContractError("INVALID_EVENT_TYPE","Invalid dotted event type");
    if (this.#contracts.has(type)) throw new ContractError("DUPLICATE_CONTRACT","Event contract already registered: "+type);
    if (typeof validator!=="function") throw new ContractError("INVALID_VALIDATOR","Validator must be a function");
    this.#contracts.set(type,validator);
    return this;
  }
  has(type) { return this.#contracts.has(type); }
  types() { return Object.freeze([...this.#contracts.keys()].sort()); }
  validate(event) {
    const errors=validateEventEnvelope(event);
    if (errors.length) throw new ContractError("INVALID_ENVELOPE","Event envelope failed validation",errors);
    const validator=this.#contracts.get(event.type);
    if (!validator) throw new ContractError("UNREGISTERED_EVENT","No contract registered for "+event.type);
    const custom=validator(event.payload,event);
    if (!Array.isArray(custom)) throw new ContractError("INVALID_VALIDATOR_RESULT","Event validator must return an array of errors");
    if (custom.length) throw new ContractError("INVALID_PAYLOAD","Event payload failed contract validation",custom);
    return true;
  }
}
