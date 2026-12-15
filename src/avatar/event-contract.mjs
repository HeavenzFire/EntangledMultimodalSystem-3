import { AvatarState } from "./avatar-controller.mjs";

export const AVATAR_STATE_EVENT_TYPE = "avatar.state_changed";
const STATES = new Set(Object.values(AvatarState));
const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);

/** Validate the minimal, non-sensitive payload emitted by AvatarController.onStateChange. */
export function validateAvatarStatePayload(payload) {
  const errors = [];
  if (!isRecord(payload)) return [{path:"$",message:"must be an object"}];
  const allowed = new Set(["previousState","state","elapsed","position","yaw"]);
  for (const key of Object.keys(payload)) if (!allowed.has(key)) errors.push({path:"$."+key,message:"unknown property"});
  for (const key of allowed) if (!(key in payload)) errors.push({path:"$."+key,message:"required property missing"});
  if (!STATES.has(payload.previousState)) errors.push({path:"$.previousState",message:"unsupported avatar state"});
  if (!STATES.has(payload.state)) errors.push({path:"$.state",message:"unsupported avatar state"});
  if (!Number.isFinite(payload.elapsed) || payload.elapsed < 0) errors.push({path:"$.elapsed",message:"must be finite and non-negative"});
  if (!Number.isFinite(payload.yaw)) errors.push({path:"$.yaw",message:"must be finite"});
  if (!isRecord(payload.position)) errors.push({path:"$.position",message:"must be an object"});
  else {
    for (const key of Object.keys(payload.position)) if (!["x","y","z"].includes(key)) errors.push({path:"$.position."+key,message:"unknown property"});
    for (const key of ["x","y","z"]) if (!Number.isFinite(payload.position[key])) errors.push({path:"$.position."+key,message:"must be finite"});
  }
  return errors;
}

/**
 * Register the avatar payload validator with the shared EventContractRegistry.
 * The host still creates the full heavenzfire.event.v1 envelope and authenticates
 * the producer before publishing through EventBus.
 */
export function registerAvatarEventContract(registry) {
  if (!registry || typeof registry.register !== "function") throw new TypeError("EventContractRegistry-compatible registry is required");
  registry.register(AVATAR_STATE_EVENT_TYPE, validateAvatarStatePayload);
  return registry;
}
