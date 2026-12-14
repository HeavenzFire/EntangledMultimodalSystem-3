/**
 * UF-08 Pose Protocol.
 *
 * Pure, dependency-free validation and event projection. This module never opens
 * sensors, stores frames, identifies people, infers emotion/intent, or transmits data.
 */
export const POSE_PROTOCOL_VERSION = "1.0.0";
export const POSE_EVENT_TYPE = "avatar.pose_observed";
export const POSE_CLASSIFICATION = "private";
export const MIN_LANDMARKS = 17;
export const MAX_LANDMARKS = 33;
export const DEFAULT_MAX_AGE_MS = 5_000;
export const DEFAULT_FUTURE_SKEW_MS = 250;

export class PoseProtocolError extends Error {
  constructor(code, message, path = "$") {
    super(message);
    this.name = "PoseProtocolError";
    this.code = code;
    this.path = path;
  }
}

const finite = value => typeof value === "number" && Number.isFinite(value);
const bounded = (value, min, max) => finite(value) && value >= min && value <= max;
const fail = (code, message, path) => { throw new PoseProtocolError(code, message, path); };

function validateConsent(consent) {
  if (!consent || consent.granted !== true) {
    fail("CONSENT_REQUIRED", "Explicit, affirmative consent is required.", "$.consent");
  }
  if (typeof consent.reference !== "string" || consent.reference.trim().length === 0 ||
      consent.reference.length > 256) {
    fail("CONSENT_REFERENCE_REQUIRED", "A bounded consent reference is required.", "$.consent.reference");
  }
  return consent.reference.trim();
}

/**
 * Accepts MediaPipe-style normalized image coordinates. Landmark indices are
 * stable MediaPipe Pose indices 0..32. At least 17 valid landmarks are required.
 */
export function normalizePoseObservation(input, {
  consent,
  nowMs = Date.now(),
  maxAgeMs = DEFAULT_MAX_AGE_MS,
  futureSkewMs = DEFAULT_FUTURE_SKEW_MS,
  minLandmarks = MIN_LANDMARKS,
  maxDepthMagnitude = 5
} = {}) {
  const consentRef = validateConsent(consent);
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    fail("INVALID_OBSERVATION", "Observation must be an object.", "$");
  }
  if (!finite(nowMs) || !finite(maxAgeMs) || maxAgeMs < 0 ||
      !finite(futureSkewMs) || futureSkewMs < 0) {
    fail("INVALID_CLOCK_POLICY", "Clock and age policy values must be finite and non-negative.", "$.observed_at_ms");
  }
  const observedAtMs = input.observedAtMs;
  if (!finite(observedAtMs) || observedAtMs <= 0) {
    fail("INVALID_TIMESTAMP", "observedAtMs must be a positive finite timestamp.", "$.observedAtMs");
  }
  if (observedAtMs > nowMs + futureSkewMs) {
    fail("FUTURE_OBSERVATION", "Observation timestamp exceeds the permitted future skew.", "$.observedAtMs");
  }
  if (nowMs - observedAtMs > maxAgeMs) {
    fail("STALE_OBSERVATION", "Observation is older than the permitted age.", "$.observedAtMs");
  }
  if (input.coordinateSpace !== "mediapipe_normalized_image") {
    fail("UNSUPPORTED_COORDINATE_SPACE", "Only mediapipe_normalized_image coordinates are accepted.", "$.coordinateSpace");
  }
  if (!Array.isArray(input.landmarks) ||
      input.landmarks.length < minLandmarks ||
      input.landmarks.length > MAX_LANDMARKS) {
    fail("INVALID_LANDMARK_COUNT", `Expected ${minLandmarks}..${MAX_LANDMARKS} landmarks.`, "$.landmarks");
  }
  if (!Number.isInteger(minLandmarks) || minLandmarks < 1 || minLandmarks > MAX_LANDMARKS) {
    fail("INVALID_LANDMARK_POLICY", "minLandmarks must be an integer from 1 to 33.", "$.minLandmarks");
  }
  const seen = new Set();
  const landmarks = input.landmarks.map((point, offset) => {
    const path = `$.landmarks[${offset}]`;
    if (!point || typeof point !== "object" || Array.isArray(point)) {
      fail("INVALID_LANDMARK", "Landmark must be an object.", path);
    }
    const allowed = new Set(["index", "x", "y", "z", "visibility", "presence"]);
    for (const key of Object.keys(point)) {
      if (!allowed.has(key)) fail("UNKNOWN_LANDMARK_FIELD", "Unknown landmark field.", path + "." + key);
    }
    if (!Number.isInteger(point.index) || point.index < 0 || point.index >= MAX_LANDMARKS) {
      fail("INVALID_LANDMARK_INDEX", "Landmark index must be an integer from 0 to 32.", path + ".index");
    }
    if (seen.has(point.index)) fail("DUPLICATE_LANDMARK_INDEX", "Landmark indices must be unique.", path + ".index");
    seen.add(point.index);
    if (!bounded(point.x, 0, 1) || !bounded(point.y, 0, 1)) {
      fail("INVALID_IMAGE_COORDINATE", "x and y must be finite normalized values in [0, 1].", path);
    }
    if (!bounded(point.z, -maxDepthMagnitude, maxDepthMagnitude)) {
      fail("INVALID_DEPTH_COORDINATE", "z is outside the configured finite depth range.", path + ".z");
    }
    for (const key of ["visibility", "presence"]) {
      if (key in point && !bounded(point[key], 0, 1)) {
        fail("INVALID_CONFIDENCE", key + " must be finite and in [0, 1].", path + "." + key);
      }
    }
    const clean = { index: point.index, x: point.x, y: point.y, z: point.z };
    if ("visibility" in point) clean.visibility = point.visibility;
    if ("presence" in point) clean.presence = point.presence;
    return Object.freeze(clean);
  });
  const confidenceValues = landmarks.flatMap(p =>
    [p.visibility, p.presence].filter(finite));
  const meanConfidence = confidenceValues.length
    ? confidenceValues.reduce((sum, value) => sum + value, 0) / confidenceValues.length
    : null;
  const quality = meanConfidence === null ? "unscored" :
    meanConfidence >= 0.5 ? "accepted" : "degraded";

  return Object.freeze({
    protocolVersion: POSE_PROTOCOL_VERSION,
    observedAtMs,
    coordinateSpace: "mediapipe_normalized_image",
    consentRef,
    landmarkCount: landmarks.length,
    landmarks: Object.freeze(landmarks),
    confidence: Object.freeze({ mean: meanConfidence, samples: confidenceValues.length }),
    quality
  });
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

/**
 * Projects a validated observation into the canonical event envelope.
 * Sequence, logical clock, producer identity and UUIDs are host-owned inputs.
 */
export function createPoseEvent(observation, envelope) {
  if (!observation || observation.protocolVersion !== POSE_PROTOCOL_VERSION ||
      !Array.isArray(observation.landmarks) || typeof observation.consentRef !== "string") {
    fail("UNVALIDATED_OBSERVATION", "A normalized UF-08 observation is required.", "$.observation");
  }
  // Revalidate at the event boundary: callers may deserialize or forge objects
  // between normalization and publication.
  const safeObservation = normalizePoseObservation({
    observedAtMs: observation.observedAtMs,
    coordinateSpace: observation.coordinateSpace,
    landmarks: observation.landmarks
  }, {
    consent: { granted: true, reference: observation.consentRef },
    nowMs: observation.observedAtMs,
    maxAgeMs: 0,
    futureSkewMs: 0
  });
  if (!envelope || typeof envelope !== "object" || Array.isArray(envelope)) {
    fail("ENVELOPE_REQUIRED", "The host must supply canonical event metadata.", "$.envelope");
  }
  const required = ["event_id", "stream_id", "sequence", "logical_clock",
    "session_id", "producer", "aggregate", "correlation_id"];
  for (const key of required) {
    if (!(key in envelope)) fail("ENVELOPE_FIELD_REQUIRED", "Host envelope field is missing.", "$.envelope." + key);
  }
  for (const key of ["event_id", "session_id", "correlation_id"]) {
    if (!UUID.test(envelope[key])) fail("INVALID_ENVELOPE_UUID", "Host envelope UUID is invalid.", "$.envelope." + key);
  }
  if (typeof envelope.stream_id !== "string" || !envelope.stream_id.trim() ||
      !Number.isSafeInteger(envelope.sequence) || envelope.sequence < 1 ||
      !envelope.logical_clock || typeof envelope.logical_clock.node_id !== "string" ||
      !envelope.logical_clock.node_id.trim() || !Number.isSafeInteger(envelope.logical_clock.counter) ||
      envelope.logical_clock.counter < 1 || !envelope.producer || !envelope.aggregate) {
    fail("INVALID_ENVELOPE_METADATA", "Host-supplied stream, clock, producer and aggregate metadata are invalid.", "$.envelope");
  }
  const safeEnvelope = { ...envelope };
  delete safeEnvelope.payload;
  delete safeEnvelope.type;
  delete safeEnvelope.classification;
  delete safeEnvelope.consent_refs;
  return Object.freeze({
    ...safeEnvelope,
    schema: "heavenzfire.event.v1",
    type: POSE_EVENT_TYPE,
    classification: POSE_CLASSIFICATION,
    consent_refs: Object.freeze([safeObservation.consentRef]),
    payload: Object.freeze({
      protocol_version: observation.protocolVersion,
      observed_at_ms: observation.observedAtMs,
      coordinate_space: observation.coordinateSpace,
      landmark_count: observation.landmarkCount,
      landmarks: observation.landmarks,
      confidence: observation.confidence,
      quality: observation.quality
    })
  });
}

/**
 * Register the UF-08 payload contract with the canonical event registry.
 * The host must call this before the first avatar.pose_observed publication.
 */
export function registerPoseEventContract(registry) {
  if (!registry || typeof registry.register !== "function") {
    fail("REGISTRY_REQUIRED", "A canonical EventContractRegistry is required.", "$.registry");
  }
  registry.register(POSE_EVENT_TYPE, payload => {
    const errors = [];
    const issue = (path, message) => errors.push({ path, message });
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
      return [{ path: "$", message: "payload must be an object" }];
    }
    const allowed = new Set(["protocol_version", "observed_at_ms", "coordinate_space",
      "landmark_count", "landmarks", "confidence", "quality"]);
    for (const key of Object.keys(payload)) if (!allowed.has(key)) issue("$." + key, "unknown property");
    if (payload.protocol_version !== POSE_PROTOCOL_VERSION) issue("$.protocol_version", "unsupported protocol version");
    if (!finite(payload.observed_at_ms) || payload.observed_at_ms <= 0) issue("$.observed_at_ms", "must be a positive finite timestamp");
    if (payload.coordinate_space !== "mediapipe_normalized_image") issue("$.coordinate_space", "unsupported coordinate space");
    if (!Number.isInteger(payload.landmark_count) || payload.landmark_count < MIN_LANDMARKS || payload.landmark_count > MAX_LANDMARKS) issue("$.landmark_count", "must be an integer from 17 to 33");
    if (!Array.isArray(payload.landmarks) || payload.landmarks.length !== payload.landmark_count) {
      issue("$.landmarks", "must match landmark_count");
    } else {
      const seen = new Set();
      payload.landmarks.forEach((point, index) => {
        const path = "$.landmarks[" + index + "]";
        if (!point || typeof point !== "object" || Array.isArray(point)) {
          issue(path, "must be an object");
          return;
        }
        const fields = new Set(["index", "x", "y", "z", "visibility", "presence"]);
        for (const key of Object.keys(point)) if (!fields.has(key)) issue(path + "." + key, "unknown property");
        if (!Number.isInteger(point.index) || point.index < 0 || point.index >= MAX_LANDMARKS) issue(path + ".index", "must be an integer from 0 to 32");
        else if (seen.has(point.index)) issue(path + ".index", "duplicate landmark index");
        else seen.add(point.index);
        if (!bounded(point.x, 0, 1) || !bounded(point.y, 0, 1)) issue(path, "x and y must be finite values in [0, 1]");
        if (!bounded(point.z, -5, 5)) issue(path + ".z", "must be finite and within [-5, 5]");
        for (const key of ["visibility", "presence"]) {
          if (key in point && !bounded(point[key], 0, 1)) issue(path + "." + key, "must be finite and in [0, 1]");
        }
      });
    }
    if (!payload.confidence || typeof payload.confidence !== "object" ||
        !(payload.confidence.mean === null || bounded(payload.confidence.mean, 0, 1)) ||
        !Number.isInteger(payload.confidence.samples) || payload.confidence.samples < 0 ||
        payload.confidence.samples > payload.landmark_count * 2) issue("$.confidence", "invalid confidence summary");
    if (!["accepted", "degraded", "unscored"].includes(payload.quality)) issue("$.quality", "unsupported quality state");
    return errors;
  });
  return registry;
}

/** Publish only through a host-authorized canonical event bus. */
export async function publishPoseObservation({
  observation, envelope, eventBus, principal
}) {
  if (!eventBus || typeof eventBus.publish !== "function") {
    fail("EVENT_BUS_REQUIRED", "An authorized heavenzfire.event.v1 bus is required.", "$.eventBus");
  }
  if (!principal || typeof principal !== "object") {
    fail("PRINCIPAL_REQUIRED", "Authenticated host principal is required.", "$.principal");
  }
  const event = createPoseEvent(observation, envelope);
  return eventBus.publish(event, { principal });
}
