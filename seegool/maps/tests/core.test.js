// Seegool Maps — W05 | Creator: Zachary Dakota Hulse
import test from "node:test";
import assert from "node:assert/strict";
import { isValidCoordinate, normalizeCoordinate, isValidBoundingBox } from "../core/coordinates.js";
import { authorizeLocationShare, defaultLocationPolicy } from "../core/privacy-policy.js";
import { evaluateConsensus, REQUIRED_ROLES } from "../core/consensus.js";
test("WGS84 coordinate edges and invalid values", () => {
  assert.equal(isValidCoordinate({ latitude: 90, longitude: 180 }), true);
  assert.equal(isValidCoordinate({ latitude: -90, longitude: -180 }), true);
  assert.equal(isValidCoordinate({ latitude: 90.01, longitude: 0 }), false);
  assert.equal(isValidCoordinate({ latitude: 0, longitude: 180.01 }), false);
  assert.deepEqual(normalizeCoordinate({ latitude: -0, longitude: 0 }), { latitude: 0, longitude: 0, datum: "WGS84" });
  assert.throws(() => normalizeCoordinate({ latitude: 91, longitude: 0 }), TypeError);
});
test("bounding box range and latitude ordering", () => {
  assert.equal(isValidBoundingBox({ west: -10, south: -5, east: 10, north: 5 }), true);
  assert.equal(isValidBoundingBox({ west: -10, south: 6, east: 10, north: 5 }), false);
  assert.equal(isValidBoundingBox({ west: -181, south: 0, east: 10, north: 5 }), false);
});
test("location share is denied by default and scoped to consent", () => {
  const req = { recipient: "calendar", purpose: "attach-selected-place", fields: ["coordinate"] };
  assert.equal(authorizeLocationShare(null, req).decision, "DENY");
  const consent = { approved: true, recipient: "calendar", purpose: "attach-selected-place", fields: ["coordinate"], expiresAt: 5000, revoked: false };
  assert.equal(authorizeLocationShare(consent, req, 1000).decision, "ALLOW");
  assert.equal(authorizeLocationShare(consent, { ...req, recipient: "browser" }, 1000).decision, "DENY");
  assert.equal(authorizeLocationShare(consent, req, 5000).decision, "DENY");
  assert.equal(authorizeLocationShare({ ...consent, revoked: true }, req, 1000).decision, "DENY");
  assert.equal(defaultLocationPolicy().background, "disabled");
});
test("merge requires four independent affirmations", () => {
  const full = REQUIRED_ROLES.map(role => ({ role, verdict: "AFFIRM", evidenceRef: "evidence-" + role }));
  assert.equal(evaluateConsensus(full).mergeAllowed, true);
  assert.equal(evaluateConsensus(full.slice(0, 3)).status, "NEEDS_EVIDENCE");
  const pending = full.map(item => item.role === "adversary" ? { ...item, verdict: "NEEDS_EVIDENCE" } : item);
  assert.equal(evaluateConsensus(pending).mergeAllowed, false);
  const rejected = full.map(item => item.role === "tester" ? { ...item, verdict: "REJECT" } : item);
  assert.equal(evaluateConsensus(rejected).status, "REJECT");
  assert.throws(() => evaluateConsensus([...full, full[0]]), TypeError);
});