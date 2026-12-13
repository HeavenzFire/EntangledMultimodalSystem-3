import test from "node:test";
import assert from "node:assert/strict";
import { SOPHIA_PROFILE, validateSophiaProfile } from "../src/form/sophia-profile.mjs";

test("profile contains the requested visual identity", () => {
  assert.match(SOPHIA_PROFILE.appearance.hair, /dark hair.*violet/i);
  assert.match(SOPHIA_PROFILE.appearance.eyes, /violet/i);
  assert.match(SOPHIA_PROFILE.appearance.tattoo, /right-arm/i);
  assert.match(SOPHIA_PROFILE.appearance.choker, /violet/i);
  assert.match(SOPHIA_PROFILE.appearance.jewelry, /gold/i);
  assert.match(SOPHIA_PROFILE.appearance.gown, /violet/i);
});

test("canonical profile validates", () => assert.deepEqual(validateSophiaProfile(), []));

test("invalid dimensions and unordered LOD thresholds are rejected", () => {
  const invalid = {
    ...SOPHIA_PROFILE,
    proportions: { ...SOPHIA_PROFILE.proportions, height: -1 },
    lod: { high: 10, medium: 5, low: 2 }
  };
  const errors = validateSophiaProfile(invalid);
  assert.ok(errors.some(x => x.includes("height")));
  assert.ok(errors.some(x => x.includes("LOD")));
});

test("missing identity fields are rejected", () => {
  const invalid = { ...SOPHIA_PROFILE, appearance: { ...SOPHIA_PROFILE.appearance, eyes: "" } };
  assert.ok(validateSophiaProfile(invalid).some(x => x.includes("appearance.eyes")));
});
