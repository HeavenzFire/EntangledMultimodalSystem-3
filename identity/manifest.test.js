'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { validateManifest } = require('./validate-manifest');

const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, 'manifest.json'), 'utf8'));

test('accepts the checked-in UF-01 manifest', () => {
  assert.deepEqual(validateManifest(manifest), {
    valid: true,
    identity_id: 'urn:heavenzfire:component:uf-01',
    version: '1.0.0'
  });
});

test('rejects unexpected top-level fields (including covert secret fields)', () => {
  assert.throws(() => validateManifest({ ...manifest, api_key: 'do-not-store' }), /unexpected keys/);
});

test('rejects an identity substitution', () => {
  assert.throws(() => validateManifest({ ...manifest, identity_id: 'urn:attacker:root' }), /unsupported manifest/);
});

test('rejects permissive default authorization', () => {
  assert.throws(() => validateManifest({
    ...manifest,
    boundaries: { ...manifest.boundaries, default_decision: 'allow' }
  }), /security boundary/);
});

test('rejects telemetry and data extraction', () => {
  for (const patch of [
    { telemetry: 'enabled' },
    { data_extraction: 'permitted' }
  ]) {
    assert.throws(() => validateManifest({
      ...manifest,
      boundaries: { ...manifest.boundaries, ...patch }
    }), /security boundary/);
  }
});

test('rejects manifest-embedded capability grants', () => {
  assert.throws(() => validateManifest({
    ...manifest,
    capabilities: { ...manifest.capabilities, granted: ['identity.validate'] }
  }), /declarations only/);
});

test('rejects mismatched event contract', () => {
  assert.throws(() => validateManifest({
    ...manifest,
    relationships: { ...manifest.relationships, event_contract: 'heavenzfire.event.v2' }
  }), /unsupported event contract/);
});

test('rejects checkpoints containing secrets', () => {
  assert.throws(() => validateManifest({
    ...manifest,
    continuity: { ...manifest.continuity, checkpoint_contains_secrets: true }
  }), /must not contain secrets/);
});

test('rejects trust promotion without an external trust root', () => {
  assert.throws(() => validateManifest({
    ...manifest,
    integrity: { ...manifest.integrity, unsigned_status: 'trusted' }
  }), /unsafe integrity policy/);
});

test('rejects duplicate principles', () => {
  assert.throws(() => validateManifest({
    ...manifest,
    principles: [...manifest.principles, manifest.principles[0]]
  }), /unique, valid identifiers/);
});

test('rejects a self-declared verified status; verification is external', () => {
  assert.throws(() => validateManifest({
    ...manifest,
    component: { ...manifest.component, status: 'verified' }
  }), /verified state is external/);
});
