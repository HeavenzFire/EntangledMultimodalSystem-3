'use strict';

const REQUIRED_TOP_LEVEL = [
  '$schema', 'schema_version', 'identity_id', 'component', 'mission',
  'principles', 'boundaries', 'capabilities', 'relationships', 'continuity', 'integrity'
];

function exactKeys(value, keys, label) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new TypeError(label + ' must be an object');
  }
  const actual = Object.keys(value).sort();
  const expected = [...keys].sort();
  if (actual.length !== expected.length || actual.some((key, i) => key !== expected[i])) {
    throw new TypeError(label + ' has missing or unexpected keys');
  }
}

function nonEmptyString(value, label, max = 512) {
  if (typeof value !== 'string' || value.length < 1 || value.length > max) {
    throw new TypeError(label + ' must be a non-empty bounded string');
  }
}

function validateManifest(manifest) {
  exactKeys(manifest, REQUIRED_TOP_LEVEL, 'manifest');
  if (manifest.$schema !== './manifest.schema.json' ||
      manifest.schema_version !== '1.0.0' ||
      manifest.identity_id !== 'urn:heavenzfire:component:uf-01') {
    throw new TypeError('unsupported manifest identity or schema version');
  }

  exactKeys(manifest.component, ['id', 'name', 'version', 'status', 'owner'], 'component');
  if (manifest.component.id !== 'UF-01' ||
      !/^\d+\.\d+\.\d+$/.test(manifest.component.version) ||
      !['proposed', 'deprecated', 'revoked'].includes(manifest.component.status)) {
    throw new TypeError('invalid component identity, version, or status; verified state is external');
  }
  nonEmptyString(manifest.component.name, 'component.name', 128);
  nonEmptyString(manifest.component.owner, 'component.owner', 128);
  nonEmptyString(manifest.mission, 'mission');
  if (!Array.isArray(manifest.principles) || manifest.principles.length === 0 ||
      new Set(manifest.principles).size !== manifest.principles.length ||
      manifest.principles.some(x => typeof x !== 'string' || !/^[a-z][a-z0-9_]{1,63}$/.test(x))) {
    throw new TypeError('principles must be unique, valid identifiers');
  }

  exactKeys(manifest.boundaries, [
    'authority', 'default_decision', 'telemetry', 'advertising', 'data_extraction',
    'remote_egress', 'secrets_in_manifest', 'personal_data_in_manifest',
    'media_capture_or_persistence', 'autonomous_high_impact_actions'
  ], 'boundaries');
  nonEmptyString(manifest.boundaries.authority, 'boundaries.authority');
  const b = manifest.boundaries;
  if (b.default_decision !== 'deny' || b.telemetry !== 'disabled' ||
      b.advertising !== 'prohibited' || b.data_extraction !== 'prohibited' ||
      !['disabled_unless_explicitly_granted', 'disabled'].includes(b.remote_egress) ||
      b.secrets_in_manifest !== false || b.personal_data_in_manifest !== false ||
      b.media_capture_or_persistence !== 'not_authorized' ||
      b.autonomous_high_impact_actions !== 'prohibited') {
    throw new TypeError('manifest weakens a mandatory security boundary');
  }

  exactKeys(manifest.capabilities, ['declared', 'granted', 'requires_runtime_grant'], 'capabilities');
  if (!Array.isArray(manifest.capabilities.declared) ||
      new Set(manifest.capabilities.declared).size !== manifest.capabilities.declared.length ||
      manifest.capabilities.declared.some(x => typeof x !== 'string' || !/^[a-z][a-z0-9_.-]{1,95}$/.test(x)) ||
      !Array.isArray(manifest.capabilities.granted) || manifest.capabilities.granted.length !== 0 ||
      manifest.capabilities.requires_runtime_grant !== true) {
    throw new TypeError('capabilities must be declarations only; runtime grants are external');
  }

  exactKeys(manifest.relationships, ['event_contract', 'ledger', 'peers', 'human_authority'], 'relationships');
  if (manifest.relationships.event_contract !== 'heavenzfire.event.v1') {
    throw new TypeError('unsupported event contract');
  }
  for (const [key, value] of Object.entries(manifest.relationships)) nonEmptyString(value, 'relationships.' + key, 256);

  exactKeys(manifest.continuity, ['checkpoint_policy', 'restore_policy', 'checkpoint_contains_secrets'], 'continuity');
  nonEmptyString(manifest.continuity.checkpoint_policy, 'continuity.checkpoint_policy', 256);
  nonEmptyString(manifest.continuity.restore_policy, 'continuity.restore_policy', 256);
  if (manifest.continuity.checkpoint_contains_secrets !== false) throw new TypeError('checkpoints must not contain secrets');

  exactKeys(manifest.integrity, ['algorithm', 'canonicalization', 'signature', 'verification', 'unsigned_status'], 'integrity');
  if (manifest.integrity.algorithm !== 'sha256' ||
      manifest.integrity.canonicalization !== 'RFC8785-JCS' ||
      manifest.integrity.unsigned_status !== 'untrusted') {
    throw new TypeError('unsupported or unsafe integrity policy');
  }
  nonEmptyString(manifest.integrity.signature, 'integrity.signature', 256);
  nonEmptyString(manifest.integrity.verification, 'integrity.verification', 256);

  return Object.freeze({ valid: true, identity_id: manifest.identity_id, version: manifest.component.version });
}

module.exports = { validateManifest };
