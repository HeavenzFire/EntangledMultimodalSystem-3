'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = __dirname;
const identity = JSON.parse(fs.readFileSync(path.join(root, 'manifest.json'), 'utf8'));
const hybrid = JSON.parse(fs.readFileSync(path.join(root, 'hybrid-runtime.contract.json'), 'utf8'));

test('identity is one stable UF-01 identity across local and online transports', () => {
  assert.equal(hybrid.component_id, identity.component.id);
  assert.equal(hybrid.identity_id, identity.identity_id);
  assert.equal(hybrid.deployment.topology, 'hybrid');
  assert.equal(hybrid.deployment.local.enabled, true);
  assert.equal(hybrid.deployment.online.enabled, true);
  assert.equal(hybrid.deployment.online.may_coexist_with_local, true);
});

test('local identity and operation survive network loss without trust promotion', () => {
  const loss = hybrid.deployment.network_loss;
  assert.equal(loss.retain_local_identity, true);
  assert.equal(loss.retain_local_operation, true);
  assert.equal(loss.queue_events_locally, true);
  assert.equal(loss.replay_requires_idempotency, true);
  assert.equal(loss.promote_queued_events_as_verified, false);
});

test('online peers require per-session authentication and scoped revocable egress', () => {
  assert.equal(hybrid.deployment.online.peer_trust, 'authenticate_and_authorize_each_session');
  assert.equal(hybrid.deployment.online.egress, 'explicit_scoped_revocable_grant_only');
  assert.equal(hybrid.security.peer_identity_from_labels, false);
});

test('identity declaration cannot authenticate or grant capabilities', () => {
  assert.equal(hybrid.security.manifest_is_authentication, false);
  assert.equal(hybrid.security.manifest_grants_capabilities, false);
  assert.equal(identity.capabilities.granted.length, 0);
  assert.equal(identity.boundaries.default_decision, 'deny');
});

test('privacy and human safety invariants remain mandatory in hybrid mode', () => {
  assert.equal(hybrid.security.telemetry, 'disabled');
  assert.equal(hybrid.security.advertising, 'prohibited');
  assert.equal(hybrid.security.data_extraction, 'prohibited');
  assert.equal(hybrid.security.secrets_in_events, false);
  assert.equal(hybrid.security.high_impact_actions, 'human_approval_required');
});

test('identity lifecycle events use the shared heavenzfire.event.v1 contract', () => {
  assert.equal(hybrid.event_contract.name, identity.relationships.event_contract);
  assert.equal(hybrid.event_contract.aggregate_type, 'identity');
  assert.equal(hybrid.event_contract.producer_component_id, 'UF-01');
  assert.equal(hybrid.event_contract.classification_minimum, 'internal');
  assert.equal(hybrid.event_contract.evidence_refs, 'sha256_content_addressed');
  assert.deepEqual(hybrid.event_contract.lifecycle_types, [
    'identity.manifest.registered',
    'identity.manifest.verified',
    'identity.manifest.revoked',
    'identity.checkpoint.restored'
  ]);
});
