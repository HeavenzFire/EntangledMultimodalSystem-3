'use strict';

/**
 * HeavenzFire UnifiedField Semantic Capability Map tests
 * Author: Zachary Dakota Hulse
 */

const fs = require('node:fs');
const path = require('node:path');
const {
  buildLocalIndex, resolveAlias, searchLocalIndex, stableStringify, validateCapabilityMap
} = require('../../src/unifiedfield/semantic-capability-map');

const fixturePath = path.join(__dirname, '../../unifiedfield/semantic-capability-map/v1/capabilities.json');
const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));

describe('HeavenzFire UnifiedField Semantic Capability Map', () => {
  test('validates the versioned reference map', () => {
    const report = validateCapabilityMap(fixture);
    expect(report.valid).toBe(true);
    expect(report.errors).toEqual([]);
    expect(report.capability_count).toBe(14);
    expect(fixture.authorization_binding.map_decision_authority).toBe(false);
    expect(fixture.discovery_advertisement).toBe(false);
  });

  test('builds deterministic local index and search ordering', () => {
    const first = buildLocalIndex(fixture);
    const second = buildLocalIndex(fixture);
    expect(stableStringify(first)).toBe(stableStringify(second));
    expect(searchLocalIndex(first, 'metadata').map(item => item.id))
      .toEqual(searchLocalIndex(second, 'metadata').map(item => item.id));
    expect(searchLocalIndex(first, 'ethernet link')[0].inputs.length).toBeGreaterThan(0);
  });

  test('resolves aliases to canonical IDs without granting authority', () => {
    expect(resolveAlias(fixture, 'capability lookup')).toEqual({
      status: 'resolved', capability_id: 'uf.map.search'
    });
    expect(resolveAlias(fixture, 'not a capability').status).toBe('not_found');
  });

  test('rejects dependency cycles', () => {
    const broken = structuredClone(fixture);
    broken.capabilities.find(item => item.id === 'uf.map.index').dependencies = ['uf.map.search'];
    const report = validateCapabilityMap(broken);
    expect(report.errors.some(error => error.code === 'DEPENDENCY_CYCLE')).toBe(true);
  });

  test('rejects missing dependency references and orphan capabilities', () => {
    const broken = structuredClone(fixture);
    broken.capabilities.find(item => item.id === 'uf.map.search').dependencies = ['uf.missing.capability'];
    broken.capabilities.push({
      ...structuredClone(broken.capabilities[0]),
      id: 'uf.test.unlinked', name: 'Unlinked test capability', aliases: [],
      prerequisites: [], dependencies: [], entrypoint: false, standalone: false
    });
    const codes = validateCapabilityMap(broken).errors.map(error => error.code);
    expect(codes).toContain('ORPHAN_REFERENCE');
    expect(codes).toContain('ORPHAN_CAPABILITY');
  });

  test('rejects ambiguous names and undeclared semantic types', () => {
    const broken = structuredClone(fixture);
    broken.capabilities.find(item => item.id === 'uf.privacy.policy.describe').name = 'Build deterministic local capability index';
    broken.capabilities.find(item => item.id === 'uf.map.search').semantic_type = 'unregistered-type';
    const codes = validateCapabilityMap(broken).errors.map(error => error.code);
    expect(codes).toContain('AMBIGUOUS_MEANING');
    expect(codes).toContain('UNKNOWN_SEMANTIC_TYPE');
  });

  test('rejects ambiguous aliases and privilege escalation paths', () => {
    const broken = structuredClone(fixture);
    broken.capabilities.find(item => item.id === 'uf.privacy.policy.describe').aliases.push('capability lookup');
    broken.capabilities.find(item => item.id === 'uf.ai.discovery.describe').authorization.scope_ceiling = ['capability.map.read'];
    const codes = validateCapabilityMap(broken).errors.map(error => error.code);
    expect(codes).toContain('AMBIGUOUS_ALIAS');
    expect(codes).toContain('PRIVILEGE_ESCALATION_PATH');
  });

  test('rejects discovery, authorization, and alias authority escalation', () => {
    const broken = structuredClone(fixture);
    broken.discovery_advertisement = true;
    broken.authorization_binding.map_decision_authority = true;
    broken.equivalence_policy.aliases_are_authority = true;
    const codes = validateCapabilityMap(broken).errors.map(error => error.code);
    expect(codes).toContain('DISCOVERY_ADVERTISEMENT_ENABLED');
    expect(codes).toContain('MAP_AUTHORITY_ENABLED');
    expect(codes).toContain('ALIAS_AUTHORITY_ENABLED');
  });

  test('rejects invalid capability versions', () => {
    const broken = structuredClone(fixture);
    broken.capabilities[0].version = 'v1';
    expect(validateCapabilityMap(broken).errors.some(error => error.code === 'INVALID_CAPABILITY_VERSION')).toBe(true);
  });

  test('rejects invalid IDs and duplicate canonical IDs', () => {
    const invalid = structuredClone(fixture);
    invalid.capabilities.push({ ...structuredClone(invalid.capabilities[0]), id: 'not-canonical' });
    expect(validateCapabilityMap(invalid).errors.some(error => error.code === 'INVALID_ID')).toBe(true);
    const duplicate = structuredClone(fixture);
    duplicate.capabilities.push(structuredClone(duplicate.capabilities[0]));
    expect(validateCapabilityMap(duplicate).errors.some(error => error.code === 'DUPLICATE_ID')).toBe(true);
  });

  test('maps Ethernet P01-P05 identifiers only through explicit aliases', () => {
    const mappings = [
      ['ethernet.link.inspect', 'uf.resilience.ethernet.link.inspect'],
      ['ethernet.route.inspect', 'uf.resilience.ethernet.route.inspect'],
      ['ethernet.dns.resolve_cached', 'uf.resilience.ethernet.dns.resolve-cached'],
      ['ethernet.continuity.checkpoint', 'uf.resilience.ethernet.continuity.checkpoint'],
      ['ethernet.mesh.reconcile', 'uf.resilience.ethernet.mesh.reconcile']
    ];
    for (const [alias, capability_id] of mappings) {
      expect(resolveAlias(fixture, alias)).toEqual({ status: 'resolved', capability_id });
    }
    expect(resolveAlias(fixture, 'heavenzfire.text.echo').status).toBe('not_found');
  });

  test('does not mutate source descriptors during indexing', () => {
    const before = stableStringify(fixture);
    buildLocalIndex(fixture);
    expect(stableStringify(fixture)).toBe(before);
  });
});
