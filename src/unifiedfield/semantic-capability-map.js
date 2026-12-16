'use strict';

/**
 * HeavenzFire UnifiedField Semantic Capability Map
 * Author: Zachary Dakota Hulse
 * Contract: heavenzfire.unifiedfield.semantic-capability-map@1.0.0
 *
 * Descriptive metadata only. This module MUST NOT authorize, dispatch, or execute.
 * Local-only, deterministic, dependency-free; no telemetry or network access.
 */

const ID_PATTERN = /^uf(?:\.[a-z][a-z0-9-]*){2,}$/;
const RISK_CLASSES = new Set(['low', 'moderate', 'high', 'critical']);
const DEFAULT_LIMIT = 25;

function normalize(value) {
  return String(value ?? '').normalize('NFKC').trim().toLowerCase()
    .replace(/[\s_-]+/g, ' ');
}

function compareCanonicalIds(left, right) {
  return left < right ? -1 : left > right ? 1 : 0;
}

function stableStringify(value) {
  if (Array.isArray(value)) return '[' + value.map(stableStringify).join(',') + ']';
  if (value && typeof value === 'object') {
    return '{' + Object.keys(value).sort().map(key =>
      JSON.stringify(key) + ':' + stableStringify(value[key])).join(',') + '}';
  }
  return JSON.stringify(value);
}

function validateCapabilityMap(document) {
  const errors = [];
  const warnings = [];
  const capabilities = Array.isArray(document && document.capabilities) ? document.capabilities : [];
  const semanticTypes = new Set(Array.isArray(document && document.semantic_types) ? document.semantic_types : []);
  const byId = new Map();
  const meaningOwners = new Map();
  const aliasOwners = new Map();

  if (!document || document.contract !== 'heavenzfire.unifiedfield.semantic-capability-map') {
    errors.push({ code: 'INVALID_CONTRACT', message: 'Unknown or missing contract identifier.' });
  }
  if (!document || !/^\d+\.\d+\.\d+$/.test(document.contract_version || '')) {
    errors.push({ code: 'INVALID_VERSION', message: 'contract_version must be semantic version x.y.z.' });
  }
  if (!Array.isArray(document && document.semantic_types)) errors.push({ code: 'INVALID_SEMANTIC_TYPES', message: 'semantic_types must be a declared array.' });
  if (document && document.discovery_advertisement !== false) {
    errors.push({ code: 'DISCOVERY_ADVERTISEMENT_ENABLED', message: 'The catalogue must never become an executable discovery allowlist.' });
  }
  if (document && document.authorization_binding?.map_decision_authority !== false) {
    errors.push({ code: 'MAP_AUTHORITY_ENABLED', message: 'The semantic map must never make authorization decisions.' });
  }
  if (document && document.equivalence_policy?.aliases_are_authority !== false) {
    errors.push({ code: 'ALIAS_AUTHORITY_ENABLED', message: 'Aliases must remain descriptive and non-authoritative.' });
  }
  if (document && document.authorization_binding?.unknown_mapping !== 'deny') {
    errors.push({ code: 'UNKNOWN_MAPPING_NOT_DENY', message: 'Unknown capability mappings must fail closed.' });
  }
  if (!capabilities.length) errors.push({ code: 'EMPTY_MAP', message: 'At least one capability is required.' });

  for (const capability of capabilities) {
    if (!capability || typeof capability !== 'object') {
      errors.push({ code: 'INVALID_CAPABILITY', message: 'Capability entries must be objects.' });
      continue;
    }
    const id = capability.id;
    if (typeof id !== 'string' || !ID_PATTERN.test(id)) {
      errors.push({ code: 'INVALID_ID', id: id || null, message: 'Canonical ID does not match the uf namespace pattern.' });
    } else if (byId.has(id)) {
      errors.push({ code: 'DUPLICATE_ID', id, message: 'Canonical capability IDs must be unique.' });
    } else {
      byId.set(id, capability);
    }
    if (typeof capability.version !== 'string' || !/^\d+\.\d+\.\d+$/.test(capability.version)) {
      errors.push({ code: 'INVALID_CAPABILITY_VERSION', id, message: 'Capability version must be semantic version x.y.z.' });
    }
    if (!capability.name || !capability.description || !capability.semantic_type) {
      errors.push({ code: 'INCOMPLETE_SEMANTICS', id, message: 'Name, description, and semantic_type are required.' });
    }
    if (!semanticTypes.has(capability.semantic_type)) {
      errors.push({ code: 'UNKNOWN_SEMANTIC_TYPE', id, semantic_type: capability.semantic_type, message: 'semantic_type must belong to the contract vocabulary.' });
    }
    for (const field of ['inputs', 'outputs']) {
      for (const item of (Array.isArray(capability[field]) ? capability[field] : [])) {
        if (!item || typeof item.name !== 'string' || !item.name || !semanticTypes.has(item.type)) {
          errors.push({ code: 'INVALID_IO_SEMANTIC_TYPE', id, field, message: 'Each input/output requires a name and a declared semantic type.' });
        }
      }
    }
    if (!RISK_CLASSES.has(capability.risk_class)) {
      errors.push({ code: 'INVALID_RISK_CLASS', id, message: 'risk_class must be low, moderate, high, or critical.' });
    }
    for (const field of ['inputs', 'outputs', 'side_effects', 'prerequisites', 'dependencies']) {
      if (!Array.isArray(capability[field])) {
        errors.push({ code: 'INVALID_FIELD', id, field, message: field + ' must be an array.' });
      }
    }
    if (!capability.authorization || !Array.isArray(capability.authorization.required_scopes) ||
        !Array.isArray(capability.authorization.scope_ceiling)) {
      errors.push({ code: 'INVALID_AUTHORIZATION_METADATA', id, message: 'Required scopes and descriptive scope ceiling arrays are required.' });
    } else if (capability.authorization.delegation !== 'forbidden') {
      errors.push({ code: 'DELEGATION_NOT_FORBIDDEN', id, message: 'Capability map metadata must prohibit delegation by default.' });
    }
    const meaning = normalize(capability.name);
    if (meaning) {
      const prior = meaningOwners.get(meaning);
      if (prior && prior !== id) errors.push({ code: 'AMBIGUOUS_MEANING', id, conflicts_with: prior, message: 'Two capabilities share the same normalized name.' });
      else meaningOwners.set(meaning, id);
    }
    if (capability.aliases !== undefined && !Array.isArray(capability.aliases)) {
      errors.push({ code: 'INVALID_ALIASES', id, message: 'aliases must be an array when supplied.' });
    }
    for (const alias of (Array.isArray(capability.aliases) ? capability.aliases : [])) {
      const key = normalize(alias);
      if (!key) continue;
      const prior = aliasOwners.get(key);
      if (prior && prior !== id) errors.push({ code: 'AMBIGUOUS_ALIAS', id, conflicts_with: prior, alias, message: 'Alias resolves to multiple canonical IDs.' });
      else aliasOwners.set(key, id);
    }
  }

  for (const [alias, owner] of aliasOwners) {
    const namedOwner = meaningOwners.get(alias);
    if (namedOwner && namedOwner !== owner) {
      errors.push({ code: 'AMBIGUOUS_MEANING', id: owner, conflicts_with: namedOwner, alias,
        message: 'An alias collides with another capability name.' });
    }
  }

  const edges = new Map();
  const inbound = new Map([...byId.keys()].map(id => [id, 0]));
  for (const [id, capability] of byId) {
    const prerequisites = Array.isArray(capability.prerequisites) ? capability.prerequisites : [];
    const dependencies = Array.isArray(capability.dependencies) ? capability.dependencies : [];
    const refs = [...prerequisites, ...dependencies];
    edges.set(id, [...new Set(refs)]);
    for (const ref of refs) {
      if (!byId.has(ref)) errors.push({ code: 'ORPHAN_REFERENCE', id, reference: ref, message: 'Prerequisite/dependency points to a missing capability.' });
      else inbound.set(ref, inbound.get(ref) + 1);
    }
    const ceiling = new Set(Array.isArray(capability.authorization?.scope_ceiling) ? capability.authorization.scope_ceiling : []);
    const requiredScopes = Array.isArray(capability.authorization?.required_scopes) ? capability.authorization.required_scopes : [];
    for (const scope of requiredScopes) {
      if (!ceiling.has(scope)) errors.push({ code: 'SCOPE_CEILING_EXCLUDES_REQUIRED', id, scope,
        message: 'A capability required scope must be included in its declared scope ceiling.' });
    }
    for (const dependencyId of dependencies) {
      const dependency = byId.get(dependencyId);
      if (!dependency) continue;
      for (const scope of dependency.authorization?.required_scopes || []) {
        if (!ceiling.has(scope)) {
          errors.push({ code: 'PRIVILEGE_ESCALATION_PATH', id, dependency: dependencyId, scope,
            message: 'A dependency requires a scope outside the parent capability declared scope ceiling.' });
        }
      }
    }
  }

  const visiting = new Set();
  const visited = new Set();
  function visit(id, path) {
    if (visiting.has(id)) {
      errors.push({ code: 'DEPENDENCY_CYCLE', id, path: [...path, id], message: 'Dependency graph contains a cycle.' });
      return;
    }
    if (visited.has(id)) return;
    visiting.add(id);
    for (const next of edges.get(id) || []) if (byId.has(next)) visit(next, [...path, id]);
    visiting.delete(id);
    visited.add(id);
  }
  for (const id of byId.keys()) visit(id, []);

  for (const [id, capability] of byId) {
    if (inbound.get(id) === 0 && capability.entrypoint !== true && capability.standalone !== true) {
      errors.push({ code: 'ORPHAN_CAPABILITY', id, message: 'Capability has no inbound graph reference and is not marked entrypoint/standalone.' });
    }
  }

  const canonicalIds = new Set([...byId.keys()].map(normalize));
  for (const [alias, owner] of aliasOwners) {
    if (canonicalIds.has(alias) && alias !== normalize(owner)) {
      errors.push({ code: 'ALIAS_CANONICAL_COLLISION', alias, id: owner, message: 'Alias collides with another canonical ID.' });
    }
  }
  if (document && document.authorship !== 'Zachary Dakota Hulse') {
    warnings.push({ code: 'AUTHORSHIP_MISSING', message: 'Document authorship is not Zachary Dakota Hulse.' });
  }
  return { valid: errors.length === 0, errors, warnings, capability_count: byId.size };
}

function buildLocalIndex(document) {
  const report = validateCapabilityMap(document);
  if (!report.valid) {
    const error = new Error('Capability map validation failed.');
    error.validation = report;
    throw error;
  }
  const records = document.capabilities.map(capability => ({
    id: capability.id,
    name: capability.name,
    description: capability.description,
    semantic_type: capability.semantic_type,
    risk_class: capability.risk_class,
    aliases: [...(capability.aliases || [])],
    inputs: capability.inputs.map(item => ({ ...item })),
    outputs: capability.outputs.map(item => ({ ...item })),
    side_effects: [...capability.side_effects],
    prerequisites: [...capability.prerequisites],
    dependencies: [...capability.dependencies],
    authorization: { ...capability.authorization,
      required_scopes: [...capability.authorization.required_scopes],
      scope_ceiling: [...capability.authorization.scope_ceiling] },
    searchable: normalize([capability.id, capability.name, capability.description,
      capability.semantic_type, ...(capability.aliases || [])].join(' '))
  })).sort((a, b) => compareCanonicalIds(a.id, b.id));
  return Object.freeze({ contract_version: document.contract_version, records });
}

function searchLocalIndex(index, query, limit = DEFAULT_LIMIT) {
  const needle = normalize(query);
  if (!needle) return [];
  const safeLimit = Math.max(1, Math.min(Number.isInteger(limit) ? limit : DEFAULT_LIMIT, 100));
  return index.records
    .map(record => ({ record, score: record.searchable.includes(needle) ? 1 : 0 }))
    .filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score || compareCanonicalIds(a.record.id, b.record.id))
    .slice(0, safeLimit)
    .map(item => ({ ...item.record, score: item.score }));
}

function resolveAlias(document, value) {
  const key = normalize(value);
  const matches = document.capabilities.filter(capability =>
    capability.id === value || (capability.aliases || []).some(alias => normalize(alias) === key));
  if (matches.length > 1) return { status: 'ambiguous', capability_ids: matches.map(item => item.id).sort() };
  if (!matches.length) return { status: 'not_found', capability_id: null };
  return { status: 'resolved', capability_id: matches[0].id };
}

module.exports = {
  buildLocalIndex,
  normalize,
  resolveAlias,
  searchLocalIndex,
  stableStringify,
  validateCapabilityMap
};
