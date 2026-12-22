'use strict';

const { RNG_VERSION, createRandom } = require('./random');
const { getDayNightState } = require('./world-cycle');

const WORLD_SCHEMA_VERSION = 1;

const ROOM_ARCHETYPES = Object.freeze({
  atrium: { min: [18, 7, 18], max: [32, 14, 32], zones: ['central', 'gallery', 'garden'] },
  observatory: { min: [14, 6, 14], max: [24, 12, 24], zones: ['dome', 'instrument-deck', 'viewing-ring'] },
  industrial: { min: [20, 6, 16], max: [40, 12, 30], zones: ['work-floor', 'control-bay', 'service-run'] },
  sanctuary: { min: [12, 5, 16], max: [22, 10, 30], zones: ['nave', 'alcove', 'threshold'] },
  archive: { min: [16, 5, 12], max: [30, 9, 22], zones: ['stacks', 'reading-room', 'vault'] },
  habitat: { min: [14, 4, 14], max: [26, 8, 26], zones: ['living', 'utility', 'conservatory'] },
  cavern: { min: [22, 8, 20], max: [42, 18, 38], zones: ['chamber', 'tunnel', 'pool'] },
  hangar: { min: [28, 9, 24], max: [52, 18, 44], zones: ['apron', 'maintenance', 'dispatch'] },
});

const STYLES = ['brutalist', 'organic', 'art-deco', 'biomorphic', 'industrial', 'minimal', 'vernacular'];
const MATERIALS = ['basalt', 'limestone', 'weathered-steel', 'timber', 'ceramic', 'glass-composite', 'copper'];
const WEATHER = Object.freeze({
  clear: { weight: 34, cloud: [0, 0.18], rain: 0, fog: [0, 0.04], wind: [0, 3] },
  overcast: { weight: 24, cloud: [0.72, 1], rain: 0, fog: [0.02, 0.16], wind: [1, 7] },
  rain: { weight: 18, cloud: [0.82, 1], rain: [0.25, 0.85], fog: [0.04, 0.28], wind: [2, 10] },
  storm: { weight: 8, cloud: [0.95, 1], rain: [0.72, 1], fog: [0.08, 0.38], wind: [8, 22] },
  fog: { weight: 9, cloud: [0.25, 0.8], rain: 0, fog: [0.58, 0.96], wind: [0, 2] },
  snow: { weight: 7, cloud: [0.72, 1], rain: [0.12, 0.48], fog: [0.08, 0.3], wind: [1, 9] },
});

const PROP_POOLS = Object.freeze({
  atrium: ['planter', 'bench', 'water-feature', 'sculpture', 'light-column'],
  observatory: ['telescope', 'console', 'lens-array', 'instrument-rack', 'viewing-seat'],
  industrial: ['workbench', 'gantry', 'conduit-run', 'control-console', 'storage-crate'],
  sanctuary: ['altar', 'seating', 'light-basin', 'screen', 'acoustic-panel'],
  archive: ['book-stack', 'reading-desk', 'catalog-terminal', 'rolling-ladder', 'archive-case'],
  habitat: ['sofa', 'table', 'grow-rack', 'storage-unit', 'utility-panel'],
  cavern: ['mineral-formation', 'pool', 'root-cluster', 'rock-shelf', 'glow-organism'],
  hangar: ['service-platform', 'tool-station', 'cargo-pallet', 'beacon', 'maintenance-rig'],
});

function chooseWeighted(rng, entries) {
  const total = entries.reduce((sum, entry) => sum + entry[1], 0);
  let cursor = rng() * total;
  for (const [value, weight] of entries) {
    cursor -= weight;
    if (cursor < 0) return value;
  }
  return entries[entries.length - 1][0];
}

function makeWeather(rng, requested) {
  const type = requested || chooseWeighted(rng, Object.entries(WEATHER).map(([name, spec]) => [name, spec.weight]));
  const spec = WEATHER[type];
  if (!spec) throw new RangeError('Unsupported weather type: ' + type);
  const sample = (range) => Array.isArray(range) ? rng.range(range[0], range[1]) : range;
  const cloudCover = sample(spec.cloud);
  const precipitation = sample(spec.rain);
  const fogDensity = sample(spec.fog);
  const windSpeed = sample(spec.wind);
  return {
    type,
    cloudCover,
    precipitation,
    fogDensity,
    windSpeed,
    visibilityKm: Number((Math.max(0.15, 12 * (1 - fogDensity) * (1 - cloudCover * 0.28))).toFixed(3)),
  };
}

function generateWorld(config = {}) {
  const seed = config.seed === undefined ? 'heavenzfire-world-default' : String(config.seed);
  const rng = createRandom(seed);
  const archetypeNames = Object.keys(ROOM_ARCHETYPES);
  const archetype = config.archetype || rng.pick(archetypeNames);
  const profile = ROOM_ARCHETYPES[archetype];
  if (!profile) throw new RangeError('Unsupported room archetype: ' + archetype);

  const dimensions = profile.min.map((min, index) => Number(rng.range(min, profile.max[index]).toFixed(3)));
  const style = config.style || rng.pick(STYLES);
  if (!STYLES.includes(style)) throw new RangeError('Unsupported architectural style: ' + style);
  const material = rng.pick(MATERIALS);
  const zoneCount = rng.int(2, profile.zones.length);
  const zones = profile.zones.slice(0, zoneCount).map((name, index) => ({
    id: name,
    index,
    center: {
      x: Number(rng.range(-dimensions[0] * 0.32, dimensions[0] * 0.32).toFixed(3)),
      z: Number(rng.range(-dimensions[2] * 0.32, dimensions[2] * 0.32).toFixed(3)),
    },
    radius: Number(rng.range(2.2, Math.min(dimensions[0], dimensions[2]) * 0.22).toFixed(3)),
  }));

  const propCount = rng.int(8, 20);
  const props = Array.from({ length: propCount }, (_, index) => ({
    id: 'prop-' + String(index + 1).padStart(3, '0'),
    type: rng.pick(PROP_POOLS[archetype]),
    position: {
      x: Number(rng.range(-dimensions[0] / 2 + 1, dimensions[0] / 2 - 1).toFixed(3)),
      y: 0,
      z: Number(rng.range(-dimensions[2] / 2 + 1, dimensions[2] / 2 - 1).toFixed(3)),
    },
    rotationY: Number(rng.range(0, Math.PI * 2).toFixed(5)),
    scale: Number(rng.range(0.72, 1.38).toFixed(3)),
    zoneId: zones[rng.int(0, zones.length - 1)].id,
  }));

  const wallThickness = Number(rng.range(0.18, 0.42).toFixed(3));
  const ceilingProfile = rng.pick(['flat', 'vaulted', 'clerestory', 'radial', 'dome']);
  const windowCount = rng.int(1, 6);
  const windows = Array.from({ length: windowCount }, (_, index) => ({
    id: 'window-' + (index + 1),
    wall: rng.pick(['north', 'east', 'south', 'west']),
    width: Number(rng.range(0.8, Math.min(4.2, dimensions[0] * 0.22)).toFixed(3)),
    height: Number(rng.range(0.9, Math.min(3.4, dimensions[1] * 0.62)).toFixed(3)),
    sillHeight: Number(rng.range(0.35, Math.max(0.36, dimensions[1] * 0.42)).toFixed(3)),
    glazing: rng.pick(['clear', 'diffuse', 'electrochromic', 'open']),
  }));
  const portalCount = rng.int(1, 3);
  const portals = Array.from({ length: portalCount }, (_, index) => ({
    id: 'portal-' + (index + 1),
    wall: rng.pick(['north', 'east', 'south', 'west']),
    width: Number(rng.range(1.1, 2.8).toFixed(3)),
    height: Number(rng.range(2.1, Math.min(4.2, dimensions[1] * 0.82)).toFixed(3)),
    connectsTo: profile.zones[(index + 1) % profile.zones.length],
  }));

  const weather = makeWeather(rng, config.weather);
  const timeSeconds = config.timeSeconds === undefined ? rng.range(0, 86400) : config.timeSeconds;
  if (!Number.isFinite(timeSeconds)) throw new TypeError('timeSeconds must be finite');

  return {
    schemaVersion: WORLD_SCHEMA_VERSION,
    rngVersion: RNG_VERSION,
    seed,
    environment: {
      archetype,
      style,
      material,
      dimensions: { width: dimensions[0], height: dimensions[1], depth: dimensions[2] },
      shell: { wallThickness, ceilingProfile, windows, portals },
      zones,
      props,
    },
    atmosphere: {
      weather,
      timeSeconds,
      dayNight: getDayNightState(timeSeconds, config.cycle),
      ambientColor: weather.type === 'storm' || weather.type === 'overcast' ? '#8795a6' : '#c4d5e8',
      fogColor: weather.type === 'fog' ? '#c4cbd0' : '#8794a3',
    },
    generation: {
      algorithm: 'heavenzfire-world-v1',
      seedHash: require('./random').hashSeed(seed),
      config: {
        archetype: config.archetype || null,
        style: config.style || null,
        weather: config.weather || null,
        timeSeconds: config.timeSeconds === undefined ? null : config.timeSeconds,
        cycle: config.cycle || null,
      },
    },
  };
}

function replayWorld(worldOrConfig) {
  const config = worldOrConfig && worldOrConfig.generation
    ? Object.fromEntries(Object.entries(worldOrConfig.generation.config)
      .filter(([, value]) => value !== null).concat([['seed', worldOrConfig.seed]]))
    : worldOrConfig;
  if (!config || config.seed === undefined) throw new TypeError('Replay requires a seed or generated world');
  return generateWorld(config);
}

function canonicalize(value) {
  if (Array.isArray(value)) return '[' + value.map(canonicalize).join(',') + ']';
  if (value && typeof value === 'object') {
    return '{' + Object.keys(value).sort().map((key) => JSON.stringify(key) + ':' + canonicalize(value[key])).join(',') + '}';
  }
  return JSON.stringify(value);
}

function worldFingerprint(world) {
  // FNV-1a over canonical JSON. Intended for replay equality, not cryptographic integrity.
  const text = canonicalize(world);
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

module.exports = {
  WORLD_SCHEMA_VERSION, ROOM_ARCHETYPES, STYLES, MATERIALS, WEATHER,
  generateWorld, replayWorld, worldFingerprint,
};
