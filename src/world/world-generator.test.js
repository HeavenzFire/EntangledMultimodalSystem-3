'use strict';

const {
  generateWorld, replayWorld, worldFingerprint, ROOM_ARCHETYPES,
  getDayNightState, advanceWorldTime, createRandom,
} = require('./index');

describe('HeavenzFire procedural world engine', () => {
  test('same seed and configuration replay byte-for-byte equivalent state', () => {
    const config = { seed: 'HF-SOPHIA-ROOM-20261213-V1', archetype: 'observatory' };
    const first = generateWorld(config);
    const second = generateWorld(config);
    expect(worldFingerprint(first)).toBe(worldFingerprint(second));
    expect(replayWorld(first)).toEqual(first);
    expect(replayWorld(JSON.parse(JSON.stringify(first)))).toEqual(first);
    const accelerated = generateWorld({ seed: 'cycle-replay', cycle: { dayLengthSeconds: 3600 } });
    expect(replayWorld(accelerated)).toEqual(accelerated);
  });

  test('different seeds create variation while preserving world invariants', () => {
    const worlds = Array.from({ length: 128 }, (_, i) => generateWorld({ seed: 'seed-' + i }));
    expect(new Set(worlds.map(worldFingerprint)).size).toBe(128);
    for (const world of worlds) {
      const { dimensions } = world.environment;
      expect(dimensions.width).toBeGreaterThan(0);
      expect(dimensions.height).toBeGreaterThan(0);
      expect(dimensions.depth).toBeGreaterThan(0);
      expect(world.environment.zones.length).toBeGreaterThanOrEqual(2);
      expect(world.environment.props.length).toBeGreaterThanOrEqual(8);
      expect(world.environment.props.every((prop) => world.environment.zones.some((zone) => zone.id === prop.zoneId))).toBe(true);
      expect(world.atmosphere.weather.visibilityKm).toBeGreaterThan(0);
    }
  });

  test('every archetype can be generated deterministically', () => {
    for (const archetype of Object.keys(ROOM_ARCHETYPES)) {
      const config = { seed: 'archetype-' + archetype, archetype };
      expect(generateWorld(config)).toEqual(generateWorld(config));
    }
  });

  test('explicit weather is respected and visibility derives from generated fog and cloud', () => {
    const weather = generateWorld({ seed: 9, weather: 'storm' }).atmosphere.weather;
    expect(weather.type).toBe('storm');
    expect(weather.visibilityKm).toBe(Number((Math.max(0.15, 12 * (1 - weather.fogDensity) * (1 - weather.cloudCover * 0.28))).toFixed(3)));
    expect(() => generateWorld({ seed: 9, weather: 'volcanic-ash' })).toThrow(RangeError);
  });

  test('procedural shell openings remain dimensionally plausible', () => {
    for (let i = 0; i < 64; i += 1) {
      const { dimensions, shell } = generateWorld({ seed: 'shell-' + i }).environment;
      expect(shell.wallThickness).toBeGreaterThan(0);
      expect(shell.windows.length).toBeGreaterThanOrEqual(1);
      expect(shell.portals.length).toBeGreaterThanOrEqual(1);
      expect(shell.windows.every((window) => window.width > 0 && window.height > 0 && window.sillHeight < dimensions.height)).toBe(true);
      expect(shell.portals.every((portal) => portal.height < dimensions.height)).toBe(true);
    }
  });

  test('day/night state is periodic and distinguishes day, twilight and night', () => {
    expect(getDayNightState(12 * 3600).label).toBe('day');
    expect(getDayNightState(0).label).toBe('night');
    expect(getDayNightState(24 * 3600 + 12 * 3600)).toEqual(getDayNightState(12 * 3600));
    expect(getDayNightState(12 * 3600).sunIntensity).toBeGreaterThan(getDayNightState(0).sunIntensity);
  });

  test('world clock wraps correctly and supports accelerated cycles', () => {
    expect(advanceWorldTime(23, 5, { dayLengthSeconds: 24 })).toBe(4);
    expect(advanceWorldTime(3, -5, { dayLengthSeconds: 24 })).toBe(22);
    expect(() => advanceWorldTime(3, 5, { dayLengthSeconds: 0 })).toThrow(RangeError);
  });

  test('random source is stable and validates its bounds', () => {
    const a = createRandom('stable');
    const b = createRandom('stable');
    expect(Array.from({ length: 20 }, a)).toEqual(Array.from({ length: 20 }, b));
    expect(() => a.int(4, 2)).toThrow(RangeError);
  });

  test('replay rejects incomplete snapshots', () => {
    expect(() => replayWorld({ archetype: 'atrium' })).toThrow(TypeError);
  });
});
