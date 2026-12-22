'use strict';

/**
 * Small, dependency-free deterministic random source.
 * The hash and PRNG are versioned behavior: changing either changes replay output.
 */
const RNG_VERSION = 'mulberry32-fnv1a-v1';

function hashSeed(seed) {
  const input = String(seed);
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

function createRandom(seed) {
  let state = hashSeed(seed);
  const random = function next() {
    state = (state + 0x6D2B79F5) | 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
  random.int = (min, max) => {
    if (!Number.isInteger(min) || !Number.isInteger(max) || max < min) {
      throw new RangeError('int(min, max) requires integers with max >= min');
    }
    return min + Math.floor(random() * (max - min + 1));
  };
  random.pick = (items) => {
    if (!Array.isArray(items) || items.length === 0) throw new RangeError('Cannot pick from an empty collection');
    return items[random.int(0, items.length - 1)];
  };
  random.range = (min, max) => min + random() * (max - min);
  random.chance = (probability) => random() < probability;
  return random;
}

module.exports = { RNG_VERSION, hashSeed, createRandom };
