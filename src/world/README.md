# World Variants Engine

Deterministic, dependency-free procedural environment generation for the HeavenzFire world layer.

## API

```js
const { generateWorld, replayWorld, worldFingerprint, advanceWorldTime } = require('./src/world');

const world = generateWorld({
  seed: 'HF-SOPHIA-ROOM-20261213-V1',
  archetype: 'observatory', // optional; otherwise selected from the seed
  weather: 'clear',         // optional; otherwise weighted from the seed
  timeSeconds: 43200,       // optional; defaults to a seeded point in the day
});

const identical = replayWorld(world);
if (worldFingerprint(world) !== worldFingerprint(identical)) {
  throw new Error('Deterministic replay mismatch');
}

const nextTime = advanceWorldTime(world.atmosphere.timeSeconds, 60);
```

## Model

- Eight room archetypes expose bounded dimensions and zone vocabularies.
- Architectural style, material, prop set, prop transforms, weather, and default time are seeded.
- Weather exposes cloud cover, precipitation, fog density, wind speed, and estimated visibility.
- Day/night state is a pure function of elapsed world time. It exposes solar elevation/azimuth, daylight, twilight, night, ambient intensity, color temperature, sun/moon intensity, and star visibility.
- `replayWorld` reconstructs a world from its embedded seed and generation configuration.
- `worldFingerprint` hashes canonicalized state for equality checks. It is a compact non-cryptographic checksum, not a security signature.

## Determinism contract

The same seed, configuration, schema version, and RNG version produce identical output. The RNG version is included in every world snapshot; changing the PRNG or generation algorithm requires a version bump. No wall-clock reads, network requests, or ambient entropy are used.

## Verification

Run the repository's Jest suite:

```bash
npm test -- --runInBand src/world/world-generator.test.js
```
