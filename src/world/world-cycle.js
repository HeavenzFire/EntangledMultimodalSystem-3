'use strict';

const DAY_SECONDS = 24 * 60 * 60;
const TAU = Math.PI * 2;

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function smoothstep(edge0, edge1, value) {
  const t = clamp((value - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Pure time-of-day model. timeSeconds is elapsed local-world time, not wall clock.
 * phase=0 is midnight; phase=0.5 is noon.
 */
function getDayNightState(timeSeconds, options = {}) {
  if (!Number.isFinite(timeSeconds)) throw new TypeError('timeSeconds must be finite');
  const dayLength = options.dayLengthSeconds === undefined ? DAY_SECONDS : options.dayLengthSeconds;
  if (!Number.isFinite(dayLength) || dayLength <= 0) throw new RangeError('dayLengthSeconds must be > 0');
  const phase = ((timeSeconds % dayLength) + dayLength) % dayLength / dayLength;
  const solarAngle = phase * TAU - Math.PI / 2;
  const solarElevation = Math.sin(solarAngle);
  const daylight = smoothstep(-0.12, 0.18, solarElevation);
  const twilight = clamp(1 - Math.abs(solarElevation) / 0.24, 0, 1) * (1 - daylight * 0.55);
  const night = 1 - daylight;
  const sunAzimuth = ((phase + 0.25) % 1) * TAU;
  const ambient = 0.035 + daylight * 0.78 + twilight * 0.12;
  const colorTemperature = 8200 - daylight * 2700 - twilight * 2300;
  const label = solarElevation > 0.18 ? 'day' : solarElevation < -0.12 ? 'night' : 'twilight';

  return Object.freeze({
    phase,
    label,
    solarElevation,
    sunAzimuth,
    daylight,
    twilight,
    night,
    ambient,
    colorTemperature,
    sunIntensity: daylight,
    moonIntensity: night * 0.22,
    starVisibility: clamp(night * 1.15, 0, 1),
  });
}

function advanceWorldTime(currentSeconds, deltaSeconds, options = {}) {
  if (!Number.isFinite(currentSeconds) || !Number.isFinite(deltaSeconds)) {
    throw new TypeError('currentSeconds and deltaSeconds must be finite');
  }
  const dayLength = options.dayLengthSeconds === undefined ? DAY_SECONDS : options.dayLengthSeconds;
  if (!Number.isFinite(dayLength) || dayLength <= 0) throw new RangeError('dayLengthSeconds must be > 0');
  return ((currentSeconds + deltaSeconds) % dayLength + dayLength) % dayLength;
}

module.exports = { DAY_SECONDS, getDayNightState, advanceWorldTime };
