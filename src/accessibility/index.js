'use strict';

const { InputRouter, DEFAULT_KEYS } = require('./input');
const { CaptionTrack, AudioDescriptionTrack } = require('./media');
const { AccessibilityPreferences, DEFAULT_PREFERENCES, motionPolicy } = require('./preferences');
const { WCAG_ACCEPTANCE, evaluateAcceptance } = require('./wcag');

module.exports = {
  InputRouter, DEFAULT_KEYS, CaptionTrack, AudioDescriptionTrack,
  AccessibilityPreferences, DEFAULT_PREFERENCES, motionPolicy,
  WCAG_ACCEPTANCE, evaluateAcceptance
};
