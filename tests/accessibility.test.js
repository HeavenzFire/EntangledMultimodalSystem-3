'use strict';

const {
  InputRouter, CaptionTrack, AudioDescriptionTrack,
  AccessibilityPreferences, motionPolicy, WCAG_ACCEPTANCE, evaluateAcceptance
} = require('../src/accessibility');

describe('Agent 18 accessibility primitives', () => {
  test('keyboard mapping dispatches semantic actions and unregisters cleanly', () => {
    const listeners = {};
    const target = { addEventListener: (n, fn) => listeners[n] = fn, removeEventListener: n => delete listeners[n] };
    const actions = [];
    const router = new InputRouter({ onAction: e => actions.push(e) });
    const detach = router.attachKeyboard(target);
    const event = { key: 'Enter', repeat: false, preventDefault() { this.prevented = true; } };
    listeners.keydown(event);
    expect(actions[0].action).toBe('activate');
    expect(event.prevented).toBe(true);
    const tab = { key: 'Tab', preventDefault() { this.prevented = true; } };
    listeners.keydown(tab);
    expect(actions).toHaveLength(1);
    expect(tab.prevented).toBeUndefined();
    detach(); expect(listeners.keydown).toBeUndefined();
  });

  test('gamepad deadzone suppresses drift and emits meaningful movement', () => {
    const actions = [];
    const router = new InputRouter({ onAction: e => actions.push(e.action) });
    router.feedGamepad({ axes: [0.1, -0.8], buttons: [] });
    expect(actions).toEqual(['move.forward']);
  });


  test('gamepad buttons are edge-triggered rather than repeated every poll', () => {
    const actions = [];
    const router = new InputRouter({ onAction: e => actions.push(e.action) });
    const pressed = { index: 2, axes: [0, 0], buttons: [{ pressed: true }, { pressed: false }] };
    router.feedGamepad(pressed); router.feedGamepad(pressed);
    pressed.buttons[0].pressed = false; router.feedGamepad(pressed);
    pressed.buttons[0].pressed = true; router.feedGamepad(pressed);
    expect(actions).toEqual(['activate', 'activate']);
  });

  test('switch adapter releases subscription on dispose', () => {
    let callback, released = false;
    const actions = [];
    const router = new InputRouter({ onAction: e => actions.push(e.action) });
    router.attachSwitch(fn => { callback = fn; return () => { released = true; }; });
    callback('activate'); router.dispose(); callback('cancel');
    expect(actions).toEqual(['activate']); expect(released).toBe(true);
  });

  test('gaze requires consent and dwell plus confidence', () => {
    let callback; let time = 1000;
    const router = new InputRouter({ onAction: () => {} });
    expect(() => router.attachGaze(() => () => {})).toThrow(/consent/);
    const actions = [];
    const allowed = new InputRouter({ onAction: e => actions.push(e.action) });
    allowed.attachGaze(fn => { callback = fn; return () => {}; }, { consent: true, dwellMs: 100, now: () => time });
    callback({ confidence: 0.9, targetAction: 'activate' });
    time += 50; callback({ confidence: 0.9, targetAction: 'cancel' });
    time += 51; callback({ confidence: 0.9, targetAction: 'activate' });
    expect(actions).toEqual([]);
    time += 101; callback({ confidence: 0.9, targetAction: 'activate' });
    expect(actions).toEqual(['activate']);
  });

  test('captions select active cue and clear outside cue interval', () => {
    const seen = [];
    const track = new CaptionTrack({ onChange: cue => seen.push(cue?.text ?? null) });
    track.add({ id: 'c1', start: 10, end: 20, text: 'Door opens.' });
    expect(track.seek(15).text).toBe('Door opens.');
    expect(track.seek(20)).toBeNull();
    expect(seen).toEqual(['Door opens.', null]);
  });

  test('audio description events deliver once and can be reset', () => {
    const spoken = [];
    const track = new AudioDescriptionTrack({ onDescription: item => spoken.push(item.id) });
    track.add({ id: 'd1', at: 5, text: 'A doorway appears.' });
    track.advance(5); track.advance(9);
    expect(spoken).toEqual(['d1']);
    track.reset(); track.advance(9);
    expect(spoken).toEqual(['d1', 'd1']);
  });

  test('preferences clamp text scale and honor reduced motion', () => {
    const prefs = new AccessibilityPreferences({ textScale: 5, reducedMotion: true });
    expect(prefs.get().textScale).toBe(2);
    expect(motionPolicy(prefs.get()).allowed).toBe(false);
    expect(motionPolicy(prefs.get(), { essential: true }).allowed).toBe(true);
  });

  test('WCAG map fails closed until each criterion has evidence', () => {
    expect(WCAG_ACCEPTANCE.length).toBeGreaterThanOrEqual(15);
    const report = evaluateAcceptance([{ id: 'keyboard-operable', passed: true, evidence: 'keyboard-only walkthrough' }]);
    expect(report.passed).toBe(1);
    expect(report.notRun).toBe(WCAG_ACCEPTANCE.length - 1);
    expect(report.pass).toBe(false);
  });
});
