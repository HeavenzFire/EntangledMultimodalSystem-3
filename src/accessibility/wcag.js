'use strict';

/**
 * WCAG 2.2 AA acceptance map. Each check is independently executable by a host
 * browser test harness; "manual" means it cannot honestly be inferred from DOM alone.
 */
const WCAG_ACCEPTANCE = Object.freeze([
  { id: 'keyboard-operable', criterion: '2.1.1', level: 'A', method: 'automated+manual', requirement: 'Every action is reachable and operable without a pointer.' },
  { id: 'no-keyboard-trap', criterion: '2.1.2', level: 'A', method: 'manual', requirement: 'Keyboard focus can leave every component.' },
  { id: 'focus-visible', criterion: '2.4.7', level: 'AA', method: 'automated+manual', requirement: 'Visible focus indicator is present and not obscured.' },
  { id: 'focus-order', criterion: '2.4.3', level: 'A', method: 'manual', requirement: 'Focus order preserves meaning and operability.' },
  { id: 'contrast-text', criterion: '1.4.3', level: 'AA', method: 'automated', requirement: 'Normal text contrast is at least 4.5:1; large text at least 3:1.' },
  { id: 'contrast-ui', criterion: '1.4.11', level: 'AA', method: 'automated', requirement: 'Meaningful controls and graphics contrast at least 3:1.' },
  { id: 'resize-text', criterion: '1.4.4', level: 'AA', method: 'manual', requirement: 'Text resizes to 200% without loss of content or function.' },
  { id: 'reflow', criterion: '1.4.10', level: 'AA', method: 'manual', requirement: 'Content reflows at 320 CSS px without two-dimensional scrolling except essential content.' },
  { id: 'captions-live', criterion: '1.2.4', level: 'AA', method: 'manual', requirement: 'Live synchronized media has accurate captions.' },
  { id: 'captions-prerecorded', criterion: '1.2.2', level: 'A', method: 'manual', requirement: 'Prerecorded synchronized media has captions.' },
  { id: 'audio-description', criterion: '1.2.5', level: 'AA', method: 'manual', requirement: 'Prerecorded video has audio description where visual information is not conveyed in audio.' },
  { id: 'motion-from-interaction', criterion: '2.3.3', level: 'AAA', method: 'manual', requirement: 'Interaction-triggered motion can be disabled unless essential.' },
  { id: 'timing-adjustable', criterion: '2.2.1', level: 'A', method: 'manual', requirement: 'User can turn off, adjust, or extend applicable time limits.' },
  { id: 'target-size', criterion: '2.5.8', level: 'AA', method: 'automated+manual', requirement: 'Pointer targets meet 24 by 24 CSS px or a documented exception.' },
  { id: 'name-role-value', criterion: '4.1.2', level: 'A', method: 'automated+manual', requirement: 'Controls expose accessible name, role, state, and value.' },
  { id: 'status-messages', criterion: '4.1.3', level: 'AA', method: 'automated+manual', requirement: 'Status updates are programmatically determinable without forced focus.' }
]);

function evaluateAcceptance(results) {
  const byId = new Map(results.map(result => [result.id, result]));
  const rows = WCAG_ACCEPTANCE.map(check => {
    const result = byId.get(check.id);
    return Object.freeze({ ...check, status: !result ? 'NOT_RUN' : result.passed === true ? 'PASS' : result.passed === false ? 'FAIL' : 'NOT_RUN', evidence: result?.evidence || null });
  });
  return Object.freeze({
    rows: Object.freeze(rows),
    pass: rows.every(row => row.status === 'PASS'),
    passed: rows.filter(row => row.status === 'PASS').length,
    failed: rows.filter(row => row.status === 'FAIL').length,
    notRun: rows.filter(row => row.status === 'NOT_RUN').length
  });
}

module.exports = { WCAG_ACCEPTANCE, evaluateAcceptance };
