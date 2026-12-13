'use strict';

/** Timed text cues. Consumers render the active cue in a persistent live region. */
class CaptionTrack {
  constructor({ onChange = () => {}, now = () => Date.now() } = {}) {
    this.onChange = onChange; this.now = now; this.cues = []; this.activeId = null; this.closed = false;
  }
  add({ id, start, end, text, speaker = null, kind = 'caption' }) {
    if (this.closed) throw new Error('CaptionTrack is closed');
    if (!id || !Number.isFinite(start) || !Number.isFinite(end) || end <= start || typeof text !== 'string' || !text.trim()) {
      throw new TypeError('Cue requires id, finite start/end, end > start, and non-empty text');
    }
    if (this.cues.some(c => c.id === id)) throw new Error('Duplicate cue id: ' + id);
    const cue = Object.freeze({ id, start, end, text: text.trim(), speaker, kind });
    this.cues.push(cue); this.cues.sort((a, b) => a.start - b.start); return cue;
  }
  seek(time = this.now()) {
    if (this.closed) return null;
    const cue = this.cues.find(c => time >= c.start && time < c.end) || null;
    const nextId = cue?.id ?? null;
    if (nextId !== this.activeId) { this.activeId = nextId; this.onChange(cue); }
    return cue;
  }
  clear() { this.cues = []; this.activeId = null; this.onChange(null); }
  dispose() { this.clear(); this.closed = true; }
}

/**
 * Audio descriptions are scheduled semantic events, not synthesized audio.
 * A host TTS/voice system may consume onDescription; this module never records audio.
 */
class AudioDescriptionTrack {
  constructor({ onDescription = () => {} } = {}) {
    this.onDescription = onDescription; this.items = []; this.delivered = new Set(); this.closed = false;
  }
  add({ id, at, text, priority = 'normal' }) {
    if (this.closed) throw new Error('AudioDescriptionTrack is closed');
    if (!id || !Number.isFinite(at) || typeof text !== 'string' || !text.trim()) throw new TypeError('Invalid audio description');
    if (this.items.some(item => item.id === id)) throw new Error('Duplicate description id: ' + id);
    const item = Object.freeze({ id, at, text: text.trim(), priority });
    this.items.push(item); this.items.sort((a, b) => a.at - b.at); return item;
  }
  advance(time) {
    if (this.closed) return [];
    const ready = this.items.filter(item => item.at <= time && !this.delivered.has(item.id));
    for (const item of ready) { this.delivered.add(item.id); this.onDescription(item); }
    return ready;
  }
  reset() { this.delivered.clear(); }
  dispose() { this.items = []; this.delivered.clear(); this.closed = true; }
}

module.exports = { CaptionTrack, AudioDescriptionTrack };
