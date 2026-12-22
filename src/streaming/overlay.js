'use strict';

(() => {
  const byId = id => document.getElementById(id);
  const text = (id, value) => { byId(id).textContent = value || ''; };
  function render(state) {
    text('room-title', state.roomTitle || 'Waiting for room state');
    text('status', state.status || 'OFFLINE');
    text('scene', state.scene || '');
    text('viewers', Number.isSafeInteger(state.viewerCount) ? state.viewerCount + ' viewers' : '');
    const music = state.music;
    byId('music').hidden = !music || !music.visible;
    byId('rights').hidden = !music || music.visible;
    if (music && music.visible) {
      text('track', music.title);
      text('artist', music.artist);
      text('rights', '');
    } else if (music) {
      text('rights', music.label || 'Music metadata hidden — rights not verified');
    } else {
      text('track', ''); text('artist', ''); text('rights', '');
    }
  }
  fetch('/v1/state', { cache: 'no-store' }).then(r => { if (!r.ok) throw new Error('state unavailable'); return r.json(); }).then(render).catch(() => {});
  const stream = new EventSource('/v1/events');
  stream.addEventListener('state', event => { try { render(JSON.parse(event.data)); } catch { /* ignore malformed event */ } });
})();
