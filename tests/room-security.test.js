const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const read = (file) => fs.readFileSync(path.join(root, file), 'utf8');

test('webcam requires explicit user gesture and browser permission', () => {
  const html = read('sophia-room.html');
  const webcam = read('src/webcam/webcam.js');
  expect(html).toContain('id="camera-start"');
  expect(webcam).toContain('navigator.mediaDevices.getUserMedia');
  expect(webcam).toContain('video: true, audio: false');
});
test('camera stop ends every media track and clears the video source', () => {
  const webcam = read('src/webcam/webcam.js');
  expect(webcam).toContain('for (const track of stream.getTracks()) track.stop()');
  expect(webcam).toContain('video.srcObject = null');
});
test('no recording or network upload APIs are implemented', () => {
  const files = ['src/main.js','src/room/room.js','src/avatar/avatar.js','src/webcam/webcam.js'];
  const source = files.map(read).join('\n');
  expect(source).not.toMatch(/MediaRecorder|fetch\s*\(|XMLHttpRequest|WebSocket|sendBeacon/);
});
test('avatar exposes keyboard movement and bounded room coordinates', () => {
  const avatar = read('src/avatar/avatar.js');
  expect(avatar).toContain("'KeyW'"); expect(avatar).toContain("'KeyA'");
  expect(avatar).toContain('THREE.MathUtils.clamp');
});
