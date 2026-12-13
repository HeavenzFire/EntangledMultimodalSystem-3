import { createRoom } from './room/room.js';
import { createAvatar } from './avatar/avatar.js';
import { createLocalWebcam } from './webcam/webcam.js';

const viewport = document.querySelector('#viewport');
const video = document.querySelector('#local-camera');
const startButton = document.querySelector('#camera-start');
const stopButton = document.querySelector('#camera-stop');
const status = document.querySelector('#camera-status');
const privacy = document.querySelector('.privacy');

const room = createRoom(viewport, video);
const avatar = createAvatar(room.scene, room.camera, room.renderer.domElement);
const webcam = createLocalWebcam({
  video,
  onStream: (element) => room.setVideo(element),
  onStatus: (message) => { status.textContent = message; privacy.textContent = message + '. Video stays in this browser tab; no recording or upload is implemented.'; }
});

startButton.addEventListener('click', async () => {
  startButton.disabled = true;
  try { await webcam.start(); stopButton.disabled = false; }
  catch (error) { status.textContent = error.message; privacy.textContent = error.message; }
  finally { startButton.disabled = false; }
});
stopButton.addEventListener('click', () => { webcam.stop(); stopButton.disabled = true; });
window.addEventListener('beforeunload', () => { webcam.stop(); avatar.dispose(); room.dispose(); });

let previous = performance.now();
function animate(now) {
  const delta = (now - previous) / 1000; previous = now;
  avatar.update(delta); room.render(); requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
